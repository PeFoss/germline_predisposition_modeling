"""Regression checks for empty gene concepts and safe attribution reuse."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
import subprocess
import sys
import unittest
from importlib.util import find_spec
import numpy as np
import pandas as pd

import run_all_interpretability_recover as recovery
from germline_interpretability.analyses import genes, summaries
from germline_interpretability.analyses.modalities import summarize_modalities
from germline_interpretability.config import AnalysisSettings
from germline_interpretability.reporting import plots
from germline_interpretability.utils.io import source_hash


@contextmanager
def runtime_without_model_dependencies(resume=False, runner=None):
    """Only replace model-dependent imports in this CPU/reporting test scope."""
    originals = {}
    for name in ("attention", "leave_one_out", "integrated_gradients"):
        module = ModuleType("germline_interpretability.analyses." + name)
        module.summarize_values = summaries.summarize_values
        originals[module.__name__] = module
    with patch.dict(sys.modules, originals):
        with recovery.recovery_runtime(runner or SimpleNamespace(), resume):
            yield


class FakeParquet:
    def __init__(self, frame):
        self.frame = frame
        self.schema_arrow = SimpleNamespace(names=list(frame.columns))
        self.metadata = SimpleNamespace(num_rows=len(frame))

    def iter_batches(self, batch_size, columns):
        for start in range(0, len(self.frame), batch_size):
            arrays = [self.frame[name].iloc[start:start + batch_size].to_numpy() for name in columns]
            yield SimpleNamespace(column=lambda index, arrays=arrays:
                                  SimpleNamespace(to_numpy=lambda **kwargs: arrays[index]))


class RecoveryChecks(unittest.TestCase):
    def test_all_missing_summaries_stay_numeric_and_never_become_zero(self):
        features = pd.DataFrame({"medrep_row": [7, 8], "concept_name": ["A", "B"]})
        data = pd.DataFrame({"subject_id": [1], "medrep_row": [99], "logit_delta": [.3]})
        result = summaries.summarize_values(data, features, "logit_delta", "loo")
        result = recovery.numeric_summary(result, "loo")
        for name in ("loo_mean", "loo_std", "loo_ci95_low", "loo_ci95_high", "loo_mean_abs"):
            self.assertEqual(result[name].dtype.kind, "f")
            self.assertTrue(result[name].isna().all())
        self.assertEqual(result.loo_n_patients.tolist(), [0, 0])
        self.assertTrue(recovery.numeric_signed_top(result, "loo_mean", 20).empty)

    def test_numeric_object_scores_rank_correctly_without_mutating_the_input(self):
        table = pd.DataFrame({"medrep_row": [1, 2, 3, 4, 5],
                              "loo_mean": pd.Series(["0.2", "-0.4", None, "0", "0.7"], dtype=object)})
        original = table.copy(deep=True)
        result = recovery.numeric_signed_top(table, "loo_mean", 1)
        self.assertEqual(result.medrep_row.tolist(), [2, 5])
        np.testing.assert_allclose(result.loo_mean, [-.4, .7])
        pd.testing.assert_frame_equal(table, original)
        empty = pd.DataFrame({"medrep_row": pd.Series(dtype=int), "loo_mean": pd.Series(dtype=object)})
        self.assertTrue(recovery.numeric_signed_top(empty, "loo_mean", 20).empty)

    def test_gene_carriers_without_selected_concepts_finish_reports(self):
        features = pd.DataFrame({"medrep_row": [7], "concept_name": ["Common control token"]})
        members = pd.DataFrame({"subject_id": [1, 2], "label": [0, 1], "GENE": [0, 1]})
        attention = pd.DataFrame({"subject_id": [1, 2], "medrep_row": [7, 99],
                                  "attention_over_uniform": [1.5, 2.]})
        loo = pd.DataFrame({"subject_id": [1], "medrep_row": [7], "logit_delta": [.2]})
        ig = pd.DataFrame({"subject_id": [1, 2], "medrep_row": [7, 99], "signed_ig": [.1, -.2]})
        occurrences = ig.assign(ehr_position=[3, 4])
        settings = AnalysisSettings(bootstrap_repetitions=100)
        original_plot = plots.signed_top
        original_summary = genes.summarize_values

        def read(path, columns=None, **kwargs):
            data = pd.read_pickle(path)
            return data if columns is None else data[columns]

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, frame in (("attention_occurrences", attention), ("loo_patient_tokens", loo),
                                ("ig_patient_tokens", ig), ("ig_occurrences", occurrences)):
                frame.to_pickle(folder / (name + ".parquet"))
            with patch.object(pd, "read_parquet", new=read), \
                 patch.object(pd.DataFrame, "to_parquet", new=lambda frame, path, **kw: frame.to_pickle(path)), \
                 runtime_without_model_dependencies():
                index = genes.analyze_genes(members, ("GENE",), features, settings, folder,
                                            "Empty candidate gene", sequence_lengths={1: 8, 2: 8})
            gene_folder = folder / "per_gene/GENE"
            report = pd.read_csv(gene_folder / "GENE_feature_relevance.csv")
            self.assertTrue(report.loo_mean.isna().all())
            self.assertTrue(report.ig_mean.isna().all())
            self.assertEqual(report.loo_n_patients.tolist(), [0])
            self.assertEqual(index[0]["status"], "completed")
            for name in ("loo_top20_positive_negative", "ig_top20_positive_negative"):
                self.assertTrue((gene_folder / (name + ".png")).exists())
                self.assertTrue((gene_folder / "plot_data" / name / "status.csv").exists())
            positions = pd.read_csv(gene_folder / "ig_by_ehr_position.csv")
            self.assertEqual(positions.ehr_position.tolist(), [4])
            self.assertAlmostEqual(positions.mean_signed_ig.iloc[0], -.2)
        self.assertIs(plots.signed_top, original_plot)
        self.assertIs(genes.summarize_values, original_summary)

    def test_parquet_completeness_rejects_truncation_wrong_patients_and_nonfinite_scores(self):
        path = Path("observations.parquet")
        full = pd.DataFrame({"subject_id": [1, 1, 2], "value": [.1, .2, .3]})
        expected = {1: 2, 2: 1, 3: 0}
        with patch.object(recovery, "_parquet_file", return_value=FakeParquet(full)):
            recovery._check_observations(path, expected, ["subject_id", "value"], ["value"])
        for frame in (full.iloc[:2], full.assign(subject_id=[1, 2, 2]),
                      full.assign(value=[.1, np.nan, .3])):
            with self.subTest(frame=frame), \
                 patch.object(recovery, "_parquet_file", return_value=FakeParquet(frame)):
                with self.assertRaises(recovery.IncompleteCache):
                    recovery._check_observations(path, expected, ["subject_id", "value"], ["value"])

    def test_complete_ig_cache_is_reused_and_incomplete_cache_requires_recomputation(self):
        records = [SimpleNamespace(subject_id=1, rows=[7, 7]), SimpleNamespace(subject_id=2, rows=[99])]
        features = pd.DataFrame({"medrep_row": [7]})
        settings = AnalysisSettings(ig_steps=64)
        diagnostic = pd.DataFrame({"subject_id": [1, 2], "n_occurrences": [2, 1], "ig_steps": [64, 64],
            "full_logit": [.2, .3], "zero_medrep_baseline_logit": [0., 0.],
            "sum_ig": [.2, .3], "completeness_delta": [0., 0.]})
        occurrences = pd.DataFrame({"subject_id": [1, 1, 2], "medrep_row": [7, 7, 99],
                                    "ehr_position": [2, 3, 4], "signed_ig": [.1, .1, .3]})
        patients = pd.DataFrame({"subject_id": [1, 2], "medrep_row": [7, 99],
                                 "n_occurrences": [2, 1], "signed_ig": [.2, .3]})
        table = summaries.summarize_values(patients, features, "signed_ig", "ig")
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            diagnostic.to_csv(folder / "ig_completeness.csv", index=False)
            table.to_csv(folder / "ig_feature_summary.csv", index=False)
            raw = {"ig_occurrences.parquet": occurrences, "ig_patient_tokens.parquet": patients}
            native = Mock(side_effect=AssertionError("A complete IG cache must not run model inference"))
            wrapped = recovery.reuse_method(native, recovery.load_ig, "IG")
            with patch.object(recovery, "_parquet_file", side_effect=lambda path: FakeParquet(raw[path.name])):
                result = wrapped(None, records, None, None, features, settings, None, folder)
                self.assertAlmostEqual(result.ig_mean.iloc[0], .2)
                native.assert_not_called()
                diagnostic.iloc[:1].to_csv(folder / "ig_completeness.csv", index=False)
                recompute = Mock(return_value="recomputed")
                wrapped = recovery.reuse_method(recompute, recovery.load_ig, "IG")
                self.assertEqual(wrapped(None, records, None, None, features, settings, None, folder), "recomputed")
                recompute.assert_called_once()

    def test_complete_forward_and_loo_caches_avoid_model_calls(self):
        records = [SimpleNamespace(subject_id=1, label=0, rows=[7, 7]),
                   SimpleNamespace(subject_id=2, label=1, rows=[99])]
        features = pd.DataFrame({"medrep_row": [7]})
        settings = AnalysisSettings(bootstrap_repetitions=100)
        predictions = pd.DataFrame({"subject_id": [1, 2], "label": [0, 1],
            "logit": [-.3, .2], "probability": [.425557, .549834], "predicted_positive": [0, 1]})
        attention = pd.DataFrame({"subject_id": [1, 1, 2], "medrep_row": [7, 7, 99],
            "ehr_position": [2, 3, 4], "visit_date": ["2020-01-01"] * 3,
            "attention_weight": [.2, .3, .4], "attention_over_uniform": [2., 3., 4.]})
        loo = pd.DataFrame({"subject_id": [1], "medrep_row": [7], "removed_occurrences": [2],
            "full_logit": [-.3], "without_logit": [-.5], "logit_delta": [.2], "probability_delta": [.04]})
        modalities = pd.DataFrame([{"subject_id": subject, "modality": name, "n_tokens": 1,
            "attention_mean": .2, "attention_mass": .2, "attention_over_uniform": 1.}
            for subject in (1, 2) for name in ("survey_soft_tokens", "medrep_tokens", "ehr_non_medrep_tokens")])
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            predictions.to_csv(folder / "patient_predictions.csv", index=False)
            modalities.to_csv(folder / "modality_attention_patients.csv", index=False)
            summarize_modalities(modalities, settings).to_csv(folder / "modality_attention_summary.csv", index=False)
            summaries.summarize_values(attention, features, "attention_over_uniform", "attention").to_csv(
                folder / "attention_feature_summary.csv", index=False)
            summaries.summarize_values(loo, features, "logit_delta", "loo").to_csv(
                folder / "loo_feature_summary.csv", index=False)
            arrays = {name: np.ones((2, 3)) for name in ("backbone_mean", "backbone_cls", "pooled")}
            np.savez_compressed(folder / "patient_representations.npz", subject_ids=[1, 2], **arrays)
            raw = {"attention_occurrences.parquet": attention, "loo_patient_tokens.parquet": loo}
            with patch.object(recovery, "_parquet_file", side_effect=lambda path: FakeParquet(raw[path.name])):
                for loader, stage in ((recovery.load_forward, "forward/attention"), (recovery.load_loo, "LOO")):
                    native = Mock(side_effect=AssertionError("A complete cache must not call the model"))
                    recovery.reuse_method(native, loader, stage)(None, records, None, None, features, settings, None, folder)
                    native.assert_not_called()
                with self.assertRaises(recovery.IncompleteCache):
                    recovery.load_loo(folder, records, pd.DataFrame({"medrep_row": [99]}), settings)

    @unittest.skipUnless(find_spec("pyarrow"), "PyArrow is not installed")
    def test_actual_parquet_footer_and_batch_api(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "actual.parquet"
            pd.DataFrame({"subject_id": [1, 1, 2], "value": [.1, .2, .3]}).to_parquet(path, index=False)
            recovery._check_observations(path, {1: 2, 2: 1}, ["subject_id", "value"], ["value"])

    def test_runtime_preserves_source_signature_restores_bindings_and_propagates_errors(self):
        runner = SimpleNamespace(collect_forward=Mock(), analyze_loo=Mock(), analyze_ig=Mock())
        originals = vars(runner).copy()
        signature = source_hash()
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with runtime_without_model_dependencies(resume=True, runner=runner):
                self.assertEqual(source_hash(), signature)
                self.assertIsNot(runner.analyze_ig, originals["analyze_ig"])
                raise RuntimeError("intentional")
        self.assertEqual(vars(runner), originals)
        self.assertEqual(source_hash(), signature)

    def test_help_works_without_model_dependencies(self):
        entry = Path(recovery.__file__)
        result = subprocess.run([sys.executable, "-S", str(entry), "--help"],
                                text=True, capture_output=True, check=True)
        self.assertIn("--resume", result.stdout)
        self.assertIn("--sample-size", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
