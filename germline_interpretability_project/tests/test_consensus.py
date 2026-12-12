"""Directional intersections and complete reporting without model inference."""

from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import hashlib
import json
import io
from contextlib import redirect_stderr
import subprocess
import sys
import time
import unittest
import numpy as np
import pandas as pd

from germline_interpretability.analyses.consensus import build_consensus, analyze_consensus
from germline_interpretability.analyses.comparison import compare_relevance
from germline_interpretability.cli import parse_args
from germline_interpretability.config import AnalysisSettings
from germline_interpretability.reporting.plots import plot_agreement
from germline_interpretability.reports import write_saved_reports
from germline_interpretability.utils.io import write_json


def fixture():
    features = pd.DataFrame({"medrep_row": range(1, 10), "concept_name": [f"Concept {i}" for i in range(1, 10)]})
    scores = {"attention": [9, 5, 4, 8, 3, 2, 7, 0, np.nan],
              "ig": [10, 9, 8, -10, -9, -8, 7, 0, np.nan],
              "loo": [8, 7, -9, -10, -8, 6, 9, 0, np.nan]}
    tables = {}
    for method, values in scores.items():
        data = features.copy()
        data[f"{method}_mean"] = values
        # Large absolute scores on discordant concepts must not affect signed consensus.
        data[f"{method}_mean_abs"] = [1, 2, 999, 4, 5, 998, 7, 0, np.nan]
        data[f"{method}_n_patients"] = [3] * 8 + [0]
        data[f"{method}_n_values"] = [3] * 8 + [0]
        data[f"{method}_ci95_low"] = np.asarray(values, float) - .2
        data[f"{method}_ci95_high"] = np.asarray(values, float) + .2
        data[f"{method}_low_support"] = True
        tables[method] = data
    return features, tables


class ConsensusChecks(unittest.TestCase):
    def test_exact_two_stage_intersections_keep_directions_separate(self):
        features, tables = fixture()
        candidates, result = build_consensus(features, tables["attention"], tables["loo"], tables["ig"], 3)
        self.assertEqual(set(result["ig_loo_positive"].medrep_row), {1, 2})
        self.assertEqual(set(result["ig_loo_negative"].medrep_row), {4, 5})
        self.assertEqual(result["consensus_positive"].medrep_row.tolist(), [1])
        self.assertEqual(result["consensus_negative"].medrep_row.tolist(), [4])
        self.assertFalse(candidates.loc[candidates.medrep_row == 3, "in_positive_consensus"].iloc[0])
        self.assertTrue(result["consensus_positive"].ig_low_support.all())
        self.assertIn("ig_ci95_low", result["consensus_positive"])

    def test_fifty_is_applied_independently_to_each_sign_before_attention_filter(self):
        features = pd.DataFrame({"medrep_row": range(120)})
        values = np.r_[np.arange(60, 0, -1), -np.arange(60, 0, -1)]
        signed = features.assign(ig_mean=values)
        loo = features.assign(loo_mean=values)
        attention = features.assign(attention_mean=np.r_[np.ones(25)*2, np.zeros(35),
                                                          np.ones(25)*2, np.zeros(35)])
        _, result = build_consensus(features, attention, loo, signed)
        self.assertEqual(len(result["ig_loo_positive"]), 50)
        self.assertEqual(len(result["ig_loo_negative"]), 50)
        self.assertEqual(set(result["consensus_positive"].medrep_row), set(range(25)))
        self.assertEqual(set(result["consensus_negative"].medrep_row), set(range(60, 85)))

    def test_ties_are_deterministic_and_never_expand_top_fifty(self):
        features = pd.DataFrame({"medrep_row": range(1, 61)})
        attention = features.assign(attention_mean=1.)
        loo = features.assign(loo_mean=1.)
        ig = features.assign(ig_mean=1.)
        _, first = build_consensus(features, attention, loo, ig)
        _, second = build_consensus(features.sample(frac=1, random_state=42),
                                   attention.sample(frac=1), loo.sample(frac=1), ig.sample(frac=1))
        self.assertEqual(first["consensus_positive"].medrep_row.tolist(), list(range(1, 51)))
        self.assertEqual(first["consensus_positive"].medrep_row.tolist(), second["consensus_positive"].medrep_row.tolist())
        self.assertTrue(first["consensus_negative"].empty)

    def test_missing_zero_and_nonfinite_scores_do_not_create_consensus(self):
        features = pd.DataFrame({"medrep_row": [1, 2, 3, 4]})
        attention = features.assign(attention_mean=[1., np.inf, 2., 3.])
        loo = features.assign(loo_mean=pd.Series([None, "1", "0", "-1"], dtype=object))
        ig = features.assign(ig_mean=[np.nan, 1., 0., -np.inf])
        _, result = build_consensus(features, attention, loo, ig)
        self.assertTrue(result["consensus_positive"].empty)
        self.assertTrue(result["consensus_negative"].empty)
        with TemporaryDirectory() as directory:
            meta = analyze_consensus(features, attention, loo, ig, directory)
            self.assertEqual(meta["counts"]["consensus_positive"], 0)
            self.assertTrue((Path(directory) / "plot_data/consensus_positive_top50/status.csv").exists())
            self.assertEqual(len(pd.read_csv(Path(directory) / "consensus_positive_top50.csv")), 0)

    def test_duplicate_ids_are_rejected_and_inputs_not_mutated(self):
        features, tables = fixture()
        original = tables["ig"].copy(deep=True)
        build_consensus(features, tables["attention"], tables["loo"], tables["ig"], 3)
        pd.testing.assert_frame_equal(original, tables["ig"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_consensus(features, tables["attention"], tables["loo"],
                            pd.concat([tables["ig"], tables["ig"].iloc[:1]]), 3)

    def test_rank_agreement_has_only_the_three_attribution_methods(self):
        features, tables = fixture()
        with TemporaryDirectory() as directory:
            combined, pairs = compare_relevance(features, tables["attention"], tables["loo"], tables["ig"], Path(directory))
            self.assertEqual(set(pairs.method_a) | set(pairs.method_b), {"attention", "loo", "ig"})
            self.assertEqual(len(pairs), 3)
            self.assertNotIn("prediction_enrichment_rank", combined)

    def test_cli_defaults_and_dependency_requirements(self):
        args = parse_args([])
        self.assertEqual(args.consensus_top, 50)
        self.assertIn("feature_consensus", args.methods)
        self.assertNotIn("prediction_enrichment", args.methods)
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--methods", "feature_consensus"])
            with self.assertRaises(SystemExit):
                parse_args(["--methods", "prediction_enrichment"])
        entry = Path(__file__).resolve().parents[1] / "run_saved_interpretability_reports.py"
        result = subprocess.run([sys.executable, "-S", str(entry), "--help"], capture_output=True, text=True, check=True)
        self.assertIn("--input-dir", result.stdout)

    def test_saved_csv_reports_cover_four_groups_and_genes_without_touching_inputs(self):
        features, tables = fixture()
        with TemporaryDirectory() as directory:
            source, destination = Path(directory)/"existing", Path(directory)/"new"
            for period in ("full_history", "pre_malignancy"):
                for cohort in ("cancer", "non_cancer"):
                    folder = source/period/cohort
                    gene = folder/"per_gene/GENE"
                    gene.mkdir(parents=True)
                    features.to_csv(folder/"selected_features.csv", index=False)
                    combined = features.copy()
                    for method, table in tables.items():
                        table.to_csv(folder/f"{method}_feature_summary.csv", index=False)
                        columns = [c for c in table if c.startswith(method+"_")]
                        combined = combined.merge(table[["medrep_row", *columns]], on="medrep_row")
                    combined.to_csv(gene/"GENE_feature_relevance.csv", index=False)
                    pd.DataFrame(columns=["subject_id", "label", "GENE"]).to_csv(folder/"gene_membership.csv", index=False)
                    (folder/"prediction_group_enrichment.csv").write_text("legacy data stays untouched\n")
            before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            write_saved_reports(source, destination, 3)
            after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
            self.assertEqual(before, after)
            summary = json.loads((destination/"report_summary.json").read_text())
            self.assertEqual(summary["n_groups_reported"], 4)
            self.assertEqual(summary["skipped_genes"], [])
            self.assertFalse(summary["model_inference_performed"])
            index = pd.read_csv(destination/"consensus_index.csv")
            self.assertEqual(len(index), 16)
            self.assertTrue((index.three_method_overlap == 1).all())
            for relative in index.file:
                row = pd.read_csv(destination/relative)
                self.assertEqual(len(row), 1)
                self.assertIn(int(row.medrep_row.iloc[0]), (1, 4))
            self.assertFalse(list(destination.rglob('*prediction*enrichment*')))
            catalogue = pd.read_csv(destination/"plot_data_index.csv")
            self.assertEqual(len(catalogue), len(list(destination.rglob('*.png'))))
            for row in catalogue.itertuples(index=False):
                self.assertTrue((destination/row.figure).exists())
                self.assertTrue((destination/row.metadata).exists())
            with self.assertRaises(FileExistsError):
                write_saved_reports(source, destination, 3)
            with self.assertRaises(ValueError):
                write_saved_reports(source, source/"inside", 3)

    def test_saved_reporting_explicitly_records_missing_groups_and_genes(self):
        features, tables = fixture()
        with TemporaryDirectory() as directory:
            source, destination = Path(directory)/"existing", Path(directory)/"new"
            folder = source/"full_history/cancer"
            folder.mkdir(parents=True)
            features.to_csv(folder/"selected_features.csv", index=False)
            for method, table in tables.items():
                table.to_csv(folder/f"{method}_feature_summary.csv", index=False)
            pd.DataFrame(columns=["subject_id", "label", "MISSING"]).to_csv(folder/"gene_membership.csv", index=False)
            write_saved_reports(source, destination, 3)
            summary = json.loads((destination/"report_summary.json").read_text())
            self.assertEqual(len(summary["skipped_groups"]), 3)
            self.assertEqual(summary["skipped_genes"][0]["gene"], "MISSING")

    def test_run_group_wires_consensus_and_never_calls_prediction_enrichment(self):
        # Exercise the real orchestration function with model attribution stubs.
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root/"germline_interpretability/runner.py").read_text())
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_group")
        features, tables = fixture()
        predictions = pd.DataFrame({"predicted_positive": [0, 1]})
        def ig(*args):
            pd.DataFrame({"within_tolerance": [True, True]}).to_csv(args[-1]/"ig_completeness.csv", index=False)
            return tables["ig"]
        noop = lambda *args, **kwargs: None
        namespace = dict(time=time, pd=pd, collect_forward=lambda *a:(predictions, {}, tables["attention"]),
            analyze_loo=lambda *a:tables["loo"], analyze_ig=ig, analyze_ig_positions=noop,
            plot_attention=noop, plot_signed_values=noop, analyze_consensus=analyze_consensus,
            compare_relevance=compare_relevance, plot_agreement=plot_agreement, write_json=write_json)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(root/"germline_interpretability/runner.py"), "exec"), namespace)
        settings = AnalysisSettings(methods=("attention", "loo", "ig", "feature_consensus"), consensus_top=3)
        records = [type("Record", (), {"ehr_ids": [1,2]})() for _ in range(2)]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            meta = namespace["run_group"](None, records, None, None, features, settings, None,
                                          folder, "full_history", "cancer")
            self.assertEqual(meta["feature_consensus"]["counts"]["consensus_positive"], 1)
            self.assertNotIn("prediction_enrichment_status", meta)
            self.assertFalse(list(folder.glob("prediction_group*")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
