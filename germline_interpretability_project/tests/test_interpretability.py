"""Method correctness plus the complete two-baseline/four-cohort-job pipeline."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import unittest
import numpy as np
import pandas as pd
import torch
from germline_ablation.data.medrep import MedRepLookup
from germline_ablation.models.checkpoints import load_trained_model
from germline_interpretability.cli import parse_args
from germline_interpretability.config import AnalysisSettings
from germline_interpretability.data.loading import read_holdouts, prepare_records, collate
from germline_interpretability.data.features import select_features
from germline_interpretability.model.adapter import PreparedInputs
from germline_interpretability.analyses.integrated_gradients import integrate
from germline_interpretability.analyses.enrichment import benjamini_hochberg, token_enrichment
from germline_interpretability.analyses.temporal import aggregate_time
from germline_interpretability import runner
from .fixtures import Fixture

torch.set_num_threads(1)


class LinearPrepared:
    def __init__(self, vectors, weights, count=1):
        self.vectors = vectors
        self.weights = weights
        self.count = count

    def repeat_single(self, count):
        return LinearPrepared(self.vectors, self.weights, count)

    def forward(self, vectors=None):
        values = self.vectors if vectors is None else vectors
        return (values.reshape(self.count, *self.vectors.shape) * self.weights).sum((1, 2)) + 3.0


class MethodChecks(unittest.TestCase):
    def test_integrated_gradients_matches_an_additive_oracle_and_completeness(self):
        vectors = torch.tensor([[1.0, -2.0, 3.0], [0.1, 0.2, 0.3]])
        weights = torch.tensor([[0.3, 0.4, -0.5], [2.0, 1.0, -0.5]])
        scores, full, baseline, delta = integrate(LinearPrepared(vectors, weights), 8, 3)
        np.testing.assert_allclose(
            scores, (vectors * weights).sum(-1).numpy(), rtol=1e-6, atol=1e-6
        )
        self.assertAlmostEqual(baseline, 3.0)
        self.assertAlmostEqual(float(scores.sum()), full - baseline, places=5)
        self.assertLess(abs(delta), 1e-6)

    def test_captum_ig_nonlinear_oracle_and_internal_batch_invariance(self):
        class CubicPrepared(LinearPrepared):
            def repeat_single(self, count):
                return CubicPrepared(self.vectors, self.weights, count)
            def forward(self, vectors=None):
                values = self.vectors if vectors is None else vectors
                return (values.reshape(self.count, *self.vectors.shape).pow(3) * self.weights).sum((1, 2)) + 3.0
        vectors = torch.tensor([[1.0, -2.0, 3.0], [0.1, 0.2, 0.3]])
        weights = torch.tensor([[0.3, 0.4, -0.5], [2.0, 1.0, -0.5]])
        expected = (vectors.pow(3)*weights).sum(-1).numpy()
        for internal_batch in (1, 3, 8):
            scores, full, baseline, delta = integrate(CubicPrepared(vectors, weights), 8, internal_batch)
            np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-5)
            self.assertAlmostEqual(baseline, 3.0)
            self.assertAlmostEqual(float(scores.sum()), full-baseline, places=4)
            self.assertLess(abs(delta), 1e-4)

    def test_enrichment_direction_multiple_testing_and_equal_patient_time_weights(self):
        adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.002, np.nan])
        np.testing.assert_allclose(adjusted[:4], [0.02, 0.04, 0.04, 0.008])
        self.assertTrue(np.isnan(adjusted[4]))
        presence = np.array(
            [[1, 0, 1], [1, 0, 1], [1, 0, 1], [0, 1, 1], [0, 1, 1], [0, 1, 1]], dtype=bool
        )
        result = token_enrichment(presence, [1, 2, 3], np.array([1, 1, 1, 0, 0, 0]), [1])
        self.assertGreater(result.iloc[0].log2_odds_ratio, 0)
        self.assertLess(result.iloc[1].log2_odds_ratio, 0)
        self.assertFalse(result.iloc[2].testable)
        data = pd.DataFrame(
            {
                "subject_id": [1] * 100 + [2],
                "calendar_year": [2020] * 101,
                "attention_over_uniform": [2.0] * 100 + [4.0],
            }
        )
        summary = aggregate_time(data, "calendar_year")
        self.assertAlmostEqual(summary.iloc[0].mean_attention_over_uniform, 3.0)
        self.assertEqual(summary.iloc[0].n_patients, 2)


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.fixture = Fixture(self.temp.name)
        self.env = patch.dict(os.environ, self.fixture.env)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_adapter_matches_native_model_and_grouped_removal(self):
        f = self.fixture
        model, tokenizers, _ = load_trained_model(f.root / f.specs["full_history"].experiment_id)
        model.requires_grad_(False)
        lookup = MedRepLookup(**f.cfg.medrep_paths())
        frame = read_holdouts(f.root / "split_assignments.csv", ["cancer"], "validation", 0, 42)[
            "cancer"
        ]
        records = prepare_records(
            frame, f.cfg, f.specs["full_history"], f.database, lookup, tokenizers, f.cohort.surveys
        )
        chosen = next(r for r in records if r.rows.count(1) == 2)
        batch = collate([chosen], lookup.embeddings, tokenizers)
        prepared = PreparedInputs.from_batch(model, batch, torch.device("cpu"))
        with torch.no_grad():
            native = model(**batch)["logits"]
            actual = prepared.forward(capture=True)
        torch.testing.assert_close(actual["logits"], native, atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(actual["attention"].sum()), 1.0, places=5)
        self.assertEqual(float(actual["attention"][0, 0]), 0.0)
        positions = [p for p, r in zip(chosen.positions, chosen.rows) if r == 1]
        mask = prepared.ehr_mask.clone()
        mask[0, positions] = 0
        variants = prepared.repeat_single(2)
        masks = variants.ehr_mask.clone()
        masks[0, positions] = 0
        with torch.no_grad():
            batched = variants.forward(ehr_mask=masks)
            same = prepared.forward(ehr_mask=mask)
        torch.testing.assert_close(batched[:1], same)
        torch.testing.assert_close(batched[1:], native)
        keep = torch.tensor([r != 1 for r in chosen.rows])
        masked = {k: v.clone() for k, v in batch.items()}
        masked["ehr_attention_mask"] = mask
        masked["medrep_positions"] = masked["medrep_positions"][keep]
        masked["medrep_vectors"] = masked["medrep_vectors"][keep]
        with torch.no_grad():
            torch.testing.assert_close(model(**masked)["logits"], same, atol=1e-6, rtol=1e-6)
        candidate = prepared.vectors.detach().clone().requires_grad_(True)
        gradients = torch.autograd.grad(prepared.forward(vectors=candidate).sum(), candidate)[0]
        self.assertGreater(float(gradients.abs().sum()), 0.0)
        # Patient prevalence, not repeated token occurrences, determines rank.
        a = replace(chosen, subject_id=1, rows=[7] * 100 + [9])
        b = replace(chosen, subject_id=2, rows=[9])
        self.assertEqual(select_features([a, b], 2).medrep_row.tolist(), [9, 7])

    def test_all_methods_on_both_baselines_with_saved_holdouts_and_resume(self):
        f = self.fixture
        output = f.path / "interpretability"
        args = parse_args(
            [
                "--training-output-dir",
                str(f.root),
                "--output-dir",
                str(output),
                "--device",
                "cpu",
                "--sample-size",
                "8",
                "--ig-steps",
                "8",
                "--ig-batch-size",
                "3",
                "--tsne-iterations",
                "250",
                "--clusters",
                "2",
                "--batch-size",
                "4",
                "--genes", "MUTYH", "BRCA1",
                "--bootstrap-repetitions", "200",
            ]
        )
        # Real small transformer forward/backward and actual UMAP/t-SNE, no model downloads.
        with patch("meds_reader.SubjectDatabase", return_value=f.database):
            runner.run_suite(args)
        for period in ("full_history", "pre_malignancy"):
            for cohort in ("cancer", "non_cancer"):
                folder = output / period / cohort
                self.assertTrue((folder / "completed.json").exists())
                for filename in [
                    "attention_top20_ymin1.png",
                    "attention_top20_full_range.png",
                    "loo_top20_positive_negative.png",
                    "ig_top20_positive_negative.png",
                    "ig_top20_positive_negative_boxplot.png",
                    "loo_top20_positive_negative_boxplot.png",
                    "attention_top20_patient_boxplot.png",
                    "ig_over_ehr_position.png",
                    "ig_by_ehr_position.csv",
                    "per_gene/MUTYH/ig_over_ehr_position.png",
                    "consensus/consensus_positive_top50.png",
                    "consensus/consensus_negative_top50.png",
                    "consensus/consensus_positive_top50.csv",
                    "consensus/consensus_negative_top50.csv",
                    "per_gene/MUTYH/consensus/consensus_positive_top50.csv",
                    "umap_representations.png",
                    "tsne_representations.png",
                    "attention_over_relative_time.png",
                    "modality_attention_per_token.png",
                    "modality_attention_normalized.png",
                    "modality_attention_mass.png",
                    "per_gene/MUTYH/MUTYH_feature_relevance.csv",
                    "per_gene/BRCA1/BRCA1_feature_relevance.csv",
                ]:
                    self.assertTrue((folder / filename).exists(), filename)
                features = pd.read_csv(folder / "selected_features.csv")
                self.assertFalse((folder / "prediction_group_enrichment.png").exists())
                self.assertLessEqual(len(features), 1000)
                gene_table = pd.read_csv(folder / "per_gene/MUTYH/MUTYH_feature_relevance.csv")
                self.assertIn("loo_ci95_low", gene_table)
                self.assertIn("difference_ig_ci95_high", gene_table)
                self.assertTrue((gene_table.attention_n_patients <= 8).all())
                memberships = pd.read_csv(folder / "gene_membership.csv")
                carrier_rows = pd.read_parquet(folder / "per_gene/MUTYH/loo_patient_tokens.parquet")
                self.assertTrue(set(carrier_rows.subject_id) <= set(memberships.loc[memberships.MUTYH == 1, "subject_id"]))
                modalities = pd.read_csv(folder / "modality_attention_patients.csv")
                np.testing.assert_allclose(modalities.groupby("subject_id").attention_mass.sum(), 1, atol=1e-6)
                empty_gene = json.loads((folder / "per_gene/BRCA1/gene_summary.json").read_text())
                self.assertEqual(empty_gene["status"], "no_carriers_in_analyzed_sample")
                loo = pd.read_parquet(folder / "loo_patient_tokens.parquet")
                self.assertEqual(len(loo), int(features.patient_count.sum()))
                self.assertFalse(loo.duplicated(["subject_id", "medrep_row"]).any())
                ig = pd.read_parquet(folder / "ig_occurrences.parquet")
                diagnostics = pd.read_csv(folder / "ig_completeness.csv")
                self.assertEqual(len(diagnostics), 8)
                self.assertTrue(np.isfinite(diagnostics.completeness_delta).all())
                self.assertEqual(
                    len(pd.read_csv(folder / "feature_relevance_comparison.csv")), len(features)
                )
                if period == "pre_malignancy" and cohort == "cancer":
                    self.assertNotIn(2, features.medrep_row.tolist())
                    self.assertNotIn(4, features.medrep_row.tolist())
                    temporal = pd.read_csv(folder / "attention_by_relative_time.csv")
                    self.assertTrue((temporal.relative_time_bin_days < 0).all())
        self.assertEqual(len(pd.read_csv(output / "analysis_runs.csv")), 4)
        catalogue = pd.read_csv(output / "plot_data_index.csv")
        self.assertEqual(len(catalogue), len(list(output.rglob("*.png"))))
        self.assertTrue(catalogue.figure.str.contains("per_gene/MUTYH/ig_over_ehr_position.png").any())
        full = pd.read_csv(output / "full_history/cancer/analyzed_patients.csv")
        pre = pd.read_csv(output / "pre_malignancy/cancer/analyzed_patients.csv")
        self.assertEqual(full.subject_id.tolist(), pre.subject_id.tolist())
        predictions = pd.read_csv(output / "baseline_prediction_comparison.csv")
        self.assertEqual(len(predictions), 16)
        args.resume = True
        with patch.object(runner, "run_group", side_effect=AssertionError("Completed group reran")):
            runner.run_suite(args)
        # Retain only synthetic plot copies for visual QA when explicitly requested by the test harness.
        destination = os.environ.get("INTERPRETABILITY_QA_DIR")
        if destination:
            import shutil

            target = Path(destination)
            target.mkdir(parents=True, exist_ok=True)
            for p in (output / "full_history/cancer").glob("*.png"):
                shutil.copy2(p, target / p.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
