"""Coverage, plotting, one-class, empty-output, and CLI edge cases."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess
import sys
import unittest
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from germline_interpretability.config import AnalysisSettings
from germline_interpretability.data.loading import read_holdouts
from germline_interpretability.analyses.enrichment import token_enrichment
from germline_interpretability.analyses.embeddings import discover_clusters
from germline_interpretability.reporting.plots import plot_attention, plot_signed_values
from germline_interpretability.utils.io import ObservationWriter


class EdgeChecks(unittest.TestCase):
    def test_cli_help_without_training_dependencies(self):
        entry = Path(__file__).resolve().parents[1] / "run_all_interpretability.py"
        result = subprocess.run(
            [sys.executable, "-S", str(entry), "--help"], capture_output=True, text=True, check=True
        )
        self.assertIn("--training-output-dir", result.stdout)
        self.assertIn("--ig-steps", result.stdout)

    def test_cohort_selection_order_does_not_change_the_patient_sample(self):
        with TemporaryDirectory() as directory:
            frame = pd.DataFrame(
                [
                    {
                        "subject_id": i,
                        "cohort": "cancer" if i < 20 else "non_cancer",
                        "split": "validation",
                        "label": i % 2,
                        "first_malignancy_date": "2020-01-02" if i < 20 else "",
                    }
                    for i in range(40)
                ]
            )
            path = Path(directory) / "splits.csv"
            frame.to_csv(path, index=False)
            together = read_holdouts(path, ["cancer", "non_cancer"], "validation", 5, 42)
            alone = read_holdouts(path, ["non_cancer"], "validation", 5, 42)
            self.assertEqual(
                together["non_cancer"].subject_id.tolist(), alone["non_cancer"].subject_id.tolist()
            )

    def test_one_class_and_constant_representations_are_explicit(self):
        frame = token_enrichment(np.ones((5, 2), dtype=bool), [1, 2], np.ones(5, dtype=int), [1])
        self.assertTrue(frame.q_value.isna().all())
        self.assertFalse(frame.testable.any())
        _, metadata, _ = discover_clusters(np.ones((8, 768)), AnalysisSettings())
        self.assertEqual(metadata["status"], "insufficient_or_constant_representations")
        values = np.arange(1, 9)[:, None] * np.ones((8, 768))
        _, metadata, _ = discover_clusters(values, AnalysisSettings())
        self.assertEqual(metadata["status"], "constant_after_normalization")

    def test_streaming_observations_keep_every_value_and_empty_schema(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "observations.parquet"
            with ObservationWriter(
                path, ["subject_id", "medrep_row", "value"], flush_every=2
            ) as writer:
                writer.add([(1, 2, 3.0), (1, 3, 4.0)])
                writer.add([(2, 2, 5.0)])
            frame = pd.read_parquet(path)
            self.assertEqual(len(frame), 3)
            self.assertEqual(frame.value.tolist(), [3.0, 4.0, 5.0])
            empty = Path(directory) / "empty.parquet"
            with ObservationWriter(empty, ["subject_id", "medrep_row", "value"]):
                pass
            self.assertEqual(
                pd.read_parquet(empty).columns.tolist(), ["subject_id", "medrep_row", "value"]
            )

    def test_requested_plot_counts_and_all_observation_overlays(self):
        settings = AnalysisSettings(plot_top=20)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            table = pd.DataFrame(
                {
                    "medrep_row": np.arange(50),
                    "concept_name": [f"Clinical concept {i}" for i in range(50)],
                    "attention_mean": np.linspace(1.1, 2.0, 50),
                    "loo_mean": np.r_[np.arange(1, 26) / 100, -np.arange(1, 26) / 100],
                }
            )
            observations = pd.DataFrame(
                [
                    {
                        "medrep_row": int(r.medrep_row),
                        "subject_id": j,
                        "attention_over_uniform": r.attention_mean + j * 0.01,
                        "logit_delta": r.loo_mean + j * 0.001,
                    }
                    for r in table.itertuples(index=False)
                    for j in range(7)
                ]
            )
            path = folder / "observations.parquet"
            observations.to_parquet(path, index=False)
            original = Axes.scatter
            counts = []
            ticks = []
            set_ticks = Axes.set_xticks

            def spy(self, x, y, *args, **kw):
                counts.append(len(np.atleast_1d(x)))
                return original(self, x, y, *args, **kw)

            def spy_ticks(self, positions, *args, **kw):
                ticks.append(len(positions))
                return set_ticks(self, positions, *args, **kw)

            with patch.object(Axes, "scatter", new=spy), patch.object(
                Axes, "set_xticks", new=spy_ticks
            ):
                plot_attention(table, path, folder, settings, "Synthetic coverage check")
            self.assertEqual(sum(counts), 3 * 20 * 7)
            self.assertEqual(ticks, [20, 20])
            counts.clear()
            with patch.object(Axes, "scatter", new=spy):
                plot_signed_values(
                    table,
                    "loo_mean",
                    folder / "loo.png",
                    "Synthetic signed coverage",
                    "Delta",
                    settings,
                    path,
                    "logit_delta",
                )
            self.assertEqual(sum(counts), 2 * 40 * 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
