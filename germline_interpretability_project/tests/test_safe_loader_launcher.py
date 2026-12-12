"""Verify recovery preserves run identity while bypassing worker IPC."""

from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch
import contextlib
import io
import json
import os
import subprocess
import sys
import unittest

from germline_ablation.config import Settings
import run_all_models_no_workers as launcher


class SafeLoaderLauncherChecks(unittest.TestCase):
    def fake_modules(self):
        engine = ModuleType("germline_ablation.training.engine")
        engine.make_loader = Mock()
        runner = ModuleType("germline_ablation.runner")
        runner.train_experiment = Mock()
        runner.run_suite = Mock()
        return engine, runner

    def test_train_and_evaluation_use_zero_workers_without_changing_run_identity(self):
        engine, runner = self.fake_modules()
        original_loader, original_train = engine.make_loader, runner.train_experiment
        cfg = Settings(workers=2, seed=76, train_batch_size=7, eval_batch_size=5)
        config = {"run_signature": "existing-run", "settings": asdict(cfg)}
        dataset, collator = object(), object()
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "model"

            def run_suite(args):
                self.assertTrue(args.resume)
                self.assertEqual(args.workers, 2)
                self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")
                for training in (True, False):
                    engine.make_loader(dataset, cfg, collator, training=training)
                runner.train_experiment(
                    "experiment", cfg, "cohort", "cache", "tokenizers", "lookup",
                    "device", folder, config,
                )

            runner.run_suite.side_effect = run_suite
            with patch.dict(sys.modules, {engine.__name__: engine, runner.__name__: runner}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launcher.main(["--resume", "--output-dir", directory]), 0)
            self.assertEqual(cfg.workers, 2)
            self.assertEqual(config["settings"]["workers"], 2)
            self.assertEqual(original_loader.call_count, 2)
            for call, training in zip(original_loader.call_args_list, (True, False)):
                actual_dataset, actual_cfg, actual_collator, actual_training = call.args
                self.assertIs(actual_dataset, dataset)
                self.assertIs(actual_collator, collator)
                self.assertEqual(actual_training, training)
                self.assertEqual(asdict(actual_cfg), {**asdict(cfg), "workers": 0})
            original_train.assert_called_once()
            self.assertIs(original_train.call_args.args[1], cfg)
            self.assertIs(original_train.call_args.args[-1], config)
            metadata = json.loads((folder / "data_loader_runtime.json").read_text())
            self.assertEqual(metadata["requested_workers_in_config"], 2)
            self.assertEqual(metadata["effective_num_workers"], 0)
            self.assertIsNone(metadata["effective_prefetch_factor"])
            self.assertEqual(metadata["run_signature"], "existing-run")
        self.assertIs(engine.make_loader, original_loader)
        self.assertIs(runner.train_experiment, original_train)

    def test_functions_and_environment_are_restored_after_failure(self):
        engine, runner = self.fake_modules()
        original_loader, original_train = engine.make_loader, runner.train_experiment
        runner.run_suite.side_effect = RuntimeError("original compatibility check failed")
        with patch.dict(sys.modules, {engine.__name__: engine, runner.__name__: runner}), patch.dict(os.environ, {"TOKENIZERS_PARALLELISM": "true"}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "original compatibility check failed"):
                launcher.main([])
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "true")
        self.assertIs(engine.make_loader, original_loader)
        self.assertIs(runner.train_experiment, original_train)

    def test_help_and_experiment_list_do_not_require_model_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        for option in ("--help", "--list-experiments"):
            result = subprocess.run(
                [sys.executable, "-S", "run_all_models_no_workers.py", option],
                cwd=root, text=True, capture_output=True, check=True,
            )
            if option == "--list-experiments":
                self.assertEqual(len(result.stdout.splitlines()), 18)
            else:
                self.assertIn("--resume", result.stdout)

    @unittest.skipUnless(find_spec("torch") is not None, "PyTorch is unavailable here")
    def test_real_dataloader_can_iterate_without_worker_processes(self):
        from germline_ablation.training.loaders import make_loader
        cfg = Settings(workers=0, train_batch_size=3, eval_batch_size=4)
        for training, expected_batch in ((True, 3), (False, 4)):
            loader = make_loader(list(range(7)), cfg, list, training)
            self.assertEqual(loader.num_workers, 0)
            batches = list(loader)
            self.assertEqual(len(batches[0]), expected_batch)
            self.assertEqual(sorted(value for batch in batches for value in batch), list(range(7)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
