#!/usr/bin/env python3
"""Run/resume the suite without DataLoader multiprocessing shared-memory transfers.

Place beside run_all_models.py and keep the original training arguments:
    python run_all_models_no_workers.py --resume --device cuda:0 --output-dir /existing/output

The saved requested worker count stays unchanged for compatibility checks. The
effective zero-worker override is recorded separately for each model being run.
This launcher is outside the training package/source fingerprint, so installing
it alone does not invalidate existing completed models or token caches.
"""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
import json
import os

from germline_ablation.cli import main as ordinary_main, parse_args


def main(argv=None):
    args = parse_args(argv)
    if args.list_experiments:
        return ordinary_main(argv)

    previous_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    engine = runner = original_loader = original_train = None
    try:
        engine = import_module("germline_ablation.training.engine")
        runner = import_module("germline_ablation.runner")
        original_loader = engine.make_loader
        original_train = runner.train_experiment

        def make_main_process_loader(dataset, cfg, collator, training):
            return original_loader(dataset, replace(cfg, workers=0), collator, training)

        def train_with_override(
            experiment, cfg, cohort, cache, tokenizers, lookup, device, folder, run_config
        ):
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "data_loader_runtime.json").write_text(
                json.dumps(
                    {
                        "entrypoint": Path(__file__).name,
                        "requested_workers_in_config": cfg.workers,
                        "effective_num_workers": 0,
                        "effective_prefetch_factor": None,
                        "tokenizers_parallelism": "false",
                        "run_signature": run_config["run_signature"],
                        "reason": "Avoid multiprocessing shared-memory allocation failures.",
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            return original_train(
                experiment, cfg, cohort, cache, tokenizers, lookup, device, folder, run_config
            )

        engine.make_loader = make_main_process_loader
        runner.train_experiment = train_with_override
        print(
            "DataLoader override: num_workers=0 for training and evaluation; "
            "requested settings retained for resume compatibility.",
            flush=True,
        )
        runner.run_suite(args)
        return 0
    finally:
        if engine is not None and original_loader is not None:
            engine.make_loader = original_loader
        if runner is not None and original_train is not None:
            runner.train_experiment = original_train
        if previous_parallelism is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous_parallelism


if __name__ == "__main__":
    raise SystemExit(main())
