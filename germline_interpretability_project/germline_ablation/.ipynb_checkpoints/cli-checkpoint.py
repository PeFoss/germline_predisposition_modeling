"""Run all 18 germline experiments with one Python command."""

from __future__ import annotations

import argparse
from .config import Settings, build_experiments


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="Print the 18 runs in training order without loading data or models.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching completed runs; restart incomplete runs.",
    )
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="Optional exact experiment_id (repeat to select several).",
    )
    parser.add_argument("--output-dir", default=Settings.output_dir)
    parser.add_argument(
        "--epochs", type=int, default=Settings.epochs,
        help=f"Total epochs per model, including frozen epochs (default: {Settings.epochs}).",
    )
    parser.add_argument(
        "--frozen-epochs", type=int, default=Settings.frozen_epochs,
        help=f"Initial epochs with the backbones frozen (default: {Settings.frozen_epochs}).",
    )
    for field in ("train_batch_size", "eval_batch_size", "workers", "seed"):
        parser.add_argument("--" + field.replace("_", "-"), type=int, default=getattr(Settings, field))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list_experiments:
        for experiment in build_experiments():
            print(experiment.experiment_id)
        return 0
    # Keep --help and --list-experiments usable without training dependencies.
    from .runner import run_suite

    run_suite(args)
    return 0
