"""Single-command interface; --help does not import model or data dependencies."""

import argparse
import os
from .config import AnalysisSettings, METHODS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run all interpretability analyses on the full-history and pre-malignancy baseline models."
    )
    parser.add_argument(
        "--training-output-dir",
        default=os.environ.get(
            "OUTPUT_DIR", "/home/jupyter/germline_ablation_18_models_conditions_drugs_baseline"
        ),
    )
    parser.add_argument("--full-model-dir")
    parser.add_argument("--pre-model-dir")
    parser.add_argument(
        "--output-dir", help="Default: TRAINING_OUTPUT_DIR/interpretability_baselines_genes_ci"
    )
    parser.add_argument(
        "--checkpoint", choices=["best_model.pt", "last_model.pt"], default="best_model.pt"
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument(
        "--cohorts", nargs="+", choices=["cancer", "non_cancer"], default=["cancer", "non_cancer"]
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--genes", nargs="+", default=[], help="Optional gene subset; default: every saved model gene.")
    for name, value in [
        ("sample-size", 1000),
        ("top-k", 1000),
        ("plot-top", 20),
        ("consensus-top", 50),
        ("seed", 42),
        ("batch-size", 8),
        ("loo-batch-size", 8),
        ("ig-steps", 64),
        ("ig-batch-size", 4),
        ("clusters", 4),
        ("pca-components", 50),
        ("tsne-iterations", 1000),
        ("time-bin-days", 30),
        ("bootstrap-repetitions", 2000),
    ]:
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--prediction-threshold", type=float, default=0.5)
    parser.add_argument("--ig-atol", type=float, default=0.001)
    parser.add_argument("--ig-rtol", type=float, default=0.05)
    parser.add_argument(
        "--representation",
        choices=["backbone_mean", "backbone_cls", "pooled"],
        default="backbone_mean",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    for name in [
        "meds-database",
        "survey-path",
        "entries-path",
        "medrep-dir",
        "concept-path",
        "index-path",
        "embeddings-path",
    ]:
        parser.add_argument(
            "--" + name,
            help="Optional data location override; model architecture and saved splits remain fixed.",
        )
    args = parser.parse_args(argv)
    if "feature_consensus" in args.methods and not {"attention", "loo", "ig"}.issubset(args.methods):
        parser.error("feature_consensus requires attention, loo and ig in --methods")
    return args


def main(argv=None):
    args = parse_args(argv)
    from .runner import run_suite

    run_suite(args)
    return 0
