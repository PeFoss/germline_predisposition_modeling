#!/usr/bin/env python3
"""Train the full-history and pre-malignancy baselines on a restricted gene panel.

Place beside run_all_models.py and run, for example:
    python run_high_penetrance_models.py --device cuda:0 --output-dir /path/to/saved_models

Outputs go in saved_models/high_penetrance, using the standard baseline
folder names, checkpoint format, and training schedule.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from germline_ablation.config import Settings, build_experiments
from germline_ablation.config.constants import GENE_NAMES


REQUESTED_GENES = (
    "APC", "BRCA1", "BRCA2", "CDH1", "EPCAM", "MLH1",
    "MSH2", "MSH6", "PMS2", "TP53",
)
REQUESTED_GENES = (
    "BRCA1","BRCA2",
)
TARGET_INDICES = tuple(i for i, gene in enumerate(GENE_NAMES) if gene in REQUESTED_GENES)
TARGET_GENES = tuple(GENE_NAMES[i] for i in TARGET_INDICES)
MISSING_GENES = tuple(gene for gene in REQUESTED_GENES if gene not in GENE_NAMES)


def target_definition():
    return {
        "name": "high_penetrance",
        # "paper_doi": "10.1200/JCO.22.00120",
        "requested_genes": list(REQUESTED_GENES),
        "effective_genes": list(TARGET_GENES),
        "unavailable_genes": list(MISSING_GENES),
        "source_gene_indices_zero_based": dict(zip(TARGET_GENES, TARGET_INDICES)),
        "positive_rule": "Any effective target gene has a 1 in the input gene-label vector.",
        "negative_rule": "All effective target flags are 0; non-target-only carriers are negative.",
        # "mutyh_rule": (
        #     "Use the binary MUTYH flag; zygosity is unavailable. "
        #     "The PREMMplus paper used biallelic MUTYH only."
        # ),
        "per_gene_controls": "Patients negative for every effective target gene.",
        "split_rule": "Reuse the standard full-panel eligibility and split algorithm before relabeling.",
    }


def baseline_experiments():
    return [experiment for experiment in build_experiments() if experiment.name.startswith("baseline__")]


def target_output_dir(output_dir):
    path = Path(output_dir).expanduser()
    return (path if path.name == "high_penetrance" else path / "high_penetrance").resolve()


def load_target_cohort(cfg, database, root, *, load_original):
    """Keep the baseline partitions and original gene vectors; change the binary target."""
    import pandas as pd
    from germline_ablation.utils.serialization import digest, write_json

    if not TARGET_INDICES:
        raise ValueError("None of the requested target genes is in constants.GENE_NAMES.")
    with TemporaryDirectory(prefix=".original_splits_", dir=root) as temporary:
        base = Path(temporary)
        cohort = load_original(cfg, database, base)
        split_frame = pd.read_csv(base / "split_assignments.csv", keep_default_na=False)
        gene_counts = pd.read_csv(base / "split_gene_counts.csv")
        metadata = json.loads((base / "cohort_metadata.json").read_text())

    labels = {
        subject: float(any(vector[index] == 1 for index in TARGET_INDICES))
        for subject, vector in cohort.gene_labels.items()
    }
    split_frame["label"] = split_frame.subject_id.map(labels).astype(int)
    summary = split_frame.groupby(["cohort", "split"], sort=False).label.agg(["size", "sum"])
    for (group, split), row in summary.iterrows():
        n, n_pos = int(row["size"]), int(row["sum"])
        print(f"Target {group} {split}: n={n:,}, positives={n_pos:,}, prevalence={n_pos / n:.6f}",
              flush=True)
        if group == "cancer" and split in {"train", "validation"} and n_pos in {0, n}:
            raise ValueError(f"Cancer {split} needs both target classes; found {n_pos:,}/{n:,} positives.")

    definition = target_definition()
    assignments = split_frame.to_csv(index=False)
    signature = digest({
        "original_cohort_signature": cohort.signature,
        "target": definition,
        "target_split_assignments": assignments,
        "entrypoint_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    metadata_path = root / "cohort_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()).get("signature") != signature:
        raise ValueError("Existing target or cohort differs; choose a new --output-dir.")

    (root / "split_assignments.csv").write_text(assignments)
    gene_counts[gene_counts.gene.isin(TARGET_GENES)].to_csv(root / "split_gene_counts.csv", index=False)
    write_json(root / "target_definition.json", definition)
    write_json(metadata_path, {
        **metadata,
        "signature": signature,
        "original_cohort_signature": cohort.signature,
        "target": definition,
    })
    return replace(cohort, labels=labels, signature=signature)


def compute_target_metrics(labels, logits, genes):
    """Use the standard metric formulas for the panel and its individual genes."""
    import numpy as np
    from germline_ablation.evaluation.metrics import binary_metrics

    metrics = binary_metrics(labels, logits)
    controls = np.asarray(labels) == 0
    metrics["per_gene"] = {}
    for index, gene in zip(TARGET_INDICES, TARGET_GENES):
        carriers = genes[:, index] == 1
        comparison = carriers | controls
        metrics["per_gene"][gene] = binary_metrics(carriers[comparison].astype(int), logits[comparison])
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-dir", default=Settings.output_dir,
                        help="Training output parent; results go in its high_penetrance folder.")
    parser.add_argument("--device", default="auto", help="Training device: auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--list-experiments", action="store_true", help="Print the two experiment IDs.")
    parser.add_argument("--experiment", action="append", default=[], help="Exact experiment ID; repeat if needed.")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed runs.")
    parser.add_argument("--epochs", type=int, default=Settings.epochs, help="Total epochs including frozen epochs.")
    parser.add_argument("--frozen-epochs", type=int, default=Settings.frozen_epochs, help="Initial frozen epochs.")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers.")
    for field in ("train_batch_size", "eval_batch_size", "seed"):
        parser.add_argument("--" + field.replace("_", "-"), type=int, default=getattr(Settings, field))
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    experiments = baseline_experiments()
    if len(experiments) != 2 or {e.period for e in experiments} != {"full_history", "pre_malignancy"}:
        raise RuntimeError("Expected the project's two baseline experiment configurations.")
    if args.list_experiments:
        for experiment in experiments:
            print(experiment.experiment_id)
        return 0

    root = target_output_dir(args.output_dir)
    args.output_dir = str(root)
    metadata_path = root / "cohort_metadata.json"
    if metadata_path.exists() and not json.loads(metadata_path.read_text()).get("target"):
        raise ValueError(f"{root} already holds standard ablation outputs; choose another --output-dir.")

    from germline_ablation import runner
    from germline_ablation.evaluation import loop

    print(f"High-penetrance baseline outputs: {root}", flush=True)
    print(f"Target genes ({len(TARGET_GENES)}): {', '.join(TARGET_GENES)}", flush=True)
    if MISSING_GENES:
        print(f"No label columns for {', '.join(MISSING_GENES)}; those genes are unavailable.", flush=True)
    if "MUTYH" in TARGET_GENES:
        print(target_definition()["mutyh_rule"], flush=True)

    original_train = runner.train_experiment

    def train_with_target_metadata(experiment, cfg, cohort, cache, tokenizers, lookup, device, folder, run_config):
        # The target definition is already included in the cohort signature, so
        # normal checkpoint, comparison, and --resume compatibility checks apply.
        return original_train(
            experiment, cfg, cohort, cache, tokenizers, lookup, device, folder,
            {**run_config, "target": target_definition()},
        )

    # Scope the adaptation to this invocation; the standard suite's sources and
    # its existing output fingerprints are unaffected by installing this script.
    with (
        patch.object(runner, "build_experiments", baseline_experiments),
        patch.object(runner, "load_cohort", partial(load_target_cohort, load_original=runner.load_cohort)),
        patch.object(runner, "train_experiment", train_with_target_metadata),
        patch.object(loop, "compute_metrics", compute_target_metrics),
    ):
        runner.run_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
