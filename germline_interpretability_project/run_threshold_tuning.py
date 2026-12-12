#!/usr/bin/env python3
"""Tune a validation F1 threshold for each trained baseline and score its test sets.

Place this beside run_all_models.py. Point --training-output-dir at the
standard training root or at its high_penetrance subfolder. This uses the saved
best checkpoints, training token cache, and test predictions. No retraining.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import json
from math import exp
from pathlib import Path
import sqlite3
from types import SimpleNamespace


COHORTS = ("cancer", "non_cancer")


def sigmoid(logit):
    e = exp(-abs(logit))
    return 1 / (1 + e) if logit >= 0 else e / (1 + e)


def select_threshold(labels, logits):
    """Find the exact best F1 rule score >= threshold; break ties upward."""
    import numpy as np

    labels, logits = np.asarray(labels), np.asarray(logits, dtype=float)
    if labels.ndim != 1 or labels.shape != logits.shape or not np.isfinite(logits).all():
        raise ValueError("Validation needs one finite logit per patient.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("The threshold-tuning validation cohort must contain both classes.")
    order = np.argsort(-logits, kind="stable")
    scores = logits[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    # 2TP+FP+FN = number predicted positive + number of actual positives.
    f1 = 2 * tp / (ends + 1 + labels.sum())
    return float(scores[ends[np.argmax(f1)]])


def threshold_metrics(labels, predicted):
    import numpy as np

    positive, predicted = np.asarray(labels, dtype=bool), np.asarray(predicted, dtype=bool)
    tp = int(np.count_nonzero(positive & predicted))
    fp = int(np.count_nonzero(~positive & predicted))
    fn = int(np.count_nonzero(positive & ~predicted))
    tn = int(np.count_nonzero(~positive & ~predicted))

    def ratio(a, b):
        return a / b if b else None

    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
        "n_patients": tp + fp + fn + tn,
        "n_positive": tp + fn,
        "n_predicted_positive": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def read_validation_cohort(cfg, frame, target_indices):
    import numpy as np
    import pandas as pd
    from germline_ablation.data.labels import make_gene_label

    labels = dict(zip(frame.subject_id.astype(int), frame.label.astype(int)))
    entries = pd.read_csv(cfg.entries_path, usecols=["s", "gene_symbols", "label"])
    entries = entries[entries.s.isin(labels)].copy()
    if entries.s.duplicated().any() or set(entries.s) != set(labels):
        raise ValueError("Entries table does not match the saved validation patient IDs.")
    empty = entries.gene_symbols.fillna("").astype(str).str.strip().isin(["", "[]"])
    entries.loc[empty, "label"] = None
    vectors = {int(row.s): make_gene_label(row.label) for row in entries.itertuples(index=False)}
    for subject, vector in vectors.items():
        if not np.isin(vector, [0, 1]).all() or bool(vector[target_indices].any()) != labels[subject]:
            raise ValueError("Entries table target labels disagree with saved validation labels.")
    return SimpleNamespace(labels=labels, gene_labels=vectors)


def validation_logits(folder, experiment, cfg, config, cache_root, ids, cohort, device):
    import numpy as np
    import torch
    from germline_ablation.data.cache import TokenCache
    from germline_ablation.data.collators import BatchCollator
    from germline_ablation.data.datasets import CachedPatientDataset
    from germline_ablation.models.checkpoints import load_trained_model
    from germline_ablation.training.loaders import make_loader
    from germline_ablation.utils.serialization import digest

    key = digest({
        "cohort": config["cohort_signature"],
        "max_events": cfg.max_events,
        "max_ehr_tokens": cfg.max_ehr_tokens,
        "max_survey_tokens": cfg.max_survey_tokens,
        "ehr_tokenizer": cfg.ehr_model,
        "survey_tokenizer": cfg.survey_model,
    })
    cache = cache_root / key / "tokens.sqlite"
    if not cache.is_file():
        raise FileNotFoundError(
            f"Training token cache not found: {cache}. Keep _token_cache from the "
            "training run or pass its location with --token-cache-dir."
        )
    with closing(sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True)) as conn:
        cached_survey = {row[0] for row in conn.execute("SELECT subject_id FROM surveys")}
        cached_ehr = {row[0] for row in conn.execute(
            "SELECT subject_id FROM ehr WHERE record_key=?", (TokenCache.record_key(experiment),)
        )}
    missing = set(ids) - (cached_survey & cached_ehr)
    if missing:
        raise ValueError(f"{experiment.period}: cache lacks {len(missing)} validation patients.")

    model, tokenizers, _ = load_trained_model(folder)
    # Training uses mixed parameter dtypes, not a whole-model cast.
    dtype = config.get("runtime", {}).get("backbone_dtype", "float32")
    if dtype == "bfloat16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("Saved backbones use bfloat16; select a GPU with BF16 support.")
        for backbone in model.backbones():
            backbone.to(dtype=torch.bfloat16)
    elif dtype != "float32":
        raise ValueError(f"Unsupported saved backbone dtype: {dtype}")
    model = model.to(device).eval()
    loader = make_loader(
        CachedPatientDataset(cache, experiment, ids, cohort), cfg,
        BatchCollator(tokenizers["ehr"].pad_token_id, tokenizers["survey"].pad_token_id,
                      cfg.medrep_paths()["embeddings_path"]),
        training=False,
    )
    scored, logits = [], []
    with torch.inference_mode():
        for i, batch in enumerate(loader, 1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()
                      if k not in {"subject_ids", "labels", "gene_labels"}}
            logits.append(model(**inputs)["logits"].float().cpu().numpy())
            scored.extend(batch["subject_ids"].tolist())
            if i % 100 == 0 or i == len(loader):
                print(f"  Scored {len(scored):,}/{len(ids):,} validation patients", flush=True)
    if scored != list(ids):
        raise RuntimeError("Validation inference did not preserve the saved patient order.")
    return np.concatenate(logits)


def read_test_predictions(saved, group, frame, genes, target_indices):
    import numpy as np

    ids, labels, logits, vectors = (
        saved[f"{group}_test_{field}"]
        for field in ("subject_ids", "labels", "logits", "gene_labels")
    )
    n = len(frame)
    if (
        ids.shape != (n,) or labels.shape != (n,) or logits.shape != (n,)
        or vectors.shape != (n, len(genes)) or not np.isfinite(logits).all()
        or not np.isin(vectors, [0, 1]).all()
    ):
        raise ValueError(f"{group}: invalid saved test predictions or gene vectors.")
    order = np.argsort(ids)
    if not (
        np.array_equal(ids[order], frame.subject_id.to_numpy())
        and np.array_equal(labels[order], frame.label.to_numpy())
        and np.array_equal(vectors[:, target_indices].any(axis=1), labels)
    ):
        raise ValueError(f"{group}: saved test predictions disagree with the saved split or target.")
    return labels, logits, vectors


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: TRAINING_OUTPUT_DIR/threshold_tuning")
    parser.add_argument("--token-cache-dir", type=Path, help="Override the original _token_cache location.")
    parser.add_argument("--threshold-cohort", choices=COHORTS, default="cancer",
                        help="Validation cohort used to choose one threshold per model (default: cancer).")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--batch-size", type=int, help="Default: saved evaluation batch size.")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args(argv)
    if args.workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--workers must be nonnegative and --batch-size must be positive.")
    return args


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import pandas as pd
    import torch
    from germline_ablation.config import Settings, build_experiments
    from germline_ablation.config.constants import GENE_NAMES
    from germline_ablation.utils.device import resolve_device

    root = args.training_output_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else root / "threshold_tuning"
    cache = args.token_cache_dir.expanduser().resolve() if args.token_cache_dir else root / "_token_cache"
    split = pd.read_csv(root / "split_assignments.csv", usecols=["subject_id", "cohort", "split", "label"])
    if split.subject_id.isna().any() or split.subject_id.duplicated().any() or not split.label.isin([0, 1]).all():
        raise ValueError("Saved splits must contain unique patients with binary labels.")

    def get_fold(group, name):
        part = split[(split.cohort == group) & (split.split == name)].sort_values("subject_id")
        if part.empty:
            raise ValueError(f"No saved patients in {group}/{name}.")
        return part

    val = get_fold(args.threshold_cohort, "validation")
    tests = {group: get_fold(group, "test") for group in COHORTS}
    if val.label.nunique() != 2:
        raise ValueError(f"Cannot tune F1: {args.threshold_cohort} validation needs both classes.")
    metadata = json.loads((root / "cohort_metadata.json").read_text())
    experiments = [exp for exp in build_experiments() if exp.name.startswith("baseline__")]
    configs = []
    for experiment in experiments:
        folder = root / experiment.experiment_id
        config = json.loads((folder / "config.json").read_text())
        completed = json.loads((folder / "completed.json").read_text())
        if (
            not config.get("run_signature")
            or config["run_signature"] != completed.get("run_signature")
            or config.get("cohort_signature") != metadata["signature"]
            or config.get("target") != metadata.get("target")
        ):
            raise ValueError(f"{folder}: checkpoint, target, and cohort metadata do not match.")
        if config["genes"] != list(GENE_NAMES):
            raise ValueError(f"{folder}: saved label-vector gene order differs from constants.py.")
        if config["experiment"] != {**asdict(experiment), "tables": list(experiment.tables)}:
            raise ValueError(f"{folder}: saved configuration is not the expected baseline.")
        for name in ("best_model.pt", "predictions.npz"):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        configs.append((folder, experiment, config, completed.get("selected_epoch")))

    target = metadata.get("target")
    panel = target["effective_genes"] if target is not None else list(GENE_NAMES)
    if not panel or len(set(panel)) != len(panel) or not set(panel).issubset(GENE_NAMES):
        raise ValueError("Invalid effective target panel in the saved cohort metadata.")
    target_indices = [GENE_NAMES.index(gene) for gene in panel]
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    thresholds, overall, per_gene = [], [], []
    for folder, experiment, config, epoch in configs:
        cfg = Settings(**config["settings"])
        cfg = replace(cfg, workers=args.workers, eval_batch_size=args.batch_size or cfg.eval_batch_size)
        print(f"{experiment.period}: scoring {args.threshold_cohort} validation split", flush=True)
        validation = read_validation_cohort(cfg, val, target_indices)
        scores = validation_logits(folder, experiment, cfg, config, cache,
                                   val.subject_id.astype(int).tolist(), validation, device)
        y_val = val.label.to_numpy()
        threshold = select_threshold(y_val, scores)
        validation_metrics = threshold_metrics(y_val, scores >= threshold)
        details = {
            "model": experiment.period, "target": target["name"] if target else "full_panel",
            "validation_cohort": args.threshold_cohort,
            "threshold_logit": threshold, "threshold_probability": sigmoid(threshold),
        }
        thresholds.append({**details, **validation_metrics,
                           "checkpoint": "best_model.pt", "selected_epoch": epoch})
        print(f"  Threshold {sigmoid(threshold):.6f}; validation F1 {validation_metrics['f1']:.4f}",
              flush=True)
        # Open the test scores only once the threshold has been selected.
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            for group, frame in tests.items():
                labels, logits, vectors = read_test_predictions(saved, group, frame, GENE_NAMES, target_indices)
                predicted = logits >= threshold
                row = {**details, "test_cohort": group}
                overall.append({**row, **threshold_metrics(labels, predicted)})
                for gene, index in zip(panel, target_indices):
                    carriers = vectors[:, index] == 1
                    keep = carriers | (labels == 0)
                    per_gene.append({**row, "gene": gene, **threshold_metrics(carriers[keep], predicted[keep])})

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("validation_thresholds.csv", thresholds),
        ("test_metrics.csv", overall),
        ("per_gene_test_metrics.csv", per_gene),
    ):
        pd.DataFrame(rows).to_csv(output / name, index=False)
    print(f"Threshold tuning results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
