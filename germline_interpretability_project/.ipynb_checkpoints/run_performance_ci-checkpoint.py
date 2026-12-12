#!/usr/bin/env python3
"""Add patient-bootstrap performance CIs to saved ablation CSVs, without retraining.

Put beside run_all_models.py. Test scores are read from predictions.npz.
Missing validation scores are obtained once from the best checkpoints and
the original token cache, then saved for reuse. Each input CSV is backed up
before adding columns. Run after training has finished writing its summaries.
Validation point estimates are recomputed from the same scores used for their
CIs; previously recorded values are retained in original_roc_auc/original_pr_auc.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd


METRICS = ("roc_auc", "pr_auc", "pr_auc_lift")
BASELINE = "baseline__conditions_drugs__survey__train_cancer__no_projection"
VALIDATION_PROTOCOL = "separate_cohorts_no_grad_v1"
# The preceding release used this whole-file hash for its per-cohort cache.
# Accept only that known protocol; the older mixed-cohort cache is not reused.
PREVIOUS_VALIDATION_SOURCE = "3f8dc1f4c56ae442f8694b47533af82218852618cef52aa68bae9dae9516375f"


def stable_seed(seed, *parts):
    return int.from_bytes(hashlib.sha256(repr((seed, parts)).encode()).digest()[:8], "little")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def json_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def score_layout(labels, logits):
    labels, logits = np.asarray(labels), np.asarray(logits, dtype=float)
    if labels.ndim != 1 or labels.shape != logits.shape or not np.isfinite(logits).all():
        raise ValueError("Expected one finite score per patient.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary.")
    _, groups = np.unique(-logits, return_inverse=True)  # score groups in descending order
    return groups[labels == 1], groups[labels == 0], len(np.unique(groups))


def count_metrics(positives, negatives):
    """Exact ROC-AUC and non-interpolated average precision, including ties."""
    positives = np.asarray(positives, dtype=float)
    negatives = np.asarray(negatives, dtype=float)
    n_pos, n_neg = positives.sum(), negatives.sum()
    if not n_pos or not n_neg:
        return np.full(3, np.nan)
    tp, fp = positives.cumsum(), negatives.cumsum()
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    auc = np.sum(positives * (n_neg - fp + .5 * negatives)) / (n_pos * n_neg)
    ap = np.sum(positives * precision) / n_pos
    return np.array([auc, ap, ap / (n_pos / (n_pos + n_neg))])


def point_metrics(labels, logits):
    positive, negative, size = score_layout(labels, logits)
    return count_metrics(np.bincount(positive, minlength=size), np.bincount(negative, minlength=size))


def bootstrap_metrics(labels, logits, iterations, seed):
    """Resample positive patients and controls separately; compute all metrics together."""
    positive, negative, size = score_layout(labels, logits)
    n_pos, n_neg = len(positive), len(negative)
    point = point_metrics(labels, logits)
    result = {
        "pr_auc_lift": point[2],
        "ci_n_pos": n_pos,
        "ci_n_controls": n_neg,
        "ci_iterations": iterations,
        "ci_seed": str(seed),
        "ci_point_roc_auc": point[0],
        "ci_point_pr_auc": point[1],
    }
    # A single positive can only ever be redrawn as itself: do not present
    # the resulting control-only variability as a well-supported interval.
    if min(n_pos, n_neg) < 2:
        result["ci_status"] = "missing_class" if not n_pos or not n_neg else "fewer_than_two_in_a_class"
        draws = np.empty((0, 3))
    else:
        rng = np.random.default_rng(seed)
        draws = np.empty((iterations, 3))
        for i in range(iterations):
            p = np.bincount(positive[rng.integers(n_pos, size=n_pos)], minlength=size)
            n = np.bincount(negative[rng.integers(n_neg, size=n_neg)], minlength=size)
            draws[i] = count_metrics(p, n)
        result["ci_status"] = "estimated"
    for j, metric in enumerate(METRICS):
        low, high = np.quantile(draws[:, j], [.025, .975]) if len(draws) else (np.nan, np.nan)
        result[f"{metric}_ci95_low"] = low
        result[f"{metric}_ci95_high"] = high
    return result, draws


def save_draws(path, draws):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(draws, columns=METRICS).rename_axis("replicate").to_csv(
        path, index=True, compression="gzip",
    )


def validate_arrays(arrays, frame, genes, panel):
    arrays = {k: np.asarray(arrays[k]) for k in ("subject_ids", "labels", "logits", "gene_labels")}
    n = len(frame)
    if (
        any(arrays[k].shape != (n,) for k in ("subject_ids", "labels", "logits"))
        or arrays["gene_labels"].shape != (n, len(genes))
        or not np.isfinite(arrays["logits"]).all()
        or not np.isin(arrays["gene_labels"], [0, 1]).all()
    ):
        raise ValueError("Saved predictions have invalid dimensions, scores, or labels.")
    order = np.argsort(arrays["subject_ids"])
    arrays = {k: value[order] for k, value in arrays.items()}
    if (
        not np.array_equal(arrays["subject_ids"], frame.subject_id)
        or not np.array_equal(arrays["labels"], frame.label)
        or not np.array_equal(arrays["gene_labels"][:, panel].any(axis=1), frame.label)
    ):
        raise ValueError("Prediction IDs/labels disagree with the saved splits or target.")
    return arrays


def cache_path(root, config, args):
    # Match the training runner's original cache fingerprint without regenerating splits.
    cfg = config["settings"]
    key = digest({
        "cohort": config["cohort_signature"],
        **{k: cfg[k] for k in ("max_events", "max_ehr_tokens", "max_survey_tokens")},
        "ehr_tokenizer": cfg["ehr_model"],
        "survey_tokenizer": cfg["survey_model"],
    })
    directory = args.token_cache_dir.expanduser().resolve() if args.token_cache_dir else root / "_token_cache"
    path = directory / key / "tokens.sqlite"
    if not path.is_file():
        raise FileNotFoundError(
            f"Original training token cache missing: {path}. Use --splits test to work "
            "only from saved test scores, or pass --token-cache-dir."
        )
    return path


def infer_validation(root, folder, config, frames, panel, destination, args):
    """Evaluate each cohort separately, matching the original training loaders."""
    import torch
    from germline_ablation.config import Settings, Experiment
    from germline_ablation.data.cache import TokenCache
    from germline_ablation.data.collators import BatchCollator
    from germline_ablation.data.datasets import CachedPatientDataset
    from germline_ablation.data.labels import to_float32_array
    from germline_ablation.models.checkpoints import load_trained_model
    from germline_ablation.training.loaders import make_loader
    from germline_ablation.utils.device import resolve_device

    frame = pd.concat(frames.values()).sort_values("subject_id")
    genes = config["genes"]
    cfg = Settings(**config["settings"])
    cfg = replace(cfg, workers=0, eval_batch_size=args.batch_size or cfg.eval_batch_size)
    if args.entries_path:
        cfg = replace(cfg, entries_path=str(args.entries_path.expanduser().resolve()))
    path = cache_path(root, config, args)
    # Avoid imported constants when parsing vectors: config.json is the saved gene order.
    entries = pd.read_csv(cfg.entries_path, usecols=["s", "gene_symbols", "label"])
    entries = entries[entries.s.isin(frame.subject_id)].copy()
    if entries.s.duplicated().any() or set(entries.s) != set(frame.subject_id):
        raise ValueError("Entries table does not match validation subjects.")
    empty = entries.gene_symbols.fillna("").astype(str).str.strip().isin(["", "[]"])
    vectors = {}
    for row, blank in zip(entries.itertuples(index=False), empty):
        value = (np.zeros(len(genes), dtype=np.float32) if blank or pd.isna(row.label)
                 else to_float32_array(row.label).reshape(-1))
        if len(value) != len(genes) or not np.isin(value, [0, 1]).all():
            raise ValueError(f"Invalid gene vector for patient {row.s}.")
        vectors[int(row.s)] = value
    cohort = SimpleNamespace(
        labels=dict(zip(frame.subject_id.astype(int), frame.label.astype(int))), gene_labels=vectors,
    )
    if any(bool(vectors[s][panel].any()) != y for s, y in cohort.labels.items()):
        raise ValueError("Validation target labels differ from the entries table.")
    values = dict(config["experiment"])
    values["tables"] = tuple(values["tables"])
    experiment = Experiment(**values)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        available = set(frame.subject_id)
        if experiment.use_survey:
            available &= {r[0] for r in conn.execute("SELECT subject_id FROM surveys")}
        if experiment.use_ehr:
            available &= {r[0] for r in conn.execute(
                "SELECT subject_id FROM ehr WHERE record_key=?", (TokenCache.record_key(experiment),)
            )}
    if set(frame.subject_id) - available:
        raise ValueError(f"Token cache lacks {len(frame) - len(available)} validation subjects.")
    device = resolve_device(args.device)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model, tokenizers, _ = load_trained_model(folder)
    dtype = config.get("runtime", {}).get("backbone_dtype", "float32")
    if dtype == "bfloat16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("Saved checkpoints require a BF16-capable GPU.")
        for backbone in model.backbones():
            backbone.to(dtype=torch.bfloat16)
    elif dtype != "float32":
        raise ValueError(f"Unsupported saved backbone dtype: {dtype}")
    model = model.to(device).eval()
    paths = cfg.medrep_paths()
    embeddings = str(args.embeddings_path.expanduser().resolve()) if args.embeddings_path else paths["embeddings_path"]
    collator = BatchCollator(
        ehr_pad=tokenizers["ehr"].pad_token_id if experiment.use_ehr else 0,
        survey_pad=tokenizers["survey"].pad_token_id if experiment.use_survey else 0,
        embeddings_path=embeddings if experiment.use_ehr else None,
    )
    result = {}
    for group, part in frames.items():
        part = part.sort_values("subject_id")
        data = CachedPatientDataset(path, experiment, part.subject_id.astype(int).tolist(), cohort)
        loader = make_loader(data, cfg, collator, training=False)
        arrays = {key: [] for key in ("subject_ids", "labels", "logits", "gene_labels")}
        # Training's evaluate() uses no_grad, the original eval batch size,
        # and separate sorted patient loaders for cancer and non-cancer.
        # Combining cohorts changes padding/batches and can perturb BF16 ranks.
        with torch.no_grad():
            for i, batch in enumerate(loader, 1):
                inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()
                          if key not in {"subject_ids", "gene_labels"}}
                arrays["logits"].append(model(**inputs)["logits"].float().cpu().numpy())
                for key in ("subject_ids", "labels", "gene_labels"):
                    arrays[key].append(batch[key].cpu().numpy())
                if i % 100 == 0 or i == len(loader):
                    print(f"  {group} validation forward batches {i:,}/{len(loader):,}", flush=True)
        result[group] = validate_arrays(
            {key: np.concatenate(value) for key, value in arrays.items()}, part, genes, panel,
        )
        del loader, data
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **{
        f"{group}_{key}": value for group, item in result.items() for key, value in item.items()
    })
    del model, collator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def model_predictions(root, folder, config, splits, comparison, audit, args):
    genes = config["genes"]
    selected = config.get("target", {}).get("effective_genes", genes)
    if not selected or len(selected) != len(set(selected)) or not set(selected).issubset(genes):
        raise ValueError("Invalid saved target panel.")
    panel = [genes.index(gene) for gene in selected]
    result = {}
    for split_name in comparison["split"].unique():
        frames = {
            group: splits[(splits.cohort == group) & (splits["split"] == split_name)].sort_values("subject_id")
            for group in comparison[comparison["split"] == split_name].cohort.unique()
        }
        if any(frame.empty for frame in frames.values()):
            raise ValueError("Comparison row refers to an empty saved partition.")
        if split_name == "test":
            with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
                for group, frame in frames.items():
                    arrays = {key: saved[f"{group}_test_{key}"]
                              for key in ("subject_ids", "labels", "logits", "gene_labels")}
                    result[split_name, group] = validate_arrays(arrays, frame, genes, panel)
        elif split_name == "validation":
            destination = audit / "validation_predictions" / folder.relative_to(root) / "predictions.npz"
            checkpoint = folder / "best_model.pt"
            stat = checkpoint.stat()
            identity = {
                "config": config, "checkpoint_stat": [stat.st_size, stat.st_mtime_ns],
                "subjects": {g: f[["subject_id", "label"]].to_dict("list") for g, f in frames.items()},
                "batch_size": args.batch_size,
                "entries_path": str(args.entries_path), "embeddings_path": str(args.embeddings_path),
            }
            signature = digest({**identity, "validation_protocol": VALIDATION_PROTOCOL})
            previous_signature = digest({**identity, "script_sha256": PREVIOUS_VALIDATION_SOURCE})
            marker = destination.with_suffix(".json")
            cached_signature = json.loads(marker.read_text()).get("signature") if marker.exists() else None
            if destination.exists() and cached_signature in {signature, previous_signature}:
                with np.load(destination, allow_pickle=False) as saved:
                    values = {group: validate_arrays(
                        {key: saved[f"{group}_{key}"] for key in ("subject_ids", "labels", "logits", "gene_labels")},
                        frame, genes, panel,
                    ) for group, frame in frames.items()}
                print("  Reusing cached validation predictions.", flush=True)
            else:
                values = infer_validation(root, folder, config, frames, panel, destination, args)
            json_write(marker, {"signature": signature, "validation_protocol": VALIDATION_PROTOCOL})
            result.update({(split_name, group): value for group, value in values.items()})
        else:
            raise ValueError(f"Unsupported comparison split: {split_name}")
    return result, selected


def check_point(row, labels, scores, tolerance, context=""):
    calculated = point_metrics(labels, scores)
    for name, count in (("n_pos", int(np.sum(labels))), ("n_controls", len(labels) - int(np.sum(labels))),
                        ("n_patients", len(labels))):
        if name in row and pd.notna(row[name]) and int(row[name]) != count:
            raise ValueError(f"{context}: point metric {name} disagrees with saved predictions.")
    if row.get("split") == "validation":
        # CIs must describe the same scores as the displayed estimate. Exact
        # in-training validation logits were never saved, so preserve the old
        # summaries and report these explicitly as checkpoint re-evaluation.
        updates = {"ci_prediction_source": "checkpoint_validation_reevaluation"}
        for i, name in enumerate(METRICS[:2]):
            original = row.get("original_" + name, row[name])
            updates["original_" + name] = original
            updates[name] = calculated[i]
            if pd.notna(original) and np.isfinite(calculated[i]) and abs(float(original) - calculated[i]) > tolerance:
                print(f"  {context}: validation {name} re-scored "
                      f"{float(original):.6f} -> {calculated[i]:.6f}; original retained.", flush=True)
        return updates
    for i, name in enumerate(METRICS[:2]):
        if pd.notna(row[name]) and (
            not np.isfinite(calculated[i]) or abs(float(row[name]) - calculated[i]) > tolerance
        ):
            hint = ("Test scores come directly from predictions.npz; verify the CSV and predictions "
                    "belong to the same completed training run.")
            raise ValueError(f"{context}: {name}: CSV={row[name]}, predictions={calculated[i]}; "
                             f"scores do not reproduce the saved metric within --metric-tolerance. {hint}")
    return {"ci_prediction_source": "original_saved_test_predictions"}


def add_columns(frame, index, values):
    for key, value in values.items():
        if key not in frame:
            frame[key] = pd.Series(index=frame.index, dtype="object" if isinstance(value, (str, bool)) else float)
        elif isinstance(value, str) and frame[key].dtype != object:
            frame[key] = frame[key].astype(object)
        frame.at[index, key] = value


def write_augmented(path, frame):
    backup = path.with_name(path.stem + ".before_bootstrap_ci.csv")
    if not backup.exists():
        shutil.copy2(path, backup)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output-dir", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--gene-iterations", type=int, help="Default: same as --iterations.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"), default=["validation", "test"])
    parser.add_argument("--device", default="auto", help="Only used if validation inference is needed.")
    parser.add_argument("--batch-size", type=int, help="Default: saved evaluation batch size.")
    parser.add_argument("--token-cache-dir", type=Path, help="Original training _token_cache directory.")
    parser.add_argument("--entries-path", type=Path)
    parser.add_argument("--embeddings-path", type=Path)
    parser.add_argument("--metric-tolerance", type=float, default=.001,
                        help="Test metric consistency tolerance; also the threshold for logging validation drift.")
    args = parser.parse_args(argv)
    if args.gene_iterations is None:
        args.gene_iterations = args.iterations
    if min(args.iterations, args.gene_iterations) < 100:
        parser.error("Use at least 100 bootstrap replicates.")
    if not np.isfinite(args.metric_tolerance) or args.metric_tolerance < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("Invalid metric tolerance or batch size.")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.training_output_dir.expanduser().resolve()
    audit = root / "performance_ci"
    comparison_path = root / "comparison_metrics.csv"
    comparison = pd.read_csv(comparison_path)
    if comparison.duplicated(["experiment_id", "cohort", "split"]).any():
        raise ValueError("Duplicate experiment/cohort/split rows.")
    split_frame = pd.read_csv(root / "split_assignments.csv")
    if split_frame.subject_id.duplicated().any() or not split_frame.label.isin([0, 1]).all():
        raise ValueError("Saved split assignments must have unique IDs and binary labels.")
    cohort_metadata = json.loads((root / "cohort_metadata.json").read_text())
    pending = comparison[comparison["split"].isin(args.splits)]
    if pending.empty:
        raise ValueError("No comparison rows match --splits.")
    output_frames = {}
    gene_updates = []
    for number, (experiment_id, rows) in enumerate(pending.groupby("experiment_id", sort=False), 1):
        print(f"[{number}/{pending.experiment_id.nunique()}] {experiment_id}", flush=True)
        folder = (root / experiment_id).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Model folder is outside the training output root.")
        config = json.loads((folder / "config.json").read_text())
        completed = json.loads((folder / "completed.json").read_text())
        if (
            not config.get("run_signature") or config["run_signature"] != completed.get("run_signature")
            or config.get("cohort_signature") != cohort_metadata.get("signature")
            or config.get("target") != cohort_metadata.get("target")
        ):
            raise ValueError("Model completion, cohort, and target metadata do not match.")
        values = config["experiment"]
        if experiment_id != f"{values['period']}/{values['name']}":
            raise ValueError("Saved experiment ID does not match its folder.")
        if not config["genes"] or len(config["genes"]) != len(set(config["genes"])):
            raise ValueError("Saved gene order must be nonempty and unique.")
        if "selected_epoch" in rows and not rows.selected_epoch.eq(completed.get("selected_epoch")).all():
            raise ValueError("Comparison CSV refers to a different selected checkpoint epoch.")
        predictions, panel = model_predictions(root, folder, config, split_frame, rows, audit, args)
        for index, row in rows.iterrows():
            sample = predictions[row["split"], row.cohort]
            point_updates = check_point(
                row, sample["labels"], sample["logits"], args.metric_tolerance,
                context=f"{experiment_id}/{row['split']}/{row.cohort}",
            )
            seed = stable_seed(args.seed, experiment_id, row["split"], row.cohort, "all")
            result, draws = bootstrap_metrics(sample["labels"], sample["logits"], args.iterations, seed)
            result.update(point_updates)
            add_columns(comparison, index, result)
            save_draws(audit / "draws" / experiment_id / f"{row['split']}__{row.cohort}.csv.gz", draws)

        if values["name"] == BASELINE:
            path = folder / "per_gene_metrics.csv"
            genes = pd.read_csv(path)
            for index, row in genes[genes["split"].isin(args.splits)].iterrows():
                if row.gene not in panel:
                    raise ValueError(f"Per-gene metrics contain a gene outside the target panel: {row.gene}")
                sample = predictions[row["split"], row.cohort]
                carriers = sample["gene_labels"][:, config["genes"].index(row.gene)] == 1
                keep = carriers | (sample["labels"] == 0)
                labels, logits = carriers[keep].astype(int), sample["logits"][keep]
                point_updates = check_point(
                    row, labels, logits, args.metric_tolerance,
                    context=f"{experiment_id}/{row['split']}/{row.cohort}/{row.gene}",
                )
                seed = stable_seed(args.seed, experiment_id, row["split"], row.cohort, row.gene)
                result, draws = bootstrap_metrics(labels, logits, args.gene_iterations, seed)
                result.update(point_updates)
                add_columns(genes, index, result)
                save_draws(audit / "draws" / experiment_id / "per_gene" /
                           f"{row['split']}__{row.cohort}__{row.gene}.csv.gz", draws)
                gene_updates.append({
                    "experiment_id": experiment_id, "split": row["split"], "cohort": row.cohort,
                    "gene": row.gene, **result,
                })
            output_frames[path] = genes

    # Update matching baseline rows in the suite-wide per-gene summary as well.
    combined_path = root / "comparison_per_gene_metrics.csv"
    if gene_updates and combined_path.exists():
        combined = pd.read_csv(combined_path)
        for values in gene_updates:
            matching = np.ones(len(combined), dtype=bool)
            for key in ("experiment_id", "cohort", "split", "gene"):
                matching &= combined[key].to_numpy() == values[key]
            for index in combined.index[matching]:
                add_columns(combined, index, {
                    k: v for k, v in values.items() if k not in {"experiment_id", "cohort", "split", "gene"}
                })
        output_frames[combined_path] = combined
    output_frames[comparison_path] = comparison
    for path, frame in output_frames.items():
        write_augmented(path, frame)
    json_write(audit / "method.json", {
        "method": "Pointwise 95% percentile patient bootstrap, stratified by case/control label.",
        "iterations": args.iterations, "gene_iterations": args.gene_iterations, "seed": args.seed,
        "splits": args.splits, "pr_auc_definition": "Non-interpolated average precision, matching training.",
        "lift_definition": "Average precision divided by the prevalence in that exact evaluation comparison.",
        "prevalence": "Class counts fixed by stratification; prevalence uncertainty is not included.",
        "gene_comparison": "Gene carriers versus patients negative for the model's effective target panel.",
        "validation_point_estimates": "Recomputed from the same cached validation logits as the CIs. "
                                      "In-training CSV estimates retained in original_roc_auc/original_pr_auc.",
        "test_point_estimates": "Original saved test predictions and estimates; consistency checks retained.",
        "validation_cache_protocol": VALIDATION_PROTOCOL,
        "undefined_intervals": "Fewer than two patients in either class gets no CI.",
        "limits": "Conditional on the fitted model; excludes training and model-selection uncertainty. "
                  "Rare-case intervals may be unstable; perfect separation can yield zero-width intervals.",
        "updated_files": [str(p.relative_to(root)) for p in output_frames],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    print(f"Updated CSVs with 95% intervals; original copies end in .before_bootstrap_ci.csv.\n"
          f"Bootstrap draws, cached validation scores and methods: {audit}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
