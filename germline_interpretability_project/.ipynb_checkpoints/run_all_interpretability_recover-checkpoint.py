"""Run or resume interpretability with numeric summaries and saved-attribution reuse.

Put this file beside run_all_interpretability.py and use the same arguments.
Runtime overrides do not alter source files. Resume requires results made with
the current project version and identical settings; older saved summaries can
be processed with run_saved_interpretability_reports.py without model inference.
"""

from collections import Counter
from contextlib import contextmanager
from functools import wraps
from importlib import import_module
from pathlib import Path
import hashlib
import json


class IncompleteCache(ValueError):
    """An existing method's outputs cannot establish complete patient coverage."""


def numeric_summary(table, prefix):
    """Keep unsupported estimates missing, but always give metrics float dtype."""
    import pandas as pd

    table = table.copy()
    for suffix in ("mean", "std", "ci95_low", "ci95_high", "mean_abs", "occurrence_mean"):
        name = f"{prefix}_{suffix}"
        if name in table:
            table[name] = pd.to_numeric(table[name], errors="raise").astype(float)
    return table


def numeric_signed_top(table, column, count):
    """Pandas cannot nlargest an empty object column; rank finite floats only."""
    import numpy as np
    import pandas as pd

    valid = table.copy()
    valid[column] = pd.to_numeric(valid[column], errors="raise").astype(float)
    valid = valid[np.isfinite(valid[column])]
    positive = valid[valid[column] > 0].nlargest(count, column)
    negative = valid[valid[column] < 0].nsmallest(count, column)
    return pd.concat([positive, negative]).drop_duplicates("medrep_row").sort_values(column)


def _check_patient_order(frame, records):
    import numpy as np

    expected = np.asarray([r.subject_id for r in records])
    if "subject_id" not in frame or not np.array_equal(frame.subject_id.to_numpy(), expected):
        raise IncompleteCache("saved patient IDs/order do not match this analysis")


def _parquet_file(path):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path)


def _check_observations(path, expected_counts, required_columns, finite_columns):
    """Check the Parquet footer and count every patient's rows in bounded batches."""
    import numpy as np

    parquet = _parquet_file(path)
    expected_counts = Counter({key: value for key, value in expected_counts.items() if value})
    if not set(required_columns).issubset(parquet.schema_arrow.names):
        raise IncompleteCache(f"{path.name}: missing observation columns")
    if parquet.metadata.num_rows != sum(expected_counts.values()):
        raise IncompleteCache(f"{path.name}: incomplete observation count")
    observed = Counter()
    columns = ["subject_id", *finite_columns]
    for batch in parquet.iter_batches(batch_size=65536, columns=columns):
        ids = batch.column(0).to_numpy(zero_copy_only=False)
        observed.update(ids.tolist())
        for index in range(1, len(columns)):
            values = batch.column(index).to_numpy(zero_copy_only=False)
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                raise IncompleteCache(f"{path.name}: non-finite attribution values")
    if observed != expected_counts:
        raise IncompleteCache(f"{path.name}: patient observation counts do not match")


def _read_summary(folder, features, prefix):
    import numpy as np
    import pandas as pd

    table = pd.read_csv(folder / f"{prefix}_feature_summary.csv")
    if "medrep_row" not in table or not np.array_equal(table.medrep_row.to_numpy(), features.medrep_row.to_numpy()):
        raise IncompleteCache(f"{prefix}: saved feature universe does not match")
    required = {f"{prefix}_{suffix}" for suffix in (
        "mean", "mean_abs", "n_values", "n_patients", "ci95_low", "ci95_high")}
    if not required.issubset(table.columns):
        raise IncompleteCache(f"{prefix}: incomplete feature summary")
    return numeric_summary(table, prefix)


def load_forward(folder, records, features, settings):
    import numpy as np
    import pandas as pd

    predictions = pd.read_csv(folder / "patient_predictions.csv")
    _check_patient_order(predictions, records)
    if not {"label", "logit", "probability", "predicted_positive"}.issubset(predictions.columns):
        raise IncompleteCache("incomplete prediction columns")
    if not np.array_equal(predictions.label.to_numpy(), [r.label for r in records]):
        raise IncompleteCache("saved prediction labels differ")
    if not np.isfinite(predictions[["logit", "probability"]].to_numpy()).all():
        raise IncompleteCache("saved predictions are not finite")
    expected_predictions = (predictions.probability >= settings.prediction_threshold).astype(int)
    if not np.array_equal(predictions.predicted_positive.to_numpy(), expected_predictions):
        raise IncompleteCache("saved prediction groups differ from the configured threshold")
    expected = {r.subject_id: len(r.rows) for r in records}
    _check_observations(folder / "attention_occurrences.parquet", expected,
                        ["subject_id", "medrep_row", "ehr_position", "visit_date",
                         "attention_weight", "attention_over_uniform"],
                        ["attention_weight", "attention_over_uniform"])
    summary = _read_summary(folder, features, "attention")
    with np.load(folder / "patient_representations.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["subject_ids"], predictions.subject_id.to_numpy()):
            raise IncompleteCache("saved representation patient IDs differ")
        representations = {name: saved[name] for name in ("backbone_mean", "backbone_cls", "pooled")}
        for name, values in representations.items():
            if values.ndim != 2 or len(values) != len(records) or not np.isfinite(values).all():
                raise IncompleteCache(f"incomplete representation array: {name}")
    modalities = pd.read_csv(folder / "modality_attention_patients.csv")
    modality_summary = pd.read_csv(folder / "modality_attention_summary.csv")
    names = {"survey_soft_tokens", "medrep_tokens", "ehr_non_medrep_tokens"}
    patient_columns = {"subject_id", "modality", "n_tokens", "attention_mean",
                       "attention_over_uniform", "attention_mass"}
    summary_columns = {"modality", *[f"{metric}_{suffix}"
        for metric in ("attention_mean", "attention_over_uniform", "attention_mass")
        for suffix in ("mean", "ci95_low", "ci95_high")]}
    if not patient_columns.issubset(modalities.columns) or not summary_columns.issubset(modality_summary.columns):
        raise IncompleteCache("incomplete modality columns")
    if len(modalities) != 3 * len(records) or set(modalities.modality) != names:
        raise IncompleteCache("incomplete modality patient coverage")
    if set(modality_summary.modality) != names or len(modality_summary) != 3:
        raise IncompleteCache("incomplete modality summary")
    for name in names:
        _check_patient_order(modalities[modalities.modality == name], records)
    return predictions, representations, summary


def load_loo(folder, records, features, settings):
    selected = set(features.medrep_row)
    expected = {r.subject_id: len(set(r.rows) & selected) for r in records}
    _check_observations(folder / "loo_patient_tokens.parquet", expected,
                        ["subject_id", "medrep_row", "removed_occurrences", "full_logit",
                         "without_logit", "logit_delta", "probability_delta"],
                        ["full_logit", "without_logit", "logit_delta"])
    summary = _read_summary(folder, features, "loo")
    if summary.loo_n_patients.sum() != sum(expected.values()):
        raise IncompleteCache("LOO summary support does not match complete observations")
    return summary


def load_ig(folder, records, features, settings):
    import numpy as np
    import pandas as pd

    diagnostics = pd.read_csv(folder / "ig_completeness.csv")
    _check_patient_order(diagnostics, records)
    if not {"n_occurrences", "ig_steps", "full_logit", "zero_medrep_baseline_logit",
            "sum_ig", "completeness_delta"}.issubset(diagnostics.columns):
        raise IncompleteCache("incomplete IG diagnostic columns")
    if not np.array_equal(diagnostics.n_occurrences.to_numpy(), [len(r.rows) for r in records]):
        raise IncompleteCache("IG diagnostic occurrence counts differ")
    if not (diagnostics.ig_steps == settings.ig_steps).all():
        raise IncompleteCache("IG integration settings differ")
    if not np.isfinite(diagnostics[["full_logit", "zero_medrep_baseline_logit", "sum_ig",
                                   "completeness_delta"]].to_numpy()).all():
        raise IncompleteCache("IG diagnostics are not finite")
    _check_observations(folder / "ig_occurrences.parquet",
                        {r.subject_id: len(r.rows) for r in records},
                        ["subject_id", "medrep_row", "ehr_position", "signed_ig"], ["signed_ig"])
    _check_observations(folder / "ig_patient_tokens.parquet",
                        {r.subject_id: len(set(r.rows)) for r in records},
                        ["subject_id", "medrep_row", "n_occurrences", "signed_ig"], ["signed_ig"])
    return _read_summary(folder, features, "ig")


def _record_reuse(folder, stage, reused, reason):
    path = folder / "recovery_runtime.json"
    metadata = json.loads(path.read_text()) if path.exists() else {"stages": {}}
    metadata.update(entrypoint=Path(__file__).name,
                    entrypoint_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    numeric_summary_fix="Unsupported means and intervals remain float NaN, never zero.",
                    compatibility="Original runner verified the unchanged source/settings/data/checkpoint signature.")
    metadata["stages"][stage] = {"reused_saved_outputs": reused, "reason": reason}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(path)


def reuse_method(original, cached, stage):
    @wraps(original)
    def run(model, records, vectors, tokenizers, features, settings, device, folder):
        try:
            result = cached(folder, records, features, settings)
        except (ValueError, KeyError, OSError, EOFError) as error:
            print(f"Recomputing {stage} for {folder.parent.name}/{folder.name}: {error}", flush=True)
            result = original(model, records, vectors, tokenizers, features, settings, device, folder)
            _record_reuse(folder, stage, False, "Saved outputs were absent or failed completeness checks.")
            return result
        print(f"Reusing completed {stage} for {folder.parent.name}/{folder.name}; no model forwards.", flush=True)
        _record_reuse(folder, stage, True, "Schemas, finite values and complete patient coverage verified.")
        return result
    return run


@contextmanager
def recovery_runtime(runner, resume):
    """Apply fixes in memory; do not change files used by source_hash()."""
    changed = []

    def replace(module, name, value):
        changed.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    summaries = import_module("germline_interpretability.analyses.summaries")
    original_summary = summaries.summarize_values

    @wraps(original_summary)
    def summarize(*args, **kwargs):
        prefix = kwargs.get("prefix", args[3] if len(args) > 3 else None)
        return numeric_summary(original_summary(*args, **kwargs), prefix)

    try:
        for name in ("summaries", "attention", "leave_one_out", "integrated_gradients", "genes"):
            replace(import_module("germline_interpretability.analyses." + name), "summarize_values", summarize)
        replace(import_module("germline_interpretability.reporting.plots"), "signed_top", numeric_signed_top)
        if resume:
            for name, loader, stage in (("collect_forward", load_forward, "forward/attention"),
                                        ("analyze_loo", load_loo, "LOO"),
                                        ("analyze_ig", load_ig, "IG")):
                replace(runner, name, reuse_method(getattr(runner, name), loader, stage))
        yield
    finally:
        for module, name, original in reversed(changed):
            setattr(module, name, original)


def main(argv=None):
    from germline_interpretability.cli import parse_args

    args = parse_args(argv)
    # Check this optional dependency before expensive preparation or attributions.
    if "embeddings" in args.methods:
        try:
            from umap import UMAP  # noqa: F401
        except ImportError as error:
            raise SystemExit("Representation analysis requires a working umap-learn installation. "
                             "Run: python -m pip install umap-learn") from error
    from germline_interpretability import runner

    with recovery_runtime(runner, args.resume):
        runner.run_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
