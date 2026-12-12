"""Equal-patient summaries conditional on the concept being present."""

import numpy as np
import pandas as pd
from .uncertainty import mean_interval, stable_seed


def summarize_values(path, features, value, prefix, settings=None, subject_ids=None):
    data = pd.read_parquet(path) if not isinstance(path, pd.DataFrame) else path.copy()
    if subject_ids is not None:
        data = data[data.subject_id.isin(subject_ids)]
    data = data[data.medrep_row.isin(features.medrep_row)]
    # Collapse repeated observations before both the mean and patient bootstrap.
    patients = data.groupby(["subject_id", "medrep_row"])[value].mean().reset_index()
    repetitions = getattr(settings, "bootstrap_repetitions", 2000)
    seed = getattr(settings, "seed", 42)
    columns = ["medrep_row", *[f"{prefix}_{c}" for c in (
        "mean", "std", "n_patients", "ci95_low", "ci95_high", "ci_status", "low_support",
        "mean_abs", "n_values", "occurrence_mean",
    )]]
    results = []
    raw_stats = data.groupby("medrep_row")[value].agg(["size", "mean"])
    for row, part in patients.groupby("medrep_row", sort=True):
        values = part[value].to_numpy(dtype=float)
        stats = mean_interval(values, repetitions, stable_seed(seed, prefix, int(row)))
        raw = raw_stats.loc[row]
        stats.update(mean_abs=float(np.abs(values).mean()), n_values=int(raw["size"]),
                     occurrence_mean=float(raw["mean"]))
        results.append({"medrep_row": row, **{f"{prefix}_{k}": v for k,v in stats.items()}})
    result = features.merge(pd.DataFrame(results, columns=columns), on="medrep_row", how="left")
    # An empty subgroup otherwise leaves all-missing means with object dtype.
    for suffix in ("mean", "std", "ci95_low", "ci95_high", "mean_abs", "occurrence_mean"):
        column = f"{prefix}_{suffix}"
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
    for column in (f"{prefix}_n_patients", f"{prefix}_n_values"):
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0).astype(int)
    result[f"{prefix}_ci_status"] = result[f"{prefix}_ci_status"].fillna("no_patients_with_token")
    result[f"{prefix}_low_support"] = result[f"{prefix}_n_patients"] < 10
    return result
