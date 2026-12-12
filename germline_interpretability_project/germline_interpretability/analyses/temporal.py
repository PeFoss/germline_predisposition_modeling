"""Average attention by actual rendered visit date, giving patients equal weight per bin."""

import numpy as np
import pandas as pd
from ..utils.io import write_json
from .uncertainty import mean_interval, stable_seed


def aggregate_time(data, key, settings=None):
    columns = [
        key,
        "mean_attention_over_uniform",
        "std",
        "n_patients",
        "sem",
        "ci95_low",
        "ci95_high",
        "ci_status",
        "low_support",
    ]
    if data.empty:
        return pd.DataFrame(columns=columns)
    patient_bins = data.groupby(["subject_id", key]).attention_over_uniform.mean().reset_index()
    rows = []
    for bin_value, group in patient_bins.groupby(key):
        stats = mean_interval(group.attention_over_uniform,
            getattr(settings, "bootstrap_repetitions", 2000),
            stable_seed(getattr(settings, "seed", 42), key, int(bin_value)))
        stats["mean_attention_over_uniform"] = stats.pop("mean")
        stats["sem"] = stats["std"] / np.sqrt(stats["n_patients"])
        rows.append({key: bin_value, **stats})
    summary = pd.DataFrame(rows)
    return summary[columns]


def analyze_temporal(records, cohort, settings, folder):
    data = pd.read_parquet(folder / "attention_occurrences.parquet")
    if data.empty:
        dated = data.copy()
        dated["calendar_year"] = pd.Series(dtype=int)
        dated["relative_time_bin_days"] = pd.Series(dtype=int)
        unknown = 0
    else:
        data["visit_date"] = pd.to_datetime(data.visit_date, errors="coerce")
        unknown = int(data.visit_date.isna().sum())
        dated = data.dropna(subset=["visit_date"]).copy()
        dated["calendar_year"] = dated.visit_date.dt.year
        if cohort == "cancer":
            anchors = {r.subject_id: pd.Timestamp(r.cutoff_date) for r in records}
            reference = "first_malignancy_date"
        else:
            anchors = dated.groupby("subject_id").visit_date.max().to_dict()
            reference = "latest_retained_dated_visit"
        dated["anchor_date"] = dated.subject_id.map(anchors)
        days = (dated.visit_date - dated.anchor_date).dt.days
        dated["relative_time_bin_days"] = (
            np.floor(days / settings.time_bin_days) * settings.time_bin_days
        ).astype(int)
    if data.empty:
        reference = "first_malignancy_date" if cohort == "cancer" else "latest_retained_dated_visit"
    calendar = aggregate_time(dated, "calendar_year", settings)
    relative = aggregate_time(dated, "relative_time_bin_days", settings)
    calendar.to_csv(folder / "attention_by_calendar_year.csv", index=False)
    relative.to_csv(folder / "attention_by_relative_time.csv", index=False)
    write_json(
        folder / "temporal_metadata.json",
        {
            "date_source": "visit date actually rendered in the trained EHR input",
            "relative_time_reference": reference,
            "bin_days": settings.time_bin_days,
            "unknown_date_occurrences_excluded_from_time_plots": unknown,
            "aggregation": "Mean within patient/bin, then equal-weight mean across patients in that bin.",
            "attention_scope": "All retained MedRep occurrences, including concepts outside the selected top-K universe.",
            "uncertainty": "Pointwise patient-percentile-bootstrap 95% intervals across patient/bin means; undefined below two patients.",
            "bootstrap_repetitions": settings.bootstrap_repetitions,
        },
    )
    return calendar, relative
