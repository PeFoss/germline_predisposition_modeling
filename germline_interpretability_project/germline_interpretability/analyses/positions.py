"""Signed MedRep IG along absolute EHR token positions, before survey insertion."""

import numpy as np
import pandas as pd
from .uncertainty import mean_interval, stable_seed
from ..reporting.plots import plot_ig_positions
from ..utils.io import write_json

POSITION_COLUMNS = [
    "ehr_position", "mean_signed_ig", "median_signed_ig", "q25", "q75",
    "std", "n_patients", "ci95_low", "ci95_high", "ci_status", "low_support",
]


def analyze_ig_positions(source, settings, folder, title, max_position=None):
    data = pd.read_parquet(source) if not isinstance(source, pd.DataFrame) else source.copy()
    if data.duplicated(["subject_id", "ehr_position"]).any():
        raise ValueError("Multiple IG scores for the same patient/EHR position.")
    data = data[np.isfinite(data.signed_ig.to_numpy(dtype=float))].copy()
    rows = []
    for position, part in data.groupby("ehr_position", sort=True):
        stats = mean_interval(part.signed_ig, settings.bootstrap_repetitions,
                              stable_seed(settings.seed, "ig_position", int(position)))
        stats["mean_signed_ig"] = stats.pop("mean")
        stats.update(median_signed_ig=float(part.signed_ig.median()),
                     q25=float(part.signed_ig.quantile(.25)),
                     q75=float(part.signed_ig.quantile(.75)))
        rows.append({"ehr_position": int(position), **stats})
    summary = pd.DataFrame(rows, columns=POSITION_COLUMNS)
    summary.to_csv(folder / "ig_by_ehr_position.csv", index=False)
    plot_ig_positions(summary, data, folder / "ig_over_ehr_position.png", title,
                      max_position=max_position)
    write_json(folder / "ig_position_metadata.json", {
        "x_axis": "Zero-based EHR input token index, including CLS, before inserting survey soft tokens.",
        "scope": "Every retained MedRep occurrence, including concepts outside the top-K universe.",
        "line": "Equal-patient mean signed IG among patients with a MedRep token at this position.",
        "gaps": "Non-scored positions are absent; they are not assigned zero IG. Lines join adjacent scored positions only.",
        "points": "Every observed patient-position attribution.",
        "color": "Blue negative, neutral at zero, red positive; symmetric color scale in logit units.",
        "support": "Patient counts are saved per position; later positions may have fewer contributing patients.",
        "interpretation": "Position associations may reflect token identity, patient mix, chronology or length, not positional effects alone.",
        "max_ehr_position": max_position,
    })
    return summary
