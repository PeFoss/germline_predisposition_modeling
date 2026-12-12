"""Join attention, LOO and IG and report their rank agreement."""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compare_relevance(features, attention, loo, ig, folder):
    frame = features.copy()
    tables = [
        (
            attention,
            ["attention_mean", "attention_mean_abs", "attention_n_values", "attention_n_patients"],
        ),
        (loo, ["loo_mean", "loo_mean_abs", "loo_n_patients"]),
        (ig, ["ig_mean", "ig_mean_abs", "ig_n_patients"]),
    ]
    for table, columns in tables:
        if table is not None:
            extra = [c for c in table if c.endswith(("_ci95_low", "_ci95_high", "_ci_status", "_low_support")) and c not in columns]
            frame = frame.merge(table[["medrep_row", *columns, *extra]], on="medrep_row", how="left")
    metrics = {
        "attention": "attention_mean",
        "loo": "loo_mean_abs",
        "ig": "ig_mean_abs",
    }
    for name, column in metrics.items():
        if column in frame:
            frame[name + "_rank"] = frame[column].rank(
                ascending=False, method="average", na_option="keep"
            )
    frame.to_csv(folder / "feature_relevance_comparison.csv", index=False)
    agreement = []
    available = [(name, column) for name, column in metrics.items() if column in frame]
    for (a, ca), (b, cb) in combinations(available, 2):
        values = frame[[ca, cb]].dropna()
        if len(values) >= 3 and values[ca].nunique() > 1 and values[cb].nunique() > 1:
            rho, p = spearmanr(values[ca], values[cb])
        else:
            rho = p = np.nan
        agreement.append(
            {
                "method_a": a,
                "method_b": b,
                "n_shared_features": len(values),
                "spearman_rho": float(rho),
                "p_value": float(p),
            }
        )
    pairs = pd.DataFrame(
        agreement, columns=["method_a", "method_b", "n_shared_features", "spearman_rho", "p_value"]
    )
    pairs.to_csv(folder / "method_rank_correlations.csv", index=False)
    if loo is not None and ig is not None:
        signed = frame[["loo_mean", "ig_mean"]].dropna()
        agreement_signed = {
            "n_shared_features": len(signed),
            "sign_agreement_fraction": (
                float((np.sign(signed.loo_mean) == np.sign(signed.ig_mean)).mean())
                if len(signed)
                else None
            ),
        }
        from ..utils.io import write_json

        write_json(folder / "loo_ig_signed_agreement.json", agreement_signed)
    return frame, pairs
