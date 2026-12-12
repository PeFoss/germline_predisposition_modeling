"""Patient-level enrichment in representation clusters with Fisher/BH tests."""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

ENRICHMENT_COLUMNS = [
    "cluster",
    "medrep_row",
    "n_in_group",
    "n_out_group",
    "present_in_group",
    "present_out_group",
    "prevalence_in_group",
    "prevalence_out_group",
    "odds_ratio",
    "log2_odds_ratio",
    "odds_ratio_ci95_low",
    "odds_ratio_ci95_high",
    "p_value",
    "q_value",
    "testable",
]


def benjamini_hochberg(values):
    values = np.asarray(values, dtype=float)
    result = np.full(len(values), np.nan)
    indices = np.flatnonzero(np.isfinite(values))
    if not len(indices):
        return result
    order = indices[np.argsort(values[indices], kind="stable")]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[order] = np.minimum(1, adjusted)
    return result


def token_enrichment(presence, rows, groups, cluster_values=None):
    groups = np.asarray(groups)
    clusters = list(np.unique(groups)) if cluster_values is None else list(cluster_values)
    results = []
    for cluster in clusters:
        inside = groups == cluster
        n_in = int(inside.sum())
        n_out = len(groups) - n_in
        a = presence[inside].sum(axis=0)
        c = presence[~inside].sum(axis=0)
        for index, row in enumerate(rows):
            aa = int(a[index])
            cc = int(c[index])
            b = n_in - aa
            d = n_out - cc
            testable = n_in > 0 and n_out > 0 and 0 < aa + cc < len(groups)
            if testable:
                odds, p = fisher_exact([[aa, b], [cc, d]], alternative="two-sided")
                interval = odds_ratio([[aa, b], [cc, d]], kind="conditional").confidence_interval(confidence_level=.95)
                ci_low, ci_high = float(interval.low), float(interval.high)
                log2odds = float(np.log2(((aa + 0.5) * (d + 0.5)) / ((b + 0.5) * (cc + 0.5))))
            else:
                odds = p = log2odds = np.nan
                ci_low = ci_high = np.nan
            results.append(
                {
                    "cluster": str(cluster),
                    "medrep_row": int(row),
                    "n_in_group": n_in,
                    "n_out_group": n_out,
                    "present_in_group": aa,
                    "present_out_group": cc,
                    "prevalence_in_group": aa / n_in if n_in else np.nan,
                    "prevalence_out_group": cc / n_out if n_out else np.nan,
                    "odds_ratio": float(odds),
                    "log2_odds_ratio": log2odds,
                    "odds_ratio_ci95_low": ci_low,
                    "odds_ratio_ci95_high": ci_high,
                    "p_value": float(p),
                    "testable": testable,
                }
            )
    frame = pd.DataFrame(results, columns=[c for c in ENRICHMENT_COLUMNS if c != "q_value"])
    frame["q_value"] = benjamini_hochberg(frame.p_value.to_numpy())
    return frame[ENRICHMENT_COLUMNS]


