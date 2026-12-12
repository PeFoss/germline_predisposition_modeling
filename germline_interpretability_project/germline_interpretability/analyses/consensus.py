"""Directional top-K overlap of IG/LOO, followed by an unsigned attention filter."""

from pathlib import Path
import numpy as np
import pandas as pd
from ..reporting.plots import plot_consensus
from ..utils.io import write_json

MEAN_COLUMNS = {"attention": "attention_mean", "loo": "loo_mean", "ig": "ig_mean"}


def selection_rank(table, column, direction=None):
    """Ordinal ranks; exact ties use ascending MedRep row ID, never extra rows."""
    values = pd.to_numeric(table[column], errors="raise").astype(float)
    eligible = np.isfinite(values)
    if direction is not None:
        eligible &= values > 0 if direction == "positive" else values < 0
    ordered = table.loc[eligible, ["medrep_row"]].assign(score=values[eligible])
    ordered = ordered.sort_values(["score", "medrep_row"],
                                  ascending=[direction == "negative", True], kind="stable")
    ranks = pd.Series(pd.NA, index=table.index, dtype="Int64")
    ranks.loc[ordered.index] = np.arange(1, len(ordered) + 1)
    return ranks


def build_consensus(features, attention, loo, ig, top=50):
    """Select on signed equal-patient means, not absolute means or p-values."""
    if top < 1:
        raise ValueError("Consensus cutoff must be positive.")
    if features.medrep_row.isna().any() or features.medrep_row.duplicated().any():
        raise ValueError("Consensus features require unique nonmissing MedRep row IDs.")
    frame = features.copy().reset_index(drop=True)
    for method, table in (("attention", attention), ("loo", loo), ("ig", ig)):
        if table is None or MEAN_COLUMNS[method] not in table:
            raise ValueError(f"Consensus requires a {method} summary with {MEAN_COLUMNS[method]}.")
        if table.medrep_row.isna().any() or table.medrep_row.duplicated().any():
            raise ValueError(f"Duplicate or missing concept IDs in {method} summary.")
        columns = [c for c in table if c.startswith(method + "_")]
        collisions = set(columns) & set(frame.columns)
        if collisions:
            raise ValueError(f"Feature metadata conflicts with {method} summary columns: {sorted(collisions)}")
        frame = frame.merge(table[["medrep_row", *columns]], on="medrep_row", how="left", validate="one_to_one")
        frame[MEAN_COLUMNS[method]] = pd.to_numeric(frame[MEAN_COLUMNS[method]], errors="raise").astype(float)
    frame["attention_selection_rank"] = selection_rank(frame, "attention_mean")
    frame["in_attention_top_k"] = frame.attention_selection_rank.le(top).fillna(False).astype(bool)
    results = {}
    for direction in ("positive", "negative"):
        flags = []
        for method in ("ig", "loo"):
            rank = f"{method}_{direction}_selection_rank"
            flag = f"in_{method}_{direction}_top_k"
            frame[rank] = selection_rank(frame, MEAN_COLUMNS[method], direction)
            frame[flag] = frame[rank].le(top).fillna(False).astype(bool)
            flags.append(flag)
        pair_flag = f"in_ig_loo_{direction}_intersection"
        final_flag = f"in_{direction}_consensus"
        frame[pair_flag] = frame[flags[0]] & frame[flags[1]]
        frame[final_flag] = frame[pair_flag] & frame.in_attention_top_k
    for direction in ("positive", "negative"):
        order = [f"ig_{direction}_selection_rank", f"loo_{direction}_selection_rank",
                 "attention_selection_rank", "medrep_row"]
        for stage, flag in (("ig_loo", f"in_ig_loo_{direction}_intersection"),
                            ("consensus", f"in_{direction}_consensus")):
            results[f"{stage}_{direction}"] = frame.loc[frame[flag]].sort_values(order).copy()
    return frame, results


def analyze_consensus(features, attention, loo, ig, folder, top=50, title="Feature consensus"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    candidates, groups = build_consensus(features, attention, loo, ig, top)
    candidates.to_csv(folder / "candidate_rankings.csv", index=False)
    counts = {}
    for name, table in groups.items():
        table.to_csv(folder / f"{name}_top{top}.csv", index=False)
        counts[name] = len(table)
    for direction in ("positive", "negative"):
        plot_consensus(groups[f"consensus_{direction}"], direction, top,
                       folder / f"consensus_{direction}_top{top}.png", title)
    metadata = {
        "top_k_per_method": top,
        "criterion": "Intersect top-K positive signed-mean IG and LOO separately from top-K negative signed-mean IG and LOO, then intersect each with top-K mean attention.",
        "attention_filter": "Unsigned normalized attention mean; the same attention top-K list filters both directions.",
        "attribution_statistic": "Equal-patient signed mean, conditional on concept presence; not mean absolute attribution.",
        "ties": "Ordinal selection rank: score first, then ascending MedRep row ID; at most K concepts per method/direction.",
        "missing_or_zero": "Missing/non-finite values are excluded; zero IG/LOO means belong to neither sign. Empty intersections are saved without relaxing the criteria.",
        "support": "Existing patient counts, low-support flags and confidence intervals are retained; no additional support or significance filter is imposed.",
        "interpretation": "Descriptive agreement of three attribution rankings; not a new independent attribution method or a significance test.",
        "n_candidates": len(candidates),
        "n_attention_top_k": int(candidates.in_attention_top_k.sum()),
        "n_ig_positive_top_k": int(candidates.in_ig_positive_top_k.sum()),
        "n_loo_positive_top_k": int(candidates.in_loo_positive_top_k.sum()),
        "n_ig_negative_top_k": int(candidates.in_ig_negative_top_k.sum()),
        "n_loo_negative_top_k": int(candidates.in_loo_negative_top_k.sum()),
        "counts": counts,
    }
    write_json(folder / "consensus_metadata.json", metadata)
    return metadata
