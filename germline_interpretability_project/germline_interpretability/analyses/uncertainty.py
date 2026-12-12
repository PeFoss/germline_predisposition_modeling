"""Pointwise percentile intervals with independent patients as resampling units."""

import hashlib
import numpy as np


def stable_seed(seed, *keys):
    value = hashlib.sha256(repr((seed, keys)).encode()).digest()
    return int.from_bytes(value[:8], "little")


def bootstrap_means(values, repetitions=2000, seed=42):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    result = np.empty(repetitions)
    batch = max(1, min(128, 1000000 // len(values)))
    for start in range(0, repetitions, batch):
        size = min(batch, repetitions - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        result[start:start + size] = values[indices].mean(axis=1)
    return result


def mean_interval(values, repetitions=2000, seed=42):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    samples = bootstrap_means(values, repetitions, seed)
    return {
        "mean": float(values.mean()) if len(values) else np.nan,
        "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
        "n_patients": len(values),
        "ci95_low": float(np.quantile(samples, .025)) if samples is not None else np.nan,
        "ci95_high": float(np.quantile(samples, .975)) if samples is not None else np.nan,
        "ci_status": "estimated" if samples is not None else "fewer_than_two_patients",
        "low_support": len(values) < 10,
    }


def difference_interval(left, right, repetitions=2000, seed=42):
    """Independent groups: gene carriers minus mutation-negative controls."""
    a = bootstrap_means(left, repetitions, stable_seed(seed, "carriers"))
    b = bootstrap_means(right, repetitions, stable_seed(seed, "controls"))
    if a is None or b is None:
        return np.nan, np.nan
    return tuple(np.quantile(a-b, [.025, .975]))
