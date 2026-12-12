"""Parse the original 28-gene label vectors without changing their order."""

from __future__ import annotations

import re
import numpy as np
from ..config.constants import NUM_GENES


def to_float32_array(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float32)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32)
    if isinstance(x, str):
        values = re.findall("np\\.float64\\(([-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?)\\)", x)
        if values:
            return np.asarray(values, dtype=np.float32)
        cleaned = x.strip("[]")
        return np.fromstring(cleaned.replace(",", " "), sep=" ", dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def make_gene_label(x):
    if x is None:
        return np.zeros(NUM_GENES, dtype=np.float32)
    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return np.zeros(NUM_GENES, dtype=np.float32)
    label = to_float32_array(x).reshape(-1)
    if label.size == 0:
        return np.zeros(NUM_GENES, dtype=np.float32)
    if label.shape[0] != NUM_GENES:
        raise ValueError(f"Expected {NUM_GENES} gene labels, got {label.shape[0]}.")
    return label.astype(np.float32)
