"""Strict JSON serialization, atomic writes, and stable dictionary hashes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(json_safe(data), sort_keys=True).encode()).hexdigest()
