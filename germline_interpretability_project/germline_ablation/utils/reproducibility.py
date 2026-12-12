"""Reproducible RNG setup and fingerprints covering every source module."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def source_fingerprint():
    """Hash package modules and the entry point, independent of their location.

    Changes anywhere in the implementation invalidate cached run signatures;
    tests, generated outputs, and documentation are not part of the fingerprint.
    """
    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parent
    sources = sorted(package_root.rglob("*.py"))
    entrypoint = project_root / "run_all_models.py"
    if entrypoint.exists():
        sources.append(entrypoint)
    checksum = hashlib.sha256()
    for path in sorted(sources):
        name = path.relative_to(project_root).as_posix().encode()
        checksum.update(len(name).to_bytes(8, "big"))
        checksum.update(name)
        content = path.read_bytes()
        checksum.update(len(content).to_bytes(8, "big"))
        checksum.update(content)
    return checksum.hexdigest()
