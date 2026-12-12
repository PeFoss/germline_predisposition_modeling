"""Shared, disjoint multilabel-stratified cancer and non-cancer partitions."""

from __future__ import annotations

import numpy as np


def split_subjects(subject_ids, gene_labels, seed):
    """Rare-label-first iterative 70/15/15 split with exact partition sizes.

    Update remaining label counts incrementally, rather than scanning every
    patient after every allocation (the quadratic loop in the original).
    """
    ids = np.asarray(sorted(map(int, subject_ids)), dtype=np.int64)
    if len(ids) < 7:
        raise ValueError("Each cancer/non-cancer cohort needs at least 7 eligible patients.")
    y = np.stack([gene_labels[int(s)] for s in ids]).astype(np.int8)
    sizes = np.array([round(0.70 * len(ids)), round(0.15 * len(ids)), 0], dtype=int)
    sizes[2] = len(ids) - sizes[:2].sum()
    remaining_capacity = sizes.copy()
    remaining_labels = y.sum(axis=0).astype(int)
    desired = np.outer(sizes / len(ids), remaining_labels)
    assigned = np.full(len(ids), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    while np.any(remaining_labels > 0):
        active = np.flatnonzero(remaining_labels > 0)
        rare = active[remaining_labels[active] == remaining_labels[active].min()]
        gene = int(rng.choice(rare))
        candidates = np.flatnonzero((assigned < 0) & (y[:, gene] == 1))
        rng.shuffle(candidates)
        for index in candidates:
            eligible = np.flatnonzero(remaining_capacity > 0)
            need = desired[eligible, gene]
            eligible = eligible[np.isclose(need, need.max())]
            eligible = eligible[remaining_capacity[eligible] == remaining_capacity[eligible].max()]
            fold = int(rng.choice(eligible))
            assigned[index] = fold
            remaining_capacity[fold] -= 1
            desired[fold] -= y[index]
            remaining_labels -= y[index]
    negatives = np.flatnonzero(assigned < 0)
    rng.shuffle(negatives)
    cursor = 0
    for fold, count in enumerate(remaining_capacity):
        assigned[negatives[cursor : cursor + count]] = fold
        cursor += count
    assert cursor == len(negatives) and np.all(assigned >= 0)
    return {
        name: sorted(ids[assigned == fold].tolist())
        for fold, name in enumerate(("train", "validation", "test"))
    }
