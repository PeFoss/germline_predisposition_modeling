"""Recover gene carrier membership in the model's saved label-vector order."""

import numpy as np
import pandas as pd
from germline_ablation.config.constants import GENE_NAMES
from germline_ablation.data.labels import make_gene_label


def read_gene_membership(path, holdouts, genes, *, target_genes=None):
    """Read full carrier vectors and validate the model's saved binary target."""
    if list(genes) != list(GENE_NAMES):
        raise ValueError("Saved gene order differs from the training label parser.")
    panel = list(genes if target_genes is None else target_genes)
    if not panel or len(set(panel)) != len(panel) or not set(panel).issubset(genes):
        raise ValueError("Target genes must be a nonempty, unique subset of the saved gene order.")
    subjects = pd.concat(holdouts.values(), ignore_index=True)[["subject_id", "label"]]
    entries = pd.read_csv(path, usecols=["s", "gene_symbols", "label"])
    entries = entries[entries.s.isin(subjects.subject_id)].copy()
    if entries.s.duplicated().any():
        raise ValueError("Duplicate analyzed patient IDs in the entries table.")
    if set(entries.s.astype(int)) != set(subjects.subject_id.astype(int)):
        raise ValueError("Entries table is missing saved analysis patients.")
    empty = entries.gene_symbols.fillna("").astype(str).str.strip().isin(["", "[]"])
    entries.loc[empty, "label"] = None
    vectors = np.stack([make_gene_label(value) for value in entries.label])
    if not np.isin(vectors, [0, 1]).all():
        raise ValueError("Nonbinary gene carrier labels.")
    frame = pd.DataFrame(vectors.astype(int), columns=genes)
    frame.insert(0, "subject_id", entries.s.astype(int).to_numpy())
    frame["label"] = frame[panel].any(axis=1).astype(int)
    checked = subjects.merge(frame, on="subject_id", suffixes=("_saved", "_entries"), validate="one_to_one")
    if not checked.label_saved.eq(checked.label_entries).all():
        raise ValueError("Entries-table target labels disagree with the saved split labels.")
    return frame[["subject_id", *panel, "label"]]
