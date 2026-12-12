"""Binary and per-gene ROC-AUC/AP scored separately within each evaluation cohort."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from ..config.constants import GENE_NAMES


def binary_metrics(labels, logits):
    labels, logits = np.asarray(labels), np.asarray(logits)
    has_both = len(labels) > 0 and np.unique(labels).size == 2
    return {
        "roc_auc": float(roc_auc_score(labels, logits)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(labels, logits)) if has_both else float("nan"),
        "n_patients": int(len(labels)),
        "n_pos": int(np.sum(labels == 1)),
        "n_controls": int(np.sum(labels == 0)),
        "prevalence": float(np.mean(labels)) if len(labels) else float("nan"),
    }


def compute_metrics(labels, logits, genes):
    metrics = binary_metrics(labels, logits)
    controls = np.sum(genes, axis=1) == 0
    metrics["per_gene"] = {}
    for index, gene in enumerate(GENE_NAMES):
        carriers = genes[:, index] == 1
        comparison = carriers | controls
        metrics["per_gene"][gene] = binary_metrics(
            carriers[comparison].astype(int), logits[comparison]
        )
    return metrics
