"""Cohort-specific metric lines shared by training and final result logs."""

from __future__ import annotations


def log_metrics(log, prefix, metrics):
    log(
        f"{prefix} | loss={metrics['loss']:.6f} | roc_auc={metrics['roc_auc']:.6f} | "
        f"pr_auc={metrics['pr_auc']:.6f} | n_pos={metrics['n_pos']} | n_controls={metrics['n_controls']}"
    )
    log(
        prefix
        + " per-gene | "
        + " | ".join(
            f"{gene}: roc_auc={m['roc_auc']:.6f}, pr_auc={m['pr_auc']:.6f}, n_pos={m['n_pos']}, n_controls={m['n_controls']}"
            for gene, m in metrics["per_gene"].items()
        ),
        console=False,
    )
