"""Evaluation forward passes, sample-weighted losses, and prediction collection."""

from __future__ import annotations

import numpy as np
import torch
from .metrics import compute_metrics


def model_inputs(batch, device):
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if key not in {"subject_ids", "gene_labels"}
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    arrays = {name: [] for name in ("subject_ids", "labels", "logits", "gene_labels")}
    total_loss, n = 0.0, 0
    for batch in loader:
        outputs = model(**model_inputs(batch, device))
        count = len(batch["labels"])
        total_loss += float(outputs["loss"]) * count
        n += count
        for name in arrays:
            value = outputs["logits"].float().cpu() if name == "logits" else batch[name]
            arrays[name].append(value.numpy())
    arrays = {name: np.concatenate(parts) for name, parts in arrays.items()}
    metrics = compute_metrics(arrays["labels"], arrays["logits"], arrays["gene_labels"])
    metrics["loss"] = total_loss / n
    return metrics, arrays
