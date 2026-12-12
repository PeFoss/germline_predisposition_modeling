"""Gauss-Legendre IG over MedRep embeddings with fixed surveys and text context."""

from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from ..data.loading import collate
from ..model.adapter import PreparedInputs
from ..utils.io import ObservationWriter
from .summaries import summarize_values


def integrate(prepared, steps, internal_batch_size):
    """Return per-occurrence signed IG and a completeness diagnostic.

    The baseline replaces ALL MedRep vectors by zero. Mask, positions, visit
    dates, demographic text, and survey context are held fixed. Sum over every
    embedding dimension and every MedRep occurrence to test completeness.
    """
    vectors = prepared.vectors.detach().float()
    with torch.no_grad():
        full = float(prepared.forward()[0])
        baseline = float(prepared.forward(vectors=torch.zeros_like(vectors))[0])
    if not len(vectors):
        return np.empty(0), full, baseline, 0.0
    # Captum's leading dimension indexes patients / interpolation points.
    # Keep all occurrences of this patient together as one attribution input.
    inputs = vectors.unsqueeze(0)

    def forward(points):
        repeated = prepared.repeat_single(points.shape[0])
        return repeated.forward(vectors=points.reshape(-1, vectors.shape[-1]))

    with torch.enable_grad():
        attributions, convergence_delta = IntegratedGradients(forward).attribute(
            inputs,
            baselines=torch.zeros_like(inputs),
            n_steps=steps,
            method="gausslegendre",
            internal_batch_size=internal_batch_size,
            return_convergence_delta=True,
        )
    scores = attributions[0].sum(dim=-1).detach().cpu().numpy()
    if not np.isfinite(scores).all() or not np.isfinite([full, baseline]).all():
        raise FloatingPointError("Non-finite IG scores or endpoint logits.")
    delta = float(convergence_delta.detach().cpu().reshape(-1)[0])
    return scores, full, baseline, delta


def analyze_ig(model, records, vectors, tokenizers, features, settings, device, folder):
    diagnostics = []
    occurrence_columns = ["subject_id", "medrep_row", "ehr_position", "signed_ig"]
    patient_columns = [
        "subject_id",
        "medrep_row",
        "n_occurrences",
        "signed_ig",
        "absolute_signed_ig",
    ]
    with ObservationWriter(
        folder / "ig_occurrences.parquet", occurrence_columns
    ) as occurrences, ObservationWriter(
        folder / "ig_patient_tokens.parquet", patient_columns
    ) as patients:
        for index, record in enumerate(records, 1):
            prepared = PreparedInputs.from_batch(
                model, collate([record], vectors, tokenizers), device
            )
            scores, full, baseline, delta = integrate(
                prepared, settings.ig_steps, settings.ig_batch_size
            )
            occurrences.add(
                [
                    (record.subject_id, row, position, float(score))
                    for row, position, score in zip(record.rows, record.positions, scores)
                ]
            )
            grouped = defaultdict(list)
            for row, score in zip(record.rows, scores):
                grouped[row].append(float(score))
            patients.add(
                [
                    (record.subject_id, row, len(values), sum(values), abs(sum(values)))
                    for row, values in grouped.items()
                ]
            )
            difference = full - baseline
            good = abs(delta) <= settings.ig_atol + settings.ig_rtol * abs(difference)
            diagnostics.append(
                {
                    "subject_id": record.subject_id,
                    "full_logit": full,
                    "zero_medrep_baseline_logit": baseline,
                    "logit_difference": difference,
                    "sum_ig": float(scores.sum()),
                    "completeness_delta": delta,
                    "relative_completeness_error": abs(delta) / max(abs(difference), 1e-8),
                    "within_tolerance": bool(good),
                    "n_occurrences": len(scores),
                    "ig_steps": settings.ig_steps,
                    "ig_implementation": "captum.attr.IntegratedGradients",
                    "integration_method": "gausslegendre",
                }
            )
            if index == 1 or index % 25 == 0:
                print(f"Integrated gradients: {index:,}/{len(records):,} patients", flush=True)
    pd.DataFrame(diagnostics).to_csv(folder / "ig_completeness.csv", index=False)
    summary = summarize_values(folder / "ig_patient_tokens.parquet", features, "signed_ig", "ig", settings)
    summary.to_csv(folder / "ig_feature_summary.csv", index=False)
    return summary
