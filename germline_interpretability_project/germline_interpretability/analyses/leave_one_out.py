"""Conditional leave-one-concept-out logit effects; these are not coalition SHAP values."""

import numpy as np
import torch
from ..data.loading import collate
from ..model.adapter import PreparedInputs
from ..utils.io import ObservationWriter
from .summaries import summarize_values

LOO_COLUMNS = [
    "subject_id",
    "medrep_row",
    "removed_occurrences",
    "full_logit",
    "without_logit",
    "logit_delta",
    "full_probability",
    "without_probability",
    "probability_delta",
]


@torch.no_grad()
def analyze_loo(model, records, vectors, tokenizers, features, settings, device, folder):
    selected = set(features.medrep_row.astype(int))
    with ObservationWriter(folder / "loo_patient_tokens.parquet", LOO_COLUMNS) as writer:
        for index, record in enumerate(records, 1):
            prepared = PreparedInputs.from_batch(
                model, collate([record], vectors, tokenizers), device
            )
            full = prepared.forward()[0]
            candidates = sorted(set(record.rows) & selected)
            for start in range(0, len(candidates), settings.loo_batch_size):
                rows = candidates[start : start + settings.loo_batch_size]
                repeated = prepared.repeat_single(len(rows))
                mask = repeated.ehr_mask.clone()
                counts = []
                for j, row in enumerate(rows):
                    positions = [p for p, r in zip(record.positions, record.rows) if r == row]
                    mask[j, positions] = 0
                    counts.append(len(positions))
                without = repeated.forward(ehr_mask=mask)
                observations = []
                for j, row in enumerate(rows):
                    full_prob = float(torch.sigmoid(full))
                    without_prob = float(torch.sigmoid(without[j]))
                    observations.append(
                        (
                            record.subject_id,
                            row,
                            counts[j],
                            float(full),
                            float(without[j]),
                            float(full - without[j]),
                            full_prob,
                            without_prob,
                            full_prob - without_prob,
                        )
                    )
                writer.add(observations)
            if index == 1 or index % 25 == 0:
                print(f"Leave-one-out: {index:,}/{len(records):,} patients", flush=True)
    summary = summarize_values(
        folder / "loo_patient_tokens.parquet", features, "logit_delta", "loo", settings
    )
    summary.to_csv(folder / "loo_feature_summary.csv", index=False)
    return summary
