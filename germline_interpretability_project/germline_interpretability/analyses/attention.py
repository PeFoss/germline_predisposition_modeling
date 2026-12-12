"""One native final-pool pass supplies attention, predictions, and patient representations."""

import numpy as np
import pandas as pd
import torch
from ..data.loading import collate
from ..model.adapter import PreparedInputs
from ..utils.io import ObservationWriter
from .summaries import summarize_values
from .modalities import patient_modalities, summarize_modalities

ATTENTION_COLUMNS = [
    "subject_id",
    "label",
    "medrep_row",
    "ehr_position",
    "fusion_position",
    "visit_date",
    "attention_weight",
    "attention_over_uniform",
    "n_valid_pool_tokens",
]


@torch.no_grad()
def collect_forward(model, records, vectors, tokenizers, features, settings, device, folder):
    subjects = []
    modalities = []
    representations = {key: [] for key in ["backbone_mean", "backbone_cls", "pooled"]}
    soft_count = model.cfg.num_soft_tokens if model.experiment.use_survey else 0
    with ObservationWriter(folder / "attention_occurrences.parquet", ATTENTION_COLUMNS) as writer:
        for start in range(0, len(records), settings.batch_size):
            items = records[start : start + settings.batch_size]
            batch = collate(items, vectors, tokenizers)
            prepared = PreparedInputs.from_batch(model, batch, device)
            captured = prepared.forward(capture=True)
            valid = captured["mask"]
            counts = valid.sum(dim=1)
            hidden = captured["hidden"]
            representations["backbone_mean"].append(
                ((hidden * valid[:, :, None]).sum(dim=1) / counts[:, None]).cpu().numpy()
            )
            representations["backbone_cls"].append(hidden[:, 0].cpu().numpy())
            representations["pooled"].append(captured["pooled"].cpu().numpy())
            observations = []
            for i, record in enumerate(items):
                modalities.extend(patient_modalities(record, i, captured, soft_count))
                logit = float(captured["logits"][i])
                prob = float(torch.sigmoid(captured["logits"][i]))
                subjects.append(
                    {
                        "subject_id": record.subject_id,
                        "label": record.label,
                        "logit": logit,
                        "probability": prob,
                        "predicted_positive": int(prob >= settings.prediction_threshold),
                        "n_retained_medrep_occurrences": len(record.rows),
                        "first_malignancy_date": record.cutoff_date,
                    }
                )
                for position, row, date in zip(record.positions, record.rows, record.dates):
                    fusion_position = position + soft_count
                    weight = float(captured["attention"][i, fusion_position])
                    observations.append(
                        (
                            record.subject_id,
                            record.label,
                            row,
                            position,
                            fusion_position,
                            date,
                            weight,
                            weight * int(counts[i]),
                            int(counts[i]),
                        )
                    )
            writer.add(observations)
            if start % max(settings.batch_size, 100) == 0:
                print(f"Forward/attention: {start+len(items):,}/{len(records):,}", flush=True)
    predictions = pd.DataFrame(subjects)
    modality_frame = pd.DataFrame(modalities)
    modality_frame.to_csv(folder / "modality_attention_patients.csv", index=False)
    summarize_modalities(modality_frame, settings).to_csv(folder / "modality_attention_summary.csv", index=False)
    predictions.to_csv(folder / "patient_predictions.csv", index=False)
    representations = {key: np.concatenate(values) for key, values in representations.items()}
    np.savez_compressed(
        folder / "patient_representations.npz",
        subject_ids=predictions.subject_id.to_numpy(),
        **representations,
    )
    summary = summarize_values(
        folder / "attention_occurrences.parquet", features, "attention_over_uniform", "attention", settings
    )
    summary.to_csv(folder / "attention_feature_summary.csv", index=False)
    return predictions, representations, summary
