"""Compare final-pool weight per token and total mass across input sources."""

import pandas as pd
from .uncertainty import mean_interval, stable_seed

MODALITIES = ("survey_soft_tokens", "medrep_tokens", "ehr_non_medrep_tokens")


def patient_modalities(record, index, captured, soft_count):
    weights = captured["attention"][index].detach().cpu().numpy()
    valid = captured["mask"][index].detach().cpu().numpy().astype(bool)
    groups = {
        "survey_soft_tokens": list(range(1, 1+soft_count)),
        "medrep_tokens": [p+soft_count for p in record.positions],
    }
    occupied = set(groups["survey_soft_tokens"]) | set(groups["medrep_tokens"])
    groups["ehr_non_medrep_tokens"] = [p for p in range(len(valid)) if valid[p] and p not in occupied]
    results = []
    for modality, positions in groups.items():
        positions = [p for p in positions if valid[p]]
        mass = float(weights[positions].sum()) if positions else 0.0
        count = len(positions)
        results.append({
            "subject_id": record.subject_id, "modality": modality,
            "n_tokens": count, "n_valid_pool_tokens": int(valid.sum()),
            "attention_mass": mass,
            "attention_mean": mass/count if count else float("nan"),
            "attention_over_uniform": mass*int(valid.sum())/count if count else float("nan"),
        })
    return results


def summarize_modalities(data, settings):
    rows = []
    for modality in MODALITIES:
        part = data[data.modality == modality]
        row = {"modality": modality, "n_analyzed_patients": len(part),
               "n_patients_with_tokens": int((part.n_tokens > 0).sum()),
               "mean_token_count": float(part.n_tokens.mean())}
        for metric in ("attention_mean", "attention_over_uniform", "attention_mass"):
            stats = mean_interval(part[metric], settings.bootstrap_repetitions,
                                  stable_seed(settings.seed, modality, metric))
            row.update({f"{metric}_{k}":v for k,v in stats.items()})
        rows.append(row)
    return pd.DataFrame(rows)
