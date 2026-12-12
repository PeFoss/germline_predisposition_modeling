"""Use saved holdout IDs and reconstruct the exact retained baseline inputs."""

from dataclasses import dataclass
from pathlib import Path
import gzip
import json
import re
import numpy as np
import pandas as pd
import torch
from germline_ablation.config import Settings, Experiment
from germline_ablation.config.constants import MEDREP_TOKEN
from germline_ablation.data.records import build_patient_record
from germline_ablation.data.tokenization import tokenize_ehr


@dataclass
class PatientRecord:
    subject_id: int
    label: int
    cutoff_date: str | None
    ehr_ids: list
    survey_ids: list
    positions: list
    rows: list
    dates: list


def read_model_config(folder, period):
    path = Path(folder) / "config.json"
    data = json.loads(path.read_text())
    values = dict(data["experiment"])
    values["tables"] = tuple(values["tables"])
    experiment = Experiment(**values)
    if (
        experiment.period != period
        or not experiment.use_ehr
        or not experiment.use_survey
        or experiment.train_non_cancer
        or experiment.projection
        or set(experiment.tables) != {"condition", "drug_exposure"}
    ):
        raise ValueError(
            f"{folder} is not the cancer-trained conditions+medications+survey baseline for {period}."
        )
    return data, Settings(**data["settings"]), experiment


def read_holdouts(path, cohorts, split, sample_size, seed):
    frame = pd.read_csv(path)
    required = {"subject_id", "cohort", "split", "label", "first_malignancy_date"}
    if required - set(frame):
        raise ValueError(f"Saved split CSV lacks {required-set(frame)}")
    if frame.subject_id.duplicated().any():
        raise ValueError("Saved splits contain duplicate patient IDs.")
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Saved split labels must be binary.")
    selected = {}
    training = set(frame.loc[frame.split == "train", "subject_id"].astype(int))
    for cohort in cohorts:
        part = (
            frame[(frame.cohort == cohort) & (frame.split == split)]
            .sort_values("subject_id")
            .copy()
        )
        if sample_size > 0 and len(part) > sample_size:
            offset = {"cancer": 0, "non_cancer": 1}[cohort]
            part = part.sample(sample_size, random_state=seed + offset).sort_values("subject_id")
        if part.empty:
            raise ValueError(f"No saved {cohort}/{split} patients.")
        if set(part.subject_id.astype(int)) & training:
            raise ValueError("Analysis patients overlap training.")
        part["first_malignancy_date"] = pd.to_datetime(
            part.first_malignancy_date, errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        if cohort == "cancer" and part.first_malignancy_date.isna().any():
            raise ValueError("Cancer holdouts need saved malignancy dates.")
        selected[cohort] = part
    return selected


def rendered_visit_dates(text, rows):
    dates = []
    for line in text.splitlines():
        match = re.match(r"^(\d{4}-\d{2}-\d{2}|UNKNOWN_DATE)\s", line)
        if match:
            dates.extend([match.group(1)] * line.count(MEDREP_TOKEN))
    if len(dates) != len(rows):
        raise ValueError("Rendered visit-date/MedRep occurrence alignment failed.")
    return dates


def prepare_records(frame, cfg, experiment, database, lookup, tokenizers, survey_map):
    result = []
    for index, item in enumerate(frame.itertuples(index=False), 1):
        subject = int(item.subject_id)
        cutoff = None if pd.isna(item.first_malignancy_date) else str(item.first_malignancy_date)
        if subject not in survey_map:
            raise ValueError(f"Missing survey for saved patient {subject}")
        date = (
            pd.Timestamp(cutoff).date()
            if experiment.period == "pre_malignancy" and cutoff
            else None
        )
        text, rows = build_patient_record(
            database[subject], lookup, experiment.tables, date, cfg.max_events
        )
        dates = rendered_visit_dates(text, rows)
        ids, retained = tokenize_ehr(text, rows, tokenizers["ehr"], cfg.max_ehr_tokens)
        retained_rows = [int(r) for _, r in retained]
        if retained_rows != rows[: len(retained_rows)]:
            raise ValueError("Token truncation changed MedRep occurrence ordering unexpectedly.")
        survey_ids = tokenizers["survey"](
            survey_map[subject],
            truncation=True,
            max_length=cfg.max_survey_tokens,
            return_attention_mask=False,
        )["input_ids"]
        result.append(
            PatientRecord(
                subject,
                int(item.label),
                cutoff,
                ids,
                list(survey_ids),
                [int(p) for p, _ in retained],
                retained_rows,
                dates[: len(retained_rows)],
            )
        )
        if index % 100 == 0:
            print(f"Prepared {experiment.period}: {index:,}/{len(frame):,} patients", flush=True)
    return result


def save_records(path, records):
    from dataclasses import asdict

    with gzip.open(path, "wt") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record)) + "\n")


def load_records(path):
    with gzip.open(path, "rt") as handle:
        return [PatientRecord(**json.loads(line)) for line in handle]


def collate(records, vectors, tokenizers):
    batch = {}
    for prefix, attr, tokenizer in [
        ("ehr", "ehr_ids", tokenizers["ehr"]),
        ("survey", "survey_ids", tokenizers["survey"]),
    ]:
        length = max(len(getattr(r, attr)) for r in records)
        ids = torch.full((len(records), length), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, record in enumerate(records):
            values = getattr(record, attr)
            ids[i, : len(values)] = torch.tensor(values)
            mask[i, : len(values)] = 1
        batch[prefix + "_input_ids"] = ids
        batch[prefix + "_attention_mask"] = mask
    positions = [(i, p) for i, r in enumerate(records) for p in r.positions]
    rows = [row for r in records for row in r.rows]
    batch["medrep_positions"] = torch.tensor(positions, dtype=torch.long).reshape(-1, 2)
    batch["medrep_vectors"] = torch.from_numpy(
        np.asarray(vectors[np.asarray(rows, dtype=np.int64)], dtype=np.float32).copy()
    )
    return batch
