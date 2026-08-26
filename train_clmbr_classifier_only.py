import os
import gc
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import meds_reader
import femr

from hf_ehr.config import Event
from hf_ehr.data.tokenization import CLMBRTokenizer

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)


# ============================================================
# SPEED / NUMERICS
# ============================================================

torch.set_float32_matmul_precision("high")
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)


# ============================================================
# PATHS / CONSTANTS
# ============================================================

MEDS_DATABASE_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "MEDS_DATA/MEDS_cohort_reader"
)

ENTRIES_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "v9_gen_data/entries_table_filt_v9.csv"
)

CANCER_PATIENTS_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "survey_data/cancer_subjects.parquet"
)

OUTPUT_DIR = "/home/jupyter/saved_model_clmbr_classifier_only"

EHR_MODEL_NAME = "StanfordShahLab/mamba-tiny-4096-clmbr"

NUM_GENES = 73

MAX_EHR_TOKENS = 2048
KEEP_FIRST_EHR_TOKENS = 200

POS_WEIGHT = 14.0


# ============================================================
# MEDS -> HF EVENTS
# ============================================================

def meds_subject_to_hf_events(subject):

    patient_events = []

    demographic_code_map = {
        "PPI/GenderIdentity_Woman": "Gender/F",
        "PPI/GenderIdentity_Man": "Gender/M",
        "PPI/WhatRaceEthnicity_Asian": "Race/2",
        "PPI/WhatRaceEthnicity_Black": "Race/3",
        "PPI/WhatRaceEthnicity_White": "Race/5",
    }

    allowed_tables = {
        "condition",
        "measurement",
        "procedure",
        "person",
    }

    for meds_event in subject.events:
        properties = dict(meds_event)

        original_code = str(meds_event.code)
        table = properties.get("table")

        if (
            original_code not in demographic_code_map
            and table not in allowed_tables
        ):
            continue

        numeric_value = properties.get("numeric_value")
        text_value = properties.get("text_value")

        value = (
            numeric_value
            if numeric_value is not None
            else text_value
        )

        translated_code = demographic_code_map.get(
            original_code,
            original_code,
        )

        event = Event(
            code=translated_code,
            value=value,
            unit=properties.get("unit"),
            start=meds_event.time,
            end=properties.get("end"),
        )

        patient_events.append(event)

    return patient_events


# ============================================================
# LABEL PARSING
# ============================================================

def to_float32_array(x):

    if isinstance(x, np.ndarray):
        return x.astype(np.float32)

    if isinstance(x, (list, tuple)):
        return np.asarray(
            x,
            dtype=np.float32,
        )

    if isinstance(x, str):

        values = re.findall(
            (
                r"np\.float64\("
                r"([-+]?\d*\.?\d+"
                r"(?:[eE][-+]?\d+)?)"
                r"\)"
            ),
            x,
        )

        if values:
            return np.asarray(
                values,
                dtype=np.float32,
            )

        cleaned = x.strip("[]")

        return np.fromstring(
            cleaned.replace(",", " "),
            sep=" ",
            dtype=np.float32,
        )

    return np.asarray(
        x,
        dtype=np.float32,
    )


def make_gene_label(x):

    if x is None:
        return np.zeros(
            NUM_GENES,
            dtype=np.float32,
        )

    if (
        isinstance(x, (float, np.floating))
        and np.isnan(x)
    ):
        return np.zeros(
            NUM_GENES,
            dtype=np.float32,
        )

    label = to_float32_array(x)

    if label.size == 0:
        return np.zeros(
            NUM_GENES,
            dtype=np.float32,
        )

    label = label.reshape(-1)

    if label.shape[0] != NUM_GENES:
        raise ValueError(
            f"Expected {NUM_GENES} gene labels, "
            f"got {label.shape[0]}."
        )

    return label.astype(np.float32)


# ============================================================
# DATASET
# ============================================================

class PatientEHRDataset(Dataset):

    def __init__(
        self,
        meds_database,
        subject_ids,
        labels_by_subject,
    ):
        self.meds_database = meds_database
        self.subject_ids = [
            int(x)
            for x in subject_ids
        ]
        self.labels_by_subject = labels_by_subject

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, index):

        subject_id = self.subject_ids[index]

        subject = self.meds_database[
            subject_id
        ]

        ehr_events = meds_subject_to_hf_events(
            subject
        )

        return {
            "ehr_events": ehr_events,
            "labels": float(
                self.labels_by_subject[
                    subject_id
                ]
            ),
        }


# ============================================================
# COLLATOR
# ============================================================

@dataclass
class PatientEHRCollator:

    ehr_tokenizer: object
    max_ehr_tokens: int = MAX_EHR_TOKENS

    def __call__(self, features):

        ehr_sequences = []

        for feature in features:

            encoded = self.ehr_tokenizer(
                [
                    feature["ehr_events"]
                ],
                add_special_tokens=True,
                return_tensors="pt",
            )

            ids = encoded[
                "input_ids"
            ].squeeze(0)

            # Preserve the same truncation policy as your original script:
            # first 200 tokens + most recent tail.
            if len(ids) > self.max_ehr_tokens:

                keep_first = min(
                    KEEP_FIRST_EHR_TOKENS,
                    self.max_ehr_tokens,
                )

                keep_last = (
                    self.max_ehr_tokens
                    - keep_first
                )

                if keep_last > 0:
                    ids = torch.cat(
                        [
                            ids[:keep_first],
                            ids[-keep_last:],
                        ]
                    )
                else:
                    ids = ids[:keep_first]

            ehr_sequences.append(ids)

        ehr_pad_token_id = getattr(
            self.ehr_tokenizer,
            "pad_token_id",
            None,
        )

        if ehr_pad_token_id is None:
            ehr_pad_token_id = 0

        ehr_input_ids = pad_sequence(
            ehr_sequences,
            batch_first=True,
            padding_value=ehr_pad_token_id,
        )

        ehr_lengths = torch.tensor(
            [
                len(sequence)
                for sequence in ehr_sequences
            ],
            dtype=torch.long,
        )

        max_ehr_length = ehr_input_ids.shape[1]

        ehr_attention_mask = (
            torch.arange(
                max_ehr_length
            ).unsqueeze(0)
            <
            ehr_lengths.unsqueeze(1)
        ).long()

        labels = torch.tensor(
            [
                feature["labels"]
                for feature in features
            ],
            dtype=torch.float32,
        )

        return {
            "ehr_input_ids": ehr_input_ids,
            "ehr_attention_mask": ehr_attention_mask,
            "labels": labels,
        }


# ============================================================
# FROZEN CLMBR + ONE CLASSIFIER
# ============================================================

class CLMBRClassifierOnly(nn.Module):
    """
    Frozen CLMBR -> last valid token representation -> Linear(hidden, 1).

    Only self.classifier is trainable.
    The Mamba language-model head is bypassed completely.
    """

    def __init__(
        self,
        model_name,
        pos_weight=POS_WEIGHT,
        dropout=0.1,
    ):
        super().__init__()

        self.clmbr = (
            AutoModelForCausalLM
            .from_pretrained(
                model_name,
                trust_remote_code=True,
            )
        )

        if not hasattr(self.clmbr, "backbone"):
            raise RuntimeError(
                "CLMBR model does not expose `.backbone`; "
                "expected a MambaForCausalLM-style model."
            )

        # Do not construct decoding caches for full-sequence classification.
        if hasattr(self.clmbr.config, "use_cache"):
            self.clmbr.config.use_cache = False

        if (
            hasattr(self.clmbr.backbone, "config")
            and hasattr(
                self.clmbr.backbone.config,
                "use_cache",
            )
        ):
            self.clmbr.backbone.config.use_cache = False

        # Freeze ALL pretrained CLMBR weights.
        for param in self.clmbr.parameters():
            param.requires_grad = False

        hidden_size = getattr(
            self.clmbr.config,
            "hidden_size",
            None,
        )

        if hidden_size is None:
            hidden_size = getattr(
                self.clmbr.config,
                "d_model",
                None,
            )

        if hidden_size is None:
            raise RuntimeError(
                "Could not determine CLMBR hidden size."
            )

        self.hidden_size = int(hidden_size)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            self.hidden_size,
            1,
        )

        self.register_buffer(
            "pos_weight",
            torch.tensor(
                float(pos_weight),
                dtype=torch.float32,
            ),
        )

        self.clmbr.eval()

    def train(self, mode=True):
        # Trainer calls model.train(); keep only classifier/dropout in train mode.
        super().train(mode)
        self.clmbr.eval()
        return self

    def forward(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        labels=None,
    ):

        # Frozen feature extractor: no graph through CLMBR.
        with torch.no_grad():
            outputs = self.clmbr.backbone(
                input_ids=ehr_input_ids,
                attention_mask=ehr_attention_mask,
                return_dict=True,
            )

            hidden_states = outputs.last_hidden_state

            # Last NON-PADDING token for each patient.
            last_indices = (
                ehr_attention_mask
                .sum(dim=1)
                .clamp(min=1)
                - 1
            )

            batch_indices = torch.arange(
                hidden_states.shape[0],
                device=hidden_states.device,
            )

            patient_embedding = hidden_states[
                batch_indices,
                last_indices,
            ]

        # Keep the tiny classifier in its own parameter dtype.
        classifier_input = patient_embedding.to(
            dtype=self.classifier.weight.dtype
        )

        logits = self.classifier(
            self.dropout(
                classifier_input
            )
        ).squeeze(-1)

        loss = None

        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(
                logits.float(),
                labels.float(),
                pos_weight=self.pos_weight,
            )

        return {
            "loss": loss,
            "logits": logits,
        }


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_pred):

    predictions = eval_pred.predictions
    labels = np.asarray(
        eval_pred.label_ids
    ).reshape(-1)

    if isinstance(
        predictions,
        (tuple, list),
    ):
        predictions = predictions[0]

    logits = np.asarray(
        predictions
    ).reshape(-1)

    if np.unique(labels).size == 2:
        roc_auc = float(
            roc_auc_score(
                labels,
                logits,
            )
        )
    else:
        roc_auc = np.nan

    if np.any(labels == 1):
        pr_auc = float(
            average_precision_score(
                labels,
                logits,
            )
        )
    else:
        pr_auc = np.nan

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    rank = int(
        os.environ.get(
            "RANK",
            "0",
        )
    )

    if rank == 0:
        print(
            f"FEMR version: "
            f"{femr.__version__}",
            flush=True,
        )

    # --------------------------------------------------------
    # MEDS DATABASE
    # --------------------------------------------------------

    database = (
        meds_reader
        .SubjectDatabase(
            MEDS_DATABASE_PATH
        )
    )

    if rank == 0:
        print(
            "Opened MEDS database",
            flush=True,
        )

    # --------------------------------------------------------
    # COHORT / LABEL SOURCE
    # --------------------------------------------------------

    entries_v9 = pd.read_csv(
        ENTRIES_PATH,
        usecols=[
            "s",
            "label",
        ],
    )

    cancer_patients = pd.read_parquet(
        CANCER_PATIENTS_PATH,
        columns=[
            "person_id",
        ],
    )

    meds_subject_set = {
        int(x)
        for x in database
    }

    cancer_subject_set = {
        int(x)
        for x in cancer_patients[
            "person_id"
        ].dropna().values
    }

    total_subjects = sorted(
        meds_subject_set
        &
        cancer_subject_set
    )

    positive_subjects = (
        set(
            entries_v9[
                "s"
            ].astype(int).values
        )
        &
        set(total_subjects)
    )

    prevalence = (
        len(positive_subjects)
        / len(total_subjects)
    )

    if rank == 0:
        print(
            "Cancer subjects with MEDS: "
            f"{len(total_subjects):,}",
            flush=True,
        )
        print(
            "Positive prevalence: "
            f"{prevalence:.6f}",
            flush=True,
        )

    # --------------------------------------------------------
    # SPLIT
    # Preserve the original script's seeds/order.
    # --------------------------------------------------------

    train_ids, temp_ids = train_test_split(
        total_subjects,
        test_size=0.30,
        random_state=97,
    )

    test_ids, val_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=87,
    )

    if rank == 0:
        print(
            f"Train: {len(train_ids):,} | "
            f"Val: {len(val_ids):,} | "
            f"Test: {len(test_ids):,}",
            flush=True,
        )

    # --------------------------------------------------------
    # OVERALL BINARY LABEL ONLY
    # --------------------------------------------------------

    labels_df = (
        pd.DataFrame(
            {
                "s": total_subjects
            }
        )
        .merge(
            entries_v9,
            how="left",
            on="s",
        )
    )

    labels_df["label"] = (
        labels_df[
            "label"
        ].apply(
            make_gene_label
        )
    )

    labels = {
        int(row.s): float(
            np.sum(row.label) > 0
        )
        for row in labels_df.itertuples(
            index=False
        )
    }

    del entries_v9
    del labels_df
    del cancer_patients
    del meds_subject_set
    del cancer_subject_set
    gc.collect()

    # --------------------------------------------------------
    # TOKENIZER / DATASETS
    # --------------------------------------------------------

    tokenizer = (
        CLMBRTokenizer
        .from_pretrained(
            EHR_MODEL_NAME
        )
    )

    train_dataset = PatientEHRDataset(
        database,
        train_ids,
        labels,
    )

    val_dataset = PatientEHRDataset(
        database,
        val_ids,
        labels,
    )

    test_dataset = PatientEHRDataset(
        database,
        test_ids,
        labels,
    )

    collator = PatientEHRCollator(
        ehr_tokenizer=tokenizer,
        max_ehr_tokens=MAX_EHR_TOKENS,
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    if rank == 0:
        print(
            "Loading frozen CLMBR...",
            flush=True,
        )

    model = CLMBRClassifierOnly(
        EHR_MODEL_NAME,
        pos_weight=POS_WEIGHT,
        dropout=0.1,
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    classifier_params = sum(
        p.numel()
        for p in model.classifier.parameters()
    )

    if trainable_params != classifier_params:
        raise RuntimeError(
            "Parameters outside the classifier are trainable."
        )

    if rank == 0:
        print(
            f"CLMBR hidden size: "
            f"{model.hidden_size}",
            flush=True,
        )
        print(
            f"Trainable parameters: "
            f"{trainable_params:,}",
            flush=True,
        )
        print(
            f"Classifier parameters: "
            f"{classifier_params:,}",
            flush=True,
        )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    training_config = TrainingArguments(
        output_dir=OUTPUT_DIR,
        save_safetensors=False,

        num_train_epochs=20,
        learning_rate=7e-4,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        max_grad_norm=0.0,

        optim="adamw_torch_fused",

        fp16=False,
        bf16=True,
        tf32=True,

        per_device_train_batch_size=6,
        per_device_eval_batch_size=6,

        remove_unused_columns=False,

        dataloader_num_workers=2,
        dataloader_prefetch_factor=2,
        dataloader_persistent_workers=True,
        dataloader_pin_memory=True,

        logging_strategy="steps",
        logging_steps=50,
        logging_first_step=True,

        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="pr_auc",
        greater_is_better=True,
        save_total_limit=2,

        # Frozen CLMBR parameters have requires_grad=False, so DDP does not
        # expect gradients for them. The classifier parameters are all used.
        ddp_find_unused_parameters=False,

        report_to="mlflow",
        run_name="clmbr_classifier_only",

        seed=42,
        torch_compile=False,
    )

    trainer = Trainer(
        model=model,
        args=training_config,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    if rank == 0:
        print(
            "Starting classifier-only CLMBR training...",
            flush=True,
        )

    trainer.train()

    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )

    if rank == 0:
        print(
            test_metrics,
            flush=True,
        )

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True,
        )

        # Save the ONLY learned weights separately for easy reuse.
        torch.save(
            model.classifier.state_dict(),
            os.path.join(
                OUTPUT_DIR,
                "best_classifier.pt",
            ),
        )

        torch.save(
            {
                "ehr_model_name": EHR_MODEL_NAME,
                "hidden_size": model.hidden_size,
                "max_ehr_tokens": MAX_EHR_TOKENS,
                "keep_first_ehr_tokens": KEEP_FIRST_EHR_TOKENS,
                "pos_weight": POS_WEIGHT,
            },
            os.path.join(
                OUTPUT_DIR,
                "classifier_config.pt",
            ),
        )

        print(
            f"Saved classifier artifacts to {OUTPUT_DIR}",
            flush=True,
        )


if __name__ == "__main__":
    main()
