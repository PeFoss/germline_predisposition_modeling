import os
import re
import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import meds_reader

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer, Trainer, TrainingArguments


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

OUTPUT_DIR = "/home/jupyter/saved_model_modernbert_medrep"

MODEL_NAME = "Simonlee711/Clinical_ModernBERT"

# Existing MedRep / OMOP vocabulary files.
MEDREP_DIR = os.environ.get(
    "MEDREP_DIR",
    "/home/jupyter/workspace/data_bucket/MedRep",
)

OMOP_VOCAB_DIR = os.environ.get(
    "OMOP_VOCAB_DIR",
    os.path.join(
        MEDREP_DIR,
        "vocabulary_download_v5_{21bf8e1b-0d7d-4ca1-8dc3-dcda1e509342}_1786553102815",
    ),
)

OMOP_CONCEPT_PATH = os.environ.get(
    "OMOP_CONCEPT_PATH",
    os.path.join(OMOP_VOCAB_DIR, "CONCEPT.csv"),
)

MEDREP_INDEX_PATH = os.environ.get(
    "MEDREP_INDEX_PATH",
    os.path.join(MEDREP_DIR, "concept_idx.csv"),
)

MEDREP_EMBEDDINGS_PATH = os.environ.get(
    "MEDREP_EMBEDDINGS_PATH",
    os.path.join(MEDREP_DIR, "concept_representation_medrep.npy"),
)

# Derived cache only. It is built from CONCEPT.csv + concept_idx.csv and is
# not an external input file. Delete it if either source file changes.
MEDREP_LOOKUP_CACHE_PATH = os.environ.get(
    "MEDREP_LOOKUP_CACHE_PATH",
    os.path.join(MEDREP_DIR, "omop_source_code_to_medrep_row_singlecol_idx.parquet"),
)

NUM_GENES = 73
POS_WEIGHT = 14.0
MAX_LENGTH = 2048
KEEP_FIRST_TOKENS = 200

# Tables to include from MEDS.
ALLOWED_TABLES = {
    "condition",
    "measurement",
    "procedure",
    "person",
}

# One special placeholder is inserted into the text for every medical code
# that has a MedRep vector. Its normal token embedding is replaced by MedRep.
MEDREP_TOKEN = "<MEDREP>"


# ============================================================
# LABEL PARSING
# ============================================================

def to_float32_array(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float32)

    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32)

    if isinstance(x, str):
        values = re.findall(
            r"np\.float64\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)",
            x,
        )

        if values:
            return np.asarray(values, dtype=np.float32)

        cleaned = x.strip("[]")
        return np.fromstring(
            cleaned.replace(",", " "),
            sep=" ",
            dtype=np.float32,
        )

    return np.asarray(x, dtype=np.float32)


def make_gene_label(x):
    if x is None:
        return np.zeros(NUM_GENES, dtype=np.float32)

    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return np.zeros(NUM_GENES, dtype=np.float32)

    label = to_float32_array(x).reshape(-1)

    if label.size == 0:
        return np.zeros(NUM_GENES, dtype=np.float32)

    if label.shape[0] != NUM_GENES:
        raise ValueError(
            f"Expected {NUM_GENES} gene labels, got {label.shape[0]}."
        )

    return label.astype(np.float32)


# ============================================================
# MEDREP LOOKUP
# ============================================================

def _find_column(df, candidates, required=False):
    lower_to_real = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower_to_real:
            return lower_to_real[candidate.lower()]

    if required:
        raise ValueError(
            f"Could not find any of {candidates} in columns: {list(df.columns)}"
        )

    return None


def normalize_vocab(vocab):
    if vocab is None:
        return ""

    v = str(vocab).strip().upper()

    aliases = {
        "ICD-10-CM": "ICD10CM",
        "ICD10-CM": "ICD10CM",
        "ICD-9-CM": "ICD9CM",
        "ICD9-CM": "ICD9CM",
        "SNOMEDCT_US": "SNOMED",
        "SNOMEDCT": "SNOMED",
        "RXNORM": "RXNORM",
    }

    return aliases.get(v, v)


def normalize_source_code(code):
    if code is None:
        return ""

    value = str(code).strip()

    # Athena concept_code matching is effectively string matching within a
    # vocabulary. Upper-casing both sides makes the lookup robust to casing
    # differences without changing punctuation such as decimal points.
    return value.upper()


def canonical_concept_id(value):
    """Convert concept IDs from either CSV into the same string key."""
    if value is None or pd.isna(value):
        return None

    s = str(value).strip()

    if not s:
        return None

    # Handle values read as e.g. 12345.0.
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]

    # MedRep concept_idx.csv can contain entries with suffixes such as
    # 12345_0. The OMOP concept ID is the leading integer. The physical CSV
    # row remains the embedding row; the suffix is NOT used as an array index.
    match = re.match(r"^(\d+)", s)
    if match:
        return match.group(1)

    return s


def _detect_delimiter(path):
    """Athena exports are commonly tab-delimited despite the .csv suffix."""
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()

    if header.count("\t") > header.count(","):
        return "\t"

    return ","


def extract_vocab_and_source_code(meds_event, properties):
    """
    Return the vocabulary_id and source_code used for the OMOP CONCEPT lookup.

    Prefer explicit MEDS properties when present. If this MEDS export stores
    codes as VOCABULARY_ID/source_code (for example ICD10CM/E11.9), parse the
    same information from meds_event.code.
    """
    vocabulary_id = (
        properties.get("vocabulary_id")
        or properties.get("source_vocabulary_id")
        or properties.get("source_vocabulary")
        or properties.get("vocabulary")
    )

    source_code = (
        properties.get("source_code")
        or properties.get("concept_code")
    )

    raw_code = str(meds_event.code).strip()

    if "/" in raw_code:
        parsed_vocab, parsed_code = raw_code.split("/", 1)

        if vocabulary_id is None:
            vocabulary_id = parsed_vocab

        if source_code is None:
            source_code = parsed_code

    elif source_code is None:
        source_code = raw_code

    return vocabulary_id, source_code


class MedRepLookup:
    """
    Exact lookup chain used by this project:

      (vocabulary_id, source_code)
          -> CONCEPT.csv
          -> concept_id
          -> physical row containing concept_id in concept_idx.csv
          -> concept_representation_medrep.npy[physical_row]

    The MedRep representation matrix is memory-mapped. Only vectors appearing
    in the current batch are materialized.
    """

    def __init__(
        self,
        concept_path,
        index_path,
        embeddings_path,
        cache_path=None,
    ):
        self.concept_path = str(concept_path)
        self.index_path = str(index_path)
        self.embeddings_path = str(embeddings_path)
        self.cache_path = str(cache_path) if cache_path else None

        for path, label in (
            (self.concept_path, "OMOP CONCEPT.csv"),
            (self.index_path, "MedRep concept_idx.csv"),
            (self.embeddings_path, "MedRep embedding matrix"),
        ):
            if not os.path.exists(path):
                raise FileNotFoundError(f"{label} not found: {path}")

        self.embeddings = np.load(
            self.embeddings_path,
            mmap_mode="r",
        )

        if self.embeddings.ndim != 2:
            raise ValueError(
                "Expected a 2-D MedRep embedding matrix, got "
                f"shape={self.embeddings.shape}"
            )

        self.embedding_dim = int(self.embeddings.shape[1])

        # ----------------------------------------------------
        # concept_idx.csv: ONE COLUMN ONLY.
        #
        # The value in each row is the OMOP concept ID and the physical
        # zero-based row number is the row in concept_representation_medrep.npy.
        #
        # We intentionally do NOT look for an index/row column because there
        # isn't one. We also handle both possible file layouts:
        #   1) one-column CSV with a header (for example "concept_id")
        #   2) one-column CSV with no header
        # ----------------------------------------------------
        index_raw = pd.read_csv(
            self.index_path,
            header=None,
            usecols=[0],
            dtype=str,
        )

        n_embedding_rows = int(self.embeddings.shape[0])

        if len(index_raw) == n_embedding_rows:
            # Headerless file: every CSV line is a concept ID.
            concept_values = index_raw.iloc[:, 0].reset_index(drop=True)

        elif len(index_raw) == n_embedding_rows + 1:
            # Headered file: the first CSV line is the column name.
            concept_values = (
                index_raw.iloc[1:, 0]
                .reset_index(drop=True)
            )

        else:
            raise ValueError(
                "concept_idx.csv must contain exactly one concept ID per "
                "MedRep embedding row. Got "
                f"{len(index_raw):,} CSV lines and "
                f"{n_embedding_rows:,} embedding rows. "
                "Expected either exactly the same number of lines "
                "(no header) or one extra line (header)."
            )

        self.concept_to_row = {}

        for physical_row, concept_value in enumerate(concept_values):
            concept_id = canonical_concept_id(concept_value)

            if concept_id is None:
                continue

            # physical_row is the embedding row by definition.
            # setdefault preserves the first row if a MedRep index contains
            # multiple entries derived from the same base OMOP concept ID.
            self.concept_to_row.setdefault(
                concept_id,
                int(physical_row),
            )

        del index_raw
        del concept_values

        # ----------------------------------------------------
        # CONCEPT.csv: (vocabulary_id, concept_code) -> concept_id
        # then concept_id -> MedRep physical row
        # ----------------------------------------------------
        self.code_to_row = self._load_or_build_code_to_row()

        print(
            "Loaded MedRep lookup: "
            f"matrix={self.embeddings.shape}, "
            f"MedRep concepts={len(self.concept_to_row):,}, "
            f"OMOP source-code mappings={len(self.code_to_row):,}",
            flush=True,
        )

    def _load_or_build_code_to_row(self):
        if self.cache_path and os.path.exists(self.cache_path):
            cached = pd.read_parquet(
                self.cache_path,
                columns=[
                    "vocabulary_id",
                    "source_code",
                    "medrep_row",
                ],
            )

            lookup = {
                (
                    normalize_vocab(vocab),
                    normalize_source_code(code),
                ): int(row)
                for vocab, code, row in cached.itertuples(
                    index=False,
                    name=None,
                )
                if not pd.isna(row)
            }

            print(
                "Loaded cached OMOP -> MedRep mapping: "
                f"{len(lookup):,}",
                flush=True,
            )

            return lookup

        delimiter = _detect_delimiter(self.concept_path)

        print(
            "Building OMOP source-code -> MedRep-row mapping from "
            f"{self.concept_path}",
            flush=True,
        )

        concept_df = pd.read_csv(
            self.concept_path,
            sep=delimiter,
            usecols=[
                "concept_id",
                "vocabulary_id",
                "concept_code",
            ],
            dtype=str,
            low_memory=False,
        )

        concept_df["concept_id"] = (
            concept_df["concept_id"]
            .map(canonical_concept_id)
        )

        # Only OMOP concepts that actually have a MedRep row are useful.
        concept_df["medrep_row"] = (
            concept_df["concept_id"]
            .map(self.concept_to_row)
        )

        concept_df = concept_df.dropna(
            subset=[
                "vocabulary_id",
                "concept_code",
                "medrep_row",
            ]
        ).copy()

        concept_df["vocabulary_id"] = (
            concept_df["vocabulary_id"]
            .map(normalize_vocab)
        )

        concept_df["source_code"] = (
            concept_df["concept_code"]
            .map(normalize_source_code)
        )

        concept_df["medrep_row"] = (
            concept_df["medrep_row"]
            .astype(np.int64)
        )

        # One vocabulary/code pair should identify one OMOP concept. Keep the
        # first if the downloaded vocabulary contains duplicate historical rows.
        concept_df = concept_df.drop_duplicates(
            subset=["vocabulary_id", "source_code"],
            keep="first",
        )

        lookup = {
            (vocab, code): int(row)
            for vocab, code, row in concept_df[
                ["vocabulary_id", "source_code", "medrep_row"]
            ].itertuples(
                index=False,
                name=None,
            )
        }

        if self.cache_path:
            cache_parent = os.path.dirname(self.cache_path)
            if cache_parent:
                os.makedirs(cache_parent, exist_ok=True)

            concept_df[
                ["vocabulary_id", "source_code", "medrep_row"]
            ].to_parquet(
                self.cache_path,
                index=False,
            )

            print(
                "Saved derived OMOP -> MedRep mapping cache: "
                f"{self.cache_path}",
                flush=True,
            )

        del concept_df
        gc.collect()

        return lookup

    def lookup(self, vocabulary_id, source_code):
        if vocabulary_id is None or source_code is None:
            return None

        return self.code_to_row.get(
            (
                normalize_vocab(vocabulary_id),
                normalize_source_code(source_code),
            )
        )

    def get_vectors(self, rows):
        if len(rows) == 0:
            return torch.empty(
                (0, self.embedding_dim),
                dtype=torch.float32,
            )

        rows = np.asarray(rows, dtype=np.int64)

        vectors = np.asarray(
            self.embeddings[rows],
            dtype=np.float32,
        )

        return torch.from_numpy(vectors)


# ============================================================
# MEDS -> ONE STRING PER PATIENT
# ============================================================

def safe_text(value):
    if value is None:
        return ""

    if isinstance(value, float) and np.isnan(value):
        return ""

    return str(value).replace("\n", " ").replace("\r", " ").strip()


def format_time(value):
    if value is None:
        return ""

    try:
        return value.isoformat()
    except Exception:
        return safe_text(value)


def meds_subject_to_patient_string(subject, medrep_lookup):
    """
    Returns:
        patient_text: one Python string for the complete patient.
                      Every MEDS event occupies one physical line.
        medrep_rows:  MedRep row indices in the same order as <MEDREP>
                      placeholders in patient_text.
    """

    lines = []
    medrep_rows = []

    demographic_code_map = {
        "PPI/GenderIdentity_Woman": "Gender/F",
        "PPI/GenderIdentity_Man": "Gender/M",
        "PPI/WhatRaceEthnicity_Asian": "Race/2",
        "PPI/WhatRaceEthnicity_Black": "Race/3",
        "PPI/WhatRaceEthnicity_White": "Race/5",
    }

    for meds_event in subject.events:
        properties = dict(meds_event)

        raw_meds_code = str(meds_event.code)
        table = properties.get("table")

        if (
            raw_meds_code not in demographic_code_map
            and table not in ALLOWED_TABLES
        ):
            continue

        vocabulary_id, source_code = extract_vocab_and_source_code(
            meds_event,
            properties,
        )

        medrep_row = medrep_lookup.lookup(
            vocabulary_id=vocabulary_id,
            source_code=source_code,
        )

        if medrep_row is not None:
            source_code_text = MEDREP_TOKEN
            medrep_rows.append(int(medrep_row))
        else:
            # Keep unmapped events as text instead of silently deleting them.
            source_code_text = demographic_code_map.get(
                raw_meds_code,
                safe_text(source_code or raw_meds_code),
            )

        numeric_value = properties.get("numeric_value")
        text_value = properties.get("text_value")
        value = numeric_value if numeric_value is not None else text_value

        line = (
            f"time={format_time(meds_event.time)}"
            f"\ttable={safe_text(table)}"
            f"\tvocabulary_id={safe_text(vocabulary_id)}"
            f"\tsource_code={source_code_text}"
        )

        if value is not None:
            line += f"\tvalue={safe_text(value)}"

        unit = properties.get("unit")
        if unit is not None:
            line += f"\tunit={safe_text(unit)}"

        end = properties.get("end")
        if end is not None:
            line += f"\tend={format_time(end)}"

        lines.append(line)

    return "\n".join(lines), medrep_rows


# ============================================================
# DATASET
# ============================================================

class PatientMEDSDataset(Dataset):
    def __init__(
        self,
        meds_database,
        subject_ids,
        labels_by_subject,
        medrep_lookup,
    ):
        self.meds_database = meds_database
        self.subject_ids = [int(x) for x in subject_ids]
        self.labels_by_subject = labels_by_subject
        self.medrep_lookup = medrep_lookup

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, index):
        subject_id = self.subject_ids[index]
        subject = self.meds_database[subject_id]

        patient_text, medrep_rows = meds_subject_to_patient_string(
            subject,
            self.medrep_lookup,
        )

        return {
            "subject_id": subject_id,
            "patient_text": patient_text,
            "medrep_rows": medrep_rows,
            "labels": float(self.labels_by_subject[subject_id]),
        }


# ============================================================
# COLLATOR
# ============================================================

@dataclass
class MedRepPatientCollator:
    tokenizer: object
    medrep_lookup: MedRepLookup
    max_length: int = MAX_LENGTH
    keep_first_tokens: int = KEEP_FIRST_TOKENS

    def _tokenize_one(self, text, medrep_rows):
        # Tokenize the whole patient string so each event line contributes its
        # time/table/value/unit context in addition to the MedRep code token.
        encoded = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_tensors=None,
        )

        ids = list(encoded["input_ids"])
        marker_id = self.tokenizer.convert_tokens_to_ids(MEDREP_TOKEN)

        marker_positions = [
            i for i, token_id in enumerate(ids)
            if token_id == marker_id
        ]

        if len(marker_positions) != len(medrep_rows):
            raise RuntimeError(
                "MedRep placeholder alignment failed: "
                f"found {len(marker_positions)} marker tokens but "
                f"received {len(medrep_rows)} MedRep rows."
            )

        position_to_row = {
            position: int(row)
            for position, row in zip(marker_positions, medrep_rows)
        }

        # Same truncation philosophy as the previous EHR code:
        # preserve a small amount of the beginning plus the most recent tail.
        if len(ids) > self.max_length:
            keep_first = min(
                self.keep_first_tokens,
                self.max_length,
            )
            keep_last = self.max_length - keep_first

            selected_positions = list(range(keep_first))

            if keep_last > 0:
                selected_positions += list(
                    range(len(ids) - keep_last, len(ids))
                )

            ids = [ids[i] for i in selected_positions]

            retained_medrep = []
            for new_position, old_position in enumerate(selected_positions):
                if old_position in position_to_row:
                    retained_medrep.append(
                        (
                            new_position,
                            position_to_row[old_position],
                        )
                    )
        else:
            retained_medrep = [
                (position, row)
                for position, row in position_to_row.items()
            ]

        return ids, retained_medrep

    def __call__(self, features):
        encoded_patients = []
        retained = []

        for feature in features:
            ids, medrep_positions = self._tokenize_one(
                feature["patient_text"],
                feature["medrep_rows"],
            )
            encoded_patients.append(ids)
            retained.append(medrep_positions)

        max_len = max(len(x) for x in encoded_patients)
        pad_id = self.tokenizer.pad_token_id

        if pad_id is None:
            pad_id = 0

        input_ids = torch.full(
            (len(features), max_len),
            fill_value=pad_id,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (len(features), max_len),
            dtype=torch.long,
        )

        medrep_batch_positions = []
        medrep_rows = []

        for batch_idx, ids in enumerate(encoded_patients):
            n = len(ids)

            input_ids[batch_idx, :n] = torch.tensor(
                ids,
                dtype=torch.long,
            )
            attention_mask[batch_idx, :n] = 1

            for token_position, row in retained[batch_idx]:
                medrep_batch_positions.append(
                    (batch_idx, token_position)
                )
                medrep_rows.append(row)

        if medrep_batch_positions:
            medrep_positions_tensor = torch.tensor(
                medrep_batch_positions,
                dtype=torch.long,
            )
            medrep_vectors = self.medrep_lookup.get_vectors(
                medrep_rows
            )
        else:
            medrep_positions_tensor = torch.empty(
                (0, 2),
                dtype=torch.long,
            )
            medrep_vectors = torch.empty(
                (0, self.medrep_lookup.embedding_dim),
                dtype=torch.float32,
            )

        labels = torch.tensor(
            [feature["labels"] for feature in features],
            dtype=torch.float32,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "medrep_positions": medrep_positions_tensor,
            "medrep_vectors": medrep_vectors,
            "labels": labels,
        }


# ============================================================
# CLINICAL MODERNBERT + MEDREP
# ============================================================

class ClinicalModernBERTMedRepClassifier(nn.Module):
    def __init__(
        self,
        model_name,
        medrep_dim,
        pos_weight=14.0,
        dropout=0.1,
    ):
        super().__init__()

        self.backbone = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        )

        # This classifier uses last_hidden_state[:, 0, :] directly and never
        # uses the backbone's pooler output. Freeze any pooler parameters so
        # DDP does not wait for gradients that can never be produced.
        for name, param in self.backbone.named_parameters():
            if "pooler" in name.lower():
                param.requires_grad = False

        hidden_size = int(self.backbone.config.hidden_size)

        self.medrep_projection = nn.Sequential(
            nn.Linear(medrep_dim, hidden_size),
            nn.LayerNorm(hidden_size),
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

        self.register_buffer(
            "pos_weight",
            torch.tensor(float(pos_weight), dtype=torch.float32),
        )

    def resize_token_embeddings(self, n):
        return self.backbone.resize_token_embeddings(n)

    def forward(
        self,
        input_ids,
        attention_mask,
        medrep_positions,
        medrep_vectors,
        labels=None,
    ):
        # Standard Clinical_ModernBERT token embeddings for dates, values,
        # event metadata, separators, and unmapped codes.
        inputs_embeds = self.backbone.get_input_embeddings()(input_ids)

        # Replace only <MEDREP> positions with projected MedRep vectors.
        if medrep_positions.numel() > 0:
            projected = self.medrep_projection(
                medrep_vectors.to(
                    dtype=inputs_embeds.dtype,
                    device=inputs_embeds.device,
                )
            )

            # The projection module's parameters are float32 by default, and
            # under mixed precision its output can still be float32 even when
            # the input MedRep vectors were cast to bfloat16. Index assignment
            # requires an exact dtype match with the destination tensor.
            projected = projected.to(
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )

            batch_idx = medrep_positions[:, 0]
            token_idx = medrep_positions[:, 1]

            # clone keeps the original embedding computation graph intact.
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[batch_idx, token_idx] = projected

        outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )

        # Do not use the checkpoint's pooler. The warning seen previously
        # indicates that pooler weights were newly initialized.
        patient_embedding = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(
            self.dropout(patient_embedding)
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
    labels = np.asarray(eval_pred.label_ids).reshape(-1)

    if isinstance(predictions, (tuple, list)):
        predictions = predictions[0]

    logits = np.asarray(predictions).reshape(-1)

    metrics = {}

    if np.unique(labels).size == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(labels, logits)
        )
    else:
        metrics["roc_auc"] = np.nan

    if np.any(labels == 1):
        metrics["pr_auc"] = float(
            average_precision_score(labels, logits)
        )
    else:
        metrics["pr_auc"] = np.nan

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():
    rank = int(os.environ.get("RANK", "0"))

    if rank == 0:
        print("Opening MEDS database...", flush=True)

    database = meds_reader.SubjectDatabase(
        MEDS_DATABASE_PATH
    )

    if rank == 0:
        print("Opened MEDS database", flush=True)

    # --------------------------------------------------------
    # Cohort: cancer_subjects.parquet INTERSECT MEDS
    # --------------------------------------------------------

    cancer_df = pd.read_parquet(
        CANCER_PATIENTS_PATH,
        columns=["person_id"],
    )

    cancer_subject_set = {
        int(x)
        for x in cancer_df["person_id"].dropna().values
    }

    meds_subject_set = {
        int(x)
        for x in database
    }

    total_subjects = sorted(
        cancer_subject_set & meds_subject_set
    )

    if rank == 0:
        print(
            "Cancer subjects with MEDS: "
            f"{len(total_subjects):,}",
            flush=True,
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    entries_v9 = pd.read_csv(
        ENTRIES_PATH,
        usecols=["s", "label"],
    )

    positive_subjects = set(
        entries_v9["s"].astype(int).values
    ) & set(total_subjects)

    prevalence = (
        len(positive_subjects) / len(total_subjects)
        if total_subjects
        else np.nan
    )

    if rank == 0:
        print(
            f"Positive prevalence: {prevalence:.6f}",
            flush=True,
        )

    labels_df = (
        pd.DataFrame({"s": total_subjects})
        .merge(
            entries_v9,
            how="left",
            on="s",
        )
    )

    labels_df["label"] = labels_df["label"].apply(
        make_gene_label
    )

    # Overall germline predisposition only:
    # 1 if any of the 73 gene labels is positive.
    labels = {
        int(row.s): float(np.sum(row.label) > 0)
        for row in labels_df.itertuples(index=False)
    }

    del entries_v9
    del labels_df
    del cancer_df
    gc.collect()

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    train_ids, temp_ids = train_test_split(
        total_subjects,
        test_size=0.30,
        random_state=97,
        stratify=[labels[x] for x in total_subjects],
    )

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=87,
        stratify=[labels[x] for x in temp_ids],
    )

    if rank == 0:
        print(
            f"Train: {len(train_ids):,} | "
            f"Val: {len(val_ids):,} | "
            f"Test: {len(test_ids):,}",
            flush=True,
        )

    # --------------------------------------------------------
    # MedRep + tokenizer
    # --------------------------------------------------------

    medrep_lookup = MedRepLookup(
        concept_path=OMOP_CONCEPT_PATH,
        index_path=MEDREP_INDEX_PATH,
        embeddings_path=MEDREP_EMBEDDINGS_PATH,
        cache_path=MEDREP_LOOKUP_CACHE_PATH,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # One single special token no matter how many MedRep concepts exist.
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [MEDREP_TOKEN]}
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = ClinicalModernBERTMedRepClassifier(
        model_name=MODEL_NAME,
        medrep_dim=medrep_lookup.embedding_dim,
        pos_weight=POS_WEIGHT,
        dropout=0.1,
    )

    model.resize_token_embeddings(
        len(tokenizer)
    )

    if rank == 0:
        print(
            "Clinical_ModernBERT hidden size: "
            f"{model.backbone.config.hidden_size}",
            flush=True,
        )
        print(
            "MedRep embedding size: "
            f"{medrep_lookup.embedding_dim}",
            flush=True,
        )

    # --------------------------------------------------------
    # Datasets / collator
    # --------------------------------------------------------

    train_dataset = PatientMEDSDataset(
        database,
        train_ids,
        labels,
        medrep_lookup,
    )

    val_dataset = PatientMEDSDataset(
        database,
        val_ids,
        labels,
        medrep_lookup,
    )

    test_dataset = PatientMEDSDataset(
        database,
        test_ids,
        labels,
        medrep_lookup,
    )

    collator = MedRepPatientCollator(
        tokenizer=tokenizer,
        medrep_lookup=medrep_lookup,
        max_length=MAX_LENGTH,
        keep_first_tokens=KEEP_FIRST_TOKENS,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    training_config = TrainingArguments(
        output_dir=OUTPUT_DIR,
        save_safetensors=False,

        num_train_epochs=5,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=0.0,

        optim="adamw_torch_fused",
        fp16=False,
        bf16=True,
        tf32=True,

        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=1,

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

        # Some batches may contain no mapped MedRep tokens, in which case the
        # MedRep projection is legitimately unused for that iteration.
        ddp_find_unused_parameters=True,

        report_to="mlflow",
        run_name="clinical_modernbert_medrep",

        seed=42,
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
        print("Starting Trainer.train()", flush=True)

    trainer.train()

    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )

    if rank == 0:
        print(test_metrics, flush=True)

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        tokenizer.save_pretrained(OUTPUT_DIR)

        torch.save(
            model.medrep_projection.state_dict(),
            os.path.join(
                OUTPUT_DIR,
                "medrep_projection.pt",
            ),
        )

        print(
            f"Saved model artifacts to {OUTPUT_DIR}",
            flush=True,
        )


if __name__ == "__main__":
    main()
