import os
import re
import gc
import json
import shutil
import time
from datetime import timedelta
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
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

# EHR history is limited by NUMBER OF EVENTS, not number of tokens.
# Preserve the same first+recent-history philosophy as before:
# first 200 eligible MEDS events + most recent 1,848 eligible events.
MAX_EVENTS = 2048
KEEP_FIRST_EVENTS = 200

# Independent hard context limit of Clinical_ModernBERT.
# 2048 is now ONLY the EHR event limit.
MODEL_MAX_TOKENS = 8192
KEEP_FIRST_MODEL_TOKENS = 200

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

# Tokenized EHR cache. Each patient is FIRST restricted to MAX_EVENTS MEDS
# events, and only that restricted patient history is tokenized.
#
# The cache stores only compact integer data:
#   - flattened token IDs
#   - one flattened MedRep row ID per token position (-1 = no MedRep vector)
#   - offsets/sequence lengths
#   - subject IDs
#   - binary labels
#   - train/validation/test split IDs
#
# It does NOT store MedRep vectors, the MEDS database, CONCEPT.csv, or the
# tokenizer object in memory during training.
TOKEN_CACHE_DIR = os.environ.get(
    "TOKEN_CACHE_DIR",
    # IMPORTANT: keep the high-write token cache on local disk, not data_bucket
    # / GCS FUSE. The source MEDS/MedRep files may remain in the bucket.
    "/home/jupyter/clinical_modernbert_token_cache_2048events",
)

# Bump this whenever patient-string/tokenization logic changes.
TOKEN_CACHE_VERSION = 3

# Set REBUILD_TOKEN_CACHE=1 in the shell to force regeneration.
REBUILD_TOKEN_CACHE = os.environ.get(
    "REBUILD_TOKEN_CACHE",
    "0",
).lower() in {"1", "true", "yes"}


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

        # Runtime memoization used throughout the one-time EHR tokenization
        # pass. Once a (vocabulary_id, source_code) pair has been seen, later
        # occurrences reuse the previously resolved MedRep row immediately.
        # Misses are cached too, so repeatedly unmapped codes are also cheap.
        self.seen_code_cache = {}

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

        key = (
            normalize_vocab(vocabulary_id),
            normalize_source_code(source_code),
        )

        if key in self.seen_code_cache:
            return self.seen_code_cache[key]

        medrep_row = self.code_to_row.get(key)

        # Cache both successful mappings and None for unmapped codes.
        self.seen_code_cache[key] = medrep_row
        return medrep_row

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


def meds_subject_to_patient_string(
    subject,
    medrep_lookup,
    max_events=MAX_EVENTS,
    keep_first_events=KEEP_FIRST_EVENTS,
):
    """
    Build one patient string after restricting the EHR by EVENT COUNT.

    Eligible MEDS events are selected chronologically using:
        first keep_first_events
        +
        most recent (max_events - keep_first_events)

    Therefore MAX_EVENTS=2048 and KEEP_FIRST_EVENTS=200 means:
        first 200 eligible events + last 1,848 eligible events.

    Importantly, MedRep/OMOP lookup and string construction happen ONLY for
    the retained events. Middle events that will be discarded never undergo
    code lookup or serialization.

    Returns:
        patient_text: one string containing at most max_events MEDS events.
        medrep_rows:  MedRep row IDs aligned with <MEDREP> placeholders.
        n_selected_events: number of retained MEDS events.
        n_eligible_events: total eligible events before event-level truncation.
    """
    demographic_code_map = {
        "PPI/GenderIdentity_Woman": "Gender/F",
        "PPI/GenderIdentity_Man": "Gender/M",
        "PPI/WhatRaceEthnicity_Asian": "Race/2",
        "PPI/WhatRaceEthnicity_Black": "Race/3",
        "PPI/WhatRaceEthnicity_White": "Race/5",
    }

    max_events = int(max_events)
    keep_first_events = int(keep_first_events)

    if max_events <= 0:
        raise ValueError("max_events must be > 0.")

    keep_first_events = min(
        max(keep_first_events, 0),
        max_events,
    )
    keep_last_events = max_events - keep_first_events

    first_events = []
    tail_events = deque(
        maxlen=keep_last_events if keep_last_events > 0 else None
    )

    n_eligible_events = 0

    # First pass: choose WHICH events survive. Do not do MedRep lookup yet.
    for meds_event in subject.events:
        properties = dict(meds_event)

        raw_meds_code = str(meds_event.code)
        table = properties.get("table")

        if (
            raw_meds_code not in demographic_code_map
            and table not in ALLOWED_TABLES
        ):
            continue

        n_eligible_events += 1

        event_record = (
            meds_event,
            properties,
            raw_meds_code,
            table,
        )

        if len(first_events) < keep_first_events:
            first_events.append(event_record)
        elif keep_last_events > 0:
            tail_events.append(event_record)

    if n_eligible_events <= max_events:
        # If the patient is below the cap, first_events + tail_events contains
        # every eligible event in chronological order.
        selected_events = first_events + list(tail_events)
    else:
        # Above the cap: first N + most recent tail N.
        selected_events = first_events + list(tail_events)

    lines = []
    medrep_rows = []

    # Second pass over ONLY the retained <= MAX_EVENTS events.
    for (
        meds_event,
        properties,
        raw_meds_code,
        table,
    ) in selected_events:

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
        value = (
            numeric_value
            if numeric_value is not None
            else text_value
        )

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

    return (
        "\n".join(lines),
        medrep_rows,
        len(selected_events),
        n_eligible_events,
    )


# ============================================================
# ONE-TIME TOKENIZATION CACHE
# ============================================================

CACHE_METADATA_FILE = "metadata.json"
CACHE_INPUT_IDS_FILE = "input_ids.bin"
CACHE_MEDREP_ROWS_FILE = "medrep_rows_by_token.bin"
CACHE_OFFSETS_FILE = "offsets.npy"
CACHE_LENGTHS_FILE = "lengths.npy"
CACHE_SUBJECT_IDS_FILE = "subject_ids.npy"
CACHE_LABELS_FILE = "labels.npy"
CACHE_SPLITS_FILE = "splits.npy"

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2


def _cache_file(cache_dir, filename):
    return os.path.join(str(cache_dir), filename)


def token_cache_is_valid(cache_dir):
    """
    Lightweight validation that lets later launches skip MEDS/OMOP/tokenizer
    preprocessing completely.
    """
    cache_dir = str(cache_dir)
    metadata_path = _cache_file(cache_dir, CACHE_METADATA_FILE)

    required = [
        metadata_path,
        _cache_file(cache_dir, CACHE_INPUT_IDS_FILE),
        _cache_file(cache_dir, CACHE_MEDREP_ROWS_FILE),
        _cache_file(cache_dir, CACHE_OFFSETS_FILE),
        _cache_file(cache_dir, CACHE_LENGTHS_FILE),
        _cache_file(cache_dir, CACHE_SUBJECT_IDS_FILE),
        _cache_file(cache_dir, CACHE_LABELS_FILE),
        _cache_file(cache_dir, CACHE_SPLITS_FILE),
    ]

    if not all(os.path.exists(path) for path in required):
        return False

    try:
        with open(metadata_path, "r") as handle:
            metadata = json.load(handle)
    except Exception:
        return False

    expected = {
        "cache_version": TOKEN_CACHE_VERSION,
        "model_name": MODEL_NAME,
        "max_events": MAX_EVENTS,
        "keep_first_events": KEEP_FIRST_EVENTS,
        "model_max_tokens": MODEL_MAX_TOKENS,
        "keep_first_model_tokens": KEEP_FIRST_MODEL_TOKENS,
        "medrep_token": MEDREP_TOKEN,
    }

    for key, value in expected.items():
        if metadata.get(key) != value:
            return False

    return True


def load_cache_metadata(cache_dir):
    with open(
        _cache_file(cache_dir, CACHE_METADATA_FILE),
        "r",
    ) as handle:
        return json.load(handle)


def tokenize_patient_text(
    text,
    medrep_rows,
    tokenizer,
    marker_id,
    model_max_tokens=MODEL_MAX_TOKENS,
    keep_first_model_tokens=KEEP_FIRST_MODEL_TOKENS,
):
    """
    Tokenize the patient history AFTER it has already been restricted to
    MAX_EVENTS=2048 MEDS events.

    2048 is NOT a token limit anymore.

    Clinical_ModernBERT has a separate finite context window, so only if the
    tokenized form of those <=2048 events exceeds MODEL_MAX_TOKENS do we apply
    a final model-capacity truncation:
        first KEEP_FIRST_MODEL_TOKENS
        +
        most recent remaining tokens.

    Returns:
        input_ids: int32 [L]
        medrep_rows_by_token: int32 [L], -1 for ordinary text tokens
        original_token_length: length before model-capacity truncation
    """
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
        return_tensors=None,
    )

    ids = np.asarray(
        encoded["input_ids"],
        dtype=np.int32,
    )

    marker_positions = np.flatnonzero(
        ids == int(marker_id)
    ).astype(np.int64)

    if len(marker_positions) != len(medrep_rows):
        raise RuntimeError(
            "MedRep placeholder alignment failed: "
            f"found {len(marker_positions)} marker tokens but "
            f"received {len(medrep_rows)} MedRep rows."
        )

    medrep_rows = np.asarray(
        medrep_rows,
        dtype=np.int32,
    )

    original_token_length = int(len(ids))

    # This is NOT the EHR-history restriction. It is only the transformer's
    # hard context-window safety limit.
    if len(ids) > int(model_max_tokens):
        keep_first = min(
            int(keep_first_model_tokens),
            int(model_max_tokens),
        )
        keep_last = int(model_max_tokens) - keep_first
        tail_start = len(ids) - keep_last

        if keep_last > 0:
            selected_positions = np.concatenate(
                [
                    np.arange(
                        keep_first,
                        dtype=np.int64,
                    ),
                    np.arange(
                        tail_start,
                        len(ids),
                        dtype=np.int64,
                    ),
                ]
            )
        else:
            selected_positions = np.arange(
                keep_first,
                dtype=np.int64,
            )

        old_to_new = {
            int(old_pos): int(new_pos)
            for new_pos, old_pos in enumerate(
                selected_positions
            )
        }

        retained_marker_positions = []
        retained_medrep_rows = []

        for old_pos, row in zip(
            marker_positions,
            medrep_rows,
        ):
            new_pos = old_to_new.get(
                int(old_pos)
            )
            if new_pos is not None:
                retained_marker_positions.append(
                    new_pos
                )
                retained_medrep_rows.append(
                    int(row)
                )

        ids = ids[selected_positions]

        marker_positions = np.asarray(
            retained_marker_positions,
            dtype=np.int64,
        )
        medrep_rows = np.asarray(
            retained_medrep_rows,
            dtype=np.int32,
        )

    medrep_rows_by_token = np.full(
        len(ids),
        -1,
        dtype=np.int32,
    )

    if len(marker_positions) > 0:
        medrep_rows_by_token[
            marker_positions
        ] = medrep_rows

    return (
        ids,
        medrep_rows_by_token,
        original_token_length,
    )


def build_token_cache():
    """
    Rank-0-only one-time preprocessing.

    This function intentionally owns all heavy preprocessing objects locally:
      - MEDS SubjectDatabase
      - OMOP CONCEPT mapping
      - concept_idx mapping
      - MedRep embedding mmap used for shape validation
      - Clinical ModernBERT tokenizer
      - seen-code lookup cache

    It writes compact tokenized arrays to disk and explicitly releases all of
    those objects before returning.
    """
    cache_dir = str(TOKEN_CACHE_DIR)
    temp_dir = cache_dir + ".building"

    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)

    os.makedirs(temp_dir, exist_ok=True)

    print("Opening MEDS database for one-time tokenization...", flush=True)
    database = meds_reader.SubjectDatabase(
        MEDS_DATABASE_PATH
    )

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

    print(
        f"Cancer subjects with MEDS: {len(total_subjects):,}",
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

    labels_by_subject = {
        int(row.s): float(np.sum(row.label) > 0)
        for row in labels_df.itertuples(index=False)
    }

    # --------------------------------------------------------
    # Split BEFORE caching so split membership is persisted.
    # --------------------------------------------------------
    train_ids, temp_ids = train_test_split(
        total_subjects,
        test_size=0.30,
        random_state=97,
        stratify=[
            labels_by_subject[x]
            for x in total_subjects
        ],
    )

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=87,
        stratify=[
            labels_by_subject[x]
            for x in temp_ids
        ],
    )

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    print(
        f"Train: {len(train_ids):,} | "
        f"Val: {len(val_ids):,} | "
        f"Test: {len(test_ids):,}",
        flush=True,
    )

    # --------------------------------------------------------
    # Heavy OMOP / MedRep lookup. This exists ONLY during
    # the one-time cache-building phase.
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

    tokenizer.add_special_tokens(
        {"additional_special_tokens": [MEDREP_TOKEN]}
    )

    marker_id = tokenizer.convert_tokens_to_ids(
        MEDREP_TOKEN
    )

    if marker_id is None or marker_id < 0:
        raise RuntimeError(
            f"Could not resolve tokenizer ID for {MEDREP_TOKEN}."
        )

    tokenizer_size = int(len(tokenizer))
    pad_token_id = tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = 0

    n_subjects = len(total_subjects)

    # Ragged token cache:
    # tokenized sequence length is no longer tied to MAX_EVENTS, so write all
    # token IDs into flat binary files and keep per-patient offsets.
    input_ids_path = _cache_file(
        temp_dir,
        CACHE_INPUT_IDS_FILE,
    )
    medrep_rows_path = _cache_file(
        temp_dir,
        CACHE_MEDREP_ROWS_FILE,
    )

    input_ids_handle = open(
        input_ids_path,
        "wb",
        buffering=1024 * 1024,
    )
    medrep_rows_handle = open(
        medrep_rows_path,
        "wb",
        buffering=1024 * 1024,
    )

    offsets_mm = np.lib.format.open_memmap(
        _cache_file(temp_dir, CACHE_OFFSETS_FILE),
        mode="w+",
        dtype=np.int64,
        shape=(n_subjects + 1,),
    )

    lengths_mm = np.lib.format.open_memmap(
        _cache_file(temp_dir, CACHE_LENGTHS_FILE),
        mode="w+",
        dtype=np.int32,
        shape=(n_subjects,),
    )

    subject_ids_mm = np.lib.format.open_memmap(
        _cache_file(temp_dir, CACHE_SUBJECT_IDS_FILE),
        mode="w+",
        dtype=np.int64,
        shape=(n_subjects,),
    )

    labels_mm = np.lib.format.open_memmap(
        _cache_file(temp_dir, CACHE_LABELS_FILE),
        mode="w+",
        dtype=np.float32,
        shape=(n_subjects,),
    )

    splits_mm = np.lib.format.open_memmap(
        _cache_file(temp_dir, CACHE_SPLITS_FILE),
        mode="w+",
        dtype=np.int8,
        shape=(n_subjects,),
    )

    current_token_offset = 0
    offsets_mm[0] = 0

    # --------------------------------------------------------
    # Tokenize each EHR exactly once.
    #
    # medrep_lookup.seen_code_cache persists across all patients,
    # so a repeated (vocabulary_id, source_code) pair is resolved once.
    # --------------------------------------------------------
    read_seconds = 0.0
    select_serialize_seconds = 0.0
    tokenize_seconds = 0.0
    write_seconds = 0.0
    timing_count = 0

    for i, subject_id in enumerate(
        total_subjects,
        start=0,
    ):
        t0 = time.perf_counter()
        subject = database[subject_id]
        t1 = time.perf_counter()

        (
            patient_text,
            patient_medrep_rows,
            n_selected_events,
            n_eligible_events,
        ) = meds_subject_to_patient_string(
            subject,
            medrep_lookup,
            max_events=MAX_EVENTS,
            keep_first_events=KEEP_FIRST_EVENTS,
        )
        t2 = time.perf_counter()

        (
            input_ids,
            medrep_rows_by_token,
            original_token_length,
        ) = tokenize_patient_text(
            patient_text,
            patient_medrep_rows,
            tokenizer=tokenizer,
            marker_id=marker_id,
            model_max_tokens=MODEL_MAX_TOKENS,
            keep_first_model_tokens=KEEP_FIRST_MODEL_TOKENS,
        )
        t3 = time.perf_counter()

        length = int(len(input_ids))

        if length == 0:
            raise RuntimeError(
                f"Subject {subject_id} produced an empty token sequence."
            )

        # Stream variable-length token sequences to LOCAL disk.
        input_ids.tofile(input_ids_handle)
        medrep_rows_by_token.tofile(
            medrep_rows_handle
        )
        t4 = time.perf_counter()

        read_seconds += t1 - t0
        select_serialize_seconds += t2 - t1
        tokenize_seconds += t3 - t2
        write_seconds += t4 - t3
        timing_count += 1

        current_token_offset += length
        offsets_mm[i + 1] = current_token_offset
        lengths_mm[i] = length
        subject_ids_mm[i] = int(subject_id)
        labels_mm[i] = float(
            labels_by_subject[subject_id]
        )

        if subject_id in train_set:
            splits_mm[i] = SPLIT_TRAIN
        elif subject_id in val_set:
            splits_mm[i] = SPLIT_VAL
        elif subject_id in test_set:
            splits_mm[i] = SPLIT_TEST
        else:
            raise RuntimeError(
                f"Subject {subject_id} was not assigned to a split."
            )

        if (i + 1) % 100 == 0 or (i + 1) == n_subjects:
            denom = max(timing_count, 1)
            print(
                f"Tokenized/cached {i + 1:,}/{n_subjects:,} | "
                f"events={n_selected_events:,}/{n_eligible_events:,} | "
                f"tokens={length:,}/{original_token_length:,} | "
                f"read={read_seconds/denom:.3f}s | "
                f"event_select+serialize={select_serialize_seconds/denom:.3f}s | "
                f"tokenize={tokenize_seconds/denom:.3f}s | "
                f"write={write_seconds/denom:.3f}s | "
                f"unique_codes={len(medrep_lookup.seen_code_cache):,}",
                flush=True,
            )
            read_seconds = 0.0
            select_serialize_seconds = 0.0
            tokenize_seconds = 0.0
            write_seconds = 0.0
            timing_count = 0

    # Persist all streaming/binary and mmap writes before releasing them.
    input_ids_handle.flush()
    medrep_rows_handle.flush()
    input_ids_handle.close()
    medrep_rows_handle.close()

    for mm in (
        offsets_mm,
        lengths_mm,
        subject_ids_mm,
        labels_mm,
        splits_mm,
    ):
        mm.flush()

    metadata = {
        "cache_version": TOKEN_CACHE_VERSION,
        "model_name": MODEL_NAME,
        "max_events": MAX_EVENTS,
        "keep_first_events": KEEP_FIRST_EVENTS,
        "model_max_tokens": MODEL_MAX_TOKENS,
        "keep_first_model_tokens": KEEP_FIRST_MODEL_TOKENS,
        "medrep_token": MEDREP_TOKEN,
        "medrep_token_id": int(marker_id),
        "tokenizer_size": tokenizer_size,
        "pad_token_id": int(pad_token_id),
        "embedding_dim": int(
            medrep_lookup.embedding_dim
        ),
        "n_subjects": int(n_subjects),
        "total_tokens": int(current_token_offset),
        "n_train": int(len(train_ids)),
        "n_val": int(len(val_ids)),
        "n_test": int(len(test_ids)),
        "positive_prevalence": float(prevalence),
    }

    with open(
        _cache_file(temp_dir, CACHE_METADATA_FILE),
        "w",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )

    # --------------------------------------------------------
    # EXPLICITLY RELEASE PREPROCESSING MEMORY
    # --------------------------------------------------------
    del offsets_mm
    del lengths_mm
    del subject_ids_mm
    del labels_mm
    del splits_mm

    del train_ids
    del val_ids
    del test_ids
    del train_set
    del val_set
    del test_set

    del labels_by_subject
    del labels_df
    del entries_v9
    del positive_subjects

    del cancer_df
    del cancer_subject_set
    del meds_subject_set
    del total_subjects

    # This deletes:
    #   concept_to_row
    #   code_to_row
    #   seen_code_cache
    #   the preprocessing MedRep mmap
    del medrep_lookup
    del tokenizer

    # Release the MEDS reader itself.
    try:
        close_fn = getattr(database, "close", None)
        if callable(close_fn):
            close_fn()
    except Exception:
        pass

    del database

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Publish only after the cache is completely written and heavy
    # preprocessing state has been released.
    os.replace(
        temp_dir,
        cache_dir,
    )

    print(
        "Tokenization cache complete. Released MEDS, tokenizer, "
        "OMOP/MedRep lookup dictionaries, seen-code cache, and all "
        "temporary preprocessing objects from memory.",
        flush=True,
    )


# ============================================================
# TRAINING-TIME CACHE READERS
# ============================================================

class CachedPatientDataset(Dataset):
    """
    Lightweight random-access dataset backed by read-only memory maps.

    Token sequences are stored ragged/flattened because MAX_EVENTS=2048 does
    not imply a fixed number of ModernBERT tokens.
    """

    def __init__(
        self,
        cache_dir,
        split_id,
    ):
        self.cache_dir = str(cache_dir)
        metadata = load_cache_metadata(
            self.cache_dir
        )

        total_tokens = int(
            metadata["total_tokens"]
        )

        self.input_ids = np.memmap(
            _cache_file(
                self.cache_dir,
                CACHE_INPUT_IDS_FILE,
            ),
            mode="r",
            dtype=np.int32,
            shape=(total_tokens,),
        )

        self.medrep_rows_by_token = np.memmap(
            _cache_file(
                self.cache_dir,
                CACHE_MEDREP_ROWS_FILE,
            ),
            mode="r",
            dtype=np.int32,
            shape=(total_tokens,),
        )

        self.offsets = np.load(
            _cache_file(
                self.cache_dir,
                CACHE_OFFSETS_FILE,
            ),
            mmap_mode="r",
        )

        self.lengths = np.load(
            _cache_file(
                self.cache_dir,
                CACHE_LENGTHS_FILE,
            ),
            mmap_mode="r",
        )

        self.labels = np.load(
            _cache_file(
                self.cache_dir,
                CACHE_LABELS_FILE,
            ),
            mmap_mode="r",
        )

        splits = np.load(
            _cache_file(
                self.cache_dir,
                CACHE_SPLITS_FILE,
            ),
            mmap_mode="r",
        )

        # Only this small row-index vector is materialized into RAM.
        self.indices = np.flatnonzero(
            np.asarray(splits) == int(split_id)
        ).astype(np.int64)

        del splits
        del metadata

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])

        start = int(self.offsets[row])
        end = int(self.offsets[row + 1])

        input_ids = np.array(
            self.input_ids[start:end],
            dtype=np.int64,
            copy=True,
        )

        medrep_rows_by_token = np.array(
            self.medrep_rows_by_token[start:end],
            dtype=np.int32,
            copy=True,
        )

        return {
            "input_ids": input_ids,
            "medrep_rows_by_token": medrep_rows_by_token,
            "labels": float(self.labels[row]),
        }


class MedRepEmbeddingStore:
    """
    Training-time MedRep object.

    Unlike MedRepLookup, this opens ONLY concept_representation_medrep.npy.
    No CONCEPT.csv, concept_idx.csv, or source-code dictionaries are loaded.
    """

    def __init__(self, embeddings_path):
        self.embeddings_path = str(
            embeddings_path
        )

        self.embeddings = np.load(
            self.embeddings_path,
            mmap_mode="r",
        )

        if self.embeddings.ndim != 2:
            raise ValueError(
                "Expected 2-D MedRep embedding matrix, got "
                f"{self.embeddings.shape}"
            )

        self.embedding_dim = int(
            self.embeddings.shape[1]
        )

    def get_vectors(self, rows):
        if len(rows) == 0:
            return torch.empty(
                (0, self.embedding_dim),
                dtype=torch.float32,
            )

        rows = np.asarray(
            rows,
            dtype=np.int64,
        )

        # Avoid reading duplicate medical-code embeddings more than once
        # within a batch.
        unique_rows, inverse = np.unique(
            rows,
            return_inverse=True,
        )

        unique_vectors = np.array(
            self.embeddings[unique_rows],
            dtype=np.float32,
            copy=True,
        )

        vectors = unique_vectors[inverse]
        return torch.from_numpy(vectors)


@dataclass
class CachedMedRepCollator:
    pad_token_id: int
    medrep_store: MedRepEmbeddingStore

    def __call__(self, features):
        max_len = max(
            len(feature["input_ids"])
            for feature in features
        )

        batch_size = len(features)

        input_ids = torch.full(
            (batch_size, max_len),
            fill_value=int(self.pad_token_id),
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=torch.long,
        )

        medrep_batch_positions = []
        medrep_rows = []

        for batch_idx, feature in enumerate(features):
            ids = feature["input_ids"]
            row_ids = feature[
                "medrep_rows_by_token"
            ]

            n = len(ids)

            input_ids[
                batch_idx,
                :n,
            ] = torch.from_numpy(ids)

            attention_mask[
                batch_idx,
                :n,
            ] = 1

            positions = np.flatnonzero(
                row_ids >= 0
            )

            if len(positions) > 0:
                medrep_batch_positions.extend(
                    (batch_idx, int(pos))
                    for pos in positions
                )
                medrep_rows.extend(
                    int(row_ids[pos])
                    for pos in positions
                )

        if medrep_batch_positions:
            medrep_positions_tensor = torch.tensor(
                medrep_batch_positions,
                dtype=torch.long,
            )

            medrep_vectors = (
                self.medrep_store.get_vectors(
                    medrep_rows
                )
            )

        else:
            medrep_positions_tensor = torch.empty(
                (0, 2),
                dtype=torch.long,
            )

            medrep_vectors = torch.empty(
                (0, self.medrep_store.embedding_dim),
                dtype=torch.float32,
            )

        labels = torch.tensor(
            [
                feature["labels"]
                for feature in features
            ],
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
    local_rank = int(
        os.environ.get("LOCAL_RANK", "0")
    )
    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    # Initialize distributed communication before the cache phase so exactly
    # one rank performs preprocessing while all other ranks wait.
    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            # Rank 0 may spend a long time building the one-time token cache
            # while the other ranks wait at the synchronization barrier.
            timeout=timedelta(hours=6),
        )

    # --------------------------------------------------------
    # PHASE 1: TOKENIZE + CACHE ONCE
    # --------------------------------------------------------
    if rank == 0:
        cache_ready = (
            token_cache_is_valid(TOKEN_CACHE_DIR)
            and not REBUILD_TOKEN_CACHE
        )

        if cache_ready:
            print(
                f"Using existing tokenized EHR cache: {TOKEN_CACHE_DIR}",
                flush=True,
            )
        else:
            print(
                "Building tokenized EHR cache with a 2,048-event cap per patient. "
                "This preprocessing will run once and will NOT be repeated "
                "during training epochs.",
                flush=True,
            )
            build_token_cache()

    if world_size > 1:
        dist.barrier()

    if not token_cache_is_valid(
        TOKEN_CACHE_DIR
    ):
        raise RuntimeError(
            f"Token cache is missing or invalid: {TOKEN_CACHE_DIR}"
        )

    # Force Python to clean up anything left from preprocessing before model
    # initialization. Nonzero ranks never loaded the heavy preprocessing state.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # PHASE 2: TRAIN FROM CACHED INTEGER SEQUENCES
    # --------------------------------------------------------
    metadata = load_cache_metadata(
        TOKEN_CACHE_DIR
    )

    if rank == 0:
        print(
            "Training from cached tokenized EHR sequences:",
            flush=True,
        )
        print(
            f"  subjects={metadata['n_subjects']:,} | "
            f"MAX_EVENTS={metadata['max_events']:,}",
            flush=True,
        )
        print(
            f"  train={metadata['n_train']:,} | "
            f"val={metadata['n_val']:,} | "
            f"test={metadata['n_test']:,}",
            flush=True,
        )
        print(
            "  No MEDS database, CONCEPT.csv, concept_idx.csv, "
            "or tokenizer is loaded during training.",
            flush=True,
        )

    train_dataset = CachedPatientDataset(
        TOKEN_CACHE_DIR,
        SPLIT_TRAIN,
    )

    val_dataset = CachedPatientDataset(
        TOKEN_CACHE_DIR,
        SPLIT_VAL,
    )

    test_dataset = CachedPatientDataset(
        TOKEN_CACHE_DIR,
        SPLIT_TEST,
    )

    # Training needs only the MedRep vector matrix itself.
    medrep_store = MedRepEmbeddingStore(
        MEDREP_EMBEDDINGS_PATH
    )

    if (
        medrep_store.embedding_dim
        != int(metadata["embedding_dim"])
    ):
        raise ValueError(
            "Cached MedRep embedding dimension does not match "
            "the current embedding matrix."
        )

    collator = CachedMedRepCollator(
        pad_token_id=int(
            metadata["pad_token_id"]
        ),
        medrep_store=medrep_store,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = ClinicalModernBERTMedRepClassifier(
        model_name=MODEL_NAME,
        medrep_dim=medrep_store.embedding_dim,
        pos_weight=POS_WEIGHT,
        dropout=0.1,
    )

    model.resize_token_embeddings(
        int(metadata["tokenizer_size"])
    )

    if rank == 0:
        print(
            "Clinical_ModernBERT hidden size: "
            f"{model.backbone.config.hidden_size}",
            flush=True,
        )
        print(
            "MedRep embedding size: "
            f"{medrep_store.embedding_dim}",
            flush=True,
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------
    training_config = TrainingArguments(
        output_dir=OUTPUT_DIR,
        save_safetensors=False,

        num_train_epochs=5,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,

        optim="adamw_torch_fused",
        fp16=False,
        bf16=True,
        tf32=True,

        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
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

        # Safe for a batch that contains no mapped MedRep token.
        ddp_find_unused_parameters=True,

        report_to="mlflow",
        run_name="clinical_modernbert_medrep_cached",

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
        print(
            "Starting Trainer.train() from cached inputs",
            flush=True,
        )

    trainer.train()

    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )

    if rank == 0:
        print(test_metrics, flush=True)

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True,
        )

        # Reload tokenizer ONLY for artifact saving after training.
        # It was deliberately not kept in memory throughout training.
        save_tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
        save_tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    MEDREP_TOKEN
                ]
            }
        )
        save_tokenizer.save_pretrained(
            OUTPUT_DIR
        )
        del save_tokenizer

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

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
