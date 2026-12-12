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
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from hf_ehr.config import Event
from hf_ehr.data.tokenization import CLMBRTokenizer

print(
    f"CUDA available: {torch.cuda.is_available()} | "
    f"GPU count: {torch.cuda.device_count()}",
    flush=True,
)

if torch.cuda.is_available():
    print(
        f"Using GPU 0: {torch.cuda.get_device_name(0)}",
        flush=True,
    )
# ============================================================
# SPEED / NUMERICS
# ============================================================

torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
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

SURVEY_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "survey_data/survey_filt.parquet"
)

ENTRIES_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "v9_gen_data/entries_table_filt_v9.csv"
)

CANCER_PATIENTS_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "survey_data/cancer_subjects.parquet"
)

OUTPUT_DIR = (
    "/home/jupyter/"
    "saved_model_small_bert_ehr_survey_soft_tokens_attention_pool_bce"
)

# The survey branch still consumes raw survey text, so it retains the
# domain-specific Clinical ModernBERT encoder.
SURVEY_MODEL_NAME = "Simonlee711/Clinical_ModernBERT"

# Native CLMBR GPT EHR branch.  The survey branch still produces continuous
# soft tokens that are prepended to the CLMBR token embedding sequence.
EHR_MODEL_NAME = "StanfordShahLab/gpt-base-1024-clmbr"

# Existing MedRep / OMOP vocabulary files for the EHR branch.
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

# Derived cache only. It is built from CONCEPT.csv + concept_idx.csv.
MEDREP_LOOKUP_CACHE_PATH = os.environ.get(
    "MEDREP_LOOKUP_CACHE_PATH",
    os.path.join(
        MEDREP_DIR,
        "omop_source_code_to_medrep_row_singlecol_idx.parquet",
    ),
)

NUM_GENES = 9
POS_WEIGHT = 60
NON_CANCER_VALIDATION_SIZE = 10000
NON_CANCER_VALIDATION_SEED = 431
CANCER_MULTILABEL_SPLIT_SEED = 97
GENE_NAMES = ['MSH2', 'MLH1', 'APC', 'POT1', 'CDKN2A', 'BRCA2', 'TP53', 'NF1', 'BRCA1']

# EHR event construction/truncation.
MAX_EVENTS = 4096
KEEP_FIRST_EVENTS = 1024
MAX_EHR_TOKENS = 1024
KEEP_FIRST_EHR_TOKENS = 128

# Survey token budget from the survey-only branch.
MAX_SURVEY_TOKENS = 2048

# Estimate the survey-length distribution from a fixed, reproducible sample of
# eligible EHR+survey patients. Patients below its first quartile are removed
# from every cohort/split before labels are loaded.
SURVEY_LENGTH_SAMPLE_SIZE = 3_000
SURVEY_LENGTH_SAMPLE_SEED = 271

# Keep the exact batch sizes from the fast survey-only script.
TRAIN_BATCH_SIZE = 12
EVAL_BATCH_SIZE = 12

NUM_EPOCHS = 200

# Cohort used for training.  Validation still reports cancer and non-cancer
# metrics separately.  When False, the model trains only on the cancer training
# split and uses the fixed non-cancer holdout only for validation.  When True,
# all non-cancer patients outside the fixed non-cancer validation holdout are
# added to the training set.
TRAIN_WITH_NON_CANCER_PATIENTS = False

# Two downstream training stages:
#   1) freeze transformer backbones and train only the classifier/fusion layers;
#   2) unfreeze the full model and apply EHR augmentations to training batches.
USE_TWO_STAGE_TRAINING = True
FROZEN_BACKBONE_EPOCHS = 10
FROZEN_BACKBONE_LOG_EVERY_N_STEPS = 50
FULL_FINETUNE_LOG_EVERY_N_STEPS = 50

# Stage-2 EHR augmentation.  These are applied only to training batches during
# the full fine-tuning stage; validation/test inputs remain untouched.
USE_EHR_AUGMENTATION_IN_STAGE2 = True
EHR_MEDREP_TOKEN_DROPOUT_PROB = 0.10
EHR_VISIT_DROPOUT_PROB = 0.10
EHR_AUGMENTATION_SEED = 42

# When True, cancer clinical events on/after the earliest malignancy
# condition_start_date are excluded. Set False to use full cancer histories.
FILTER_CANCER_EHR_BEFORE_FIRST_MALIGNANCY = False

# Set False for a strictly EHR-only experiment. In that mode the script does
# not load survey records/tokenizer/backbone, does not create survey soft
# tokens, and pools only the final EHR hidden states for classification.
USE_SURVEY = True

# Match the fast cached-training setup: tokenize/pad batches ahead of the GPU.
DATALOADER_NUM_WORKERS = 2
DATALOADER_PREFETCH_FACTOR = 2

# Light fine-tuning of the pretrained survey encoder and CLMBR GPT EHR
# backbone. These are separate constants so either branch can be tuned later.
EHR_FUSION_LEARNING_RATE = 1e-5
SURVEY_BACKBONE_LEARNING_RATE = 1e-5

# Newly initialized soft-token adapter + classifier can learn faster than the
# pretrained encoders.
SOFT_TOKEN_LEARNING_RATE = 1e-4
ATTENTION_POOL_LEARNING_RATE = 1e-4
CLASSIFIER_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

# The fast setup did not recompute activations during backward.
USE_GRADIENT_CHECKPOINTING = False

# Build each patient's MEDS-derived record once before training instead of
# reopening and parsing it at every epoch.  This does not change any input.
CACHE_PATIENT_RECORDS = True

# Survey -> learned attention pooling -> K continuous soft tokens.
# These K tokens are prepended to the native CLMBR token embeddings before the
# CLMBR GPT backbone runs, so every causal EHR hidden state can condition on
# the survey-derived context. The final attention pool uses the last valid EHR
# hidden state as query.
NUM_SURVEY_SOFT_TOKENS = 128

# MAX_EHR_TOKENS is the total CLMBR context budget, including survey soft
# tokens when USE_SURVEY=True. The collator reserves the remaining positions
# for native CLMBR token IDs and the model prepends the soft tokens afterward.
CLMBR_TOTAL_MAX_TOKENS = MAX_EHR_TOKENS
EHR_FUSION_MAX_POSITION_EMBEDDINGS = CLMBR_TOTAL_MAX_TOKENS

# Final patient representation:
#   The last valid EHR hidden state is used as a patient-specific query over
#   the final CLMBR/soft-token sequence plus the raw survey sequence. The
#   classifier receives the attention-pooled value output.
FINAL_POOL_NUM_HEADS = 12
# Dropout applied to the final attention-pooled patient representation before
# normalization/classification.  This is separate from attention-weight dropout.
ATTENTION_POOL_DROPOUT = 0.2

MLP_HIDDEN_DIM = 1024
MLP_DROPOUT = 0.2

# The survey uses Clinical ModernBERT. Its representation is converted into
# soft tokens that condition a separate, shallow 2-layer BERT EHR/fusion
# encoder. Both branches remain trainable.

ALLOWED_TABLES = {
    "drug_exposure",
    "condition",
    # "measurement",
    # "procedure",
    "person",
}

# These PPI events are demographics even when their MEDS table is not
# ``person``.  They are represented as ordinary BERT text tokens rather than
# MedRep placeholders and are placed before the chronological visit history.
DEMOGRAPHIC_CODE_MAP = {
    "PPI/GenderIdentity_Woman": "Gender/F",
    "PPI/GenderIdentity_Man": "Gender/M",
    "PPI/WhatRaceEthnicity_Asian": "Race/2",
    "PPI/WhatRaceEthnicity_Black": "Race/3",
    "PPI/WhatRaceEthnicity_White": "Race/5",
}

# These demographic events are ordinary text (not MedRep placeholders). Convert
# their compact source codes into words the shallow EHR BERT can interpret.
INTERPRETABLE_DEMOGRAPHIC_TEXT = {
    "Ethnicity/Hispanic": "Ethnicity: Hispanic or Latino",
    "Ethnicity/Not Hispanic": "Ethnicity: Not Hispanic",
    "Gender/F": "Gender: Female",
    "Gender/M": "Gender: Male",
    "Gender/O": "Gender: Other",
    "Race/1": "Race: American Indian or Alaska Native",
    "Race/2": "Race: Asian",
    "Race/3": "Race: Black or African American",
    "Race/4": "Race: Native Hawaiian or Other Pacific Islander",
    "Race/5": "Race: White",
    "AoU_General/GenderIdentity_GeneralizedDiffGender": (
        "Gender identity: Gender diverse"
    ),
}

CLMBR_DEMOGRAPHIC_CODE_MAP = {
    "PPI/GenderIdentity_Woman": "Gender/F",
    "PPI/GenderIdentity_Man": "Gender/M",
    "PPI/WhatRaceEthnicity_Asian": "Race/2",
    "PPI/WhatRaceEthnicity_Black": "Race/3",
    "PPI/WhatRaceEthnicity_White": "Race/5",
}

# EHR branch placeholder/sentinel tokens.
MEDREP_TOKEN = "<MEDREP>"
VISIT_END_TOKEN = "<VISIT_END>"

EHR_PROMPT = (
    "Task: predict whether this patient has a germline genetic predisposition. "
    "Germline predisposition has an approximate prevalence of 2.7% in this cohort. "
    "Demographic and person-table information, when available, is listed first. "
    "The patient history below is organized chronologically by visit. "
    "Each line begins with the date of the visit in YYYY-MM-DD format, followed "
    "by the medical concept tokens observed during that visit. "
    "Patient history:"
)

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


def multilabel_train_val_test_split(
    subject_ids,
    gene_labels_by_subject,
    seed,
):
    """
    Iteratively allocate cancer patients to 70% / 15% / 15% partitions using
    the full 12-gene label vector.  Each partition targets the source cancer
    cohort's per-gene prevalence (subject to integer rounding and the fact
    that one patient may carry multiple genes).
    """
    subject_ids = np.asarray(sorted(int(x) for x in subject_ids))
    gene_label_matrix = np.stack([
        gene_labels_by_subject[int(subject_id)]
        for subject_id in subject_ids
    ]).astype(np.int64)

    gene_carrier_counts = gene_label_matrix.sum(axis=0)
    n_subjects = len(subject_ids)
    split_sizes = np.asarray([
        int(round(0.70 * n_subjects)),
        int(round(0.15 * n_subjects)),
        0,
    ])
    split_sizes[2] = n_subjects - split_sizes[0] - split_sizes[1]
    split_fractions = split_sizes / n_subjects

    desired_gene_counts = np.outer(
        split_fractions,
        gene_carrier_counts,
    )
    desired_subject_counts = split_sizes.astype(np.float64)
    assignments = np.full(n_subjects, -1, dtype=np.int8)
    rng = np.random.default_rng(seed)

    while np.any(assignments < 0):
        unassigned_mask = assignments < 0
        remaining_gene_counts = gene_label_matrix[
            unassigned_mask
        ].sum(axis=0)
        active_genes = np.flatnonzero(remaining_gene_counts > 0)

        if active_genes.size:
            rarest_count = remaining_gene_counts[active_genes].min()
            rarest_genes = active_genes[
                remaining_gene_counts[active_genes] == rarest_count
            ]
            gene_index = int(rng.choice(rarest_genes))
            candidate_indices = np.flatnonzero(
                unassigned_mask & (gene_label_matrix[:, gene_index] == 1)
            )
            sample_index = int(rng.choice(candidate_indices))
        else:
            candidate_indices = np.flatnonzero(unassigned_mask)
            sample_index = int(rng.choice(candidate_indices))
            gene_index = None

        eligible_splits = np.flatnonzero(desired_subject_counts > 0)
        if gene_index is not None:
            highest_need = desired_gene_counts[
                eligible_splits,
                gene_index,
            ].max()
            eligible_splits = eligible_splits[
                np.isclose(
                    desired_gene_counts[eligible_splits, gene_index],
                    highest_need,
                )
            ]

        highest_capacity = desired_subject_counts[eligible_splits].max()
        eligible_splits = eligible_splits[
            np.isclose(
                desired_subject_counts[eligible_splits],
                highest_capacity,
            )
        ]
        split_index = int(rng.choice(eligible_splits))

        assignments[sample_index] = split_index
        desired_subject_counts[split_index] -= 1
        positive_gene_indices = np.flatnonzero(
            gene_label_matrix[sample_index] == 1
        )
        desired_gene_counts[
            split_index,
            positive_gene_indices,
        ] -= 1

    def get_split_gene_counts():
        return np.asarray([
            gene_label_matrix[assignments == split_index].sum(axis=0)
            for split_index in range(3)
        ])

    split_subject_ids = [
        sorted(subject_ids[assignments == split_index].tolist())
        for split_index in range(3)
    ]
    split_gene_counts = get_split_gene_counts()
    return (
        split_subject_ids[0],
        split_subject_ids[1],
        split_subject_ids[2],
        split_gene_counts,
    )


def multilabel_evaluation_holdout(
    subject_ids,
    gene_labels_by_subject,
    holdout_size,
    seed,
):
    """
    Select a fixed-size evaluation-only cohort whose per-gene prevalence
    matches the source non-cancer cohort as closely as possible.  There is no
    minimum-carrier override: rare genes retain their natural prevalence.
    """
    subject_ids = np.asarray(sorted(int(x) for x in subject_ids))
    if len(subject_ids) < holdout_size:
        raise RuntimeError(
            f"Need {holdout_size:,} subjects for the evaluation holdout but "
            f"only {len(subject_ids):,} are available."
        )

    gene_label_matrix = np.stack([
        gene_labels_by_subject[int(subject_id)]
        for subject_id in subject_ids
    ]).astype(np.int64)
    gene_carrier_counts = gene_label_matrix.sum(axis=0)
    rng = np.random.default_rng(seed)
    selected_mask = np.zeros(len(subject_ids), dtype=bool)
    desired_gene_counts = np.rint(
        gene_carrier_counts * (holdout_size / len(subject_ids))
    ).astype(np.int64)

    while True:
        selected_gene_counts = gene_label_matrix[
            selected_mask
        ].sum(axis=0)
        unmet_gene_indices = np.flatnonzero(
            selected_gene_counts < desired_gene_counts
        )
        if not len(unmet_gene_indices):
            break

        available_counts = np.asarray([
            np.sum(
                (~selected_mask)
                & (gene_label_matrix[:, gene_index] == 1)
            )
            for gene_index in unmet_gene_indices
        ])
        rarest_available_count = available_counts.min()
        gene_index = int(rng.choice(
            unmet_gene_indices[
                available_counts == rarest_available_count
            ]
        ))
        candidate_indices = np.flatnonzero(
            (~selected_mask)
            & (gene_label_matrix[:, gene_index] == 1)
        )
        if not len(candidate_indices):
            raise RuntimeError(
                "Could not construct the requested multilabel non-cancer "
                "validation cohort."
            )

        gene_deficits = np.maximum(
            desired_gene_counts - selected_gene_counts,
            0,
        )
        candidate_scores = (
            gene_label_matrix[candidate_indices] * gene_deficits
        ).sum(axis=1)
        best_candidates = candidate_indices[
            candidate_scores == candidate_scores.max()
        ]
        selected_mask[int(rng.choice(best_candidates))] = True

        if selected_mask.sum() > holdout_size:
            raise RuntimeError(
                "The requested non-cancer validation size is too small to "
                "represent the observed gene labels."
            )

    # Fill with all-zero-label patients first. If more are needed, choose the
    # candidates that add the fewest excess gene carriers over the targets.
    n_remaining = holdout_size - int(selected_mask.sum())
    zero_label_indices = np.flatnonzero(
        (~selected_mask) & (gene_label_matrix.sum(axis=1) == 0)
    )
    n_zero_to_add = min(n_remaining, len(zero_label_indices))
    if n_zero_to_add:
        selected_mask[rng.choice(
            zero_label_indices,
            size=n_zero_to_add,
            replace=False,
        )] = True

    while selected_mask.sum() < holdout_size:
        selected_gene_counts = gene_label_matrix[selected_mask].sum(axis=0)
        candidate_indices = np.flatnonzero(~selected_mask)
        candidate_excess = np.maximum(
            selected_gene_counts + gene_label_matrix[candidate_indices]
            - desired_gene_counts,
            0,
        ).sum(axis=1)
        best_candidates = candidate_indices[
            candidate_excess == candidate_excess.min()
        ]
        selected_mask[int(rng.choice(best_candidates))] = True

    holdout_gene_counts = gene_label_matrix[selected_mask].sum(axis=0)
    return (
        sorted(subject_ids[selected_mask].tolist()),
        holdout_gene_counts,
    )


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

    VOCABULARY_ALIASES = {
        "ICD-10-CM": "ICD10CM",
        "ICD10CM": "ICD10CM",
        "ICD-10": "ICD10CM",
        "ICD-9-CM": "ICD9CM",
        "ICD9CM": "ICD9CM",
        "ICD-9": "ICD9CM",
        "ICD-10-PCS": "ICD10PCS",
        "ICD10PCS": "ICD10PCS",
        "CPT": "CPT4",
        "CPT4": "CPT4",
        "HCPCS": "HCPCS",
        "LOINC": "LOINC",
        "RXNORM": "RxNorm",
        "RxNorm": "RxNorm",
        'RXNORM_DRUG': "RxNorm",
        "SNOMED": "SNOMED",
        "NDC": "NDC",
        "ICD-O": "ICDO3",
        "ICDO3": "ICDO3",
    }

    return VOCABULARY_ALIASES.get(v, v)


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

        # Cache both successful and failed normalized code lookups.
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


def _clean_visit_id(value):
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    value = str(value).strip()
    return value if value else None


def get_event_date(meds_event):
    """Return the event date as YYYY-MM-DD for the visit-line prefix."""
    event_time = meds_event.time

    if event_time is None:
        return "UNKNOWN_DATE"

    try:
        return event_time.date().isoformat()
    except Exception:
        value = str(event_time).strip()
        match = re.match(r"^(\d{4}-\d{2}-\d{2})", value)
        return match.group(1) if match else "UNKNOWN_DATE"


def get_visit_key(meds_event, properties):
    """
    Prefer an explicit visit/encounter ID. If unavailable, use calendar date
    for grouping. The visit date enters the model, but time-of-day does not.
    """
    for key in (
        "visit_occurrence_id",
        "visit_id",
        "encounter_id",
        "encounter",
    ):
        value = _clean_visit_id(
            properties.get(key)
        )
        if value is not None:
            return ("visit", value)

    event_time = meds_event.time

    if event_time is None:
        return ("unknown", "")

    try:
        return (
            "date",
            event_time.date().isoformat(),
        )
    except Exception:
        return ("time", str(event_time))


def format_prefixed_person_event(meds_event, properties):
    """
    Convert a demographic/person-table event to regular EHR text.

    These events intentionally do not become ``<MEDREP>`` placeholders: MedRep
    has no guaranteed representation for the person table, and the text must
    appear before every visit line in the EHR sequence.
    """
    original_code = safe_text(meds_event.code)
    if original_code == "MEDS_BIRTH":
        birth_date = get_event_date(meds_event)
        if birth_date == "UNKNOWN_DATE":
            return "Date of birth: Unknown"
        return f"Date of birth: {birth_date}"

    code = DEMOGRAPHIC_CODE_MAP.get(original_code, original_code)
    code = INTERPRETABLE_DEMOGRAPHIC_TEXT.get(code, code)

    parts = [code]

    value = properties.get("numeric_value")
    if value is None:
        value = properties.get("text_value")

    value_text = safe_text(value)
    if value_text:
        parts.append(value_text)

    unit_text = safe_text(properties.get("unit"))
    if unit_text:
        parts.append(unit_text)

    return " ".join(part for part in parts if part)


def meds_subject_to_patient_string(
    subject,
    medrep_lookup,
    max_events=MAX_EVENTS,
    keep_first_events=KEEP_FIRST_EVENTS,
    ehr_cutoff_date=None,
):
    """
    Final model representation:

        EHR_PROMPT
        <MEDREP> <MEDREP> ... <VISIT_END>
        <MEDREP> ...          <VISIT_END>
        ...

    Every line is one chronological visit and begins with its YYYY-MM-DD date.
    Every mapped clinical event is one MedRep placeholder. No time-of-day,
    table names, vocabulary names, raw source codes, values, or units are
    included in visit lines. Demographic events and every event from the
    ``person`` table are instead written as plain text immediately after the
    prompt and before all visit/MedRep tokens. Unmapped non-person events are
    dropped.

    If ehr_cutoff_date is provided, clinical events on that date and later
    are excluded. Undated clinical events are also excluded because their
    temporal relation to the cutoff cannot be determined. If > max_events
    mapped events exist, retain the first keep_first_events and the most recent
    remaining mapped events.
    """
    max_events = int(max_events)
    keep_first_events = int(keep_first_events)

    if max_events <= 0:
        raise ValueError("max_events must be > 0.")

    keep_first_events = min(
        max(keep_first_events, 0),
        max_events,
    )

    visits = []
    visit_index = {}
    prefixed_person_events = []

    for meds_event in subject.events:
        properties = dict(meds_event)
        table = properties.get("table")

        original_code = safe_text(meds_event.code)
        if (
            original_code in DEMOGRAPHIC_CODE_MAP
            or table == "person"
        ):
            prefixed_event = format_prefixed_person_event(
                meds_event,
                properties,
            )
            if prefixed_event:
                prefixed_person_events.append(prefixed_event)
            continue

        if table not in ALLOWED_TABLES:
            continue

        if ehr_cutoff_date is not None:
            event_date = get_event_date(meds_event)
            if (
                event_date == "UNKNOWN_DATE"
                or event_date >= ehr_cutoff_date.isoformat()
            ):
                continue

        vocabulary_id, source_code = (
            extract_vocab_and_source_code(
                meds_event,
                properties,
            )
        )

        medrep_row = medrep_lookup.lookup(
            vocabulary_id=vocabulary_id,
            source_code=source_code,
        )

        if medrep_row is None:
            continue

        visit_key = get_visit_key(
            meds_event,
            properties,
        )

        if visit_key not in visit_index:
            visit_index[visit_key] = len(visits)
            visits.append(
                {
                    "key": visit_key,
                    "date": get_event_date(meds_event),
                    "rows": [],
                }
            )

        visits[
            visit_index[visit_key]
        ]["rows"].append(
            int(medrep_row)
        )

    flattened = []
    for visit_idx, visit in enumerate(visits):
        for medrep_row in visit["rows"]:
            flattened.append(
                (
                    visit_idx,
                    int(medrep_row),
                )
            )

    if len(flattened) > max_events:
        keep_last_events = (
            max_events - keep_first_events
        )

        selected_indices = set(
            range(keep_first_events)
        )

        if keep_last_events > 0:
            selected_indices.update(
                range(
                    len(flattened) - keep_last_events,
                    len(flattened),
                )
            )

        retained_by_visit = {}

        for flat_idx, (
            visit_idx,
            medrep_row,
        ) in enumerate(flattened):
            if flat_idx not in selected_indices:
                continue

            retained_by_visit.setdefault(
                visit_idx,
                [],
            ).append(
                medrep_row
            )

        retained_visits = [
            {
                "date": visits[visit_idx]["date"],
                "rows": retained_by_visit[visit_idx],
            }
            for visit_idx in sorted(
                retained_by_visit
            )
            if retained_by_visit[visit_idx]
        ]

    else:
        retained_visits = [
            {
                "date": visit["date"],
                "rows": visit["rows"],
            }
            for visit in visits
            if visit["rows"]
        ]

    visit_lines = []
    medrep_rows = []

    for visit in retained_visits:
        visit_date = visit["date"]
        visit_rows = visit["rows"]

        visit_lines.append(
            visit_date
            + " "
            + " ".join(
                [MEDREP_TOKEN] * len(visit_rows)
                + [VISIT_END_TOKEN]
            )
        )

        medrep_rows.extend(
            int(row)
            for row in visit_rows
        )

    patient_sections = []
    if prefixed_person_events:
        patient_sections.append(
            "Demographics and person information:"
        )
        patient_sections.extend(prefixed_person_events)

    patient_sections.extend(visit_lines)

    if patient_sections:
        patient_text = EHR_PROMPT + "\n" + "\n".join(patient_sections)
    else:
        patient_text = EHR_PROMPT

    return (
        patient_text,
        medrep_rows,
        len(medrep_rows),
        len(retained_visits),
    )


def augment_ehr_text_and_medrep_rows(
    ehr_text,
    medrep_rows,
    rng,
    medrep_token_dropout_prob=0.0,
    visit_dropout_prob=0.0,
):
    """
    Apply training-time EHR augmentation while preserving placeholder alignment.

    Each visit is represented as one text line containing one or more
    ``<MEDREP>`` placeholders followed by ``<VISIT_END>``.  Dropping a visit
    therefore means dropping that full line and the matching MedRep rows.
    Dropping MedRep tokens means reducing the number of placeholders on a kept
    visit line and dropping the same rows from ``medrep_rows``.
    """
    medrep_token_dropout_prob = float(medrep_token_dropout_prob)
    visit_dropout_prob = float(visit_dropout_prob)

    if (
        medrep_token_dropout_prob <= 0.0
        and visit_dropout_prob <= 0.0
    ):
        return ehr_text, medrep_rows

    if medrep_token_dropout_prob >= 1.0:
        raise ValueError("EHR_MEDREP_TOKEN_DROPOUT_PROB must be < 1.0.")
    if visit_dropout_prob >= 1.0:
        raise ValueError("EHR_VISIT_DROPOUT_PROB must be < 1.0.")

    lines = ehr_text.splitlines()
    augmented_lines = []
    augmented_medrep_rows = []
    medrep_cursor = 0
    saw_visit_line = False

    for line in lines:
        n_markers = line.count(MEDREP_TOKEN)

        if n_markers == 0:
            augmented_lines.append(line)
            continue

        saw_visit_line = True
        visit_rows = list(
            medrep_rows[
                medrep_cursor:medrep_cursor + n_markers
            ]
        )
        medrep_cursor += n_markers

        if len(visit_rows) != n_markers:
            raise RuntimeError(
                "EHR augmentation found fewer MedRep rows than "
                "<MEDREP> placeholders."
            )

        if visit_dropout_prob > 0.0 and rng.random() < visit_dropout_prob:
            continue

        kept_rows = visit_rows
        if medrep_token_dropout_prob > 0.0:
            keep_mask = (
                rng.random(n_markers) >= medrep_token_dropout_prob
            )
            kept_rows = [
                row
                for row, keep in zip(visit_rows, keep_mask)
                if keep
            ]

        if not kept_rows:
            continue

        visit_prefix = line.split(MEDREP_TOKEN, 1)[0].rstrip()
        augmented_lines.append(
            visit_prefix
            + " "
            + " ".join(
                [MEDREP_TOKEN] * len(kept_rows)
                + [VISIT_END_TOKEN]
            )
        )
        augmented_medrep_rows.extend(int(row) for row in kept_rows)

    if medrep_cursor != len(medrep_rows):
        raise RuntimeError(
            "EHR augmentation alignment failed: not every MedRep row was "
            "matched to a <MEDREP> placeholder."
        )

    # Avoid producing a completely clinical-token-free EHR when the original
    # sequence had visit lines.  This keeps every training patient usable even
    # with stochastic line/token dropout.
    if saw_visit_line and not augmented_medrep_rows:
        return ehr_text, medrep_rows

    return "\n".join(augmented_lines), augmented_medrep_rows


def meds_subject_to_clmbr_events(subject, ehr_cutoff_date=None):
    """Convert selected MEDS events to native Event objects for CLMBRTokenizer."""
    patient_events = []

    for meds_event in subject.events:
        properties = dict(meds_event)
        table = properties.get("table")
        if table not in ALLOWED_TABLES:
            continue

        if ehr_cutoff_date is not None:
            event_date = get_event_date(meds_event)
            if (
                event_date == "UNKNOWN_DATE"
                or event_date >= ehr_cutoff_date.isoformat()
            ):
                continue

        value = properties.get("numeric_value")
        if value is None:
            value = properties.get("text_value")

        original_code = safe_text(meds_event.code)
        patient_events.append(
            Event(
                code=CLMBR_DEMOGRAPHIC_CODE_MAP.get(
                    original_code,
                    original_code,
                ),
                value=value,
                unit=properties.get("unit"),
                start=meds_event.time,
                end=properties.get("end"),
            )
        )

    return patient_events


# ============================================================
# JOINT EHR + SURVEY DATASET
# ============================================================

class EHRSurveyDataset(Dataset):
    def __init__(
        self,
        meds_database,
        subject_ids,
        survey_text_by_subject,
        labels_by_subject,
        gene_labels_by_subject,
        use_survey=USE_SURVEY,
        ehr_cutoff_dates_by_subject=None,
    ):
        self.meds_database = meds_database
        self.subject_ids = [int(x) for x in subject_ids]
        self.survey_text_by_subject = survey_text_by_subject
        self.labels_by_subject = labels_by_subject
        self.gene_labels_by_subject = gene_labels_by_subject
        self.use_survey = bool(use_survey)
        self.ehr_cutoff_dates_by_subject = (
            ehr_cutoff_dates_by_subject or {}
        )
        self.cached_items = None
        if CACHE_PATIENT_RECORDS:
            print(
                f"Caching {len(self.subject_ids):,} patient records for this split...",
                flush=True,
            )
            self.cached_items = [
                self._build_item(subject_id)
                for subject_id in self.subject_ids
            ]

    def __len__(self):
        return len(self.subject_ids)

    def _build_item(self, subject_id):
        subject = self.meds_database[subject_id]

        ehr_events = meds_subject_to_clmbr_events(
            subject,
            ehr_cutoff_date=self.ehr_cutoff_dates_by_subject.get(subject_id),
        )

        item = {
            "subject_id": subject_id,
            "ehr_events": ehr_events,
            "n_ehr_events": len(ehr_events),
            "labels": float(self.labels_by_subject[subject_id]),
            "gene_labels": self.gene_labels_by_subject[subject_id],
        }

        if self.use_survey:
            item["survey_text"] = self.survey_text_by_subject[subject_id]

        return item

    def __getitem__(self, index):
        if self.cached_items is not None:
            return self.cached_items[index]
        return self._build_item(self.subject_ids[index])


# ============================================================
# JOINT COLLATOR
# ============================================================

@dataclass
class EHRSurveyCollator:
    ehr_tokenizer: object
    survey_tokenizer: object = None
    use_survey: bool = USE_SURVEY
    max_ehr_length: int = MAX_EHR_TOKENS
    keep_first_ehr_tokens: int = KEEP_FIRST_EHR_TOKENS
    max_survey_length: int = MAX_SURVEY_TOKENS
    enable_ehr_augmentation: bool = False
    medrep_token_dropout_prob: float = 0.0
    visit_dropout_prob: float = 0.0
    augmentation_seed: int = EHR_AUGMENTATION_SEED

    def __post_init__(self):
        self._augmentation_rng = None

    def _get_augmentation_rng(self):
        if self._augmentation_rng is None:
            # Include PID so DataLoader workers do not share identical streams.
            worker_seed = int(self.augmentation_seed) + os.getpid()
            self._augmentation_rng = np.random.default_rng(worker_seed)
        return self._augmentation_rng

    def _tokenize_ehr_one(self, ehr_events):
        encoded = self.ehr_tokenizer(
            [ehr_events],
            add_special_tokens=True,
            return_tensors="pt",
        )

        ids = encoded["input_ids"].squeeze(0).long()

        if len(ids) > self.max_ehr_length:
            keep_first = min(
                self.keep_first_ehr_tokens,
                self.max_ehr_length,
            )
            keep_last = self.max_ehr_length - keep_first

            if keep_last > 0:
                ids = torch.cat(
                    [
                        ids[:keep_first],
                        ids[-keep_last:],
                    ]
                )
            else:
                ids = ids[:keep_first]

        return ids

    def __call__(self, features):
        # --------------------
        # EHR branch
        # --------------------
        encoded_ehr = []

        for feature in features:
            ids = self._tokenize_ehr_one(feature["ehr_events"])
            encoded_ehr.append(ids)

        max_ehr_len = max(len(x) for x in encoded_ehr)
        pad_id = getattr(self.ehr_tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0

        ehr_input_ids = torch.full(
            (len(features), max_ehr_len),
            fill_value=pad_id,
            dtype=torch.long,
        )
        ehr_attention_mask = torch.zeros(
            (len(features), max_ehr_len),
            dtype=torch.long,
        )

        for batch_idx, ids in enumerate(encoded_ehr):
            n = len(ids)
            ehr_input_ids[batch_idx, :n] = ids
            ehr_attention_mask[batch_idx, :n] = 1

        labels = torch.tensor(
            [feature["labels"] for feature in features],
            dtype=torch.float32,
        )
        gene_labels = torch.tensor(
            [feature["gene_labels"] for feature in features],
            dtype=torch.float32,
        )

        batch = {
            "ehr_input_ids": ehr_input_ids,
            "ehr_attention_mask": ehr_attention_mask,
            "labels": labels,
            "gene_labels": gene_labels,
        }

        if self.use_survey:
            if self.survey_tokenizer is None:
                raise RuntimeError("survey_tokenizer is required when USE_SURVEY=True.")

            survey_texts = [
                feature["survey_text"]
                for feature in features
            ]
            survey_encoded = self.survey_tokenizer(
                survey_texts,
                padding=True,
                truncation=True,
                max_length=self.max_survey_length,
                return_tensors="pt",
            )
            batch["survey_input_ids"] = survey_encoded["input_ids"]
            batch["survey_attention_mask"] = survey_encoded["attention_mask"]

        return batch


# ============================================================
# SURVEY SOFT-TOKEN CONDITIONING + SHALLOW EHR/FUSION BERT
# ============================================================

class SoftTokenConditionedSmallBERT(nn.Module):
    """
    Two execution modes controlled by ``use_survey``:

    - True: survey ModernBERT produces K learned soft tokens, which are
      inserted after EHR [CLS]; final pooling uses survey and conditioned-EHR
      non-CLS states.
    - False: no survey records, survey encoder, soft-token adapter, or survey
      states are used. The shallow BERT receives only EHR tokens, and final
      pooling uses only EHR non-CLS states.

    In both modes, the final EHR [CLS] state is the pooling query and is not
    directly passed to the classifier.
    """

    def __init__(
        self,
        ehr_model_name,
        survey_model_name,
        medrep_dim,
        use_survey=USE_SURVEY,
        num_soft_tokens=NUM_SURVEY_SOFT_TOKENS,
        max_ehr_tokens=MAX_EHR_TOKENS,
        max_position_embeddings=EHR_FUSION_MAX_POSITION_EMBEDDINGS,
        final_pool_num_heads=FINAL_POOL_NUM_HEADS,
        attention_pool_dropout=ATTENTION_POOL_DROPOUT,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        pos_weight=POS_WEIGHT,
        dropout=MLP_DROPOUT,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    ):
        super().__init__()

        self.ehr_backbone = AutoModel.from_pretrained(
            ehr_model_name,
            torch_dtype=torch.bfloat16,
        )
        self.use_survey = bool(use_survey)
        self.survey_backbone = None
        if self.use_survey:
            self.survey_backbone = AutoModel.from_pretrained(
                survey_model_name,
                torch_dtype=torch.bfloat16,
            )

        self.num_soft_tokens = (
            int(num_soft_tokens) if self.use_survey else 0
        )
        self.max_ehr_tokens = int(max_ehr_tokens)
        required_max_positions = (
            self.max_ehr_tokens + self.num_soft_tokens
        )
        self.fusion_max_position_embeddings = int(
            max_position_embeddings
        )

        if self.use_survey and self.num_soft_tokens <= 0:
            raise ValueError("num_soft_tokens must be > 0.")

        if self.max_ehr_tokens <= 0:
            raise ValueError("max_ehr_tokens must be > 0.")

        if self.fusion_max_position_embeddings != required_max_positions:
            raise ValueError(
                "max_position_embeddings must equal max_ehr_tokens + "
                "num_soft_tokens. Got "
                f"{self.fusion_max_position_embeddings} vs "
                f"{self.max_ehr_tokens} + {self.num_soft_tokens} = "
                f"{required_max_positions}."
            )

        self._resize_ehr_position_embeddings(
            self.fusion_max_position_embeddings
        )

        ehr_hidden = int(self.ehr_backbone.config.hidden_size)
        survey_hidden = (
            int(self.survey_backbone.config.hidden_size)
            if self.use_survey else ehr_hidden
        )

        if self.use_survey and ehr_hidden != survey_hidden:
            raise ValueError(
                f"EHR and survey hidden sizes differ: {ehr_hidden} vs {survey_hidden}."
            )

        self.hidden_size = ehr_hidden

        if int(medrep_dim) != self.hidden_size:
            raise ValueError(
                "MedRep embedding dimension must exactly match the shallow "
                "EHR/fusion BERT hidden size. "
                f"Got medrep_dim={medrep_dim}, hidden_size={self.hidden_size}."
            )

        # ----------------------------------------------------
        # Learned survey -> K soft-token adapter.
        #
        # Each query learns a different attention distribution over the survey
        # token representations. This avoids collapsing the full survey to one
        # CLS vector before constructing the soft tokens.
        # ----------------------------------------------------
        self.survey_soft_queries = None
        self.soft_token_projection = None
        self.soft_token_norm = None
        if self.use_survey:
            self.survey_soft_queries = nn.Parameter(
                torch.empty(self.num_soft_tokens, self.hidden_size)
            )
            nn.init.normal_(
                self.survey_soft_queries,
                mean=0.0,
                std=0.02,
            )

            self.soft_token_projection = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
            self.soft_token_norm = nn.LayerNorm(self.hidden_size)

        # ----------------------------------------------------
        # Final joint attention pooling.
        #
        # Q: the final survey-conditioned EHR [CLS] hidden state
        # K/V: concatenated final survey and conditioned-EHR hidden states
        # ----------------------------------------------------
        if self.hidden_size % int(final_pool_num_heads) != 0:
            raise ValueError(
                "hidden_size must be divisible by final_pool_num_heads. "
                f"Got {self.hidden_size} and {final_pool_num_heads}."
            )

        pool_dtype = next(self.ehr_backbone.parameters()).dtype

        self.final_attention_pool = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=int(final_pool_num_heads),
            dropout=float(dropout),
            batch_first=True,
            dtype=pool_dtype,
        )
        self.final_pool_dropout = nn.Dropout(float(attention_pool_dropout))
        self.final_pool_norm = nn.LayerNorm(self.hidden_size)

        self.classifier_input_dim = self.hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(self.classifier_input_dim, int(mlp_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(mlp_hidden_dim), 1),
        )

        self.register_buffer(
            "pos_weight",
            torch.tensor(float(pos_weight), dtype=torch.float32),
        )

        if use_gradient_checkpointing:
            self.enable_gradient_checkpointing()

    def _resize_ehr_position_embeddings(self, new_max_positions):
        """
        Resize BERT's learned absolute position table while preserving every
        pretrained position that fits in the new table.

        google/bert_uncased_L-2_H-768_A-12 ships with 512 positions. For the
        current budgets, positions 0..511 are copied and positions 512..639 are
        initialized from the checkpoint's normal initialization distribution.
        """
        new_max_positions = int(new_max_positions)
        embeddings = self.ehr_backbone.embeddings
        old_position_embeddings = embeddings.position_embeddings
        old_max_positions, hidden_size = (
            old_position_embeddings.weight.shape
        )

        if new_max_positions == int(old_max_positions):
            self.ehr_backbone.config.max_position_embeddings = (
                new_max_positions
            )
            return

        new_position_embeddings = nn.Embedding(
            new_max_positions,
            int(hidden_size),
            device=old_position_embeddings.weight.device,
            dtype=old_position_embeddings.weight.dtype,
        )

        initializer_range = float(
            getattr(
                self.ehr_backbone.config,
                "initializer_range",
                0.02,
            )
        )

        with torch.no_grad():
            nn.init.normal_(
                new_position_embeddings.weight,
                mean=0.0,
                std=initializer_range,
            )
            n_to_copy = min(
                int(old_max_positions),
                new_max_positions,
            )
            new_position_embeddings.weight[:n_to_copy].copy_(
                old_position_embeddings.weight[:n_to_copy]
            )

        embeddings.position_embeddings = new_position_embeddings
        embeddings.register_buffer(
            "position_ids",
            torch.arange(new_max_positions).expand((1, -1)),
            persistent=False,
        )

        if hasattr(embeddings, "token_type_ids"):
            embeddings.register_buffer(
                "token_type_ids",
                torch.zeros(
                    (1, new_max_positions),
                    dtype=torch.long,
                ),
                persistent=False,
            )

        self.ehr_backbone.config.max_position_embeddings = (
            new_max_positions
        )

    def enable_gradient_checkpointing(self):
        backbones = [self.ehr_backbone]
        if self.survey_backbone is not None:
            backbones.append(self.survey_backbone)

        for backbone in backbones:
            if hasattr(backbone, "gradient_checkpointing_enable"):
                backbone.gradient_checkpointing_enable()
            if hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False

    def resize_token_embeddings(self, ehr_vocab_size, survey_vocab_size=None):
        # Each backbone uses its matching tokenizer. This preserves the
        # pretrained WordPiece IDs for shallow BERT and the Clinical ModernBERT
        # token IDs for the survey encoder.
        ehr_result = self.ehr_backbone.resize_token_embeddings(
            int(ehr_vocab_size)
        )
        if self.use_survey:
            if survey_vocab_size is None:
                raise ValueError("survey_vocab_size is required when USE_SURVEY=True.")
            self.survey_backbone.resize_token_embeddings(
                int(survey_vocab_size)
            )
        return ehr_result

    def soft_token_parameters(self):
        """Newly initialized parameters used to create survey soft tokens."""
        if not self.use_survey:
            return []

        return [
            self.survey_soft_queries,
            *self.soft_token_projection.parameters(),
            *self.soft_token_norm.parameters(),
        ]

    def pooling_parameters(self):
        """Newly initialized final joint-attention pooling parameters."""
        return [
            *self.final_attention_pool.parameters(),
            *self.final_pool_norm.parameters(),
        ]

    def _forward_survey(
        self,
        survey_input_ids,
        survey_attention_mask,
    ):
        outputs = self.survey_backbone(
            input_ids=survey_input_ids,
            attention_mask=survey_attention_mask,
            return_dict=True,
        )

        return outputs.last_hidden_state

    def _make_survey_soft_tokens(
        self,
        survey_hidden,
        survey_attention_mask,
    ):
        """
        Attention-pool the survey sequence into K continuous soft tokens.

        survey_hidden: [B, S, H]
        queries:       [K, H]
        scores:        [B, K, S]
        output:        [B, K, H]
        """
        # Keep the large B x S x H tensor in the backbone's bf16 dtype. Only
        # the tiny B x K x H pooled tensor is converted to float32 for the
        # newly initialized projection/LayerNorm.
        queries = self.survey_soft_queries.to(
            dtype=survey_hidden.dtype,
            device=survey_hidden.device,
        )

        scale = self.hidden_size ** -0.5

        attention_scores = torch.einsum(
            "bsh,kh->bks",
            survey_hidden,
            queries,
        ) * scale

        valid_tokens = survey_attention_mask.bool().unsqueeze(1)
        attention_scores = attention_scores.masked_fill(
            ~valid_tokens,
            torch.finfo(attention_scores.dtype).min,
        )

        # Softmax in fp32 for numerical stability, then return to bf16 for the
        # weighted sum over the long survey sequence.
        attention_weights = torch.softmax(
            attention_scores.float(),
            dim=-1,
        ).to(dtype=survey_hidden.dtype)

        pooled = torch.bmm(
            attention_weights,
            survey_hidden,
        )

        pooled_fp32 = pooled.float()
        query_identity = self.survey_soft_queries.unsqueeze(0).expand(
            survey_hidden.shape[0],
            -1,
            -1,
        )

        soft_tokens = self.soft_token_norm(
            pooled_fp32
            + query_identity
            + self.soft_token_projection(pooled_fp32)
        )

        return soft_tokens

    def _forward_ehr(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        medrep_positions,
        medrep_vectors,
        survey_soft_tokens=None,
    ):
        inputs_embeds = (
            self.ehr_backbone
            .get_input_embeddings()(ehr_input_ids)
        )

        # Replace the EHR <MEDREP> placeholder embeddings first. After this, we
        # can insert survey soft tokens without needing to shift the recorded
        # MedRep positions.
        if medrep_positions.numel() > 0:
            medrep_embeds = medrep_vectors.to(
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )

            if medrep_embeds.shape[-1] != inputs_embeds.shape[-1]:
                raise RuntimeError(
                    "MedRep vector dimension does not match the shallow "
                    "EHR/fusion BERT embedding dimension: "
                    f"{medrep_embeds.shape[-1]} vs {inputs_embeds.shape[-1]}"
                )

            batch_idx = medrep_positions[:, 0]
            token_idx = medrep_positions[:, 1]

            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[batch_idx, token_idx] = medrep_embeds

        conditioned_attention_mask = ehr_attention_mask
        if self.use_survey:
            if survey_soft_tokens is None:
                raise ValueError("survey_soft_tokens are required when USE_SURVEY=True.")

            soft_tokens = survey_soft_tokens.to(
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )

            # Insert after EHR CLS so CLS remains at position 0.
            inputs_embeds = torch.cat(
                [
                    inputs_embeds[:, :1, :],
                    soft_tokens,
                    inputs_embeds[:, 1:, :],
                ],
                dim=1,
            )

            soft_attention_mask = torch.ones(
                (
                    ehr_attention_mask.shape[0],
                    self.num_soft_tokens,
                ),
                dtype=ehr_attention_mask.dtype,
                device=ehr_attention_mask.device,
            )

            conditioned_attention_mask = torch.cat(
                [
                    ehr_attention_mask[:, :1],
                    soft_attention_mask,
                    ehr_attention_mask[:, 1:],
                ],
                dim=1,
            )

        max_positions = getattr(
            self.ehr_backbone.config,
            "max_position_embeddings",
            None,
        )
        if (
            max_positions is not None
            and inputs_embeds.shape[1] > int(max_positions)
        ):
            raise RuntimeError(
                "EHR tokens + survey soft tokens exceed the EHR backbone's "
                "maximum position length: "
                f"{inputs_embeds.shape[1]} > {int(max_positions)}. "
                "Reduce MAX_EHR_TOKENS or NUM_SURVEY_SOFT_TOKENS."
            )

        outputs = self.ehr_backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=conditioned_attention_mask,
            return_dict=True,
        )

        return outputs.last_hidden_state, conditioned_attention_mask

    def _joint_attention_pool(
        self,
        ehr_hidden,
        ehr_attention_mask,
        survey_hidden=None,
        survey_attention_mask=None,
    ):
        """
        Construct one patient vector by attention-pooling across both final
        encoded sequences.

        The final survey-conditioned EHR [CLS] state supplies the query. The
        survey and EHR [CLS] positions are deliberately excluded from the
        key/value sequence. The EHR sequence still contains the K survey soft
        tokens inserted after [CLS], so the pooler can select information from
        the raw survey encoding, conditioned EHR tokens, and survey soft-token
        states without passing either CLS state directly to the classifier.

        survey_hidden: [B, S, H]
        ehr_hidden:    [B, E + K, H]
        output:        [B, H]
        """
        pool_dtype = self.final_attention_pool.in_proj_weight.dtype

        # Patient-specific query: final EHR CLS after it has attended to both
        # the original EHR tokens and the inserted survey soft tokens.
        query = ehr_hidden[:, :1, :].to(dtype=pool_dtype)

        ehr_pool_mask = ehr_attention_mask.bool().clone()

        ehr_pool_mask[:, 0] = False

        joint_hidden = ehr_hidden.to(dtype=pool_dtype)
        joint_valid_mask = ehr_pool_mask
        if self.use_survey:
            if survey_hidden is None or survey_attention_mask is None:
                raise ValueError("Survey states are required when USE_SURVEY=True.")

            survey_pool_mask = survey_attention_mask.bool().clone()
            survey_pool_mask[:, 0] = False
            joint_hidden = torch.cat(
                [
                    survey_hidden.to(dtype=pool_dtype),
                    joint_hidden,
                ],
                dim=1,
            )
            joint_valid_mask = torch.cat(
                [survey_pool_mask, joint_valid_mask],
                dim=1,
            )

        if not torch.all(joint_valid_mask.any(dim=1)):
            raise RuntimeError(
                "At least one patient has no valid non-CLS token available "
                "for final attention pooling."
            )

        pooled, _ = self.final_attention_pool(
            query=query,
            key=joint_hidden,
            value=joint_hidden,
            key_padding_mask=~joint_valid_mask,
            need_weights=False,
        )

        # Do not residual-add the CLS query: the classifier receives only the
        # attention-pooled value output.
        return self.final_pool_norm(
            self.final_pool_dropout(pooled[:, 0, :].float())
        )

    def forward(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        medrep_positions,
        medrep_vectors,
        survey_input_ids=None,
        survey_attention_mask=None,
        labels=None,
    ):
        survey_hidden = None
        survey_soft_tokens = None
        if self.use_survey:
            if survey_input_ids is None or survey_attention_mask is None:
                raise ValueError("Survey inputs are required when USE_SURVEY=True.")

            survey_hidden = self._forward_survey(
                survey_input_ids=survey_input_ids,
                survey_attention_mask=survey_attention_mask,
            )
            survey_soft_tokens = self._make_survey_soft_tokens(
                survey_hidden=survey_hidden,
                survey_attention_mask=survey_attention_mask,
            )

        ehr_hidden, conditioned_ehr_attention_mask = self._forward_ehr(
            ehr_input_ids=ehr_input_ids,
            ehr_attention_mask=ehr_attention_mask,
            medrep_positions=medrep_positions,
            medrep_vectors=medrep_vectors,
            survey_soft_tokens=survey_soft_tokens,
        )

        classifier_representation = self._joint_attention_pool(
            ehr_hidden=ehr_hidden,
            ehr_attention_mask=conditioned_ehr_attention_mask,
            survey_hidden=survey_hidden,
            survey_attention_mask=survey_attention_mask,
        )

        classifier_input = classifier_representation.to(
            dtype=next(self.classifier.parameters()).dtype
        )

        logits = self.classifier(classifier_input).squeeze(-1)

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


class SoftTokenConditionedSmallBERT(nn.Module):
    """
    CLMBR GPT EHR backbone with optional survey soft-token conditioning.

    The EHR input is tokenized by CLMBRTokenizer from native MEDS Event
    objects. When USE_SURVEY=True, Clinical ModernBERT turns survey text into K
    continuous soft tokens, and those soft-token embeddings are prepended to the
    CLMBR token embedding sequence before the CLMBR GPT forward pass. Because
    the CLMBR GPT backbone is causal, prepending lets all later EHR hidden
    states condition on the survey soft-token context.
    """

    def __init__(
        self,
        ehr_model_name,
        survey_model_name,
        medrep_dim=None,
        use_survey=USE_SURVEY,
        num_soft_tokens=NUM_SURVEY_SOFT_TOKENS,
        max_ehr_tokens=MAX_EHR_TOKENS,
        max_position_embeddings=None,
        final_pool_num_heads=FINAL_POOL_NUM_HEADS,
        attention_pool_dropout=ATTENTION_POOL_DROPOUT,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        pos_weight=POS_WEIGHT,
        dropout=MLP_DROPOUT,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    ):
        super().__init__()

        self.ehr_backbone = AutoModel.from_pretrained(
            ehr_model_name,
            torch_dtype=torch.bfloat16,
        )
        self.use_survey = bool(use_survey)
        self.survey_backbone = None
        if self.use_survey:
            self.survey_backbone = AutoModel.from_pretrained(
                survey_model_name,
                torch_dtype=torch.bfloat16,
            )

        self.num_soft_tokens = (
            int(num_soft_tokens) if self.use_survey else 0
        )
        self.max_ehr_tokens = int(max_ehr_tokens)
        self.fusion_max_position_embeddings = (
            int(max_position_embeddings)
            if max_position_embeddings is not None
            else self.max_ehr_tokens
        )

        if self.use_survey and self.num_soft_tokens <= 0:
            raise ValueError("num_soft_tokens must be > 0.")

        if self.max_ehr_tokens <= 0:
            raise ValueError("max_ehr_tokens must be > 0.")

        config_hidden = (
            getattr(self.ehr_backbone.config, "hidden_size", None)
            or getattr(self.ehr_backbone.config, "n_embd", None)
            or getattr(self.ehr_backbone.config, "d_model", None)
        )
        if config_hidden is None:
            raise ValueError("Could not infer CLMBR hidden size from model config.")
        ehr_hidden = int(config_hidden)
        survey_hidden = (
            int(self.survey_backbone.config.hidden_size)
            if self.use_survey else ehr_hidden
        )
        if self.use_survey and ehr_hidden != survey_hidden:
            raise ValueError(
                f"EHR and survey hidden sizes differ: {ehr_hidden} vs {survey_hidden}."
            )

        self.hidden_size = ehr_hidden

        self.survey_soft_queries = None
        self.soft_token_projection = None
        self.soft_token_norm = None
        if self.use_survey:
            self.survey_soft_queries = nn.Parameter(
                torch.empty(self.num_soft_tokens, self.hidden_size)
            )
            nn.init.normal_(
                self.survey_soft_queries,
                mean=0.0,
                std=0.02,
            )
            self.soft_token_projection = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
            self.soft_token_norm = nn.LayerNorm(self.hidden_size)

        if self.hidden_size % int(final_pool_num_heads) != 0:
            raise ValueError(
                "hidden_size must be divisible by final_pool_num_heads. "
                f"Got {self.hidden_size} and {final_pool_num_heads}."
            )

        pool_dtype = next(self.ehr_backbone.parameters()).dtype
        self.final_attention_pool = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=int(final_pool_num_heads),
            dropout=float(attention_pool_dropout),
            batch_first=True,
            dtype=pool_dtype,
        )
        self.final_pool_dropout = nn.Dropout(float(attention_pool_dropout))
        self.final_pool_norm = nn.LayerNorm(self.hidden_size)
        self.classifier_input_dim = self.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(self.classifier_input_dim, int(mlp_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(mlp_hidden_dim), 1),
        )
        self.register_buffer(
            "pos_weight",
            torch.tensor(float(pos_weight), dtype=torch.float32),
        )

        if use_gradient_checkpointing:
            self.enable_gradient_checkpointing()

    def enable_gradient_checkpointing(self):
        backbones = [self.ehr_backbone]
        if self.survey_backbone is not None:
            backbones.append(self.survey_backbone)

        for backbone in backbones:
            if hasattr(backbone, "gradient_checkpointing_enable"):
                backbone.gradient_checkpointing_enable()
            if hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False

    def resize_token_embeddings(self, ehr_vocab_size=None, survey_vocab_size=None):
        # CLMBR's tokenizer/model vocabulary must stay exactly as pretrained.
        if self.use_survey:
            if survey_vocab_size is None:
                raise ValueError("survey_vocab_size is required when USE_SURVEY=True.")
            self.survey_backbone.resize_token_embeddings(int(survey_vocab_size))
        return None

    def soft_token_parameters(self):
        if not self.use_survey:
            return []
        return [
            self.survey_soft_queries,
            *self.soft_token_projection.parameters(),
            *self.soft_token_norm.parameters(),
        ]

    def pooling_parameters(self):
        return [
            *self.final_attention_pool.parameters(),
            *self.final_pool_norm.parameters(),
        ]

    def _forward_survey(self, survey_input_ids, survey_attention_mask):
        outputs = self.survey_backbone(
            input_ids=survey_input_ids,
            attention_mask=survey_attention_mask,
            return_dict=True,
        )
        return outputs.last_hidden_state

    def _make_survey_soft_tokens(self, survey_hidden, survey_attention_mask):
        queries = self.survey_soft_queries.to(
            dtype=survey_hidden.dtype,
            device=survey_hidden.device,
        )
        attention_scores = torch.einsum(
            "bsh,kh->bks",
            survey_hidden,
            queries,
        ) * (self.hidden_size ** -0.5)
        valid_tokens = survey_attention_mask.bool().unsqueeze(1)
        attention_scores = attention_scores.masked_fill(
            ~valid_tokens,
            torch.finfo(attention_scores.dtype).min,
        )
        attention_weights = torch.softmax(
            attention_scores.float(),
            dim=-1,
        ).to(dtype=survey_hidden.dtype)
        pooled = torch.bmm(attention_weights, survey_hidden)
        pooled_fp32 = pooled.float()
        query_identity = self.survey_soft_queries.unsqueeze(0).expand(
            survey_hidden.shape[0],
            -1,
            -1,
        )
        return self.soft_token_norm(
            pooled_fp32
            + query_identity
            + self.soft_token_projection(pooled_fp32)
        )

    def _forward_ehr(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        survey_soft_tokens=None,
    ):
        inputs_embeds = self.ehr_backbone.get_input_embeddings()(ehr_input_ids)
        conditioned_attention_mask = ehr_attention_mask

        if self.use_survey:
            if survey_soft_tokens is None:
                raise ValueError("survey_soft_tokens are required when USE_SURVEY=True.")
            soft_tokens = survey_soft_tokens.to(
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
            inputs_embeds = torch.cat(
                [soft_tokens, inputs_embeds],
                dim=1,
            )
            soft_attention_mask = torch.ones(
                (
                    ehr_attention_mask.shape[0],
                    self.num_soft_tokens,
                ),
                dtype=ehr_attention_mask.dtype,
                device=ehr_attention_mask.device,
            )
            conditioned_attention_mask = torch.cat(
                [soft_attention_mask, ehr_attention_mask],
                dim=1,
            )

        max_positions = (
            getattr(self.ehr_backbone.config, "max_position_embeddings", None)
            or getattr(self.ehr_backbone.config, "n_positions", None)
            or getattr(self.ehr_backbone.config, "max_seq_len", None)
        )
        if max_positions is not None and inputs_embeds.shape[1] > int(max_positions):
            raise RuntimeError(
                "CLMBR tokens + survey soft tokens exceed the CLMBR GPT context "
                f"length: {inputs_embeds.shape[1]} > {int(max_positions)}. "
                "Reduce MAX_EHR_TOKENS or NUM_SURVEY_SOFT_TOKENS."
            )

        outputs = self.ehr_backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=conditioned_attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state, conditioned_attention_mask

    def _joint_attention_pool(
        self,
        ehr_hidden,
        ehr_attention_mask,
        survey_hidden=None,
        survey_attention_mask=None,
    ):
        pool_dtype = self.final_attention_pool.in_proj_weight.dtype
        valid_ehr_mask = ehr_attention_mask.bool().clone()
        initial_clmbr_token_index = self.num_soft_tokens if self.use_survey else 0
        if initial_clmbr_token_index < valid_ehr_mask.shape[1]:
            valid_ehr_mask[:, initial_clmbr_token_index] = False

        if not torch.all(valid_ehr_mask.any(dim=1)):
            raise RuntimeError(
                "Attention pooling requires at least one valid non-initial CLMBR "
                "token or prepended soft token for every patient."
            )

        last_valid_indices = ehr_attention_mask.long().sum(dim=1) - 1
        batch_indices = torch.arange(
            ehr_hidden.shape[0],
            device=ehr_hidden.device,
        )
        query = ehr_hidden[batch_indices, last_valid_indices].unsqueeze(1).to(
            dtype=pool_dtype
        )

        joint_hidden = ehr_hidden.to(dtype=pool_dtype)
        joint_valid_mask = valid_ehr_mask
        if self.use_survey:
            if survey_hidden is None or survey_attention_mask is None:
                raise ValueError("Survey states are required when USE_SURVEY=True.")
            survey_pool_mask = survey_attention_mask.bool().clone()
            survey_pool_mask[:, 0] = False
            joint_hidden = torch.cat(
                [
                    survey_hidden.to(dtype=pool_dtype),
                    joint_hidden,
                ],
                dim=1,
            )
            joint_valid_mask = torch.cat(
                [survey_pool_mask, joint_valid_mask],
                dim=1,
            )

        pooled, _ = self.final_attention_pool(
            query=query,
            key=joint_hidden,
            value=joint_hidden,
            key_padding_mask=~joint_valid_mask,
            need_weights=False,
        )
        return self.final_pool_norm(
            self.final_pool_dropout(pooled[:, 0, :].float())
        )

    def forward(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        survey_input_ids=None,
        survey_attention_mask=None,
        labels=None,
    ):
        survey_hidden = None
        survey_soft_tokens = None
        if self.use_survey:
            if survey_input_ids is None or survey_attention_mask is None:
                raise ValueError("Survey inputs are required when USE_SURVEY=True.")
            survey_hidden = self._forward_survey(
                survey_input_ids=survey_input_ids,
                survey_attention_mask=survey_attention_mask,
            )
            survey_soft_tokens = self._make_survey_soft_tokens(
                survey_hidden=survey_hidden,
                survey_attention_mask=survey_attention_mask,
            )

        ehr_hidden, conditioned_ehr_attention_mask = self._forward_ehr(
            ehr_input_ids=ehr_input_ids,
            ehr_attention_mask=ehr_attention_mask,
            survey_soft_tokens=survey_soft_tokens,
        )
        classifier_representation = self._joint_attention_pool(
            ehr_hidden=ehr_hidden,
            ehr_attention_mask=conditioned_ehr_attention_mask,
            survey_hidden=survey_hidden,
            survey_attention_mask=survey_attention_mask,
        )
        logits = self.classifier(
            classifier_representation.to(
                dtype=next(self.classifier.parameters()).dtype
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
# METRICS / EVALUATION
# ============================================================

def compute_binary_metrics(labels, logits):
    labels = np.asarray(labels).reshape(-1)
    logits = np.asarray(logits).reshape(-1)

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


def move_batch_to_device(batch, device):
    moved = {
        "ehr_input_ids": batch["ehr_input_ids"].to(
            device,
            non_blocking=True,
        ),
        "ehr_attention_mask": batch["ehr_attention_mask"].to(
            device,
            non_blocking=True,
        ),
        "labels": batch["labels"].to(
            device,
            non_blocking=True,
        ),
        "gene_labels": batch["gene_labels"].to(
            device,
            non_blocking=True,
        ),
    }

    if "survey_input_ids" in batch:
        moved["survey_input_ids"] = batch["survey_input_ids"].to(
            device,
            non_blocking=True,
        )
        moved["survey_attention_mask"] = batch["survey_attention_mask"].to(
            device,
            non_blocking=True,
        )

    return moved


def model_inputs_from_batch(batch):
    """Exclude evaluation-only gene labels from the binary model forward pass."""
    return {
        key: value
        for key, value in batch.items()
        if key != "gene_labels"
    }


def set_backbone_trainability(model, trainable):
    for parameter in model.ehr_backbone.parameters():
        parameter.requires_grad = bool(trainable)

    if model.survey_backbone is not None:
        for parameter in model.survey_backbone.parameters():
            parameter.requires_grad = bool(trainable)


def build_training_optimizer_and_scheduler(
    model,
    train_loader,
    num_epochs,
    include_backbones,
):
    optimizer_groups = []

    if include_backbones:
        optimizer_groups.append(
            ("ehr", {
                "params": model.ehr_backbone.parameters(),
                "lr": EHR_FUSION_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            })
        )
        if USE_SURVEY:
            optimizer_groups.append(
                ("survey", {
                    "params": model.survey_backbone.parameters(),
                    "lr": SURVEY_BACKBONE_LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                })
            )

    if USE_SURVEY:
        optimizer_groups.append(
            ("soft_token", {
                "params": model.soft_token_parameters(),
                "lr": SOFT_TOKEN_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            })
        )

    optimizer_groups.extend([
        ("attention_pool", {
            "params": model.pooling_parameters(),
            "lr": ATTENTION_POOL_LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        }),
        ("classifier", {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        }),
    ])

    optimizer_group_index = {
        name: idx for idx, (name, _) in enumerate(optimizer_groups)
    }
    optimizer = torch.optim.AdamW(
        [group for _, group in optimizer_groups],
        fused=torch.cuda.is_available(),
    )

    total_steps = max(1, len(train_loader) * int(num_epochs))

    def lr_lambda(step):
        if total_steps <= 1:
            return 1.0

        progress = min(
            max(step / total_steps, 0.0),
            1.0,
        )

        return 0.5 * (
            1.0 + np.cos(np.pi * progress)
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda,
    )

    return optimizer, scheduler, optimizer_group_index


def format_gene_metrics(gene_metrics):
    return " | ".join(
        f"{gene_name}: roc_auc={metrics['roc_auc']:.6f}, "
        f"pr_auc={metrics['pr_auc']:.6f}, "
        f"n_pos={metrics['n_positive']}, "
        f"n_controls={metrics['n_overall_negative_controls']}"
        for gene_name, metrics in zip(GENE_NAMES, gene_metrics)
    )


def evaluate_model(model, loader, device):
    model.eval()

    losses = []
    logits_all = []
    labels_all = []
    gene_labels_all = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(
                batch,
                device,
            )

            outputs = model(**model_inputs_from_batch(batch))

            losses.append(
                float(outputs["loss"].item())
            )
            logits_all.append(
                outputs["logits"].float().cpu()
            )
            labels_all.append(
                batch["labels"].float().cpu()
            )
            gene_labels_all.append(
                batch["gene_labels"].float().cpu()
            )

            del outputs
            del batch

    logits_all = torch.cat(
        logits_all,
        dim=0,
    ).numpy()

    labels_all = torch.cat(
        labels_all,
        dim=0,
    ).numpy()
    gene_labels_all = torch.cat(
        gene_labels_all,
        dim=0,
    ).numpy()

    metrics = compute_binary_metrics(
        labels_all,
        logits_all,
    )
    metrics["loss"] = float(
        np.mean(losses)
    )
    overall_negative_mask = np.sum(gene_labels_all, axis=1) == 0
    gene_metrics = []
    for gene_index in range(NUM_GENES):
        gene_positive_mask = gene_labels_all[:, gene_index] == 1
        comparison_mask = gene_positive_mask | overall_negative_mask
        comparison_labels = gene_positive_mask[comparison_mask].astype(
            np.float32
        )
        comparison_logits = logits_all[comparison_mask]

        gene_metric = compute_binary_metrics(
            comparison_labels,
            comparison_logits,
        )
        gene_metric["n_positive"] = int(gene_positive_mask.sum())
        gene_metric["n_overall_negative_controls"] = int(
            overall_negative_mask.sum()
        )
        gene_metrics.append(gene_metric)

    metrics["gene_metrics"] = gene_metrics

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    if world_size != 1:
        raise RuntimeError(
            "This dual-branch classifier script is intentionally single-GPU. "
            "Run it with `python <script_name>.py` or "
            "`torchrun --nproc_per_node=1 <script_name>.py`."
        )

    # --------------------------------------------------------
    # MEDS database
    # --------------------------------------------------------
    if rank == 0:
        print("Opening MEDS database...", flush=True)

    database = meds_reader.SubjectDatabase(
        MEDS_DATABASE_PATH
    )

    if rank == 0:
        print("Opened MEDS database", flush=True)

    meds_subject_set = {
        int(x)
        for x in database
    }

    survey_df = None
    survey_text_by_subject = {}
    survey_subject_set = None
    if USE_SURVEY:
        if rank == 0:
            print("Loading survey data...", flush=True)

        survey_df = pd.read_parquet(
            SURVEY_PATH,
            columns=["person_id", "llm_event_text"],
        )
        survey_df = survey_df.dropna(subset=["person_id"]).copy()
        survey_df["person_id"] = survey_df["person_id"].astype(int)
        survey_df = survey_df.drop_duplicates(
            subset=["person_id"], keep="last"
        )
        survey_df["llm_event_text"] = (
            survey_df["llm_event_text"].fillna("").astype(str)
        )

        # Compute Q1/Q2/Q3 from a reproducible 3,000-patient sample of the
        # eligible EHR+survey cohort, then apply the Q1 minimum to every split.
        survey_df = survey_df[
            survey_df["person_id"].isin(meds_subject_set)
        ].copy()
        survey_df["survey_string_length"] = (
            survey_df["llm_event_text"].str.len()
        )
        if len(survey_df) < SURVEY_LENGTH_SAMPLE_SIZE:
            raise RuntimeError(
                "Not enough EHR+survey patients to sample "
                f"{SURVEY_LENGTH_SAMPLE_SIZE:,} survey strings; found "
                f"{len(survey_df):,}."
            )

        survey_length_sample = survey_df.sample(
            n=SURVEY_LENGTH_SAMPLE_SIZE,
            random_state=SURVEY_LENGTH_SAMPLE_SEED,
        )
        survey_quartiles = survey_length_sample[
            "survey_string_length"
        ].quantile([0.25, 0.50, 0.75])
        survey_length_q1 = float(survey_quartiles.loc[0.25])
        survey_length_q1 = 0

        survey_df = survey_df[
            survey_df["survey_string_length"] >= survey_length_q1
        ].copy()
        survey_subject_set = set(survey_df["person_id"].values)

        if rank == 0:
            print(
                "Survey string-length quartiles from "
                f"{SURVEY_LENGTH_SAMPLE_SIZE:,} sampled EHR+survey patients: "
                f"Q1={survey_quartiles.loc[0.25]:.2f} | "
                f"Q2={survey_quartiles.loc[0.50]:.2f} | "
                f"Q3={survey_quartiles.loc[0.75]:.2f}",
                flush=True,
            )
            print(
                "Eligible patients after removing survey strings below Q1: "
                f"{len(survey_subject_set):,}",
                flush=True,
            )

    # --------------------------------------------------------
    # Cancer cohort
    # --------------------------------------------------------
    cancer_df = pd.read_parquet(
        CANCER_PATIENTS_PATH,
        columns=["person_id", "condition_start_date"],
    )
    cancer_df = cancer_df.dropna(subset=["person_id"]).copy()
    cancer_df["person_id"] = cancer_df["person_id"].astype(int)
    cancer_df["condition_start_date"] = pd.to_datetime(
        cancer_df["condition_start_date"],
        errors="coerce",
    ).dt.date

    cancer_subject_set = {
        int(x) for x in cancer_df["person_id"].values
    }
    cancer_ehr_cutoff_dates = (
        cancer_df.dropna(subset=["condition_start_date"])
        .groupby("person_id")["condition_start_date"]
        .min()
        .to_dict()
    )

    # Start with patients that have the required input modalities.  The entries
    # table below is the authoritative cohort definition: it contains every
    # patient eligible for this experiment, including negatives with empty
    # gene_symbols and all-zero gene labels.
    total_subjects = sorted(meds_subject_set)
    if USE_SURVEY:
        total_subjects = sorted(set(total_subjects) & survey_subject_set)

    if not total_subjects:
        raise RuntimeError(
            "No subjects remain after intersecting MEDS subjects"
            + (" with survey_filt.parquet." if USE_SURVEY else ".")
        )

    if rank == 0:
        print(
            f"Subjects with {'EHR and survey' if USE_SURVEY else 'EHR'} data "
            "before applying the entries-table cohort: "
            f"{len(total_subjects):,}",
            flush=True,
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------
    entries_v9 = pd.read_csv(
        ENTRIES_PATH,
        usecols=["s", "gene_symbols", "label"],
    )
    entries_v9 = entries_v9.dropna(subset=["s"]).copy()
    entries_v9["s"] = entries_v9["s"].astype(int)
    if entries_v9["s"].duplicated().any():
        raise ValueError(
            "ENTRIES_PATH must contain exactly one row per patient; found "
            f"{entries_v9['s'].duplicated().sum():,} duplicate subject IDs."
        )
    empty_gene_symbols_mask = (
        entries_v9["gene_symbols"].fillna("").astype(str).str.strip()
        .isin(["", "[]"])
    )
    # In this entries-table format, an empty gene_symbols field is the source
    # of truth for a negative case, irrespective of CSV serialization of label.
    entries_v9.loc[empty_gene_symbols_mask, "label"] = None

    # Do not create labels for EHR/survey patients absent from ENTRIES_PATH:
    # the entries table already includes every intended negative as an empty
    # gene_symbols row.
    total_subjects = sorted(
        set(total_subjects) & set(entries_v9["s"])
    )
    if not total_subjects:
        raise RuntimeError(
            "No entries-table patients have the required EHR"
            + (" and survey data." if USE_SURVEY else " data.")
        )

    non_cancer_subjects = sorted(
        set(total_subjects) - cancer_subject_set
    )

    labels_df = entries_v9[
        entries_v9["s"].isin(total_subjects)
    ].copy()

    labels_df["label"] = labels_df["label"].apply(
        make_gene_label
    )

    if rank == 0:
        n_negative_rows = int(
            labels_df["gene_symbols"].fillna("").astype(str).str.strip()
            .isin(["", "[]"]).sum()
        )
        print(
            "Entries-table cohort after required-modality filtering: "
            f"{len(total_subjects):,} patients "
            f"({n_negative_rows:,} empty-gene_symbols negative rows).",
            flush=True,
        )

    labels = {
        int(row.s): float(np.sum(row.label) > 0)
        for row in labels_df.itertuples(index=False)
    }
    gene_labels = {
        int(row.s): row.label.astype(np.float32)
        for row in labels_df.itertuples(index=False)
    }

    # Cancer patients use a stratified 70% / 15% / 15% split. Non-cancer
    # patients are evaluation-only and contribute no training gradients.
    cancer_subjects_in_cohort = sorted(
        set(total_subjects) & cancer_subject_set
    )
    if FILTER_CANCER_EHR_BEFORE_FIRST_MALIGNANCY:
        cancer_subjects_missing_cutoff = sorted(
            set(cancer_subjects_in_cohort)
            - set(cancer_ehr_cutoff_dates)
        )
        if cancer_subjects_missing_cutoff:
            raise RuntimeError(
                "Cancer EHR censoring requires condition_start_date, but "
                f"{len(cancer_subjects_missing_cutoff):,} eligible cancer "
                "patients have no valid date in the cancer cohort file. "
                f"Example subject IDs: {cancer_subjects_missing_cutoff[:10]}"
            )
        ehr_cutoff_dates_by_subject = cancer_ehr_cutoff_dates
        if rank == 0:
            print(
                "Cancer EHR cutoff enabled: earliest condition_start_date per "
                "patient; clinical events on/after that date (and undated "
                "clinical events) are excluded.",
                flush=True,
            )
    else:
        ehr_cutoff_dates_by_subject = {}
        if rank == 0:
            print(
                "Cancer EHR cutoff disabled: full cancer EHR histories are used.",
                flush=True,
            )

    (
        cancer_train_ids,
        cancer_val_ids,
        cancer_test_ids,
        cancer_split_gene_counts,
    ) = multilabel_train_val_test_split(
        cancer_subjects_in_cohort,
        gene_labels,
        seed=CANCER_MULTILABEL_SPLIT_SEED,
    )
    (
        non_cancer_val_ids,
        non_cancer_val_gene_counts,
    ) = multilabel_evaluation_holdout(
        non_cancer_subjects,
        gene_labels,
        holdout_size=NON_CANCER_VALIDATION_SIZE,
        seed=NON_CANCER_VALIDATION_SEED,
    )

    non_cancer_train_ids = []
    if TRAIN_WITH_NON_CANCER_PATIENTS:
        non_cancer_train_ids = sorted(
            set(non_cancer_subjects) - set(non_cancer_val_ids)
        )

    train_ids = sorted(cancer_train_ids + non_cancer_train_ids)
    val_ids = sorted(cancer_val_ids + non_cancer_val_ids)
    test_ids = sorted(cancer_test_ids)

    if rank == 0:
        print(
            "Cancer training pool (no undersampling): "
            f"{len(cancer_train_ids):,} patients | prevalence="
            f"{np.mean([labels[x] for x in cancer_train_ids]):.6f}",
            flush=True,
        )
        print(
            "Training cohort mode: "
            + (
                "cancer + non-cancer"
                if TRAIN_WITH_NON_CANCER_PATIENTS
                else "cancer only"
            ),
            flush=True,
        )
        if TRAIN_WITH_NON_CANCER_PATIENTS:
            print(
                "Non-cancer training pool: "
                f"{len(non_cancer_train_ids):,} patients | prevalence="
                f"{np.mean([labels[x] for x in non_cancer_train_ids]):.6f}",
                flush=True,
            )
        print(
            "Non-cancer evaluation-only validation pool: "
            f"{len(non_cancer_val_ids):,} patients | prevalence="
            f"{np.mean([labels[x] for x in non_cancer_val_ids]):.6f}",
            flush=True,
        )
        print(
            "Natural cancer validation prevalence: "
            f"{np.mean([labels[x] for x in cancer_val_ids]):.6f}",
            flush=True,
        )
        print(
            "Natural non-cancer validation prevalence: "
            f"{np.mean([labels[x] for x in non_cancer_val_ids]):.6f}",
            flush=True,
        )
        print(
            "Cancer gene prevalence (full | train | validation | test):",
            flush=True,
        )
        for gene_index, gene_name in enumerate(GENE_NAMES):
            train_count, val_count, test_count = (
                cancer_split_gene_counts[:, gene_index]
            )
            full_count = int(np.sum([
                gene_labels[subject_id][gene_index]
                for subject_id in cancer_subjects_in_cohort
            ]))
            print(
                f"  {gene_name}: "
                f"{full_count / len(cancer_subjects_in_cohort):.6f} | "
                f"{train_count / len(cancer_train_ids):.6f} | "
                f"{val_count / len(cancer_val_ids):.6f} | "
                f"{test_count / len(cancer_test_ids):.6f}",
                flush=True,
            )
        print(
            "Non-cancer gene prevalence (full | 5,000-patient validation):",
            flush=True,
        )
        for gene_index, gene_name in enumerate(GENE_NAMES):
            full_count = int(np.sum([
                gene_labels[subject_id][gene_index]
                for subject_id in non_cancer_subjects
            ]))
            print(
                f"  {gene_name}: "
                f"{full_count / len(non_cancer_subjects):.6f} | "
                f"{non_cancer_val_gene_counts[gene_index] / len(non_cancer_val_ids):.6f}",
                flush=True,
            )

    if USE_SURVEY:
        survey_evaluation_subjects = (
            set(train_ids) | set(val_ids) | set(test_ids)
        )
        survey_text_by_subject = (
            survey_df[
                survey_df["person_id"].isin(
                    survey_evaluation_subjects
                )
            ]
            .set_index("person_id")["llm_event_text"]
            .to_dict()
        )
        missing_survey_text = (
            survey_evaluation_subjects - set(survey_text_by_subject)
        )
        if missing_survey_text:
            raise RuntimeError(
                "Survey text is missing for "
                f"{len(missing_survey_text):,} selected subjects."
            )

    del entries_v9
    del labels_df
    del cancer_df
    del survey_df
    gc.collect()

    # --------------------------------------------------------
    if rank == 0:
        print(
            f"Train: {len(train_ids):,} | "
            f"Validation: {len(val_ids):,} "
            f"({len(cancer_val_ids):,} cancer + "
            f"{len(non_cancer_val_ids):,} non-cancer) | "
            f"Cancer test: {len(test_ids):,}",
            flush=True,
        )
        print(
            "Cancer validation: "
            f"{len(cancer_val_ids):,} patients | prevalence="
            f"{np.mean([labels[x] for x in cancer_val_ids]):.6f}",
            flush=True,
        )
        print(
            "Non-cancer validation: "
            f"{len(non_cancer_val_ids):,} patients | prevalence="
            f"{np.mean([labels[x] for x in non_cancer_val_ids]):.6f}",
            flush=True,
        )

    # --------------------------------------------------------
    # Native CLMBR + modality-specific tokenizers
    # --------------------------------------------------------
    ehr_tokenizer = CLMBRTokenizer.from_pretrained(EHR_MODEL_NAME)
    max_clmbr_tokens = (
        MAX_EHR_TOKENS - (NUM_SURVEY_SOFT_TOKENS if USE_SURVEY else 0)
    )
    if max_clmbr_tokens <= 0:
        raise ValueError(
            "MAX_EHR_TOKENS must be larger than NUM_SURVEY_SOFT_TOKENS "
            "when USE_SURVEY=True."
        )

    survey_tokenizer = None
    if USE_SURVEY:
        survey_tokenizer = AutoTokenizer.from_pretrained(
            SURVEY_MODEL_NAME
        )

        if survey_tokenizer.pad_token_id is None:
            if survey_tokenizer.eos_token_id is not None:
                survey_tokenizer.pad_token = survey_tokenizer.eos_token
            else:
                survey_tokenizer.add_special_tokens(
                    {"pad_token": "[PAD]"}
                )

    # --------------------------------------------------------
    # Device / model
    # --------------------------------------------------------
    if torch.cuda.is_available():
        local_rank = int(
            os.environ.get("LOCAL_RANK", "0")
        )
        torch.cuda.set_device(local_rank)
        device = torch.device(
            f"cuda:{local_rank}"
        )
    else:
        device = torch.device("cpu")

    model = SoftTokenConditionedSmallBERT(
        ehr_model_name=EHR_MODEL_NAME,
        survey_model_name=SURVEY_MODEL_NAME,
        use_survey=USE_SURVEY,
        num_soft_tokens=NUM_SURVEY_SOFT_TOKENS,
        max_ehr_tokens=MAX_EHR_TOKENS,
        max_position_embeddings=CLMBR_TOTAL_MAX_TOKENS,
        final_pool_num_heads=FINAL_POOL_NUM_HEADS,
        attention_pool_dropout=ATTENTION_POOL_DROPOUT,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        pos_weight=POS_WEIGHT,
        dropout=MLP_DROPOUT,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    )

    model.resize_token_embeddings(
        survey_vocab_size=(
            len(survey_tokenizer) if USE_SURVEY else None
        ),
    )

    model.to(device)

    if rank == 0:
        ehr_trainable = sum(
            p.numel()
            for p in model.ehr_backbone.parameters()
            if p.requires_grad
        )
        survey_trainable = 0
        if USE_SURVEY:
            survey_trainable = sum(
                p.numel()
                for p in model.survey_backbone.parameters()
                if p.requires_grad
            )
        soft_token_trainable = sum(
            p.numel()
            for p in model.soft_token_parameters()
            if p.requires_grad
        )
        pooling_trainable = sum(
            p.numel()
            for p in model.pooling_parameters()
            if p.requires_grad
        )
        classifier_trainable = sum(
            p.numel()
            for p in model.classifier.parameters()
            if p.requires_grad
        )

        print(
            f"Shared hidden size: {model.hidden_size}",
            flush=True,
        )
        print(
            "Native CLMBR GPT EHR backbone: "
            f"{EHR_MODEL_NAME}",
            flush=True,
        )
        print(
            "CLMBR GPT layers: "
            f"{getattr(model.ehr_backbone.config, 'num_hidden_layers', 'unknown')}",
            flush=True,
        )
        print(f"Use survey: {USE_SURVEY}", flush=True)
        print(
            f"Total CLMBR context budget: {model.fusion_max_position_embeddings}",
            flush=True,
        )
        if USE_SURVEY:
            print(
                f"Survey soft tokens: {model.num_soft_tokens} (prepended before CLMBR EHR tokens)",
                flush=True,
            )
            print(
                "Final attention keys/values: survey + survey-conditioned CLMBR "
                "EHR hidden states (survey CLS and initial CLMBR special token excluded)",
                flush=True,
            )
        else:
            print(
                "Final attention keys/values: CLMBR EHR hidden states only "
                "(initial CLMBR special token excluded)",
                flush=True,
            )
        print(
            "Classifier representation: attention-pooled value output only",
            flush=True,
        )
        print(
            "Classifier architecture: "
            f"{model.classifier_input_dim} -> {MLP_HIDDEN_DIM} -> 1",
            flush=True,
        )
        print(f"Max total CLMBR positions: {MAX_EHR_TOKENS}", flush=True)
        print(f"Max native CLMBR EHR tokens: {max_clmbr_tokens}", flush=True)
        if USE_SURVEY:
            print(f"Max survey tokens: {MAX_SURVEY_TOKENS}", flush=True)
        print(
            f"Gradient checkpointing: {USE_GRADIENT_CHECKPOINTING}",
            flush=True,
        )
        print(f"Training device: {device}", flush=True)
        print(
            f"EHR backbone trainable parameters: {ehr_trainable:,}",
            flush=True,
        )
        if USE_SURVEY:
            print(
                f"Survey backbone trainable parameters: {survey_trainable:,}",
                flush=True,
            )
            print(
                f"Soft-token adapter trainable parameters: {soft_token_trainable:,}",
                flush=True,
            )
        print(
            f"Final attention pooler trainable parameters: {pooling_trainable:,}",
            flush=True,
        )
        print(
            f"Classifier trainable parameters: {classifier_trainable:,}",
            flush=True,
        )
        print(
            f"CLMBR GPT LR: {EHR_FUSION_LEARNING_RATE}",
            flush=True,
        )
        if USE_SURVEY:
            print(
                "Survey backbone LR: "
                f"{SURVEY_BACKBONE_LEARNING_RATE}",
                flush=True,
            )
            print(
                f"Soft-token LR: {SOFT_TOKEN_LEARNING_RATE}",
                flush=True,
            )
        print(
            f"Final attention-pool LR: {ATTENTION_POOL_LEARNING_RATE}",
            flush=True,
        )
        print(
            f"Final attention-pool output dropout: {ATTENTION_POOL_DROPOUT}",
            flush=True,
        )
        print(
            f"Classifier LR: {CLASSIFIER_LEARNING_RATE}",
            flush=True,
        )

    # --------------------------------------------------------
    # Datasets / loaders
    # --------------------------------------------------------
    train_dataset = EHRSurveyDataset(
        database,
        train_ids,
        survey_text_by_subject,
        labels,
        gene_labels,
        use_survey=USE_SURVEY,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
    )

    cancer_val_dataset = EHRSurveyDataset(
        database,
        cancer_val_ids,
        survey_text_by_subject,
        labels,
        gene_labels,
        use_survey=USE_SURVEY,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
    )

    test_dataset = EHRSurveyDataset(
        database,
        test_ids,
        survey_text_by_subject,
        labels,
        gene_labels,
        use_survey=USE_SURVEY,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
    )

    non_cancer_val_dataset = EHRSurveyDataset(
        database,
        non_cancer_val_ids,
        survey_text_by_subject,
        labels,
        gene_labels,
        use_survey=USE_SURVEY,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
    )

    train_collator_clean = EHRSurveyCollator(
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        use_survey=USE_SURVEY,
        max_ehr_length=max_clmbr_tokens,
        keep_first_ehr_tokens=KEEP_FIRST_EHR_TOKENS,
        max_survey_length=MAX_SURVEY_TOKENS,
        enable_ehr_augmentation=False,
    )

    train_collator_augmented = EHRSurveyCollator(
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        use_survey=USE_SURVEY,
        max_ehr_length=max_clmbr_tokens,
        keep_first_ehr_tokens=KEEP_FIRST_EHR_TOKENS,
        max_survey_length=MAX_SURVEY_TOKENS,
        enable_ehr_augmentation=False,
        augmentation_seed=EHR_AUGMENTATION_SEED,
    )

    eval_collator = EHRSurveyCollator(
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        use_survey=USE_SURVEY,
        max_ehr_length=max_clmbr_tokens,
        keep_first_ehr_tokens=KEEP_FIRST_EHR_TOKENS,
        max_survey_length=MAX_SURVEY_TOKENS,
        enable_ehr_augmentation=False,
    )

    def make_train_loader(collator):
        return DataLoader(
            train_dataset,
            batch_size=TRAIN_BATCH_SIZE,
            shuffle=True,
            num_workers=DATALOADER_NUM_WORKERS,
            prefetch_factor=DATALOADER_PREFETCH_FACTOR,
            persistent_workers=True,
            collate_fn=collator,
            pin_memory=torch.cuda.is_available(),
        )

    train_loader_clean = make_train_loader(train_collator_clean)
    train_loader_augmented = None

    cancer_val_loader = DataLoader(
        cancer_val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=eval_collator,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=eval_collator,
        pin_memory=torch.cuda.is_available(),
    )

    non_cancer_val_loader = DataLoader(
        non_cancer_val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=DATALOADER_NUM_WORKERS,
        prefetch_factor=DATALOADER_PREFETCH_FACTOR,
        persistent_workers=True,
        collate_fn=eval_collator,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # TWO-STAGE DOWNSTREAM TRAINING
    # --------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    best_model_path = os.path.join(
        OUTPUT_DIR,
        "best_ehr_survey_soft_tokens_attention_pool_bce.pt",
    )

    best_pr_auc = -np.inf
    global_step = 0

    print(
        "\n========================================",
        flush=True,
    )
    print(
        "SURVEY SOFT-TOKEN CONDITIONING + CLMBR GPT"
        if USE_SURVEY else "EHR-ONLY CLMBR GPT + ATTENTION POOL",
        flush=True,
    )
    print(
        "SURVEY -> PREPENDED SOFT TOKENS -> CLMBR GPT -> JOINT ATTENTION POOL -> CLASSIFIER"
        if USE_SURVEY else "EHR -> CLMBR GPT -> ATTENTION POOL -> CLASSIFIER",
        flush=True,
    )
    print(
        "STANDARD WEIGHTED BINARY CROSS-ENTROPY OBJECTIVE",
        flush=True,
    )
    print(
        "Training schedule: "
        + (
            "two-stage frozen-backbone warmup + full fine-tuning"
            if USE_TWO_STAGE_TRAINING
            else "single-stage full fine-tuning"
        ),
        flush=True,
    )
    print(
        "Stage-2 EHR augmentation: disabled for native CLMBR tokenization",
        flush=True,
    )
    print(
        "========================================",
        flush=True,
    )

    training_stages = []
    if USE_TWO_STAGE_TRAINING and FROZEN_BACKBONE_EPOCHS > 0:
        frozen_epochs = min(int(FROZEN_BACKBONE_EPOCHS), int(NUM_EPOCHS))
        training_stages.append({
            "name": "stage1_frozen_backbones",
            "description": "frozen EHR/survey backbones; train classifier/fusion only",
            "epochs": frozen_epochs,
            "include_backbones": False,
            "train_loader_kind": "clean",
            "uses_ehr_augmentation": False,
        })

    full_finetune_epochs = int(NUM_EPOCHS) - sum(
        stage["epochs"] for stage in training_stages
    )
    if full_finetune_epochs > 0:
        training_stages.append({
            "name": "stage2_full_finetune",
            "description": "full model fine-tuning with EHR augmentation",
            "epochs": full_finetune_epochs,
            "include_backbones": True,
            "train_loader_kind": "clean",
            "uses_ehr_augmentation": False,
        })

    if not training_stages:
        raise RuntimeError("No training epochs were requested.")

    overall_epoch = 0
    for stage in training_stages:
        stage_name = stage["name"]
        stage_epochs = int(stage["epochs"])
        if stage["train_loader_kind"] == "augmented":
            if train_loader_augmented is None:
                train_loader_augmented = make_train_loader(
                    train_collator_augmented
                )
            train_loader_for_stage = train_loader_augmented
        else:
            train_loader_for_stage = train_loader_clean
        include_backbones = bool(stage["include_backbones"])

        set_backbone_trainability(
            model,
            trainable=include_backbones,
        )
        optimizer, scheduler, optimizer_group_index = (
            build_training_optimizer_and_scheduler(
                model=model,
                train_loader=train_loader_for_stage,
                num_epochs=stage_epochs,
                include_backbones=include_backbones,
            )
        )

        print(
            f"Starting {stage_name}: {stage['description']} | "
            f"epochs={stage_epochs} | "
            f"EHR augmentation={stage['uses_ehr_augmentation']}",
            flush=True,
        )
        log_every_n_steps = (
            FULL_FINETUNE_LOG_EVERY_N_STEPS
            if include_backbones
            else FROZEN_BACKBONE_LOG_EVERY_N_STEPS
        )

        for stage_epoch in range(1, stage_epochs + 1):
            overall_epoch += 1
            model.train()

            epoch_loss = 0.0
            n_batches = 0

            for batch_index, batch in enumerate(
                train_loader_for_stage,
                start=1,
            ):
                optimizer.zero_grad(set_to_none=True)

                batch = move_batch_to_device(
                    batch,
                    device,
                )

                outputs = model(**model_inputs_from_batch(batch))
                loss = outputs["loss"]

                loss.backward()

                optimizer.step()
                scheduler.step()

                epoch_loss += float(loss.detach().item())
                n_batches += 1
                global_step += 1

                if (
                    global_step == 1
                    or batch_index == 1
                    or batch_index % log_every_n_steps == 0
                ):
                    lr_report = {
                            "stage": stage_name,
                            "loss": round(
                                float(loss.detach().item()),
                                6,
                            ),
                            "epoch": round(
                                overall_epoch - 1 + (
                                    batch_index / len(train_loader_for_stage)
                                ),
                                4,
                            ),
                            "stage_epoch": round(
                                stage_epoch - 1 + (
                                    batch_index / len(train_loader_for_stage)
                                ),
                                4,
                            ),
                            "step": global_step,
                    }
                    lr_report.update({
                        f"{name}_lr": optimizer.param_groups[idx]["lr"]
                        for name, idx in optimizer_group_index.items()
                    })
                    print(lr_report, flush=True)

                del outputs
                del loss
                del batch

            train_loss = epoch_loss / max(n_batches, 1)

            cancer_val_metrics = evaluate_model(
                model=model,
                loader=cancer_val_loader,
                device=device,
            )
            non_cancer_val_metrics = evaluate_model(
                model=model,
                loader=non_cancer_val_loader,
                device=device,
            )

            print(
                f"Epoch {overall_epoch}/{NUM_EPOCHS} "
                f"({stage_name} {stage_epoch}/{stage_epochs}) | "
                f"train_loss={train_loss:.6f} | "
                f"cancer_val_loss={cancer_val_metrics['loss']:.6f} | "
                f"cancer_val_roc_auc={cancer_val_metrics['roc_auc']:.6f} | "
                f"cancer_val_pr_auc={cancer_val_metrics['pr_auc']:.6f} | "
                f"non_cancer_val_loss={non_cancer_val_metrics['loss']:.6f} | "
                f"non_cancer_val_roc_auc={non_cancer_val_metrics['roc_auc']:.6f} | "
                f"non_cancer_val_pr_auc={non_cancer_val_metrics['pr_auc']:.6f}",
                flush=True,
            )
            print(
                "Cancer validation per-gene metrics | "
                + format_gene_metrics(cancer_val_metrics["gene_metrics"]),
                flush=True,
            )
            print(
                "Non-cancer validation per-gene metrics | "
                + format_gene_metrics(non_cancer_val_metrics["gene_metrics"]),
                flush=True,
            )

            if cancer_val_metrics["pr_auc"] > best_pr_auc:
                best_pr_auc = cancer_val_metrics["pr_auc"]

                torch.save(
                    model.state_dict(),
                    best_model_path,
                )

                print(
                    f"Saved best model: {best_model_path}",
                    flush=True,
                )

    # --------------------------------------------------------
    # TEST BEST FULL MODEL
    # --------------------------------------------------------
    model.load_state_dict(
        torch.load(
            best_model_path,
            map_location=device,
            weights_only=True,
        )
    )

    test_metrics = evaluate_model(
        model=model,
        loader=test_loader,
        device=device,
    )

    print(
        "\nFINAL CANCER TEST METRICS",
        flush=True,
    )
    print(
        test_metrics,
        flush=True,
    )
    print(
        f"Best cancer-validation PR-AUC: {best_pr_auc:.6f}",
        flush=True,
    )

    ehr_tokenizer.save_pretrained(
        os.path.join(OUTPUT_DIR, "ehr_tokenizer")
    )
    if USE_SURVEY:
        survey_tokenizer.save_pretrained(
            os.path.join(OUTPUT_DIR, "survey_tokenizer")
        )

    # Save the best modality-specific fine-tuned encoders separately so they can
    # be reloaded with AutoModel.from_pretrained().
    model.ehr_backbone.save_pretrained(
        os.path.join(OUTPUT_DIR, "ehr_backbone"),
        safe_serialization=True,
    )
    if USE_SURVEY:
        model.survey_backbone.save_pretrained(
            os.path.join(OUTPUT_DIR, "survey_backbone"),
            safe_serialization=True,
        )

    artifact = {
            "classifier_state_dict": model.classifier.state_dict(),
            "final_attention_pool_state_dict": model.final_attention_pool.state_dict(),
            "final_pool_norm_state_dict": model.final_pool_norm.state_dict(),
            "representation": (
                "joint_attention_pool_over_survey_and_survey_conditioned_clmbr_ehr_sequences"
                if USE_SURVEY else "attention_pool_over_ehr_sequence"
            ),
            "final_pool_query_source": "last_valid_survey_conditioned_clmbr_ehr_state",
            "hidden_size_per_branch": model.hidden_size,
            "num_survey_soft_tokens": model.num_soft_tokens,
            "survey_soft_token_placement": "prepended_before_clmbr_ehr_tokens",
            "final_pool_num_heads": FINAL_POOL_NUM_HEADS,
            "attention_pool_dropout": ATTENTION_POOL_DROPOUT,
            "exclude_initial_clmbr_special_token_from_final_pool": True,
            "classifier_input_dim": model.classifier_input_dim,
            "mlp_hidden_dim": MLP_HIDDEN_DIM,
            "ehr_model_name": EHR_MODEL_NAME,
            "use_survey": USE_SURVEY,
            "survey_model_name": SURVEY_MODEL_NAME if USE_SURVEY else None,
            "max_ehr_tokens": MAX_EHR_TOKENS,
            "max_native_clmbr_ehr_tokens": max_clmbr_tokens,
            "clmbr_total_max_positions": model.fusion_max_position_embeddings,
            "max_survey_tokens": MAX_SURVEY_TOKENS if USE_SURVEY else None,
            "two_separate_backbones": USE_SURVEY,
            "ehr_learning_rate": EHR_FUSION_LEARNING_RATE,
            "survey_backbone_learning_rate": SURVEY_BACKBONE_LEARNING_RATE if USE_SURVEY else None,
            "soft_token_learning_rate": SOFT_TOKEN_LEARNING_RATE if USE_SURVEY else None,
            "attention_pool_learning_rate": ATTENTION_POOL_LEARNING_RATE,
            "classifier_learning_rate": CLASSIFIER_LEARNING_RATE,
            "training_objective": "weighted_binary_cross_entropy_with_logits",
            "pos_weight": POS_WEIGHT,
            "gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
            "best_cancer_val_pr_auc": float(best_pr_auc),
    }
    if USE_SURVEY:
        artifact.update({
            "soft_token_projection_state_dict": model.soft_token_projection.state_dict(),
            "soft_token_norm_state_dict": model.soft_token_norm.state_dict(),
            "survey_soft_queries": model.survey_soft_queries.detach().cpu(),
        })

    torch.save(
        artifact,
        os.path.join(
            OUTPUT_DIR,
            "ehr_survey_soft_tokens_attention_pool_bce_artifact.pt",
        ),
    )

    print(
        "Saved the CLMBR GPT EHR backbone, final attention pooler, and classifier "
        + ("with survey encoder/tokenizer and soft-token adapter " if USE_SURVEY else "")
        + "to "
        f"{OUTPUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
