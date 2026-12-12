#!/usr/bin/env python3
"""
Attention-pool interpretability runner for the germline susceptibility model.

This script imports the training script, reconstructs the same validation splits,
loads the latest saved full-model state_dict, and runs four interpretability analyses
for overall, cancer-only, and non-cancer-only validation patients:

1) mean attention by final-pool key/value position, normalized by each
   patient's uniform-attention baseline;
2) mean per-token attention for survey soft tokens vs EHR tokens, normalized
   by each patient's uniform-attention baseline;
3) MedRep-token attention over every distinct retained MedRep token in a
   reproducible sample of validation patients, normalized by each patient's
   uniform-attention baseline.
4) MedRep-token leave-one-out perturbation effects, where all occurrences of
   one MedRep token row are removed from a patient to estimate whether that
   token pushes the output logit toward a positive or negative prediction.

The final attention pool excludes the EHR CLS query position. Therefore, when
USE_SURVEY=True, pooled position 0..127 are survey soft-token outputs and pooled
position 128 onward are non-CLS EHR/fusion outputs.

By default the same analyses, including leave-one-out test 4, are also repeated
for each selected training gene inside each validation group, using only
patients positive for that gene.
"""

import argparse
import gc
import importlib.machinery
import importlib.util
import os
import re
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRAINING_SCRIPT_CANDIDATES = [
    os.environ.get("TRAINING_SCRIPT_PATH"),
    "/home/jupyter/repos/germline-predisposition-modeling/train_all_mached_non-cancer.py",
    "/home/jupyter/repos/germline-predisposition-modeling/train_two_stage.py",
    SCRIPT_DIR / "upload" / "Pasted text(20260930-201920).txt",
]


def first_existing_path(candidates):
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate).expanduser()
        if path.exists():
            return path
    return None


def parse_args():
    default_training_script = first_existing_path(
        DEFAULT_TRAINING_SCRIPT_CANDIDATES
    )
    parser = argparse.ArgumentParser(
        description="Run attention-pooling interpretability analyses."
    )
    parser.add_argument(
        "--training-script",
        default=str(default_training_script) if default_training_script else None,
        help=(
            "Path to the training script to import. Defaults to "
            "TRAINING_SCRIPT_PATH, then common repo names, then the attached "
            "pasted script."
        ),
    )
    parser.add_argument(
        "--training-output-dir",
        default=os.environ.get("OUTPUT_DIR"),
        help=(
            "Training OUTPUT_DIR. Passed into the imported training script via "
            "the OUTPUT_DIR environment variable when provided."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help=(
            "Full-model state_dict checkpoint. Defaults to "
            "<training OUTPUT_DIR>/last_ehr_survey_soft_tokens_attention_pool_bce.pt."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for plots/tables. Defaults to "
            "<training OUTPUT_DIR>/attention_pool_interpretability."
        ),
    )
    parser.add_argument(
        "--train-gene-set",
        default=os.environ.get("TRAIN_GENE_SET"),
        choices=["all", "high", "low_moderate"],
        help=(
            "Must match the checkpoint run. If omitted, uses TRAIN_GENE_SET "
            "from the environment or the training script default."
        ),
    )
    parser.add_argument(
        "--validation-split",
        default=None,
        choices=["combined", "overall", "cancer", "non_cancer"],
        help=(
            "Backward-compatible single-split option. If omitted, the script "
            "runs overall, cancer, and non_cancer validation analyses."
        ),
    )
    parser.add_argument(
        "--validation-splits",
        nargs="+",
        default=None,
        choices=["all", "combined", "overall", "cancer", "non_cancer"],
        help=(
            "Validation groups to analyze. Default: overall cancer non_cancer. "
            "Use 'all' for the same default. 'combined' is accepted as an alias "
            "for overall."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Evaluation batch size. Defaults to the training script EVAL_BATCH_SIZE.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help=(
            "Number of validation patients sampled for the MedRep-token test. "
            "Use 0 or a negative value to use every patient in each analyzed "
            "validation subset."
        ),
    )
    parser.add_argument(
        "--gene-specific-sample-size",
        type=int,
        default=None,
        help=(
            "Number of gene-positive validation patients sampled for each "
            "per-gene MedRep-token test. Defaults to --sample-size."
        ),
    )
    parser.add_argument(
        "--min-gene-positive-patients",
        type=int,
        default=1,
        help=(
            "Minimum number of gene-positive validation patients required to "
            "run the per-gene attention analyses."
        ),
    )
    parser.add_argument(
        "--skip-gene-specific",
        action="store_true",
        help="Skip per-gene carrier-subset interpretability analyses.",
    )
    parser.add_argument(
        "--top-k-medrep",
        type=int,
        default=500,
        help=(
            "For test 3, count retained MedRep rows in the sampled patients "
            "and score only the top K rows that appear in the most patients. "
            "Use 0 or a negative value to score every distinct retained "
            "MedRep row in the sample."
        ),
    )
    parser.add_argument(
        "--skip-test4",
        action="store_true",
        help="Skip leave-one-out MedRep-token perturbation test 4.",
    )
    parser.add_argument(
        "--test4-gene-specific",
        action="store_true",
        help=(
            "Run test 4 for per-gene carrier subsets. This is now enabled by "
            "default; this flag is kept for backward-compatible command lines."
        ),
    )
    parser.add_argument(
        "--skip-test4-gene-specific",
        action="store_true",
        help=(
            "Skip test 4 for per-gene carrier subsets while still running "
            "tests 1-3 for the per-gene analyses."
        ),
    )
    parser.add_argument(
        "--test4-sample-size",
        type=int,
        default=100,
        help=(
            "Number of patients sampled for test 4. Use 0 or a negative value "
            "to use every patient in each analyzed validation subset."
        ),
    )
    parser.add_argument(
        "--test4-top-k-medrep",
        type=int,
        default=500,
        help=(
            "Before running test 4, count retained MedRep rows in the test 4 "
            "sample and only ablate the top K rows that appear in the most "
            "patients. Use 0 or a negative value to ablate all distinct rows "
            "found in the test 4 sample."
        ),
    )
    parser.add_argument(
        "--test4-max-unique-tokens-per-patient",
        "--test4-max-token-occurrences-per-patient",
        dest="test4_max_token_occurrences_per_patient",
        type=int,
        default=64,
        help=(
            "Maximum unique retained MedRep token rows ablated per patient in "
            "test 4. Each ablation removes all occurrences of that row in the "
            "patient. Use 0 or a negative value for no per-patient cap. "
            "--test4-max-token-occurrences-per-patient is kept as a backward-"
            "compatible alias."
        ),
    )
    parser.add_argument(
        "--test4-max-ablations",
        type=int,
        default=2000,
        help=(
            "Maximum total patient-token leave-one-out model evaluations per "
            "analysis group in test 4. Each evaluation removes all occurrences "
            "of one MedRep row from one patient. Use 0 or a negative value for "
            "no cap."
        ),
    )
    parser.add_argument(
        "--plot-label-max-chars",
        type=int,
        default=90,
        help=(
            "Maximum characters shown for each concept name in the top-token "
            "plot. The CSV still keeps the full concept_name."
        ),
    )
    parser.add_argument(
        "--plot-label-wrap-width",
        type=int,
        default=34,
        help="Line-wrap width for concept names in the top-token plot.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=20261001,
        help="Random seed for the 1000-patient MedRep-token sample.",
    )
    parser.add_argument(
        "--cache-patient-records",
        action="store_true",
        help=(
            "Cache patient text records in memory. Off by default to avoid "
            "large CPU memory use during interpretability runs."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override, e.g. cuda:0 or cpu. Defaults to cuda:0 if available.",
    )
    parser.set_defaults(test4_gene_specific=True)
    return parser.parse_args()


def import_training_module(path):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Training script not found: {path}")

    loader = importlib.machinery.SourceFileLoader(
        "germline_training_module",
        str(path),
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def load_entries_and_splits(train_mod, database):
    meds_subject_set = {int(x) for x in database}

    survey_df = None
    survey_subject_set = None
    if train_mod.USE_SURVEY:
        print("Loading survey data...", flush=True)
        survey_df = pd.read_parquet(
            train_mod.SURVEY_PATH,
            columns=["person_id", "llm_event_text"],
        )
        survey_df = survey_df.dropna(subset=["person_id"]).copy()
        survey_df["person_id"] = survey_df["person_id"].astype(int)
        survey_df = survey_df.drop_duplicates(
            subset=["person_id"],
            keep="last",
        )
        survey_df["llm_event_text"] = (
            survey_df["llm_event_text"].fillna("").astype(str)
        )
        survey_df = survey_df[survey_df["person_id"].isin(meds_subject_set)].copy()
        survey_df["survey_string_length"] = survey_df["llm_event_text"].str.len()

        if len(survey_df) < train_mod.SURVEY_LENGTH_SAMPLE_SIZE:
            raise RuntimeError(
                "Not enough EHR+survey patients to sample "
                f"{train_mod.SURVEY_LENGTH_SAMPLE_SIZE:,} survey strings; "
                f"found {len(survey_df):,}."
            )

        survey_length_sample = survey_df.sample(
            n=train_mod.SURVEY_LENGTH_SAMPLE_SIZE,
            random_state=train_mod.SURVEY_LENGTH_SAMPLE_SEED,
        )
        survey_quartiles = survey_length_sample[
            "survey_string_length"
        ].quantile([0.25, 0.50, 0.75])
        survey_length_q1 = float(survey_quartiles.loc[0.25])

        # Keep the training script's current behavior exactly.
        survey_length_q1 = 0
        survey_df = survey_df[
            survey_df["survey_string_length"] >= survey_length_q1
        ].copy()
        survey_subject_set = set(survey_df["person_id"].values)

    cancer_df = pd.read_parquet(
        train_mod.CANCER_PATIENTS_PATH,
        columns=["person_id", "condition_start_date"],
    )
    cancer_df = cancer_df.dropna(subset=["person_id"]).copy()
    cancer_df["person_id"] = cancer_df["person_id"].astype(int)
    cancer_df["condition_start_date"] = pd.to_datetime(
        cancer_df["condition_start_date"],
        errors="coerce",
    ).dt.date

    cancer_subject_set = {int(x) for x in cancer_df["person_id"].values}
    cancer_ehr_cutoff_dates = (
        cancer_df.dropna(subset=["condition_start_date"])
        .groupby("person_id")["condition_start_date"]
        .min()
        .to_dict()
    )

    total_subjects = sorted(meds_subject_set)
    if train_mod.USE_SURVEY:
        total_subjects = sorted(set(total_subjects) & survey_subject_set)

    entries_v9 = pd.read_csv(
        train_mod.ENTRIES_PATH,
        usecols=["s", "gene_symbols", "label"],
    )
    entries_v9 = entries_v9.dropna(subset=["s"]).copy()
    entries_v9["s"] = entries_v9["s"].astype(int)
    if entries_v9["s"].duplicated().any():
        raise ValueError("ENTRIES_PATH must contain one row per patient.")

    empty_gene_symbols_mask = (
        entries_v9["gene_symbols"].fillna("").astype(str).str.strip()
        .isin(["", "[]"])
    )
    entries_v9.loc[empty_gene_symbols_mask, "label"] = None

    total_subjects = sorted(set(total_subjects) & set(entries_v9["s"]))
    labels_df = entries_v9[entries_v9["s"].isin(total_subjects)].copy()
    labels_df["label"] = labels_df["label"].apply(train_mod.make_gene_label)
    label_matrix = np.stack(labels_df["label"].to_numpy()).astype(np.float32)
    selected_positive_mask = (
        label_matrix[:, train_mod.TRAIN_GENE_INDICES].sum(axis=1) > 0
    )
    labels_df["binary_label"] = selected_positive_mask.astype(np.float32)

    labels = {
        int(row.s): float(row.binary_label)
        for row in labels_df.itertuples(index=False)
    }
    gene_labels = {
        int(row.s): row.label.astype(np.float32)
        for row in labels_df.itertuples(index=False)
    }

    non_cancer_subjects = sorted(set(total_subjects) - cancer_subject_set)
    cancer_subjects_in_cohort = sorted(set(total_subjects) & cancer_subject_set)

    if train_mod.FILTER_CANCER_EHR_BEFORE_FIRST_MALIGNANCY:
        missing_cutoff = sorted(
            set(cancer_subjects_in_cohort) - set(cancer_ehr_cutoff_dates)
        )
        if missing_cutoff:
            raise RuntimeError(
                "Cancer EHR censoring requires condition_start_date, but "
                f"{len(missing_cutoff):,} cancer patients have no valid date. "
                f"Examples: {missing_cutoff[:10]}"
            )
        ehr_cutoff_dates_by_subject = cancer_ehr_cutoff_dates
    else:
        ehr_cutoff_dates_by_subject = {}

    (
        cancer_train_ids,
        cancer_val_ids,
        cancer_test_ids,
        _,
    ) = train_mod.multilabel_train_val_test_split(
        cancer_subjects_in_cohort,
        gene_labels,
        seed=train_mod.CANCER_MULTILABEL_SPLIT_SEED,
    )
    (
        non_cancer_train_ids,
        non_cancer_val_ids,
        non_cancer_test_ids,
        _,
    ) = train_mod.multilabel_train_val_test_split(
        non_cancer_subjects,
        gene_labels,
        seed=train_mod.NON_CANCER_MULTILABEL_SPLIT_SEED,
    )

    train_ids = sorted(
        cancer_train_ids
        + (
            non_cancer_train_ids
            if train_mod.TRAIN_WITH_NON_CANCER_PATIENTS
            else []
        )
    )
    val_ids = sorted(cancer_val_ids + non_cancer_val_ids)
    test_ids = sorted(cancer_test_ids + non_cancer_test_ids)

    survey_text_by_subject = {}
    if train_mod.USE_SURVEY:
        selected_subjects = set(train_ids) | set(val_ids) | set(test_ids)
        survey_text_by_subject = (
            survey_df[survey_df["person_id"].isin(selected_subjects)]
            .set_index("person_id")["llm_event_text"]
            .to_dict()
        )
        missing_survey = selected_subjects - set(survey_text_by_subject)
        if missing_survey:
            raise RuntimeError(
                f"Survey text is missing for {len(missing_survey):,} subjects."
            )

    split_ids = {
        "train": train_ids,
        "combined_val": val_ids,
        "cancer_val": cancer_val_ids,
        "non_cancer_val": non_cancer_val_ids,
        "combined_test": test_ids,
        "cancer_test": cancer_test_ids,
        "non_cancer_test": non_cancer_test_ids,
    }

    del entries_v9, labels_df, cancer_df, survey_df
    gc.collect()

    return split_ids, labels, gene_labels, survey_text_by_subject, ehr_cutoff_dates_by_subject


class InterpretabilityCollator:
    def __init__(self, base_collator, train_mod):
        self.base = base_collator
        self.train_mod = train_mod

    def __call__(self, features):
        encoded_ehr = []
        retained_medrep_by_patient = []

        for feature in features:
            ids, medrep_positions = self.base._tokenize_ehr_one(
                feature["ehr_text"],
                feature["medrep_rows"],
            )
            encoded_ehr.append(ids)
            retained_medrep_by_patient.append(medrep_positions)

        max_ehr_len = max(len(x) for x in encoded_ehr)
        pad_id = self.base.ehr_tokenizer.pad_token_id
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

        medrep_batch_positions = []
        medrep_rows = []

        for batch_idx, ids in enumerate(encoded_ehr):
            n = len(ids)
            ehr_input_ids[batch_idx, :n] = torch.tensor(ids, dtype=torch.long)
            ehr_attention_mask[batch_idx, :n] = 1

            for token_position, row in retained_medrep_by_patient[batch_idx]:
                medrep_batch_positions.append((batch_idx, token_position))
                medrep_rows.append(int(row))

        if medrep_batch_positions:
            medrep_positions_tensor = torch.tensor(
                medrep_batch_positions,
                dtype=torch.long,
            )
            medrep_vectors = self.base.medrep_lookup.get_vectors(medrep_rows)
            medrep_rows_tensor = torch.tensor(medrep_rows, dtype=torch.long)
        else:
            medrep_positions_tensor = torch.empty((0, 2), dtype=torch.long)
            medrep_vectors = torch.empty(
                (0, self.base.medrep_lookup.embedding_dim),
                dtype=torch.float32,
            )
            medrep_rows_tensor = torch.empty((0,), dtype=torch.long)

        labels = torch.tensor(
            [feature["labels"] for feature in features],
            dtype=torch.float32,
        )
        gene_labels = torch.tensor(
            [feature["gene_labels"] for feature in features],
            dtype=torch.float32,
        )

        batch = {
            "subject_id": torch.tensor(
                [int(feature["subject_id"]) for feature in features],
                dtype=torch.long,
            ),
            "ehr_input_ids": ehr_input_ids,
            "ehr_attention_mask": ehr_attention_mask,
            "medrep_positions": medrep_positions_tensor,
            "medrep_rows": medrep_rows_tensor,
            "medrep_vectors": medrep_vectors,
            "labels": labels,
            "gene_labels": gene_labels,
        }

        if self.base.use_survey:
            if self.base.survey_tokenizer is None:
                raise RuntimeError("survey_tokenizer is required when USE_SURVEY=True.")

            survey_texts = [feature["survey_text"] for feature in features]
            survey_encoded = self.base.survey_tokenizer(
                survey_texts,
                padding=True,
                truncation=True,
                max_length=self.base.max_survey_length,
                return_tensors="pt",
            )
            batch["survey_input_ids"] = survey_encoded["input_ids"]
            batch["survey_attention_mask"] = survey_encoded["attention_mask"]

        return batch


def make_tokenizers_and_model(train_mod, medrep_lookup, checkpoint_path, device):
    ehr_tokenizer = AutoTokenizer.from_pretrained(train_mod.EHR_FUSION_MODEL_NAME)
    ehr_tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                train_mod.MEDREP_TOKEN,
                train_mod.VISIT_END_TOKEN,
            ]
        }
    )
    if ehr_tokenizer.pad_token_id is None:
        if ehr_tokenizer.eos_token_id is not None:
            ehr_tokenizer.pad_token = ehr_tokenizer.eos_token
        else:
            ehr_tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    survey_tokenizer = None
    if train_mod.USE_SURVEY:
        survey_tokenizer = AutoTokenizer.from_pretrained(train_mod.SURVEY_MODEL_NAME)
        if survey_tokenizer.pad_token_id is None:
            if survey_tokenizer.eos_token_id is not None:
                survey_tokenizer.pad_token = survey_tokenizer.eos_token
            else:
                survey_tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    model = train_mod.SoftTokenConditionedSmallBERT(
        ehr_model_name=train_mod.EHR_FUSION_MODEL_NAME,
        survey_model_name=train_mod.SURVEY_MODEL_NAME,
        medrep_dim=medrep_lookup.embedding_dim,
        use_survey=train_mod.USE_SURVEY,
        num_soft_tokens=train_mod.NUM_SURVEY_SOFT_TOKENS,
        max_ehr_tokens=train_mod.MAX_EHR_TOKENS,
        max_position_embeddings=train_mod.EHR_FUSION_MAX_POSITION_EMBEDDINGS,
        final_pool_num_heads=train_mod.FINAL_POOL_NUM_HEADS,
        attention_pool_dropout=train_mod.ATTENTION_POOL_DROPOUT,
        mlp_hidden_dim=train_mod.MLP_HIDDEN_DIM,
        pos_weight=train_mod.POS_WEIGHT,
        dropout=train_mod.MLP_DROPOUT,
        use_gradient_checkpointing=False,
    )
    model.resize_token_embeddings(
        ehr_vocab_size=len(ehr_tokenizer),
        survey_vocab_size=(len(survey_tokenizer) if train_mod.USE_SURVEY else None),
    )

    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location="cpu")

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return ehr_tokenizer, survey_tokenizer, model


def move_model_inputs_to_device(batch, device):
    keys = [
        "ehr_input_ids",
        "ehr_attention_mask",
        "medrep_positions",
        "medrep_vectors",
        "labels",
    ]
    if "survey_input_ids" in batch:
        keys.extend(["survey_input_ids", "survey_attention_mask"])

    return {
        key: batch[key].to(device, non_blocking=True)
        for key in keys
    }


@torch.no_grad()
def get_final_pool_attention(train_mod, model, batch, device):
    batch_on_device = move_model_inputs_to_device(batch, device)

    survey_hidden = None
    survey_soft_tokens = None
    if model.use_survey:
        survey_hidden = model._forward_survey(
            survey_input_ids=batch_on_device["survey_input_ids"],
            survey_attention_mask=batch_on_device["survey_attention_mask"],
        )
        survey_soft_tokens = model._make_survey_soft_tokens(
            survey_hidden=survey_hidden,
            survey_attention_mask=batch_on_device["survey_attention_mask"],
        )

    ehr_hidden, conditioned_ehr_attention_mask = model._forward_ehr(
        ehr_input_ids=batch_on_device["ehr_input_ids"],
        ehr_attention_mask=batch_on_device["ehr_attention_mask"],
        medrep_positions=batch_on_device["medrep_positions"],
        medrep_vectors=batch_on_device["medrep_vectors"],
        survey_soft_tokens=survey_soft_tokens,
    )

    pool_dtype = model.final_attention_pool.in_proj_weight.dtype
    query = ehr_hidden[:, :1, :].to(dtype=pool_dtype)
    joint_hidden = ehr_hidden.to(dtype=pool_dtype)
    joint_valid_mask = conditioned_ehr_attention_mask.bool().clone()
    joint_valid_mask[:, 0] = False

    _, attention_weights = model.final_attention_pool(
        query=query,
        key=joint_hidden,
        value=joint_hidden,
        key_padding_mask=~joint_valid_mask,
        need_weights=True,
        average_attn_weights=False,
    )

    # [B, H, 1, L] -> [B, L].  Drop raw position 0 because it is the excluded
    # EHR CLS query position, leaving pooled position 0 as survey soft token 0
    # when USE_SURVEY=True.
    attention_weights = attention_weights.mean(dim=1).squeeze(1).float()
    attention_no_cls = attention_weights[:, 1:].cpu()
    valid_no_cls = joint_valid_mask[:, 1:].cpu()

    return attention_no_cls, valid_no_cls


def position_type(position, num_soft_tokens):
    if num_soft_tokens > 0 and position < num_soft_tokens:
        return "survey_soft_token"
    return "ehr_token"


def analyze_position_attention(
    train_mod,
    model,
    loader,
    device,
    output_dir,
    split_label,
):
    num_soft_tokens = train_mod.NUM_SURVEY_SOFT_TOKENS if train_mod.USE_SURVEY else 0
    max_positions = num_soft_tokens + train_mod.MAX_EHR_TOKENS - 1
    sum_by_position = torch.zeros(max_positions, dtype=torch.float64)
    uniform_normalized_sum_by_position = torch.zeros(max_positions, dtype=torch.float64)
    count_by_position = torch.zeros(max_positions, dtype=torch.float64)

    patient_soft_means = []
    patient_ehr_means = []
    patient_soft_normalized_means = []
    patient_ehr_normalized_means = []
    patient_soft_mass = []
    patient_ehr_mass = []
    patient_soft_mass_over_uniform = []
    patient_ehr_mass_over_uniform = []

    n_patients = 0
    for batch_index, batch in enumerate(loader, start=1):
        attention, valid = get_final_pool_attention(train_mod, model, batch, device)
        length = min(attention.shape[1], max_positions)
        attention = attention[:, :length]
        valid = valid[:, :length]
        valid_token_counts = valid.sum(dim=1).clamp(min=1).to(attention.dtype)
        uniform_normalized_attention = attention * valid_token_counts.unsqueeze(1)

        sum_by_position[:length] += (attention * valid).double().sum(dim=0)
        uniform_normalized_sum_by_position[:length] += (
            uniform_normalized_attention * valid
        ).double().sum(dim=0)
        count_by_position[:length] += valid.double().sum(dim=0)

        if num_soft_tokens > 0:
            soft_valid = valid[:, :num_soft_tokens]
            soft_attention = attention[:, :num_soft_tokens]
            soft_normalized_attention = uniform_normalized_attention[
                :, :num_soft_tokens
            ]
            ehr_valid = valid[:, num_soft_tokens:]
            ehr_attention = attention[:, num_soft_tokens:]
            ehr_normalized_attention = uniform_normalized_attention[
                :, num_soft_tokens:
            ]
        else:
            soft_valid = torch.zeros(
                (attention.shape[0], 0),
                dtype=torch.bool,
            )
            soft_attention = torch.zeros(
                (attention.shape[0], 0),
                dtype=attention.dtype,
            )
            soft_normalized_attention = torch.zeros(
                (attention.shape[0], 0),
                dtype=attention.dtype,
            )
            ehr_valid = valid
            ehr_attention = attention
            ehr_normalized_attention = uniform_normalized_attention

        if soft_valid.numel() > 0:
            soft_counts_raw = soft_valid.sum(dim=1)
            soft_counts = soft_counts_raw.clamp(min=1)
            soft_mass = (soft_attention * soft_valid).sum(dim=1)
            soft_uniform_mass = (
                soft_counts_raw.to(attention.dtype) / valid_token_counts
            ).clamp(min=1e-12)
            patient_soft_means.extend(
                (soft_mass / soft_counts).tolist()
            )
            patient_soft_normalized_means.extend(
                (
                    (soft_normalized_attention * soft_valid).sum(dim=1)
                    / soft_counts
                ).tolist()
            )
            patient_soft_mass.extend(
                soft_mass.tolist()
            )
            patient_soft_mass_over_uniform.extend(
                (soft_mass / soft_uniform_mass).tolist()
            )

        ehr_counts_raw = ehr_valid.sum(dim=1)
        ehr_counts = ehr_counts_raw.clamp(min=1)
        ehr_mass = (ehr_attention * ehr_valid).sum(dim=1)
        ehr_uniform_mass = (
            ehr_counts_raw.to(attention.dtype) / valid_token_counts
        ).clamp(min=1e-12)
        patient_ehr_means.extend(
            (ehr_mass / ehr_counts).tolist()
        )
        patient_ehr_normalized_means.extend(
            (
                (ehr_normalized_attention * ehr_valid).sum(dim=1)
                / ehr_counts
            ).tolist()
        )
        patient_ehr_mass.extend(
            ehr_mass.tolist()
        )
        patient_ehr_mass_over_uniform.extend(
            (ehr_mass / ehr_uniform_mass).tolist()
        )

        n_patients += int(attention.shape[0])
        if batch_index == 1 or batch_index % 100 == 0:
            print(
                f"[{split_label}] Processed {n_patients:,} validation patients "
                "for tests 1/2",
                flush=True,
            )

    mean_by_position = np.full(max_positions, np.nan, dtype=np.float64)
    mean_uniform_normalized_by_position = np.full(
        max_positions,
        np.nan,
        dtype=np.float64,
    )
    valid_positions = count_by_position.numpy() > 0
    mean_by_position[valid_positions] = (
        sum_by_position.numpy()[valid_positions]
        / count_by_position.numpy()[valid_positions]
    )
    mean_uniform_normalized_by_position[valid_positions] = (
        uniform_normalized_sum_by_position.numpy()[valid_positions]
        / count_by_position.numpy()[valid_positions]
    )

    position_df = pd.DataFrame({
        "validation_group": split_label,
        "pooled_position": np.arange(max_positions, dtype=np.int64),
        "position_type": [
            position_type(i, num_soft_tokens)
            for i in range(max_positions)
        ],
        "mean_attention": mean_by_position,
        "mean_attention_over_uniform_baseline": mean_uniform_normalized_by_position,
        "n_patients_valid": count_by_position.numpy().astype(np.int64),
    })
    position_csv = output_dir / "test1_mean_attention_by_position.csv"
    position_df.to_csv(position_csv, index=False)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(
        position_df["pooled_position"],
        position_df["mean_attention_over_uniform_baseline"],
        linewidth=1.4,
    )
    ax.axhline(
        1.0,
        color="gray",
        linestyle=":",
        linewidth=1.1,
        alpha=0.9,
    )
    ax.set_xlabel("Attention-pool key/value position (EHR CLS excluded)")
    ax.set_ylabel("Mean attention / uniform baseline")
    ax.set_title(
        f"Mean final attention-pool enrichment by sequence position ({split_label})"
    )
    plot_y_max = (
        float(np.nanmax(mean_uniform_normalized_by_position))
        if np.isfinite(mean_uniform_normalized_by_position).any()
        else 1.0
    )
    if num_soft_tokens > 0:
        ax.axvline(
            num_soft_tokens - 0.5,
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.7,
        )
        ax.text(
            max(2, num_soft_tokens * 0.08),
            plot_y_max * 0.95,
            "survey soft tokens",
            fontsize=9,
            va="top",
        )
        ax.text(
            num_soft_tokens + 10,
            plot_y_max * 0.95,
            "EHR tokens",
            fontsize=9,
            va="top",
        )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    position_plot = output_dir / "test1_mean_attention_by_position.png"
    fig.savefig(position_plot, dpi=200)
    plt.close(fig)

    summary_rows = []
    if patient_soft_means:
        summary_rows.append({
            "validation_group": split_label,
            "token_group": "survey_soft_token",
            "mean_per_token_attention": float(np.mean(patient_soft_means)),
            "std_per_token_attention": float(np.std(patient_soft_means)),
            "mean_per_token_attention_over_uniform_baseline": float(
                np.mean(patient_soft_normalized_means)
            ),
            "std_per_token_attention_over_uniform_baseline": float(
                np.std(patient_soft_normalized_means)
            ),
            "mean_total_attention_mass": float(np.mean(patient_soft_mass)),
            "std_total_attention_mass": float(np.std(patient_soft_mass)),
            "mean_total_attention_mass_over_uniform_baseline": float(
                np.mean(patient_soft_mass_over_uniform)
            ),
            "std_total_attention_mass_over_uniform_baseline": float(
                np.std(patient_soft_mass_over_uniform)
            ),
            "n_patients": len(patient_soft_means),
        })
    summary_rows.append({
        "validation_group": split_label,
        "token_group": "ehr_token",
        "mean_per_token_attention": float(np.mean(patient_ehr_means)),
        "std_per_token_attention": float(np.std(patient_ehr_means)),
        "mean_per_token_attention_over_uniform_baseline": float(
            np.mean(patient_ehr_normalized_means)
        ),
        "std_per_token_attention_over_uniform_baseline": float(
            np.std(patient_ehr_normalized_means)
        ),
        "mean_total_attention_mass": float(np.mean(patient_ehr_mass)),
        "std_total_attention_mass": float(np.std(patient_ehr_mass)),
        "mean_total_attention_mass_over_uniform_baseline": float(
            np.mean(patient_ehr_mass_over_uniform)
        ),
        "std_total_attention_mass_over_uniform_baseline": float(
            np.std(patient_ehr_mass_over_uniform)
        ),
        "n_patients": len(patient_ehr_means),
    })
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "test2_survey_vs_ehr_attention_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.bar(
        summary_df["token_group"],
        summary_df["mean_per_token_attention_over_uniform_baseline"],
        color=["#4C78A8" if x == "survey_soft_token" else "#F58518" for x in summary_df["token_group"]],
    )
    ax.axhline(
        1.0,
        color="gray",
        linestyle=":",
        linewidth=1.1,
        alpha=0.9,
    )
    ax.set_ylabel("Mean attention / uniform baseline")
    ax.set_title(f"Average attention enrichment per token type ({split_label})")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    summary_plot = output_dir / "test2_survey_vs_ehr_attention_summary.png"
    fig.savefig(summary_plot, dpi=200)
    plt.close(fig)

    return {
        "position_csv": position_csv,
        "position_plot": position_plot,
        "summary_csv": summary_csv,
        "summary_plot": summary_plot,
    }


def count_medrep_rows(loader):
    occurrence_counts = Counter()
    patient_sets = defaultdict(set)
    for batch_index, batch in enumerate(loader, start=1):
        medrep_rows = batch["medrep_rows"].cpu()
        medrep_positions = batch["medrep_positions"].cpu()
        subject_ids = batch["subject_id"].cpu()

        occurrence_counts.update(int(x) for x in medrep_rows.tolist())
        for idx, row in enumerate(medrep_rows.tolist()):
            batch_idx = int(medrep_positions[idx, 0].item())
            if 0 <= batch_idx < int(subject_ids.shape[0]):
                patient_sets[int(row)].add(int(subject_ids[batch_idx].item()))

        if batch_index == 1 or batch_index % 100 == 0:
            print(
                f"Counted MedRep rows in {batch_index:,} sampled batches",
                flush=True,
            )
    patient_counts = Counter({
        int(row): int(len(subject_ids_for_row))
        for row, subject_ids_for_row in patient_sets.items()
    })
    return patient_counts, occurrence_counts


def ranked_medrep_rows_by_patient_count(row_patient_counts, row_occurrence_counts):
    return sorted(
        (int(row) for row in row_patient_counts.keys()),
        key=lambda row: (
            -int(row_patient_counts.get(row, 0)),
            -int(row_occurrence_counts.get(row, 0)),
            int(row),
        ),
    )


def annotate_medrep_rows(train_mod, medrep_lookup, rows):
    rows = set(int(x) for x in rows)
    row_to_concept_id = {}
    for concept_id, row in medrep_lookup.concept_to_row.items():
        row = int(row)
        if row in rows and row not in row_to_concept_id:
            row_to_concept_id[row] = str(concept_id)

    concept_ids = set(row_to_concept_id.values())
    if not concept_ids:
        return {}

    delimiter = train_mod._detect_delimiter(train_mod.OMOP_CONCEPT_PATH)
    wanted_cols = [
        "concept_id",
        "concept_name",
        "domain_id",
        "vocabulary_id",
        "concept_code",
    ]
    try:
        concept_df = pd.read_csv(
            train_mod.OMOP_CONCEPT_PATH,
            sep=delimiter,
            usecols=wanted_cols,
            dtype=str,
            low_memory=False,
        )
    except ValueError:
        wanted_cols = [
            "concept_id",
            "concept_name",
            "vocabulary_id",
            "concept_code",
        ]
        concept_df = pd.read_csv(
            train_mod.OMOP_CONCEPT_PATH,
            sep=delimiter,
            usecols=wanted_cols,
            dtype=str,
            low_memory=False,
        )
        concept_df["domain_id"] = ""

    concept_df["concept_id"] = concept_df["concept_id"].map(
        train_mod.canonical_concept_id
    )
    concept_df = concept_df[concept_df["concept_id"].isin(concept_ids)].copy()
    concept_df = concept_df.drop_duplicates(subset=["concept_id"], keep="first")
    concept_by_id = concept_df.set_index("concept_id").to_dict(orient="index")

    annotations = {}
    for row, concept_id in row_to_concept_id.items():
        meta = concept_by_id.get(str(concept_id), {})
        annotations[row] = {
            "concept_id": concept_id,
            "concept_name": meta.get("concept_name", ""),
            "domain_id": meta.get("domain_id", ""),
            "vocabulary_id": meta.get("vocabulary_id", ""),
            "concept_code": meta.get("concept_code", ""),
        }

    return annotations


def format_plot_concept_label(
    concept_name,
    medrep_row,
    max_chars=90,
    wrap_width=34,
):
    if isinstance(concept_name, str) and concept_name.strip():
        label = " ".join(concept_name.split())
    else:
        label = f"row {int(medrep_row)}"

    max_chars = max(10, int(max_chars))
    wrap_width = max(8, int(wrap_width))

    if len(label) > max_chars:
        label = label[: max_chars - 1].rstrip() + "..."

    wrapped = textwrap.wrap(
        label,
        width=wrap_width,
        break_long_words=False,
        break_on_hyphens=False,
    )

    return "\n".join(wrapped) if wrapped else label


def analyze_medrep_token_attention(
    train_mod,
    model,
    sample_loader,
    scored_rows,
    row_patient_counts,
    row_occurrence_counts,
    medrep_lookup,
    device,
    output_dir,
    split_label,
    plot_label_max_chars,
    plot_label_wrap_width,
):
    num_soft_tokens = train_mod.NUM_SURVEY_SOFT_TOKENS if train_mod.USE_SURVEY else 0
    scored_set = set(int(row) for row in scored_rows)
    attention_sum = defaultdict(float)
    uniform_normalized_attention_sum = defaultdict(float)
    sequence_length_sum = defaultdict(float)
    attention_count = defaultdict(int)
    patient_sets = defaultdict(set)

    for batch_index, batch in enumerate(sample_loader, start=1):
        attention, valid = get_final_pool_attention(train_mod, model, batch, device)
        valid_sequence_lengths = valid.sum(dim=1).clamp(min=1).to(attention.dtype)
        medrep_positions = batch["medrep_positions"].cpu()
        medrep_rows = batch["medrep_rows"].cpu()
        subject_ids = batch["subject_id"].cpu()

        for idx in range(int(medrep_rows.shape[0])):
            row = int(medrep_rows[idx].item())
            if row not in scored_set:
                continue

            batch_idx = int(medrep_positions[idx, 0].item())
            ehr_token_position = int(medrep_positions[idx, 1].item())
            if ehr_token_position <= 0:
                continue

            pooled_position = (
                num_soft_tokens + ehr_token_position - 1
                if train_mod.USE_SURVEY
                else ehr_token_position - 1
            )
            if pooled_position >= attention.shape[1]:
                continue
            if not bool(valid[batch_idx, pooled_position].item()):
                continue

            weight = float(attention[batch_idx, pooled_position].item())
            sequence_length = float(valid_sequence_lengths[batch_idx].item())
            uniform_normalized_weight = weight * sequence_length
            attention_sum[row] += weight
            uniform_normalized_attention_sum[row] += uniform_normalized_weight
            sequence_length_sum[row] += sequence_length
            attention_count[row] += 1
            patient_sets[row].add(int(subject_ids[batch_idx].item()))

        if batch_index == 1 or batch_index % 100 == 0:
            print(
                f"[{split_label}] Scored MedRep attention in "
                f"{batch_index:,} sampled batches",
                flush=True,
            )

    annotations = annotate_medrep_rows(train_mod, medrep_lookup, scored_rows)
    rows = []
    for frequency_rank, row in enumerate(scored_rows, start=1):
        count = attention_count.get(int(row), 0)
        rows.append({
            "validation_group": split_label,
            "sample_patient_frequency_rank": frequency_rank,
            "medrep_row": int(row),
            "sample_patient_count": int(row_patient_counts.get(int(row), 0)),
            "sample_occurrence_count": int(
                row_occurrence_counts.get(int(row), 0)
            ),
            "attention_occurrence_count": int(count),
            "attention_patient_count": int(
                len(patient_sets.get(int(row), set()))
            ),
            "mean_attention": (
                float(attention_sum[int(row)] / count)
                if count > 0
                else np.nan
            ),
            "mean_attention_over_uniform_baseline": (
                float(uniform_normalized_attention_sum[int(row)] / count)
                if count > 0
                else np.nan
            ),
            "mean_valid_sequence_length_at_occurrence": (
                float(sequence_length_sum[int(row)] / count)
                if count > 0
                else np.nan
            ),
            **annotations.get(int(row), {
                "concept_id": "",
                "concept_name": "",
                "domain_id": "",
                "vocabulary_id": "",
                "concept_code": "",
            }),
        })

    token_columns = [
        "validation_group",
        "sample_patient_frequency_rank",
        "medrep_row",
        "sample_patient_count",
        "sample_occurrence_count",
        "attention_occurrence_count",
        "attention_patient_count",
        "mean_attention",
        "mean_attention_over_uniform_baseline",
        "mean_valid_sequence_length_at_occurrence",
        "concept_id",
        "concept_name",
        "domain_id",
        "vocabulary_id",
        "concept_code",
    ]
    token_df = pd.DataFrame(rows, columns=token_columns)
    if len(token_df):
        token_df = token_df.sort_values(
            [
                "mean_attention_over_uniform_baseline",
                "sample_patient_count",
                "sample_occurrence_count",
            ],
            ascending=[False, False, False],
            na_position="last",
        )
    token_csv = output_dir / "test3_top_medrep_token_attention.csv"
    token_df.to_csv(token_csv, index=False)

    plot_df = token_df.head(50).copy()
    if len(plot_df):
        plot_df["label"] = plot_df.apply(
            lambda row: format_plot_concept_label(
                concept_name=row["concept_name"],
                medrep_row=row["medrep_row"],
                max_chars=plot_label_max_chars,
                wrap_width=plot_label_wrap_width,
            ),
            axis=1,
        )
    else:
        plot_df["label"] = []
    max_label_lines = max(
        1,
        int(plot_df["label"].map(lambda value: str(value).count("\n") + 1).max())
        if len(plot_df) else 1,
    )
    fig_height = max(4, (0.22 + 0.10 * (max_label_lines - 1)) * len(plot_df))
    fig, ax = plt.subplots(figsize=(11, fig_height))
    if len(plot_df):
        ax.barh(
            plot_df["label"][::-1],
            plot_df["mean_attention_over_uniform_baseline"][::-1],
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No retained MedRep tokens in this sample",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_yticks([])
    ax.axvline(
        1.0,
        color="gray",
        linestyle=":",
        linewidth=1.1,
        alpha=0.9,
    )
    ax.set_xlabel("Mean attention / uniform baseline")
    ax.set_title(
        f"Top MedRep tokens by final-pool attention enrichment ({split_label})"
    )
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    token_plot = output_dir / "test3_top50_medrep_tokens_by_attention.png"
    fig.savefig(token_plot, dpi=220)
    plt.close(fig)

    return {
        "token_csv": token_csv,
        "token_plot": token_plot,
    }


@torch.no_grad()
def get_model_logits(model, batch, device):
    model_inputs = move_model_inputs_to_device(batch, device)
    model_inputs.pop("labels", None)
    outputs = model(**model_inputs)

    if isinstance(outputs, dict):
        for key in ("logits", "binary_logits", "prediction_logits"):
            if key in outputs:
                logits = outputs[key]
                break
        else:
            raise RuntimeError(
                "Could not find logits in model output dict. Available keys: "
                f"{sorted(outputs.keys())}"
            )
    elif hasattr(outputs, "logits"):
        logits = outputs.logits
    elif torch.is_tensor(outputs):
        logits = outputs
    elif isinstance(outputs, (tuple, list)) and outputs:
        logits = outputs[0]
    else:
        raise RuntimeError(f"Unsupported model output type: {type(outputs)}")

    if logits.ndim == 2 and logits.shape[-1] == 1:
        logits = logits[:, 0]
    elif logits.ndim > 1:
        logits = logits.reshape(logits.shape[0], -1)[:, 0]

    return logits.float()


def single_patient_batch_with_removed_medrep_row(
    batch,
    batch_idx,
    remove_medrep_row,
):
    single = {
        "subject_id": batch["subject_id"][batch_idx : batch_idx + 1].clone(),
        "ehr_input_ids": batch["ehr_input_ids"][batch_idx : batch_idx + 1].clone(),
        "ehr_attention_mask": batch["ehr_attention_mask"][
            batch_idx : batch_idx + 1
        ].clone(),
        "labels": batch["labels"][batch_idx : batch_idx + 1].clone(),
    }
    if "gene_labels" in batch:
        single["gene_labels"] = batch["gene_labels"][batch_idx : batch_idx + 1].clone()
    if "survey_input_ids" in batch:
        single["survey_input_ids"] = batch["survey_input_ids"][
            batch_idx : batch_idx + 1
        ].clone()
        single["survey_attention_mask"] = batch["survey_attention_mask"][
            batch_idx : batch_idx + 1
        ].clone()

    patient_medrep_mask = batch["medrep_positions"][:, 0] == int(batch_idx)
    patient_medrep_indices = torch.nonzero(
        patient_medrep_mask,
        as_tuple=False,
    ).flatten()

    if patient_medrep_indices.numel() == 0:
        single["medrep_positions"] = torch.empty((0, 2), dtype=torch.long)
        single["medrep_rows"] = torch.empty((0,), dtype=torch.long)
        single["medrep_vectors"] = torch.empty(
            (0, batch["medrep_vectors"].shape[-1]),
            dtype=batch["medrep_vectors"].dtype,
        )
        return single

    remove_medrep_row = int(remove_medrep_row)
    patient_rows = batch["medrep_rows"][patient_medrep_indices]
    remove_mask = patient_rows == remove_medrep_row
    if not bool(remove_mask.any().item()):
        raise RuntimeError(
            f"MedRep row {remove_medrep_row} is not in batch patient {batch_idx}."
        )

    removed_indices = patient_medrep_indices[remove_mask]
    for medrep_index in removed_indices.tolist():
        removed_position = int(batch["medrep_positions"][medrep_index, 1].item())
        if 0 <= removed_position < single["ehr_attention_mask"].shape[1]:
            single["ehr_attention_mask"][0, removed_position] = 0

    keep_indices = patient_medrep_indices[~remove_mask]
    medrep_positions = batch["medrep_positions"][keep_indices].clone()
    if medrep_positions.numel() > 0:
        medrep_positions[:, 0] = 0
    single["medrep_positions"] = medrep_positions
    single["medrep_rows"] = batch["medrep_rows"][keep_indices].clone()
    single["medrep_vectors"] = batch["medrep_vectors"][keep_indices].clone()
    single["removed_medrep_occurrence_count"] = int(removed_indices.numel())

    return single


def analyze_leave_one_out_medrep_effect(
    train_mod,
    model,
    sample_loader,
    scored_rows,
    row_patient_counts,
    row_occurrence_counts,
    medrep_lookup,
    device,
    output_dir,
    split_label,
    max_token_occurrences_per_patient,
    max_ablations,
    rng,
    plot_label_max_chars,
    plot_label_wrap_width,
):
    logit_delta_sum = defaultdict(float)
    probability_delta_sum = defaultdict(float)
    full_logit_sum = defaultdict(float)
    removed_logit_sum = defaultdict(float)
    full_probability_sum = defaultdict(float)
    removed_probability_sum = defaultdict(float)
    removed_occurrence_count_sum = defaultdict(int)
    ablation_count = defaultdict(int)
    patient_sets = defaultdict(set)

    total_ablations = 0
    max_unique_tokens_per_patient = int(max_token_occurrences_per_patient)
    max_ablations = int(max_ablations)
    scored_rows = [int(row) for row in scored_rows]
    scored_set = set(scored_rows)
    row_frequency_rank = {
        int(row): int(rank)
        for rank, row in enumerate(scored_rows, start=1)
    }

    for batch_index, batch in enumerate(sample_loader, start=1):
        full_logits = get_model_logits(model, batch, device).detach().cpu()
        full_probabilities = torch.sigmoid(full_logits)
        medrep_positions = batch["medrep_positions"].cpu()
        medrep_rows = batch["medrep_rows"].cpu()
        subject_ids = batch["subject_id"].cpu()

        batch_size = int(batch["subject_id"].shape[0])
        stop = False

        for batch_idx in range(batch_size):
            patient_indices = torch.nonzero(
                medrep_positions[:, 0] == batch_idx,
                as_tuple=False,
            ).flatten()
            if patient_indices.numel() == 0:
                continue

            patient_unique_rows = [
                int(row)
                for row in torch.unique(medrep_rows[patient_indices]).cpu().tolist()
                if int(row) in scored_set
            ]
            if not patient_unique_rows:
                continue

            patient_unique_rows = sorted(patient_unique_rows)
            if (
                max_unique_tokens_per_patient > 0
                and len(patient_unique_rows) > max_unique_tokens_per_patient
            ):
                chosen = rng.choice(
                    np.asarray(patient_unique_rows, dtype=np.int64),
                    size=max_unique_tokens_per_patient,
                    replace=False,
                )
                patient_unique_rows = sorted(int(row) for row in chosen.tolist())

            for row in patient_unique_rows:
                if max_ablations > 0 and total_ablations >= max_ablations:
                    stop = True
                    break

                row = int(row)
                single_batch = single_patient_batch_with_removed_medrep_row(
                    batch=batch,
                    batch_idx=batch_idx,
                    remove_medrep_row=row,
                )
                removed_occurrence_count = int(
                    single_batch.pop("removed_medrep_occurrence_count")
                )
                removed_logit = (
                    get_model_logits(model, single_batch, device)
                    .detach()
                    .cpu()[0]
                )
                removed_probability = torch.sigmoid(removed_logit)

                full_logit = full_logits[batch_idx]
                full_probability = full_probabilities[batch_idx]
                logit_delta = float((full_logit - removed_logit).item())
                probability_delta = float(
                    (full_probability - removed_probability).item()
                )

                logit_delta_sum[row] += logit_delta
                probability_delta_sum[row] += probability_delta
                full_logit_sum[row] += float(full_logit.item())
                removed_logit_sum[row] += float(removed_logit.item())
                full_probability_sum[row] += float(full_probability.item())
                removed_probability_sum[row] += float(removed_probability.item())
                removed_occurrence_count_sum[row] += removed_occurrence_count
                ablation_count[row] += 1
                patient_sets[row].add(int(subject_ids[batch_idx].item()))
                total_ablations += 1

            if stop:
                break

        if batch_index == 1 or batch_index % 25 == 0 or stop:
            print(
                f"[{split_label}] Test 4 leave-one-out ablations: "
                f"{total_ablations:,}",
                flush=True,
            )

        if stop:
            break

    scored_rows = sorted(ablation_count)
    annotations = annotate_medrep_rows(train_mod, medrep_lookup, scored_rows)
    rows = []
    for row in scored_rows:
        count = ablation_count[row]
        mean_logit_delta = float(logit_delta_sum[row] / count)
        mean_probability_delta = float(probability_delta_sum[row] / count)
        rows.append({
            "validation_group": split_label,
            "test4_patient_frequency_rank": row_frequency_rank.get(
                int(row), np.nan
            ),
            "medrep_row": int(row),
            "test4_sample_patient_count": int(
                row_patient_counts.get(int(row), 0)
            ),
            "test4_sample_occurrence_count": int(
                row_occurrence_counts.get(int(row), 0)
            ),
            "leave_one_out_count": int(count),
            "leave_one_out_patient_count": int(
                len(patient_sets.get(row, set()))
            ),
            "total_removed_occurrence_count": int(
                removed_occurrence_count_sum[row]
            ),
            "mean_removed_occurrences_per_ablation": float(
                removed_occurrence_count_sum[row] / count
            ),
            "mean_logit_delta_full_minus_without_token": mean_logit_delta,
            "mean_probability_delta_full_minus_without_token": (
                mean_probability_delta
            ),
            "mean_full_logit": float(full_logit_sum[row] / count),
            "mean_without_token_logit": float(removed_logit_sum[row] / count),
            "mean_full_probability": float(full_probability_sum[row] / count),
            "mean_without_token_probability": float(
                removed_probability_sum[row] / count
            ),
            "effect_direction": (
                "pushes_positive" if mean_logit_delta > 0 else "pushes_negative"
            ),
            **annotations.get(row, {
                "concept_id": "",
                "concept_name": "",
                "domain_id": "",
                "vocabulary_id": "",
                "concept_code": "",
            }),
        })

    effect_columns = [
        "validation_group",
        "test4_patient_frequency_rank",
        "medrep_row",
        "test4_sample_patient_count",
        "test4_sample_occurrence_count",
        "leave_one_out_count",
        "leave_one_out_patient_count",
        "total_removed_occurrence_count",
        "mean_removed_occurrences_per_ablation",
        "mean_logit_delta_full_minus_without_token",
        "mean_probability_delta_full_minus_without_token",
        "mean_full_logit",
        "mean_without_token_logit",
        "mean_full_probability",
        "mean_without_token_probability",
        "effect_direction",
        "concept_id",
        "concept_name",
        "domain_id",
        "vocabulary_id",
        "concept_code",
    ]
    effect_df = pd.DataFrame(rows, columns=effect_columns)
    if len(effect_df):
        effect_df["_abs_logit_delta"] = effect_df[
            "mean_logit_delta_full_minus_without_token"
        ].abs()
        effect_df = effect_df.sort_values(
            ["_abs_logit_delta", "leave_one_out_count"],
            ascending=[False, False],
        ).drop(columns=["_abs_logit_delta"])

    effect_csv = output_dir / "test4_leave_one_out_medrep_token_effect.csv"
    effect_df.to_csv(effect_csv, index=False)

    plot_df = effect_df.head(50).copy()
    if len(plot_df):
        plot_df["label"] = plot_df.apply(
            lambda row: format_plot_concept_label(
                concept_name=row["concept_name"],
                medrep_row=row["medrep_row"],
                max_chars=plot_label_max_chars,
                wrap_width=plot_label_wrap_width,
            ),
            axis=1,
        )
        plot_df = plot_df.sort_values(
            "mean_logit_delta_full_minus_without_token",
            ascending=True,
        )
    else:
        plot_df["label"] = []

    max_label_lines = max(
        1,
        int(plot_df["label"].map(lambda value: str(value).count("\n") + 1).max())
        if len(plot_df) else 1,
    )
    fig_height = max(4, (0.24 + 0.10 * (max_label_lines - 1)) * len(plot_df))
    fig, ax = plt.subplots(figsize=(11, fig_height))
    if len(plot_df):
        values = plot_df["mean_logit_delta_full_minus_without_token"]
        colors = ["#4C78A8" if value > 0 else "#F58518" for value in values]
        ax.barh(plot_df["label"], values, color=colors)
    else:
        ax.text(
            0.5,
            0.5,
            "No MedRep token perturbations were run",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_yticks([])
    ax.axvline(0.0, color="black", linewidth=1.0, alpha=0.8)
    ax.set_xlabel("Mean logit delta: full - leave-one-out")
    ax.set_title(f"Leave-one-out MedRep token effects ({split_label})")
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    effect_plot = output_dir / "test4_top50_medrep_tokens_by_leave_one_out_effect.png"
    fig.savefig(effect_plot, dpi=220)
    plt.close(fig)

    return {
        "leave_one_out_csv": effect_csv,
        "leave_one_out_plot": effect_plot,
    }


def write_test4_scored_medrep_rows(
    train_mod,
    medrep_lookup,
    row_patient_counts,
    row_occurrence_counts,
    scored_rows,
    output_dir,
    split_label,
):
    annotations = annotate_medrep_rows(train_mod, medrep_lookup, scored_rows)
    rows = []
    for frequency_rank, row in enumerate(scored_rows, start=1):
        row = int(row)
        rows.append({
            "validation_group": split_label,
            "test4_patient_frequency_rank": int(frequency_rank),
            "medrep_row": row,
            "test4_sample_patient_count": int(
                row_patient_counts.get(row, 0)
            ),
            "test4_sample_occurrence_count": int(
                row_occurrence_counts.get(row, 0)
            ),
            **annotations.get(row, {
                "concept_id": "",
                "concept_name": "",
                "domain_id": "",
                "vocabulary_id": "",
                "concept_code": "",
            }),
        })

    scored_rows_csv = output_dir / "test4_scored_medrep_rows.csv"
    pd.DataFrame(rows, columns=[
        "validation_group",
        "test4_patient_frequency_rank",
        "medrep_row",
        "test4_sample_patient_count",
        "test4_sample_occurrence_count",
        "concept_id",
        "concept_name",
        "domain_id",
        "vocabulary_id",
        "concept_code",
    ]).to_csv(scored_rows_csv, index=False)
    return scored_rows_csv


def make_dataset_and_loader(
    train_mod,
    database,
    subject_ids,
    survey_text_by_subject,
    labels,
    gene_labels,
    medrep_lookup,
    ehr_tokenizer,
    survey_tokenizer,
    ehr_cutoff_dates_by_subject,
    batch_size,
):
    dataset = train_mod.EHRSurveyDataset(
        database,
        subject_ids,
        survey_text_by_subject,
        labels,
        gene_labels,
        medrep_lookup,
        use_survey=train_mod.USE_SURVEY,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
    )
    base_collator = train_mod.EHRSurveyCollator(
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        medrep_lookup=medrep_lookup,
        use_survey=train_mod.USE_SURVEY,
        max_ehr_length=train_mod.MAX_EHR_TOKENS,
        keep_first_ehr_tokens=train_mod.KEEP_FIRST_EHR_TOKENS,
        max_survey_length=train_mod.MAX_SURVEY_TOKENS,
        enable_ehr_augmentation=False,
    )
    collator = InterpretabilityCollator(base_collator, train_mod)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def normalize_validation_splits(args):
    if args.validation_splits is not None:
        requested = list(args.validation_splits)
    elif args.validation_split is not None:
        requested = [args.validation_split]
    else:
        requested = ["overall", "cancer", "non_cancer"]

    normalized = []
    for split_name in requested:
        if split_name == "all":
            expanded = ["overall", "cancer", "non_cancer"]
        elif split_name == "combined":
            expanded = ["overall"]
        else:
            expanded = [split_name]

        for expanded_name in expanded:
            if expanded_name not in normalized:
                normalized.append(expanded_name)

    return normalized


def safe_path_name(value):
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return clean or "unnamed"


def selected_gene_records(train_mod):
    indices = [
        int(index)
        for index in getattr(
            train_mod,
            "TRAIN_GENE_INDICES",
            list(range(int(train_mod.NUM_GENES))),
        )
    ]
    selected_names = getattr(train_mod, "TRAIN_GENE_NAMES", None)
    all_names = getattr(train_mod, "GENE_NAMES", None)

    records = []
    for position, gene_index in enumerate(indices):
        if selected_names is not None and position < len(selected_names):
            gene_name = str(selected_names[position])
        elif all_names is not None and gene_index < len(all_names):
            gene_name = str(all_names[gene_index])
        else:
            gene_name = f"gene_index_{gene_index}"
        records.append((gene_index, gene_name))

    return records


def write_subject_manifest(
    path,
    validation_group,
    subject_ids,
    labels,
    extra_columns=None,
):
    manifest = {
        "validation_group": validation_group,
        "subject_id": subject_ids,
        "binary_label": [labels[int(subject_id)] for subject_id in subject_ids],
    }
    if extra_columns:
        for key, value in extra_columns.items():
            manifest[key] = [value] * len(subject_ids)

    pd.DataFrame(manifest).to_csv(path, index=False)


def run_attention_analyses_for_subjects(
    train_mod,
    model,
    database,
    subject_ids,
    analysis_label,
    output_dir,
    survey_text_by_subject,
    labels,
    gene_labels,
    medrep_lookup,
    ehr_tokenizer,
    survey_tokenizer,
    ehr_cutoff_dates_by_subject,
    batch_size,
    sample_size,
    sample_seed,
    top_k_medrep,
    plot_label_max_chars,
    plot_label_wrap_width,
    run_test4,
    test4_sample_size,
    test4_top_k_medrep,
    test4_max_token_occurrences_per_patient,
    test4_max_ablations,
    manifest_extra_columns=None,
):
    subject_ids = sorted(int(subject_id) for subject_id in subject_ids)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        "\n========================================",
        flush=True,
    )
    print(
        f"Running attention analyses for {analysis_label} "
        f"({len(subject_ids):,} patients)",
        flush=True,
    )
    print(
        "========================================",
        flush=True,
    )

    write_subject_manifest(
        path=output_dir / "validation_subject_ids.csv",
        validation_group=analysis_label,
        subject_ids=subject_ids,
        labels=labels,
        extra_columns=manifest_extra_columns,
    )

    if not subject_ids:
        print(
            f"[{analysis_label}] No patients available; skipping analyses.",
            flush=True,
        )
        return {}

    _, validation_loader = make_dataset_and_loader(
        train_mod=train_mod,
        database=database,
        subject_ids=subject_ids,
        survey_text_by_subject=survey_text_by_subject,
        labels=labels,
        gene_labels=gene_labels,
        medrep_lookup=medrep_lookup,
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
        batch_size=batch_size,
    )

    outputs = analyze_position_attention(
        train_mod=train_mod,
        model=model,
        loader=validation_loader,
        device=next(model.parameters()).device,
        output_dir=output_dir,
        split_label=analysis_label,
    )

    del validation_loader
    gc.collect()

    rng = np.random.default_rng(sample_seed)
    sample_n = (
        len(subject_ids)
        if int(sample_size) <= 0
        else min(int(sample_size), len(subject_ids))
    )
    sample_ids = sorted(
        rng.choice(
            np.asarray(subject_ids, dtype=np.int64),
            size=sample_n,
            replace=False,
        ).astype(int).tolist()
    )
    write_subject_manifest(
        path=output_dir / "test3_sample_subject_ids.csv",
        validation_group=analysis_label,
        subject_ids=sample_ids,
        labels=labels,
        extra_columns=manifest_extra_columns,
    )
    print(
        f"[{analysis_label}] Validation sample for test 3: "
        f"{len(sample_ids):,} patients",
        flush=True,
    )

    _, sample_loader_for_counts = make_dataset_and_loader(
        train_mod=train_mod,
        database=database,
        subject_ids=sample_ids,
        survey_text_by_subject=survey_text_by_subject,
        labels=labels,
        gene_labels=gene_labels,
        medrep_lookup=medrep_lookup,
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
        batch_size=batch_size,
    )
    row_patient_counts, row_occurrence_counts = count_medrep_rows(
        sample_loader_for_counts
    )
    ranked_rows = ranked_medrep_rows_by_patient_count(
        row_patient_counts,
        row_occurrence_counts,
    )
    top_k_medrep = int(top_k_medrep)
    if top_k_medrep > 0:
        scored_rows = ranked_rows[:top_k_medrep]
        scored_description = (
            f"top {len(scored_rows):,} by patient count"
        )
    else:
        scored_rows = ranked_rows
        scored_description = f"all {len(scored_rows):,}"
    print(
        f"[{analysis_label}] Found {len(row_patient_counts):,} distinct retained "
        f"MedRep rows; scoring {scored_description}.",
        flush=True,
    )

    del sample_loader_for_counts
    gc.collect()

    _, sample_loader_for_attention = make_dataset_and_loader(
        train_mod=train_mod,
        database=database,
        subject_ids=sample_ids,
        survey_text_by_subject=survey_text_by_subject,
        labels=labels,
        gene_labels=gene_labels,
        medrep_lookup=medrep_lookup,
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
        batch_size=batch_size,
    )
    outputs.update(
        analyze_medrep_token_attention(
            train_mod=train_mod,
            model=model,
            sample_loader=sample_loader_for_attention,
            scored_rows=scored_rows,
            row_patient_counts=row_patient_counts,
            row_occurrence_counts=row_occurrence_counts,
            medrep_lookup=medrep_lookup,
            device=next(model.parameters()).device,
            output_dir=output_dir,
            split_label=analysis_label,
            plot_label_max_chars=plot_label_max_chars,
            plot_label_wrap_width=plot_label_wrap_width,
        )
    )

    del sample_loader_for_attention
    gc.collect()

    if run_test4:
        test4_rng = np.random.default_rng(sample_seed + 104729)
        test4_sample_n = (
            len(subject_ids)
            if int(test4_sample_size) <= 0
            else min(int(test4_sample_size), len(subject_ids))
        )
        test4_sample_ids = sorted(
            test4_rng.choice(
                np.asarray(subject_ids, dtype=np.int64),
                size=test4_sample_n,
                replace=False,
            ).astype(int).tolist()
        )
        write_subject_manifest(
            path=output_dir / "test4_sample_subject_ids.csv",
            validation_group=analysis_label,
            subject_ids=test4_sample_ids,
            labels=labels,
            extra_columns=manifest_extra_columns,
        )
        print(
            f"[{analysis_label}] Validation sample for test 4: "
            f"{len(test4_sample_ids):,} patients",
            flush=True,
        )

        _, test4_count_loader = make_dataset_and_loader(
            train_mod=train_mod,
            database=database,
            subject_ids=test4_sample_ids,
            survey_text_by_subject=survey_text_by_subject,
            labels=labels,
            gene_labels=gene_labels,
            medrep_lookup=medrep_lookup,
            ehr_tokenizer=ehr_tokenizer,
            survey_tokenizer=survey_tokenizer,
            ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
            batch_size=batch_size,
        )
        test4_row_patient_counts, test4_row_occurrence_counts = (
            count_medrep_rows(test4_count_loader)
        )
        test4_ranked_rows = ranked_medrep_rows_by_patient_count(
            test4_row_patient_counts,
            test4_row_occurrence_counts,
        )
        test4_top_k = int(test4_top_k_medrep)
        if test4_top_k > 0:
            test4_scored_rows = test4_ranked_rows[:test4_top_k]
            scored_description = (
                f"top {len(test4_scored_rows):,} by patient count"
            )
        else:
            test4_scored_rows = test4_ranked_rows
            scored_description = f"all {len(test4_scored_rows):,}"

        outputs["test4_scored_medrep_rows_csv"] = write_test4_scored_medrep_rows(
            train_mod=train_mod,
            medrep_lookup=medrep_lookup,
            row_patient_counts=test4_row_patient_counts,
            row_occurrence_counts=test4_row_occurrence_counts,
            scored_rows=test4_scored_rows,
            output_dir=output_dir,
            split_label=analysis_label,
        )
        print(
            f"[{analysis_label}] Test 4 found "
            f"{len(test4_row_patient_counts):,} distinct retained MedRep rows; "
            f"ablating {scored_description} rows.",
            flush=True,
        )

        del test4_count_loader
        gc.collect()

        _, test4_loader = make_dataset_and_loader(
            train_mod=train_mod,
            database=database,
            subject_ids=test4_sample_ids,
            survey_text_by_subject=survey_text_by_subject,
            labels=labels,
            gene_labels=gene_labels,
            medrep_lookup=medrep_lookup,
            ehr_tokenizer=ehr_tokenizer,
            survey_tokenizer=survey_tokenizer,
            ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
            batch_size=batch_size,
        )
        outputs.update(
            analyze_leave_one_out_medrep_effect(
                train_mod=train_mod,
                model=model,
                sample_loader=test4_loader,
                scored_rows=test4_scored_rows,
                row_patient_counts=test4_row_patient_counts,
                row_occurrence_counts=test4_row_occurrence_counts,
                medrep_lookup=medrep_lookup,
                device=next(model.parameters()).device,
                output_dir=output_dir,
                split_label=analysis_label,
                max_token_occurrences_per_patient=(
                    test4_max_token_occurrences_per_patient
                ),
                max_ablations=test4_max_ablations,
                rng=test4_rng,
                plot_label_max_chars=plot_label_max_chars,
                plot_label_wrap_width=plot_label_wrap_width,
            )
        )

        del test4_loader
        gc.collect()

    return outputs


def main():
    args = parse_args()
    if args.training_script is None:
        raise FileNotFoundError(
            "Could not find a training script. Pass --training-script."
        )

    if args.training_output_dir:
        os.environ["OUTPUT_DIR"] = args.training_output_dir
    if args.train_gene_set:
        os.environ["TRAIN_GENE_SET"] = args.train_gene_set

    train_mod = import_training_module(args.training_script)
    train_mod.CACHE_PATIENT_RECORDS = bool(args.cache_patient_records)

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)

    checkpoint_path = Path(
        args.checkpoint_path
        if args.checkpoint_path
        else Path(train_mod.OUTPUT_DIR)
        / "last_ehr_survey_soft_tokens_attention_pool_bce.pt"
    ).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_dir = Path(
        args.output_dir
        if args.output_dir
        else Path(train_mod.OUTPUT_DIR) / "attention_pool_interpretability"
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training script: {Path(args.training_script).resolve()}", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)
    print(f"Device: {device}", flush=True)
    print(
        "Attention-position convention: EHR CLS is excluded; "
        "when USE_SURVEY=True, positions 0..127 are survey soft tokens.",
        flush=True,
    )

    print("Opening MEDS database...", flush=True)
    database = train_mod.meds_reader.SubjectDatabase(train_mod.MEDS_DATABASE_PATH)
    print("Opened MEDS database", flush=True)

    (
        split_ids,
        labels,
        gene_labels,
        survey_text_by_subject,
        ehr_cutoff_dates_by_subject,
    ) = load_entries_and_splits(train_mod, database)

    validation_split_ids = {
        "overall": split_ids["combined_val"],
        "cancer": split_ids["cancer_val"],
        "non_cancer": split_ids["non_cancer_val"],
    }
    validation_splits = normalize_validation_splits(args)

    print(
        f"Cancer validation: {len(split_ids['cancer_val']):,}; "
        f"non-cancer validation: {len(split_ids['non_cancer_val']):,}",
        flush=True,
    )
    print(
        "Validation groups to analyze: "
        + ", ".join(
            f"{split_name} ({len(validation_split_ids[split_name]):,})"
            for split_name in validation_splits
        ),
        flush=True,
    )

    medrep_lookup = train_mod.MedRepLookup(
        concept_path=train_mod.OMOP_CONCEPT_PATH,
        index_path=train_mod.MEDREP_INDEX_PATH,
        embeddings_path=train_mod.MEDREP_EMBEDDINGS_PATH,
        cache_path=train_mod.MEDREP_LOOKUP_CACHE_PATH,
    )
    ehr_tokenizer, survey_tokenizer, model = make_tokenizers_and_model(
        train_mod,
        medrep_lookup,
        checkpoint_path,
        device,
    )

    outputs = {}
    batch_size = int(args.batch_size or train_mod.EVAL_BATCH_SIZE)
    analysis_index = 0

    for split_name in validation_splits:
        validation_ids = validation_split_ids[split_name]
        split_output_dir = output_dir / split_name
        split_outputs = run_attention_analyses_for_subjects(
            train_mod=train_mod,
            model=model,
            database=database,
            subject_ids=validation_ids,
            analysis_label=split_name,
            output_dir=split_output_dir,
            survey_text_by_subject=survey_text_by_subject,
            labels=labels,
            gene_labels=gene_labels,
            medrep_lookup=medrep_lookup,
            ehr_tokenizer=ehr_tokenizer,
            survey_tokenizer=survey_tokenizer,
            ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
            batch_size=batch_size,
            sample_size=args.sample_size,
            sample_seed=args.sample_seed + analysis_index,
            top_k_medrep=args.top_k_medrep,
            plot_label_max_chars=args.plot_label_max_chars,
            plot_label_wrap_width=args.plot_label_wrap_width,
            run_test4=not args.skip_test4,
            test4_sample_size=args.test4_sample_size,
            test4_top_k_medrep=args.test4_top_k_medrep,
            test4_max_token_occurrences_per_patient=(
                args.test4_max_token_occurrences_per_patient
            ),
            test4_max_ablations=args.test4_max_ablations,
        )
        outputs.update({
            f"{split_name}/{label}": path
            for label, path in split_outputs.items()
        })
        analysis_index += 1

    if not args.skip_gene_specific:
        gene_records = selected_gene_records(train_mod)
        gene_sample_size = (
            args.sample_size
            if args.gene_specific_sample_size is None
            else args.gene_specific_sample_size
        )
        min_gene_positive_patients = max(1, int(args.min_gene_positive_patients))
        gene_count_rows = []

        print(
            "\nSelected training genes for per-gene carrier analyses: "
            + ", ".join(gene_name for _, gene_name in gene_records),
            flush=True,
        )

        for split_name in validation_splits:
            base_ids = validation_split_ids[split_name]
            by_gene_dir = output_dir / split_name / "by_gene"
            by_gene_dir.mkdir(parents=True, exist_ok=True)

            for gene_index, gene_name in gene_records:
                gene_positive_ids = [
                    int(subject_id)
                    for subject_id in base_ids
                    if float(gene_labels[int(subject_id)][gene_index]) > 0.0
                ]
                gene_positive_ids = sorted(gene_positive_ids)
                gene_count_rows.append({
                    "validation_group": split_name,
                    "gene_index": gene_index,
                    "gene_name": gene_name,
                    "n_gene_positive_patients": len(gene_positive_ids),
                    "ran_analysis": (
                        len(gene_positive_ids) >= min_gene_positive_patients
                    ),
                })

                if len(gene_positive_ids) < min_gene_positive_patients:
                    print(
                        f"[{split_name}/{gene_name}] Skipping per-gene "
                        f"analysis: {len(gene_positive_ids):,} positive "
                        f"patients < minimum {min_gene_positive_patients:,}.",
                        flush=True,
                    )
                    continue

                analysis_label = f"{split_name}/by_gene/{gene_name}"
                gene_output_dir = by_gene_dir / safe_path_name(gene_name)
                split_outputs = run_attention_analyses_for_subjects(
                    train_mod=train_mod,
                    model=model,
                    database=database,
                    subject_ids=gene_positive_ids,
                    analysis_label=analysis_label,
                    output_dir=gene_output_dir,
                    survey_text_by_subject=survey_text_by_subject,
                    labels=labels,
                    gene_labels=gene_labels,
                    medrep_lookup=medrep_lookup,
                    ehr_tokenizer=ehr_tokenizer,
                    survey_tokenizer=survey_tokenizer,
                    ehr_cutoff_dates_by_subject=ehr_cutoff_dates_by_subject,
                    batch_size=batch_size,
                    sample_size=gene_sample_size,
                    sample_seed=args.sample_seed + analysis_index,
                    top_k_medrep=args.top_k_medrep,
                    plot_label_max_chars=args.plot_label_max_chars,
                    plot_label_wrap_width=args.plot_label_wrap_width,
                    run_test4=(
                        not args.skip_test4
                        and args.test4_gene_specific
                        and not args.skip_test4_gene_specific
                    ),
                    test4_sample_size=args.test4_sample_size,
                    test4_top_k_medrep=args.test4_top_k_medrep,
                    test4_max_token_occurrences_per_patient=(
                        args.test4_max_token_occurrences_per_patient
                    ),
                    test4_max_ablations=args.test4_max_ablations,
                    manifest_extra_columns={
                        "gene_index": gene_index,
                        "gene_name": gene_name,
                    },
                )
                outputs.update({
                    f"{analysis_label}/{label}": path
                    for label, path in split_outputs.items()
                })
                analysis_index += 1

        gene_counts_path = output_dir / "gene_positive_subset_counts.csv"
        pd.DataFrame(gene_count_rows).to_csv(gene_counts_path, index=False)
        outputs["gene_positive_subset_counts"] = gene_counts_path

    print("\nSaved interpretability outputs:", flush=True)
    for label, path in outputs.items():
        print(f"  {label}: {path}", flush=True)


if __name__ == "__main__":
    main()
