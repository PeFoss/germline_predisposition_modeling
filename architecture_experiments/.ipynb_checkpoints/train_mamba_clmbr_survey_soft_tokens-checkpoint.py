import os
import re
import gc
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import meds_reader
from hf_ehr.config import Event
from hf_ehr.data.tokenization import CLMBRTokenizer

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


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
    "saved_model_mamba_clmbr_joint_survey_ehr_attention_pool_bce"
)

# The survey branch still consumes raw survey text, so it retains the
# domain-specific Clinical ModernBERT encoder.
SURVEY_MODEL_NAME = "Simonlee711/Clinical_ModernBERT"

# Native CLMBR Mamba checkpoint. It consumes OMOP-coded Event objects through
# CLMBRTokenizer; no BERT text tokenizer or MedRep placeholder substitution is
# used in the EHR branch.
EHR_MODEL_NAME = "StanfordShahLab/mamba-tiny-4096-clmbr"
MAMBA_MAX_CONTEXT_LENGTH = 4096

NUM_GENES = 12
POS_WEIGHT = 40

# EHR event construction/truncation.
MAX_EVENTS = 4096
KEEP_FIRST_EVENTS = 200
MAX_EHR_TOKENS = 2048
KEEP_FIRST_EHR_TOKENS = 200

# Survey token budget from the survey-only branch.
MAX_SURVEY_TOKENS = 4096

# Keep the exact batch sizes from the fast survey-only script.
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16

NUM_EPOCHS = 50

# Build batches in the main process. Each batch can contain a large, variable-
# sized MedRep tensor, so multiprocessing DataLoader workers can exhaust the
# container's /dev/shm while transferring batches through their queues.
DATALOADER_NUM_WORKERS = 0

# Resume from the last complete training phase when this script is rerun.
AUTO_RESUME = False

# Light fine-tuning of the pretrained survey encoder and CLMBR Mamba.
EHR_MAMBA_LEARNING_RATE = 1e-5
SURVEY_BACKBONE_LEARNING_RATE = 1e-5

# Newly initialized soft-token adapter + classifier can learn faster than the
# pretrained encoders.
SOFT_TOKEN_LEARNING_RATE = 1e-4
ATTENTION_POOL_LEARNING_RATE = 1e-4
CLASSIFIER_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

# Reduces activation memory while fine-tuning both encoder branches.
USE_GRADIENT_CHECKPOINTING = True

# Survey -> learned attention pooling -> K continuous soft tokens.
# These K tokens are prepended before the complete native CLMBR EHR sequence.
NUM_SURVEY_SOFT_TOKENS = 128

if MAX_EHR_TOKENS + NUM_SURVEY_SOFT_TOKENS > MAMBA_MAX_CONTEXT_LENGTH:
    raise ValueError(
        "MAX_EHR_TOKENS + NUM_SURVEY_SOFT_TOKENS must not exceed the "
        f"Mamba context length ({MAMBA_MAX_CONTEXT_LENGTH})."
    )

# Final patient representation:
#   Mamba returns one contextualized vector for every prepended survey token
#   and every native CLMBR EHR token. The last valid Mamba output is used only
#   as a patient-specific attention query. Keys/values are the concatenation
#   of the original non-CLS survey states and every valid Mamba output.
FINAL_POOL_NUM_HEADS = 12

MLP_HIDDEN_DIM = 1024
MLP_DROPOUT = 0.1

# The survey uses Clinical ModernBERT. Its representation is converted into
# soft tokens prepended to the native CLMBR EHR embeddings before Mamba.

ALLOWED_TABLES = {
    "drug_exposure",
    "condition",
    # "measurement",
    # "procedure",
    # "person",
}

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


DEMOGRAPHIC_CODE_MAP = {
    "PPI/GenderIdentity_Woman": "Gender/F",
    "PPI/GenderIdentity_Man": "Gender/M",
    "PPI/WhatRaceEthnicity_Asian": "Race/2",
    "PPI/WhatRaceEthnicity_Black": "Race/3",
    "PPI/WhatRaceEthnicity_White": "Race/5",
}


# ============================================================
# MEDS -> NATIVE CLMBR EVENTS
# ============================================================

def meds_subject_to_hf_events(subject):
    """
    Convert one MEDS subject into the native Event objects expected by
    CLMBRTokenizer. Event order and timestamps are preserved. The tokenizer
    performs the checkpoint-specific OMOP event-to-token conversion.
    """
    patient_events = []

    for meds_event in subject.events:
        properties = dict(meds_event)
        original_code = str(meds_event.code)
        table = properties.get("table")

        # Preserve the original CLMBR strategy of explicitly translating the
        # supported PPI demographic codes even when they are not labeled with
        # one of the selected clinical tables.
        if (
            original_code not in DEMOGRAPHIC_CODE_MAP
            and table not in ALLOWED_TABLES
        ):
            continue

        numeric_value = properties.get("numeric_value")
        text_value = properties.get("text_value")
        value = (
            numeric_value
            if numeric_value is not None
            else text_value
        )

        patient_events.append(
            Event(
                code=DEMOGRAPHIC_CODE_MAP.get(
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
# JOINT NATIVE-CLMBR EHR + SURVEY DATASET
# ============================================================

class EHRSurveyDataset(Dataset):
    def __init__(
        self,
        meds_database,
        subject_ids,
        survey_text_by_subject,
        labels_by_subject,
    ):
        self.meds_database = meds_database
        self.subject_ids = [int(x) for x in subject_ids]
        self.survey_text_by_subject = survey_text_by_subject
        self.labels_by_subject = labels_by_subject

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, index):
        subject_id = self.subject_ids[index]
        subject = self.meds_database[subject_id]

        return {
            "subject_id": subject_id,
            "ehr_events": meds_subject_to_hf_events(subject),
            "survey_text": self.survey_text_by_subject[subject_id],
            "labels": float(self.labels_by_subject[subject_id]),
        }


# ============================================================
# NATIVE CLMBR + SURVEY COLLATOR
# ============================================================

@dataclass
class EHRSurveyCollator:
    ehr_tokenizer: object
    survey_tokenizer: object
    max_ehr_length: int = MAX_EHR_TOKENS
    keep_first_ehr_tokens: int = KEEP_FIRST_EHR_TOKENS
    max_survey_length: int = MAX_SURVEY_TOKENS

    def __call__(self, features):
        ehr_sequences = []

        for feature in features:
            encoded = self.ehr_tokenizer(
                [feature["ehr_events"]],
                add_special_tokens=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].squeeze(0)

            if len(input_ids) > self.max_ehr_length:
                keep_first = min(
                    self.keep_first_ehr_tokens,
                    self.max_ehr_length,
                )
                keep_last = self.max_ehr_length - keep_first

                if keep_last > 0:
                    input_ids = torch.cat(
                        [
                            input_ids[:keep_first],
                            input_ids[-keep_last:],
                        ]
                    )
                else:
                    input_ids = input_ids[:keep_first]

            ehr_sequences.append(input_ids)

        pad_token_id = getattr(
            self.ehr_tokenizer,
            "pad_token_id",
            None,
        )
        if pad_token_id is None:
            pad_token_id = 0

        max_ehr_len = max(
            int(sequence.shape[0])
            for sequence in ehr_sequences
        )

        ehr_input_ids = torch.full(
            (len(features), max_ehr_len),
            fill_value=int(pad_token_id),
            dtype=torch.long,
        )
        ehr_attention_mask = torch.zeros(
            (len(features), max_ehr_len),
            dtype=torch.long,
        )

        for batch_idx, input_ids in enumerate(ehr_sequences):
            sequence_length = int(input_ids.shape[0])
            ehr_input_ids[batch_idx, :sequence_length] = input_ids
            ehr_attention_mask[batch_idx, :sequence_length] = 1

        survey_encoded = self.survey_tokenizer(
            [feature["survey_text"] for feature in features],
            padding=True,
            truncation=True,
            max_length=self.max_survey_length,
            return_tensors="pt",
        )

        labels = torch.tensor(
            [feature["labels"] for feature in features],
            dtype=torch.float32,
        )

        return {
            "ehr_input_ids": ehr_input_ids,
            "ehr_attention_mask": ehr_attention_mask,
            "survey_input_ids": survey_encoded["input_ids"],
            "survey_attention_mask": survey_encoded["attention_mask"],
            "labels": labels,
        }

# ============================================================
# SURVEY SOFT TOKENS -> NATIVE CLMBR MAMBA -> ATTENTION POOL
# ============================================================

class SoftTokenConditionedMambaCLMBR(nn.Module):
    """
    Clinical ModernBERT encodes the raw survey and native CLMBR Mamba encodes
    the structured EHR.

    1) Clinical ModernBERT produces one contextualized vector per survey token.
    2) Learned queries compress the survey sequence into K continuous tokens.
    3) The K survey tokens are prepended to the native CLMBR EHR embeddings.
    4) StanfordShahLab/mamba-tiny-4096-clmbr processes the entire combined
       sequence.
    5) The complete final Mamba output sequence [B, K + E, H] is retained.
       It is not collapsed to only the last token.
    6) The last valid Mamba token supplies a patient-specific attention query.
       Keys/values concatenate the original non-CLS survey states with every
       valid Mamba token output.
    7) The attention-pooled value vector is the classifier input.

    The last token is therefore used only to formulate the pooling query. The
    classifier representation itself is a learned weighted sum over the raw
    survey states and every survey-soft-token/EHR-token output from Mamba.
    """

    def __init__(
        self,
        ehr_model_name,
        survey_model_name,
        num_soft_tokens=NUM_SURVEY_SOFT_TOKENS,
        max_ehr_tokens=MAX_EHR_TOKENS,
        max_context_length=MAMBA_MAX_CONTEXT_LENGTH,
        final_pool_num_heads=FINAL_POOL_NUM_HEADS,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        pos_weight=POS_WEIGHT,
        dropout=MLP_DROPOUT,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    ):
        super().__init__()

        ehr_causal_lm = AutoModelForCausalLM.from_pretrained(
            ehr_model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )

        # The CLMBR checkpoint is distributed with a causal LM head, but this
        # classifier needs the native Mamba backbone's token-level outputs, not
        # vocabulary logits. Retain only the bare backbone.
        if hasattr(ehr_causal_lm, "backbone"):
            self.ehr_backbone = ehr_causal_lm.backbone
        elif hasattr(ehr_causal_lm, "model"):
            self.ehr_backbone = ehr_causal_lm.model
        elif hasattr(ehr_causal_lm, "base_model"):
            self.ehr_backbone = ehr_causal_lm.base_model
        else:
            raise AttributeError(
                "Could not locate the Mamba backbone inside "
                f"{type(ehr_causal_lm).__name__}."
            )

        del ehr_causal_lm

        self.survey_backbone = AutoModel.from_pretrained(
            survey_model_name,
            torch_dtype=torch.bfloat16,
        )

        self.num_soft_tokens = int(num_soft_tokens)
        self.max_ehr_tokens = int(max_ehr_tokens)
        self.max_context_length = int(max_context_length)

        if self.num_soft_tokens <= 0:
            raise ValueError("num_soft_tokens must be > 0.")

        if self.max_ehr_tokens <= 0:
            raise ValueError("max_ehr_tokens must be > 0.")

        combined_max_length = (
            self.num_soft_tokens + self.max_ehr_tokens
        )
        if combined_max_length > self.max_context_length:
            raise ValueError(
                "Survey soft tokens + EHR tokens exceed the Mamba context: "
                f"{self.num_soft_tokens} + {self.max_ehr_tokens} = "
                f"{combined_max_length} > {self.max_context_length}."
            )

        ehr_hidden = getattr(
            self.ehr_backbone.config,
            "hidden_size",
            getattr(self.ehr_backbone.config, "d_model", None),
        )
        survey_hidden = getattr(
            self.survey_backbone.config,
            "hidden_size",
            None,
        )

        if ehr_hidden is None or survey_hidden is None:
            raise ValueError(
                "Could not determine the EHR and survey hidden sizes."
            )

        ehr_hidden = int(ehr_hidden)
        survey_hidden = int(survey_hidden)

        if ehr_hidden != survey_hidden:
            raise ValueError(
                "EHR and survey hidden sizes differ: "
                f"{ehr_hidden} vs {survey_hidden}."
            )

        self.hidden_size = ehr_hidden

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
            dropout=float(dropout),
            batch_first=True,
            dtype=pool_dtype,
        )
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
        for backbone in (self.ehr_backbone, self.survey_backbone):
            if hasattr(backbone, "gradient_checkpointing_enable"):
                backbone.gradient_checkpointing_enable()
            if hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False

    def resize_survey_token_embeddings(self, survey_vocab_size):
        self.survey_backbone.resize_token_embeddings(
            int(survey_vocab_size)
        )

    def soft_token_parameters(self):
        """Newly initialized parameters used to create survey soft tokens."""
        return [
            self.survey_soft_queries,
            *self.soft_token_projection.parameters(),
            *self.soft_token_norm.parameters(),
        ]

    def pooling_parameters(self):
        """Newly initialized final all-token attention pooling parameters."""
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

        return self.soft_token_norm(
            pooled_fp32
            + query_identity
            + self.soft_token_projection(pooled_fp32)
        )

    def _forward_ehr(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        survey_soft_tokens,
    ):
        ehr_inputs_embeds = (
            self.ehr_backbone
            .get_input_embeddings()(ehr_input_ids)
        )

        survey_soft_tokens = survey_soft_tokens.to(
            dtype=ehr_inputs_embeds.dtype,
            device=ehr_inputs_embeds.device,
        )

        # Prepend survey information before every native CLMBR token:
        #
        #   [SURVEY_SOFT_1 ... SURVEY_SOFT_K] [CLMBR_EHR_1 ... CLMBR_EHR_E]
        #
        # Because Mamba is causal, every EHR output can incorporate the survey
        # soft tokens that precede it.
        conditioned_inputs_embeds = torch.cat(
            [survey_soft_tokens, ehr_inputs_embeds],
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

        if (
            conditioned_inputs_embeds.shape[1]
            > self.max_context_length
        ):
            raise RuntimeError(
                "Survey soft tokens + EHR tokens exceed the Mamba context: "
                f"{conditioned_inputs_embeds.shape[1]} > "
                f"{self.max_context_length}."
            )

        # return_dict=False makes element 0 the complete token-level final
        # Mamba sequence [B, K + E, H]. This is all sequence positions, not
        # only the final patient's token.
        mamba_outputs = self.ehr_backbone(
            inputs_embeds=conditioned_inputs_embeds,
            attention_mask=conditioned_attention_mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=False,
        )
        mamba_token_outputs = mamba_outputs[0]

        if (
            mamba_token_outputs.ndim != 3
            or mamba_token_outputs.shape[:2]
            != conditioned_attention_mask.shape
        ):
            raise RuntimeError(
                "Expected full Mamba token outputs with shape [B, K + E, H], "
                f"got {tuple(mamba_token_outputs.shape)}."
            )

        return (
            mamba_token_outputs,
            conditioned_attention_mask,
        )

    def _attention_pool_survey_and_mamba_outputs(
        self,
        survey_hidden,
        survey_attention_mask,
        mamba_token_outputs,
        conditioned_attention_mask,
    ):
        """
        Match the previous ModernBERT fusion strategy: concatenate the raw
        survey encoder states with the complete conditioned EHR-model output
        sequence. The final valid Mamba token supplies only the query.
        """
        survey_valid_mask = survey_attention_mask.bool().clone()
        mamba_valid_mask = conditioned_attention_mask.bool()

        # Match the previous script: the raw survey CLS state is not a
        # key/value. Survey information still enters through every other raw
        # survey state and through all Mamba-encoded survey soft-token states.
        survey_valid_mask[:, 0] = False

        if not torch.all(mamba_valid_mask.any(dim=1)):
            raise RuntimeError(
                "At least one patient has no valid Mamba token output."
            )

        last_valid_indices = (
            mamba_valid_mask.long().sum(dim=1) - 1
        )
        batch_indices = torch.arange(
            mamba_token_outputs.shape[0],
            device=mamba_token_outputs.device,
        )

        pool_dtype = self.final_attention_pool.in_proj_weight.dtype

        query = mamba_token_outputs[
            batch_indices,
            last_valid_indices,
        ].unsqueeze(1).to(dtype=pool_dtype)

        joint_hidden = torch.cat(
            [
                survey_hidden.to(dtype=pool_dtype),
                mamba_token_outputs.to(dtype=pool_dtype),
            ],
            dim=1,
        )
        joint_valid_mask = torch.cat(
            [survey_valid_mask, mamba_valid_mask],
            dim=1,
        )

        if not torch.all(joint_valid_mask.any(dim=1)):
            raise RuntimeError(
                "At least one patient has no valid survey or Mamba state "
                "available for final attention pooling."
            )

        pooled, _ = self.final_attention_pool(
            query=query,
            key=joint_hidden,
            value=joint_hidden,
            key_padding_mask=~joint_valid_mask,
            need_weights=False,
        )

        # Do not residual-add the last-token query. The classifier receives
        # only the attention-weighted sum over the concatenated sequences.
        return self.final_pool_norm(
            pooled[:, 0, :].float()
        )

    def forward(
        self,
        ehr_input_ids,
        ehr_attention_mask,
        survey_input_ids,
        survey_attention_mask,
        labels=None,
    ):
        survey_hidden = self._forward_survey(
            survey_input_ids=survey_input_ids,
            survey_attention_mask=survey_attention_mask,
        )

        survey_soft_tokens = self._make_survey_soft_tokens(
            survey_hidden=survey_hidden,
            survey_attention_mask=survey_attention_mask,
        )

        (
            mamba_token_outputs,
            conditioned_attention_mask,
        ) = self._forward_ehr(
            ehr_input_ids=ehr_input_ids,
            ehr_attention_mask=ehr_attention_mask,
            survey_soft_tokens=survey_soft_tokens,
        )

        classifier_representation = (
            self._attention_pool_survey_and_mamba_outputs(
                survey_hidden=survey_hidden,
                survey_attention_mask=survey_attention_mask,
                mamba_token_outputs=mamba_token_outputs,
                conditioned_attention_mask=conditioned_attention_mask,
            )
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
    return {
        "ehr_input_ids": batch["ehr_input_ids"].to(
            device,
            non_blocking=True,
        ),
        "ehr_attention_mask": batch["ehr_attention_mask"].to(
            device,
            non_blocking=True,
        ),
        "survey_input_ids": batch["survey_input_ids"].to(
            device,
            non_blocking=True,
        ),
        "survey_attention_mask": batch["survey_attention_mask"].to(
            device,
            non_blocking=True,
        ),
        "labels": batch["labels"].to(
            device,
            non_blocking=True,
        ),
    }


def evaluate_model(model, loader, device):
    model.eval()

    losses = []
    logits_all = []
    labels_all = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(
                batch,
                device,
            )

            outputs = model(**batch)

            losses.append(
                float(outputs["loss"].item())
            )
            logits_all.append(
                outputs["logits"].float().cpu()
            )
            labels_all.append(
                batch["labels"].float().cpu()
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

    metrics = compute_binary_metrics(
        labels_all,
        logits_all,
    )
    metrics["loss"] = float(
        np.mean(losses)
    )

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

    # --------------------------------------------------------
    # Survey data
    # --------------------------------------------------------
    if rank == 0:
        print("Loading survey data...", flush=True)

    survey_df = pd.read_parquet(
        SURVEY_PATH,
        columns=["person_id", "llm_event_text"],
    )

    survey_df = survey_df.dropna(
        subset=["person_id"]
    ).copy()

    survey_df["person_id"] = (
        survey_df["person_id"].astype(int)
    )

    survey_df = survey_df.drop_duplicates(
        subset=["person_id"],
        keep="last",
    )

    survey_df["llm_event_text"] = (
        survey_df["llm_event_text"]
        .fillna("")
        .astype(str)
    )

    survey_subject_set = set(
        survey_df["person_id"].values
    )

    # --------------------------------------------------------
    # Cancer cohort
    # --------------------------------------------------------
    cancer_df = pd.read_parquet(
        CANCER_PATIENTS_PATH,
        columns=["person_id"],
    )

    cancer_subject_set = {
        int(x)
        for x in cancer_df["person_id"].dropna().values
    }

    # Every retained subject must have BOTH modalities.
    total_subjects = sorted(
        cancer_subject_set
        & meds_subject_set
        & survey_subject_set
    )

    # total_subjects = sorted(
    #     meds_subject_set
    #     & survey_subject_set
    # )

    if not total_subjects:
        raise RuntimeError(
            "No subjects remain after intersecting cancer subjects, MEDS, "
            "and survey_filt.parquet."
        )

    survey_df = survey_df[
        survey_df["person_id"].isin(total_subjects)
    ].copy()

    survey_text_by_subject = (
        survey_df
        .set_index("person_id")["llm_event_text"]
        .to_dict()
    )

    if rank == 0:
        print(
            "Cancer subjects with BOTH EHR and survey data: "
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
    entries_v9["s"] = entries_v9["s"].astype(int)

    positive_subjects = set(
        entries_v9["s"].values
    ) & set(total_subjects)

    prevalence = (
        len(positive_subjects) / len(total_subjects)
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

    labels = {
        int(row.s): float(np.sum(row.label) > 0)
        for row in labels_df.itertuples(index=False)
    }

    del entries_v9
    del labels_df
    del cancer_df
    del survey_df
    gc.collect()

    # --------------------------------------------------------
    # Split: 70% train / 15% validation / 15% test.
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
    # Native CLMBR + survey tokenizers
    # --------------------------------------------------------
    ehr_tokenizer = CLMBRTokenizer.from_pretrained(
        EHR_MODEL_NAME
    )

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

    model = SoftTokenConditionedMambaCLMBR(
        ehr_model_name=EHR_MODEL_NAME,
        survey_model_name=SURVEY_MODEL_NAME,
        num_soft_tokens=NUM_SURVEY_SOFT_TOKENS,
        max_ehr_tokens=MAX_EHR_TOKENS,
        max_context_length=MAMBA_MAX_CONTEXT_LENGTH,
        final_pool_num_heads=FINAL_POOL_NUM_HEADS,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        pos_weight=POS_WEIGHT,
        dropout=MLP_DROPOUT,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    )

    model.resize_survey_token_embeddings(
        survey_vocab_size=len(survey_tokenizer),
    )

    model.to(device)

    if rank == 0:
        ehr_trainable = sum(
            p.numel()
            for p in model.ehr_backbone.parameters()
            if p.requires_grad
        )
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
        ehr_num_layers = getattr(
            model.ehr_backbone.config,
            "num_hidden_layers",
            getattr(model.ehr_backbone.config, "n_layer", "unknown"),
        )

        print(
            f"Shared hidden size: {model.hidden_size}",
            flush=True,
        )
        print(
            "Native CLMBR EHR backbone: "
            f"{EHR_MODEL_NAME}",
            flush=True,
        )
        print(
            f"Mamba layers: {ehr_num_layers}",
            flush=True,
        )
        print(
            "Combined Mamba sequence budget: "
            f"{MAX_EHR_TOKENS + NUM_SURVEY_SOFT_TOKENS} "
            f"({MAX_EHR_TOKENS} EHR + "
            f"{NUM_SURVEY_SOFT_TOKENS} survey soft tokens; "
            f"context limit={MAMBA_MAX_CONTEXT_LENGTH})",
            flush=True,
        )
        print(
            f"Survey soft tokens: {model.num_soft_tokens}",
            flush=True,
        )
        print(
            "Soft-token insertion: prepended before all native CLMBR EHR tokens",
            flush=True,
        )
        print(
            "Mamba representation: every final token output is retained",
            flush=True,
        )
        print(
            "Final attention query: last valid Mamba token output",
            flush=True,
        )
        print(
            "Final attention keys/values: original non-CLS survey states + "
            "all valid Mamba token outputs",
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
        print(f"Max EHR tokens before soft-token insertion: {MAX_EHR_TOKENS}", flush=True)
        print(f"Max survey tokens: {MAX_SURVEY_TOKENS}", flush=True)
        print(
            "Backbones: native CLMBR Mamba + Clinical ModernBERT survey encoder",
            flush=True,
        )
        print(
            f"Gradient checkpointing: {USE_GRADIENT_CHECKPOINTING}",
            flush=True,
        )
        print(f"Training device: {device}", flush=True)
        print(
            f"EHR backbone trainable parameters: {ehr_trainable:,}",
            flush=True,
        )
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
            f"EHR Mamba LR: {EHR_MAMBA_LEARNING_RATE}",
            flush=True,
        )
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
    )

    val_dataset = EHRSurveyDataset(
        database,
        val_ids,
        survey_text_by_subject,
        labels,
    )

    test_dataset = EHRSurveyDataset(
        database,
        test_ids,
        survey_text_by_subject,
        labels,
    )

    collator = EHRSurveyCollator(
        ehr_tokenizer=ehr_tokenizer,
        survey_tokenizer=survey_tokenizer,
        max_ehr_length=MAX_EHR_TOKENS,
        keep_first_ehr_tokens=KEEP_FIRST_EHR_TOKENS,
        max_survey_length=MAX_SURVEY_TOKENS,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=DATALOADER_NUM_WORKERS,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=DATALOADER_NUM_WORKERS,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=DATALOADER_NUM_WORKERS,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # FINE-TUNE BOTH ENCODERS + SOFT-TOKEN FUSION
    # --------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    best_model_path = os.path.join(
        OUTPUT_DIR,
        "best_mamba_clmbr_joint_survey_ehr_attention_pool_bce.pt",
    )
    last_checkpoint_path = os.path.join(
        OUTPUT_DIR,
        "last_mamba_clmbr_joint_survey_ehr_attention_pool_bce_checkpoint.pt",
    )

    # Separate rates keep the CLMBR Mamba and the deeper survey
    # encoder independently tunable. The newly initialized soft-token adapter,
    # final attention pooler, and classifier use their own larger rates.
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.ehr_backbone.parameters(),
                "lr": EHR_MAMBA_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": model.survey_backbone.parameters(),
                "lr": SURVEY_BACKBONE_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": model.soft_token_parameters(),
                "lr": SOFT_TOKEN_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": model.pooling_parameters(),
                "lr": ATTENTION_POOL_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": model.classifier.parameters(),
                "lr": CLASSIFIER_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
        ],
        fused=torch.cuda.is_available(),
    )

    total_steps = len(train_loader) * NUM_EPOCHS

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

    best_pr_auc = -np.inf
    global_step = 0
    start_epoch = 1
    resume_validation_only = False
    resumed_train_loss = None

    if AUTO_RESUME and os.path.isfile(last_checkpoint_path):
        checkpoint = torch.load(
            last_checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        best_pr_auc = float(checkpoint["best_pr_auc"])
        global_step = int(checkpoint["global_step"])
        checkpoint_epoch = int(checkpoint["epoch"])
        checkpoint_phase = checkpoint["phase"]

        if checkpoint_phase == "before_validation":
            start_epoch = checkpoint_epoch
            resume_validation_only = True
            resumed_train_loss = float(checkpoint["train_loss"])
        elif checkpoint_phase == "epoch_complete":
            start_epoch = checkpoint_epoch + 1
        else:
            raise ValueError(
                "Unknown checkpoint phase: "
                f"{checkpoint_phase!r}"
            )

        print(
            f"Resumed training checkpoint from epoch {checkpoint_epoch} "
            f"({checkpoint_phase}); global_step={global_step}",
            flush=True,
        )

        del checkpoint

    def save_training_checkpoint(epoch, phase, train_loss):
        checkpoint_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": int(epoch),
            "phase": str(phase),
            "train_loss": float(train_loss),
            "global_step": int(global_step),
            "best_pr_auc": float(best_pr_auc),
        }

        temporary_path = last_checkpoint_path + ".tmp"
        torch.save(checkpoint_payload, temporary_path)
        os.replace(temporary_path, last_checkpoint_path)

    print(
        "\n========================================",
        flush=True,
    )
    print(
        "SURVEY SOFT-TOKEN CONDITIONING + NATIVE CLMBR MAMBA",
        flush=True,
    )
    print(
        "SURVEY + (PREPENDED SOFT TOKENS -> MAMBA EHR) -> JOINT ATTENTION POOL -> CLASSIFIER",
        flush=True,
    )
    print(
        "STANDARD WEIGHTED BINARY CROSS-ENTROPY OBJECTIVE",
        flush=True,
    )
    print(
        "========================================",
        flush=True,
    )

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        skip_training = resume_validation_only and epoch == start_epoch

        if skip_training:
            train_loss = resumed_train_loss
            print(
                f"Resuming epoch {epoch} at validation; "
                "the training phase was already checkpointed.",
                flush=True,
            )
        else:
            model.train()

            epoch_loss = 0.0
            n_batches = 0

            for batch_index, batch in enumerate(
                train_loader,
                start=1,
            ):
                optimizer.zero_grad(set_to_none=True)

                batch = move_batch_to_device(
                    batch,
                    device,
                )

                outputs = model(**batch)
                loss = outputs["loss"]

                loss.backward()

                optimizer.step()
                scheduler.step()

                epoch_loss += float(loss.detach().item())
                n_batches += 1
                global_step += 1

                if global_step == 1 or global_step % 50 == 0:
                    print(
                        {
                            "loss": round(
                                float(loss.detach().item()),
                                6,
                            ),
                            "ehr_lr": optimizer.param_groups[0]["lr"],
                            "survey_lr": optimizer.param_groups[1]["lr"],
                            "soft_token_lr": optimizer.param_groups[2]["lr"],
                            "attention_pool_lr": optimizer.param_groups[3]["lr"],
                            "classifier_lr": optimizer.param_groups[4]["lr"],
                            "epoch": round(
                                epoch - 1 + (
                                    batch_index / len(train_loader)
                                ),
                                4,
                            ),
                            "step": global_step,
                        },
                        flush=True,
                    )

                del outputs
                del loss
                del batch

            train_loss = epoch_loss / max(n_batches, 1)

            # Save before validation so a validation-time interruption does
            # not force the full training epoch to run again.
            save_training_checkpoint(
                epoch=epoch,
                phase="before_validation",
                train_loss=train_loss,
            )

        resume_validation_only = False
        resumed_train_loss = None

        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            device=device,
        )

        print(
            f"Epoch {epoch}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_roc_auc={val_metrics['roc_auc']:.6f} | "
            f"val_pr_auc={val_metrics['pr_auc']:.6f}",
            flush=True,
        )

        if val_metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["pr_auc"]

            torch.save(
                model.state_dict(),
                best_model_path,
            )

            print(
                f"Saved best full fine-tuned model: {best_model_path}",
                flush=True,
            )

        save_training_checkpoint(
            epoch=epoch,
            phase="epoch_complete",
            train_loss=train_loss,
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
        "\nFINAL TEST METRICS",
        flush=True,
    )
    print(
        test_metrics,
        flush=True,
    )
    print(
        f"Best validation PR-AUC: {best_pr_auc:.6f}",
        flush=True,
    )

    ehr_tokenizer.save_pretrained(
        os.path.join(OUTPUT_DIR, "ehr_tokenizer")
    )
    survey_tokenizer.save_pretrained(
        os.path.join(OUTPUT_DIR, "survey_tokenizer")
    )

    # Save the best modality-specific fine-tuned backbones separately.
    model.ehr_backbone.save_pretrained(
        os.path.join(OUTPUT_DIR, "ehr_backbone"),
        safe_serialization=True,
    )
    model.survey_backbone.save_pretrained(
        os.path.join(OUTPUT_DIR, "survey_backbone"),
        safe_serialization=True,
    )

    torch.save(
        {
            "classifier_state_dict": model.classifier.state_dict(),
            "soft_token_projection_state_dict": model.soft_token_projection.state_dict(),
            "soft_token_norm_state_dict": model.soft_token_norm.state_dict(),
            "survey_soft_queries": model.survey_soft_queries.detach().cpu(),
            "final_attention_pool_state_dict": model.final_attention_pool.state_dict(),
            "final_pool_norm_state_dict": model.final_pool_norm.state_dict(),
            "representation": "attention_pool_over_raw_survey_and_conditioned_mamba_sequences",
            "final_pool_query_source": "last_valid_mamba_token_output",
            "final_pool_key_value_source": "raw_non_cls_survey_states_plus_all_valid_mamba_outputs",
            "hidden_size_per_branch": model.hidden_size,
            "num_survey_soft_tokens": model.num_soft_tokens,
            "survey_soft_token_location": "prepended_before_native_clmbr_ehr_tokens",
            "final_pool_num_heads": FINAL_POOL_NUM_HEADS,
            "all_valid_mamba_outputs_in_final_pool": True,
            "raw_survey_states_in_final_pool": True,
            "exclude_raw_survey_cls_from_final_pool": True,
            "classifier_input_dim": model.classifier_input_dim,
            "mlp_hidden_dim": MLP_HIDDEN_DIM,
            "ehr_model_name": EHR_MODEL_NAME,
            "survey_model_name": SURVEY_MODEL_NAME,
            "max_ehr_tokens": MAX_EHR_TOKENS,
            "mamba_max_context_length": MAMBA_MAX_CONTEXT_LENGTH,
            "max_survey_tokens": MAX_SURVEY_TOKENS,
            "two_separate_backbones": True,
            "ehr_mamba_learning_rate": EHR_MAMBA_LEARNING_RATE,
            "survey_backbone_learning_rate": SURVEY_BACKBONE_LEARNING_RATE,
            "soft_token_learning_rate": SOFT_TOKEN_LEARNING_RATE,
            "attention_pool_learning_rate": ATTENTION_POOL_LEARNING_RATE,
            "classifier_learning_rate": CLASSIFIER_LEARNING_RATE,
            "training_objective": "weighted_binary_cross_entropy_with_logits",
            "pos_weight": POS_WEIGHT,
            "gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
            "best_val_pr_auc": float(best_pr_auc),
        },
        os.path.join(
            OUTPUT_DIR,
            "mamba_clmbr_joint_survey_ehr_attention_pool_bce_artifact.pt",
        ),
    )

    print(
        "Saved the CLMBR Mamba backbone, survey encoder, tokenizers, "
        "soft-token adapter, final attention pooler, and classifier to "
        f"{OUTPUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
