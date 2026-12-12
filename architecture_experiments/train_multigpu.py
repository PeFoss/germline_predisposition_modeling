import os
import gc
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

torch.set_float32_matmul_precision("high")

# Let PyTorch choose the best SDPA backend
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

import meds_reader
import femr

from hf_ehr.config import Event
from hf_ehr.data.tokenization import CLMBRTokenizer

from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from model_classes import GermLinePredModel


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

SURVEY_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "survey_data/survey_filt.parquet"
)

CANCER_PATIENTS_PATH = (
    "/home/jupyter/workspace/data_bucket/"
    "survey_data/cancer_subjects.parquet"
)

OUTPUT_DIR = "/home/jupyter/saved_model"

EHR_MODEL_NAME = (
    "StanfordShahLab/mamba-tiny-4096-clmbr"
)

SURVEY_MODEL_NAME = (
    "Simonlee711/Clinical_ModernBERT"
)

NUM_GENES = 73

XAI_LAYERS = [23]

MIN_EHR_TOKENS = 10


# ============================================================
# MEDS -> HF EVENTS
# ============================================================

def meds_subject_to_hf_events(subject):

    patient_events = []

    demographic_code_map = {
        # Gender
        "PPI/GenderIdentity_Woman": "Gender/F",
        "PPI/GenderIdentity_Man": "Gender/M",

        # Race
        "PPI/WhatRaceEthnicity_Asian": "Race/2",
        "PPI/WhatRaceEthnicity_Black": "Race/3",
        "PPI/WhatRaceEthnicity_White": "Race/5",
    }

    allowed_tables = {
        "condition",
        "measurement",
        "procedure",
        'person'
    }

    for meds_event in subject.events:
        properties = dict(meds_event)

        original_code = str(meds_event.code)
        table = properties.get("table")

        # Keep explicit demographics OR events from the 3 desired tables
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
# DATASET
# ============================================================

class PatientEHRSurveyDataset(
    Dataset
):

    def __init__(
        self,
        meds_database,
        subject_ids,
        survey_data,
        labels_by_subject,
    ):

        self.meds_database = (
            meds_database
        )

        self.subject_ids = [
            int(x)
            for x in subject_ids
        ]

        self.survey_data = (
            survey_data
        )

        self.labels_by_subject = (
            labels_by_subject
        )

    def __len__(self):

        return len(
            self.subject_ids
        )

    def __getitem__(
        self,
        index,
    ):

        subject_id = (
            self.subject_ids[
                index
            ]
        )

        subject = (
            self.meds_database[
                subject_id
            ]
        )

        ehr_events = (
            meds_subject_to_hf_events(
                subject
            )
        )

        survey_text = (
            self.survey_data.get(
                subject_id,
                "No survey",
            )
        )

        label = (
            self.labels_by_subject[
                subject_id
            ]
        )

        return {
            "ehr_events":
                ehr_events,

            "survey_text":
                survey_text,

            "label":
                label,
        }


# ============================================================
# COLLATOR
# ============================================================

@dataclass
class PatientBatchCollator:

    ehr_tokenizer: object
    survey_tokenizer: object
    max_ehr_tokens: int | None = None

    def __call__(
        self,
        features,
    ):

        # ====================================================
        # EHR
        # ====================================================

        ehr_sequences = []

        for feature in features:

            tokenizer_kwargs = {
                "add_special_tokens": True,
                "return_tensors": "pt",
            }

            encoded = self.ehr_tokenizer(
                [
                    feature[
                        "ehr_events"
                    ]
                ],
                **tokenizer_kwargs,
            )

            ids = (
                encoded[
                    "input_ids"
                ].squeeze(0)
            )

            # Keep early-life/demographic context while prioritizing
            # the most recent EHR history when truncation is required.
            if (
                self.max_ehr_tokens is not None
                and len(ids) > self.max_ehr_tokens
            ):
                keep_first = min(
                    200,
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

            ehr_sequences.append(
                ids
            )

        ehr_pad_token_id = getattr(
            self.ehr_tokenizer,
            "pad_token_id",
            None,
        )

        if ehr_pad_token_id is None:
            ehr_pad_token_id = 0

        ehr_input_ids = (
            pad_sequence(
                ehr_sequences,
                batch_first=True,
                padding_value=
                    ehr_pad_token_id,
            )
        )

        ehr_lengths = (
            torch.tensor(
                [
                    len(sequence)
                    for sequence
                    in ehr_sequences
                ],
                dtype=torch.long,
            )
        )

        max_ehr_length = (
            ehr_input_ids.shape[1]
        )

        ehr_attention_mask = (
            (
                torch.arange(
                    max_ehr_length
                ).unsqueeze(0)
                <
                ehr_lengths.unsqueeze(
                    1
                )
            )
            .long()
        )

        # ====================================================
        # SURVEY
        # ====================================================

        survey_texts = [
            feature[
                "survey_text"
            ]
            for feature
            in features
        ]

        survey_batch = (
            self.survey_tokenizer(
                survey_texts,
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            )
        )


        # ====================================================
        # LABELS
        # ====================================================

        labels = torch.stack(
            [
                torch.as_tensor(
                    feature[
                        "label"
                    ],
                    dtype=
                        torch.float32,
                )
                for feature
                in features
            ]
        )

        return {
            "ehr_input_ids":
                ehr_input_ids,

            "ehr_attention_mask":
                ehr_attention_mask,

            "survey_input_ids":
                survey_batch[
                    "input_ids"
                ],

            "survey_attention_mask":
                survey_batch[
                    "attention_mask"
                ],

            "labels":
                labels,
        }

# ============================================================
# LABEL PARSING
# ============================================================

def to_float32_array(x):

    if isinstance(
        x,
        np.ndarray,
    ):

        return x.astype(
            np.float32
        )

    if isinstance(
        x,
        (list, tuple),
    ):

        return np.asarray(
            x,
            dtype=np.float32,
        )

    if isinstance(
        x,
        str,
    ):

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

        cleaned = (
            x.strip("[]")
        )

        return np.fromstring(
            cleaned.replace(
                ",",
                " ",
            ),
            sep=" ",
            dtype=np.float32,
        )

    return np.asarray(
        x,
        dtype=np.float32,
    )


def make_label(x):

    if x is None:

        return np.zeros(
            NUM_GENES,
            dtype=np.float32,
        )

    if (
        isinstance(
            x,
            (float, np.floating),
        )
        and np.isnan(x)
    ):

        return np.zeros(
            NUM_GENES,
            dtype=np.float32,
        )

    label = (
        to_float32_array(x)
    )

    if label.size == 0:

        return np.zeros(
            NUM_GENES,
            dtype=np.float32,
        )

    label = label.reshape(-1)

    if (
        label.shape[0]
        != NUM_GENES
    ):

        raise ValueError(
            f"Expected {NUM_GENES} "
            "gene labels, got "
            f"{label.shape[0]}."
        )

    return label.astype(
        np.float32
    )


# ============================================================
# METRICS
# ============================================================

def compute_metrics(eval_pred):

    predictions = eval_pred.predictions
    labels = np.asarray(eval_pred.label_ids)

    # Hugging Face may return additional model outputs
    if isinstance(predictions, (tuple, list)):
        logits = predictions[0]
    else:
        logits = predictions

    logits = np.asarray(logits)

    # Ensure logits are [N, outputs]
    if logits.ndim == 1:
        logits = logits[:, None]

    # ========================================================
    # OVERALL
    # ========================================================

    overall_labels = (
        labels if labels.ndim == 1
        else labels[:, 0]
    )

    overall_logits = logits[:, 0]

    if np.unique(overall_labels).size == 2:
        overall_roc_auc = roc_auc_score(
            overall_labels,
            overall_logits,
        )
    else:
        overall_roc_auc = np.nan

    if np.any(overall_labels == 1):
        overall_pr_auc = average_precision_score(
            overall_labels,
            overall_logits,
        )
    else:
        overall_pr_auc = np.nan

    metrics = {
        "overall_roc_auc": overall_roc_auc,
        "overall_pr_auc": overall_pr_auc,
    }

    # ========================================================
    # GENES — only if model actually predicts them
    # ========================================================

    if logits.shape[1] > 1:

        gene_labels = labels[:, 1:]
        gene_logits = logits[:, 1:]

        gene_roc_aucs = []
        gene_pr_aucs = []

        for i in range(gene_logits.shape[1]):

            y_true = gene_labels[:, i]
            y_score = gene_logits[:, i]

            if np.unique(y_true).size == 2:
                gene_roc_aucs.append(
                    roc_auc_score(
                        y_true,
                        y_score,
                    )
                )

            if np.any(y_true == 1):
                gene_pr_aucs.append(
                    average_precision_score(
                        y_true,
                        y_score,
                    )
                )

        metrics["gene_macro_roc_auc"] = (
            float(np.mean(gene_roc_aucs))
            if gene_roc_aucs
            else np.nan
        )

        metrics["gene_macro_pr_auc"] = (
            float(np.mean(gene_pr_aucs))
            if gene_pr_aucs
            else np.nan
        )

    return metrics

# ============================================================
# MODEL / TOKENIZER LOADING + LORA
# ============================================================

def load_models_and_tokenizers():

    # ========================================================
    # EHR MODEL
    # ========================================================

    model = (
        AutoModelForCausalLM
        .from_pretrained(
            EHR_MODEL_NAME,
            trust_remote_code=True,
        )
    )

    tokenizer = (
        CLMBRTokenizer
        .from_pretrained(
            EHR_MODEL_NAME
        )
    )

    # ========================================================
    # SURVEY MODEL
    # ========================================================


    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    
    tokenizer_surv = (
        AutoTokenizer.from_pretrained(
            SURVEY_MODEL_NAME,
        )
    )

    # Truncate long survey sequences from the left so the
    # most recent/rightmost survey tokens are preserved.
    tokenizer_surv.truncation_side = "right"

    model_surv = AutoModel.from_pretrained(
        SURVEY_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        # quantization_config=bnb_config,
    )
    
    # model_surv.gradient_checkpointing_enable(
    #     gradient_checkpointing_kwargs={
    #         "use_reentrant": False
    #     }
    # )

    # ========================================================
    # EHR LORA
    # ========================================================

    ehr_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "in_proj",
            'out_proj',
            'x_proj',
            'dt_proj',
        ],
        
        # Fully fine-tune the actual Mamba convolution
        modules_to_save=[
            "conv1d",
            'norm',
            'norm_f'
        ],

        lora_dropout=0.05,
        bias="none",
    )

    # model = get_peft_model(
    #     model,
    #     ehr_config,
    # )

    # ========================================================
    # SURVEY LORA
    # ========================================================

    survey_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "dense",
            "query",
            "key",
            "value",
        ],

        modules_to_save=[
            "layernorm",
            'LayerNorm'
        ],

        lora_dropout=0.05,
        bias="none",
    )

    # model_surv = (
    #     get_peft_model(
    #         model_surv,
    #         survey_config,
    #     )
    # )

    return (
        model_surv,
        model,
        tokenizer,
        tokenizer_surv,
    )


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

    # ========================================================
    # MEDS DATABASE
    # ========================================================

    if rank == 0:

        print(
            f"FEMR version: "
            f"{femr.__version__}",
            flush=True,
        )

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

    # ========================================================
    # GENETIC LABEL DATA
    # ========================================================

    entries_v9 = (
        pd.read_csv(
            ENTRIES_PATH,
            usecols=[
                "s",
                "label",
            ],
        )
    )

    if rank == 0:

        print(
            "Loaded entries: "
            f"{len(entries_v9):,}",
            flush=True,
        )

    # ========================================================
    # SURVEY DATA
    # ========================================================

    survey_df = pd.read_parquet(
        SURVEY_PATH,
        columns=[
            "person_id",
            "llm_event_text",
        ],
    )

    survey_data = (
        survey_df
        .set_index("person_id")[
            "llm_event_text"
        ]
        .fillna("")
        .to_dict()
    )

    cancer_patients = pd.read_parquet(CANCER_PATIENTS_PATH)
    cancer_subjects = cancer_patients.person_id

    if rank == 0:

        print(
            "Loaded survey data: "
            f"{len(survey_data):,}",
            flush=True,
        )

    # ========================================================
    # MEDS SUBJECT IDS
    # ========================================================

    subject_ids = list(
        database
    )

    if rank == 0:

        print(
            "Loaded MEDS IDs: "
            f"{len(subject_ids):,}",
            flush=True,
        )

    # ========================================================
    # EHR + SURVEY INTERSECTION
    #
    # sorted() is intentional:
    # every DDP rank must generate the same ordered cohort.
    # ========================================================

    survey_subject_set = {
        int(x)
        for x
        in survey_data.keys()
    }

    meds_subject_set = {
        int(x)
        for x
        in subject_ids
    }

    cancer_subject_set = {
        int(x)
        for x
        in cancer_subjects
    }

    total_subjects = sorted(
        cancer_subject_set
        &
        meds_subject_set
    )

    pos_patients = len(set(entries_v9.s.values) & set(total_subjects)) / len(total_subjects)

    print("Positive prevalence = ", pos_patients)

    # positive_ids = sorted(set(total_subjects) & set(entries_v9["s"].astype(int)))
    # negative_ids = sorted(set(total_subjects) - set(positive_ids))
    # total_subjects = sorted(positive_ids + np.random.default_rng(42).choice(negative_ids, len(positive_ids), replace=False).tolist())

    # ========================================================
    # DROP SUBJECTS WITH < MIN_EHR_TOKENS EHR TOKENS
    #
    # Use the same filtered EHR events and the same CLMBR
    # tokenizer used during training, so this threshold is on
    # actual model input tokens rather than raw MEDS events.
    # ========================================================

    ehr_length_tokenizer = (
        CLMBRTokenizer
        .from_pretrained(
            EHR_MODEL_NAME
        )
    )

    n_before_token_filter = len(
        total_subjects
    )

    # filtered_subjects = []

    # for i, subject_id in enumerate(
    #     total_subjects,
    #     start=1,
    # ):

    #     subject = (
    #         database[
    #             subject_id
    #         ]
    #     )

    #     ehr_events = (
    #         meds_subject_to_hf_events(
    #             subject
    #         )
    #     )

    #     encoded = (
    #         ehr_length_tokenizer(
    #             [
    #                 ehr_events
    #             ],
    #             add_special_tokens=True,
    #             return_tensors="pt",
    #         )
    #     )

    #     n_ehr_tokens = int(
    #         encoded[
    #             "input_ids"
    #         ].shape[1]
    #     )

    #     if n_ehr_tokens >= MIN_EHR_TOKENS:

    #         filtered_subjects.append(
    #             subject_id
    #         )

    #     if (
    #         rank == 0
    #         and i % 1000 == 0
    #     ):

    #         print(
    #             "Checked EHR token lengths: "
    #             f"{i:,}/"
    #             f"{n_before_token_filter:,}",
    #             flush=True,
    #         )

    # total_subjects = (
    #     filtered_subjects
    # )

    # del filtered_subjects
    del ehr_length_tokenizer

    gc.collect()

    if rank == 0:

        print(
            "Dropped subjects with < "
            f"{MIN_EHR_TOKENS} EHR tokens: "
            f"{n_before_token_filter - len(total_subjects):,}",
            flush=True,
        )

        print(
            "Subjects remaining after EHR token filter: "
            f"{len(total_subjects):,}",
            flush=True,
        )

    if rank == 0:

        print(
            "Subjects with EHR + survey: "
            f"{len(total_subjects):,}",
            flush=True,
        )

    # ========================================================
    # SPLIT
    # ========================================================

    (
        train_ids,
        temp_ids,
    ) = train_test_split(
        total_subjects,
        test_size=0.3,
        random_state=97,
    )

    (
        test_ids,
        val_ids,
    ) = train_test_split(
        temp_ids,
        test_size=0.5,
        random_state=87,
    )

    if rank == 0:

        print(
            f"Train: {len(train_ids):,} | "
            f"Val: {len(val_ids):,} | "
            f"Test: {len(test_ids):,}",
            flush=True,
        )

    # ========================================================
    # LABELS
    #
    # Build labels only for actual EHR+survey subjects.
    # ========================================================

    labels_df = (
        pd.DataFrame(
            {
                "s":
                    total_subjects
            }
        )
        .merge(
            entries_v9,
            how="left",
            on="s",
        )
    )

    labels_df[
        "label"
    ] = (
        labels_df[
            "label"
        ].apply(
            make_label
        )
    )

    labels = (
        labels_df
        .set_index("s")[
            "label"
        ]
        .to_dict()
    )

    for (
        key,
        label,
    ) in labels.items():

        overall = int(
            np.sum(label)
            > 0
        )

        labels[
            key
        ] = (
            np.insert(
                label,
                0,
                overall,
            )
            .astype(
                np.float32
            )
        )

    if rank == 0:

        print(
            "Built labels: "
            f"{len(labels):,}",
            flush=True,
        )

    # ========================================================
    # FREE STARTUP OBJECTS
    # ========================================================

    del entries_v9
    del labels_df
    del survey_df
    del subject_ids
    del survey_subject_set
    del meds_subject_set
    del cancer_subject_set

    gc.collect()

    # ========================================================
    # DATASETS
    # ========================================================

    train_dataset = (
        PatientEHRSurveyDataset(
            database,
            train_ids,
            survey_data,
            labels,
        )
    )

    val_dataset = (
        PatientEHRSurveyDataset(
            database,
            val_ids,
            survey_data,
            labels,
        )
    )

    test_dataset = (
        PatientEHRSurveyDataset(
            database,
            test_ids,
            survey_data,
            labels,
        )
    )

    # ========================================================
    # MODELS
    # ========================================================

    if rank == 0:

        print(
            "Loading models/tokenizers...",
            flush=True,
        )

    (
        model_surv,
        model,
        tokenizer,
        tokenizer_surv,
    ) = (
        load_models_and_tokenizers()
    )

    if rank == 0:

        print(
            "Loaded models/tokenizers",
            flush=True,
        )

    # ========================================================
    # FULL MODEL
    # ========================================================

    num_selected_layers = len(
        XAI_LAYERS
    )

    pos_weight = np.full(
        NUM_GENES,
        1500,
        dtype=np.float32,
    )

    pos_weight = np.insert(
        pos_weight,
        0,
        14,
    )

    model_pipeline = (
        GermLinePredModel(
            model_surv,
            model,
            XAI_LAYERS,
            num_selected_layers,
            NUM_GENES,
            gene_embedding_dim=32,
            attn_heads=8,
            dropout=0.1,
            pos_weight=list(
                pos_weight
            ),
            predict_genes=False,
            survey_only=False,
        )
    )

    # ========================================================
    # COLLATOR
    # ========================================================

    collator = (
        PatientBatchCollator(
            ehr_tokenizer=
                tokenizer,

            survey_tokenizer=
                tokenizer_surv,

            max_ehr_tokens=2048,
        )
    )

    # ========================================================
    # TRAINING ARGUMENTS
    # ========================================================

    training_config = (
        TrainingArguments(

            save_safetensors=False,

            output_dir=
                OUTPUT_DIR,

            num_train_epochs=
                20,

            learning_rate=
                7e-4,

            lr_scheduler_type=
                "cosine",

            max_grad_norm=0.0,

            # warmup_steps=
            #     200,

            # num_stable_steps=
            #     1000,

            # num_decay_steps=
            #     2000,

            optim=
                "adamw_torch_fused",

            fp16=False,
            bf16=True,
            tf32=True,

            # ================================================
            # PER GPU UNDER DDP
            # ================================================

            per_device_train_batch_size=
                6,
            
            per_device_eval_batch_size=
                6,

            # ================================================
            # REQUIRED BECAUSE TOKENIZATION HAPPENS
            # IN THE CUSTOM COLLATOR.
            # ================================================

            remove_unused_columns=
                False,

            # ================================================
            # KEEP 0 FOR NOW TO AVOID EXTRA PROCESSES
            # DUPLICATING DATASET STATE.
            # ================================================        
            dataloader_num_workers=
                2,
            
            dataloader_prefetch_factor=
                2,
            
            dataloader_persistent_workers=
                True,
            
            dataloader_pin_memory=
                True,

            # ================================================
            # VERBOSE PROGRESS
            # ================================================

            disable_tqdm=
                False,

            logging_strategy=
                "steps",

            logging_steps=
                50,

            logging_first_step=
                True,

            # ================================================
            # EVAL / CHECKPOINTING
            #
            # These match because
            # load_best_model_at_end=True.
            # ================================================

            eval_strategy=
                "epoch",

            save_strategy=
                "epoch",

            load_best_model_at_end=
                True,

            metric_for_best_model=
                "overall_pr_auc",

            greater_is_better=
                True,

            # ================================================
            # SPEEDUP ARGS
            # ================================================
        
            # Your DDP warning showed all params are used
            ddp_find_unused_parameters=True,
        
            # Optional: periodically release cached blocks
            torch_empty_cache_steps=50,


            # ================================================
            # MLFLOW ONLY
            # ================================================

            report_to=
                "mlflow",

            run_name=
                "germline_multigpu_v1",

            # ================================================
            # OTHER
            # ================================================

            seed=
                42,

            torch_compile=
                False,
        )
    )

    # ========================================================
    # TRAINER
    # ========================================================

    trainer = Trainer(
        model=model_pipeline,
        args=training_config,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    
    if rank == 0:
        print(
            "Starting Trainer.train()",
            flush=True,
        )
    
    trainer.train(
        ignore_keys_for_eval=[
            "overall_loss",
            "gene_loss",
        ]
    )
    
    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
        ignore_keys=[
            "overall_loss",
            "gene_loss",
        ],
    )
    
    if rank == 0:
        print(
            test_metrics,
            flush=True,
        )

if __name__ == "__main__":
    main()
