"""Data paths and shared hyperparameters for the experiment suite."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    meds_database: str = os.environ.get(
        "MEDS_DATABASE_PATH", "/home/jupyter/workspace/data_bucket/MEDS_DATA/MEDS_cohort_reader"
    )
    survey_path: str = os.environ.get(
        "SURVEY_PATH", "/home/jupyter/workspace/data_bucket/survey_data/survey_filt.parquet"
    )
    entries_path: str = os.environ.get(
        "ENTRIES_PATH", "/home/jupyter/workspace/data_bucket/v9_gen_data/entries_table_filt_v9.csv"
    )
    cancer_path: str = os.environ.get(
        "CANCER_PATIENTS_PATH",
        "/home/jupyter/workspace/data_bucket/survey_data/cancer_subjects_v9.parquet",
    )
    medrep_dir: str = os.environ.get("MEDREP_DIR", "/home/jupyter/workspace/data_bucket/MedRep")
    output_dir: str = os.environ.get(
        "OUTPUT_DIR", "/home/jupyter/germline_ablation_18_models_conditions_drugs_baseline"
    )
    survey_model: str = "Simonlee711/Clinical_ModernBERT"
    ehr_model: str = "google/bert_uncased_L-2_H-768_A-12"
    epochs: int = 25
    frozen_epochs: int = 5
    train_batch_size: int = 32 #32
    eval_batch_size: int = 32 #32
    workers: int = 2
    seed: int = 46
    cancer_split_seed: int = 76
    non_cancer_split_seed: int = 79
    max_events: int = 1024
    max_ehr_tokens: int = 1024
    max_survey_tokens: int = 2048
    num_soft_tokens: int = 128
    pool_heads: int = 12
    mlp_hidden: int = 1024
    dropout: float = 0.4 #0.4
    pos_weight: float = 50.0 #50.0
    backbone_lr: float = 3e-5 #3
    head_lr: float = 3e-4 #3
    stage2_head_lr_scale: float = 0.1
    weight_decay: float = 0.01
    gradient_checkpointing: bool = False
    log_every: int = 500

    def medrep_paths(self):
        vocab = os.environ.get(
            "OMOP_VOCAB_DIR",
            os.path.join(
                self.medrep_dir,
                "vocabulary_download_v5_{21bf8e1b-0d7d-4ca1-8dc3-dcda1e509342}_1786553102815",
            ),
        )
        return {
            "concept_path": os.environ.get("OMOP_CONCEPT_PATH", os.path.join(vocab, "CONCEPT.csv")),
            "index_path": os.environ.get(
                "MEDREP_INDEX_PATH", os.path.join(self.medrep_dir, "concept_idx.csv")
            ),
            "embeddings_path": os.environ.get(
                "MEDREP_EMBEDDINGS_PATH",
                os.path.join(self.medrep_dir, "concept_representation_medrep.npy"),
            ),
            "cache_path": os.environ.get(
                "MEDREP_LOOKUP_CACHE_PATH",
                os.path.join(
                    self.medrep_dir, "omop_source_code_to_medrep_row_singlecol_idx.parquet"
                ),
            ),
        }
