"""Small real BERT/ModernBERT checkpoints and synthetic longitudinal MEDS records."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    AutoModel,
    BertConfig,
    BertModel,
    BertTokenizerFast,
    ModernBertConfig,
    ModernBertModel,
)
from germline_ablation.config import Settings, build_experiments
from germline_ablation.config.constants import GENE_NAMES, MEDREP_TOKEN, VISIT_END_TOKEN
from germline_ablation.data.cohort import load_cohort
from germline_ablation.models.classifier import GermlineClassifier
from germline_ablation.models.checkpoints import save_checkpoint
from germline_ablation.utils.serialization import write_json


class Event(dict):
    def __init__(self, code, date, table, **kw):
        super().__init__(table=table, **kw)
        self.code = code
        self.time = datetime.fromisoformat(date) if date else None


class Database:
    def __init__(self, ids):
        self.subjects = {}
        for subject in ids:
            events = [
                Event("MEDS_BIRTH", "1980-01-01", "person"),
                Event("ICD10CM/C00", "2019-12-01", "condition", visit_id=1),
            ]
            if subject % 2 == 0:
                events.extend(
                    [
                        Event("RxNorm/med", "2019-12-02", "drug_exposure", visit_id=2),
                        Event("RxNorm/med", "2019-12-03", "drug_exposure", visit_id=3),
                    ]
                )
            if subject % 3 == 0:
                events.append(Event("ICD10CM/C02", "2019-12-04", "condition", visit_id=4))
            events.append(Event("ICD10CM/C01", "2020-01-02", "condition", visit_id=5))
            if subject % 5 == 0:
                events.append(Event("ICD10CM/C03", None, "condition", visit_id=6))
            events.extend(
                [
                    Event("LOINC/test", "2019-12-05", "measurement", visit_id=7),
                    Event("CPT4/proc", "2019-12-05", "procedure", visit_id=8),
                ]
            )
            self.subjects[subject] = SimpleNamespace(events=events)

    def __iter__(self):
        return iter(self.subjects)

    def __getitem__(self, subject):
        return self.subjects[subject]

    def close(self):
        pass


def make_tokenizer():
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "family",
        "health",
        "good",
        "no",
        "task",
        "predict",
        "whether",
        "this",
        "patient",
        "has",
        "a",
        "germline",
        "genetic",
        "predisposition",
        "demographic",
        "and",
        "person",
        "table",
        "information",
        "is",
        "listed",
        "first",
        "history",
        "organized",
        "chronologically",
        "by",
        "visit",
        "each",
        "begins",
        "with",
        "its",
        "date",
        "followed",
        "medical",
        "concept",
        "tokens",
        "of",
        "birth",
        "1980",
        "2019",
        "2020",
        "12",
        "01",
        "02",
        "03",
        "04",
        "05",
        ":",
        ".",
        "-",
    ]
    vocab = {word: i for i, word in enumerate(words)}
    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = BertTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    tokenizer.add_special_tokens({"additional_special_tokens": [MEDREP_TOKEN, VISIT_END_TOKEN]})
    return tokenizer


def tiny_backbone(name, dtype, config=None):
    if config is not None:
        return AutoModel.from_config(config).to(dtype=dtype)
    common = dict(
        vocab_size=len(make_tokenizer()),
        hidden_size=768,
        num_hidden_layers=1,
        num_attention_heads=12,
        intermediate_size=32,
        max_position_embeddings=128,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        bos_token_id=2,
        eos_token_id=3,
    )
    if "ModernBERT" in name:
        return ModernBertModel(ModernBertConfig(**common, reference_compile=False)).to(dtype=dtype)
    return BertModel(BertConfig(**common)).to(dtype=dtype)


class Fixture:
    def __init__(self, path):
        self.path = Path(path)
        data = self.path / "data"
        data.mkdir()
        (data / "meds").mkdir()
        (data / "medrep").mkdir()
        ids = list(range(1, 121))
        self.database = Database(ids)
        entries = []
        for subject in ids:
            vector = np.zeros(len(GENE_NAMES), dtype=float)
            if subject % 2 == 0:
                vector[0] = 1
            entries.append(
                {
                    "s": subject,
                    "gene_symbols": "MUTYH" if vector.sum() else "",
                    "label": str(vector.tolist()),
                }
            )
        pd.DataFrame(entries).to_csv(data / "entries.csv", index=False)
        pd.DataFrame(
            {
                "person_id": ids,
                "llm_event_text": [
                    "good family health" if subject % 2 else "no family health" for subject in ids
                ],
            }
        ).to_parquet(data / "surveys.parquet")
        pd.DataFrame(
            {"person_id": ids[:60], "condition_start_date": ["2020-01-02"] * 60}
        ).to_parquet(data / "cancer.parquet")
        codes = [
            ("ICD10CM", "C00", "Common condition"),
            ("RxNorm", "med", "Medication beta"),
            ("ICD10CM", "C01", "First malignancy diagnosis"),
            ("ICD10CM", "C02", "Condition gamma"),
            ("ICD10CM", "C03", "Undated condition"),
            ("LOINC", "test", "Test measurement"),
            ("CPT4", "proc", "Procedure"),
        ]
        pd.DataFrame(
            [
                {
                    "concept_id": 100 + i,
                    "vocabulary_id": v,
                    "concept_code": c,
                    "concept_name": name,
                    "domain_id": "Drug" if v == "RxNorm" else "Condition",
                }
                for i, (v, c, name) in enumerate(codes)
            ]
        ).to_csv(data / "CONCEPT.csv", sep="\t", index=False)
        pd.DataFrame({"concept_id": [f"{100+i}_0" for i in range(len(codes))]}).to_csv(
            data / "index.csv", index=False
        )
        np.save(
            data / "vectors.npy",
            np.random.default_rng(2).normal(0, 0.02, (len(codes), 768)).astype(np.float32),
        )
        self.env = {
            "OMOP_CONCEPT_PATH": str(data / "CONCEPT.csv"),
            "MEDREP_INDEX_PATH": str(data / "index.csv"),
            "MEDREP_EMBEDDINGS_PATH": str(data / "vectors.npy"),
            "MEDREP_LOOKUP_CACHE_PATH": str(data / "lookup.parquet"),
        }
        self.cfg = Settings(
            meds_database=str(data / "meds"),
            survey_path=str(data / "surveys.parquet"),
            entries_path=str(data / "entries.csv"),
            cancer_path=str(data / "cancer.parquet"),
            medrep_dir=str(data / "medrep"),
            output_dir=str(self.path / "trained"),
            max_ehr_tokens=128,
            max_survey_tokens=16,
            num_soft_tokens=2,
            mlp_hidden=16,
            dropout=0.0,
            workers=0,
        )
        self.root = Path(self.cfg.output_dir)
        self.root.mkdir()
        with patch.dict("os.environ", self.env):
            self.cohort = load_cohort(self.cfg, self.database, self.root)
        self.tokenizers = {"ehr": make_tokenizer(), "survey": make_tokenizer()}
        self.specs = {e.period: e for e in build_experiments() if e.name.startswith("baseline__")}
        for period, experiment in self.specs.items():
            folder = self.root / experiment.experiment_id
            folder.mkdir(parents=True)
            torch.manual_seed(42)
            with patch(
                "germline_ablation.models.classifier.load_backbone", side_effect=tiny_backbone
            ):
                model = GermlineClassifier(self.cfg, experiment, self.tokenizers)
            write_json(
                folder / "config.json",
                {
                    "settings": asdict(self.cfg),
                    "experiment": asdict(experiment),
                    "genes": GENE_NAMES,
                    "cohort_signature": self.cohort.signature,
                },
            )
            save_checkpoint(model, folder / "best_model.pt", 1, 0.5)
            for name, tokenizer in self.tokenizers.items():
                tokenizer.save_pretrained(folder / f"{name}_tokenizer")
                getattr(model, f"{name}_backbone").config.save_pretrained(
                    folder / f"{name}_backbone_config"
                )
            del model
