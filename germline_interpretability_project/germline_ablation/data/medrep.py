"""OMOP source-code lookup preserving the physical MedRep embedding row mapping."""

from __future__ import annotations

import gc
import os
import re
import numpy as np
import pandas as pd
from .parquet import read_parquet_compatible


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
        "RXNORM_DRUG": "RxNorm",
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
    return value.upper()


def canonical_concept_id(value):
    """Convert concept IDs from either CSV into the same string key."""
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch("\\d+\\.0", s):
        s = s[:-2]
    match = re.match("^(\\d+)", s)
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
    source_code = properties.get("source_code") or properties.get("concept_code")
    raw_code = str(meds_event.code).strip()
    if "/" in raw_code:
        parsed_vocab, parsed_code = raw_code.split("/", 1)
        if vocabulary_id is None:
            vocabulary_id = parsed_vocab
        if source_code is None:
            source_code = parsed_code
    elif source_code is None:
        source_code = raw_code
    return (vocabulary_id, source_code)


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

    def __init__(self, concept_path, index_path, embeddings_path, cache_path=None):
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
        self.embeddings = np.load(self.embeddings_path, mmap_mode="r")
        if self.embeddings.ndim != 2:
            raise ValueError(
                f"Expected a 2-D MedRep embedding matrix, got shape={self.embeddings.shape}"
            )
        self.embedding_dim = int(self.embeddings.shape[1])
        index_raw = pd.read_csv(self.index_path, header=None, usecols=[0], dtype=str)
        n_embedding_rows = int(self.embeddings.shape[0])
        if len(index_raw) == n_embedding_rows:
            concept_values = index_raw.iloc[:, 0].reset_index(drop=True)
        elif len(index_raw) == n_embedding_rows + 1:
            concept_values = index_raw.iloc[1:, 0].reset_index(drop=True)
        else:
            raise ValueError(
                f"concept_idx.csv must contain exactly one concept ID per MedRep embedding row. Got {len(index_raw):,} CSV lines and {n_embedding_rows:,} embedding rows. Expected either exactly the same number of lines (no header) or one extra line (header)."
            )
        self.concept_to_row = {}
        for physical_row, concept_value in enumerate(concept_values):
            concept_id = canonical_concept_id(concept_value)
            if concept_id is None:
                continue
            self.concept_to_row.setdefault(concept_id, int(physical_row))
        del index_raw
        del concept_values
        self.code_to_row = self._load_or_build_code_to_row()
        self.seen_code_cache = {}
        print(
            f"Loaded MedRep lookup: matrix={self.embeddings.shape}, MedRep concepts={len(self.concept_to_row):,}, OMOP source-code mappings={len(self.code_to_row):,}",
            flush=True,
        )

    def _load_or_build_code_to_row(self):
        if self.cache_path and os.path.exists(self.cache_path):
            cached = read_parquet_compatible(
                self.cache_path, columns=["vocabulary_id", "source_code", "medrep_row"]
            )
            lookup = {
                (normalize_vocab(vocab), normalize_source_code(code)): int(row)
                for vocab, code, row in cached.itertuples(index=False, name=None)
                if not pd.isna(row)
            }
            print(f"Loaded cached OMOP -> MedRep mapping: {len(lookup):,}", flush=True)
            return lookup
        delimiter = _detect_delimiter(self.concept_path)
        print(
            f"Building OMOP source-code -> MedRep-row mapping from {self.concept_path}", flush=True
        )
        concept_df = pd.read_csv(
            self.concept_path,
            sep=delimiter,
            usecols=["concept_id", "vocabulary_id", "concept_code"],
            dtype=str,
            low_memory=False,
        )
        concept_df["concept_id"] = concept_df["concept_id"].map(canonical_concept_id)
        concept_df["medrep_row"] = concept_df["concept_id"].map(self.concept_to_row)
        concept_df = concept_df.dropna(
            subset=["vocabulary_id", "concept_code", "medrep_row"]
        ).copy()
        concept_df["vocabulary_id"] = concept_df["vocabulary_id"].map(normalize_vocab)
        concept_df["source_code"] = concept_df["concept_code"].map(normalize_source_code)
        concept_df["medrep_row"] = concept_df["medrep_row"].astype(np.int64)
        concept_df = concept_df.drop_duplicates(
            subset=["vocabulary_id", "source_code"], keep="first"
        )
        lookup = {
            (vocab, code): int(row)
            for vocab, code, row in concept_df[
                ["vocabulary_id", "source_code", "medrep_row"]
            ].itertuples(index=False, name=None)
        }
        if self.cache_path:
            cache_parent = os.path.dirname(self.cache_path)
            if cache_parent:
                os.makedirs(cache_parent, exist_ok=True)
            concept_df[["vocabulary_id", "source_code", "medrep_row"]].to_parquet(
                self.cache_path, index=False
            )
            print(f"Saved derived OMOP -> MedRep mapping cache: {self.cache_path}", flush=True)
        del concept_df
        gc.collect()
        return lookup

    def lookup(self, vocabulary_id, source_code):
        if vocabulary_id is None or source_code is None:
            return None
        key = (normalize_vocab(vocabulary_id), normalize_source_code(source_code))
        if key in self.seen_code_cache:
            return self.seen_code_cache[key]
        medrep_row = self.code_to_row.get(key)
        self.seen_code_cache[key] = medrep_row
        return medrep_row

    def get_vectors(self, rows):
        import torch

        if len(rows) == 0:
            return torch.empty((0, self.embedding_dim), dtype=torch.float32)
        rows = np.asarray(rows, dtype=np.int64)
        vectors = np.asarray(self.embeddings[rows], dtype=np.float32)
        return torch.from_numpy(vectors)
