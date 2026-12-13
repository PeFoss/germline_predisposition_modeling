#!/usr/bin/env python3
"""Group saved MedRep attributions into ICD-10 chapters and ATC level-1 classes.

Condition mapping follows the project strategy:
  * ICD-10-CM code -> chapter by the official code ranges.
  * ICD-9-CM code -> every ICD-10-CM target in the supplied CMS diagnosis GEM
    file -> chapter. GEM rows marked "no map" are ignored.
  * SNOMED condition -> ICD-10-CM using OMOP's "Mapped from" relationship
    (and its inverse "Maps to" row when present) -> chapter.

Drug mapping follows OMOP vocabulary relationships:
  * Map a non-standard drug token to every standard drug concept using "Maps
    to" (or the inverse "Mapped from" row).
  * Query the NLM RxClass API (ATCPROD) for each unique core RxNorm RxCUI, then
    group returned product-level ATC classes by the first code character.
  * Cache RxCUI results in a CSV so later runs reuse previously resolved drugs.

For each patient and category, repeated occurrences of a token are first
averaged within that patient/token. Then token scores are averaged within that
patient/category, giving patients equal weight in the reported category mean.
Tokens with multiple valid mappings are included in every corresponding
category. A patient is included only when at least one mapped token is present.
95% percentile confidence intervals bootstrap patients, not token occurrences.

This script reads existing interpretability outputs; it performs no model
inference. It also writes one descending-mean, 95% CI ranked category plot for
each of attention_over_uniform, logit_delta, and signed_ig in every analysis
subgroup folder. Run it from this project directory or pass paths explicitly.

Example:
  python group_interpretability_categories.py \\
      --results-dir /path/to/interpretability_baselines_genes_ci \\
      --gem-path /path/to/2018_I9gem.txt

The RxClass cache defaults to RESULTS_DIR/rxclass_atc_mapping_cache.csv.
The script no longer needs an OMOP CONCEPT_ANCESTOR.csv or ATC vocabulary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHOD_SOURCES = {
    "attention": ("attention_occurrences.parquet", "attention_over_uniform"),
    "loo": ("loo_patient_tokens.parquet", "logit_delta"),
    "ig": ("ig_patient_tokens.parquet", "signed_ig"),
}
METHOD_LABELS = {"attention": "attention_over_uniform", "loo": "logit_delta", "ig": "signed_ig"}
RXCLASS_RELATIONSHIP_SOURCE = "ATCPROD"
RXCLASS_API_URL = "https://rxnav.nlm.nih.gov/REST/rxclass/class/byRxcui.json"
ATC_CACHE_COLUMNS = [
    "rxcui", "atc_class_code", "atc_class_name", "category_code",
    "category_name", "mapping_status", "mapping_source", "queried_at_utc",
]
ATC_LEVEL1_GROUPS = [
    ("A", "Alimentary tract and metabolism"),
    ("B", "Blood and blood forming organs"),
    ("C", "Cardiovascular system"),
    ("D", "Dermatologicals"),
    ("G", "Genito urinary system and sex hormones"),
    ("H", "Systemic hormonal preparations, excl. sex hormones and insulins"),
    ("J", "Antiinfectives for systemic use"),
    ("L", "Antineoplastic and immunomodulating agents"),
    ("M", "Musculo-skeletal system"),
    ("N", "Nervous system"),
    ("P", "Antiparasitic products, insecticides and repellents"),
    ("R", "Respiratory system"),
    ("S", "Sensory organs"),
    ("V", "Various"),
]
CHAPTER_DEFINITIONS = [
    ("I", "Certain infectious and parasitic diseases", "A00", "B99"),
    ("II", "Neoplasms", "C00", "D49"),
    ("III", "Diseases of the blood and blood-forming organs and certain disorders involving the immune mechanism", "D50", "D89"),
    ("IV", "Endocrine, nutritional and metabolic diseases", "E00", "E89"),
    ("V", "Mental, behavioral and neurodevelopmental disorders", "F00", "F99"),
    ("VI", "Diseases of the nervous system", "G00", "G99"),
    ("VII", "Diseases of the eye and adnexa", "H00", "H59"),
    ("VIII", "Diseases of the ear and mastoid process", "H60", "H95"),
    ("IX", "Diseases of the circulatory system", "I00", "I99"),
    ("X", "Diseases of the respiratory system", "J00", "J99"),
    ("XI", "Diseases of the digestive system", "K00", "K95"),
    ("XII", "Diseases of the skin and subcutaneous tissue", "L00", "L99"),
    ("XIII", "Diseases of the musculoskeletal system and connective tissue", "M00", "M99"),
    ("XIV", "Diseases of the genitourinary system", "N00", "N99"),
    ("XV", "Pregnancy, childbirth and the puerperium", "O00", "O9A"),
    ("XVI", "Certain conditions originating in the perinatal period", "P00", "P96"),
    ("XVII", "Congenital malformations, deformations and chromosomal abnormalities", "Q00", "Q99"),
    ("XVIII", "Symptoms, signs and abnormal clinical and laboratory findings, not elsewhere classified", "R00", "R99"),
    ("XIX", "Injury, poisoning and certain other consequences of external causes", "S00", "T88"),
    ("XX", "External causes of morbidity", "V00", "Y99"),
    ("XXI", "Factors influencing health status and contact with health services", "Z00", "Z99"),
    ("XXII", "Codes for special purposes", "U00", "U85"),
]
ROMAN_TO_CHAPTER = {roman: i for i, (roman, *_rest) in enumerate(CHAPTER_DEFINITIONS, 1)}


def canonical_id(value):
    if value is None or pd.isna(value):
        return ""
    value = str(value).strip()
    if re.fullmatch(r"\d+\.0", value):
        value = value[:-2]
    match = re.match(r"^(\d+)", value)
    return match.group(1) if match else value


def clean_code(value):
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(value).strip().upper())


def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
    return "\t" if header.count("\t") > header.count(",") else ","


def read_concept_subset(path: Path, wanted_ids: set[str], chunksize: int) -> pd.DataFrame:
    required = [
        "concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_code",
        "concept_class_id", "standard_concept", "invalid_reason",
    ]
    header = pd.read_csv(path, sep=detect_delimiter(path), nrows=0).columns
    columns = [c for c in required if c in header]
    if not {"concept_id", "vocabulary_id", "concept_code"}.issubset(columns):
        raise ValueError(f"{path} must include concept_id, vocabulary_id and concept_code")
    found = []
    for chunk in pd.read_csv(path, sep=detect_delimiter(path), usecols=columns,
                             dtype=str, chunksize=chunksize, low_memory=False):
        chunk["concept_id"] = chunk.concept_id.map(canonical_id)
        subset = chunk[chunk.concept_id.isin(wanted_ids)]
        if not subset.empty:
            found.append(subset)
    if not found:
        return pd.DataFrame(columns=columns)
    result = pd.concat(found, ignore_index=True).drop_duplicates("concept_id", keep="first")
    for col in required:
        if col not in result:
            result[col] = ""
    return result[required]


FEATURE_METADATA_COLUMNS = [
    "medrep_row", "concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_code",
]


def feature_metadata_files(folder: Path, *, recursive: bool = False) -> list[Path]:
    """Find feature tables written by the interpretability code.

    The runner saves selected_features.csv and method feature summaries at
    each analysis folder. Gene analyses save the same feature metadata, with
    the method metrics merged in, as <GENE>_feature_relevance.csv.
    """
    patterns = (
        "selected_features.csv", "attention_feature_summary.csv",
        "loo_feature_summary.csv", "ig_feature_summary.csv",
        "*_feature_relevance.csv",
    )
    found = set()
    for pattern in patterns:
        candidates = folder.rglob(pattern) if recursive else folder.glob(pattern)
        for path in candidates:
            if path.is_file():
                found.add(path.resolve())
    return sorted(found)


def read_feature_files(paths: list[Path]) -> pd.DataFrame:
    tables = []
    for path in paths:
        header = pd.read_csv(path, nrows=0).columns
        if not {"medrep_row", "concept_id"}.issubset(header):
            continue
        frame = pd.read_csv(path, usecols=lambda c: c in FEATURE_METADATA_COLUMNS,
                            dtype={"concept_id": str, "vocabulary_id": str,
                                   "concept_code": str, "medrep_row": "Int64"})
        frame["medrep_row"] = pd.to_numeric(frame.medrep_row, errors="coerce")
        frame = frame.dropna(subset=["medrep_row"]).copy()
        frame["medrep_row"] = frame.medrep_row.astype("int64")
        frame["concept_id"] = frame.concept_id.map(canonical_id)
        tables.append(frame)
    if not tables:
        return pd.DataFrame(columns=FEATURE_METADATA_COLUMNS)
    combined = pd.concat(tables, ignore_index=True)
    conflicts = combined.groupby("medrep_row").concept_id.nunique(dropna=True)
    if (conflicts > 1).any():
        bad = conflicts[conflicts > 1].index[:10].tolist()
        raise ValueError(f"MedRep rows map to multiple OMOP concept IDs: {bad}")

    def first_value(values):
        valid = values.dropna().astype(str)
        valid = valid[valid.str.strip().ne("")]
        return valid.iloc[0] if len(valid) else ""

    combined = combined.groupby("medrep_row", as_index=False, sort=False).agg(
        {column: first_value for column in FEATURE_METADATA_COLUMNS if column != "medrep_row"}
    )
    return combined[FEATURE_METADATA_COLUMNS]


def read_selected_features(results_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Build the token table from the feature/metric files the project writes."""
    paths = feature_metadata_files(results_dir, recursive=True)
    features = read_feature_files(paths)
    if features.empty:
        raise FileNotFoundError(
            "No feature metadata tables found under " + str(results_dir) + ". Expected the saved "
            "per-gene <GENE>_feature_relevance.csv, *_feature_summary.csv, or selected_features.csv. "
            "Pass the interpretability output directory containing those files."
        )
    return features, paths


def read_group_features(folder: Path, subgroup: str, fallback: pd.DataFrame) -> pd.DataFrame:
    """Use the feature universe from this analysis or carrier report when saved."""
    if subgroup == "controls":
        analysis_folder = folder.parent.parent
    elif subgroup == "all_patients":
        analysis_folder = folder
    else:
        analysis_folder = folder
    features = read_feature_files(feature_metadata_files(analysis_folder, recursive=(subgroup == "all_patients")))
    if features.empty:
        return fallback.copy()
    return features


def infer_concept_path(results_dir: Path) -> Path | None:
    config_paths = [results_dir / "analysis_config.json"] if (results_dir / "analysis_config.json").is_file() else []
    config_paths.extend(path for path in results_dir.rglob("analysis_config.json")
                        if path.parent != results_dir)
    for config_path in config_paths:
        try:
            config = json.loads(config_path.read_text())
            path = config.get("provenance", {}).get("data_files", {}).get("concept", {}).get("path")
            if path:
                return Path(path).expanduser()
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
    return None


def concept_path_candidates(results_dir: Path, explicit_path: str | None) -> list[Path]:
    """Mirror the OMOP vocabulary path resolution used by the project settings."""
    if explicit_path:
        return [Path(explicit_path).expanduser()]

    candidates = []
    saved_path = infer_concept_path(results_dir)
    if saved_path is not None:
        candidates.append(saved_path)
    if os.environ.get("OMOP_CONCEPT_PATH"):
        candidates.append(Path(os.environ["OMOP_CONCEPT_PATH"]).expanduser())

    vocab_dir = os.environ.get("OMOP_VOCAB_DIR")
    if vocab_dir:
        candidates.append(Path(vocab_dir).expanduser() / "CONCEPT.csv")
    else:
        medrep_dir = Path(os.environ.get(
            "MEDREP_DIR", "/home/jupyter/workspace/data_bucket/MedRep"
        )).expanduser()
        vocab_name = "vocabulary_download_v5_{21bf8e1b-0d7d-4ca1-8dc3-dcda1e509342}_1786553102815"
        candidates.append(medrep_dir / vocab_name / "CONCEPT.csv")

    unique = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            unique.append(candidate)
            seen.add(key)
    return unique


def chapter_reference(concepts: pd.DataFrame) -> pd.DataFrame:
    names = {roman: title for roman, title, _start, _end in CHAPTER_DEFINITIONS}
    omop_labels = set()
    candidates = concepts[
        concepts.vocabulary_id.astype(str).str.upper().isin({"ICD10", "ICD10CM"})
        & concepts.concept_class_id.astype(str).str.lower().str.contains("icd10 chapter", na=False)
    ]
    # OMOP chapter concept codes are commonly Roman numerals. If a vocabulary
    # snapshot uses another code format, chapter names remain matched by the
    # chapter numeral or title in concept_name.
    for row in candidates.itertuples(index=False):
        code = str(row.concept_code or "").strip().upper()
        name = str(row.concept_name or "").strip()
        roman = code if code in ROMAN_TO_CHAPTER else ""
        if not roman and code.isdigit() and 1 <= int(code) <= len(CHAPTER_DEFINITIONS):
            roman = CHAPTER_DEFINITIONS[int(code) - 1][0]
        if not roman:
            match = re.search(r"\b(XXII|XXI|XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", name.upper())
            roman = match.group(1) if match else ""
        if not roman:
            normalized = re.sub(r"[^a-z0-9]", "", name.lower())
            for candidate, fallback, _start, _end in CHAPTER_DEFINITIONS:
                if normalized == re.sub(r"[^a-z0-9]", "", fallback.lower()):
                    roman = candidate
                    break
        if roman:
            names[roman] = name
            omop_labels.add(roman)
    rows = []
    for number, (roman, fallback, start, end) in enumerate(CHAPTER_DEFINITIONS, 1):
        rows.append({"category_type": "icd10_chapter", "category_code": roman,
                     "category_name": names[roman], "chapter_number": number,
                     "icd10_code_range_start": start, "icd10_code_range_end": end,
                     "label_source": "OMOP CONCEPT.concept_name" if roman in omop_labels else "ICD-10-CM chapter title fallback"})
    return pd.DataFrame(rows)


def atc_reference() -> pd.DataFrame:
    """Return the WHO ATC first-level group labels used for aggregation."""
    return pd.DataFrame([
        {
            "category_type": "atc_level1",
            "category_code": code,
            "category_name": name,
            "label_source": "WHO ATC first-level main group",
        }
        for code, name in ATC_LEVEL1_GROUPS
    ])


def chapter_for_icd10(code: str) -> str | None:
    value = clean_code(code)
    if len(value) < 3:
        return None
    prefix = value[:3]
    for roman, _name, start, end in CHAPTER_DEFINITIONS:
        if start <= prefix <= end:
            return roman
    return None


def parse_gem(path: Path | None) -> dict[str, set[str]]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"ICD-9-CM to ICD-10-CM GEM file not found: {path}")
    # CMS diagnosis GEM text files are fixed-width 19-character records.
    # Also accept a delimited CSV/TSV with recognizable source/target columns.
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        first = handle.readline().rstrip("\r\n")
    if len(first) >= 19 and not any(sep in first for sep in (",", "\t", "|")):
        mappings: dict[str, set[str]] = {}
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                line = line.rstrip("\r\n")
                if len(line) < 19:
                    continue
                source = clean_code(line[0:5])
                target = clean_code(line[6:13])
                no_map = line[15:16] == "1"
                if source and target and not no_map:
                    mappings.setdefault(source, set()).add(target)
        return mappings
    delimiter = detect_delimiter(path)
    table = pd.read_csv(path, sep=delimiter, dtype=str)
    normalized = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in table.columns}
    source_col = next((normalized[k] for k in ("icd9code", "icd9cmcode", "sourcecode", "icd9cm") if k in normalized), None)
    target_col = next((normalized[k] for k in ("icd10code", "icd10cmcode", "targetcode", "icd10cm") if k in normalized), None)
    if source_col and target_col:
        mappings = {}
        no_map_col = next((normalized[k] for k in ("nomap", "nomapflag") if k in normalized), None)
        for row in table.itertuples(index=False, name=None):
            values = dict(zip(table.columns, row))
            source, target = clean_code(values[source_col]), clean_code(values[target_col])
            no_map = str(values.get(no_map_col, "0")).strip() == "1" if no_map_col else False
            if source and target and not no_map:
                mappings.setdefault(source, set()).add(target)
        return mappings
    # Headerless two-column files are also convenient for locally prepared GEMs.
    table = pd.read_csv(path, sep=delimiter, header=None, dtype=str)
    if table.shape[1] < 2:
        raise ValueError("GEM input must be a CMS fixed-width file or have ICD-9 and ICD-10 code columns")
    mappings = {}
    for source, target, *_ in table.itertuples(index=False, name=None):
        source, target = clean_code(source), clean_code(target)
        if source and target:
            mappings.setdefault(source, set()).add(target)
    return mappings


def read_relationship_links(path: Path, token_ids: set[str], concepts: pd.DataFrame,
                            chunksize: int) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return SNOMED->ICD10 targets and source drug->standard drug targets."""
    sep = detect_delimiter(path)
    cols = ["concept_id_1", "concept_id_2", "relationship_id", "invalid_reason"]
    header = pd.read_csv(path, sep=sep, nrows=0).columns
    usecols = [c for c in cols if c in header]
    if not {"concept_id_1", "concept_id_2", "relationship_id"}.issubset(usecols):
        raise ValueError(f"{path} lacks required concept relationship columns")
    cinfo = concepts.set_index("concept_id").to_dict("index")
    snomed_to_icd: dict[str, set[str]] = {}
    drug_to_standard: dict[str, set[str]] = {}
    for chunk in pd.read_csv(path, sep=sep, usecols=usecols, dtype=str, chunksize=chunksize,
                             low_memory=False):
        chunk["concept_id_1"] = chunk.concept_id_1.map(canonical_id)
        chunk["concept_id_2"] = chunk.concept_id_2.map(canonical_id)
        chunk = chunk[chunk.concept_id_1.isin(token_ids) | chunk.concept_id_2.isin(token_ids)]
        if "invalid_reason" in chunk:
            chunk = chunk[chunk.invalid_reason.fillna("").eq("")]
        for row in chunk.itertuples(index=False):
            left, right = row.concept_id_1, row.concept_id_2
            rel = str(row.relationship_id).strip().lower()
            left_info, right_info = cinfo.get(left, {}), cinfo.get(right, {})
            left_vocab = str(left_info.get("vocabulary_id", "")).upper()
            right_vocab = str(right_info.get("vocabulary_id", "")).upper()
            left_domain = str(left_info.get("domain_id", "")).lower()
            right_domain = str(right_info.get("domain_id", "")).lower()
            # In OMOP, "Mapped from" points from a standard concept to the
            # source concept. Thus SNOMED on concept_id_1 and ICD-10-CM on
            # concept_id_2 gives the requested SNOMED -> ICD-10 mapping.
            if rel == "mapped from" and left_vocab == "SNOMED" and right_vocab in {"ICD10CM", "ICD10"}:
                snomed_to_icd.setdefault(left, set()).add(right)
            elif rel == "maps to" and left_vocab == "SNOMED" and right_vocab in {"ICD10CM", "ICD10"}:
                snomed_to_icd.setdefault(left, set()).add(right)
            # Use the explicit source -> target orientation for drug concepts.
            if rel == "maps to" and left in token_ids and right_domain == "drug" and str(right_info.get("standard_concept", "")).upper() == "S":
                drug_to_standard.setdefault(left, set()).add(right)
            elif rel == "mapped from" and right in token_ids and left_domain == "drug" and str(left_info.get("standard_concept", "")).upper() == "S":
                drug_to_standard.setdefault(right, set()).add(left)
    return snomed_to_icd, drug_to_standard


def normalize_rxcui(value) -> str:
    """Return an RxCUI only when the value is a plain numeric identifier."""
    value = "" if value is None or pd.isna(value) else str(value).strip()
    if re.fullmatch(r"\d+\.0", value):
        value = value[:-2]
    return value if re.fullmatch(r"\d+", value) else ""


def load_atc_cache(path: Path) -> dict[str, list[dict]]:
    """Load prior RxCUI -> ATCPROD results, including successful empty lookups."""
    if not path.is_file():
        return {}
    cached = pd.read_csv(path, dtype=str).fillna("")
    missing = set(ATC_CACHE_COLUMNS) - set(cached.columns)
    if missing:
        raise ValueError(f"ATC cache {path} is missing columns: {sorted(missing)}")
    result: dict[str, list[dict]] = {}
    for row in cached[ATC_CACHE_COLUMNS].to_dict("records"):
        rxcui = normalize_rxcui(row.get("rxcui"))
        if rxcui:
            result.setdefault(rxcui, []).append(row)
    return result


def save_atc_cache(path: Path, cache: dict[str, list[dict]]) -> None:
    """Write the cache atomically so completed API results survive interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [row for rxcui in sorted(cache) for row in cache[rxcui]]
    frame = pd.DataFrame(rows, columns=ATC_CACHE_COLUMNS)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def fetch_atcprod_classes(rxcui: str, timeout_seconds: float) -> tuple[list[dict] | None, str | None]:
    """Fetch NLM RxClass product-level ATC classes for one RxNorm identifier."""
    query = urlencode({"rxcui": rxcui, "relaSource": RXCLASS_RELATIONSHIP_SOURCE})
    request = Request(
        f"{RXCLASS_API_URL}?{query}",
        headers={
            "Accept": "application/json",
            "User-Agent": "germline-interpretability-category-mapper/1.0",
        },
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"

    info_list = payload.get("rxclassDrugInfoList") or {}
    raw_items = info_list.get("rxclassDrugInfo") or []
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    mapped = {}
    level1_names = dict(ATC_LEVEL1_GROUPS)
    queried_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        class_item = item.get("rxclassMinConceptItem") or {}
        class_code = clean_code(class_item.get("classId"))
        class_name = str(class_item.get("className") or "").strip()
        category_code = class_code[:1]
        if not class_code or category_code not in level1_names:
            continue
        mapped[class_code] = {
            "rxcui": rxcui,
            "atc_class_code": class_code,
            "atc_class_name": class_name,
            "category_code": category_code,
            "category_name": level1_names[category_code],
            "mapping_status": "mapped",
            "mapping_source": RXCLASS_RELATIONSHIP_SOURCE,
            "queried_at_utc": queried_at,
        }

    if mapped:
        return [mapped[code] for code in sorted(mapped)], None
    return [{
        "rxcui": rxcui,
        "atc_class_code": "",
        "atc_class_name": "",
        "category_code": "",
        "category_name": "",
        "mapping_status": "no_atcprod_mapping",
        "mapping_source": RXCLASS_RELATIONSHIP_SOURCE,
        "queried_at_utc": queried_at,
    }], None


def resolve_atcprod_rxcuis(
    rxcuis: set[str], cache_path: Path, *, delay_seconds: float,
    timeout_seconds: float, refresh: bool = False,
) -> tuple[dict[str, list[dict]], dict[str, str], dict[str, int]]:
    """Resolve unique RxCUIs once, reuse the disk cache, and checkpoint results."""
    cache = load_atc_cache(cache_path)
    needed = {normalize_rxcui(value) for value in rxcuis} - {""}
    cache_hits = len(needed & set(cache)) if not refresh else 0
    to_query = sorted(needed if refresh else needed - set(cache))
    errors: dict[str, str] = {}
    last_request = None
    newly_cached = 0

    for index, rxcui in enumerate(to_query, 1):
        if last_request is not None:
            wait = delay_seconds - (time.monotonic() - last_request)
            if wait > 0:
                time.sleep(wait)
        last_request = time.monotonic()
        records, error = fetch_atcprod_classes(rxcui, timeout_seconds)
        if error:
            errors[rxcui] = error
            continue
        cache[rxcui] = records or []
        newly_cached += 1
        if newly_cached % 25 == 0:
            save_atc_cache(cache_path, cache)
            print(
                f"RxClass ATCPROD lookup: saved {newly_cached:,}/{len(to_query):,} new RxCUIs to {cache_path}",
                flush=True,
            )

    if newly_cached or not cache_path.is_file():
        save_atc_cache(cache_path, cache)
    summary = {
        "unique_rxcuis_requested": len(needed),
        "cache_hits": cache_hits,
        "api_requests": len(to_query),
        "newly_cached_rxcuis": newly_cached,
        "api_errors": len(errors),
        "cached_rxcuis_total": len(cache),
    }
    return cache, errors, summary


def build_category_map(
    features: pd.DataFrame,
    concepts: pd.DataFrame,
    relationship_path: Path,
    gem_path: Path | None,
    chunksize: int,
    atc_cache_path: Path,
    api_delay_seconds: float,
    api_timeout_seconds: float,
    refresh_atc_cache: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    concept_info = concepts.set_index("concept_id").to_dict("index")
    # Prefer current OMOP vocabulary metadata, while retaining saved feature
    # annotations as a fallback for concepts missing from a reduced vocab file.
    feature_meta = features.set_index("medrep_row").to_dict("index")
    ids = set(features.concept_id.map(canonical_id)) - {""}
    snomed_to_icd, drug_to_standard = read_relationship_links(relationship_path, ids, concepts, chunksize)
    gem = parse_gem(gem_path)
    chapter_ref = chapter_reference(concepts).set_index("category_code")
    atc_ref = atc_reference().set_index("category_code")

    # Resolve each feature token to all standard drug targets. RxClass accepts
    # RxCUIs, which are the concept_code values of core RxNorm concepts.
    standard_targets_by_token: dict[str, set[str]] = {}
    for row in features.itertuples(index=False):
        cid = canonical_id(row.concept_id)
        info = concept_info.get(cid, {})
        targets = set(drug_to_standard.get(cid, set()))
        if (
            str(info.get("domain_id", "")).lower() == "drug"
            and str(info.get("standard_concept", "")).upper() == "S"
        ):
            targets.add(cid)
        standard_targets_by_token[cid] = targets

    target_rxcuis: dict[str, str] = {}
    all_rxcuis: set[str] = set()
    for targets in standard_targets_by_token.values():
        for target_id in targets:
            target_info = concept_info.get(target_id, {})
            target_vocab = str(target_info.get("vocabulary_id", "")).strip()
            if target_vocab.upper() == "RXNORM":
                rxcui = normalize_rxcui(target_info.get("concept_code"))
                if rxcui:
                    target_rxcuis[target_id] = rxcui
                    all_rxcuis.add(rxcui)

    rxclass_cache, api_errors, api_summary = resolve_atcprod_rxcuis(
        all_rxcuis,
        atc_cache_path,
        delay_seconds=api_delay_seconds,
        timeout_seconds=api_timeout_seconds,
        refresh=refresh_atc_cache,
    )
    level1_names = dict(ATC_LEVEL1_GROUPS)

    entries = []
    status_rows = []
    for row in features.itertuples(index=False):
        medrep_row = int(row.medrep_row)
        cid = canonical_id(row.concept_id)
        info = concept_info.get(cid, {})
        meta = feature_meta.get(medrep_row, {})
        vocab = str(info.get("vocabulary_id") or meta.get("vocabulary_id") or "").upper()
        domain = str(info.get("domain_id") or meta.get("domain_id") or "").lower()
        code = str(info.get("concept_code") or meta.get("concept_code") or "")
        name = str(info.get("concept_name") or meta.get("concept_name") or "")
        reason = "not_a_condition_or_drug_concept"
        token_mappings = []
        n_standard_targets = 0
        standard_target_ids = set()
        token_rxcuis: set[str] = set()
        category_paths: dict[str, dict[str, set[str]]] = {}
        token_api_errors = {}

        if domain == "condition" or vocab in {"ICD10CM", "ICD10", "ICD9CM", "SNOMED"}:
            code_key = clean_code(code)
            target_codes: list[tuple[str, str, str]] = []
            if vocab in {"ICD10CM", "ICD10"}:
                target_codes.append((code, code, "ICD-10 code range"))
            elif vocab == "ICD9CM":
                mapped = gem.get(code_key, set())
                target_codes.extend((target, target, "CMS ICD-9-CM to ICD-10-CM GEM") for target in sorted(mapped))
                reason = "no_GEM_target" if not mapped else "mapped"
            elif vocab == "SNOMED":
                target_ids = snomed_to_icd.get(cid, set())
                for target_id in sorted(target_ids):
                    target_info = concept_info.get(target_id, {})
                    target_code = str(target_info.get("concept_code", ""))
                    target_codes.append((target_code, target_id, "OMOP Mapped from SNOMED to ICD-10-CM"))
                reason = "no_mapped_from_ICD10_target" if not target_codes else "mapped"
            for target_code, target_id, basis in target_codes:
                chapter = chapter_for_icd10(target_code)
                if chapter is None:
                    continue
                category = chapter_ref.loc[chapter]
                token_mappings.append({
                    "medrep_row": medrep_row, "concept_id": cid, "concept_code": code,
                    "concept_name": name, "vocabulary_id": vocab, "domain_id": domain,
                    "category_type": "icd10_chapter", "category_code": chapter,
                    "category_name": category.category_name, "mapping_basis": basis,
                    "mapped_icd10_code": target_code, "mapped_icd10_concept_id": target_id,
                })
            if token_mappings:
                reason = "mapped"
            elif reason == "mapped":
                reason = "targets_without_chapter_assignment"
            elif reason == "not_a_condition_or_drug_concept":
                reason = "no_ICD10_chapter_assignment"

        elif domain == "drug" or vocab in {"RXNORM", "RXNORM EXTENSION"}:
            standard_target_ids = set(standard_targets_by_token.get(cid, set()))
            targets = standard_target_ids
            n_standard_targets = len(standard_target_ids)
            for target_id in targets:
                rxcui = target_rxcuis.get(target_id, "")
                if not rxcui:
                    continue
                token_rxcuis.add(rxcui)
                if rxcui in api_errors:
                    token_api_errors[rxcui] = api_errors[rxcui]
                for record in rxclass_cache.get(rxcui, []):
                    if record.get("mapping_status") != "mapped":
                        continue
                    category_code = record.get("category_code", "")
                    if category_code not in level1_names:
                        continue
                    paths = category_paths.setdefault(category_code, {
                        "atc_class_codes": set(), "atc_class_names": set(),
                        "rxcuis": set(), "target_ids": set(),
                    })
                    if record.get("atc_class_code"):
                        paths["atc_class_codes"].add(record["atc_class_code"])
                    if record.get("atc_class_name"):
                        paths["atc_class_names"].add(record["atc_class_name"])
                    paths["rxcuis"].add(rxcui)
                    paths["target_ids"].add(target_id)

            for category_code, paths in sorted(category_paths.items()):
                label = atc_ref.loc[category_code].category_name
                token_mappings.append({
                    "medrep_row": medrep_row, "concept_id": cid, "concept_code": code,
                    "concept_name": name, "vocabulary_id": vocab, "domain_id": domain,
                    "category_type": "atc_level1", "category_code": category_code,
                    "category_name": label,
                    "mapping_basis": "NLM RxClass ATCPROD product-level class; ATC level-1 category from first class-code character",
                    "mapped_atc_class_codes": ";".join(sorted(paths["atc_class_codes"])),
                    "mapped_atc_class_names": ";".join(sorted(paths["atc_class_names"])),
                    "mapped_rxcuis": ";".join(sorted(paths["rxcuis"])),
                    "mapped_standard_target_ids": ";".join(sorted(paths["target_ids"])),
                    "mapped_icd10_code": "", "mapped_icd10_concept_id": "",
                })
            if token_mappings:
                reason = "mapped"
            elif not n_standard_targets:
                reason = "no_standard_drug_mapping"
            elif not token_rxcuis:
                reason = "no_core_RxNorm_RxCUI_for_RxClass_API"
            elif token_api_errors and len(token_api_errors) == len(token_rxcuis):
                reason = "rxclass_api_error"
            else:
                reason = "no_ATCPROD_mapping"

        # Multiple GEM, SNOMED, or ancestry paths within the same category do
        # not create duplicate patient-token observations.
        unique = {}
        for item in token_mappings:
            key = (item["medrep_row"], item["category_type"], item["category_code"])
            if key not in unique:
                unique[key] = item
            else:
                old = unique[key]
                for col in (
                    "mapping_basis", "mapped_atc_class_codes", "mapped_atc_class_names",
                    "mapped_rxcuis", "mapped_standard_target_ids",
                    "mapped_icd10_code", "mapped_icd10_concept_id",
                ):
                    vals = sorted(set(filter(None, str(old.get(col, "")).split(";")))
                                  | set(filter(None, str(item.get(col, "")).split(";"))))
                    old[col] = ";".join(vals)
        entries.extend(unique.values())
        status_rows.append({"medrep_row": medrep_row, "concept_id": cid, "concept_code": code,
                            "concept_name": name, "vocabulary_id": vocab,
                            "domain_id": domain, "mapping_status": reason,
                            "n_standard_drug_targets": n_standard_targets,
                            "standard_drug_target_ids": ";".join(sorted(standard_target_ids)),
                            "n_rxnorm_rxcuis": len(token_rxcuis),
                            "rxnorm_rxcuis": ";".join(sorted(token_rxcuis)),
                            "n_atcprod_classes": len({
                                record.get("atc_class_code", "")
                                for rxcui in token_rxcuis
                                for record in rxclass_cache.get(rxcui, [])
                                if record.get("mapping_status") == "mapped"
                            }),
                            "atc_level1_codes": ";".join(sorted(category_paths)),
                            "n_atc_level1_categories": len(category_paths),
                            "rxclass_api_errors": ";".join(
                                f"{rxcui}: {message}" for rxcui, message in sorted(token_api_errors.items())
                            ),
                            "n_categories": len(unique)})

    mapping = pd.DataFrame(entries, columns=[
        "medrep_row", "concept_id", "concept_code", "concept_name", "vocabulary_id",
        "domain_id", "category_type", "category_code", "category_name", "mapping_basis",
        "mapped_atc_class_codes", "mapped_atc_class_names", "mapped_rxcuis",
        "mapped_standard_target_ids",
        "mapped_icd10_code", "mapped_icd10_concept_id",
    ])
    if not mapping.empty:
        mapping = mapping.drop_duplicates(["medrep_row", "category_type", "category_code"])
    category_reference = pd.concat(
        [chapter_reference(concepts), atc_reference()], ignore_index=True, sort=False
    )
    return mapping, pd.DataFrame(status_rows), category_reference, api_summary


def stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256((str(seed) + "|" + "|".join(map(str, parts))).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def summarize_category_scores(patient_scores: pd.DataFrame, category_reference: pd.DataFrame,
                              mapping: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    rows = []
    for ref in category_reference.itertuples(index=False):
        cat_map = mapping[(mapping.category_type == ref.category_type)
                          & (mapping.category_code == ref.category_code)]
        n_tokens = cat_map.medrep_row.nunique() if not cat_map.empty else 0
        for method in METHOD_SOURCES:
            selected = patient_scores[(patient_scores.category_type == ref.category_type)
                                      & (patient_scores.category_code == ref.category_code)
                                      & (patient_scores.method == method)]
            values = selected.category_score.to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                mean = float(values.mean())
                if len(values) >= 2:
                    rng = np.random.default_rng(stable_seed(seed, ref.category_type,
                                                              ref.category_code, method))
                    draws = rng.integers(0, len(values), size=(reps, len(values)))
                    ci_low, ci_high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
                    ci_status = "estimated"
                else:
                    ci_low = ci_high = np.nan
                    ci_status = "fewer_than_two_patients"
            else:
                mean = ci_low = ci_high = np.nan
                ci_status = "no_patient_observations"
            rows.append({
                "category_type": ref.category_type, "category_code": ref.category_code,
                "category_name": ref.category_name, "method": method,
                "metric": METHOD_LABELS[method], "mean": mean,
                "ci95_low": ci_low, "ci95_high": ci_high, "ci_status": ci_status,
                "n_patients": int(len(values)), "n_mapped_medrep_tokens": int(n_tokens),
                "low_support_fewer_than_10_patients": bool(0 < len(values) < 10),
            })
    return pd.DataFrame(rows)


def plot_ranked_category_metrics(summaries: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save one descending-mean category plot per interpretability metric."""
    plot_specs = {
        "attention": {
            "filename": "attention_over_uniform_ranked.png",
            "title": "Categories ranked by attention relative to uniform",
            "reference": 1.0,
            "reference_label": "Uniform attention (1.0)",
            "xlabel": "Mean attention_over_uniform",
        },
        "loo": {
            "filename": "logit_delta_ranked.png",
            "title": "Categories ranked by leave-one-out logit change",
            "reference": 0.0,
            "reference_label": "No logit change (0)",
            "xlabel": "Mean logit_delta",
        },
        "ig": {
            "filename": "signed_ig_ranked.png",
            "title": "Categories ranked by signed integrated gradients",
            "reference": 0.0,
            "reference_label": "Zero attribution (0)",
            "xlabel": "Mean signed_ig",
        },
    }
    colors = {
        "icd10_chapter": "#386cb0",
        "atc_level1": "#ef6c35",
    }
    type_labels = {
        "icd10_chapter": "ICD-10 chapter",
        "atc_level1": "ATC level 1",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for method, spec in plot_specs.items():
        selected = summaries[summaries.method.eq(method)].copy()
        selected["mean"] = pd.to_numeric(selected["mean"], errors="coerce")
        selected = selected[np.isfinite(selected["mean"].to_numpy(dtype=float))]
        selected = selected.sort_values("mean", ascending=False, kind="stable").reset_index(drop=True)
        selected["plot_label"] = selected.apply(
            lambda row: (
                f"{type_labels.get(row.category_type, row.category_type)} "
                f"{row.category_code}: {row.category_name}"
            ),
            axis=1,
        )

        height = max(5.5, 0.34 * max(len(selected), 1) + 2.0)
        fig, ax = plt.subplots(figsize=(12, height))
        if selected.empty:
            ax.text(0.5, 0.5, "No category scores available for this metric.",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            y_positions = np.arange(len(selected))
            means = selected["mean"].to_numpy(dtype=float)
            ci_low = pd.to_numeric(selected["ci95_low"], errors="coerce").to_numpy(dtype=float)
            ci_high = pd.to_numeric(selected["ci95_high"], errors="coerce").to_numpy(dtype=float)
            has_ci = np.isfinite(ci_low) & np.isfinite(ci_high)
            if has_ci.any():
                lower_error = np.maximum(means[has_ci] - ci_low[has_ci], 0.0)
                upper_error = np.maximum(ci_high[has_ci] - means[has_ci], 0.0)
                ax.errorbar(
                    means[has_ci], y_positions[has_ci],
                    xerr=np.vstack([lower_error, upper_error]),
                    fmt="none", ecolor="#64748b", elinewidth=1.1,
                    capsize=2.5, alpha=0.8, zorder=1,
                )
            for category_type, color in colors.items():
                mask = selected.category_type.eq(category_type).to_numpy()
                if mask.any():
                    ax.scatter(means[mask], y_positions[mask], color=color,
                               s=34, zorder=2, label=type_labels[category_type])
            ax.axvline(spec["reference"], color="#475569", linestyle="--",
                       linewidth=1.1, zorder=0)
            ax.set_yticks(y_positions)
            ax.set_yticklabels(selected["plot_label"].tolist(), fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlabel(spec["xlabel"])
            ax.grid(axis="x", color="#dbe2ea", linewidth=0.7, alpha=0.8)
            ax.set_axisbelow(True)
            handles, labels = ax.get_legend_handles_labels()
            handles.append(Line2D([0], [0], color="#475569", linestyle="--", linewidth=1.1))
            labels.append(spec["reference_label"])
            ax.legend(handles, labels, loc="best", frameon=False, fontsize=8.5)

        ax.set_title(spec["title"], loc="left", fontsize=12, pad=12)
        fig.tight_layout()
        path = output_dir / spec["filename"]
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def load_method_observations(folder: Path, features: pd.DataFrame, mapping: pd.DataFrame,
                             subject_ids: set[str] | None = None) -> pd.DataFrame:
    allowed_rows = set(features.medrep_row.astype(int))
    token_categories = mapping[mapping.medrep_row.isin(allowed_rows)][
        ["medrep_row", "category_type", "category_code", "category_name"]
    ].drop_duplicates()
    parts = []
    for method, (filename, value_col) in METHOD_SOURCES.items():
        path = folder / filename
        if not path.is_file():
            continue
        usecols = ["subject_id", "medrep_row", value_col]
        frame = pd.read_parquet(path, columns=usecols)
        frame["medrep_row"] = pd.to_numeric(frame.medrep_row, errors="coerce")
        frame = frame.dropna(subset=["medrep_row", value_col])
        frame["medrep_row"] = frame.medrep_row.astype(int)
        frame = frame[frame.medrep_row.isin(allowed_rows)]
        if subject_ids is not None:
            frame = frame[frame.subject_id.astype(str).isin(subject_ids)]
        if frame.empty:
            continue
        # Attention has one row per occurrence; LOO/IG are normally already
        # patient/concept values. This collapse handles either shape uniformly.
        per_token = frame.groupby(["subject_id", "medrep_row"], as_index=False)[value_col].mean()
        per_token = per_token.merge(token_categories, on="medrep_row", how="inner")
        if per_token.empty:
            continue
        patient_category = per_token.groupby(
            ["subject_id", "category_type", "category_code", "category_name"], as_index=False
        ).agg(category_score=(value_col, "mean"), n_tokens=("medrep_row", "nunique"))
        patient_category["method"] = method
        patient_category["metric"] = value_col
        parts.append(patient_category)
    if not parts:
        return pd.DataFrame(columns=["subject_id", "category_type", "category_code",
                                     "category_name", "category_score", "n_tokens", "method", "metric"])
    return pd.concat(parts, ignore_index=True)


def discover_analysis_folders(results_dir: Path):
    """Find saved analysis folders whether RESULTS_DIR is a root or period folder."""
    config_paths = [results_dir / "analysis_config.json"] if (results_dir / "analysis_config.json").is_file() else []
    config_paths.extend(path for path in results_dir.rglob("analysis_config.json")
                        if path.parent != results_dir)
    analysis_folders = {path.parent.resolve() for path in config_paths}
    if not analysis_folders:
        for path in feature_metadata_files(results_dir, recursive=True):
            if path.name == "selected_features.csv" or path.name.endswith("_feature_summary.csv"):
                analysis_folders.add(path.parent.resolve())
    if not analysis_folders:
        # Metric files in per-gene folders are also valid evidence of an
        # analysis output tree, even if its run_config was not retained.
        for name, _column in METHOD_SOURCES.values():
            for path in results_dir.rglob(name):
                if path.parent.name == "controls" or (path.parent / "carrier_patients.csv").is_file():
                    analysis_folders.add(path.parent.parent.parent.resolve())
                else:
                    analysis_folders.add(path.parent.resolve())

    for folder in sorted(analysis_folders):
        config_path = folder / "analysis_config.json"
        config = {}
        if config_path.is_file():
            try:
                config = json.loads(config_path.read_text())
            except (OSError, json.JSONDecodeError):
                config = {}
        parts = set(folder.parts)
        period = config.get("model") or next((p for p in ("full_history", "pre_malignancy") if p in parts), None)
        cohort = config.get("cohort") or next((p for p in ("cancer", "non_cancer") if p in parts), None)
        if not period or not cohort:
            continue
        if read_feature_files(feature_metadata_files(folder, recursive=True)).empty:
            continue
        yield period, cohort, "all_patients", folder
        gene_root = folder / "per_gene"
        if gene_root.is_dir():
            controls = gene_root / "controls"
            if (controls / "patients.csv").is_file():
                yield period, cohort, "controls", controls
            for child in sorted(gene_root.iterdir()):
                if child.is_dir() and child.name != "controls" and (child / "carrier_patients.csv").is_file():
                    yield period, cohort, child.name, child


def compare_carrier_control(carrier: pd.DataFrame, controls: pd.DataFrame,
                            category_reference: pd.DataFrame, reps: int,
                            seed: int) -> pd.DataFrame:
    """Independent patient bootstrap for category attribution differences."""
    rows = []
    for ref in category_reference.itertuples(index=False):
        for method in METHOD_SOURCES:
            left = carrier[(carrier.category_type == ref.category_type)
                           & (carrier.category_code == ref.category_code)
                           & (carrier.method == method)].category_score.to_numpy(dtype=float)
            right = controls[(controls.category_type == ref.category_type)
                             & (controls.category_code == ref.category_code)
                             & (controls.method == method)].category_score.to_numpy(dtype=float)
            left = left[np.isfinite(left)]
            right = right[np.isfinite(right)]
            if len(left) and len(right):
                difference = float(left.mean() - right.mean())
                if len(left) >= 2 and len(right) >= 2:
                    rng = np.random.default_rng(stable_seed(seed, ref.category_type,
                                                              ref.category_code, method,
                                                              "carrier-control"))
                    left_draws = left[rng.integers(0, len(left), size=(reps, len(left)))].mean(axis=1)
                    right_draws = right[rng.integers(0, len(right), size=(reps, len(right)))].mean(axis=1)
                    ci_low, ci_high = np.quantile(left_draws - right_draws, [0.025, 0.975])
                    ci_status = "estimated"
                else:
                    ci_low = ci_high = np.nan
                    ci_status = "fewer_than_two_patients_in_a_group"
            else:
                difference = ci_low = ci_high = np.nan
                ci_status = "no_patient_observations_in_a_group"
            rows.append({
                "category_type": ref.category_type, "category_code": ref.category_code,
                "category_name": ref.category_name, "method": method,
                "metric": METHOD_LABELS[method], "carrier_minus_control_mean": difference,
                "ci95_low": ci_low, "ci95_high": ci_high, "ci_status": ci_status,
                "n_carrier_patients": int(len(left)), "n_control_patients": int(len(right)),
                "low_support_fewer_than_10_patients_per_group": bool(
                    (0 < len(left) < 10) or (0 < len(right) < 10)
                ),
            })
    return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args) -> Path:
    results_dir = Path(args.results_dir).expanduser().resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Interpretability result directory not found: {results_dir}")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else results_dir / "grouped_categories"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Choose a new --output-dir.")

    concept_candidates = concept_path_candidates(results_dir, args.concept_path)
    concept_path = next((candidate for candidate in concept_candidates if candidate.is_file()), None)
    if concept_path is None:
        checked = "\n  ".join(str(path) for path in concept_candidates)
        raise FileNotFoundError(
            "OMOP CONCEPT.csv not found. Checked these paths:\n  "
            f"{checked}\nPass --concept-path or set OMOP_CONCEPT_PATH/OMOP_VOCAB_DIR."
        )
    relationship_path = Path(args.concept_relationship_path).expanduser() if args.concept_relationship_path else concept_path.with_name("CONCEPT_RELATIONSHIP.csv")
    if not relationship_path.is_file():
        raise FileNotFoundError(f"OMOP CONCEPT_RELATIONSHIP.csv not found: {relationship_path}")
    if args.concept_ancestor_path:
        print(
            "Ignoring --concept-ancestor-path: ATC grouping now uses the NLM RxClass API.",
            flush=True,
        )
    atc_cache_path = (
        Path(args.atc_cache_path).expanduser().resolve()
        if args.atc_cache_path
        else results_dir / "rxclass_atc_mapping_cache.csv"
    )
    bundled_gem = Path(__file__).resolve().with_name("2018_I9gem.txt")
    gem_path = (Path(args.gem_path).expanduser() if args.gem_path
                else bundled_gem if bundled_gem.is_file() else None)

    features, feature_paths = read_selected_features(results_dir)
    token_ids = set(features.concept_id.map(canonical_id)) - {""}
    concepts = read_concept_subset(concept_path, token_ids, args.chunk_size)
    # Relationship endpoints must be present even when a mapped concept was
    # not itself in the top-K token set.
    # Load only relevant concept IDs after an initial small streaming scan of
    # relationship rows. To avoid a full vocabulary load, collect the endpoints
    # linked to observed SNOMED or drug tokens, then read those records.
    # The helper needs endpoint vocabularies, so first scan relationship IDs.
    rel_sep = detect_delimiter(relationship_path)
    related_ids = set()
    for chunk in pd.read_csv(relationship_path, sep=rel_sep,
                             usecols=["concept_id_1", "concept_id_2", "relationship_id", "invalid_reason"],
                             dtype=str, chunksize=args.chunk_size, low_memory=False):
        chunk["concept_id_1"] = chunk.concept_id_1.map(canonical_id)
        chunk["concept_id_2"] = chunk.concept_id_2.map(canonical_id)
        chunk = chunk[(chunk.concept_id_1.isin(token_ids) | chunk.concept_id_2.isin(token_ids))
                      & chunk.relationship_id.str.lower().isin(["maps to", "mapped from"])]
        if "invalid_reason" in chunk:
            chunk = chunk[chunk.invalid_reason.fillna("").eq("")]
        related_ids.update(chunk.concept_id_1)
        related_ids.update(chunk.concept_id_2)
    related_ids.discard("")
    if related_ids - token_ids:
        related_concepts = read_concept_subset(concept_path, related_ids - token_ids, args.chunk_size)
        concepts = pd.concat([concepts, related_concepts], ignore_index=True).drop_duplicates("concept_id", keep="first")
    # Add ICD chapter concepts named in the vocabulary. ATC category labels
    # come from the fixed WHO first-level group list, not Athena.
    sep = detect_delimiter(concept_path)
    for chunk in pd.read_csv(concept_path, sep=sep,
                             usecols=lambda c: c in {"concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_code", "concept_class_id", "standard_concept", "invalid_reason"},
                             dtype=str, chunksize=args.chunk_size, low_memory=False):
        vocabulary = chunk.vocabulary_id.astype(str).str.upper()
        concept_class = chunk.concept_class_id.astype(str).str.lower()
        chapter_mask = vocabulary.isin({"ICD10", "ICD10CM"}) & concept_class.str.contains(
            "icd10 chapter", na=False
        )
        mask = chapter_mask
        if "invalid_reason" in chunk:
            mask &= chunk.invalid_reason.fillna("").eq("")
        if mask.any():
            concepts = pd.concat([concepts, chunk.loc[mask]], ignore_index=True).drop_duplicates(
                "concept_id", keep="first"
            )

    # If ICD-9-CM tokens are present, require the user to supply the official
    # forward diagnosis GEM file. This prevents silently substituting OMOP's
    # unrelated vocabulary mappings for the agreed CMS GEM strategy.
    meta = concepts.set_index("concept_id").to_dict("index")
    feature_vocab = features.set_index("medrep_row").vocabulary_id.to_dict() if "vocabulary_id" in features else {}
    has_icd9 = any(
        str(meta.get(canonical_id(r.concept_id), {}).get("vocabulary_id") or feature_vocab.get(int(r.medrep_row), "")).upper() == "ICD9CM"
        for r in features.itertuples(index=False)
    )
    if has_icd9 and gem_path is None:
        raise ValueError("ICD-9-CM tokens are present. Pass --gem-path with the official CMS ICD-9-CM to ICD-10-CM diagnosis GEM file.")

    mapping, mapping_status, category_reference, api_summary = build_category_map(
        features,
        concepts,
        relationship_path,
        gem_path,
        args.chunk_size,
        atc_cache_path,
        args.rxclass_delay_seconds,
        args.rxclass_timeout_seconds,
        args.refresh_atc_cache,
    )
    drug_rows = mapping_status.domain_id.astype(str).str.lower().eq("drug")
    drug_status_counts = mapping_status.loc[drug_rows, "mapping_status"].value_counts().to_dict()
    print(
        "RxClass ATCPROD mapping: "
        f"{int(category_reference.category_type.eq('atc_level1').sum()):,} ATC level-1 groups; "
        f"{int(drug_rows.sum()):,} drug tokens; "
        f"{int(mapping_status.loc[drug_rows, 'n_standard_drug_targets'].gt(0).sum()):,} with standard drug targets; "
        f"{int(mapping_status.loc[drug_rows, 'n_rxnorm_rxcuis'].gt(0).sum()):,} with RxNorm RxCUIs; "
        f"{int(mapping.loc[mapping.category_type.eq('atc_level1'), 'medrep_row'].nunique()):,} mapped to ATC level 1; "
        f"{api_summary['cache_hits']:,} cache hits, {api_summary['api_requests']:,} API requests, "
        f"{api_summary['api_errors']:,} API errors. Statuses: {drug_status_counts}",
        flush=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(output / "token_category_map.csv", index=False)
    mapping_status.to_csv(output / "token_mapping_status.csv", index=False)
    category_reference.to_csv(output / "category_reference.csv", index=False)

    summary_index = []
    found_analysis = False
    for period, cohort, subgroup, folder in discover_analysis_folders(results_dir):
        found_analysis = True
        group_features = read_group_features(folder, subgroup, features)
        group_features["medrep_row"] = pd.to_numeric(group_features.medrep_row, errors="raise").astype(int)
        # Reuse the global row-to-category map but restrict mapping coverage to
        # this saved feature universe.
        group_map = mapping[mapping.medrep_row.isin(set(group_features.medrep_row))].copy()
        source_folder = folder.parent.parent if subgroup == "controls" else folder
        subject_ids = None
        if subgroup == "controls":
            patients = pd.read_csv(folder / "patients.csv", dtype={"subject_id": str})
            subject_ids = set(patients.subject_id.astype(str))
        patient_scores = load_method_observations(source_folder, group_features, group_map, subject_ids)
        ref = category_reference.copy()
        # Keep ATC and ICD rows separate in files, while retaining zero-support
        # vocabulary categories with missing estimates (never fabricated zeros).
        summaries = summarize_category_scores(patient_scores, ref, group_map,
                                              args.bootstrap_repetitions, args.seed)
        destination = output / period / cohort / subgroup
        destination.mkdir(parents=True, exist_ok=True)
        patient_scores.to_csv(destination / "patient_category_scores.csv.gz", index=False, compression="gzip")
        summaries[summaries.category_type == "icd10_chapter"].to_csv(destination / "icd10_chapter_summary.csv", index=False)
        summaries[summaries.category_type == "atc_level1"].to_csv(destination / "atc_level1_summary.csv", index=False)
        summaries.to_csv(destination / "category_attribution_summary.csv", index=False)
        group_map.to_csv(destination / "token_category_map.csv", index=False)
        plot_ranked_category_metrics(summaries, destination)
        if subgroup not in {"all_patients", "controls"}:
            controls_scores_path = output / period / cohort / "controls" / "patient_category_scores.csv.gz"
            if controls_scores_path.is_file():
                controls_scores = pd.read_csv(controls_scores_path)
                differences = compare_carrier_control(patient_scores, controls_scores, ref,
                                                      args.bootstrap_repetitions, args.seed)
                differences.to_csv(destination / "category_carrier_minus_control.csv", index=False)
        for cat_type, filename in (("icd10_chapter", "icd10_chapter_summary.csv"), ("atc_level1", "atc_level1_summary.csv")):
            section = summaries[summaries.category_type == cat_type]
            summary_index.append({"model": period, "cohort": cohort, "subgroup": subgroup,
                                  "category_type": cat_type, "file": str((destination / filename).relative_to(output)),
                                  "categories_with_patient_scores": int(section.groupby("category_code").n_patients.max().gt(0).sum()),
                                  "categories_in_reference": int(len(section))})

    if not found_analysis:
        raise FileNotFoundError(
            f"No saved interpretability analysis folders found under {results_dir}. "
            "Pass the analysis output directory created by run_all_interpretability.py; it should "
            "contain analysis_config.json and the saved *_patient_tokens.parquet files."
        )

    pd.DataFrame(summary_index).to_csv(output / "summary_index.csv", index=False)
    metadata = {
        "results_dir": str(results_dir),
        "concept_path": str(concept_path.resolve()),
        "concept_relationship_path": str(relationship_path.resolve()),
        "atc_cache_path": str(atc_cache_path.resolve()),
        "atc_api": {
            "provider": "NLM RxClass",
            "relationship_source": RXCLASS_RELATIONSHIP_SOURCE,
            "endpoint": RXCLASS_API_URL,
            "classification": "RxNorm product-level ATCPROD classes; ATC Level 1 is the first character of each returned class code.",
            **api_summary,
        },
        "gem_path": str(gem_path.resolve()) if gem_path else None,
        "gem_sha256": sha256_file(gem_path) if gem_path and gem_path.is_file() else None,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": args.seed,
        "confidence_interval": "95% percentile bootstrap over analyzed patients; CI omitted for fewer than two patients. Counts are descriptive tallies and do not have confidence intervals.",
        "estimator": "Average repeated occurrences within patient/MedRep token; average mapped token scores within patient/category; average patient category scores with equal patient weight.",
        "mapping_rules": {
            "icd10cm": "Official ICD-10-CM chapter code ranges; chapter labels from OMOP ICD10 Chapter concepts when available, otherwise the standard chapter title fallback.",
            "icd9cm": "Every target in the supplied CMS ICD-9-CM to ICD-10-CM diagnosis GEM file; rows marked no-map are excluded; target chapters are assigned by ICD-10-CM range.",
            "snomed": "Every ICD-10-CM target represented by an OMOP Mapped from relationship (or its inverse Maps to row), then chapter by code range.",
            "drug": "Map each token to every standard drug target. Query NLM RxClass ATCPROD for each unique core RxNorm RxCUI, cache the returned product-level ATC classes, and assign each returned class to the ATC level-1 group given by its first character. RxNorm Extension targets without a core RxNorm RxCUI are reported as unsupported by this API mapping.",
            "many_to_many": "A token is assigned to every matched category. Duplicate routes to the same token/category pair are deduplicated.",
        },
        "counts": {
            "unique_medrep_tokens": int(features.medrep_row.nunique()),
            "mapped_token_category_pairs": int(len(mapping)),
            "unmapped_tokens": int(mapping_status.mapping_status.ne("mapped").sum()),
            "icd_chapters_in_reference": int(category_reference.category_type.eq("icd10_chapter").sum()),
            "atc_level1_groups_in_reference": int(category_reference.category_type.eq("atc_level1").sum()),
        },
        "input_feature_files": [str(p.resolve()) for p in feature_paths],
        "note": "Attributions are grouped descriptive explanations of the existing binary model output, not new category-level prediction scores. Each analysis subgroup folder contains separate ranked PNG plots for attention_over_uniform, logit_delta, and signed_ig; categories are ordered by descending mean and plotted with 95% patient-bootstrap confidence intervals when estimable.",
    }
    (output / "grouping_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved grouped attribution summaries to {output}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True,
                        help="Interpretability output root, period folder, or analysis folder containing saved attribution files.")
    parser.add_argument("--output-dir", help="New output directory; default: RESULTS_DIR/grouped_categories.")
    parser.add_argument("--concept-path", help="OMOP CONCEPT.csv; defaults to the path saved in analysis_config.json.")
    parser.add_argument("--concept-relationship-path", help="OMOP CONCEPT_RELATIONSHIP.csv; defaults beside CONCEPT.csv.")
    parser.add_argument("--concept-ancestor-path", help=argparse.SUPPRESS)
    parser.add_argument(
        "--atc-cache-path",
        help="Persistent RxCUI-to-ATCPROD CSV cache; default: RESULTS_DIR/rxclass_atc_mapping_cache.csv.",
    )
    parser.add_argument(
        "--refresh-atc-cache",
        action="store_true",
        help="Query RxClass again for every RxCUI instead of reusing cached results.",
    )
    parser.add_argument(
        "--rxclass-delay-seconds",
        type=float,
        default=0.1,
        help="Minimum spacing between RxClass API requests (default: 0.1 seconds).",
    )
    parser.add_argument(
        "--rxclass-timeout-seconds",
        type=float,
        default=30.0,
        help="Timeout for each RxClass API request (default: 30 seconds).",
    )
    parser.add_argument("--gem-path", help="Optional CMS ICD-9-CM to ICD-10-CM diagnosis GEM file; defaults to the bundled 2018_I9gem.txt, if present.")
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=200000)
    args = parser.parse_args(argv)
    if args.bootstrap_repetitions < 100:
        parser.error("--bootstrap-repetitions must be at least 100")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.rxclass_delay_seconds < 0.05:
        parser.error("--rxclass-delay-seconds must be at least 0.05 to respect the RxClass API rate limit")
    if args.rxclass_timeout_seconds <= 0:
        parser.error("--rxclass-timeout-seconds must be positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
