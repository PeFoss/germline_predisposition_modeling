"""Table-specific EHR histories, fixed demographic context, and temporal censoring."""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
from ..config.constants import (
    DEMOGRAPHIC_CODE_MAP,
    INTERPRETABLE_DEMOGRAPHIC_TEXT,
    MEDREP_TOKEN,
    VISIT_END_TOKEN,
)
from .medrep import extract_vocab_and_source_code


def safe_text(value):
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).replace("\n", " ").replace("\r", " ").strip()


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
        match = re.match("^(\\d{4}-\\d{2}-\\d{2})", value)
        return match.group(1) if match else "UNKNOWN_DATE"


def get_visit_key(meds_event, properties):
    """
    Prefer an explicit visit/encounter ID. If unavailable, use calendar date
    for grouping. The visit date enters the model, but time-of-day does not.
    """
    for key in ("visit_occurrence_id", "visit_id", "encounter_id", "encounter"):
        value = _clean_visit_id(properties.get(key))
        if value is not None:
            return ("visit", value)
    event_time = meds_event.time
    if event_time is None:
        return ("unknown", "")
    try:
        return ("date", event_time.date().isoformat())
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
    return " ".join((part for part in parts if part))


def build_patient_record(subject, lookup, tables, cutoff, max_events):
    """Retain selected-table MedRep concepts with the original visit/date format."""
    visits, demographics = {}, []
    cutoff_string = cutoff.isoformat() if cutoff else None
    for event in subject.events:
        properties = dict(event)
        table = properties.get("table")
        code = safe_text(event.code)
        if table == "person" or code in DEMOGRAPHIC_CODE_MAP or code == "MEDS_BIRTH":
            text = format_prefixed_person_event(event, properties)
            if text:
                demographics.append(text)
            continue
        if table not in tables:
            continue
        date = get_event_date(event)
        if cutoff_string and (date == "UNKNOWN_DATE" or date >= cutoff_string):
            continue
        vocabulary, source = extract_vocab_and_source_code(event, properties)
        row = lookup.lookup(vocabulary, source)
        if row is None:
            continue
        key = get_visit_key(event, properties)
        visit = visits.setdefault(key, {"date": date, "rows": []})
        # A visit ID can span several dates; use its earliest retained date.
        visit["date"] = min(visit["date"], date)
        visit["rows"].append(int(row))
    ordered = sorted(visits.values(), key=lambda v: v["date"])
    lines, rows = [], []
    for visit in ordered:
        keep = visit["rows"][: max(0, max_events - len(rows))]
        if not keep:
            break
        lines.append(visit["date"] + " " + " ".join([MEDREP_TOKEN] * len(keep) + [VISIT_END_TOKEN]))
        rows.extend(keep)
    sections = list(dict.fromkeys(demographics)) + lines
    return "\n".join(sections), rows
