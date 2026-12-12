"""Persistent CPU token caches shared across otherwise independent model runs."""

from __future__ import annotations

import json
from ..utils.serialization import digest
from .records import build_patient_record
from .tokenization import tokenize_ehr


class TokenCache:
    """Cache CPU tokens once per distinct input, then share across all models.

    GPU outputs are never cached, so each backbone remains trainable. SQLite
    keeps large cohorts on disk rather than retaining several full text copies.
    Only the parent process accesses MEDS; workers read this completed cache.
    """

    def __init__(self, root, signature):
        import sqlite3

        directory = root / "_token_cache" / signature
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "tokens.sqlite"
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS surveys (subject_id INTEGER PRIMARY KEY, ids TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS ehr (record_key TEXT, subject_id INTEGER, ids TEXT NOT NULL, positions TEXT NOT NULL, rows TEXT NOT NULL, PRIMARY KEY(record_key, subject_id))"
        )
        self.connection.commit()

    @staticmethod
    def record_key(experiment):
        return digest({"period": experiment.period, "tables": sorted(experiment.tables)})[:20]

    def prepare(self, experiment, ids, cohort, cfg, database, lookup, tokenizers):
        ids = sorted(set(ids))
        if experiment.use_survey:
            existing = {r[0] for r in self.connection.execute("SELECT subject_id FROM surveys")}
            missing = [s for s in ids if s not in existing]
            for start in range(0, len(missing), 64):
                subjects = missing[start : start + 64]
                tokens = tokenizers["survey"](
                    [cohort.surveys[s] for s in subjects],
                    truncation=True,
                    max_length=cfg.max_survey_tokens,
                    padding=False,
                    return_attention_mask=False,
                )["input_ids"]
                self.connection.executemany(
                    "INSERT OR IGNORE INTO surveys VALUES (?, ?)",
                    [(s, json.dumps(list(map(int, t)))) for s, t in zip(subjects, tokens)],
                )
                if start % 4096 == 0:
                    self.connection.commit()
            self.connection.commit()
            print(f"Survey cache: prepared {len(missing):,} new records.", flush=True)
        if experiment.use_ehr:
            key = self.record_key(experiment)
            existing = {
                r[0]
                for r in self.connection.execute(
                    "SELECT subject_id FROM ehr WHERE record_key=?", (key,)
                )
            }
            missing = [s for s in ids if s not in existing]
            zero_mapped = 0
            for index, subject_id in enumerate(missing, 1):
                cutoff = (
                    cohort.cutoff_dates.get(subject_id)
                    if experiment.period == "pre_malignancy"
                    else None
                )
                text, rows = build_patient_record(
                    database[subject_id], lookup, experiment.tables, cutoff, cfg.max_events
                )
                tokens, retained = tokenize_ehr(text, rows, tokenizers["ehr"], cfg.max_ehr_tokens)
                positions = [p for p, _ in retained]
                retained_rows = [r for _, r in retained]
                zero_mapped += not retained_rows
                self.connection.execute(
                    "INSERT OR IGNORE INTO ehr VALUES (?, ?, ?, ?, ?)",
                    (
                        key,
                        subject_id,
                        json.dumps(tokens),
                        json.dumps(positions),
                        json.dumps(retained_rows),
                    ),
                )
                if index % 2000 == 0:
                    self.connection.commit()
                    print(
                        f"EHR cache {experiment.period}/{experiment.tables}: {index:,}/{len(missing):,}",
                        flush=True,
                    )
            self.connection.commit()
            print(
                f"EHR cache: {len(missing):,} new records; {zero_mapped:,} contain no retained mapped clinical concepts (kept in cohort).",
                flush=True,
            )

    def close(self):
        self.connection.close()
