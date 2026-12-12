"""Read-only cached patient datasets safe to reopen inside DataLoader workers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from .cache import TokenCache


class CachedPatientDataset(Dataset):
    def __init__(self, cache_path, experiment, ids, cohort):
        self.path = str(cache_path)
        self.experiment = experiment
        self.ids = list(ids)
        self.labels = np.asarray([cohort.labels[s] for s in ids], dtype=np.float32)
        self.genes = np.stack([cohort.gene_labels[s] for s in ids]).astype(np.float32)
        self._connection = None
        self._pid = None

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_connection"] = state["_pid"] = None
        return state

    def __getitem__(self, index):
        import sqlite3

        if self._connection is None or self._pid != os.getpid():
            self._connection = sqlite3.connect(Path(self.path).as_uri() + "?mode=ro", uri=True)
            self._pid = os.getpid()
        subject_id = self.ids[index]
        item = {
            "subject_id": subject_id,
            "labels": self.labels[index],
            "gene_labels": self.genes[index],
        }
        if self.experiment.use_survey:
            row = self._connection.execute(
                "SELECT ids FROM surveys WHERE subject_id=?", (subject_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Missing cached survey for {subject_id}")
            item["survey_input_ids"] = json.loads(row[0])
        if self.experiment.use_ehr:
            row = self._connection.execute(
                "SELECT ids, positions, rows FROM ehr WHERE record_key=? AND subject_id=?",
                (TokenCache.record_key(self.experiment), subject_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Missing cached EHR for {subject_id}")
            item["ehr_input_ids"], item["positions"], item["rows"] = map(json.loads, row)
        return item
