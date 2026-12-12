"""Pad cached tokens and assemble batch-local, memory-mapped MedRep vectors."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class BatchCollator:
    ehr_pad: int = 0
    survey_pad: int = 0
    embeddings_path: str | None = None
    _embeddings: object = None

    def __getstate__(self):
        # Reopen the mmap in a spawned worker instead of pickling its contents.
        return {**self.__dict__, "_embeddings": None}

    def __call__(self, features):
        batch = {
            "subject_ids": torch.tensor([f["subject_id"] for f in features], dtype=torch.long),
            "labels": torch.tensor([f["labels"] for f in features], dtype=torch.float32),
            "gene_labels": torch.from_numpy(np.stack([f["gene_labels"] for f in features])),
        }
        for prefix, pad in [("ehr", self.ehr_pad), ("survey", self.survey_pad)]:
            name = f"{prefix}_input_ids"
            if name not in features[0]:
                continue
            lengths = [len(f[name]) for f in features]
            ids = torch.full((len(features), max(lengths)), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, feature in enumerate(features):
                ids[i, : lengths[i]] = torch.tensor(feature[name], dtype=torch.long)
                mask[i, : lengths[i]] = 1
            batch[name] = ids
            batch[f"{prefix}_attention_mask"] = mask
        if "ehr_input_ids" in batch:
            positions = [(i, p) for i, f in enumerate(features) for p in f["positions"]]
            rows = [r for f in features for r in f["rows"]]
            if self._embeddings is None:
                self._embeddings = np.load(self.embeddings_path, mmap_mode="r")
            batch["medrep_positions"] = torch.tensor(positions, dtype=torch.long).reshape(-1, 2)
            vectors = np.asarray(
                self._embeddings[np.asarray(rows, dtype=np.int64)], dtype=np.float32
            )
            batch["medrep_vectors"] = torch.from_numpy(vectors.copy())
        return batch
