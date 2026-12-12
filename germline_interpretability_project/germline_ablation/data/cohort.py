"""Patient eligibility, cohort definitions, labels, and shared split metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from ..config.constants import GENE_NAMES
from ..utils.serialization import digest, write_json
from ..utils.reproducibility import source_fingerprint
from .labels import make_gene_label
from .splits import split_subjects
from .parquet import read_parquet_compatible


@dataclass
class Cohort:
    labels: dict
    gene_labels: dict
    surveys: dict
    cutoff_dates: dict
    splits: dict
    signature: str

    def ids_for(self, experiment):
        train = list(self.splits["cancer"]["train"])
        if experiment.train_non_cancer:
            train += self.splits["non_cancer"]["train"]
        result = {"train": sorted(train)}
        for group in ("cancer", "non_cancer"):
            for split in ("validation", "test"):
                result[f"{group}_{split}"] = self.splits[group][split]
        train_set = set(result["train"])
        holdouts = set().union(*(set(v) for k, v in result.items() if k != "train"))
        if train_set & holdouts:
            raise RuntimeError("Patient leakage between training and evaluation.")
        return result


def load_cohort(cfg, database, root):
    meds_ids = {int(s) for s in database}
    surveys = read_parquet_compatible(cfg.survey_path, columns=["person_id", "llm_event_text"])
    surveys = surveys.dropna(subset=["person_id"]).copy()
    surveys["person_id"] = surveys.person_id.astype(np.int64)
    surveys = surveys.drop_duplicates("person_id", keep="last")
    surveys["llm_event_text"] = surveys.llm_event_text.fillna("").astype(str)
    # A common EHR+survey intersection is intentional even for no-survey runs:
    # otherwise a modality ablation would also change the patient population.
    # The supplied script sets the survey Q1 threshold to zero; keep that behavior.
    survey_map = dict(zip(surveys.person_id, surveys.llm_event_text))
    entries = pd.read_csv(cfg.entries_path, usecols=["s", "gene_symbols", "label"])
    entries = entries.dropna(subset=["s"]).copy()
    entries["s"] = entries.s.astype(np.int64)
    if entries.s.duplicated().any():
        raise ValueError("The entries table must have exactly one row per patient.")
    eligible = meds_ids & set(survey_map) & set(entries.s)
    entries = entries[entries.s.isin(eligible)].copy()
    if not eligible:
        raise ValueError("No entries-table patients have both EHR and survey data.")
    empty = entries.gene_symbols.fillna("").astype(str).str.strip().isin(["", "[]"])
    entries.loc[empty, "label"] = None
    genes = {int(r.s): make_gene_label(r.label) for r in entries.itertuples(index=False)}
    for subject, vector in genes.items():
        if not np.isin(vector, [0, 1]).all():
            raise ValueError(f"Nonbinary gene labels for subject {subject}.")
    labels = {s: float(v.sum() > 0) for s, v in genes.items()}
    cancer = read_parquet_compatible(cfg.cancer_path, columns=["person_id", "condition_start_date"])
    cancer = cancer.dropna(subset=["person_id"]).copy()
    cancer["person_id"] = cancer.person_id.astype(np.int64)
    cancer["condition_start_date"] = pd.to_datetime(
        cancer.condition_start_date, errors="coerce"
    ).dt.date
    cancer_ids = eligible & set(cancer.person_id)
    cutoff = (
        cancer.dropna(subset=["condition_start_date"])
        .groupby("person_id")
        .condition_start_date.min()
        .to_dict()
    )
    # Validate before fitting any of the 18 models; never silently give a
    # supposedly pre-malignancy patient an unrestricted clinical history.
    missing = cancer_ids - set(cutoff)
    if missing:
        raise ValueError(
            f"{len(missing)} cancer patients lack condition_start_date; examples: {sorted(missing)[:10]}"
        )
    splits = {
        "cancer": split_subjects(cancer_ids, genes, cfg.cancer_split_seed),
        "non_cancer": split_subjects(eligible - cancer_ids, genes, cfg.non_cancer_split_seed),
    }
    rows, gene_counts = [], []
    for group, partitions in splits.items():
        seen = set()
        for split, ids in partitions.items():
            assert not (seen & set(ids))
            seen.update(ids)
            n_pos = sum(labels[s] for s in ids)
            print(
                f"{group} {split}: n={len(ids):,}, positives={int(n_pos):,}, prevalence={n_pos / len(ids):.6f}",
                flush=True,
            )
            rows.extend(
                {
                    "subject_id": s,
                    "cohort": group,
                    "split": split,
                    "label": int(labels[s]),
                    "first_malignancy_date": cutoff.get(s),
                }
                for s in ids
            )
            counts = np.stack([genes[s] for s in ids]).sum(axis=0)
            gene_counts.extend(
                {
                    "cohort": group,
                    "split": split,
                    "gene": gene,
                    "n_pos": int(count),
                    "n_patients": len(ids),
                    "prevalence": float(count / len(ids)),
                }
                for gene, count in zip(GENE_NAMES, counts)
            )
        if seen != (cancer_ids if group == "cancer" else eligible - cancer_ids):
            raise RuntimeError("Split coverage failed.")
    if set().union(*map(set, splits["cancer"].values())) & set().union(
        *map(set, splits["non_cancer"].values())
    ):
        raise RuntimeError("Cancer/non-cancer cohorts overlap.")
    split_frame = pd.DataFrame(rows)
    split_frame.to_csv(root / "split_assignments.csv", index=False)
    pd.DataFrame(gene_counts).to_csv(root / "split_gene_counts.csv", index=False)
    low = [r for r in gene_counts if r["split"] != "train" and r["n_pos"] == 0]
    if low:
        print(
            f"Note: {len(low)} cohort/split/gene combinations have no carriers; their AUCs will be undefined.",
            flush=True,
        )
    stats = {}
    for name, path in {
        "meds_database": cfg.meds_database,
        "survey": cfg.survey_path,
        "entries": cfg.entries_path,
        "cancer": cfg.cancer_path,
        **cfg.medrep_paths(),
    }.items():
        # The lookup cache is derived, and may be created during this run.
        if name == "cache_path":
            continue
        p = Path(path)
        stats[name] = (
            {"path": str(p.resolve()), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            if p.exists()
            else {"path": str(p.resolve()), "missing": True}
        )
    signature = digest(
        {
            "input_stats": stats,
            "splits": split_frame.to_csv(index=False),
            "genes": GENE_NAMES,
            "source_sha256": source_fingerprint(),
        }
    )
    write_json(
        root / "cohort_metadata.json",
        {
            "signature": signature,
            "input_stats": stats,
            "common_patient_eligibility": "entries AND MEDS AND survey; unchanged for every ablation",
            "survey_minimum_length": 0,
            "survey_timestamps_available": False,
            "pre_malignancy_definition": "cancer clinical EHR strictly before first malignancy; surveys and fixed demographic context unrestricted",
            "pr_auc_definition": "average_precision_score",
            "split_seeds": {
                "cancer": cfg.cancer_split_seed,
                "non_cancer": cfg.non_cancer_split_seed,
            },
        },
    )
    return Cohort(labels, genes, {s: survey_map[s] for s in eligible}, cutoff, splits, signature)
