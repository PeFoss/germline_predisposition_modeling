"""One prevalence-ranked feature universe per model/cohort, reused by every test."""

from collections import Counter
import numpy as np
import pandas as pd


def select_features(records, top_k):
    patients = Counter()
    occurrences = Counter()
    for record in records:
        patients.update(set(record.rows))
        occurrences.update(record.rows)
    ordered = sorted(patients, key=lambda row: (-patients[row], -occurrences[row], row))
    if top_k > 0:
        ordered = ordered[:top_k]
    return pd.DataFrame(
        [
            {
                "medrep_row": int(row),
                "frequency_rank": rank,
                "patient_count": patients[row],
                "occurrence_count": occurrences[row],
                "prevalence": patients[row] / len(records),
            }
            for rank, row in enumerate(ordered, 1)
        ],
        columns=["medrep_row", "frequency_rank", "patient_count", "occurrence_count", "prevalence"],
    )


def annotate_features(lookup, concept_path, rows):
    from germline_ablation.data.medrep import canonical_concept_id, _detect_delimiter

    wanted = set(map(int, rows))
    row_to_concept = {}
    for concept, row in lookup.concept_to_row.items():
        if int(row) in wanted:
            row_to_concept.setdefault(int(row), str(concept))
    wanted_ids = set(row_to_concept.values())
    delimiter = _detect_delimiter(concept_path)
    available = pd.read_csv(concept_path, sep=delimiter, nrows=0).columns
    columns = [
        c
        for c in ["concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_code"]
        if c in available
    ]
    metadata = {}
    for chunk in pd.read_csv(
        concept_path, sep=delimiter, usecols=columns, dtype=str, chunksize=200000
    ):
        chunk["concept_id"] = chunk.concept_id.map(canonical_concept_id)
        chosen = chunk[chunk.concept_id.isin(wanted_ids)]
        for item in chosen.fillna("").to_dict("records"):
            metadata.setdefault(item["concept_id"], item)
    return pd.DataFrame(
        [
            {
                "medrep_row": row,
                "concept_id": row_to_concept.get(row, ""),
                **{
                    c: metadata.get(row_to_concept.get(row, ""), {}).get(c, "")
                    for c in ["concept_name", "domain_id", "vocabulary_id", "concept_code"]
                },
            }
            for row in sorted(wanted)
        ],
        columns=[
            "medrep_row",
            "concept_id",
            "concept_name",
            "domain_id",
            "vocabulary_id",
            "concept_code",
        ],
    )


def presence_matrix(records, feature_rows):
    mapping = {int(row): index for index, row in enumerate(feature_rows)}
    result = np.zeros((len(records), len(mapping)), dtype=bool)
    for index, record in enumerate(records):
        for row in set(record.rows):
            if row in mapping:
                result[index, mapping[row]] = True
    return result
