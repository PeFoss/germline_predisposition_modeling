"""Shared genes, table definitions, special tokens, and EHR text."""

from __future__ import annotations


GENE_NAMES = ['SDHB', 'MUTYH', 'MSH2', 'MSH6', 'BARD1', 'MLH1', 'MITF', 'SDHA',
       'MSH3', 'APC', 'RAD50', 'PMS2', 'POT1', 'WRN', 'NBN', 'RECQL4',
       'CDKN2A', 'RET', 'POLE', 'BRCA2', 'BLM', 'PALB2', 'TP53', 'NF1',
       'RAD51D', 'BRCA1', 'RAD51C', 'BRIP1', 'CHEK2']

NUM_GENES = len(GENE_NAMES)
MEDREP_TOKEN, VISIT_END_TOKEN = "<MEDREP>", "<VISIT_END>"
BASE_TABLES = ("condition", "drug_exposure")
TABLE_CONFIGS = {
    "medications_only": ("drug_exposure",),
    "diagnosis_only": ("condition",),
    "medications_diagnosis_measurements": (*BASE_TABLES, "measurement"),
    "medications_diagnosis_procedures": (*BASE_TABLES, "procedure"),
}
TABLE_LABELS = {
    "medications_only": "Medications",
    "diagnosis_only": "Diagnosis",
    "medications_diagnosis_measurements": "Medications + diagnosis\n+ measurements",
    "medications_diagnosis_procedures": "Medications + diagnosis\n+ procedures",
}
DEMOGRAPHIC_CODE_MAP = {
    "PPI/GenderIdentity_Woman": "Gender/F",
    "PPI/GenderIdentity_Man": "Gender/M",
    "PPI/WhatRaceEthnicity_Asian": "Race/2",
    "PPI/WhatRaceEthnicity_Black": "Race/3",
    "PPI/WhatRaceEthnicity_White": "Race/5",
}
INTERPRETABLE_DEMOGRAPHIC_TEXT = {
    "Ethnicity/Hispanic": "Ethnicity: Hispanic or Latino",
    "Ethnicity/Not Hispanic": "Ethnicity: Not Hispanic",
    "Gender/F": "Gender: Female",
    "Gender/M": "Gender: Male",
    "Gender/O": "Gender: Other",
    "Race/1": "Race: American Indian or Alaska Native",
    "Race/2": "Race: Asian",
    "Race/3": "Race: Black or African American",
    "Race/4": "Race: Native Hawaiian or Other Pacific Islander",
    "Race/5": "Race: White",
    "AoU_General/GenderIdentity_GeneralizedDiffGender": "Gender identity: Gender diverse",
}
