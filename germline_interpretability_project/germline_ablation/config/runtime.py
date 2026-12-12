"""Serializable model-run settings and compatibility fingerprints."""

from __future__ import annotations

from dataclasses import asdict
import importlib.metadata
import platform
import torch
from .constants import GENE_NAMES
from ..utils.serialization import digest


def run_configuration(experiment, cfg, cohort, device):
    config = {
        "experiment": asdict(experiment),
        "settings": asdict(cfg),
        "genes": GENE_NAMES,
        "cohort_signature": cohort.signature,
        "training_cohort": "cancer_and_non_cancer" if experiment.train_non_cancer else "cancer",
        "fixed_demographics_in_ehr": experiment.use_ehr,
        "ehr_input_format": "demographics_then_visits_no_task_prefix" if experiment.use_ehr else None,
        "surveys_unrestricted_in_time": experiment.use_survey,
        "medrep_projection": (
            "trainable_768_to_768_linear_identity_initialization"
            if experiment.projection
            else "identity_no_parameters"
        ),
        "checkpoint_selection": "cancer_validation_pr_auc",
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "meds_reader": importlib.metadata.version("meds-reader"),
            "device_type": device.type,
            "backbone_dtype": (
                "bfloat16"
                if device.type == "cuda" and torch.cuda.is_bf16_supported()
                else "float32"
            ),
        },
    }
    config["run_signature"] = digest(config)
    return config
