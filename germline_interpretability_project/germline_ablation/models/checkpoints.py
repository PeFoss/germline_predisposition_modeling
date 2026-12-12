"""Atomic full-model checkpoints and self-contained inference reloads."""

from __future__ import annotations

import json
from pathlib import Path
import torch
from ..config import Settings, Experiment
from .classifier import GermlineClassifier


def save_checkpoint(model, path, epoch, cancer_validation_pr_auc):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "cancer_validation_pr_auc": float(cancer_validation_pr_auc),
        },
        temporary,
    )
    temporary.replace(path)


def load_trained_model(folder, device="cpu", checkpoint="best_model.pt"):
    """Reload the saved full model without downloading pretrained weights.

    from germline_ablation.models.checkpoints import load_trained_model
    model, tokenizers, config = load_trained_model(model_folder)
    Tokenization / MedRep lookup at inference follows the saved configuration.
    """
    from transformers import AutoConfig, AutoTokenizer

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    cfg = Settings(**config["settings"])
    values = dict(config["experiment"])
    values["tables"] = tuple(values["tables"])
    experiment = Experiment(**values)
    tokenizers, backbone_configs = {}, {}
    for modality, active in [("ehr", experiment.use_ehr), ("survey", experiment.use_survey)]:
        if active:
            tokenizers[modality] = AutoTokenizer.from_pretrained(folder / f"{modality}_tokenizer")
            backbone_configs[modality] = AutoConfig.from_pretrained(
                folder / f"{modality}_backbone_config"
            )
    model = GermlineClassifier(cfg, experiment, tokenizers, backbone_configs=backbone_configs)
    saved = torch.load(folder / checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device).eval(), tokenizers, config
