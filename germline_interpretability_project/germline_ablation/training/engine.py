"""Fit one model with frozen-backbone warmup, fine-tuning, selection, and test evaluation."""

from __future__ import annotations

import gc
import json
import math
import time
import numpy as np
import pandas as pd
import torch
from ..data.collators import BatchCollator
from ..data.datasets import CachedPatientDataset
from ..models.classifier import GermlineClassifier
from ..models.checkpoints import save_checkpoint
from ..evaluation.loop import evaluate, model_inputs
from ..reporting.logs import log_metrics
from ..utils.reproducibility import seed_everything
from ..utils.serialization import write_json, json_safe
from .loaders import make_loader
from .optimization import optimizer_for_stage


def train_experiment(
    experiment, cfg, cohort, cache, tokenizers, lookup, device, folder, run_config
):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", run_config)
    started = time.monotonic()
    ids = cohort.ids_for(experiment)
    collator = BatchCollator(
        ehr_pad=tokenizers["ehr"].pad_token_id if experiment.use_ehr else 0,
        survey_pad=tokenizers["survey"].pad_token_id if experiment.use_survey else 0,
        embeddings_path=cfg.medrep_paths()["embeddings_path"] if experiment.use_ehr else None,
    )
    datasets = {
        name: CachedPatientDataset(cache.path, experiment, subjects, cohort)
        for name, subjects in ids.items()
    }
    loaders = {
        name: make_loader(data, cfg, collator, training=(name == "train"))
        for name, data in datasets.items()
    }
    seed_everything(cfg.seed)
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = GermlineClassifier(cfg, experiment, tokenizers, dtype=dtype).to(device)
    for modality, active in [("ehr", experiment.use_ehr), ("survey", experiment.use_survey)]:
        if active:
            tokenizers[modality].save_pretrained(folder / f"{modality}_tokenizer")
            getattr(model, f"{modality}_backbone").config.save_pretrained(
                folder / f"{modality}_backbone_config"
            )
    best_score, selected_epoch = -math.inf, None
    best_validation, last_validation = None, None
    frozen = min(cfg.frozen_epochs, cfg.epochs)
    stages = [("frozen_backbones", frozen, False), ("full_finetune", cfg.epochs - frozen, True)]
    epoch = 0
    # Reset stochastic training streams after model initialization. All models
    # start from fresh pretrained weights, never a previous experiment's model.
    seed_everything(cfg.seed)
    with (folder / "training.log").open("w", buffering=1) as log_file, (
        folder / "epoch_metrics.jsonl"
    ).open("w", buffering=1) as history:

        def log(message, console=True):
            log_file.write(str(message) + "\n")
            if console:
                print(message, flush=True)

        log(f"Experiment: {experiment.experiment_id}")
        for stage, epochs, train_backbones in stages:
            if not epochs:
                continue
            model.set_backbones_trainable(train_backbones)
            optimizer, scheduler = optimizer_for_stage(
                model, cfg, train_backbones, len(loaders["train"]) * epochs
            )
            log(
                f"Stage={stage} | epochs={epochs} | trainable_parameters={sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
            )
            for stage_epoch in range(1, epochs + 1):
                epoch += 1
                model.train()
                if not train_backbones:
                    for backbone in model.backbones():
                        backbone.eval()
                total_loss, n = 0.0, 0
                for step, batch in enumerate(loaders["train"], 1):
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(**model_inputs(batch, device))
                    loss = outputs["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite training loss at epoch={epoch}, step={step}"
                        )
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    count = len(batch["labels"])
                    total_loss += float(loss.detach()) * count
                    n += count
                    if step == 1 or step % cfg.log_every == 0:
                        log(
                            f'Epoch {epoch}/{cfg.epochs} | {stage} {stage_epoch}/{epochs} | step={step}/{len(loaders["train"])} | loss={float(loss.detach()):.6f}'
                        )
                    del batch, outputs, loss
                validation = {}
                for group in ("cancer", "non_cancer"):
                    validation[group], _ = evaluate(model, loaders[f"{group}_validation"], device)
                    log_metrics(log, f"{group}_validation epoch={epoch}", validation[group])
                last_validation = validation
                score = validation["cancer"]["pr_auc"]
                if selected_epoch is None or (math.isfinite(score) and score > best_score):
                    selected_epoch = epoch
                    best_score = score if math.isfinite(score) else -math.inf
                    best_validation = validation
                    save_checkpoint(model, folder / "best_model.pt", epoch, score)
                save_checkpoint(model, folder / "last_model.pt", epoch, score)
                history.write(
                    json.dumps(
                        json_safe(
                            {
                                "epoch": epoch,
                                "stage": stage,
                                "train_loss": total_loss / n,
                                "validation": validation,
                                "selected_epoch_so_far": selected_epoch,
                            }
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
            # Free the old Adam states before constructing the next stage's optimizer.
            del optimizer, scheduler
        saved = torch.load(folder / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        del saved
        test, predictions = {}, {}
        for group in ("cancer", "non_cancer"):
            test[group], arrays = evaluate(model, loaders[f"{group}_test"], device)
            predictions.update({f"{group}_test_{name}": values for name, values in arrays.items()})
            log_metrics(log, f"{group}_test selected_epoch={selected_epoch}", test[group])
        metrics = {
            "experiment_id": experiment.experiment_id,
            "selected_epoch": selected_epoch,
            "checkpoint_selection": "cancer_validation_pr_auc",
            "validation": best_validation,
            "last_epoch_validation": last_validation,
            "test": test,
            "elapsed_seconds": time.monotonic() - started,
        }
        final_lines = [
            f"Experiment: {experiment.experiment_id}",
            f"Selected checkpoint: best_model.pt, epoch {selected_epoch} (cancer-validation PR-AUC)",
            "PR-AUC definition: average precision; surveys are unrestricted in time.",
        ]

        def final_log(message, console=False):
            final_lines.append(message)

        for split in ("validation", "test"):
            for group in ("cancer", "non_cancer"):
                log_metrics(final_log, f"{group}_{split}", metrics[split][group])
        (folder / "final_validation_and_test_metrics.log").write_text("\n".join(final_lines) + "\n")
        np.savez_compressed(folder / "predictions.npz", **predictions)
        per_gene = [
            {"split": split, "cohort": group, "gene": gene, **m}
            for split in ("validation", "test")
            for group in ("cancer", "non_cancer")
            for gene, m in metrics[split][group]["per_gene"].items()
        ]
        pd.DataFrame(per_gene).to_csv(folder / "per_gene_metrics.csv", index=False)
        write_json(folder / "metrics.json", metrics)
        # Written last: --resume never mistakes a partially saved run for a complete model.
        write_json(
            folder / "completed.json",
            {"run_signature": run_config["run_signature"], "selected_epoch": selected_epoch},
        )
    del model, loaders, datasets, collator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return json_safe(metrics)
