"""Stage-specific optimizer groups and cosine learning-rate schedules."""

from __future__ import annotations

import math
import torch


def optimizer_for_stage(model, cfg, train_backbones, n_steps):
    backbone_ids = {id(p) for backbone in model.backbones() for p in backbone.parameters()}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    head_scale = cfg.stage2_head_lr_scale if train_backbones and cfg.frozen_epochs > 0 else 1.0
    groups = [{"params": head, "lr": cfg.head_lr * head_scale, "name": "heads"}]
    if train_backbones:
        for name, backbone in [("ehr", model.ehr_backbone), ("survey", model.survey_backbone)]:
            if backbone is not None:
                groups.append(
                    {"params": list(backbone.parameters()), "lr": cfg.backbone_lr, "name": name}
                )
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    actual = [id(p) for group in groups for p in group["params"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError("Optimizer parameters are duplicated or missing.")
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 0.5 * (1 + math.cos(math.pi * min(step / max(1, n_steps), 1.0))),
    )
    return optimizer, scheduler
