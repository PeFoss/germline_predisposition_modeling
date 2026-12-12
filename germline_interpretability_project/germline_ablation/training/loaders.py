"""Reproducibly shuffled training loaders and fixed evaluation loaders."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader


def make_loader(dataset, cfg, collator, training):
    generator = torch.Generator().manual_seed(cfg.seed)
    options = dict(
        batch_size=cfg.train_batch_size if training else cfg.eval_batch_size,
        shuffle=training,
        num_workers=cfg.workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    if cfg.workers > 0:
        options["prefetch_factor"] = 2
    # No persistent worker pools survive between the 18 experiments.
    return DataLoader(dataset, **options)
