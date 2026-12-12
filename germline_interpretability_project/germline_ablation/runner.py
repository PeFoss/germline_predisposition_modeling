"""Orchestrate the same 18 experiments sequentially, reusing completed runs and CPU caches."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import pandas as pd
import torch
from .config import Settings, build_experiments
from .config.constants import MEDREP_TOKEN, VISIT_END_TOKEN
from .config.runtime import run_configuration
from .data.cohort import load_cohort
from .data.cache import TokenCache
from .data.medrep import MedRepLookup
from .reporting.comparisons import write_comparisons
from .training.engine import train_experiment
from .utils.serialization import digest, write_json
from .utils.device import resolve_device


def run_suite(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError(
            "Run this sequential single-GPU suite with python, not multi-process torchrun."
        )
    cfg = Settings(
        **{
            name: getattr(args, name)
            for name in (
                "output_dir",
                "epochs",
                "frozen_epochs",
                "train_batch_size",
                "eval_batch_size",
                "workers",
                "seed",
                "gradient_checkpointing",
            )
        }
    )
    if (
        cfg.epochs < 1
        or cfg.frozen_epochs < 0
        or cfg.workers < 0
        or min(cfg.train_batch_size, cfg.eval_batch_size) < 1
    ):
        raise ValueError(
            "epochs/batch sizes must be positive; frozen_epochs/workers must be nonnegative."
        )
    experiments = build_experiments()
    wanted = set(args.experiment)
    known = {experiment.experiment_id for experiment in experiments}
    if wanted - known:
        raise ValueError(
            f"Unknown experiment IDs: {sorted(wanted - known)}; see --list-experiments."
        )
    selected = [e for e in experiments if not wanted or e.experiment_id in wanted]
    root = Path(cfg.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((root / e.experiment_id / "config.json").exists() for e in selected):
        raise FileExistsError(
            "Selected model folders already exist. Use --resume or a different --output-dir."
        )
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"Training {len(selected)} of 18 experiments sequentially on {device}.", flush=True)
    manifest = [
        {
            **asdict(e),
            "experiment_id": e.experiment_id,
            "folder": e.experiment_id,
            "survey_time_restriction": "none" if e.use_survey else "not_applicable",
            "shared_control_for": ["full_history", "pre_malignancy"] if not e.use_ehr else [],
        }
        for e in experiments
    ]
    write_json(root / "experiment_manifest.json", manifest)
    pd.DataFrame(
        [
            {
                **row,
                "tables": "+".join(row["tables"]),
                "shared_control_for": "+".join(row["shared_control_for"]),
            }
            for row in manifest
        ]
    ).to_csv(root / "experiment_manifest.csv", index=False)
    import meds_reader

    database = meds_reader.SubjectDatabase(cfg.meds_database)
    cache = None
    try:
        cohort = load_cohort(cfg, database, root)
        cache = TokenCache(
            root,
            digest(
                {
                    "cohort": cohort.signature,
                    "max_events": cfg.max_events,
                    "max_ehr_tokens": cfg.max_ehr_tokens,
                    "max_survey_tokens": cfg.max_survey_tokens,
                    "ehr_tokenizer": cfg.ehr_model,
                    "survey_tokenizer": cfg.survey_model,
                }
            ),
        )
        lookup, tokenizers = None, {}
        from transformers import AutoTokenizer

        for index, experiment in enumerate(selected, 1):
            folder = root / experiment.experiment_id
            run_config = run_configuration(experiment, cfg, cohort, device)
            config_path, completed_path = folder / "config.json", folder / "completed.json"
            if config_path.exists():
                prior = json.loads(config_path.read_text())
                if prior.get("run_signature") != run_config["run_signature"]:
                    raise ValueError(
                        f"{experiment.experiment_id}: settings, code, runtime, or input files changed; choose a new --output-dir."
                    )
            if args.resume and completed_path.exists():
                completed = json.loads(completed_path.read_text())
                required = [
                    "best_model.pt",
                    "last_model.pt",
                    "metrics.json",
                    "predictions.npz",
                    "per_gene_metrics.csv",
                    "final_validation_and_test_metrics.log",
                ]
                if completed.get("run_signature") == run_config["run_signature"] and all(
                    (folder / p).exists() for p in required
                ):
                    print(
                        f"[{index}/{len(selected)}] Reusing completed {experiment.experiment_id}",
                        flush=True,
                    )
                    continue
                completed_path.unlink()
            print(f"[{index}/{len(selected)}] Preparing {experiment.experiment_id}", flush=True)
            for modality, active, name in [
                ("ehr", experiment.use_ehr, cfg.ehr_model),
                ("survey", experiment.use_survey, cfg.survey_model),
            ]:
                if not active or modality in tokenizers:
                    continue
                tokenizer = AutoTokenizer.from_pretrained(name)
                if modality == "ehr":
                    tokenizer.add_special_tokens(
                        {"additional_special_tokens": [MEDREP_TOKEN, VISIT_END_TOKEN]}
                    )
                if tokenizer.pad_token_id is None:
                    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
                    raise ValueError(f"{modality} tokenizer must provide CLS and SEP tokens.")
                tokenizers[modality] = tokenizer
            if experiment.use_ehr and lookup is None:
                lookup = MedRepLookup(**cfg.medrep_paths())
                if lookup.embedding_dim != 768:
                    raise ValueError(
                        f"This suite requires 768-dimensional MedRep vectors, got {lookup.embedding_dim}."
                    )
            partitions = cohort.ids_for(experiment)
            all_ids = set().union(*(set(ids) for ids in partitions.values()))
            cache.prepare(experiment, all_ids, cohort, cfg, database, lookup, tokenizers)
            train_experiment(
                experiment, cfg, cohort, cache, tokenizers, lookup, device, folder, run_config
            )
            write_comparisons(root, experiments, cfg, cohort, device)
        # Rebuild summaries/plots even when every experiment was skipped by --resume.
        write_comparisons(root, experiments, cfg, cohort, device)
    finally:
        if cache is not None:
            cache.close()
        close = getattr(database, "close", None)
        if close is not None:
            close()
    print(
        f"Finished. Model folders, cohort-specific metrics, comparison tables and plots: {root}",
        flush=True,
    )
