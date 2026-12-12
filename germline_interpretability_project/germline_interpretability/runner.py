"""Run all requested analyses for the two saved baselines and both held-out cohorts."""

from dataclasses import asdict, fields, replace
from pathlib import Path
import gc
import json
import importlib.metadata
import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from germline_ablation.data.medrep import MedRepLookup
from germline_ablation.models.checkpoints import load_trained_model
from germline_ablation.utils.device import resolve_device
from germline_ablation.data.parquet import read_parquet_compatible
from .config import AnalysisSettings, BASELINE_NAME, MODEL_PERIODS
from .data.loading import (
    read_model_config,
    read_holdouts,
    prepare_records,
    save_records,
    load_records,
)
from .data.features import select_features, annotate_features
from .data.genes import read_gene_membership
from .analyses.genes import analyze_genes
from .analyses.attention import collect_forward
from .analyses.leave_one_out import analyze_loo
from .analyses.integrated_gradients import analyze_ig
from .analyses.positions import analyze_ig_positions
from .analyses.consensus import analyze_consensus
from .analyses.embeddings import analyze_embeddings
from .analyses.temporal import analyze_temporal
from .analyses.comparison import compare_relevance
from .reporting.plots import (
    plot_attention,
    plot_signed_values,
    plot_representations,
    plot_time,
    plot_agreement,
    plot_modalities,
)
from .utils.io import write_json, digest, file_hash, source_hash
from .reporting.data import write_plot_catalogue


def data_locations(cfg, args):
    values = {
        name: getattr(args, name)
        for name in ("meds_database", "survey_path", "entries_path", "medrep_dir")
        if getattr(args, name, None)
    }
    cfg = replace(cfg, **values)
    paths = cfg.medrep_paths()
    for key in ("concept_path", "index_path", "embeddings_path"):
        if getattr(args, key, None):
            paths[key] = getattr(args, key)
    return cfg, paths


def validate_settings(settings):
    positive = [
        "top_k",
        "plot_top",
        "consensus_top",
        "batch_size",
        "loo_batch_size",
        "ig_steps",
        "ig_batch_size",
        "clusters",
        "pca_components",
        "time_bin_days",
    ]
    if any(getattr(settings, k) < 1 for k in positive):
        raise ValueError(
            "Token counts, steps, batch sizes, and cluster/time parameters must be positive."
        )
    if settings.bootstrap_repetitions < 100:
        raise ValueError("--bootstrap-repetitions must be at least 100.")
    if settings.tsne_iterations < 250:
        raise ValueError("--tsne-iterations must be at least 250.")
    if settings.pca_components < 2:
        raise ValueError("--pca-components must be at least 2 for two-dimensional visualizations.")
    if not 0 < settings.prediction_threshold < 1:
        raise ValueError("--prediction-threshold must be between zero and one.")
    if settings.ig_atol < 0 or settings.ig_rtol < 0:
        raise ValueError("IG tolerances cannot be negative.")
    if "feature_consensus" in settings.methods and not {"attention", "loo", "ig"}.issubset(settings.methods):
        raise ValueError("feature_consensus requires attention, loo and ig.")


def stat_file(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_group(
    model, records, vectors, tokenizers, features, settings, device, folder, period, cohort, membership=None
):
    started = time.monotonic()
    title = f'{period.replace("_"," ").title()} — {cohort.replace("_"," ")} patients'
    predictions, representations, attention = collect_forward(
        model, records, vectors, tokenizers, features, settings, device, folder
    )
    if "modality_attention" in settings.methods:
        plot_modalities(pd.read_csv(folder / "modality_attention_summary.csv"),
                        pd.read_csv(folder / "modality_attention_patients.csv"), folder, settings, title)
    if "attention" in settings.methods:
        plot_attention(attention, folder / "attention_occurrences.parquet", folder, settings, title)
    loo = ig = None
    if "loo" in settings.methods:
        loo = analyze_loo(model, records, vectors, tokenizers, features, settings, device, folder)
        plot_signed_values(
            loo,
            "loo_mean",
            folder / "loo_top20_positive_negative.png",
            title
            + "\nLeave-one-out: top 20 positive and top 20 negative concepts; dots = all patient effects",
            "Mean logit delta: full − without all occurrences of the concept",
            settings,
            folder / "loo_patient_tokens.parquet",
            "logit_delta",
        )
    if "ig" in settings.methods:
        ig = analyze_ig(model, records, vectors, tokenizers, features, settings, device, folder)
        analyze_ig_positions(folder / "ig_occurrences.parquet", settings, folder, title,
                             max_position=max(len(r.ehr_ids) for r in records)-1)
        plot_signed_values(
            ig,
            "ig_mean",
            folder / "ig_top20_positive_negative.png",
            title + "\nIntegrated gradients: top 20 positive and top 20 negative concepts",
            "Mean signed IG, summed over all occurrences in each patient",
            settings,
            folder / "ig_patient_tokens.parquet",
            "signed_ig",
        )
    consensus_metadata = None
    if "feature_consensus" in settings.methods:
        consensus_metadata = analyze_consensus(features, attention, loo, ig, folder / "consensus",
                                              top=settings.consensus_top, title=title)
    embedding_metadata = None
    if "embeddings" in settings.methods:
        embedding_frame, latent_enrichment, embedding_metadata = analyze_embeddings(
            records, predictions, representations, features, settings, folder
        )
        plot_representations(embedding_frame, folder, title)
        for cluster, subset in latent_enrichment.groupby("cluster"):
            plot_signed_values(
                subset,
                "log2_odds_ratio",
                folder / f"latent_cluster_{cluster}_enriched_tokens.png",
                title
                + f"\nLatent cluster {cluster}: enriched (+) and depleted (−) concepts; * BH q < 0.05",
                "Log2 odds ratio versus all other representation clusters",
                settings,
            )
    if "temporal" in settings.methods:
        calendar, relative = analyze_temporal(records, cohort, settings, folder)
        plot_time(
            calendar,
            "calendar_year",
            folder / "attention_over_calendar_time.png",
            title + "\nMean clinical-token attention over calendar time",
        )
        reference = "first malignancy" if cohort == "cancer" else "latest retained dated visit"
        plot_time(
            relative,
            "relative_time_bin_days",
            folder / "attention_over_relative_time.png",
            title + "\nMean clinical-token attention relative to " + reference,
        )
    gene_index = []
    if membership is not None and any(m in settings.methods for m in ("attention", "loo", "ig")):
        members = membership[membership.subject_id.isin([r.subject_id for r in records])]
        genes = settings.genes or tuple(c for c in members if c not in ("subject_id", "label"))
        members.to_csv(folder / "gene_membership.csv", index=False)
        gene_index = analyze_genes(members, genes, features, settings, folder, title,
                                  sequence_lengths={r.subject_id:len(r.ehr_ids) for r in records})
    _, pairs = compare_relevance(features, attention, loo, ig, folder)
    plot_agreement(pairs, folder / "method_rank_agreement.png")
    metadata = {
        "model": period,
        "cohort": cohort,
        "split": settings.split,
        "n_patients": len(records),
        "n_features_requested": settings.top_k,
        "n_features_available": len(features),
        "candidate_universe": "Top retained MedRep concepts by DISTINCT PATIENT count in this analyzed cohort sample; ties by occurrences then row ID.",
        "same_candidates_used_by": ["attention", "loo", "ig", "feature_consensus"],
        "feature_consensus": consensus_metadata,
        "prediction_threshold": settings.prediction_threshold,
        "n_predicted_positive": int(predictions.predicted_positive.sum()),
        "n_predicted_negative": int((predictions.predicted_positive == 0).sum()),
        "loo_method": "All occurrences of one concept are masked simultaneously; full minus masked logit. Conditional leave-one-out, not exact Shapley/SHAP.",
        "ig_baseline": "Zero ALL MedRep vectors; survey, text, masks, positions and visit/date context fixed.",
        "ig_implementation": "captum.attr.IntegratedGradients (Gauss-Legendre)",
        "ehr_input_format": "Demographics then visits; no task prefix.",
        "attention_baseline": "Raw final-pool head-averaged weight multiplied by the number of valid non-CLS pool keys; mean within patient/concept, then equal-patient mean.",
        "confidence_intervals": "Pointwise 95% percentile bootstrap of patients, conditional on token presence; excludes model-training uncertainty and multiple-comparison selection uncertainty.",
        "bootstrap_repetitions": settings.bootstrap_repetitions,
        "per_gene_reports": gene_index,
        "modality_attention": "Final-pool survey SOFT tokens versus MedRep versus ordinary EHR tokens. CLS/padding excluded; dates, demographics, separators and visit markers included.",
        "survey_time_restriction": "none; surveys have no timestamps",
        "embedding_analysis": embedding_metadata,
        "elapsed_seconds": time.monotonic() - started,
    }
    if "ig" in settings.methods:
        diagnostics = pd.read_csv(folder / "ig_completeness.csv")
        metadata["ig_patients_outside_completeness_tolerance"] = int(
            (~diagnostics.within_tolerance).sum()
        )
    write_json(folder / "analysis_summary.json", metadata)
    return metadata


def write_cross_model_comparisons(output, cohorts):
    write_plot_catalogue(output)
    token_frames = []
    patient_frames = []
    runs = []
    for cohort in cohorts:
        feature_frames = {}
        prediction_frames = {}
        for period in MODEL_PERIODS:
            folder = output / period / cohort
            if not (folder / "completed.json").exists():
                continue
            runs.append(json.loads((folder / "analysis_summary.json").read_text()))
            feature_frames[period] = pd.read_csv(folder / "feature_relevance_comparison.csv")
            prediction_frames[period] = pd.read_csv(folder / "patient_predictions.csv")
        if len(feature_frames) == 2:
            joined = feature_frames["full_history"].merge(
                feature_frames["pre_malignancy"],
                on="medrep_row",
                how="outer",
                suffixes=("_full_history", "_pre_malignancy"),
                indicator=True,
            )
            joined.insert(0, "cohort", cohort)
            for metric in ["attention_mean", "loo_mean", "ig_mean"]:
                if metric + "_full_history" in joined and metric + "_pre_malignancy" in joined:
                    joined[metric + "_pre_minus_full"] = (
                        joined[metric + "_pre_malignancy"] - joined[metric + "_full_history"]
                    )
            token_frames.append(joined)
            predictions = prediction_frames["full_history"].merge(
                prediction_frames["pre_malignancy"],
                on="subject_id",
                how="outer",
                suffixes=("_full_history", "_pre_malignancy"),
                validate="one_to_one",
            )
            if (
                predictions[["probability_full_history", "probability_pre_malignancy"]]
                .isna()
                .any()
                .any()
            ):
                raise ValueError("Model comparisons have different analyzed patients.")
            predictions["cohort"] = cohort
            predictions["probability_pre_minus_full"] = (
                predictions.probability_pre_malignancy - predictions.probability_full_history
            )
            patient_frames.append(predictions)
    if token_frames:
        pd.concat(token_frames, ignore_index=True).to_csv(
            output / "baseline_feature_comparison.csv", index=False
        )
    if patient_frames:
        pd.concat(patient_frames, ignore_index=True).to_csv(
            output / "baseline_prediction_comparison.csv", index=False
        )
    if runs:
        pd.DataFrame(
            [{k: v for k, v in run.items() if not isinstance(v, (dict, list))} for run in runs]
        ).to_csv(output / "analysis_runs.csv", index=False)


def run_suite(args):
    settings = AnalysisSettings(
        **{
            field.name: (
                tuple(getattr(args, field.name)) if field.name in ("methods", "genes") else getattr(args, field.name)
            )
            for field in fields(AnalysisSettings)
        }
    )
    validate_settings(settings)
    training_root = Path(args.training_output_dir).expanduser().resolve()
    output = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else training_root / "interpretability_baselines_genes_ci"
    )
    folders = {
        "full_history": (
            Path(args.full_model_dir).expanduser().resolve()
            if args.full_model_dir
            else training_root / "full_history" / BASELINE_NAME
        ),
        "pre_malignancy": (
            Path(args.pre_model_dir).expanduser().resolve()
            if args.pre_model_dir
            else training_root / "pre_malignancy" / BASELINE_NAME
        ),
    }
    configs = {}
    training_settings = {}
    experiments = {}
    paths = {}
    for period in MODEL_PERIODS:
        configs[period], cfg, experiments[period] = read_model_config(folders[period], period)
        training_settings[period], paths[period] = data_locations(cfg, args)
        if not (folders[period] / args.checkpoint).is_file():
            raise FileNotFoundError(folders[period] / args.checkpoint)
    if configs["full_history"].get("cohort_signature") != configs["pre_malignancy"].get(
        "cohort_signature"
    ):
        raise ValueError("The two baselines were trained on different cohort/split definitions.")
    genes = configs["full_history"]["genes"]
    if genes != configs["pre_malignancy"]["genes"]:
        raise ValueError("Baseline model gene orders differ.")
    target = configs["full_history"].get("target")
    if target != configs["pre_malignancy"].get("target"):
        raise ValueError("Baseline models predict different targets.")
    panel = genes
    if target is not None:
        panel = target.get("effective_genes") if isinstance(target, dict) else None
        if (
            not isinstance(panel, list) or not panel
            or any(not isinstance(gene, str) for gene in panel)
            or len(panel) != len(set(panel))
            or not set(panel).issubset(genes)
        ):
            raise ValueError("Invalid target.effective_genes in the saved model configs.")
        if not settings.genes:
            settings = replace(settings, genes=tuple(panel))
    unknown = set(settings.genes) - set(panel)
    if unknown:
        raise ValueError(f"Genes outside the saved model target panel: {sorted(unknown)}")
    architecture = [
        "ehr_model",
        "survey_model",
        "max_events",
        "max_ehr_tokens",
        "max_survey_tokens",
        "num_soft_tokens",
        "pool_heads",
        "mlp_hidden",
    ]
    for field in architecture:
        if getattr(training_settings["full_history"], field) != getattr(
            training_settings["pre_malignancy"], field
        ):
            raise ValueError(f"Baseline settings differ in {field}.")
    for field in ("concept_path", "index_path", "embeddings_path"):
        if (
            Path(paths["full_history"][field]).resolve()
            != Path(paths["pre_malignancy"][field]).resolve()
        ):
            raise ValueError(
                "The baseline models must share the MedRep vocabulary/embedding files."
            )
    split_path = training_root / "split_assignments.csv"
    holdouts = read_holdouts(
        split_path, args.cohorts, settings.split, settings.sample_size, settings.seed
    )
    cohort_meta = training_root / "cohort_metadata.json"
    if cohort_meta.exists():
        saved = json.loads(cohort_meta.read_text()).get("signature")
        if saved != configs["full_history"].get("cohort_signature"):
            raise ValueError("Split metadata does not match the selected models.")
    membership = read_gene_membership(
        training_settings["full_history"].entries_path, holdouts, genes, target_genes=panel,
    )
    if Path(training_settings["pre_malignancy"].entries_path).resolve() != Path(training_settings["full_history"].entries_path).resolve():
        raise ValueError("Baseline models must share the entries table for gene membership.")
    device = resolve_device(args.device)
    cfg = training_settings["full_history"]
    path = paths["full_history"]
    provenance = {
        "source_sha256": source_hash(),
        "split_csv_sha256": file_hash(split_path),
        "entries_sha256": file_hash(cfg.entries_path),
        "data_files": {
            k: stat_file(v)
            for k, v in {
                "meds": cfg.meds_database,
                "surveys": cfg.survey_path,
                "entries": cfg.entries_path,
                "concept": path["concept_path"],
                "index": path["index_path"],
                "vectors": path["embeddings_path"],
            }.items()
        },
        "runtime": {
            "torch": torch.__version__, "device_type": device.type,
            "captum": importlib.metadata.version("captum"),
            "matplotlib": importlib.metadata.version("matplotlib"),
            "numpy": np.__version__, "pandas": pd.__version__,
        },
    }
    if target is not None:
        provenance["target"] = target
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for period in MODEL_PERIODS:
        for cohort, frame in holdouts.items():
            folder = output / period / cohort
            config = {
                "model": period,
                "cohort": cohort,
                "settings": asdict(settings),
                "provenance": provenance,
                "model_config_sha256": file_hash(folders[period] / "config.json"),
                "checkpoint": args.checkpoint,
                "checkpoint_sha256": file_hash(folders[period] / args.checkpoint),
                "sampled_subject_ids": frame.subject_id.astype(int).tolist(),
            }
            signature = digest(config)
            config["analysis_signature"] = signature
            if (folder / "analysis_config.json").exists():
                previous = json.loads((folder / "analysis_config.json").read_text())
                if not args.resume:
                    raise FileExistsError(
                        f"{folder} already exists. Use --resume or a new --output-dir."
                    )
                if previous.get("analysis_signature") != signature:
                    raise ValueError(
                        f"{folder}: inputs or settings changed; choose a new --output-dir."
                    )
            skip = False
            if args.resume and (folder / "completed.json").exists():
                marker = json.loads((folder / "completed.json").read_text())
                skip = marker.get("analysis_signature") == signature and all(
                    (folder / p).exists() for p in marker.get("files", [])
                )
                if not skip:
                    (folder / "completed.json").unlink()
            jobs.append(
                {
                    "period": period,
                    "cohort": cohort,
                    "folder": folder,
                    "config": config,
                    "skip": skip,
                }
            )
    write_json(
        output / "run_settings.json",
        {
            "settings": asdict(settings),
            "models": {k: str(v) for k, v in folders.items()},
            "provenance": provenance,
        },
    )
    todo = [j for j in jobs if not j["skip"]]
    for job in jobs:
        if job["skip"]:
            print(f'Reusing completed {job["period"]}/{job["cohort"]}', flush=True)
    if not todo:
        write_cross_model_comparisons(output, args.cohorts)
        return
    import meds_reader

    database = meds_reader.SubjectDatabase(cfg.meds_database)
    lookup = None
    try:
        lookup = MedRepLookup(**path)
        if lookup.embedding_dim != 768:
            raise ValueError("Expected 768-dimensional MedRep vectors.")
        survey_frame = read_parquet_compatible(
            cfg.survey_path, columns=["person_id", "llm_event_text"]
        ).dropna(subset=["person_id"])
        survey_frame["person_id"] = survey_frame.person_id.astype(int)
        survey_frame = survey_frame.drop_duplicates("person_id", keep="last")
        survey_map = dict(
            zip(survey_frame.person_id, survey_frame.llm_event_text.fillna("").astype(str))
        )
        union = set()
        for period in MODEL_PERIODS:
            selected_jobs = [j for j in todo if j["period"] == period]
            if not selected_jobs:
                continue
            tokenizers = {
                name: AutoTokenizer.from_pretrained(folders[period] / f"{name}_tokenizer")
                for name in ("ehr", "survey")
            }
            for job in selected_jobs:
                folder = job["folder"]
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / "analysis_config.json", job["config"])
                frame = holdouts[job["cohort"]]
                frame.to_csv(folder / "analyzed_patients.csv", index=False)
                records = prepare_records(
                    frame,
                    training_settings[period],
                    experiments[period],
                    database,
                    lookup,
                    tokenizers,
                    survey_map,
                )
                save_records(folder / "prepared_inputs.jsonl.gz", records)
                features = select_features(records, settings.top_k)
                features.to_csv(folder / "selected_features.csv", index=False)
                union.update(features.medrep_row.astype(int))
                del records
        annotations = annotate_features(lookup, path["concept_path"], union)
        annotations.to_csv(output / "concept_annotations.csv", index=False)
        for period in MODEL_PERIODS:
            selected_jobs = [j for j in todo if j["period"] == period]
            if not selected_jobs:
                continue
            model, tokenizers, _ = load_trained_model(
                folders[period], device=device, checkpoint=args.checkpoint
            )
            model.eval()
            model.requires_grad_(False)
            for job in selected_jobs:
                folder = job["folder"]
                print(f'Analyzing {period}/{job["cohort"]}', flush=True)
                records = load_records(folder / "prepared_inputs.jsonl.gz")
                features = pd.read_csv(folder / "selected_features.csv").merge(
                    annotations, on="medrep_row", how="left"
                )
                features.to_csv(folder / "selected_features.csv", index=False)
                run_group(
                    model,
                    records,
                    lookup.embeddings,
                    tokenizers,
                    features,
                    settings,
                    device,
                    folder,
                    period,
                    job["cohort"],
                    membership,
                )
                files = [
                    str(p.relative_to(folder))
                    for p in sorted(folder.rglob("*"))
                    if p.is_file() and p.name != "completed.json"
                ]
                write_json(
                    folder / "completed.json",
                    {"analysis_signature": job["config"]["analysis_signature"], "files": files},
                )
                del records
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        close = getattr(database, "close", None)
        if close is not None:
            close()
    write_cross_model_comparisons(output, args.cohorts)
    print(f"Interpretability analyses complete: {output}", flush=True)
