"""Build threshold-free consensus reports from saved CSV summaries, without inference."""

from pathlib import Path
import json
from .config import MODEL_PERIODS

METHODS = ("attention", "loo", "ig")
SUFFIXES = ("mean", "std", "n_patients", "ci95_low", "ci95_high", "ci_status",
            "low_support", "mean_abs", "n_values", "occurrence_mean")


def _validate_summary(table, features, method, source):
    required = {"medrep_row", f"{method}_mean", f"{method}_mean_abs", f"{method}_n_patients"}
    if method == "attention":
        required.add("attention_n_values")
    if not required.issubset(table.columns):
        raise ValueError(f"{source}: missing required {method} summary columns")
    if table.medrep_row.isna().any() or table.medrep_row.duplicated().any():
        raise ValueError(f"{source}: duplicate or missing concept IDs")
    if set(table.medrep_row) != set(features.medrep_row):
        raise ValueError(f"{source}: summary does not match the saved feature universe")
    return table


def _gene_tables(frame, features, path):
    tables = {}
    for method in METHODS:
        columns = ["medrep_row", *[f"{method}_{s}" for s in SUFFIXES if f"{method}_{s}" in frame]]
        tables[method] = _validate_summary(frame[columns], features, method, path)
    return tables


def write_saved_reports(input_dir, output_dir=None, top=50):
    """Read old or current summaries; write only new reports into a separate tree."""
    import pandas as pd
    from .analyses.comparison import compare_relevance
    from .analyses.consensus import analyze_consensus
    from .reporting.plots import plot_agreement
    from .reporting.data import write_plot_catalogue
    from .utils.io import file_hash, source_hash, write_json
    source = Path(input_dir).expanduser().resolve()
    destination = (Path(output_dir).expanduser().resolve() if output_dir
                   else source.with_name(source.name + "_consensus"))
    if top < 1:
        raise ValueError("--consensus-top must be positive")
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Use a separate output folder outside the existing analysis tree.")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"{destination} is not empty; choose a new --output-dir")
    jobs, skipped_groups = [], []
    for period in MODEL_PERIODS:
        for cohort in ("cancer", "non_cancer"):
            folder = source / period / cohort
            paths = {"features": folder / "selected_features.csv",
                     **{m: folder / f"{m}_feature_summary.csv" for m in METHODS}}
            missing = [str(p.relative_to(source)) for p in paths.values() if not p.is_file()]
            if missing:
                skipped_groups.append({"model": period, "cohort": cohort, "missing": missing})
                continue
            features = pd.read_csv(paths["features"])
            if features.medrep_row.isna().any() or features.medrep_row.duplicated().any():
                raise ValueError(f"{paths['features']}: duplicate or missing concept IDs")
            tables = {m: _validate_summary(pd.read_csv(paths[m]), features, m, paths[m]) for m in METHODS}
            jobs.append((period, cohort, folder, features, tables, paths))
    if not jobs:
        raise FileNotFoundError("No model/cohort has all three saved attention, LOO and IG feature summaries.")
    destination.mkdir(parents=True, exist_ok=True)
    index, combined, provenance, skipped_genes = [], [], [], []

    def report(period, cohort, gene, features, tables, folder):
        folder.mkdir(parents=True, exist_ok=True)
        title = f"{period.replace('_', ' ').title()} — {cohort.replace('_', ' ')} patients"
        if gene:
            title += f" — {gene} carriers"
        _, correlations = compare_relevance(features, tables["attention"], tables["loo"], tables["ig"], folder)
        plot_agreement(correlations, folder / "method_rank_agreement.png")
        meta = analyze_consensus(features, tables["attention"], tables["loo"], tables["ig"],
                                 folder / "consensus", top=top, title=title)
        for direction in ("positive", "negative"):
            relative = (folder / "consensus" / f"consensus_{direction}_top{top}.csv").relative_to(destination)
            index.append({"model": period, "cohort": cohort, "gene": gene,
                "direction": direction, "ig_loo_overlap": meta["counts"][f"ig_loo_{direction}"],
                "three_method_overlap": meta["counts"][f"consensus_{direction}"],
                "file": str(relative)})
            frame = pd.read_csv(destination / relative)
            frame = frame.assign(model=period, cohort=cohort, gene=gene, direction=direction)
            combined.append(frame)
        write_json(folder / "report_completed.json", {"kind": "reports_from_saved_summaries",
            "methods": [*METHODS, "feature_consensus"], "consensus_top": top,
            "model_inference_performed": False, "consensus": meta})

    for period, cohort, folder, features, tables, paths in jobs:
        target = destination / period / cohort
        target.mkdir(parents=True, exist_ok=True)
        features.to_csv(target / "selected_features.csv", index=False)
        for method, table in tables.items():
            table.to_csv(target / f"{method}_feature_summary.csv", index=False)
        for name, path in paths.items():
            provenance.append({"model": period, "cohort": cohort, "gene": "", "kind": name,
                               "path": str(path), "sha256": file_hash(path)})
        original_config = folder / "analysis_config.json"
        if original_config.is_file():
            provenance.append({"model": period, "cohort": cohort, "gene": "", "kind": "original_analysis_config",
                               "path": str(original_config), "sha256": file_hash(original_config)})
        report(period, cohort, "", features, tables, target)
        available_genes = {}
        for path in sorted((folder / "per_gene").glob("*/*_feature_relevance.csv")):
            gene = path.parent.name
            if path.name == f"{gene}_feature_relevance.csv":
                available_genes[gene] = path
        membership = folder / "gene_membership.csv"
        if membership.is_file():
            expected_genes = set(pd.read_csv(membership, nrows=0).columns) - {"subject_id", "label"}
            # Honor an explicitly restricted gene set in the original run.
            configured = json.loads(original_config.read_text()).get("settings", {}).get("genes") if original_config.is_file() else None
            if configured:
                expected_genes = set(configured)
            for gene in sorted(expected_genes - set(available_genes)):
                skipped_genes.append({"model": period, "cohort": cohort, "gene": gene,
                                      "reason": "Saved per-gene summary CSV is absent; no gene attribution was fabricated."})
        for gene, path in available_genes.items():
            frame = pd.read_csv(path)
            gene_tables = _gene_tables(frame, features, path)
            gene_folder = target / "per_gene" / gene
            gene_folder.mkdir(parents=True, exist_ok=True)
            frame.to_csv(gene_folder / path.name, index=False)
            report(period, cohort, gene, features, gene_tables, gene_folder)
            provenance.append({"model": period, "cohort": cohort, "gene": gene,
                               "kind": "gene_summary", "path": str(path), "sha256": file_hash(path)})
        print(f"Updated reports: {period}/{cohort}; {len(available_genes)} saved gene reports", flush=True)
    pd.DataFrame(index).to_csv(destination / "consensus_index.csv", index=False)
    pd.concat(combined, ignore_index=True).to_csv(destination / "consensus_features.csv", index=False)
    pd.DataFrame(provenance).to_csv(destination / "report_inputs.csv", index=False)
    write_plot_catalogue(destination)
    write_json(destination / "report_summary.json", {"source": str(source), "consensus_top": top,
        "source_sha256": source_hash(), "n_groups_reported": len(jobs),
        "skipped_groups": skipped_groups, "skipped_genes": skipped_genes,
        "model_inference_performed": False,
        "input_files_modified": False,
        "note": "Only saved attribution summaries were used. Existing model checkpoints and original analysis files were not modified."})
    if skipped_groups or skipped_genes:
        print(f"Missing saved inputs: {len(skipped_groups)} groups and {len(skipped_genes)} gene reports; "
              "see report_summary.json for exact paths/statuses.", flush=True)
    print(f"Saved consensus reports: {destination}", flush=True)
    return destination


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Existing interpretability output root containing both history folders.")
    parser.add_argument("--output-dir", help="New separate report folder; defaults to INPUT_DIR_consensus.")
    parser.add_argument("--consensus-top", type=int, default=50)
    args = parser.parse_args(argv)
    write_saved_reports(args.input_dir, args.output_dir, args.consensus_top)
    return 0
