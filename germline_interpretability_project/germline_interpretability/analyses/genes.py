"""Gene-carrier views of the binary model, reusing patient-level attributions."""

import numpy as np
import pandas as pd
from .summaries import summarize_values
from .uncertainty import bootstrap_means, stable_seed
from .positions import analyze_ig_positions
from .consensus import analyze_consensus
from ..reporting.plots import plot_attention, plot_signed_values
from ..utils.io import write_json

ATTRIBUTIONS = {
    "attention": ("attention_occurrences.parquet", "attention_over_uniform"),
    "loo": ("loo_patient_tokens.parquet", "logit_delta"),
    "ig": ("ig_patient_tokens.parquet", "signed_ig"),
}


def analyze_genes(membership, genes, features, settings, folder, title, sequence_lengths=None):
    destination = folder / "per_gene"
    controls_folder = destination / "controls"
    controls_folder.mkdir(parents=True, exist_ok=True)
    controls = set(membership.loc[membership.label == 0, "subject_id"].astype(int))
    membership[membership.subject_id.isin(controls)].to_csv(controls_folder / "patients.csv", index=False)
    tables, control_summaries, control_draws = {}, {}, {}
    for method, (filename, value) in ATTRIBUTIONS.items():
        if method not in settings.methods:
            continue
        data = pd.read_parquet(folder / filename)
        tables[method] = data
        control_summaries[method] = summarize_values(data, features, value, method, settings, controls)
        control_summaries[method].to_csv(controls_folder / f"{method}_feature_summary.csv", index=False)
        grouped = data[data.subject_id.isin(controls)].groupby(["medrep_row", "subject_id"])[value].mean().reset_index()
        control_draws[method] = {
            int(r): bootstrap_means(g[value].to_numpy(), settings.bootstrap_repetitions,
                stable_seed(settings.seed, method, int(r), "control_difference"))
            for r,g in grouped.groupby("medrep_row")
        }
    index = []
    ig_occurrences = pd.read_parquet(folder / "ig_occurrences.parquet") if "ig" in tables else None
    for gene in genes:
        carrier_ids = set(membership.loc[membership[gene] == 1, "subject_id"].astype(int))
        gene_folder = destination / gene
        gene_folder.mkdir(parents=True, exist_ok=True)
        membership[membership.subject_id.isin(carrier_ids)].to_csv(gene_folder / "carrier_patients.csv", index=False)
        combined = features.copy()
        carrier_summaries = {}
        for method, data in tables.items():
            filename, value = ATTRIBUTIONS[method]
            carrier_data = data[data.subject_id.isin(carrier_ids)]
            carrier_data.to_parquet(gene_folder / filename, index=False)
            summary = summarize_values(carrier_data, features, value, method, settings)
            carrier_summaries[method] = summary
            # The summary's unprefixed columns retain gene-carrier estimates.
            columns = [c for c in summary if c.startswith(method + "_")]
            combined = combined.merge(summary[["medrep_row", *columns]], on="medrep_row", how="left")
            control = control_summaries[method][["medrep_row", *columns]].rename(
                columns={c:"control_"+c for c in columns})
            combined = combined.merge(control, on="medrep_row", how="left")
            grouped = carrier_data.groupby(["medrep_row", "subject_id"])[value].mean().reset_index()
            carrier_values = {int(r):g[value].to_numpy() for r,g in grouped.groupby("medrep_row")}
            lows, highs = [], []
            for row in combined.medrep_row.astype(int):
                left = bootstrap_means(carrier_values.get(row, []), settings.bootstrap_repetitions,
                    stable_seed(settings.seed, gene, method, row, "carrier_difference"))
                right = control_draws[method].get(row)
                low, high = (np.nan, np.nan) if left is None or right is None else np.quantile(left-right, [.025, .975])
                lows.append(low)
                highs.append(high)
            combined[f"difference_{method}_mean"] = combined[f"{method}_mean"] - combined[f"control_{method}_mean"]
            combined[f"difference_{method}_ci95_low"] = lows
            combined[f"difference_{method}_ci95_high"] = highs
            combined[f"difference_{method}_ci_status"] = np.where(
                np.isfinite(lows) & np.isfinite(highs), "estimated", "fewer_than_two_patients_in_a_group")
            combined[f"difference_{method}_low_support"] = (
                (combined[f"{method}_n_patients"] < 10) | (combined[f"control_{method}_n_patients"] < 10))
            if carrier_ids:
                caption = title + f" — {gene} carriers (n={len(carrier_ids)})"
                if method == "attention":
                    plot_attention(summary, gene_folder / filename, gene_folder, settings, caption)
                else:
                    plot_signed_values(summary, f"{method}_mean",
                        gene_folder / f"{method}_top20_positive_negative.png", caption,
                        "Mean conditional leave-one-out logit effect" if method == "loo" else "Mean signed integrated gradients",
                        settings, gene_folder / filename, value)
        combined.insert(0, "gene", gene)
        combined.to_csv(gene_folder / f"{gene}_feature_relevance.csv", index=False)
        consensus_metadata = None
        if "feature_consensus" in settings.methods:
            consensus_metadata = analyze_consensus(features, carrier_summaries["attention"],
                carrier_summaries["loo"], carrier_summaries["ig"], gene_folder / "consensus",
                top=settings.consensus_top, title=title + f" — {gene} carriers (n={len(carrier_ids)})")
        if ig_occurrences is not None:
            scores = ig_occurrences[ig_occurrences.subject_id.isin(carrier_ids)]
            scores.to_parquet(gene_folder / "ig_occurrences.parquet", index=False)
            max_position = max((sequence_lengths[s]-1 for s in carrier_ids), default=0) if sequence_lengths is not None else None
            analyze_ig_positions(scores, settings, gene_folder, title+f" — {gene} carriers (n={len(carrier_ids)})",
                                 max_position=max_position)
        metadata = {
            "gene": gene, "n_carriers": len(carrier_ids), "n_controls": len(controls),
            "analysis": title,
            "bootstrap_repetitions": settings.bootstrap_repetitions,
            "plots": "Gene carriers only; control estimates and carrier-minus-control differences are in the gene CSV.",
            "target": "The existing binary susceptibility output; no gene-specific output head exists.",
            "carrier_definition": "Saved-order gene label vector equals one for this gene; multi-gene carriers may appear in multiple gene reports.",
            "control_definition": "Patients whose saved binary model target label is zero.",
            "estimator": "Within patient/concept mean attention or summed LOO/IG, then equal-patient mean among patients with that concept.",
            "difference": "Gene-carrier conditional mean minus control conditional mean; independently bootstrap the two groups.",
            "feature_universe": "The same cohort top-K concepts used by the main analyses; not reselected per gene.",
            "ci": "Pointwise 95% percentile patient bootstrap; at least two token-present patients per estimated group required.",
            "low_support": "Fewer than ten token-present patients are flagged in every summary; bootstrap does not remedy rare-carrier uncertainty.",
            "controls_directory": "../controls",
            "status": "no_carriers_in_analyzed_sample" if not carrier_ids else "completed",
            "feature_consensus": consensus_metadata,
        }
        write_json(gene_folder / "gene_summary.json", metadata)
        index.append({"gene":gene, "n_carriers":len(carrier_ids), "n_controls":len(controls),
                      "status":metadata["status"], "summary_file":f"{gene}/{gene}_feature_relevance.csv"})
    pd.DataFrame(index).to_csv(destination / "gene_index.csv", index=False)
    return index
