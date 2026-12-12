"""Suite-wide comparison CSVs and the four table-ablation scatter plots."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from ..config.constants import TABLE_CONFIGS, TABLE_LABELS
from ..config.runtime import run_configuration
from ..utils.serialization import write_json


def write_comparisons(root, experiments, cfg, cohort, device):
    rows, gene_rows = [], []
    for experiment in experiments:
        folder = root / experiment.experiment_id
        if not (folder / "completed.json").exists() or not (folder / "metrics.json").exists():
            continue
        completed = json.loads((folder / "completed.json").read_text())
        if (
            completed.get("run_signature")
            != run_configuration(experiment, cfg, cohort, device)["run_signature"]
        ):
            continue
        metrics = json.loads((folder / "metrics.json").read_text())
        metadata = {
            "experiment_id": experiment.experiment_id,
            "period": experiment.period,
            "training_cohort": "cancer_and_non_cancer" if experiment.train_non_cancer else "cancer",
            "use_ehr": experiment.use_ehr,
            "use_survey": experiment.use_survey,
            "medrep_projection": experiment.projection,
            "tables": "+".join(experiment.tables),
            "table_configuration": experiment.table_configuration,
            "selected_epoch": metrics["selected_epoch"],
        }
        for split in ("validation", "test"):
            for group in ("cancer", "non_cancer"):
                m = metrics[split][group]
                rows.append(
                    {
                        **metadata,
                        "split": split,
                        "cohort": group,
                        **{k: v for k, v in m.items() if k != "per_gene"},
                    }
                )
                gene_rows.extend(
                    {**metadata, "split": split, "cohort": group, "gene": gene, **gene_metric}
                    for gene, gene_metric in m["per_gene"].items()
                )
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "comparison_metrics.csv", index=False)
    pd.DataFrame(gene_rows).to_csv(root / "comparison_per_gene_metrics.csv", index=False)
    table_frame = frame[(frame["split"] == "test") & frame["table_configuration"].notna()]
    table_frame.to_csv(root / "table_ablation_test_metrics.csv", index=False)
    if table_frame.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = root / "plots"
    plots.mkdir(exist_ok=True)
    names = list(TABLE_CONFIGS)
    x = np.arange(len(names))
    plot_index = []
    for period in ("full_history", "pre_malignancy"):
        subset = table_frame[table_frame.period == period]
        if subset.empty:
            continue
        for metric, title in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC (average precision)")]:
            fig, ax = plt.subplots(figsize=(11, 5.5))
            plotted_rows = []
            for group, offset, color, marker in [
                ("cancer", -0.07, "#2563eb", "o"),
                ("non_cancer", 0.07, "#d97706", "^"),
            ]:
                group_rows = subset[subset.cohort == group].set_index("table_configuration")
                values = [
                    group_rows.at[name, metric] if name in group_rows.index else np.nan
                    for name in names
                ]
                values = np.asarray([np.nan if v is None else v for v in values], dtype=float)
                plotted_rows.extend({"cohort":group, "table_configuration":name,
                    "metric":metric, "x_plot":float(position), "y_plot":float(value),
                    "color":color, "marker":marker}
                    for name,position,value in zip(names,x+offset,values))
                ax.scatter(
                    x + offset,
                    values,
                    s=80,
                    color=color,
                    marker=marker,
                    label="Cancer patients" if group == "cancer" else "Non-cancer patients",
                    zorder=3,
                )
                for position, value in zip(x + offset, values):
                    if np.isfinite(value):
                        ax.annotate(
                            f"{value:.3f}",
                            (position, value),
                            xytext=(0, 8 if group == "cancer" else -16),
                            textcoords="offset points",
                            ha="center",
                            fontsize=9,
                            color=color,
                        )
            if metric == "roc_auc":
                ax.axhline(0.5, color="#9ca3af", linestyle="--", linewidth=1)
            finite_values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            upper = (
                1.05
                if metric == "roc_auc" or finite_values.empty
                else min(1.05, max(0.02, float(finite_values.max()) * 1.25))
            )
            ax.set(
                xticks=x,
                xticklabels=[TABLE_LABELS[name] for name in names],
                ylim=(0, upper),
                ylabel=title,
                title=f'{period.replace("_", " ").title()}: EHR table ablations\nCancer-only training; survey included; held-out test patients',
            )
            ax.text(
                0.01,
                -0.25,
                "Fixed demographic context included. Surveys are unrestricted in time.",
                transform=ax.transAxes,
                fontsize=9,
                color="#4b5563",
            )
            ax.grid(axis="y", alpha=0.2)
            ax.legend(loc="best")
            fig.tight_layout()
            figure = plots / f"{period}__table_ablations__{metric}.png"
            fig.savefig(figure, dpi=180, bbox_inches="tight")
            data_folder = plots / "plot_data" / figure.stem
            data_folder.mkdir(parents=True, exist_ok=True)
            subset.to_csv(data_folder / "source_metrics.csv", index=False)
            pd.DataFrame(plotted_rows).to_csv(data_folder / "points.csv", index=False)
            write_json(data_folder / "metadata.json", {"figure":"../../"+figure.name,
                "tables":["source_metrics.csv","points.csv"], "period":period, "metric":metric,
                "table_order":names, "tick_labels":[TABLE_LABELS[n] for n in names],
                "ylim":[0,upper], "roc_reference":.5 if metric=="roc_auc" else None})
            plot_index.append({"figure":figure.name, "data_directory":str(data_folder.relative_to(plots)),
                               "data_files":"source_metrics.csv;points.csv", "metadata":str((data_folder/"metadata.json").relative_to(plots))})
            plt.close(fig)
    pd.DataFrame(plot_index).to_csv(plots / "plot_data_index.csv", index=False)
