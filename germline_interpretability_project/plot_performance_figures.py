#!/usr/bin/env python3
"""Plot table ablations and both baseline models' gene performance with 95% CIs.

Dependencies: numpy, pandas, matplotlib. No model inference or GPU is needed.

Example (run after run_performance_ci.py finishes updating its CSVs):
    python plot_performance_figures.py \
        --training-output-dir /home/jupyter/workspace/data_bucket/saved_models_final

Defaults: held-out test split; separate cancer/non-cancer figures; PNG and PDF;
outputs in TRAINING_OUTPUT_DIR/figures/performance/. Inputs are never modified.

Figure 1: AUROC, AUPRC (average precision), and AUPRC/prevalence lift, with
full-history and pre-malignancy estimates next to each other for every table
configuration, explicitly including the conditions + medications baseline.
Figure 2: a 2 x 2 grid of per-gene AUROC and lift: full-history baseline in
the first row, pre-malignancy baseline in the second row. Each row is ordered
independently by decreasing AUROC, with matching genes across its two panels.
Per-gene lift axes default to 0-5x; right arrows mark estimates or CIs beyond
the displayed range. Change the limit with --gene-lift-max.

The script consumes the *_ci95_low/high columns from run_performance_ci.py.
It does not estimate new intervals or treat the trained baseline model as the
lift denominator. Lift = AUPRC / prevalence in that exact evaluation sample.
Known undefined CIs (fewer than two cases/controls or a missing class) are shown
without whiskers; missing intervals for otherwise estimable rows are errors.
Saved CSVs contain every plotted value and its original interval endpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


BASELINE = "baseline__conditions_drugs__survey__train_cancer__no_projection"
PERIODS = ("full_history", "pre_malignancy")
PERIOD_STYLE = {
    "full_history": ("Full sequence", "#0072B2", "o", -0.13),
    "pre_malignancy": ("Pre-malignancy", "#D55E00", "s", 0.13),
}
CONFIGURATIONS = (
    ("baseline", BASELINE, "Baseline\nDiagnosis +\nmedications"),
    ("medications_only", "medications_only__survey__train_cancer__no_projection", "Medications\nonly"),
    ("diagnosis_only", "diagnosis_only__survey__train_cancer__no_projection", "Diagnosis\nonly"),
    ("medications_diagnosis_measurements", "medications_diagnosis_measurements__survey__train_cancer__no_projection", "Baseline +\nmeasurements"),
    ("medications_diagnosis_procedures", "medications_diagnosis_procedures__survey__train_cancer__no_projection", "Baseline +\nprocedures"),
)
METRICS = ("roc_auc", "pr_auc", "pr_auc_lift")
UNDEFINED_CI = {"missing_class", "fewer_than_two_in_a_class"}


def require_columns(frame, columns, source):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source}: missing columns: {', '.join(missing)}")


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    return pd.read_csv(path)


def prepare_metrics(frame, metrics, source):
    """Keep recorded endpoints intact, including CIs not containing the estimate."""
    frame = frame.copy()
    needed = [name for metric in metrics for name in (metric, metric + "_ci95_low", metric + "_ci95_high")]
    require_columns(frame, needed, source)
    for name in needed:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    require_columns(frame, ["prevalence"], source)
    frame["prevalence"] = pd.to_numeric(frame.prevalence, errors="raise")
    if ((frame.prevalence < 0) | (frame.prevalence > 1) | ~np.isfinite(frame.prevalence)).any():
        raise ValueError(f"{source}: prevalence must be finite and between 0 and 1.")
    for metric in metrics:
        value = frame[metric].to_numpy(dtype=float)
        low = frame[metric + "_ci95_low"].to_numpy(dtype=float)
        high = frame[metric + "_ci95_high"].to_numpy(dtype=float)
        complete = np.isfinite(low) & np.isfinite(high)
        incomplete = np.isfinite(low) != np.isfinite(high)
        status = frame.get("ci_status", pd.Series("", index=frame.index)).fillna("")
        unavailable = status.isin(UNDEFINED_CI).to_numpy()
        if incomplete.any() or ((~complete) & ~unavailable).any():
            raise ValueError(
                f"{source}: missing {metric} confidence intervals. Finish run_performance_ci.py "
                "for this split before plotting; intervals are not fabricated."
            )
        if (np.isinf(value) | np.isinf(low) | np.isinf(high)).any():
            raise ValueError(f"{source}: infinite {metric} value or CI endpoint.")
        if ((low > high) & complete).any() or (complete & ~np.isfinite(value)).any():
            raise ValueError(f"{source}: invalid {metric} interval or missing point estimate.")
        if (unavailable & complete).any():
            raise ValueError(f"{source}: {metric} CI conflicts with ci_status.")
        if ((~np.isfinite(value)) & ~unavailable).any():
            raise ValueError(f"{source}: {metric} is undefined without a recorded explanation.")
        for values in (value, low, high):
            finite = values[np.isfinite(values)]
            if (finite < 0).any() or (metric != "pr_auc_lift" and (finite > 1).any()):
                raise ValueError(f"{source}: {metric} is outside its valid range.")
        if metric == "pr_auc_lift":
            require_columns(frame, ["pr_auc"], source)
            ap = pd.to_numeric(frame.pr_auc, errors="raise").to_numpy(dtype=float)
            prevalence = frame.prevalence.to_numpy(dtype=float)
            eligible = np.isfinite(value) & (prevalence > 0)
            if not np.allclose(value[eligible], ap[eligible] / prevalence[eligible], rtol=1e-4, atol=1e-7):
                raise ValueError(f"{source}: lift does not equal AUPRC / evaluation prevalence.")
    return frame


def table_rows(frame, split, cohort, source):
    require_columns(frame, ["experiment_id", "split", "cohort"], source)
    subset = frame.loc[(frame["split"] == split) & (frame.cohort == cohort)].copy()
    if subset.empty:
        raise ValueError(f"{source}: no rows for split={split}, cohort={cohort}.")
    expected = {f"{period}/{name}": (period, key, label, index)
                for period in PERIODS for index, (key, name, label) in enumerate(CONFIGURATIONS)}
    selected = subset.loc[subset.experiment_id.isin(expected)].copy()
    if selected.experiment_id.duplicated().any():
        raise ValueError(f"{source}: duplicate table configuration/period rows.")
    missing = sorted(set(expected) - set(selected.experiment_id))
    if missing:
        raise ValueError(f"{source}: expected both history periods and all five configurations, "
                         "including the baseline. Missing: " + ", ".join(missing)
                         + ". Use comparison_metrics.csv, not table_ablation_test_metrics.csv.")
    selected["history_period"] = selected.experiment_id.map(lambda key: expected[key][0])
    if "period" in selected and not selected.period.eq(selected.history_period).all():
        raise ValueError(f"{source}: period disagrees with experiment_id.")
    selected["plot_configuration"] = selected.experiment_id.map(lambda key: expected[key][1])
    selected["configuration_label"] = selected.experiment_id.map(lambda key: expected[key][2].replace("\n", " "))
    selected["configuration_order"] = selected.experiment_id.map(lambda key: expected[key][3])
    return prepare_metrics(selected.sort_values(["configuration_order", "history_period"]), METRICS, source)


def gene_rows(frame, split, cohort, source, requested_genes=None, order="auroc", period="full_history"):
    require_columns(frame, ["gene", "split", "cohort"], source)
    selected = frame.loc[(frame["split"] == split) & (frame.cohort == cohort)].copy()
    if "experiment_id" in selected:
        selected = selected.loc[selected.experiment_id == f"{period}/{BASELINE}"].copy()
    if "period" in selected:
        selected = selected.loc[selected.period == period].copy()
    if selected.empty:
        raise ValueError(f"{source}: no {period} baseline genes for split={split}, cohort={cohort}.")
    if selected.gene.isna().any() or selected.gene.duplicated().any():
        raise ValueError(f"{source}: gene names must be present and unique within this baseline/cohort/split.")
    selected["gene"] = selected.gene.astype(str)
    if requested_genes:
        if len(set(requested_genes)) != len(requested_genes):
            raise ValueError("--genes must not contain duplicates.")
        missing = sorted(set(requested_genes) - set(selected.gene))
        if missing:
            raise ValueError("Requested genes missing from this baseline: " + ", ".join(missing))
        selected = selected.set_index("gene").loc[requested_genes].reset_index()
    selected = prepare_metrics(selected, ("roc_auc", "pr_auc_lift"), source)
    if not requested_genes:
        if order == "auroc":
            selected = selected.sort_values(["roc_auc", "gene"], ascending=[False, True], na_position="last")
        elif order == "alphabetical":
            selected = selected.sort_values("gene")
    selected["gene_order"] = np.arange(len(selected))
    selected["history_period"] = period
    selected["experiment_id"] = f"{period}/{BASELINE}"
    return selected.reset_index(drop=True)


def paired_gene_rows(tables, sources, split, cohort, requested_genes=None, order="auroc"):
    full = gene_rows(tables["full_history"], split, cohort, sources["full_history"],
                     requested_genes, order, period="full_history")
    pre = gene_rows(tables["pre_malignancy"], split, cohort, sources["pre_malignancy"],
                    requested_genes, order, period="pre_malignancy")
    if set(full.gene) != set(pre.gene):
        raise ValueError("The two baseline models have different gene sets. Use --genes to select "
                         "a common subset explicitly. Missing from full history: "
                         + ", ".join(sorted(set(pre.gene) - set(full.gene)))
                         + "; missing from pre-malignancy: "
                         + ", ".join(sorted(set(full.gene) - set(pre.gene))))
    return pd.concat([full, pre], ignore_index=True)


def draw_intervals(ax, positions, frame, metric, color, marker="o", horizontal=False):
    """Draw endpoints directly rather than altering an asymmetric percentile CI."""
    values = frame[metric].to_numpy(dtype=float)
    low = frame[metric + "_ci95_low"].to_numpy(dtype=float)
    high = frame[metric + "_ci95_high"].to_numpy(dtype=float)
    finite = np.isfinite(values)
    have_ci = np.isfinite(low) & np.isfinite(high) & finite
    if horizontal:
        ax.hlines(positions[have_ci], low[have_ci], high[have_ci], color=color, lw=1.6, zorder=3)
        for endpoints in (low, high):
            ax.scatter(endpoints[have_ci], positions[have_ci], marker="|", color=color, s=40, zorder=3)
        ax.scatter(values[have_ci], positions[have_ci], marker=marker, color=color, s=38, zorder=4)
        ax.scatter(values[finite & ~have_ci], positions[finite & ~have_ci], marker=marker,
                   facecolors="white", edgecolors=color, s=38, linewidths=1.4, zorder=4)
        for position in positions[~finite]:
            ax.text(0.015, position, "n/a", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="#666666")
    else:
        ax.vlines(positions[have_ci], low[have_ci], high[have_ci], color=color, lw=1.8, zorder=3)
        for endpoints in (low, high):
            ax.scatter(positions[have_ci], endpoints[have_ci], marker="_", color=color, s=48, zorder=3)
        ax.scatter(positions[have_ci], values[have_ci], marker=marker, color=color, s=52, zorder=4)
        ax.scatter(positions[finite & ~have_ci], values[finite & ~have_ci], marker=marker,
                   facecolors="white", edgecolors=color, s=52, linewidths=1.4, zorder=4)
        for position in positions[~finite]:
            ax.text(position, 0.025, "n/a", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#666666")


def set_metric_axis(ax, frame, metric, horizontal=False):
    values = np.concatenate([frame[c].to_numpy(dtype=float) for c in
                             (metric, metric + "_ci95_low", metric + "_ci95_high")])
    values = values[np.isfinite(values)]
    upper = max(float(values.max()) * 1.12, 0.01) if len(values) else 1.0
    if metric == "roc_auc":
        limits = (0, 1)
        reference = 0.5
    elif metric == "pr_auc":
        limits = (0, min(1, max(upper, float(frame.prevalence.max()) * 1.15)))
        reference = None
    else:
        limits = (0, max(1.15, upper))
        reference = 1
    if horizontal:
        ax.set_xlim(*limits)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if reference is not None:
            ax.axvline(reference, color="#777777", ls="--", lw=1, zorder=1)
        ax.grid(axis="x", color="#D9DDE3", lw=0.7, zorder=0)
    else:
        ax.set_ylim(*limits)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if reference is not None:
            ax.axhline(reference, color="#777777", ls="--", lw=1, zorder=1)
        ax.grid(axis="y", color="#D9DDE3", lw=0.7, zorder=0)
    if metric == "pr_auc_lift":
        formatter = FuncFormatter(lambda value, _: f"{value:g}×")
        (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(formatter)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def interval_note(frame, metrics):
    missing_ci = any((np.isfinite(frame[metric]) & ~np.isfinite(frame[metric + "_ci95_low"])).any() for metric in metrics)
    missing_point = any((~np.isfinite(frame[metric])).any() for metric in metrics)
    note = "Points: estimates; whiskers: pointwise 95% confidence intervals."
    if missing_ci:
        note += " Open points: CI unavailable (insufficient cases or controls)."
    if missing_point:
        note += " n/a: metric undefined (missing class)."
    return note


def table_figure(frame, split, cohort):
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.8), sharex=True)
    for index, (ax, metric, title, ylabel) in enumerate(zip(
        axes, METRICS, ("AUROC", "AUPRC", "AUPRC lift"),
        ("Area under ROC curve", "Average precision", "AUPRC / evaluation prevalence"),
    )):
        for period in PERIODS:
            _, color, marker, offset = PERIOD_STYLE[period]
            rows = frame.loc[frame.history_period == period].sort_values("configuration_order")
            draw_intervals(ax, rows.configuration_order.to_numpy(dtype=float) + offset,
                           rows, metric, color, marker)
        set_metric_axis(ax, frame, metric)
        if metric == "roc_auc":
            ax.set_ylim(0.45, 0.70)
            ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
        if metric == "pr_auc" and np.allclose(frame.prevalence, frame.prevalence.iloc[0]):
            ax.axhline(frame.prevalence.iloc[0], color="#777777", ls="--", lw=1)
        ax.set_title(title, fontsize=13, fontweight="semibold", pad=13)
        ax.text(-0.12, 1.04, "ABC"[index], transform=ax.transAxes, fontsize=15, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(CONFIGURATIONS)), [item[2] for item in CONFIGURATIONS], fontsize=9)
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.set_xlim(-0.55, len(CONFIGURATIONS) - 0.45)
        ax.tick_params(axis="x", length=0, pad=10)
    handles = [Line2D([], [], color=PERIOD_STYLE[p][1], marker=PERIOD_STYLE[p][2], linestyle="none",
                      markersize=7, label=PERIOD_STYLE[p][0]) for p in PERIODS]
    fig.suptitle(f"EHR table configurations · {cohort.replace('_', '-')} cohort · {split} split", fontsize=15, y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False)
    note = interval_note(frame, METRICS)
    fig.text(0.5, 0.055, note, ha="center", fontsize=9, color="#444444")
    fig.text(0.5, 0.025, "All models include surveys and demographic context; cancer-only training. "
             "Lift is relative to prevalence (random-ranking baseline = 1×).", ha="center", fontsize=9, color="#444444")
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.25, top=0.79, wspace=0.32)
    return fig


def gene_figure(frame, split, cohort, lift_max=5.0):
    n_genes = frame.gene.nunique()
    height = max(8.4, 3.6 + 0.5 * n_genes)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, height), sharey="row", sharex="col")
    for row_index, period in enumerate(PERIODS):
        rows = frame.loc[frame.history_period == period].sort_values("gene_order")
        positions = rows.gene_order.to_numpy(dtype=float)
        period_label, color, marker, _ = PERIOD_STYLE[period]
        labels = []
        for _, row in rows.iterrows():
            count = row.get("n_pos", row.get("ci_n_pos", np.nan))
            labels.append(row.gene + (f"  (n={int(count):,})" if pd.notna(count) else ""))
        for column_index, (metric, title, xlabel) in enumerate(zip(
            ("roc_auc", "pr_auc_lift"), ("AUROC", "AUPRC lift"),
            ("Area under ROC curve", "AUPRC / gene-specific evaluation prevalence"),
        )):
            ax = axes[row_index, column_index]
            for position in positions[::2]:
                ax.axhspan(position - 0.5, position + 0.5, color="#F3F5F8", zorder=0)
            draw_intervals(ax, positions, rows, metric, color, marker=marker, horizontal=True)
            # Both history rows use the same scale; each row has its own ranking.
            set_metric_axis(ax, frame, metric, horizontal=True)
            if metric == "pr_auc_lift":
                ax.set_xlim(0, lift_max)
                overflow = (rows[metric].gt(lift_max)
                            | rows[metric + "_ci95_high"].gt(lift_max)).to_numpy()
                ax.scatter(np.full(int(overflow.sum()), lift_max), positions[overflow],
                           marker=">", color=color, s=38, clip_on=False, zorder=5)
            ax.set_title(f"{period_label} · {title}", fontsize=12, fontweight="semibold", pad=13)
            ax.text(-0.1, 1.025, "ABCD"[row_index * 2 + column_index], transform=ax.transAxes,
                    fontsize=15, fontweight="bold")
            ax.set_xlabel(xlabel if row_index == 1 else "")
            ax.tick_params(axis="y", length=0, pad=9)
            ax.tick_params(axis="x", labelbottom=True)
        axes[row_index, 0].set_yticks(positions, labels, fontsize=9)
        axes[row_index, 0].set_ylim(n_genes - 0.5, -0.5)
    fig.suptitle(f"Per-gene baseline performance\n{cohort.replace('_', '-')} cohort · {split} split", fontsize=14, y=0.98)
    fig.text(0.5, 0.052, f"Lift axes: 0–{lift_max:g}×. Right arrows: estimate or 95% CI extends beyond the displayed range.",
             ha="center", fontsize=8.5, color="#444444")
    fig.text(0.5, 0.035, interval_note(frame, ("roc_auc", "pr_auc_lift")), ha="center", fontsize=8.5, color="#444444")
    fig.text(0.5, 0.015, "n = gene carriers; each gene is evaluated against mutation-negative controls. "
             "Dashed lines: AUROC = 0.5; lift = 1×.", ha="center", fontsize=8.5, color="#444444")
    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.085, top=0.91, hspace=0.16, wspace=0.25)
    return fig


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig, frame, name, source, output, formats, dpi, figure_kind, gene_lift_max=5.0):
    paths = []
    for suffix in formats:
        path = output / f"{name}.{suffix}"
        fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    data_path = output / f"{name}__plotted_data.csv"
    plotted_data = frame.copy()
    if figure_kind == "per-gene":
        plotted_data["lift_display_max"] = gene_lift_max
        plotted_data["lift_estimate_beyond_axis"] = frame.pr_auc_lift.gt(gene_lift_max)
        plotted_data["lift_ci95_high_beyond_axis"] = frame.pr_auc_lift_ci95_high.gt(gene_lift_max)
    plotted_data.to_csv(data_path, index=False)
    metrics = METRICS if figure_kind == "table" else ("roc_auc", "pr_auc_lift")
    sources = [source] if isinstance(source, Path) else list(dict.fromkeys(source))
    metadata = {
        "figure_kind": figure_kind, "source_csvs": [str(path) for path in sources],
        "source_sha256": {str(path): file_hash(path) for path in sources},
        "figures": [p.name for p in paths], "plotted_data": data_path.name,
        "split": str(frame["split"].iloc[0]), "cohort": str(frame.cohort.iloc[0]),
        "metrics": list(metrics), "confidence_interval_columns": "<metric>_ci95_low and <metric>_ci95_high",
        "confidence_intervals": "Existing pointwise 95% endpoints; not recomputed or adjusted.",
        "lift_definition": "Non-interpolated average precision divided by prevalence in this exact evaluation sample.",
        "notes": interval_note(frame, metrics),
    }
    if figure_kind == "table":
        metadata["auroc_display_limits"] = [0.45, 0.70]
    if figure_kind == "per-gene":
        metadata["gene_order_by_history"] = {
            period: frame.loc[frame.history_period.eq(period)].sort_values("gene_order").gene.tolist()
            for period in PERIODS
        }
        metadata["lift_display_limits"] = [0, gene_lift_max]
        metadata["lift_overflow_marker"] = "Right arrow when estimate or upper 95% CI exceeds the display limit; original values retained."
    (output / f"{name}__metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for path in paths:
        print(f"Saved {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-output-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: TRAINING_OUTPUT_DIR/figures/performance")
    parser.add_argument("--comparison-csv", type=Path, help="Default: TRAINING_OUTPUT_DIR/comparison_metrics.csv")
    parser.add_argument("--per-gene-csv", type=Path, help="Combined per-gene CSV containing experiment_id or period for both histories")
    parser.add_argument("--full-per-gene-csv", type=Path, help="Override the full-history baseline per_gene_metrics.csv")
    parser.add_argument("--pre-per-gene-csv", type=Path, help="Override the pre-malignancy baseline per_gene_metrics.csv")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--cohorts", nargs="+", choices=("cancer", "non_cancer"), default=["cancer", "non_cancer"])
    parser.add_argument("--figures", nargs="+", choices=("table", "per-gene"), default=["table", "per-gene"])
    parser.add_argument("--genes", nargs="+", help="Optional gene subset, in the exact supplied order")
    parser.add_argument("--gene-order", choices=("auroc", "alphabetical", "input"), default="auroc",
                        help="Order genes separately within each history row (default: decreasing AUROC)")
    parser.add_argument("--gene-lift-max", type=float, default=5.0,
                        help="Maximum displayed per-gene lift (default: 5); off-scale estimates/CIs get arrows")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    if not np.isfinite(args.gene_lift_max) or args.gene_lift_max <= 0:
        parser.error("--gene-lift-max must be finite and positive")
    for field in ("cohorts", "figures", "formats"):
        setattr(args, field, list(dict.fromkeys(getattr(args, field))))
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.training_output_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else root / "figures" / "performance"
    comparison = args.comparison_csv.expanduser().resolve() if args.comparison_csv else root / "comparison_metrics.csv"
    jobs = []
    if "table" in args.figures:
        source = read_csv(comparison)
        for cohort in args.cohorts:
            jobs.append(("table", table_rows(source, args.split, cohort, comparison), comparison, cohort))
    if "per-gene" in args.figures:
        gene_sources, gene_tables = {}, {}
        for period, override in zip(PERIODS, (args.full_per_gene_csv, args.pre_per_gene_csv)):
            combined = False
            if override:
                path = override.expanduser().resolve()
            elif args.per_gene_csv:
                path = args.per_gene_csv.expanduser().resolve()
                combined = True
            else:
                path = root / period / BASELINE / "per_gene_metrics.csv"
                if not path.is_file():
                    path = root / "comparison_per_gene_metrics.csv"
                    combined = True
            table = read_csv(path)
            if combined and not {"experiment_id", "period"}.intersection(table.columns):
                raise ValueError(f"{path}: a combined per-gene CSV needs experiment_id or period. "
                                 "Use --full-per-gene-csv and --pre-per-gene-csv for individual files.")
            gene_sources[period], gene_tables[period] = path, table
        for cohort in args.cohorts:
            paired = paired_gene_rows(gene_tables, gene_sources, args.split, cohort, args.genes, args.gene_order)
            jobs.append(("per-gene", paired, list(gene_sources.values()), cohort))
    # Validate every requested figure before creating any output.
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    for kind, frame, path, cohort in jobs:
        if kind == "table":
            fig = table_figure(frame, args.split, cohort)
            name = f"figure1_table_performance__{args.split}__{cohort}"
        else:
            fig = gene_figure(frame, args.split, cohort, lift_max=args.gene_lift_max)
            name = f"figure2_per_gene__full_and_pre_malignancy_baselines__{args.split}__{cohort}"
        save_figure(fig, frame, name, path, output, args.formats, args.dpi, kind, gene_lift_max=args.gene_lift_max)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2)
