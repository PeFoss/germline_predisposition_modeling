#!/usr/bin/env python3
"""Create standalone ablation plots and a gene-panel positive-patient table.

This script reads the training CSVs written by the germline prediction project.
It performs no model inference and does not modify its inputs.

Example:
    python plot_ablation_and_gene_panel_counts.py \\
        --training-output-dir /path/to/saved_models_final \\
        --output-dir /path/to/paper_figures

The ablation results are written as three independent figures (AUROC, AUPRC,
and AUPRC lift). The gene-panel patient counts are written as a separate
standalone table figure and CSV.
"""
from __future__ import annotations

import argparse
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


PERIODS = ("full_history", "pre_malignancy")
PERIOD_STYLE = {
    "full_history": {"label": "Full history (FH)", "color": "#0072B2", "marker": "o", "offset": -0.14},
    "pre_malignancy": {"label": "Pre-malignancy (PM)", "color": "#D55E00", "marker": "s", "offset": 0.14},
}
SURVEY_STYLE = {"label": "Family-history only", "color": "#009E73", "marker": "D"}

BASELINE = "baseline__conditions_drugs__survey__train_cancer__no_projection"
NO_SURVEY_BASELINE_HINT = "conditions_drugs__no_survey"
TABLE_RUNS = (
    (0, "Baseline: condition_occurrence + drug_exposure\nFamily-history survey included",
     BASELINE, "baseline_with_survey"),
    (2, "Baseline: condition_occurrence + drug_exposure\nNo family-history survey",
     NO_SURVEY_BASELINE_HINT, "baseline_without_survey"),
    (3, "drug_exposure only\nFamily-history survey included",
     "medications_only__survey__train_cancer__no_projection", "medications_only"),
    (4, "condition_occurrence only\nFamily-history survey included",
     "diagnosis_only__survey__train_cancer__no_projection", "diagnosis_only"),
    (5, "condition_occurrence + drug_exposure + measurement\nFamily-history survey included",
     "medications_diagnosis_measurements__survey__train_cancer__no_projection", "with_measurements"),
    (6, "condition_occurrence + drug_exposure + procedure_occurrence\nFamily-history survey included",
     "medications_diagnosis_procedures__survey__train_cancer__no_projection", "with_procedures"),
)
METRICS = (("roc_auc", "AUROC"), ("pr_auc", "AUPRC"), ("pr_auc_lift", "AUPRC lift"))
UNDEFINED_CI = {"missing_class", "fewer_than_two_in_a_class"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-output-dir", type=Path, required=True,
                        help="Training output root containing comparison_metrics.csv and split_gene_counts.csv.")
    parser.add_argument("--output-dir", type=Path,
                        help="Output folder (default: TRAINING_OUTPUT_DIR/figures/ablation_and_gene_panel).")
    parser.add_argument("--comparison-csv", type=Path,
                        help="Override the default comparison_metrics.csv path.")
    parser.add_argument("--gene-counts-csv", type=Path,
                        help="Override the default split_gene_counts.csv path.")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--cohort", choices=("cancer", "non_cancer"), default="cancer")
    parser.add_argument("--lift-max", type=float, default=2.0,
                        help="Displayed maximum for AUPRC lift; estimates/CIs beyond it get arrows (default: 2x).")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if not np.isfinite(args.lift_max) or args.lift_max <= 0:
        parser.error("--lift-max must be finite and positive")
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    args.formats = list(dict.fromkeys(args.formats))
    return args


def read_csv(path: Path, required=()):
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
    return frame


def _period_and_core(experiment_id, period_value=None):
    value = str(experiment_id)
    if "/" in value:
        prefix, core = value.split("/", 1)
        if prefix in (*PERIODS, "shared_survey_controls"):
            return ("survey_only" if prefix == "shared_survey_controls" else prefix), core
    if period_value is not None and not pd.isna(period_value):
        p = str(period_value).strip().lower()
        if p in {"fh", "full", "full_history", "full history"}:
            return "full_history", value
        if p in {"pm", "pre_malignancy", "pre-malignancy", "premalignancy"}:
            return "pre_malignancy", value
    return None, value


def _survey_only_label(core, row):
    training_cohort = str(row.get("training_cohort", "")).lower()
    if "train_cancer_and_non_cancer" in core or "non_cancer" in training_cohort:
        return "Family-history only\nCancer + non-cancer training", 8
    return "Family-history only\nCancer-only training", 7


def _classify_row(row):
    period, core = _period_and_core(row.get("experiment_id", ""), row.get("period"))
    core = core.lower()
    if period == "survey_only" or core.startswith("survey_only__"):
        label, order = _survey_only_label(core, row)
        return {"history_period": "survey_only", "configuration_label": label,
                "configuration_order": order, "configuration_key": "survey_only"}

    if period not in PERIODS:
        return None
    if core == BASELINE:
        order, label, key = TABLE_RUNS[0][0], TABLE_RUNS[0][1], TABLE_RUNS[0][3]
    elif NO_SURVEY_BASELINE_HINT in core:
        order, label, key = TABLE_RUNS[1][0], TABLE_RUNS[1][1], TABLE_RUNS[1][3]
    else:
        match = next((item for item in TABLE_RUNS[2:] if core == item[2]), None)
        if match is None:
            return None
        order, label, _, key = match
    return {"history_period": period, "configuration_label": label,
            "configuration_order": order, "configuration_key": key}


def _add_metric_columns(frame, source):
    missing_base = sorted({"experiment_id", "split", "cohort", "roc_auc", "pr_auc", "pr_auc_lift", "prevalence"} - set(frame.columns))
    if missing_base:
        raise ValueError(f"{source}: missing columns: {', '.join(missing_base)}")
    frame = frame.copy()
    if "ci_status" not in frame:
        frame["ci_status"] = ""
    frame["ci_status"] = frame.ci_status.fillna("").astype(str).str.strip().str.lower()
    frame["prevalence"] = pd.to_numeric(frame.prevalence, errors="coerce")
    if ((frame.prevalence < 0) | (frame.prevalence > 1) | ~np.isfinite(frame.prevalence)).any():
        raise ValueError(f"{source}: prevalence must be finite and between 0 and 1.")
    for metric, _ in METRICS:
        for suffix in ("_ci95_low", "_ci95_high"):
            column = metric + suffix
            if column not in frame:
                frame[column] = np.nan
        columns = [metric, metric + "_ci95_low", metric + "_ci95_high"]
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        value = frame[metric].to_numpy(float)
        low = frame[metric + "_ci95_low"].to_numpy(float)
        high = frame[metric + "_ci95_high"].to_numpy(float)
        if (np.isinf(value) | np.isinf(low) | np.isinf(high)).any():
            raise ValueError(f"{source}: infinite value in {metric} or its CI.")
        incomplete = np.isfinite(low) != np.isfinite(high)
        if incomplete.any():
            raise ValueError(f"{source}: only one endpoint is present for some {metric} CIs.")
        complete = np.isfinite(low) & np.isfinite(high)
        unavailable = frame.ci_status.isin(UNDEFINED_CI).to_numpy()
        if ((~complete) & ~unavailable).any():
            raise ValueError(f"{source}: missing {metric} CIs for estimable rows. Run the project's CI step first; intervals are not fabricated.")
        if ((low > high) & complete).any():
            raise ValueError(f"{source}: {metric} CI lower endpoint exceeds its upper endpoint.")
        if (complete & ~np.isfinite(value)).any():
            raise ValueError(f"{source}: a {metric} CI exists without its point estimate.")
        if (unavailable & complete).any():
            raise ValueError(f"{source}: {metric} CI conflicts with ci_status.")
        if ((~np.isfinite(value)) & ~unavailable).any():
            raise ValueError(f"{source}: {metric} is undefined without a recorded ci_status.")
        if metric != "pr_auc_lift":
            for values in (value, low, high):
                finite = values[np.isfinite(values)]
                if ((finite < 0) | (finite > 1)).any():
                    raise ValueError(f"{source}: {metric} must be between 0 and 1.")
        else:
            for values in (value, low, high):
                if (values[np.isfinite(values)] < 0).any():
                    raise ValueError(f"{source}: AUPRC lift cannot be negative.")
    valid = frame.pr_auc.notna() & frame.pr_auc_lift.notna() & frame.prevalence.gt(0)
    if valid.any() and not np.allclose(frame.loc[valid, "pr_auc_lift"],
                                       frame.loc[valid, "pr_auc"] / frame.loc[valid, "prevalence"],
                                       rtol=1e-4, atol=1e-7):
        raise ValueError(f"{source}: pr_auc_lift is not AUPRC divided by evaluation prevalence.")
    return frame


def select_ablation_rows(frame, split, cohort, source):
    frame = _add_metric_columns(frame, source)
    selected = frame.loc[(frame.split.astype(str).str.lower() == split)
                         & (frame.cohort.astype(str).str.lower() == cohort)].copy()
    if selected.empty:
        raise ValueError(f"{source}: no rows for split={split}, cohort={cohort}.")
    classified = selected.apply(_classify_row, axis=1)
    keep = classified.notna()
    selected = selected.loc[keep].copy()
    metadata = pd.DataFrame(classified.loc[keep].tolist(), index=selected.index)
    selected = pd.concat([selected, metadata], axis=1)
    if selected.empty:
        raise ValueError(f"{source}: no recognized table-ablation or family-history-only experiment rows.")
    if selected.experiment_id.duplicated().any():
        duplicates = selected.loc[selected.experiment_id.duplicated(keep=False), "experiment_id"].astype(str).unique()
        raise ValueError(f"{source}: duplicate selected experiment rows: {', '.join(duplicates)}")

    # Require the requested table ablations and the matched with/without-FH
    # baseline for both history windows and both survey-only comparators.
    required_keys = [item[3] for item in TABLE_RUNS]
    expected = {(period, key) for period in PERIODS for key in required_keys}
    present = set(zip(selected.history_period, selected.configuration_key))
    missing = sorted(f"{period}/{key}" for period, key in expected - present)
    if missing:
        raise ValueError(f"{source}: missing table-ablation rows for {split}/{cohort}: " + ", ".join(missing))
    survey_labels = set(selected.loc[selected.history_period.eq("survey_only"), "configuration_label"])
    expected_survey_labels = {
        "Family-history only\nCancer-only training",
        "Family-history only\nCancer + non-cancer training",
    }
    missing_survey = sorted(expected_survey_labels - survey_labels)
    if missing_survey:
        raise ValueError(f"{source}: missing family-history-only comparator(s) for {split}/{cohort}: "
                         + "; ".join(label.replace("\n", " ") for label in missing_survey))
    return selected.sort_values(["configuration_order", "history_period"]).reset_index(drop=True)


def _draw_horizontal_intervals(ax, rows, y, metric, color, marker, xlim):
    values = pd.to_numeric(rows[metric], errors="coerce").to_numpy(float)
    low = pd.to_numeric(rows[metric + "_ci95_low"], errors="coerce").to_numpy(float)
    high = pd.to_numeric(rows[metric + "_ci95_high"], errors="coerce").to_numpy(float)
    finite = np.isfinite(values)
    has_ci = finite & np.isfinite(low) & np.isfinite(high)
    left, right = xlim
    if has_ci.any():
        clipped_low = np.clip(low[has_ci], left, right)
        clipped_high = np.clip(high[has_ci], left, right)
        yy = y[has_ci]
        ax.hlines(yy, clipped_low, clipped_high, color=color, linewidth=1.25, zorder=2)
        lo_in = (low[has_ci] >= left) & (low[has_ci] <= right)
        hi_in = (high[has_ci] >= left) & (high[has_ci] <= right)
        if lo_in.any(): ax.scatter(low[has_ci][lo_in], yy[lo_in], marker="|", color=color, s=35, zorder=2)
        if hi_in.any(): ax.scatter(high[has_ci][hi_in], yy[hi_in], marker="|", color=color, s=35, zorder=2)
        left_over = low[has_ci] < left
        right_over = high[has_ci] > right
        if left_over.any(): ax.scatter(np.full(left_over.sum(), left), yy[left_over], marker="<", color=color, s=26, clip_on=False, zorder=4)
        if right_over.any(): ax.scatter(np.full(right_over.sum(), right), yy[right_over], marker=">", color=color, s=26, clip_on=False, zorder=4)
    inside = finite & (values >= left) & (values <= right)
    if inside.any(): ax.scatter(values[inside], y[inside], color=color, marker=marker, s=39, zorder=3)
    outside_left = finite & (values < left)
    outside_right = finite & (values > right)
    if outside_left.any(): ax.scatter(np.full(outside_left.sum(), left), y[outside_left], color=color, marker="<", s=39, clip_on=False, zorder=4)
    if outside_right.any(): ax.scatter(np.full(outside_right.sum(), right), y[outside_right], color=color, marker=">", s=39, clip_on=False, zorder=4)
    missing = ~finite
    for yy in y[missing]:
        ax.text(0.01, yy, "n/a", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color="#687386")


def _figure_limits(frame, metric, lift_max):
    if metric == "roc_auc": return (0.45, 0.70)
    if metric == "pr_auc_lift": return (0.0, lift_max)
    values = np.concatenate([frame[c].to_numpy(float) for c in (metric, metric + "_ci95_low", metric + "_ci95_high")])
    values = values[np.isfinite(values)]
    upper = min(1.0, max(0.02, float(values.max()) * 1.12)) if len(values) else 1.0
    if "prevalence" in frame:
        prevalence = pd.to_numeric(frame.prevalence, errors="coerce").to_numpy(float)
        prevalence = prevalence[np.isfinite(prevalence)]
        if len(prevalence): upper = min(1.0, max(upper, float(prevalence.max()) * 1.15))
    return (0.0, upper)


def make_ablation_figure(frame, metric, title, split, cohort, lift_max):
    labels = (frame.sort_values("configuration_order").drop_duplicates("configuration_label")
              .configuration_label.tolist())
    label_to_y = {label: i for i, label in enumerate(labels)}
    fig_height = max(7.4, 3.2 + 0.62 * len(labels))
    fig, ax = plt.subplots(figsize=(12.8, fig_height))
    handles = [Line2D([], [], color=PERIOD_STYLE[p]["color"], marker=PERIOD_STYLE[p]["marker"],
                      linestyle="none", markersize=6.5, label=PERIOD_STYLE[p]["label"]) for p in PERIODS]
    handles.append(Line2D([], [], color=SURVEY_STYLE["color"], marker=SURVEY_STYLE["marker"],
                          linestyle="none", markersize=6.5, label="Family-history only"))
    fig.suptitle(f"Table and family-history ablation · {title}\n{cohort.replace('_','-')} cohort · {split} split",
                 x=0.02, y=0.99, ha="left", fontsize=14, fontweight="bold", color="#172B4D")
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.985),
               ncol=1, frameon=False, fontsize=8.5)

    xlim = _figure_limits(frame, metric, lift_max)
    for period in PERIODS:
        rows = frame.loc[frame.history_period.eq(period)].copy()
        if rows.empty: continue
        style = PERIOD_STYLE[period]
        y = rows.configuration_label.map(label_to_y).to_numpy(float) + style["offset"]
        _draw_horizontal_intervals(ax, rows, y, metric, style["color"], style["marker"], xlim)
    survey = frame.loc[frame.history_period.eq("survey_only")].copy()
    if not survey.empty:
        y = survey.configuration_label.map(label_to_y).to_numpy(float)
        _draw_horizontal_intervals(ax, survey, y, metric, SURVEY_STYLE["color"], SURVEY_STYLE["marker"], xlim)

    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8.3)
    ax.set_ylim(len(labels)-0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.set_xlabel({"roc_auc":"AUROC", "pr_auc":"AUPRC (average precision)",
                   "pr_auc_lift":"AUPRC / evaluation prevalence (lift)"}[metric], fontsize=10)
    ax.set_ylabel("Model input configuration", fontsize=9)
    ax.grid(axis="x", color="#D9DDE3", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if metric == "roc_auc":
        ax.set_xticks(np.arange(.45,.701,.05))
        ax.axvline(.5, color="#777777", linestyle="--", linewidth=.9, zorder=1)
        note = "Dashed line: AUROC = 0.5. Arrows mark estimates or 95% CIs outside 0.45–0.70."
    elif metric == "pr_auc":
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        prevalence = pd.to_numeric(frame.get("prevalence", pd.Series(dtype=float)), errors="coerce").dropna()
        if not prevalence.empty and np.allclose(prevalence, prevalence.iloc[0]):
            ax.axvline(float(prevalence.iloc[0]), color="#777777", linestyle="--", linewidth=.9, zorder=1)
            note = "Dashed line: evaluation prevalence."
        else:
            note = "Points show average precision; whiskers use saved 95% confidence intervals."
    else:
        ax.set_xticks([value for value in (0,1,2,5,10) if value <= lift_max])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
        ax.axvline(1, color="#777777", linestyle="--", linewidth=.9, zorder=1)
        note = f"Dashed line: random-ranking baseline = 1×. Right arrows mark estimates or 95% CIs beyond {lift_max:g}×."
    fig.text(.5,.035,note+" Open points indicate unavailable CIs; no intervals are imputed.",
             ha="center", fontsize=8.2, color="#444444")
    fig.subplots_adjust(left=.38,right=.97,top=.86,bottom=.13)
    return fig


def prepare_gene_counts(frame, cohort, source):
    required = {"gene", "split"}
    missing = sorted(required - set(frame.columns))
    if missing: raise ValueError(f"{source}: missing columns: {', '.join(missing)}")
    count_col = next((column for column in ("n_positive", "positive_patients", "positive_count", "n_pos") if column in frame), None)
    if count_col is None: raise ValueError(f"{source}: no positive-patient count column found (expected n_positive or n_pos).")
    data=frame.copy()
    if "cohort" in data:
        data=data.loc[data.cohort.astype(str).str.lower().eq(cohort)].copy()
    elif cohort != "cancer":
        raise ValueError(f"{source}: no cohort column; cannot select {cohort} gene counts.")
    if data.empty: raise ValueError(f"{source}: no gene counts for cohort={cohort}.")
    data["gene"]=data.gene.astype(str)
    data["split"]=data.split.astype(str).str.lower().replace({"val":"validation","valid":"validation","training":"train","testing":"test"})
    data["n_positive"]=pd.to_numeric(data[count_col],errors="raise")
    if (data.n_positive < 0).any() or not np.isfinite(data.n_positive).all():
        raise ValueError(f"{source}: positive-patient counts must be finite and nonnegative.")
    if not np.equal(data.n_positive, np.floor(data.n_positive)).all():
        raise ValueError(f"{source}: positive-patient counts must be whole numbers.")
    allowed={"train","validation","test"}
    unexpected=sorted(set(data.split)-allowed)
    if unexpected: raise ValueError(f"{source}: unexpected split values: {', '.join(unexpected)}")
    pivot=data.pivot_table(index="gene",columns="split",values="n_positive",aggfunc="sum",fill_value=0)
    for split in ("train","validation","test"):
        if split not in pivot: pivot[split]=0
    pivot=pivot[["train","validation","test"]].sort_index()
    pivot["total"]=pivot.sum(axis=1)
    return pivot.reset_index()


def make_gene_counts_figure(counts, cohort):
    n=len(counts)
    fig_height=max(8.5, 2.1 + .34*n)
    fig,ax=plt.subplots(figsize=(8.7,fig_height))
    ax.axis("off")
    ax.text(0,1.015,"Positive patients per gene by data split",transform=ax.transAxes,
            ha="left",va="bottom",fontsize=14,fontweight="bold",color="#172B4D")
    ax.text(0,.985,f"{cohort.replace('_','-')} cohort · pathogenic/likely pathogenic gene panel",
            transform=ax.transAxes,ha="left",va="bottom",fontsize=9,color="#687386")
    cells=[[r.gene,*[f"{int(getattr(r,col)):,}" for col in ("train","validation","test","total")]]
           for r in counts.itertuples(index=False)]
    table=ax.table(cellText=cells,colLabels=["Gene","Train","Validation","Test","Total"],
                   colWidths=[.34,.165,.165,.165,.165],cellLoc="center",colLoc="center",bbox=[.01,.015,.98,.94])
    table.auto_set_font_size(False); table.set_fontsize(9.0); table.scale(1,1.08)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("#D6DEE8"); cell.set_linewidth(.55)
        if row==0:
            cell.set_facecolor("#E9EEF5"); cell.set_text_props(weight="bold",color="#172B4D")
        elif col==0:
            cell.set_facecolor("#F6F8FB"); cell.set_text_props(weight="bold",ha="left")
        elif row%2==0: cell.set_facecolor("#FAFBFD")
    fig.text(.5,.008,"Counts are positive patients for each gene; Total sums across the three splits.",
             ha="center",fontsize=8.2,color="#444444")
    fig.subplots_adjust(left=.045,right=.985,top=.95,bottom=.03)
    return fig


def save_figure(fig, name, output, formats, dpi):
    paths=[]
    for suffix in formats:
        path=output/f"{name}.{suffix}"
        fig.savefig(path,dpi=dpi if suffix=="png" else None,facecolor="white",bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    for path in paths: print(f"Saved {path}")
    return paths


def main():
    args=parse_args()
    root=args.training_output_dir.expanduser().resolve()
    output=args.output_dir.expanduser().resolve() if args.output_dir else root/"figures"/"ablation_and_gene_panel"
    comparison_path=args.comparison_csv.expanduser().resolve() if args.comparison_csv else root/"comparison_metrics.csv"
    counts_path=args.gene_counts_csv.expanduser().resolve() if args.gene_counts_csv else root/"split_gene_counts.csv"

    comparison=read_csv(comparison_path)
    ablation=select_ablation_rows(comparison,args.split,args.cohort,comparison_path)
    raw_counts=read_csv(counts_path)
    counts=prepare_gene_counts(raw_counts,args.cohort,counts_path)

    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
    for metric,title in METRICS:
        fig=make_ablation_figure(ablation,metric,title,args.split,args.cohort,args.lift_max)
        name=f"ablation_{metric}__{args.split}__{args.cohort}"
        save_figure(fig,name,output,args.formats,args.dpi)
        data=ablation.copy()
        data["lift_display_max"]=args.lift_max if metric=="pr_auc_lift" else np.nan
        data["estimate_beyond_axis"]=(data[metric].lt(.45)|data[metric].gt(.70)) if metric=="roc_auc" else (data[metric].gt(args.lift_max) if metric=="pr_auc_lift" else False)
        data["ci95_low_original"]=data[metric+"_ci95_low"]
        data["ci95_high_original"]=data[metric+"_ci95_high"]
        data.to_csv(output/f"{name}__plotted_data.csv",index=False)
    fig=make_gene_counts_figure(counts,args.cohort)
    save_figure(fig,"gene_panel_patient_counts",output,args.formats,args.dpi)
    counts.to_csv(output/"gene_panel_patient_counts.csv",index=False)
    metadata={"training_output_dir":str(root),"comparison_csv":str(comparison_path),"gene_counts_csv":str(counts_path),
              "split":args.split,"cohort":args.cohort,"lift_display_max":args.lift_max,
              "ablation_metric_files":[f"ablation_{metric}__{args.split}__{args.cohort}" for metric,_ in METRICS],
              "gene_count_file":"gene_panel_patient_counts","capped_estimates_and_cis":"Shown at axis limit with arrows; original values retained in plotted-data CSVs."}
    (output/"plot_ablation_and_gene_panel_counts__metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(f"Plotted data and figures saved to {output}")
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError,ValueError,KeyError) as exc:
        print(f"Error: {exc}",file=sys.stderr)
        raise SystemExit(2)
