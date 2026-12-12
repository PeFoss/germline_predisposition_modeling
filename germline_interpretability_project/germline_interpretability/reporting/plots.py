"""Scientific plots retain every observed attribution value for the displayed tokens."""

import textwrap
from inspect import signature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cbook import boxplot_stats
from .data import save_plot_data

BLUE = "#3b78b5"
ORANGE = "#ed9348"


def concept_label(row, width=25, max_chars=90):
    value = getattr(row, "concept_name", "")
    if not isinstance(value, str) or not value.strip():
        value = f"MedRep row {int(row.medrep_row)}"
    value = " ".join(value.split())
    if len(value) > max_chars:
        value = value[: max_chars - 1] + "…"
    return (
        "\n".join(textwrap.wrap(value, width=width, break_long_words=False))
        + f" [{int(row.medrep_row)}]"
    )


def empty_plot(path, title, message):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)
    ax.set_axis_off()
    save_plot_data(path, {"status": pd.DataFrame([{"message": message}])}, {"title": title, "kind": "empty_plot"})
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_attention(summary, observations_path, folder, settings, title):
    top = (
        summary.dropna(subset=["attention_mean"])
        .sort_values("attention_mean", ascending=False)
        .head(settings.plot_top)
    )
    paths = [folder / "attention_top20_ymin1.png", folder / "attention_top20_full_range.png"]
    if top.empty:
        for path in paths:
            empty_plot(path, title, "No retained candidate tokens available.")
        return
    observations = pd.read_parquet(
        observations_path, columns=["subject_id", "medrep_row", "attention_over_uniform"]
    )
    observations = observations[observations.medrep_row.isin(top.medrep_row)]
    for path, minimum in zip(paths, [1.0, 0.0]):
        fig, ax = plt.subplots(figsize=(max(16, len(top) * 0.8), 7))
        x = np.arange(len(top))
        means = top.attention_mean.to_numpy()
        ax.bar(x, means, color=BLUE, alpha=0.35, zorder=2)
        for index, row in enumerate(top.itertuples(index=False)):
            low, high = getattr(row, "attention_ci95_low", np.nan), getattr(row, "attention_ci95_high", np.nan)
            if np.isfinite([low, high]).all():
                ax.vlines(index, low, high, color="#111111", linewidth=1.8, zorder=5)
                ax.hlines([low, high], index-.1, index+.1, color="#111111", zorder=5)
            ax.plot(index, row.attention_mean, marker="D", markersize=5, color=BLUE, markeredgecolor="white", zorder=6)
        rng = np.random.default_rng(settings.seed)
        below = 0
        point_frames = []
        maximum = max(1.0, float(means.max()), float(top.get("attention_ci95_high", means).max()))
        for index, row in enumerate(top.itertuples(index=False)):
            values = observations.loc[
                observations.medrep_row == row.medrep_row, "attention_over_uniform"
            ].to_numpy()
            jitter = rng.uniform(-0.23, 0.23, len(values))
            point_frames.append(observations.loc[observations.medrep_row == row.medrep_row].assign(
                x_plot=index+jitter, y_plot=values, layer="occurrence", clipped_by_axis=values<minimum))
            ax.scatter(
                index + jitter,
                values,
                s=6,
                c="#202020",
                alpha=0.3,
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
            if len(values):
                maximum = max(maximum, float(values.max()))
            if minimum == 1 and np.any(values < 1):
                hidden = values < 1
                below += int(hidden.sum())
                point_frames.append(observations.loc[observations.medrep_row == row.medrep_row].iloc[np.flatnonzero(hidden)].assign(
                    x_plot=index+jitter[hidden], y_plot=1., layer="below_boundary", clipped_by_axis=False))
                ax.scatter(
                    index + jitter[hidden],
                    np.full(hidden.sum(), 1.0),
                    s=9,
                    marker="v",
                    c=ORANGE,
                    alpha=0.2,
                    clip_on=False,
                    linewidths=0,
                    zorder=4,
                )
        ax.set_xticks(
            x,
            [concept_label(r) for r in top.itertuples(index=False)],
            rotation=55,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Attention / patient-specific uniform baseline")
        ax.set_title(
            title + "\nPatient-mean normalized attention and 95% CI; gray dots = all occurrence scores"
        )
        ax.axhline(1, color="#555555", linestyle=":", linewidth=1)
        ax.set_ylim(minimum, max(minimum + 0.05, maximum * 1.05))
        ax.grid(axis="y", alpha=0.2)
        note = "Gray dots: every occurrence. Blue diamonds/bars: equal-patient means. Whiskers: 95% patient bootstrap CI (undefined for n<2)."
        if minimum == 1:
            note += f" {below:,} values below 1 marked at boundary (orange ▼); see full-range companion and Parquet."
        fig.text(0.01, 0.005, note, fontsize=8, color="#4b5563")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(path, dpi=180, bbox_inches="tight")
        save_plot_data(path, {"summary": top.assign(x_plot=x), "points": pd.concat(point_frames, ignore_index=True)},
                       {"kind": "attention", "title": title, "seed": settings.seed, "ylim": list(ax.get_ylim()),
                        "score": "attention_over_uniform", "mean_unit": "patient", "point_unit": "occurrence"})
        plt.close(fig)
    plot_token_distributions(summary, "attention_mean", observations, "attention_over_uniform",
                             folder / "attention_top20_patient_boxplot.png", settings, title, attention=True)


def signed_top(table, column, count):
    valid = table.copy()
    valid[column] = pd.to_numeric(valid[column], errors="raise").astype(float)
    valid = valid[np.isfinite(valid[column])]
    positive = valid[valid[column] > 0].nlargest(count, column)
    negative = valid[valid[column] < 0].nsmallest(count, column)
    return pd.concat([positive, negative]).drop_duplicates("medrep_row").sort_values(column)


def plot_signed_values(
    table, column, path, title, xlabel, settings, observations_path=None, value_column=None
):
    top = signed_top(table, column, settings.plot_top)
    if top.empty:
        empty_plot(path, title, "No finite nonzero effects are available.")
        return
    observations = None
    if observations_path is not None:
        observations = pd.read_parquet(observations_path, columns=["subject_id", "medrep_row", value_column])
        observations = observations[observations.medrep_row.isin(top.medrep_row)]
    fig, ax = plt.subplots(figsize=(13, max(5, len(top) * 0.42)))
    y = np.arange(len(top))
    values = top[column].to_numpy()
    if observations is None:
        ax.barh(y, values, color=[BLUE if v > 0 else ORANGE for v in values], alpha=0.7)
    rng = np.random.default_rng(settings.seed)
    point_frames = []
    if observations is not None:
        for index, row in enumerate(top.itertuples(index=False)):
            points = observations.loc[
                observations.medrep_row == row.medrep_row, value_column
            ].to_numpy()
            y_plot = index + rng.uniform(-0.19, 0.19, len(points))
            point_frames.append(observations.loc[observations.medrep_row == row.medrep_row].assign(x_plot=points, y_plot=y_plot))
            ax.scatter(
                points,
                y_plot,
                s=10,
                c="#222222",
                alpha=0.35,
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
    if observations is not None:
        prefix = column[:-5] if column.endswith("_mean") else column
        for index, row in enumerate(top.itertuples(index=False)):
            low, high = getattr(row, prefix+"_ci95_low", np.nan), getattr(row, prefix+"_ci95_high", np.nan)
            if np.isfinite([low, high]).all():
                ax.hlines(index, low, high, color="#111111", linewidth=2, zorder=5)
                ax.vlines([low, high], index-.1, index+.1, color="#111111", zorder=5)
            ax.plot(values[index], index, marker="D", color=BLUE if values[index]>0 else ORANGE,
                    markeredgecolor="white", markersize=6, zorder=6)
    labels = []
    for row in top.itertuples(index=False):
        label = concept_label(row, width=40)
        if hasattr(row, "q_value") and pd.notna(row.q_value) and row.q_value < 0.05:
            label += " *"
        labels.append(label)
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title + ("\nDots = every patient; diamond = mean; whisker = 95% patient bootstrap CI" if observations is not None else ""))
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    tables = {"summary": top.assign(y_plot=y)}
    if point_frames:
        tables["points"] = pd.concat(point_frames, ignore_index=True)
    save_plot_data(path, tables, {"kind": "signed_attribution" if observations is not None else "enrichment",
                                 "title": title, "score": column, "xlabel": xlabel, "seed": settings.seed})
    plt.close(fig)
    if observations is not None:
        plot_token_distributions(table, column, observations, value_column,
                                 path.with_name(path.stem + "_boxplot.png"), settings, title)


def plot_representations(frame, folder, title):
    for method in ("umap", "tsne"):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        x, y = frame[method + "_1"], frame[method + "_2"]
        for cluster in sorted(frame.latent_cluster.unique()):
            mask = frame.latent_cluster == cluster
            axes[0].scatter(x[mask], y[mask], s=15, alpha=0.7, label=f"Cluster {cluster}")
        axes[0].legend(fontsize=8)
        axes[0].set_title("Representation clusters")
        points = axes[1].scatter(
            x, y, c=frame.probability, cmap="viridis", vmin=0, vmax=1, s=15, alpha=0.8
        )
        fig.colorbar(points, ax=axes[1], label="Predicted probability")
        axes[1].set_title("Model predictions")
        for label, color, name in [(0, ORANGE, "Mutation-negative"), (1, BLUE, "Carrier")]:
            mask = frame.label == label
            axes[2].scatter(x[mask], y[mask], s=15, alpha=0.7, c=color, label=name)
        axes[2].legend(fontsize=8)
        axes[2].set_title("Observed labels")
        for ax in axes:
            ax.set_xlabel(method.upper() + " 1")
            ax.set_ylabel(method.upper() + " 2")
        fig.suptitle(title + " — " + method.upper())
        fig.tight_layout()
        path = folder / (method + "_representations.png")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        save_plot_data(path, {"observations": frame}, {"kind": "representations", "title": title, "method": method,
            "x": method+"_1", "y": method+"_2", "panels": ["latent_cluster", "probability", "label"]})
        plt.close(fig)


def plot_time(table, key, path, title):
    if table.empty:
        empty_plot(path, title, "No retained dated clinical occurrences.")
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    values = table.sort_values(key)
    ax.plot(values[key], values.mean_attention_over_uniform, marker="o", markersize=3, color=BLUE)
    ax.fill_between(
        values[key].to_numpy(),
        values.ci95_low.to_numpy(),
        values.ci95_high.to_numpy(),
        color=BLUE,
        alpha=0.15,
    )
    ax.axhline(1, color="#555555", linestyle=":", linewidth=1)
    if key == "relative_time_bin_days":
        ax.axvline(0, color="#888888", linestyle="--", linewidth=1)
    ax.set_xlabel(
        "Calendar year" if key == "calendar_year" else "Days relative to reference date (bin start)"
    )
    ax.set_ylabel("Mean attention / uniform baseline")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    save_plot_data(path, {"summary": values}, {"kind": "temporal_attention", "title": title, "x": key,
                    "y": "mean_attention_over_uniform", "band": ["ci95_low", "ci95_high"]})
    plt.close(fig)


def plot_agreement(pairs, path):
    methods = sorted(set(pairs.method_a) | set(pairs.method_b))
    if not methods:
        empty_plot(path, "Feature relevance method agreement", "Too few completed methods.")
        return
    values = np.eye(len(methods))
    values[~np.eye(len(methods), dtype=bool)] = np.nan
    mapping = {m: i for i, m in enumerate(methods)}
    for row in pairs.itertuples(index=False):
        values[mapping[row.method_a], mapping[row.method_b]] = values[
            mapping[row.method_b], mapping[row.method_a]
        ] = row.spearman_rho
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(methods)), methods, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(methods)), methods, fontsize=9)
    for i in range(len(methods)):
        for j in range(len(methods)):
            ax.text(
                j,
                i,
                f"{values[i,j]:.2f}" if np.isfinite(values[i, j]) else "NA",
                ha="center",
                va="center",
                fontsize=9,
            )
    ax.set_title("Rank agreement across attention, LOO and IG")
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    matrix = pd.DataFrame(values, columns=methods)
    matrix.insert(0, "method", methods)
    save_plot_data(path, {"correlations": pairs, "matrix": matrix}, {"kind": "rank_agreement", "methods": methods,
                   "color_limits": [-1, 1], "colormap": "coolwarm"})
    plt.close(fig)


def plot_consensus(table, direction, top, path, title):
    """Display selection ranks only for concepts meeting all three cutoffs."""
    columns = ["attention_selection_rank", f"ig_{direction}_selection_rank",
               f"loo_{direction}_selection_rank"]
    caption = title + f"\n{direction.title()} consensus: top {top} IG and LOO, also top {top} attention"
    if table.empty:
        empty_plot(path, caption, "No concepts satisfy all three top-rank cutoffs.")
        return
    values = table[columns].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, max(4, .55 * len(table) + 1.5)))
    im = ax.imshow(values, cmap="Blues_r", vmin=1, vmax=max(2, top), aspect="auto")
    ax.set_xticks(range(3), ["Attention", f"IG {direction}", f"LOO {direction}"])
    ax.set_yticks(range(len(table)), [concept_label(row, width=42) for row in table.itertuples(index=False)], fontsize=8)
    for i in range(len(table)):
        for j in range(3):
            ax.text(j, i, str(int(values[i, j])), ha="center", va="center",
                    color="white" if values[i, j] < (max(2, top) + 1) / 2 else "black", fontsize=9)
    ax.set_title(caption)
    fig.colorbar(im, ax=ax, label="Selection rank within method and direction (1 = highest)")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    matrix = pd.DataFrame(values, columns=columns)
    matrix.insert(0, "medrep_row", table.medrep_row.to_numpy())
    save_plot_data(path, {"summary": table, "rank_matrix": matrix},
                   {"kind": "directional_feature_consensus", "title": caption,
                    "direction": direction, "top_k": top, "columns": columns,
                    "color_limits": [1, max(2, top)], "colormap": "Blues_r"})
    plt.close(fig)


def plot_modalities(summary, patients, folder, settings, title):
    labels = ["Survey soft tokens", "MedRep tokens", "EHR non-MedRep tokens"]
    for metric, ylabel, suffix in [
        ("attention_mean", "Mean final-pool attention per token", "per_token"),
        ("attention_over_uniform", "Mean attention per token / uniform baseline", "normalized"),
        ("attention_mass", "Total final-pool attention mass", "mass"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        means = summary[metric+"_mean"].to_numpy()
        ax.bar(np.arange(3), means, color=[BLUE, ORANGE, "#66a182"], alpha=.5, zorder=2)
        rng = np.random.default_rng(settings.seed)
        point_frames = []
        for i, row in enumerate(summary.itertuples(index=False)):
            values = patients.loc[patients.modality==row.modality, metric].dropna().to_numpy()
            x_plot = i+rng.uniform(-.18,.18,len(values))
            point_frames.append(patients.loc[(patients.modality==row.modality) & patients[metric].notna()].assign(x_plot=x_plot, y_plot=values))
            ax.scatter(x_plot, values, s=10, c="#222222", alpha=.3,
                       rasterized=True, linewidths=0, zorder=3)
            low, high = getattr(row, metric+"_ci95_low"), getattr(row, metric+"_ci95_high")
            if np.isfinite([low, high]).all():
                ax.vlines(i, low, high, colors="#111111", linewidth=2, zorder=5)
                ax.hlines([low,high], i-.1, i+.1, colors="#111111", zorder=5)
            ax.plot(i, means[i], "D", color="#111111", markersize=5, zorder=6)
        if metric=="attention_over_uniform":
            ax.axhline(1, linestyle=":", color="#555555")
        ax.set_xticks(range(3), labels)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylabel)
        ax.set_title(title+"\nDots = patients; bars = means; whiskers = 95% patient bootstrap CIs")
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        path = folder / f"modality_attention_{suffix}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        save_plot_data(path, {"summary": summary.assign(x_plot=np.arange(3)), "points": pd.concat(point_frames, ignore_index=True)},
                       {"kind": "modality_attention", "title": title, "metric": metric, "labels": labels, "seed": settings.seed})
        plt.close(fig)


def plot_token_distributions(table, column, observations, value_column, path, settings, title, attention=False):
    """One box and all actual patient values per concept; whiskers describe spread."""
    top = (table.dropna(subset=[column]).nlargest(settings.plot_top, column)
           if attention else signed_top(table, column, settings.plot_top))
    if top.empty:
        empty_plot(path, title, "No finite token effects available.")
        return
    patients = (observations[observations.medrep_row.isin(top.medrep_row)]
                .groupby(["medrep_row", "subject_id"])[value_column].mean().reset_index())
    groups = {int(row): group for row, group in patients.groupby("medrep_row")}
    top = top[top.medrep_row.isin(groups)].copy()
    if top.empty:
        empty_plot(path, title, "No patient scores available for selected tokens.")
        return
    arrays = [groups[int(row)][value_column].to_numpy() for row in top.medrep_row]
    fig, ax = plt.subplots(figsize=(13, max(5, len(top)*.45)))
    y = np.arange(len(top))
    orientation = {"orientation":"horizontal"} if "orientation" in signature(ax.boxplot).parameters else {"vert":False}
    ax.boxplot(arrays, positions=y, widths=.55, showfliers=False, **orientation,
               patch_artist=True, manage_ticks=False,
               boxprops={"facecolor": "#c9d8e8", "alpha": .7},
               medianprops={"color": "#111111", "linewidth": 1.6})
    rng = np.random.default_rng(settings.seed)
    points, summaries, labels = [], [], []
    for index, (row, values) in enumerate(zip(top.itertuples(index=False), arrays)):
        y_plot = index+rng.uniform(-.19,.19,len(values))
        group = groups[int(row.medrep_row)]
        points.append(group.assign(x_plot=values, y_plot=y_plot))
        ax.scatter(values, y_plot, s=9, c="#222222", alpha=.3, linewidths=0,
                   rasterized=True, zorder=3)
        ax.plot(values.mean(), index, "D", color="#b32727", markersize=5, markeredgecolor="white", zorder=4)
        stats = boxplot_stats(values, whis=1.5)[0]
        summaries.append({"medrep_row": int(row.medrep_row), "y_plot":index, "n_patients":len(values),
                          **{key:stats[key] for key in ("mean", "med", "q1", "q3", "iqr", "whislo", "whishi")},
                          "n_outliers":len(stats["fliers"])})
        labels.append(concept_label(row, width=40)+f" (n={len(values)})")
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(1 if attention else 0, linestyle=":" if attention else "-", linewidth=.8, color="#555555")
    ax.set_xlabel("Patient-mean attention / uniform baseline" if attention else "Patient token attribution (logit units)")
    ax.set_title(title+"\nBoxes = middle 50%; center = median; whiskers = 1.5×IQR; dots = all patients; red diamond = mean")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    save_plot_data(path, {"summary":top, "box_statistics":pd.DataFrame(summaries),
                         "points":pd.concat(points,ignore_index=True)},
                   {"kind":"patient_token_boxplot", "title":title, "score":value_column,
                    "selection_column":column, "plot_top":settings.plot_top,
                    "patient_aggregation":"Mean within patient/concept; LOO/IG inputs already hold one summed effect per patient/concept.",
                    "whiskers":"1.5 times the interquartile range; NOT confidence intervals.",
                    "points":"Every actual token-present patient, including outliers; no bootstrap samples plotted.",
                    "seed":settings.seed})
    plt.close(fig)


def plot_ig_positions(summary, observations, path, title, max_position=None):
    if summary.empty:
        empty_plot(path, title+" — IG over EHR positions", "No retained MedRep IG scores available.")
        return
    values = summary.sort_values("ehr_position")
    x = values.ehr_position.to_numpy(dtype=float)
    y = values.mean_signed_ig.to_numpy(dtype=float)
    limit = max(float(np.max(np.abs(y))), 1e-8)
    norm = Normalize(vmin=-limit, vmax=limit)
    segments, segment_scores = [], []
    for i in range(len(x)-1):
        if x[i+1]-x[i] == 1:
            segments.append([[x[i],y[i]],[x[i+1],y[i+1]]])
            segment_scores.append((y[i]+y[i+1])/2)
    fig, ax = plt.subplots(figsize=(14,6))
    ax.scatter(observations.ehr_position, observations.signed_ig, s=3, alpha=.08,
               c="#555555", linewidths=0, rasterized=True, zorder=1)
    # Separate contiguous runs so bands do not bridge unscored EHR text.
    for group in np.split(np.arange(len(x)), np.flatnonzero(np.diff(x)>1)+1):
        if len(group)>1:
            ax.fill_between(x[group], values.ci95_low.to_numpy()[group], values.ci95_high.to_numpy()[group],
                            color="#999999", alpha=.18, zorder=2)
    if segments:
        collection = LineCollection(segments, cmap="coolwarm", norm=norm, linewidths=2.3, zorder=4)
        collection.set_array(np.asarray(segment_scores))
        ax.add_collection(collection)
    points = ax.scatter(x,y,c=y,cmap="coolwarm",norm=norm,s=12,zorder=5)
    fig.colorbar(points, ax=ax, label="Mean signed IG (blue < 0 < red)")
    ax.axhline(0, linewidth=.8, color="#555555")
    right = max(float(x.max()), float(max_position) if max_position is not None else 0., 1.)
    ax.set_xlim(0,right)
    ax.set_xlabel("EHR token position (zero-based, before survey soft-token insertion)")
    ax.set_ylabel("Signed IG (logit units)")
    ax.set_title(title+"\nColored line = mean IG at MedRep positions; gray points = every patient; band = 95% CI")
    ax.grid(alpha=.18)
    fig.tight_layout()
    fig.savefig(path,dpi=180,bbox_inches="tight")
    line_data = pd.DataFrame([{"x0":s[0][0],"y0":s[0][1],"x1":s[1][0],"y1":s[1][1],"color_score":c}
                              for s,c in zip(segments,segment_scores)],columns=["x0","y0","x1","y1","color_score"])
    save_plot_data(path,{"summary":values,"observations":observations,"line_segments":line_data},
                   {"kind":"ig_position", "title":title,"x":"ehr_position","y":"signed_ig",
                    "line_y":"mean_signed_ig", "colormap":"coolwarm","color_limits":[-limit,limit],
                    "xlim":[0,right],"unscored_positions":"Missing, never zero-filled; adjacent scored positions joined only."})
    plt.close(fig)
