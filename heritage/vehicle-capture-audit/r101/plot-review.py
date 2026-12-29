"""Plot only region-level statistics from polar-audit.py."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


MODELS = (
    ("zero", "Zero modulation", "#596579", "o"),
    ("local", "Local fit", "#087f8c", "s"),
    ("other_sweeps_pool", "Other sweeps, all regions", "#7666ad", "^"),
    ("other_sweeps_same_class", "Other sweeps, same class", "#bf5c20", "D"),
)
REGION_NAMES = {
    "rear-side-window": "Rear side window",
    "front-side-window": "Front side window",
    "door-paint": "Door paint",
    "wheel-region": "Wheel",
    "roof-glare": "Roof highlight",
    "door-glare": "Door highlight",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    regions = list(results["summary"].items())
    y = np.arange(len(regions))
    labels = [
        f"{key.split('/')[0].split('_')[-1]}  {REGION_NAMES[key.split('/')[1]]}"
        for key, _ in regions
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#c5cbd3",
        "axes.labelcolor": "#25364a",
        "text.color": "#172c40",
        "xtick.color": "#395165",
        "ytick.color": "#25364a",
        "svg.hashsalt": "r101-polar-audit",
    })
    fig, (error_ax, component_ax, fold_ax) = plt.subplots(
        1, 3, figsize=(15, 7.25), gridspec_kw={"width_ratios": [1.25, 1.05, 0.80]},
    )
    fig.subplots_adjust(left=0.165, right=0.98, bottom=0.205, top=0.79, wspace=0.27)
    fig.text(0.035, 0.940, "R101   Polarization response across vehicle regions", fontsize=23, fontweight="bold")
    gate = results["same_class_gate"]
    fig.text(
        0.035, 0.890,
        f"DensePol v1.0  /  3 outdoor sweeps  /  540 verified frames  /  "
        f"Same-class transfer passed {gate['passed_regions']} of {gate['eligible_regions']} regions",
        fontsize=11,
    )
    for axis in (error_ax, component_ax, fold_ax):
        axis.set_ylim(len(y) - 0.5, -0.5)
        axis.set_yticks(y)
        axis.tick_params(axis="y", length=0)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in (error_ax, component_ax):
        axis.grid(axis="x", color="#e2e8ee", linewidth=0.8)
        axis.set_axisbelow(True)

    error_ax.set_title("Held-out orthogonal half-difference", loc="left", fontweight="bold", pad=12)
    error_ax.set_xlabel("Normalized RMSE (%) · lower is better")
    error_ax.set_yticklabels(labels)
    for index, (name, label, color, marker) in enumerate(MODELS):
        column = [row["test_difference_error_pct_p50_median_fold"].get(name, np.nan) for _, row in regions]
        error_ax.scatter(column, y + (index - 1.5) * 0.13, label=label, color=color, marker=marker, s=33)
    error_ax.set_xlim(left=0)

    component_ax.set_title("Modulation and pair-mean error", loc="left", fontweight="bold", pad=12)
    component_ax.set_xlabel("% of training pair mean")
    component_ax.set_yticklabels([])
    component_ax.barh(
        y - 0.13, [row["training_modulation_pct_p50_median_fold"] for _, row in regions],
        height=0.24, color="#087f8c", label="Fitted modulation (training)",
    )
    component_ax.barh(
        y + 0.13, [row["test_pair_mean_error_pct_p50_median_fold"] for _, row in regions],
        height=0.24, color="#ad657a", label="Pair-mean RMSE (held out)",
    )
    component_ax.set_xlim(left=0)

    fold_ax.set_title("Same-class gain vs zero", loc="left", fontweight="bold", pad=12)
    gains = np.full((len(regions), 3), np.nan)
    for index, (_, row) in enumerate(regions):
        same_class = row["gain_pct_vs_zero"].get("other_sweeps_same_class")
        if same_class:
            gains[index] = same_class["folds_pct"]
    colormap = matplotlib.colors.ListedColormap(["#edc2bd", "#d9eee6"])
    colormap.set_bad("#f2f4f6")
    signs = np.where(np.isfinite(gains), gains >= 0, np.nan)
    fold_ax.imshow(signs, cmap=colormap, aspect="auto", vmin=0, vmax=1)
    for (row, column), gain in np.ndenumerate(gains):
        label = f"{gain:+.0f}%" if np.isfinite(gain) else "n/a"
        fold_ax.text(column, row, label, ha="center", va="center", fontsize=9)
    fold_ax.set_xticks(range(3), ("0–29°", "30–59°", "60–89°"))
    fold_ax.set_yticklabels([])
    fold_ax.set_xlabel("Held-out axis block (plus 90°)")
    fold_ax.set_xlim(-0.5, 2.5)
    fold_ax.grid(which="minor", color="white", linewidth=2)
    fold_ax.set_xticks(np.arange(0.5, 2.5), minor=True)
    fold_ax.set_yticks(np.arange(0.5, len(y) - 0.5), minor=True)
    fold_ax.tick_params(which="minor", length=0)

    model_handles = [
        Line2D([], [], linestyle="none", marker=marker, color=color, label=label)
        for _, label, color, marker in MODELS
    ]
    component_handles, _ = component_ax.get_legend_handles_labels()
    fig.legend(handles=model_handles + component_handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 0.027), columnspacing=2.4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=130, facecolor="#ffffff", metadata={"Software": "R101 plot-review.py"})
    plt.close(fig)


if __name__ == "__main__":
    main()
