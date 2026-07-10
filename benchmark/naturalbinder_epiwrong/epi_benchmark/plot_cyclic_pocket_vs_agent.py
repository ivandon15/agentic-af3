#!/usr/bin/env python3
"""Plot cyclic Protenix-pocket vs Agent metric comparisons."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


OUT_DIR = Path("analysis_cyclic_pocket_vs_agent")
PAIRED_CSV = OUT_DIR / "paired_case_comparison.csv"
SAMPLE_CSV = OUT_DIR / "sample_metrics.csv"
FIG_DIR = OUT_DIR / "figures"

BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
RED = "#E45756"
GRAY = "#7A7A7A"
LIGHT_GRAY = "#D8D8D8"


def savefig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def setup_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#ECECEC", linewidth=0.8)
    ax.set_axisbelow(True)


def paired_dockq(df: pd.DataFrame) -> None:
    ordered = df.sort_values("delta_dockq_agent_minus_pocket").reset_index(drop=True)
    x0, x1 = 0, 1
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    for _, row in ordered.iterrows():
        delta = row["delta_dockq_agent_minus_pocket"]
        color = GREEN if delta > 0 else RED if delta < 0 else GRAY
        ax.plot(
            [x0, x1],
            [row["Protenix-pocket_dockq_best"], row["Agent_dockq_best"]],
            color=color,
            alpha=0.55,
            linewidth=1.1,
        )
    ax.scatter(
        np.full(len(ordered), x0),
        ordered["Protenix-pocket_dockq_best"],
        s=28,
        color=BLUE,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label="Protenix-pocket",
    )
    ax.scatter(
        np.full(len(ordered), x1),
        ordered["Agent_dockq_best"],
        s=28,
        color=ORANGE,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label="Agent",
    )
    ax.set_xticks([x0, x1], ["Protenix-pocket", "Agent"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, max(0.85, ordered[["Protenix-pocket_dockq_best", "Agent_dockq_best"]].max().max() + 0.05))
    ax.set_ylabel("Best DockQ-like per case")
    ax.set_title("Paired best DockQ-like across 65 cyclic cases")
    setup_ax(ax)
    ax.legend(frameon=False, loc="upper left")
    savefig(fig, "paired_best_dockq")


def delta_bar(df: pd.DataFrame) -> None:
    ordered = df.sort_values("delta_dockq_agent_minus_pocket").reset_index(drop=True)
    colors = [GREEN if v > 0 else RED if v < 0 else GRAY for v in ordered["delta_dockq_agent_minus_pocket"]]
    fig_h = max(8.5, len(ordered) * 0.16)
    fig, ax = plt.subplots(figsize=(8.5, fig_h))
    ax.barh(np.arange(len(ordered)), ordered["delta_dockq_agent_minus_pocket"], color=colors, height=0.78)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_yticks(np.arange(len(ordered)), ordered["case"], fontsize=7)
    ax.set_xlabel("Agent - Protenix-pocket best DockQ-like")
    ax.set_title("Per-case DockQ-like delta")
    setup_ax(ax)
    ax.grid(True, axis="x", color="#ECECEC", linewidth=0.8)
    ax.grid(False, axis="y")
    savefig(fig, "dockq_delta_by_case")


def metric_distributions(df: pd.DataFrame) -> None:
    metrics = [
        ("DockQ-like", "Protenix-pocket_dockq_best", "Agent_dockq_best", "Higher is better"),
        ("Peptide RMSD (A)", "Protenix-pocket_best_sample_peptide_rmsd", "Agent_best_sample_peptide_rmsd", "Lower is better"),
        ("Protein RMSD (A)", "Protenix-pocket_best_sample_protein_rmsd", "Agent_best_sample_protein_rmsd", "Lower is better"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (ylabel, pocket_col, agent_col, subtitle) in zip(axes, metrics):
        data = [df[pocket_col].dropna().to_numpy(), df[agent_col].dropna().to_numpy()]
        parts = ax.violinplot(data, positions=[0, 1], showmeans=False, showmedians=False, widths=0.7)
        for body, color in zip(parts["bodies"], [BLUE, ORANGE]):
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.25)
        for key in ["cbars", "cmins", "cmaxes"]:
            parts[key].set_color(LIGHT_GRAY)
            parts[key].set_linewidth(0.8)
        bp = ax.boxplot(
            data,
            positions=[0, 1],
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.2},
            boxprops={"linewidth": 0.8},
            whiskerprops={"linewidth": 0.8},
            capprops={"linewidth": 0.8},
        )
        for box, color in zip(bp["boxes"], [BLUE, ORANGE]):
            box.set_facecolor(color)
            box.set_alpha(0.65)
        jitter_rng = np.random.default_rng(7)
        for x, vals, color in [(0, data[0], BLUE), (1, data[1], ORANGE)]:
            jitter = jitter_rng.normal(0, 0.035, size=len(vals))
            ax.scatter(np.full(len(vals), x) + jitter, vals, s=9, color=color, alpha=0.35, linewidth=0)
        ax.set_xticks([0, 1], ["Pocket", "Agent"])
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle, fontsize=10)
        setup_ax(ax)
    fig.suptitle("Best-sample metric distributions per case", y=1.04, fontsize=13)
    savefig(fig, "best_metric_distributions")


def rmsd_delta_scatter(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    scatter_specs = [
        ("delta_peptide_rmsd_agent_minus_pocket", "Peptide RMSD delta (Agent - Pocket, A)"),
        ("delta_protein_rmsd_agent_minus_pocket", "Protein RMSD delta (Agent - Pocket, A)"),
    ]
    for ax, (xcol, xlabel) in zip(axes, scatter_specs):
        colors = np.where(df["delta_dockq_agent_minus_pocket"] > 0, GREEN, RED)
        ax.scatter(df[xcol], df["delta_dockq_agent_minus_pocket"], s=36, c=colors, alpha=0.78, edgecolor="white", linewidth=0.4)
        ax.axhline(0, color="#333333", linewidth=0.9)
        ax.axvline(0, color="#333333", linewidth=0.9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("DockQ-like delta (Agent - Pocket)")
        setup_ax(ax)
        ax.grid(True, axis="both", color="#ECECEC", linewidth=0.8)
    axes[0].set_title("DockQ delta tracks peptide placement")
    axes[1].set_title("Protein RMSD delta is less explanatory")
    savefig(fig, "dockq_delta_vs_rmsd_delta")


def sample_level_hist(samples: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    specs = [
        ("DockQ_like", "Sample DockQ-like", (0, 1)),
        ("peptide_rmsd", "Sample peptide RMSD (A)", None),
        ("protein_rmsd", "Sample protein RMSD (A)", None),
    ]
    for ax, (col, xlabel, xlim) in zip(axes, specs):
        for method, color in [("Protenix-pocket", BLUE), ("Agent", ORANGE)]:
            vals = samples.loc[samples["method"].eq(method), col].dropna()
            upper = vals.quantile(0.98) if col != "DockQ_like" else 1.0
            bins = np.linspace(0, upper, 35)
            ax.hist(vals.clip(upper=upper), bins=bins, alpha=0.45, density=True, color=color, label=method)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        setup_ax(ax)
    axes[0].legend(frameon=False)
    fig.suptitle("All-sample metric distributions", y=1.04, fontsize=13)
    savefig(fig, "sample_metric_histograms")


def write_plot_notes(df: pd.DataFrame) -> None:
    improved = int((df["delta_dockq_agent_minus_pocket"] > 0).sum())
    worsened = int((df["delta_dockq_agent_minus_pocket"] < 0).sum())
    near_tie = int((df["delta_dockq_agent_minus_pocket"].abs() < 0.02).sum())
    lines = [
        "# Figure Notes",
        "",
        "- `paired_best_dockq`: each line is one case; green means Agent best DockQ-like is higher, red means lower.",
        "- `dockq_delta_by_case`: sorted per-case DockQ-like delta; this is the fastest way to spot outlier wins/losses.",
        "- `best_metric_distributions`: per-case best-selected structure distributions for DockQ-like, peptide RMSD, and protein RMSD.",
        "- `dockq_delta_vs_rmsd_delta`: checks whether DockQ gains are mostly explained by peptide placement or receptor/protein alignment differences.",
        "- `sample_metric_histograms`: all generated samples, not just per-case best.",
        "",
        f"Counts: Agent higher DockQ-like in {improved}/65 cases, lower in {worsened}/65 cases, near-tie abs(delta)<0.02 in {near_tie}/65 cases.",
        f"Mean DockQ-like delta: {df['delta_dockq_agent_minus_pocket'].mean():+.4f}; median: {df['delta_dockq_agent_minus_pocket'].median():+.4f}.",
        f"Mean peptide RMSD delta: {df['delta_peptide_rmsd_agent_minus_pocket'].mean():+.2f} A; mean protein RMSD delta: {df['delta_protein_rmsd_agent_minus_pocket'].mean():+.2f} A.",
    ]
    (OUT_DIR / "figure_notes.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    df = pd.read_csv(PAIRED_CSV)
    samples = pd.read_csv(SAMPLE_CSV)
    paired_dockq(df)
    delta_bar(df)
    metric_distributions(df)
    rmsd_delta_scatter(df)
    sample_level_hist(samples)
    write_plot_notes(df)
    print(f"Wrote figures to {FIG_DIR}")
    print(f"Wrote notes to {OUT_DIR / 'figure_notes.md'}")


if __name__ == "__main__":
    main()
