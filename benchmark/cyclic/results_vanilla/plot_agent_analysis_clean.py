#!/usr/bin/env python3
"""Cleaner plots for cyclic_vanilla_failed_agent analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


ROOT = Path("/data/kelsey/code/agent/structllm_v2")
ANALYSIS = ROOT / "runs" / "cyclic_vanilla_failed_agent_analysis"

matplotlib.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":        7,
    "axes.titlesize":   8,
    "axes.labelsize":   7,
    "xtick.labelsize":  6,
    "ytick.labelsize":  6,
    "legend.fontsize":  6,
    "legend.frameon":   False,
    "axes.linewidth":   0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "pdf.fonttype":     42,
})

VAN_C = "#4477AA"
AGT_C = "#228833"
IMP_C = "#EE7733"
NEU_C = "#AAAAAA"
WRS_C = "#CC3311"
GRY = "#CCCCCC"
GRY_DK = "#777777"


def case_color(delta: float) -> str:
    if delta > 0.05:
        return IMP_C
    if delta < -0.02:
        return WRS_C
    return NEU_C


def draw_box(ax, data, pos, color, w=0.24):
    data = np.asarray(pd.Series(data).dropna(), dtype=float)
    if len(data) == 0:
        return
    q25, med, q75 = np.percentile(data, [25, 50, 75])
    iqr = q75 - q25
    lo_vals = data[data >= q25 - 1.5 * iqr]
    hi_vals = data[data <= q75 + 1.5 * iqr]
    lo = lo_vals.min() if len(lo_vals) else data.min()
    hi = hi_vals.max() if len(hi_vals) else data.max()

    ax.add_patch(mpatches.FancyBboxPatch(
        (pos - w, q25), 2 * w, q75 - q25,
        boxstyle="square,pad=0", lw=0.8,
        edgecolor=color, facecolor=color, alpha=0.18, zorder=3))
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos - w, q25), 2 * w, q75 - q25,
        boxstyle="square,pad=0", lw=0.8,
        edgecolor=color, facecolor="none", zorder=4))
    ax.plot([pos - w, pos + w], [med, med], color=color, lw=1.7, zorder=5)
    ax.plot([pos, pos], [lo, q25], color=color, lw=0.7, zorder=3)
    ax.plot([pos, pos], [q75, hi], color=color, lw=0.7, zorder=3)
    ax.scatter(pos, data.mean(), marker="D", s=12, color=color,
               zorder=6, lw=0.3, edgecolors="white")


def panel_a_scatter(ax, comp: pd.DataFrame) -> None:
    lim = (0, 0.65)
    ax.plot(lim, lim, color=GRY, lw=0.9, ls="--", zorder=1)

    for _, row in comp.iterrows():
        c = case_color(row["delta_agent_all"])
        ax.scatter(
            row["vanilla_best_DockQ"],
            row["agent_all_best_DockQ"],
            color=c, s=32, zorder=3, linewidths=0.3,
            edgecolors="white", alpha=0.92,
        )

    label_df = pd.concat([
        comp.nlargest(6, "delta_agent_all"),
        comp.nsmallest(2, "delta_agent_all"),
    ]).drop_duplicates("job_id")
    offsets = [
        (0.012, 0.018), (0.014, -0.025), (-0.052, 0.012),
        (0.012, 0.028), (-0.050, -0.018), (0.016, -0.018),
        (0.012, 0.018), (0.012, -0.022),
    ]
    for (_, row), (dx, dy) in zip(label_df.iterrows(), offsets):
        c = case_color(row["delta_agent_all"])
        ax.annotate(
            row["job_id"],
            xy=(row["vanilla_best_DockQ"], row["agent_all_best_DockQ"]),
            xytext=(row["vanilla_best_DockQ"] + dx, row["agent_all_best_DockQ"] + dy),
            fontsize=4.9, color=c,
            arrowprops=dict(arrowstyle="-", lw=0.45, color=c),
        )

    n = len(comp)
    n_imp = int((comp["delta_agent_all"] > 0.05).sum())
    n_neu = int(((comp["delta_agent_all"] >= -0.02) & (comp["delta_agent_all"] <= 0.05)).sum())
    n_wrs = int((comp["delta_agent_all"] < -0.02).sum())
    leg = [
        mpatches.Patch(color=IMP_C, label=f"improved  (n={n_imp})"),
        mpatches.Patch(color=NEU_C, label=f"neutral   (n={n_neu})"),
        mpatches.Patch(color=WRS_C, label=f"worse     (n={n_wrs})"),
    ]
    ax.legend(handles=leg, loc="upper right", fontsize=5.5)
    ax.text(0.08, 0.78, "agent better", transform=ax.transAxes,
            fontsize=5.5, color=AGT_C)
    ax.text(0.56, 0.19, "vanilla\nbetter", transform=ax.transAxes,
            fontsize=5.5, color=VAN_C)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("DockQ - vanilla round0")
    ax.set_ylabel("DockQ - agent best across rounds")
    ax.set_title(f"Cyclic failed-vanilla subset: vanilla vs agent\n(best per case, n={n})")


def panel_b_delta(ax, comp: pd.DataFrame) -> None:
    m = comp.sort_values("delta_agent_all").reset_index(drop=True)
    x = np.arange(len(m))
    colors = [case_color(v) for v in m["delta_agent_all"]]
    ax.axhline(0, color=GRY_DK, lw=0.8, zorder=1)
    ax.vlines(x, 0, m["delta_agent_all"], color=colors, lw=1.0, alpha=0.75)
    ax.scatter(x, m["delta_agent_all"], color=colors, s=18, zorder=3,
               linewidths=0.25, edgecolors="white")
    ax.axhline(m["delta_agent_all"].median(), color="black", lw=0.8, ls=":",
               label=f"median Δ={m['delta_agent_all'].median():.3f}")
    label_indices = list(range(2)) + list(range(len(m) - 5, len(m)))
    for j, idx in enumerate(label_indices):
        row = m.iloc[idx]
        top = row["delta_agent_all"] >= 0
        dy = (0.035 + 0.018 * (j % 3)) if top else (-0.035 - 0.014 * (j % 2))
        ax.annotate(row["job_id"], xy=(idx, row["delta_agent_all"]),
                    xytext=(idx, row["delta_agent_all"] + dy),
                    ha="center", fontsize=4.8, color=case_color(row["delta_agent_all"]),
                    arrowprops=dict(arrowstyle="-", lw=0.35, color=case_color(row["delta_agent_all"])))
    ax.set_xlim(-1, len(m))
    ax.set_xlabel("Cases sorted by ΔDockQ")
    ax.set_ylabel("ΔDockQ (agent best - vanilla)")
    n_pos = int((m["delta_agent_all"] > 0).sum())
    n_strong = int((m["delta_agent_all"] > 0.05).sum())
    ax.set_title(f"Agentic improvement per case\nΔ>0: {n_pos}/67, Δ>0.05: {n_strong}/67")
    ax.legend(loc="upper left", fontsize=5.5)


def standalone_panel_a(comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    panel_a_scatter(ax, comp)
    fig.tight_layout()
    out_png = ANALYSIS / "agent_vs_vanilla_panelA_style.png"
    out_pdf = ANALYSIS / "agent_vs_vanilla_panelA_style.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)


def panel_c_round_distribution(ax, agent: pd.DataFrame, vanilla: pd.DataFrame) -> None:
    rng = np.random.default_rng(7)
    positions = sorted(agent["round"].dropna().astype(int).unique())
    vanilla_sample_median = float(vanilla["DockQ"].median())
    vanilla_best_median = float(
        vanilla.sort_values("DockQ", ascending=False).groupby("job_id").first()["DockQ"].median()
    )
    ax.axhline(vanilla_sample_median, color=VAN_C, lw=1.2, ls="-",
               label=f"vanilla all-structure median={vanilla_sample_median:.3f}")
    ax.axhline(vanilla_best_median, color=VAN_C, lw=1.0, ls="--",
               label=f"vanilla per-case best median={vanilla_best_median:.3f}")

    for pos in positions:
        vals = agent.loc[agent["round"] == pos, "DockQ"].dropna().values
        draw_box(ax, vals, pos, AGT_C)
        jitter = rng.uniform(-0.19, 0.19, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jitter, vals,
                   s=5, color=AGT_C, alpha=0.16, linewidths=0, zorder=2)
        ax.text(pos, np.nanpercentile(vals, 97) + 0.025, f"n={len(vals)}",
                ha="center", va="bottom", fontsize=4.9, color=GRY_DK)

    ax.set_xlim(min(positions) - 0.55, max(positions) + 0.55)
    ax.set_ylim(-0.02, 0.66)
    ax.set_xticks(positions)
    ax.set_xlabel("Agent round")
    ax.set_ylabel("DockQ of all sampled structures")
    ax.set_title("All sampled structures by round\n(box + all points; vanilla = horizontal lines)")
    ax.legend(loc="upper right", fontsize=5.2)


def main() -> None:
    comp = pd.read_csv(ANALYSIS / "case_comparison.csv")
    agent = pd.read_csv(ANALYSIS / "agent_metrics.csv")
    vanilla = pd.read_csv(ROOT / "benchmark" / "cyclic" / "results_vanilla" / "vanilla_metrics.csv")
    vanilla = vanilla[vanilla["job_id"].isin(comp["job_id"])].copy()

    fig = plt.figure(figsize=(11.2, 4.2))
    gs = fig.add_gridspec(1, 3, wspace=0.36, left=0.065, right=0.985,
                          top=0.84, bottom=0.15, width_ratios=[1.12, 1.06, 1.22])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]

    panel_a_scatter(axes[0], comp)
    panel_b_delta(axes[1], comp)
    panel_c_round_distribution(axes[2], agent, vanilla)

    for ax, lbl in zip(axes, "abc"):
        ax.text(-0.16, 1.10, lbl, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top")

    out_png = ANALYSIS / "agent_clean_summary.png"
    out_pdf = ANALYSIS / "agent_clean_summary.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    standalone_panel_a(comp)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
