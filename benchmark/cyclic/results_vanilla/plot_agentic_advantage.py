#!/usr/bin/env python3
"""Plot where agentic search helps beyond fixed AF3-epi parameters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


ROOT = Path("/data/kelsey/code/agent/structllm_v2")
ANALYSIS = ROOT / "runs" / "cyclic_vanilla_failed_agent_analysis"
RESULTS = ROOT / "benchmark" / "cyclic" / "results_vanilla"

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
EPI_C = "#228833"
AGT_C = "#7E57C2"
IMP_C = "#EE7733"
NEU_C = "#AAAAAA"
WRS_C = "#CC3311"
GRY = "#CCCCCC"
GRY_DK = "#777777"


def load_best(path: Path, col_name: str, cases: set[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["job_id"].isin(cases)]
    best = df.sort_values("DockQ", ascending=False).groupby("job_id", sort=False).first().reset_index()
    return best[["job_id", "DockQ"]].rename(columns={"DockQ": col_name})


def case_color(delta: float) -> str:
    if delta > 0.05:
        return IMP_C
    if delta < -0.05:
        return WRS_C
    return NEU_C


def draw_box(ax, data, pos, color, w=0.20):
    data = np.asarray(pd.Series(data).dropna(), dtype=float)
    q25, med, q75 = np.percentile(data, [25, 50, 75])
    iqr = q75 - q25
    lo_vals = data[data >= q25 - 1.5 * iqr]
    hi_vals = data[data <= q75 + 1.5 * iqr]
    lo = lo_vals.min() if len(lo_vals) else data.min()
    hi = hi_vals.max() if len(hi_vals) else data.max()
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos - w, q25), 2 * w, q75 - q25, boxstyle="square,pad=0",
        lw=0.8, edgecolor=color, facecolor=color, alpha=0.18, zorder=3))
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos - w, q25), 2 * w, q75 - q25, boxstyle="square,pad=0",
        lw=0.8, edgecolor=color, facecolor="none", zorder=4))
    ax.plot([pos - w, pos + w], [med, med], color=color, lw=1.7, zorder=5)
    ax.plot([pos, pos], [lo, q25], color=color, lw=0.7, zorder=3)
    ax.plot([pos, pos], [q75, hi], color=color, lw=0.7, zorder=3)
    ax.scatter(pos, data.mean(), marker="D", s=13, color=color,
               zorder=6, lw=0.3, edgecolors="white")


def panel_a_three_method(ax, m: pd.DataFrame) -> None:
    methods = [
        ("vanilla_best_DockQ", "vanilla", VAN_C),
        ("epi_best_DockQ", "fixed\nAF3-epi", EPI_C),
        ("agent_all_best_DockQ", "agentic", AGT_C),
    ]
    x = np.arange(len(methods))
    rng = np.random.default_rng(13)

    # Pair each case from fixed AF3-epi to agentic. This directly shows where
    # agentic search changes the fixed-parameter result.
    for _, row in m.iterrows():
        c = case_color(row["agent_minus_epi"])
        ax.plot([1, 2], [row["epi_best_DockQ"], row["agent_all_best_DockQ"]],
                color=c, alpha=0.30, lw=0.7, zorder=1)

    for pos, (col, label, color) in zip(x, methods):
        vals = m[col].values
        draw_box(ax, vals, pos, color)
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jitter, vals, s=9,
                   color=color, alpha=0.36, linewidths=0, zorder=2)
        n023 = int((m[col] >= 0.23).sum())
        n049 = int((m[col] >= 0.49).sum())
        ax.text(pos, 0.645, f"{n023}/67 >=0.23\n{n049}/67 >=0.49",
                ha="center", va="top", fontsize=5.4, color=color)

    ax.axhline(0.23, color=GRY_DK, lw=0.8, ls="--")
    ax.text(-0.45, 0.238, "DockQ 0.23", fontsize=5.2, color=GRY_DK)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in methods])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Best DockQ per case")
    ax.set_title("Best-of-case DockQ\n(agentic mainly improves the upper tail)")


def panel_b_agent_vs_epi(ax, m: pd.DataFrame) -> None:
    lim = (0, 0.65)
    ax.plot(lim, lim, color=GRY, lw=0.9, ls="--", zorder=1)
    for _, row in m.iterrows():
        c = case_color(row["agent_minus_epi"])
        ax.scatter(row["epi_best_DockQ"], row["agent_all_best_DockQ"],
                   s=30, color=c, edgecolors="white", linewidths=0.3,
                   alpha=0.92, zorder=3)

    labels = pd.concat([
        m.nlargest(6, "agent_minus_epi"),
        m.nsmallest(4, "agent_minus_epi"),
    ]).drop_duplicates("job_id")
    offsets = [(0.012, 0.018), (0.012, -0.025), (-0.062, 0.012),
               (0.014, 0.025), (0.014, -0.018), (-0.058, -0.016),
               (0.012, 0.018), (0.012, -0.024), (0.012, 0.020), (0.012, -0.022)]
    for (_, row), (dx, dy) in zip(labels.iterrows(), offsets):
        c = case_color(row["agent_minus_epi"])
        ax.annotate(row["job_id"], xy=(row["epi_best_DockQ"], row["agent_all_best_DockQ"]),
                    xytext=(row["epi_best_DockQ"] + dx, row["agent_all_best_DockQ"] + dy),
                    fontsize=4.8, color=c,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=c))

    n_better = int((m["agent_minus_epi"] > 0).sum())
    n_strong = int((m["agent_minus_epi"] > 0.05).sum())
    n_worse = int((m["agent_minus_epi"] < -0.05).sum())
    leg = [
        mpatches.Patch(color=IMP_C, label=f"agent > fixed +0.05 (n={n_strong})"),
        mpatches.Patch(color=NEU_C, label=f"similar (|Δ|<=0.05, n={67-n_strong-n_worse})"),
        mpatches.Patch(color=WRS_C, label=f"agent worse >0.05 (n={n_worse})"),
    ]
    ax.legend(handles=leg, loc="upper left", fontsize=5.3)
    ax.text(0.10, 0.78, f"agent better\n{n_better}/67", transform=ax.transAxes,
            color=AGT_C, fontsize=5.5)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("DockQ - fixed AF3-epi")
    ax.set_ylabel("DockQ - agentic best")
    ax.set_title("Agentic vs fixed AF3-epi\n(best per case)")


def panel_c_delta(ax, m: pd.DataFrame) -> None:
    s = m.sort_values("agent_minus_epi").reset_index(drop=True)
    x = np.arange(len(s))
    colors = [case_color(v) for v in s["agent_minus_epi"]]
    ax.axhline(0, color=GRY_DK, lw=0.8)
    ax.vlines(x, 0, s["agent_minus_epi"], color=colors, lw=1.0, alpha=0.75)
    ax.scatter(x, s["agent_minus_epi"], color=colors, s=18, edgecolors="white",
               linewidths=0.25, zorder=3)
    med = s["agent_minus_epi"].median()
    ax.axhline(med, color="black", lw=0.8, ls=":",
               label=f"median Δ={med:.3f}")

    label_indices = list(range(4)) + list(range(len(s) - 6, len(s)))
    for j, idx in enumerate(label_indices):
        row = s.iloc[idx]
        top = row["agent_minus_epi"] >= 0
        dy = (0.032 + 0.014 * (j % 3)) if top else (-0.034 - 0.012 * (j % 2))
        c = case_color(row["agent_minus_epi"])
        ax.annotate(row["job_id"], xy=(idx, row["agent_minus_epi"]),
                    xytext=(idx, row["agent_minus_epi"] + dy),
                    ha="center", fontsize=4.7, color=c,
                    arrowprops=dict(arrowstyle="-", lw=0.35, color=c))

    ax.set_xlim(-1, len(s))
    ax.set_xlabel("Cases sorted by agentic gain over fixed AF3-epi")
    ax.set_ylabel("ΔDockQ (agentic - fixed AF3-epi)")
    ax.set_title("Where agentic search adds value\n24/67 gain >0.05; 6/67 lose >0.05")
    ax.legend(loc="upper left", fontsize=5.5)


def main() -> None:
    comp = pd.read_csv(ANALYSIS / "case_comparison.csv")
    cases = set(comp["job_id"])
    vanilla = load_best(RESULTS / "vanilla_metrics.csv", "vanilla_best_DockQ", cases)
    epi = load_best(RESULTS / "d5_tmin3_metrics.csv", "epi_best_DockQ", cases)
    m = (
        comp[["job_id", "agent_all_best_DockQ", "agent_pareto_best_DockQ"]]
        .merge(vanilla, on="job_id")
        .merge(epi, on="job_id")
    )
    m["agent_minus_epi"] = m["agent_all_best_DockQ"] - m["epi_best_DockQ"]
    m.to_csv(ANALYSIS / "agent_vs_fixed_epi_comparison.csv", index=False)

    fig = plt.figure(figsize=(11.2, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.065, right=0.985,
                          top=0.83, bottom=0.16, width_ratios=[0.85, 1.05, 1.15])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    panel_a_three_method(axes[0], m)
    panel_b_agent_vs_epi(axes[1], m)
    panel_c_delta(axes[2], m)

    for ax, lbl in zip(axes, "abc"):
        ax.text(-0.16, 1.10, lbl, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top")

    out_png = ANALYSIS / "agentic_advantage_over_fixed_epi.png"
    out_pdf = ANALYSIS / "agentic_advantage_over_fixed_epi.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
