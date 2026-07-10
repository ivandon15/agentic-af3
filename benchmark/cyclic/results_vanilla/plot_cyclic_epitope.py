"""
fig_epitope.pdf  —  DockQ < 0.23 subset analysis (n=41)
  a  DockQ scatter: vanilla vs AF3-epi, one dot per case, diagonal = no change
  b  Sorted ΔDockQ lollipop, labelled
  c  Multi-metric delta bar (mean ± SE): DockQ, fnat, iRMSD, LRMSD, prmsd
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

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
IMP_C = "#EE7733"
NEU_C = "#AAAAAA"
WRS_C = "#CC3311"
GRY   = "#CCCCCC"
GRY_DK = "#777777"

RESULTS = "/data/kelsey/code/agent/structllm_v2/benchmark/cyclic/results_vanilla"


def load_best(csv_path):
    df = pd.read_csv(csv_path)
    return (df.sort_values("DockQ", ascending=False)
              .groupby("job_id", sort=False).first().reset_index())


def case_color(d):
    if d > 0.05:  return IMP_C
    if d < -0.02: return WRS_C
    return NEU_C


def draw_box(ax, data, pos, color, w=0.18):
    """Clean boxplot with outlier-only dots."""
    q25, med, q75 = np.percentile(data, [25, 50, 75])
    iqr = q75 - q25
    lo = max(data[data >= q25 - 1.5*iqr].min(), data.min())
    hi = min(data[data <= q75 + 1.5*iqr].max(), data.max())
    outliers = data[(data < lo) | (data > hi)]
    if len(outliers):
        ax.scatter(np.full(len(outliers), pos), outliers,
                   s=8, color=color, alpha=0.5, linewidths=0, zorder=3)
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos-w, q25), 2*w, iqr,
        boxstyle="square,pad=0", lw=0.8,
        edgecolor=color, facecolor=color, alpha=0.20, zorder=3))
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos-w, q25), 2*w, iqr,
        boxstyle="square,pad=0", lw=0.8,
        edgecolor=color, facecolor="none", zorder=4))
    ax.plot([pos-w, pos+w], [med, med], color=color, lw=1.8, zorder=5)
    ax.plot([pos, pos], [lo, q25], color=color, lw=0.7, zorder=3)
    ax.plot([pos, pos], [q75, hi], color=color, lw=0.7, zorder=3)
    ax.scatter(pos, data.mean(), marker="D", s=9, color=color,
               zorder=6, lw=0.3, edgecolors="white")
    return hi


def paired_metric_panel(ax, m, metrics, title):
    """Vertical paired boxplots for each metric with significance bar."""
    n_met = len(metrics)
    spacing = 1.0
    xticks, xlabels = [], []

    for mi, (col, label, van_c, epi_c) in enumerate(metrics):
        cx = mi * spacing
        v_data = m[f"{col}_v"].dropna().values
        e_data = m[f"{col}_e"].dropna().values

        hi_v = draw_box(ax, v_data, cx - 0.22, van_c, w=0.17)
        hi_e = draw_box(ax, e_data, cx + 0.22, epi_c, w=0.17)

        # significance bar
        _, p = stats.wilcoxon(v_data, e_data)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        bar_top = max(hi_v, hi_e) * 1.06
        ax.plot([cx-0.22, cx-0.22, cx+0.22, cx+0.22],
                [bar_top*0.98, bar_top, bar_top, bar_top*0.98],
                color=GRY_DK, lw=0.7)
        ax.text(cx, bar_top * 1.01, sig,
                ha="center", va="bottom", fontsize=6, color=GRY_DK)

        xticks.append(cx)
        xlabels.append(label)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=6)
    ax.set_xlim(-0.6, (n_met-1)*spacing + 0.6)
    ax.set_title(title, fontsize=7)
    ax.set_ylabel("Value", fontsize=6)

    leg = [mpatches.Patch(facecolor=VAN_C, edgecolor=VAN_C, label="vanilla AF3"),
           mpatches.Patch(facecolor=EPI_C, edgecolor=EPI_C, label="AF3-epi")]
    ax.legend(handles=leg, loc="upper left", fontsize=5.5)


def main():
    van = load_best(f"{RESULTS}/vanilla_metrics.csv")
    epi = load_best(f"{RESULTS}/d5_tmin3_metrics.csv")

    cols = ["job_id", "DockQ", "iRMSD", "LRMSD", "fnat",
            "ranking_score", "peptide_rmsd"]
    m = van[cols].merge(epi[cols], on="job_id", suffixes=("_v", "_e"))
    m = m[m["DockQ_v"] < 0.23].copy()
    m["dDockQ"] = m["DockQ_e"] - m["DockQ_v"]
    m = m.sort_values("dDockQ").reset_index(drop=True)
    n = len(m)

    fig = plt.figure(figsize=(11, 4.5))
    gs = fig.add_gridspec(1, 3, wspace=0.45,
                          left=0.07, right=0.97,
                          top=0.88, bottom=0.14,
                          width_ratios=[1.3, 1.2, 0.85])
    ax_a  = fig.add_subplot(gs[0])
    ax_b1 = fig.add_subplot(gs[1])
    ax_b2 = fig.add_subplot(gs[2])

    # ── Panel A: DockQ scatter ────────────────────────────────────────────────
    ax = ax_a
    lim = (0, 0.80)
    ax.plot(lim, lim, color=GRY, lw=0.8, ls="--", zorder=1)

    for _, row in m.iterrows():
        c = case_color(row["dDockQ"])
        ax.scatter(row["DockQ_v"], row["DockQ_e"],
                   color=c, s=30, zorder=3, linewidths=0.3,
                   edgecolors="white", alpha=0.9)

    label_mask = (m["dDockQ"] > 0.25) | (m["dDockQ"] < -0.02)
    for _, row in m[label_mask].iterrows():
        c = case_color(row["dDockQ"])
        ax.annotate(row["job_id"],
                    xy=(row["DockQ_v"], row["DockQ_e"]),
                    xytext=(row["DockQ_v"] + 0.02, row["DockQ_e"] + 0.02),
                    fontsize=4.8, color=c,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=c))

    ax.text(0.06, 0.82, "epi better", transform=ax.transAxes,
            fontsize=5.5, color=EPI_C)
    ax.text(0.55, 0.20, "vanilla\nbetter", transform=ax.transAxes,
            fontsize=5.5, color=VAN_C)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("DockQ — vanilla AF3")
    ax.set_ylabel("DockQ — cyclic AF3-epi (d0=5, tmin=3)")
    ax.set_title(f"Cyclic DockQ: vanilla vs AF3-epi\n(DockQ < 0.23 subset, n={n})")

    n_imp = sum(m["dDockQ"] > 0.05)
    n_neu = sum((m["dDockQ"] >= -0.02) & (m["dDockQ"] <= 0.05))
    n_wrs = sum(m["dDockQ"] < -0.02)
    leg = [mpatches.Patch(color=IMP_C, label=f"improved  (n={n_imp})"),
           mpatches.Patch(color=NEU_C, label=f"neutral   (n={n_neu})"),
           mpatches.Patch(color=WRS_C, label=f"worse     (n={n_wrs})")]
    ax.legend(handles=leg, loc="upper left", fontsize=5.5)

    # ── Panel B: RMSD paired boxplots ─────────────────────────────────────────
    paired_metric_panel(ax_b1, m,
        metrics=[
            ("iRMSD",                "iRMSD",  VAN_C, EPI_C),
            ("LRMSD",                "LRMSD",  VAN_C, EPI_C),
            ("peptide_rmsd",          "pRMSD",  VAN_C, EPI_C),
        ],
        title=f"RMSD metrics (Å)\n(lower = better, n={n})")
    ax_b1.set_ylabel("RMSD (Å)")

    # ── Panel C: Score paired boxplots ────────────────────────────────────────
    paired_metric_panel(ax_b2, m,
        metrics=[
            ("DockQ", "DockQ", VAN_C, EPI_C),
            ("fnat",  "fnat",  VAN_C, EPI_C),
        ],
        title=f"Docking scores\n(higher = better, n={n})")
    ax_b2.set_ylabel("Score")
    leg = [mpatches.Patch(facecolor=VAN_C, edgecolor=VAN_C, label="vanilla AF3"),
           mpatches.Patch(facecolor=EPI_C, edgecolor=EPI_C, label="AF3-epi")]
    ax_b2.legend(handles=leg, loc="upper right", fontsize=5.5)

    # panel labels
    for ax_, lbl in zip([ax_a, ax_b1, ax_b2], "abc"):
        ax_.text(-0.15, 1.08, lbl, transform=ax_.transAxes,
                 fontsize=10, fontweight="bold", va="top")

    out = f"{RESULTS}/fig_epitope.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved → {out}")
    out_png = f"{RESULTS}/fig_epitope.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved → {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    main()
