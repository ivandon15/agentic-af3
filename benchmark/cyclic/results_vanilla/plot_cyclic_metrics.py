"""
fig3.pdf — 4-panel layout
  a1  DockQ boxplot by ranking-score quantile (vanilla vs epi)        [top-left]
  a2  fnat  boxplot by ranking-score quantile (vanilla vs epi)        [top-right]
  b   DockQ violin+box (top DockQ selection, all cases)               [mid-left]
  c   DockQ quality stacked bar (top DockQ)                           [mid-right]
  d   DockQ violin+box by peptide length group (top DockQ)            [bottom]

b/c/d use top-DockQ oracle selection; a1/a2 use ranking_score selection.
Color scheme: one hue family, AF3=light, AF3-epi=dark.
"""

import argparse, json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":         7,
    "axes.titlesize":    7,
    "axes.labelsize":    7,
    "xtick.labelsize":   6,
    "ytick.labelsize":   6,
    "legend.fontsize":   6,
    "legend.frameon":    False,
    "axes.linewidth":    0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size":  2.5,
    "ytick.major.size":  2.5,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "pdf.fonttype":      42,
    "svg.fonttype":      "none",
})

# Single blue hue family: light=AF3, dark=AF3-epi
AF3_C   = "#4477AA"
EPI_C   = "#228833"
GRY     = "#CCCCCC"
GRY_DK  = "#777777"

CAT_COLORS = ["#C0392B", "#E67E22", "#1A9988", "#1A5276"]
CAT_LABELS = ["Incorrect\n(<0.23)", "Acceptable\n(0.23–0.49)",
              "Medium\n(0.49–0.80)", "High\n(≥0.80)"]
THRESHOLDS = [0.23, 0.49, 0.80]

ROOT = Path("/data/kelsey/code/agent/structllm_v2")
CASES = ROOT / "benchmark" / "cyclic" / "cases"


def load_best_ranking(csv_path: str, max_seed: Optional[int] = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if max_seed:
        df = df[df["seed_id"] <= max_seed]
    return (df.sort_values("ranking_score", ascending=False)
              .groupby("job_id", sort=False).first().reset_index())


def load_best_dockq(csv_path: str, max_seed: Optional[int] = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if max_seed:
        df = df[df["seed_id"] <= max_seed]
    return (df.sort_values("DockQ", ascending=False)
              .groupby("job_id", sort=False).first().reset_index())


def get_pep_lengths() -> dict:
    lengths = {}
    for case_json in CASES.glob("*/case.json"):
        if not case_json.exists():
            continue
        info = json.loads(case_json.read_text())
        cyclic = info.get("cyclic", {})
        seq = cyclic.get("af3_peptide_seq_3letter") or cyclic.get("peptide_seq_3letter")
        if seq:
            lengths[info["case_id"]] = len(seq)
    return lengths


def categorize(s: pd.Series) -> pd.Series:
    return pd.cut(s, bins=[-np.inf] + THRESHOLDS + [np.inf], labels=CAT_LABELS)


def draw_box(ax, data, pos, color, w=0.18, jitter_w=0.12):
    """Draw a clean boxplot; only outliers shown as dots."""
    q25, med, q75 = np.percentile(data, [25, 50, 75])
    iqr = q75 - q25
    lo = max(data[data >= q25 - 1.5*iqr].min(), data.min())
    hi = min(data[data <= q75 + 1.5*iqr].max(), data.max())
    # outliers only
    outliers = data[(data < lo) | (data > hi)]
    if len(outliers):
        ax.scatter(np.full(len(outliers), pos), outliers,
                   s=6, color=color, alpha=0.55, linewidths=0, zorder=3)
    # box
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos-w, q25), 2*w, iqr,
        boxstyle="square,pad=0", lw=0.8,
        edgecolor=color, facecolor=color, alpha=0.25, zorder=3))
    ax.add_patch(mpatches.FancyBboxPatch(
        (pos-w, q25), 2*w, iqr,
        boxstyle="square,pad=0", lw=0.8,
        edgecolor=color, facecolor="none", zorder=4))
    ax.plot([pos-w, pos+w], [med, med], color=color, lw=1.8, zorder=5)
    ax.plot([pos, pos], [lo, q25], color=color, lw=0.7, zorder=3)
    ax.plot([pos, pos], [q75, hi], color=color, lw=0.7, zorder=3)
    ax.scatter(pos, data.mean(), marker="D", s=9, color=color,
               zorder=6, lw=0.3, edgecolors="white")
    return med


def boxplot_pair(ax, v_data, e_data, positions, label_v="AF3", label_e="AF3-epi"):
    """Draw paired boxplots at given positions."""

    for pos, vd, ed in zip(positions, v_data, e_data):
        draw_box(ax, np.array(vd), pos - 0.22, AF3_C)
        draw_box(ax, np.array(ed), pos + 0.22, EPI_C)


# ── Panel a1/a2: boxplot by ranking-score quantile ────────────────────────────
def panel_a(ax, datasets, metric="DockQ", ylabel="DockQ"):
    bins = ["<20%", "20–40%", "40–60%", "60–80%", ">80%"]
    x = np.arange(len(bins))

    for xi, b in enumerate(bins):
        for di, (name, df) in enumerate(datasets):
            col = AF3_C if di == 0 else EPI_C
            tmp = df.copy()
            tmp["bin"] = pd.qcut(tmp["ranking_score"], q=5, labels=bins)
            data = tmp[tmp["bin"] == b][metric].dropna().values
            if len(data) == 0:
                continue
            offset = -0.22 if di == 0 else 0.22
            draw_box(ax, data, xi + offset, col, w=0.18, jitter_w=0.10)

    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_xlabel("Ranking score quantile")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.05, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    leg = [mpatches.Patch(facecolor=AF3_C, edgecolor=AF3_C, label="AF3"),
           mpatches.Patch(facecolor=EPI_C, edgecolor=EPI_C, label="AF3-epi")]
    ax.legend(handles=leg, loc="upper left",
              bbox_to_anchor=(0.0, 1.02), ncol=2, columnspacing=0.6)


# ── Panel b: DockQ boxplot, all cases ────────────────────────────────────────
def panel_b(ax, datasets):
    positions = np.arange(1, len(datasets)+1)
    for pos, (name, df) in zip(positions, datasets):
        col = AF3_C if name == "AF3" else EPI_C
        data = df["DockQ"].dropna().values
        med = draw_box(ax, data, pos, col, w=0.28, jitter_w=0.22)
        q25, med, q75 = np.percentile(data, [25, 50, 75])
        iqr = q75 - q25
        hi = min(data[data <= q75 + 1.5*iqr].max(), data.max())
        ax.text(pos, hi + 0.04,
                f"med={med:.2f}\nmean={data.mean():.2f}",
                ha="center", va="bottom", fontsize=5.2,
                color=GRY_DK, linespacing=1.3)
    ax.set_xticks(positions)
    ax.set_xticklabels([n for n, _ in datasets])
    ax.set_ylabel("DockQ")
    ax.set_ylim(-0.05, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.set_xlim(0.3, len(datasets) + 0.7)


# ── Panel c: stacked bar ──────────────────────────────────────────────────────
def panel_c(ax, datasets):
    rows = [(name, categorize(df["DockQ"])
             .value_counts().reindex(CAT_LABELS, fill_value=0)
             .pipe(lambda s: s / s.sum() * 100))
            for name, df in datasets]
    y_pos = np.arange(len(rows))
    for yi, (name, frac) in enumerate(rows):
        left = 0.0
        for cat, col in zip(CAT_LABELS, CAT_COLORS):
            val = frac[cat]
            ax.barh(yi, val, left=left, color=col, height=0.45, linewidth=0)
            if val > 5:
                ax.text(left + val/2, yi, f"{val:.1f}%",
                        ha="center", va="center", fontsize=5.5,
                        color="white", fontweight="bold")
            left += val
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n for n, _ in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of complexes (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, max(y_pos) + 0.7)
    patches = [mpatches.Patch(facecolor=c, label=l.replace("\n", " "))
               for c, l in zip(CAT_COLORS, CAT_LABELS)]
    ax.legend(handles=patches, loc="upper center",
              bbox_to_anchor=(0.5, -0.28), ncol=2,
              columnspacing=0.6, handlelength=0.8)


# ── Panel d: DockQ by peptide length group ────────────────────────────────────
def panel_d(ax, datasets, pep_lengths: dict):
    groups = [("5–9",  5,  9),
              ("10–15", 10, 15),
              ("16–30", 16, 30)]
    n_groups = len(groups)
    n_methods = len(datasets)
    gap = 0.6  # gap between groups
    width = 0.35

    xtick_pos, xtick_labels = [], []

    for gi, (glabel, gmin, gmax) in enumerate(groups):
        job_ids = {jid for jid, l in pep_lengths.items()
                   if gmin <= l <= gmax}
        center = gi * (n_methods * width + gap) + (n_methods * width) / 2

        for di, (name, df) in enumerate(datasets):
            col = AF3_C if name == "AF3" else EPI_C
            data = df[df["job_id"].isin(job_ids)]["DockQ"].dropna().values
            if len(data) == 0:
                continue
            pos = gi * (n_methods * width + gap) + di * width + width/2
            draw_box(ax, data, pos, col, w=width*0.28, jitter_w=width*0.22)
            # n label
            ax.text(pos, 0.02, f"n={len(data)}", ha="center", va="bottom",
                    fontsize=4.5, color=GRY_DK)

        xtick_pos.append(center)
        xtick_labels.append(f"Length {glabel}")

    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_labels)
    ax.set_ylabel("DockQ")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    leg = [mpatches.Patch(facecolor=AF3_C, edgecolor=AF3_C, label="AF3"),
           mpatches.Patch(facecolor=EPI_C, edgecolor=EPI_C, label="AF3-epi")]
    ax.legend(handles=leg, loc="upper right", fontsize=6)


# ── main ──────────────────────────────────────────────────────────────────────
def make_figure(vanilla_csv, pure_epi_csv=None, siteaf3_csv=None,
                out_path="fig3.pdf"):

    # ranking_score selection for panel a
    ds_rank = [("AF3", load_best_ranking(vanilla_csv))]
    if pure_epi_csv:
        ds_rank.append(("AF3-epi", load_best_ranking(pure_epi_csv)))

    # top-DockQ oracle selection for panels b/c/d
    ds_dockq = [("AF3", load_best_dockq(vanilla_csv))]
    if pure_epi_csv:
        ds_dockq.append(("AF3-epi", load_best_dockq(pure_epi_csv)))
    if siteaf3_csv:
        ds_dockq.append(("SiteAF3", load_best_dockq(siteaf3_csv)))

    pep_lengths = get_pep_lengths()

    # ── layout: 3 rows ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(8.27, 6.50))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[0.9, 1.1],
        hspace=0.65, wspace=0.42,
        left=0.10, right=0.97,
        top=0.93, bottom=0.12,
    )
    ax_a  = fig.add_subplot(gs[0, 0])
    ax_b  = fig.add_subplot(gs[0, 1])
    ax_c  = fig.add_subplot(gs[1, 0])
    ax_d  = fig.add_subplot(gs[1, 1])

    panel_a(ax_a, ds_rank, metric="DockQ", ylabel="DockQ")
    ax_a.set_title("DockQ by ranking-score quantile")

    panel_b(ax_b, ds_dockq)
    ax_b.set_title("DockQ distribution (top-DockQ selection)")

    panel_c(ax_c, ds_dockq)
    ax_c.set_title("DockQ quality categories (top-DockQ selection)")

    panel_d(ax_d, ds_dockq, pep_lengths)
    ax_d.set_title("DockQ by peptide length (top-DockQ selection)")

    # panel labels
    for ax_, lbl in zip([ax_a, ax_b, ax_c, ax_d], "abcd"):
        ax_.text(-0.15, 1.10, lbl, transform=ax_.transAxes,
                 fontsize=9, fontweight="bold", va="top", ha="left")

    # console summary
    for name, df in ds_dockq:
        n = len(df)
        cats = categorize(df["DockQ"]).value_counts().reindex(CAT_LABELS, fill_value=0)
        print(f"\n{name}  (N={n}, top-DockQ)")
        print(f"  Mean DockQ   : {df['DockQ'].mean():.3f}")
        print(f"  Median DockQ : {df['DockQ'].median():.3f}")
        for lbl, cnt in cats.items():
            print(f"  {str(lbl).replace(chr(10),' '):<28}: {cnt:>3}  ({100*cnt/n:.1f}%)")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved → {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--vanilla",  default="vanilla_metrics.csv")
    p.add_argument("--pure_epi", default=None)
    p.add_argument("--siteaf3",  default=None)
    p.add_argument("--out",      default="fig3.pdf")
    a = p.parse_args()
    make_figure(a.vanilla, a.pure_epi, a.siteaf3, a.out)
