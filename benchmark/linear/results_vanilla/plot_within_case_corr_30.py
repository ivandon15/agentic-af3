"""
plot_within_case_corr_30.py
Within-case Spearman r for all available AF3 metrics vs DockQ,
using 30 conformations per case (15 vanilla + 15 epi), filter-passed only.

Metrics:
  From both:  iptm, ptm, ranking_score, has_clash (negated)
  Epi only:   pep_iptm, pae_inter (negated), pae_score, crit_score
  Vanilla only: fraction_disordered (negated)

Output: results_vanilla/within_case_corr_30.png
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RES_DIR     = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/results_vanilla")
VANILLA_CSV = RES_DIR / "vanilla_metrics.csv"
EPI_CSV     = RES_DIR / "scoring_validation.csv"
VAN_GEO_CSV = RES_DIR / "vanilla_geometry.csv"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

GRY_DK = "#555555"


def within_case_spearman(df, metric_col):
    """Within-case Spearman r for ALL samples (no filter), dropna."""
    rs = []
    for _, g in df.groupby("case_id"):
        sub = g[["DockQ", metric_col]].dropna()
        if len(sub) < 4:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r, _ = stats.spearmanr(sub[metric_col], sub["DockQ"])
        if np.isfinite(r):
            rs.append(r)
    return np.array(rs)


def plot_hist(ax, rs, color, title, y_max=None, bins=None):
    if bins is None:
        bins = np.linspace(-1, 1, 31)
    ax.hist(rs, bins=bins, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(0, color=GRY_DK, lw=0.8, ls="--")
    med = np.median(rs)
    ax.axvline(med, color=color, lw=1.5, ls="--",
               label=f"median r = {med:.2f}")
    pct_pos = (rs > 0).mean() * 100
    pct_03  = (rs > 0.3).mean() * 100
    pct_06  = (rs > 0.6).mean() * 100
    ax.set_xlabel("Within-case Spearman r vs DockQ")
    ax.set_ylabel("# cases")
    ax.set_xlim(-1, 1)
    if y_max:
        ax.set_ylim(0, y_max)
    ax.set_title(f"{title}\nmedian={med:.2f}  r>0:{pct_pos:.0f}%  r>0.3:{pct_03:.0f}%  r>0.6:{pct_06:.0f}%",
                 fontsize=7.5)
    ax.legend(loc="upper right", fontsize=6.5)


def main():
    # load vanilla
    van = pd.read_csv(VANILLA_CSV)
    van = van[van["seed_id"] <= 3].copy()
    van = van.rename(columns={"job_id": "case_id"})
    van["sample"] = ("seed-" + van["seed_id"].astype(str) +
                     "_sample-" + van["sample_id"].astype(str))
    van_geo = pd.read_csv(VAN_GEO_CSV)
    van = van.merge(van_geo[["case_id","sample","com_pass","clash_pass","crit_pass"]],
                    on=["case_id","sample"], how="left")
    van["filter_pass"] = ((van["com_pass"]==1) &
                          (van["clash_pass"]==1) &
                          (van["crit_pass"]==1))
    # merge pae_inter from extracted vanilla PAE
    van_pae = pd.read_csv(RES_DIR / "vanilla_pae.csv")
    van = van.merge(van_pae[["case_id","sample","pae_inter"]],
                    on=["case_id","sample"], how="left")
    van["source"] = "vanilla"

    # load epi
    epi = pd.read_csv(EPI_CSV)
    epi["filter_pass"] = ((epi["com_pass"]==1) &
                          (epi["clash_pass"]==1) &
                          (epi["crit_pass"]==1))
    epi["source"] = "epi"

    common = set(van["case_id"]) & set(epi["case_id"])
    keep = ["case_id","source","DockQ","iptm","ptm","ranking_score",
            "pae_inter","filter_pass"]
    df = pd.concat([van[van["case_id"].isin(common)][keep],
                    epi[epi["case_id"].isin(common)][keep]], ignore_index=True)
    # negate pae_inter so higher = better (consistent with other metrics)
    df["neg_pae_inter"] = -df["pae_inter"]

    print(f"Combined: {len(df)} samples, {df['case_id'].nunique()} cases")
    print(f"Filter-passed: {df['filter_pass'].sum()}")

    # define metrics to plot: (col, label, color)
    METRICS = [
        ("iptm",          "ipTM",          "#4477AA"),
        ("ptm",           "pTM",           "#66CCEE"),
        ("ranking_score", "Ranking score", "#EE7733"),
        ("neg_pae_inter", "−PAE inter",    "#CC3311"),
    ]

    # compute all rs
    results = []
    print(f"\n{'Metric':<30s}  n   median   r>0    r>0.3  r>0.6")
    for col, label, color in METRICS:
        rs = within_case_spearman(df, col)
        if len(rs) == 0:
            print(f"  {col:<28s}  no data")
            results.append((col, label, color, rs))
            continue
        pct_pos = (rs > 0).mean() * 100
        pct_03  = (rs > 0.3).mean() * 100
        pct_06  = (rs > 0.6).mean() * 100
        print(f"  {col:<28s}  {len(rs):3d}  {np.median(rs):+.3f}  "
              f"{pct_pos:5.1f}%  {pct_03:5.1f}%  {pct_06:5.1f}%")
        results.append((col, label, color, rs))

    # shared y_max
    bins = np.linspace(-1, 1, 31)
    y_max = 0
    for _, _, _, rs in results:
        if len(rs) > 0:
            y_max = max(y_max, np.histogram(rs, bins=bins)[0].max())
    y_max = y_max * 1.45

    # figure: 2×2 grid
    n_cols = 2
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.10,
                        hspace=0.50, wspace=0.35)
    axes_flat = axes.flatten()

    for i, (col, label, color, rs) in enumerate(results):
        ax = axes_flat[i]
        if len(rs) == 0:
            ax.set_visible(False)
            continue
        plot_hist(ax, rs, color, label.replace("\n", " "), y_max=y_max, bins=bins)

    # hide unused panels
    for j in range(len(results), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Within-case Spearman r vs DockQ — 30 conformations/case (all samples)",
                 fontsize=10)
    out = RES_DIR / "within_case_corr_30_all.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
