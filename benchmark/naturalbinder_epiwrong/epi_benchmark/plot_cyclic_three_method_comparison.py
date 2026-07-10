#!/usr/bin/env python3
"""Three-way cyclic comparison: vanilla AF3, agentic AF3, Protenix-pocket."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/data/kelsey/code/agent/structllm_v2")
CYCLIC_RESULTS = ROOT / "benchmark" / "cyclic" / "results_vanilla"
AGENT_ANALYSIS = ROOT / "runs" / "cyclic_vanilla_failed_agent_analysis"
PROTENIX_ANALYSIS = (
    ROOT
    / "benchmark"
    / "naturalbinder_epiwrong"
    / "epi_benchmark"
    / "analysis_cyclic_pocket_vs_agent"
)
OUT_DIR = (
    ROOT
    / "benchmark"
    / "naturalbinder_epiwrong"
    / "epi_benchmark"
    / "analysis_cyclic_three_method"
)

VAN_C = "#4477AA"
AGT_C = "#7E57C2"
PPK_C = "#EE7733"
NEU_C = "#AAAAAA"
WIN_COLORS = {
    "vanilla AF3": VAN_C,
    "agentic AF3": AGT_C,
    "Protenix-pocket": PPK_C,
}
GRY = "#CCCCCC"
GRY_DK = "#777777"


matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def best_rows(path: Path, job_col: str, value_col: str, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    idx = df.groupby(job_col)[value_col].idxmax()
    best = df.loc[idx].copy()
    keep = {
        job_col: "case",
        value_col: f"{prefix}_DockQ",
        "peptide_rmsd": f"{prefix}_peptide_rmsd",
        "protein_rmsd": f"{prefix}_protein_rmsd",
        "model_cif": f"{prefix}_model_cif",
        "sample_dir": f"{prefix}_sample_dir",
    }
    out = best[[c for c in keep if c in best.columns]].rename(columns=keep)
    return out


def load_three_way() -> pd.DataFrame:
    vanilla = best_rows(CYCLIC_RESULTS / "vanilla_metrics.csv", "job_id", "DockQ", "vanilla")
    agent = best_rows(AGENT_ANALYSIS / "agent_metrics.csv", "job_id", "DockQ", "agent")
    pro_raw = pd.read_csv(PROTENIX_ANALYSIS / "sample_metrics.csv")
    pro = pro_raw[pro_raw["method"].eq("Protenix-pocket")].copy()
    pro["DockQ_like"] = pd.to_numeric(pro["DockQ_like"], errors="coerce")
    idx = pro.groupby("case")["DockQ_like"].idxmax()
    pro_best = pro.loc[idx].rename(
        columns={
            "DockQ_like": "protenix_DockQ",
            "peptide_rmsd": "protenix_peptide_rmsd",
            "protein_rmsd": "protenix_protein_rmsd",
            "cif": "protenix_model_cif",
            "sample_dir": "protenix_sample_dir",
        }
    )[
        [
            "case",
            "protenix_DockQ",
            "protenix_peptide_rmsd",
            "protenix_protein_rmsd",
            "protenix_model_cif",
            "protenix_sample_dir",
        ]
    ]

    merged = vanilla.merge(agent, on="case", how="inner").merge(pro_best, on="case", how="inner")
    method_cols = {
        "vanilla AF3": "vanilla_DockQ",
        "agentic AF3": "agent_DockQ",
        "Protenix-pocket": "protenix_DockQ",
    }
    merged["winner"] = merged[list(method_cols.values())].idxmax(axis=1).map(
        {v: k for k, v in method_cols.items()}
    )
    sorted_vals = np.sort(merged[list(method_cols.values())].to_numpy(dtype=float), axis=1)
    merged["winner_margin"] = sorted_vals[:, -1] - sorted_vals[:, -2]
    merged["agent_minus_vanilla"] = merged["agent_DockQ"] - merged["vanilla_DockQ"]
    merged["protenix_minus_vanilla"] = merged["protenix_DockQ"] - merged["vanilla_DockQ"]
    merged["agent_minus_protenix"] = merged["agent_DockQ"] - merged["protenix_DockQ"]
    return merged.sort_values("case").reset_index(drop=True)


def draw_box(ax: plt.Axes, data: np.ndarray, pos: float, color: str, w: float = 0.20) -> None:
    data = np.asarray(pd.Series(data).dropna(), dtype=float)
    q25, med, q75 = np.percentile(data, [25, 50, 75])
    iqr = q75 - q25
    lo_vals = data[data >= q25 - 1.5 * iqr]
    hi_vals = data[data <= q75 + 1.5 * iqr]
    lo = lo_vals.min() if len(lo_vals) else data.min()
    hi = hi_vals.max() if len(hi_vals) else data.max()
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (pos - w, q25),
            2 * w,
            q75 - q25,
            boxstyle="square,pad=0",
            lw=0.8,
            edgecolor=color,
            facecolor=color,
            alpha=0.18,
            zorder=3,
        )
    )
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (pos - w, q25),
            2 * w,
            q75 - q25,
            boxstyle="square,pad=0",
            lw=0.8,
            edgecolor=color,
            facecolor="none",
            zorder=4,
        )
    )
    ax.plot([pos - w, pos + w], [med, med], color=color, lw=1.7, zorder=5)
    ax.plot([pos, pos], [lo, q25], color=color, lw=0.7, zorder=3)
    ax.plot([pos, pos], [q75, hi], color=color, lw=0.7, zorder=3)
    ax.scatter(pos, data.mean(), marker="D", s=13, color=color, zorder=6, lw=0.3, edgecolors="white")


def panel_a(ax: plt.Axes, df: pd.DataFrame) -> None:
    methods = [
        ("vanilla_DockQ", "vanilla\nAF3", VAN_C),
        ("agent_DockQ", "agentic\nAF3", AGT_C),
        ("protenix_DockQ", "Protenix\npocket", PPK_C),
    ]
    rng = np.random.default_rng(17)
    x = np.arange(len(methods))
    for _, row in df.iterrows():
        vals = [row["vanilla_DockQ"], row["agent_DockQ"], row["protenix_DockQ"]]
        color = WIN_COLORS[row["winner"]]
        ax.plot(x, vals, color=color, alpha=0.17, lw=0.6, zorder=1)
    for pos, (col, label, color) in zip(x, methods):
        vals = df[col].to_numpy(dtype=float)
        draw_box(ax, vals, pos, color)
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jitter, vals, s=9, color=color, alpha=0.38, linewidths=0, zorder=2)
        n023 = int((df[col] >= 0.23).sum())
        n049 = int((df[col] >= 0.49).sum())
        ax.text(pos, 0.845, f"{n023}/{len(df)} >=0.23\n{n049}/{len(df)} >=0.49", ha="center", va="top", fontsize=5.4, color=color)
    ax.axhline(0.23, color=GRY_DK, lw=0.8, ls="--")
    ax.text(-0.45, 0.238, "DockQ 0.23", fontsize=5.2, color=GRY_DK)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in methods])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Best DockQ-like per case")
    ax.set_title("Best-of-case DockQ-like\n(common cyclic cases)")


def panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    lim = (0, max(0.85, df[["agent_DockQ", "protenix_DockQ"]].max().max() + 0.04))
    ax.plot(lim, lim, color=GRY, lw=0.9, ls="--", zorder=1)
    delta = df["agent_minus_protenix"]
    colors = np.where(delta > 0.05, AGT_C, np.where(delta < -0.05, PPK_C, NEU_C))
    ax.scatter(df["protenix_DockQ"], df["agent_DockQ"], s=28, color=colors, edgecolors="white", linewidths=0.3, alpha=0.92, zorder=3)
    label_df = pd.concat([df.nlargest(5, "agent_minus_protenix"), df.nsmallest(5, "agent_minus_protenix")]).drop_duplicates("case")
    for _, row in label_df.iterrows():
        c = AGT_C if row["agent_minus_protenix"] > 0 else PPK_C
        ax.annotate(
            row["case"],
            xy=(row["protenix_DockQ"], row["agent_DockQ"]),
            xytext=(row["protenix_DockQ"] + 0.012, row["agent_DockQ"] + (0.018 if row["agent_minus_protenix"] > 0 else -0.022)),
            fontsize=4.8,
            color=c,
            arrowprops=dict(arrowstyle="-", lw=0.35, color=c),
        )
    n_agent = int((delta > 0.05).sum())
    n_pro = int((delta < -0.05).sum())
    n_sim = len(df) - n_agent - n_pro
    handles = [
        mpatches.Patch(color=AGT_C, label=f"agentic > pocket +0.05 (n={n_agent})"),
        mpatches.Patch(color=NEU_C, label=f"similar (|Δ|<=0.05, n={n_sim})"),
        mpatches.Patch(color=PPK_C, label=f"pocket > agentic +0.05 (n={n_pro})"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=5.3)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("DockQ-like - Protenix-pocket best")
    ax.set_ylabel("DockQ-like - agentic AF3 best")
    ax.set_title("Agentic AF3 vs Protenix-pocket\n(best per case)")


def panel_c(ax: plt.Axes, df: pd.DataFrame) -> None:
    s = df.sort_values(["winner", "winner_margin"], ascending=[True, False]).reset_index(drop=True)
    x = np.arange(len(s))
    colors = [WIN_COLORS[w] for w in s["winner"]]
    ax.vlines(x, 0, s["winner_margin"], color=colors, lw=1.0, alpha=0.75)
    ax.scatter(x, s["winner_margin"], color=colors, s=18, edgecolors="white", linewidths=0.25, zorder=3)
    med = s["winner_margin"].median()
    ax.axhline(med, color="black", lw=0.8, ls=":", label=f"median margin={med:.3f}")
    label_idx = list(s.nlargest(8, "winner_margin").index)
    for j, idx in enumerate(label_idx):
        row = s.loc[idx]
        ax.annotate(
            row["case"],
            xy=(idx, row["winner_margin"]),
            xytext=(idx, row["winner_margin"] + 0.035 + 0.012 * (j % 2)),
            ha="center",
            fontsize=4.7,
            color=WIN_COLORS[row["winner"]],
            arrowprops=dict(arrowstyle="-", lw=0.35, color=WIN_COLORS[row["winner"]]),
        )
    counts = s["winner"].value_counts().reindex(["vanilla AF3", "agentic AF3", "Protenix-pocket"]).fillna(0).astype(int)
    title_counts = "; ".join(f"{k} {v}/{len(s)}" for k, v in counts.items())
    ax.set_xlim(-1, len(s))
    ax.set_xlabel("Cases grouped by winning method")
    ax.set_ylabel("Winner margin over second-best DockQ-like")
    ax.set_title(f"Which method wins each case\n{title_counts}")
    ax.legend(loc="upper right", fontsize=5.4)


def write_notes(df: pd.DataFrame) -> None:
    lines = ["# Three-Method Cyclic Comparison", ""]
    for label, col in [
        ("vanilla AF3", "vanilla_DockQ"),
        ("agentic AF3", "agent_DockQ"),
        ("Protenix-pocket", "protenix_DockQ"),
    ]:
        lines.append(
            f"- {label}: mean best DockQ-like={df[col].mean():.4f}, "
            f"median={df[col].median():.4f}, >=0.23={int((df[col] >= 0.23).sum())}/{len(df)}, "
            f">=0.49={int((df[col] >= 0.49).sum())}/{len(df)}."
        )
    counts = df["winner"].value_counts().reindex(["vanilla AF3", "agentic AF3", "Protenix-pocket"]).fillna(0).astype(int)
    lines.append("")
    lines.append("Winner counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()) + f" out of {len(df)} common cases.")
    lines.append(f"Agentic - Protenix-pocket: mean={df['agent_minus_protenix'].mean():+.4f}, median={df['agent_minus_protenix'].median():+.4f}.")
    lines.append(f"Agentic - vanilla: mean={df['agent_minus_vanilla'].mean():+.4f}, median={df['agent_minus_vanilla'].median():+.4f}.")
    lines.append(f"Protenix-pocket - vanilla: mean={df['protenix_minus_vanilla'].mean():+.4f}, median={df['protenix_minus_vanilla'].median():+.4f}.")
    (OUT_DIR / "three_method_cyclic_notes.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    df = load_three_way()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "three_method_cyclic_case_summary.csv", index=False)
    write_notes(df)

    fig = plt.figure(figsize=(11.2, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.065, right=0.985, top=0.83, bottom=0.16, width_ratios=[0.85, 1.05, 1.15])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    panel_a(axes[0], df)
    panel_b(axes[1], df)
    panel_c(axes[2], df)
    for ax, lbl in zip(axes, "abc"):
        ax.text(-0.16, 1.10, lbl, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    out_png = OUT_DIR / "three_method_cyclic_comparison.png"
    out_pdf = OUT_DIR / "three_method_cyclic_comparison.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")
    print(f"Saved {OUT_DIR / 'three_method_cyclic_case_summary.csv'}")


if __name__ == "__main__":
    main()
