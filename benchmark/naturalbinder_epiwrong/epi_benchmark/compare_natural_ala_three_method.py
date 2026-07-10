#!/usr/bin/env python3
"""Three-way natural_ala_db comparison: vanilla AF3, agentic AF3, Protenix-pocket."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/data/kelsey/code/agent/structllm_v2")
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_peptide_metrics  # noqa: E402


CASES = [
    "24hr_I",
    "7bag_C",
    "7tzk_C",
    "7wmc_C",
    "7xwo_D",
    "7y66_E",
    "7yuz_I",
    "7yv1_I",
    "8jjs_I",
    "9dhk_C",
    "9jwv_C",
    "9kd4_C",
    "9s2p_P",
]

VANILLA_DIR = ROOT / "runs" / "natural_ala_db"
AGENT_DIR = ROOT / "runs" / "natural_ala_db_v2"
PROTENIX_DIR = ROOT / "benchmark" / "natural_ala_db" / "epi_benchmark" / "output"
PEPDB_DIR = ROOT / "benchmark" / "natural_ala_db" / "pepdb"
OUT_DIR = ROOT / "benchmark" / "natural_ala_db" / "epi_benchmark" / "analysis_three_method"

VAN_C = "#4477AA"
AGT_C = "#7E57C2"
PPK_C = "#EE7733"
NEU_C = "#AAAAAA"
GRY = "#CCCCCC"
GRY_DK = "#777777"
WIN_COLORS = {
    "vanilla AF3": VAN_C,
    "agentic AF3": AGT_C,
    "Protenix-pocket": PPK_C,
}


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


def sample_to_seed_sample(sample: str) -> tuple[int | None, int | None]:
    m = re.search(r"seed[-_]([0-9]+).*sample[-_]([0-9]+)", sample)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def round_to_int(text: str) -> int:
    m = re.search(r"round0*([0-9]+)", text)
    return int(m.group(1)) if m else -1


def case_to_pdb(case: str) -> str:
    return case.split("_", 1)[0].lower()


def load_case_info() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for case in CASES:
        pdb_id = case_to_pdb(case)
        job_info = json.loads((PEPDB_DIR / pdb_id / "job_info.json").read_text())
        gt = PEPDB_DIR / pdb_id / "complex_fixed.pdb"
        if not gt.exists():
            gt = PEPDB_DIR / pdb_id / "complex.pdb"
        out[case] = {
            "case": case,
            "gt_path": str(gt),
            "gt_protein_chain": str(job_info["protein_chains"]).replace(",", ":"),
            "gt_peptide_chain": str(job_info["peptide_chains"]).replace(",", ":"),
            "pred_protein_chain": "A",
            "pred_peptide_chain": "B",
        }
    return out


def discover_vanilla_models() -> pd.DataFrame:
    rows = []
    for case in CASES:
        root = VANILLA_DIR / case / "round00" / "baseline_vanilla"
        for cif in sorted(root.glob("*/seed-*_sample-*/model.cif")):
            sample_dir = cif.parent.name
            seed, sample_index = sample_to_seed_sample(sample_dir)
            rows.append(
                {
                    "method": "vanilla AF3",
                    "case": case,
                    "round": 0,
                    "round_name": "round00",
                    "tag": "baseline_vanilla",
                    "sample_dir": sample_dir,
                    "seed": seed,
                    "sample_index": sample_index,
                    "cif": str(cif),
                }
            )
    return pd.DataFrame(rows)


def discover_agent_models() -> pd.DataFrame:
    rows = []
    for case in CASES:
        for cif in sorted((AGENT_DIR / case).glob("round*/*/*/seed-*_sample-*/model.cif")):
            rel = cif.relative_to(AGENT_DIR / case).parts
            if len(rel) < 5:
                continue
            round_name, tag, job_name, sample_dir = rel[:4]
            seed, sample_index = sample_to_seed_sample(sample_dir)
            rows.append(
                {
                    "method": "agentic AF3",
                    "case": case,
                    "round": round_to_int(round_name),
                    "round_name": round_name,
                    "tag": tag,
                    "job_name": job_name,
                    "sample_dir": sample_dir,
                    "seed": seed,
                    "sample_index": sample_index,
                    "cif": str(cif),
                }
            )
    return pd.DataFrame(rows)


def discover_protenix_models() -> pd.DataFrame:
    rows = []
    for case in CASES:
        for cif in sorted((PROTENIX_DIR / case).glob("seed_*/predictions/*_sample_*.cif")):
            sample_match = re.search(r"_sample_([0-9]+)\.cif$", cif.name)
            seed_match = re.search(r"seed_([0-9]+)", cif.parent.parent.name)
            rows.append(
                {
                    "method": "Protenix-pocket",
                    "case": case,
                    "round": np.nan,
                    "round_name": "",
                    "tag": "pocket",
                    "sample_dir": f"{cif.parent.parent.name}_sample_{sample_match.group(1) if sample_match else ''}",
                    "seed": int(seed_match.group(1)) if seed_match else np.nan,
                    "sample_index": int(sample_match.group(1)) if sample_match else np.nan,
                    "cif": str(cif),
                }
            )
    return pd.DataFrame(rows)


def compute_metrics(models: pd.DataFrame, cases: dict[str, dict[str, Any]]) -> pd.DataFrame:
    metric_nan = {
        "LRMSD": np.nan,
        "LRMSD_backbone": np.nan,
        "iRMSD": np.nan,
        "Fnat": np.nan,
        "DockQ_like": np.nan,
        "superpose_rmsd": np.nan,
        "n_matched_atoms": 0,
    }
    rows = []
    total = len(models)
    for idx, row in models.reset_index(drop=True).iterrows():
        rec = row.to_dict()
        info = cases.get(row["case"])
        metrics = dict(metric_nan)
        error = ""
        if info is None:
            error = "missing_case_info"
        else:
            try:
                metrics = compute_peptide_metrics(
                    pred_path=row["cif"],
                    gt_path=info["gt_path"],
                    protein_chain=info["pred_protein_chain"],
                    peptide_chain=info["pred_peptide_chain"],
                    gt_protein_chain=info["gt_protein_chain"],
                    gt_peptide_chain=info["gt_peptide_chain"],
                )
            except Exception as exc:
                error = repr(exc)
        rec.update(metrics)
        rec["error"] = error
        if info:
            rec.update({k: info[k] for k in ["gt_path", "gt_protein_chain", "gt_peptide_chain"]})
        rows.append(rec)
        if (idx + 1) % 250 == 0 or idx + 1 == total:
            print(f"[metrics] {idx + 1}/{total}", flush=True)
    out = pd.DataFrame(rows)
    out["peptide_rmsd"] = out["LRMSD"]
    out["protein_rmsd"] = out["superpose_rmsd"]
    return out


def best_per_case(samples: pd.DataFrame) -> pd.DataFrame:
    valid = samples.dropna(subset=["DockQ_like"]).copy()
    idx = valid.groupby(["case", "method"])["DockQ_like"].idxmax()
    best = valid.loc[idx].copy()
    return best


def build_three_way(best: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "case",
        "method",
        "DockQ_like",
        "peptide_rmsd",
        "protein_rmsd",
        "iRMSD",
        "Fnat",
        "round",
        "round_name",
        "tag",
        "sample_dir",
        "seed",
        "sample_index",
        "cif",
    ]
    wide = best[keep].pivot(index="case", columns="method")
    wide.columns = [f"{method}_{field}" for field, method in wide.columns]
    wide = wide.reset_index()
    rename = {
        "vanilla AF3_DockQ_like": "vanilla_DockQ",
        "agentic AF3_DockQ_like": "agent_DockQ",
        "Protenix-pocket_DockQ_like": "protenix_DockQ",
    }
    wide = wide.rename(columns=rename)
    method_cols = {
        "vanilla AF3": "vanilla_DockQ",
        "agentic AF3": "agent_DockQ",
        "Protenix-pocket": "protenix_DockQ",
    }
    wide = wide.dropna(subset=list(method_cols.values())).copy()
    wide["winner"] = wide[list(method_cols.values())].idxmax(axis=1).map(
        {v: k for k, v in method_cols.items()}
    )
    sorted_vals = np.sort(wide[list(method_cols.values())].to_numpy(dtype=float), axis=1)
    wide["winner_margin"] = sorted_vals[:, -1] - sorted_vals[:, -2]
    wide["agent_minus_vanilla"] = wide["agent_DockQ"] - wide["vanilla_DockQ"]
    wide["protenix_minus_vanilla"] = wide["protenix_DockQ"] - wide["vanilla_DockQ"]
    wide["agent_minus_protenix"] = wide["agent_DockQ"] - wide["protenix_DockQ"]
    return wide.sort_values("case").reset_index(drop=True)


def draw_box(ax: plt.Axes, data: np.ndarray, pos: float, color: str, w: float = 0.20) -> None:
    data = np.asarray(pd.Series(data).dropna(), dtype=float)
    q25, med, q75 = np.percentile(data, [25, 50, 75])
    iqr = q75 - q25
    lo_vals = data[data >= q25 - 1.5 * iqr]
    hi_vals = data[data <= q75 + 1.5 * iqr]
    lo = lo_vals.min() if len(lo_vals) else data.min()
    hi = hi_vals.max() if len(hi_vals) else data.max()
    ax.add_patch(mpatches.FancyBboxPatch((pos - w, q25), 2 * w, q75 - q25, boxstyle="square,pad=0", lw=0.8, edgecolor=color, facecolor=color, alpha=0.18, zorder=3))
    ax.add_patch(mpatches.FancyBboxPatch((pos - w, q25), 2 * w, q75 - q25, boxstyle="square,pad=0", lw=0.8, edgecolor=color, facecolor="none", zorder=4))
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
        ax.plot(x, vals, color=WIN_COLORS[row["winner"]], alpha=0.20, lw=0.7, zorder=1)
    for pos, (col, label, color) in zip(x, methods):
        vals = df[col].to_numpy(dtype=float)
        draw_box(ax, vals, pos, color)
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jitter, vals, s=12, color=color, alpha=0.45, linewidths=0, zorder=2)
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
    ax.set_title("Best-of-case DockQ-like\n(natural_ala_db, n=13)")


def panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    lim = (0, max(0.85, df[["agent_DockQ", "protenix_DockQ"]].max().max() + 0.04))
    ax.plot(lim, lim, color=GRY, lw=0.9, ls="--", zorder=1)
    delta = df["agent_minus_protenix"]
    colors = np.where(delta > 0.05, AGT_C, np.where(delta < -0.05, PPK_C, NEU_C))
    ax.scatter(df["protenix_DockQ"], df["agent_DockQ"], s=32, color=colors, edgecolors="white", linewidths=0.3, alpha=0.92, zorder=3)
    label_df = pd.concat([df.nlargest(4, "agent_minus_protenix"), df.nsmallest(4, "agent_minus_protenix")]).drop_duplicates("case")
    for _, row in label_df.iterrows():
        c = AGT_C if row["agent_minus_protenix"] > 0 else PPK_C
        ax.annotate(row["case"], xy=(row["protenix_DockQ"], row["agent_DockQ"]), xytext=(row["protenix_DockQ"] + 0.012, row["agent_DockQ"] + (0.018 if row["agent_minus_protenix"] > 0 else -0.022)), fontsize=4.8, color=c, arrowprops=dict(arrowstyle="-", lw=0.35, color=c))
    n_agent = int((delta > 0.05).sum())
    n_pro = int((delta < -0.05).sum())
    n_sim = len(df) - n_agent - n_pro
    handles = [
        mpatches.Patch(color=AGT_C, label=f"agentic > pocket +0.05 (n={n_agent})"),
        mpatches.Patch(color=NEU_C, label=f"similar (|delta|<=0.05, n={n_sim})"),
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
    ax.scatter(x, s["winner_margin"], color=colors, s=20, edgecolors="white", linewidths=0.25, zorder=3)
    med = s["winner_margin"].median()
    ax.axhline(med, color="black", lw=0.8, ls=":", label=f"median margin={med:.3f}")
    for j, idx in enumerate(list(s.nlargest(min(8, len(s)), "winner_margin").index)):
        row = s.loc[idx]
        ax.annotate(row["case"], xy=(idx, row["winner_margin"]), xytext=(idx, row["winner_margin"] + 0.035 + 0.012 * (j % 2)), ha="center", fontsize=4.7, color=WIN_COLORS[row["winner"]], arrowprops=dict(arrowstyle="-", lw=0.35, color=WIN_COLORS[row["winner"]]))
    counts = s["winner"].value_counts().reindex(["vanilla AF3", "agentic AF3", "Protenix-pocket"]).fillna(0).astype(int)
    title_counts = "; ".join(f"{k} {v}/{len(s)}" for k, v in counts.items())
    ax.set_xlim(-1, len(s))
    ax.set_xlabel("Cases grouped by winning method")
    ax.set_ylabel("Winner margin over second-best DockQ-like")
    ax.set_title(f"Which method wins each case\n{title_counts}")
    ax.legend(loc="upper right", fontsize=5.4)


def write_notes(df: pd.DataFrame, samples: pd.DataFrame) -> None:
    lines = ["# Three-Method Natural ALA DB Comparison", ""]
    lines.append("Cases: 13 natural_ala_db cases, excluding 7z4s_C as requested.")
    lines.append("")
    lines.append("## Coverage")
    for method, grp in samples.groupby("method"):
        valid = grp.dropna(subset=["DockQ_like"])
        lines.append(f"- {method}: {len(valid)}/{len(grp)} samples with metrics, {valid['case'].nunique()} cases.")
    lines.append("")
    lines.append("## Best-Per-Case Summary")
    for label, col in [
        ("vanilla AF3", "vanilla_DockQ"),
        ("agentic AF3", "agent_DockQ"),
        ("Protenix-pocket", "protenix_DockQ"),
    ]:
        lines.append(f"- {label}: mean={df[col].mean():.4f}, median={df[col].median():.4f}, >=0.23={int((df[col] >= 0.23).sum())}/{len(df)}, >=0.49={int((df[col] >= 0.49).sum())}/{len(df)}.")
    counts = df["winner"].value_counts().reindex(["vanilla AF3", "agentic AF3", "Protenix-pocket"]).fillna(0).astype(int)
    lines.append("")
    lines.append("Winner counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()) + f" out of {len(df)} cases.")
    lines.append(f"Agentic - Protenix-pocket: mean={df['agent_minus_protenix'].mean():+.4f}, median={df['agent_minus_protenix'].median():+.4f}.")
    lines.append(f"Agentic - vanilla: mean={df['agent_minus_vanilla'].mean():+.4f}, median={df['agent_minus_vanilla'].median():+.4f}.")
    lines.append(f"Protenix-pocket - vanilla: mean={df['protenix_minus_vanilla'].mean():+.4f}, median={df['protenix_minus_vanilla'].median():+.4f}.")
    (OUT_DIR / "three_method_natural_ala_notes.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = load_case_info()
    models = pd.concat([discover_vanilla_models(), discover_agent_models(), discover_protenix_models()], ignore_index=True)
    models.to_csv(OUT_DIR / "discovered_models.csv", index=False)
    print(models.groupby("method")["case"].agg(["count", "nunique"]))
    samples = compute_metrics(models, cases)
    samples.to_csv(OUT_DIR / "sample_metrics.csv", index=False)
    best = best_per_case(samples)
    best.to_csv(OUT_DIR / "best_samples.csv", index=False)
    df = build_three_way(best)
    df.to_csv(OUT_DIR / "three_method_natural_ala_case_summary.csv", index=False)
    write_notes(df, samples)

    fig = plt.figure(figsize=(11.2, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.065, right=0.985, top=0.83, bottom=0.16, width_ratios=[0.85, 1.05, 1.15])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    panel_a(axes[0], df)
    panel_b(axes[1], df)
    panel_c(axes[2], df)
    for ax, lbl in zip(axes, "abc"):
        ax.text(-0.16, 1.10, lbl, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
    out_png = OUT_DIR / "three_method_natural_ala_comparison.png"
    out_pdf = OUT_DIR / "three_method_natural_ala_comparison.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")
    print(f"Saved {OUT_DIR / 'three_method_natural_ala_case_summary.csv'}")


if __name__ == "__main__":
    main()
