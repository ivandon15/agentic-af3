"""
Focused story figures for runs/natural_ala_db.

Questions answered:
  1. Does the agent mainly rescue low-quality vanilla cases?
  2. Which rounds discover the best agent structures?
  3. Does internal selection recover the oracle structure among generated samples?
  4. Does the computed Pareto front help identify DockQ-like-good candidates?

Usage:
  MPLCONFIGDIR=/tmp/mplconfig-natural-ala \
  python analysis/natural_ala_db_story_figures.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_peptide_metrics


def asym_to_chain(asym_id: int) -> str:
    return chr(64 + int(asym_id))


def round_int(name: str) -> int:
    m = re.search(r"round0*([0-9]+)", name)
    return int(m.group(1)) if m else -1


def sample_dir(sample: str) -> str:
    m = re.search(r"(seed-[0-9]+_sample-[0-9]+)$", str(sample))
    return m.group(1) if m else str(sample)


def load_case_info(cases_dir: Path, case: str) -> dict:
    p = cases_dir / case / "case.json"
    raw = json.loads(p.read_text())
    gt = raw["gt_cif"]
    gt_path = str((p.parent / gt).resolve() if not str(gt).startswith("/") else gt)
    return {
        "gt_cif": gt_path,
        "pred_receptor_chain": ":".join(asym_to_chain(i) for i in raw.get("epi_asym_ids", [1])),
        "pred_peptide_chain": asym_to_chain(raw.get("pep_asym_id", 2)),
        "gt_receptor_chain": raw.get("gt_protein_chain", "A"),
        "gt_peptide_chain": raw.get("gt_peptide_chain", case.split("_")[-1]),
    }


def model_index(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for cif in sorted(runs_dir.glob("*/round*/*/*/*/model.cif")):
        case, rnd, tag, job, sample = cif.relative_to(runs_dir).parts[:5]
        if not sample.startswith("seed-"):
            continue
        rows.append(
            {
                "case": case,
                "round": round_int(rnd),
                "round_name": rnd,
                "tag": tag,
                "job": job,
                "sample_dir": sample,
                "cif": str(cif),
            }
        )
    return pd.DataFrame(rows)


def compute_dockq(runs_dir: Path, cases_dir: Path, out_dir: Path, force: bool = False,
                  vanilla_runs_dir: Path | None = None) -> pd.DataFrame:
    out = out_dir / "dockq_results.csv"
    if out.exists() and not force:
        return pd.read_csv(out)

    models = model_index(runs_dir)
    # also index vanilla round00 from separate dir
    if vanilla_runs_dir and vanilla_runs_dir != runs_dir:
        van_models = model_index(vanilla_runs_dir)
        van_models = van_models[van_models["round"] == 0]
        models = pd.concat([models, van_models], ignore_index=True)
    rows = []
    case_cache = {}
    total = len(models)
    for i, row in models.iterrows():
        case = row["case"]
        if case not in case_cache:
            case_cache[case] = load_case_info(cases_dir, case)
        info = case_cache[case]
        rec = row.to_dict()
        try:
            rec.update(
                compute_peptide_metrics(
                    pred_path=row["cif"],
                    gt_path=info["gt_cif"],
                    protein_chain=info["pred_receptor_chain"],
                    peptide_chain=info["pred_peptide_chain"],
                    gt_protein_chain=info["gt_receptor_chain"],
                    gt_peptide_chain=info["gt_peptide_chain"],
                )
            )
            rec["dockq_error"] = ""
        except Exception as exc:
            rec.update({"DockQ_like": np.nan, "LRMSD": np.nan, "iRMSD": np.nan, "Fnat": np.nan})
            rec["dockq_error"] = repr(exc)
        rows.append(rec)
        if (i + 1) % 100 == 0 or i + 1 == total:
            print(f"[dockq] {i + 1}/{total}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, float_format="%.5f")
    return df


def load_eval(runs_dir: Path, vanilla_runs_dir: Path | None = None) -> pd.DataFrame:
    frames = []
    # agent rounds from runs_dir
    for f in sorted(runs_dir.glob("*/round*/*/eval.csv")):
        case, rnd, tag = f.relative_to(runs_dir).parts[:3]
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if df.empty:
            continue
        df["case"] = case
        df["round"] = round_int(rnd)
        df["tag"] = tag
        df["sample_dir"] = df["sample"].map(sample_dir)
        frames.append(df)
    # vanilla baseline from separate dir (round00 only)
    if vanilla_runs_dir and vanilla_runs_dir != runs_dir:
        for f in sorted(vanilla_runs_dir.glob("*/round00/*/eval.csv")):
            case, rnd, tag = f.relative_to(vanilla_runs_dir).parts[:3]
            try:
                df = pd.read_csv(f)
            except Exception:
                continue
            if df.empty:
                continue
            df["case"] = case
            df["round"] = round_int(rnd)
            df["tag"] = tag
            df["sample_dir"] = df["sample"].map(sample_dir)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def parse_seed(sample: str) -> int | None:
    m = re.search(r"seed-([0-9]+)_sample-[0-9]+", str(sample))
    return int(m.group(1)) if m else None


def merged_samples(
    runs_dir: Path,
    cases_dir: Path,
    out_dir: Path,
    force_dockq: bool,
    vanilla_seeds: set[int] | None = None,
    vanilla_runs_dir: Path | None = None,
) -> pd.DataFrame:
    dockq = compute_dockq(runs_dir, cases_dir, out_dir, force=force_dockq,
                          vanilla_runs_dir=vanilla_runs_dir)
    ev = load_eval(runs_dir, vanilla_runs_dir=vanilla_runs_dir)
    keys = ["case", "round", "tag", "sample_dir"]
    keep = keys + ["DockQ_like", "LRMSD", "iRMSD", "Fnat", "cif"]
    df = ev.merge(dockq[keep], on=keys, how="left")
    df["method"] = np.where(df["round"].eq(0) | df["tag"].str.contains("vanilla|baseline", case=False, na=False), "Vanilla", "Agent")
    df["seed"] = df["sample_dir"].map(parse_seed)
    if vanilla_seeds:
        keep_rows = df["method"].eq("Agent") | df["seed"].isin(vanilla_seeds)
        df = df[keep_rows].copy()
    return df


def best_row(g: pd.DataFrame, col: str, high: bool = True) -> pd.Series:
    vals = pd.to_numeric(g[col], errors="coerce")
    idx = vals.idxmax() if high else vals.idxmin()
    return g.loc[idx]


def candidate_metrics(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, rnd, tag, method), g in samples.groupby(["case", "round", "tag", "method"], dropna=False):
        rec = {"case": case, "round": int(rnd), "tag": tag, "method": method, "n_samples": len(g)}
        if g["DockQ_like"].notna().any():
            oracle = best_row(g.dropna(subset=["DockQ_like"]), "DockQ_like", high=True)
            rec.update(
                {
                    "oracle_dockq": oracle["DockQ_like"],
                    "oracle_sample": oracle["sample_dir"],
                    "oracle_rank_score": oracle.get("rank_score", np.nan),
                    "oracle_iptm": oracle.get("pep_rec_iptm", np.nan),
                    "oracle_com_dist": oracle.get("com_dist", np.nan),
                    "oracle_coverage": oracle.get("pocket_coverage", np.nan),
                    "oracle_crit": oracle.get("crit_score", np.nan),
                }
            )
        if "rank_score" in g and g["rank_score"].notna().any():
            selected = best_row(g.dropna(subset=["rank_score"]), "rank_score", high=True)
            rec.update(
                {
                    "rank_selected_dockq": selected.get("DockQ_like", np.nan),
                    "rank_selected_sample": selected["sample_dir"],
                    "rank_score_best": selected.get("rank_score", np.nan),
                    "rank_selected_iptm": selected.get("pep_rec_iptm", np.nan),
                    "rank_selected_com_dist": selected.get("com_dist", np.nan),
                    "rank_selected_coverage": selected.get("pocket_coverage", np.nan),
                    "rank_selected_crit": selected.get("crit_score", np.nan),
                }
            )
        if "pep_rec_iptm" in g and g["pep_rec_iptm"].notna().any():
            iptm = best_row(g.dropna(subset=["pep_rec_iptm"]), "pep_rec_iptm", high=True)
            rec["iptm_selected_dockq"] = iptm.get("DockQ_like", np.nan)
        for col, high in [
            ("crit_score", True),
            ("pocket_coverage", True),
            ("pep_rec_iptm", True),
            ("pae_min_pep_rec", False),
            ("com_dist", False),
            ("clash_frac", False),
        ]:
            if col in g and g[col].notna().any():
                rec[f"{col}_best"] = pd.to_numeric(g[col], errors="coerce").max() if high else pd.to_numeric(g[col], errors="coerce").min()
        rows.append(rec)
    cand = pd.DataFrame(rows)
    cand["selection_gap"] = cand["oracle_dockq"] - cand["rank_selected_dockq"]
    return cand


def pareto_mask(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = df[cols].apply(pd.to_numeric, errors="coerce").fillna(-np.inf).to_numpy()
    front = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        dominated = np.all(x >= x[i], axis=1) & np.any(x > x[i], axis=1)
        front[i] = not dominated.any()
    return front


def add_pareto(cand: pd.DataFrame) -> pd.DataFrame:
    cand = cand.copy()
    cand["pareto_front"] = False
    source = {
        "rank_score_best": 1,
        "crit_score_best": 1,
        "pocket_coverage_best": 1,
        "pep_rec_iptm_best": 1,
        "com_dist_best": -1,
        "clash_frac_best": -1,
    }
    for case, idx in cand[cand["method"].eq("Agent")].groupby("case").groups.items():
        sub = cand.loc[idx].copy()
        cols = []
        for col, sign in source.items():
            if col in sub:
                new_col = f"obj_{col}"
                sub[new_col] = pd.to_numeric(sub[col], errors="coerce") * sign
                cols.append(new_col)
        cand.loc[sub.index, "pareto_front"] = pareto_mask(sub, cols) if cols else False
    return cand


def case_summary(cand: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, g in cand.groupby("case"):
        v = g[g["method"].eq("Vanilla")]
        a = g[g["method"].eq("Agent")]
        if v.empty or a.empty:
            continue
        vb = best_row(v.dropna(subset=["oracle_dockq"]), "oracle_dockq")
        ab = best_row(a.dropna(subset=["oracle_dockq"]), "oracle_dockq")
        rows.append(
            {
                "case": case,
                "vanilla_best_dockq": vb["oracle_dockq"],
                "agent_best_dockq": ab["oracle_dockq"],
                "delta_dockq": ab["oracle_dockq"] - vb["oracle_dockq"],
                "agent_best_round": int(ab["round"]),
                "agent_best_tag": ab["tag"],
                "agent_best_on_pareto": bool(ab["pareto_front"]),
                "vanilla_quality": "low (<0.2)" if vb["oracle_dockq"] < 0.2 else "high (>0.7)" if vb["oracle_dockq"] > 0.7 else "middle",
            }
        )
    return pd.DataFrame(rows).sort_values("vanilla_best_dockq")


def set_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.linewidth": 0.7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def panel_label(ax, s: str) -> None:
    ax.text(-0.18, 1.08, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="top")


def draw_figures(out_dir: Path, samples: pd.DataFrame, cand: pd.DataFrame, cases: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    set_style()
    blue = "#0072B2"
    green = "#009E73"
    orange = "#D55E00"
    gray = "#5C5C5C"
    purple = "#CC79A7"

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # 1. Agent as rescue strategy.
    color_map = {"low (<0.2)": green, "middle": orange, "high (>0.7)": gray}
    for q, sub in cases.groupby("vanilla_quality"):
        ax1.scatter(sub["vanilla_best_dockq"], sub["delta_dockq"], s=26, color=color_map[q], label=q, edgecolor="white", linewidth=0.4, zorder=3)
    label_offsets = {
        "24hr_I": (0.012, 0.013),
        "7yv1_I": (0.025, 0.004),
        "8jjs_I": (0.014, -0.012),
        "7yuz_I": (0.014, -0.010),
        "7bag_C": (0.012, -0.006),
        "7z4s_C": (0.012, 0.006),
    }
    for _, r in cases.iterrows():
        if abs(r["delta_dockq"]) > 0.18:
            dx, dy = label_offsets.get(r["case"], (0.012, 0.0))
            ax1.text(r["vanilla_best_dockq"] + dx, r["delta_dockq"] + dy, r["case"], fontsize=5.8, va="center")
    ax1.axhline(0, color="0.25", lw=0.7)
    ax1.axvline(0.2, color="0.75", lw=0.6, ls="--")
    ax1.axvline(0.7, color="0.75", lw=0.6, ls="--")
    ax1.set_xlabel("Vanilla best DockQ-like")
    ax1.set_ylabel("Agent - vanilla best DockQ-like")
    ax1.set_title("Agent helps mainly when vanilla fails")
    ax1.legend(frameon=False, title=None, loc="lower right")
    panel_label(ax1, "a")

    # 2. Discovery by round.
    counts = cases["agent_best_round"].value_counts().sort_index()
    x = np.arange(1, 6)
    ax2.bar(x, [counts.get(i, 0) for i in x], color=blue, width=0.72)
    ax2.set_xticks(x)
    ax2.set_xlabel("Round containing best agent structure")
    ax2.set_ylabel("Number of cases")
    ax2.set_title("Best hits concentrate in early rounds")
    for i in x:
        ax2.text(i, counts.get(i, 0) + 0.08, str(counts.get(i, 0)), ha="center", va="bottom", fontsize=6)
    ax2.set_ylim(0, max(counts.max() + 1, 5))
    panel_label(ax2, "b")

    # 3. Selection gap: oracle vs rank-selected among each agent candidate.
    agent = cand[cand["method"].eq("Agent")].dropna(subset=["oracle_dockq", "rank_selected_dockq"]).copy()
    ax3.scatter(agent["oracle_dockq"], agent["rank_selected_dockq"], s=12, color=blue, alpha=0.42, linewidth=0)
    lim = [0, max(agent["oracle_dockq"].max(), agent["rank_selected_dockq"].max()) + 0.03]
    ax3.plot(lim, lim, color="0.25", lw=0.7)
    ax3.set_xlim(lim)
    ax3.set_ylim(lim)
    ax3.set_xlabel("Oracle best DockQ-like in candidate")
    ax3.set_ylabel("Rank-selected DockQ-like")
    ax3.set_title("Internal rank usually selects near-oracle samples")
    gap_med = agent["selection_gap"].median()
    ax3.text(0.03, 0.93, f"median gap = {gap_med:.3f}", transform=ax3.transAxes, ha="left", va="top")
    panel_label(ax3, "c")

    # 4. Pareto utility.
    pareto = cand[cand["method"].eq("Agent")].dropna(subset=["oracle_dockq"]).copy()
    pareto["status"] = np.where(pareto["pareto_front"], "Pareto front", "Dominated")
    order = ["Dominated", "Pareto front"]
    sns.stripplot(data=pareto, x="status", y="oracle_dockq", order=order, hue="status", palette={"Dominated": "0.55", "Pareto front": purple}, size=2.2, alpha=0.65, jitter=0.28, ax=ax4)
    means = pareto.groupby("status")["oracle_dockq"].mean()
    for i, status in enumerate(order):
        ax4.hlines(means[status], i - 0.27, i + 0.27, color="black", lw=1.1)
    if ax4.legend_:
        ax4.legend_.remove()
    best_on_front = int(cases["agent_best_on_pareto"].sum())
    ax4.text(
        0.02,
        0.96,
        f"case best on front: {best_on_front}/{len(cases)}",
        transform=ax4.transAxes,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
    )
    ax4.set_xlabel("")
    ax4.set_ylabel("Candidate oracle DockQ-like")
    ax4.set_title("Current Pareto front is not DockQ-enriched")
    panel_label(ax4, "d")

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)

    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out_dir / f"natural_ala_db_story.{ext}", bbox_inches="tight")
    plt.close(fig)

    # A concise failure/rescue table figure.
    fig2, ax = plt.subplots(figsize=(3.5, 2.7), constrained_layout=True)
    ordered = cases.sort_values("delta_dockq")
    colors = [green if v > 0 else orange for v in ordered["delta_dockq"]]
    ax.barh(np.arange(len(ordered)), ordered["delta_dockq"], color=colors, height=0.68)
    ax.axvline(0, color="0.2", lw=0.7)
    ax.set_yticks(np.arange(len(ordered)), ordered["case"])
    ax.set_xlabel("Agent - vanilla best DockQ-like")
    ax.set_title("Per-case rescue and harm")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig2.savefig(out_dir / "per_case_delta_story.pdf", bbox_inches="tight")
    fig2.savefig(out_dir / "per_case_delta_story.png", bbox_inches="tight")
    plt.close(fig2)


def write_outputs(out_dir: Path, samples: pd.DataFrame, cand: pd.DataFrame, cases: pd.DataFrame, vanilla_seeds: set[int] | None) -> None:
    from scipy import stats

    samples.to_csv(out_dir / "sample_metrics.csv", index=False, float_format="%.5f")
    cand.to_csv(out_dir / "candidate_metrics.csv", index=False, float_format="%.5f")
    cases.to_csv(out_dir / "case_story_summary.csv", index=False, float_format="%.5f")

    low = cases[cases["vanilla_best_dockq"] < 0.2]["delta_dockq"]
    mid = cases[(cases["vanilla_best_dockq"] >= 0.2) & (cases["vanilla_best_dockq"] <= 0.7)]["delta_dockq"]
    high = cases[cases["vanilla_best_dockq"] > 0.7]["delta_dockq"]
    agent = cand[cand["method"].eq("Agent")].dropna(subset=["oracle_dockq", "rank_selected_dockq"])
    pareto = cand[cand["method"].eq("Agent")].dropna(subset=["oracle_dockq"])
    stats_out = {
        "n_cases": int(len(cases)),
        "improved_cases": int((cases["delta_dockq"] > 0).sum()),
        "worse_cases": int((cases["delta_dockq"] < 0).sum()),
        "mean_delta_dockq": float(cases["delta_dockq"].mean()),
        "median_delta_dockq": float(cases["delta_dockq"].median()),
        "low_vanilla_mean_delta": float(low.mean()) if len(low) else None,
        "middle_vanilla_mean_delta": float(mid.mean()) if len(mid) else None,
        "high_vanilla_mean_delta": float(high.mean()) if len(high) else None,
        "best_round_counts": {str(k): int(v) for k, v in cases["agent_best_round"].value_counts().sort_index().items()},
        "median_rank_selection_gap": float(agent["selection_gap"].median()),
        "mean_rank_selection_gap": float(agent["selection_gap"].mean()),
        "pareto_candidate_mean_oracle_dockq": float(pareto[pareto["pareto_front"]]["oracle_dockq"].mean()),
        "dominated_candidate_mean_oracle_dockq": float(pareto[~pareto["pareto_front"]]["oracle_dockq"].mean()),
        "case_best_on_pareto": int(cases["agent_best_on_pareto"].sum()),
    }
    if len(cases) > 1:
        w = stats.wilcoxon(cases["agent_best_dockq"], cases["vanilla_best_dockq"], alternative="two-sided", zero_method="wilcox")
        stats_out["wilcoxon_p_agent_vs_vanilla"] = float(w.pvalue)
    (out_dir / "story_stats.json").write_text(json.dumps(stats_out, indent=2))

    readme = [
        "# natural_ala_db story figures",
        "",
        "These figures are designed around four decisions: whether the agent rescues failed vanilla predictions, whether later rounds are worth running, whether rank-based selection finds generated good structures, and whether the current Pareto front is DockQ-enriched.",
        "",
        f"Vanilla baseline seed filter: {sorted(vanilla_seeds) if vanilla_seeds else 'all vanilla seeds'}. Agent rows are unchanged.",
        "",
        "Main figure: `natural_ala_db_story.pdf/png/svg`.",
        "Per-case delta figure: `per_case_delta_story.pdf/png`.",
        "",
        "Key takeaways from this run:",
        f"- Agent improved {stats_out['improved_cases']}/{stats_out['n_cases']} cases; median delta DockQ-like = {stats_out['median_delta_dockq']:+.3f}.",
        f"- Low vanilla cases (DockQ-like < 0.2) had mean delta {stats_out['low_vanilla_mean_delta']:+.3f}; middle vanilla cases had mean delta {stats_out['middle_vanilla_mean_delta']:+.3f}; high vanilla cases had mean delta {stats_out['high_vanilla_mean_delta']:+.3f}.",
        f"- Best agent round counts: {stats_out['best_round_counts']}.",
        f"- Median rank-selection gap to oracle within candidate = {stats_out['median_rank_selection_gap']:.3f}.",
        f"- Agent best candidate was on the computed Pareto front in {stats_out['case_best_on_pareto']}/{stats_out['n_cases']} cases.",
        f"- Pareto candidate mean DockQ-like = {stats_out['pareto_candidate_mean_oracle_dockq']:.3f}; dominated candidate mean = {stats_out['dominated_candidate_mean_oracle_dockq']:.3f}.",
        "",
        "Metric note: DockQ-like is computed by `analysis.metrics.compute_peptide_metrics`, not by the external DockQ binary.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/natural_ala_db"))
    ap.add_argument("--vanilla-runs-dir", type=Path, default=None,
                    help="Separate runs dir containing round00 vanilla baseline (e.g. runs/natural_ala_db)")
    ap.add_argument("--cases-dir", type=Path, default=Path("benchmark/natural_ala_db/cases"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/natural_ala_db_story"))
    ap.add_argument("--force-dockq", action="store_true")
    ap.add_argument(
        "--vanilla-seeds",
        default=None,
        help="Comma-separated vanilla seeds to keep, e.g. '1,2'. Agent rows are not filtered.",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vanilla_seeds = None
    if args.vanilla_seeds:
        vanilla_seeds = {int(x) for x in args.vanilla_seeds.split(",") if x.strip()}
    samples = merged_samples(args.runs_dir, args.cases_dir, args.out_dir, args.force_dockq,
                             vanilla_seeds=vanilla_seeds,
                             vanilla_runs_dir=args.vanilla_runs_dir)
    cand = add_pareto(candidate_metrics(samples))
    cases = case_summary(cand)
    draw_figures(args.out_dir, samples, cand, cases)
    write_outputs(args.out_dir, samples, cand, cases, vanilla_seeds)

    print(f"[done] wrote {args.out_dir}")
    print(cases[["case", "vanilla_best_dockq", "agent_best_dockq", "delta_dockq", "agent_best_round", "agent_best_on_pareto"]].to_string(index=False))


if __name__ == "__main__":
    main()
