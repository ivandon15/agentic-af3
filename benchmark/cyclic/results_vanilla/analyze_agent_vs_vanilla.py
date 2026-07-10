#!/usr/bin/env python3
"""
Analyze cyclic_vanilla_failed_agent runs against vanilla round0.

Outputs plots and CSV summaries under:
  runs/cyclic_vanilla_failed_agent_analysis/
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_peptide_metrics


DEFAULT_AGENT_DIR = ROOT / "runs" / "cyclic_vanilla_failed_agent"
DEFAULT_CASES_DIR = ROOT / "benchmark" / "cyclic" / "cases"
DEFAULT_VANILLA_METRICS = ROOT / "benchmark" / "cyclic" / "results_vanilla" / "vanilla_metrics.csv"
DEFAULT_OUT_DIR = ROOT / "runs" / "cyclic_vanilla_failed_agent_analysis"


def asym_to_chain(asym_id: int) -> str:
    return chr(64 + int(asym_id))


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def parse_round(path: Path) -> int | None:
    for part in path.parts:
        match = re.fullmatch(r"round(\d+)", part)
        if match:
            return int(match.group(1))
    return None


def parse_seed_sample(sample_dir: Path) -> tuple[int | None, int | None]:
    try:
        seed_part, sample_part = sample_dir.name.split("_", 1)
        return int(seed_part.replace("seed-", "")), int(sample_part.replace("sample-", ""))
    except Exception:
        return None, None


def iter_agent_samples(agent_dir: Path) -> list[dict]:
    rows = []
    for cif in sorted(agent_dir.glob("*" + "/round*" + "/*/*/seed-*_sample-*/model.cif")):
        rel = cif.relative_to(agent_dir)
        case_id = rel.parts[0]
        round_num = parse_round(cif)
        task = rel.parts[2]
        sample_dir = cif.parent
        seed_id, sample_id = parse_seed_sample(sample_dir)
        eval_csv = agent_dir / case_id / f"round{round_num:02d}" / task / "eval.csv"
        rows.append({
            "job_id": case_id,
            "round": round_num,
            "task": task,
            "seed_id": seed_id,
            "sample_id": sample_id,
            "sample": sample_dir.name,
            "model_cif": str(cif),
            "sample_dir": str(sample_dir),
            "eval_csv": str(eval_csv),
        })
    return rows


def load_agent_eval_values(row: dict) -> dict:
    eval_path = Path(row["eval_csv"])
    if not eval_path.exists():
        return {}
    try:
        df = pd.read_csv(eval_path)
    except Exception:
        return {}
    if df.empty or "sample" not in df.columns:
        return {}
    sample_prefix = f"{row['job_id'].lower()}_seed-{row['seed_id']}_sample-{row['sample_id']}"
    sub = df[df["sample"].astype(str) == sample_prefix]
    if sub.empty:
        sub = df[df["sample"].astype(str).str.endswith(f"seed-{row['seed_id']}_sample-{row['sample_id']}")]
    if sub.empty:
        return {}
    r = sub.iloc[0].to_dict()
    return {
        "agent_filter_pass": bool(r.get("filter_pass")) if "filter_pass" in r else None,
        "agent_filter_reason": r.get("filter_reason"),
        "agent_rank_score": r.get("rank_score"),
        "agent_crit_score": r.get("crit_score"),
        "agent_com_dist": r.get("com_dist"),
        "agent_clash_frac": r.get("clash_frac"),
        "agent_pep_rec_iptm": r.get("pep_rec_iptm"),
        "agent_pae_min_pep_rec": r.get("pae_min_pep_rec"),
    }


def collect_agent_one(args: tuple[dict, str]) -> dict:
    row, cases_dir_s = args
    cases_dir = Path(cases_dir_s)
    cfg_path = cases_dir / row["job_id"] / "case.json"
    cfg = load_json(cfg_path)
    out = dict(row)
    out["error"] = ""
    out.update(load_agent_eval_values(row))
    try:
        metrics = compute_peptide_metrics(
            pred_path=Path(row["model_cif"]),
            gt_path=cfg["gt_cif"],
            protein_chain=":".join(asym_to_chain(i) for i in cfg["rec_chains"]),
            peptide_chain=asym_to_chain(cfg["pep_asym_id"]),
            gt_protein_chain=cfg.get("gt_protein_chain"),
            gt_peptide_chain=cfg.get("gt_peptide_chain"),
        )
        out.update({
            "peptide_aligned_rmsd": metrics.get("LRMSD"),
            "peptide_rmsd": metrics.get("LRMSD_backbone"),
            "protein_rmsd": metrics.get("superpose_rmsd"),
            "DockQ": metrics.get("DockQ_like"),
            "F1": metrics.get("Fnat"),
            "iRMSD": metrics.get("iRMSD"),
            "LRMSD": metrics.get("LRMSD"),
            "fnat": metrics.get("Fnat"),
            "n_matched_atoms": metrics.get("n_matched_atoms"),
        })
    except Exception as exc:
        out["error"] = repr(exc)
        for key in [
            "peptide_aligned_rmsd", "peptide_rmsd", "protein_rmsd",
            "DockQ", "F1", "iRMSD", "LRMSD", "fnat", "n_matched_atoms",
        ]:
            out[key] = math.nan
    return out


def collect_agent_metrics(agent_dir: Path, cases_dir: Path, workers: int) -> pd.DataFrame:
    rows = iter_agent_samples(agent_dir)
    print(f"agent model.cif samples: {len(rows)}")
    if not rows:
        return pd.DataFrame()
    jobs = [(row, str(cases_dir)) for row in rows]
    with Pool(processes=workers) as pool:
        out = pool.map(collect_agent_one, jobs)
    return pd.DataFrame(out)


def load_pareto_members(agent_dir: Path) -> pd.DataFrame:
    rows = []
    for state_path in sorted(agent_dir.glob("*/state.json")):
        case_id = state_path.parent.name
        state = load_json(state_path)
        candidates = state.get("candidates", [])
        pareto = set(state.get("pareto_front", []))
        for idx, cand in enumerate(candidates):
            rows.append({
                "job_id": case_id,
                "candidate_idx": idx,
                "task": cand.get("tag"),
                "round": cand.get("round_num"),
                "is_pareto": idx in pareto,
                "n_valid": cand.get("summary", {}).get("n_valid", 0),
                "n_total": cand.get("summary", {}).get("n_total", 0),
                "rank_best_internal": cand.get("summary", {}).get("rank_best"),
                "crit_score_best_internal": cand.get("summary", {}).get("crit_score_best"),
            })
    return pd.DataFrame(rows)


def best_by_case_round(df: pd.DataFrame, value: str, method: str) -> pd.DataFrame:
    valid = df.copy()
    valid[value] = pd.to_numeric(valid[value], errors="coerce")
    out = (
        valid.groupby(["job_id", "round"], as_index=False)
        .agg(
            best=(value, "max"),
            mean=(value, "mean"),
            n_samples=(value, "size"),
            n_with_metric=(value, lambda s: s.notna().sum()),
        )
    )
    out["method"] = method
    return out


def case_best(df: pd.DataFrame, value: str, method: str) -> pd.DataFrame:
    valid = df.copy()
    valid[value] = pd.to_numeric(valid[value], errors="coerce")
    out = (
        valid.groupby("job_id", as_index=False)
        .agg(best=(value, "max"), mean=(value, "mean"), n_samples=(value, "size"))
    )
    out["method"] = method
    return out


def success_rate(df: pd.DataFrame, thresholds: list[float]) -> dict:
    out = {"n_cases": int(df["job_id"].nunique())}
    for t in thresholds:
        out[f"DockQ>={t}"] = int((df["best"] >= t).sum())
        out[f"rate_DockQ>={t}"] = float((df["best"] >= t).mean())
    out["median_best_DockQ"] = float(df["best"].median())
    out["mean_best_DockQ"] = float(df["best"].mean())
    return out


def plot_round_trends(round_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, sub in round_df.groupby("series"):
        stats = sub.groupby("round")["best"].agg(["median", "mean"]).reset_index()
        ax.plot(stats["round"], stats["median"], marker="o", label=f"{label} median")
        ax.plot(stats["round"], stats["mean"], marker="x", linestyle="--", label=f"{label} mean")
    ax.set_xlabel("Round")
    ax.set_ylabel("Best DockQ per case")
    ax.set_title("DockQ trend from round0 vanilla to agent rounds")
    ax.set_xticks(sorted(round_df["round"].dropna().unique()))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "dockq_round_trend.png", dpi=200)
    plt.close(fig)


def plot_success_rates(success_long: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for threshold, sub in success_long.groupby("threshold"):
        ax.plot(sub["round"], sub["success_rate"], marker="o", label=f"DockQ >= {threshold}")
    ax.set_xlabel("Round")
    ax.set_ylabel("Case success rate")
    ax.set_ylim(0, 1)
    ax.set_title("Success rate over rounds")
    ax.set_xticks(sorted(success_long["round"].dropna().unique()))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "success_rate_by_round.png", dpi=200)
    plt.close(fig)


def plot_agent_vs_vanilla(comp: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(comp["vanilla_best_DockQ"], comp["agent_all_best_DockQ"], alpha=0.75)
    lim = max(comp["vanilla_best_DockQ"].max(), comp["agent_all_best_DockQ"].max(), 0.5)
    ax.plot([0, lim], [0, lim], color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Round0 vanilla best DockQ")
    ax.set_ylabel("Agent all-round best DockQ")
    ax.set_title("Per-case best DockQ: agent vs vanilla")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "agent_vs_vanilla_best_dockq.png", dpi=200)
    plt.close(fig)


def plot_delta_bars(comp: pd.DataFrame, out_dir: Path) -> None:
    data = comp.dropna(subset=["delta_agent_all"]).sort_values("delta_agent_all")
    fig_h = max(8, 0.16 * len(data))
    fig, ax = plt.subplots(figsize=(9, fig_h))
    colors = ["#b2182b" if v < 0 else "#2166ac" for v in data["delta_agent_all"]]
    ax.barh(data["job_id"], data["delta_agent_all"], color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Agent all-round best DockQ - vanilla round0 best DockQ")
    ax.set_ylabel("Case")
    ax.set_title("Per-case DockQ change")
    fig.tight_layout()
    fig.savefig(out_dir / "per_case_dockq_delta.png", dpi=200)
    plt.close(fig)


def plot_internal_valid_by_round(agent: pd.DataFrame, out_dir: Path) -> None:
    df = agent.drop_duplicates(["job_id", "round", "task"]).copy()
    if df.empty or "n_valid" not in df:
        return
    summary = (
        df.groupby("round", as_index=False)
        .agg(
            total_valid=("n_valid", "sum"),
            mean_task_valid=("n_valid", "mean"),
            tasks=("task", "count"),
        )
    )
    summary.to_csv(out_dir / "internal_valid_by_round.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(summary["round"], summary["total_valid"], marker="o", label="total internal valid")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Total internal valid structures")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(summary["round"], summary["mean_task_valid"], marker="x", color="#b2182b", label="mean valid per task")
    ax2.set_ylabel("Mean n_valid per task")
    ax1.set_title("Agent internal valid structures by round")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "internal_valid_by_round.png", dpi=200)
    plt.close(fig)


def write_report(out_dir: Path, summary: dict, no_valid: pd.DataFrame) -> None:
    lines = [
        "# Cyclic Agent vs Vanilla Analysis",
        "",
        "## Key Counts",
        f"- Cases analyzed: {summary['n_cases']}",
        f"- Agent samples evaluated: {summary['n_agent_samples']}",
        f"- Vanilla round0 samples considered: {summary['n_vanilla_samples']}",
        "",
        "## Accuracy Summary",
        f"- Vanilla best DockQ median: {summary['vanilla_median_best_DockQ']:.4f}",
        f"- Agent all-round best DockQ median: {summary['agent_all_median_best_DockQ']:.4f}",
        f"- Agent pareto-only best DockQ median: {summary['agent_pareto_median_best_DockQ']:.4f}",
        f"- Cases improved by agent all-round best DockQ: {summary['n_improved_all']} / {summary['n_cases']}",
        f"- Cases improved by agent pareto-only best DockQ: {summary['n_improved_pareto']} / {summary['n_cases']}",
        "",
        "## No Internal Valid Conformations",
        (
            "The table below lists cases where every agent task had n_valid=0 "
            "according to the agent internal filters."
        ),
        "",
    ]
    if no_valid.empty:
        lines.append("None.")
    else:
        cols = list(no_valid.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in no_valid.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    lines.append("")
    lines.append("## Files")
    for name in [
        "agent_metrics.csv", "case_comparison.csv", "round_summary.csv",
        "no_valid_agent_cases.csv", "dockq_round_trend.png",
        "success_rate_by_round.png", "agent_vs_vanilla_best_dockq.png",
        "per_case_dockq_delta.png", "internal_valid_by_round.png",
    ]:
        lines.append(f"- `{name}`")
    (out_dir / "README.md").write_text("\n".join(lines))


def threshold_suffix(threshold: float) -> str:
    return f"{int(round(threshold * 100)):03d}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-dir", type=Path, default=DEFAULT_AGENT_DIR)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES_DIR)
    parser.add_argument("--vanilla-metrics", type=Path, default=DEFAULT_VANILLA_METRICS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--reuse-agent-metrics", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    agent_metrics_path = args.out_dir / "agent_metrics.csv"
    if args.reuse_agent_metrics and agent_metrics_path.exists():
        agent = pd.read_csv(agent_metrics_path)
    else:
        agent = collect_agent_metrics(args.agent_dir, args.cases_dir, args.workers)
        agent.to_csv(agent_metrics_path, index=False)

    pareto = load_pareto_members(args.agent_dir)
    pareto.to_csv(args.out_dir / "agent_candidates.csv", index=False)

    vanilla = pd.read_csv(args.vanilla_metrics)
    agent_cases = sorted([p.name for p in args.agent_dir.iterdir() if p.is_dir()])
    vanilla = vanilla[vanilla["job_id"].isin(agent_cases)].copy()
    vanilla["round"] = 0

    agent = agent.drop(
        columns=[c for c in ["is_pareto", "n_valid", "n_total"] if c in agent.columns],
        errors="ignore",
    )
    agent = agent.drop_duplicates(subset=["job_id", "round", "task", "seed_id", "sample_id"])
    pareto_for_samples = (
        pareto.groupby(["job_id", "round", "task"], as_index=False)
        .agg(
            is_pareto=("is_pareto", "any"),
            n_valid=("n_valid", "max"),
            n_total=("n_total", "max"),
        )
    )
    agent = agent.merge(
        pareto_for_samples[["job_id", "round", "task", "is_pareto", "n_valid", "n_total"]],
        on=["job_id", "round", "task"],
        how="left",
    )
    agent.to_csv(agent_metrics_path, index=False)

    vanilla_case = case_best(vanilla, "DockQ", "vanilla")
    agent_all_case = case_best(agent, "DockQ", "agent_all")
    agent_pareto_case = case_best(agent[agent["is_pareto"] == True], "DockQ", "agent_pareto")
    comp = vanilla_case[["job_id", "best"]].rename(columns={"best": "vanilla_best_DockQ"})
    comp = comp.merge(
        agent_all_case[["job_id", "best"]].rename(columns={"best": "agent_all_best_DockQ"}),
        on="job_id",
        how="outer",
    )
    comp = comp.merge(
        agent_pareto_case[["job_id", "best"]].rename(columns={"best": "agent_pareto_best_DockQ"}),
        on="job_id",
        how="outer",
    )
    comp["delta_agent_all"] = comp["agent_all_best_DockQ"] - comp["vanilla_best_DockQ"]
    comp["delta_agent_pareto"] = comp["agent_pareto_best_DockQ"] - comp["vanilla_best_DockQ"]
    comp.to_csv(args.out_dir / "case_comparison.csv", index=False)

    vanilla_round = best_by_case_round(vanilla, "DockQ", "vanilla")
    agent_round = best_by_case_round(agent, "DockQ", "agent_all")
    agent_pareto_round = best_by_case_round(agent[agent["is_pareto"] == True], "DockQ", "agent_pareto")
    round_df = pd.concat([
        vanilla_round.assign(series="vanilla"),
        agent_round.assign(series="agent_all"),
        agent_pareto_round.assign(series="agent_pareto"),
    ], ignore_index=True)
    round_df.to_csv(args.out_dir / "case_round_best.csv", index=False)

    round_summary = (
        round_df.groupby(["series", "round"], as_index=False)
        .agg(
            n_cases=("job_id", "nunique"),
            median_best_DockQ=("best", "median"),
            mean_best_DockQ=("best", "mean"),
            n_DockQ_ge_023=("best", lambda s: int((s >= 0.23).sum())),
            rate_DockQ_ge_023=("best", lambda s: float((s >= 0.23).mean())),
            n_DockQ_ge_049=("best", lambda s: int((s >= 0.49).sum())),
            rate_DockQ_ge_049=("best", lambda s: float((s >= 0.49).mean())),
            n_DockQ_ge_080=("best", lambda s: int((s >= 0.80).sum())),
            rate_DockQ_ge_080=("best", lambda s: float((s >= 0.80).mean())),
        )
    )
    round_summary.to_csv(args.out_dir / "round_summary.csv", index=False)

    success_rows = []
    for threshold in [0.23, 0.49, 0.80]:
        suffix = threshold_suffix(threshold)
        for _, row in round_summary[round_summary["series"] == "agent_all"].iterrows():
            success_rows.append({
                "series": "agent_all",
                "round": int(row["round"]),
                "threshold": threshold,
                "success_rate": row[f"rate_DockQ_ge_{suffix}"],
            })
        vrow = round_summary[(round_summary["series"] == "vanilla") & (round_summary["round"] == 0)]
        if not vrow.empty:
            success_rows.append({
                "series": "vanilla",
                "round": 0,
                "threshold": threshold,
                "success_rate": float(vrow.iloc[0][f"rate_DockQ_ge_{suffix}"]),
            })
    success_long = pd.DataFrame(success_rows)
    success_long.to_csv(args.out_dir / "success_rate_by_round.csv", index=False)

    internal = pareto.groupby("job_id", as_index=False).agg(
        total_internal_valid=("n_valid", "sum"),
        total_internal_samples=("n_total", "sum"),
        max_task_valid=("n_valid", "max"),
    )
    no_valid = internal[internal["total_internal_valid"].fillna(0) == 0].copy()
    no_valid.to_csv(args.out_dir / "no_valid_agent_cases.csv", index=False)

    plot_round_trends(round_df[round_df["series"].isin(["vanilla", "agent_all", "agent_pareto"])], args.out_dir)
    plot_success_rates(success_long, args.out_dir)
    plot_agent_vs_vanilla(comp.dropna(subset=["vanilla_best_DockQ", "agent_all_best_DockQ"]), args.out_dir)
    plot_delta_bars(comp, args.out_dir)
    plot_internal_valid_by_round(agent, args.out_dir)

    summary = {
        "n_cases": len(agent_cases),
        "n_agent_samples": len(agent),
        "n_vanilla_samples": len(vanilla),
        "vanilla_median_best_DockQ": float(comp["vanilla_best_DockQ"].median()),
        "agent_all_median_best_DockQ": float(comp["agent_all_best_DockQ"].median()),
        "agent_pareto_median_best_DockQ": float(comp["agent_pareto_best_DockQ"].median()),
        "n_improved_all": int((comp["delta_agent_all"] > 0).sum()),
        "n_improved_pareto": int((comp["delta_agent_pareto"] > 0).sum()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_report(args.out_dir, summary, no_valid)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
