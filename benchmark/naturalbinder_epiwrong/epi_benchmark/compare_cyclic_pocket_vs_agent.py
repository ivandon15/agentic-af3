#!/usr/bin/env python3
"""Compare cyclic Protenix pocket outputs against cyclic vanilla-failed agent runs.

Metrics are computed with structllm_v2.analysis.metrics.compute_peptide_metrics:
receptor-superposed peptide LRMSD, iRMSD, Fnat, DockQ-like, and receptor
superposition RMSD.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path("/data/kelsey/code/agent/structllm_v2")
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_peptide_metrics  # noqa: E402


DEFAULT_POCKET_DIR = Path(
    "/data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output"
)
DEFAULT_AGENT_DIR = Path("/data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent")
DEFAULT_CYCLIC_PEPDB = Path("/data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pepdb")
DEFAULT_OUT_DIR = Path(
    "/data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/"
    "analysis_cyclic_pocket_vs_agent"
)


def round_to_int(text: str) -> int:
    m = re.search(r"round0*([0-9]+)", text)
    return int(m.group(1)) if m else -1


def sample_to_seed_sample(sample: str) -> tuple[int | None, int | None]:
    m = re.search(r"seed[-_]([0-9]+).*sample[-_]([0-9]+)", sample)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def load_case_info(pepdb_dir: Path) -> dict[str, dict[str, Any]]:
    cases = {}
    for job_info in sorted(pepdb_dir.glob("*/job_info.json")):
        raw = json.loads(job_info.read_text())
        case = job_info.parent.name
        gt = job_info.parent / "complex_fixed.pdb"
        if not gt.exists():
            gt = job_info.parent / "complex.pdb"
        protein_chains = str(raw.get("protein_chains") or "A").replace(",", ":")
        peptide_chains = str(raw.get("peptide_chains") or case.split("_")[-1]).replace(",", ":")
        cases[case] = {
            "case": case,
            "gt_path": str(gt),
            "gt_protein_chain": protein_chains,
            "gt_peptide_chain": peptide_chains,
            "pred_protein_chain": "A",
            "pred_peptide_chain": "B",
            "is_cyclic": bool(raw.get("is_cyclic", True)),
        }
    return cases


def discover_pocket_models(pocket_dir: Path) -> pd.DataFrame:
    rows = []
    for cif in sorted(pocket_dir.glob("*/seed_*/predictions/*_sample_*.cif")):
        rel = cif.relative_to(pocket_dir).parts
        if len(rel) < 4:
            continue
        case = rel[0]
        seed_text = rel[1]
        sample_match = re.search(r"_sample_([0-9]+)\.cif$", cif.name)
        seed_match = re.search(r"seed_([0-9]+)", seed_text)
        rows.append(
            {
                "method": "Protenix-pocket",
                "case": case,
                "round": np.nan,
                "round_name": "",
                "tag": "pocket",
                "job_name": case,
                "sample_dir": f"{seed_text}_sample_{sample_match.group(1) if sample_match else ''}",
                "seed": int(seed_match.group(1)) if seed_match else np.nan,
                "sample_index": int(sample_match.group(1)) if sample_match else np.nan,
                "cif": str(cif),
            }
        )
    return pd.DataFrame(rows)


def discover_agent_models(agent_dir: Path) -> pd.DataFrame:
    rows = []
    for cif in sorted(agent_dir.glob("*/round*/*/*/seed-*_sample-*/model.cif")):
        rel = cif.relative_to(agent_dir).parts
        if len(rel) < 6:
            continue
        case, round_name, tag, job_name, sample_dir = rel[:5]
        seed, sample_index = sample_to_seed_sample(sample_dir)
        rows.append(
            {
                "method": "Agent",
                "case": case,
                "round": round_to_int(round_name),
                "round_name": round_name,
                "tag": tag,
                "job_name": job_name,
                "sample_dir": sample_dir,
                "seed": seed if seed is not None else np.nan,
                "sample_index": sample_index if sample_index is not None else np.nan,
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
    for idx, row in models.iterrows():
        rec = row.to_dict()
        info = cases.get(row["case"])
        metrics = dict(metric_nan)
        error = ""
        if info is None:
            error = "missing_cyclic_pepdb_case"
        elif not Path(info["gt_path"]).exists():
            error = "missing_gt_complex"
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
            rec["gt_path"] = info["gt_path"]
            rec["gt_protein_chain"] = info["gt_protein_chain"]
            rec["gt_peptide_chain"] = info["gt_peptide_chain"]
        rows.append(rec)
        if (idx + 1) % 250 == 0 or (idx + 1) == total:
            print(f"[metrics] {idx + 1}/{total}", flush=True)
    out = pd.DataFrame(rows)
    out["peptide_rmsd"] = out["LRMSD"]
    out["protein_rmsd"] = out["superpose_rmsd"]
    return out


def summarize_by_case(samples: pd.DataFrame) -> pd.DataFrame:
    valid = samples.dropna(subset=["DockQ_like"]).copy()
    if valid.empty:
        return pd.DataFrame()
    best_idx = valid.groupby(["case", "method"])["DockQ_like"].idxmax()
    best = valid.loc[best_idx].copy()
    summary = (
        valid.groupby(["case", "method"], as_index=False)
        .agg(
            n_samples=("DockQ_like", "size"),
            dockq_mean=("DockQ_like", "mean"),
            dockq_median=("DockQ_like", "median"),
            dockq_best=("DockQ_like", "max"),
            peptide_rmsd_best_min=("peptide_rmsd", "min"),
            peptide_rmsd_mean=("peptide_rmsd", "mean"),
            protein_rmsd_best_min=("protein_rmsd", "min"),
            protein_rmsd_mean=("protein_rmsd", "mean"),
            fnat_best=("Fnat", "max"),
            irmsd_min=("iRMSD", "min"),
        )
    )
    best_keep = best[
        [
            "case",
            "method",
            "round",
            "round_name",
            "tag",
            "sample_dir",
            "seed",
            "sample_index",
            "cif",
            "DockQ_like",
            "peptide_rmsd",
            "protein_rmsd",
            "LRMSD_backbone",
            "iRMSD",
            "Fnat",
        ]
    ].rename(
        columns={
            "round": "best_round",
            "round_name": "best_round_name",
            "tag": "best_tag",
            "sample_dir": "best_sample_dir",
            "seed": "best_seed",
            "sample_index": "best_sample_index",
            "cif": "best_cif",
            "DockQ_like": "best_sample_dockq",
            "peptide_rmsd": "best_sample_peptide_rmsd",
            "protein_rmsd": "best_sample_protein_rmsd",
            "LRMSD_backbone": "best_sample_peptide_bb_rmsd",
            "iRMSD": "best_sample_irmsd",
            "Fnat": "best_sample_fnat",
        }
    )
    return summary.merge(best_keep, on=["case", "method"], how="left")


def paired_table(case_summary: pd.DataFrame) -> pd.DataFrame:
    if case_summary.empty:
        return pd.DataFrame()
    fields = [
        "n_samples",
        "dockq_best",
        "dockq_mean",
        "dockq_median",
        "best_sample_peptide_rmsd",
        "best_sample_protein_rmsd",
        "best_sample_irmsd",
        "best_sample_fnat",
        "best_tag",
        "best_sample_dir",
        "best_cif",
    ]
    wide = case_summary.pivot(index="case", columns="method", values=fields)
    wide.columns = [f"{method}_{field}" for field, method in wide.columns]
    wide = wide.reset_index()
    if {"Agent_dockq_best", "Protenix-pocket_dockq_best"}.issubset(wide.columns):
        wide["delta_dockq_agent_minus_pocket"] = (
            wide["Agent_dockq_best"] - wide["Protenix-pocket_dockq_best"]
        )
        wide["delta_peptide_rmsd_agent_minus_pocket"] = (
            wide["Agent_best_sample_peptide_rmsd"] - wide["Protenix-pocket_best_sample_peptide_rmsd"]
        )
        wide["delta_protein_rmsd_agent_minus_pocket"] = (
            wide["Agent_best_sample_protein_rmsd"] - wide["Protenix-pocket_best_sample_protein_rmsd"]
        )
    return wide


def write_report(samples: pd.DataFrame, case_summary: pd.DataFrame, paired: pd.DataFrame, out_dir: Path) -> None:
    valid = samples.dropna(subset=["DockQ_like"])
    lines = [
        "# Cyclic Protenix Pocket vs Agent Comparison",
        "",
        "Metric note: DockQ_like, peptide_rmsd/LRMSD, iRMSD, Fnat, and protein_rmsd/superpose_rmsd were computed with `analysis.metrics.compute_peptide_metrics` using receptor superposition against `benchmark/cyclic/pepdb/*/complex_fixed.pdb`.",
        "",
        "## Coverage",
        "",
    ]
    for method, grp in samples.groupby("method"):
        valid_grp = grp.dropna(subset=["DockQ_like"])
        lines.append(
            f"- {method}: {len(valid_grp)}/{len(grp)} samples with metrics, "
            f"{valid_grp['case'].nunique()} cases."
        )
    common = paired.dropna(subset=["Agent_dockq_best", "Protenix-pocket_dockq_best"])
    lines += ["", "## Best-Per-Case Summary", ""]
    if not common.empty:
        lines.append(f"- Paired cases: {len(common)}")
        for method in ["Protenix-pocket", "Agent"]:
            col = f"{method}_dockq_best"
            pep = f"{method}_best_sample_peptide_rmsd"
            prot = f"{method}_best_sample_protein_rmsd"
            lines.append(
                f"- {method}: best DockQ-like mean={common[col].mean():.4f}, "
                f"median={common[col].median():.4f}; peptide RMSD mean={common[pep].mean():.2f} A, "
                f"median={common[pep].median():.2f} A; protein RMSD mean={common[prot].mean():.2f} A, "
                f"median={common[prot].median():.2f} A."
            )
        lines.append(
            f"- Agent - Protenix-pocket delta: DockQ mean={common['delta_dockq_agent_minus_pocket'].mean():+.4f}, "
            f"median={common['delta_dockq_agent_minus_pocket'].median():+.4f}; "
            f"peptide RMSD mean={common['delta_peptide_rmsd_agent_minus_pocket'].mean():+.2f} A; "
            f"protein RMSD mean={common['delta_protein_rmsd_agent_minus_pocket'].mean():+.2f} A."
        )
        lines.append(
            f"- Cases where Agent has higher best DockQ-like: "
            f"{int((common['delta_dockq_agent_minus_pocket'] > 0).sum())}/{len(common)}."
        )
        top = common.sort_values("delta_dockq_agent_minus_pocket", ascending=False).head(10)
        bottom = common.sort_values("delta_dockq_agent_minus_pocket", ascending=True).head(10)
        lines += ["", "### Largest Agent Gains", ""]
        lines.append(format_markdown_table(top[["case", "Protenix-pocket_dockq_best", "Agent_dockq_best", "delta_dockq_agent_minus_pocket"]]))
        lines += ["", "### Largest Agent Losses", ""]
        lines.append(format_markdown_table(bottom[["case", "Protenix-pocket_dockq_best", "Agent_dockq_best", "delta_dockq_agent_minus_pocket"]]))
    else:
        lines.append("- No paired cases with metrics were found.")

    errors = samples[samples["error"].fillna("").ne("")]
    if not errors.empty:
        lines += ["", "## Metric Failures", ""]
        lines.append(format_markdown_table(errors.groupby(["method", "error"], dropna=False).size().reset_index(name="n")))

    out_dir.joinpath("summary.md").write_text("\n".join(lines) + "\n")


def format_markdown_table(df: pd.DataFrame) -> str:
    """Small dependency-free markdown table formatter."""
    if df.empty:
        return "(empty)"

    def fmt(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.5g}"
        return str(value)

    headers = [str(c) for c in df.columns]
    rows = [[fmt(v) for v in row] for row in df.to_numpy()]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    lines = [
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pocket-dir", type=Path, default=DEFAULT_POCKET_DIR)
    parser.add_argument("--agent-dir", type=Path, default=DEFAULT_AGENT_DIR)
    parser.add_argument("--cyclic-pepdb", type=Path, default=DEFAULT_CYCLIC_PEPDB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--common-cases-only", action="store_true")
    parser.add_argument("--from-sample-metrics", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.from_sample_metrics:
        metrics = pd.read_csv(args.from_sample_metrics)
    else:
        cases = load_case_info(args.cyclic_pepdb)
        pocket = discover_pocket_models(args.pocket_dir)
        agent = discover_agent_models(args.agent_dir)
        if args.common_cases_only:
            common_cases = set(pocket["case"]) & set(agent["case"])
            pocket = pocket[pocket["case"].isin(common_cases)].copy()
            agent = agent[agent["case"].isin(common_cases)].copy()
        models = pd.concat([pocket, agent], ignore_index=True)
        print(
            f"Discovered {len(pocket)} Protenix-pocket samples and {len(agent)} Agent samples "
            f"across {models['case'].nunique()} cases."
        )
        metrics = compute_metrics(models, cases)
        metrics.to_csv(args.out_dir / "sample_metrics.csv", index=False, float_format="%.5f")
    summary = summarize_by_case(metrics)
    summary.to_csv(args.out_dir / "case_method_summary.csv", index=False, float_format="%.5f")
    paired = paired_table(summary)
    paired.to_csv(args.out_dir / "paired_case_comparison.csv", index=False, float_format="%.5f")
    write_report(metrics, summary, paired, args.out_dir)
    print(f"Wrote outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
