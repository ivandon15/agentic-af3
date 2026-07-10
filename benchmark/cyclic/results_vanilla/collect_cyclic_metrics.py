"""
Collect cyclic benchmark metrics from AF3 output directories.

This uses the original per-case ``gt_cif`` recorded in benchmark/cyclic/cases,
not the processed pepdb/complex*.pdb files.  The output CSVs follow the column
schema used by benchmark/linear/results_vanilla plotting scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from analysis.metrics import compute_peptide_metrics

CYCLIC_ROOT = ROOT / "benchmark" / "cyclic"
CASES_DIR = CYCLIC_ROOT / "cases"
DEFAULT_OUTPUT_DIR = CYCLIC_ROOT / "pure_af3_epi" / "output_d5_tmin3"
RESULTS_DIR = CYCLIC_ROOT / "results_vanilla"


def asym_to_chain(asym_id: int) -> str:
    return chr(64 + int(asym_id))


def parse_sample_name(name: str) -> tuple[int | None, int | None]:
    # Expected: seed-3_sample-4
    try:
        seed_part, sample_part = name.split("_", 1)
        return int(seed_part.replace("seed-", "")), int(sample_part.replace("sample-", ""))
    except Exception:
        return None, None


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def method_inner_dir(case_dir: Path, case_id: str) -> Path | None:
    target = case_id.lower()
    direct = case_dir / target
    if direct.is_dir():
        return direct
    dirs = [d for d in case_dir.iterdir() if d.is_dir() and d.name not in {"logs", "vanilla"}]
    return dirs[0] if dirs else None


def vanilla_inner_dir(case_dir: Path, case_id: str) -> Path | None:
    vdir = case_dir / "vanilla"
    if not vdir.is_dir():
        return None
    target = case_id.lower()
    direct = vdir / target
    if direct.is_dir():
        return direct
    dirs = [d for d in vdir.iterdir() if d.is_dir()]
    return dirs[0] if dirs else None


def collect_one_sample(
    case_id: str,
    sample_dir: Path,
    cfg: dict,
    method: str,
) -> dict:
    seed_id, sample_id = parse_sample_name(sample_dir.name)
    summary = load_json(sample_dir / "summary_confidences.json")
    cif = sample_dir / "model.cif"

    row = {
        "job_id": case_id,
        "seed_id": seed_id,
        "sample_id": sample_id,
        "ptm": summary.get("ptm"),
        "iptm": summary.get("iptm"),
        "ranking_score": summary.get("ranking_score"),
        "has_clash": summary.get("has_clash"),
        "fraction_disordered": summary.get("fraction_disordered"),
        "method": method,
        "sample_dir": str(sample_dir),
        "model_cif": str(cif),
        "error": "",
    }

    if not cif.exists():
        row["error"] = "missing model.cif"
        return add_nan_metrics(row)

    try:
        metrics = compute_peptide_metrics(
            pred_path=cif,
            gt_path=cfg["gt_cif"],
            protein_chain=":".join(asym_to_chain(i) for i in cfg["rec_chains"]),
            peptide_chain=asym_to_chain(cfg["pep_asym_id"]),
            gt_protein_chain=cfg.get("gt_protein_chain"),
            gt_peptide_chain=cfg.get("gt_peptide_chain"),
        )
        row.update({
            "peptide_aligned_rmsd": metrics.get("LRMSD"),
            "peptide_rmsd": metrics.get("LRMSD_backbone"),
            "protein_rmsd": metrics.get("superpose_rmsd"),
            "DockQ": metrics.get("DockQ_like"),
            "F1": metrics.get("Fnat"),
            "iRMSD": metrics.get("iRMSD"),
            "LRMSD": metrics.get("LRMSD"),
            "fnat": metrics.get("Fnat"),
            "clashes": row.get("has_clash"),
            "n_matched_atoms": metrics.get("n_matched_atoms"),
        })
    except Exception as exc:
        row["error"] = repr(exc)
        row = add_nan_metrics(row)
    return row


def add_nan_metrics(row: dict) -> dict:
    for key in [
        "peptide_aligned_rmsd", "peptide_rmsd", "protein_rmsd",
        "DockQ", "F1", "iRMSD", "LRMSD", "fnat", "clashes",
        "n_matched_atoms",
    ]:
        row.setdefault(key, pd.NA)
    return row


def iter_jobs(method: str, output_dir: Path, max_seed: int | None = None) -> list[tuple[str, str, str, str]]:
    jobs = []
    for case_json in sorted(CASES_DIR.glob("*/case.json")):
        cfg = load_json(case_json)
        case_id = cfg["case_id"]
        gt_cif = Path(cfg.get("gt_cif", ""))
        case_out = output_dir / case_id
        if not case_out.is_dir() or not gt_cif.exists():
            continue

        inner = vanilla_inner_dir(case_out, case_id) if method == "vanilla" else method_inner_dir(case_out, case_id)
        if inner is None:
            continue

        for sample_dir in sorted(inner.glob("seed-*_sample-*")):
            seed_id, _ = parse_sample_name(sample_dir.name)
            if max_seed is not None and seed_id is not None and seed_id > max_seed:
                continue
            jobs.append((case_id, str(sample_dir), str(case_json), method))
    return jobs


def collect_job(job: tuple[str, str, str, str]) -> dict:
    case_id, sample_dir, case_json, method = job
    cfg = load_json(Path(case_json))
    return collect_one_sample(case_id, Path(sample_dir), cfg, method)


def collect(method: str, output_dir: Path, max_seed: int | None = None, workers: int = 16) -> pd.DataFrame:
    jobs = iter_jobs(method, output_dir, max_seed=max_seed)
    print(f"Collecting {method}: {len(jobs)} samples")
    if not jobs:
        return pd.DataFrame()
    with Pool(processes=workers) as pool:
        rows = pool.map(collect_job, jobs)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-seed", type=int, default=3)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    for method, out_name in [
        ("vanilla", "vanilla_metrics.csv"),
        ("epi", "d5_tmin3_metrics.csv"),
    ]:
        df = collect(method, args.output_dir, max_seed=args.max_seed, workers=args.workers)
        out = args.results_dir / out_name
        df.to_csv(out, index=False)
        n_valid = df["DockQ"].notna().sum() if "DockQ" in df else 0
        n_cases = df["job_id"].nunique() if "job_id" in df else 0
        print(f"Saved {out}  rows={len(df)}  cases={n_cases}  valid DockQ={n_valid}")
        if "error" in df and df["error"].astype(bool).any():
            err = df[df["error"].astype(bool)]["error"].value_counts().head(5)
            print(err.to_string())


if __name__ == "__main__":
    main()
