"""
analysis/compute_dockq.py — Batch DockQ-like evaluation against GT structures.

Usage:
    python -m analysis.compute_dockq --case 7yv1 --runs_dir /path/to/runs/7yv1
    python -m analysis.compute_dockq --case 3m17 --runs_dir /path/to/runs/3m17
    python -m analysis.compute_dockq --case 7yv1  # uses structllm v1 runs dir as fallback

Requires:
    cases/{case_id}/gt.cif       — ground truth structure
    cases/{case_id}/case.json    — chain mapping (gt_protein_chain, gt_peptide_chain)

Output:
    {runs_dir}/dockq_results.csv
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.metrics import compute_peptide_metrics
from cases.schema import load_case


def _asym_to_chain(asym_id: int) -> str:
    return chr(64 + asym_id)


def run_case(case_id: str, runs_dir: Path) -> pd.DataFrame:
    case = load_case(f"cases/{case_id}")

    if not case.gt_cif or not Path(case.gt_cif).exists():
        raise FileNotFoundError(
            f"GT CIF not found for '{case_id}'. "
            f"Expected: cases/{case_id}/gt.cif"
        )

    pred_prot_chain = ":".join(_asym_to_chain(i) for i in case.epi_asym_ids)  # all receptor chains in predictions
    pred_pep_chain  = _asym_to_chain(case.pep_asym_id)   # peptide chain in predictions

    cifs = sorted(glob.glob(str(runs_dir / "**/seed-*_sample-*/model.cif"), recursive=True))
    print(f"[{case_id}] GT:    {case.gt_cif}")
    print(f"[{case_id}] Found: {len(cifs)} model.cif files")
    print(f"[{case_id}] Pred chains — receptor: {pred_prot_chain}, peptide: {pred_pep_chain}")
    print(f"[{case_id}] GT chains   — receptor: {case.gt_protein_chain}, peptide: {case.gt_peptide_chain}")

    rows = []
    for i, cif in enumerate(cifs):
        p = Path(cif)
        parts = p.parts
        try:
            round_idx = next(j for j, x in enumerate(parts) if x.startswith("round"))
            round_name = parts[round_idx]
            tag        = parts[round_idx + 1]
        except StopIteration:
            round_name, tag = "?", "?"
        sample = p.parent.name

        try:
            m = compute_peptide_metrics(
                pred_path=cif,
                gt_path=case.gt_cif,
                protein_chain=pred_prot_chain,
                peptide_chain=pred_pep_chain,
                gt_protein_chain=case.gt_protein_chain,
                gt_peptide_chain=case.gt_peptide_chain,
            )
        except Exception as e:
            print(f"  ERROR {p.parent.name}: {e}")
            m = {"LRMSD": None, "LRMSD_backbone": None, "iRMSD": None,
                 "Fnat": None, "DockQ_like": None, "superpose_rmsd": None,
                 "n_matched_atoms": 0}

        rows.append({
            "case": case_id, "round": round_name, "tag": tag,
            "sample": sample, "cif": str(cif), **m,
        })

        if (i + 1) % 50 == 0:
            print(f"  [{case_id}] {i+1}/{len(cifs)} done...")

    df = pd.DataFrame(rows)
    out = runs_dir / "dockq_results.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"[{case_id}] Saved → {out}")

    valid = df.dropna(subset=["DockQ_like"])
    if not valid.empty:
        print(f"\n[{case_id}] n={len(valid)}  "
              f"DockQ_like mean={valid['DockQ_like'].mean():.4f}  "
              f"max={valid['DockQ_like'].max():.4f}  "
              f"LRMSD min={valid['LRMSD'].min():.2f}Å")
        top5 = valid.nlargest(5, "DockQ_like")[
            ["round", "tag", "sample", "DockQ_like", "LRMSD", "iRMSD", "Fnat"]
        ]
        print(f"  Top-5:\n{top5.to_string(index=False)}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, help="Case ID (e.g. 7yv1, 3m17)")
    p.add_argument("--runs_dir", default=None,
                   help="Directory containing round*/tag*/seed-*/sample-*/model.cif. "
                        "Defaults to /data/kelsey/code/agent/structllm/runs/{case}")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir) if args.runs_dir else \
        Path(f"/data/kelsey/code/agent/structllm/runs/{args.case}")

    if not runs_dir.exists():
        print(f"Error: runs_dir not found: {runs_dir}")
        sys.exit(1)

    run_case(args.case, runs_dir)
