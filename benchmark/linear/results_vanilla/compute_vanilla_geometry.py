"""
compute_vanilla_geometry.py
Compute com_dist, clash_frac, crit_score for vanilla AF3 samples
(seed 1-3 only, to match epi 15 samples per case).

Output: results_vanilla/vanilla_geometry.csv
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from scoring.metrics import compute_com_dist, compute_clash, compute_rg, compute_sar_contacts
from scoring.score_fn import compute_crit_score

VANILLA_DIR = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/pure_af3_epi/output")
CASES_DIR   = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/cases")
RES_DIR     = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/results_vanilla")

MAX_SEED = 3   # match epi (seed 1-3 = 15 samples)


def _compute_sample(args):
    (case_id, sample_name, cif_path, pep_chain, rec_chains,
     epi_residues, rg, clash_cutoff, clash_atoms, com_factor,
     must_contact, sar_weights, crit_threshold, crit_lambda,
     ca_filter_dist, contact_cutoff, min_rec_atoms) = args
    try:
        com_dist       = compute_com_dist(str(cif_path), pep_chain, epi_residues)
        n_clash, n_pep = compute_clash(str(cif_path), pep_chain, tuple(rec_chains),
                                       cutoff=clash_cutoff, atoms_per_res=clash_atoms)
        clash_frac     = n_clash / n_pep if n_pep > 0 else 1.0
        com_pass       = int(com_dist <= com_factor * rg)
        clash_pass     = int(clash_frac <= 0.3)
        contacts       = compute_sar_contacts(
            str(cif_path), pep_chain, tuple(rec_chains), epi_residues,
            ca_filter_dist=ca_filter_dist,
            contact_cutoff=contact_cutoff,
            min_rec_atoms=min_rec_atoms,
        )
        crit_score = compute_crit_score(contacts, sar_weights,
                                        crit_threshold=crit_threshold,
                                        lam=crit_lambda)
        crit_pass  = int(crit_score >= 0.5)
        return (case_id, sample_name, com_dist, clash_frac,
                crit_score, com_pass, clash_pass, crit_pass)
    except Exception:
        return (case_id, sample_name, float("nan"), float("nan"),
                float("nan"), 0, 0, 0)


def main():
    out_csv = RES_DIR / "vanilla_geometry.csv"
    if out_csv.exists():
        print(f"Already exists: {out_csv}")
        return

    jobs = []
    for case_dir in sorted(VANILLA_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name
        cjson = CASES_DIR / case_id / "case.json"
        if not cjson.exists():
            continue
        cfg = json.loads(cjson.read_text())

        pep_asym   = int(cfg["pep_asym_id"])
        pep_chain  = chr(64 + pep_asym)
        rec_chains = [chr(64 + int(x)) for x in cfg["rec_chains"]]

        raw_epi = cfg.get("epitope_residues", [])
        if raw_epi and isinstance(raw_epi[0], (list, tuple)):
            epi_residues = [[chr(64 + int(e[0])), int(e[1])] for e in raw_epi]
        else:
            epi_chain    = chr(64 + int((cfg.get("epi_asym_ids") or [1])[0]))
            epi_residues = [[epi_chain, int(r)] for r in raw_epi]

        sc             = cfg.get("scoring", {})
        clash_cutoff   = float(sc.get("clash_cutoff_aa", 2.5))
        clash_atoms    = int(sc.get("clash_atoms_per_res", 3))
        com_factor     = float(sc.get("com_filter_factor", 2.0))
        ca_filter_dist = float(sc.get("ca_filter_dist", 5.0))
        contact_cutoff = float(sc.get("contact_cutoff", 4.0))
        min_rec_atoms  = int(sc.get("min_rec_atoms", 3))
        crit_lambda    = float(sc.get("crit_lambda", 5.0))
        must_contact   = [int(r) for r in sc.get("must_contact", [])]
        sar_weights    = {str(r): 3.0 for r in must_contact}
        crit_threshold = 2.3

        # inner dir (lower-case)
        inner_dirs = [d for d in case_dir.iterdir()
                      if d.is_dir() and d.name != "logs"]
        if not inner_dirs:
            continue
        inner = inner_dirs[0]

        # compute rg from first available CIF
        rg = None
        sample_dirs = sorted(d for d in inner.iterdir()
                             if d.is_dir() and d.name.startswith("seed-"))
        for sd in sample_dirs:
            seed_num = int(sd.name.split("_")[0].replace("seed-", ""))
            if seed_num > MAX_SEED:
                continue
            cif = sd / "model.cif"
            if cif.exists():
                try:
                    rg = compute_rg(str(cif), pep_chain)
                    break
                except Exception:
                    pass
        if rg is None:
            continue

        for sd in sample_dirs:
            seed_num = int(sd.name.split("_")[0].replace("seed-", ""))
            if seed_num > MAX_SEED:
                continue
            cif = sd / "model.cif"
            if not cif.exists():
                continue
            jobs.append((case_id, sd.name, cif, pep_chain, rec_chains,
                         epi_residues, rg, clash_cutoff, clash_atoms, com_factor,
                         must_contact, sar_weights, crit_threshold, crit_lambda,
                         ca_filter_dist, contact_cutoff, min_rec_atoms))

    print(f"Computing geometry for {len(jobs)} vanilla samples …")
    with Pool(processes=16) as pool:
        results = pool.map(_compute_sample, jobs)

    df = pd.DataFrame(results, columns=[
        "case_id", "sample", "com_dist", "clash_frac",
        "crit_score", "com_pass", "clash_pass", "crit_pass"])
    df.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
