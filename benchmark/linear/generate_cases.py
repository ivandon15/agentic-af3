"""
Generate case.json files for each benchmark case in pure_af3_epi/input/,
using pocket residues from pepdb/*/job_info.json.

Output: benchmark/linear/cases/{case_id}/case.json
"""

import json
import os
import sys

INPUT_DIR = os.path.join(os.path.dirname(__file__), "pure_af3_epi", "input")
PEPDB_DIR = os.path.join(os.path.dirname(__file__), "pepdb")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "pure_af3_epi", "case")

# Standard fields shared across all cases (from 7wmc reference)
SCORING_DEFAULTS = {
    "clash_cutoff_aa": 2.5,
    "max_clash_frac": 0.3,
    "clash_atoms_per_res": 3,
    "com_filter_factor": 1.2,
    "crit_lambda": 0.5,
    "must_contact": []
}

PARAM_SPACE_DEFAULTS = {
    "AF3_EPITOPE_ETA": {"default": 20.0, "min": 10.0, "max": 40.0, "type": "float"},
    "AF3_EPITOPE_D_APPROACH": {"default": 10.0, "min": 5.0, "max": 20.0, "type": "float"},
    "AF3_EPITOPE_WHS": {"default": 10.0, "min": 2.0, "max": 20.0, "type": "float"},
    "AF3_EPITOPE_MARGIN": {"default": 0.0, "min": -10.0, "max": 0.0, "type": "float"},
    "AF3_EPITOPE_RCLASH": {"default": 2.5, "min": 2.0, "max": 3.5, "type": "float"},
    "AF3_EPITOPE_WCLASH": {"default": 80.0, "min": 20.0, "max": 200.0, "type": "float"},
    "AF3_EPITOPE_CLASH_TMIN": {"default": 40.0, "min": 5.0, "max": 80.0, "type": "float"},
    "AF3_EPITOPE_TMIN": {"default": 20.0, "min": 1.0, "max": 40.0, "type": "float"},
    "num_diffusion_steps": {"default": 400, "min": 200, "max": 600, "type": "int"},
}

BASELINE_DEFAULTS = {
    "rank_score": 0.0,
    "params": {
        "AF3_EPITOPE_ETA": 20.0,
        "AF3_EPITOPE_D_APPROACH": 10.0,
        "AF3_EPITOPE_WHS": 10.0,
        "AF3_EPITOPE_MARGIN": 0.0,
        "AF3_EPITOPE_RCLASH": 2.5,
        "AF3_EPITOPE_WCLASH": 80.0,
        "AF3_EPITOPE_CLASH_TMIN": 40.0,
        "AF3_EPITOPE_TMIN": 20.0,
        "num_diffusion_steps": 400,
    }
}


def build_case(case_name: str) -> dict:
    input_json_path = os.path.join(INPUT_DIR, f"{case_name}.json")
    job_info_path = os.path.join(PEPDB_DIR, case_name, "job_info.json")
    gt_cif_path = os.path.join(PEPDB_DIR, case_name, f"{case_name.split('_')[0]}.cif")

    if not os.path.exists(input_json_path):
        raise FileNotFoundError(f"Input JSON not found: {input_json_path}")
    if not os.path.exists(job_info_path):
        raise FileNotFoundError(f"job_info.json not found: {job_info_path}")
    if not os.path.exists(gt_cif_path):
        raise FileNotFoundError(f"gt.cif not found: {gt_cif_path}")

    with open(input_json_path) as f:
        input_data = json.load(f)
    with open(job_info_path) as f:
        job_info = json.load(f)

    # After reordering, receptor chains come first and peptide is last.
    # Asym IDs are 1-based positional indices.
    n = len(input_data["sequences"])
    pep_asym_id = n
    rec_asym_ids = list(range(1, n))  # all but last

    peptide_chain = job_info["peptide_chains"]   # original crystal chain letter for GT
    protein_chains_str = job_info["protein_chains"]  # original crystal chain letters for GT

    # Build mapping from original crystal chain letter → new asym_id.
    # protein_chains order matches the original input JSON order (receptors first),
    # peptide is last after reordering.
    protein_chains = protein_chains_str.split(":")
    orig_to_asym = {ch: i + 1 for i, ch in enumerate(protein_chains)}
    orig_to_asym[peptide_chain] = len(protein_chains) + 1

    # epitope residues: [[chain_asym_id, res_num], ...]
    epitope_residues = []
    for res in job_info.get("pocket_residues", []):
        chain, resnum = res.split(":")
        asym_id = orig_to_asym[chain]
        epitope_residues.append([asym_id, int(resnum)])

    case = {
        "case_id": case_name.split("_")[0].upper(),
        "pep_asym_id": pep_asym_id,
        "epi_asym_ids": rec_asym_ids,
        "rec_chains": rec_asym_ids,
        "epitope_residues": epitope_residues,
        "sar_weights": {},
        "scoring": SCORING_DEFAULTS,
        "af3_json": os.path.join(INPUT_DIR, f"{case_name}.json"),
        "af3_path": "/data/kelsey/code/alphafold3-epitope/run_alphafold.py",
        "af3_env": "localaf3",
        "param_space": PARAM_SPACE_DEFAULTS,
        "baseline": BASELINE_DEFAULTS,
        "n_seeds_per_round": 20,
        "n_samples_per_seed": 5,
        "uaa_fraction": 0.0,
        "gt_cif": gt_cif_path,
        "gt_protein_chain": protein_chains_str,
        "gt_peptide_chain": peptide_chain,
    }

    # Preserve rg and epi_sasa if already computed in existing case.json
    existing_path = os.path.join(OUTPUT_DIR, case_name, "case.json")
    if os.path.exists(existing_path):
        with open(existing_path) as f:
            existing = json.load(f)
        for key in ("rg", "epi_sasa"):
            if existing.get(key) is not None:
                case[key] = existing[key]

    return case


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Collect all case names from input dir
    case_names = sorted(
        f[:-5] for f in os.listdir(INPUT_DIR) if f.endswith(".json")
    )

    success, skipped = 0, 0
    for case_name in case_names:
        try:
            case = build_case(case_name)
        except FileNotFoundError as e:
            print(f"[SKIP] {case_name}: {e}")
            skipped += 1
            continue

        out_dir = os.path.join(OUTPUT_DIR, case_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "case.json")
        with open(out_path, "w") as f:
            json.dump(case, f, indent=2)
        success += 1

    print(f"Done: {success} generated, {skipped} skipped.")


if __name__ == "__main__":
    main()
