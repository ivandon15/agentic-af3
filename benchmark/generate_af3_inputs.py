"""
Generate AlphaFold3 input JSONs for the PepPC benchmark dataset.

For each case in benchmark/linear/pepdb/:
  - Protein chains: use unpairedMsaPath / pairedMsaPath + templates from pkl
  - Peptide chains: inline MSA (sequence only), no template search
  - Non-standard AAs (marked as '?' in sequence): replaced with 'X', added as modifications
"""

import argparse
import hashlib
import json
import os
import pickle


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PEPDB = os.path.join(SCRIPT_DIR, "linear", "pepdb")
DEFAULT_MSA_BASE = os.path.join(SCRIPT_DIR, "linear", "prot_msa", "msa_path")
DEFAULT_OUTPUT = os.path.join(SCRIPT_DIR, "linear", "pure_af3_epi", "input")


def seq_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def load_templates(hash_dir: str) -> list:
    """Load templates from pkl and convert to AF3 JSON format."""
    pkl_path = os.path.join(hash_dir, "templates.pkl")
    if not os.path.exists(pkl_path):
        return []
    with open(pkl_path, "rb") as f:
        templates = pickle.load(f)
    result = []
    for t in templates:
        result.append({
            "mmcif": t["mmcif"],
            "queryIndices": t["queryIndices"],
            "templateIndices": t["templateIndices"],
        })
    return result


def build_protein_entry(chain_id: str, info: dict, msa_base: str) -> dict:
    """Build an AF3 protein entry with MSA paths and templates."""
    raw_seq = info["sequence"]
    clean_seq = raw_seq.replace("?", "X")

    h = seq_hash(clean_seq)
    hash_dir = os.path.join(msa_base, h)

    if not os.path.exists(hash_dir):
        print(f"  WARNING: MSA not found for chain {chain_id} (hash {h[:16]}...), falling back to inline MSA")
        entry = {
            "id": chain_id,
            "sequence": clean_seq,
            "unpairedMsa": f"\n{clean_seq}",
            "pairedMsa": f"\n{clean_seq}",
            "templates": [],
            "modifications": [],
        }
    else:
        unpaired_path = os.path.join(hash_dir, "unpairedMsa.a3m")
        paired_path = os.path.join(hash_dir, "pairedMsa.a3m")
        templates = load_templates(hash_dir)
        entry = {
            "id": chain_id,
            "sequence": clean_seq,
            "unpairedMsaPath": unpaired_path,
            "pairedMsaPath": paired_path,
            "templates": templates,
            "modifications": [],
        }

    return entry


def build_peptide_entry(chain_id: str, info: dict) -> dict:
    """Build an AF3 protein entry for a peptide: inline MSA, no templates."""
    raw_seq = info["sequence"]
    clean_seq = raw_seq.replace("?", "X")

    modifications = []
    if info.get("has_ncaa") and info.get("positions"):
        for pos, ptm_type in zip(info["positions"], info["types"]):
            modifications.append({
                "ptmType": ptm_type,
                "ptmPosition": pos,
            })

    entry = {
        "id": chain_id,
        "sequence": clean_seq,
        # Minimal MSA: just the query sequence (skip MSA search for peptides)
        "unpairedMsa": f"\n{clean_seq}",
        "pairedMsa": f"\n{clean_seq}",
        "templates": [],
        "modifications": modifications,
    }
    return entry


def generate_json(case_dir: str, output_dir: str, msa_base: str) -> None:
    job_info_path = os.path.join(case_dir, "job_info.json")
    if not os.path.exists(job_info_path):
        print(f"  SKIP: no job_info.json in {case_dir}")
        return

    with open(job_info_path) as f:
        job_info = json.load(f)

    job_name = job_info["job_name"]
    protein_chains = job_info["protein_chains"].split(":")
    peptide_chains = list(job_info["peptide_chains"])

    sequences = []

    for chain_id in protein_chains:
        if chain_id not in job_info:
            print(f"  WARNING: chain {chain_id} not found in job_info for {job_name}")
            continue
        entry = build_protein_entry(chain_id, job_info[chain_id], msa_base)
        sequences.append({"protein": entry})

    for chain_id in peptide_chains:
        if chain_id not in job_info:
            print(f"  WARNING: peptide chain {chain_id} not found in job_info for {job_name}")
            continue
        entry = build_peptide_entry(chain_id, job_info[chain_id])
        sequences.append({"protein": entry})

    # Rename chain IDs sequentially (A, B, C, ...) so receptor chains come
    # first and the peptide is always last, matching the asym_id convention
    # used in case.json (pep_asym_id = len(sequences)).
    LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, seq in enumerate(sequences):
        seq_type = list(seq.keys())[0]
        seq[seq_type]["id"] = LETTERS[i]

    af3_input = {
        "name": job_name,
        "sequences": sequences,
        "modelSeeds": [42],
        "dialect": "alphafold3",
        "version": 1,
    }

    out_path = os.path.join(output_dir, f"{job_name}.json")
    with open(out_path, "w") as f:
        json.dump(af3_input, f, indent=2)

    print(f"  OK: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate AF3 input JSONs for PepPC benchmark cases."
    )
    parser.add_argument(
        "--pepdb", default=DEFAULT_PEPDB,
        help=f"Path to pepdb directory (default: {DEFAULT_PEPDB})"
    )
    parser.add_argument(
        "--msa-path", default=DEFAULT_MSA_BASE,
        help=f"Path to MSA hash directory (default: {DEFAULT_MSA_BASE})"
    )
    parser.add_argument(
        "--output", "-o", default=DEFAULT_OUTPUT,
        help=f"Output directory for generated JSON files (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--cases", nargs="*",
        help="Specific case names to process (e.g. 8sbl_C). Default: all cases."
    )
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.cases:
        case_names = args.cases
    else:
        case_names = sorted(os.listdir(args.pepdb))

    print(f"Processing {len(case_names)} cases -> {args.output}")
    for case_name in case_names:
        case_dir = os.path.join(args.pepdb, case_name)
        if not os.path.isdir(case_dir):
            continue
        print(f"[{case_name}]")
        generate_json(case_dir, args.output, args.msa_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
