"""
For each job:
1. Find protein residues within 5Å of any peptide atom (KDTree accelerated)
2. Align structural sequence to CIF sequence via pairwise alignment
3. Map structural residue positions to 1-based sequence positions
4. Add `pocket_residues` list (format: "chain:seq_pos") to job_info.json

Uses multiprocessing for speed.
"""
from pathlib import Path
from loguru import logger
import pandas as pd
import json
import traceback
import sys
from multiprocessing import Pool, cpu_count

import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser
from Bio import Align

logger.remove()
logger.add(sys.stdout, level="INFO")

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def get_struct_residues(chain):
    """Return (seq_str, [residue, ...]) for standard residues only."""
    residues, seq = [], []
    for res in chain:
        if res.id[0] != " ":
            continue
        seq.append(AA3TO1.get(res.resname, "X"))
        residues.append(res)
    return "".join(seq), residues


def align_struct_to_ref(struct_seq, ref_seq):
    """Return dict {struct_0idx: ref_0idx} via global pairwise alignment."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    best = next(iter(aligner.align(ref_seq, struct_seq)))
    ref_ranges, struct_ranges = best.aligned
    mapping = {}
    for (r0, r1), (s0, s1) in zip(ref_ranges, struct_ranges):
        for offset in range(r1 - r0):
            mapping[s0 + offset] = r0 + offset
    return mapping


def process_job(args):
    job_dir, job_name, peptide_chains, protein_chains = args
    job_dir = Path(job_dir)
    complex_path = job_dir / "complex_fixed.pdb"
    info_path = job_dir / "job_info.json"

    if not complex_path.exists() or not info_path.exists():
        logger.warning(f"{job_name}: missing files, skipping")
        return job_name, False

    job_info = json.loads(info_path.read_text())
    if "pocket_residues" in job_info:
        return job_name, True

    parser = PDBParser(QUIET=True)
    model = parser.get_structure("s", str(complex_path))[0]

    pep_chain_ids = peptide_chains.split(":")
    prot_chain_ids = protein_chains.split(":")

    # Collect all peptide atom coordinates into a KDTree
    pep_coords = []
    for cid in pep_chain_ids:
        if cid in model:
            for res in model[cid]:
                if res.id[0] != " ":
                    continue
                for atom in res.get_atoms():
                    pep_coords.append(atom.get_coord())

    if not pep_coords:
        logger.warning(f"{job_name}: no peptide atoms found")
        return job_name, False

    pep_tree = cKDTree(np.array(pep_coords))

    pocket_residues = []

    for chain_id in prot_chain_ids:
        if chain_id not in model:
            logger.warning(f"{job_name}: chain {chain_id} not in structure")
            continue

        chain = model[chain_id]
        struct_seq, struct_residues = get_struct_residues(chain)
        ref_seq = job_info.get(chain_id, {}).get("sequence", "")
        if not ref_seq:
            logger.warning(f"{job_name}: no sequence for chain {chain_id}")
            continue

        struct_to_ref = align_struct_to_ref(struct_seq, ref_seq)

        for s_idx, res in enumerate(struct_residues):
            # Get all atom coords for this residue
            coords = np.array([a.get_coord() for a in res.get_atoms()])
            # Query KDTree: any atom within 5Å of any peptide atom?
            dists, _ = pep_tree.query(coords, k=1)
            if dists.min() <= 5.0:
                ref_idx = struct_to_ref.get(s_idx)
                if ref_idx is not None:
                    pocket_residues.append(f"{chain_id}:{ref_idx + 1}")

    job_info["pocket_residues"] = pocket_residues
    info_path.write_text(json.dumps(job_info, indent=2))
    logger.info(f"{job_name}: {len(pocket_residues)} pocket residues")
    return job_name, True


if __name__ == "__main__":
    job_list_path = Path("./job_list.csv")
    target_dir = Path("./pepdb")
    num_workers = min(16, cpu_count())

    df = pd.read_csv(job_list_path)
    args_list = [
        (str(target_dir / row["job_name"]), row["job_name"],
         row["peptide_chains"], row["protein_chains"])
        for _, row in df.iterrows()
    ]

    ok, fail = 0, 0
    with Pool(num_workers) as pool:
        for job_name, result in pool.imap_unordered(process_job, args_list):
            if result:
                ok += 1
            else:
                fail += 1

    logger.info(f"Done: {ok} ok, {fail} failed")
