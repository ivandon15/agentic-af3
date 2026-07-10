"""
Evaluate vanilla AF3 predictions against reference structures in pepdb.

Structure:
  output/<JOB>/vanilla/<job_lower>/seed-*_sample-*/model.cif   <- model
  pepdb/<JOB>/complex_fixed.pdb                                 <- reference
  pepdb/<JOB>/job_info.json                                     <- chain info

Metrics computed:
  - RMSD (peptide_aligned_rmsd, peptide_rmsd, protein_rmsd)
  - DockQ (DockQ, iRMSD, LRMSD, fnat, F1)
  - Confidence (ptm, iptm, ranking_score, has_clash, fraction_disordered)
"""

import os, sys, json, subprocess, warnings
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import numpy as np
import pandas as pd
from Bio import PDB
from Bio.pairwise2 import align
from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select
from Bio.SeqUtils import seq1
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DOCKQ_BIN = "/data/kelsey/miniforge3/envs/dl/bin/DockQ"
OUTPUT_DIR = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/pure_af3_epi/output")
PEPDB_DIR = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/pepdb")
RESULTS_DIR = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/results_vanilla")
DIGITS = 4


# ─────────────────────────── Chain utilities ────────────────────────────────

def extract_aa_sequence(chain) -> Tuple[str, list]:
    """Return (one-letter sequence, list of residue ids) for standard amino acids."""
    aa_dict = {}
    for res in chain.get_residues():
        res_id = res.get_id()
        res_name = res.get_resname()
        if res_name in PDB.Polypeptide.standard_aa_names:
            try:
                aa_dict[res_id] = PDB.Polypeptide.index_to_one(
                    PDB.Polypeptide.three_to_index(res_name)
                )
            except KeyError:
                continue
    return "".join(aa_dict.values()), list(aa_dict.keys())


def sequence_identity(seq1_str: str, seq2_str: str) -> float:
    """Global alignment sequence identity."""
    if not seq1_str or not seq2_str:
        return 0.0
    alignments = align.globalxx(seq1_str, seq2_str)
    if not alignments:
        return 0.0
    aln = alignments[0]
    matches = sum(a == b and a != "-" for a, b in zip(aln[0], aln[1]))
    return matches / max(len(seq1_str), len(seq2_str))


def identify_chains(model_struct, ref_pep_seq: str, ref_prot_seq: str):
    """
    Return (peptide_chain_id, protein_chain_id) in model by sequence matching.
    Uses the chain with highest identity to ref peptide/protein.
    """
    chains = list(model_struct[0].get_chains())
    scores = []
    for chain in chains:
        seq, _ = extract_aa_sequence(chain)
        pep_id = sequence_identity(seq, ref_pep_seq)
        prot_id = sequence_identity(seq, ref_prot_seq)
        scores.append((chain.id, seq, pep_id, prot_id))

    # Pick peptide: highest identity to ref peptide (break ties by closest length)
    pep_chain = max(scores, key=lambda x: (x[2], -abs(len(x[1]) - len(ref_pep_seq))))
    remaining = [s for s in scores if s[0] != pep_chain[0]]
    if not remaining:
        return pep_chain[0], None
    prot_chain = max(remaining, key=lambda x: (x[3], -abs(len(x[1]) - len(ref_prot_seq))))
    return pep_chain[0], prot_chain[0]



def write_two_chain_pdb(struct, pep_chain_id: str, prot_chain_id: str, out_path: Path):
    """
    Write a PDB with chain A=peptide, chain B=protein.
    Builds a fresh structure with only the two desired chains to avoid
    collisions when other chains share the target IDs (A or B).
    """
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Model import Model as PDBModel
    from Bio.PDB.Chain import Chain
    import copy

    src_model = struct[0]
    pep_chain_orig = src_model[pep_chain_id]
    prot_chain_orig = src_model[prot_chain_id]

    new_struct = Structure("out")
    new_model = PDBModel(0)
    new_struct.add(new_model)

    pep_chain_new = copy.deepcopy(pep_chain_orig)
    pep_chain_new.id = "A"
    prot_chain_new = copy.deepcopy(prot_chain_orig)
    prot_chain_new.id = "B"

    # Remove HET/water residues
    for chain in [pep_chain_new, prot_chain_new]:
        to_remove = [r.id for r in chain if r.id[0] != " "]
        for rid in to_remove:
            chain.detach_child(rid)

    new_model.add(pep_chain_new)
    new_model.add(prot_chain_new)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(new_struct)
    io.save(str(out_path))


# ─────────────────────────── Reference pre-processing ───────────────────────

def get_or_create_ref_processed(job_dir: Path, pepdb_dir: Path, job_info: dict) -> Optional[Path]:
    """
    Create pepdb/<JOB>/complex_processed.pdb with chain A=peptide, B=protein.
    Returns path or None on failure.
    """
    out_path = pepdb_dir / job_dir.name / "complex_processed.pdb"
    if out_path.exists():
        return out_path

    ref_pdb = pepdb_dir / job_dir.name / "complex_fixed.pdb"
    if not ref_pdb.exists():
        return None

    pep_chain_id = job_info["peptide_chains"]  # e.g. "C"
    prot_chains = job_info["protein_chains"].split(":")  # e.g. ["A"] or ["A","B","D"]

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("ref", str(ref_pdb))
    model = struct[0]

    if pep_chain_id not in [c.id for c in model.get_chains()]:
        return None
    if prot_chains[0] not in [c.id for c in model.get_chains()]:
        return None

    write_two_chain_pdb(struct, pep_chain_id, prot_chains[0], out_path)
    return out_path


# ─────────────────────────── CIF → processed PDB ────────────────────────────

def get_or_create_model_processed(
    sample_dir: Path,
    ref_pep_seq: str,
    ref_prot_seq: str,
) -> Optional[Path]:
    """
    Convert model.cif → complex_processed.pdb with chain A=peptide, B=protein.
    """
    out_path = sample_dir / "complex_processed.pdb"
    cif_path = sample_dir / "model.cif"

    if not cif_path.exists():
        return None
    if out_path.exists():
        return out_path

    parser = MMCIFParser(QUIET=True)
    try:
        struct = parser.get_structure("model", str(cif_path))
    except Exception:
        return None

    pep_chain_id, prot_chain_id = identify_chains(struct, ref_pep_seq, ref_prot_seq)
    if pep_chain_id is None or prot_chain_id is None:
        return None

    write_two_chain_pdb(struct, pep_chain_id, prot_chain_id, out_path)
    return out_path


# ─────────────────────────── RMSD calculation ───────────────────────────────

def align_sequences_pair(seq1_str, seq2_str):
    # Use penalized alignment so that short peptides align contiguously
    # rather than being scattered across a longer sequence (globalxx has no gap penalty)
    alignments = align.globalms(seq1_str, seq2_str, 2, -1, -0.5, -0.1)
    if not alignments:
        alignments = align.globalxx(seq1_str, seq2_str)
    if not alignments:
        return "", ""
    return alignments[0][0], alignments[0][1]


def find_continuous_matches(aligned_seq1, aligned_seq2, min_continuous=5):
    matches = []
    current_start, current_len = None, 0
    for i, (r1, r2) in enumerate(zip(aligned_seq1, aligned_seq2)):
        if r1 != "-" and r2 != "-" and r1 == r2:
            if current_start is None:
                current_start = i
            current_len += 1
        else:
            if current_len >= min_continuous:
                matches.append((current_start, i - 1))
            current_start, current_len = None, 0
    if current_len >= min_continuous:
        matches.append((current_start, len(aligned_seq1) - 1))
    return matches


def process_chain_pair(chain_ref, chain_model, mode="all", min_continuous=5):
    seq_ref, res_ids_ref = extract_aa_sequence(chain_ref)
    seq_model, res_ids_model = extract_aa_sequence(chain_model)
    aligned_ref, aligned_model = align_sequences_pair(seq_ref, seq_model)

    # For very short peptides, lower the minimum continuous match threshold
    effective_min = min(min_continuous, max(1, len(seq_ref) - 1))

    if mode == "all":
        matches = find_continuous_matches(aligned_ref, aligned_model, effective_min)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not matches:
        raise ValueError("No continuous matching fragment found.")

    residue_map = {}
    for start, end in matches:
        idx_ref, idx_model = 0, 0
        for r1, r2 in zip(aligned_ref[:start], aligned_model[:start]):
            idx_ref += r1 != "-"
            idx_model += r2 != "-"
        for r1, r2 in zip(aligned_ref[start:end+1], aligned_model[start:end+1]):
            if r1 != "-" and r2 != "-":
                residue_map[res_ids_model[idx_model]] = res_ids_ref[idx_ref]
            idx_ref += r1 != "-"
            idx_model += r2 != "-"

    return residue_map


def filter_atoms(chain_ref, chain_model, residue_map, atom_types=None):
    ref_atoms, model_atoms = [], []
    for model_res_id, ref_res_id in residue_map.items():
        if not chain_ref.has_id(ref_res_id) or not chain_model.has_id(model_res_id):
            continue
        res_ref = chain_ref[ref_res_id]
        res_model = chain_model[model_res_id]
        for atom_model in res_model:
            if atom_types is None or atom_model.name in atom_types:
                atom_ref = res_ref[atom_model.name] if atom_model.name in res_ref else None
                if atom_ref is not None:
                    ref_atoms.append(atom_ref)
                    model_atoms.append(atom_model)
    return ref_atoms, model_atoms


def _cal_rmsd(coords1, coords2):
    diff = coords1 - coords2
    return np.sqrt(np.sum(np.sum(diff * diff, axis=1) / coords1.shape[0]))


BACKBONE_ATOMS = ["CA", "C", "N", "O"]


def cal_rmsd(pdb_model_path: Path, pdb_ref_path: Path) -> dict:
    """Calculate RMSD. Both PDBs must have chain A=peptide, chain B=protein."""
    parser = PDBParser(QUIET=True)
    struct_ref = parser.get_structure("ref", str(pdb_ref_path))[0]
    struct_model = parser.get_structure("model", str(pdb_model_path))[0]

    peptide_chain_ref = struct_ref["A"]
    peptide_chain_model = struct_model["A"]
    protein_chain_ref = struct_ref["B"]
    protein_chain_model = struct_model["B"]

    residue_map_peptide = process_chain_pair(peptide_chain_ref, peptide_chain_model)
    residue_map_protein = process_chain_pair(protein_chain_ref, protein_chain_model)

    ref_atoms_pep, model_atoms_pep = filter_atoms(
        peptide_chain_ref, peptide_chain_model, residue_map_peptide, BACKBONE_ATOMS
    )
    ref_atoms_prot, model_atoms_prot = filter_atoms(
        protein_chain_ref, protein_chain_model, residue_map_protein, BACKBONE_ATOMS
    )

    if not ref_atoms_pep or not ref_atoms_prot:
        raise ValueError("No aligned atoms found for RMSD calculation.")

    superimposer_pep = PDB.Superimposer()
    superimposer_pep.set_atoms(ref_atoms_pep, model_atoms_pep)

    superimposer_prot = PDB.Superimposer()
    superimposer_prot.set_atoms(ref_atoms_prot, model_atoms_prot)

    # Superimpose on protein, then measure peptide RMSD
    superimposer_prot.apply(model_atoms_pep)

    pep_matrix = np.array([a.get_coord() for a in ref_atoms_pep])
    pep_aligned = np.array([a.get_coord() for a in model_atoms_pep])
    peptide_aligned_rmsd = _cal_rmsd(pep_matrix, pep_aligned)

    return {
        "peptide_aligned_rmsd": round(float(peptide_aligned_rmsd), DIGITS),
        "peptide_rmsd": round(float(superimposer_pep.rms), DIGITS),
        "protein_rmsd": round(float(superimposer_prot.rms), DIGITS),
    }


# ─────────────────────────── DockQ ──────────────────────────────────────────

def parse_dockq_stdout(stdout: str) -> dict:
    """Parse DockQ --short output line, e.g.:
    DockQ 0.873 iRMSD 0.777 LRMSD 1.377 fnat 0.857 fnonnat 0.172 F1 0.842 clashes 0 mapping ...
    """
    result = {}
    for line in stdout.splitlines():
        if line.startswith("DockQ "):
            tokens = line.split()
            for i in range(0, len(tokens) - 1, 2):
                key = tokens[i]
                try:
                    result[key] = float(tokens[i + 1])
                except (ValueError, IndexError):
                    pass
            break
    return {
        "DockQ": result.get("DockQ"),
        "F1": result.get("F1"),
        "iRMSD": result.get("iRMSD"),
        "LRMSD": result.get("LRMSD"),
        "fnat": result.get("fnat"),
        "clashes": result.get("clashes"),
    }


def cal_dockq(pdb_model_path: Path, pdb_ref_path: Path) -> dict:
    """Run DockQ (chain A=peptide, chain B=protein) and return score dict."""
    dockq_cache = pdb_model_path.parent / "dockq_scores.json"

    if dockq_cache.exists():
        with open(dockq_cache) as f:
            return json.load(f)

    cmd = [
        DOCKQ_BIN,
        str(pdb_model_path.resolve()),
        str(pdb_ref_path.resolve()),
        "--capri_peptide",
        "--short",
        "--mapping", "AB:AB",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"DockQ failed: {result.stderr[:300]}")

    scores = parse_dockq_stdout(result.stdout)
    if scores.get("DockQ") is None:
        raise ValueError(f"Could not parse DockQ output: {result.stdout[:200]}")

    with open(dockq_cache, "w") as f:
        json.dump(scores, f)

    return scores


# ─────────────────────────── Confidence ─────────────────────────────────────

def cal_confidence(sample_dir: Path) -> dict:
    """Read summary_confidences.json from the sample directory."""
    conf_path = sample_dir / "summary_confidences.json"
    if not conf_path.exists():
        return {}
    with open(conf_path) as f:
        data = json.load(f)
    return {
        "ptm": data.get("ptm"),
        "iptm": data.get("iptm"),
        "ranking_score": data.get("ranking_score"),
        "has_clash": data.get("has_clash"),
        "fraction_disordered": data.get("fraction_disordered"),
    }


# ─────────────────────────── Per-sample worker ──────────────────────────────

def parse_seed_sample(name: str):
    """Parse 'seed-X_sample-Y' → (X, Y)."""
    try:
        parts = name.split("_")
        seed = int(parts[0].split("-")[1])
        sample = int(parts[1].split("-")[1])
        return seed, sample
    except Exception:
        return None, None


def process_sample(args: dict) -> dict:
    sample_dir = Path(args["sample_dir"])
    pdb_ref_path = Path(args["ref_processed_pdb"])
    job_id = args["job_id"]
    seed_id, sample_id = parse_seed_sample(sample_dir.name)
    ref_pep_seq = args["ref_pep_seq"]
    ref_prot_seq = args["ref_prot_seq"]

    row = {
        "job_id": job_id,
        "seed_id": seed_id,
        "sample_id": sample_id,
    }

    # Confidence (always available)
    row.update(cal_confidence(sample_dir))

    # Create model processed PDB
    try:
        pdb_model_path = get_or_create_model_processed(sample_dir, ref_pep_seq, ref_prot_seq)
        if pdb_model_path is None:
            raise FileNotFoundError("Could not create model processed PDB")
    except Exception as e:
        logger.error(f"[{job_id}/{sample_dir.name}] preprocess error: {e}")
        row.update({"peptide_aligned_rmsd": None, "peptide_rmsd": None, "protein_rmsd": None,
                    "DockQ": None, "F1": None, "iRMSD": None, "LRMSD": None,
                    "fnat": None, "clashes": None})
        return row

    # RMSD
    try:
        row.update(cal_rmsd(pdb_model_path, pdb_ref_path))
    except Exception as e:
        logger.error(f"[{job_id}/{sample_dir.name}] RMSD error: {e}")
        row.update({"peptide_aligned_rmsd": None, "peptide_rmsd": None, "protein_rmsd": None})

    # DockQ
    try:
        row.update(cal_dockq(pdb_model_path, pdb_ref_path))
    except Exception as e:
        logger.error(f"[{job_id}/{sample_dir.name}] DockQ error: {e}")
        row.update({"DockQ": None, "F1": None, "iRMSD": None, "LRMSD": None,
                    "fnat": None, "clashes": None})

    return row


# ─────────────────────────── Job-level collection ───────────────────────────

def collect_samples(output_dir: Path, pepdb_dir: Path, subdir: str = "vanilla"):
    """
    Yield sample args for all predictions.
    
    subdir: intermediate subdirectory between job_dir and job_lower_dir.
      - "vanilla"  → output/<JOB>/vanilla/<job_lower>/seed-*
      - ""         → output/<JOB>/<job_lower>/seed-*   (pure_epi)
    """
    for job_dir in sorted(output_dir.iterdir()):
        if not job_dir.is_dir():
            continue

        ji_path = pepdb_dir / job_dir.name / "job_info.json"
        if not ji_path.exists():
            logger.warning(f"Missing job_info.json for {job_dir.name}")
            continue

        ji = json.load(open(ji_path))
        pep_chain_id = ji["peptide_chains"]
        prot_chains = ji["protein_chains"].split(":")

        ref_pdb = pepdb_dir / job_dir.name / "complex_fixed.pdb"
        if not ref_pdb.exists():
            logger.warning(f"Missing complex_fixed.pdb for {job_dir.name}")
            continue

        parser = PDBParser(QUIET=True)
        try:
            ref_struct = parser.get_structure("ref", str(ref_pdb))
            ref_model = ref_struct[0]
            if pep_chain_id not in [c.id for c in ref_model.get_chains()]:
                logger.warning(f"{job_dir.name}: peptide chain {pep_chain_id} not in reference")
                continue
            ref_pep_seq, _ = extract_aa_sequence(ref_model[pep_chain_id])
            ref_prot_seq, _ = extract_aa_sequence(ref_model[prot_chains[0]])
        except Exception as e:
            logger.warning(f"{job_dir.name}: error reading reference: {e}")
            continue

        ref_processed = get_or_create_ref_processed(job_dir, pepdb_dir, ji)
        if ref_processed is None:
            logger.warning(f"{job_dir.name}: could not create reference processed PDB")
            continue

        # Build path to inner directory containing seed-* subdirs
        job_lower = job_dir.name.lower()
        if subdir:
            mid = job_dir / subdir
            if not mid.exists():
                continue
            inner_dir = mid / job_lower
        else:
            inner_dir = job_dir / job_lower

        if not inner_dir.exists():
            logger.warning(f"{job_dir.name}: inner dir {inner_dir} not found")
            continue

        for sample_dir in sorted(inner_dir.iterdir()):
            if not sample_dir.is_dir() or not sample_dir.name.startswith("seed-"):
                continue
            yield {
                "job_id": job_dir.name,
                "sample_dir": str(sample_dir),
                "ref_processed_pdb": str(ref_processed),
                "ref_pep_seq": ref_pep_seq,
                "ref_prot_seq": ref_prot_seq,
            }


# ─────────────────────────── Main ───────────────────────────────────────────

def main(num_workers: int = 16, subdir: str = "vanilla", out_name: str = "", output_dir: Path = None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _output_dir = output_dir or OUTPUT_DIR

    if not out_name:
        out_name = f"{'vanilla' if subdir == 'vanilla' else 'pure_epi'}_metrics.csv"

    logger.info(f"Collecting samples (subdir={subdir!r})...")
    all_samples = list(collect_samples(_output_dir, PEPDB_DIR, subdir=subdir))
    logger.info(f"Total samples to evaluate: {len(all_samples)}")

    results = []
    done = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_sample, args): args for args in all_samples}
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                args = futures[fut]
                logger.error(f"Task failed for {args.get('job_id')}: {e}")
            done += 1
            if done % 500 == 0:
                logger.info(f"Progress: {done}/{len(all_samples)}")

    df = pd.DataFrame(results)
    df = df.sort_values(["job_id", "seed_id", "sample_id"]).reset_index(drop=True)

    out_path = RESULTS_DIR / out_name
    df.to_csv(out_path, index=False)
    logger.info(f"Results saved to {out_path}")
    logger.info(f"\n{df.describe()}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--subdir", type=str, default="vanilla",
                        help="Subdir between job_dir and job_lower: 'vanilla' or '' for pure_epi")
    parser.add_argument("--out_name", type=str, default="",
                        help="Output CSV filename (auto-derived if empty)")
    parser.add_argument("--output_dir", type=str, default="",
                        help="Override OUTPUT_DIR (default: hardcoded path)")
    args = parser.parse_args()
    main(num_workers=args.num_workers, subdir=args.subdir, out_name=args.out_name,
         output_dir=Path(args.output_dir) if args.output_dir else None)
