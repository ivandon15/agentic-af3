#!/usr/bin/env python3
"""
Build nb_epiwrong_benchmark.csv from the manual natural-binder table.

The output mirrors the natural_ala_db benchmark table for the columns needed to
generate AF3 inputs/cases. Query sequence metadata comes from the curated
cyclic/linear benchmark source tables. If a manual row has a found_pdb and a
local natural-binder structure is available, the script computes target-chain
contact residues around the binder and maps them:

  found target numbering -> query structure numbering -> query source-table numbering

Rows without a usable found structure keep the original query pocket_residues.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from Bio import Align
    from Bio.PDB import MMCIFParser, NeighborSearch
except ImportError as exc:  # pragma: no cover
    raise SystemExit("biopython is required to run this script") from exc


REPO_ROOT = Path(__file__).resolve().parents[2]
NB_ROOT = REPO_ROOT / "benchmark" / "naturalbinder_epiwrong"
CLAUDATA_ROOT = Path("/data/kelsey/code/agent/claudata")
WORK_ROOT = CLAUDATA_ROOT / "outputs" / "naturalbinder_epiwrong_work" / "natural_binder_pdb"

DEFAULT_MANUAL = NB_ROOT / "natural_binder_manual.csv"
DEFAULT_PIPELINE_TABLE = NB_ROOT / "natural_binder.csv"
DEFAULT_OUT = NB_ROOT / "nb_epiwrong_benchmark.csv"
CYCLIC_V4 = REPO_ROOT / "benchmark" / "cyclic" / "pure_af3_epi" / "cyclic_benchmark_with_features_v4.csv"
LINEAR_SRC = Path("/data/kelsey/code/agent/claudata/outputs/linear_short_benchmark_filtered.csv")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
AA1_TO_3 = {
    value: key for key, value in AA3_TO_1.items()
    if key != "MSE" and len(value) == 1
}
CONTACT_CUTOFF_A = 4.0


@dataclass
class ChainSeq:
    sequence: str
    residues: list[Any]
    auth_nums: list[int]


def clean_cell(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    return "" if text in {"\\", "nan", "None"} else text


def parse_literal_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    text = clean_cell(value)
    if not text:
        return []
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list literal, got {value!r}")
    return parsed


def split_items(value: str) -> list[str]:
    text = clean_cell(value)
    if not text:
        return []
    sep = ";" if ";" in text else ":"
    return [x for x in text.split(sep) if x]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def case_name(row: dict[str, str]) -> str:
    return f"{row['pdb_id'].lower()}_{row['peptide_chain']}"


def load_source_rows() -> dict[str, list[dict[str, str]]]:
    rows: dict[str, list[dict[str, str]]] = {}
    for source_path, source_kind in [(CYCLIC_V4, "cyclic"), (LINEAR_SRC, "linear")]:
        for row in read_csv(source_path):
            row = dict(row)
            row["_source_kind"] = source_kind
            row["_case_name"] = case_name(row)
            rows.setdefault(row["pdb_id"].upper(), []).append(row)
    for row in load_existing_case_fallback_rows():
        existing_case_ids = {candidate["_case_name"] for candidate in rows.get(row["pdb_id"].upper(), [])}
        if row["_case_name"] not in existing_case_ids:
            rows.setdefault(row["pdb_id"].upper(), []).append(row)
    return rows


def aa1_to_3letter_sequence(sequence: str) -> str:
    return " ".join(AA1_TO_3.get(aa.upper(), "UNK") for aa in sequence)


def load_existing_case_fallback_rows() -> list[dict[str, str]]:
    """Recover source-table-like rows for local cases absent from filtered CSV."""
    out = []
    for job_path in sorted((REPO_ROOT / "benchmark" / "linear" / "pepdb").glob("*/job_info.json")):
        case = job_path.parent.name
        try:
            job = json.loads(job_path.read_text())
        except json.JSONDecodeError:
            continue
        pdb_id = clean_cell(job.get("pdb_id")) or case.split("_", 1)[0]
        peptide_chain = clean_cell(job.get("peptide_chains")) or case.rsplit("_", 1)[-1]
        protein_chains = split_items(clean_cell(job.get("protein_chains")))
        if not protein_chains or peptide_chain not in job:
            continue

        protein_seqs = []
        protein_seq3 = []
        protein_lengths = []
        for chain_id in protein_chains:
            entry = job.get(chain_id, {})
            seq = clean_cell(entry.get("sequence"))
            if not seq:
                continue
            protein_seqs.append(seq)
            protein_seq3.append(aa1_to_3letter_sequence(seq))
            protein_lengths.append(str(entry.get("length") or len(seq)))
        if len(protein_seqs) != len(protein_chains):
            continue

        peptide_entry = job[peptide_chain]
        peptide_seq = clean_cell(peptide_entry.get("sequence"))
        if not peptide_seq:
            continue
        peptide_seq3_value = peptide_entry.get("sequence_3letter")
        if isinstance(peptide_seq3_value, list):
            peptide_seq3 = " ".join(str(x) for x in peptide_seq3_value)
        else:
            peptide_seq3 = clean_cell(peptide_seq3_value) or aa1_to_3letter_sequence(peptide_seq)

        out.append({
            "pdb_id": pdb_id.lower(),
            "peptide_chain": peptide_chain,
            "peptide_entity": "",
            "peptide_length": str(peptide_entry.get("length") or len(peptide_seq)),
            "peptide_struct_length": str(peptide_entry.get("struct_length") or peptide_entry.get("length") or len(peptide_seq)),
            "peptide_seq_1letter": peptide_seq,
            "peptide_seq_3letter": peptide_seq3,
            "protein_chains": ";".join(protein_chains),
            "protein_entities": "",
            "protein_descriptions": "",
            "protein_lengths": ";".join(protein_lengths),
            "protein_seq_1letter": ";".join(protein_seqs),
            "protein_seq_3letter": ";".join(protein_seq3),
            "is_cyclic": "False",
            "is_monocyclic": "",
            "resolution": "",
            "peptide_contact_residues": "",
            "protein_contact_residues": str(len(job.get("pocket_residues", []))),
            "linker_af": clean_cell(job.get("linker_af")),
            "pocket_residues": json.dumps(job.get("pocket_residues", [])),
            "must_contact": json.dumps(job.get("must_contact", [])),
            "_source_kind": "linear",
            "_case_name": case,
        })
    return out


def load_pipeline_rows(path: Path) -> dict[str, list[dict[str, str]]]:
    if not path.exists():
        return {}
    out: dict[str, list[dict[str, str]]] = {}
    for row in read_csv(path):
        out.setdefault(row["query_pdb"].upper(), []).append(row)
    return out


def choose_source_row(query_pdb: str, source_set: str, candidates: list[dict[str, str]], pipeline_rows: list[dict[str, str]]) -> dict[str, str]:
    if len(candidates) == 1:
        return candidates[0]

    case_ids = []
    for row in pipeline_rows:
        for item in row.get("case_ids", "").split(";"):
            if item:
                case_ids.append(item.lower())
    for case_id in case_ids:
        for cand in candidates:
            if cand["_case_name"].lower() == case_id:
                return cand

    preferred = "cyclic" if "cyclic" in source_set else "linear"
    same_source = [row for row in candidates if row["_source_kind"] == preferred]
    return same_source[0] if same_source else candidates[0]


def source_structure_path(row: dict[str, str]) -> Path | None:
    source_kind = row["_source_kind"]
    case = row["_case_name"]
    pdb_id = row["pdb_id"].lower()
    candidates = [
        REPO_ROOT / "benchmark" / source_kind / "pepdb" / case / f"{pdb_id}.cif",
        REPO_ROOT / "benchmark" / source_kind / "wrong" / case / "gt.cif",
        Path("/data/kelsey/code/agent/claudata/outputs/structures") / f"{case}.cif",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def job_or_case_extra(row: dict[str, str]) -> dict[str, Any]:
    source_kind = row["_source_kind"]
    case = row["_case_name"]
    pdb_id = row["pdb_id"].lower()
    out = {
        "pocket_residues": [],
        "must_contact": [],
        "linker_af": "",
        "is_monocyclic": "",
    }

    job_path = REPO_ROOT / "benchmark" / source_kind / "pepdb" / case / "job_info.json"
    if job_path.exists():
        job = json.loads(job_path.read_text())
        out["pocket_residues"] = [str(x) for x in job.get("pocket_residues", [])]
        out["must_contact"] = [int(x) for x in job.get("must_contact", [])]
        out["linker_af"] = clean_cell(job.get("linker_af", ""))
        out["is_monocyclic"] = clean_cell(job.get("is_monocyclic", ""))

    case_path = REPO_ROOT / "benchmark" / source_kind / "cases" / case / "case.json"
    if case_path.exists():
        data = json.loads(case_path.read_text())
        if not out["pocket_residues"]:
            protein_chains = split_items(row["protein_chains"])
            asym_to_chain = {idx + 1: ch for idx, ch in enumerate(protein_chains)}
            out["pocket_residues"] = [
                f"{asym_to_chain.get(int(asym), str(asym))}:{int(resid)}"
                for asym, resid in data.get("epitope_residues", [])
            ]
        out["must_contact"] = [int(x) for x in data.get("scoring", {}).get("must_contact", out["must_contact"])]

    if not out["pocket_residues"] and clean_cell(row.get("pocket_residues")):
        out["pocket_residues"] = [str(x) for x in parse_literal_list(row["pocket_residues"])]
    if not out["must_contact"] and clean_cell(row.get("must_contact")):
        out["must_contact"] = [int(x) for x in parse_literal_list(row["must_contact"])]
    if not out["linker_af"]:
        out["linker_af"] = clean_cell(row.get("linker_af", ""))
    if not out["is_monocyclic"]:
        out["is_monocyclic"] = clean_cell(row.get("is_monocyclic", ""))
    return out


def split_protein_sequence(row: dict[str, str]) -> dict[str, str]:
    chains = split_items(row["protein_chains"])
    lengths = [int(x) for x in split_items(row["protein_lengths"])]
    seq_blob = row["protein_seq_1letter"]
    parts = seq_blob.split(";") if ";" in seq_blob else []
    if not parts:
        pos = 0
        for length in lengths:
            parts.append(seq_blob[pos:pos + length])
            pos += length
    return {chain: seq for chain, seq in zip(chains, parts)}


def resolve_path(path_text: str) -> Path | None:
    text = clean_cell(path_text)
    if not text:
        return None
    path = Path(text)
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([REPO_ROOT / path, CLAUDATA_ROOT / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def find_found_structure(manual: dict[str, str], pipeline_rows: list[dict[str, str]]) -> tuple[Path | None, str]:
    found = clean_cell(manual["found_pdb"]).lower()
    if not found:
        return None, "no_found_pdb"

    target = clean_cell(manual["target_chain"])
    binder = clean_cell(manual["binder_chain"])
    resname = clean_cell(manual["binder_resname"])
    resseq = clean_cell(manual["binder_resseq"])

    for row in pipeline_rows:
        if clean_cell(row.get("found_pdb")).lower() != found:
            continue
        if target and clean_cell(row.get("target_chain")) != target:
            continue
        if binder and clean_cell(row.get("binder_chain")) != binder:
            continue
        if resname and clean_cell(row.get("binder_resname")) and clean_cell(row.get("binder_resname")) != resname:
            continue
        if resseq and clean_cell(row.get("binder_resseq")) and clean_cell(row.get("binder_resseq")) != resseq:
            continue
        path = resolve_path(row.get("clean_cif", ""))
        if path:
            return path, "clean_cif_pipeline_match"

    clean_dir = WORK_ROOT / "clean"
    patterns = []
    if resname and resseq and binder:
        patterns.append(f"{found}_{binder}_{resname}_{resseq}.cif")
    if binder:
        patterns.append(f"{found}_{binder}.cif")
        patterns.append(f"{found}_{binder}_*.cif")
    patterns.append(f"{found}_*.cif")
    for pattern in patterns:
        matches = sorted(clean_dir.glob(pattern))
        if matches:
            return matches[0], f"clean_cif_glob:{pattern}"

    raw_path = WORK_ROOT / "raw" / f"{found}.cif"
    if raw_path.exists():
        return raw_path, "raw_cif_fallback"
    return None, "missing_found_structure"


def chain_seq_from_structure(structure, chain_id: str) -> ChainSeq | None:
    model = structure[0]
    if chain_id not in model:
        return None
    seq = []
    residues = []
    auth_nums = []
    for residue in model[chain_id]:
        if residue.id[0] != " ":
            continue
        aa = AA3_TO_1.get(residue.resname.upper())
        if not aa:
            continue
        seq.append(aa)
        residues.append(residue)
        auth_nums.append(int(residue.id[1]))
    if not seq:
        return None
    return ChainSeq("".join(seq), residues, auth_nums)


def align_residue_numbers(source_seq: str, target_seq: str, source_nums: list[int], target_nums: list[int]) -> dict[int, int]:
    """Map residue numbers in source_seq to residue numbers in target_seq."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(source_seq, target_seq)[0]
    mapping: dict[int, int] = {}
    for (s_start, s_end), (t_start, t_end) in zip(*alignment.aligned):
        for offset in range(min(s_end - s_start, t_end - t_start)):
            s_idx = s_start + offset
            t_idx = t_start + offset
            if source_seq[s_idx] == target_seq[t_idx]:
                mapping[source_nums[s_idx]] = target_nums[t_idx]
    return mapping


def map_query_auth_to_full(query_chain: ChainSeq, full_seq: str) -> dict[int, int]:
    full_nums = list(range(1, len(full_seq) + 1))
    return align_residue_numbers(query_chain.sequence, full_seq, query_chain.auth_nums, full_nums)


def binder_atoms(structure, manual: dict[str, str]) -> list[Any]:
    model = structure[0]
    binder_chain = clean_cell(manual["binder_chain"])
    if not binder_chain or binder_chain not in model:
        return []
    chain = model[binder_chain]
    group = clean_cell(manual["candidate_group"])
    resname = clean_cell(manual["binder_resname"])
    resseq = clean_cell(manual["binder_resseq"])
    atoms = []
    for residue in chain:
        is_polymer = residue.id[0] == " "
        if group == "protein":
            if is_polymer:
                atoms.extend(list(residue.get_atoms()))
            continue
        if is_polymer:
            continue
        if residue.resname.upper() in {"HOH", "WAT"}:
            continue
        if resname and residue.resname.strip().upper() != resname.upper():
            continue
        if resseq and str(residue.id[1]) != resseq:
            continue
        atoms.extend(list(residue.get_atoms()))
    return atoms


def contact_residue_numbers(structure, manual: dict[str, str], cutoff: float = CONTACT_CUTOFF_A) -> list[int]:
    target_chain = clean_cell(manual["target_chain"])
    model = structure[0]
    if not target_chain or target_chain not in model:
        return []
    target_residues = [
        residue for residue in model[target_chain]
        if residue.id[0] == " " and residue.resname.upper() in AA3_TO_1
    ]
    b_atoms = binder_atoms(structure, manual)
    if not b_atoms:
        return []
    neighbors = NeighborSearch(b_atoms)
    out = []
    for residue in target_residues:
        if any(neighbors.search(atom.coord, cutoff, level="A") for atom in residue.get_atoms()):
            out.append(int(residue.id[1]))
    return sorted(set(out))


def compute_found_mappings(
    manual: dict[str, str],
    source_row: dict[str, str],
    extras: dict[str, Any],
    pipeline_rows: list[dict[str, str]],
) -> dict[str, Any]:
    found_pdb = clean_cell(manual["found_pdb"])
    if not found_pdb:
        return {
            "found_pdb_interaction_residues": [],
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": "no_found_pdb_used_query_pocket",
            "found_structure_path": "",
        }

    found_path, path_status = find_found_structure(manual, pipeline_rows)
    if not found_path:
        return {
            "found_pdb_interaction_residues": [],
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": path_status + "_used_query_pocket",
            "found_structure_path": "",
        }

    query_path = source_structure_path(source_row)
    if not query_path:
        return {
            "found_pdb_interaction_residues": [],
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": "missing_query_structure_used_query_pocket",
            "found_structure_path": str(found_path),
        }

    parser = MMCIFParser(QUIET=True)
    try:
        found_structure = parser.get_structure(found_pdb.lower(), str(found_path))
        query_structure = parser.get_structure(source_row["pdb_id"].lower(), str(query_path))
    except Exception as exc:
        return {
            "found_pdb_interaction_residues": [],
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": f"parse_error:{type(exc).__name__}_used_query_pocket",
            "found_structure_path": str(found_path),
        }

    found_target_chain = clean_cell(manual["target_chain"])
    found_chain = chain_seq_from_structure(found_structure, found_target_chain)
    if not found_chain:
        return {
            "found_pdb_interaction_residues": [],
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": "missing_found_target_chain_used_query_pocket",
            "found_structure_path": str(found_path),
        }

    contacts = contact_residue_numbers(found_structure, manual)
    found_contacts = [f"{found_target_chain}:{num}" for num in contacts]
    if not contacts:
        return {
            "found_pdb_interaction_residues": found_contacts,
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": "no_binder_contacts_used_query_pocket",
            "found_structure_path": str(found_path),
        }

    protein_seqs = split_protein_sequence(source_row)
    best = None
    for query_chain_id in split_items(source_row["protein_chains"]):
        q_chain = chain_seq_from_structure(query_structure, query_chain_id)
        if not q_chain:
            continue
        found_to_query = align_residue_numbers(
            found_chain.sequence,
            q_chain.sequence,
            found_chain.auth_nums,
            q_chain.auth_nums,
        )
        n_mapped = sum(1 for num in contacts if num in found_to_query)
        if best is None or n_mapped > best[0]:
            best = (n_mapped, query_chain_id, q_chain, found_to_query)
    if best is None or best[0] == 0:
        return {
            "found_pdb_interaction_residues": found_contacts,
            "found_pdb_interaction_residues_aligned_to_query_structure": [],
            "found_pdb_interaction_residues_aligned_to_pdbid": [],
            "alignment_status": "no_found_to_query_alignment_used_query_pocket",
            "found_structure_path": str(found_path),
        }

    _, query_chain_id, q_chain, found_to_query = best
    query_auth_to_full = map_query_auth_to_full(q_chain, protein_seqs[query_chain_id])

    aligned_query = []
    aligned_full = []
    for num in contacts:
        q_auth = found_to_query.get(num)
        if q_auth is None:
            continue
        aligned_query.append(f"{query_chain_id}:{q_auth}")
        full_pos = query_auth_to_full.get(q_auth)
        if full_pos is not None:
            aligned_full.append(f"{query_chain_id}:{full_pos}")

    aligned_full = sorted(set(aligned_full), key=lambda x: (x.split(":")[0], int(x.split(":")[1])))
    aligned_query = sorted(set(aligned_query), key=lambda x: (x.split(":")[0], int(x.split(":")[1])))
    return {
        "found_pdb_interaction_residues": found_contacts,
        "found_pdb_interaction_residues_aligned_to_query_structure": aligned_query,
        "found_pdb_interaction_residues_aligned_to_pdbid": aligned_full,
        "alignment_status": "ok" if aligned_full else "no_query_to_source_alignment_used_query_pocket",
        "found_structure_path": str(found_path),
    }


def output_row(manual: dict[str, str], source_row: dict[str, str], pipeline_rows: list[dict[str, str]]) -> dict[str, Any]:
    extras = job_or_case_extra(source_row)
    mappings = compute_found_mappings(manual, source_row, extras, pipeline_rows)
    return {
        "pdb_id": source_row["pdb_id"].lower(),
        "peptide_chain": source_row["peptide_chain"],
        "peptide_entity": source_row["peptide_entity"],
        "peptide_length": source_row["peptide_length"],
        "peptide_struct_length": source_row["peptide_struct_length"],
        "peptide_seq_1letter": source_row["peptide_seq_1letter"],
        "peptide_seq_3letter": source_row["peptide_seq_3letter"],
        "protein_chains": source_row["protein_chains"],
        "protein_entities": source_row["protein_entities"],
        "protein_descriptions": source_row["protein_descriptions"],
        "protein_lengths": source_row["protein_lengths"],
        "protein_seq_1letter": source_row["protein_seq_1letter"],
        "protein_seq_3letter": source_row["protein_seq_3letter"],
        "is_cyclic": source_row["is_cyclic"],
        "is_monocyclic": extras["is_monocyclic"],
        "resolution": source_row["resolution"],
        "peptide_contact_residues": source_row["peptide_contact_residues"],
        "protein_contact_residues": source_row["protein_contact_residues"],
        "linker_af": extras["linker_af"],
        "pocket_residues": json.dumps(extras["pocket_residues"]),
        "must_contact": json.dumps(extras["must_contact"]),
        "found_pdbid": clean_cell(manual["found_pdb"]).upper(),
        "found_pdb_protein_chain": clean_cell(manual["target_chain"]),
        "found_pdb_binder_chain": clean_cell(manual["binder_chain"]),
        "found_pdb_binder_resname": clean_cell(manual["binder_resname"]),
        "found_pdb_binder_resseq": clean_cell(manual["binder_resseq"]),
        "found_pdb_candidate_group": clean_cell(manual["candidate_group"]),
        "found_pdb_interaction_residues": json.dumps(mappings["found_pdb_interaction_residues"]),
        "found_pdb_interaction_residues_aligned_to_query_structure": json.dumps(
            mappings["found_pdb_interaction_residues_aligned_to_query_structure"]
        ),
        "found_pdb_interaction_residues_aligned_to_pdbid": json.dumps(
            mappings["found_pdb_interaction_residues_aligned_to_pdbid"]
        ),
        "alignment_status": mappings["alignment_status"],
        "found_structure_path": mappings["found_structure_path"],
        "source_set": manual["source_set"],
        "case_id": source_row["_case_name"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", type=Path, default=DEFAULT_MANUAL)
    parser.add_argument("--pipeline-table", type=Path, default=DEFAULT_PIPELINE_TABLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    manual_rows = read_csv(args.manual)
    source_index = load_source_rows()
    pipeline_index = load_pipeline_rows(args.pipeline_table)

    rows = []
    missing_source = []
    for manual in manual_rows:
        query = manual["query_pdb"].upper()
        candidates = source_index.get(query, [])
        if not candidates:
            missing_source.append(query)
            continue
        source_row = choose_source_row(query, manual["source_set"], candidates, pipeline_index.get(query, []))
        rows.append(output_row(manual, source_row, pipeline_index.get(query, [])))

    fieldnames = [
        "pdb_id", "peptide_chain", "peptide_entity", "peptide_length",
        "peptide_struct_length", "peptide_seq_1letter", "peptide_seq_3letter",
        "protein_chains", "protein_entities", "protein_descriptions",
        "protein_lengths", "protein_seq_1letter", "protein_seq_3letter",
        "is_cyclic", "is_monocyclic", "resolution",
        "peptide_contact_residues", "protein_contact_residues", "linker_af",
        "pocket_residues", "must_contact",
        "found_pdbid", "found_pdb_protein_chain", "found_pdb_binder_chain",
        "found_pdb_binder_resname", "found_pdb_binder_resseq",
        "found_pdb_candidate_group", "found_pdb_interaction_residues",
        "found_pdb_interaction_residues_aligned_to_query_structure",
        "found_pdb_interaction_residues_aligned_to_pdbid",
        "alignment_status", "found_structure_path", "source_set", "case_id",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row["alignment_status"]] = status_counts.get(row["alignment_status"], 0) + 1
    print(f"manual rows       : {len(manual_rows)}")
    print(f"written rows      : {len(rows)}")
    print(f"missing source    : {len(missing_source)}")
    print(f"output            : {args.output}")
    print("alignment_status  :")
    for key, value in sorted(status_counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {key}: {value}")
    if missing_source:
        print("missing source examples:", ", ".join(missing_source[:20]))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
