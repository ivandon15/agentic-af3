#!/usr/bin/env python3
"""
Generate Protenix input JSONs from nb_epiwrong_benchmark_v2.csv.

Output: epi_benchmark/input/{case_id}.json

Usage:
    python prepare_protenix_inputs.py [--csv PATH] [--out DIR] [--force]
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
NB_ROOT = REPO_ROOT / "benchmark" / "naturalbinder_epiwrong"
DEFAULT_CSV = NB_ROOT / "nb_epiwrong_benchmark_v2.csv"
DEFAULT_MSA_PATH = NB_ROOT / "prot_msa" / "msa_path"
DEFAULT_OUT = Path(__file__).resolve().parent / "input"
DEFAULT_LOCAL_MSA_OUT = Path(__file__).resolve().parent / "msa"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

CCD_CACHE: dict | None = None
DEFAULT_CCD_PICKLE = (
    Path("/data/kelsey/code/alphafold3-localversion")
    / "alphafold3" / "constants" / "converters" / "ccd.pickle"
)

SOURCE_MSA_ROOTS = [
    REPO_ROOT / "benchmark" / "cyclic" / "prot_msa" / "msa_path",
    REPO_ROOT / "benchmark" / "linear" / "prot_msa" / "msa_path",
    REPO_ROOT / "benchmark" / "natural_ala_db" / "prot_msa" / "msa_path",
    NB_ROOT / "prot_msa" / "msa_path",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def parse_literal_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    return ast.literal_eval(text)


def split_items(value: Any) -> list[str]:
    text = "" if value is None else str(value).strip()
    if not text or text.lower() == "nan":
        return []
    sep = ";" if ";" in text else ":"
    return [x for x in text.split(sep) if x]


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()


def load_ccd() -> dict:
    global CCD_CACHE
    if CCD_CACHE is None:
        if not DEFAULT_CCD_PICKLE.exists():
            CCD_CACHE = {}
            return CCD_CACHE
        with DEFAULT_CCD_PICKLE.open("rb") as f:
            CCD_CACHE = pickle.load(f)
    return CCD_CACHE


def aa3_to_aa1(aa3: str) -> str:
    aa3 = aa3.strip().upper()
    ccd_info = load_ccd().get(aa3)
    if ccd_info:
        vals = ccd_info.get("_chem_comp.one_letter_code", ())
        if vals:
            aa1 = str(vals[0]).strip().upper()
            if len(aa1) == 1 and aa1.isalpha() and aa1 != "?":
                return aa1
            if aa1 == "?":
                return "X"
    return AA3_TO_1.get(aa3, "X")


def is_standard_aa3(aa3: str) -> bool:
    return aa3.strip().upper() in AA3_TO_1


def to_ptm_type(aa3: str) -> str:
    aa3 = aa3.strip().upper()
    return aa3 if aa3.startswith("CCD_") else f"CCD_{aa3}"


def to_ligand_ccd_string(codes: list[str]) -> str:
    clean_codes = [code.strip().upper().removeprefix("CCD_") for code in codes]
    return "CCD_" + "_".join(clean_codes)


def find_msa_dir(sequence: str) -> Path | None:
    digest = seq_hash(sequence)
    for root in SOURCE_MSA_ROOTS:
        candidate = root / digest
        if candidate.exists():
            return candidate
    return None


def write_single_sequence_msa(msa_root: Path, case_id: str, label: str, sequence: str) -> tuple[Path, Path]:
    msa_dir = msa_root / case_id / label
    msa_dir.mkdir(parents=True, exist_ok=True)
    a3m = f">query\n{sequence}\n"
    paired = msa_dir / "pairedMsa.a3m"
    unpaired = msa_dir / "unpairedMsa.a3m"
    paired.write_text(a3m)
    unpaired.write_text(a3m)
    return paired.resolve(), unpaired.resolve()


# ---------------------------------------------------------------------------
# linker parsing
# ---------------------------------------------------------------------------

def parse_linker(linker: str) -> tuple[list[tuple[int, str]], list[str], list[tuple[str, str]]] | None:
    """Return (mutations, ligand_codes, connections) or None if not parseable.

    The benchmark `linker` column is `ligand_codes;[connections]`.
    Older AF3-prepared values were `mutations;ligand_codes;[connections]`;
    this parser keeps that form compatible but the Protenix inputs should use
    the benchmark `linker` column.
    """
    text = str(linker).strip()
    if not text or text in {"0", "nan", "COMPLICATED"} or text.lower() == "nan":
        return None
    parts = text.split(";")
    if len(parts) == 2:
        mut_part = ""
        lig_part, conn_part = parts
    elif len(parts) == 3:
        mut_part, lig_part, conn_part = parts
    else:
        return None

    mutations: list[tuple[int, str]] = []
    if mut_part.strip():
        for token in re.split(r"[\\/]", mut_part.strip()):
            token = token.strip()
            if not token:
                continue
            m = re.fullmatch(r"P(\d+)->(.+)", token)
            if not m:
                return None
            mutations.append((int(m.group(1)), m.group(2).strip().upper()))

    ligand_codes = [x.strip() for x in lig_part.split(",") if x.strip()]

    m = re.fullmatch(r"\[(.*)\]", conn_part.strip())
    if not m:
        return None
    connections: list[tuple[str, str]] = []
    body = m.group(1).strip()
    if body:
        for token in body.split(","):
            if "|" not in token:
                return None
            left, right = [x.strip() for x in token.split("|", 1)]
            connections.append((left, right))
    return mutations, ligand_codes, connections


def build_peptide_entry(
    peptide_seq_3letter: list[str],
    linker_parsed: tuple | None,
    case_id: str,
    local_msa_out: Path,
) -> tuple[dict, dict[int, int], list[str], list[tuple[str, str]]]:
    """
    Returns (proteinChain_entry, orig_to_new_pos, ligand_codes, connections).
    orig_to_new_pos maps 1-based original position → 1-based new position.
    """
    mutation_map = {pos: repl for pos, repl in (linker_parsed[0] if linker_parsed else [])}
    ligand_codes = linker_parsed[1] if linker_parsed else []
    connections = linker_parsed[2] if linker_parsed else []

    final_aa3: list[str] = []
    orig_to_new: dict[int, int] = {}
    for orig_pos, aa3 in enumerate(peptide_seq_3letter, start=1):
        repl = mutation_map.get(orig_pos)
        if repl == "NONE":
            continue
        final_aa3.append(repl if repl else aa3.upper())
        orig_to_new[orig_pos] = len(final_aa3)

    sequence = "".join(aa3_to_aa1(aa3) for aa3 in final_aa3)
    modifications = [
        {"ptmType": to_ptm_type(aa3), "ptmPosition": idx}
        for idx, aa3 in enumerate(final_aa3, start=1)
        if not is_standard_aa3(aa3)
    ]
    paired_msa, unpaired_msa = write_single_sequence_msa(
        local_msa_out, case_id, "peptide", sequence
    )
    entry = {
        "sequence": sequence,
        "count": 1,
        "modifications": modifications,
        "pairedMsaPath": str(paired_msa),
        "unpairedMsaPath": str(unpaired_msa),
    }
    return entry, orig_to_new, ligand_codes, connections


# ---------------------------------------------------------------------------
# atom reference parsing → Protenix covalent_bonds
# ---------------------------------------------------------------------------

def resolve_atom_ref(
    ref: str,
    peptide_entity: int,
    ligand_entity_by_label: dict[str, int],
    orig_to_new: dict[int, int],
) -> dict:
    """Parse PX-ATOM or LIGn-ATOM into Protenix bond endpoint dict."""
    m = re.fullmatch(r"P(\d+)-(.+)", ref.strip())
    if m:
        orig_pos = int(m.group(1))
        new_pos = orig_to_new.get(orig_pos)
        if new_pos is None:
            raise ValueError(f"bond references deleted peptide position P{orig_pos}")
        return {"entity": peptide_entity, "copy": 1, "position": new_pos, "atom": m.group(2)}

    m = re.fullmatch(r"LIG(\d*)-(.+)", ref.strip())
    if m:
        label = f"LIG{m.group(1)}" if m.group(1) else "LIG"
        if label == "LIG" and label not in ligand_entity_by_label:
            label = "LIG1"
        if label not in ligand_entity_by_label:
            raise ValueError(f"bond references unknown ligand {label}")
        return {"entity": ligand_entity_by_label[label], "copy": 1, "position": 1, "atom": m.group(2)}

    raise ValueError(f"unrecognised atom reference: {ref!r}")


def build_covalent_bonds(
    connections: list[tuple[str, str]],
    peptide_entity: int,
    ligand_entity_by_label: dict[str, int],
    orig_to_new: dict[int, int],
) -> list[dict]:
    bonds = []
    for left, right in connections:
        try:
            ep1 = resolve_atom_ref(left, peptide_entity, ligand_entity_by_label, orig_to_new)
            ep2 = resolve_atom_ref(right, peptide_entity, ligand_entity_by_label, orig_to_new)
        except ValueError as e:
            print(f"  [warn] skipping bond {left}|{right}: {e}", file=sys.stderr)
            continue
        bonds.append({
            "entity1": ep1["entity"], "copy1": ep1["copy"],
            "position1": ep1["position"], "atom1": ep1["atom"],
            "entity2": ep2["entity"], "copy2": ep2["copy"],
            "position2": ep2["position"], "atom2": ep2["atom"],
        })
    return bonds


# ---------------------------------------------------------------------------
# pocket constraint
# ---------------------------------------------------------------------------

def build_pocket_constraint(
    pocket_residues: list[str],
    protein_chains: list[str],
    peptide_entity: int,
) -> dict | None:
    """
    pocket_residues: list of "CHAIN:RESNUM" strings (e.g. ["A:9", "A:14"]).
    protein_chains: ordered list of chain IDs matching entity indices 1..N.
    peptide_entity: 1-based entity index of the binder (peptide).
    """
    chain_to_entity = {chain: idx + 1 for idx, chain in enumerate(protein_chains)}
    contact_residues = []
    for item in pocket_residues:
        if ":" not in item:
            continue
        chain, resnum = item.split(":", 1)
        entity = chain_to_entity.get(chain)
        if entity is None:
            continue
        try:
            pos = int(resnum)
        except ValueError:
            continue
        contact_residues.append({"entity": entity, "copy": 1, "position": pos})

    if not contact_residues:
        return None
    return {
        "binder_chain": {"entity": peptide_entity, "copy": 1},
        "contact_residues": contact_residues,
        "max_distance": 8.0,
    }


# ---------------------------------------------------------------------------
# main builder
# ---------------------------------------------------------------------------

def build_protenix_json(row: dict, msa_path: Path, local_msa_out: Path) -> dict:
    pdb_id = row["pdb_id"].lower()
    case_id = row.get("case_id") or f"{pdb_id}_{row['peptide_chain']}"
    protein_chains = split_items(row["protein_chains"])
    protein_lengths = [int(x) for x in split_items(row["protein_lengths"])]
    peptide_chain = row["peptide_chain"]
    peptide_seq_3letter = row["peptide_seq_3letter"].split()
    linker = row.get("linker", "")
    linker_parsed = parse_linker(linker)

    # split protein sequence by chain
    seq_blob = row["protein_seq_1letter"]
    if ";" in seq_blob:
        seq_parts = seq_blob.split(";")
    else:
        seq_parts, pos = [], 0
        for length in protein_lengths:
            seq_parts.append(seq_blob[pos:pos + length])
            pos += length
    if len(seq_parts) != len(protein_chains):
        raise ValueError(f"{case_id}: chain count {len(protein_chains)} != seq parts {len(seq_parts)}")
    protein_seq_by_chain = dict(zip(protein_chains, seq_parts))

    # pocket residues: prefer found_pdb_interaction_residues_aligned_to_pdbid
    pocket_raw = parse_literal_list(row.get("found_pdb_interaction_residues_aligned_to_pdbid", ""))
    if not pocket_raw:
        pocket_raw = parse_literal_list(row.get("pocket_residues", ""))
    pocket_residues = [str(x) for x in pocket_raw]

    # --- build sequences list ---
    sequences = []

    # protein chains (entity 1..N)
    for chain_id in protein_chains:
        seq = protein_seq_by_chain[chain_id]
        msa_dir = find_msa_dir(seq)
        entry: dict[str, Any] = {
            "sequence": seq,
            "count": 1,
            "modifications": [],
        }
        if msa_dir:
            unpaired = msa_dir / "unpairedMsa.a3m"
            paired = msa_dir / "pairedMsa.a3m"
            if unpaired.exists():
                entry["unpairedMsaPath"] = str(unpaired.resolve())
            if paired.exists():
                entry["pairedMsaPath"] = str(paired.resolve())
        else:
            paired_msa, unpaired_msa = write_single_sequence_msa(
                local_msa_out, case_id, f"protein_{chain_id}", seq
            )
            entry["pairedMsaPath"] = str(paired_msa)
            entry["unpairedMsaPath"] = str(unpaired_msa)
            print(
                f"  [warn] no MSA found for chain {chain_id} of {case_id}; "
                "using single-sequence local MSA",
                file=sys.stderr,
            )
        sequences.append({"proteinChain": entry})

    # peptide chain (entity N+1)
    pep_entry, orig_to_new, ligand_codes, connections = build_peptide_entry(
        peptide_seq_3letter, linker_parsed, case_id, local_msa_out
    )
    peptide_entity = len(sequences) + 1
    sequences.append({"proteinChain": pep_entry})

    # ligand chains (entity N+2, N+3, ...)
    ligand_entity_by_label: dict[str, int] = {}
    for idx, code in enumerate(ligand_codes, start=1):
        entity_idx = len(sequences) + 1
        label = "LIG" if len(ligand_codes) == 1 else f"LIG{idx}"
        ligand_entity_by_label[label] = entity_idx
        ligand_entity_by_label[f"LIG{idx}"] = entity_idx  # always register numbered form too
        sequences.append({"ligand": {"ligand": to_ligand_ccd_string([code]), "count": 1}})

    # --- covalent bonds ---
    covalent_bonds = build_covalent_bonds(
        connections, peptide_entity, ligand_entity_by_label, orig_to_new
    )

    # --- pocket constraint ---
    pocket = build_pocket_constraint(pocket_residues, protein_chains, peptide_entity)
    constraint: dict[str, Any] = {}
    if pocket:
        constraint["pocket"] = pocket

    result: dict[str, Any] = {
        "name": case_id,
        "sequences": sequences,
        "covalent_bonds": covalent_bonds,
    }
    if constraint:
        result["constraint"] = constraint
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Protenix input JSONs for epi benchmark")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--msa", type=Path, default=DEFAULT_MSA_PATH)
    parser.add_argument("--local-msa-out", type=Path, default=DEFAULT_LOCAL_MSA_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--case", help="Only process this case_id")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    with args.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    ok = skip = err = 0
    for row in rows:
        case_id = row.get("case_id") or f"{row['pdb_id'].lower()}_{row['peptide_chain']}"
        if args.case and case_id != args.case:
            continue
        out_path = args.out / f"{case_id}.json"
        if out_path.exists() and not args.force:
            skip += 1
            continue
        try:
            data = build_protenix_json(row, args.msa, args.local_msa_out)
            out_path.write_text(json.dumps([data], indent=2))
            print(f"  wrote {out_path.name}")
            ok += 1
        except Exception as e:
            print(f"  [error] {case_id}: {e}", file=sys.stderr)
            err += 1

    print(f"\ndone: {ok} written, {skip} skipped, {err} errors")


if __name__ == "__main__":
    main()
