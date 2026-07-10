#!/usr/bin/env python3
"""
Prepare cyclic benchmark inputs for structllm_v2.

This script reads the curated cyclic benchmark table and ground-truth CIF
structures, then writes:

  benchmark/cyclic/pepdb/{case}/
    job_info.json
    {pdb_id}.cif
    complex.pdb
    complex_fixed.pdb
    protein.pdb
    peptide.pdb
    pocket.pdb
    peptide_pocket.pdb

  benchmark/cyclic/pure_af3_epi/input/{case}.json
    Full AF3 JSON with receptor chains first and cyclic peptide last.

  benchmark/cyclic/cases/{case}/case.json
    CaseConfig-compatible input for structllm_v2.

The hand-curated linker reference xlsx is treated as read-only. It is loaded
only for consistency reporting; all epitope residues come from the curated CSV
column `pocket_residues`, which was computed from the real CIF structures.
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
import shutil
import sys
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pandas is required to run this script") from exc

try:
    from Bio.PDB import MMCIFParser, PDBIO, Select
except ImportError as exc:  # pragma: no cover
    raise SystemExit("biopython is required to run this script") from exc


REPO_ROOT = Path(__file__).resolve().parents[3]
CYCLIC_ROOT = REPO_ROOT / "benchmark" / "cyclic"
DEFAULT_TABLE = CYCLIC_ROOT / "pure_af3_epi" / "cyclic_benchmark_with_features_v4.csv"
DEFAULT_LINKER_XLSX = CYCLIC_ROOT / "pure_af3_epi" / "linker_af_refer.xlsx"
DEFAULT_CIF_DIR = Path("/data/kelsey/code/agent/claudata/outputs/cyclic_short_structures")
DEFAULT_MSA_OUTPUT = CYCLIC_ROOT / "prot_msa" / "output"
DEFAULT_MSA_PATH = CYCLIC_ROOT / "prot_msa" / "msa_path"
DEFAULT_PEPDB = CYCLIC_ROOT / "pepdb"
DEFAULT_CASES = CYCLIC_ROOT / "cases"
DEFAULT_AF3_INPUT = CYCLIC_ROOT / "pure_af3_epi" / "input"
DEFAULT_CCD_PICKLE = (
    Path("/data/kelsey/code/alphafold3-localversion")
    / "alphafold3"
    / "constants"
    / "converters"
    / "ccd.pickle"
)

AF3_PATH = "/data/kelsey/code/alphafold3-epitope/run_alphafold.py"
AF3_ENV = "localaf3"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

CCD_CACHE: dict[str, Any] | None = None


def load_ccd() -> dict[str, Any]:
    global CCD_CACHE
    if CCD_CACHE is None:
        with DEFAULT_CCD_PICKLE.open("rb") as handle:
            CCD_CACHE = pickle.load(handle)
    return CCD_CACHE


@dataclass
class CaseRow:
    case_name: str
    pdb_id: str
    peptide_chain: str
    protein_chains: list[str]
    protein_lengths: list[int]
    protein_seq_by_chain: dict[str, str]
    peptide_seq_1letter: str
    peptide_seq_3letter: list[str]
    peptide_length: int
    peptide_struct_length: int
    pocket_residues: list[str]
    must_contact: list[int]
    linker_af: str
    is_cyclic: bool
    is_monocyclic: int | str
    resolution: float | None


class ChainSelect(Select):
    def __init__(self, chain_ids: set[str]):
        self.chain_ids = chain_ids

    def accept_chain(self, chain) -> bool:
        return chain.id in self.chain_ids


class PocketSelect(Select):
    def __init__(self, pocket_by_chain: dict[str, set[int]]):
        self.pocket_by_chain = pocket_by_chain

    def accept_chain(self, chain) -> bool:
        return chain.id in self.pocket_by_chain

    def accept_residue(self, residue) -> bool:
        parent = residue.get_parent()
        return residue.id[1] in self.pocket_by_chain.get(parent.id, set())


def safe_chain_map(case: CaseRow) -> dict[str, str]:
    """Map source chain IDs to PDB-safe one-character IDs.

    Most cyclic benchmark chains already have single-character IDs. A few RCSB
    assemblies use IDs such as "AAA", which cannot be written in PDB format.
    Generated PDB helper files therefore use this map, while CIF/job_info keep
    the original source chain IDs.
    """
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    source = list(case.protein_chains) + [case.peptide_chain]
    used: set[str] = set()
    out: dict[str, str] = {}
    next_idx = 0
    for ch in source:
        if len(ch) == 1 and ch not in used:
            out[ch] = ch
            used.add(ch)
            continue
        while next_idx < len(letters) and letters[next_idx] in used:
            next_idx += 1
        if next_idx >= len(letters):
            raise ValueError(f"{case.case_name}: too many chains for PDB-safe IDs")
        out[ch] = letters[next_idx]
        used.add(letters[next_idx])
        next_idx += 1
    return out


def _parse_literal_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    s = str(value).strip()
    if not s or s == "MISSING":
        return []
    parsed = ast.literal_eval(s)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list literal, got: {value!r}")
    return parsed


def _split_semicolon(value: Any) -> list[str]:
    return [x for x in str(value).split(";") if x]


def _case_name(pdb_id: str, peptide_chain: str) -> str:
    return f"{str(pdb_id).lower()}_{str(peptide_chain)}"


def _protein_seq_by_chain(row: pd.Series, chains: list[str], lengths: list[int]) -> dict[str, str]:
    seq_blob = str(row["protein_seq_1letter"])
    if ";" in seq_blob:
        parts = seq_blob.split(";")
    else:
        parts = []
        pos = 0
        for ln in lengths:
            parts.append(seq_blob[pos:pos + ln])
            pos += ln
    if len(parts) != len(chains):
        raise ValueError(
            f"{row['pdb_id']}_{row['peptide_chain']}: protein chain count "
            f"{len(chains)} != sequence parts {len(parts)}"
        )
    return {ch: seq for ch, seq in zip(chains, parts)}


def read_table(path: Path) -> list[CaseRow]:
    df = pd.read_csv(path)
    rows: list[CaseRow] = []
    for _, row in df.iterrows():
        pdb_id = str(row["pdb_id"]).lower()
        peptide_chain = str(row["peptide_chain"])
        protein_chains = _split_semicolon(row["protein_chains"])
        protein_lengths = [int(x) for x in _split_semicolon(row["protein_lengths"])]
        pocket = [str(x) for x in _parse_literal_list(row["pocket_residues"])]
        must_contact = [int(x) for x in _parse_literal_list(row["must_contact"])]
        peptide_seq_3 = str(row["peptide_seq_3letter"]).split()
        rows.append(CaseRow(
            case_name=_case_name(pdb_id, peptide_chain),
            pdb_id=pdb_id,
            peptide_chain=peptide_chain,
            protein_chains=protein_chains,
            protein_lengths=protein_lengths,
            protein_seq_by_chain=_protein_seq_by_chain(row, protein_chains, protein_lengths),
            peptide_seq_1letter=str(row["peptide_seq_1letter"]),
            peptide_seq_3letter=peptide_seq_3,
            peptide_length=int(row["peptide_length"]),
            peptide_struct_length=int(row["peptide_struct_length"]),
            pocket_residues=pocket,
            must_contact=must_contact,
            linker_af=str(row["linker_af"]),
            is_cyclic=bool(row["is_cyclic"]),
            is_monocyclic=row["is_monocyclic"],
            resolution=(
                None if pd.isna(row.get("resolution"))
                else float(row.get("resolution"))
            ),
        ))
    return rows


def seq_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def load_templates(hash_dir: Path) -> list:
    pkl_path = hash_dir / "templates.pkl"
    if not pkl_path.exists():
        return []
    with pkl_path.open("rb") as handle:
        templates = pickle.load(handle)
    out = []
    for item in templates:
        out.append({
            "mmcif": item["mmcif"],
            "queryIndices": item["queryIndices"],
            "templateIndices": item["templateIndices"],
        })
    return out


def load_protein_entry(msa_path: Path, case: CaseRow, chain_id: str) -> dict[str, Any]:
    sequence = case.protein_seq_by_chain[chain_id]
    hash_dir = msa_path / seq_hash(sequence)
    if hash_dir.exists():
        return {
            "id": chain_id,
            "sequence": sequence,
            "unpairedMsaPath": str((hash_dir / "unpairedMsa.a3m").resolve()),
            "pairedMsaPath": str((hash_dir / "pairedMsa.a3m").resolve()),
            "templates": load_templates(hash_dir),
            "modifications": [],
        }
    return {
        "id": chain_id,
        "sequence": sequence,
        "unpairedMsa": f">seq\n{sequence}",
        "pairedMsa": f">seq\n{sequence}",
        "templates": [],
        "modifications": [],
    }


def aa3_to_aa1(aa3: str) -> str:
    aa3 = aa3.strip().upper()
    ccd_info = load_ccd().get(aa3)
    if ccd_info:
        values = ccd_info.get("_chem_comp.one_letter_code", ())
        if values:
            aa1 = str(values[0]).strip().upper()
            if len(aa1) == 1 and aa1.isalpha() and aa1 != "?":
                return aa1
            if aa1 == "?":
                return "X"
    if aa3 in AA3_TO_1:
        return AA3_TO_1[aa3]
    return "X"


def is_standard_aa3(aa3: str) -> bool:
    return aa3.strip().upper() in AA3_TO_1


def parse_linker_af(linker_af: str) -> tuple[list[tuple[int, str]], list[str], list[tuple[str, str]]] | None:
    """Parse v4 linker_af into mutations, ligand codes, and connection pairs.

    Returns:
        (mutations, ligand_codes, connections)
        mutations: [(original_peptide_pos, replacement_or_None), ...]
        ligand_codes: ["S2H", ...]
        connections: [("P3-CB", "LIG-S1"), ...]
    """
    s = str(linker_af).strip()
    if not s or s == "0" or s.upper() == "COMPLICATED":
        return None
    parts = s.split(";")
    if len(parts) != 3:
        return None
    mut_part, ligand_part, conn_part = parts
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

    ligand_codes = [x.strip() for x in ligand_part.split(",") if x.strip()]
    m = re.fullmatch(r"\[(.*)\]", conn_part.strip())
    if not m:
        return None
    connections = []
    conn_body = m.group(1).strip()
    if conn_body:
        for token in conn_body.split(","):
            if "|" not in token:
                return None
            left, right = [x.strip() for x in token.split("|", 1)]
            connections.append((left, right))
    return mutations, ligand_codes, connections


def apply_linker_to_peptide(case: CaseRow) -> dict[str, Any]:
    """Build peptide/ligand AF3 entities from linker_af.

    `linker_af` P-indices refer to the original peptide sequence before
    deletions. BondedAtomPairs must use positions in the final AF3 peptide
    sequence, so this function keeps an original-position -> new-position map.
    """
    parsed = parse_linker_af(case.linker_af)
    original = [x.strip().upper() for x in case.peptide_seq_3letter]
    mutation_map = {pos: repl for pos, repl in (parsed[0] if parsed else [])}

    final_aa3: list[str] = []
    orig_to_new: dict[int, int] = {}
    for orig_pos, aa3 in enumerate(original, start=1):
        repl = mutation_map.get(orig_pos)
        if repl == "NONE":
            continue
        final_aa3.append(repl if repl else aa3)
        orig_to_new[orig_pos] = len(final_aa3)

    sequence = "".join(aa3_to_aa1(x) for x in final_aa3)
    modifications = [
        {"ptmType": aa3, "ptmPosition": idx}
        for idx, aa3 in enumerate(final_aa3, start=1)
        if not is_standard_aa3(aa3)
    ]
    peptide = {
        "id": case.peptide_chain,
        "sequence": sequence,
        "unpairedMsa": f"\n{sequence}",
        "pairedMsa": f"\n{sequence}",
        "templates": [],
        "modifications": modifications,
    }

    return {
        "peptide": peptide,
        "orig_to_new": orig_to_new,
        "final_aa3": final_aa3,
        "ligand_codes": parsed[1] if parsed else [],
        "connections": parsed[2] if parsed else [],
        "status": "ok" if parsed else "no_linker_bonds",
    }


def remap_atom_ref(ref: str, pep_id: str, ligand_id_by_label: dict[str, str], orig_to_new: dict[int, int]) -> list[Any]:
    m = re.fullmatch(r"P(\d+)-(.+)", ref.strip())
    if m:
        orig_pos = int(m.group(1))
        if orig_pos not in orig_to_new:
            raise ValueError(f"bond references deleted peptide position P{orig_pos}")
        return [pep_id, orig_to_new[orig_pos], m.group(2)]
    m = re.fullmatch(r"LIG(\d*)-(.+)", ref.strip())
    if m:
        label = f"LIG{m.group(1)}" if m.group(1) else "LIG"
        if label == "LIG" and label not in ligand_id_by_label:
            label = "LIG1"
        if label not in ligand_id_by_label:
            raise ValueError(f"bond references unknown ligand {label}")
        return [ligand_id_by_label[label], 1, m.group(2)]
    raise ValueError(f"unrecognised atom reference: {ref}")


def build_af3_json(case: CaseRow, msa_path: Path) -> dict[str, Any]:
    sequences = []
    for chain_id in case.protein_chains:
        sequences.append({"protein": load_protein_entry(msa_path, case, chain_id)})
    peptide_data = apply_linker_to_peptide(case)
    sequences.append({"protein": peptide_data["peptide"]})

    # Renumber chain IDs sequentially to align with CaseConfig asym_id:
    # receptor chains are 1..N and peptide is N+1.
    orig_to_new = {}
    for i, seq in enumerate(sequences):
        entry = seq["protein"]
        orig_to_new[entry["id"]] = LETTERS[i]
        entry["id"] = LETTERS[i]

    pep_id = orig_to_new[case.peptide_chain]
    next_chain_idx = len(sequences)
    ligand_id_by_label: dict[str, str] = {}
    for idx, code in enumerate(peptide_data["ligand_codes"], start=1):
        label = "LIG" if len(peptide_data["ligand_codes"]) == 1 else f"LIG{idx}"
        if len(peptide_data["ligand_codes"]) > 1:
            ligand_id_by_label[f"LIG{idx}"] = LETTERS[next_chain_idx]
        else:
            ligand_id_by_label["LIG"] = LETTERS[next_chain_idx]
            ligand_id_by_label["LIG1"] = LETTERS[next_chain_idx]
        sequences.append({"ligand": {"id": LETTERS[next_chain_idx], "ccdCodes": [code]}})
        orig_to_new[label] = LETTERS[next_chain_idx]
        next_chain_idx += 1

    bonded_atom_pairs = []
    for left, right in peptide_data["connections"]:
        try:
            bonded_atom_pairs.append([
                remap_atom_ref(left, pep_id, ligand_id_by_label, peptide_data["orig_to_new"]),
                remap_atom_ref(right, pep_id, ligand_id_by_label, peptide_data["orig_to_new"]),
            ])
        except ValueError:
            pass

    data = {
        "name": case.case_name,
        "sequences": sequences,
        "modelSeeds": [42],
        "dialect": "alphafold3",
        "version": 1,
    }
    if bonded_atom_pairs:
        data["bondedAtomPairs"] = bonded_atom_pairs
    return data


def _copy_cif(src: Path, dst: Path, force: bool) -> None:
    if dst.exists() and not force:
        return
    shutil.copy2(src, dst)


def write_selected_pdb(
    structure,
    out_path: Path,
    selector: Select,
    force: bool,
    chain_id_map: dict[str, str] | None = None,
) -> None:
    if out_path.exists() and not force:
        return
    if chain_id_map:
        structure = copy.deepcopy(structure)
        for model in structure:
            pending = [
                (idx, chain, chain.id, chain_id_map[chain.id])
                for idx, chain in enumerate(model)
                if chain.id in chain_id_map
            ]
            # Bio.PDB warns if a chain is renamed to an ID already used by a
            # sibling. Use temporary IDs first, then assign final safe IDs.
            for idx, chain, _source_id, _target_id in pending:
                chain.id = f"_{idx}"
            for _idx, chain, _source_id, target_id in pending:
                chain.id = target_id
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_path), selector)


def pocket_lookup(
    pocket_residues: list[str],
    chain_id_map: dict[str, str] | None = None,
) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for item in pocket_residues:
        chain, resid = item.split(":", 1)
        if chain_id_map:
            chain = chain_id_map.get(chain, chain)
        out.setdefault(chain, set()).add(int(resid))
    return out


def chain_sequence_from_structure(chain) -> str:
    seq = []
    for residue in chain:
        if residue.id[0] != " ":
            seq.append("X")
        else:
            seq.append(AA3_TO_1.get(residue.resname, "X"))
    return "".join(seq)


def build_job_info(case: CaseRow, structure) -> dict[str, Any]:
    model = structure[0]
    pdb_map = safe_chain_map(case)
    peptide_data = apply_linker_to_peptide(case)
    af3_must_contact = [
        peptide_data["orig_to_new"][pos]
        for pos in case.must_contact
        if pos in peptide_data["orig_to_new"]
    ]
    info: dict[str, Any] = {}
    for chain_id in case.protein_chains:
        seq_len = case.protein_lengths[case.protein_chains.index(chain_id)]
        if chain_id in model:
            struct_length = len([r for r in model[chain_id] if r.id[0] == " "])
        else:
            struct_length = 0
        info[chain_id] = {
            "id": chain_id,
            "sequence": case.protein_seq_by_chain[chain_id],
            "has_ncaa": False,
            "positions": [],
            "types": [],
            "length": int(seq_len),
            "struct_length": int(struct_length),
        }

    info[case.peptide_chain] = {
        "id": case.peptide_chain,
        "sequence": case.peptide_seq_1letter,
        "sequence_3letter": case.peptide_seq_3letter,
        "has_ncaa": "X" in case.peptide_seq_1letter,
        "positions": [
            i + 1
            for i, aa in enumerate(case.peptide_seq_1letter)
            if aa == "X"
        ],
        "types": [
            case.peptide_seq_3letter[i]
            for i, aa in enumerate(case.peptide_seq_1letter)
            if aa == "X" and i < len(case.peptide_seq_3letter)
        ],
        "length": case.peptide_length,
        "struct_length": case.peptide_struct_length,
    }
    info.update({
        "job_name": case.case_name,
        "pdb_id": case.pdb_id,
        "peptide_chains": case.peptide_chain,
        "protein_chains": ":".join(case.protein_chains),
        "pocket_residues": case.pocket_residues,
        "must_contact": case.must_contact,
        "af3_must_contact": af3_must_contact,
        "is_cyclic": case.is_cyclic,
        "is_monocyclic": case.is_monocyclic,
        "linker_af": case.linker_af,
        "resolution": case.resolution,
        "pdb_chain_map": pdb_map,
    })
    return info


def write_pepdb_case(case: CaseRow, cif_dir: Path, pepdb_dir: Path, force: bool) -> dict[str, Any]:
    cif_path = cif_dir / f"{case.case_name}.cif"
    if not cif_path.exists():
        raise FileNotFoundError(cif_path)

    out_dir = pepdb_dir / case.case_name
    out_dir.mkdir(parents=True, exist_ok=True)

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(case.case_name, str(cif_path))

    _copy_cif(cif_path, out_dir / f"{case.pdb_id}.cif", force)
    receptor = set(case.protein_chains)
    peptide = {case.peptide_chain}
    complex_chains = receptor | peptide
    pdb_map = safe_chain_map(case)
    receptor_safe = {pdb_map[ch] for ch in receptor}
    peptide_safe = {pdb_map[ch] for ch in peptide}
    complex_safe = receptor_safe | peptide_safe
    pocket_safe = pocket_lookup(case.pocket_residues, pdb_map)

    write_selected_pdb(
        structure, out_dir / "complex.pdb", ChainSelect(complex_safe), force, pdb_map
    )
    write_selected_pdb(
        structure, out_dir / "complex_fixed.pdb", ChainSelect(complex_safe), force, pdb_map
    )
    write_selected_pdb(
        structure, out_dir / "protein.pdb", ChainSelect(receptor_safe), force, pdb_map
    )
    write_selected_pdb(
        structure, out_dir / "peptide.pdb", ChainSelect(peptide_safe), force, pdb_map
    )
    write_selected_pdb(
        structure, out_dir / "pocket.pdb", PocketSelect(pocket_safe), force, pdb_map
    )
    write_selected_pdb(
        structure,
        out_dir / "peptide_pocket.pdb",
        (
            ChainSelect(peptide_safe)
            if not pocket_safe
            else _PeptidePocketSelect(peptide_safe, pocket_safe)
        ),
        force,
        pdb_map,
    )

    job_info = build_job_info(case, structure)
    job_path = out_dir / "job_info.json"
    if force or not job_path.exists():
        job_path.write_text(json.dumps(job_info, indent=2))
    return job_info


class _PeptidePocketSelect(Select):
    def __init__(self, peptide_chains: set[str], pocket_by_chain: dict[str, set[int]]):
        self.peptide_chains = peptide_chains
        self.pocket_by_chain = pocket_by_chain

    def accept_chain(self, chain) -> bool:
        return chain.id in self.peptide_chains or chain.id in self.pocket_by_chain

    def accept_residue(self, residue) -> bool:
        chain_id = residue.get_parent().id
        if chain_id in self.peptide_chains:
            return True
        return residue.id[1] in self.pocket_by_chain.get(chain_id, set())


def map_epitope_to_asym(case: CaseRow) -> list[list[int]]:
    chain_to_asym = {ch: i + 1 for i, ch in enumerate(case.protein_chains)}
    out = []
    for item in case.pocket_residues:
        chain, resid = item.split(":", 1)
        if chain not in chain_to_asym:
            raise ValueError(f"{case.case_name}: pocket chain {chain} not in protein_chains")
        out.append([chain_to_asym[chain], int(resid)])
    return out


def default_param_space() -> dict[str, dict[str, Any]]:
    # Names match ForceParams fields, not environment variable names.
    return {
        "eta": {"default": 20.0, "min": 0.0, "max": 60.0, "type": "float"},
        "d_approach": {"default": 10.0, "min": 0.0, "max": 25.0, "type": "float"},
        "d0": {"default": 5.0, "min": 2.0, "max": 15.0, "type": "float"},
        "tmin": {"default": 20.0, "min": 1.0, "max": 40.0, "type": "float"},
        "whs": {"default": 10.0, "min": 0.0, "max": 30.0, "type": "float"},
        "margin": {"default": 0.0, "min": -10.0, "max": 5.0, "type": "float"},
        "rclash": {"default": 2.5, "min": 2.0, "max": 3.5, "type": "float"},
        "wclash": {"default": 80.0, "min": 20.0, "max": 200.0, "type": "float"},
        "clash_tmin": {"default": 40.0, "min": 5.0, "max": 80.0, "type": "float"},
        "num_diffusion_steps": {"default": 200, "min": 100, "max": 500, "type": "int"},
    }


def write_case_json(
    case: CaseRow,
    cases_dir: Path,
    af3_input_dir: Path,
    pepdb_dir: Path,
    force: bool,
) -> dict[str, Any]:
    rec_asym = list(range(1, len(case.protein_chains) + 1))
    pep_asym = len(case.protein_chains) + 1
    peptide_data = apply_linker_to_peptide(case)
    af3_must_contact = [
        peptide_data["orig_to_new"][pos]
        for pos in case.must_contact
        if pos in peptide_data["orig_to_new"]
    ]
    sar_weights = {str(i): 2.5 for i in af3_must_contact}
    data = {
        "case_id": case.case_name,
        "description": f"Cyclic peptide benchmark case {case.case_name}",
        "pep_asym_id": pep_asym,
        "epi_asym_ids": rec_asym,
        "rec_chains": rec_asym,
        "epitope_residues": map_epitope_to_asym(case),
        "sar_weights": sar_weights,
        "sar_table": [],
        "sar_notes": "must_contact residues derived from ground-truth cyclic complex contacts",
        "parent_ic50": "",
        "scoring": {
            "clash_cutoff_aa": 2.5,
            "max_clash_frac": 0.3,
            "clash_atoms_per_res": 3,
            "com_filter_factor": 1.2,
            "crit_lambda": 0.5,
            "ca_filter_dist": 5.0,
            "contact_cutoff": 4.0,
            "min_rec_atoms": 3,
            "must_contact": af3_must_contact,
            "must_not_contact": [],
        },
        "af3_json": str((af3_input_dir / f"{case.case_name}.json").resolve()),
        "af3_path": AF3_PATH,
        "af3_env": AF3_ENV,
        "param_space": default_param_space(),
        "baseline": {
            "rank_score": 0.0,
            "params": {
                "eta": 20.0,
                "d_approach": 10.0,
                "d0": 5.0,
                "tmin": 20.0,
                "whs": 10.0,
                "margin": 0.0,
                "rclash": 2.5,
                "wclash": 80.0,
                "clash_tmin": 40.0,
                "num_diffusion_steps": 200,
            },
        },
        "n_seeds_per_round": 20,
        "n_samples_per_seed": 5,
        "uaa_fraction": (
            case.peptide_seq_1letter.count("X") / max(1, len(case.peptide_seq_1letter))
        ),
        "gt_cif": str((pepdb_dir / case.case_name / f"{case.pdb_id}.cif").resolve()),
        "gt_protein_chain": ":".join(case.protein_chains),
        "gt_peptide_chain": case.peptide_chain,
        "cyclic": {
            "is_cyclic": case.is_cyclic,
            "is_monocyclic": case.is_monocyclic,
            "linker_af": case.linker_af,
            "peptide_seq_3letter": case.peptide_seq_3letter,
            "af3_peptide_seq_3letter": peptide_data["final_aa3"],
            "peptide_position_map": peptide_data["orig_to_new"],
            "must_contact_original": case.must_contact,
            "must_contact_af3": af3_must_contact,
        },
    }
    out_dir = cases_dir / case.case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "case.json"
    if force or not out_path.exists():
        out_path.write_text(json.dumps(data, indent=2))
    return data


def write_af3_input(case: CaseRow, msa_path: Path, af3_input_dir: Path, force: bool) -> dict[str, Any]:
    af3_input_dir.mkdir(parents=True, exist_ok=True)
    data = build_af3_json(case, msa_path)
    out_path = af3_input_dir / f"{case.case_name}.json"
    if force or not out_path.exists():
        out_path.write_text(json.dumps(data, indent=2))
    return data


def load_linker_reference(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_excel(path)
    if "ID" not in df.columns or "peptide_chain_id" not in df.columns:
        return set()
    return {
        _case_name(str(row["ID"]).lower(), str(row["peptide_chain_id"])).lower()
        for _, row in df.iterrows()
    }


def validate_outputs(cases_dir: Path) -> tuple[int, list[str]]:
    sys.path.insert(0, str(REPO_ROOT))
    from cases.schema import load_case

    errors = []
    count = 0
    for path in sorted(cases_dir.glob("*/case.json")):
        try:
            load_case(path)
            count += 1
        except Exception as exc:  # pragma: no cover
            errors.append(f"{path}: {exc}")
    return count, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--linker-xlsx", type=Path, default=DEFAULT_LINKER_XLSX)
    parser.add_argument("--cif-dir", type=Path, default=DEFAULT_CIF_DIR)
    parser.add_argument("--msa-output", type=Path, default=DEFAULT_MSA_OUTPUT)
    parser.add_argument("--msa-path", type=Path, default=DEFAULT_MSA_PATH)
    parser.add_argument("--pepdb-dir", type=Path, default=DEFAULT_PEPDB)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--af3-input-dir", type=Path, default=DEFAULT_AF3_INPUT)
    parser.add_argument("--cases", nargs="*", help="Optional subset like 10sb_D 24hr_I")
    parser.add_argument("--force", action="store_true", help="Overwrite existing generated files")
    parser.add_argument("--dry-run", action="store_true", help="Report planned work without writing")
    args = parser.parse_args()

    rows = read_table(args.table)
    if args.cases:
        wanted = {x.lower() for x in args.cases}
        rows = [r for r in rows if r.case_name.lower() in wanted]

    xlsx_cases = load_linker_reference(args.linker_xlsx)
    manifest = []
    missing_cif = []
    xlsx_mismatch = []

    for case in rows:
        if not (args.cif_dir / f"{case.case_name}.cif").exists():
            missing_cif.append(case.case_name)
            continue
        if xlsx_cases and case.case_name.lower() not in xlsx_cases:
            xlsx_mismatch.append(case.case_name)
        if args.dry_run:
            continue
        args.pepdb_dir.mkdir(parents=True, exist_ok=True)
        args.cases_dir.mkdir(parents=True, exist_ok=True)
        args.af3_input_dir.mkdir(parents=True, exist_ok=True)
        write_pepdb_case(case, args.cif_dir, args.pepdb_dir, args.force)
        write_af3_input(case, args.msa_path, args.af3_input_dir, args.force)
        write_case_json(case, args.cases_dir, args.af3_input_dir, args.pepdb_dir, args.force)
        manifest.append({
            "case": case.case_name,
            "pdb_id": case.pdb_id,
            "peptide_chain": case.peptide_chain,
            "protein_chains": ":".join(case.protein_chains),
            "n_pocket_residues": len(case.pocket_residues),
            "n_must_contact": len(case.must_contact),
        })

    print(f"rows selected       : {len(rows)}")
    print(f"missing CIF         : {len(missing_cif)}")
    print(f"not present in xlsx : {len(xlsx_mismatch)}")
    if missing_cif:
        print("missing CIF examples:", ", ".join(missing_cif[:10]))
    if xlsx_mismatch:
        print("xlsx mismatch examples:", ", ".join(xlsx_mismatch[:10]))

    if args.dry_run:
        return 0

    manifest_path = CYCLIC_ROOT / "scripts" / "cyclic_inputs_manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case", "pdb_id", "peptide_chain", "protein_chains",
                "n_pocket_residues", "n_must_contact",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest)

    loaded, errors = validate_outputs(args.cases_dir)
    print(f"written pepdb       : {len(manifest)}")
    print(f"case.json loadable  : {loaded}")
    print(f"manifest            : {manifest_path}")
    if errors:
        print("case load errors:")
        for err in errors[:20]:
            print("  ", err)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
