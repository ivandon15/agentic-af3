#!/usr/bin/env python3
"""
Prepare naturalbinder-epiwrong benchmark inputs.

Reads nb_epiwrong_benchmark.csv and writes:

  benchmark/naturalbinder_epiwrong/pure_af3_epi/input/{case}.json
  benchmark/naturalbinder_epiwrong/cases/{case}/case.json
  benchmark/naturalbinder_epiwrong/pepdb/{pdb_id}/...
  benchmark/naturalbinder_epiwrong/prot_msa/msa_path/{sha256}/...
  benchmark/naturalbinder_epiwrong/nb_epiwrong_inputs_manifest.csv

Cases intentionally disable SAR and peptide must-contact constraints:

  case.json["sar_weights"] = {}
  case.json["scoring"]["must_contact"] = []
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
NB_ROOT = REPO_ROOT / "benchmark" / "naturalbinder_epiwrong"
DEFAULT_TABLE = NB_ROOT / "nb_epiwrong_benchmark.csv"
DEFAULT_PEPDB = NB_ROOT / "pepdb"
DEFAULT_CASES = NB_ROOT / "cases"
DEFAULT_PROT_MSA = NB_ROOT / "prot_msa"
DEFAULT_MSA_PATH = DEFAULT_PROT_MSA / "msa_path"
DEFAULT_AF3_INPUT = NB_ROOT / "pure_af3_epi" / "input"
DEFAULT_MANIFEST = NB_ROOT / "nb_epiwrong_inputs_manifest.csv"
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


@dataclass
class CaseRow:
    case_name: str
    pdb_id: str
    peptide_chain: str
    protein_chains: list[str]
    protein_lengths: list[int]
    protein_seq_by_chain: dict[str, str]
    protein_descriptions: list[str]
    peptide_seq_1letter: str
    peptide_seq_3letter: list[str]
    peptide_length: int
    peptide_struct_length: int
    query_pocket_residues: list[str]
    natural_pocket_residues: list[str]
    linker_af: str
    is_cyclic: bool
    is_monocyclic: int | str
    resolution: float | None
    source_set: str
    found_pdbid: str
    found_pdb_protein_chain: str
    found_pdb_binder_chain: str
    alignment_status: str


def parse_literal_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list literal, got {value!r}")
    return parsed


def split_items(value: Any) -> list[str]:
    text = "" if value is None else str(value).strip()
    if not text or text.lower() == "nan":
        return []
    sep = ";" if ";" in text else ":"
    return [item for item in text.split(sep) if item]


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_optional_float(value: Any) -> float | None:
    text = "" if value is None else str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return float(text)


def protein_seq_by_chain(row: dict[str, str], chains: list[str], lengths: list[int]) -> dict[str, str]:
    seq_blob = row["protein_seq_1letter"]
    parts = seq_blob.split(";") if ";" in seq_blob else []
    if not parts:
        pos = 0
        for length in lengths:
            parts.append(seq_blob[pos:pos + length])
            pos += length
    if len(parts) != len(chains):
        raise ValueError(
            f"{row['pdb_id']}_{row['peptide_chain']}: protein chain count "
            f"{len(chains)} != sequence parts {len(parts)}"
        )
    return {chain: seq for chain, seq in zip(chains, parts)}


def read_table(path: Path) -> list[CaseRow]:
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            pdb_id = row["pdb_id"].lower()
            peptide_chain = row["peptide_chain"]
            protein_chains = split_items(row["protein_chains"])
            protein_lengths = [int(x) for x in split_items(row["protein_lengths"])]
            natural_pocket = [
                str(x)
                for x in parse_literal_list(row["found_pdb_interaction_residues_aligned_to_pdbid"])
            ]
            if not natural_pocket:
                natural_pocket = [str(x) for x in parse_literal_list(row["pocket_residues"])]
            rows.append(CaseRow(
                case_name=row.get("case_id") or f"{pdb_id}_{peptide_chain}",
                pdb_id=pdb_id,
                peptide_chain=peptide_chain,
                protein_chains=protein_chains,
                protein_lengths=protein_lengths,
                protein_seq_by_chain=protein_seq_by_chain(row, protein_chains, protein_lengths),
                protein_descriptions=split_items(row.get("protein_descriptions", "")),
                peptide_seq_1letter=row["peptide_seq_1letter"],
                peptide_seq_3letter=row["peptide_seq_3letter"].split(),
                peptide_length=int(row["peptide_length"]),
                peptide_struct_length=int(row["peptide_struct_length"]),
                query_pocket_residues=[str(x) for x in parse_literal_list(row["pocket_residues"])],
                natural_pocket_residues=natural_pocket,
                linker_af=row.get("linker_af", ""),
                is_cyclic=parse_bool(row.get("is_cyclic")),
                is_monocyclic=row.get("is_monocyclic", ""),
                resolution=parse_optional_float(row.get("resolution")),
                source_set=row.get("source_set", ""),
                found_pdbid=row.get("found_pdbid", "").upper(),
                found_pdb_protein_chain=row.get("found_pdb_protein_chain", ""),
                found_pdb_binder_chain=row.get("found_pdb_binder_chain", ""),
                alignment_status=row.get("alignment_status", ""),
            ))
    return rows


def load_ccd() -> dict[str, Any]:
    global CCD_CACHE
    if CCD_CACHE is None:
        with DEFAULT_CCD_PICKLE.open("rb") as handle:
            CCD_CACHE = pickle.load(handle)
    return CCD_CACHE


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
    return AA3_TO_1.get(aa3, "X")


def is_standard_aa3(aa3: str) -> bool:
    return aa3.strip().upper() in AA3_TO_1


def seq_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


def source_msa_roots() -> list[Path]:
    return [
        REPO_ROOT / "benchmark" / "cyclic" / "prot_msa" / "msa_path",
        REPO_ROOT / "benchmark" / "linear" / "prot_msa" / "msa_path",
        REPO_ROOT / "benchmark" / "natural_ala_db" / "prot_msa" / "msa_path",
    ]


def ensure_msa_link(sequence: str, msa_path: Path) -> Path | None:
    digest = seq_hash(sequence)
    dest = msa_path / digest
    if dest.exists():
        return dest
    for root in source_msa_roots():
        src = root / digest
        if src.exists():
            msa_path.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(src.resolve(), dest, target_is_directory=True)
            except FileExistsError:
                pass
            return dest
    return None


def load_templates(hash_dir: Path) -> list[dict[str, Any]]:
    pkl_path = hash_dir / "templates.pkl"
    if not pkl_path.exists():
        return []
    with pkl_path.open("rb") as handle:
        templates = pickle.load(handle)
    return [
        {
            "mmcif": item["mmcif"],
            "queryIndices": item["queryIndices"],
            "templateIndices": item["templateIndices"],
        }
        for item in templates
    ]


def load_protein_entry(msa_path: Path, case: CaseRow, chain_id: str) -> dict[str, Any]:
    sequence = case.protein_seq_by_chain[chain_id]
    hash_dir = ensure_msa_link(sequence, msa_path)
    if hash_dir and hash_dir.exists():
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


def parse_linker_af(linker_af: str) -> tuple[list[tuple[int, str]], list[str], list[tuple[str, str]]] | None:
    text = str(linker_af).strip()
    if not text or text == "0" or text.lower() == "nan" or text.upper() == "COMPLICATED":
        return None
    parts = text.split(";")
    if len(parts) != 3:
        return None
    mut_part, ligand_part, conn_part = parts
    mutations: list[tuple[int, str]] = []
    if mut_part.strip():
        for token in re.split(r"[\\/]", mut_part.strip()):
            token = token.strip()
            if not token:
                continue
            match = re.fullmatch(r"P(\d+)->(.+)", token)
            if not match:
                return None
            mutations.append((int(match.group(1)), match.group(2).strip().upper()))
    ligand_codes = [x.strip() for x in ligand_part.split(",") if x.strip()]
    match = re.fullmatch(r"\[(.*)\]", conn_part.strip())
    if not match:
        return None
    connections = []
    conn_body = match.group(1).strip()
    if conn_body:
        for token in conn_body.split(","):
            if "|" not in token:
                return None
            left, right = [x.strip() for x in token.split("|", 1)]
            connections.append((left, right))
    return mutations, ligand_codes, connections


def apply_linker_to_peptide(case: CaseRow) -> dict[str, Any]:
    parsed = parse_linker_af(case.linker_af)
    mutation_map = {pos: repl for pos, repl in (parsed[0] if parsed else [])}
    final_aa3: list[str] = []
    orig_to_new: dict[int, int] = {}
    for orig_pos, aa3 in enumerate(case.peptide_seq_3letter, start=1):
        repl = mutation_map.get(orig_pos)
        if repl == "NONE":
            continue
        final_aa3.append(repl if repl else aa3.upper())
        orig_to_new[orig_pos] = len(final_aa3)
    sequence = "".join(aa3_to_aa1(aa3) for aa3 in final_aa3)
    peptide = {
        "id": case.peptide_chain,
        "sequence": sequence,
        "unpairedMsa": f"\n{sequence}",
        "pairedMsa": f"\n{sequence}",
        "templates": [],
        "modifications": [
            {"ptmType": aa3, "ptmPosition": idx}
            for idx, aa3 in enumerate(final_aa3, start=1)
            if not is_standard_aa3(aa3)
        ],
    }
    return {
        "peptide": peptide,
        "orig_to_new": orig_to_new,
        "final_aa3": final_aa3,
        "ligand_codes": parsed[1] if parsed else [],
        "connections": parsed[2] if parsed else [],
        "status": "ok" if parsed else "no_linker_bonds",
    }


def remap_atom_ref(
    ref: str,
    pep_id: str,
    ligand_id_by_label: dict[str, str],
    orig_to_new: dict[int, int],
) -> list[Any]:
    match = re.fullmatch(r"P(\d+)-(.+)", ref.strip())
    if match:
        orig_pos = int(match.group(1))
        if orig_pos not in orig_to_new:
            raise ValueError(f"bond references deleted peptide position P{orig_pos}")
        return [pep_id, orig_to_new[orig_pos], match.group(2)]
    match = re.fullmatch(r"LIG(\d*)-(.+)", ref.strip())
    if match:
        label = f"LIG{match.group(1)}" if match.group(1) else "LIG"
        if label == "LIG" and label not in ligand_id_by_label:
            label = "LIG1"
        if label not in ligand_id_by_label:
            raise ValueError(f"bond references unknown ligand {label}")
        return [ligand_id_by_label[label], 1, match.group(2)]
    raise ValueError(f"unrecognised atom reference: {ref}")


def build_af3_json(case: CaseRow, msa_path: Path) -> dict[str, Any]:
    sequences = [
        {"protein": load_protein_entry(msa_path, case, chain_id)}
        for chain_id in case.protein_chains
    ]
    peptide_data = apply_linker_to_peptide(case)
    sequences.append({"protein": peptide_data["peptide"]})
    orig_to_new_id = {}
    for idx, seq in enumerate(sequences):
        entry = seq["protein"]
        orig_to_new_id[entry["id"]] = LETTERS[idx]
        entry["id"] = LETTERS[idx]
    pep_id = orig_to_new_id[case.peptide_chain]
    ligand_id_by_label: dict[str, str] = {}
    next_chain_idx = len(sequences)
    for idx, code in enumerate(peptide_data["ligand_codes"], start=1):
        ligand_id = LETTERS[next_chain_idx]
        if len(peptide_data["ligand_codes"]) == 1:
            ligand_id_by_label["LIG"] = ligand_id
            ligand_id_by_label["LIG1"] = ligand_id
        else:
            ligand_id_by_label[f"LIG{idx}"] = ligand_id
        sequences.append({"ligand": {"id": ligand_id, "ccdCodes": [code]}})
        next_chain_idx += 1
    bonded_atom_pairs = []
    for left, right in peptide_data["connections"]:
        try:
            bonded_atom_pairs.append([
                remap_atom_ref(left, pep_id, ligand_id_by_label, peptide_data["orig_to_new"]),
                remap_atom_ref(right, pep_id, ligand_id_by_label, peptide_data["orig_to_new"]),
            ])
        except ValueError:
            continue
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


def split_epitope_by_query_chain(case: CaseRow) -> tuple[list[str], list[str]]:
    protein_chains = set(case.protein_chains)
    kept = []
    skipped = []
    for item in case.natural_pocket_residues:
        chain, _ = item.split(":", 1)
        if chain in protein_chains:
            kept.append(item)
        else:
            skipped.append(item)
    return kept, skipped


def map_epitope_to_asym(case: CaseRow) -> list[list[int]]:
    chain_to_asym = {chain: idx + 1 for idx, chain in enumerate(case.protein_chains)}
    out = []
    kept, _ = split_epitope_by_query_chain(case)
    for item in kept:
        chain, resid = item.split(":", 1)
        out.append([chain_to_asym[chain], int(resid)])
    return out


def default_param_space() -> dict[str, dict[str, Any]]:
    return {
        "AF3_EPITOPE_ETA": {"default": 20.0, "min": 10.0, "max": 40.0, "type": "float"},
        "AF3_EPITOPE_D_APPROACH": {"default": 10.0, "min": 5.0, "max": 20.0, "type": "float"},
        "AF3_EPITOPE_WHS": {"default": 10.0, "min": 2.0, "max": 20.0, "type": "float"},
        "AF3_EPITOPE_MARGIN": {"default": 0.0, "min": -10.0, "max": 0.0, "type": "float"},
        "AF3_EPITOPE_RCLASH": {"default": 2.5, "min": 2.0, "max": 3.5, "type": "float"},
        "AF3_EPITOPE_WCLASH": {"default": 50.0, "min": 20.0, "max": 100.0, "type": "float"},
        "AF3_EPITOPE_CLASH_TMIN": {"default": 20.0, "min": 5.0, "max": 50.0, "type": "float"},
        "num_diffusion_steps": {"default": 200, "min": 100, "max": 500, "type": "int"},
    }


def write_af3_input(case: CaseRow, msa_path: Path, af3_input_dir: Path, force: bool) -> dict[str, Any]:
    af3_input_dir.mkdir(parents=True, exist_ok=True)
    out_path = af3_input_dir / f"{case.case_name}.json"
    data = build_af3_json(case, msa_path)
    if force or not out_path.exists():
        out_path.write_text(json.dumps(data, indent=2))
    return data


def write_case_json(case: CaseRow, cases_dir: Path, af3_input_dir: Path, pepdb_dir: Path, force: bool) -> dict[str, Any]:
    pep_asym = len(case.protein_chains) + 1
    rec_asym = list(range(1, len(case.protein_chains) + 1))
    pepdb_case_dir = pepdb_dir / case.pdb_id
    epitope_kept, epitope_skipped = split_epitope_by_query_chain(case)
    data = {
        "case_id": case.pdb_id.upper(),
        "description": f"Natural-binder epiwrong benchmark case {case.case_name}",
        "pep_asym_id": pep_asym,
        "epi_asym_ids": rec_asym,
        "rec_chains": rec_asym,
        "epitope_residues": map_epitope_to_asym(case),
        "sar_weights": {},
        "sar_table": [],
        "sar_notes": "",
        "parent_ic50": "",
        "scoring": {
            "clash_cutoff_aa": 2.5,
            "max_clash_frac": 0.3,
            "clash_atoms_per_res": 3,
            "com_filter_factor": 1.2,
            "crit_lambda": 0.5,
            "must_contact": [],
        },
        "af3_json": str((af3_input_dir / f"{case.case_name}.json").resolve()),
        "af3_path": AF3_PATH,
        "af3_env": AF3_ENV,
        "param_space": default_param_space(),
        "baseline": {
            "rank_score": 0.0,
            "params": {
                "AF3_EPITOPE_ETA": 20.0,
                "AF3_EPITOPE_D_APPROACH": 0.0,
                "AF3_EPITOPE_WHS": 0.0,
                "AF3_EPITOPE_MARGIN": -5.0,
                "AF3_EPITOPE_RCLASH": 2.5,
                "AF3_EPITOPE_WCLASH": 50.0,
                "AF3_EPITOPE_CLASH_TMIN": 20.0,
                "num_diffusion_steps": 200,
            },
        },
        "n_seeds_per_round": 20,
        "n_samples_per_seed": 5,
        "uaa_fraction": case.peptide_seq_1letter.count("X") / max(1, len(case.peptide_seq_1letter)),
        "gt_cif": str((pepdb_case_dir / f"{case.pdb_id}.cif").resolve()),
        "gt_protein_chain": ":".join(case.protein_chains),
        "gt_peptide_chain": case.peptide_chain,
        "experiment_info": {
            "source_set": case.source_set,
            "found_pdbid": case.found_pdbid,
            "found_pdb_protein_chain": case.found_pdb_protein_chain,
            "found_pdb_binder_chain": case.found_pdb_binder_chain,
            "alignment_status": case.alignment_status,
            "query_pocket_residues": case.query_pocket_residues,
            "epitope_residues_used": epitope_kept,
            "epitope_residues_skipped_not_query_protein_chain": epitope_skipped,
            "epitope_source": (
                "found_pdb_interaction_residues_aligned_to_pdbid"
                if case.found_pdbid and case.alignment_status == "ok"
                else "query_pocket_residues"
            ),
            "must_contact_policy": "cleared",
            "sar_weight_policy": "cleared",
        },
    }
    out_dir = cases_dir / case.case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "case.json"
    if force or not out_path.exists():
        out_path.write_text(json.dumps(data, indent=2))
    return data


def source_pepdb_dirs(case: CaseRow) -> list[Path]:
    candidates = []
    if "linear" in case.source_set:
        candidates.append(REPO_ROOT / "benchmark" / "linear" / "pepdb" / case.case_name)
        candidates.append(REPO_ROOT / "benchmark" / "linear" / "pepdb" / case.pdb_id)
    else:
        candidates.append(REPO_ROOT / "benchmark" / "cyclic" / "pepdb" / case.case_name)
        candidates.append(REPO_ROOT / "benchmark" / "cyclic" / "pepdb" / case.pdb_id)
    candidates.extend([
        REPO_ROOT / "benchmark" / "natural_ala_db" / "pepdb" / case.pdb_id,
        REPO_ROOT / "benchmark" / "natural_ala_db" / "pepdb" / case.case_name,
    ])
    return candidates


def ensure_pepdb(case: CaseRow, pepdb_dir: Path, force: bool) -> tuple[bool, str]:
    out_dir = pepdb_dir / case.pdb_id
    if out_dir.exists() and (out_dir / f"{case.pdb_id}.cif").exists() and not force:
        return True, str(out_dir)
    for src in source_pepdb_dirs(case):
        if src.exists() and (src / f"{case.pdb_id}.cif").exists():
            if force and out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            if not out_dir.exists():
                shutil.copytree(src, out_dir)
            return True, str(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cif = Path("/data/kelsey/code/agent/claudata/outputs/structures") / f"{case.case_name}.cif"
    if src_cif.exists():
        shutil.copy2(src_cif, out_dir / f"{case.pdb_id}.cif")
        job_info = {
            "job_name": case.pdb_id,
            "pdb_id": case.pdb_id,
            "peptide_chains": case.peptide_chain,
            "protein_chains": ";".join(case.protein_chains),
            "pocket_residues": case.query_pocket_residues,
            "must_contact": [],
            "af3_must_contact": [],
            "is_cyclic": case.is_cyclic,
            "is_monocyclic": str(case.is_monocyclic),
            "linker_af": case.linker_af,
            "resolution": case.resolution,
            "source_structure_path": str(src_cif),
        }
        for chain, seq in case.protein_seq_by_chain.items():
            job_info[chain] = {"id": chain, "sequence": seq, "length": len(seq)}
        job_info[case.peptide_chain] = {
            "id": case.peptide_chain,
            "sequence": case.peptide_seq_1letter,
            "sequence_3letter": case.peptide_seq_3letter,
            "length": case.peptide_length,
            "struct_length": case.peptide_struct_length,
        }
        (out_dir / "job_info.json").write_text(json.dumps(job_info, indent=2))
        return True, str(src_cif)
    return False, "missing source pepdb"


def validate_outputs(cases_dir: Path) -> tuple[int, list[str]]:
    sys.path.insert(0, str(REPO_ROOT))
    from cases.schema import load_case
    errors = []
    count = 0
    for path in sorted(cases_dir.glob("*/case.json")):
        try:
            load_case(path)
            count += 1
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    return count, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--msa-path", type=Path, default=DEFAULT_MSA_PATH)
    parser.add_argument("--pepdb-dir", type=Path, default=DEFAULT_PEPDB)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--af3-input-dir", type=Path, default=DEFAULT_AF3_INPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cases", nargs="*", help="Optional subset like 24hr_I 7e5e_E")
    parser.add_argument("--force", action="store_true", help="Overwrite generated files")
    parser.add_argument("--dry-run", action="store_true", help="Report without writing")
    args = parser.parse_args()

    rows = read_table(args.table)
    if args.cases:
        wanted = {item.lower() for item in args.cases}
        rows = [row for row in rows if row.case_name.lower() in wanted]

    missing = {}
    manifest_rows = []
    for case in rows:
        ok, source = ensure_pepdb(case, args.pepdb_dir, args.force) if not args.dry_run else (True, "dry-run")
        if not ok:
            missing[case.case_name] = source
            continue
        if not args.dry_run:
            write_af3_input(case, args.msa_path, args.af3_input_dir, args.force)
            write_case_json(case, args.cases_dir, args.af3_input_dir, args.pepdb_dir, args.force)
        epitope_kept, epitope_skipped = split_epitope_by_query_chain(case)
        manifest_rows.append({
            "case": case.case_name,
            "pdb_id": case.pdb_id,
            "peptide_chain": case.peptide_chain,
            "protein_chains": ":".join(case.protein_chains),
            "found_pdbid": case.found_pdbid,
            "alignment_status": case.alignment_status,
            "n_epitope_residues": len(epitope_kept),
            "n_epitope_residues_skipped": len(epitope_skipped),
            "epitope_residues_skipped": ";".join(epitope_skipped),
            "n_must_contact": 0,
            "n_sar_weights": 0,
            "is_cyclic": case.is_cyclic,
            "pepdb_source": source,
        })

    print(f"rows selected      : {len(rows)}")
    print(f"missing pepdb cases: {len(missing)}")
    if missing:
        for case_name, reason in list(missing.items())[:20]:
            print(f"  {case_name}: {reason}")
    if args.dry_run:
        return 0 if not missing else 1

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    loaded, errors = validate_outputs(args.cases_dir)
    print(f"written cases      : {len(manifest_rows)}")
    print(f"case.json loadable : {loaded}")
    print(f"manifest           : {args.manifest}")
    if errors:
        print("case load errors:")
        for err in errors[:20]:
            print("  ", err)
        return 1
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
