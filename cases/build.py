"""
cases/build.py — Parse prompt.md → case.json (no LLM required).

Usage:
    python -m cases.build /path/to/case          # reads /path/to/case/prompt.md
    python -m cases.build /path/to/case/prompt.md

Output:
    Writes case.json alongside prompt.md (overwrites if exists).

prompt.md format (sections marked with ## HEADER):
    ## DESCRIPTION      free text
    ## AF3 CONFIG       key: value pairs
    ## CHAIN LAYOUT     key: value pairs
    ## EPITOPE          space/comma-separated residue numbers
    ## SAR DATA         table rows: resid  weight  note
    ## ACTIVITY         key: value pairs
    ## SETTINGS         key: value pairs
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


# ── Default param_space (same for all cases) ──────────────────────────────────

DEFAULT_PARAM_SPACE = {
    "AF3_EPITOPE_ETA": {
        "default": 20.0, "min": 10.0, "max": 40.0, "type": "float"
    },
    "AF3_EPITOPE_D_APPROACH": {
        "default": 10.0, "min": 5.0, "max": 20.0, "type": "float"
    },
    "AF3_EPITOPE_WHS": {
        "default": 10.0, "min": 2.0, "max": 20.0, "type": "float"
    },
    "AF3_EPITOPE_MARGIN": {
        "default": 0.0, "min": -10.0, "max": 0.0, "type": "float"
    },
    "AF3_EPITOPE_RCLASH": {
        "default": 2.5, "min": 2.0, "max": 3.5, "type": "float"
    },
    "AF3_EPITOPE_WCLASH": {
        "default": 50.0, "min": 20.0, "max": 100.0, "type": "float"
    },
    "AF3_EPITOPE_CLASH_TMIN": {
        "default": 20.0, "min": 5.0, "max": 50.0, "type": "float"
    },
    "num_diffusion_steps": {
        "default": 200, "min": 100, "max": 500, "type": "int"
    },
}

DEFAULT_BASELINE = {
    "rank_score": 0.0,
    "params": {
        "AF3_EPITOPE_ETA": 20.0,
        "AF3_EPITOPE_D_APPROACH": 10.0,
        "AF3_EPITOPE_WHS": 10.0,
        "AF3_EPITOPE_MARGIN": 0.0,
        "AF3_EPITOPE_RCLASH": 2.5,
        "AF3_EPITOPE_WCLASH": 50.0,
        "AF3_EPITOPE_CLASH_TMIN": 20.0,
        "num_diffusion_steps": 200,
    },
}


# ── Parser ────────────────────────────────────────────────────────────────────

def _split_sections(text: str) -> dict[str, str]:
    """Split markdown into {HEADER: body} dict."""
    sections: dict[str, str] = {}
    current = "__preamble__"
    lines: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.+)", line)
        if m:
            sections[current] = "\n".join(lines)
            current = m.group(1).strip().upper()
            lines = []
        else:
            lines.append(line)
    sections[current] = "\n".join(lines)
    return sections


def _parse_kv(text: str) -> dict[str, str]:
    """Parse key: value lines, ignoring comments (#) and blank lines."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.match(r"^([\w_]+)\s*:\s*(.+)$", line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _parse_epitope(text: str, default_asym_id: int = 1) -> list[list[int]]:
    """Parse epitope residues. Supports two formats:
      - 'asym_id:resid' or 'asym_id resid' (multi-chain)
      - bare number (legacy single-chain; uses default_asym_id)
    Returns [[asym_id, resid], ...]
    """
    result: list[list[int]] = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        for tok in re.split(r"[,\s]+", line):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                chain_s, resid_s = tok.split(":", 1)
                result.append([int(chain_s), int(resid_s)])
            elif tok.isdigit():
                result.append([default_asym_id, int(tok)])
    return result


def _parse_sar(text: str) -> dict[str, float]:
    """Parse SAR table rows: resid  weight  [note...]

    Returns {str(resid): float(weight)}
    Ignores comment lines (starting with #) and blank lines.
    """
    weights: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"\s+", line, maxsplit=2)
        if len(parts) < 2:
            continue
        try:
            resid = int(parts[0])
            weight = float(parts[1])
        except ValueError:
            continue
        weights[str(resid)] = weight
    return weights


def parse_prompt(prompt_path: Path) -> dict:
    """Parse prompt.md and return a case config dict ready to write as case.json."""
    text = prompt_path.read_text()
    case_dir = prompt_path.parent

    # Extract case_id from first heading: # CASE: <id>
    m = re.search(r"^#\s+CASE:\s+(\S+)", text, re.MULTILINE)
    if not m:
        raise ValueError("prompt.md must start with '# CASE: <case_id>'")
    case_id = m.group(1).strip()

    sections = _split_sections(text)

    # AF3 CONFIG
    af3_cfg = _parse_kv(sections.get("AF3 CONFIG", ""))
    af3_path = af3_cfg.get("af3_path", "")
    af3_env  = af3_cfg.get("af3_env", "localaf3")

    # CHAIN LAYOUT
    chain = _parse_kv(sections.get("CHAIN LAYOUT", ""))
    pep_asym_id = int(chain.get("pep_asym_id", 2))
    epi_asym_id_raw = chain.get("epi_asym_id", "1")
    epi_asym_ids = [int(x.strip()) for x in re.split(r"[,\s]+", epi_asym_id_raw) if x.strip().isdigit()]
    if not epi_asym_ids:
        epi_asym_ids = [1]
    rec_chains  = [int(x.strip()) for x in
                   re.split(r"[,\s]+", chain.get("rec_chains", "1")) if x.strip().isdigit()]

    # EPITOPE — default chain is epi_asym_ids[0] for bare numbers
    epitope_residues = _parse_epitope(sections.get("EPITOPE", ""), default_asym_id=epi_asym_ids[0])

    # SAR DATA
    sar_weights = _parse_sar(sections.get("SAR DATA", ""))

    # ACTIVITY (free text, stored in description)
    activity = _parse_kv(sections.get("ACTIVITY", ""))
    activity_str = "  ".join(f"{k}: {v}" for k, v in activity.items())

    # DESCRIPTION
    description = sections.get("DESCRIPTION", "").strip()
    if activity_str:
        description = description + f"\n\nActivity: {activity_str}"

    # SETTINGS
    settings = _parse_kv(sections.get("SETTINGS", ""))
    max_clash_atoms    = int(settings.get("max_clash_atoms", 3))
    clash_cutoff_aa    = float(settings.get("clash_cutoff_aa", 2.5))
    uaa_fraction       = float(settings.get("uaa_fraction", 0.0))
    n_seeds_per_round  = int(settings.get("n_seeds_per_round", 20))
    n_samples_per_seed = int(settings.get("n_samples_per_seed", 5))

    # GT (optional)
    gt_cfg = _parse_kv(sections.get("GT", ""))
    gt_cif           = gt_cfg.get("gt_cif", None)
    gt_protein_chain = gt_cfg.get("gt_protein_chain", "A")
    gt_peptide_chain = gt_cfg.get("gt_peptide_chain", "I")

    # Validate required fields
    errors = []
    if not af3_path:
        errors.append("AF3 CONFIG: af3_path is required")
    if not epitope_residues:
        errors.append("EPITOPE: no residue numbers found")
    if not sar_weights:
        errors.append("SAR DATA: no rows found")
    if errors:
        raise ValueError(f"prompt.md parse errors:\n" + "\n".join(f"  - {e}" for e in errors))

    return {
        "case_id":           case_id,
        "description":       description,
        "pep_asym_id":       pep_asym_id,
        "epi_asym_ids":      epi_asym_ids,
        "rec_chains":        rec_chains,
        "epitope_residues":  epitope_residues,
        "sar_weights":       sar_weights,
        "scoring": {
            "max_clash_atoms": max_clash_atoms,
            "clash_cutoff_aa": clash_cutoff_aa,
        },
        "af3_json":           "af3_complex.json",
        "af3_json_monomer":   "af3_monomer.json",
        "af3_path":           af3_path,
        "af3_env":            af3_env,
        "param_space":        DEFAULT_PARAM_SPACE,
        "baseline":           DEFAULT_BASELINE,
        "n_seeds_per_round":  n_seeds_per_round,
        "n_samples_per_seed": n_samples_per_seed,
        "uaa_fraction":       uaa_fraction,
        "gt_cif":             str((prompt_path.parent / gt_cif).resolve()) if gt_cif else None,
        "gt_protein_chain":   gt_protein_chain,
        "gt_peptide_chain":   gt_peptide_chain,
    }


def build(prompt_path: Path, overwrite: bool = True) -> Path:
    """Parse prompt.md and write case.json. Returns path to written file."""
    case = parse_prompt(prompt_path)
    out = prompt_path.parent / "case.json"
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists. Use overwrite=True to replace.")
    out.write_text(json.dumps(case, indent=2, ensure_ascii=False))
    print(f"[build] Written {out}")
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m cases.build <case_dir_or_prompt.md>")
        sys.exit(1)

    path = Path(sys.argv[1])
    if path.is_dir():
        path = path / "prompt.md"
    if not path.exists():
        print(f"Error: {path} not found")
        sys.exit(1)

    out = build(path)
    print(f"[done] {out}")
