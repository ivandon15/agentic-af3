"""
scoring/metrics.py — Pure geometry functions for structure evaluation.

All functions are stateless and take a CIF file path as input.
No dependency on agent/ or af3_epitope/.
Uses BioPython MMCIFParser for structure reading.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser


# ── CIF parsing helpers ───────────────────────────────────────────────────────

def _parse_residue_atoms(
    cif_path: str,
    chains: tuple[str, ...] | set[str],
) -> dict[tuple[str, int], list[np.ndarray]]:
    """Parse heavy atoms grouped by (chain, resid).

    Returns {(chain, resid): [xyz_array, ...]}
    Hydrogen atoms are excluded.
    """
    chains = set(chains)
    residues: dict[tuple[str, int], list[np.ndarray]] = {}

    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("s", cif_path)

    for chain in struct[0]:
        if chain.id not in chains:
            continue
        for res in chain:
            resid = res.id[1]
            for atom in res.get_atoms():
                if atom.element == "H":
                    continue
                residues.setdefault((chain.id, resid), []).append(
                    np.array(atom.coord, dtype=float)
                )
    return residues


def _parse_ca_atoms(
    cif_path: str,
    chains: tuple[str, ...] | set[str],
) -> dict[tuple[str, int], np.ndarray]:
    """Parse CA atom coordinates grouped by (chain, resid).

    Returns {(chain, resid): xyz_array}
    """
    chains = set(chains)
    ca: dict[tuple[str, int], np.ndarray] = {}

    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("s", cif_path)

    for chain in struct[0]:
        if chain.id not in chains:
            continue
        for res in chain:
            if "CA" in res:
                ca[(chain.id, res.id[1])] = np.array(res["CA"].coord, dtype=float)
    return ca


# ── Geometry metrics ──────────────────────────────────────────────────────────

def compute_clash(
    cif_path: str,
    pep_chain: str,
    rec_chains: tuple[str, ...],
    cutoff: float = 2.5,
    atoms_per_res: int = 3,
) -> tuple[int, int, int, int]:
    """Count peptide residues and atoms that clash with the receptor.

    A peptide residue is clashing if >= atoms_per_res of its heavy atoms
    are within cutoff Å of any receptor heavy atom.

    Returns:
        (n_clash_res, n_pep_res, n_clash_atoms, n_pep_atoms)

        n_clash_atoms — total peptide heavy atoms within cutoff of any receptor atom
        n_pep_atoms   — total peptide heavy atoms
    """
    all_chains = set(rec_chains) | {pep_chain}
    residues = _parse_residue_atoms(cif_path, all_chains)

    rec_atoms = [xyz for (ch, _), xyzs in residues.items()
                 for xyz in xyzs if ch in rec_chains]
    if not rec_atoms:
        return 999, 0, 0, 0

    r = np.array(rec_atoms)

    n_clash_res = 0
    n_pep_res = 0
    n_clash_atoms = 0
    n_pep_atoms = 0
    for (ch, _), xyzs in residues.items():
        if ch != pep_chain:
            continue
        n_pep_res += 1
        p = np.array(xyzs)
        n_pep_atoms += len(xyzs)
        min_dists = np.sqrt(((p[:, None, :] - r[None, :, :]) ** 2).sum(-1)).min(axis=1)
        atom_clashes = int((min_dists < cutoff).sum())
        n_clash_atoms += atom_clashes
        if atom_clashes >= atoms_per_res:
            n_clash_res += 1

    return n_clash_res, n_pep_res, n_clash_atoms, n_pep_atoms


def compute_com_dist(
    cif_path: str,
    pep_chain: str,
    epi_residues: list[list],
) -> float:
    """Distance (Å) between peptide COM and epitope COM.

    epi_residues: [[chain_letter_or_str, resid], ...]
    """
    epi_by_chain: dict[str, set[int]] = {}
    for entry in epi_residues:
        ch, resid = str(entry[0]), int(entry[1])
        epi_by_chain.setdefault(ch, set()).add(resid)

    all_chains = {pep_chain} | set(epi_by_chain.keys())
    residues = _parse_residue_atoms(cif_path, all_chains)

    pep_atoms = [xyz for (ch, _), xyzs in residues.items()
                 for xyz in xyzs if ch == pep_chain]
    epi_atoms = [xyz for (ch, resid), xyzs in residues.items()
                 for xyz in xyzs
                 if ch in epi_by_chain and resid in epi_by_chain[ch]]

    if not pep_atoms or not epi_atoms:
        return 999.0

    pep_com = np.array(pep_atoms).mean(axis=0)
    epi_com = np.array(epi_atoms).mean(axis=0)
    return float(np.linalg.norm(pep_com - epi_com))


def compute_rg(cif_path: str, pep_chain: str) -> float:
    """Radius of gyration (Å) of peptide heavy atoms.

    Used as the cyclic-peptide default for the COM-well dead zone.
    Also reported as a diagnostic metric alongside com_dist.
    """
    residues = _parse_residue_atoms(cif_path, (pep_chain,))
    atoms = [xyz for xyzs in residues.values() for xyz in xyzs]
    if not atoms:
        return 8.0  # fallback

    arr = np.array(atoms)
    com = arr.mean(axis=0)
    return float(np.sqrt(((arr - com) ** 2).sum(axis=1).mean()))


def compute_sar_contacts(
    cif_path: str,
    pep_chain: str,
    rec_chains: tuple[str, ...],
    epi_residues: list[list],
    ca_filter_dist: float = 5.0,
    contact_cutoff: float = 4.0,
    min_rec_atoms: int = 3,
) -> dict[int, int]:
    """Count epitope-proximal receptor atoms in contact with each peptide residue.

    epi_residues: [[chain_letter_or_str, resid], ...]

    Two-step contact definition:
      Step 1 — Epitope filter: a receptor residue's atoms are eligible if:
               (a) the residue is in epi_residues (matching chain+resid), OR
               (b) its CA is within ca_filter_dist Å of any epitope residue CA.
      Step 2 — Contact count: count eligible receptor atoms within contact_cutoff Å
               of any heavy atom of the peptide residue.
               A peptide residue is "in contact" if this count >= min_rec_atoms.

    Returns:
        {pep_resid: n_rec_atoms_in_contact}  for residues that pass the threshold.
    """
    epi_by_chain: dict[str, set[int]] = {}
    for entry in epi_residues:
        ch, resid = str(entry[0]), int(entry[1])
        epi_by_chain.setdefault(ch, set()).add(resid)
    epi_chains = set(epi_by_chain.keys())

    all_chains = set(rec_chains) | {pep_chain} | epi_chains
    residues = _parse_residue_atoms(cif_path, all_chains)

    ca_chains = set(rec_chains) | epi_chains
    ca_coords = _parse_ca_atoms(cif_path, ca_chains)

    epi_ca_list = [
        ca_coords[(ch, r)]
        for ch, rset in epi_by_chain.items()
        for r in rset
        if (ch, r) in ca_coords
    ]
    epi_ca = np.array(epi_ca_list) if epi_ca_list else np.empty((0, 3))

    # Step 1: collect eligible receptor heavy atoms
    eligible_atoms: list[np.ndarray] = []
    for (ch, resid), atoms in residues.items():
        if ch not in rec_chains:
            continue
        # (a) residue is an epitope residue on its chain
        if ch in epi_by_chain and resid in epi_by_chain[ch]:
            eligible_atoms.extend(atoms)
            continue
        # (b) CA within ca_filter_dist of any epitope CA
        ca = ca_coords.get((ch, resid))
        if ca is None or len(epi_ca) == 0:
            continue
        if np.linalg.norm(epi_ca - ca, axis=1).min() <= ca_filter_dist:
            eligible_atoms.extend(atoms)

    if not eligible_atoms:
        return {}

    rec_arr = np.array(eligible_atoms)

    # Step 2: count contacts per peptide residue
    contacts: dict[int, int] = {}
    for (ch, resid), atoms in residues.items():
        if ch != pep_chain:
            continue
        pep_arr = np.array(atoms)
        dists = np.sqrt(((pep_arr[:, None, :] - rec_arr[None, :, :]) ** 2).sum(-1))
        min_per_rec = dists.min(axis=0)
        n = int((min_per_rec <= contact_cutoff).sum())
        if n >= min_rec_atoms:
            contacts[resid] = n

    return contacts


def compute_epitope_recall(
    cif_path: str,
    pep_chain: str,
    rec_chains: tuple[str, ...],
    epi_residues: list[list],
    contact_cutoff: float = 4.0,
) -> float:
    """Fraction of input epitope residues contacted by the predicted peptide.

    numerator:   input epitope residues within contact_cutoff A of the peptide
    denominator: all input epitope residues

    Returns 0.0 if no receptor residues are within cutoff of the peptide.
    """
    epi_set: set[tuple[str, int]] = set()
    for entry in epi_residues:
        epi_set.add((str(entry[0]), int(entry[1])))

    all_chains = set(rec_chains) | {pep_chain}
    residues = _parse_residue_atoms(cif_path, all_chains)

    pep_atoms = [xyz for (ch, _), xyzs in residues.items()
                 for xyz in xyzs if ch == pep_chain]
    if not pep_atoms:
        return 0.0
    pep_arr = np.array(pep_atoms)

    interface_rec: set[tuple[str, int]] = set()
    for (ch, resid), xyzs in residues.items():
        if ch not in rec_chains:
            continue
        rec_res_arr = np.array(xyzs)
        dists = np.sqrt(((rec_res_arr[:, None, :] - pep_arr[None, :, :]) ** 2).sum(-1))
        if dists.min() <= contact_cutoff:
            interface_rec.add((ch, resid))

    if not interface_rec:
        return 0.0

    overlap = len(interface_rec & epi_set)
    # recall: fraction of epitope residues contacted by peptide
    return round(overlap / len(epi_set), 4)


# Backward-compatible import for external analysis code. New outputs and agent
# state use ``epitope_recall`` exclusively.
compute_pocket_coverage = compute_epitope_recall


def compute_approach_geometry(
    cif_path: str,
    pep_chain: str,
    rec_chains: tuple[str, ...],
    epi_residues: list[list],
    local_radius: float = 12.0,
) -> dict[str, float]:
    """Compute PCA guidance geometry plus legacy local-density diagnostics.

    The primary PCA normal exactly mirrors AF3 ``comwell_hs_grad``: PCA over
    all epitope heavy atoms, oriented by ``epi_COM - receptor_COM``. The local
    density normal is retained only for comparison in evaluation CSV files.
    """
    nan = float("nan")
    nan_result = {
        "approach_angle_deg": nan,
        "signed_depth_ang": nan,
        "approach_angle_local_deg": nan,
        "signed_depth_local_ang": nan,
        "approach_angle_pca_deg": nan,
        "signed_depth_pca_ang": nan,
        "pca_local_normal_angle_deg": nan,
        "pca_local_side_disagreement": False,
    }

    epi_by_chain: dict[str, set[int]] = {}
    for entry in epi_residues:
        ch, resid = str(entry[0]), int(entry[1])
        epi_by_chain.setdefault(ch, set()).add(resid)

    all_chains = set(rec_chains) | {pep_chain} | set(epi_by_chain.keys())
    residues  = _parse_residue_atoms(cif_path, all_chains)

    # Peptide COM
    pep_atoms = [xyz for (ch, _), xyzs in residues.items()
                 for xyz in xyzs if ch == pep_chain]
    if not pep_atoms:
        return nan_result
    pep_com = np.array(pep_atoms).mean(axis=0)

    # Epitope COM (heavy atoms)
    epi_atoms = [xyz for (ch, resid), xyzs in residues.items()
                 for xyz in xyzs
                 if ch in epi_by_chain and resid in epi_by_chain[ch]]
    if not epi_atoms:
        return nan_result
    epi_com = np.array(epi_atoms).mean(axis=0)

    # All receptor heavy atoms
    rec_atoms = [xyz for (ch, _), xyzs in residues.items()
                 for xyz in xyzs if ch in rec_chains]
    if not rec_atoms:
        return nan_result
    rec_arr = np.array(rec_atoms)
    rec_com = rec_arr.mean(axis=0)   # global, for sign disambiguation only

    def oriented_normal(n_raw: np.ndarray) -> np.ndarray | None:
        if np.dot(n_raw, epi_com - rec_com) < 0:
            n_raw = -n_raw
        n_norm = np.linalg.norm(n_raw)
        if n_norm < 1e-6:
            return None
        return n_raw / n_norm

    def geometry(n_raw: np.ndarray) -> tuple[float, float]:
        n_hat = oriented_normal(n_raw)
        v_approach = pep_com - epi_com
        v_norm = np.linalg.norm(v_approach)
        if n_hat is None or v_norm < 1e-6:
            return nan, nan
        cos_theta = float(np.clip(np.dot(v_approach / v_norm, n_hat), -1.0, 1.0))
        return (
            round(float(np.degrees(np.arccos(cos_theta))), 1),
            round(float(np.dot(v_approach, n_hat)), 2),
        )

    # Match AF3 guidance: PCA over all epitope heavy atoms.
    epi_arr = np.asarray(epi_atoms)
    centered = epi_arr - epi_arr.mean(axis=0)
    covariance = (centered.T @ centered) / len(epi_arr)
    _, eigenvectors = np.linalg.eigh(covariance)
    pca_angle, pca_depth = geometry(eigenvectors[:, 0])

    # Legacy local-density normal, retained as a diagnostic comparison.
    dists = np.linalg.norm(rec_arr - epi_com, axis=1)
    local_mask = dists < local_radius
    if local_mask.sum() >= 5:
        local_center = rec_arr[local_mask].mean(axis=0)
        local_raw = epi_com - local_center
    else:
        local_raw = epi_com - rec_com
    local_angle, local_depth = geometry(local_raw)
    pca_normal = oriented_normal(eigenvectors[:, 0])
    local_normal = oriented_normal(local_raw)
    if pca_normal is None or local_normal is None:
        normal_angle = nan
        side_disagreement = False
    else:
        normal_angle = round(float(np.degrees(np.arccos(np.clip(
            np.dot(pca_normal, local_normal), -1.0, 1.0
        )))), 1)
        side_disagreement = bool(
            pca_depth * local_depth < 0
            if not np.isnan(pca_depth) and not np.isnan(local_depth)
            else False
        )

    return {
        # Preserve the original agent diagnostic: 12 A local receptor density.
        "approach_angle_deg": local_angle,
        "signed_depth_ang": local_depth,
        "approach_angle_local_deg": local_angle,
        "signed_depth_local_ang": local_depth,
        "approach_angle_pca_deg": pca_angle,
        "signed_depth_pca_ang": pca_depth,
        "pca_local_normal_angle_deg": normal_angle,
        "pca_local_side_disagreement": side_disagreement,
    }


def read_af3_conf(
    sample_dir: Path | str,
    pep_chain_idx: int,
    rec_chain_idxs: list[int],
) -> dict:
    """Read pae_min_pep_rec and pep_rec_iptm from summary_confidences.json.

    Args:
        sample_dir:      directory containing summary_confidences.json
        pep_chain_idx:   0-based index of peptide chain (pep_asym_id - 1)
        rec_chain_idxs:  0-based indices of receptor chains

    Returns:
        {'pae_min_pep_rec': float, 'pep_rec_iptm': float}  (NaN on failure)
    """
    out = {"pae_min_pep_rec": float("nan"), "pep_rec_iptm": float("nan")}
    sample_dir = Path(sample_dir)
    p = sample_dir / "summary_confidences.json"
    if not p.exists():
        matches = sorted(sample_dir.glob("*_summary_confidences.json"))
        if matches:
            p = matches[0]
    if not p.exists():
        return out
    try:
        d = json.loads(p.read_text())
    except Exception:
        return out

    pi = pep_chain_idx

    cpp = d.get("chain_pair_pae_min", [])
    if pi < len(cpp):
        vals = [cpp[pi][ri] for ri in rec_chain_idxs
                if ri < len(cpp[pi]) and cpp[pi][ri] is not None]
        if vals:
            out["pae_min_pep_rec"] = float(min(vals))

    cpip = d.get("chain_pair_iptm", [])
    if pi < len(cpip):
        vals = [cpip[pi][ri] for ri in rec_chain_idxs
                if ri < len(cpip[pi]) and cpip[pi][ri] is not None]
        if vals:
            out["pep_rec_iptm"] = float(np.mean(vals))

    return out


def read_sar_weighted_pae(
    sample_dir: Path | str,
    pep_chain: str,
    rec_chains: tuple[str, ...],
    sar_weights: dict[str, float],
) -> float:
    """SAR-weighted mean PAE between hot-spot peptide residues and receptor.

    For each peptide residue with a sar_weight entry, computes the minimum
    PAE to any receptor token, then returns the weight-averaged value.

    Lower is better (better predicted interface for functionally important residues).
    Returns NaN if confidences.json is missing or no weighted residues are found.
    """
    sample_dir = Path(sample_dir)
    p = sample_dir / "confidences.json"
    if not p.exists():
        matches = sorted(sample_dir.glob("*_confidences.json"))
        if matches:
            p = matches[0]
    if not p.exists():
        return float("nan")
    try:
        d = json.loads(p.read_text())
    except Exception:
        return float("nan")

    pae_matrix   = d.get("pae", [])        # [n_tokens x n_tokens]
    token_chains = d.get("token_chain_ids", [])
    token_resids = d.get("token_res_ids", [])

    if not pae_matrix or not token_chains:
        return float("nan")

    # build index maps
    pep_indices = [i for i, ch in enumerate(token_chains) if ch == pep_chain]
    rec_indices = [i for i, ch in enumerate(token_chains) if ch in rec_chains]

    if not pep_indices or not rec_indices:
        return float("nan")

    # resid → token index for peptide
    pep_resid_to_idx: dict[int, list[int]] = {}
    for i in pep_indices:
        r = token_resids[i]
        pep_resid_to_idx.setdefault(r, []).append(i)

    pae_arr = np.array(pae_matrix, dtype=float)

    total_w = 0.0
    weighted_pae = 0.0
    for resid_str, weight in sar_weights.items():
        w = float(weight)
        if w <= 0.0:
            continue
        resid = int(resid_str)
        idxs = pep_resid_to_idx.get(resid, [])
        if not idxs:
            continue
        # min PAE from this peptide residue to any receptor token
        pae_vals = pae_arr[np.ix_(idxs, rec_indices)]
        min_pae = float(pae_vals.min())
        weighted_pae += w * min_pae
        total_w += w

    if total_w > 0.0:
        return round(weighted_pae / total_w, 4)

    # Fallback: no SAR weights available — uniform mean over all peptide residues.
    # Each residue contributes its min PAE to any receptor token, averaged equally.
    # This is more robust than global pae_min (which is dominated by the single
    # most-confident token pair) while requiring no experimental data.
    per_res_min_paes = []
    for resid, idxs in pep_resid_to_idx.items():
        pae_vals = pae_arr[np.ix_(idxs, rec_indices)]
        per_res_min_paes.append(float(pae_vals.min()))
    if not per_res_min_paes:
        return float("nan")
    return round(float(np.mean(per_res_min_paes)), 4)
