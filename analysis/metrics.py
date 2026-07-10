"""
analysis/metrics.py — DockQ-like metrics for peptide-protein complexes.

Ported from af3_agent/tools/metrics.py (DockQ section only, no PLIP).

Core function:
    compute_peptide_metrics(pred_path, gt_path, ...) → dict
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np


# ── Atom loading ──────────────────────────────────────────────────────────────

def _is_heavy(atom_name: str) -> bool:
    name = atom_name.strip()
    if not name:
        return True
    return not (name[0] == "H" or (len(name) >= 2 and name[0].isdigit() and name[1] == "H"))


def _parse_chains(chain_id) -> Optional[set[str]]:
    """Normalize chain_id to a set of strings, or None for all chains."""
    if chain_id is None:
        return None
    if isinstance(chain_id, str):
        return set(chain_id.split(":"))
    return set(chain_id)


def _load_atoms(
    path: str | Path,
    chain_id=None,  # str, colon-separated str, list[str], or None for all
    heavy_only: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    path = Path(path)
    chains = _parse_chains(chain_id)
    if path.suffix.lower() == ".pdb":
        return _load_pdb(path, chains, heavy_only)
    return _load_cif(path, chains, heavy_only)


def _load_pdb(path, chains, heavy_only):
    coords, info = [], []
    for line in open(path):
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        ch = line[21:22]
        if chains and ch not in chains:
            continue
        atom_name = line[12:16].strip()
        if heavy_only and not _is_heavy(atom_name):
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            res_seq = int(line[22:26].strip())
        except ValueError:
            continue
        coords.append([x, y, z])
        info.append({"chain": ch, "res_seq": res_seq,
                     "res_name": line[17:20].strip(), "atom_name": atom_name})
    return (np.array(coords, dtype=np.float64) if coords else np.empty((0, 3))), info


def _load_cif(path, chains, heavy_only):
    try:
        from Bio.PDB import MMCIFParser
        parser = MMCIFParser(QUIET=True)
        struct = parser.get_structure("s", str(path))
        coords, info = [], []
        for chain in struct[0]:
            cid = chain.id
            if chains and cid not in chains:
                continue
            for res in chain:
                for atom in res:
                    if heavy_only and atom.element == "H":
                        continue
                    coords.append(atom.coord.tolist())
                    info.append({"chain": cid, "res_seq": res.id[1],
                                 "res_name": res.get_resname(), "atom_name": atom.name})
        return (np.array(coords, dtype=np.float64) if coords else np.empty((0, 3))), info
    except Exception:
        pass

    # Fallback: manual _atom_site parser
    coords, info = [], []
    col_map: dict[str, int] = {}
    collecting = False
    for line in open(path):
        line = line.strip()
        if line == "loop_":
            col_map = {}; collecting = False; continue
        if line.startswith("_atom_site."):
            col_map[line.replace("_atom_site.", "")] = len(col_map)
            collecting = True; continue
        if collecting and line and not line.startswith(("_", "#")):
            parts = line.split()
            if len(parts) < len(col_map):
                continue
            def g(k):
                return parts[col_map[k]] if k in col_map else ""
            cid = g("auth_asym_id") or g("label_asym_id")
            if chains and cid not in chains:
                continue
            atom_name = g("auth_atom_id") or g("label_atom_id")
            if heavy_only and not _is_heavy(atom_name):
                continue
            try:
                x, y, z = float(g("Cartn_x")), float(g("Cartn_y")), float(g("Cartn_z"))
                res_seq = int(g("auth_seq_id") or g("label_seq_id") or "0")
            except ValueError:
                continue
            coords.append([x, y, z])
            info.append({"chain": cid, "res_seq": res_seq,
                         "res_name": g("auth_comp_id") or g("label_comp_id"),
                         "atom_name": atom_name})
    return (np.array(coords, dtype=np.float64) if coords else np.empty((0, 3))), info


# ── Kabsch superposition ──────────────────────────────────────────────────────

def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    p_mean, q_mean = P.mean(0), Q.mean(0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.linalg.det(Vt.T @ U.T)])
    R = Vt.T @ D @ U.T
    t = q_mean - R @ p_mean
    aligned = (R @ (P - p_mean).T).T + q_mean
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - (Q - q_mean) - q_mean + q_mean) ** 2, 1))))
    return R, t, float(np.sqrt(np.mean(np.sum(((R @ (P - p_mean).T).T + q_mean - Q) ** 2, 1))))


def _rmsd(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((A - B) ** 2, 1))))


# ── Atom matching ─────────────────────────────────────────────────────────────

def _match_seq_align(ref_info, mob_info):
    """Match atoms via residue-name sequence alignment (handles numbering offsets)."""
    def _res(info):
        seen = {}
        for a in info:
            if a["res_seq"] not in seen:
                seen[a["res_seq"]] = a["res_name"]
        return [(rs, rn) for rs, rn in sorted(seen.items())]

    ref_res, mob_res = _res(ref_info), _res(mob_info)
    ref_seq = [rn for _, rn in ref_res]
    mob_seq = [rn for _, rn in mob_res]

    best_off, best_n = 0, 0
    for off in range(-(len(ref_seq) - 1), len(mob_seq)):
        n = sum(1 for i, rn in enumerate(ref_seq)
                if 0 <= i + off < len(mob_seq) and mob_seq[i + off] == rn)
        if n > best_n:
            best_n, best_off = n, off

    ref_by_res = {}
    for idx, a in enumerate(ref_info):
        ref_by_res.setdefault(a["res_seq"], {})[a["atom_name"]] = idx
    mob_by_res = {}
    for idx, a in enumerate(mob_info):
        mob_by_res.setdefault(a["res_seq"], {})[a["atom_name"]] = idx

    ri_out, mi_out = [], []
    ref_resseqs = [rs for rs, _ in ref_res]
    mob_resseqs = [rs for rs, _ in mob_res]
    for i, rrs in enumerate(ref_resseqs):
        j = i + best_off
        if j < 0 or j >= len(mob_resseqs):
            continue
        mrs = mob_resseqs[j]
        for aname, ri in ref_by_res.get(rrs, {}).items():
            if aname in mob_by_res.get(mrs, {}):
                ri_out.append(ri)
                mi_out.append(mob_by_res[mrs][aname])
    return ri_out, mi_out


BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}


# ── Main metric function ──────────────────────────────────────────────────────

def compute_peptide_metrics(
    pred_path: str | Path,
    gt_path: str | Path,
    protein_chain: str = "A",
    peptide_chain: str = "B",
    gt_peptide_chain: str | None = None,
    gt_protein_chain: str | None = None,
    interface_cutoff: float = 10.0,
    native_contact_cutoff: float = 5.0,
    irmsd_scale: float = 1.5,
    lrmsd_scale: float = 8.5,
) -> dict[str, Any]:
    """Compute DockQ-like metrics comparing a predicted complex to GT.

    Superpose on receptor chain, then measure peptide LRMSD, iRMSD, Fnat, DockQ-like.

    Args:
        pred_path:         predicted .cif
        gt_path:           ground-truth .cif or .pdb
        protein_chain:     receptor chain in *predicted* structure
        peptide_chain:     peptide chain in *predicted* structure
        gt_peptide_chain:  peptide chain in GT (defaults to peptide_chain)
        gt_protein_chain:  receptor chain in GT (defaults to protein_chain)

    Returns:
        dict: LRMSD, LRMSD_backbone, iRMSD, Fnat, DockQ_like, superpose_rmsd, n_matched_atoms
    """
    _gt_pep  = gt_peptide_chain  or peptide_chain
    _gt_prot = gt_protein_chain  or protein_chain

    nan = {"LRMSD": np.nan, "LRMSD_backbone": np.nan, "iRMSD": np.nan,
           "Fnat": np.nan, "DockQ_like": np.nan, "superpose_rmsd": np.nan,
           "n_matched_atoms": 0}

    pred_prot_c, pred_prot_i = _load_atoms(pred_path, protein_chain)
    gt_prot_c,   gt_prot_i   = _load_atoms(gt_path,   _gt_prot)
    pred_pep_c,  pred_pep_i  = _load_atoms(pred_path, peptide_chain)
    gt_pep_c,    gt_pep_i    = _load_atoms(gt_path,   _gt_pep)

    if any(len(x) == 0 for x in [pred_prot_c, gt_prot_c, pred_pep_c, gt_pep_c]):
        return nan

    # Superpose predicted receptor onto GT receptor
    p_ri, p_mi = _match_seq_align(gt_prot_i, pred_prot_i)
    if len(p_ri) < 3:
        return nan
    R, t, sup_rmsd = _kabsch(pred_prot_c[p_mi], gt_prot_c[p_ri])
    pred_pep_sup = (R @ pred_pep_c.T).T + t

    # Match peptide atoms
    pep_ri, pep_mi = _match_seq_align(gt_pep_i, pred_pep_i)
    if not pep_ri:
        return nan

    gt_m   = gt_pep_c[pep_ri]
    pred_m = pred_pep_sup[pep_mi]
    info_m = [gt_pep_i[i] for i in pep_ri]

    lrmsd = _rmsd(gt_m, pred_m)
    bb_mask = np.array([a["atom_name"] in BACKBONE_ATOMS for a in info_m])
    lrmsd_bb = _rmsd(gt_m[bb_mask], pred_m[bb_mask]) if bb_mask.any() else np.nan

    # iRMSD
    from scipy.spatial import cKDTree
    tree = cKDTree(gt_prot_c)
    d, _ = tree.query(gt_m, k=1, distance_upper_bound=interface_cutoff)
    iface = np.isfinite(d) & (d <= interface_cutoff)
    irmsd = _rmsd(gt_m[iface], pred_m[iface]) if iface.any() else np.nan

    # Fnat
    pred_prot_sup = (R @ pred_prot_c.T).T + t
    gt_prot_res_to_pred = {gt_prot_i[gi]["res_seq"]: pred_prot_i[pi]["res_seq"]
                           for gi, pi in zip(p_ri, p_mi)}
    pred_to_gt = {v: k for k, v in gt_prot_res_to_pred.items()}

    tree_gt = cKDTree(gt_prot_c)
    c_gt = set()
    for j in range(len(gt_m)):
        pres = gt_pep_i[pep_ri[j]]["res_seq"]
        for i in tree_gt.query_ball_point(gt_m[j], native_contact_cutoff):
            c_gt.add((gt_prot_i[i]["res_seq"], pres))

    tree_pred = cKDTree(pred_prot_sup)
    c_pred = set()
    for j in range(len(pred_m)):
        pres = gt_pep_i[pep_ri[j]]["res_seq"]
        for i in tree_pred.query_ball_point(pred_m[j], native_contact_cutoff):
            gr = pred_to_gt.get(pred_prot_i[i]["res_seq"])
            if gr is not None:
                c_pred.add((gr, pres))

    fnat = len(c_gt & c_pred) / len(c_gt) if c_gt else 0.0

    dockq = np.nan
    if np.isfinite(lrmsd) and np.isfinite(irmsd):
        dockq = (1/(1+(irmsd/irmsd_scale)**2) + 1/(1+(lrmsd/lrmsd_scale)**2) + fnat) / 3

    return {
        "LRMSD":          round(lrmsd, 4),
        "LRMSD_backbone": round(lrmsd_bb, 4) if np.isfinite(lrmsd_bb) else np.nan,
        "iRMSD":          round(irmsd, 4)    if np.isfinite(irmsd)    else np.nan,
        "Fnat":           round(fnat, 4),
        "DockQ_like":     round(dockq, 4)    if np.isfinite(dockq)    else np.nan,
        "superpose_rmsd": round(sup_rmsd, 4),
        "n_matched_atoms": len(pep_ri),
    }

# print(compute_peptide_metrics(
#     pred_path="/data/kelsey/code/agent/structllm/runs/3m17/round1/explore_high_eta_low_d_approach/fcrn_3m17/seed-1_sample-0/model.cif",
#     gt_path="/data/kelsey/code/agent/structllm_v2/cases/3m17/gt.cif",
#     protein_chain="A",
#     peptide_chain="C",
#     gt_peptide_chain="I",
#     gt_protein_chain="A",
# ))