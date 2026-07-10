"""
scoring/eval.py — Evaluate an ensemble of AF3 output structures.

eval_ensemble() iterates over all model.cif files in an AF3 output directory,
computes per-structure metrics, applies three hard filters, and ranks the
passing structures by rank_score = 0.5*iptm + 0.5*pae_score.

summarize() aggregates eval_ensemble() output into a stats dict for
reporting and agent consumption.
"""
from __future__ import annotations

import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cases.schema import CaseConfig
from scoring.metrics import (
    compute_approach_geometry,
    compute_clash,
    compute_com_dist,
    compute_pocket_coverage,
    compute_rg,
    compute_sar_contacts,
    read_af3_conf,
    read_sar_weighted_pae,
)
from scoring.score_fn import (
    check_must_contact,
    compute_crit_score,
    filter_structure,
    pae_to_score,
    rank_score,
)


def _asym_to_chain(asym_id: int) -> str:
    return chr(64 + asym_id)


def eval_ensemble(
    output_dir: str | Path,
    case: CaseConfig,
) -> pd.DataFrame:
    """Evaluate all model.cif files under output_dir.

    Searches recursively for seed-*/sample-*/model.cif (AF3 output structure).

    Returns a DataFrame with one row per structure:
        sample          — relative path label (seed-X_sample-Y)
        n_clash_res     — peptide residues with >= clash_atoms_per_res atoms clashing
        n_pep_res       — total peptide residues
        clash_frac      — n_clash_res / n_pep_res
        com_dist        — peptide COM to epitope COM distance (Å, diagnostic only)
        rg_pep          — peptide radius of gyration (Å, diagnostic only)
        crit_score      — weighted critical-residue recall (with penalty)
        pocket_coverage — fraction of predicted interface residues in input pocket
        pae_min_pep_rec — minimum chain-pair PAE between peptide and receptor
        pep_rec_iptm    — mean chain-pair iPTM between peptide and receptor
        pae_score       — 1 / (1 + pae_min / 5.0)
        rank_score      — 0.5*iptm + 0.5*pae_score (NaN if filter_pass=False)
        filter_pass     — True if all hard filters passed
        filter_reason   — "" | "clash" | "must_contact" | "must_not_contact"
    """
    output_dir = Path(output_dir)
    cifs = sorted(glob.glob(str(output_dir / "**/seed-*_sample-*/model.cif"), recursive=True))
    if not cifs:
        cifs = sorted(glob.glob(str(output_dir / "*/seed-*_sample-*/model.cif")))

    sc = case.scoring
    pep_chain = _asym_to_chain(case.pep_asym_id)
    rec_chains = tuple(_asym_to_chain(i) for i in case.rec_chains)

    # epitope_residues is [[asym_id, resid], ...] — convert asym_id to chain letter
    epi_residues_chains = [[_asym_to_chain(r[0]), r[1]] for r in case.epitope_residues]

    # 0-based chain indices for AF3 confidence arrays
    pep_chain_idx = case.pep_asym_id - 1
    rec_chain_idxs = [a - 1 for a in case.rec_chains]

    rows = []
    for cif in cifs:
        sample_dir = Path(cif).parent
        label = f"{sample_dir.parent.name}_{sample_dir.name}"

        nclash, n_pep_res, n_clash_atoms, n_pep_atoms = compute_clash(
            cif, pep_chain, rec_chains,
            cutoff=sc.clash_cutoff_aa,
            atoms_per_res=sc.clash_atoms_per_res)
        clash_frac      = nclash / n_pep_res if n_pep_res > 0 else 1.0
        clash_atom_frac = n_clash_atoms / n_pep_atoms if n_pep_atoms > 0 else 1.0
        com_dist = compute_com_dist(cif, pep_chain, epi_residues_chains)
        rg_pep = compute_rg(cif, pep_chain)
        contacts = compute_sar_contacts(
            cif,
            pep_chain=pep_chain,
            rec_chains=rec_chains,
            epi_residues=epi_residues_chains,
            ca_filter_dist=sc.ca_filter_dist,
            contact_cutoff=sc.contact_cutoff,
            min_rec_atoms=sc.min_rec_atoms,
        )
        crit_score = compute_crit_score(
            contacts, case.sar_weights,
            crit_threshold=2.3,
            lam=sc.crit_lambda,
        )
        pocket_coverage = compute_pocket_coverage(
            cif,
            pep_chain=pep_chain,
            rec_chains=rec_chains,
            epi_residues=epi_residues_chains,
            contact_cutoff=sc.contact_cutoff,
        )
        approach_geo = compute_approach_geometry(
            cif, pep_chain, rec_chains, epi_residues_chains
        )
        approach_angle = approach_geo["approach_angle_deg"]
        signed_depth   = approach_geo["signed_depth_ang"]
        conf = read_af3_conf(sample_dir, pep_chain_idx, rec_chain_idxs)
        pae_min = conf["pae_min_pep_rec"]
        iptm = conf["pep_rec_iptm"]

        sar_pae = read_sar_weighted_pae(
            sample_dir, pep_chain, rec_chains, case.sar_weights
        )
        pae_sc = pae_to_score(sar_pae) if not math.isnan(sar_pae) else float("nan")

        passed, reason = filter_structure(
            clash_frac=clash_frac,
            contacts=contacts,
            must_contact=sc.must_contact,
            must_not_contact=sc.must_not_contact,
            max_clash_frac=sc.max_clash_frac,
            pocket_coverage=pocket_coverage,
            min_epi_recall=sc.min_epi_recall,
        )

        r_score = (
            rank_score(iptm, pae_sc)
            if passed and not math.isnan(iptm) and not math.isnan(pae_sc)
            else float("nan")
        )

        rows.append({
            "sample":                     label,
            "n_clash_res":                nclash,
            "n_pep_res":                  n_pep_res,
            "clash_frac":                 round(clash_frac, 3),
            "clash_atom_frac":            round(clash_atom_frac, 3),
            "com_dist":                   com_dist,
            "rg_pep":                     rg_pep,
            "approach_angle_deg":         approach_angle,
            "signed_depth_ang":           signed_depth,
            "crit_score":                 crit_score,
            "pocket_coverage":            pocket_coverage,
            "pae_min_pep_rec":            pae_min,
            "pep_rec_iptm":               iptm,
            "sar_pae":                    sar_pae,
            "pae_score":                  pae_sc,
            "rank_score":                 r_score,
            "filter_pass":                passed,
            "filter_reason":              reason,
        })

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Aggregate eval_ensemble output into a stats dict.

    All statistics are computed over filter_pass=True structures only.
    """
    if df.empty:
        return {"n_total": 0, "n_valid": 0, "filter_counts": {}, "best": None}

    valid = df[df["filter_pass"]].dropna(subset=["rank_score"]).copy()
    valid = valid.sort_values(["crit_score", "rank_score"], ascending=[False, False])
    filter_counts = (
        df[~df["filter_pass"]]["filter_reason"].value_counts().to_dict()
    )

    if valid.empty:
        # Still compute approach geometry even when n_valid=0 — this is exactly
        # when direction diagnostics are most valuable for the LLM agent.
        def _r0(x, n=4):
            try:
                return round(float(x), n)
            except Exception:
                return None
        aa_col = df["approach_angle_deg"].dropna()
        sd_col = df["signed_depth_ang"].dropna()
        best_aa_idx = aa_col.idxmin() if not aa_col.empty else None
        return {
            "n_total":             len(df),
            "n_valid":             0,
            "filter_counts":       filter_counts,
            "best":                None,
            "approach_angle_best": _r0(aa_col.min(), 1) if not aa_col.empty else None,
            "approach_angle_mean": _r0(aa_col.mean(), 1) if not aa_col.empty else None,
            "signed_depth_best":   _r0(df.loc[best_aa_idx, "signed_depth_ang"], 2) if best_aa_idx is not None else None,
            "signed_depth_mean":   _r0(sd_col.mean(), 2) if not sd_col.empty else None,
            "com_dist_mean":       _r0(df["com_dist"].mean(), 2),
            "com_dist_best":       _r0(df["com_dist"].min(), 2),
            "crit_score_mean":     _r0(df["crit_score"].mean(), 3),
            "crit_score_best":     _r0(df["crit_score"].max(), 3),
            "pocket_coverage_mean": _r0(df["pocket_coverage"].mean(), 3),
            "pocket_coverage_best": _r0(df["pocket_coverage"].max(), 3),
        }

    best = valid.iloc[0]  # already sorted by crit_score → rank_score

    def _r(x, n=4):
        return round(float(x), n)

    return {
        "n_total":          len(df),
        "n_valid":          len(valid),
        "filter_counts":    filter_counts,
        # Ranking signal
        "rank_mean":        _r(valid["rank_score"].mean()),
        "rank_best":        _r(valid["rank_score"].max()),
        # Geometry (diagnostic)
        "com_dist_mean":    _r(valid["com_dist"].mean(), 2),
        "com_dist_best":    _r(valid["com_dist"].min(), 2),
        "rg_mean":          _r(valid["rg_pep"].mean(), 2),
        # Clash (diagnostic — lower is better)
        "clash_atom_frac_mean": _r(valid["clash_atom_frac"].mean(), 3),
        "clash_atom_frac_best": _r(valid["clash_atom_frac"].min(), 3),
        # Approach geometry (over all structures)
        "approach_angle_best": _r(df["approach_angle_deg"].dropna().min(), 1),
        "approach_angle_mean": _r(df["approach_angle_deg"].dropna().mean(), 1),
        "signed_depth_best":   _r(df.loc[df["approach_angle_deg"] == df["approach_angle_deg"].min(), "signed_depth_ang"].iloc[0] if not df["approach_angle_deg"].dropna().empty else float("nan"), 2),
        "signed_depth_mean":   _r(df["signed_depth_ang"].dropna().mean(), 2),
        # SAR
        "crit_score_mean":  _r(valid["crit_score"].mean(), 3),
        "crit_score_best":  _r(valid["crit_score"].max(), 3),
        # Pocket coverage
        "pocket_coverage_mean": _r(valid["pocket_coverage"].mean(), 3),
        "pocket_coverage_best": _r(valid["pocket_coverage"].max(), 3),
        # AF3 confidence
        "iptm_mean":        _r(valid["pep_rec_iptm"].mean(), 3),
        "iptm_best":        _r(valid["pep_rec_iptm"].max(), 3),
        "pae_min_mean":     _r(valid["pae_min_pep_rec"].mean(), 3),
        "pae_min_best":     _r(valid["pae_min_pep_rec"].min(), 3),
        "sar_pae_mean":     _r(valid["sar_pae"].mean(), 3),
        "sar_pae_best":     _r(valid["sar_pae"].min(), 3),
        # Best structure
        "best_sample":      best["sample"],
        "best_rank_score":  _r(best["rank_score"]),
        "best_clash_frac":       _r(best["clash_frac"], 3),
        "best_clash_atom_frac":  _r(best["clash_atom_frac"], 3),
        "best_com_dist":    _r(best["com_dist"], 2),
        "best_approach_angle": _r(best["approach_angle_deg"], 1),
        "best_signed_depth":   _r(best["signed_depth_ang"], 2),
        "best_rg":          _r(best["rg_pep"], 2),
        "best_crit_score":  _r(best["crit_score"], 3),
        "best_pocket_coverage": _r(best["pocket_coverage"], 3),
        "best_iptm":        _r(best["pep_rec_iptm"], 3),
        "best_pae_min":     _r(best["pae_min_pep_rec"], 3),
        "best_sar_pae":     _r(best["sar_pae"], 3),
        # Top 5 by crit_score → rank_score
        "top5": valid.head(5)[
            ["sample", "rank_score", "clash_frac", "clash_atom_frac", "com_dist",
             "rg_pep", "crit_score", "pocket_coverage", "pep_rec_iptm", "sar_pae", "pae_score"]
        ].to_dict("records"),
    }
