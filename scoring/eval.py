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
from af3_epitope.params import validate_normal_mode
from scoring.metrics import (
    compute_approach_geometry,
    compute_clash,
    compute_com_dist,
    compute_epitope_recall,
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
    structure_selection_score,
)


def _asym_to_chain(asym_id: int) -> str:
    return chr(64 + asym_id)


def eval_ensemble(
    output_dir: str | Path,
    case: CaseConfig,
    normal_mode: str = "pca",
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
        epitope_recall  — fraction of input epitope residues contacted
        pae_min_pep_rec — minimum chain-pair PAE between peptide and receptor
        pep_rec_iptm    — mean chain-pair iPTM between peptide and receptor
        pae_score       — 1 / (1 + pae_min / 5.0)
        rank_score      — 0.5*iptm + 0.5*pae_score (NaN if filter_pass=False)
        filter_pass     — True if all hard filters passed
        filter_reason   — "" | "clash" | "must_contact" | "must_not_contact"
    """
    output_dir = Path(output_dir)
    validate_normal_mode(normal_mode)
    cifs = sorted(glob.glob(str(output_dir / "**/seed-*_sample-*/model.cif"), recursive=True))
    if not cifs:
        # AF3 v3.0.3 prefixes per-sample artefacts with the fold/sample name.
        cifs = sorted(glob.glob(
            str(output_dir / "**/seed-*_sample-*/*_model.cif"), recursive=True
        ))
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
        epitope_recall = compute_epitope_recall(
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
        # GT-epitope-only cases intentionally have no peptide SAR weights.
        # In that case use the peptide-receptor chain-pair PAE for ranking.
        ranking_pae = sar_pae if not math.isnan(sar_pae) else pae_min
        pae_sc = pae_to_score(ranking_pae) if not math.isnan(ranking_pae) else float("nan")

        passed, reason = filter_structure(
            clash_frac=clash_frac,
            contacts=contacts,
            must_contact=sc.must_contact,
            must_not_contact=sc.must_not_contact,
            max_clash_frac=sc.max_clash_frac,
            epitope_recall=epitope_recall,
            min_epitope_recall=sc.min_epitope_recall,
        )

        r_score = (
            rank_score(iptm, pae_sc)
            if passed and not math.isnan(iptm) and not math.isnan(pae_sc)
            else float("nan")
        )

        row = {
            "sample":                     label,
            "force_normal_mode":          normal_mode,
            "n_clash_res":                nclash,
            "n_pep_res":                  n_pep_res,
            "clash_frac":                 round(clash_frac, 3),
            "clash_atom_frac":            round(clash_atom_frac, 3),
            "com_dist":                   com_dist,
            "rg_pep":                     rg_pep,
            "approach_angle_deg":         approach_angle,
            "signed_depth_ang":           signed_depth,
            "approach_angle_local_deg":   approach_geo["approach_angle_local_deg"],
            "signed_depth_local_ang":     approach_geo["signed_depth_local_ang"],
            "crit_score":                 crit_score,
            "epitope_recall":             epitope_recall,
            "pae_min_pep_rec":            pae_min,
            "pep_rec_iptm":               iptm,
            "sar_pae":                    sar_pae,
            "pae_score":                  pae_sc,
            "rank_score":                 r_score,
            "filter_pass":                passed,
            "filter_reason":              reason,
        }
        # Local-density runs intentionally do not persist PCA diagnostics. The
        # runtime normal is recorded by ``force_normal_mode`` instead.
        if normal_mode == "pca":
            row.update({
                "approach_angle_pca_deg": approach_geo["approach_angle_pca_deg"],
                "signed_depth_pca_ang": approach_geo["signed_depth_pca_ang"],
                "pca_local_normal_angle_deg": approach_geo["pca_local_normal_angle_deg"],
                "pca_local_side_disagreement": approach_geo["pca_local_side_disagreement"],
            })
        rows.append(row)

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, use_crit_score: bool = False) -> dict:
    """Aggregate eval_ensemble output into a stats dict.

    All statistics are computed over filter_pass=True structures only.
    """
    normal_mode = (
        str(df["force_normal_mode"].iloc[0])
        if not df.empty and "force_normal_mode" in df.columns
        else "pca"
    )
    if df.empty:
        return {"n_total": 0, "n_valid": 0, "filter_counts": {}, "best": None}

    valid = df[df["filter_pass"]].dropna(subset=["rank_score"]).copy()
    if not valid.empty:
        valid["clash_low"] = 1.0 - valid["clash_atom_frac"].fillna(1.0)
        valid["selection_score"] = valid.apply(
            lambda row: structure_selection_score(
                rank=float(row["rank_score"]),
                epitope_recall=float(row["epitope_recall"]),
                clash_low=float(row["clash_low"]),
                crit_score=float(row["crit_score"]),
                use_crit_score=use_crit_score,
            ),
            axis=1,
        )
        valid = valid.sort_values(
            ["selection_score", "rank_score", "epitope_recall", "clash_low", "sample"],
            ascending=[False, False, False, False, True],
        )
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
            "epitope_recall_mean": _r0(df["epitope_recall"].mean(), 3),
            "epitope_recall_best": _r0(df["epitope_recall"].max(), 3),
        }

    representative = valid.iloc[0]

    def _r(x, n=4):
        return round(float(x), n)

    summary = {
        "n_total":          len(df),
        "n_valid":          len(valid),
        "force_normal_mode": normal_mode,
        "filter_counts":    filter_counts,
        # One coherent, real structure used for candidate-level optimization.
        "representative_sample": str(representative["sample"]),
        "representative_selection_score": float(representative["selection_score"]),
        "representative_rank_score": float(representative["rank_score"]),
        "representative_crit_score": float(representative["crit_score"]),
        "representative_epitope_recall": float(representative["epitope_recall"]),
        "representative_clash_low": float(representative["clash_low"]),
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
        # Epitope recall
        "epitope_recall_mean": _r(valid["epitope_recall"].mean(), 3),
        "epitope_recall_best": _r(valid["epitope_recall"].max(), 3),
        # AF3 confidence
        "iptm_mean":        _r(valid["pep_rec_iptm"].mean(), 3),
        "iptm_best":        _r(valid["pep_rec_iptm"].max(), 3),
        "pae_min_mean":     _r(valid["pae_min_pep_rec"].mean(), 3),
        "pae_min_best":     _r(valid["pae_min_pep_rec"].min(), 3),
        "sar_pae_mean":     _r(valid["sar_pae"].mean(), 3),
        "sar_pae_best":     _r(valid["sar_pae"].min(), 3),
        # Best structure
        "best_sample":      representative["sample"],
        "best_rank_score":  _r(representative["rank_score"]),
        "best_clash_frac":       _r(representative["clash_frac"], 3),
        "best_clash_atom_frac":  _r(representative["clash_atom_frac"], 3),
        "best_com_dist":    _r(representative["com_dist"], 2),
        "best_approach_angle": _r(representative["approach_angle_deg"], 1),
        "best_signed_depth":   _r(representative["signed_depth_ang"], 2),
        "best_rg":          _r(representative["rg_pep"], 2),
        "best_crit_score":  _r(representative["crit_score"], 3),
        "best_epitope_recall": _r(representative["epitope_recall"], 3),
        "best_iptm":        _r(representative["pep_rec_iptm"], 3),
        "best_pae_min":     _r(representative["pae_min_pep_rec"], 3),
        "best_sar_pae":     _r(representative["sar_pae"], 3),
        # Top 5 by the same real-structure selection rule.
        "top5": valid.head(5)[
            ["sample", "selection_score", "rank_score", "clash_frac", "clash_atom_frac", "com_dist",
             "rg_pep", "crit_score", "epitope_recall", "pep_rec_iptm", "sar_pae", "pae_score"]
        ].to_dict("records"),
    }
    if normal_mode == "pca":
        summary.update({
            "best_pca_signed_depth": _r(representative["signed_depth_pca_ang"], 2),
            "best_local_signed_depth": _r(representative["signed_depth_local_ang"], 2),
            "best_local_approach_angle": _r(representative["approach_angle_local_deg"], 1),
            "best_pca_local_normal_angle": _r(representative["pca_local_normal_angle_deg"], 1),
            "best_pca_local_side_disagreement": bool(
                representative["pca_local_side_disagreement"]
            ),
        })
    return summary
