"""
scoring/score_fn.py — Scoring and filtering functions for structllm_v2.

Framework: layered hard filters → rank by iptm + pae_score.

Filter layers (in order):
  1. clash_frac ≤ max_clash_frac               (residue-level clash fraction)
     A peptide residue is clashing if >= clash_atoms_per_res heavy atoms
     are within clash_cutoff_aa Å of any receptor heavy atom.
  2. must_contact / must_not_contact            (hard SAR residue constraints)
     If must_contact=[] and must_not_contact=[], layer 2 always passes.
  3. epitope_recall >= min_epitope_recall       (0.0 = disabled)

Ranking (filter_pass=True only):
  rank_score = 0.5 × iptm + 0.5 × pae_score

Note: crit_score is computed and reported for analysis/ranking purposes
but is not used as a hard filter.
"""
from __future__ import annotations


def pae_to_score(pae_min: float) -> float:
    """Convert PAE (Å) to a [0, 1] score. Half-point at 5 Å."""
    return 1.0 / (1.0 + pae_min / 5.0)


def rank_score(iptm: float, pae_score: float) -> float:
    """Final ranking score for filter-passing structures.

    rank_score = 0.5 × iptm + 0.5 × pae_score
    """
    return 0.5 * iptm + 0.5 * pae_score


def structure_selection_score(
    rank: float,
    epitope_recall: float,
    clash_low: float,
    crit_score: float = 0.0,
    use_crit_score: bool = False,
) -> float:
    """Score one real structure for candidate-level representation."""
    if use_crit_score:
        return (
            0.30 * rank
            + 0.30 * epitope_recall
            + 0.30 * crit_score
            + 0.10 * clash_low
        )
    return 0.35 * rank + 0.50 * epitope_recall + 0.15 * clash_low


def compute_crit_score(
    contacts: dict[int, int],
    sar_weights: dict[str, float],
    crit_threshold: float = 2.3,
    lam: float = 5.0,
) -> float:
    """Weighted critical-residue recall with penalty for noise contacts.

    Formula:
        crit_score = w_recalled / (w_total + λ × penalty)

    where:
        w_recalled = Σ w[r]  for critical residues (w ≥ crit_threshold) in contacts
        w_total    = Σ w[r]  for all critical residues
        penalty    = Σ n_rec_atoms  for low-weight residues (w < 1.0) in contacts

    Args:
        contacts:        {pep_resid: n_rec_atoms} from compute_sar_contacts()
        sar_weights:     {str(resid): weight} from case config
        crit_threshold:  weight cutoff to be "critical" (default 2.3)
        lam:             penalty strength for contacts at low-weight residues (default 5.0)

    Returns:
        crit_score in [0, 1]. Returns 1.0 if no critical residues are defined.
    """
    w = {int(k): float(v) for k, v in sar_weights.items()}

    crit_total = sum(v for v in w.values() if v >= crit_threshold)
    if crit_total == 0:
        return 1.0  # no critical residues → always pass

    w_recalled = sum(
        w[r] for r, _ in contacts.items()
        if w.get(r, 0.0) >= crit_threshold
    )
    penalty = sum(
        n for r, n in contacts.items()
        if w.get(r, 1.0) < 1.0
    )
    return w_recalled / (crit_total + lam * penalty)


def check_must_contact(
    contacts: dict[int, int],
    must_contact: list[int],
    must_not_contact: list[int],
) -> tuple[bool, str]:
    """Check must_contact and must_not_contact constraints.

    Returns:
        (pass, reason)  — reason is "" on pass, "must_contact" or "must_not_contact" on fail.
    """
    contacted = set(contacts.keys())
    missing = set(must_contact) - contacted
    if missing:
        return False, "must_contact"
    forbidden = set(must_not_contact) & contacted
    if forbidden:
        return False, "must_not_contact"
    return True, ""


def filter_structure(
    clash_frac: float,
    contacts: dict[int, int],
    must_contact: list[int],
    must_not_contact: list[int],
    max_clash_frac: float,
    epitope_recall: float = 0.0,
    min_epitope_recall: float = 0.0,
) -> tuple[bool, str]:
    """Apply three hard filters in order.

    Layer 1: Clash        — clash_frac ≤ max_clash_frac
    Layer 2: must_contact — all must_contact residues contacted,
                            none of must_not_contact residues contacted
    Layer 3: epitope_recall — epitope_recall >= min_epitope_recall (skipped if 0.0)

    Returns:
        (filter_pass, reason)  — reason is "" when filter_pass=True,
        otherwise "clash" | "must_contact" | "must_not_contact" | "epitope_recall".
    """
    if clash_frac > max_clash_frac:
        return False, "clash"
    passed, reason = check_must_contact(contacts, must_contact, must_not_contact)
    if not passed:
        return False, reason
    if min_epitope_recall > 0.0 and epitope_recall < min_epitope_recall:
        return False, "epitope_recall"
    return True, ""
