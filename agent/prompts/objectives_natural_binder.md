# Authoritative objective profile: transferred natural-binder pocket

## Evidence contract

The supplied receptor residues were transferred from the interface of a
biologically related natural binder. They define an approximate region in
which the target peptide may bind, rather than a ground-truth target-peptide
epitope or an exact residue-level contact map.

The natural binder and the target peptide may differ in size, topology,
sequence, orientation, and interface footprint. The target peptide may use
only part of the transferred interface, may contact nearby receptor residues
that are not listed, and need not reproduce the natural binder's complete
contact pattern.

Use the transferred interface as uncertain but biologically informative
localization evidence. Do not treat it as irrelevant, but do not assume that
greater agreement with every transferred residue is always structurally
better.

## Operational objectives

The pipeline reports the following quantities:

```text
rank_score      = 0.5 * pep_rec_iptm + 0.5 * pae_score
epitope_recall  = contacted transferred-interface residues
                  / all transferred-interface residues
clash_low       = 1 - clash_atom_frac
```

These definitions are retained for compatibility with the existing
optimization pipeline. Here, `epitope_recall` measures overlap with the
transferred natural-binder interface. It does not measure recovery of a known
target-peptide epitope and must not be described as such.

The Pareto objectives remain `rank_score`, `epitope_recall`, and `clash_low`.
`n_valid >= 1` is only a participation gate. `crit_score` is disabled and
must not be used to diagnose, rank, or propose candidates.

Each candidate is represented by one real structure: the structure maximizing:

```text
0.35 * rank_score + 0.50 * epitope_recall + 0.15 * clash_low
```

This composite is an operational parent-selection rule, not a statement that
complete transferred-interface coverage is the biological optimum.

## Interpretation rules

Interpret all objectives jointly and use the observed history to distinguish
among competing explanations.

- Low `epitope_recall` alone does not prove that localization guidance is too
  weak. It may reflect a smaller or shifted target-peptide footprint within
  the transferred interface.
- High `epitope_recall` alone does not prove that a pose is correct. It may
  reflect useful localization or excessive commitment to the natural
  binder's footprint.
- An increase in `epitope_recall` accompanied by worse `rank_score`, increased
  clashes, or reduced structural quality indicates a possible
  localization-versus-pose-quality trade-off.
- A low-recall structure with competitive `rank_score`, low clash, and a
  coherent receptor-bound pose remains a viable hypothesis.
- Repeated high-recall but low-confidence outcomes should not automatically
  be diagnosed as insufficient attraction; consider transferred-interface
  mismatch and pose refinement as alternative explanations.

## Proposal policy

Do not prescribe a fixed parameter direction merely because the evidence comes
from a natural binder. Determine parameter changes from observed structures,
objective trade-offs, force activation conditions, and prior rounds.

Maintain competing hypotheses when the evidence is ambiguous. Proposed tasks
should be diverse and interpretable, and should distinguish among:

1. failure to localize to the transferred interface;
2. excessive commitment to an approximate transferred footprint;
3. incorrect approach geometry or receptor penetration;
4. inadequate AF3-driven pose refinement after localization; and
5. a confidence or sampling limitation not explained by localization.

Do not optimize transferred-interface recall in isolation. All conclusions
must be supported by the available metrics and round history.
