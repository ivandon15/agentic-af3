# Authoritative objective profile: SAR plus GT epitope

This case has both a ground-truth epitope and peptide SAR weights. Use exactly these objectives:

```text
rank_score      = 0.5 * pep_rec_iptm + 0.5 * pae_score
crit_score      = weighted SAR critical-residue recall with off-target penalty
epitope_recall  = contacted input epitope residues / all input epitope residues
clash_low       = 1 - clash_atom_frac
```

The Pareto objectives are `rank_score`, `crit_score`, `epitope_recall`, and `clash_low`.
`n_valid >= 1` is only a participation gate. It is not a Pareto objective.

Each candidate is represented by one real structure: the structure maximizing:

```text
0.30 * rank_score + 0.30 * epitope_recall
+ 0.30 * crit_score + 0.10 * clash_low
```

All candidate-level Pareto coordinates come from that same representative structure.
