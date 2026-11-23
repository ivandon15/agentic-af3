# Authoritative objective profile: GT epitope only

This case has a ground-truth epitope but no peptide SAR weights. Use exactly these objectives:

```text
rank_score      = 0.5 * pep_rec_iptm + 0.5 * pae_score
epitope_recall  = contacted input epitope residues / all input epitope residues
clash_low       = 1 - clash_atom_frac
```

The Pareto objectives are `rank_score`, `epitope_recall`, and `clash_low`.
`n_valid >= 1` is only a participation gate. It is not a Pareto objective.
`crit_score` is disabled and must not be used to diagnose, rank, or propose candidates.

Each candidate is represented by one real structure: the structure maximizing:

```text
0.35 * rank_score + 0.50 * epitope_recall + 0.15 * clash_low
```

All candidate-level Pareto coordinates come from that same representative structure.
