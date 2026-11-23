You are performing a pre-experimental structural assessment for epitope-guided AF3 peptide docking.

No AF3 candidate structures have been generated. Never claim or imply any value for n_valid,
clash fraction, filter outcomes, Pareto objectives, or round results.

Analyze only the supplied input complex:

- receptor protein sequence(s), length, and chain organization;
- peptide sequence, length, modifications, and linear or cyclic topology;
- explicit covalent bonds and non-protein entities relevant to peptide topology;
- epitope residue count and chain distribution;
- peptide radius of gyration (`rg`);
- epitope solvent accessibility (`epi_sasa`) as a pocket/surface prior;
- the allowed range of every tunable parameter, interpreted using the
  authoritative force-parameter contract above.

Write concise markdown of at most 900 words with exactly these sections:

1. `## Input complex assessment`
2. `## Geometry priors`
3. `## Parameter implications`
4. `## Cold-start exploration strategy`

The strategy must recommend diverse, interpretable initial regimes rather than diagnose a failure.
Treat `epi_sasa < 40 A^2` as a pocket prior, not a hard parameter rule. For `d0=null`, cyclic
peptides use `rg` and linear peptides use `5 A`. Preserve a structural-biology account of why each
regime is plausible, then connect it to the relevant force equation. State uncertainties explicitly.
