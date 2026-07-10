# Figure Notes

## Interpretation Caveat

These figures are **not a strict apples-to-apples method benchmark**. The Protenix-pocket structures were generated with the **natural-binder-derived epitope/pocket** in `naturalbinder_epiwrong/epi_benchmark`; the agentic AF3 structures were generated with the cyclic benchmark **ground-truth epitope / GT-derived case definition**. Read the plots as a comparison of existing result collections, not as equal-information Protenix vs agentic AF3.

- `paired_best_dockq`: each line is one case; green means Agent best DockQ-like is higher, red means lower.
- `dockq_delta_by_case`: sorted per-case DockQ-like delta; this is the fastest way to spot outlier wins/losses.
- `best_metric_distributions`: per-case best-selected structure distributions for DockQ-like, peptide RMSD, and protein RMSD.
- `dockq_delta_vs_rmsd_delta`: checks whether DockQ gains are mostly explained by peptide placement or receptor/protein alignment differences.
- `sample_metric_histograms`: all generated samples, not just per-case best.

Counts: Agent higher DockQ-like in 32/65 cases, lower in 32/65 cases, near-tie abs(delta)<0.02 in 14/65 cases.
Mean DockQ-like delta: +0.0261; median: +0.0000.
Mean peptide RMSD delta: -1.72 A; mean protein RMSD delta: +0.19 A.
