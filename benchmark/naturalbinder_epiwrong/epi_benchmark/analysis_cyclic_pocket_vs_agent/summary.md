# Cyclic Protenix Pocket vs Agent Comparison

Metric note: DockQ_like, peptide_rmsd/LRMSD, iRMSD, Fnat, and protein_rmsd/superpose_rmsd were computed with `analysis.metrics.compute_peptide_metrics` using receptor superposition against `benchmark/cyclic/pepdb/*/complex_fixed.pdb`.

## Interpretation Caveat

This is **not a strict apples-to-apples comparison of the two methods**. The Protenix-pocket outputs in this analysis use the **natural-binder-derived epitope/pocket** from `naturalbinder_epiwrong/epi_benchmark`, while the agentic AF3 runs in `runs/cyclic_vanilla_failed_agent` use the cyclic benchmark **ground-truth epitope / GT-derived case definition** for guidance.

So the tables below compare **the best structures present in the two existing result collections**, not equal-information runs. Agentic AF3 may be advantaged by GT epitope information; Protenix-pocket wins are especially interesting because they occur under the natural-binder-derived pocket setting rather than the GT epitope setting.

## Coverage

- Agent: 3184/3184 samples with metrics, 65 cases.
- Protenix-pocket: 3250/3250 samples with metrics, 65 cases.

## Best-Per-Case Summary

- Paired cases: 65
- Protenix-pocket: best DockQ-like mean=0.2202, median=0.2215; peptide RMSD mean=15.02 A, median=10.26 A; protein RMSD mean=6.03 A, median=2.20 A.
- Agent: best DockQ-like mean=0.2464, median=0.2339; peptide RMSD mean=13.30 A, median=9.83 A; protein RMSD mean=6.22 A, median=3.24 A.
- Agent - Protenix-pocket delta: DockQ mean=+0.0261, median=+0.0000; peptide RMSD mean=-1.72 A; protein RMSD mean=+0.19 A.
- Cases where Agent has higher best DockQ-like: 32/65.

### Largest Agent Gains

| case   | Protenix-pocket_dockq_best | Agent_dockq_best | delta_dockq_agent_minus_pocket |
| ------ | -------------------------- | ---------------- | ------------------------------ |
| 8bwf_a | 0.087                      | 0.7961           | 0.7091                         |
| 9mxk_B | 0.2232                     | 0.6879           | 0.4647                         |
| 9bt3_f | 0.0284                     | 0.4307           | 0.4023                         |
| 9gvu_D | 0.0438                     | 0.4277           | 0.3839                         |
| 7n43_F | 0.0185                     | 0.3901           | 0.3716                         |
| 9b0a_C | 0.2547                     | 0.6057           | 0.351                          |
| 8jjs_I | 0.086                      | 0.3795           | 0.2935                         |
| 7yv1_I | 0.0782                     | 0.3585           | 0.2803                         |
| 7z8o_B | 0.0197                     | 0.2672           | 0.2475                         |
| 9bt7_C | 0.0319                     | 0.2616           | 0.2297                         |

### Largest Agent Losses

| case   | Protenix-pocket_dockq_best | Agent_dockq_best | delta_dockq_agent_minus_pocket |
| ------ | -------------------------- | ---------------- | ------------------------------ |
| 7zkr_B | 0.8046                     | 0.1644           | -0.6402                        |
| 8ei6_C | 0.4284                     | 0.0623           | -0.3661                        |
| 9j8t_C | 0.5583                     | 0.2131           | -0.3452                        |
| 8dnz_D | 0.6388                     | 0.3127           | -0.3261                        |
| 7uxq_D | 0.4634                     | 0.1585           | -0.3049                        |
| 8j3s_E | 0.4094                     | 0.1184           | -0.291                         |
| 7rnw_X | 0.4557                     | 0.209            | -0.2467                        |
| 8aaa_B | 0.5921                     | 0.3654           | -0.2267                        |
| 9den_D | 0.3013                     | 0.104            | -0.1973                        |
| 9glw_B | 0.4039                     | 0.2083           | -0.1956                        |
