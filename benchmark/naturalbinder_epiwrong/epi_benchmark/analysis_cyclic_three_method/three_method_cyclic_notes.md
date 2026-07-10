# Three-Method Cyclic Comparison

## Interpretation Caveat

This is **not an apples-to-apples method benchmark**. The three result sets were generated under different information conditions:

- `agentic AF3` uses the cyclic benchmark **ground-truth epitope / GT-derived case definition** for guidance.
- `Protenix-pocket` here uses the **natural-binder-derived epitope/pocket** prepared in `naturalbinder_epiwrong/epi_benchmark`, not the same GT epitope supplied to the agentic AF3 runs.
- `vanilla AF3` is the unguided baseline from `benchmark/cyclic/results_vanilla/vanilla_metrics.csv`.

Therefore, the numbers below should be read as: **best structure quality from these existing result collections**, not as a fair comparison of AF3-agentic guidance vs Protenix-pocket under identical epitope information. In particular, when agentic AF3 wins, it may benefit from using ground-truth epitope information; when Protenix-pocket wins, it is notable because it does so despite using the natural-binder-derived pocket rather than the GT epitope.

- vanilla AF3: mean best DockQ-like=0.1074, median=0.0987, >=0.23=0/65, >=0.49=0/65.
- agentic AF3: mean best DockQ-like=0.2460, median=0.2146, >=0.23=30/65, >=0.49=3/65.
- Protenix-pocket: mean best DockQ-like=0.2202, median=0.2215, >=0.23=29/65, >=0.49=4/65.

Winner counts: vanilla AF3=7, agentic AF3=32, Protenix-pocket=26 out of 65 common cases.
Agentic - Protenix-pocket: mean=+0.0257, median=+0.0363.
Agentic - vanilla: mean=+0.1386, median=+0.1319.
Protenix-pocket - vanilla: mean=+0.1128, median=+0.0728.
