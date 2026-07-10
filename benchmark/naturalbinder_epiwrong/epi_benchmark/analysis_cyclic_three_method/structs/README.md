# Copied Structures For Visual Inspection

These directories contain representative best structures for cases where one of the three result collections has the largest winner margin:

- `vanilla.cif`
- `agentic.cif`
- `protenix_pocket.cif`
- `native_complex_fixed.pdb`
- `README.txt` with source paths and metrics

## Interpretation Caveat

This set is for **visual inspection**, not for a strict equal-information benchmark.

The compared structures were generated under different guidance information:

- `agentic.cif` comes from `runs/cyclic_vanilla_failed_agent`, where agentic AF3 uses the cyclic benchmark **ground-truth epitope / GT-derived case definition**.
- `protenix_pocket.cif` comes from `naturalbinder_epiwrong/epi_benchmark/output`, where Protenix-pocket uses the **natural-binder-derived epitope/pocket**.
- `vanilla.cif` comes from the unguided vanilla AF3 cyclic run.

Therefore, the copied examples answer: "what do the best structures in the existing result collections look like?" They should not be interpreted as a fair Protenix-pocket vs agentic AF3 comparison under identical epitope information.

