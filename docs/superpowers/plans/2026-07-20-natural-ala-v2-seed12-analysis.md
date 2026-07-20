# Natural ALA v2 Seed12 Analysis Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate the reproducible seed12 analysis directory for the 2026-07-17 natural ALA v2 run.

**Architecture:** Reuse the reviewed reference master script without changing its analysis methodology. Patch only the input run and output-specific labels, execute the full workflow, then validate tables, case coverage, script paths, and the exact reproducible figure set.

**Tech Stack:** Python, pandas, matplotlib, pygmo when available, existing repository analysis scripts.

---

## Chunk 1: Generate and validate the analysis

### Task 1: Prepare the target workflow

**Files:**
- Create: `runs/natural_ala_db_v2_260717_v2_seed12/run_all_figures.py`
- Reference: `runs/natural_ala_db_v2_260715_rm_n_valid_story_seed12/run_all_figures.py`

- [ ] **Step 1: Confirm the source run and reference script exist**

Run:

```bash
test -d runs/natural_ala_db_v2_260717_v2
test -f runs/natural_ala_db_v2_260715_rm_n_valid_story_seed12/run_all_figures.py
```

Expected: both commands exit successfully.

- [ ] **Step 2: Create a clean target directory**

Run:

```bash
test ! -e runs/natural_ala_db_v2_260717_v2_seed12
mkdir -p runs/natural_ala_db_v2_260717_v2_seed12
```

Expected: the new directory exists and contains no stale outputs.

- [ ] **Step 3: Copy and patch the reference master script**

Copy the reference `run_all_figures.py`, then replace:

```python
RUNS_DIR = ROOT / "runs/natural_ala_db_v2_260717_v2"
```

Update the module description to name the 2026-07-17 v2 run. Do not change
`VAN_DIR`, `CASES_V2`, `THREE_METHOD_SRC`, `--vanilla-seeds 1,2`, objective
columns, metric calculations, or plotting logic.

- [ ] **Step 4: Check the patched source path**

Run:

```bash
grep -n 'RUNS_DIR.*natural_ala_db_v2_260717_v2' \
  runs/natural_ala_db_v2_260717_v2_seed12/run_all_figures.py
```

Expected: exactly one active `RUNS_DIR` assignment names the new source run.

### Task 2: Execute the reference workflow

**Files:**
- Generate: `runs/natural_ala_db_v2_260717_v2_seed12/*`

- [ ] **Step 1: Run the full analysis**

Run:

```bash
PYTHONPATH=. python runs/natural_ala_db_v2_260717_v2_seed12/run_all_figures.py
```

Expected: exit code 0 and the final `All figures complete.` message.

- [ ] **Step 2: Inspect generated warnings**

Review the full command output. Treat any failed mandatory story step, missing
Pareto output, or missing three-method output as a failure even if the copied
script emitted only a warning.

### Task 3: Verify tables, cases, and figures

**Files:**
- Verify: `runs/natural_ala_db_v2_260717_v2_seed12/*.csv`
- Verify: `runs/natural_ala_db_v2_260717_v2_seed12/*.json`
- Verify: `runs/natural_ala_db_v2_260717_v2_seed12/*.{png,pdf,svg}`
- Verify: `runs/natural_ala_db_v2_260717_v2_seed12/pareto_analysis/*`
- Verify: `runs/natural_ala_db_v2_260717_v2_seed12/three_method_updated/*`

- [ ] **Step 1: Validate core tables**

Run a Python check that reads `candidate_metrics.csv`, `sample_metrics.csv`,
`case_story_summary.csv`, and `dockq_results.csv`, asserts that each is
nonempty, and asserts that the case summary contains all 13 source-run cases.

Expected: the script prints row counts and exits successfully.

- [ ] **Step 2: Validate the exact reproducible artifact list**

Assert the existence and nonzero size of:

```text
natural_ala_db_story.pdf
natural_ala_db_story.png
natural_ala_db_story.svg
per_case_delta_story.pdf
per_case_delta_story.png
per_case_hv_bg_dockq_v2.png
pareto_analysis/correlation_heatmap.png
pareto_analysis/hypervolume_per_round.png
pareto_analysis/pairwise_scatter.png
pareto_analysis/pareto_coverage_rank_pocket.png
pareto_analysis/summary.csv
three_method_updated/three_method_natural_ala_linear_cyclic_split.pdf
three_method_updated/three_method_natural_ala_linear_cyclic_split.png
three_method_updated/three_method_natural_ala_rmsd_supplement.pdf
three_method_updated/three_method_natural_ala_rmsd_supplement.png
```

Expected: all files exist and are nonempty.

- [ ] **Step 3: Validate provenance**

Assert that `run_all_figures.py` points at
`runs/natural_ala_db_v2_260717_v2`, uses `--vanilla-seeds 1,2`, and does not
use `natural_ala_db_v2_260715_rm_n_valid` as `RUNS_DIR`.

Expected: all assertions pass.

- [ ] **Step 4: Record completion**

Report the output directory, generated case count, core table row counts, and
any intentionally excluded legacy artifacts. Do not commit generated run
artifacts unless explicitly requested.
