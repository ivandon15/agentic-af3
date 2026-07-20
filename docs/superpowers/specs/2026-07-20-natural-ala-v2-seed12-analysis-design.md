# Natural ALA v2 seed12 analysis design

## Goal

Generate `runs/natural_ala_db_v2_260717_v2_seed12` from
`runs/natural_ala_db_v2_260717_v2`, matching the analysis products and
methodology in
`runs/natural_ala_db_v2_260715_rm_n_valid_story_seed12`.

## Approach

Copy the reference directory's reproducible master script,
`run_all_figures.py`, into the new output directory. Change only the source run
path and run-specific labels so that all analysis logic remains aligned with
the reference. Keep `benchmark/natural_ala_db/cases_v2`,
`runs/natural_ala_db`, and vanilla seeds `1,2` unchanged.

The script will regenerate, rather than copy, the story metrics and figures,
the four-objective hypervolume visualization, Pareto analysis, and updated
three-method comparisons.

The reference directory's `agent_analysis_clean.png` and
`agent_analysis_clean.pdf` are legacy orphan artifacts: neither the reference
master script nor any repository generator produces them. They are therefore
excluded rather than copied, so every result in the new directory remains
reproducible from the current source run.

## Data flow

1. Read five-round candidate outputs from
   `runs/natural_ala_db_v2_260717_v2`.
2. Read vanilla baselines from `runs/natural_ala_db`, filtered to seeds 1 and 2.
3. Use `benchmark/natural_ala_db/cases_v2` for ground-truth metadata.
4. Write all generated CSV, JSON, PNG, PDF, SVG, and helper scripts under
   `runs/natural_ala_db_v2_260717_v2_seed12`.

## Error handling

The main story-analysis step is mandatory and must stop the workflow on
failure. The copied reference behavior for optional downstream plotting steps
will be retained, but the final verification will treat missing expected
artifacts or unreadable result tables as failure.

## Verification

Confirm that:

- `candidate_metrics.csv`, `sample_metrics.csv`,
  `case_story_summary.csv`, and `dockq_results.csv` are readable and nonempty;
- every source-run case is represented in the generated case summary unless
  the analysis reports an explicit exclusion;
- generated scripts reference `natural_ala_db_v2_260717_v2`, not the older
  `260715` run;
- the primary story outputs exist:
  `natural_ala_db_story.{pdf,png,svg}`,
  `per_case_delta_story.{pdf,png}`, and
  `per_case_hv_bg_dockq_v2.png`;
- the Pareto outputs exist:
  `pareto_analysis/{correlation_heatmap,hypervolume_per_round,pairwise_scatter,pareto_coverage_rank_pocket}.png`
  and `pareto_analysis/summary.csv`;
- the three-method outputs exist:
  `three_method_updated/three_method_natural_ala_linear_cyclic_split.{pdf,png}`
  and
  `three_method_updated/three_method_natural_ala_rmsd_supplement.{pdf,png}`.
