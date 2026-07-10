# NB-ALA Data Preparation

This directory contains the overlap between:

- `../natural_binder.csv`
- `../ala_scan_paper.csv`

Preparation script:

`prepare_nb_ala_inputs.py`

## Purpose

These cases combine natural-binder structural context with matched
alanine-scan literature evidence.

The alanine-scan evidence is stored as structured optional agent context in
`experiment_info.json`, plus a human-readable `prompt.md` and raw side files.
It is not converted directly into `sar_weights` or `scoring.must_contact`, so
existing base-code and agent-code runners remain compatible with the generated
`case.json` files.

## Output Layout

For each overlap case:

- `cases/{case}/prompt.md`
- `cases/{case}/experiment_info.json`
- `cases/{case}/ala_evidence.json`
- `cases/{case}/ala_scan.csv`

For overlap cases that already have a runnable natural-binder base case:

- `cases/{case}/case.json`
- `pure_af3_epi/input/{case}.json`
- `pepdb/{case}/...`

The manifest is:

- `nb_ala_manifest.csv`

## Generated Counts

Latest run:

```bash
python benchmark/natural_ala_db/nb_ala/prepare_nb_ala_inputs.py --force
```

Result:

- Overlap cases: 10
- Prompt/evidence/experiment-info cases: 10
- Runnable `case.json` cases: 8
- Loadable `case.json` cases: 8

The two overlap entries without runnable cases are:

- `7y66`: missing natural_binder base case
- `7yuz`: missing natural_binder base case

These two still have `prompt.md`, `experiment_info.json`,
`ala_evidence.json`, and `ala_scan.csv`.

## Agent Integration

`cases.schema.load_case` now loads optional structured experiment context from
`experiment_info.json` beside `case.json`, or from `case.json` fields
`experiment_info` / `experiment_info_file`.

`agent/experiment_context.py` formats that context for the LLM. It contains:

- structure mapping: pocket source, protein/binder chains, pocket residues,
  epitope residues, ligand information when present
- experiment mapping: alanine-scan records, critical positions, tolerated
  positions, text descriptions
- run settings: sampling settings, scoring fields, parameter defaults

`agent/meta_reviewer.py` appends this optional context to the reflective
dataset used for diagnosis/proposal calls. If no `experiment_info.json` exists,
behavior is unchanged; `prompt.md` is only used as fallback free text.

The LLM context explicitly treats alanine-scan entries as soft experimental
evidence, not automatic hard constraints. This lets the agent reason about
critical and tolerated binder positions without changing scoring semantics.
