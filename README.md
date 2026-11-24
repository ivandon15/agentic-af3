# Agentic-gAF3

Agentic-gAF3 runs AlphaFold 3 (AF3) with inference-time physical guidance. The
standalone runner generates structures with explicit guidance settings. The
agent workflow proposes settings, runs predictions and uses structural feedback
to inform subsequent proposals. Both use the same AF3 inference adapter.

## Install

1. Install [AlphaFold 3](https://github.com/google-deepmind/alphafold3) in a
   CUDA-capable Conda environment and obtain the AF3 model parameters through
   the upstream access process.
2. Use a clean AF3 checkout at commit
   `f43a5c4b69d11acac533500e680d7399de0eda14`. From the root of this repository,
   apply the adapter to that checkout:

   ```sh
   git -C /path/to/alphafold3 apply --check "$PWD/patches/alphafold3-v303-guidance.patch"
   git -C /path/to/alphafold3 apply "$PWD/patches/alphafold3-v303-guidance.patch"
   ```

   If AF3 uses an editable installation, apply the adapter to the installed
   checkout. For a regular installation, reinstall from the patched checkout
   so that the modified Python modules are used at runtime.
3. Install the runner and agent dependencies with Python 3.11 or later:

   ```sh
   python -m pip install -e .
   ```

Set the AF3 executable, Conda environment and model parameter directory:

```sh
export AF3_PATH=/path/to/alphafold3/run_alphafold.py
export AF3_ENV=alphafold3
export AF3_MODEL_DIR=/path/to/af3-model-parameters
```

Check that the AF3 environment used by the runner imports the patched
diffusion module:

```sh
conda run -n "$AF3_ENV" python -c 'from alphafold3.model.network import diffusion_head as d; assert callable(d.epitope_bias.spec_from_env); print("AF3 guidance hook loaded from", d.__file__)'
```

## Prepare a case

Supply a `case.json` using the schema in [cases/schema.py](cases/schema.py)
and an AF3 input JSON prepared with the upstream AF3 data pipeline. These
commands run in inference-only mode. The case specifies chain roles, the
supplied receptor site, scoring settings and the permitted guidance ranges.
Use consecutive uppercase AF3 chain IDs (`A`, `B`, `C`, …) in the same
order in `input.json`. If an entity has an array of IDs, expand that array
in place when counting chains. In `case.json`, `1` is `A`, `2` is `B`,
and so on. Use the prepared AF3 IDs and residue positions after any renaming
or sequence edits.

For a receptor on chain `A` and a peptide on chain `B`, edit these fields
in a copy of the [example case](examples/7uxk_B/case.json):

```json
{
  "rec_chains": [1],
  "pep_asym_id": 2,
  "epi_asym_ids": [1],
  "epitope_residues": [[1, 12], [1, 17]],
  "af3_json": "input.json"
}
```

This is an excerpt of the case file. List every receptor chain in
`rec_chains`, and the receptor chains containing the supplied site in
`epi_asym_ids`. Each site entry is `[chain index, one-based position in
that AF3 protein sequence]`. The Agent CLI checks the mapping before calling
the LLM, and the standalone runner checks it before starting AF3.

Set `af3_json` in `case.json` to choose the input for a single case.
Relative paths resolve from the directory containing `case.json`.
For batch runs, `AF3_INPUT_DIR` can select a directory of `<case_id>.json`
files instead. The Agent and AF3 use the same resolved input.
External MSA, template mmCIF and user CCD paths inside the AF3 input
resolve relative to that AF3 JSON file.
The environment variables above also override the case-local AF3 executable
and Conda settings.

### Initialize reference features with the runner

Create your `case.json` and prepared AF3 input first. For a new case, leave
`rg` and `epi_sasa` unset and run:

```sh
python -m af3_epitope.runner --prepare-only --case /path/to/case.json \
  --output_dir runs/case-preparation --gpu 0 --seeds 1 --samples 1
```

The runner starts a vanilla AF3 job and uses its highest-ranked complex to
calculate peptide radius of gyration (`rg`) and mean supplied-site SASA
(`epi_sasa`) on the isolated receptor. It writes both values to the case file
and exits. A case with both values already present skips prediction.
Use the same case file for fixed guidance or Agent search below.

## Run a case

Start from the [example case](examples/7uxk_B/case.json) and update the AF3
input path, chain roles, topology and supplied site for your case. Clear
`rg` and `epi_sasa` when preparing a different input or site. Both workflows
compute and save missing reference features before prediction.

### Fixed guidance

```sh
python -m af3_epitope.runner --protocol table-s3 \
  --case /path/to/case.json --output_dir runs/fixed --gpu 0
```

The runner selects the Supplementary Table S3 branch using peptide topology
and supplied-site SASA. It uses seeds 1–2, five samples per seed and 200
diffusion steps, and records the selection in `fixed_protocol.json`.
This mode uses only AF3 and the supplied site. AF3 model access is required.
For a manual single-setting run, see `python -m af3_epitope.runner --help`.

### Agent-guided exploration

The pocket is specified by `epitope_residues` in the case file. For an
OpenAI-compatible provider, configure the LLM in your shell:

```sh
export OPENAI_BASE_URL="https://api.openai.com/v1"  # or your provider's API base URL
export OPENAI_API_KEY="your-api-key"
export AGENT_MODEL="your-model-id"
```

For Anthropic, use `ANTHROPIC_API_KEY` and `AGENT_MODEL`. Set
`ANTHROPIC_BASE_URL` only for a custom endpoint and leave `OPENAI_BASE_URL`
unset. If you use an environment file (the checkout's `.env` by default,
or a path set in `AGENT_ENV_FILE`), set the provider and model there. That
file takes precedence over exported LLM settings. See the
[provider settings](agent/llm_client.py) for API-specific options.

Run the search:

```sh
python -m agent.orchestrator --case /path/to/case.json --runs-dir runs/agent \
  --gpu 0 --rounds 5 --structures-per-round 16 --skip-baseline --strict-af3
```

The example budget produces 16 structures per round from eight proposed
settings on two seeds. A custom round budget must be divisible by
`--agent-seeds` times `--agent-samples`. This flag splits settings evenly
between optimization and exploration, assigning any extra setting to
optimization. For controller-specific task splits, use the
[paper run configurations](examples/paper). GT and NB use the same
prompt modules. Supply the native-contact pocket for GT or the transferred
pocket for NB in `case.json`. The code also includes optional instructions
explored for structure–activity relationship (SAR) data.
#### Find the results

- **Structures:** AF3 writes `*_model.cif` files. In Agent mode, look inside
  `roundNN/<setting>/` for each round's AF3 outputs. In fixed mode, look
  under `--output_dir` and use `fixed_protocol.json` to check the parameters.
- **Agent scores:** Start with `roundNN/<setting>/eval.csv` for per-structure
  scores. Read `result.json` in the same folder for parameters and summary
  metrics. `state.json` holds the search history and Pareto front.
  Its `best_idx` refers to the online candidate score.
- **Run status:** Check `orchestrator.log` for completed rounds and errors.
  The Agent writes `final_report.md` if the final LLM summary succeeds.

#### Resume an Agent run

If `state.json` exists, rerun the original command with `--resume`. Use the
same `--runs-dir`, case, AF3 input, LLM model and search settings. The Agent
starts after the last checkpointed round. It can repeat an interrupted round.
Resume checks the case ID, pocket, chain mapping, prepared AF3 JSON and local
external input files. A pocket with the same residues in a different order
is accepted. For older checkpoints without these records, start a fresh run.
`--rounds` is the total target, including rounds already complete. For
example, resuming with `--rounds 5` after two completed rounds runs rounds 3–5.
If there is no checkpoint, start a fresh run.

## Benchmark methods

The NSGA-III comparator uses the same case input, guidance decision space
and online structural scores as the agent. Run it from a prepared case:

```sh
python -m agent_baseline --algorithm nsga3 --case /path/to/case.json \
  --runs-dir runs/nsga3 --rounds 5 --population 8 --agent-seeds 2 \
  --agent-samples 1 --steps 200 --search-seed 0 --gpu 0
```

For DockQ-like scoring against experimental coordinates, use
[compute_peptide_metrics](analysis/metrics.py) and provide the receptor and
peptide chain IDs in both files. Separate multiple receptor chain IDs with
colons, such as `A:C`. Use the same prepared experimental reference and chain
mapping as the cohort being evaluated.

## Quick start

The [7UXK example](examples/7uxk_B) provides a case file and a self-contained
AF3 input for testing the workflow. It uses empty MSAs and templates to keep
the example small. It is intended for a smoke test of the inference path.

With the environment variables from the installation section set, run:

```sh
python -m af3_epitope.runner --case examples/7uxk_B/case.json \
  --output_dir runs/example-guided --gpu 0 --seeds 1 --samples 1 --steps 12
python -m af3_epitope.runner --case examples/7uxk_B/case.json --vanilla \
  --output_dir runs/example-vanilla --gpu 0 --seeds 1 --samples 1 --steps 12
```

To try two rounds of adaptive exploration, configure an LLM provider and run:

```sh
python -m agent.orchestrator --case examples/7uxk_B/case.json \
  --runs-dir runs/example-agent --gpu 0 --rounds 2 --skip-baseline \
  --agent-seeds 1 --agent-samples 1 --n-optimization 1 --n-exploration 0
```

## Cyclic peptide connections

The [cyclic bond manifest](data/af3_cyclic_bonded_atom_pairs.csv) lists the
curated linker notation and the AF3 `bondedAtomPairs` JSON for each cyclic case.
Chain and residue identifiers in `bondedAtomPairs` refer to the prepared AF3
input. Residue indices are one-based.

## License

Agentic-gAF3 code is licensed under [Apache-2.0](LICENSE). See
[Third-party notices](THIRD_PARTY_NOTICES.md) for the AlphaFold 3 attribution,
patch changes and model parameter terms.
