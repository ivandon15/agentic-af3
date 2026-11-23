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

## Prepare a case

Supply a `case.json` using the schema in [cases/schema.py](cases/schema.py)
and an AF3 input JSON prepared with the upstream AF3 data pipeline. These
commands run in inference-only mode. The case specifies chain roles, the
supplied receptor site, scoring settings and the permitted guidance ranges.
Chain indices follow the prepared AF3 input order and start at one. Use residue
numbers from the prepared input for the supplied site. Set the case's
`af3_json` to the prepared JSON, or override it for one case with
`AF3_INPUT_JSON`. The case-local AF3 executable and Conda settings can be
overridden by the environment variables above.

## Generate structures

Run one set of guidance settings:

```sh
python -m af3_epitope.runner --case /path/to/case.json \
  --output_dir /path/to/guided-output --gpu 0 --seeds 1,2 \
  --samples 5 --steps 200
```

The command uses the runner defaults. Use `--help` for the flags that set an
explicit protocol. Pass `--vanilla` and a separate output directory to run the
same input without guidance. If the case lacks precomputed reference features,
the runner first generates an unguided structure to estimate them. The
standalone runner writes the estimates into the supplied case file.

For adaptive exploration, set `AGENT_MODEL` and the credentials for a supported
provider in your environment. See [agent/llm_client.py](agent/llm_client.py)
for provider settings. Use a separate run directory for each case:

```sh
python -m agent.orchestrator --case /path/to/case.json \
  --runs-dir /path/to/agent-run --gpu 0 --rounds 5
```

The adaptive example uses the CLI defaults. The CLI exposes the number of
settings per round, seeds, samples per setting and prior evidence profile.
Prediction outputs use AF3's mmCIF format. The agent also writes its round
history and candidate scores in the run directory.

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
