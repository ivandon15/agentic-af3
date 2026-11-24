# Third-party notices

## AlphaFold 3

Copyright 2024 DeepMind Technologies Limited.

The [AlphaFold 3 guidance patch](patches/alphafold3-v303-guidance.patch) is
based on the [Google DeepMind AlphaFold 3 source at commit
f43a5c4](https://github.com/google-deepmind/alphafold3/tree/f43a5c4b69d11acac533500e680d7399de0eda14),
licensed under the [Apache License, Version 2.0](LICENSE). The patch preserves
the upstream copyright and license notices and marks each modified file.

Agentic-gAF3 changes the following components:

- `run_alphafold.py` adds configuration for local model and database paths
  and exposes the diffusion step count.
- `src/alphafold3/common/folding_input.py` accepts the legacy `linker_pos` key
  when its value is empty.
- `src/alphafold3/model/features.py` adjusts how reference-modification dates
  are compared when preparing features.
- `src/alphafold3/model/network/diffusion_head.py` connects physical guidance
  and optional diagnostics to diffusion sampling.
- `src/alphafold3/model/epitope_bias.py` is added by Agentic-gAF3 and implements
  the guidance forces and masks.

AlphaFold 3 model parameters are distributed separately by Google DeepMind
under the [AlphaFold 3 Model Parameters Terms of Use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md).
The benchmark workbook identifies the upstream sources of the structures.
