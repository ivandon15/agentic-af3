# naturalbinder_epiwrong aligned PyMOL sessions

Generated with:

```bash
/data/kelsey/miniforge3/envs/af3/bin/pymol -cq outputs/naturalbinder_epiwrong_work/natural_binder_pdb/run_build_aligned_pse.pml
```

Inputs:

- final table: `/data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/natural_binder.csv`
- query structures: `source_structure_path` in the final table
- natural binder clean structures: `clean_cif` in the final table

Output:

- PyMOL sessions: `/data/kelsey/code/agent/claudata/outputs/naturalbinder_epiwrong_work/natural_binder_pdb/aligned`
- manifest: `/data/kelsey/code/agent/claudata/outputs/naturalbinder_epiwrong_work/natural_binder_pdb/aligned_pse_manifest.csv`

Counts:

```text
status
ok       78
error     2
```

Errors:

```text
query_pdb found_pdb status              note
     7YUZ      6B0V  error missing clean_cif
     9BT3      2AO2  error           Error: 
```
