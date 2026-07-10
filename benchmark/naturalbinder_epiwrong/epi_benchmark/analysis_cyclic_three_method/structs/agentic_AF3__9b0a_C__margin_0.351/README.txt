case: 9b0a_C
winner: agentic AF3
winner_margin: 0.35100
vanilla_DockQ: 0.06470
agent_DockQ: 0.60570
protenix_DockQ: 0.25470

vanilla:
  label: vanilla AF3
  DockQ_like: 0.06470
  peptide_rmsd: 19.52720
  protein_rmsd: 1.85450
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9b0a_C/vanilla/9b0a_c/seed-2_sample-0/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.60570
  peptide_rmsd: 3.79780
  protein_rmsd: 1.58200
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9b0a_C/round01/single_halfspace/9b0a_c/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.25470
  peptide_rmsd: 9.01230
  protein_rmsd: 2.13930
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9b0a_C/seed_9/predictions/9b0a_C_sample_4.cif
  local: protenix_pocket.cif
  status: copied
