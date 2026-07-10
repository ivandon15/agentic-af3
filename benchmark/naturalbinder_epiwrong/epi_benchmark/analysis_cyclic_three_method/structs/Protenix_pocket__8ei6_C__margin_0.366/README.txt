case: 8ei6_C
winner: Protenix-pocket
winner_margin: 0.36610
vanilla_DockQ: 0.00890
agent_DockQ: 0.06230
protenix_DockQ: 0.42840

vanilla:
  label: vanilla AF3
  DockQ_like: 0.00890
  peptide_rmsd: 51.97500
  protein_rmsd: 8.06980
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/8ei6_C/vanilla/8ei6_c/seed-2_sample-2/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.06230
  peptide_rmsd: 17.94270
  protein_rmsd: 8.10560
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/8ei6_C/round05/moderate_halfspace_strong_anticlash/8ei6_c/seed-2_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.42840
  peptide_rmsd: 2.64000
  protein_rmsd: 8.12430
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/8ei6_C/seed_1/predictions/8ei6_C_sample_4.cif
  local: protenix_pocket.cif
  status: copied
