case: 7egr_K
winner: vanilla AF3
winner_margin: 0.02330
vanilla_DockQ: 0.17940
agent_DockQ: 0.15610
protenix_DockQ: 0.01860

vanilla:
  label: vanilla AF3
  DockQ_like: 0.17940
  peptide_rmsd: 27.63190
  protein_rmsd: 15.29260
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/7egr_K/vanilla/7egr_k/seed-1_sample-3/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.15610
  peptide_rmsd: 28.00360
  protein_rmsd: 15.23670
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/7egr_K/round02/shallow_long_range_exploration/7egr_k/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.01860
  peptide_rmsd: 35.59660
  protein_rmsd: 3.27330
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/7egr_K/seed_1/predictions/7egr_K_sample_2.cif
  local: protenix_pocket.cif
  status: copied
