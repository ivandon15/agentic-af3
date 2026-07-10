case: 9phd_G
winner: vanilla AF3
winner_margin: 0.00240
vanilla_DockQ: 0.18510
agent_DockQ: 0.18270
protenix_DockQ: 0.07590

vanilla:
  label: vanilla AF3
  DockQ_like: 0.18510
  peptide_rmsd: 7.49100
  protein_rmsd: 23.49500
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9phd_G/vanilla/9phd_g/seed-2_sample-3/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.18270
  peptide_rmsd: 11.50860
  protein_rmsd: 23.61330
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9phd_G/round05/explore_strong_attraction_positive_margin/9phd_g/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.07590
  peptide_rmsd: 17.59210
  protein_rmsd: 36.70190
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9phd_G/seed_4/predictions/9phd_G_sample_0.cif
  local: protenix_pocket.cif
  status: copied
