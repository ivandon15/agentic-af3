case: 9f6h_L
winner: vanilla AF3
winner_margin: 0.01350
vanilla_DockQ: 0.22810
agent_DockQ: 0.21460
protenix_DockQ: 0.03950

vanilla:
  label: vanilla AF3
  DockQ_like: 0.22810
  peptide_rmsd: 11.40400
  protein_rmsd: 14.55110
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9f6h_L/vanilla/9f6h_l/seed-1_sample-0/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.21460
  peptide_rmsd: 11.76900
  protein_rmsd: 14.53960
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9f6h_L/round05/exploration_wide_shallow_short/9f6h_l/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.03950
  peptide_rmsd: 23.63990
  protein_rmsd: 0.97580
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9f6h_L/seed_3/predictions/9f6h_L_sample_0.cif
  local: protenix_pocket.cif
  status: copied
