case: 8dnz_D
winner: Protenix-pocket
winner_margin: 0.32610
vanilla_DockQ: 0.17050
agent_DockQ: 0.31270
protenix_DockQ: 0.63880

vanilla:
  label: vanilla AF3
  DockQ_like: 0.17050
  peptide_rmsd: 14.99100
  protein_rmsd: 6.28570
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/8dnz_D/vanilla/8dnz_d/seed-2_sample-3/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.31270
  peptide_rmsd: 9.29490
  protein_rmsd: 6.25880
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/8dnz_D/round05/max_eta_zero_approach/8dnz_d/seed-2_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.63880
  peptide_rmsd: 2.18110
  protein_rmsd: 6.26190
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/8dnz_D/seed_10/predictions/8dnz_D_sample_2.cif
  local: protenix_pocket.cif
  status: copied
