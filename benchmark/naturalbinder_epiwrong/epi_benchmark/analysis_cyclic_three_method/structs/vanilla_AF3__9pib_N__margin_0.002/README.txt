case: 9pib_N
winner: vanilla AF3
winner_margin: 0.00180
vanilla_DockQ: 0.14960
agent_DockQ: 0.14780
protenix_DockQ: 0.08030

vanilla:
  label: vanilla AF3
  DockQ_like: 0.14960
  peptide_rmsd: 18.21870
  protein_rmsd: 40.67710
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9pib_N/vanilla/9pib_n/seed-1_sample-2/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.14780
  peptide_rmsd: 18.61560
  protein_rmsd: 40.82480
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9pib_N/round05/eta_zero_anticlash_max/9pib_n/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.08030
  peptide_rmsd: 15.48470
  protein_rmsd: 15.13670
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9pib_N/seed_8/predictions/9pib_N_sample_1.cif
  local: protenix_pocket.cif
  status: copied
