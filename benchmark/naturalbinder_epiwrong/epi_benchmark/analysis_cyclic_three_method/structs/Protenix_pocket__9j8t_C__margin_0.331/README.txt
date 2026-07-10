case: 9j8t_C
winner: Protenix-pocket
winner_margin: 0.33120
vanilla_DockQ: 0.22710
agent_DockQ: 0.21310
protenix_DockQ: 0.55830

vanilla:
  label: vanilla AF3
  DockQ_like: 0.22710
  peptide_rmsd: 11.42370
  protein_rmsd: 0.90630
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9j8t_C/vanilla/9j8t_c/seed-3_sample-4/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.21310
  peptide_rmsd: 11.23290
  protein_rmsd: 0.90280
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9j8t_C/round02/decrease_tmin_15/9j8t_c/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.55830
  peptide_rmsd: 5.11960
  protein_rmsd: 0.93560
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9j8t_C/seed_1/predictions/9j8t_C_sample_0.cif
  local: protenix_pocket.cif
  status: copied
