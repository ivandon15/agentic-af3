case: 7zkr_B
winner: Protenix-pocket
winner_margin: 0.63570
vanilla_DockQ: 0.16890
agent_DockQ: 0.16440
protenix_DockQ: 0.80460

vanilla:
  label: vanilla AF3
  DockQ_like: 0.16890
  peptide_rmsd: 16.02050
  protein_rmsd: 1.18830
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/7zkr_B/vanilla/7zkr_b/seed-3_sample-1/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.16440
  peptide_rmsd: 16.01350
  protein_rmsd: 1.36550
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/7zkr_B/round03/comwell_halfspace_relax_combined/7zkr_b/seed-2_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.80460
  peptide_rmsd: 1.67490
  protein_rmsd: 1.14590
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/7zkr_B/seed_8/predictions/7zkr_B_sample_2.cif
  local: protenix_pocket.cif
  status: copied
