case: 7n43_F
winner: agentic AF3
winner_margin: 0.37160
vanilla_DockQ: 0.01750
agent_DockQ: 0.39010
protenix_DockQ: 0.01850

vanilla:
  label: vanilla AF3
  DockQ_like: 0.01750
  peptide_rmsd: 37.12790
  protein_rmsd: 1.59830
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/7n43_F/vanilla/7n43_f/seed-3_sample-0/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.39010
  peptide_rmsd: 5.34380
  protein_rmsd: 1.53470
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/7n43_F/round05/halfspace_max_solvent_approach_fix/7n43_f/seed-2_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.01850
  peptide_rmsd: 35.63360
  protein_rmsd: 1.53650
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/7n43_F/seed_1/predictions/7n43_F_sample_2.cif
  local: protenix_pocket.cif
  status: copied
