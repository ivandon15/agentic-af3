case: 9bt3_f
winner: agentic AF3
winner_margin: 0.36260
vanilla_DockQ: 0.06810
agent_DockQ: 0.43070
protenix_DockQ: 0.02840

vanilla:
  label: vanilla AF3
  DockQ_like: 0.06810
  peptide_rmsd: 17.29640
  protein_rmsd: 2.06290
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9bt3_f/vanilla/9bt3_f/seed-2_sample-0/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.43070
  peptide_rmsd: 13.39340
  protein_rmsd: 2.06200
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9bt3_f/round03/reduced_attraction_plus_reduced_repulsion/9bt3_f/seed-2_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.02840
  peptide_rmsd: 28.56310
  protein_rmsd: 2.19920
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9bt3_f/seed_6/predictions/9bt3_f_sample_4.cif
  local: protenix_pocket.cif
  status: copied
