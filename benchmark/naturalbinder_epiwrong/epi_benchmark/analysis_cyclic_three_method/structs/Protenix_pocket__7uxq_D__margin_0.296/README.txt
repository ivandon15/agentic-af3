case: 7uxq_D
winner: Protenix-pocket
winner_margin: 0.29600
vanilla_DockQ: 0.16740
agent_DockQ: 0.15850
protenix_DockQ: 0.46340

vanilla:
  label: vanilla AF3
  DockQ_like: 0.16740
  peptide_rmsd: 15.21420
  protein_rmsd: 3.17400
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/7uxq_D/vanilla/7uxq_d/seed-3_sample-3/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.15850
  peptide_rmsd: 15.34140
  protein_rmsd: 2.49790
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/7uxq_D/round05/wide_deep_well_no_half/7uxq_d/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.46340
  peptide_rmsd: 4.31870
  protein_rmsd: 2.33400
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/7uxq_D/seed_4/predictions/7uxq_D_sample_4.cif
  local: protenix_pocket.cif
  status: copied
