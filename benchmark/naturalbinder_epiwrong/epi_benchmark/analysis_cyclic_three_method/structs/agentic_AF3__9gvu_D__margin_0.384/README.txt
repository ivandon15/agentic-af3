case: 9gvu_D
winner: agentic AF3
winner_margin: 0.38390
vanilla_DockQ: 0.03140
agent_DockQ: 0.42770
protenix_DockQ: 0.04380

vanilla:
  label: vanilla AF3
  DockQ_like: 0.03140
  peptide_rmsd: 26.36240
  protein_rmsd: 4.35750
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/9gvu_D/vanilla/9gvu_d/seed-3_sample-1/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.42770
  peptide_rmsd: 4.03830
  protein_rmsd: 4.70990
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/9gvu_D/round04/extreme_fix_halffix_anticlash/9gvu_d/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.04380
  peptide_rmsd: 24.43160
  protein_rmsd: 3.27930
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/9gvu_D/seed_6/predictions/9gvu_D_sample_0.cif
  local: protenix_pocket.cif
  status: copied
