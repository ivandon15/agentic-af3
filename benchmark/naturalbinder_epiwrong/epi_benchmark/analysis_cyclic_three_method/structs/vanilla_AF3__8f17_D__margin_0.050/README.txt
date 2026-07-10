case: 8f17_D
winner: vanilla AF3
winner_margin: 0.05010
vanilla_DockQ: 0.16900
agent_DockQ: 0.11760
protenix_DockQ: 0.11890

vanilla:
  label: vanilla AF3
  DockQ_like: 0.16900
  peptide_rmsd: 13.28240
  protein_rmsd: 1.69500
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/8f17_D/vanilla/8f17_d/seed-2_sample-3/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.11760
  peptide_rmsd: 13.45160
  protein_rmsd: 1.49240
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/8f17_D/round03/optimize_clash_early_strong_and_halfspace_deep/8f17_d/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.11890
  peptide_rmsd: 13.56080
  protein_rmsd: 1.68800
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/8f17_D/seed_4/predictions/8f17_D_sample_2.cif
  local: protenix_pocket.cif
  status: copied
