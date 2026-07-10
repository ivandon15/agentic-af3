case: 8jjs_I
winner: agentic AF3
winner_margin: 0.29350
vanilla_DockQ: 0.07960
agent_DockQ: 0.37950
protenix_DockQ: 0.08600

vanilla:
  label: vanilla AF3
  DockQ_like: 0.07960
  peptide_rmsd: 22.91400
  protein_rmsd: 4.50350
  source: /data/kelsey/code/agent/structllm_v2/benchmark/cyclic/pure_af3_epi/output_d5_tmin3/8jjs_I/vanilla/8jjs_i/seed-2_sample-3/model.cif
  local: vanilla.cif
  status: copied
agentic:
  label: agentic AF3
  DockQ_like: 0.37950
  peptide_rmsd: 5.05680
  protein_rmsd: 4.63960
  source: /data/kelsey/code/agent/structllm_v2/runs/cyclic_vanilla_failed_agent/8jjs_I/round04/offset_approach_early_clash/8jjs_i/seed-1_sample-0/model.cif
  local: agentic.cif
  status: copied
protenix_pocket:
  label: Protenix-pocket
  DockQ_like: 0.08600
  peptide_rmsd: 18.06650
  protein_rmsd: 3.43680
  source: /data/kelsey/code/agent/structllm_v2/benchmark/naturalbinder_epiwrong/epi_benchmark/output/8jjs_I/seed_8/predictions/8jjs_I_sample_2.cif
  local: protenix_pocket.cif
  status: copied
