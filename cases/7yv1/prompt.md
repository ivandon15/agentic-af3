# CASE: 7yv1

## DESCRIPTION
KRAS Switch-II pocket binder. 大环多肽，高 UAA 含量（82%），靶向 KRAS G12C 突变体
的 Switch-II pocket（SII-P）。AF3 对 UAA 的置信度系统性偏低，com_dist 是更可靠的
结合信号。

## AF3 CONFIG
af3_path: /data/kelsey/code/alphafold3-epitope/run_alphafold.py
af3_env:  localaf3

## CHAIN LAYOUT
pep_asym_id: 2
epi_asym_id: 1
rec_chains:  1

## EPITOPE
# 表位残基编号（epi_chain 上），空格或逗号分隔
33 34 35 36 56 57 58 59 60 61 62 63 95 96 99 100

## SAR DATA
resid  weight  note\
weight 规则：1.0 = 未测试，<1.0 = 几乎无效，1.0–2.2 = 中等，≥2.3 = 关键\
未测试的 cap 残基和 Cys 写 1.0，不参与 sar_score 分母\
1   1.0   N-terminal cap，未测试
2   4.6   Ala: Kd >100µM（WT 0.5µM），关键
3   4.6   Ala: Kd >100µM，关键
4   4.6   Ala: Kd >100µM，关键
5   3.0   Ala: Kd ~15µM，显著
6   1.0   C-terminal cap，未测试
7   4.6   Ala: Kd >100µM，关键
8   0.9   Ala: Kd ~1.2µM，轻微
9   2.3   Ala: Kd ~8µM，中等偏强
10  4.6   Ala: Kd >100µM，关键

## ACTIVITY
IC50: N/A
Kd:   0.5 µM (WT peptide, KRAS G12C SPR)

## SETTINGS
max_clash_atoms:   0
clash_cutoff_aa:   2.5
uaa_fraction:      0.818
n_seeds_per_round: 20
n_samples_per_seed: 5
