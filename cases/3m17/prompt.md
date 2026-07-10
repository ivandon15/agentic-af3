# CASE: 3m17

## DESCRIPTION
FcRn（新生儿 Fc 受体）抑制剂，靶向 FcRn-IgG 界面（晶体结构 3M17）。
低 UAA 含量（23%），以标准氨基酸为主，AF3 置信度信号可靠。
受体包含 FcRn（chain A）和 β2-微球蛋白（chain B，用于 clash 检测）。

## AF3 CONFIG
af3_path: /data/kelsey/code/alphafold3-epitope/run_alphafold.py
af3_env:  localaf3

## CHAIN LAYOUT
pep_asym_id: 3
epi_asym_id: 1
rec_chains:  1, 2

## EPITOPE
# 表位残基编号（epi_chain 上），空格或逗号分隔
88 112 113 114 115 116 117 129 130 131 132 133 134 135

## SAR DATA
# resid  weight  note
# weight 规则：1.0 = 未测试，<1.0 = 几乎无效，1.0–2.2 = 中等，≥2.3 = 关键
1   1.0   N-terminal cap (ACE)，未测试
2   0.3   Ala: IC50 23µM（WT 15µM），FC~1.5，几乎无效
3   1.7   Ala: IC50 95µM，FC~5.5，显著
4   1.0   二硫键 Cys，未测试
5   0.3   Ala: IC50 30µM，FC~0.96，无效
6   3.0   Ala: IC50 >125µM，FC>49，关键
7   3.0   Ala: IC50 >125µM，FC>49，关键
8   3.0   Ala: IC50 >125µM，FC=45，关键
9   1.7   Ala: IC50 107µM，FC~5.1，显著
10  3.0   Ala: IC50 >125µM，FC=23.5，关键
11  1.7   Ala: IC50 107µM，FC~5.1，显著
12  3.0   Ala: IC50 >125µM，FC>49，关键
13  0.9   Ala: IC50 96µM，FC~2.7，中等
14  1.0   二硫键 Cys，未测试
15  1.0   C-terminal cap (NH2)，未测试

## ACTIVITY
IC50: 40 µM (FcRn-IgG PPI 抑制实验)
Kd:   5.1 µM (直接结合 FcRn，pH 6)

## SETTINGS
max_clash_atoms:   3
clash_cutoff_aa:   2.5
uaa_fraction:      0.231
n_seeds_per_round: 20
n_samples_per_seed: 5
