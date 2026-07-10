# CASE: 7WMC

## DESCRIPTION
Nicotinamide N-methyltransferase（NNMT）大环多肽抑制剂。多肽含两个 UAA：XA6（pos 3）和 2IQ（pos 6），UAA 含量约 22%。

## AF3 CONFIG
af3_path: /data/kelsey/code/alphafold3-epitope/run_alphafold.py
af3_env:  localaf3

## CHAIN LAYOUT
pep_asym_id: 2
epi_asym_id: 1
rec_chains:  1

## EPITOPE
# 格式：asym_id:resid
1:19 1:24 1:62 1:63 1:66 1:67 1:68 1:84 1:85 1:89 1:140 1:141 1:162 1:163 1:168

## SAR DATA
# weight = log10(IC50_ala / IC50_wt) + 1；WT IC50 = 100 nM
# weight 规则：1.0 = 未测试，<1.0 = 几乎无效，1.0–2.2 = 中等，≥2.3 = 关键
# resid  weight  note
1        2.32    PHE Ala: IC50 2100 nM（critical）
2        1.20    XA6 Ala: IC50 160 nM（moderate，UAA）
3        4.0     ARG Ala: IC50 >100000 nM（critical）
4        3.66    GLY Ala: IC50 45500 nM（critical）
5        4.0     2IQ Ala: IC50 >100000 nM（critical，UAA）
6        4.0     TRP Ala: IC50 >100000 nM（critical）
7        1.43    PRO Ala: IC50 270 nM（moderate）
8        1.0     CYS 未测试

## ACTIVITY
IC50: 100 nM
Kd:   NA

## GT
gt_cif:           gt.cif
gt_protein_chain: A
gt_peptide_chain: C

## SETTINGS
max_clash_atoms:   0
clash_cutoff_aa:   2.5
uaa_fraction:      0.222
n_seeds_per_round: 20
n_samples_per_seed: 5
