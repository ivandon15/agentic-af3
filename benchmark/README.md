# PepPC Benchmark

蛋白-多肽对接结构预测基准测试，基于 PepPCBench 流程构建，共 261 条蛋白-多肽复合物案例。

## 数据来源与处理流程

### 1. 数据收集（PepPCBench）

使用 PepPCBench 的标准流程，从 PDB 中筛选并整理了 **261 条蛋白-多肽复合物**案例，保存在 `linear/pepdb/` 目录下。每个案例以 `{pdb_id}_{peptide_chain}` 命名，包含以下文件：

```
linear/pepdb/{case}/
├── job_info.json         # 链序列、多肽/蛋白链标识、口袋残基信息
├── complex.pdb           # 完整复合物结构
├── complex_fixed.pdb     # 修正后的复合物结构
├── protein.pdb           # 蛋白链结构
├── peptide.pdb           # 多肽链结构
├── pocket.pdb            # 结合口袋结构
├── peptide_pocket.pdb    # 多肽 + 口袋残基结构
└── {pdb_id}.cif          # CIF 格式结构文件
```

`job_info.json` 的关键字段：

| 字段 | 说明 |
|------|------|
| `job_name` | 案例名，如 `8sbl_C` |
| `pdb_id` | PDB ID |
| `protein_chains` | 蛋白链 ID，以 `:` 分隔，如 `A:B` |
| `peptide_chains` | 多肽链 ID，如 `C` |
| 各链字典 | `sequence`、`has_ncaa`、`positions`、`types`（非标氨基酸信息） |

### 2. MSA 提取（AlphaFast mmseqs GPU）

使用 AlphaFast 中 mmseqs GPU 加速版本，对所有蛋白链进行 MSA 检索和提取。MSA 结果以序列的 SHA-256 哈希值为目录名，保存在：

```
linear/prot_msa/msa_path/{sha256(sequence)}/
├── unpairedMsa.a3m    # unpaired MSA（a3m 格式）
├── pairedMsa.a3m      # paired MSA（a3m 格式）
└── templates.pkl      # 模板结构列表（pickle，含 mmcif/queryIndices/templateIndices）
```

输入 JSON 在 `linear/prot_msa/input_json_folder/`，中间输出在 `linear/prot_msa/output/`。

### 3. 生成 AlphaFold3 输入 JSON

使用脚本 `generate_af3_inputs.py` 为每个案例生成 AF3 输入 JSON，输出到 `linear/af3_input_jsons/`。

## AF3 输入 JSON 生成规则

### 蛋白链

- 通过序列的 SHA-256 哈希定位 MSA 目录
- 使用 `unpairedMsaPath` / `pairedMsaPath` 引用 MSA 文件路径
- 从 `templates.pkl` 加载模板，转为 AF3 格式（`sequenceIndices` + `templateIndices` + `mmcif`）

### 多肽链

- **跳过 MSA 检索**，直接用序列本身作为内联 MSA（`unpairedMsa` / `pairedMsa`）
- 不加载模板（`templates: []`）

### 非标氨基酸处理

若某链的 `has_ncaa` 为 `true`，序列中的 `?` 替换为 `X`，并在 `modifications` 字段中添加对应修饰：

```json
"modifications": [
  { "ptmType": "NH2", "ptmPosition": 15 }
]
```

`ptmPosition` 使用 `job_info.json` 中记录的 1-based 位置，`ptmType` 使用 CCD 化学组分代码（如 `ACE`、`NH2`、`SEP`、`TPO`、`ALY`、`PCA` 等）。

## 脚本使用

```bash
# 生成全部 261 个案例
python3 generate_af3_inputs.py

# 生成指定案例
python3 generate_af3_inputs.py --cases 8sbl_C 8pn5_I

# 自定义路径
python3 generate_af3_inputs.py \
    --pepdb  linear/pepdb \
    --msa-path linear/prot_msa/msa_path \
    --output linear/af3_input_jsons
```

输出 JSON 格式兼容 `alphafold3` dialect，version 1，可直接用于本地版 AF3 推理。

## 目录结构

```
benchmark/
├── README.md
├── generate_af3_inputs.py        # 本脚本
├── PepPCBench/                   # PepPCBench 原始流程
└── linear/
    ├── pepdb/                    # 261 个蛋白-多肽案例
    │   └── {pdb_id}_{chain}/
    ├── prot_msa/                 # MSA 检索结果
    │   ├── input_json_folder/
    │   ├── msa_path/             # {sha256}/ 子目录
    │   └── output/
    ├── af3_input_jsons/          # 生成的 AF3 输入 JSON（脚本输出）
    └── pure_af3_epi/             # （其他实验结果）
```
