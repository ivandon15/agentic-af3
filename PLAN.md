# structllm_v2 — 重构计划

## 背景

`structllm` 存在以下问题：
- AF3-epitope 执行逻辑和评分逻辑混在 `structllm_tools/` 里，想单独测试某组参数需要绕过整个 agent loop，很麻烦
- Agent 编排和结构预测没有清晰的解耦边界
- `README.md` 混杂了已验证和未测试的内容
- 没有依赖文件（requirements.txt / pyproject.toml），case JSON 也没有 schema 校验
- `analysis/`（离线 DockQ）和 pipeline 代码放在一起，意图不清晰

**v2 的核心目标：**
1. 一条命令就能手动测试某组 AF3-epitope 参数，完全不依赖 agent
2. score function 是可单独 import 的独立模块
3. LLM agent 只调用这两个模块，不直接碰 AF3 或评分细节

---

## 目标目录结构

```
structllm_v2/
├── af3_epitope/              # 自包含的 AF3-epitope 执行层
│   ├── __init__.py
│   ├── params.py             # ForceParams dataclass、校验、默认值、参数空间边界
│   └── runner.py             # run_guided_af3() 库函数 + __main__ CLI 入口
├── scoring/                  # 评分函数 — 对 agent/ 零依赖
│   ├── __init__.py
│   ├── metrics.py            # compute_clash, compute_com_dist, compute_rg, compute_sar_contacts, compute_crit_score, read_af3_conf
│   ├── score_fn.py           # 分层 hard filter + rank_score（iptm/pae）
│   └── eval.py               # eval_ensemble() → pd.DataFrame, summarize() → dict
├── agent/                    # LLM 优化循环（只 import af3_epitope + scoring）
│   ├── __init__.py
│   ├── llm_client.py         # Anthropic/OpenAI 适配器（从 v1 移植，改动极小）
│   ├── meta_reviewer.py      # diagnose + propose — 两阶段 LLM pipeline
│   └── orchestrator.py       # round 循环、并行任务调度、experience.md 管理
├── cases/                    # case 配置
│   ├── schema.py             # CaseConfig dataclass + load_case()，加载时校验
│   ├── 3m17.json
│   └── 7yv1.json
├── analysis/                 # 离线分析，不被 pipeline 导入
│   ├── compute_dockq.py
│   └── figures.py            # fig1–fig4 合并
├── prompts/
│   ├── diagnose.md
│   └── propose.md
├── config.py                 # 机器路径：AF3_PATH, AF3_ENV, BASE_PYTHON（支持 env var 覆盖）
├── pyproject.toml            # 锁定版本的运行时依赖
└── README.md                 # 只记录已测试的内容
```

**依赖方向（结构约束，非 linter）：**
```
analysis/    → scoring/, cases/
agent/       → af3_epitope/, scoring/, cases/
scoring/     → stdlib + numpy/pandas/gemmi
af3_epitope/ → stdlib only，不 import scoring/
```

---

## 各模块说明

### `af3_epitope/params.py` ← 新文件
- `ForceParams` dataclass，包含全部 8 个参数：`eta`, `d_approach`, `whs`, `margin`, `rclash`, `wclash`, `clash_tmin`, `num_diffusion_steps`
- `validate(params, param_space)` — clamp 到边界，`wclash < eta` 时抛 `ValueError`
- `to_env_dict(params)` → `dict[str, str]`，用于设置 `AF3_EPITOPE_*` 环境变量
- `default_params()` → 与 v1 baseline 一致的默认值

### `af3_epitope/runner.py` ← 从 `structllm_tools/run_guided_af3.py` 重构
**库函数（接口与 v1 相同）：**
```python
def run_guided_af3(case: CaseConfig, params: ForceParams, seeds: list[int],
                   output_dir: Path, gpu: int = 1) -> tuple[Path, int]
```
**新增 `__main__` CLI**，可直接调用：
```bash
python -m af3_epitope.runner \
  --case cases/7yv1.json \
  --eta 20 --d_approach 10 --whs 10 --margin 0 \
  --rclash 2.5 --wclash 50 --clash_tmin 20 \
  --steps 200 --seeds 1,2,3 \
  --output_dir /tmp/test_run --gpu 1
```
这是手动测试参数的入口。

### `scoring/metrics.py` ← 从 `structllm_tools/eval_structure.py` 抽取
纯函数，无 I/O 副作用：
- `compute_clash(cif_path, pep_chain, rec_chains, cutoff) → int`
- `compute_com_dist(cif_path, pep_chain, epi_chain, epitope_residues) → float`
- `compute_rg(cif_path, pep_chain) → float`  ← 新增，用于 com hard filter 阈值（2×Rg）
- `compute_sar_contacts(cif_path, sar_weights, pep_chain, rec_chains, epi_residues, ca_dist, contact_cutoff, min_rec_atoms) → dict[str, int]`

  接触定义（两步）：
  - **Step 1 — Epitope filter**：受体残基满足以下任一条件才纳入计数池：(a) 该残基本身在 `epi_residues` 列表里，或 (b) 该残基 CA 到任意 epitope 残基 CA 距离 ≤ `ca_dist`（默认 5Å）
  - **Step 2 — 接触判断**：计数池中与肽残基 r 任意重原子距离 ≤ `contact_cutoff`（默认 4Å）的受体原子数 ≥ `min_rec_atoms`（默认 3）才算有接触

  返回：每个肽残基 → 满足接触条件的受体原子计数

- `compute_crit_score(contacts, sar_weights, crit_threshold, lambda_penalty) → float`
  - 正贡献：关键残基（w ≥ `crit_threshold`=2.3，有接触）按 w 线性加权召回
  - 惩罚项：无活性残基（w < 1.0，有接触）按接触原子数惩罚，`λ=5`
  - 公式：`w_recalled / (w_total + λ × penalty)`

- `read_af3_conf(summary_json_path, pep_asym_id, rec_asym_ids) → tuple[float, float]`  (iptm, pae)

### `scoring/score_fn.py` ← 全新实现（不从 v1 迁移旧公式）

新框架：**分层 hard filter + iptm/pae 排名**（废弃加权求和）

```python
def filter_structure(row, case: CaseConfig) -> tuple[bool, str]:
    """返回 (通过, 失败原因)，按顺序："""
    # 第1层：com_dist ≤ 2 × rg_pep
    # 第2层：nclash ≤ max_clash_atoms
    # 第3层：crit_score ≥ crit_recall_threshold（默认 0.5）

def rank_score(iptm: float, pae_score: float) -> float:
    """0.5 × iptm + 0.5 × pae_score"""
```

`pae_score` 转换保持不变：`1 / (1 + pae_min / 5.0)`

**废弃**：
- `no_gt_score` 旧加权公式（`0.29×iptm + 0.35×pae + 0.29×sar + 0.07×crit_norm`）
- `uaa_blend_score`（iptm+pae 在 max_clash=0 过滤后对 7YV1 已有效，不再需要 blend）
- `crit_norm`（批次内相对归一化，信号不稳定，已确认无额外信息量）

### `scoring/eval.py` ← 从 `eval_structure.py` 重构
```python
def eval_ensemble(output_dir, case: CaseConfig) -> pd.DataFrame:
    # 列：sample, nclash, com_dist, rg_pep, crit_score,
    #      pae_min_pep_rec, pep_rec_iptm, pae_score, rank_score,
    #      filter_pass, filter_reason
```
- `filter_pass=True` 的行才参与最终排名
- `summarize(df) → dict` 输出 best/mean/top-K 均基于 `filter_pass` 子集

### `cases/schema.py` ← 新文件
```python
@dataclass
class CaseConfig:
    case_id: str
    pep_asym_id: int
    epi_asym_id: int
    rec_chains: list[int]
    epitope_residues: list[int]
    sar_weights: dict[str, float]
    uaa_fraction: float
    scoring: ScoringConfig
    param_space: dict[str, ParamBound]
    baseline: dict
    af3_json: dict | None = None

def load_case(path: str | Path) -> CaseConfig:
    # 校验所有必填字段，缺失时抛出带明确信息的 ValueError
```

### `agent/` ← 从 v1 移植，改动最小
- `llm_client.py` — 原样移植（640 行，结构良好）
- `meta_reviewer.py` — 更新 import；`case: dict` 换成 `case: CaseConfig`
- `orchestrator.py` — 更新 import；内联 `sub_agent.py`（76 行，只是薄薄的 dispatch wrapper，无需单独存在）

### `analysis/` ← 原样移植，明确标注为离线工具
- `compute_dockq.py` 原样移植
- `fig1–fig4` 合并为 `figures.py`，每个 figure 一个函数

---

## v1 → v2 映射

| v1 路径 | v2 路径 | 变化 |
|---|---|---|
| `structllm_tools/run_guided_af3.py` | `af3_epitope/runner.py` | 新增 CLI 入口 |
| `structllm_tools/eval_structure.py` | `scoring/metrics.py` + `score_fn.py` + `eval.py` | 拆分为 3 个模块 |
| `agent/sub_agent.py` | 删除 | 逻辑内联到 `orchestrator.py` |
| `agent/llm_client.py` | `agent/llm_client.py` | 原样移植 |
| `agent/meta_reviewer.py` | `agent/meta_reviewer.py` | 只改 import |
| `agent/orchestrator.py` | `agent/orchestrator.py` | 改 import，内联 sub_agent |
| `cases/*.json` | `cases/*.json` | 加载时由 schema.py 校验 |
| `analysis/*.py` | `analysis/` | 移植，合并 figure 脚本 |
| `config.py` | `config.py` | 原样移植 |
| `prompts/*.md` | `prompts/*.md` | 原样移植 |
| `build_case.py` | 不纳入 v2 | 独立工具脚本，按需使用 |

`alphafold3-epitope` 保持独立 repo，v2 只通过 subprocess 调用它（和 v1 一样），不复制任何代码。

---

## Scoring 升级记录（2026-07-09）

### 背景

对 `natural_ala_db` 14 个 case、518 个 agent 结构的系统分析，发现 `pocket_coverage` 设计缺陷并做了三项改动。

### 发现

| 指标 | Pearson r with Fnat | AUROC |
|------|---------------------|-------|
| SAR-weighted PAE | −0.729 | **0.922** |
| iPTM | +0.830 | 0.869 |
| epi_recall（新） | +0.477 | 0.739 |
| PAE min chain-level（原） | −0.657 | 0.851 |
| pocket_coverage（原，precision）| −0.058 | 0.535 |

**pocket_coverage 的根本问题：** 原实现是 precision（`contacted_epi / contacted_all`），而非 recall。一个 peptide 只接触 1 个表位残基但不接触任何非表位残基，precision=1.0 但 Fnat≈0，导致 r≈0、AUROC≈random。改成 recall（`contacted_epi / total_epi`）后 AUROC 从 0.535 → 0.739。

**SAR-weighted PAE 的来源：** 从 `confidences.json` 的完整 PAE 矩阵，对每个 SAR 高权重的多肽残基取其到所有受体 token 的最小 PAE，按 sar_weights 加权平均。相比 `chain_pair_pae_min`（全局单点最小，易被噪声主导），它直接问 AF3"对功能热点残基的结合位置有多自信"。无 SAR weights 时自动 fallback 到 uniform mean per-residue PAE（AUROC=0.883，仍优于原 chain-level min）。

**rank_score 驱动力变化：** 原 `pae_to_score(pae_min_pep_rec)` 改为 `pae_to_score(sar_pae)`，公式不变，信号质量提升。

### 代码改动

**`scoring/metrics.py`**
- `compute_pocket_coverage`：分母从 `len(interface_rec)` 改为 `len(epi_set)`（precision → recall）
- 新增 `read_sar_weighted_pae(sample_dir, pep_chain, rec_chains, sar_weights)`：读 `confidences.json` PAE 矩阵，SAR 加权；无权重时 fallback 到 uniform mean per-residue PAE

**`cases/schema.py`**
- `ScoringConfig` 新增 `min_epi_recall: float = 0.0`
- `load_case()` 从 `scoring.min_epi_recall` 读取，默认 0.0（向后兼容）

**`scoring/score_fn.py`**
- `filter_structure` 新增 Layer 3：`pocket_coverage < min_epi_recall → "epi_recall"` 过滤
- 签名加 `pocket_coverage: float = 0.0, min_epi_recall: float = 0.0`

**`scoring/eval.py`**
- 计算 `sar_pae = read_sar_weighted_pae(...)`
- `pae_score` 改用 `pae_to_score(sar_pae)` 驱动 `rank_score`
- `filter_structure` 调用传入 `pocket_coverage` 和 `min_epi_recall`
- `summarize()` 输出新增 `sar_pae_mean`, `sar_pae_best`, `best_sar_pae`
- `top5` 列表新增 `sar_pae` 字段

### 使用方式

启用 epi_recall 过滤（在 `case.json` 的 `scoring` 块里加）：
```json
"min_epi_recall": 0.2
```
不加或设为 0.0 则不过滤，完全向后兼容。


### 阶段一：结构预测（无 LLM，人工可直接测试）

1. 脚手架：创建目录结构 + `__init__.py`
2. `cases/schema.py` + 迁移 case JSON（验证能正常加载）
3. `af3_epitope/params.py` — `ForceParams` dataclass，`num_diffusion_steps` 独立于力函数参数；`rclash` 默认值 2.5Å
4. `af3_epitope/runner.py` — 库函数 + CLI；新增 `run_monomer()` 函数：跑单体多肽（无引导，100步），输出缓存到 `cases/{case_id}/monomer/`
5. `cases/schema.py` 扩展：`CaseConfig` 增加 `rg: float | None`，由 `init_case()` 调用 `run_monomer()` + `compute_rg()` 填充；后续 `d0 = rg / 2`，`d_approach` 默认起点 = `rg`
6. `scoring/metrics.py` — 纯函数，含新接触定义（两步）和 `compute_rg()`
7. `scoring/score_fn.py` — 分层 hard filter + `rank_score`
8. `scoring/eval.py` — `eval_ensemble()` + `summarize()`
9. `config.py`、`pyproject.toml`
10. 人工测试：用 CLI 跑几组参数，手动对比 `eval.py` 输出，确认评分合理

### 阶段二：LLM Agent（与结构预测完全解耦）

1. `agent/llm_client.py` — 原样移植
2. `agent/meta_reviewer.py` + `agent/orchestrator.py` — 更新 import，内联 sub_agent
3. Agent 起点：vanilla AF3（`eta=0`，无引导力），不传任何经验默认值给 LLM；LLM 只知道参数名、物理含义、安全边界（`wclash ≥ eta`）
4. `analysis/` 移植
5. `README.md`

---

## 验收测试

### 手动参数测试（不跑 agent）
```bash
python -m af3_epitope.runner \
  --case cases/7yv1.json \
  --eta 20 --d_approach 10 --whs 10 --margin 0 \
  --rclash 2.5 --wclash 50 --clash_tmin 20 \
  --steps 200 --seeds 1 --output_dir /tmp/v2_smoke --gpu 1
# 预期：/tmp/v2_smoke/seed-1_sample-*/model.cif 产出
```

### 评分模块独立测试
```bash
python -c "
from scoring.eval import eval_ensemble
from cases.schema import load_case
case = load_case('cases/7yv1.json')
df = eval_ensemble('/data/kelsey/code/agent/structllm/runs/7yv1/round1/task_baseline/', case)
print(df[['nclash','com_dist','rg_pep','crit_score','pep_rec_iptm','pae_score','rank_score','filter_pass','filter_reason']].to_string())
"
# 预期：filter_pass 列正确标注，rank_score 只在 filter_pass=True 的行有意义
```

### Agent 冒烟测试（1 round，1 seed）
```bash
python -m agent.orchestrator \
  --case cases/7yv1.json --rounds 1 --seeds 1 --gpu 1 \
  --output_dir /tmp/v2_agent_smoke
```


python -c "                                                    
from cases.schema import load_case                        
from af3_epitope.runner import init_case
from pathlib import Path

case = load_case('cases/7yv1')
case = init_case(case,
monomer_output_dir=Path('cases/7yv1/monomer'), gpu=1)
print(f'Rg = {case.rg:.2f} A')
print(f'd0 = {case.rg/2:.2f} A')
print(f'd_approach prior = {case.rg:.2f} A')
"


