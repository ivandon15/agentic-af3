# structllm_v2 Agent 集成方案

## 背景

structllm_v2 的 `agent/` 目录目前只有一个空的 `__init__.py`。
本方案参考两个已有项目：
- **structllm（v1）**：LLM 双后端适配器、两步 meta_reviewer、sub_agent 执行器、orchestrator 主循环
- **GEPA**：Pareto 前沿状态跟踪、反思式变异（reflective mutation，用结构化失败信息驱动 LLM 提参数）

我们不引入 GEPA 作为依赖库，而是将其设计模式移植到 structllm_v2 域。

---

## 待创建文件

```
structllm_v2/agent/
├── __init__.py          (已存在，空)
├── llm_client.py        移植自 structllm/agent/llm_client.py
├── state.py             新建 — GEPA 风格 Pareto 状态
├── meta_reviewer.py     移植 + GEPA 反思式变异模式
├── sub_agent.py         移植自 structllm/agent/sub_agent.py
├── orchestrator.py      移植 + GEPA Pareto 主循环
└── prompts/
    ├── meta_reviewer_diagnose.md
    └── meta_reviewer_propose.md
```

---

## 1. `agent/llm_client.py`

直接移植 `structllm/agent/llm_client.py`，改动：
- 去掉 `from tools.agent_tools import ...`（structllm_v2 meta_reviewer 不用工具调用，直接 JSON 输出）
- `make_tool_schemas()` 返回 `[]`
- 其余保持不变：`TokenUsage`、`make_client()`、`default_model()`、`run_loop()`、三种后端

**后端切换（环境变量，与 structllm v1 相同）：**

```bash
# Anthropic（默认）
export ANTHROPIC_API_KEY=sk-ant-...
export AGENT_MODEL=claude-sonnet-4-6

# OpenAI-compatible
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_API_KEY=sk-...
export AGENT_MODEL=gpt-4o

# 自定义 Anthropic 兼容端点（优先级最高）
export ANTHROPIC_BASE_URL=https://custom-api.com
export ANTHROPIC_API_KEY=...
```

---

## 2. `agent/state.py` — Pareto 状态（GEPA 风格）

```python
@dataclass
class CandidateRecord:
    params: dict[str, float]    # ForceParams 的字段
    summary: dict               # summarize(df) 的输出
    round_num: int
    tag: str                    # 如 "eta25_d12"
    output_dir: str

@dataclass
class OptState:
    case_id: str
    candidates: list[CandidateRecord]
    pareto_front: set[int]      # candidates[] 中的索引
    experience: str             # 累积的 LLM 经验笔记
    best_idx: int               # 综合得分最高的索引
```

**Pareto 支配**（三目标，越大越好）：
- `rank_best` — AF3 置信度分数
- `n_valid` — 通过所有过滤器的结构数
- `crit_score_best` — SAR 关键残基覆盖率

A 支配 B ⟺ A 在三项上均 ≥ B 且至少一项 > B。

**关键方法：**
- `update(record)` — 添加候选，重算 Pareto 前沿
- `composite_score(record)` — `0.5×rank_best + 0.3×(n_valid/n_total) + 0.2×crit_score_best`，用于排序
- `pareto_candidates()` → 当前 Pareto 前沿的 CandidateRecord 列表
- `save(path)` / `load(path)` — JSON 序列化，支持断点续跑

---

## 3. `agent/meta_reviewer.py` — 反思式变异 LLM 调用

### 反思上下文（GEPA 的 reflective dataset 在本域的映射）

```python
def build_reflective_context(state: OptState, case: CaseConfig) -> str:
    """
    对每个 Pareto 前沿候选，输出：
    - 使用的参数
    - 哪些过滤器通过/失败（com_fail, clash_fail, crit_fail 计数）
    - 最佳得分（rank_best, crit_score_best）
    - com_dist 分布（表征引力强度是否足够）
    """
```

### 两步 LLM 调用（移植自 structllm v1，增加 Pareto 上下文）

**Call 1 — Diagnose（纯文本，无 JSON）：**
- 输入：反思上下文 + SAR 权重 + pocket/surface 模式
- 输出：定位主要瓶颈
  - `n_valid=0` → 力参数未对齐（d_approach 太大？whs 过强？）
  - rank_score 平台期 → AF3 置信度不改善（高 UAA 情形？）
  - crit_score 低 → 肽链靠近 epitope 但接触的是错误残基
  - com_dist 大 → 引力过弱

**Call 2 — Propose（JSON）：**
- 输入：诊断 + Pareto 前沿参数 + `case.param_space` 中的边界
- 输出：4–6 个候选 ForceParams，含 tag、rationale、hypothesis_check

**组件分组变异（GEPA component-grouped mutation）：**
将参数按物理含义分为三组，每个候选只变动 1–2 组，保证可解释性：
- COM-well 组：`{eta, d_approach, d0, tmin}`
- 半空间组：`{whs, margin}`（pocket 模式下禁用）
- 防碰撞组：`{rclash, wclash, clash_tmin}`

**硬约束（LLM 输出后强制执行）：**
- 所有参数夹入 `case.param_space` 边界
- `wclash >= eta`（否则肽链会埋入受体）
- pocket 模式下强制 `whs=0, margin=-5, d_approach=0`

**探索保障：** 若所有候选聚集在同一 Pareto 点附近，注入 1 个随机探索任务。

### 经验更新（第三次 LLM 调用，廉价）

每轮结束后用简短调用将本轮发现追加到 `state.experience`，对应 GEPA 的 `experience_update` 字段。

---

## 4. `agent/sub_agent.py`

与 structllm v1 基本相同，改用 structllm_v2 的导入：

```python
from af3_epitope.params import ForceParams
from af3_epitope.runner import run_guided_af3
from scoring.eval import eval_ensemble, summarize

def run_task(task: dict) -> dict:
    # task: {tag, params, seeds, output_dir, case, gpu}
    params = ForceParams(**task["params"])
    run_guided_af3(task["case"], params, task["seeds"], task["output_dir"], task["gpu"])
    df = eval_ensemble(task["output_dir"], task["case"])
    stats = summarize(df)
    df.to_csv(Path(task["output_dir"]) / "eval.csv", index=False)
    result = {"tag": task["tag"], "params": task["params"],
              "summary": stats, "output_dir": task["output_dir"]}
    json.dump(result, open(Path(task["output_dir"]) / "result.json", "w"), indent=2)
    return result
```

---

## 5. `agent/orchestrator.py` — GEPA Pareto 主循环

```
Round 0：评估 baseline 参数 → 初始化 OptState
Round 1..N：
  1. build_reflective_context(state) → 反思上下文
  2. meta_reviewer.propose() → 4–6 个候选任务
  3. ThreadPoolExecutor 并行执行（每 GPU 一个任务）
  4. 每个结果 state.update(CandidateRecord)
  5. update_experience() → 追加本轮经验
  6. state.save(runs_dir/state.json) → 存档
  7. 打印轮次摘要（Pareto 前沿大小、best composite score）
Final：生成 markdown 报告（top 结构表 + 最优参数 + 经验汇总）
```

与 structllm v1 的核心区别：
- v1 只跟踪全局 `best_score`，从唯一最优点出发提 proposal
- v2 维护 Pareto 前沿，从前沿上随机选父候选（对应 GEPA `ParetoCandidateSelector`），探索更多元化的参数区域

### 启动命令（与 structllm v1 接口一致）

```bash
python agent/orchestrator.py \
    --case cases/7wmc/case.json \
    --rounds 8 \
    --seeds 20 \
    --gpu 0 1 2 \
    --runs-dir runs/7wmc_gepa_v1
```

---

## Prompts

`agent/prompts/meta_reviewer_diagnose.md` — 指导 LLM 从过滤器细分数据定位瓶颈

`agent/prompts/meta_reviewer_propose.md` — 指导 LLM 使用组件分组变异、引用诊断、执行物理约束、输出 JSON

（移植自 `structllm/prompts/meta_reviewer*.md`，增加 Pareto 前沿上下文和 structllm_v2 的计分词汇）

---

## 验证方案

1. **sub_agent 单元测试**：对已有 AF3 输出目录执行 `run_task`（不跑新 AF3），验证 eval.csv + result.json 字段正确
2. **state 单元测试**：构造 3 个已知支配关系的 CandidateRecord，验证 `pareto_front` 索引正确
3. **orchestrator 冒烟测试**：`--seeds 1` 跑 1 轮，验证全链路不报错
4. **后端切换验证**：分别设 `OPENAI_BASE_URL` 和不设，验证 meta_reviewer 均能返回合法 JSON proposals


● cd /data/kelsey/code/agent/structllm_v2
python agent/orchestrator.py \
--case benchmark/linear/cases/8ofg_C/case.json \
--rounds 5 \
--seeds 3 \
--gpu 0 \
--samples 1

  如果有多张 GPU 并行跑：

  python agent/orchestrator.py \
      --case benchmark/linear/cases/8ofg_C/case.json \
      --rounds 8 \
      --seeds 20 \
      --gpu 0 1 2

  先做 dry-run 验证 LLM 调用正常（不跑 AF3）：

python agent/orchestrator.py \
--case benchmark/linear/cases/8ofg_C/case.json \
--rounds 2 \
--seeds 20 \
--gpu 1 \
--dry-run

  结果会写到 runs/8ofg_C/（自动用 case_id 命名），或者用 --runs-dir 指定：

  python agent/orchestrator.py \
      --case benchmark/linear/cases/8ofg_C/case.json \
      --rounds 8 \
      --seeds 20 \
      --gpu 0 \
      --runs-dir runs/8ofg_C_exp1