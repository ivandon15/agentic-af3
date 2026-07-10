# structllm_v2 Scoring & Force Function 改进报告

**日期**：2026-06-25
**涉及模块**：`af3_epitope/runner.py`、`scoring/metrics.py`、`scoring/score_fn.py`、`scoring/eval.py`、`cases/schema.py`、各 case.json

---

## 一、项目背景

`structllm_v2` 是一套基于 AlphaFold3（AF3）的大环多肽结合姿态预测与优化系统。给定一个靶蛋白和 epitope 残基列表，系统通过自定义的 epitope guidance 力函数（`comwell_hs`）在 AF3 扩散过程中引导多肽靠近受体结合位点，再通过多层评分过滤筛选出高质量的预测结构，供后续 SAR 指导药化迭代使用。

本次改进由一个核心发现驱动：**系统对 pocket binder 类靶标（epitope 被受体包裹在口袋内，如 7wmc/NNMT）完全失效**——力函数方向错误，评分过滤错杀正确结构。以下是针对这一问题从诊断到修复的完整记录。

---

## 二、问题诊断

### 2.1 力函数对 pocket binder 的失效原因

`comwell_hs_grad` 的核心是：

```
n_hat = normalize(epi_com - rec_com)   # 表面法向
target = epi_com + d_approach * n_hat  # 引力目标点
```

对于表面 binder，`n_hat` 指向受体外侧，`target` 在 epitope 正上方，引力方向正确。

对于 pocket binder（如 7wmc），`epi_com` 距离受体质心 `rec_com` 只有 5-8 Å（受体 Rg=17 Å），`n_hat` 指向受体内部深处，`target` 被推到了口袋更深处，引力方向完全错误。同时 `w_hs` 的 half-space 惩罚项会把任何试图从外部进入口袋的肽段推回去，导致肽段无法找到正确的入口方向。

### 2.2 评分过滤的误杀问题

旧 clash 过滤定义：

```python
nclash = count(肽段重原子 within 2.5Å of 任意受体重原子)
filter: nclash > max_clash_atoms  # 7wmc 设为 10
```

这个定义在语义上有根本缺陷：**6 个 clash atom 可能全属于同一个肽段残基（可接受的紧密接触），而 3 个 clash atom 分属 3 个残基（更值得警惕的穿透）**——旧定义无法区分这两种情况。

实验验证：`7wmc_default_mod2/seed-4_sample-2` 的 DockQ=0.45（这批结构中最高），但旧定义给出 `nclash=15`，超过阈值 10，被直接拒绝。新的残基级别定义下（2/8 残基 clash，25% < 30%），该结构正确通过。

### 2.3 排序信号失效

`rank_score = 0.5×iptm + 0.5×pae_score` 完全依赖 AF3 的置信度输出。但 7wmc 含 22% UAA（非标准氨基酸），AF3 对 UAA 的 iptm/pae 系统性偏低——真正对的结构反而被评为低置信度。

实验对比（7wmc_default_mod2，28 个通过过滤的结构）：

| 排序方式 | top-5 中 DockQ ≥ 0.23 |
|----------|----------------------|
| 纯 rank_score | **1/5** |
| crit_score → rank_score | **4/5** |

`crit_score` 是纯几何指标（关键 SAR 残基接触覆盖率），不受 UAA 影响，区分度更好。

---

## 三、改动详情

### 改动 1：Init Run 架构重写

**文件**：`af3_epitope/runner.py`

**之前**：`init_case()` 依赖 `af3_json_monomer`，跑多肽单体 vanilla AF3，仅从结果中提取 Rg（肽段回旋半径）一个指标。

**之后**：`init_case()` 改用 `af3_complex.json` 跑一次 vanilla complex 预测（无引导力），同时提取两个指标：

- **Rg**：肽段重原子回旋半径（Å），用于设置力函数死区 `d0 = Rg/2`
- **epi_sasa**：epitope 残基在孤立受体上的平均 SASA（Å²），用于判断 pocket/surface binder 类型

两值均写回 `case.json`，供后续所有运行读取。

**关键实现细节**：
- SASA 计算：先从输出 model.cif 中去掉肽段链，仅保留受体，再用 `Bio.PDB.SASA.ShrakeRupley` 计算残基级 SASA，取 epitope 残基的均值
- 若 `rg` 或 `epi_sasa` 已在 case.json 中存在，CLI 入口跳过 init run
- `af3_json_monomer` 字段保留在 schema 中（向后兼容），但 `init_case()` 不再使用

**注意事项**：
- vanilla complex 中肽段有时会乱飞，当前只跑 seed=1。如果 Rg 异常（>15Å），可考虑跑 3 seeds 取中位数
- case.json 的写回路径是 `Path(case.af3_json).parent / "case.json"`，要求 af3_json 和 case.json 在同一目录

---

### 改动 2：新增 epi_sasa 字段与 pocket binder 分类

**文件**：`cases/schema.py`（`CaseConfig` 加 `epi_sasa: float | None = None`）

**三个 case 的实测数值**：

| Case | 靶标 | mean epi_sasa | 类型 |
|------|------|---------------|------|
| 7yv1 | KRAS SII-P | 88.8 Å² | surface binder |
| 3m17 | FcRn | 68.4 Å² | surface binder |
| 7wmc | NNMT | 19.4 Å² | pocket binder |

**建议分类阈值**：`epi_sasa < 40 Å²` → pocket binder

**根据分类自动调整的参数**：

| 参数 | surface binder | pocket binder | 说明 |
|------|---------------|---------------|------|
| `com_filter_factor` | 2.0 | **1.2** | pocket 中肽段应深埋，com_dist 应更小 |
| `crit_lambda` | 5.0 | **0.5** | 口袋内低权重残基接触不可避免，减弱噪音惩罚 |
| `w_hs`（力函数） | 10.0 | **0**（建议） | 不惩罚从侧面进入口袋 |
| `d_approach`（力函数） | 10.0 | **0**（建议） | target = epi_com，不往内推 |
| `margin`（力函数） | 0.0 | **-15**（建议） | 允许肽段深埋进口袋 |

**注意**：力函数参数调整（w_hs/d_approach/margin）尚未自动化，目前需手动写入 case.json 的 `param_space.baseline`。

---

### 改动 3：Clash 过滤从原子级改为残基级

**文件**：`scoring/metrics.py`、`scoring/score_fn.py`、`cases/schema.py`、所有 case.json

**新定义**：

```
一个肽段残基"clash" = 该残基有 ≥ clash_atoms_per_res 个重原子
                      距离任意受体重原子 < clash_cutoff_aa Å
clash_frac = n_clash_res / n_pep_res
filter: clash_frac > max_clash_frac
```

**新参数字段**（替换旧的 `max_clash_atoms`）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `clash_cutoff_aa` | 2.5 Å | 原子距离阈值（不变） |
| `clash_atoms_per_res` | 3 | 残基内至少几个原子 clash 才算该残基 clash |
| `max_clash_frac` | 0.30 | 允许的最大 clash 残基比例（30%） |

**`compute_clash()` 返回值变化**：
- 旧：`int`（clash atom 数）
- 新：`tuple[int, int]`，即 `(n_clash_res, n_pep_res)`

调用方需要更新：`eval.py` 已更新，`compute_dockq.py` 未涉及此函数，无需改动。

**注意**：旧字段 `max_clash_atoms` 已从 schema 验证和所有 case.json 中删除，不再有效。

---

### 改动 4：新增 must_contact / must_not_contact 硬过滤

**文件**：`scoring/score_fn.py`（新增 `check_must_contact()`）、`scoring/eval.py`、`cases/schema.py`

**设计动机**：丙氨酸扫描和 SPR 等实验可精确确认哪些肽段位点对结合必不可少，这是比统计性的 crit_score 更可靠的先验知识，应作为独立硬过滤。

**过滤层顺序**：

```
① com_dist 过滤（肽段是否靠近 epitope）
② clash 过滤（原子穿透检测）
③ must_contact / must_not_contact 过滤  ← 新增
④ crit_score 过滤（关键 SAR 残基覆盖率）
→ 通过的结构进入排序
```

**接触判定标准**：与 `compute_sar_contacts()` 完全一致——epitope 附近受体重原子在 `contact_cutoff=4.0 Å` 内 ≥ `min_rec_atoms=3` 个，即算该肽段残基有接触。

**残基编号约定**：must_contact 里的数字是**肽段残基的 1-based 顺序编号**，对应 `sar_weights` 的 key，不是 PDB resid（两者在当前 case 中一致，但新 case 需注意）。

**当前配置**：

| Case | must_contact | must_not_contact |
|------|-------------|-----------------|
| 7wmc | [3, 5, 6] | [] |
| 3m17 | [] | [] |
| 7yv1 | [] | [] |

**对高 UAA case 的适用性**：
- 7yv1（82% UAA）在 `must_contact={2,3,4,7,10}` 下，2000 个结构只有 5 个通过，说明 AF3 对高 UAA 多肽的关键残基接触预测能力极弱
- `must_contact={7}`（单个）时 120 个通过，但 top-5 DockQ 完全相同（均 <0.23），说明 must_contact 对高 UAA case 区分度有限，建议不设置

---

### 改动 5：排序逻辑改为 crit_score → rank_score

**文件**：`scoring/eval.py`（`summarize()`）

**之前**：所有通过结构按 `rank_score` 降序，`best` 和 `top5` 均基于此。

**之后**：先按 `crit_score` 降序，再按 `rank_score` 二次降序，`best` 取新排序第一名，`top5` 取前五。

**影响**：
- `summarize()` 返回的 `best_sample` 可能与旧版不同
- `top5` 列表顺序变化，下游 agent 若依赖 top5[0] 作为最优结构需注意

---

## 四、各 case.json scoring 字段对照

```json
// 3m17（surface binder，标准参数）
"scoring": {
  "clash_cutoff_aa": 2.5,
  "max_clash_frac": 0.3,
  "clash_atoms_per_res": 3
}

// 7wmc（pocket binder，特殊参数）
"scoring": {
  "clash_cutoff_aa": 2.5,
  "max_clash_frac": 0.3,
  "clash_atoms_per_res": 3,
  "com_filter_factor": 1.2,
  "crit_lambda": 0.5,
  "must_contact": [3, 5, 6]
}

// 7yv1（surface binder，标准参数）
"scoring": {
  "clash_cutoff_aa": 2.5,
  "max_clash_frac": 0.3,
  "clash_atoms_per_res": 3
}
```

---

## 五、实验结果汇总

### 7wmc_default_mod2（45 个结构）

| 过滤方案 | 通过数 | top-5 DockQ≥0.23 |
|----------|--------|-----------------|
| 旧方案（atom-level clash） | ~10 | 未测 |
| 新 clash（残基级） | 28 | 1/5（纯 rank_score） |
| 新 clash + must_contact | 23 | **4/5**（crit→rank） |

最高 DockQ：`seed-4_sample-2`，DockQ=0.4529，LRMSD=5.74Å，Fnat=0.608。

### 7yv1_default（50 个结构）

| must_contact 设置 | 通过数 | top-5 最高 DockQ |
|-------------------|--------|----------------|
| 无 | 9 | 0.3025 |
| {7} | 9 | 0.3025（完全相同） |

### 7yv1_llmbaseline（2000 个结构）

| must_contact 设置 | 通过数 | top-5 最高 DockQ |
|-------------------|--------|----------------|
| {2,3,4,7,10} | 5 | 0.2171 |
| {7} | 120 | 0.2171（top-5 相同） |

---

## 六、已知问题与待办

### 🔴 高优先级

**1. 力函数 pocket 模式（已实现）**

新增 `--pocket` CLI flag，行为如下：

| 情况 | 行为 |
|------|------|
| 不加 `--pocket` | 完全按 CLI 参数（`--whs`、`--d_approach`、`--margin`）走，不做任何自动判断 |
| 加 `--pocket` + `epi_sasa < 40 Å²` | pocket 模式：强制 `whs=0, d_approach=0, margin=-5` |
| 加 `--pocket` + `epi_sasa ≥ 40` 或 `None` | 打印警告，仍按 CLI 参数走 |

`--eta`、`--rclash`、`--wclash`、`--clash_tmin`、`--d0` 在任何模式下均从 CLI 读取，不受影响。

7wmc 的 `baseline` 已更新为 pocket 参数：`D_APPROACH=0, WHS=0, MARGIN=-5`。

**2. `compute_dockq.py` 链映射 bug（已修复）**

`analysis/compute_dockq.py:44` 中原来使用了旧字段 `case.epi_asym_id`（已不存在），应为 `case.epi_asym_ids[0]`，导致 `pred_prot_chain` 赋值错误，DockQ 计算结果约为 0.05（实为错误）。已修复为 `case.epi_asym_ids[0]`，修复后 `seed-4_sample-2` DockQ 从 0.05 正确变为 0.4529。

### 🟡 中优先级

**3. epi_sasa 自动写入**

3m17 和 7yv1 的 `epi_sasa` 尚未填入（为 None），待这两个 case 重新跑 `init_case()` 后自动写入。

**4. crit_score 纳入 rank_score 公式**

当前是两步排序（crit 优先，rank 次之），更干净的做法是：

```python
rank_score = w_crit * crit_score + w_iptm * iptm + w_pae * pae_score
```

在 `ScoringConfig` 暴露三个权重，高 UAA case 上调 w_crit、下调 w_iptm。

### 🟢 低优先级

**5. must_contact 残基编号文档**

当前约定是肽段 1-based 顺序编号，与 `sar_weights` key 一致。新增 case 时需确认 PDB resid 与顺序编号的映射关系。

**6. Init run 多 seed 稳定性**

Vanilla complex init 当前只跑 seed=1，如果肽段在某个 seed 下乱飞，Rg 估计会偏差。建议对 Rg > 12Å 的结果触发告警。

---

## 七、文件改动清单

| 文件 | 改动类型 | 主要内容 |
|------|----------|----------|
| `af3_epitope/runner.py` | 重写+新增 | `run_monomer` → `run_vanilla_complex`；`init_case` 新增 epi_sasa 计算；新增 `--pocket` flag |
| `scoring/metrics.py` | 修改 | `compute_clash` 返回 `(n_clash_res, n_pep_res)` |
| `scoring/score_fn.py` | 修改+新增 | `filter_structure` 用 `clash_frac`；新增 `check_must_contact()` |
| `scoring/eval.py` | 修改 | 接入 must_contact 过滤；排序改为 crit→rank；列名更新 |
| `cases/schema.py` | 修改 | `ScoringConfig` 字段重构；`CaseConfig` 加 `epi_sasa`、`must_contact`、`must_not_contact` |
| `cases/7wmc/case.json` | 修改 | 新 scoring 字段；`epi_sasa=19.4`；`must_contact=[3,5,6]`；baseline 改为 pocket 参数（`D_APPROACH=0, WHS=0, MARGIN=-5`） |
| `cases/3m17/case.json` | 修改 | 新 scoring 字段（标准参数） |
| `cases/7yv1/case.json` | 修改 | 新 scoring 字段（标准参数） |
| `analysis/compute_dockq.py` | 修复 | `case.epi_asym_id` → `case.epi_asym_ids[0]`，修复 DockQ 计算错误（0.05 → 0.45） |



