# HRO parameter labels and cooling stage SMA adapter / HRO 参数命名与冷却阶段 SMA 适配器

## Public-facing naming / 对外命名

All report-facing figures, tables and prose use **Parameter 1** and
**Parameter 2**.  The archived dataset keys are retained only inside code and
audit metadata so that old checkpoints remain reproducible; they are not
appropriate labels for a reader who has not seen the historical data schema.

对外汇报中的图、表和正文统一使用 **Parameter 1**、**Parameter 2**。旧数据集键只保留在代码和审计元数据中，用于复现历史检查点，不再作为面向读者的材料名称。

Here, the labels denote the two categorical conditioning groups represented in the archived HRO cohort. They are not scalar variables, and two groups do not establish interpolation to unseen parameter settings. Add another label only when a distinct, documented parameter configuration and corresponding data are available.

这里的标签指归档 HRO 队列中实际存在的两个分类条件组，并非两个标量变量；两个条件组也不足以证明模型能够插值到未见参数设置。只有在获得独立记录的参数配置及其对应数据后，才增加新的标签。

## Model change / 模型改动

The accepted architecture adds a zero-initialized, material-specific cooling stage
SMA readout adapter with one expert for each public parameter label:

```text
shared HRO state transition + recurrent memory  ── frozen
shared heat-rejection-stage and HTF readouts    ── frozen
cooling-stage SMA readout                       ── two parameter experts
screen target                                   ── one expert trainable, one frozen
```

The adapter is a two-layer residual head selected by a one-hot parameter
feature.  Its output is multiplied by the decoder time gate, so the entry
field remains unchanged.  It does not alter the explicit state, recurrent
memory, HTF field, heat-rejection stage field, or the non-target cooling stage SMA field.

该架构增加一个零初始化、参数专属的冷却阶段 SMA 读出适配器，并为两个对外参数标签各设置一个专家头。状态转移、循环记忆、放热阶段和 HTF 读出全部冻结，每次筛选只训练选定参数的专家头，另一专家头保持冻结。残差仍经过解码器时间门控，因此入口场保持不变。

## Fixed-data screen / 固定数据筛选

The screen reused the composite checkpoint, the six-case fitting split and the
two-case internal validation split.  It used three seeds, 120 updates per
branch, two adapter scales, and zero physical-solver calls.  A distilled loss
was used: the late cooling stage SMA target was supervised against the archived
field, while early and middle times were anchored to the source checkpoint.

筛选复用了复合检查点、6 个拟合工况和 2 个内部验证工况。实验使用 3 种子、每支 120 次更新、2 个适配器尺度，物理求解器调用为 0。损失由两部分组成：冷却阶段 SMA 后段使用归档场监督，早段和中段使用源检查点蒸馏锚定。

| Metric / 指标 | Matched control / 匹配对照 | Selected adapter / 选定适配器 | Change / 变化 |
|---|---:|---:|---:|
| Parameter 1 late cooling stage SMA RMSE | 0.5325 K | 0.4238 K | −20.4% |
| Parameter 1 future-field RMSE | baseline | non-regressive for all 3 seeds | pass |
| Parameter 2 late cooling stage SMA RMSE | 1.3922 K | 1.3922 K | unchanged |
| Parameter 1/2 HTF fields | baseline | unchanged to replay precision | pass |
| State blocks | baseline | unchanged to replay precision | pass |
| Entry SMA/HTF fields | baseline | unchanged to replay precision | pass |

The scale-0.10 branch passed every pre-registered gate: state regression ≤5%,
seed-wise entry non-regression, seed-wise material-future non-regression,
three-seed Parameter 1 late-SMA improvement, and exact non-target invariance.
The scale-0.05 branch improved the target but failed one seed-wise future gate,
so it was retained as a negative dose-response result.

强度 0.10 分支通过全部预注册门槛：状态块回归不超过 5%、逐种子入口不退步、逐种子材料 future 不退步、三种子 Parameter 1 后段 SMA 均改善，以及非目标输出精确不变。强度 0.05 虽改善目标，但有一个种子的 future 门槛失败，因此只保留为剂量响应负面结果。

![Parameter 1 cooling stage SMA error map](../assets/research_v1/parameter1_cooling_stage_sma_adapter_error_map.png)

The third panel shows absolute RMSE improvement (positive values are lower
error), making the late-time and intermediate-radius gain visible without
exaggerating changes where the control error is close to zero.

第三幅图显示绝对 RMSE 改善量（正值表示误差降低），因此能够直观看到后段和中间径向区域的收益，同时避免在对照误差接近零的位置放大百分比变化。

## Parameter 2 follow-up / Parameter 2 后续筛选

The same adapter was then screened for **Parameter 2** without changing the
data split, optimizer budget or physical-solver policy.  Only the second
cooling stage SMA expert head was trainable.  The scale-0.10 branch was selected
because it gave the lowest target error while passing every registered gate.

随后在不改变数据划分、优化预算和物理求解器策略的条件下，对 **Parameter 2** 使用同一适配器进行筛选。只有第二个冷却阶段 SMA 专家头参与训练。强度 0.10 分支在通过全部门禁的候选中目标误差最低，因此被选中。

| Metric / 指标 | Matched control / 匹配对照 | Selected adapter / 选定适配器 | Change / 变化 |
|---|---:|---:|---:|
| Parameter 2 late cooling stage SMA RMSE | 1.3922 K | 0.8630 K | −38.0% |
| Parameter 2 future-field RMSE | 0.9497 K | 0.8997 K | −5.3% |
| Parameter 1 late cooling stage SMA RMSE | 0.5325 K | 0.5325 K | unchanged |
| Parameter 1/2 HTF fields | baseline | unchanged to replay precision | pass |
| State and entry fields | baseline | unchanged to replay precision | pass |

Both adapter scales passed the fixed-split gates for Parameter 2.  The
selected branch improved the target in all three seeds, preserved both
material future-field errors seed by seed and left the non-target cooling stage SMA
readout invariant to replay precision.

Parameter 2 的两个适配器强度均通过固定划分门禁。选定分支在三个种子上都改善目标误差，逐种子保持两类参数集的 future 场不退步，并使非目标冷却阶段 SMA 读出在回放精度内保持不变。

![Parameter 2 cooling stage SMA error map](../assets/research_v1/parameter2_cooling_stage_sma_adapter_error_map.png)

The complete Parameter 2 evidence bundle is summarized in
[`summary.json`](../evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json).
It contains the six branch checkpoints, histories, validation records and
replay-verifiable gate results.

Parameter 2 的完整证据包见
[`summary.json`](../evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json)，其中包含六个分支检查点、训练历史、验证记录和可回放的门禁结果。

## Joint Parameter 1/Parameter 2 readout / Parameter 1/Parameter 2 联合读出

The selected Parameter 1 and Parameter 2 heads were then assembled into one
checkpoint per seed.  The shared HRO state transition, recurrent memory, HTF
decoder and heat-rejection stage decoder are identical across the source checkpoints.  The
merge copies the two independently selected SMA experts and requires exact
equality for the shared weights.  It performs no additional optimization and
uses no physical-solver call.

随后将已选定的 Parameter 1 和 Parameter 2 SMA 专家头合并为每个种子一个
联合检查点。两个源检查点的 HRO 状态转移、循环记忆、HTF 解码器和放热阶段解码器
完全一致；合并过程复制两个独立筛选得到的 SMA 专家，并对共享权重执行精确一致性
检查。该步骤不增加优化，也不调用物理求解器。

| Metric / 指标 | Shared baseline / 共享基线 | Joint readout / 联合读出 | Change / 变化 |
|---|---:|---:|---:|
| Parameter 1 late cooling stage SMA RMSE | 0.5325 K | 0.4238 K | −20.4% |
| Parameter 2 late cooling stage SMA RMSE | 1.3922 K | 0.8630 K | −38.0% |
| Parameter 1 late cooling stage HTF RMSE | 0.1720 K | 0.1720 K | unchanged |
| Parameter 2 late cooling stage HTF RMSE | 0.3106 K | 0.3106 K | unchanged |
| State and entry outputs | baseline | exact replay match | pass |

Both SMA improvements hold for all three seeds.  The joint checkpoint is a
compact demonstration of parameter-conditioned readout capacity.  It remains
an internal fixed-split candidate until independent material, grid,
long-horizon and energy-contract evidence are added.

两个参数集的 SMA 改善在三个种子上均成立。联合检查点展示了参数条件化读出头
在共享状态空间上的组合能力。在独立材料、网格、长时和能量契约证据补齐前，
该检查点仍属于固定划分的内部候选。

![Joint Parameter 1/Parameter 2 cooling stage SMA improvement / Parameter 1/Parameter 2 联合冷却阶段 SMA 改善](../assets/research_v1/parameter_joint_cooling_stage_sma_adapter_error_map.png)

The complete merge evidence is summarized in
[`summary.json`](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json).
The verifier replays all three merged checkpoints, checks both parameter
experts against their source candidates and confirms zero fresh training and
solver calls.

联合合并证据见
[`summary.json`](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)。
验证器回放三个联合检查点，将两个参数专家分别与源候选逐项对照，并确认没有新的训练和物理求解器调用。

## Historical three-cycle audit / 历史三循环回放

As a post-selection check, the shared baseline and joint readout were replayed
on the archived two-case three-cycle test cohort.  The mean Cycle 3 · Cooling stage SMA field
RMSE decreased by **2.3%** for Parameter 1 and **5.9%** for Parameter 2, while
the corresponding HTF RMSE was unchanged to numerical precision.

作为选择后的独立核验，将共享基线和联合读出放到归档的两个三循环测试工况上回放。
Cycle 3 · Cooling stage SMA 场 RMSE 的三种子均值中，Parameter 1 下降 **2.3%**，Parameter 2 下降 **5.9%**；
对应 HTF RMSE 在数值精度内保持不变。

| Metric / 指标 | Shared baseline / 共享基线 | Joint readout / 联合读出 | Mean change / 均值变化 |
|---|---:|---:|---:|
| Parameter 1 Cycle 3 · Cooling stage SMA field RMSE | 1.5318 K | 1.4967 K | −2.3% |
| Parameter 1 Cycle 3 · Cooling stage HTF field RMSE | 0.6107 K | 0.6107 K | unchanged |
| Parameter 2 Cycle 3 · Cooling stage SMA field RMSE | 1.7405 K | 1.6386 K | −5.9% |
| Parameter 2 Cycle 3 · Cooling stage HTF field RMSE | 1.0721 K | 1.0721 K | unchanged |

The post-selection audit is descriptive evidence.  The direction is not
uniform for every seed, so the result does not replace independent-material or
long-horizon validation.  The full replay record is in
[`summary.json`](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json).

该回放属于描述性证据，逐种子变化方向并不完全一致，因此不能替代独立材料和长时验证。
完整回放记录见
[`summary.json`](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)。

![Joint Parameter 1/Parameter 2 Cycle 3 cooling-stage error map / Parameter 1/Parameter 2 第三循环·冷却阶段误差图](../assets/research_v1/parameter_joint_three_cycle_error_map.png)

The map reports baseline RMSE minus joint-readout RMSE at each normalized time
and radius.  The Parameter 2 gain is concentrated in the late outer and
intermediate-radius region.  Parameter 1 contains both gains and local
regressions, which is consistent with its non-uniform seed direction in the
post-selection table.

图中每个时空位置显示共享基线 RMSE 减去联合读出 RMSE。Parameter 2 的收益主要集中在后段外侧和中间径向区域；
Parameter 1 同时存在改善和局部退步，与回放表中的逐种子方向不完全一致相符。

## Rejected broader continuation / 被拒绝的全参数续训

For completeness, a broader gradient-surgery continuation was also screened
from the shared composite checkpoint.  It updated the full model rather than
isolating one parameter expert.  The scale-0.10 branch reduced the Parameter 1
Cycle 2 · Cooling stage late-SMA proxy by **17.4%**, but one seed increased the SMA entry error by
**0.11%**, and future-field protection failed for both parameter sets.  The
non-target Parameter 2 late-SMA error also increased by **1.80%** for one seed.
Both scales were therefore rejected.  This negative result supports the
module-isolated joint readout as the better controlled intervention.

为完整记录，另从共享复合检查点筛选了全模型梯度手术续训。该方案更新整个模型，
没有只隔离一个参数专家。强度 0.10 分支使 Parameter 1 Cycle 2 · Cooling stage 后段 SMA 代理误差下降
**17.4%**，但一个种子的 SMA 入口误差增加 **0.11%**，两个参数集的 future 场保护均有失败，
且一个种子的非目标 Parameter 2 后段 SMA 误差增加 **1.80%**。两个强度因此均被拒绝。
该负面结果支持采用参数专家隔离的联合读出方案。

## Parameter 1 late-stage follow-up / Parameter 1 后段跟进筛选

The next low-cost screen isolated the Parameter 1 cooling stage SMA expert and
restricted the auxiliary target to normalized time 0.60–1.00 and the
intermediate-to-outer radial band.  The shared composite checkpoint, material-
balanced batches, three seeds and 120 updates per branch were retained.  The
scale-0.05 and scale-0.10 branches reduced the internal Parameter 1 late-SMA
proxy by **11.7%** and **17.4%** on average, respectively.  Both branches kept
the state blocks within the 5% limit and improved the target proxy for all
three seeds.

Neither branch passed the complete promotion gate.  Each had a seed-wise
entry-field regression, a material-future protection failure and a
Parameter 2 late-SMA protection failure.  The candidates were therefore not
merged into the joint checkpoint.  This result supports keeping the current
expert-head merge as the local research candidate and treating the radial
window as a diagnostic control rather than a default training recipe.  The
screen used no new physical-solver calls and did not open the sealed test
cohort.  Its replay-verifiable record is in
[`summary.json`](../evidence/local_studies/hro_recA_stage4_sma_late_20261130_r1/summary.json).

下一轮低成本筛选只训练 Parameter 1 冷却阶段 SMA 专家头，并将辅助目标限制在归一化时间
0.60–1.00 与中间到外侧径向带。实验保留共享复合检查点、材料均衡批次、三个随机种子和
每支 120 次更新。强度 0.05 和 0.10 分支分别使 Parameter 1 后段 SMA 内部代理误差均值
下降 **11.7%** 和 **17.4%**，并且三个种子都改善目标代理。

两个分支都未通过完整晋级门。每个分支均出现逐种子入口场退步、材料 future 保护失败以及
Parameter 2 后段 SMA 保护失败，因此没有合并到联合检查点。该结果支持继续保留当前联合
专家头作为本地研究候选，同时把径向窗口作为诊断控制，不作为默认训练方案。该筛选没有
新的物理求解器调用，也没有打开封存测试工况。可回放记录见上述 `summary.json`。

## Evidence and boundary / 证据与边界

The complete six-branch evidence bundle is summarized in
[`summary.json`](../evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1/summary.json).
The protocol, branch histories, checkpoints, validation records and replay
verifier are included.  The selected checkpoint paths are:

- `parameter_1_stage4_sma_adapter_scale_010/s20261121/model.pt`
- `parameter_1_stage4_sma_adapter_scale_010/s20261122/model.pt`
- `parameter_1_stage4_sma_adapter_scale_010/s20261123/model.pt`

The experiment is an internal fixed-split continuation, not independent
material or grid validation.  It does not close the energy-contract gap,
long-horizon accuracy gap, experimental/FE validation gap, or public-release
audit.  The old default checkpoint is therefore preserved; the selected branch
is a local research candidate for the next WP3/WP4 comparison.

该实验仍是固定划分的内部续训，不等价于独立材料、独立网格、实验或 FE 验证；能量契约、长时精度和公开发布审计仍未闭合。旧默认检查点保持不变，选定分支登记为下一轮 WP3/WP4 对照使用的本地研究候选。

## Reproduction / 复现

```powershell
python -u -m examples.hro_parameter1_stage4_sma_adapter_screen `
  --distilled --verify-only `
  --output evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1
```

```powershell
python -u -m examples.hro_parameter1_stage4_sma_adapter_screen `
  --target-parameter 2 --distilled --verify-only `
  --output evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1
```

```powershell
python -u -m examples.merge_parameter_stage4_sma_adapters `
  --verify-only `
  --output evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3
```

```powershell
python -u -m examples.hro_recA_stage4_sma_late_screen `
  --verify-only `
  --output evidence/local_studies/hro_recA_stage4_sma_late_20261130_r1
```

The verifier replayed all six candidate checkpoints, recomputed the scores and
reported zero fresh solver calls.

The later cycle-routed HTF readout screen, its parameter-set expansion boundary
and a three-seed error map are documented in [the HTF head-bank report](HRO_PARAMETER_TIME_GATE_HEAD_BANK_20261130.md).
