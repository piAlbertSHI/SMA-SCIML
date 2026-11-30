# HRO parameter labels and stage-4 SMA adapter / HRO 参数命名与阶段 4 SMA 适配器

## Public-facing naming / 对外命名

All report-facing figures, tables and prose use **Parameter 1** and
**Parameter 2**.  The archived dataset keys are retained only inside code and
audit metadata so that old checkpoints remain reproducible; they are not
appropriate labels for a reader who has not seen the historical data schema.

对外汇报中的图、表和正文统一使用 **Parameter 1**、**Parameter 2**。旧数据集键只保留在代码和审计元数据中，用于复现历史检查点，不再作为面向读者的材料名称。

## Model change / 模型改动

The accepted internal candidate adds a zero-initialized, material-specific
stage-4 SMA readout adapter:

```text
shared HRO state transition + recurrent memory  ── frozen
shared stage-2 and HTF readouts                 ── frozen
stage-4 SMA readout                             ── Parameter 1 expert only
stage-4 SMA readout for Parameter 2             ── frozen zero adapter
```

The adapter is a two-layer residual head selected by a one-hot parameter
feature.  Its output is multiplied by the decoder time gate, so the entry
field remains unchanged.  It does not alter the explicit state, recurrent
memory, HTF field, stage-2 field, or Parameter 2 stage-4 SMA field.

该候选增加一个零初始化、参数专属的阶段 4 SMA 读出适配器：状态转移、循环记忆、阶段 2 和 HTF 读出全部冻结，只训练 Parameter 1 的阶段 4 SMA 专家头；Parameter 2 专家头保持零初始化。残差仍经过解码器时间门控，因此入口场保持不变。

## Fixed-data screen / 固定数据筛选

The screen reused the composite checkpoint, the six-case fitting split and the
two-case internal validation split.  It used three seeds, 120 updates per
branch, two adapter scales, and zero physical-solver calls.  A distilled loss
was used: the late stage-4 SMA target was supervised against the archived
field, while early and middle times were anchored to the source checkpoint.

筛选复用了复合检查点、6 个拟合工况和 2 个内部验证工况。实验使用 3 种子、每支 120 次更新、2 个适配器尺度，物理求解器调用为 0。损失由两部分组成：阶段 4 SMA 后段使用归档场监督，早段和中段使用源检查点蒸馏锚定。

| Metric / 指标 | Matched control / 匹配对照 | Selected adapter / 选定适配器 | Change / 变化 |
|---|---:|---:|---:|
| Parameter 1 late stage-4 SMA RMSE | 0.5325 K | 0.4238 K | −20.4% |
| Parameter 1 future-field RMSE | baseline | non-regressive for all 3 seeds | pass |
| Parameter 2 late stage-4 SMA RMSE | 1.3922 K | 1.3922 K | unchanged |
| Parameter 1/2 HTF fields | baseline | unchanged to replay precision | pass |
| State blocks | baseline | unchanged to replay precision | pass |
| Entry SMA/HTF fields | baseline | unchanged to replay precision | pass |

The scale-0.10 branch passed every pre-registered gate: state regression ≤5%,
seed-wise entry non-regression, seed-wise material-future non-regression,
three-seed Parameter 1 late-SMA improvement, and exact non-target invariance.
The scale-0.05 branch improved the target but failed one seed-wise future gate,
so it was retained as a negative dose-response result.

强度 0.10 分支通过全部预注册门槛：状态块回归不超过 5%、逐种子入口不退步、逐种子材料 future 不退步、三种子 Parameter 1 后段 SMA 均改善，以及非目标输出精确不变。强度 0.05 虽改善目标，但有一个种子的 future 门槛失败，因此只保留为剂量响应负面结果。

![Parameter 1 stage-4 SMA error map](../assets/research_v1/parameter1_stage4_sma_adapter_error_map.png)

The third panel shows absolute RMSE improvement (positive values are lower
error), making the late-time and intermediate-radius gain visible without
exaggerating changes where the control error is close to zero.

第三幅图显示绝对 RMSE 改善量（正值表示误差降低），因此能够直观看到后段和中间径向区域的收益，同时避免在对照误差接近零的位置放大百分比变化。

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

The verifier replayed all six candidate checkpoints, recomputed the scores and
reported zero fresh solver calls.
