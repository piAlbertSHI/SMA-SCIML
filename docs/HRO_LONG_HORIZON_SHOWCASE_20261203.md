# HRO long-horizon showcase / HRO 长循环展示

## Scope / 范围

This showcase rolls the existing three-seed HRO composite checkpoints through **100 autonomous cycles** and highlights cycles **30** and **100**. It uses the eight archived training-role cases from the existing HRO composite study. The run performs no fitting, no physical simulation and no access to sealed test labels.

本展示使用现有三个种子的 HRO 复合检查点，在 8 个归档训练角色工况上自主推进 **100 循环**，重点展示第 **30** 和 **100** 循环。运行不进行拟合、不调用物理仿真，也不读取封存测试标签。

## Model / 模型

The rollout uses the same `HierarchicalStateOperator` described in [HRO architecture](HRO_MODAL.md). Each cycle applies the learned restart transition followed by the four stage transitions. The field panels show the cooling stage decoder output for one fixed case at cycles 1, 3, 12, 30 and 100.

推演使用[HRO 架构](HRO_MODAL.md)中描述的 `HierarchicalStateOperator`。每个循环先执行学习到的重启转移，再执行四个阶段转移。场图展示一个固定工况在第 1、3、12、30 和 100 循环的冷却阶段解码结果。

## Results / 结果

| Quantity / 指标 | Cycle 1 / 第 1 循环 | Cycle 3 / 第 3 循环 | Cycle 12 / 第 12 循环 | Cycle 30 / 第 30 循环 | Cycle 100 / 第 100 循环 |
|---|---:|---:|---:|---:|---:|
| Mean SMA state temperature / SMA 状态平均温度 (K) | 292.058 | 291.360 | 286.739 | 282.480 | 292.272 |
| Mean HTF state temperature / HTF 状态平均温度 (K) | 291.430 | 291.516 | 291.929 | 290.922 | 288.461 |
| Mean recurrent-memory norm / 循环记忆平均范数 | 5.253 | 5.703 | 7.755 | 10.575 | 11.933 |
| Mean phase fraction / 平均相分数 | 0.062 | 0.064 | 0.031 | 0.009 | 0.129 |

All three members remain finite through cycle 100, and the observed phase range remains inside `[0, 1]`. The widening seed SD at long horizons is retained in the projection figure instead of being hidden by a single selected seed.

三个模型成员均在第 100 循环保持有限，相分数始终位于 `[0, 1]`。长循环下种子间标准差扩大，图中保留了这一差异，没有只展示单一种子。

![Projection metrics / 推演指标](../assets/hro_long_horizon/hro_long_horizon_projection.png)

![Cooling stage field atlas / 冷却阶段场图集](../assets/hro_long_horizon/hro_long_horizon_field_atlas.png)

## Evidence boundary / 证据边界

The physical archive contains labels through cycle 3 only. Cycles 4–100 therefore describe the learned recurrence and decoder response, not physical accuracy, unseen-cycle generalization or energy closure. The machine-readable record is [`summary.json`](../evidence/local_studies/hro_model_only_horizon_showcase_20261203_r2/summary.json), with the frozen input and checkpoint hashes in [`protocol.json`](../evidence/local_studies/hro_model_only_horizon_showcase_20261203_r2/protocol.json). The replay command is:

物理归档只提供到第三循环的标签。因此第 4–100 循环只描述学习到的循环递推和解码器响应，不能解释为物理精度、未见循环泛化或能量闭合。机器可读记录见 [`summary.json`](../evidence/local_studies/hro_model_only_horizon_showcase_20261203_r2/summary.json)，冻结输入与检查点哈希见 [`protocol.json`](../evidence/local_studies/hro_model_only_horizon_showcase_20261203_r2/protocol.json)。回放命令为：

```powershell
python -m examples.generate_hro_long_horizon_showcase --output evidence/local_studies/hro_model_only_horizon_showcase_20261203_r2 --verify-only
```
