# HTF stage-profile study / HTF 阶段权重研究

The HRO loss now supports normalized weights over decoded exchange stages and optional per-material stage weights. These controls target the late cooling stage HTF plateau without changing the explicit state layout, the decoder interface or the physical solver.

HRO 损失现在支持对解码换热阶段设置归一化权重，也支持按材料设置阶段权重。这些控制项用于针对后段 cooling stage HTF 平台误差，同时不改变显式状态布局、解码器接口或物理求解器。

Three fixed-budget screens used the existing 6/2 training and validation split, three seeds and 120 updates per seed. The first screen applied global cooling stage HTF emphasis. The second applied the same emphasis only to Parameter 2. The third reduced both coefficients to a micro-weight range.

三轮固定预算筛选使用现有 6/2 训练与验证划分、三种子和每种子 120 次更新。第一轮对所有材料强调 cooling stage HTF。第二轮只对 Parameter 2 强调该阶段。第三轮进一步把两个系数降到微量范围。

The global cooling stage screen reduced late HTF error for the balanced candidate to **0.438 K** from the protected-state control **0.452 K**, but Parameter 1 combined future-field error increased from **0.661 K** to **0.681 K**. The Parameter 2-only screen improved Parameter 2 combined future-field error to **1.029 K**, but Parameter 1 increased to **0.669 K**. The micro screen reduced late HTF to **0.443 K** for the tiny candidate, while Parameter 1 combined future-field error still increased to **0.666 K** and the late-SMA gate was not preserved.

全材料 cooling stage 筛选中，平衡候选的后段 HTF 误差从状态保护对照的 **0.452 K** 降至 **0.438 K**，但 Parameter 1 合并后续场误差从 **0.661 K** 增至 **0.681 K**。Parameter 2-only 筛选把 Parameter 2 合并后续场误差降至 **1.029 K**，但 Parameter 1 升至 **0.669 K**。微量筛选中，tiny 候选后段 HTF 降至 **0.443 K**，但 Parameter 1 合并后续场仍升至 **0.666 K**，且后段 SMA 门未保持。

All three screens were replayed from their saved checkpoints with zero absolute score differences and zero solver calls. No candidate passed the joint state, entry, material and late-SMA gates, so none is promoted. The protected-state reference remains the public all-channel default, and these results are retained as a negative branch for the HTF propagation diagnosis.

三轮筛选均从保存的检查点精确回放，得分绝对差异为零，物理求解器调用为零。没有候选同时通过状态、入口、材料和后段 SMA 门禁，因此不晋级任何候选。状态保护参考继续作为公共全通道默认方案，这些结果作为 HTF 传播诊断的负面分支保留。

Evidence

- [Global cooling stage screen](../evidence/experiments/hro_temporal_htf_stage_profile_20261124/summary.json)
- [Parameter 2-only screen](../evidence/experiments/hro_temporal_htf_material_stage_profile_20261124/summary.json)
- [Micro-weight screen](../evidence/experiments/hro_temporal_htf_material_stage_micro_20261124/summary.json)
