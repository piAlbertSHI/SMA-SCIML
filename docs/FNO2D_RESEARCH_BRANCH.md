# Two-dimensional space-time FNO branch / 二维时空 FNO 分支

The repository now contains a separate regular-grid two-dimensional Fourier neural operator prototype. It operates on a local-time × spatial grid and predicts the two temperature channels used by the field demonstrations.

仓库新增独立的规则网格二维 Fourier 神经算子原型。它在局部时间 × 空间网格上运行，预测场演示使用的两类温度通道。

## Architecture / 架构

`SpaceTimeFNO2d` uses the following structure.

`[initial SMA/HTF entry field, time coordinate, space coordinate] → 1×1 lift → 3 spectral residual blocks → 1×1 projection → time-gated field correction`

`[初始 SMA/HTF 入口场、时间坐标、空间坐标] → 1×1 升维 → 3 个频谱残差块 → 1×1 投影 → 时间门控场修正`

Each spectral block keeps low temporal and spatial Fourier modes, includes separate positive and negative temporal frequencies, and adds a local `1×1` residual path. A nine-dimensional condition vector is projected into the hidden width. The output at local time zero is exactly the supplied entry field.

每个频谱块保留低频时间和空间模态，使用正负时间频率的独立参数，并加入局部 `1×1` 残差路径。9 维条件向量投影到隐藏宽度。局部时间为零时，输出严格等于给定入口场。

The prototype requires uniform time and spatial grids. It is a research branch for regular-grid operator comparison. The validated HRO remains the project default.

该原型要求均匀时间和空间网格，用于规则网格算子对照。已验证的 HRO 继续作为项目默认模型。

## Verification / 验证

The deterministic architecture check reports shape, parameter count and exact-entry error in [summary.json](../evidence/local_studies/fno2d_prototype_20261124/summary.json). The check uses random tensors, performs no training and calls no physical solver.

确定性架构检查在 [summary.json](../evidence/local_studies/fno2d_prototype_20261124/summary.json) 中记录输出形状、参数量和入口误差。检查使用随机张量，不训练模型，也不调用物理求解器。

```bash
python -m examples.verify_fno2d_prototype \
  --output evidence/local_studies/fno2d_prototype_20261124
```

The branch still requires a case-level training protocol, held-out field evaluation, material and grid transfer tests, and a comparison with POD/Ridge, DeepONet and the current spatial Fourier baseline before any accuracy claim.

该分支仍需工况级训练协议、留出场评价、材料与网格迁移测试，以及与 POD/Ridge、DeepONet 和现有空间 Fourier 基线的对照，之后才可形成精度结论。
