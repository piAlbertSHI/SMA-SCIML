# Repository and evidence guide / 仓库与证据说明

SMA-SCIML is a public research and engineering repository for scientific machine learning in elastocaloric cooling. It combines Python/PyTorch implementations, model and data documentation, selected evidence summaries, and browser-ready field demonstrations.

SMA-SCIML 是面向弹热制冷科学机器学习的公开研究与工程仓库，包含 Python/PyTorch 实现、模型与数据说明、精选证据摘要，以及可在浏览器中查看的温度场演示。

## What the repository demonstrates / 仓库展示内容

### Hierarchical Recurrent Operator / 分层循环算子

The HRO couples a 515-variable physical state with 256 recurrent-memory variables. Its 3.11-million-parameter network uses separate radial and axial residual encoders, latent attention, recurrent transition heads, and a modal temperature-field decoder. Public-facing material identifiers are **Parameter 1** and **Parameter 2**.

HRO 将 515 维物理状态与 256 维循环记忆相结合。该网络有 311 万个参数，采用独立的径向和轴向残差编码器、潜变量注意力、循环转移头及模态温度场解码器。对外材料标识统一使用 **Parameter 1** 和 **Parameter 2**。

On the archived three-cycle cohort, the modal HRO reports third-cycle state RMSE of **1.040 K**, SMA-field RMSE of **1.627 K**, and fluid-field RMSE of **0.619 K**. The cohort is small and is not independent confirmation.

在归档的三循环队列中，模态 HRO 的第三循环状态、SMA 场和流体场 RMSE 分别为 **1.040 K、1.627 K 和 0.619 K**。该队列规模有限，不能视为独立确证。

### Space–time operator comparison / 时空算子对照

The fixed six-fold comparison uses 37 training-role conditions and identical fold assignments:

固定的六折对照使用 37 个训练角色工况，并采用相同的折分配：

| Method / 方法 | Full-field RMSE / 全场 RMSE |
|---|---:|
| Fourier-feature operator / Fourier 特征算子 | **0.457 ± 0.011 K** |
| Dense field MLP / 稠密场 MLP | **0.478 ± 0.008 K** |
| DeepONet | **0.708 ± 0.050 K** |
| Matched FNO2D | **0.684 ± 0.077 K** |
| POD/Ridge | **1.153 K** |

The comparison is an internal training-role benchmark. It does not establish transfer to unseen material parameters; only six Parameter 2 cases occur in this cohort. See the [operator benchmark report](WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md) and [matched FNO2D report](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md).

该对照属于训练角色内基准，不能证明对未见参数组的迁移能力；该队列仅包含 6 个 Parameter 2 工况。详见[算子基准报告](WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md)和[FNO2D 匹配对照报告](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md)。

### Autonomous long-horizon demonstration / 自主长循环演示

The long-horizon visualization shows cycles 1, 3, 12, 30, and 100. Physical reference labels are available only through cycle 3. Cycles 4–100 are model-only projections that demonstrate autonomous execution and numerical stability; they are not accuracy validation.

长循环可视化展示第 1、3、12、30 和 100 循环。物理参考标签仅覆盖前三个循环。第 4–100 循环为模型自主推演，用于展示自主运行和数值稳定性，不代表精度验证。

## Evidence boundaries / 证据边界

- Current material evidence covers Parameter 1 and Parameter 2; independent material, mesh, geometry, and thickness-ratio transfer remain open.
- The field model does not claim autonomous field-to-COP/SCP prediction. Signed energy closure and semantic ownership of port quantities remain incomplete.
- Failure labels are not yet bound to the current scalar and HRO case identifiers.
- Uncertainty and acceptance results are descriptive until independent calibration and frozen-solver replay are available.
- The offline field explorer has automated interaction checks; browser rendering and interaction acceptance remain to be completed.

- 当前材料证据仅覆盖 Parameter 1 和 Parameter 2；独立材料、网格、几何及厚径比迁移仍待验证。
- 场模型不宣称能够自主完成场到 COP/SCP 的预测；有符号能量闭合及端口量语义归属尚未补齐。
- 失败标签尚未与当前标量模型和 HRO 工况标识绑定。
- 不确定性与接受预测结果仍属描述性证据，后续需要独立校准和冻结求解器回验。
- 离线温度场浏览器已通过自动交互检查；真实浏览器渲染与交互验收仍待完成。

## Data and software / 数据与软件

The curated GitHub distribution contains source code, provenance metadata, selected aggregate evidence, and pre-rendered demonstrations. Raw numerical simulation arrays and trained `.pt` checkpoints are excluded. Retraining and exact checkpoint replay therefore require a separately authorized, hash-matched research bundle. Distribution remains subject to data, figure, and software ownership and licensing; public access alone does not grant redistribution rights.

GitHub 精选分发包包含源代码、来源元数据、精选汇总证据及预渲染演示，不包含原始数值仿真数组和训练得到的 `.pt` 检查点。因此，重新训练和精确检查点回放需要另行取得经过授权且哈希匹配的研究数据包。分发仍受数据、图像和软件权属及许可约束；公开访问本身不构成再分发授权。

The [quickstart](QUICKSTART.md), [data card](DATA_CARD.md), [model catalogue](MODELS.md), [research overview](SHOWCASE.md), and [release policy](PUBLIC_RELEASE_CHECKLIST.md) describe the implementation and its intended scope.

[快速开始](QUICKSTART.md)、[数据说明](DATA_CARD.md)、[模型目录](MODELS.md)、[研究概览](SHOWCASE.md)和[发布规范](PUBLIC_RELEASE_CHECKLIST.md)介绍实现及其适用范围。
