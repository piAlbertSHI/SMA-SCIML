# SMA-SCIML
### Scientific machine learning for elastocaloric cooling
### 面向弹热制冷的科学机器学习

**Structured physical states · Recurrent latent memory · Continuous temperature fields**

[Architecture / 架构](docs/HRO_MODAL.md) · [Benchmarks / 基准](docs/HRO_MODAL.md#results--结果) · [Documentation / 文档](docs/README.md) · [Quickstart / 使用](docs/QUICKSTART.md)

SMA-SCIML studies the coupled mechanical, phase-transformation and thermal dynamics of pressure-driven shape-memory-alloy cooling. Its **Hierarchical Recurrent Operator (HRO)** combines spatial encoders, latent attention and persistent memory to predict physical states and temperature fields across repeated cycles.

SMA-SCIML 研究压力驱动形状记忆合金制冷中的力学、相变与传热耦合。**分层循环算子（Hierarchical Recurrent Operator，HRO）**融合空间编码、潜变量注意力和持续记忆，预测多循环物理状态与温度场。

![Autonomous thermal fields: coordinate and modal HRO / 坐标与模态 HRO 自主温度场预测](assets/hro_modal/multicycle_comparison.gif)

*Autonomous three-cycle forecasts from the same initial conditions and controls. Coordinate HRO is compared with modal HRO trained through joint trajectories and a dedicated decoder phase. Temperature and error scales are shared; the first preset case and seed are shown, without smoothing or best-checkpoint selection.*

*模型从相同初态与控制条件自主预测三循环，比较坐标 HRO 与经过轨迹联合训练、解码器专项训练的模态 HRO。共用温度及误差色标，固定展示首个预设工况与种子，不平滑预测，也不挑选最优检查点。*

## Architecture / 模型架构

![Hierarchical Recurrent Operator architecture / 分层循环算子架构](assets/hro_modal/architecture.png)

**3.11M trainable parameters · 515 physical-state variables · 256 recurrent-memory variables · SMA and fluid temperature fields**

**311 万可训练参数 · 515 维物理状态 · 256 维循环记忆 · SMA 与流体双温度场**

| Component / 模块 | Structure / 结构 | Role / 作用 |
|---|---|---|
| Spatial encoders / 空间编码器 | Separate radial and axial residual CNNs; width 128, dilations 1/2/4 | Preserve displacement, phase and transport neighborhoods / 保留位移、相变与输运的空间邻域 |
| Latent attention / 潜变量注意力 | 152 spatial tokens → 16 latent tokens; three Transformer blocks, eight heads | Fuse mechanical and thermal representations / 融合力学与热学表示 |
| Recurrent dynamics / 循环动力学 | GRU256; five FiLM-conditioned transition heads; frozen affine prior | Carry state and memory across stages and restarts / 跨阶段和重启传递状态与记忆 |
| Modal decoder / 模态解码器 | Time-query attention → two sets of 24 spatial coefficients; exact stage-entry temperatures | Predict continuous fields with explicit spatial structure / 以显式空间结构预测连续温度场 |
| Two-phase training / 双阶段训练 | 200 joint updates + 320 cached decoder updates; all 101 spatial points | Learn complete trajectories, then refine fields with the state backbone frozen / 训练完整轨迹，再冻结状态主干精炼温度场 |

The model uses its own predicted states during autonomous rollout. Training spans two cycles; evaluation extends to three. The modal decoder shares latent memory with the state predictor, while decoded fields do not directly update the explicit state. It has **3,111,771 trainable parameters**.

自主推进使用模型自身的预测状态；训练覆盖两循环，评价延伸至三循环。模态解码器与状态预测器共享潜变量记忆，解码温度场不直接回写显式状态。模型包含 **3,111,771 个可训练参数**。
[Equations, dimensions and training settings / 公式、维度与训练设置](docs/HRO_MODAL.md) · [Research design and literature / 研究设计与论文对照](docs/HRO_RESEARCH_DESIGN.md) · [Editable architecture figure / 可编辑架构图](assets/hro_modal/architecture.svg)

## HRO-General cross-PDE operator research / HRO-General 跨 PDE 算子研究

The SMA cooling system is the principal application, while **HRO-General** tests
the operator design across equations, geometries and discretizations. Its
public architecture is a weighted point/mesh encoder, latent tokens with
recurrent updates, continuous coordinate queries and a local query path that
can use the raw field around each query. Every comparator runs on every task
under the same split, visible inputs and update budget.

弹热制冷是主要应用场景，**HRO-General** 用不同方程、几何和离散方式检验算子结构。
公开架构包括加权点／网格编码器、带循环更新的潜变量、连续坐标查询，以及可读取查询点
邻域原始场的局部查询路径。每个对照模型都在每项任务上使用相同划分、可见输入和更新预算。

The matched screen reports held-out relative L2 (**lower is better**) for
HRO-General with local query fusion, FNO, DeepONet and a graph operator:

| PDEBench condition | HRO-General | FNO | DeepONet | Graph operator |
|---|---:|---:|---:|---:|
| 1D diffusion-sorption | 0.02943 | **0.01832** | 0.07756 | 0.06130 |
| 2D Darcy flow, β = 1.0 | 0.33439 | **0.22963** | 0.42614 | 0.54644 |
| 2D shallow water | 0.05303 | **0.01885** | 0.08515 | 0.06396 |
| Darcy sampling-transfer view | 0.31455 | **0.20401** | 0.42355 | 0.56733 |

The current HRO-General improvement is strongest in sampling transfer: adding
raw local-field fusion reduces the Darcy sampling view to **0.21733**, and a
16-neighbor stencil with 256 input samples and 1024 query points gives **0.20966**.
These results show a geometry-aware path that is competitive with the tested
point-set baselines; FNO remains stronger on the completed rule-grid screens.
They are bounded research results, not a claim of universal operator superiority.

当前 HRO-General 的优势主要出现在采样迁移：加入查询邻域原始场后，Darcy 采样视图的相对
L2 降至 **0.21733**；使用 16 邻点、256 个输入样本和 1024 个查询点时为 **0.20966**。
这些结果说明了具备几何感知能力的改进路径，并在测试的点集基线上保持竞争力；在已完成的规则网格
筛选中 FNO 仍然更强。这里展示的是受控研究结果，不声称算子在所有任务上都优于现有方法。

[Architecture and protocol / 架构与协议](docs/HRO_GENERAL_OPERATOR_ONE_PAGE_20261204.md) ·
[Matched screen and ablations / 匹配筛选与消融](docs/HRO_GENERAL_ARCHITECTURE_SCREEN_20261205.md) ·
[Cross-PDE pilot reports / 跨 PDE 试验报告](docs/HRO_GENERAL_OPERATOR_DIFF_SORP_PILOT_20261204.md)

## Multi-cycle benchmark / 多循环基准

The historical multi-cycle dataset contains **eight two-cycle training cases and four test cases**, including two three-cycle cases. The table reports cycle-3/cooling stage RMSE: pooled over those two cases per seed, then **mean ± sample SD across three seeds**. Field RMSE excludes the initial frame.

历史多循环数据集包含 **八个两循环训练工况和四个测试工况**，其中两个为三循环工况。下表为第三循环·冷却阶段 RMSE：每个种子汇总两个工况，再计算**三种子的均值 ± 样本标准差**。场误差排除初始帧。

| Method / 方法 | SMA state / 状态 K | SMA field / 场 K | Fluid field / 流体场 K |
|---|---:|---:|---:|
| Residual cascade · one-step training / 残差级联·单步训练 | 1.543 ± 0.116 | 2.076 ± 0.032 | 0.989 ± 0.252 |
| Residual cascade · one-step fine-tuning / 残差级联·单步微调 | 1.516 ± 0.097 | 2.060 ± 0.050 | 0.984 ± 0.251 |
| Residual cascade · multi-step fine-tuning / 残差级联·多步微调 | 1.533 ± 0.113 | 2.069 ± 0.048 | 0.985 ± 0.249 |
| HRO · coordinate decoder / 坐标解码 | 1.120 ± 0.061 | 1.600 ± 0.118 | 0.775 ± 0.020 |
| **HRO · modal decoder, two-phase training / 模态解码、双阶段训练** | **1.040 ± 0.068** | **1.627 ± 0.148** | **0.619 ± 0.112** |
| Affine state baseline / 仿射状态基线 | 1.176 | — | — |

Compared with coordinate HRO, modal HRO reduces third-cycle SMA-state error by **7.2%** and fluid-field error by **20.1%**; SMA-field error increases **1.7%**. Across all four test cases and exchange stages, SMA/fluid field RMSE decreases **18.6% / 36.4%**, with substantially lower spatial-gradient error. Improvements vary by case. Training budgets and spatial supervision differ; this is a system comparison on an already examined historical test set, not independent confirmatory evidence.

相比坐标 HRO，模态 HRO 将第三循环 SMA 状态误差降低 **7.2%**、流体场误差降低 **20.1%**，SMA 场误差增加 **1.7%**。汇总全部四个测试工况及换热阶段，SMA／流体场 RMSE 下降 **18.6%／36.4%**，空间梯度误差显著减小。不同工况改善程度不同，训练预算及空间监督也存在差异；这是在已分析历史测试集上的系统对照，并非独立确证证据。

[Per-case results, diagnostics and protocol / 逐工况结果、诊断与协议](docs/HRO_MODAL.md) · [Residual-cascade comparison / 残差级联对照](docs/MULTICYCLE_BENCHMARK.md)

## Long-horizon model projection / 长循环模型推演

The HRO checkpoints were rolled forward for **30 and 100 cycles** on the eight existing historical training-role cases. The projection is fully autonomous after the declared initial state and controls: no future observations, retraining or physical solver calls were used. The three-seed mean recurrent-memory norm is **10.57** at cycle 30 and **11.93** at cycle 100; all members remain finite and the phase state remains within **[0, 1]**. These trajectories demonstrate the execution envelope of the learned recurrent operator. Physical labels in the archive stop at cycle 3, so cycles 4–100 are model-only projections rather than accuracy validation.

HRO 检查点在现有 8 个历史训练工况上自主推进到 **30 循环和 100 循环**。除声明的初始状态与控制量外，推演没有使用未来观测、重新训练或物理求解器。三种子平均循环记忆范数在第 30 循环为 **10.57**，第 100 循环为 **11.93**；所有成员保持有限，相分数保持在 **[0, 1]**。这些轨迹用于展示学习型循环算子的执行范围。归档物理标签只到第三循环，因此第 4–100 循环属于模型推演，不是精度验证。

![HRO 30/100-cycle projection metrics / HRO 30/100 循环推演指标](assets/hro_long_horizon/hro_long_horizon_projection.png)

![HRO cooling-stage field snapshots at cycles 1, 3, 12, 30 and 100 / HRO 第 1、3、12、30、100 循环的冷却阶段场快照](assets/hro_long_horizon/hro_long_horizon_field_atlas.png)

[Long-horizon protocol and evidence / 长循环协议与证据](docs/HRO_LONG_HORIZON_SHOWCASE_20261203.md)

## Field demonstrations / 场演示

<details>
<summary><strong>Space–time fields for both three-cycle cases / 两个三循环工况的时空场</strong></summary>

![Configuration A: numerical reference, coordinate HRO, modal HRO and absolute errors / 配置 A 对照](assets/hro_modal/field_atlas_1.png)

![Configuration B: numerical reference, coordinate HRO, modal HRO and absolute errors / 配置 B 对照](assets/hro_modal/field_atlas_2.png)

Each band represents local time within one exchange stage; mechanical-stage durations are omitted. These are one-dimensional space × time fields, not two-dimensional plate measurements.

每条带对应单个换热阶段的局部时间，不包含力学阶段时长。图中为一维空间 × 时间场，并非二维板面测量。

</details>

[Coordinate-HRO field explorer / 坐标 HRO 场浏览器](assets/showcase/explorer.html) — download the repository and open the HTML locally to inspect the coordinate-decoder reference. The animation and atlases above compare it with modal HRO. / 下载仓库后在本地打开 HTML，可查看坐标解码基线；上方动画和时空图给出与模态 HRO 的对照。

## Research diagnostics / 研究诊断

![Late-time objective trade-off by material and field channel / 按材料与场通道展示的后期目标取舍](assets/research_v1/hro_temporal_profile_failure_attribution.png)

The late-time diagnostic separates SMA and HTF error by parameter set, normalized time and normalized radius. Global late-time weighting improves the late SMA profile while increasing the early HTF error and the Parameter 1 future-field error. A staged objective delays the SMA emphasis until the final part of training and keeps state regression within the 5% safety limit. Its entry-field regression still fails the strict promotion gate, so the protected-state recipe remains the current public baseline. The full replay and decision boundary are documented in [HRO temporal profile results](docs/HRO_TEMPORAL_PROFILE_RESULTS.md).

后期时间诊断按参数集、归一化时间和归一化半径拆分 SMA 与 HTF 误差。全局后期加权改善了 SMA 后段剖面，同时增加了 HTF 早期误差和 Parameter 1 后续场误差。分阶段目标把 SMA 强调延迟到训练后段，并将状态退步控制在 5% 安全范围内，但入口场仍未通过严格晋级门，因此当前公共基线继续使用状态保护方案。完整回放和决策边界见 [HRO 后期时间剖面结果](docs/HRO_TEMPORAL_PROFILE_RESULTS.md)。

The matched HTF refinement audit shows that a localized early-outer objective
reduces its target window while degrading the middle-time and entry windows.
The branch remains a diagnostic checkpoint. A fitting-split gradient audit
finds the all-radius mid-time HTF objective aligned with the complete future
HTF objective across all three seeds, while its entry alignment is mixed. The
next refinement protocol therefore protects the joint and entry objectives and
keeps per-material and per-seed gates. See [HTF gradient localization](docs/HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md)
and [mid-time proxy audit](docs/HRO_HTF_MID_PROXY_GRADIENT.md).

匹配 HTF 优化审计显示，局部早段外侧目标虽然降低了目标窗口误差，却使中段和入口
窗口退步，因此继续作为诊断检查点保存。拟合集梯度审计显示，全半径中段 HTF 目标在
三个种子上都与完整 future HTF 目标对齐，而与入口目标的方向存在混合。下一轮优化协
议会保护联合目标和入口目标，并保留逐材料、逐种子门禁。详见[HTF 梯度定位](docs/HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md)
和[中段代理审计](docs/HRO_HTF_MID_PROXY_GRADIENT.md)。

![HTF objective trade-off map / HTF 目标取舍图](assets/research_v1/hro_htf_gradient_tradeoff_heatmap.png)

The heatmap summarizes the local objective geometry used to design the next screen. Deep blue cells identify opposing descent directions, while the red mid-time/future cell shows the aligned proxy used for the proposed refinement.

该热图汇总下一轮筛选所依据的局部目标几何关系。深蓝色表示下降方向相反，红色的中段／future 单元表示拟议优化所采用的对齐代理目标。

![Ensemble coverage by normalized time and radius / 按归一化时间与半径展示的集成覆盖率](assets/research_v1/wp6_hro_uncertainty_profile.png)

The uncertainty profile identifies Parameter 2 entry and outer-radius coverage as the main calibration targets. Coverage remains descriptive, and engineering acceptance stays closed until independent calibration, energy closure and unseen-domain validation are available. The boundary is recorded in [WP6 risk acceptance audit](docs/WP6_RISK_ACCEPTANCE_AUDIT.md).

不确定性剖面将 Parameter 2 入口和外侧径向带确定为主要校准目标。当前覆盖率仍属于描述性证据，在独立校准、能量闭合和未见域验证完成前，工程接受门继续关闭。边界记录在 [WP6 风险接受审计](docs/WP6_RISK_ACCEPTANCE_AUDIT.md)。

### Parameter-labeled cooling stage SMA refinement / 参数命名的冷却阶段 SMA 优化

The low-cost HRO refinement adds zero-initialized, parameter-specific cooling stage
SMA readout adapters. The state transition, recurrent memory, HTF decoder and
heat-rejection stage decoder stay shared. A late-target plus early/mid source-distillation
loss preserves the entry frame and non-target outputs. With three seeds and
120 updates per branch, the selected scale-0.10 candidate reduced Parameter 1
late cooling stage SMA RMSE from **0.5325 K to 0.4238 K (20.4%)**. Parameter 2 was
then screened under the same protocol, and the two selected experts were
assembled into the joint readout shown below.

最新低成本 HRO 优化增加了零初始化、参数专属的冷却阶段 SMA 读出适配器。状态转移、循环记忆、HTF 解码器和放热阶段解码器保持共享；“后段目标 + 早中段源模型蒸馏”损失保持入口帧和非目标输出。三种子、每支 120 次更新下，强度 0.10 候选使 Parameter 1 冷却阶段 SMA 后段 RMSE 从 **0.5325 K 降至 0.4238 K（20.4%）**。随后按相同协议筛选 Parameter 2，并将两个选定专家合并为下方的联合读出。

![Parameter 1 cooling stage SMA error map / Parameter 1 冷却阶段 SMA 误差图](assets/research_v1/parameter1_cooling_stage_sma_adapter_error_map.png)

The same frozen-adapter protocol was applied to **Parameter 2**. The selected
scale-0.10 branch reduced late cooling stage SMA RMSE from **1.3922 K to 0.8630 K
(38.0%)** and reduced the Parameter 2 future-field RMSE by **5.3%**. Parameter
1, HTF, state and entry outputs remained unchanged to replay precision. Both
parameter-specific screens used three seeds, 120 updates per branch and zero
physical-solver calls. See the [Parameter 2 evidence summary](evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json).

同一冻结适配器协议随后用于 **Parameter 2**。强度 0.10 分支将冷却阶段 SMA 后段 RMSE 从 **1.3922 K 降至 0.8630 K（38.0%）**，并使 Parameter 2 future 场 RMSE 降低 **5.3%**。Parameter 1、HTF、状态和入口输出在精确回放精度内保持不变。两组参数筛选均使用三种子、每支 120 次更新和 0 次物理求解器调用。详见[Parameter 2 证据摘要](evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json)。

![Parameter 2 cooling stage SMA error map / Parameter 2 冷却阶段 SMA 误差图](assets/research_v1/parameter2_cooling_stage_sma_adapter_error_map.png)

The two selected parameter-specific SMA experts were assembled into one joint
HRO checkpoint per seed.  The merge keeps the state transition, recurrent
memory, HTF decoder and heat-rejection stage decoder shared, while retaining one trained
cooling stage SMA readout for each public parameter label.  Against the shared
composite baseline, late cooling stage SMA RMSE falls from **0.5325 K to 0.4238 K
(20.4%)** for Parameter 1 and from **1.3922 K to 0.8630 K (38.0%)** for
Parameter 2.  Both gains hold for all three seeds.  HTF, state and entry
outputs match their source candidates to replay precision, with zero new
training and zero physical-solver calls.  The [joint evidence summary](evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)
and [bilingual method report](docs/HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)
record the merge rule and verification gates.

两个参数集的 SMA 专属专家头随后合并为每个种子一个联合 HRO 检查点。状态转移、循环记忆、HTF 解码器和放热阶段解码器保持共享，同时为每个对外参数标签保留一个已训练的冷却阶段 SMA 读出头。相对共享复合基线，Parameter 1 冷却阶段 SMA 后段 RMSE 从 **0.5325 K 降至 0.4238 K（20.4%）**，Parameter 2 从 **1.3922 K 降至 0.8630 K（38.0%）**，三个种子均得到改善。HTF、状态和入口输出与各自源候选在回放精度内一致，没有新的训练和物理求解器调用。详见[联合证据摘要](evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)和[双语方法报告](docs/HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)。

![Joint Parameter 1/Parameter 2 cooling stage SMA improvement / Parameter 1/Parameter 2 联合冷却阶段 SMA 改善](assets/research_v1/parameter_joint_cooling_stage_sma_adapter_error_map.png)

As a post-selection historical audit, the joint readout was replayed on the
two archived three-cycle test cases.  Mean Cycle 3 · Cooling stage SMA field RMSE decreased by
**2.3%** for Parameter 1 and **5.9%** for Parameter 2, while Cycle 3 · Cooling stage HTF field
RMSE stayed unchanged to numerical precision.  The seed direction is not
uniform, so this result is reported as a diagnostic and does not close the
independent-material or long-horizon validation gates.  The [three-cycle audit](evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)
contains the per-seed values and replay checks.

作为选择后的历史回放，联合读出在归档的两个三循环测试工况上进行了核验。Cycle 3 · Cooling stage SMA 场 RMSE 的三种子均值中，Parameter 1 下降 **2.3%**，Parameter 2 下降 **5.9%**，Cycle 3 · Cooling stage HTF 场 RMSE 在数值精度内保持不变。逐种子变化方向并不完全一致，因此该结果作为诊断报告，不能替代独立材料和长时验证。详见[三循环审计](evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)。

![Joint Parameter 1/Parameter 2 Cycle 3 cooling-stage error map / Parameter 1/Parameter 2 第三循环·冷却阶段误差图](assets/research_v1/parameter_joint_three_cycle_error_map.png)

The time-gated HTF residual branch completed a matched three-seed confirmation.
On the fixed internal validation split, combined future-field RMSE improved from
**0.6936 K** to **0.6887 K**. The held-out Cycle 3 · Cooling stage replay improved HTF field RMSE
by **0.76%**, while SMA field RMSE increased by **0.87%**. This branch remains
an HTF propagation study and the state-priority HRO remains the public default.
See the [confirmation report](docs/HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md)
and [replay evidence](evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1/summary.json).

时间门控 HTF 残差分支已完成同预算三种子确认。在固定内部验证划分上，合并后续场 RMSE 从 **0.6936 K**
降至 **0.6887 K**。留出第三循环·冷却阶段回放中，HTF 场 RMSE 改善 **0.76%**，SMA 场 RMSE
退步 **0.87%**。该分支保留为 HTF 传播研究，状态优先 HRO 继续作为公共默认方案。详见[确认报告](docs/HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md)和[回放证据](evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1/summary.json)。

A follow-up radial-window screen focused on the Parameter 1 late cooling stage SMA
region.  It lowered the internal proxy by **11.7%** and **17.4%** for the two
tested strengths, but both candidates failed the seed-wise entry and
cross-parameter protection gates.  The candidates were retained as negative
controls and were not merged into the joint checkpoint.  The [bilingual
screen report](docs/HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)
documents the decision.

后续径向窗口筛选聚焦 Parameter 1 冷却阶段 SMA 后段区域。两个测试强度使内部代理误差分别
下降 **11.7%** 和 **17.4%**，但都未通过逐种子入口保护和跨参数集保护门，因此保留为负面
对照，没有合并到联合检查点。[双语筛选报告](docs/HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)
记录了完整决策。

![Manufactured-equation inverse sensitivity / 制造方程逆问题敏感性](assets/research_v1/wp5_inverse_sensitivity.png)

The inverse-learning branch includes a controlled study of observation geometry and noise sensitivity. Interior observations yield the lowest reconstructed-field error in the current manufactured-equation screen, while near-boundary observations remain the most sensitive design. This module supports observation planning and identifiability analysis before material-specific calibration.

逆问题分支包含观测几何与噪声敏感性的受控分析。在当前制造方程筛选中，内部观测得到最低重建场误差，近边界观测对设计位置最敏感。该模块用于材料特定校准前的观测规划与可辨识性分析。

## Research scope / 研究范围

The project also provides performance surrogates, DeepONet/Fourier/POD comparisons, inverse PINNs, conformal uncertainty calibration and offline acquisition/design studies. On a **separate archived 63-case single-cycle dataset**, the performance ensemble reduces the historical COP prediction RMSE from **0.0627 to 0.0192** relative to Ridge. The reconciled snapshot contains 54 physics-valid and 9 invalid cases, including one invalid test case, so this number is a descriptive archive benchmark rather than the current valid-only reliability claim. A later 29-case train-role OOF audit reports direct COP RMSE of **0.0500** for the all-row policy and **0.1053** for the valid-only policy across three seeds; replacing direct COP by predicted $Q_{cool}/W_{total,COP}$ worsened both policies. A directional-memory interface reduces cooling stage SMA-field RMSE from **1.6966 to 0.5927 K** in a fixed-checkpoint cascade comparison.

项目还包含性能代理、DeepONet/Fourier/POD 对照、逆问题 PINN、保形不确定性校准及离线选样/设计研究。在**独立归档的 63 工况单循环数据集**中，性能集成相对 Ridge 将历史 COP 预测 RMSE 从 **0.0627 降至 0.0192**。对账快照包含 54 个 physics-valid 工况和 9 个无效工况，其中测试角色含 1 个无效工况，因此该数字是描述性归档基准，不是当前有效性主结论。后续训练角色内 29 个有效 OOF 工况审计显示，三个种子下全记录策略直接 COP RMSE 为 **0.0500**，仅有效记录策略为 **0.1053**；用预测的 $Q_{cool}/W_{total,COP}$ 替代直接 COP 输出会使两种策略都退步。固定检查点级联对照中，方向记忆接口将冷却阶段 SMA 场误差从 **1.6966 降至 0.5927 K**。

Matched-budget ablations, stage-consistent state/field coupling, uncertainty under extrapolation and energy accounting define the research directions. 

匹配预算的消融、符合阶段语义的状态／场耦合、外推不确定性及能量核算构成后续研究方向。
[Research overview / 研究概览](docs/SHOWCASE.md) · [Result gallery / 结果图集](docs/RESULTS_GALLERY.md) · [Data card / 数据说明](docs/DATA_CARD.md)

## Quickstart / 快速开始

Python 3.12 · PyTorch · CPU. The curated release contains source code, provenance metadata, aggregate results and pre-rendered demonstrations. Raw numerical arrays and trained checkpoints are not included, so training and exact model replay require a matching data/checkpoint bundle.

精简分发包包含源代码、来源元数据、汇总结果和预渲染演示；不包含原始数值数组及训练权重。因此，训练和精确模型回放需要匹配的数据与检查点包。

```bash
git clone https://github.com/piAlbertSHI/SMA-SCIML.git
cd SMA-SCIML
python -m pip install -r requirements.txt
python -m examples.validate_bundle
```

[Open the offline field explorer](assets/showcase/explorer.html) in a browser to inspect the stored predictions, or view the three-cycle animation above. The model reports document the training and replay protocols; those commands need the separately archived numerical arrays and checkpoints.

[在浏览器中打开离线场浏览器](assets/showcase/explorer.html)，查看保存的预测结果，或观看上方三循环动画。模型报告记录了训练与回放协议；执行这些命令需要另行取得归档数值数组和检查点。

[Training and inference guide / 训练与推理指南](docs/QUICKSTART.md) · [Model catalogue / 模型目录](docs/MODELS.md) · [Contribution guidelines / 开发规范](CONTRIBUTING.md)

**Availability / 获取与许可:** this repository is publicly visible as a research and engineering showcase. Code, derived data and figures remain subject to the repository's distribution policy; public visibility does not by itself grant unrestricted data redistribution rights. / 本仓库公开展示科研与工程成果。代码、派生数据和图像仍受仓库分发规范约束；公开可见不等于授予不受限制的数据再分发权。[Distribution policy / 分发规范](docs/PUBLIC_RELEASE_CHECKLIST.md)
