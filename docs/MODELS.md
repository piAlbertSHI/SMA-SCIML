# Model catalogue / 模型目录

**HRO with error-scaled thermal response / 误差收缩热响应 HRO.** A stage-specific spatial readout and a fluid-conditioned temperature-mean correction extend the frozen modal backbone. The correction uses one shared positive response rate and 50 empirical error-scale values per checkpoint. Overall SMA field RMSE is **0.857 K** on the four historical development cases. [Architecture and evidence](HRO_ERROR_SCALED_RESPONSE.md) · [Checkpoints](../checkpoints/hro_recommended.json)

该配置在冻结模态主干上增加分阶段空间读出和流体驱动的均温修正。每个检查点拟合一个共享正速率，并估计 50 个经验误差尺度。四个历史开发工况的总体 SMA 场 RMSE 为 **0.857 K**。

**[Modal HRO / 模态 HRO](HRO_MODAL.md):** 3,111,771 parameters; time-query attention, 24 spatial modes per field, dense spatial supervision and cached decoder refinement. Third-cycle SMA-state / SMA-field / fluid-field RMSE: **1.040 / 1.627 / 0.619 K**. See the linked report for per-case regressions and exploratory evaluation scope.

**模态 HRO** 包含 3,111,771 个参数，采用时间查询注意力、每场 24 个空间模态、全空间监督及缓存解码器专项训练。第三循环 SMA 状态／SMA 场／流体场 RMSE 为 **1.040／1.627／0.619 K**，逐工况退步及探索性评价边界见报告。

The coordinate-decoder reference is specified below. / 以下保留坐标解码参考方案。

The protected-state HRO continuation adds normalized state-block weights, late-transition weights and an explicit time-zero entry-field term. Its selected research checkpoint uses 51-point jittered queries, SMA/HTF field weights 1.0/1.5 and displacement/deflection weights 2.5. The internal confirmation report is in [HRO state–field balance](HRO_STATE_FIELD_BALANCE.md).

状态保护 HRO 支线增加归一化状态块权重、后期转移权重和显式 time-zero 入口场项。选定研究检查点使用 51 点抖动查询、SMA/HTF 场权重 1.0/1.5，以及位移/挠度权重 2.5。内部确认报告见[HRO 状态—场平衡](HRO_STATE_FIELD_BALANCE.md)。

**[Hierarchical Recurrent Operator (HRO) / 分层循环算子](HIERARCHICAL_OPERATOR.md):** **3,106,989 trainable parameters**, dual spatial CNNs, latent cross-attention, GRU memory, five FiLM transition heads and a joint coordinate field decoder. The [benchmark](MULTICYCLE_BENCHMARK.md) uses three seeds ×200 updates; third-cycle SMA state/field RMSE is **1.120/1.600 K**, with early-cycle and some state-component regressions. The tables below specify the reference models.

HRO 采用双路空间 CNN、潜变量交叉注意力、GRU 记忆、五个 FiLM 阶段头及联合坐标场解码，约 **311 万可训练参数**。固定训练配置为三种子各200次更新，第三循环 SMA 状态/场 RMSE 为 **1.120/1.600 K**；早期循环及部分状态量退步。下表继续保留已有参考模型记录。

**[Fluid-separated HRO ensemble / 流体分离 HRO 集成](HRO_FLUID_HEAD_ENSEMBLE.md):** the decoder keeps the shared SMA path and adds one fluid-temperature head. Three fixed-seed checkpoints are averaged at inference. On the sealed Cycle 3 · Cooling stage cohort, ensemble SMA/HTF field RMSE is **1.563/0.852 K**, compared with **1.609/0.873 K** for the protected-state control. It is retained as a research checkpoint and does not change the public benchmark default.

**[流体分离 HRO 集成](HRO_FLUID_HEAD_ENSEMBLE.md)：** 解码器保留共享 SMA 路径，并增加一个流体温度头。推理时对三个固定种子检查点取均值。在封存 Cycle 3 · Cooling stage 工况上，集成 SMA／HTF 场 RMSE 为 **1.563／0.852 K**，状态保护对照为 **1.609／0.873 K**。该配置作为研究检查点保留，不改变公共基准默认方案。

**Optional material-conditioned HRO / 可选材料条件 HRO：** the implementation adds a two-component material indicator through a learned FiLM projection while keeping the default checkpoint interface unchanged. The fixed 6/2 screen rejected the branch after **10.0%** maximum state regression and **2.5%** late-SMA regression. It remains an architecture experiment for future physically grounded material descriptors. [Material transfer audit](HRO_MATERIAL_TRANSFER_AUDIT.md)

**可选材料条件 HRO：** 实现通过学习型 FiLM 投影加入二维材料指示量，同时保持默认检查点接口不变。固定 6/2 筛选出现最大状态回归 **10.0%** 和后期 SMA 回归 **2.5%**，因此拒绝该分支。它作为后续物理材料描述符研究的架构实验保留。[材料迁移审计](HRO_MATERIAL_TRANSFER_AUDIT.md)

零初始化、0.25 幅度的材料残差适配器将最大状态回归降至 **4.65%**，但入口、材料未来场和后期 SMA 门仍失败，继续作为负面架构证据保留。

`a→b` 表示全连接层维度，除注明外在 CPU float64 上训练。下面列的是实际已运行配置，不是拟议架构。

| 模型 | 输入与输出 | 架构 | 训练 |
|---|---|---|---|
| Performance MLP / 性能网络 | 7 个工况特征 → 5 性能标量 | 7→32 SiLU→32 SiLU→5，1,477 参数；ensemble=5 | 全批 AdamW lr=.002，wd=1e-4，300 更新，clip=10；3 seeds |
| Stage-state residual model / 阶段残差状态模型 | 414 状态+12 控制 → 活动增量 | 每接口独立 Ridge(alpha=1)+426→32→32→d，SiLU；d=204/313/313/160 | 300 全批更新，AdamW .002/1e-4，clip10；残差 RMS≤1e-10 时取消该通道神经修正 |
| DeepONet | 221 branch + (q,t) → SMA/HTF 温度 | branch 204/9/8 各经32→32→32，Tanh；拼接96→48；trunk2→32→32→48；每场latent24；20,898参数 | 400 AdamW更新，lr=.002，wd=1e-5；batch16阶段×6时刻×51位置 |
| Fourier | 两入口场+位置+时间、221全局条件 → 两场 | lift4→12；两层spectral+local，8低频模式；GELU；投影12→16→2；7,886参数 | 与DeepONet同监督/预算；只沿空间FFT，不是二维时空FNO |
| SpaceTimeFNO2d | 入口 SMA/HTF 场 + 均匀时间/空间坐标 + 条件 → 两场 | 1×1 lift；3 个二维频谱残差块；时间正负频率、局部1×1支路；硬入口门控；9 维架构检查为 93,618 参数；加 2 个阶段指示量后为 11 维、93,650 参数 | 11 维入口观测拟合：3 seeds ×150 updates，RMSE 3.892±0.414 K；按工况四折筛选：8 工况、3 seeds、RMSE 3.518±0.271 K；同折 POD/Ridge 1.685 K，均未晋级 |
| Dense field MLP / 稠密场 MLP | 11 个控制量 + 202 个入口场值 → 50×101×2 残差场 | `213→128→128→10,100`；GELU；固定网格输出；共享时间门精确保留入口；1,346,804 参数 | 四折完整工况筛选；3 seeds ×150 updates；CPU float64；全场 RMSE `0.840±0.019 K`；未晋级 |
| DeepONet (case-grouped screen) / DeepONet（工况分组筛选） | 同上；分支输入 + `(t,r)` 坐标 → 双通道残差场 | branch `213→128→128→128`；trunk `3→128→128→64`；每通道 64 维内积读出；85,696 参数 | 相同四折与训练预算；全场 RMSE `1.014±0.013 K`；入口精确保留 |
| Fourier-feature operator / Fourier 特征算子 | 同上；分支输入 + Fourier 编码时空坐标 → 双通道残差场 | branch `213→128→128→128`；23 维 Fourier trunk `23→128→128→64`；每通道 64 维内积读出；88,256 参数 | 相同四折与训练预算；全场 RMSE `0.867±0.021 K`；入口精确保留 |
| PathGraphSpaceTimeOperator | 入口 SMA/HTF 场 + 时间/径向坐标 + 条件 → 两场 | 路径图双向边；3 层度归一化消息传递；节点/邻居投影；时间门控残差；支持非均匀递增径向网格 | 3 seeds ×150 updates；同划分入口观测留出 RMSE 2.958±0.171 K；研究分支 |
| POD/Ridge | 相同 branch → 粗网格场系数 | 每场4个SVD模态，Ridge alpha1 | 相同26×51监督；固定基底，非神经网络 |
| PINN制造逆问题 | (x,t) → 温度，同时拟合a | 2→24 Tanh→24 Tanh→1 + log(a)，总698参数 | 12观测、128 Sobol配点；loss=10data+PDE；Adam1800 lr.003 + LBFGS≤150 |
| 局部逆ODE | t和已知HTF forcing → SMA温度/有效k | 1→24 Tanh→24 Tanh→1 + log(k)，总674参数 | 8观测、128等距配点；Adam1200 lr.003 + LBFGS≤100；loss=10data+ODE |
| UQ | 同7特征 → 6目标（增加Wtotal） | 5×[7→32 SiLU→32 SiLU→6]；每成员1,510参数 | 同训练数据，不bootstrap；300更新AdamW .002/1e-4；13例conformal校准 |
| 主动学习 | 已揭示标签 → 候选分数 | 每轮3个6输出MLP，200更新 | 12→17→22；random/uncertainty/composite×3seeds；最终22模型用于设计 |

DeepONet 的输出为 `T0_interp + s*(1-exp(-4*tau))*N`，严格承接入口初值。真实模型没有完整 PDE 残差，不能称为 PINN。输入221维=两场去均值202+均温2+heat-rejection stage+material2+控制5+side8。

场监督为26个时刻×51位置，评价为50×101原生导出网格；新坐标查询不等于已有新求解器网格真值。状态模型先给入口边界，再由场模型解码；方向记忆单向传递，不是全系统端到端可微耦合。

原参数设置及权重分别在 `evidence/archive/*/protocol.json`、`checkpoints/`；方法、参数与结果分别见本页、架构文档及各基准说明。

The FNO2D case-grouped capacity screen uses 11 condition values: nine archived controls and two stage indicators. Across four fixed folds, each training fit uses six complete cases and validates on two cases, balanced between **Parameter 1** and **Parameter 2**. The 93,650-parameter reference configuration ranked first among the three FNO2D sizes, but its **3.518 ± 0.271 K** pooled out-of-fold field RMSE remained above the same-fold POD/Ridge result of **1.685 K**. It remains a research branch. See the [case-grouped report](FNO2D_CASE_CV_20261201.md) for the protocol and limits.

A matched-data screen also compared a dense fixed-grid field MLP, DeepONet and a Fourier-feature coordinate operator. The models share four complete-case folds, three seeds and 150 updates per fit, with report-facing groups **Parameter 1** and **Parameter 2**. Their full-field RMSE values were **0.840 ± 0.019 K**, **1.014 ± 0.013 K** and **0.867 ± 0.021 K**. The MLP had about 15 times as many parameters as either branch-trunk operator, and the candidate entry scaling differs from the FNO2D reference. These are internal screening results, not a default-model selection. See the [full protocol and comparison](OPERATOR_CASE_GROUPED_PARITY_20261201.md).

FNO2D 按工况分组的容量筛选使用 11 维条件：9 个归档控制量和 2 个阶段指示量。四个固定折中，每次拟合使用 6 个完整工况，并在另外 2 个工况上验证；Parameter 1 和 Parameter 2 各占一个验证工况。93,650 参数参考配置在三种 FNO2D 规模中排名第一，但汇总折外全场 RMSE 为 **3.518 ± 0.271 K**，仍高于同折 POD/Ridge 的 **1.685 K**，因此继续保留为研究分支。筛选协议与结果边界见[按工况分组报告](FNO2D_CASE_CV_20261201.md)。

The cross-fitted residual screen uses rank-16 POD/Ridge (`alpha=1`) as the field predictor and trains neural models to correct its out-of-case residuals. Every training target is generated by a POD/Ridge fit that excludes the complete case being corrected. Across the same four folds and three seeds, the FNO2D corrector reached **1.705 ± 0.222 K**, slightly above the POD/Ridge base (**1.685 K**); the dense MLP, DeepONet and Fourier-feature correctors reached **1.037 ± 0.003 K**, **1.136 ± 0.028 K** and **1.054 ± 0.043 K**. All three improved on the base but remained above their direct-prediction references. The comparison is an eight-case internal screen and does not promote a default. See the [bilingual report](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md).

交叉拟合残差筛选以 rank-16 POD/Ridge（`alpha=1`）作为场预测基底，神经模型学习对其折外残差进行校正。每个训练残差目标均由排除该完整工况后的 POD/Ridge 模型生成。在相同四折和三个种子上，FNO2D 校正为 **1.705 ± 0.222 K**，略高于 POD/Ridge 基底（**1.685 K**）；稠密 MLP、DeepONet 和 Fourier 特征校正分别为 **1.037 ± 0.003 K**、**1.136 ± 0.028 K** 和 **1.054 ± 0.043 K**。后三者虽优于基底，但仍高于各自的直接预测参考。该对照仅为 8 个工况上的内部筛选，不晋级默认模型。完整报告见[双语结果](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md)。

A compact FNO2D residual follow-up reduced the corrector to width 8, 4 temporal modes, 6 spatial modes and 2 spectral blocks (6,546 parameters). Under the same folds and update budget, its field RMSE was **1.705 ± 0.063 K** versus **1.685 K** for POD/Ridge; SMA error increased while HTF error decreased. The smaller model reduces seed variation but does not improve the pooled field score, so the capacity-only change is not promoted. The bilingual report links its protocol and replay evidence.

紧凑 FNO2D 残差后续筛选将校正器缩小为宽度 8、4 个时间模态、6 个空间模态和 2 个频谱块，共 6,546 个参数。在相同划分和更新预算下，全场 RMSE 为 **1.705 ± 0.063 K**，POD/Ridge 为 **1.685 K**；SMA 误差上升而 HTF 误差下降。较小模型降低了种子间波动，但没有改善汇总全场误差，因此不予晋级。双语报告含协议及回放证据链接。

Saved-prediction localization found that compact FNO2D reduced early post-entry HTF error by **12.0%**, but increased late HTF error by **56.5%** and late SMA error by **11.0%**. HTF improved in the two Heat-rejection stage blocks and regressed in both Cooling stage blocks. The late-time, stage-dependent pattern is now the targeted WP4 follow-up hypothesis.

存档预测的误差定位显示，紧凑 FNO2D 将入口后早段 HTF 误差降低 **12.0%**，但使后段 HTF 误差增加 **56.5%**、SMA 误差增加 **11.0%**。HTF 在两个 Heat-rejection stage 块改善，在两个 Cooling stage 块退步。后期、分阶段校正是当前 WP4 的待验证方向。

多样性选样方法保持原网络、三个种子和 12→17→22 预算，增加“0.5 复合分数 + 0.5 最近输入距离排名”的贪心批次策略。输入尺度仅由已揭示训练样本拟合，选点不读取未揭示标签。四策略 × 三种子已全部运行，协议和结果见 [多样性实验](ACQUISITION_DIVERSITY.md)。

## Historical multi-cycle extension / 历史多循环扩展

This separate historical model carries **515 states = 414 original state channels + 101 directional-memory values**. Its five transitions include next-cycle mechanical restart. Each uses a frozen Ridge map plus a SiLU MLP `529 → 32 → 32 → d`; input is state515 + control9 + stage5, and output sizes are **414 / 414 / 414 / 261 / 204**. The neural maps have **146,411 parameters** in total. Original normalization, residual RMS scales and physical projections are retained; temperatures are not clipped.

该独立历史支线包含 **515 维状态 = 原 414 分量 + 101 维方向记忆**，五个接口包括下一循环的力学重启。各接口使用冻结 Ridge 加 SiLU MLP：`529 → 32 → 32 → d`；输入为状态 515、控制 9、阶段独热 5，输出维度为 **414 / 414 / 414 / 261 / 204**，共 **146,411 神经参数**。保留原标准化、残差 RMS 和物理投影，不裁剪温度。

The controlled experiment compares archived one-step weights with **300 joint updates** of either teacher-forced one-step or fully differentiable nine-step continuation. Both use eight complete two-cycle cases, the same block-balanced normalized state MSE, AdamW **lr 0.0005 / weight decay 1e-4 / clip 10**, CPU float64, and three seeds. Only residual MLPs are trained; the same historical DeepONet per seed decodes autonomous field entries without training or feedback. See [the bilingual report](MULTICYCLE_MULTISTEP.md) for formulas, exact interfaces and measured results.

对照实验比较原单步权重、读取训练真实前态的单步续训，以及完全可微九步续训。两种续训均用八个完整两循环工况、相同分块归一化状态 MSE、**300 次联合更新**、AdamW **lr 0.0005 / wd 1e-4 / clip 10**、CPU float64 和三个种子。仅训练残差 MLP，每个种子使用原历史 DeepONet 解码自主入口，不重训也不反馈。完整公式、接口及结果见中英文报告。
