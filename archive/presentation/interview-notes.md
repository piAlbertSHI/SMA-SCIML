> Archived personal presentation notes. Maintained project documentation is indexed in [Documentation](../../docs/README.md).

# 压力驱动 SMA 弹热制冷的 SciML 学习项目

## 面试汇报版：模型架构、参数设置、结果与边界

> 本文件是现有详细学习报告的精简汇报版，不覆盖、不修改旧的 19 个 Markdown 文件。
> 旧报告负责逐行教学、练习和证据审计；本文件负责在较短时间内讲清楚“做了什么、模型是什么、结果怎样、哪些地方不能夸大”。
> 此处为 GitHub 便携副本：链接按分发内容调整；未打包的大型数据仍保留在原工作站。

## 1. 一分钟项目概述

我把一个压力驱动 NiTi 形状记忆合金（SMA）薄圆板弹热制冷数值模型，整理成了一条可审计的 SciML 学习链：

```text
63 个既有物理工况
      ↓  数据契约、工况级切分、训练集归一化
WP2  标量性能代理：Ridge / 树模型 / MLP / Deep Ensemble
      ↓
WP3  阶段边界状态模型：Ridge + 神经残差，支持请求到四阶段自主推演
      ↓
WP4  温度场算子：DeepONet / 一维空间 Fourier / POD 对照
      ↓
UQ  集成分歧与 conformal 校准
      ↓
主动学习：12 → 17 → 22 个标签的离线选样闭环
      ↓
设计：不确定性筛选、有限池 Pareto 候选、原始归档回查
```

另有两条支线：

- WP5：用制造热方程验证 PINN 参数反演，再在已有 SMA/HTF 曲线上辨识局部有效响应率；
- 物理损失与历史多循环：用明确标注的制造 PDE 和独立历史版本，练习 PDE、接口、循环和方向记忆约束。

这不是把网络套在数据上就结束，而是同时记录输入权限、数据泄漏、检查点重载、失败案例和科学边界。

## 2. 物理问题和数据范围

对象是周边夹持的 NiTi SMA 薄圆板。压力导致位移、挠度和相变量变化，随后经历四个阶段：

1. 加载；
2. 放热换热（hold exchange）；
3. 卸载与机械重平衡；
4. 吸热换热（cooldown exchange）。

主要状态包括径向位移 `u`、挠度 `w`、SMA 温度、相变量 `xi`、两条 HTF 路径温度和热节点状态。

数据使用已完成且通过学习读取契约的 63 个单循环工况：

| 项目 | 数量/形状 | 说明 |
|---|---:|---|
| 工况 | 63 | 每行是一个完整工况，不是一个时间点 |
| 工况切分 | 37 / 13 / 13 | train / calibration / test，按完整条件分组 |
| 标量输入 | `63×7` | 半径、厚度、压力、目标冲洗比、换热时长、2 个材料 one-hot |
| 标量目标 | `63×5` 或 `63×6` | WP2 为 5 个；UQ/主动学习增加 `Wtotal` 为第 6 个 |
| 阶段状态 | `252×426` | 63 个工况 × 4 个阶段接口；426 是可用特征维度 |
| 场样本 | `126×2×50×101` | 每个工况的 heat-rejection stage/cooling stage，两类温度场、50 个时间点、101 个空间点 |
| 历史多循环 | 12 个独立版本工况 | 8 train / 4 test，包含两循环和三循环案例，和当前 63 例分开 |

重要边界：当前 63 例的半径和厚度成对变化，保持 `R/t=200`；不能从它证明任意独立厚径比外推。当前结果也不是实验验证，不是新的 220/Confirm50/Temporal12 论文级矩阵。

## 3. 模型总表

| 模块 | 模型实际预测什么 | 主要架构 | 固定训练设置 |
|---|---|---|---|
| WP2 标量代理 | 一次循环的 5 个性能标量 | `7 → 32 → 32 → 5`，SiLU；另有 Ridge、RF、HistGB | float64，全批 AdamW，lr `0.002`，weight decay `1e-4`，300 次更新，梯度裁剪 10；5 成员 ensemble |
| WP3 状态边界 | 四个阶段接口的状态增量 | 每个接口独立 `426 → 32 → 32 → d_s` SiLU + Ridge 增量；`d_s=204/313/313/160` | float64，全批 AdamW，lr `0.002`，weight decay `1e-4`，300 次更新，3 seeds，裁剪 10 |
| WP4 DeepONet | 给定入口场后，查询任意时间/空间坐标的 SMA/HTF 温度 | 3 个 branch：`204/9/8 → 32 → 32 → 32`；fusion `96 → 48=2×24`；trunk `2 → 32 → 32 → 48` | 20,898 参数；AdamW `0.002`、weight decay `1e-5`、400 更新；每步 16 个阶段样本、6 个时间查询 |
| WP4 Fourier | 时间条件的一维空间场预测 | lift `4→12`；2 层 spectral+local，width 12、modes 8；投影 `12→16→2` | 7,886 参数；与 DeepONet 相同的 400 更新和 batch 预算；不是二维时空 FNO |
| WP4 POD/Ridge | 低秩场重构基线 | 每个场取 4 个 POD 模态，Ridge `alpha=1` 回归模态系数 | 使用与神经算子相同的粗监督网格，避免监督量不公平 |
| WP5 制造 PINN | 从 12 个温度点识别无量纲扩散率 `a` 并重构温度场 | `2 → 24 → 24 → 1` Tanh + 可训练 `log(a)`；硬 IC/BC | 网络 697 个参数，连同 `log(a)` 共 698；Adam 1800 轮 lr `0.003`，再 L-BFGS 最多 150 次 |
| WP5 局部 ODE PINN | 从 8 个 SMA 温度观测识别有效响应率 `k` | `1 → 24 → 24 → 1` Tanh + `log(k)`；硬初值 | 网络 673 个参数，连同 `log(k)` 共 674；Adam 1200 轮，再 L-BFGS 最多 100 次 |
| WP6 UQ ensemble | 6 个性能目标的均值、成员分歧和区间 | 5 个独立初始化的 `7 → 32 → 32 → 6` SiLU 网络；每个 1,510 个网络参数 | AdamW `0.002`、weight decay `1e-4`、300 轮、裁剪 10；只用训练集拟合 scaler |
| WP6 主动学习 | 在未揭示标签的训练池中选下一批工况 | 每轮 3 成员 ensemble，每成员同样 `7→32→32→6` | 3 seeds × 3 策略；每成员 200 轮；预算 `12→17→22` |
| WP6 设计闭环 | 在有限候选池中给出保守 Pareto 候选 | 固定 seed 701、composite 策略最后 22 标签的 3 成员模型 | 15 个候选；先预测/校准/排序，再打开 3 个已有归档标签 |

## 4. WP2：标量性能代理

### 4.1 输入、输出和基线

输入顺序固定为：

```text
[radius_m, thickness_m, pressure_Pa, flush_volume_target_ratio,
 exchange_duration_s, parameter_1, parameter_2]
```

The public labels are **Parameter 1** and **Parameter 2**. The archived
machine-readable material keys remain unchanged only for exact replay.

WP2 的五个目标是：

```text
[Qcool_J, Wpump_J, COP, SCP_W_per_kg, deltaT_hot_cold_max_K]
```

比较的不是一个弱基线，而是：

- Ridge，`alpha=1`；
- Random Forest，200 棵树，`min_samples_leaf=2`；
- HistGradientBoosting，200 次迭代、学习率 `0.05`、最多 7 个叶节点、`min_samples_leaf=3`、`L2=0.1`；
- MLP 和 5 成员 ensemble；
- 去掉目标标准化的 MLP 消融。

神经网络每层参数为：

```text
Linear(7,32) + SiLU       256
Linear(32,32) + SiLU    1056
Linear(32,5)              165
总计                     1477
```

目标和输入的标准化器都只在 37 个训练工况上拟合。网络使用全批训练，因此这里的 300 个 epoch 也是 300 次 optimizer update。

### 4.2 结果

13 个测试工况上的三种 seed 平均 RMSE如下，单位保持原目标单位：

| 模型 | Qcool / J | Wpump / J | COP | SCP / W·kg⁻¹ | ΔT / K |
|---|---:|---:|---:|---:|---:|
| Ridge | 0.5142 | 9.59e-5 | 0.0627 | 23.59 | 0.0622 |
| MLP | 0.2239 | 4.17e-5 | 0.0385 | 15.20 | 0.0253 |
| 5-member ensemble | 0.2222 | 3.68e-5 | 0.0192 | 7.50 | 0.0258 |

主要结论不是“深度网络一定最好”：Ridge 在小数据上仍然是有竞争力的强基线；目标标准化非常重要，去掉后 Qcool RMSE 约 9.46 J，明显恶化。这个测试集曾用于开发比较，因此结果属于固定配置的探索性证据。

## 5. WP3：物理—神经混合状态边界模型

### 5.1 状态怎么定义

414 维状态由以下块组成：

```text
u                  51  m
w                  51  m
SMA temperature    51  K
xi                 51  dimensionless
HTF heat-rejection stage  101  K
HTF cooling stage         101  K
side states          8  K
total              414
```

预测特征为 `414+12=426`：四阶段 one-hot 4 个、材料 one-hot 2 个、半径/厚度/压力/冲洗比/换热时长 5 个、当前阶段时长 1 个；循环编号被明确排除。

### 5.2 实际模型

每个阶段不是直接回归完整状态，而是学习：

```text
delta_z_active = Ridge(x) + residual_scale * MLP(x)
z_next = admissibility_projection(z_current + scatter(delta_z_active))
```

四个接口的活动输出宽度分别为：

| 接口 | 活动输出 | 维度 |
|---|---|---:|
| B1→B2 | u、w、SMA 温度、xi | 204 |
| B2→B3 | 上述量 + HTF2 + 8 个 side state | 313 |
| B3→B4 | 机械/温度量 + HTF4 + side state | 313 |
| B4→B5 | SMA 温度 + HTF4 + side state | 160 |

每个接口都有独立的 `426→32→32→d_s` SiLU 网络和 `Ridge(alpha=1)`。神经网络只学习 Ridge 增量的残差，并按训练残差 RMS 缩放；若某个通道 RMS≤`1e-10`，关闭该通道的神经残差，避免把近零量错误地放大成 1 m。

推理函数是 `autonomous(model, requests, case_ids)`，只接受请求，不接受真实未来状态记录或 HDF5 句柄。投影包括中心位移约束、边缘挠度约束和 `xi∈[0,1]`。

### 5.3 结果和关键修复

自主推演的 SMA 温度 RMSE（K）：

| 接口 | affine Ridge | neural residual |
|---|---:|---:|
| B1→B2 | 0.2643 | 0.0374 |
| B2→B3 | 0.1353 | 0.0652 |
| B3→B4 | 0.2739 | 0.1411 |
| B4→B5 | 0.1260 | 0.0802 |

这里最重要的工程发现不是一个 RMSE，而是输入契约：旧实现把未来 cooling stage HTF 初态放入输入，替换为请求声明初态后，旧模型第一阶段测试误差从 0.1089 K 变成 3.2538 K。修复方法是重建 request-only 初态并重新训练，而不是只换测试输入。

另一个真实 bug 是近零位移残差采用 1 作为 fallback；对于米单位，这相当于允许网络产生 1 m 量级修正。修复为 RMS≤`1e-10` 时关闭该通道残差，并保留失败源码快照。

## 6. WP4：时空神经算子

### 6.1 任务定义

输入是阶段入口的两条 101 点温度场、阶段/材料/控制和 8 个 side state；输出是查询坐标上的两个温度场：

```text
input branch: 126 stage samples × 221 features
initial field: [2,101]
output: [2, time, space]
supervision: coarse [26,51]
evaluation: native [50,101]
```

阶段入口模型只使用观察到的阶段开始场；接到 WP3 后，入口场由边界模型自主预测。两种评价不能混成一个数字。

### 6.2 DeepONet 架构

实际实现是三个 branch，而不是原计划中抽象的“一个几何 branch、一个控制函数 branch、一个初场 branch”：

```text
入口场形状 204 → 32 → 32 → 32
阶段/材料/控制 9 → 32 → 32 → 32
side state 8 → 32 → 32 → 32
三路拼接 96 → Tanh → 48 = 2 fields × 24 latent modes
查询 trunk (q,t) 2 → 32 → 32 → 48
```

每个查询点做 branch 系数与 trunk 基函数的 latent 内积，得到 `[batch,2,time,space]`。输出采用硬初值：

```text
T_hat(q,tau) = interpolate(T0,q)
                + scale * (1-exp(-4*tau)) * network_output
```

因此 `tau=0` 时严格等于入口场。模型总参数 20,898。

### 6.3 Fourier 对照和 POD 基线

Fourier 模型是**一维空间、时间条件化**的谱网络：4 个局部通道先用 `1×1 Conv` 提升到 width=12；两层 `SpectralLayer(width=12,modes=8)` 混合低频和 local 分支；最后 `12→16→2` 的 `1×1 Conv + GELU` 输出。右侧使用零填充减轻 FFT 绕回，最多保留 8 个可用频率。它不是二维时空 FNO，参数量 7,886。

POD/Ridge 对照只用相同的 `26×51` 粗监督网格，每个温度场取 4 个 POD 模态，再用 `Ridge(alpha=1)` 回归系数。

所有四个神经变体都使用 float64、CPU、AdamW lr `0.002`、weight decay `1e-5`、400 更新、梯度裁剪 10，3 个 seeds；每次抽 16 个阶段样本和 6 个时间查询。

### 6.4 场预测结果

未来场 RMSE，单位 K；排除入口首帧，在 13 个测试工况上统计：

| 模型 | Heat-rejection-stage SMA | Heat-rejection-stage HTF | Cooling-stage SMA | Cooling-stage HTF |
|---|---:|---:|---:|---:|
| DeepONet | 0.570 | 0.826 | 0.603 | 0.572 |
| Fourier | 0.753 | 1.598 | 0.415 | 0.833 |
| DeepONet 去 stage | 0.776 | 0.903 | 0.903 | 0.637 |
| DeepONet 去硬 IC | 0.687 | 0.830 | 0.679 | 0.432 |
| POD/Ridge | **0.501** | **0.300** | 0.438 | **0.258** |

当前小数据设置下，POD/Ridge 在四个场指标中的三个优于 DeepONet 和 Fourier 主模型，另一个由 Fourier 主模型更优；这是有效结论，不应为了突出神经算子而隐藏。`no-IC` 虽然某些未来 RMSE 较低，但其入口首帧最大误差可达 8.87 K，接口一致性更差。

### 6.5 空间记忆修复

WP3 只有 51 点径向状态，而 cooling stage 的 101 点入口场含有方向性奇分量。简单镜像的 cooling stage 入口最大误差为 3.3559 K。实现中传递的是**预测**的 heat-rejection stage 末端反对称分量，而不是真实未来场：

```text
memory = 0.5 * (predicted_heat_rejection_end - reverse(predicted_heat_rejection_end))
cooling_stage_initial = mirror(predicted_cooling_entry_radial) + memory
```

固定首 seed 的 cooling stage 结果：

| 级联方式 | Cooling-stage SMA | Cooling-stage HTF |
|---|---:|---:|
| 仅径向镜像 | 1.6966 | 1.3590 |
| 加预测空间记忆 | **0.5927** | **0.6105** |

这修复了接口信息损失，但仍不是完整端到端物理可微系统：场预测没有把所有场积分反向反馈到机械和能量状态。

## 7. 物理损失、OOD 和历史多循环

### 7.1 物理损失教学实验

为验证实现链，使用明确标注的制造四阶段热方程，不冒充 SMA 物性结果。网络是 `8→24→24→1` Tanh，48 个观测点、128 个 Sobol PDE 配点、4 个损失变体（data / PDE / PDE+接口 / full）、每变体 3 seeds、600 次 Adam 更新，lr `0.003`，硬边界和首阶段初值。

完整 loss 加入 PDE、阶段接口、循环接口和 Gauss 积分能量项。full 变体的未观测场 RMSE 均值约 0.00519 K，PDE RMS 0.08446；纯 data 变体分别约 0.02727 K 和 0.48234。它证明的是损失实现和量纲链可运行，不是完整 SMA 能量闭合。

### 7.2 结构化 OOD

使用同类标量网络，在 geometry、material、protocol 和 combined 四种分组上做 3 seeds 的留组实验。材料专用模型只见 Parameter 1 时，7 个 Parameter 2 工况被明确拒绝；但材料 one-hot 在训练中没有变化，数据梯度为零，所以这不是“网络学会了未知材料物理”。专用材料模型的冷量 RMSE 从域内约 0.403 J 增到 Parameter 2 约 3.484 J，检测能力和预测准确性必须分开报告。

### 7.3 历史多循环补充

历史版本使用 12 个整工况（8 train / 4 test），状态 515 维、特征 529 维、3 seeds、Ridge + `529→32→32→active` 神经残差、300 更新。它支持两循环/三循环的边界 rollout 和字段解码，但与当前 63 例版本分开。第三循环 SMA 末端神经误差可达约 1.543 K，而 affine 约 1.176 K；负结果说明单步模型的误差会累积，不能宣称任意长时稳定。

## 8. WP5：PINN 逆问题

### 8.1 制造热方程

方程为 `u_t = a u_xx`，边界 `u(0,t)=u(1,t)=0`，初值为两条正弦模态。网络只看到 12 个稀疏温度点；另有 128 个无标签 Sobol 配点用于 PDE 残差。硬构造为：

```text
u_theta(x,t) = u0(x) + t*x*(1-x)*N_theta(2x-1,2t-1)
a = exp(log_a)
```

loss 是 `10×data_loss + 1×PDE_loss`。三组预设初始化/噪声下，识别 `a=0.12` 的相对误差为 0.0458%–0.1906%，2,438 个未观测内部网格点的 RMSE 为 0.000128–0.000668（无量纲）。

### 8.2 已有项目曲线的局部简化反演

对 3 个已有工况、heat-rejection stage/cooling stage 各一条曲线，输入完整 HTF forcing，但只给 8 个 SMA 温度点；网络为 `1→24→24→1` Tanh，识别的是有效响应率 `k`，不是直接声称真实换热系数 `h`。局部模型在 `tau∈[0,1]` 上使用 128 个等距物理配点，loss 权重为 data/ODE=`10/1`，与制造 PINN 一样使用 float64 和 Adam 梯度裁剪 10。神经和精确 piecewise-linear forcing 的经典基线在 6 条曲线上接近；例如 case1 heat-rejection stage 的 neural/classical held-tail RMSE 为 0.000679/0.000536 K。这里的结论是“局部有效模型可辨识且基线必须修好”，不是神经网络全面胜出。

## 9. WP6：不确定性、主动学习和设计

### 9.1 集成与校准

UQ 模型输入仍是 7 维，输出 6 维：在 WP2 五目标后增加 `Wtotal_for_COP_J`。训练 5 个独立初始化网络，每个是 `7→32→32→6` SiLU、1,510 个参数，AdamW 300 轮。ensemble 以成员轴计算均值和样本标准差。

测试 RMSE：

| 目标 | RMSE |
|---|---:|
| Qcool | 0.23257 J |
| Wpump | 3.549e-5 J |
| COP | 0.02616 |
| SCP | 11.47994 W/kg |
| ΔT | 0.03309 K |
| Wtotal | 0.13257 J |

13 个校准工况的 90% simultaneous conformal 区间取 `q=5.222639`，13/13 测试工况覆盖；95% 在只有 13 个校准样本时需要第 14 个秩，因此正确结果是“有限区间不可得”，没有人为截断分位数。由于没有重复实验观测，不能把 ensemble 分歧拆成已验证的 aleatoric/epistemic 噪声。

### 9.2 主动学习

固定 37 个训练池，13 个校准和 13 个测试永不查询。三种策略为 random、disagreement、composite；每种 3 seeds，每轮 3 成员、200 轮，标签预算 `12→17→22`。

composite 采用三个等权百分位成分：

1. ensemble disagreement；
2. `Qcool = COP × Wtotal` 的代数一致性；
3. 乐观 COP/SCP 超体积增益。

22 标签时的平均测试 RMSE：

| 目标 | random | disagreement | composite |
|---|---:|---:|---:|
| Qcool / J | **0.2092** | 0.3298 | 0.2780 |
| Wpump / J | 6.609e-5 | **4.373e-5** | 5.851e-5 |
| COP | 0.04583 | 0.05201 | **0.03751** |
| SCP / W·kg⁻¹ | 10.3702 | 9.7297 | **8.0451** |
| ΔT / K | 0.03481 | **0.02977** | 0.03480 |

没有全局赢家：random 在 Qcool 上更好，composite 在 COP/SCP 上更好。所有选点决定都在揭示标签前记录并重放，未用测试误差做 acquisition。

### 9.3 有限池设计回查

固定使用 seed 701、composite 策略最后一轮的 22 标签模型，在 15 个未揭示候选中做预测、校准和 COP/SCP 下端点 Pareto 筛选。最终打开 3 个已有归档案例：057、045、040。

| 案例 | COP | SCP / W·kg⁻¹ | 峰值应力 / MPa | 挠度/R | 结论 |
|---|---:|---:|---:|---:|---|
| 057 | 2.7427 | 734.44 | 321.21 | 0.17595 | 数值回查通过，工程安全未知 |
| 045 | 2.8576 | 673.20 | 306.72 | 0.16708 | 数值回查通过，工程安全未知 |
| 040 | 3.0888 | 487.01 | 269.52 | 0.14225 | 数值回查通过，工程安全未知 |

三点共同的归一化超体积增益为 `0.0072488`；保守下端点相对已有 22 点的增益全部为 0，因此不能说找到全局最优或获得工程安全认证。这个实验是有限归档池的学习闭环，不是连续设计优化。

## 10. 最有价值的工程难点

### 难点一：未来信息泄漏

冷却阶段的真实初始 HTF 场不能作为从循环请求开始的输入。问题通过“输入替换实验 + 重建初态 + 重新训练”确认，而不是凭直觉判断。

### 难点二：状态接口不是数组拼接

机械重平衡、restart 潜热和流体初始化会改变接口状态。于是 WP3 用活动掩码和显式投影定义复合边界，而不是把相邻数组首尾相等叫作物理连续。

### 难点三：空间方向记忆

51 点径向状态无法唯一恢复 101 点方向场。用 heat-rejection stage 预测末端的反对称分量补到 cooling stage 的镜像入口，才把级联的 cooling stage SMA RMSE 从 1.6966 降到 0.5927 K。

### 难点四：物理损失不等于物理真值

当前导出中，内部 HTF 端点和端口温度最大可差约 13 K；温度场本身也不能唯一确定泵功、储能和机械功。因此报告把“场到能量的信息审计”和“制造 PDE 的损失消融”分开，不伪造完整 SMA 能量闭合。

### 难点五：数值可复现不仅是 seed

float64、CPU 线程数、批次形状和检查点加载方式都会影响末位浮点结果。一次逆问题复核在 16 线程下与一线程保存结果出现约 `1e-16` 差异；恢复正式入口的一线程合同后六个检查点逐元素一致。失败记录被保留，没有放宽门限。

## 11. 面试时可以怎样讲

### 90 秒版本

> 我做的是一个面向压力驱动 SMA 弹热制冷的 SciML 项目。原始数据来自 MATLAB/Simulink 多物理求解器，我先把 63 个完整工况按条件哈希切成 37/13/13，并建立了从 MAT、HDF5 到训练张量的来源和防泄漏契约。第一层是 7 维工况到 5 个性能指标的标量代理，比较了 Ridge、随机森林、HistGB、MLP 和 5 成员 ensemble。第二层把 414 维物理状态和 12 维控制特征送入四个阶段专属的 Ridge 加神经残差模型，输入只允许请求和自身预测状态，避免读取未来阶段初态。第三层是坐标型 DeepONet：入口场 branch 和时空坐标 trunk 输出两类 101 点温度场；我还实现了一维空间 Fourier 对照和匹配监督的 POD 基线。小数据下 POD/Ridge 反而更强，所以我保留了这个负结果。之后我做了制造热方程的 PINN 逆问题、5 成员 ensemble 校准、两轮离线主动学习和有限候选的 Pareto 回查。最有价值的工作是发现未来初态泄漏、近零残差缩放 bug 和 51 点状态丢失 101 点方向记忆，并通过输入契约、尺度策略和预测记忆传递修复。项目完成的是可复现的已有数据学习闭环，不把结果说成实验验证、通用材料外推或工程安全认证。

### 面试官追问“你为什么没有只用 DeepONet”

因为模型选择必须和数据规模、输入权限及基线比较绑定。当前 63 个工况、74 个训练阶段样本的小数据设置下，匹配监督 POD/Ridge 的 RMSE 比 DeepONet 更低；DeepONet 的价值是提供可查询坐标和算子结构，而不是预先保证胜出。这个结果反而帮助我定位：下一步应增加数据、改善状态/场接口或研究多步训练，而不是盲目加深网络。

### 面试官追问“你的物理约束是什么”

需要分层回答：WP3 是状态所有权、活动掩码、硬投影和因果输入；WP4 是硬初值和入口场契约；制造热方程支线才实际加入 PDE、阶段、循环和积分能量 loss。当前真实 SMA 主模型并不是每一步都调用可微求解器，也没有证明完整系统能量闭合。

### 面试官追问“主动学习是否真的节省了仿真成本”

这次没有新增高保真仿真，而是使用已有归档标签做离线 reveal 实验，完整演示了 12→17→22 的权限隔离、选样、重训和评估。它证明的是算法流程和防泄漏方式，不是已经测得未来仿真成本节省。

## 12. 结论和复现入口

项目最终交付的核心不是某一个最小 RMSE，而是下面这条能解释、能重载、能排错的链：

```text
物理数据契约
→ 工况级切分与训练-only scaler
→ 标量强基线
→ 因果状态接口
→ 坐标神经算子与空间记忆
→ 物理/OOD/多循环边界
→ PINN 逆问题
→ ensemble 校准
→ 主动学习
→ 有限池设计回查
```

旧详细报告入口：完整学习报告 README（原工作站归档，未随精简分发打包）。

主要源码入口：

- `SciML/models/v12/learning_scalar_benchmarks.py`
- `SciML/models/v12/learning_boundary_state.py`
- `SciML/models/v12/learning_coordinate_operator.py`
- `SciML/models/v12/learning_operator_cascade.py`
- `SciML/models/v12/learning_pinn_inverse.py`
- `SciML/models/v12/learning_local_thermal_inverse.py`
- `SciML/models/v12/learning_ensemble.py`
- `SciML/active_learning/learning_pool_loop.py`
- `SciML/active_learning/learning_design_loop.py`

最终学习报告审计记录：`SciML/results/learning-closed-loop-20260910/final-report-audit-r1/summary.json`，16 项学习交付要求、19 个旧报告文件和 292 项 Python 测试已绑定；这不等于论文级 readiness、工程安全认证或读者个人掌握认证。
