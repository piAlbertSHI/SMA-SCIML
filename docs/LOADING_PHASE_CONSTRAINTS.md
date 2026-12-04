# Phase bounds and transformation fronts / 加载相分数约束与相变前沿

The original POD/Ridge has 899 out-of-range phase predictions among 74,970 future test-grid points. The material-conditioned phase fit with bounded monotone reconstruction eliminates those violations and reduces transition-band RMSE from 0.00884 to 0.00447. Temperature, radial displacement and deflection are preserved at every grid point. / 原 POD/Ridge 在 74,970 个测试预测点中有 899 个相分数越界点。材料条件相分数拟合与有界单调重建将越界点降至零、将相变带 RMSE 从 0.00884 降至 0.00447。温度、径向位移和挠度逐点一致。

## Where the violations occur / 越界集中在哪里

| Original phase / 原始相分数 | Points and cases / 点数与工况数 | Time and position / 时空位置 | Reference / 参考真值 |
|---|---:|---|---|
| $\hat\xi<-10^{-6}$ | 880 points, 12 cases / 880 点，12 工况 | 75.51–97.96 ms. 692 points by 85 ms. Median $r/R=0.56$ / 85 ms 以内 692 点，径向中位位置 $r/R=0.56$ | Exactly zero at all 880 nodes / 全部为零 |
| $\hat\xi>1+10^{-6}$ | 19 points, 1 case / 19 点，1 工况 | Final loading frame at 100 ms, $r/R=0$–0.36 / 加载末帧，靠近盘中心 | 18 of 19 within $10^{-6}$ of full transformation / 19 点中 18 点已接近完全相变 |

The three Parameter 2 cases with the most negative points have 195 at $R=38$ mm and $P=1.172$ MPa, 121 at 38 mm and 1.282 MPa, and 115 at 42 mm and 1.290 MPa. The above-one points all occur at $R=35$ mm and $P=1.773$ MPa in Parameter 2. The minimum and maximum raw predictions are −0.02756 and 1.05854. Every violation lies outside the reference transition band $0.1\leq\xi\leq0.9$. / 负值最多的三个工况均为 Parameter 2，分别为 38 mm、1.172 MPa 的 195 点，38 mm、1.282 MPa 的 121 点，以及 42 mm、1.290 MPa 的 115 点。超上限点全部出现在 Parameter 2 的 35 mm、1.773 MPa 工况。原始预测最小为 −0.02756，最大为 1.05854。全部越界点均位于真值相变带 $0.1\leq\xi\leq0.9$ 之外。 [Point locations and case IDs / 逐点坐标与工况 ID](../evidence/local_studies/loading_phase_bounds_20261121/phase_violations.csv)

Interpolating the exact coarse reference data gives zero violations and a transition-band RMSE of 0.00280. Projecting the same reference onto the frozen eight-mode basis before interpolation gives 0.00283 and can produce out-of-range values. The original predictor gives 0.00884. This reference-assisted diagnosis shows where the basis can overshoot and how much front error remains when fitted coefficients are used. / 直接插值真实粗网格没有越界，相变带 RMSE 为 0.00280。将真实粗网格先投影到冻结的八模态基底上，再插值，RMSE 为 0.00283，且可能生成越界值。原预测的 RMSE 为 0.00884。该诊断借助参考标签识别基底过冲，并衡量拟合系数带来的额外前沿误差。 [Numerical diagnostics / 数值诊断](../evidence/local_studies/loading_phase_bounds_20261121/summary.json)

## Matched reconstruction comparison / 同预算重建对照

The comparison reuses the 140/30/30 case split, the $26\times26$ supervision grid, the $50\times51$ evaluation grid and the original eight-mode POD bases. Clipping and monotone interpolation use the original coefficients. The material-conditioned method makes one Ridge fit at $\alpha=1$ for the phase coefficients, using the same modal targets and four inputs. / 沿用 140/30/30 工况划分、$26\times26$ 监督网格、$50\times51$ 评价网格及原八模态 POD 基底。直接裁剪和单调插值使用原系数。材料条件方法以相同的模态目标和四维输入做一次 $\alpha=1$ 的相分数 Ridge 拟合。 [Protocol / 协议](../evidence/local_studies/loading_phase_bounds_20261121/protocol.json)

The archive has fixed $R/t=200$. The standardized radius and thickness are redundant, so the phase readout uses a scaled radius, a material indicator, peak pressure centered within each material, and their pressure–material interaction. Pressure centers for Parameter 1 and Parameter 2 are 0.902 and 1.496 MPa, estimated from the training partition. The frozen phase basis reconstructs each trajectory. Bounded isotonic projection enforces $0\leq\xi\leq1$, the zero initial phase and nondecreasing phase along time at each radial anchor. Bilinear interpolation carries those constraints to the query grid. / 归档厚径关系固定为 $R/t=200$，标准化的半径与厚度含重复信息。相分数读出采用缩放半径、材料标识、按材料中心化的峰值压力及压力与材料交互项。Parameter 1、Parameter 2 的压力中心仅用训练工况估计，分别为 0.902 和 1.496 MPa。冻结的相分数基底重建轨迹，有界保序回归在各径向锚点施加 $[0,1]$、零初始相分数及时间非下降约束，随后用双线性插值查询。

All 140 training cases have nondecreasing phase over first loading. The bounded candidates were selected on validation transition-band RMSE. The material-conditioned linear reconstruction scored 0.00560 on validation versus 0.00945 for direct clipping. Validation development also checked an uncentered pressure interaction and a phase-increment representation. / 140 个训练工况在首加载阶段的相分数均随时间非下降。按验证集相变带 RMSE 选择有界方法，材料条件线性重建为 0.00560，直接裁剪为 0.00945。开发时也在验证集检查了未分材料中心化的压力交互项与相分数增量表示。

| Method / 方法 | Phase RMSE / 相分数 RMSE | Transition-band RMSE / 相变带 RMSE | Outside bounds / 越界比例 | Mid-front arrival MAE / 中段前沿到达 MAE (ms) |
|---|---:|---:|---:|---:|
| Original POD/Ridge / 原始 POD/Ridge | 0.004669 | 0.008840 | 1.199% | 0.1730 |
| Direct clipping / 直接裁剪 | 0.004559 | 0.008840 | 0% | 0.1730 |
| Bounded monotone linear / 有界单调线性 | 0.004583 | 0.008840 | 0% | 0.1730 |
| Bounded monotone cubic in time / 有界单调时间三次插值 | 0.004222 | 0.008855 | 0% | 0.1685 |
| Material-conditioned fit before projection / 材料条件拟合，投影前 | 0.003436 | 0.004466 | 1.319% | 0.0848 |
| **Material-conditioned fit with bounded monotone reconstruction / 材料条件拟合与有界单调重建** | **0.003374** | **0.004466** | **0%** | **0.0848** |

Transition-band RMSE is computed on 10,833 reference points with $0.1\leq\xi\leq0.9$. Mid-front arrival is the first $\xi=0.5$ crossing at each radius. MAE uses the 943 radial trajectories that reach the threshold for the reference and all methods, with arrival estimated by interpolation between the 2.04 ms archive frames. The material-conditioned readout reduces front error. The projection enforces admissible phase values. The displacement, deflection and temperature test RMSEs remain 0.002085 mm, 0.025462 mm and 0.106856 K, respectively, with exactly the same three predicted fields. / 相变带 RMSE 使用真值相分数在 $[0.1,0.9]$ 的 10,833 个点。前沿到达定义为各半径首过 $\xi=0.5$ 的时刻，MAE 使用真值和所有方法均达到该阈值的 943 条径向轨迹，时刻通过 2.04 ms 帧间插值估计。材料条件读出降低前沿误差，投影负责保证相分数的范围和单调性。位移、挠度和温度的测试 RMSE 分别为 0.002085 mm、0.025462 mm 和 0.106856 K，三个预测场逐点一致。

![Test-grid phase bound violations, a selected reference field and the front error change against clipping](../evidence/local_studies/loading_phase_bounds_20261121/phase_front_diagnostics.png)

The constrained fit improves 25 of 30 test cases on transition-band RMSE. The pooled Parameter 1 error falls from 0.01172 to 0.00466, while Parameter 2 moves from 0.00422 to 0.00426. At $\xi=0.9$, arrival MAE rises from 0.149 to 0.187 ms on the 97 common crossings and the number of missed crossings rises from 9 to 12 out of 109 reference crossings. The fixed test split is a retest of the same numerical archive. These results support the constrained readout for the main transformation band during first loading. Near-saturation arrival, unseen materials, variable aspect ratio and unloading require separate evaluation. / 30 个测试工况中有 25 个相变带误差下降。Parameter 1 的汇总误差由 0.01172 降至 0.00466，Parameter 2 由 0.00422 微升至 0.00426。$\xi=0.9$ 时，共同可达的 97 条轨迹到达 MAE 从 0.149 升至 0.187 ms，109 条真实可达轨迹中的漏判由 9 增至 12。结果来自同一数值归档的固定留出复测，支持将约束读出用于首加载的主相变带。近饱和到达、未见材料、不同厚径比和卸载需要单独评价。 [Per-material and per-case verification / 分材料与逐工况核验](../evidence/local_studies/loading_phase_bounds_20261121/verification.json)

## Parameter 2 near-saturation arrivals / Parameter 2 近饱和到达

The Parameter 2 test subset contains 15 cases and 109 radial trajectories whose reference phase reaches $\xi=0.9$. The material-conditioned bounded baseline misses 12 of those trajectories. The misses are concentrated at the center-to-inner-radius side of four cases. / Parameter 2 测试子集包含 15 个工况，其中 109 条径向轨迹的真值相分数达到 $\xi=0.9$。材料条件有界基线漏判 12 条，集中在四个工况的中心至内半径区域。

| Test condition / 测试工况 | Peak pressure / 峰值压力 (MPa) | Baseline missed radii / 基线漏判半径 | Weighted missed radii / 加权后漏判半径 |
|---|---:|---|---|
| `paper220_recas_209_r40_t200_p1496_v0849_t2p8_1c` | 1.496 | $r/R=0.00$–0.12, 7 nodes / 7 个节点 | 0.10, 0.12 / 2 nodes |
| `paper220_recas_122_r38_t190_p1588_v0874_t2p4_1c` | 1.588 | 0.30, 0.32 / 2 nodes | 0.32 / 1 node |
| `paper220_recas_117_r40_t200_p1590_v1098_t2p4_1c` | 1.590 | 0.30, 0.32 / 2 nodes | 0.32 / 1 node |
| `paper220_recas_194_r35_t175_p1654_v0921_t2p4_1c` | 1.654 | 0.40 / 1 node | — |

The weighted head reduces the Parameter 2 test misses from 12 to 4. On the 105 common radial crossings, absolute arrival-time MAE falls from 0.1872 to 0.1207 ms and the 95th percentile falls from 0.4662 to 0.3019 ms. The remaining misses are all near the center-side end of the transition front. The complete radial table contains the reference arrival, both predictions, absolute errors and miss flags. / 近饱和加权将 Parameter 2 测试漏判由 12 条降至 4 条。在 105 条共同到达的径向轨迹上，绝对到达时刻 MAE 由 0.1872 降至 0.1207 ms，95 分位由 0.4662 降至 0.3019 ms。剩余漏判均靠近相变前沿的中心侧。完整径向表包含真值到达时刻、两种预测、绝对误差和漏判标记。 [Arrival diagnostics / 到达诊断](../evidence/local_studies/loading_phase_weighted_20261121/arrival_diagnostics.csv)

The candidate keeps the frozen eight-mode POD basis and uses one decoded-field Ridge head with $\alpha=1$. During fitting, Parameter 2 training-grid cells with $\xi\geq0.8$ receive an additional weight of 100. The head is blended into the baseline only from $\xi=0.8$ to $0.88$, then projected onto bounded nondecreasing time trajectories. Three weight strengths and three blend windows are selected using validation only. The selected setting is additional weight 100 with the $0.80$–$0.88$ gate. / 候选方法保持冻结的八模态 POD 基底，使用一个 $\alpha=1$ 的解码场 Ridge 头。拟合时，训练集 Parameter 2 中满足 $\xi\geq0.8$ 的网格点额外加权 100。仅在基线相分数 $0.8$ 到 $0.88$ 区间内混入加权读出，之后投影到有界且时间非下降的轨迹。验证集比较三种权重强度和三个混合窗口，选定额外权重 100、$0.80$–$0.88$ 窗口。 [Weighted protocol and selection / 加权协议与选择](../evidence/local_studies/loading_phase_weighted_20261121/protocol.json)

| Split / 划分 | Baseline transition-band RMSE / 基线相变带 RMSE | Weighted transition-band RMSE / 加权相变带 RMSE | Baseline missed $\xi=0.9$ nodes / 基线漏判 | Weighted missed $\xi=0.9$ nodes / 加权漏判 |
|---|---:|---:|---:|---:|
| Validation / 验证 | 0.005604 | 0.005553 | 13 | 6 |
| Test / 测试 | 0.004466 | 0.004389 | 12 | 4 |

On the test grid, phase RMSE falls from 0.003374 to 0.003314. The Parameter 2 transition-band RMSE falls from 0.004264 to 0.004098, while the Parameter 1 value remains 0.004657. Temperature, radial displacement and deflection remain elementwise identical to the baseline, with RMSE 0.106856 K, 0.002085 mm and 0.025462 mm. The weighted prediction has zero phase-bound violations and zero temporal decreases beyond $10^{-12}$. This improves the primary transition band and materially reduces Parameter 2 near-saturation misses. The center-side residual misses and the performance of the method outside the recorded material and aspect-ratio support remain open. / 测试网格上的相分数 RMSE 由 0.003374 降至 0.003314。Parameter 2 相变带 RMSE 由 0.004264 降至 0.004098，Parameter 1 保持为 0.004657。温度、径向位移和挠度与基线逐点一致，RMSE 分别为 0.106856 K、0.002085 mm 和 0.025462 mm。加权预测没有相分数越界，时间非下降点数在 $10^{-12}$ 容差下为零。该方法保住主相变带精度，同时明显减少 Parameter 2 近饱和漏判。中心侧残余漏判，以及超出当前材料和厚径比范围时的表现仍待验证。 [Weighted verification / 加权核验](../evidence/local_studies/loading_phase_weighted_20261121/verification.json)

The next two figures use the reader-facing label **Parameter 2** for this archived parameter group. They are display-only re-renders of the existing test diagnostics; the underlying predictions, metrics and model selection are unchanged. / 以下两图使用面向读者的名称 **Parameter 2** 表示该归档参数组。图片仅根据已有测试诊断重新绘制，底层预测、指标和模型选择均未改变。

![Parameter 2 0.9-arrival errors and missed radial locations before and after near-saturation weighting](../evidence/local_studies/parameter_group_figure_label_refresh_20261201_r1/parameter2_weighted_arrival.png)

## Central-side residual correction / 中心侧残余修正

After near-saturation weighting, four Parameter 2 test trajectories still missed $\xi=0.9$. Their predicted final phase values were only slightly below the threshold. The $R=40$ mm, 1.590 MPa and $R=38$ mm, 1.588 MPa cases missed at $r/R=0.32$, while the $R=40$ mm, 1.496 MPa case missed at $r/R=0.10$ and $0.12$. / 近饱和加权后，Parameter 2 测试仍有 4 条径向轨迹漏判 $\xi=0.9$。这些位置的末帧预测相分数仅略低于阈值。半径 40 mm、峰值压力 1.590 MPa 和半径 38 mm、1.588 MPa 的工况在 $r/R=0.32$ 漏判，半径 40 mm、1.496 MPa 的工况在 $r/R=0.10$ 和 $0.12$ 漏判。

The central correction keeps the selected saturation-weighted head as its base. It adds a second decoded-field Ridge fit with an extra weight of 400 on Parameter 2 training cells satisfying $\xi\geq0.8$ and $r/R\leq0.4$. Its phase contribution is blended over $0.85\leq\hat\xi\leq0.95$ with a radial smoothing width of 0.04. Twelve fixed candidates were compared on validation, and the selection order prioritised transition-band RMSE, common $\xi=0.9$ arrival MAE and then missed radial nodes. / 中心侧修正以已选近饱和加权读出为基线。第二个解码场 Ridge 头在训练集 Parameter 2 中对 $\xi\geq0.8$ 且 $r/R\leq0.4$ 的网格点额外加权 400，相分数贡献在 $0.85\leq\hat\xi\leq0.95$ 之间混合，径向平滑宽度为 0.04。验证集比较 12 个固定候选，选择顺序为相变带 RMSE、共同 $\xi=0.9$ 到达 MAE、漏判径向节点数。 [Central protocol / 中心侧协议](../evidence/local_studies/loading_phase_central_20261121/protocol.json)

| Test metric / 测试指标 | Selected saturation head / 近饱和基线 | Central-side correction / 中心侧修正 |
|---|---:|---:|
| Parameter 2 missed $\xi=0.9$ nodes / Parameter 2 漏判节点 | 4 | **3** |
| Common arrival MAE / 共同到达 MAE (ms) | 0.12072 | **0.11834** |
| Common arrival P95 / 共同到达 95 分位 (ms) | 0.30188 | **0.29680** |
| Overall transition-band RMSE / 全体相变带 RMSE | 0.004389247 | 0.004389834 |
| Phase RMSE / 相分数 RMSE | 0.003313987 | **0.003313467** |

The remaining three misses are $r/R=0.32$ in the 1.590 and 1.588 MPa cases and $r/R=0.12$ in the 1.496 MPa case. Temperature, displacement and deflection remain elementwise identical, with test RMSE 0.106856 K, 0.002085 mm and 0.025462 mm. The central prediction has zero phase-bound violations and zero temporal decreases beyond $10^{-12}$. / 剩余 3 条漏判为 1.590 和 1.588 MPa 工况的 $r/R=0.32$，以及 1.496 MPa 工况的 $r/R=0.12$。温度、位移和挠度仍逐点一致，测试 RMSE 分别为 0.106856 K、0.002085 mm 和 0.025462 mm。中心侧预测没有相分数越界，时间非下降点数在 $10^{-12}$ 容差下为零。 [Central study evidence / 中心侧研究证据](../evidence/local_studies/loading_phase_central_20261121/summary.json)

![Parameter 2 central-side arrival errors before and after the radial correction](../evidence/local_studies/parameter_group_figure_label_refresh_20261201_r1/parameter2_central_arrival.png)

## Verification / 验证

The Ridge head fitted in 0.014 s. The measured archive analysis and rendering took 0.98 s inside the process. Verification independently checks the original prediction replay, the 899 location and value records, the train-only fit and the unchanged mechanical and thermal channels. The study made zero solver calls. The saved phase-readout weights remain in the local research archive and are excluded from this curated distribution; their recorded artifact hashes are in the [manifest](../evidence/local_studies/loading_phase_bounds_20261121/manifest.json). / 相分数 Ridge 拟合耗时 0.014 秒，程序内的归档分析与绘图耗时 0.98 秒。核验覆盖原预测回放、899 个越界点坐标和值、仅用训练集拟合及力热通道逐点一致。物理求解器调用为零。已保存的相分数读出权重保留在本地研究归档中，不随此精选分发包提供；其记录哈希见[清单](../evidence/local_studies/loading_phase_bounds_20261121/manifest.json)。

The weighted follow-up fit nine fixed candidates in 0.57 s and the complete local study took 2.37 s inside the process. The replay checked all nine validation selections, the saved selected head, 326 validation/test Parameter 2 arrival rows and the unchanged non-phase channels. It made zero solver calls. / 近饱和加权后续对照拟合 9 个固定候选，耗时 0.57 秒，程序内完整研究耗时 2.37 秒。回放检查了 9 个验证候选、保存的最优读出、326 行验证与测试 Parameter 2 到达记录以及未改变的非相分数通道。物理求解器调用为零。 [Weighted study evidence / 加权研究证据](../evidence/local_studies/loading_phase_weighted_20261121/summary.json)

```bash
python -m unittest SciML.tests.test_loading_phase_reconstruction SciML.tests.test_loading_field_operator -v
python -m examples.loading_phase_study --verify evidence/local_studies/loading_phase_bounds_20261121
python -m examples.loading_phase_study --output run-output-phase-study
python -m examples.loading_phase_weighted_study --verify evidence/local_studies/loading_phase_weighted_20261121
python -m examples.loading_phase_weighted_study --output run-output-phase-weighted-study
python -m examples.loading_phase_central_study --verify evidence/local_studies/loading_phase_central_20261121
python -m examples.loading_phase_central_study --output run-output-phase-central-study
```
