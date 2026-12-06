# HRO Archived Multicycle Data Expansion / HRO 归档多循环数据扩展

**Date / 日期: 2026-12-02 | Scope / 范围: existing data only; zero physical-solver calls / 仅使用现有数据；物理求解器调用为 0**

## Question and design / 问题与设计

This controlled WP3–WP4 follow-up asks whether adding two audited two-cycle trajectories improves a fixed hierarchical recurrent state-space operator on previously reserved three-cycle rollouts. The reference cohort contains eight two-cycle cases, four from each public group. The expanded cohort adds one case from each group, for ten total. Both cohorts are evaluated on the same two reserved three-cycle cases, one per group. The split and final-update selection were fixed before fitting; no checkpoint was selected using the reserved cases.

本轮 WP3–WP4 对照检验：在固定的分层循环状态空间算子中加入两条已审计的两循环轨迹，是否能改善此前封存的三循环预测。基准队列包含 8 个两循环工况，每组 4 个；扩展队列再从每组加入 1 个，共 10 个。两组模型均在相同的 2 个封存三循环工况上评估，每组 1 个。数据划分和最终更新轮次在训练前固定，未使用封存工况挑选检查点。

The first six-fit attempt is preserved as **invalid for a seeded comparison**: it seeded batch sampling but did not seed PyTorch model initialization. Its summary and `seed_binding_diagnosis.json` remain in the r1 directory for audit history and are excluded from every result below. The corrected comparison is r2.

首次六次拟合尝试因未将 PyTorch 模型初始化绑定到登记种子，不能作为有效的多种子对照。该次运行、摘要和 `seed_binding_diagnosis.json` 保留在 r1 目录作为审计记录，本文不使用其结果。以下结果均来自修正后的 r2。

## Model and training / 模型与训练

The same **3,106,989-trainable-parameter HRO** was used for every fit. It maps an observed 515-component initial state, nine condition channels and the stage code into explicit state rollouts and SMA/HTF temperature fields. Its architecture comprises separate mechanical and transport spatial encoders with dilated residual convolutions; 16 learned latent tokens of width 128; cross-attention and three eight-head Transformer layers; a 256-dimensional GRU memory with projection and FiLM conditioning; five stage-specific state-transition heads; and a Fourier-coordinate cross-attention field decoder with a hard initial-field construction. A training-only, stage-wise ridge prior and normalization buffers are fitted independently within each cohort, so the comparison measures the effect of adding cases to the complete fitted pipeline, not only to the neural weights.

所有拟合使用同一个 **3,106,989 个可训练参数的 HRO**。输入为已观测的 515 维初态、9 个条件通道和阶段编码，输出显式状态序列及 SMA/HTF 温度场。架构包括分开的力学与输运空间编码器（含膨胀残差卷积）、16 个宽度为 128 的可学习潜变量 token、交叉注意力与 3 层 8 头 Transformer、带投影和 FiLM 条件化的 256 维 GRU 记忆、5 个阶段专用状态转移头，以及采用 Fourier 坐标和硬初始场构造的交叉注意力场解码器。两组各自仅用训练数据拟合分阶段 Ridge 先验和归一化缓冲，因此对照反映的是完整拟合流程加入数据后的效果，而不只是神经网络权重变化。

Each cohort was fitted with seeds **20261121, 20261122 and 20261123**, 200 AdamW updates per fit, batches of two cases, learning rate `3e-4`, weight decay `1e-4`, gradient clipping at 1, 20 warm-up updates followed by cosine decay, and CPU float64 with one numerical thread. The paired fits had identical initial PyTorch RNG states and trainable neural weights for every seed. They used the same update count, but sampled batches from their respective cohort sizes. Total work was six fits and 1,200 updates, about 9.8 minutes of training and 10.0 minutes elapsed.

每个队列分别使用种子 **20261121、20261122、20261123**，每次拟合 200 次 AdamW 更新、批量 2 个工况，学习率 `3e-4`、权重衰减 `1e-4`、梯度裁剪阈值 1，先预热 20 次再余弦衰减；计算采用单线程 CPU float64。每个种子对应的两组拟合具有完全相同的 PyTorch 初始 RNG 状态和可训练神经权重。更新次数相同，但批次从各自队列中抽取。总计 6 次拟合、1,200 次更新，训练约 9.8 分钟，墙钟时间约 10.0 分钟。

## Results / 结果

RMSE changes below are expanded minus reference, relative to the eight-case reference. Negative values indicate lower error. The pooled values combine both reserved cases at all future time and radial nodes, then report the mean of the three seed-specific RMSEs.

下表误差变化定义为“10 工况扩展 − 8 工况基准”，以基准误差为分母；负值表示 RMSE 下降。合并结果将两个封存工况的所有未来时间和径向节点合并计算，再对三个种子的 RMSE 取均值。

| Evaluation / 评估项 | SMA RMSE | HTF RMSE |
|---|---:|---:|
| Heat-rejection stage, cycle 1 / 放热阶段，第一循环 | −12.24% | −2.65% |
| Heat-rejection stage, cycle 2 / 放热阶段，第二循环 | −0.64% | −2.00% |
| Heat-rejection stage, cycle 3 / 放热阶段，第三循环 | −7.08% | −2.87% |
| Cooling stage, cycle 1 / 冷却阶段，第一循环 | +5.23% | −2.32% |
| Cooling stage, cycle 2 / 冷却阶段，第二循环 | +2.55% | −3.47% |
| **Cooling stage, cycle 3 / 冷却阶段，第三循环** | **+5.77%** | **−3.87%** |

The third-cycle Cooling stage pooled SMA RMSE rose from **1.401 to 1.482 K**; none of the three seeds improved. HTF RMSE fell from **0.962 to 0.925 K**, with improvement in all three seeds. The cycle-by-stage pattern is consistent: all three Heat-rejection stage SMA blocks improved to varying degrees, while all three Cooling stage SMA block means increased; HTF RMSE decreased in all six blocks.

第三循环·冷却阶段的合并 SMA RMSE 从 **1.401 K 升至 1.482 K**，三个种子均退步；HTF RMSE 从 **0.962 K 降至 0.925 K**，三个种子均改善。分阶段结果显示相同取舍：三个放热阶段 SMA 块的均值均下降（幅度不同），三个冷却阶段 SMA 块的均值均升高；六个块的 HTF RMSE 均下降。

| Reserved group / 封存参数组 | Cooling stage SMA, all future / SMA 全时段 | SMA late (`t_norm > 0.6`) / SMA 后段 | SMA middle radial band / SMA 中间径向带 | Cooling stage HTF, all future / HTF 全时段 | HTF middle time / HTF 中段 |
|---|---:|---:|---:|---:|---:|
| Parameter 1 | −1.72% | −3.45% | −0.56% | +1.46% | +18.62% |
| Parameter 2 | +6.59% | +10.02% | +19.23% | −4.39% | −9.25% |

The regional breakdown localizes the main SMA regression to the single **Parameter 2** holdout: its Cooling stage SMA RMSE increased **19.23%** in the middle radial band and **10.02%** during the late-time window, although its inner and outer radial-band errors decreased. Its HTF error decreased by **4.39%** overall and across each of the three radial bands. Parameter 1 showed a small all-future SMA improvement and a small HTF regression. These one-case-per-group patterns are descriptive and do not establish a general parameter-group effect.

分区结果将主要 SMA 退步定位到唯一的 **Parameter 2** 封存工况：冷却阶段 SMA 在中间径向带 RMSE 增加 **19.23%**，在后段时间窗增加 **10.02%**；其内侧和外侧径向带误差则下降。该工况 HTF 总误差下降 **4.39%**，三个径向带均下降。Parameter 1 的 SMA 全时段误差小幅改善，HTF 则小幅退步。每组只有一个封存工况，因此这些模式仅用于定位，不足以证明一般性的参数组效应。

![Third-cycle Cooling stage prediction errors for both reserved Parameter groups and both training cohorts](../evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2/c3s4_error_maps.png)

The state-block comparison also contains trade-offs. At Cycle 3 · Cooling stage, mean RMSE decreased for the SMA temperature, phase fraction, HTF4, flexural displacement and recurrent-memory blocks, while it increased for HTF2, side-state and radial-displacement blocks. These state results are reported in the full `summary.json`; the field improvement must not be read as improvement of every coupled state.

状态块对照也存在取舍。Cycle 3 · Cooling stage 的 SMA 温度、相分数、HTF4、挠度和循环记忆块均值 RMSE 下降；HTF2、侧状态和径向位移块 RMSE 上升。完整数值见 `summary.json`；场预测改善不能解释为所有耦合状态都改善。

## Low-rate continuation diagnostics / 低学习率续训诊断

Three follow-ups started independently from the verified ten-case, 200-update checkpoints. Each used the same three seeds, 50 additional updates at a fixed `3e-5` learning rate, and the same two-cycle fit cohort. The evaluations reuse the two previously inspected Cycle 3 · Cooling stage cases and are post-hoc diagnostics only. Negative percentages mean lower RMSE than the ten-case, 200-update reference.

三个后续分支均从已核验的 10 工况、200 次更新检查点独立续接。每个分支使用相同三个种子、固定学习率 `3e-5` 再更新 50 次，并使用相同两循环拟合队列。评价复用此前已检查的两个 Cycle 3 · Cooling stage 工况，只能作为事后诊断。负百分比表示相对 10 工况、200 次更新基准的 RMSE 下降。

| Continuation / 续训分支 | Parameter 1 future SMA change, seeds 21/22/23 / Parameter 1 后续 SMA 变化，种子 21/22/23 | Parameter 2 late SMA change, seeds 21/22/23 / Parameter 2 后段 SMA 变化，种子 21/22/23 | Parameter 2 late middle-radial SMA change / Parameter 2 后段中间径向带 SMA 变化 | State and entry gates / 状态与入口门禁 | Result / 结果 |
|---|---:|---:|---:|---|---|
| Random case batches / 随机工况批次 | −15.88%, +11.03%, −13.97% | −8.07%, −0.68%, −5.98% | −4.69%, −1.33%, −4.81% | Failed / 未通过 | 4/7 gates; Parameter 2 late SMA improved in all seeds, but Parameter 1, state and entry protections failed / 7 项中通过 4 项；Parameter 2 后段 SMA 三种子均改善，但 Parameter 1、状态及入口保护失败 |
| Parameter-stratified, exact case exposure / 按参数组分层、逐例等量暴露 | −7.37%, +14.59%, −26.05% | −9.76%, +0.04%, −13.36% | −7.59%, −3.14%, −13.30% | Failed / 未通过 | 3/7 gates; entry, state and Parameter 1 protections failed, and Parameter 2 late SMA missed the all-seed gate / 7 项中通过 3 项；入口、状态、Parameter 1 保护及 Parameter 2 后段 SMA 全种子门禁未通过 |
| Coordinate decoder only / 仅训练坐标场解码器 | −13.34%, +11.58%, −20.29% | −8.87%, +2.70%, −8.59% | −8.99%, +3.68%, −7.64% | Passed exactly / 精确通过 | 4/7 gates; state and hard-entry outputs stayed identical, but the all-seed SMA targets failed / 7 项中通过 4 项；状态和硬入口输出完全不变，但全种子 SMA 目标门禁失败 |

All three branches kept the HTF future-field guard. Parameter 2 late middle-radial SMA improved for all seeds in the first two branches, but the Parameter 2 late-SMA all-seed gate failed under the stratified and decoder-only branches. The decoder-only branch updated **102,018 of 3,106,989 parameters**; its saved state outputs and hard initial fields were bitwise identical to the reference. This isolates the remaining trade-off to future field predictions, but does not identify a unique physical cause. The same seed-20261122 SMA regression recurred with random, stratified and decoder-only updates, so sampling balance alone is not a sufficient explanation.

三个分支均通过 HTF 后续场保护门禁。前两个分支的 Parameter 2 后段中间径向带 SMA 三种子均改善，但分层采样与仅解码器分支未通过 Parameter 2 后段 SMA 的全种子门禁。仅解码器分支更新了 **3,106,989 个参数中的 102,018 个**；其保存状态输出与硬初始场相对基准逐元素完全相同。这将剩余权衡隔离到未来场预测，但不能确定唯一的物理原因。种子 20261122 的 SMA 退步在随机、分层及仅解码器续训中反复出现，因此单纯的抽样平衡不足以解释该现象。

The decoder-only run's first internal replay attempt failed because its verifier changed `requires_grad` flags before inference. An independent audit reran inference with the original saved-model settings and confirmed exact state and field replay for all three checkpoints, with matching artifact hashes. The diagnosis and corrected verification are retained beside the run; no training was repeated. Across the three branches, **none passed all seven preregistered scientific gates**, and no candidate was promoted. Because these same two Cycle 3 · Cooling stage cases have now been reused across several screens, further tuning against them is deferred until an independent multicycle evaluation cohort is available.

仅解码器运行的首次内部回放校验失败，原因是校验器在推理前更改了 `requires_grad` 标志。独立审计按原始保存模型的推理设置重新计算，确认三个检查点的状态与温度场均精确回放，产物哈希一致。诊断与修正后的核验记录保存在运行目录；没有重跑训练。三个续训分支均未通过预登记的七项科学门禁，因此没有晋级模型。由于这两个 Cycle 3 · Cooling stage 工况已在多轮筛选中重复使用，在获得独立多循环评价队列前，不再依据它们继续调参。

## Audit and evidence boundary / 审核与证据边界

- The first invalid run is retained in `evidence/local_studies/hro_archived_multicycle_expansion_20261202_r1/`; corrected results and all fit records are in `..._r2/`.
- All six checkpoints were reloaded. Saved state and field predictions matched exactly, scores were recomputed exactly, and the error-map PNG/SVG hashes matched on replay. The three paired initializations were checked by RNG-state and trainable-weight hashes.
- The analysis used zero new training fits and zero physical-solver calls. The archived source and run outputs are hash-checked by the scripts.
- The archive contains 10 two-cycle fit candidates and only 2 three-cycle holdouts, one per Parameter group. Its physics fingerprint matches the current corpus, while its export-pipeline fingerprint differs. The original MAT files were unavailable for independent re-hashing.
- The result is a small archived-cohort sensitivity study. It does not establish transfer to unseen materials or additional Parameter groups, continuous interpolation, longer-cycle stability, energy closure, solver accuracy, or experimental/FE agreement. No model was promoted.
- Full checkpoints, optimizer states and histories remain together in the local r2 run folder. The local Git commit records the scripts, report and compact metrics/prediction evidence; large checkpoint and optimizer binaries are not staged.
- The continuation audit bundles are `evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2/`, `evidence/local_studies/hro_archived_multicycle_balanced_exposure_20261202_r1/`, and `evidence/local_studies/hro_archived_multicycle_decoder_only_20261202_r1/`. The decoder-only bundle uses `examples/audit_hro_archived_multicycle_decoder_only.py` for its corrected, inference-scope-matched verification.
- The original random-batch `summary.json` is preserved unchanged. It contains one non-standard `Infinity` for a relative phase-fraction change whose reference RMSE is zero; the ratio is undefined. The hash-linked [`summary_rfc8259.json`](../evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2/summary_rfc8259.json) maps that non-finite value to JSON `null` without changing the raw evidence.

- 首次无效运行保留在 `evidence/local_studies/hro_archived_multicycle_expansion_20261202_r1/`；修正结果和拟合记录在 `..._r2/`。
- 六个检查点均重新加载。保存的状态与场预测逐元素一致，分数重算完全一致，误差图 PNG/SVG 哈希也精确复现；三组配对初始状态均通过 RNG 状态与可训练权重哈希核对。
- 后续定位分析没有新增训练拟合或物理求解器调用；脚本核对了归档输入与运行产物哈希。
- 归档包含 10 个两循环拟合候选和仅 2 个三循环留出工况，每个 Parameter 组 1 个。其物理指纹与当前语料一致，但导出流水线指纹不同；原始 MAT 文件缺失，无法独立重算其哈希。
- 该结果属于小型归档队列的敏感性研究，不能证明未见材料或新增 Parameter 组迁移、连续插值、更长循环稳定性、能量闭合、求解器准确性或实验/有限元一致性。本轮未晋级模型。
- 完整检查点、优化器状态和训练历史仍保存在本地 r2 运行目录。Git 本地提交包含脚本、报告及紧凑指标/预测证据；大型检查点和优化器二进制不纳入提交。
- 三个续训核验包分别位于 `evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2/`、`evidence/local_studies/hro_archived_multicycle_balanced_exposure_20261202_r1/` 和 `evidence/local_studies/hro_archived_multicycle_decoder_only_20261202_r1/`。仅解码器分支使用 `examples/audit_hro_archived_multicycle_decoder_only.py`，按与原始推理一致的设置完成修正核验。
- 随机批次原始 `summary.json` 保持不变。其相分数相对变化中有一个参考 RMSE 为零，因此数值 `Infinity` 表示该比值未定义。带源文件哈希的 [`summary_rfc8259.json`](../evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2/summary_rfc8259.json) 将该非有限值映射为 JSON `null`，不覆盖原始证据。

## Reproduction / 核验命令

Run from the repository root after the six-fit r2 bundle exists / 从仓库根目录运行，需先有六拟合 r2 完整证据包：

```bash
python -m examples.fit_hro_archived_multicycle_expansion --verify-only --output evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2
python -m examples.analyze_hro_archived_multicycle_expansion --run evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2 --verify-only
python -m examples.fit_hro_archived_multicycle_exposure_match --verify-only
python -m examples.fit_hro_archived_multicycle_stratified_exposure --verify-only
python -m examples.audit_hro_archived_multicycle_decoder_only
```
