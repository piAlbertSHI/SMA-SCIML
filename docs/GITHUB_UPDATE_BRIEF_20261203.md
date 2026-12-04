# Repository presentation and provenance / 仓库展示与溯源

**Date / 日期:** 2026-12-03<br>
**Repository / 仓库:** `piAlbertSHI/SMA-SCIML`<br>
**Visibility / 可见性:** public / 公开

This document records the public structure of SMA-SCIML, the evidence shown on the landing page, and the boundaries that remain attached to each result. It is part of the project documentation rather than a chronological release note.

本文档说明 SMA-SCIML 的公开结构、首页展示的证据以及各项结果必须保留的边界。它属于项目文档，不是按版本排列的发布简报。

## 1. Local versus GitHub / 本地与 GitHub 的差异

| Item / 项目 | Current value / 当前值 |
|---|---|
| GitHub default branch / GitHub 默认分支 | `main` (public synchronization target / 公开同步目标) |
| Local presentation branch / 本地展示分支 | `codex/hro-sma-rollout-repair` with the complete committed history / 含完整已提交历史 |
| Divergence / 分叉状态 | reconciled during synchronization without rewriting history / 同步时无改写历史并完成整合 |
| Repository visibility / 仓库可见性 | public / 公开 |
| New physical simulations in this update / 本轮新增物理仿真 | 0 |
| New solver calls in the latest audits / 最近审计新增求解器调用 | 0 |
| Curated distribution audit / 精选分发审计 | current manifest-bound files and local links are checked by `validate_bundle` / 当前清单文件与本地链接由 `validate_bundle` 校验 |

The local branch contains the accumulated WP2–WP6 evidence, HRO refinement audits, operator comparisons and release checks. The full committed history is retained for traceability and is synchronized without rewriting; bulk intermediate checkpoints, raw arrays and run caches remain outside the curated landing-page surface.

本地分支包含 WP2–WP6 证据、HRO 优化审计、算子对照和发布检查的累积结果。完整已提交历史会保留用于溯源，并在不改写历史的前提下同步；批量中间检查点、原始数组和运行缓存不进入精选首页展示。

## 2. Displayed project capabilities / 展示中的项目能力

### HRO system / HRO 系统

- The public model description now uses **Hierarchical Recurrent Operator (HRO)** and the external parameter names **Parameter 1** and **Parameter 2**.
- The documented architecture has 3.11M trainable parameters, 515 physical-state variables, 256 recurrent-memory variables, separate radial/axial residual encoders, latent attention, recurrent transition heads and a modal temperature decoder.
- The historical three-cycle comparison reports third-cycle state RMSE of **1.040 K**, SMA-field RMSE of **1.627 K** and fluid-field RMSE of **0.619 K** for the modal HRO. These values are reported with the existing historical cohort and are not independent confirmation.

- 对外模型统一称为 **Hierarchical Recurrent Operator（HRO，分层循环算子）**，参数集统一称为 **Parameter 1** 和 **Parameter 2**。
- 架构说明包含 311 万可训练参数、515 维物理状态、256 维循环记忆、径向/轴向残差编码器、潜变量注意力、循环转移头和模态温度场解码器。
- 历史三循环对照中，模态 HRO 的第三循环状态、SMA 场和流体场 RMSE 分别为 **1.040 K、1.627 K 和 0.619 K**。这些数值来自现有历史队列，不构成独立确证。

### Operator evidence / 算子证据

The fixed six-fold training-role comparison is complete on the declared 37-case cohort:

| Method / 方法 | Full-field RMSE / 全场 RMSE |
|---|---:|
| Fourier-feature operator / Fourier 特征算子 | **0.457 ± 0.011 K** |
| Dense field MLP / 稠密场 MLP | **0.478 ± 0.008 K** |
| DeepONet | **0.708 ± 0.050 K** |
| POD/Ridge | **1.153 K** |
| Matched FNO2D | **0.684 ± 0.077 K** |

All saved neural and POD/Ridge checkpoints replayed within the recorded numerical tolerance. The cohort contains only six Parameter 2 cases, so the comparison does not establish unseen-parameter transfer.

固定的六折训练角色内对照已经在声明的 37 个工况队列上完成。所有保存的神经网络和 POD/Ridge 检查点均在记录的数值容差内通过回放；但队列只有 6 个 Parameter 2 工况，因此不能据此宣称未见参数迁移能力。

### Protected readout and research branches / 受保护读出与研究分支

- A frozen protected-readout prescreen reduces the protected SMA diagnostic from **0.402 K** to **0.255 K** at fixed strength 1.00, while preserving the declared entry gate and HTF/late-stage guards on reused OOF predictions. It remains a sensitivity diagnostic and is not promoted.
- The advanced-operator audit now records two explicit capabilities: FNO2D requires a regular space–time grid, while the path-graph operator accepts strictly increasing nonuniform queries. The current nonuniform-grid demonstration uses interpolated truth, so independent mesh or topology generalization remains open.
- The offline field explorer passes eight logic checks across six heat-exchanger segments with no external resources. Real-browser rendering is still unverified because local-file navigation was denied by browser policy.

- 冻结的受保护读出预筛将受保护 SMA 诊断从 **0.402 K** 降至 **0.255 K**，同时在复用的 OOF 预测上保持入口门和 HTF/后段保护门。该结果仍是敏感性诊断，不晋级为默认模型。
- 高级算子审计明确了两类能力边界：FNO2D 要求规则时空网格，路径图算子接受严格递增的非均匀查询。当前非均匀网格演示使用插值真值，因此独立网格或拓扑泛化仍未闭合。
- 离线场浏览器在 6 个换热段上通过 8 项交互逻辑检查，且不依赖外部资源；由于浏览器策略拒绝本地文件导航，真实浏览器渲染仍未核验。

## 3. Scientific boundaries that stay visible / 必须保留的科学边界

The next GitHub update must keep these statements explicit:

1. Physical labels exist through cycle 3 only. Six-cycle and twelve-cycle files are model-only numerical stability records.
2. Autonomous field-to-COP/SCP prediction is not claimed. The independent signed energy residual and semantic port ownership are still missing.
3. Material, mesh, geometry and thickness-ratio transfer remain open. The current cohorts contain Parameter 1 and Parameter 2 only.
4. WP2 failure labels do not yet bind to the current scalar or HRO case identifiers.
5. WP6 uncertainty and acceptance results are descriptive until independent calibration and frozen-solver replay are available.

下一轮 GitHub 更新必须明确保留以下边界：

1. 物理标签只覆盖到第三循环；六循环和十二循环文件只是模型内数值稳定性记录。
2. 不宣称自主场到 COP/SCP 预测；独立有符号能量残差和端口语义归属仍缺失。
3. 材料、网格、几何和厚径比迁移仍未闭合；当前队列只有 Parameter 1 和 Parameter 2。
4. WP2 失败标签尚未与当前标量或 HRO 工况标识绑定。
5. WP6 不确定性与接受结果在独立校准和冻结求解器回验前只能作为描述性证据。

## 4. Proposed GitHub presentation / GitHub 展示规划

### Landing page / 首页

Keep `README.md` short and visual. Its order should remain:

1. One sentence describing the scientific problem and HRO.
2. One architecture figure and the compact parameter/state/memory summary.
3. One three-cycle animation and one field atlas.
4. One benchmark table with the named model families.
5. The 30/100-cycle model-only projection and its evidence boundary.
6. A compact limitations paragraph and the distribution policy.

README 保持短、清晰和以图为主，顺序保持为：问题与 HRO 简介、架构图与规模摘要、三循环动画与场图集、模型族基准表、30/100 循环模型推演，以及简短限制说明和分发规范入口。

### Documentation layers / 文档分层

| Layer / 层级 | Curated content / 精选内容 |
|---|---|
| Architecture / 架构 | `docs/HRO_MODAL.md`, `docs/MODELS.md`, `docs/HRO_RESEARCH_DESIGN.md` |
| Benchmarks / 基准 | `docs/MULTICYCLE_BENCHMARK.md`, `docs/WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md`, `docs/WP4_FNO2D_TRAINING_ROLE_CV_20261202.md` |
| Verified diagnostics / 已核验诊断 | `docs/WP4_OPERATOR_READOUT_PRESCREEN_20261203.md`, `docs/P2_ADVANCED_OPERATOR_BOUNDARY_20261203.md`, `docs/GRID_GEOMETRY_GENERALIZATION_20261203.md` |
| Project control / 项目控制 | `docs/PROJECT_TASK_FLOW.md`, `docs/PROJECT_STATUS.md`, `docs/PUBLIC_RELEASE_CHECKLIST.md` |
| Interactive showcase / 交互展示 | `assets/showcase/`, `assets/hro_modal/`, selected figures in `assets/research_v1/` |

### Evidence policy / 证据策略

The release candidate should include the selected reports, verification JSON files and display assets that are directly linked from the README or documentation index. It should exclude bulk checkpoints, raw `.npz` exports, failed-candidate run trees and temporary caches. The existing `evidence/bundle_manifest.json` is a local distribution audit; it is not a reason to add the entire working tree to one commit.

发布候选只纳入 README 或文档索引直接引用的精选报告、核验 JSON 和展示资源。批量检查点、原始 `.npz` 导出、失败候选运行目录和临时缓存不进入展示提交。现有 `evidence/bundle_manifest.json` 是本地分发完整性审计，不意味着应把整个工作区一次性加入同一个提交。

## 5. Next local release-candidate actions / 下一步本地候选发布动作

1. Add this brief to the documentation index and add one compact link from `README.md`.
2. Build a file-level staging manifest for the curated presentation set; do not use `git add .`.
3. Re-run the public-label audit, bundle integrity check, Markdown-link check and offline showcase logic test on the staged set.
4. Review the exact diff and create one local release-candidate commit.
5. Synchronize the complete committed history to GitHub, retain the curated public surface, and verify the repository visibility and scientific boundary wording.

1. 将本简报加入文档索引，并在 `README.md` 增加一个紧凑入口。
2. 为精选展示文件建立逐文件暂存清单，不使用 `git add .`。
3. 在暂存集合上重新运行公开标签审计、分发完整性检查、Markdown 链接检查和离线展示逻辑测试。
4. 检查精确 diff，创建一个本地 release-candidate 提交。
5. 将完整已提交历史同步到 GitHub，保留精选公开展示面，并核验仓库可见性和科学边界表述。

**Current decision / 当前决定:** synchronize the reviewed public presentation and complete the GitHub history update.<br>
**当前决定：**同步已审查的公开展示内容，并完成 GitHub 历史更新。
