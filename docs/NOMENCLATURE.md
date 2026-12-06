# Nomenclature and presentation / 命名与展示规范

| Entity / 对象 | English | 中文 |
|---|---|---|
| Project / 项目 | **SMA-SCIML** | 面向弹热制冷的科学机器学习 |
| Joint state/field model / 联合状态与场模型 | **Hierarchical Recurrent Operator (HRO)** | **分层循环算子** |
| Decoder variants / 解码器方案 | Coordinate HRO; modal HRO | 坐标 HRO；模态 HRO |
| Heat-rejection stage mean readout / 放热阶段均温读出 | HRO with error-scaled thermal response | 误差收缩热响应 HRO |
| Modal training / 模态训练 | Two-phase training: joint trajectory optimization and cached decoder refinement | 双阶段训练：轨迹联合优化与缓存解码器专项训练 |
| State baseline / 状态基线 | Residual MLP state model | 残差 MLP 状态模型 |
| State/field baseline / 状态与场基线 | Residual MLP + DeepONet; shortened to **residual cascade** in figures | 残差级联系统 |
| Baseline training variants / 基线训练方案 | One-step training; one-step fine-tuning; multi-step fine-tuning | 单步训练；单步微调；多步微调 |
| Linear state reference / 线性状态参考 | Affine state baseline | 仿射状态基线 |
| Field references / 场参考 | Dense field MLP; DeepONet; Fourier-feature operator; space-time FNO2D; POD/Ridge | 稠密场 MLP；DeepONet；Fourier 特征算子；时空 FNO2D；POD/Ridge |
| Scalar predictor / 标量预测器 | Performance surrogate ensemble | 性能代理集成 |
| Data configurations / 数据配置 | **Parameter 1**; **Parameter 2** | 参数 1；参数 2 |

Public stage labels / 对外阶段标签:

| Historical identifier | Public English | 中文 |
|---|---|---|
| `stage 2`, `stage-2` | **Heat-rejection stage** | **放热阶段** |
| `stage 4`, `stage-4` | **Cooling stage** or **Heat-absorption stage** | **冷却阶段**或**吸热阶段** |
| `cycle 3, stage 4` | **Cycle 3 · Cooling stage** | **第三循环·冷却阶段** |
| `cycle 3, stage 2` | **Cycle 3 · Heat-rejection stage** | **第三循环·放热阶段** |

The labels above are the public vocabulary for figures, captions, tables,
README text and maintained reports. Historical case keys such as `c3s4`,
`recA`, `recAs`, and versioned implementation paths such as `v12` or `v13`
remain only where exact replay, import compatibility or evidence provenance
requires them. They are identifiers, not names for public model variants.

上表是图、图注、表格、README 和维护报告的对外词汇。`c3s4`、`recA`、
`recAs` 以及 `v12`、`v13` 等带版本的实现路径仅在精确回放、导入兼容或证据溯源
确实需要时保留；它们是标识符，不是对外模型方案名称。

Use the full method name at first mention and the defined acronym afterward. Figure legends may use “HRO” and “Residual cascade” when the caption defines both. Name training variants explicitly; do not substitute a development sequence number for a method. Software release versions remain appropriate in dependency specifications and immutable provenance.

首次出现使用完整方法名，后续可使用定义过的缩写。图例可以使用 HRO 和 Residual cascade，但图注须给出完整名称。训练方案应明确命名，不能以开发序号代替方法名称。软件发布版本仍可用于依赖约束和不可变溯源记录。

Public-facing reports use **Parameter 1** and **Parameter 2** for the two current archived parameter sets. These numbers are categorical display labels; they do not encode an ordering, a distance, or scalar parameter values. The same scheme extends to **Parameter 3** and later sets when new, independently documented data are added. For continuously varying design inputs, use the recorded physical values in the model rather than creating one categorical label per value. The historical dataset keys remain only in machine-readable provenance and audit records where exact replay requires them. Figures, tables, captions and narrative text should use the public labels.

对外报告当前统一使用 **Parameter 1** 和 **Parameter 2** 表示两个归档参数集。数字只是类别展示标签，不表示顺序、距离或标量参数值。后续新增且有独立数据说明的参数集沿用 **Parameter 3** 及递增编号。连续变化的设计输入应使用模型中记录的实际物理数值，而不是为每个数值创建单独类别。历史数据键只在需要精确回放的机器可读溯源和审计记录中保留。图、表、图注和正文统一使用对外标签。

Documents address researchers and software users: explain the problem, mathematical or computational method, evaluation conditions, results, limitations and usage. Keep personal preparation notes, task status and tooling-specific execution commentary out of maintained project pages.

文档面向研究者与软件使用者，说明问题、方法、评价条件、结果、限制及使用方式。个人准备笔记、任务进度和特定执行工具的过程说明不进入维护中的项目页面。

Results must identify the dataset, cohort, baseline, metric, aggregation and input information. Include adverse results and uncertainty definitions. Preserve numerical arrays and original experiment records when revising wording or figure labels.

结果应明确数据集、工况组、基线、指标、汇总方式与输入条件，并保留不利结果和不确定性定义。修改措辞或图例时保留数值数组及原实验记录。

Repository: `SMA-SCIML`. Python modules use lowercase identifiers; documentation filenames use descriptive uppercase names; demonstration assets use stable descriptive filenames. Historical import paths and artifact IDs remain stable for checkpoint and audit compatibility.

仓库名使用 `SMA-SCIML`；Python 模块遵循小写命名惯例，文档使用描述性大写文件名，演示素材使用稳定描述性文件名。历史导入路径及产物编号保持稳定，以兼容检查点和审计记录。
