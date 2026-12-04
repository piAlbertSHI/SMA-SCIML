# Data card / 数据说明

## Datasets / 数据集

| Dataset / 数据集 | Coverage and split / 覆盖与划分 | Use / 用途 |
|---|---|---|
| Single-cycle numerical corpus / 单循环数值数据 | 63 cases; 37 train, 13 calibration, 13 test; radius32–42 mm, thickness160–210 µm; R/t=200 | Performance surrogates, state/field comparisons, calibration and offline acquisition / 性能代理、状态与场对照、校准及离线选样 |
| Historical multi-cycle corpus / 历史多循环数据 | 12 cases; 8 two-cycle train, 4 test including 2 three-cycle cases; 72/46 training/test transitions | Residual-cascade and HRO benchmarks / 残差级联与分层循环算子基准 |
| Historical loading fields / 历史加载场 | 200 distinct single-cycle conditions with a fixed 140/30/30 split and 54 matched conditions in the revised single-cycle archive / 200 个独立单循环工况，固定 140/30/30 划分，54 个工况在修订单循环归档中有配对 | First-loading displacement, deflection, temperature and martensite-fraction benchmarks / 首循环加载位移、挠度、温度和马氏体相分数基准 |

Each corpus has its own configuration history and validation scope. Configuration A/B in the field demonstrations maps to the archived material indicators Parameter 1/Parameter 2. The 63-case test partition contains only Parameter 1; it does not establish cross-material generalization. Radius and thickness co-vary at fixed R/t, limiting geometric extrapolation claims.

各组数据具有各自的配置历史和验证范围。场演示中的配置 A/B 对应归档材料标识 Parameter 1/Parameter 2。63 工况测试分区仅含 Parameter 1，不能证明跨材料泛化；半径与厚度按固定 R/t 联动，几何外推结论因此受限。

## Distributed artifacts / 分发内容

| File or collection / 文件或集合 | Contents / 内容 |
|---|---|
| `data/historical12_state.json` | Case IDs, split and provenance metadata; numerical state and field arrays are not included / 工况 ID、数据划分及来源元数据；不含数值状态与场数组 |
| `data/historical12_training_fields.json` | Training-case IDs, sample count and source hashes / 训练工况 ID、样本数及来源哈希 |
| `data/metrics.json` | Aggregated metrics used by the research summaries / 研究汇报使用的汇总指标 |
| [`assets/showcase/explorer.html`](../assets/showcase/explorer.html) and [`assets/hro_modal/multicycle_comparison.gif`](../assets/hro_modal/multicycle_comparison.gif) | Pre-rendered field predictions and comparisons for interactive or animated viewing / 可交互或动画展示的预渲染场预测与对照 |
| Raw arrays and model checkpoints / 原始数组与模型权重 | Not included in this curated distribution. Re-training and exact checkpoint replay require a separately archived, hash-matched bundle / 不随精简分发包提供；重新训练及精确检查点回放需要另行归档且哈希匹配的数据包 |

The residual-cascade fine-tuning study freezes its field decoder. HRO jointly trains the state and field branches using the 32 training exchange fields. The 20 test fields are used only for evaluation. Initial model inputs contain the first mechanical observation and declared thermal defaults; autonomous rollout never consumes later observed states.

残差级联微调冻结场解码器；HRO 使用32段训练换热场联合训练状态与场分支。20段测试场仅用于评价。模型初始输入为首个力学观测及声明的热初值，自主推进不读取后续真实状态。

## Provenance / 来源

The provenance records retain the sealed source HDF5 manifest, request hashes, case IDs and split metadata. The historical state and field arrays used by the reported experiments are not part of this GitHub distribution. The original MAT paths are unavailable, so the recorded snapshot verification is not a fresh raw-source audit.

来源记录保留了封存 HDF5 产物清单、请求哈希、工况 ID 与划分元数据。报告中使用的历史状态和场数组不包含在此 GitHub 分发包中。原始 MAT 路径不可用，因此既有快照核验不等于新的原始来源审核。

[State snapshot provenance / 状态快照来源](../data/historical12_state.json) · [Training-field provenance / 训练场来源](../data/historical12_training_fields.json) · [Distribution manifest / 分发清单](../evidence/bundle_manifest.json)

Original MAT files, full HDF5 archives, solver run directories and unrelated manuscript materials are excluded. Historical source IDs and implementation versions are retained in machine-readable provenance for traceability. The distribution manifest binds the included bytes; it is not a digital signature or a scientific-validity certificate.

不分发原始 MAT、完整 HDF5、求解器运行目录及无关论文资料。来源编号和实现版本保留在机器可读溯源记录中。分发清单绑定文件字节，不构成数字签名或科学有效性认证。

## Interpretation and limitations / 解释与限制

- All labels are numerical. No physical experiment is represented as validation. / 标签均来自数值结果，不作为实体实验验证。
- The historical test cohort has informed development and covers two three-cycle cases. Independent horizon validation remains open. / 历史测试工况参与过开发分析，仅覆盖两个三循环工况。独立的循环长度验证仍待完成。
- All63 cases satisfy the recorded reading/quality criteria; the corpus does not provide both success/failure classes for failure detection. / 63工况符合记录的读取与质量条件，但不同时提供成功、失败两类标签。
- COP uses the archived loading-work, recovered-work quantity and pumping-work convention; it is not net electrical efficiency. / COP 沿用归档加载功、回收功量及泵功口径，不等于净电效率。
- Complete SMA energy accounting needs independent port and storage information. / 完整 SMA 能量核算仍需独立端口与储能信息。
- Data and weight redistribution rights require an explicit release license. / 数据及权重再分发须有明确发布许可。

See the project status for the additional solver archives, exact condition overlap and version-specific evidence. / 其余求解器归档、条件重叠及版本范围见项目进度。[Cross-archive inventory / 跨档案核验](PROJECT_STATUS.md#两项现有数据核验)

The loading snapshot matches its source HDF5. Registered pairs agree pointwise during loading and differ during exchange. / 加载快照与来源 HDF5 完全一致。配对工况在加载阶段逐点一致，在换热阶段有差异。 [Study and provenance / 基准与溯源](LOADING_FIELD_STUDY.md)
