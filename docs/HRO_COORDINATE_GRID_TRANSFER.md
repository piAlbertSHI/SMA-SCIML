# HRO coordinate-grid transfer / HRO 坐标网格迁移诊断

The continuous-coordinate decoder was queried on the archived 101-point grid, a uniform 51-point grid and a nonuniform 51-point grid. The comparison used the two saved HRO ensemble candidates and the four historical test cases. No training or solver call was made.

连续坐标解码器分别在归档 101 点网格、均匀 51 点网格和非均匀 51 点网格上查询。对比使用两个已保存的 HRO 集成候选和 4 个历史测试工况，没有新增训练或求解器调用。

| Candidate / 候选 | Grid / 网格 | Future field RMSE / 后续场 RMSE |
|---|---|---:|
| Protected-state control | 101 points | 1.122 K |
| Protected-state control | Uniform 51 | 1.120 K |
| Protected-state control | Nonuniform 51 | 1.113 K |
| Fluid-separated ensemble | 101 points | 1.067 K |
| Fluid-separated ensemble | Uniform 51 | 1.069 K |
| Fluid-separated ensemble | Nonuniform 51 | 1.071 K |

The close values indicate stable coordinate querying over these discretizations. The 51-point reference fields are linear samples of the archived 101-point truth, so this is a decoder and interpolation diagnostic. It does not establish independent-grid physical generalization.

这些接近的误差说明模型在这些离散化上的坐标查询较稳定。51 点参考场由归档 101 点真值线性采样得到，因此该结果属于解码器和插值诊断，不能证明独立网格物理泛化。

The machine-readable evidence is [summary.json](../evidence/local_studies/hro_coordinate_grid_transfer_20261126/summary.json). The exact replay is implemented in [audit_hro_coordinate_grid_transfer.py](../examples/audit_hro_coordinate_grid_transfer.py).

机器可读证据见 [summary.json](../evidence/local_studies/hro_coordinate_grid_transfer_20261126/summary.json)，精确重放脚本见 [audit_hro_coordinate_grid_transfer.py](../examples/audit_hro_coordinate_grid_transfer.py)。
