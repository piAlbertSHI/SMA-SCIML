# WP2 scalar export join / WP2 标量导出关联

The read-only audit [audit.json](../evidence/local_studies/wp2_scalar_export_join_20261124/audit.json) joins all 63 rows in `data/scalar63.npz` to the archived case index and HDF5 export by `case_id`. It checks all seven input features, all six scalar targets and the required fields across 126 exchange stages.

只读审计 [audit.json](../evidence/local_studies/wp2_scalar_export_join_20261124/audit.json) 通过 `case_id` 将 `data/scalar63.npz` 的 63 行全部关联到归档 case index 和 HDF5 导出。审计检查 7 个输入特征、6 个标量目标以及 126 个换热阶段中的必需字段。

The export-level join closes the arithmetic and provenance link for the scalar proxy. It does not provide failure labels, independent energy semantics or new-design validation. Those boundaries remain explicit in the WP2 readiness matrix.

该导出级关联闭合了标量代理的算术和来源连接，但没有提供失败标签、独立能量语义或新设计回验。这些边界继续在 WP2 readiness 矩阵中显式保留。
