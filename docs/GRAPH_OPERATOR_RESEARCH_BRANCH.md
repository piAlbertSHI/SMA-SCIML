# Graph operator research branch / 图消息传递算子研究分支

The repository now includes `PathGraphSpaceTimeOperator`, a separate graph-message-passing prototype for the radial field. Each local-time slice is represented on a path graph whose nodes are radial positions. Degree-normalized neighbor messages are combined with node projections, while time and space coordinates and the conditioning vector are injected before message passing.

仓库新增 `PathGraphSpaceTimeOperator` 图消息传递原型，用于径向场。每个局部时间切片表示为径向位置构成的路径图。节点投影与按度归一化的邻居消息结合，时间、空间坐标和条件向量在消息传递前注入。

The operator accepts nonuniform increasing grids and preserves the supplied entry field exactly at local time zero through a gated residual output. It is an architecture contract only. No training or accuracy claim has been made, and the validated HRO remains the project default.

该算子接受非均匀递增网格，并通过门控残差输出严格保留局部时间零点的入口场。当前仅完成架构契约，没有进行训练或精度声明，已验证 HRO 继续作为项目默认模型。

The contract is covered by [test_graph_operator.py](../SciML/tests/test_graph_operator.py). This branch is retained for later same-split comparison with POD/Ridge, DeepONet and FNO2D.
