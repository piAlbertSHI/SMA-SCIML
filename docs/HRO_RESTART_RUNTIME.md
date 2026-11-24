# HRO runtime restart contract / HRO 运行时重启契约

The HRO runtime restart payload contains both pieces needed for exact learned continuation. It stores the 515-dimensional explicit physical state and the 256-dimensional GRU hidden vector, together with the cycle and next-stage markers. The payload uses a versioned NumPy archive and rejects wrong shapes, nonfinite values and unsupported schedule markers.

HRO 运行时重启载荷同时保存学习型连续运行所需的两部分信息。它保存 515 维显式物理状态、256 维 GRU 隐状态，以及循环和下一阶段标记。载荷使用带版本的 NumPy 归档，并拒绝错误形状、非有限值和不支持的调度标记。

The read-only audit [audit.json](../evidence/local_studies/wp3_hro_restart_runtime_20261124/audit.json) loads an existing HRO checkpoint, runs the first cycle, saves the stage-5 restart payload, and resumes stages 5→1→2→3→4. The resumed state and hidden trajectories reproduce the uninterrupted two-cycle run with zero absolute difference.

只读审计 [audit.json](../evidence/local_studies/wp3_hro_restart_runtime_20261124/audit.json) 加载已有 HRO 检查点，运行第一循环，保存进入 stage 5 的重启载荷，再继续运行 5→1→2→3→4。重启后的状态和隐状态轨迹与不切分的两循环运行完全一致，绝对差异为零。

This closes the learned-model runtime continuity requirement. It does not infer physical storage ownership from the learned vector, and it does not close the separate physical restart or port-level energy contract.

该结果闭合了学习模型运行时连续性要求。它不会从学习型隐状态推断物理储能归属，也没有闭合独立的物理重启契约或端口级能量契约。
