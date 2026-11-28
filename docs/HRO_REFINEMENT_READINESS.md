# HRO refinement readiness

The current HRO refinement archive reconciles three protected continuation screens and their independent historical three-cycle replays. The strongest local candidate is `composite_projection_010`, which combines late HTF supervision with terminal recAS SMA supervision and protects the joint and entry-field objectives.

The composite candidate passes the registered internal gates across three seeds. Its frozen historical three-cycle replay reduces SMA field error by **7.68%** on c3s2 and **2.43%** on c3s4, while preserving HTF field error. Exact replay checks return zero maximum difference for all six post-selection checkpoints. The candidate remains a local checkpoint and has not replaced the default model.

The same checkpoint remains finite through 12 model-only cycles and reproduces the direct rollout exactly after a cycle-6 restart. A terminal stage-4 memory replay, using the actual four-state first-cycle and five-state later-cycle layout, reports a mean norm increase from **5.25** to **7.75** (**47.7%**, three seeds). This is execution-stability evidence and does not provide twelve-cycle physical accuracy.

A post-selection time-and-radius audit localizes the third-cycle SMA gain to the
recAS terminal window. The mean improvements are 0.3345 K at normalized time
1.00 for c3s2 and 0.3049 K at 0.98 for c3s4. The corresponding strongest
radial improvements occur near 0.35 and 0.71. The recA c3s4 SMA change is a
small 0.13% increase, concentrated near radius 0.38, so this region remains a
monitored boundary for the next candidate rather than a closed claim. The
machine-readable localization is recorded in
[HRO_COMPOSITE_CANDIDATE_DELTA_LOCALIZATION.md](HRO_COMPOSITE_CANDIDATE_DELTA_LOCALIZATION.md).

The machine-readable boundary is recorded in [readiness.json](../evidence/local_studies/hro_refinement_readiness_20261127_r7/readiness.json). The terminal-memory record is [summary.json](../evidence/local_studies/hro_composite_terminal_profile_20261127_r4/summary.json). The evidence contains zero new physical-solver calls. The historical test cohort is opened only for post-selection audits.

Before any approved radial-window continuation, the source bundle passes the read-only preflight command `python -m examples.hro_radial_composite_screen --preflight-only`. The preflight binds the three source checkpoints to the archived composite summary and reports one historical runner hash drift in `examples/hro_gradient_surgery_screen.py`. The current runner contains the committed radial-window extension, and a future run will record both the current source hash and the historical checkpoint binding.

在批准径向窗口续训前，来源包可通过只读预检命令 `python -m examples.hro_radial_composite_screen --preflight-only`。预检将三个来源检查点绑定到复合实验汇总，并报告 `examples/hro_gradient_surgery_screen.py` 存在一处历史运行器哈希漂移。当前运行器包含已提交的径向窗口扩展，后续运行协议会同时记录当前源码哈希和历史检查点绑定。

The persisted preflight record is [hro_radial_composite_preflight_20261127_r2/preflight.json](../evidence/local_studies/hro_radial_composite_preflight_20261127_r2/preflight.json).

预检证据保存在 [hro_radial_composite_preflight_20261127_r2/preflight.json](../evidence/local_studies/hro_radial_composite_preflight_20261127_r2/preflight.json)。

The archived delta-localization figure summarizes the same result across the two fixed third-cycle cases.

![Third-cycle SMA delta localization](../evidence/local_studies/hro_composite_candidate_delta_20261127_r1/delta_localization.png)

Open boundaries remain unseen-material and independent-grid generalization, long-horizon physical truth, hidden-state storage ownership, port-level energy closure, new-design solver confirmation, independent experiment or FE validation, default-model promotion, and public-release review.
