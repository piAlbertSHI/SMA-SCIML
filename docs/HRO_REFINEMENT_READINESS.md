# HRO refinement readiness

The current HRO refinement archive reconciles three protected continuation screens and their independent historical three-cycle replays. The strongest local candidate is `composite_projection_010`, which combines late HTF supervision with terminal recAS SMA supervision and protects the joint and entry-field objectives.

The composite candidate passes the registered internal gates across three seeds. Its frozen historical three-cycle replay reduces SMA field error by **7.68%** on c3s2 and **2.43%** on c3s4, while preserving HTF field error. Exact replay checks return zero maximum difference for all six post-selection checkpoints. The candidate remains a local checkpoint and has not replaced the default model.

The same checkpoint remains finite through 12 model-only cycles and reproduces the direct rollout exactly after a cycle-6 restart. This is execution-stability evidence and does not provide twelve-cycle physical accuracy.

A post-selection time-and-radius audit localizes the third-cycle SMA gain to the
recAS terminal window. The mean improvements are 0.3345 K at normalized time
1.00 for c3s2 and 0.3049 K at 0.98 for c3s4. The corresponding strongest
radial improvements occur near 0.35 and 0.71. The recA c3s4 SMA change is a
small 0.13% increase, concentrated near radius 0.38, so this region remains a
monitored boundary for the next candidate rather than a closed claim. The
machine-readable localization is recorded in
[HRO_COMPOSITE_CANDIDATE_DELTA_LOCALIZATION.md](HRO_COMPOSITE_CANDIDATE_DELTA_LOCALIZATION.md).

The machine-readable boundary is recorded in [readiness.json](../evidence/local_studies/hro_refinement_readiness_20261127_r4/readiness.json). The evidence contains zero new physical-solver calls. The historical test cohort is opened only for post-selection audits.

The archived delta-localization figure summarizes the same result across the two fixed third-cycle cases.

![Third-cycle SMA delta localization](../evidence/local_studies/hro_composite_candidate_delta_20261127_r1/delta_localization.png)

Open boundaries remain unseen-material and independent-grid generalization, long-horizon physical truth, hidden-state storage ownership, port-level energy closure, new-design solver confirmation, independent experiment or FE validation, default-model promotion, and public-release review.
