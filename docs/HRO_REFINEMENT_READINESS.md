# HRO refinement readiness

The current HRO refinement archive reconciles three protected continuation screens and their independent historical three-cycle replays. The strongest local candidate is `composite_projection_010`, which combines late HTF supervision with terminal recAS SMA supervision and protects the joint and entry-field objectives.

The composite candidate passes the registered internal gates across three seeds. Its frozen historical three-cycle replay reduces SMA field error by **7.68%** on c3s2 and **2.43%** on c3s4, while preserving HTF field error. Exact replay checks return zero maximum difference for all six post-selection checkpoints. The candidate remains a local checkpoint and has not replaced the default model.

The same checkpoint remains finite through 12 model-only cycles and reproduces the direct rollout exactly after a cycle-6 restart. This is execution-stability evidence and does not provide twelve-cycle physical accuracy.

The machine-readable boundary is recorded in [readiness.json](../evidence/local_studies/hro_refinement_readiness_20261127_r2/readiness.json). The evidence contains zero new physical-solver calls. The historical test cohort is opened only for post-selection audits.

Open boundaries remain unseen-material and independent-grid generalization, long-horizon physical truth, hidden-state storage ownership, port-level energy closure, new-design solver confirmation, independent experiment or FE validation, default-model promotion, and public-release review.
