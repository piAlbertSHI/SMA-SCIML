# HTF candidate three-cycle audit

The selected `htf_multi_constraint_projection_010` checkpoint was evaluated after selection on the existing historical test cohort. The audit includes the two fixed three-cycle cases, keeps candidate selection frozen, and records zero training and zero physical-solver calls. The sealed historical cohort is used only for this post-selection audit.

On the fixed three-cycle cohort, the candidate reduces HTF field RMSE from **1.1232 K to 1.1149 K** for Cycle 3 · Heat-rejection stage, a **0.73%** reduction, and from **0.8739 K to 0.8614 K** for Cycle 3 · Cooling stage, a **1.42%** reduction. The Cycle 3 · Cooling stage SMA field changes from **1.6900 K to 1.6880 K**, a **0.12%** reduction. The Cycle 3 · Heat-rejection stage SMA field increases from **1.3050 K to 1.3115 K**, a **0.50%** increase. State metrics remain close, with Cycle 3 · Cooling stage SMA state improving **0.13%** and HTF4 state increasing **0.14%**.

The result supports the intended HTF direction while showing a small Cycle 3 · Heat-rejection stage SMA trade-off. It does not close the long-horizon, unseen-material, independent-grid, energy-closure, or experimental-validation boundaries. The candidate remains local and is not promoted to the default checkpoint.
