# Composite late-field candidate three-cycle audit

The selected `composite_projection_010` checkpoint was replayed on the historical test cohort after the internal screen had been frozen. The audit includes both fixed three-cycle cases and does not recompute selection. It makes no training or physical-solver call.

On Cycle 3 · Heat-rejection stage, the SMA field RMSE decreases from **1.3050 K to 1.2047 K**, a **7.68%** reduction. On Cycle 3 · Cooling stage, it decreases from **1.6900 K to 1.6489 K**, a **2.43%** reduction. HTF field error is preserved with small reductions, from **1.1232 K to 1.1219 K** for Cycle 3 · Heat-rejection stage and from **0.8739 K to 0.8723 K** for Cycle 3 · Cooling stage. The Cycle 3 · Cooling stage SMA state error decreases **0.32%**, while the Cycle 3 · Heat-rejection stage SMA state error decreases **3.20%**.

This post-selection result addresses the SMA terminal regression observed for the HTF-only candidate while retaining the HTF direction. The candidate remains a local screened checkpoint. Unseen-material, independent-grid, long-horizon physical ownership, energy closure, and experimental or FE validation remain open.
