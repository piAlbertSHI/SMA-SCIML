# Composite candidate long-horizon execution audit

The selected composite candidate was rolled out for **12 model-only cycles** on the eight existing training and internal-validation cases. A restart at cycle 6 was compared with the direct rollout for all three seeds. No physical solver, training update, or sealed-test case was used.

All three seeds remain finite and the phase state stays within `[0, 1]`. The cycle-12 mean hidden-state norm is **6.69**, compared with **4.57** at cycle 1. The hidden state grows gradually but remains finite in this execution-only check. The cycle-12 SMA state RMS is **290.91 K** and HTF4 state RMS is **291.34 K**. These values describe model rollout behavior and are not long-horizon accuracy claims because no twelve-cycle physical truth is available.

The cycle-6 restart replay is exact for all three seeds and all eight cases, with maximum state and memory differences of zero. The first implementation used the wrong suffix index for the operator's four-state first cycle plus five-state later cycles. That failure is preserved in [failure.json](../evidence/local_studies/hro_composite_long_horizon_20261127_r1/failure.json), and the corrected audit is in [summary.json](../evidence/local_studies/hro_composite_long_horizon_20261127_r2/summary.json).
