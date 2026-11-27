# HTF candidate error localization

The saved three-cycle predictions were compared pointwise for the ordinary continuation and `htf_multi_constraint_projection_010`. This audit uses no new inference or training call. It identifies where the post-selection change occurs in time and radius.

The small c3s2 SMA regression is concentrated in the recAS condition. Its pooled field error increases **0.73%** for recAS, while recA improves **0.28%**, giving the combined c3s2 change of **+0.50%**. For recAS c3s2 SMA, the largest mean time-local regression occurs at the terminal normalized time **1.00**, with a **+0.043 K** RMSE change. The largest radial regression is near normalized radius **0.41**, with a **+0.029 K** change. The strongest local improvement appears around normalized time **0.47** and radius **0.81**.

The HTF improvement is concentrated in the late portion. For recAS c3s4 HTF, the pooled field error decreases **1.62%**. The largest mean time-local improvement occurs at terminal time **1.00**, with a **−0.060 K** change, and the largest radial improvement is near radius **0.98**, with a **−0.041 K** change. c3s2 recAS HTF decreases **0.91%**, also with its strongest improvement at terminal time. Early HTF positions can still regress locally, so the candidate should be evaluated with terminal-time and center/outer-radius diagnostics in the next refinement.

The localization supports retaining the HTF candidate as a diagnostic checkpoint while keeping the SMA late-terminal recAS point as an explicit follow-up objective. No default model promotion is made from this audit.
