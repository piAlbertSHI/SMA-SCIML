# Composite HRO candidate delta localization

The selected `composite_projection_010` continuation was compared with its
matched ordinary continuation on the four archived third-cycle exchange rows.
The comparison uses the saved predictions from all three seeds and does not
recompute candidate selection. It opens the historical test cohort only as a
post-selection audit. No training or physical-solver call was made.

## Aggregate third-cycle field changes

| Case | Channel | Ordinary RMSE (K) | Composite RMSE (K) | Relative change |
|---|---|---:|---:|---:|
| Cycle 3 · Heat-rejection stage Parameter 1 | SMA | 0.8597 | 0.8253 | −4.00% |
| Cycle 3 · Heat-rejection stage Parameter 1 | HTF | 0.8851 | 0.8889 | +0.56% |
| Cycle 3 · Cooling stage Parameter 1 | SMA | 1.5304 | 1.5318 | +0.13% |
| Cycle 3 · Cooling stage Parameter 1 | HTF | 0.6090 | 0.6107 | +0.30% |
| Cycle 3 · Heat-rejection stage Parameter 2 | SMA | 1.6092 | 1.4652 | **−8.55%** |
| Cycle 3 · Heat-rejection stage Parameter 2 | HTF | 1.3009 | 1.2961 | −0.23% |
| Cycle 3 · Cooling stage Parameter 2 | SMA | 1.8173 | 1.7405 | **−3.90%** |
| Cycle 3 · Cooling stage Parameter 2 | HTF | 1.0758 | 1.0721 | −0.38% |

The aggregate SMA gains are concentrated in the Parameter 2 cases. The Parameter 1 cases
remain close to the ordinary continuation, with a small Cycle 3 · Cooling stage increase of
0.13%. HTF changes are within 0.56% in these rows, so the composite objective
does not exchange its SMA gain for a material HTF regression at the aggregate
case level.

## Time and radial localization

The largest Parameter 2 SMA improvements occur at the terminal end of the exchange
window. For Cycle 3 · Heat-rejection stage Parameter 2 the largest mean time-profile improvement is **−0.3345 K
at normalized time 1.00**, and for Cycle 3 · Cooling stage Parameter 2 it is **−0.3049 K at 0.98**.
The corresponding largest radial improvements are **−0.2547 K at radius 0.35**
and **−0.2220 K at radius 0.71**. The largest local regressions are small in
comparison, at **+0.0306 K near radius 0.87** for Cycle 3 · Heat-rejection stage Parameter 2 and **+0.0397 K at
radius 0.99** for Cycle 3 · Cooling stage Parameter 2.

The Parameter 1 Cycle 3 · Cooling stage SMA row is the only material-stage row with a positive aggregate
change. Its maximum radial regression is **+0.0740 K near radius 0.38**, while
the strongest local improvement is **−0.0733 K near radius 0.71**. This is a
localized trade-off rather than a broad drift in the field profile.

Across the three seeds, the Parameter 2 SMA direction is stable. Cycle 3 · Heat-rejection stage improves for
all seeds by 6.31%, 7.39% and 11.95%, while Cycle 3 · Cooling stage improves by 2.19%, 2.44% and
7.08%. The Parameter 1 SMA Cycle 3 · Cooling stage row increases for two seeds and decreases for one,
which is why it is retained as a monitored boundary rather than claimed as a
uniform gain.

## Gradient follow-up

A checkpoint-only radial-window gradient audit tested the same terminal Parameter 2
SMA objective over an inner window (0.20–0.50), an outer-middle window
(0.60–0.85), and their combined middle window (0.25–0.80). The auxiliary
gradient opposes the time-zero entry-field gradient for all three seeds in all
three windows. The mean cosine ranges from **−0.244 to −0.270**, with one
negative base-joint cosine and two positive cosines in the three-seed set for
each window. This supports retaining the active-set protection against the
entry field in any future radial screen. A radial objective without that
protection is not a safe follow-up.

## Decision boundary

This audit supports retaining `composite_projection_010` as the strongest
screened research checkpoint and identifies a focused next experiment. A new
training run should target the Parameter 2 terminal-time and mid-radius region while
protecting the Parameter 1 Cycle 3 · Cooling stage radial profile and both entry channels. The current
candidate remains local and is not promoted to the default model. Unseen
materials, independent grids, long-horizon physical truth, energy closure and
new-design solver confirmation remain open.

Machine-readable evidence is in
[analysis.json](../evidence/local_studies/hro_composite_candidate_delta_20261127_r1/analysis.json),
with the reproducible audit in
[`examples/audit_hro_composite_candidate_delta.py`](../examples/audit_hro_composite_candidate_delta.py).
The gradient follow-up is recorded in
[results.json](../evidence/local_studies/hro_terminal_sma_radial_gradient_20261127_r2/results.json)
and replayed by
[`examples/audit_hro_terminal_sma_radial_gradient_conflict.py`](../examples/audit_hro_terminal_sma_radial_gradient_conflict.py).
