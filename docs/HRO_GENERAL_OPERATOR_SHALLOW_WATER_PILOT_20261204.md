# HRO-General shared-operator pilot: 2D radial dam-break shallow water

**Local research record · 4 December 2026**

## Setup

This bounded pilot tests the common interface on a transient two-dimensional
radial dam-break shallow-water field from PDEBench. A fixed contiguous window
of 64 cases (IDs 30–93) was sampled from the `2D_rdb_NA_NA.h5` shard. Each
trajectory contains 101 time points on a 128×128 grid; the pilot used the
initial field and predicted ten future snapshots at indices 10, 20, …, 100.
The spatial grid was uniformly downsampled to 32×32, giving 1024 shared query
points. The split was 45 training, 6 validation, and 13 held-out test cases.
All four methods received identical normalized inputs, query coordinates,
times, split roles, and 200 optimizer updates. Normalization used training
cases only.

FNO used the frozen eight-neighbor inverse-distance rasterization adapter and
bilinear interpolation back to the shared queries. HRO-General used weighted
point-to-latent attention, one coordinate-aware graph layer, two latent
attention blocks, and the recurrent time/event-conditioned state update. No
event or control signal was needed for this pilot.

## Results

Relative L2 and native-unit RMSE are means across the 13 held-out cases; the
spread is the standard deviation across cases.

| Method | Relative L2 (mean ± case SD) | RMSE (mean ± case SD) | Parameters | Training time |
|---|---:|---:|---:|---:|
| FNO | 0.0213 ± 0.0029 | 0.02211 ± 0.00336 | 100,529 | 35.0 s |
| Graph neural operator | 0.0601 ± 0.0095 | 0.06242 ± 0.01105 | 6,273 | 34.2 s |
| HRO-General | 0.0808 ± 0.0168 | 0.08399 ± 0.01900 | 17,601 | 30.2 s |
| DeepONet | 0.0877 ± 0.0151 | 0.09119 ± 0.01735 | 2,672 | 3.7 s |

FNO is the strongest model in this 2D pilot. HRO-General remains competitive
with the point-set baselines and is slightly better than DeepONet under the
same budget. Its error is lowest during the middle forecast portion and rises
in the late snapshots, which is a useful diagnostic for the next recurrent
rollout study rather than a reason to hide the result.

## Scope and saved evidence

This is a one-seed, fixed-window pipeline and cost pilot. It does not replace
the planned three-seed matrix, full-range sampling, multichannel extensions,
or unseen-geometry testing. The complete run bundle contains the protocol,
exact IDs and splits, four checkpoints, sampled fields, predictions, and
replay evidence at
`.batch_runtime/hro_general_operator_20261204/shallow_water_pilot_20261204T235705Z/`.
The strict checkpoint replay passed for every model. The run fetched
457,179,136 bytes through bounded HTTP ranges (within the explicitly recorded
768 MiB window allowance), made no full-file download, and made zero
physical-solver calls. No arXiv source or GitHub content was changed.
