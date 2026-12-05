# HRO-General shared-operator pilot: 1D diffusion-sorption

**Local research record · 4 December 2026**

## Setup

This bounded pilot applies the common point/query interface to a transient
one-dimensional diffusion-sorption task from PDEBench. A fixed contiguous
64-case window (case IDs 9829–9892) was downsampled from 1024 to 256 spatial
points. The initial field was supplied as input and the models predicted ten
future snapshots at normalized times 0.1–1.0. The split was 45 training, 6
validation, and 13 held-out test cases. All four methods received the same
normalized data, coordinates, query times, and 200 optimizer updates; input
and target normalization used training cases only.

FNO used the frozen eight-neighbor inverse-distance rasterization adapter and
linear interpolation back to the shared point queries. HRO-General used its
weighted point-to-latent encoder, local graph message, latent attention blocks,
and event/time-conditioned recurrent state. No event or control signal was
needed for this task.

## Results

Relative L2 and native-unit RMSE are means across the 13 held-out cases; the
spread is the standard deviation across cases.

| Method | Relative L2 (mean ± case SD) | RMSE (mean ± case SD) | Parameters | Training time |
|---|---:|---:|---:|---:|
| FNO | 0.0191 ± 0.0038 | 0.00724 ± 0.00118 | 8,225 | 8.9 s |
| HRO-General | 0.0476 ± 0.0104 | 0.01809 ± 0.00354 | 17,297 | 10.5 s |
| Graph neural operator | 0.0620 ± 0.0082 | 0.02357 ± 0.00213 | 5,953 | 7.9 s |
| DeepONet | 0.0819 ± 0.0102 | 0.03114 ± 0.00264 | 2,384 | 2.1 s |

FNO has the lowest error in this transient 1D pilot. HRO-General is the
second-best method and improves on both point-set baselines under the shared
configuration. Its time-resolved error decreases strongly after the first
forecast step and remains below the two point-set baselines for the later
snapshots.

## Scope and saved evidence

This is a one-seed, contiguous-window pilot for pipeline and cost validation.
It is not a final score, a three-seed estimate, or evidence of unseen-material
generalization. The full run bundle contains the protocol, exact IDs and
splits, four checkpoints, sampled fields, predictions, and replay evidence at
`.batch_runtime/hro_general_operator_20261204/diff_sorp_pilot_20261204T202329Z/`.
Strict checkpoint reload reproduced all reported metrics exactly in the saved
replay. The run fetched 46,137,344 bytes through bounded HTTP ranges and made
zero physical-solver calls. No arXiv source or GitHub content was changed.
