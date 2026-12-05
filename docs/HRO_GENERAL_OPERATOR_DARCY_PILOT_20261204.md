# HRO-General shared-operator pilot: 2D Darcy flow

**Local research record · 4 December 2026**

## Setup

This bounded pilot checks whether four operator families can train and evaluate through one shared point/query interface. The source is the PDEBench 2D Darcy-flow dataset at beta = 1.0. A seeded contiguous window (case IDs 3026–3153) supplied 90 training, 13 validation, and 25 test cases. The 128×128 fields were sampled on a 32×32 grid. Each model received the same normalized coefficient fields, pressure labels, query coordinates, train/validation/test roles, and 200 optimizer updates. Normalization was fitted on training cases only.

The FNO input used the fixed 8-neighbor inverse-distance rasterization adapter, with exact-node handling; predictions were sampled back at the shared grid coordinates. The other methods used native point queries. HRO-General used weighted point-to-latent attention, one local graph-message layer, two latent-attention blocks, and recurrent time/event-conditioned state updates. Darcy itself is a static map, so this pilot queried one terminal time with no event or control signal.

## Results

Relative L2 and native-unit RMSE are means across 25 held-out cases; the spread column is the standard deviation across those cases, not across random seeds.

| Method | Relative L2 (mean ± case SD) | RMSE (mean ± case SD) | Parameters | Training time |
|---|---:|---:|---:|---:|
| FNO | 0.227 ± 0.087 | 0.0363 ± 0.0273 | 100,529 | 18.5 s |
| HRO-General | 0.401 ± 0.115 | 0.0586 ± 0.0267 | 17,601 | 8.3 s |
| DeepONet | 0.423 ± 0.128 | 0.0617 ± 0.0266 | 2,672 | 1.2 s |
| Graph neural operator | 0.550 ± 0.244 | 0.0727 ± 0.0246 | 6,273 | 59.1 s |

In this Darcy pilot, FNO gives the lowest error. HRO-General is close to DeepONet and has lower error than the graph neural operator under this configuration. The methods also differ substantially in parameter count and CPU time, which makes the complete per-task comparison more informative than a single aggregate ranking.

## Scope and saved evidence

This is one seed and one contiguous subset; it is a pipeline and cost pilot, not the final Darcy score or a cross-PDE conclusion. The remaining planned conditions are diffusion-sorption, radial dam-break shallow-water flow, and the nonuniform Darcy sampling view. All four methods remain scheduled on every condition.

The complete run bundle contains the protocol, exact sample IDs and splits, four checkpoints, per-model metrics, sampled fields, and held-out predictions at `.batch_runtime/hro_general_operator_20261204/darcy_pilot_20261204T195820Z/`. Each checkpoint was reloaded strictly; replay reproduced the saved metrics within 8.4×10⁻⁹ absolute difference. The replay fetched another 37,757,712 bytes through bounded HTTP ranges. The training run and replay made zero physical-solver calls. No arXiv source or GitHub content was changed.
