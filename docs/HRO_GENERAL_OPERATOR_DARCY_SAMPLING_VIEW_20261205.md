# HRO-General sampling-transfer diagnostic: 2D Darcy flow

**Local research record · 5 December 2026**

## Setup

This diagnostic reuses the completed Darcy pilot's 128 cases, exact
train/validation/test split, and 32×32 source fields. It does not download
PDEBench again. Each model receives the same 512-point irregular subset of the
observed mesh as input and predicts pressure at the same 512 continuous query
points drawn over the original rectangular domain. Input points were selected
with a recorded radial density bias; query values were obtained by bilinear
interpolation of the saved full-grid pressure labels. The update budget,
training-only normalization, and model configurations match the base Darcy
pilot.

FNO still uses the frozen point-to-grid adapter before returning values at the
continuous queries. HRO-General and the graph operator use the irregular input
coordinates directly, while DeepONet uses the same branch/trunk point/query
view.

## Results

Relative L2 and native-unit RMSE are means across the 25 held-out cases; the
spread is the standard deviation across cases.

| Method | Relative L2 (mean ± case SD) | RMSE (mean ± case SD) | Parameters | Training time |
|---|---:|---:|---:|---:|
| FNO | 0.2454 ± 0.0819 | 0.04140 ± 0.03207 | 100,529 | 22.3 s |
| HRO-General | 0.4021 ± 0.1437 | 0.05922 ± 0.02550 | 17,601 | 9.2 s |
| DeepONet | 0.4259 ± 0.1824 | 0.06220 ± 0.02591 | 2,672 | 1.5 s |
| Graph neural operator | 0.5401 ± 0.2451 | 0.07360 ± 0.02640 | 6,273 | 31.7 s |

FNO remains strongest under the sparse/alternate-query view. HRO-General is
essentially unchanged relative to the regular-grid Darcy pilot and remains
slightly better than DeepONet and clearly better than the graph operator. The
small FNO increase is consistent with the cost of reconstructing a regular
grid from sparse observations; this view therefore exercises the intended
sampling-transfer behavior without changing the physical domain or labels.

## Scope and saved evidence

This is a one-seed diagnostic on the same Darcy cases and rectangular domain.
It is evidence about input/query discretization handling, not unseen-geometry,
material, or PDE generalization. The complete bundle is at
`.batch_runtime/hro_general_operator_20261204/darcy_sampling_view_20261205T002638Z/`.
It contains the deterministic point selections, exact split, four checkpoints,
predictions, and replay evidence. Strict checkpoint replay passed for all
models. The run reused local arrays, fetched zero new bytes, made zero
physical-solver calls, and changed neither arXiv nor GitHub.
