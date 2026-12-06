# HRO-General: architecture and comparison plan

**Scope frozen 4 December 2026.** HRO is being developed as a geometry- and discretization-aware neural operator. The SMA elastocaloric model remains the principal application; PDEBench provides a compact, cross-equation test of the operator design. This is a study plan, not a claim of benchmark performance.

## Architecture

| Component | HRO-General design | Purpose |
|---|---|---|
| Input | Point or mesh coordinates, field samples, optional boundary features, quadrature weights, and global parameters | Accept different geometries, point counts, and sampling densities |
| Spatial encoder | Weighted point-to-latent attention, optional coordinate-aware graph messages, then latent self-attention | Combine global field context with local mesh structure |
| Dynamics | Recurrent latent update conditioned on elapsed time, controls, and discrete events; persistent memory across updates | Handle unequal time steps and staged transitions |
| Output | Continuous coordinate/time queries that attend to the latent state | Evaluate on query grids that differ from the input discretization |

The existing SMA-specific HRO and checkpoints remain intact. The general branch is additive. Exact initial-value copying is optional and used only when the task defines that identity.

## Shared comparison

Every method runs every task with the same case IDs, train/validation/test roles, visible input fields, output query locations, and update budget. No comparator is selected separately for each task.

| PDEBench condition | Equation behavior | Methods run on it |
|---|---|---|
| 1D diffusion-sorption | Coupled transient transport | HRO-General, FNO, DeepONet, graph neural operator |
| 2D Darcy flow, beta = 1.0 | Static coefficient-to-solution map | HRO-General, FNO, DeepONet, graph neural operator |
| 2D radial dam-break | Transient, multichannel shallow-water flow | HRO-General, FNO, DeepONet, graph neural operator |
| Darcy sampling-transfer view | Same Darcy cases; nonuniform input samples and alternate query points | All four methods, with the same derived views |

HRO, DeepONet, and the graph operator use point/mesh inputs and shared point queries. FNO uses a fixed, training-independent adapter: 8-neighbor inverse-distance rasterization (power 2, exact-node handling), followed by linear or bilinear interpolation back to the shared queries with border extension. The adapter has no fitted parameters. The Darcy view tests sampling and discretization transfer on the same rectangular domain; it is not unseen-geometry generalization.

## Evaluation rules

- Freeze case IDs before fitting. Use condition-level 70/10/20 splits; cap the planned final sample at 256/64/64 trajectories per task. Fit input and output normalization on training cases only.
- Use three seeds for the comparison and a common 200-update cap per method/task/view, with the same modest tuning allowance. The one-seed Darcy run uses a seeded contiguous 128-case window only as a pipeline and cost pilot; it does not replace full-range sampling or the matrix.
- Report per-task relative L2 and RMSE, time-resolved error for transient tasks, parameter count, training time, and peak memory when measurable. Show mean and spread across seeds; retain regressions and failures. Do not use one pooled score to hide task-specific differences.
- There is no SOTA or minimum-score gate. A positive result may be task-specific. Report architecture capability and limitations from the observed per-task evidence.

## Application and release boundary

SMA remains the primary application and demonstration. Reuse existing SMA data only; make no physical-solver calls. The 30/100-cycle display communicates rollout behavior and is not accuracy evidence beyond labeled cycles. Keep benchmark datasets, checkpoints, and raw predictions in local run bundles; publish only reviewed summaries, code, tests and selected figures. Do not edit the arXiv draft.

## Data and compute status

The planned PDEBench files are `1D_diff-sorp_NA_NA.h5` (DaRUS file 133020; 4,217,044,280 bytes), `2D_DarcyFlow_beta1.0_Train.hdf5` (133219; 1,310,724,488 bytes), and `2D_rdb_NA_NA.h5` (133021; 6,626,098,972 bytes). They total 12,153,867,740 bytes. The first three shared-comparator pilots are now complete; every cell used the same four methods and a 200-update cap.

| Pilot | Fixed subset and resolution | Relative L2: HRO / FNO / DeepONet / graph | Replay |
|---|---|---:|---|
| 1D diffusion-sorption | 64 cases, 256 points, 10 future times | 0.0476 / 0.0191 / 0.0819 / 0.0620 | passed |
| 2D Darcy, β = 1.0 | 128 cases, 32×32 grid, static query | 0.4012 / 0.2270 / 0.4235 / 0.5501 | passed |
| 2D radial dam-break | 64 cases, 32×32 grid, 10 future times | 0.0808 / 0.0213 / 0.0877 / 0.0601 | passed |

These are one-seed, bounded-window pilots for pipeline and cost validation,
not final rankings. FNO is strongest on all three pilots; HRO-General is
competitive with the point-set baselines and improves on at least one of them
in each task. The task-specific spread is retained as evidence for the planned
geometry and discretization study. Full run bundles, including checkpoints,
exact sample IDs/splits, sampled fields, held-out predictions, and replay
checks, remain under `.batch_runtime/hro_general_operator_20261204/`.
The compact cross-task summary is archived at
`evidence/local_studies/hro_general_operator_20261204/PILOT_SUMMARY_20261204.md`.
The Darcy result is summarized in `HRO_GENERAL_OPERATOR_DARCY_PILOT_20261204.md`,
the diffusion-sorption result in `HRO_GENERAL_OPERATOR_DIFF_SORP_PILOT_20261204.md`,
and the shallow-water result in `HRO_GENERAL_OPERATOR_SHALLOW_WATER_PILOT_20261204.md`.
The pilots made zero physical-solver calls and did not edit arXiv. Reviewed code and summaries are now included in the public repository; raw run bundles remain local.
The Darcy sampling-transfer view is also complete in
`HRO_GENERAL_OPERATOR_DARCY_SAMPLING_VIEW_20261205.md`: relative L2 is
0.4021 / 0.2454 / 0.4259 / 0.5401 for HRO / FNO / DeepONet / graph. The
three-seed matrix remains pending a separate cost decision.
