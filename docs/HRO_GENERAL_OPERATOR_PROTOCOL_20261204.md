# HRO general-operator design and comparison protocol

**Frozen internal protocol · 4 December 2026 · No manuscript edits or physical-solver runs in this phase**

## Research focus

Develop HRO as a geometry- and discretization-aware recurrent neural operator. The SMA elastocaloric model remains the main application and visual case study. Public PDE benchmarks provide a compact cross-task comparison, not a requirement to outperform every baseline.

## Architecture target

| Layer | Frozen design | Capability exercised |
|---|---|---|
| Input representation | Point/mesh samples carry coordinates, field values, optional boundary features, and quadrature weights; global parameters and controls remain separate. | Variable point counts, nonuniform sampling, and explicit geometry conditioning. |
| Spatial encoder | Weighted set-to-latent cross-attention, with optional local graph residual messages. Preserve the existing latent Transformer as the global processor. | Global coupling plus local spatial detail without tying the core to one raster size. |
| Recurrent dynamics | Shared latent update receives elapsed time, controls, and an event token. A persistent memory is carried between updates; event transitions are learned and reported explicitly. | Variable time steps and staged/restarted dynamics. |
| Field decoder | Continuous coordinate/time queries attend to latent state. Keep the modal decoder as an optional regular-grid path; preserve initial/boundary values exactly only when the supplied data define that identity. | Query grids may differ from input grids; avoid imposing unsupported physical identities. |

The first implementation adds the geometry-aware point-set interface and event/time-conditioned recurrent update around the existing latent-attention design. It does not replace the whole model or add unrelated mechanisms at once. The local graph path is retained as an ablation unless the initial smoke comparison shows it is needed.

## Shared comparison matrix

Every listed method is evaluated on every selected task, using the same case IDs, train/validation/test roles, query locations, and training-update budget. No per-task cherry-picking of the strongest comparator.

| Method | Representation / adapter |
|---|---|
| HRO-General | Native point/mesh input and arbitrary-coordinate query output; event-conditioned memory. |
| FNO | Regular-grid operator; inputs use fixed 8-neighbor inverse-distance rasterization with power 2, exact-node handling, and predictions return to shared query points by linear/bilinear interpolation with border extension. The adapter is training-independent and has no fitted parameters. |
| DeepONet | Branch input function plus coordinate/time trunk queries; same visible input fields and output queries. |
| Graph neural operator | Coordinate graph with a fixed, documented neighbor rule; native point/mesh queries. |

Frozen task set: (1) PDEBench 1D diffusion-sorption, (2) 2D Darcy flow at beta 1.0, and (3) the 2D radial dam-break shallow-water task. The tasks cover a coupled transient 1D system, a static 2D coefficient-to-solution map, and a multichannel transient 2D flow. Add a nonuniform-input / alternate-query sampling view of Darcy using the same sample IDs. Every method runs every one of these four evaluation conditions. The Darcy geometry view is a discretization-transfer diagnostic on the same rectangular physical domain, not a claim of unseen-domain generalization.

The frozen files and checksums are PDEBench `1D_diff-sorp_NA_NA.h5` (DaRUS file 133020, MD5 `9d466d1213065619d087319e16d9a938`), `2D_DarcyFlow_beta1.0_Train.hdf5` (133219, MD5 `81694ed31306ff2e5f6b76349b0b4389`), and `2D_rdb_NA_NA.h5` (133021, MD5 `75d838c47aa410694bdc912ea7f22282`). Measured file sizes total 12,153,867,740 bytes. The official PDEBench downloader identifies these files and lists the full PDE-family download sizes; the individual selected shards are smaller than downloading every parameter shard.

## Evaluation and reporting

- Freeze sample IDs before fitting. Use a deterministic condition-level 70/10/20 train/validation/test split, capped at 256/64/64 trajectories per task when the shard is larger; fit normalizers on training samples only. For the Darcy sampling-transfer view, preserve the same case split and derive nonuniform input/query points from each field using a recorded seed.
- One seed is for implementation smoke checks. The compact final matrix targets three seeds per method/task, with an identical 200-update cap and a modest, equal tuning allowance. Report any exception explicitly.
- Report relative $L_2$, RMSE in native units where meaningful, error across time for evolving fields, parameter count, training time, and peak memory when measurable. Include per-task rows and the full mean/standard deviation; no pooled score may hide a task-specific regression.
- No minimum score or SOTA gate is imposed. The study is ready to report when every planned cell has a result or a documented technical/data failure, checkpoints replay, splits are auditable, and negative as well as positive results are retained.
- SMA remains the primary application display. Reuse existing physical data; make no new physical-simulation calls in this phase. The existing 30/100-cycle projection remains a rollout demonstration, not accuracy evidence beyond available labels.

## Compute and artifact boundary

Run a one-seed pilot on the smallest selected task first and estimate the full CPU cost. Any planned aggregate run exceeding two hours requires a separate user budget approval. Store raw datasets, checkpoints, logs, and predictions together under `.batch_runtime/hro_general_operator_20261204/<run>/`; store the compact protocol, summaries, and presentation figures under `evidence/local_studies/hro_general_operator_20261204/`. Do not add benchmark data or raw checkpoints to Git, push to GitHub, or edit any arXiv/manuscript source in this phase.

