# HRO-General cross-PDE pilot summary

All four methods ran on every completed task under the same 200-update cap,
case-level split rule, training-only normalization, and shared query points.
The pilot made zero physical-solver calls and no GitHub or arXiv changes.

| Task | HRO-General | FNO | DeepONet | Graph operator | Replay |
|---|---:|---:|---:|---:|---|
| 1D diffusion-sorption | 0.0476 | 0.0191 | 0.0819 | 0.0620 | passed |
| 2D Darcy β=1.0 | 0.4012 | 0.2270 | 0.4235 | 0.5501 | passed |
| 2D radial dam-break | 0.0808 | 0.0213 | 0.0877 | 0.0601 | passed |
| Darcy sampling-transfer view | 0.4021 | 0.2454 | 0.4259 | 0.5401 | passed |

The values are held-out relative L2 means from one fixed pilot window per task.
FNO is strongest on all four pilot conditions. HRO-General remains
competitive with the point-set baselines and exposes a reusable geometry,
query, and recurrent-state interface. The raw bundles, checkpoints, selected
fields, predictions, and strict replay checks remain under
`.batch_runtime/hro_general_operator_20261204/`.

These results are implementation and cost evidence. They are not a final
three-seed ranking, a claim of SOTA, or unseen-domain validation. The
sampling-transfer row is a separate diagnostic on the same Darcy physical
domain, not an unseen-geometry result.
