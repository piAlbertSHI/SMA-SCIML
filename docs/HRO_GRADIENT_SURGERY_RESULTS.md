# HRO gradient-constrained temporal refinement

## Decision

The multi-constraint continuation screen selected `multi_constraint_projection_010` as the strongest candidate under the registered gates. It is a candidate checkpoint only; the default model was not replaced or promoted.

The candidate adds a recAS late-time SMA objective while projecting its update against both the base joint objective and the time-zero entry-field objective. This addresses the failure mode found in the preceding single-constraint screen, where late SMA improved but the entry SMA/HTF gate regressed.

## Evidence

- [Multi-constraint protocol and summary](../evidence/local_studies/hro_multiconstraint_gradient_surgery_screen_20261127_r1/summary.json)
- [Selected candidate protocol](../evidence/local_studies/hro_multiconstraint_gradient_surgery_screen_20261127_r1/multi_constraint_projection_010/s20261121/protocol.json)
- [Single-constraint failed screen](../evidence/local_studies/hro_gradient_surgery_screen_20261127_r2/summary.json)
- [Constraint-gradient diagnosis](../evidence/local_studies/hro_gradient_surgery_constraint_diagnostic_20261127_r1/diagnostic.json)

The screen used six existing fitting cases, two internal validation cases, three seeds, and 120 appended AdamW updates per branch at a fixed learning rate of `3e-5`. It made zero physical-solver calls and did not open the sealed test cases. Every new checkpoint replayed exactly under the fixed single-thread execution contract.

## Internal validation result

Values below are arithmetic means over the three seeds. The reference is the ordinary continuation from the same archived control checkpoints.

| Metric | Ordinary continuation | Projection 0.05 | Projection 0.10 |
|---|---:|---:|---:|
| recAS late SMA RMSE (K) | 1.0851 | 1.0391 | **0.9954** |
| recAS late SMA change | — | −4.24% | **−8.27%** |
| maximum state-block regression | — | +0.087% | **+0.088%** |
| SMA entry RMSE (K) | 0.6396 | 0.6340 | **0.6311** |
| HTF entry RMSE (K) | 0.2222 | 0.2136 | **0.2079** |
| recA future-field RMSE (K) | 0.6212 | 0.6199 | **0.6164** |
| recAS future-field RMSE (K) | 0.9676 | 0.9600 | **0.9513** |

Both multi-constraint candidates passed all gates. The 0.10 candidate was selected by the lower late-SMA error. The result is an internal validation improvement, not evidence of unseen-material transfer, independent-grid generalization, energy closure, or third-cycle accuracy.

## Why the second constraint was required

The local gradient diagnosis found a negative late-SMA/entry-field cosine for all three seeds (`−0.239`, `−0.306`, and `−0.285`). Projecting only against the joint gradient therefore left a direction that could still increase entry error. The multi-constraint projection removes the auxiliary component opposing either protected objective, using an active-set projection rather than sequential ad-hoc clipping.

## Next gate

Before any default-model promotion, evaluate the selected candidate on an independently frozen multi-cycle/third-cycle protocol and retain the same entry, state, material-field, replay, and no-solver gates. The current screen intentionally keeps the historical sealed test cases closed.
