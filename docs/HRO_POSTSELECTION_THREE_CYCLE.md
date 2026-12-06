# Post-selection three-cycle audit

The selected `multi_constraint_projection_010` continuation was evaluated after selection on the historical test cohort, including the two fixed three-cycle cases. The test cohort was not used to select the candidate, and no training or physical-solver call was made.

Evidence: [audit summary](../evidence/local_studies/hro_postselection_three_cycle_20261127_r1/summary.json).

## Fixed three-cycle comparison

The reference is ordinary continuation from the same archived control checkpoints. Values are pooled over the two three-cycle cases and averaged over three seeds.

| Endpoint | Ordinary continuation | Selected candidate | Relative change |
|---|---:|---:|---:|
| Cycle 3 · Heat-rejection stage SMA field RMSE (K) | 1.3050 | 1.1926 | −8.61% |
| Cycle 3 · Heat-rejection stage HTF field RMSE (K) | 1.1232 | 1.1363 | +1.16% |
| Cycle 3 · Cooling stage SMA field RMSE (K) | 1.6900 | 1.6467 | −2.56% |
| Cycle 3 · Cooling stage HTF field RMSE (K) | 0.8739 | 0.8932 | +2.22% |
| Cycle 3 · Cooling stage SMA state RMSE (K) | 1.1433 | 1.1387 | −0.40% |
| Cycle 3 · Cooling stage HTF4 state RMSE (K) | 0.3475 | 0.3302 | −4.98% |

The candidate therefore improves the targeted SMA trajectory and the Cycle 3 · Cooling stage HTF state, but it does not yet improve the HTF field reconstruction in the third cycle. The HTF-field regression is consistent across the three seeds and is not hidden by a single-seed average. This is a diagnostic result, not evidence that the candidate is universally better.

## Material split and next action

At Cycle 3 · Cooling stage, the Parameter 2 SMA field improves for all three seeds (approximately −3.5%, −4.5%, and −5.1%), while its HTF field increases by approximately 3.8%, 1.7%, and 1.1%. The Parameter 1 HTF field also increases in all three seeds. The next low-cost experiment should therefore target a late HTF auxiliary objective while retaining the same base and entry-field protected gradients.

The candidate remains a non-default checkpoint. Energy closure, unseen-material transfer, independent-grid transfer, and independent experimental/FE validation remain open.
