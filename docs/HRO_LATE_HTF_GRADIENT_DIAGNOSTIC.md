# HRO late-HTF gradient diagnostic

The audit in `evidence/local_studies/hro_late_htf_gradient_conflict_20261127_r1` measures local parameter-gradient alignment at nine archived checkpoints. It uses the six fitting cases, eight native time snapshots, and 51 radial query locations. It performs autograd only and records zero optimizer updates, zero physical-solver calls, no validation scoring, and no sealed-test access.

The Parameter 2 late-HTF auxiliary objective has positive mean alignment with the entry-field objective for all three seeds. The control checkpoint cosines are 0.195, 0.260, and 0.180, with mean 0.212. This supports protecting the time-zero field objective during a late-HTF refinement.

Alignment with the full joint objective is weaker and seed-dependent. The control values are 0.157, 0.465, and -0.054, with mean 0.189. One seed therefore has a local conflict with the base objective. The Parameter 2 field-only relation is also mixed, with values -0.045, 0.309, and -0.191. The diagnostic does not establish causal improvement and does not replace held-out performance gates.

The next registered screen uses the Parameter 2 late-HTF field objective with both the base joint and entry-field gradients protected. It compares projection strengths 0.05 and 0.10 across the existing three seeds, with 120 continuation updates per branch. The screen remains a candidate-selection experiment and does not promote a checkpoint without passing all state, entry, material-field, three-seed, and exact-replay gates.
