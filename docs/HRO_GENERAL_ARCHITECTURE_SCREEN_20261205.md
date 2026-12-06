# HRO-General architecture screen

**Local research record · 5 December 2026**

## Question and protocol

This screen asks whether short, targeted architecture changes can improve HRO-General on the same four PDEBench conditions used in the initial operator pilot. Every method ran on every condition: HRO-General, FNO, DeepONet, and the graph operator. The matched confirmation compared the original HRO configuration, a capacity-balanced configuration, and capacity balance with a local query skip. Each run used the saved case selection and split, training-only normalization, the same 200-update cap, and one deterministic seed per method. The FNO, DeepONet, and graph operator initializations were held fixed across HRO variants. No PDEBench source was downloaded during the matched confirmation; selected fields were reused from local run bundles. Physical-solver calls: zero.

The four conditions are 1D diffusion-sorption, 2D Darcy flow, 2D radial dam-break shallow water, and a nonuniform-input/alternate-query view of the same Darcy cases. The last condition tests sampling transfer on one rectangular domain; it is not unseen-geometry generalization.

## Matched results

Values are held-out mean relative L2. Lower is better. These are one-seed screening results, not final benchmark estimates.

| Condition | HRO control | HRO capacity-balanced | HRO local query skip | FNO | DeepONet | Graph operator |
|---|---:|---:|---:|---:|---:|---:|
| 1D diffusion-sorption | 0.03680 | 0.03299 | **0.02943** | **0.01832** | 0.07756 | 0.06130 |
| 2D Darcy, β=1.0 | 0.39617 | 0.39508 | **0.33439** | **0.22963** | 0.42614 | 0.54644 |
| 2D shallow water | 0.06978 | 0.06249 | **0.05303** | **0.01885** | 0.08515 | 0.06396 |
| Darcy, nonuniform input/query view | 0.40843 | 0.40178 | **0.31455** | **0.20401** | 0.42355 | 0.56733 |

The follow-up relative-coordinate local-attention variant gives 0.02983,
0.34197, 0.05388, and 0.33317 on the same four conditions, respectively.
It is slightly worse than the ordinary local-skip path on all four conditions,
so it is retained as a negative ablation rather than the current candidate.
All four follow-up checkpoints replayed exactly; the
Darcy replay maximum metric difference was below 5×10⁻⁹.

The local query skip is the best of the tested HRO configurations on all four conditions. Relative to the matched HRO control, it reduces relative L2 by about 20% on diffusion-sorption, 16% on Darcy, 24% on shallow water, and 23% on the Darcy sampling view. It also leads the two point-set baselines on each condition. It does not outperform FNO on any condition.

The capacity increase alone gives small or inconsistent gains. It raises the 2D HRO model from 17,601 to 100,865 parameters, close to the 100,529-parameter FNO, but does not close the error gap. The 1D capacity configuration has 99,969 parameters while 1D FNO has 8,225, so capacity is not matched on diffusion-sorption. Adding a direct time-conditioned decoder path did not improve the matched control consistently and did not beat FNO.

## Local-field and objective follow-up

The next low-cost screen combined the weighted local query skip with the raw
input field gathered at each query stencil. With the same 200-update protocol
and the same four-model comparison, the combined path obtained these held-out
relative L2 values:

| Condition | HRO combined local path | FNO | DeepONet | Graph operator |
|---|---:|---:|---:|---:|
| 1D diffusion-sorption (MSE objective) | 0.02530 | 0.01832 | 0.07756 | 0.06130 |
| 2D Darcy, β=1.0 | 0.32927 | 0.22963 | 0.42614 | 0.54644 |
| 2D shallow water | 0.04883 | 0.01885 | 0.08515 | 0.06396 |
| Darcy, nonuniform input/query view | 0.21733 | 0.14659 | 0.35657 | 0.33997 |

The combined path improves the ordinary local-skip result on all four tasks,
with the clearest absolute gain on the alternate Darcy view. It remains behind
FNO on every completed condition. Switching the whole comparison to a per-case
relative-L2 training objective on diffusion-sorption reduces HRO to 0.01551 and
FNO to 0.01008; the ranking is unchanged. A time-gated initial-field residual
was also tested after correcting baseline reinjection for the combined variant.
It scored 0.07525 and is discarded as a candidate under this short protocol.

On the alternate Darcy view, widening only the local stencil from 8 to 16 and
then 24 neighbors reduced HRO to 0.21212 and 0.21062, respectively, while the
FNO score remained 0.14659. The 24-neighbor result is the best short-screen
HRO value on this view, but the 16-neighbor version is the better cost-aware
choice because the extra improvement is only 0.00150 relative L2 for a larger
local gather.

As a first density-transfer check, the 16-neighbor version was rerun with 256
input samples and 1024 continuous query points. HRO scored 0.20966 and FNO
0.15486, compared with 0.21212 and 0.14659 under the 512/512 view. The HRO
score stayed stable while the FNO score changed with the rasterization view;
this is useful transfer evidence, but it is not a held-out geometry benchmark.

Increasing the shared diffusion-sorption budget from 200 to 400 updates lowered
HRO from 0.01551 to 0.01056, while FNO also improved from 0.01008 to 0.00662.
The extra updates therefore improve convergence but do not change the ranking.
The 400-update run is retained as a budget-sensitivity result, not as the main
screen because it costs roughly twice as much CPU.

Two temporal variants were also screened on the same diffusion-sorption split.
A direct time-conditioned branch combined with the local path scored 0.01825;
a learned time gate on the local path scored 0.01675. Both are worse than the
ungated local path at 0.01551, so they remain negative ablations.

## Transient residual diagnostic

A separate residual-output screen was run on the two transient tasks. The first implementation mixed input and target normalization scales; those scores are invalid and retained only as failed implementation evidence. After correcting the baseline conversion, the residual-only HRO scored 0.12835 on diffusion-sorption and 0.10789 on shallow water. Both are worse than the capacity HRO and FNO. The residual path therefore does not advance as a candidate in its current form. Static Darcy was not given a transient residual head.

## Interpretation

The cross-PDE pilot supports a limited, useful result: a coordinate-local query path makes HRO substantially better than the tested point-set baselines, including when the input samples and query points differ. Simple parameter-count matching and a direct time branch were insufficient to match FNO on the current rule-grid tasks. This is evidence for a promising geometry-aware design direction, not evidence that HRO-General is generally more accurate than spectral operators.

The current HRO candidate is the combined local path, with 16-neighbor local
stencils as the cost-aware transfer setting and per-case relative-L2 training as
a task-specific option for transient fields. The evidence supports a
geometry-aware improvement, not a general accuracy claim: FNO remains stronger
on every completed condition. The next useful screen should therefore target
input/query transfer rather than add width: vary point density or mesh while
keeping all four models, the split, and the update budget matched. Such a result
must be reported as transfer evidence and should not be called unseen-geometry
generalization unless the geometry itself is held out.

## Reproduction and evidence

The model variants are selected with `HRO_GENERAL_VARIANT` in the PDEBench pilot scripts. Existing sampled fields can be reused with `HRO_GENERAL_DATA_SOURCE_DIR`; the sampling counts are controlled by `HRO_GENERAL_INPUT_POINTS` and `HRO_GENERAL_QUERY_POINTS`. The matched matrix is under `.batch_runtime/hro_general_operator_20261204/matched_seed_screen_20261205/`; the relative-coordinate follow-up is under `.batch_runtime/hro_general_operator_20261204/relative_local_screen_20261205/`; the corrected residual diagnostic is under `.batch_runtime/hro_general_operator_20261204/residual_corrected_screen_20261205/`. The combined local-path runs are `darcy_capacity_local_skip_field_20261205T130232Z`, `shallow_water_capacity_local_skip_field_20261205T130840Z`, `diff_sorp_capacity_local_skip_field_20261205T131610Z`, and `darcy_sampling_capacity_local_skip_field_20261205T125934Z`. The 16- and 24-neighbor Darcy sampling runs are `darcy_sampling_capacity_local_skip_field_wide_stencil_20261205T134700Z` and `darcy_sampling_capacity_local_skip_field_wider_stencil_20261205T135203Z`; the 256-input/1024-query transfer run is `darcy_sampling_capacity_local_skip_field_wide_stencil_20261205T143600Z`. The relative-L2 diffusion run is `diff_sorp_capacity_local_skip_field_20261205T132033Z`. The corrected residual run is `diff_sorp_capacity_local_skip_field_residual_20261205T133019Z`; the earlier baseline-reinjection failure remains separately retained. All completed comparison runs passed checkpoint replay, and no run called a physical solver.

This release packages the reviewed HRO-General code, protocols and numerical summaries for the public repository. It does not modify the arXiv manuscript or publish raw run bundles.
