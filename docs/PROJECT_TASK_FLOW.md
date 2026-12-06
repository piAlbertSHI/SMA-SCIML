# SMA-SCIML continuous task flow

**Ledger version:** 2026-12-03 / `flow-20261203-07`
**Repository:** `SMA-SCIML`
**Working branch:** `codex/hro-sma-rollout-repair`
**Current local checkpoint:** verify with `git log -1 --oneline`; the commit hash is recorded only in the change log after each local checkpoint.
**GitHub policy:** maintain the approved public showcase surface and synchronize only the curated files plus the complete committed history. Do not change visibility, rewrite history or push unrelated worktree artifacts without explicit authorization.

This file is the recovery point for long, multi-stage work. After a context compression, restart, or handoff, read this file before interpreting an old conversation or starting a computation. A task marked `VERIFIED`, `COMMITTED`, `REJECTED`, or `SUPERSEDED` must not be rerun merely because an older message describes it as pending.

## 0. Current execution pointer

This pointer is the first place to read after context compression. It is deliberately short and operational; the detailed evidence and history remain below.

- **Last verified checkpoint:** WP4 quarantine audit r3 is committed; WP5 evidence-readiness r2 is verified; WP6 evidence-readiness r6 is committed in `ab1482d`; grid/geometry boundary audit is committed in `71d4c5c`.
- **Current action:** the WP4 report consistency recheck, fixed-weight operator ensemble audit, residual localization, interface contract audit, protected-readout design, fixed-strength readout pre-screen and advanced-operator boundary audit are verified. The readout and advanced-operator results remain exploratory and no candidate is promoted. Public synchronization is the current bookkeeping task; it does not promote any exploratory candidate.
- **Next eligible research action:** `P2-OPERATOR-READOUT-INDEPENDENT-VALIDATION` remains input-blocked until an independent frozen validation cohort is available. The contract-safe readout implementation is present locally, with a deterministic smoke check and exact entry preservation. No fitting screen may use the reused OOF labels for selection. Do not rerun any operator training or comparison. Any later screen over two hours needs a concrete budget approval first. Full material calibration, failure linkage, long-horizon physical accuracy, energy closure, and independent uncertainty calibration remain input-gated.
- **Hard stops:** longer-horizon physical accuracy, field-to-energy/COP claims, unseen material or geometry transfer, and full SMA calibration require new physical exports, independent labels, or a user-approved budget. They are not substitutes for a model-only experiment.
- **No-repeat rule:** if a task appears in the completed table or has a `verification.json` whose checks all pass, do not regenerate it to recover context. WP5 evidence-readiness is complete, and its untracked report/evidence are not a request to commit WP5. WP6 evidence-readiness is already committed in `ab1482d`; both spread/error audits are verified. OOF r1 is superseded for its duplicate-row export defect; use only the unique-row r2 result.

### Compression recovery decision order

1. Read this pointer, the completed/open tables, and the latest change-log entry.
2. Check `git status --short --branch` and identify any foreground process. Reuse a live process/session if one exists; otherwise do not invent one.
3. For the first candidate task, inspect its protocol, summary, verification record and output directory before changing code or launching anything.
4. If the task is complete, move to the next queue item. If only its report or commit is missing, finish that bookkeeping step and record it here.
5. If the task is genuinely open, append a per-task record before execution with frozen inputs, budget, solver policy and completion gate.
6. After exit, record the result, failure diagnosis if applicable, verification path and local commit before selecting another task.

### Dynamic queue rules

- A completed task is removed from the ordered open queue and retained in the completed or transition table.
- A failed run stays in the queue as a preserved diagnosis until a specific repair is written; a blind retry is forbidden.
- A new hypothesis gets a new task ID or revision and a unique output directory. It never reuses an old directory.
- A task can be split into `AUDIT`, `REPAIR`, `RUN`, `VERIFY` and `COMMIT` subtasks when that prevents a context-compression ambiguity.
- User decisions, data requirements and budget approvals are recorded as state transitions, not inferred from old chat text.

## 1. Restore protocol after context compression

Run these checks in order:

1. Read this ledger from top to bottom.
2. Read the latest `docs/PROJECT_STATUS.md` and the report named in the relevant task row.
3. Inspect `git status --short --branch`; preserve unrelated changes and never stage the whole worktree.
4. Check for a live process. If one exists, identify its exact PID/session and reuse it; do not launch a second copy.
5. For any proposed experiment, open its `protocol.json`, `summary.json`, and `verification.json` (or the equivalent audit record) before deciding that it is unfinished.
6. Compare the requested work with the task IDs below. If an ID is already complete, move to the next open ID or perform only the missing documentation/audit step.
7. Write a new ledger entry before starting a new computation. The entry must state the input data, expected output directory, budget, solver-call policy, and completion gate.

The ledger is authoritative for workflow state. Historical chat text is context only and can be stale.

## 2. Non-repeat and evidence rules

### Completion states

- `OPEN`: planned but not started.
- `ACTIVE`: a foreground process is currently running; its PID and session are recorded in the entry.
- `VERIFY_PENDING`: the run exists but replay, hash, or gate checks are incomplete.
- `VERIFIED`: the result exists, the independent verification passed, and no required scientific gate is missing for the stated claim.
- `COMMITTED`: the relevant source, evidence, and report have been committed locally.
- `REJECTED`: the candidate was tested and failed its stated gate; preserve it as a negative result and do not rerun without a new hypothesis.
- `SUPERSEDED`: a newer evidence revision replaced the record; retain the old record as history.
- `BLOCKED_INPUT`: the next step requires user data, an approved physical-simulation budget, or a missing external artifact.

### A task may advance only when

- its output directory and protocol are unique;
- the result summary and verification record agree;
- the relevant checkpoint replay or deterministic recomputation passes;
- the run did not read sealed calibration/test data outside its protocol;
- physical solver calls equal the protocol declaration;
- the result is written into this ledger and the appropriate project report.

If only the report is written, the task is not complete. If only a model checkpoint exists, the task is `VERIFY_PENDING`.

### Do not repeat these actions

- Do not rerun the matched six-fold FNO2D comparison. It is complete and verified (18 fits, 139.3 minutes, zero physical-solver calls).
- Do not rerun the four-fold eight-case FNO2D capacity comparison. It is a historical completed screen.
- Do not rerun the FNO2D Parameter 2 localization, side-state range, pressure-support, or log-pressure diagnostics unless a new, explicitly stated hypothesis changes the protocol.
- Do not rerun HRO or multicycle training simply to regenerate a chart; use the saved checkpoints and predictions first.
- Do not restart a process because a tool call yielded a session ID. Reuse the original foreground session until natural exit.
- Do not treat a stale report sentence as evidence that an already completed experiment is pending. Check the evidence directory and verification record.

## 3. Execution and budget contract

- Existing data only unless a task is explicitly approved for new data.
- No physical simulation reruns for WP2–WP4 learning audits unless the user approves the required budget.
- Runs estimated at **two hours or less** may start directly when they are within the current objective.
- Runs estimated at **more than two hours** require a concrete user approval stating the number of fits, updates, expected CPU time, data split, and solver-call policy.
- Use one real foreground process, one session, and one natural wait. No timer, watchdog, background monitor, polling loop, heartbeat automation, or deliberate retry.
- After a nonzero exit or failed gate: preserve the failed evidence, diagnose the cause, apply a targeted repair, and verify the repair before any new run.
- Use `Parameter 1` and `Parameter 2` in reports, figures, filenames, and user-facing explanations. Internal legacy aliases may remain in source compatibility code but must not leak into presentation artifacts.

## 4. Current state ledger

### Completed or verified work

| ID | State | Evidence / report | Result that must not be rerun |
|---|---|---|---|
| `WP2-SCALAR-RELIABILITY` | `VERIFIED` | `docs/WP2_SCALAR_RELIABILITY.md` and its linked audit records | Scalar proxy baselines, split checks, and replay checks are complete. |
| `P1-WP2-FAILURE-LINKAGE` | `VERIFIED-OPEN-BOUNDARY` | `docs/WP2_FAILURE_LABEL_LINKAGE.md`, `evidence/local_studies/wp2_failure_linkage_boundary_20261203_r1/verification.json` | Static failure labels are internally joined, but the current 63-case scalar snapshot has no bound labels and has zero case/signature overlap with the 12-case HRO state-field cohort. Physical-invalid, execution-domain and non-exportable negatives remain separate; no HRO failure prediction is authorized. |
| `P1-WP5-EVIDENCE-READINESS-20261203` | `VERIFIED` | `docs/WP5_EVIDENCE_READINESS_20261203.md` and `evidence/local_studies/wp5_evidence_readiness_20261203_r2/verification.json` | Audit is closed: source hashes passed, all 12 descriptive interval cells recomputed from 60 fit records, and all 6 project-data tail scores recomputed. No new fitting or solver calls. This does not claim that full SMA material calibration was performed; that separate scope requires independent material observations. Do not reopen or commit this audit as the next task. |
| `P1-WP6-EVIDENCE-READINESS-20261203` | `COMMITTED-VERIFIED` | `ab1482d`; `docs/WP6_EVIDENCE_READINESS_20261203.md`, `examples/audit_wp6_evidence_readiness.py`, `evidence/local_studies/wp6_evidence_readiness_20261203_r6/verification.json` | Existing scalar UQ, cross-parameter calibration, HRO coverage, active-learning and design records were deterministically reconciled. The 90% scalar interval is finite with 13 calibration cases; the 95% rank is 14 and therefore unbounded. HRO spread/conformal coverage remains below nominal. The audit is complete; engineering calibration and acceptance boundaries remain open. Do not rerun the audit. |
| `P1-WP6-ALEATORIC-DECOMPOSITION-20261203-R2` | `VERIFIED-OPEN-BOUNDARY` | `docs/WP6_ENSEMBLE_SPREAD_RESIDUAL_20261203.md`, `examples/audit_wp6_aleatoric_decomposition.py`, `evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/verification.json` | Reconciled 54 valid cases (29/13/12) and excluded nine invalid rows. Held-out spread/error Spearman rho is positive but modest (test range 0.147–0.573; median 0.308). Exact member-MSE identity closes to relative error 3.11e-14. This is descriptive only; aleatoric noise and engineering acceptance remain unidentified. Do not rerun. |
| `P1-WP6-OOF-SPREAD-ERROR-20261203-R1` | `SUPERSEDED` | `evidence/local_studies/wp6_oof_ensemble_spread_20261203_r1/` | Summary metrics reproduce, but the per-case export contains 696 rows instead of 348 because records were emitted once for the overall set and again for each subgroup. Preserve as verification-defect history; use r2 for case-level evidence. |
| `P1-WP6-OOF-SPREAD-ERROR-20261203-R2` | `VERIFIED-OPEN-BOUNDARY` | `docs/WP6_OOF_SPREAD_ERROR_20261203.md`, `examples/audit_wp6_oof_ensemble_spread.py`, `evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/verification.json` | Corrected export has exactly 348 unique case-policy-target rows for 29 cases × two policies × six targets. All 13 verification gates pass, and the OOF statistics reproduce. No new fits or solver calls; no calibration or test rows used. Do not rerun. |
| `P1-GRID-GEOMETRY-GENERALIZATION-20261203` | `VERIFIED-OPEN-BOUNDARY` | `docs/GRID_GEOMETRY_GENERALIZATION_20261203.md`, `examples/audit_grid_geometry_generalization.py`, `evidence/local_studies/grid_geometry_generalization_20261203_r1/verification.json` | Existing FNO2D, HRO coordinate-query and graph nonuniform-grid records were reconciled. FNO2D 51/201-point changes are −0.22%/+0.20%; HRO aggregate query changes stay below 1%; graph nonuniform change is −1.11%. All reference fields are interpolated from the recorded grid, so independent mesh, geometry and thickness-ratio transfer remain open. No new training or solver calls. |
| `WP3-RESTART-SERIALIZATION` | `VERIFIED` | `docs/WP3_WP4_AUDIT_20261202.md` | Existing HRO checkpoints replayed across sealed cases and cycle boundaries; do not retrain for this audit. |
| `WP4-EXPORT-SEMANTICS` | `VERIFIED-OPEN-GATE` | `docs/HRO_ENERGY_BOUNDARY_AUDIT.md`, `docs/WP3_WP4_AUDIT_20261202.md` | Source-to-export audit is complete; the missing physical fields remain an open scientific boundary. |
| `WP4-FNO2D-CASE-CV` | `VERIFIED` | `docs/FNO2D_CASE_CV_20261201.md`, `evidence/local_studies/fno2d_case_cv_20261201_r1/` | Four-fold capacity screen on eight cases is complete; FNO2D remains a research branch. |
| `WP4-OPERATOR-ROLE-CV` | `VERIFIED` | `docs/WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md`, `evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/` | Six-fold MLP, DeepONet, Fourier-feature operator and POD/Ridge comparison is complete. |
| `WP4-FNO2D-MATCHED-CV` | `VERIFIED` | `docs/WP4_FNO2D_TRAINING_ROLE_CV_20261202.md`, `evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/` | Same six folds, three seeds, 18 fits, 150 updates/fit, 139.3 CPU minutes, zero solver calls, 18/18 replay pass. **Do not restart.** |
| `WP4-FNO2D-P2-DIAGNOSTICS` | `VERIFIED` | `docs/WP4_FNO2D_PARAMETER2_ERROR_LOCALIZATION_20261202.md`, `docs/WP4_FNO2D_PARAMETER2_INPUT_DIAGNOSTICS_20261202.md` | Saved-OOF localization and input/pressure diagnostics are complete; no causal claim was established. |
| `WP4-FNO2D-PRESSURE-SUPPORT` | `VERIFIED` | `docs/WP4_FNO2D_PRESSURE_SUPPORT_RESPONSE_20261203.md`, `evidence/local_studies/fno2d_pressure_support_response_20261203_r2/` | Multiseed pressure-coordinate screen and audit are complete; no automatic model promotion. |
| `HRO-MULTICYCLE-ARCHIVE` | `VERIFIED` | `docs/HRO_12H_STAGE_REPORT.md` and linked `hro_archived_multicycle_*` evidence | Existing-data multicycle exposure, continuation, and error localization are complete for the recorded cohorts. |
| `HRO-THIRD-CYCLE-SCREENS` | `VERIFIED-RESEARCH-CANDIDATES` | `docs/HRO_12H_STAGE_REPORT.md` and linked HRO reports | Protected and specialized candidates are recorded; rejected trade-offs remain negative evidence. |

### Latest audited task transitions

| ID | State | Exact next action | Completion gate |
|---|---|---|---|
| `WP4-QUARANTINE-AUDIT-CURRENT` | `VERIFIED` | Current script passed `py_compile` and both generation and `--verify-only` against `evidence/local_studies/wp4_quarantine_candidate_scan_20261203_r3/`. | Audit hash `cb2e87fe57884b28d5e114a75a76dd5477b59b55f065ff50235b0d3057459dbc`; 63/63 exact matches, 0 outside provenance, 0/43 in quarantine, no raw replay files, zero fresh solver/training calls. |
| `WP4-DOC-CONSISTENCY` | `VERIFIED` | A follow-up check found one stale English sentence despite the earlier completion record; it now reports the completed matched FNO2D result and links its evidence. | Both language sections agree that the six-fold comparison completed; no pending-approval wording remains for FNO2D. |
| `LOCAL-COMMIT-AUDIT-BUNDLE` | `COMMITTED` | Commits `b490e76`, `9dca988`, `25560c2`, and `94da5af` contain only the audit script, current r3 evidence, the two audit/status reports, this ledger, and the corrected operator report. | Local commits created; unrelated existing worktree changes remain unstaged; no GitHub push. |
| `P2-OPERATOR-OOF-ENSEMBLE-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Fixed equal-weight means were recomputed from saved OOF outputs: three neural operator families and the same set plus FNO2D. | `operator_equal_weight_oof_ensemble_20261203_r1/verification.json`; 78 saved prediction arrays hash-match, 37 unique cases are covered once, all entry gates are zero, and no training/solver/calibration/test access occurred. Exploratory only; no promotion. |
| `P2-OPERATOR-RESIDUAL-LOCALIZATION-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Time, radius, channel and parameter-group slices were recomputed from the fixed four-family mean and Fourier-feature family mean. | `operator_residual_localization_20261203_r1/verification.json`; 48 slice rows, exact entry gate 0 K, upstream hashes match, no training/solver/calibration/test access. The HTF gain and SMA trade-off are localized; no routing or promotion. |
| `P2-OPERATOR-ARCHITECTURE-CONTRACT-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | The saved operator families and fixed candidates share the expected tensor, stage, channel, parameter-group and exact-entry contracts. | `operator_architecture_contract_20261203_r1/verification.json`; all six prediction sets have shape `(74, 2, 50, 101)`, exact entry error 0 K, 37 two-stage cases, finite values, and zero training/solver/calibration/test access. |
| `P2-OPERATOR-READOUT-CONSTRAINT-DESIGN-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Frozen design and a reusable contract-safe masked readout implementation are present; no fitting or weight selection was performed. | `operator_readout_constraint_design_20261203_r1/verification.json`; protected region, guards, two candidate transformations, independent-evaluation requirement and no-promotion rule are recorded; smoke check passed and entry gate is exact. |
| `P2-OPERATOR-READOUT-PRESCREEN-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Applied fixed strengths `{0.25, 0.50, 0.75, 1.00}` to the declared heat-rejection stage SMA mask using saved OOF predictions; all four strengths improve the protected-region diagnostic and preserve the declared guards on the reused OOF labels. | `operator_readout_prescreen_20261203_r1/verification.json`; upstream/design hashes, four-strength recomputation, exact entry gate, protected-region and Parameter 1/Parameter 2 metrics, zero training/solver calls and no-promotion status all pass. Independent validation remains required. |
| `P2-ADVANCED-OPERATOR-BOUNDARY-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Reconciled saved graph, FNO2D, Fourier-feature operator, DeepONet and POD/Ridge branch evidence; current FNO2D and path-graph interfaces pass deterministic shape, finite-value, grid-policy and exact-entry smoke checks. | `advanced_operator_boundary_20261203_r1/verification.json`; source hashes and saved evidence statuses pass, FNO2D rejects nonuniform grids, graph accepts them, all entry gates are 0 K, and no training/solver/calibration/test access occurred. Independent grid/topology truth remains open. |
| `P2-PUBLIC-RELEASE-AUDIT-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Static public-presentation readiness audit is complete; the repository may remain publicly visible while the remaining scientific and distribution gates stay explicit. | `evidence/local_studies/release_readiness_20261203_r1/audit.json`; required files, bilingual markers, sensitive-pattern scan and clean-environment evidence pass. License selection, real-browser acceptance, ownership/redistribution review, independent scientific validation and a clean working tree remain open; `public_release_ready` remains false as a publication-grade claim. |
| `P2-PUBLIC-SHOWCASE-LOGIC-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Offline explorer logic and presentation terminology were rechecked against the current source-bound showcase. | `evidence/local_studies/showcase_logic_audit_20261203_r1/verification.json`; eight mock DOM/canvas checks pass across six segments, with no external resources. Real-browser rendering remains unverified because local-file navigation was denied by browser policy. |
| `P2-DISTRIBUTION-INTEGRITY-20261203-R1` | `VERIFIED-OPEN-BOUNDARY` | Reconciled the curated public-distribution manifest after the first integrity run diagnosed 14 stale hashes; no files were missing. | `evidence/bundle_manifest.json` and `python -m examples.validate_bundle`; the bound-file and local-link counts are recorded by the validator, with the known-pattern scan clear. This is a portable-bundle integrity result, not independent scientific validation. |
| `P2-OPERATOR-READOUT-INDEPENDENT-VALIDATION` | `BLOCKED_INPUT` | Apply the protected readout only after an independent frozen validation cohort or newly authorized data decision is available. | Do not tune on the reused OOF labels or sealed test role. Resume with an approved protocol and budget when independent validation inputs exist. |
| `P0-HRO-LATE-TIME-RECHECK` | `VERIFIED` | `audit_hro_third_cycle_continuation --verify-only` and `hro_parameter1_stage4_sma_protected_screen --verify-only` passed on the saved evidence. | Nine protected-screen checkpoints and the four-row third-cycle comparison replayed with zero new training or solver calls; late SMA/HTF trade-offs remain correctly recorded as research-only. |
| `P0-HRO-THIRD-CYCLE-PROPAGATION` | `VERIFIED` | Current-source r5 replay passed with `audit_hro_c3s4_transition_memory --verify-only`; the repaired evidence is bound to the current HRO source hash. | 3 checkpoints, 36 controlled rollouts, 3 gradient rows, exact persistent replay (maximum state and field difference 0), zero training calls and zero physical-solver calls. See `evidence/local_studies/hro_c3s4_transition_memory_audit_20261203_r5/verification.json`. |
| `P0-MULTICYCLE-LONGER-HORIZON-BOUNDARY-AUDIT` | `VERIFIED` | Read-only inventory of the archived physical horizon and the saved 6/12-cycle model-only records. | 12 physical cases: 10 two-cycle and 2 three-cycle; 0 physical labels beyond cycle 3. The hash-linked boundary record is `evidence/local_studies/hro_long_horizon_input_audit_20261203_r1/verification.json`; no training or solver calls. |
| `P0-MULTICYCLE-LONGER-HORIZON` | `BLOCKED_INPUT` | Existing data supports model-only numerical rollouts to 12 cycles but no physical truth beyond cycle 3. | Do not claim longer-horizon physical accuracy or start a solver run. Resume only after a new physical export/simulation data decision and approved budget. |
| `P0-ENERGY-CONTRACT-FIELD-MATRIX-20261203` | `VERIFIED-OPEN-GATE` | Current-source matrix is complete and replay-verified from the relocated archive, source-semantics audit and WP4 exporter matrix. | `hro_energy_contract_matrix_20261203_r3/verification.json`; 63 cases, 126 exchange stages, 8/8 boundaries recorded, all required trajectories finite, zero training and zero solver calls. |
| `P0-FIELD-TO-ENERGY-GATE` | `BLOCKED_INPUT` | Keep autonomous field-to-COP/SCP claims closed until semantic ownership and an independently sourced signed residual are exported. | Current archive still lacks the required metadata and the compact HRO inputs contain no energy channels. Resume only after an approved physical export/data increment. |
| `P1-MATERIAL-GENERALIZATION-DATA-BOUNDARY-20261203` | `VERIFIED-OPEN-BOUNDARY` | Current and historical compatible cohorts were audited for categorical material-group coverage and independent Parameter 3 support. | `material_generalization_boundary_20261203_r1/verification.json`; current 63 cases and historical 12 cases contain exactly Parameter 1 and Parameter 2, with zero support for Parameter 3 and zero training/solver calls. |
| `P1-WP6-ALEATORIC-DECOMPOSITION-20261203-R2` | `VERIFIED-OPEN-BOUNDARY` | The saved five-member ensemble was recomputed on the validity-reconciled 54-case subset. | `wp6_aleatoric_decomposition_20261203_r2/verification.json`; 11/11 gates pass, including source hashes, split counts, finite outputs, scale-aware identity closure, zero training and solver calls. Partial r1 output remains preserved as failure history. |
| `P1-WP6-OOF-SPREAD-ERROR-20261203-R1` | `SUPERSEDED` | Independent output-count review found the case-level export was repeated across subgroup summaries. | `wp6_oof_ensemble_spread_20261203_r1/verification.json` predates the row-count gate; its summary remains descriptive, but its CSV is not a unique-row bundle. |
| `P1-WP6-OOF-SPREAD-ERROR-20261203-R2` | `VERIFIED-OPEN-BOUNDARY` | Corrected r2 export passed generation, `--verify-only` and an independent CSV row/key count. | `wp6_oof_ensemble_spread_20261203_r2/verification.json`; 13/13 gates pass, exact 348 unique case-policy-target rows, 29 cases, both policies, zero training/solver calls. |

## 5. Ordered open work queue

The queue contains only work that is still actionable or explicitly waiting for an input. Completed audits are not listed again. Select the first item whose inputs are available and whose budget is within the current authorization; otherwise record the reason and continue to the next independent item.

### P0: current model and existing-data stability

1. `P0-MULTICYCLE-LONGER-HORIZON` — `BLOCKED_INPUT`. Existing six-cycle and twelve-cycle artifacts support model-only numerical stability checks, but no physical labels exist beyond cycle 3. Do not claim longer-horizon physical accuracy or start a solver run until a new physical export/simulation decision and approved budget exist.

### P0: physical and energy contract

2. `P0-FIELD-TO-ENERGY-GATE` — `BLOCKED_INPUT`; do not claim autonomous COP/SCP prediction until semantic port ownership, storage decomposition and an independently sourced signed residual are exported.

### P1: generalization and WP2/WP6

3. `P1-MATERIAL-GENERALIZATION` — `BLOCKED_INPUT`. The current and historical cohorts contain only Parameter 1 and Parameter 2. Keep unseen-material claims closed until an independent material group or an approved data-generation decision exists.
4. `P1-GRID-GEOMETRY-GENERALIZATION` — `VERIFIED-OPEN-BOUNDARY`. Existing interpolation diagnostics are reconciled; independent mesh, geometry and thickness-ratio transfer still require a frozen external cohort.
5. `P1-WP2-FAILURE-LINKAGE` — `VERIFIED-OPEN-BOUNDARY`. Static labels are internally reconciled but do not bind to the current scalar or HRO case IDs. Keep failure prediction closed until a shared case-level export exists.
6. `P1-WP6-CALIBRATION-AND-RISK` — `BLOCKED_INPUT`. The readiness audit is committed and complete. Remaining engineering calibration/acceptance work requires independent calibration cases, accepted-prediction risk evidence and frozen-solver replay; do not repeat the audit to address these missing inputs.

### Input-blocked future scope (not an active task)

- `P1-WP5-FULL-MATERIAL-CALIBRATION` — `BLOCKED_INPUT`. The WP5 evidence-readiness audit is closed and is not to be rerun or staged as current work. Full SMA material calibration is a distinct future scope requiring independent SMA observations, an identifiable constitutive parameterization, measurement/sensor sensitivity and frozen held-stage validation. No current input supports that work.

### Most recently completed task record

```text
ID: P1-WP6-OOF-SPREAD-ERROR-20261203-R2
Revision: r2
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Check whether seed-to-seed spread from already saved fold-held-out predictions tracks absolute OOF residuals, complementing the five-member ensemble diagnostic without repeating its in-sample training-role rows.
Inputs and frozen split: evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/{protocol.json,summary.json,predictions.npz,verification.json}; data/scalar63.npz; WP2 case-validity audit. Use only the 29 valid cases from the original train role, each scored once in its held-out fold. No calibration/test access.
Existing evidence checked: WP2 four-fold OOF verification (24 saved fits, all 29 valid train cases scored once, zero solver calls); WP6 readiness r6; WP6 spread/residual audit r2.
Hypothesis / reason this is not a repeat: fold-held-out predictions remove the in-sample residual bias present in the five-member ensemble's train-role rows. The two fitting policies differ in both sample count and label composition, so this remains a descriptive diagnostic and will not promote either policy.
Code entry point: examples/audit_wp6_oof_ensemble_spread.py
Output directory: evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/
Expected budget: under 2 minutes CPU; saved arrays only.
Physical solver calls allowed: 0
Calibration/test data allowed: none. Score only the frozen OOF predictions and labels from the original train role.
Completion gate: verify source hashes, prediction/verification linkage, exact 29-case valid OOF set, one held-out fold per case, both policies and three seeds, group counts, exactly 348 unique case-policy-target rows, finite outputs, reproducible spread/error summaries, scale-aware member-MSE identity, training calls 0, solver calls 0.
Failure diagnosis and repair: r1 summary metrics reproduce, but its CSV repeats rows across aggregate groups. Preserve r1 and verify the corrected unique-row r2 bundle independently.
Verification record: evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/verification.json; generation, --verify-only, and independent row/key-count review passed, 13/13 gates.
Local commit: `e7faf11` contains the two WP6 spread/error audits, their reports/evidence and this taskflow; no GitHub push.
GitHub action: none
Next dependent task: `P2-ADVANCED-OPERATOR`; first identify a distinct existing-data hypothesis from the completed operator comparison and estimate its budget. WP2 failure linkage, longer-horizon physical accuracy, energy closure and independent calibration remain input-gated.
```

### Current task record

```text
ID: P2-OPERATOR-OOF-ENSEMBLE-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Determine whether an unweighted mean across existing neural operator families reduces field error without weakening exact stage-entry preservation.
Inputs and frozen split: saved six-fold, case-grouped OOF predictions from evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/ and evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/. Use the same 37 original training-role cases, stages 2 and 4, and the archived 50x101 grid. Calibration/test fields remain sealed.
Candidates fixed before this audit: arithmetic mean of three seed-averaged families (Dense MLP, DeepONet, Fourier-feature operator); arithmetic mean of those three plus FNO2D. No learned weights, parameter-group routing, or post-hoc per-case gating. Compare with each family seed-mean, especially Fourier-feature operator. POD/Ridge remains a separately reported deterministic reference and is not included in the neural average.
Selection-bias disclosure: a preliminary, non-persisted exploratory screen evaluated POD-to-neural convex weights in 0.25 increments against these same OOF labels. It informed this diagnostic's scope, so all resulting comparisons are exploratory; no model promotion or independent-performance claim is permitted.
Code entry point: examples/audit_operator_equal_weight_ensemble.py
Output directory: evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/
Expected budget: under 2 minutes CPU; saved prediction arrays only.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: verify source run verification and hashes; identical six fold holdouts and dataset content hashes; 37 unique case hashes, each held out exactly once; aligned targets/groups/stages across every saved neural seed; finite predictions; exact entry preservation before and after averaging; deterministic overall, Parameter 1/Parameter 2, stage and case-level summaries; report all fixed candidates and the selection-bias limitation; training calls 0; solver calls 0.
Verification record: evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/verification.json; generation and --verify-only passed. The four-family mean is 0.425 K full-field RMSE, 0.439 K SMA and 0.411 K HTF; no candidate was promoted.
Local commit: pending with the report, audit script, evidence bundle and task-flow update; no GitHub push.
Next dependent task: P2-OPERATOR-RESIDUAL-LOCALIZATION-20261203-R1.
```

### Current task record

```text
ID: P2-OPERATOR-RESIDUAL-LOCALIZATION-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Explain the four-family equal-mean result by locating where it improves or worsens the Fourier-feature family mean in time, radius and field channel.
Inputs and frozen split: evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/summary.json and the 78 hash-bound saved prediction arrays listed in its protocol. Use 37 original training-role cases, stages 2 and 4, and the 2-channel 50x101 field grid. Calibration/test fields remain sealed.
Hypothesis / reason this is not a repeat: the fixed-weight audit established a pooled improvement but a SMA trade-off. This diagnostic decomposes that trade-off spatially and temporally without fitting another model or selecting weights.
Code entry point: examples/audit_operator_residual_localization.py
Output directory: evidence/local_studies/operator_residual_localization_20261203_r1/
Expected budget: under 2 minutes CPU; saved arrays only.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: verify the upstream ensemble bundle, recompute aligned predictions and truth, report signed RMSE and bias changes for each channel, stage, time bin and radial bin, include Parameter 1/Parameter 2 counts, preserve exact entry gates, and write a verification record with zero training/solver calls. No candidate promotion.
Verification record: evidence/local_studies/operator_residual_localization_20261203_r1/verification.json; generation and --verify-only passed. The four-family mean's HTF gain and SMA trade-off are localized across 48 slice rows; no routing or promotion was performed.
Local commit: `4bc2453` contains the residual localization report, audit script, evidence bundle and task-flow update; no GitHub push.
Next dependent task: P2-OPERATOR-ARCHITECTURE-CONTRACT-20261203-R1.
```

### Current task record

```text
ID: P2-OPERATOR-ARCHITECTURE-CONTRACT-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Audit the saved four-family operator candidate's interface and exact-entry contract before any future constrained readout experiment.
Inputs and frozen split: verified source protocols and predictions referenced by evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/. No dataset field arrays beyond the already saved OOF predictions may be opened. Calibration/test roles remain sealed.
Hypothesis / reason this is not a repeat: residual localization identified a stage-2 SMA trade-off. Before changing architecture or adding a constraint, verify that all source models use the same channel, stage, entry and parameter-group contracts and that the equal mean cannot introduce a tensor-interface mismatch.
Code entry point: examples/audit_operator_architecture_contract.py
Output directory: evidence/local_studies/operator_architecture_contract_20261203_r1/
Expected budget: under 2 minutes CPU; metadata and saved arrays only.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: bind upstream hashes; verify all saved prediction shapes, labels, stages and entry gates; report architecture metadata from the source protocols; confirm parameter-group and stage coverage; record no hidden calibration/test access; write a verification record with zero training/solver calls. No candidate promotion.
Verification record: evidence/local_studies/operator_architecture_contract_20261203_r1/verification.json; generation and --verify-only passed. All six prediction sets have shape `(74, 2, 50, 101)`, exact entry error 0 K, finite values, 37 two-stage cases, and zero training/solver/calibration/test access.
Local commit: `6d00e28` contains the architecture report, audit script, evidence bundle, protected-readout design, reusable readout implementation and task-flow update; no GitHub push.
Next dependent task: P2-OPERATOR-READOUT-CONSTRAINT-DESIGN-20261203-R1.
```

### Current task record

```text
ID: P2-OPERATOR-READOUT-CONSTRAINT-DESIGN-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Draft a frozen design for protecting the stage-2 SMA middle-radius residual while retaining the four-family HTF gains.
Inputs and frozen split: operator_residual_localization_20261203_r1/ and operator_architecture_contract_20261203_r1/. No new data or field arrays may be opened; calibration/test roles remain sealed.
Hypothesis / reason this is not a repeat: localization shows a structured trade-off rather than a generic ensemble failure. A protected readout can be considered only after its region, objective, constraint and independent-evaluation gate are specified before fitting.
Code entry point: docs/protocols/operator_readout_constraint_design_20261203.json (design record only; no training runner)
Output directory: evidence/local_studies/operator_readout_constraint_design_20261203_r1/
Expected budget: under 1 minute CPU for protocol validation; no model fitting.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: record the protected channel/stage/time/radius region, candidate transformation, objective weights, exact-entry preservation rule, independent-evaluation requirement, selection-bias disclosure, no-promotion rule and any future budget threshold. Do not launch fitting in this design step.
Verification record: evidence/local_studies/operator_readout_constraint_design_20261203_r1/verification.json; JSON/hash validation passed, the contract-safe implementation smoke check passed, and no fitting or solver calls occurred.
Local commit: `6d00e28` contains the design protocol, evidence record, readout implementation and task-flow update; no GitHub push.
Next dependent task: P2-OPERATOR-READOUT-INDEPENDENT-VALIDATION (blocked input).
```

### Current task record

```text
ID: P2-ADVANCED-OPERATOR-BOUNDARY-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Reconcile the existing advanced operator branches and verify their current interface and grid-policy contracts without starting another training screen.
Inputs and frozen split: saved operator_branch_comparison_20261124, graph_operator_nonuniform_grid_20261124, fno2d_resolution_transfer_20261127_r2, normalized operator parity, and the matched WP4 operator contract. Source field roles remain unchanged and calibration/test fields remain sealed.
Hypothesis / reason this is not a repeat: the previous comparisons reported branch-level scores but did not provide one current-source boundary record distinguishing regular-grid spectral support from path-graph nonuniform-query support.
Code entry point: examples/audit_advanced_operator_boundary.py
Output directory: evidence/local_studies/advanced_operator_boundary_20261203_r1/
Expected budget: under 2 minutes CPU; saved JSON plus deterministic implementation smoke checks.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: bind source hashes and statuses; confirm saved branch scope and preprocessing limits; instantiate current FNO2D and graph implementations; verify finite outputs, expected shapes, grid-policy behavior and exact time-zero entry; write explicit independent-grid/topology boundary and no-promotion decision.
Verification record: evidence/local_studies/advanced_operator_boundary_20261203_r1/verification.json; generation and --verify-only passed. FNO2D requires uniform grids, graph accepts a nonuniform increasing grid, and both preserve the entry field exactly.
Local commit: `5feae63` contains the audit script, report, evidence bundle and task-flow update; no GitHub push.
Next dependent task: P2-OPERATOR-READOUT-INDEPENDENT-VALIDATION (blocked input); no new advanced training is justified until an independent frozen cohort or approved data budget exists.
```

### Current task record

```text
ID: P2-OPERATOR-READOUT-PRESCREEN-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Quantify fixed-strength masked readout sensitivity on the saved training-role OOF predictions without fitting or selecting a candidate.
Inputs and frozen split: the verified four-family and Fourier-feature OOF arrays bound by operator_equal_weight_oof_ensemble_20261203_r1/ and the protected region in docs/protocols/operator_readout_constraint_design_20261203.json. Calibration/test roles remain sealed.
Fixed candidates: strength 0.25, 0.50, 0.75 and 1.00; primary prediction is the four-family mean and fallback is the Fourier-feature family mean. No learned weights, routing or post-hoc winner selection.
Code entry point: examples/audit_operator_readout_prescreen.py
Output directory: evidence/local_studies/operator_readout_prescreen_20261203_r1/
Expected budget: under 2 minutes CPU; saved arrays only.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: bind upstream hashes and the design protocol; recompute all four fixed strengths; report overall, protected-region, stage, channel and Parameter 1/Parameter 2 metrics; exact entry error 0 K; fixed-strength list unchanged; zero training/solver calls; no automatic promotion.
Verification record: evidence/local_studies/operator_readout_prescreen_20261203_r1/verification.json; generation and --verify-only passed. Strength 1.00 gives the largest protected-region reduction on the reused OOF labels, while all strengths preserve the exact entry gate and the HTF/cooling-stage guards; no strength is selected or promoted.
Local commit: `3894d14` contains the report, audit script, evidence bundle and task-flow update; no GitHub push.
Next dependent task: P2-OPERATOR-READOUT-INDEPENDENT-VALIDATION (blocked input).
```

### Current task record

```text
ID: P2-PUBLIC-SHOWCASE-LOGIC-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Recheck the local interactive showcase logic and public-facing terminology after the README and release-audit synchronization.
Inputs and frozen split: assets/showcase/explorer.html, assets/showcase/manifest.json, examples/test_field_explorer.cjs and the current README. No model arrays or physical labels were changed.
Existing evidence checked: release_browser_logic_20261124 and the static private-release audit r1.
Hypothesis / reason this is not a repeat: the source-bound showcase and README were updated after earlier release records; the current browser-logic contract needed a fresh hash-linked check.
Code entry point: examples/test_field_explorer.cjs
Output directory: evidence/local_studies/showcase_logic_audit_20261203_r1/
Expected budget: under 1 minute CPU; mock DOM/canvas replay only.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: embedded data, no external resources, statistics, segment switching, error view, time slider, play/pause and reset pass across all six segments; source hashes match; real-browser status is recorded separately.
Verification record: evidence/local_studies/showcase_logic_audit_20261203_r1/verification.json; all eight offline checks pass and source hashes match. Real-browser rendering remains unverified because local-file navigation was denied by browser policy.
Local commit: `adb3198`; no GitHub push.
Next dependent task: P2-PUBLIC-RELEASE-AUDIT remaining license, ownership, browser and independent-validation gates.
```

### Current task record

```text
ID: P2-DISTRIBUTION-INTEGRITY-20261203-R1
Revision: r1
State: VERIFIED-OPEN-BOUNDARY
Date opened: 2026-12-03
Objective: Repair and reverify the curated private-distribution manifest after a hash-integrity failure.
Inputs and frozen split: evidence/bundle_manifest.json and every bound file listed by its files map. No model arrays, calibration/test labels or physical solver were opened.
Existing evidence checked: the first `python -m examples.validate_bundle` run stopped on a stale hash for docs/DATA_COVERAGE_AUDIT.md; a read-only inventory found 14 stale hashes and zero missing files.
Hypothesis / reason this is not a repeat: the manifest had not been synchronized with later terminology and audit-document commits; updating only the 14 measured hash values restores the declared bundle contract.
Code entry point: examples/validate_bundle.py
Output directory: evidence/bundle_manifest.json (manifest repair; no generated model output)
Expected budget: under 1 minute CPU for the final hash/link replay.
Fresh training calls allowed: 0
Physical solver calls allowed: 0
Calibration/test data allowed: none.
Completion gate: all manifest hashes match, all relative Markdown links resolve, and the known sensitive-pattern scan passes.
Failure diagnosis and repair: the initial failure was a stale manifest hash set, not a missing file or broken link. Replaced the 14 measured stale hashes and reran the validator once.
Verification record: `python -m examples.validate_bundle` returned `passed_distribution_integrity`, with 4,168 bound files and 1,260 local links checked.
Local commit: `ecc98dd`; no GitHub push.
Next dependent task: P2-PUBLIC-RELEASE-AUDIT remaining license, ownership, browser and independent-validation gates.
```

### P2: advanced operators and release readiness

9. `P2-ADVANCED-OPERATOR` — `OPTIONAL`. Consider 2-D FNO, graph operators, topology transfer and multifidelity only after the current operator comparison is fully documented. Any new >2-hour screen needs approval; existing evidence must be reused first.
10. `P2-PUBLIC-RELEASE-AUDIT` — `VERIFIED-OPEN-BOUNDARY`. Static audit r1 and the offline showcase logic audit are complete, but license selection, real-browser acceptance, ownership/redistribution review, independent scientific validation and a clean working tree remain open. Keep those boundaries visible in the public documentation; they do not require reverting the approved showcase visibility.

## 6. Per-task record template

Copy this block when adding a task. Never overwrite the old record; append a new revision when inputs or code change.

```text
ID:
Revision:
State:
Date opened:
Objective:
Inputs and frozen split:
Existing evidence checked:
Hypothesis / reason this is not a repeat:
Code entry point:
Output directory:
Expected budget:
Physical solver calls allowed:
Calibration/test data allowed:
Completion gate:
Failure diagnosis and repair:
Verification record:
Local commit:
GitHub action:
Next dependent task:
```

## 7. Change log

- **2026-12-03 / `flow-20261203-01`:** Created the persistent task flow after identifying that context compression could cause a completed FNO2D comparison to be mistaken for a pending run. Recorded the matched six-fold FNO2D result as verified and added an explicit no-rerun guard.
- **2026-12-03 / `wp4-audit-r3`:** Regenerated the current WP4 quarantine audit after the audit script's output pointer was finalized. The r3 evidence is the current verification target; r1/r2 remain historical snapshots.
- **2026-12-03 / `doc-sync-fno2d`:** Corrected the stale pending sentence in `docs/WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md` so the operator comparison report points to the completed matched FNO2D report.
- **2026-12-03 / `doc-sync-recheck-diagnosis`:** A direct content check found the English pending-approval sentence still present in the committed report, contrary to the earlier ledger assertion. No model result or checkpoint was rerun; the discrepancy was isolated to report text.
- **2026-12-03 / `doc-sync-recheck-verified`:** Replaced the stale English sentence with the completed 18-fit result and report link. The English and Chinese sections now agree; no training or physical-solver calls were made.
- **2026-12-03 / `local-commit-25560c2`:** Finalized the ledger checkpoint after the audit and report corrections. No GitHub push was made.
- **2026-12-03 / `late-time-recheck`:** Independently replay-verified the saved third-cycle comparison and the protected Parameter 1 SMA screen. No new training or physical-solver calls were made.
- **2026-12-03 / `memory-audit-r4-diagnosis`:** The HTF stage-propagation verifier passed. The Cycle 3 · Cooling stage memory verifier stopped on a precise source-hash mismatch: the saved protocol binds `hierarchical_operator.py` to the pre-adapter hash, while the current source is later. The failed verification is preserved; the repair is a new current-source replay, not a blind retry.
- **2026-12-03 / `memory-audit-r5-verified`:** Replayed the same saved HRO checkpoints against the current source hash. The verify-only process passed for 3 checkpoints and 36 controlled rollouts; persistent replay was exact, with 3 gradient rows and zero training or solver calls. The r5 protocol, results, audit and verification record are now the authoritative memory-propagation evidence. The earlier r4 hash-mismatch diagnosis remains preserved as history.
- **2026-12-03 / `terminal-and-ensemble-verify-recorded`:** Recorded the already completed model-only terminal-memory and 12-cycle ensemble checks in the stage report and project status. They support finite, phase-bounded numerical rollouts and exact restart replay, but do not close long-horizon physical accuracy or hidden-state ownership.
- **2026-12-03 / `long-horizon-boundary-audit-verified`:** Recomputed the authoritative HRO horizon inventory. The 12 physical cases contain 10 two-cycle and 2 three-cycle cases, with zero labels beyond cycle 3. The six-cycle and 12-cycle records are model-only stability audits and carry no physical-accuracy claim. The boundary evidence is `evidence/local_studies/hro_long_horizon_input_audit_20261203_r1/verification.json`; `P0-MULTICYCLE-LONGER-HORIZON` is now `BLOCKED_INPUT` pending new physical data and an approved budget.
- **2026-12-03 / `long-horizon-boundary-audit-opened`:** Opened a read-only boundary audit for the next queue item. It will compare the authoritative 12-case physical snapshot and case-validity records with the existing 6-cycle and 12-cycle model-only evidence; no training or physical solver call is authorized or needed for this audit.
- **2026-12-03 / `energy-contract-matrix-current-opened`:** Opened a current-source read-only energy-contract matrix audit. It binds the relocated 63-case archive, the latest source-semantics record and the WP4 exporter field matrix without retraining or physical-solver calls. The output must distinguish values that exist from semantic fields that remain unresolved.
- **2026-12-03 / `energy-contract-matrix-r1-diagnosis`:** The first generator stopped after writing its protocol because the source-semantics audit intentionally lists only two port-owner probes, while the WP4 exporter matrix lists all four. The incomplete r1 protocol is retained as failed evidence; the repair uses the exporter matrix for the four-port aggregate and does not retry any scientific computation.
- **2026-12-03 / `energy-contract-matrix-r3-verified`:** The repaired current-source matrix was generated and replay-verified. It binds the 63-case archive, 63 cycles and 126 exchange stages, records all eight open boundaries, confirms finite required trajectories and preserves the closed energy gate. Training calls, solver calls and sealed-test access are all zero. The r1 failure and r2 pre-correction snapshot remain historical evidence; r3 is authoritative for this task.
- **2026-12-03 / `field-to-energy-gate-blocked-input`:** The current matrix confirms that the next field-to-energy step requires a physical export increment: flow sign, port ownership, storage decomposition and an independently sourced residual are still absent. The task remains input-blocked and must not be substituted with model-only COP arithmetic.
- **2026-12-03 / `material-generalization-boundary-opened`:** Opened a current-data-only material coverage audit. It will bind the 63-case current index, its quality/provenance records and the hash-linked 12-case historical expansion audit, then distinguish categorical material groups from continuous geometry/operating variation. No training or physical-solver calls are authorized or needed.
- **2026-12-03 / `material-generalization-boundary-verified`:** The current-data-only audit passed. The 63-case archive contains Parameter 1/2 counts of 56/7 and the current test split contains Parameter 1 only; the hash-linked 12-case historical expansion contains 6 cases per group, with 5 two-cycle and 1 three-cycle case per group. Across both cohorts there is no categorical Parameter 3, and continuous geometry/operating variation is not relabeled as one. No training or physical-solver calls were made.
- **2026-12-03 / `wp2-failure-linkage-boundary-diagnosis`:** The first generator attempt stopped before writing an evidence directory because it assumed a non-existent `data/scalar63.json` sidecar. The current `scalar63.npz` snapshot and existing hash-linked contract audits already contain the required source; the repair removed only that unused input and preserved the failed path assumption as a diagnosis. No computation was retried blindly.
- **2026-12-03 / `wp2-failure-linkage-boundary-verified`:** The repaired read-only audit passed generation and `--verify-only`. It binds the 270-row static event partition, the 63-case scalar reconciliation, the 12-case HRO snapshot and the existing binding contracts. The current scalar snapshot has 54 physics-valid and 9 invalid cases, zero overlap with the static failure archive, and zero exact/signature overlap with HRO; failure classes remain separate, and scalar risk prediction for HRO remains unauthorized. Fresh training and solver calls were zero.
- **2026-12-03 / `wp5-evidence-readiness-opened`:** Opened a read-only reconciliation of the existing 12-fit noise/location screen, 60-fit descriptive interval study and six archived local thermal tail records. The audit will independently recompute stored interval quantiles and tail summaries, bind the historical source hashes and state explicitly that the manufactured equation is not SMA material calibration. No new training or physical solver calls are planned.
- **2026-12-03 / `wp5-evidence-readiness-r1-diagnosis`:** The first verifier stopped before writing its summary because its recomputed interval list used a different scheme ordering than the existing report. A direct cell-by-cell numerical comparison found all 36 reported quantiles matched within 1e-12. The r1 protocol-only directory is retained as failed evidence; the repair is canonical alphabetical ordering in a new r2 directory, not new fitting.
- **2026-12-03 / `wp5-evidence-readiness-r2-verified`:** The repaired audit passed generation and `--verify-only`. It checked the original sensitivity source hashes, recomputed all 12 q05/q50/q95 cells from 60 stored fit records, and replayed all six archived project-data tail rows and aggregates. Existing project-data tails favor the neural reduced-node fit in 4/6 stages and the classical fit in 2/6; mean RMSE is 0.00425/0.00522 K. Manufactured-equation spread remains descriptive and is not SMA calibration. New training and solver calls were zero.
- **2026-12-03 / `wp6-evidence-readiness-opened`:** Opened a read-only reconciliation of the archived five-member scalar ensemble, cross-parameter conformal records, HRO ensemble/conformal/spatial profiles, active-learning replays and the design audit. The audit will bind current source hashes, recompute finite-sample rank logic and coverage, verify active-learning replay metadata, and preserve the distinction between descriptive spread, conformal calibration and engineering acceptance. No new training or physical solver calls are planned.
- **2026-12-03 / `wp6-evidence-readiness-diagnosis`:** The first five audit attempts stopped on historical evidence-format and manifest issues: optional interval fields were absent in older records, two binary UQ artifacts were missing from the archive, the archived UQ protocol hash did not match its old manifest, and the active/UQ summary hashes in the active-learning audit were stale. These were preserved in r1–r5 and handled as explicit provenance gaps; no training, solver, or blind retry was performed.
- **2026-12-03 / `wp6-evidence-readiness-r6-verified`:** The repaired read-only audit passed generation and `--verify-only` in `evidence/local_studies/wp6_evidence_readiness_20261203_r6/`. It recomputed the scalar finite-sample rank/coverage logic, verified the 95% unbounded interval, Parameter 1→Parameter 2 transfer boundary, valid-only case counts, HRO undercoverage profile, nine active-learning replays and the design acceptance matrix. Fresh training calls and solver calls were zero; engineering acceptance remains disabled and six open items remain. The missing/stale historical manifest entries are recorded rather than repaired in place.
- **2026-12-03 / `grid-geometry-generalization-r1-verified`:** Reconciled the existing FNO2D 51/101/201-point resolution record, HRO 101/uniform51/nonuniform51 coordinate-query record, graph nonuniform-grid diagnostic and dataset coverage. FNO2D relative changes are −0.22%/+0.20%, HRO aggregate future-RMSE changes are below 1%, and graph change is −1.11%; all use interpolated truth from the recorded grid. Independent mesh, geometry and thickness-ratio transfer remain open. Fresh training and solver calls were zero.
- **2026-12-03 / `no-repeat-wp5-correction`:** Confirmed that WP5 evidence readiness is already scientifically verified and WP6 is already committed (`ab1482d`). The untracked WP5 report/evidence in this checkout is not a new experiment and is not selected as the next research task; the queue advances to the existing-data WP6 aleatoric-decomposition boundary.
- **2026-12-03 / `wp5-queue-order-correction`:** User clarified that WP5 is closed for the current stage and WP6 evidence-readiness is already submitted locally. Reclassified the completed WP5 audit as `VERIFIED`, confirmed WP6 as `COMMITTED-VERIFIED`, and moved full SMA calibration out of the active queue into an input-blocked future-scope section. The active pointer returns to WP2–WP4; no WP5 work or Git staging was performed.
- **2026-12-03 / `wp2-wp4-no-repeat-boundary-check`:** Rechecked current WP2–WP4 artifacts. The two sealed third-cycle cases have already been reused in multiple screens and the archived multicycle report explicitly defers further tuning against them; WP2 failure binding and WP4 energy closure still require missing shared labels/physical exports. No training or solver work was repeated. The next available existing-data task is the read-only WP6 ensemble-spread/residual boundary audit recorded above.
- **2026-12-03 / `wp6-spread-residual-r1-diagnosis`:** The first generator check looked for the member count in the compact readiness `verification.json`; that field exists in the detailed `audit.json`. No arrays were analyzed. The next attempt exposed an overly strict absolute closure threshold: the maximum absolute difference was 1.76e-12 on a component near 378 (relative 4.7e-15). Both failed r1 outputs are retained; no training or solver calls occurred.
- **2026-12-03 / `wp6-spread-residual-r2-verified`:** The read-only audit passed generation and `--verify-only` on 54 validity-reconciled cases (29/13/12), excluding all nine invalid rows. Test spread/error Spearman rho spans 0.147–0.573 (median 0.308); the exact member-MSE identity has maximum relative closure error 3.11e-14. New training and solver calls are zero; aleatoric noise and engineering acceptance remain unidentified.
- **2026-12-03 / `wp6-oof-spread-error-opened`:** Opened a distinct follow-up using the already saved three-seed, four-fold WP2 out-of-fold predictions for the 29 valid train-role cases. This checks seed spread against held-out residuals, separating it from the five-member model's in-sample train diagnostic. No fitting, calibration/test access, threshold selection or solver work is planned.
- **2026-12-03 / `wp6-oof-spread-error-r1-verified`:** Recomputed the 348 saved case-policy-target rows and verified all 29 valid train-role cases, four held-out folds, both policies, three seeds and six targets. Across all cases, spread/error rank correlation is positive for every target under both policies (median rho 0.388 and 0.600); Parameter 1 results are also positive on five/six and six/six targets respectively, while Parameter 2 remains n=4. New training and solver calls are zero; neither policy nor spread scale is promoted.
- **2026-12-03 / `wp6-oof-spread-error-r1-export-diagnosis`:** Independent row-count verification found 696 rows instead of the expected 348 because subgroup summaries repeated case-level CSV rows. The numerical summary remains unchanged; r1 is preserved as superseded verification-defect evidence. Added an exact unique-row gate and opened r2.
- **2026-12-03 / `wp6-oof-spread-error-r2-verified`:** Corrected the case export and independently confirmed exactly 348 rows and 348 unique case-policy-target keys across 29 valid cases, two policies and six targets. Generation and `--verify-only` passed all 13 gates. The OOF spread/error statistics remain descriptive; no new training, solver, calibration/test access or threshold selection occurred.
- **2026-12-03 / `wp6-spread-error-local-commit`:** Committed the two WP6 spread/error audits, their r1/r2 evidence, bilingual reports and task-flow update as `e7faf11`. GitHub was not updated; unrelated untracked work remains unstaged.
- **2026-12-03 / `operator-equal-weight-ensemble-r1-verified`:** Recomputed fixed three-family and four-family means from the saved matched WP4 OOF predictions. The four-family mean reached 0.425 K full-field RMSE, 0.439 K SMA and 0.411 K HTF, with exact entry preservation; the result is exploratory and no candidate was promoted.
- **2026-12-03 / `operator-residual-localization-r1-verified`:** Localized the four-family gain to late-time and inner/outer HTF regions, and the SMA regression to heat-rejection stage, Parameter 2 and middle-radius bands. No training or solver calls occurred.
- **2026-12-03 / `operator-architecture-contract-r1-verified`:** Verified common `(74, 2, 50, 101)` tensor shape, stages 2/4, Parameter 1/Parameter 2 coverage, finite values and exact 0 K entry gates for four source families and two fixed candidates.
- **2026-12-03 / `operator-readout-constraint-design-r1-verified`:** Recorded a frozen protected heat-rejection stage SMA readout design and implemented a reusable contract-safe masked readout with an exact entry gate. The next validation step is input-blocked until an independent frozen cohort is available; no fitting or promotion was performed.
- **2026-12-03 / `operator-readout-prescreen-r1-verified`:** Recomputed fixed masked blends at strengths 0.25, 0.50, 0.75 and 1.00 from the saved four-family and Fourier-feature OOF predictions. All four reduce the protected heat-rejection stage SMA region error on the reused OOF labels; strength 1.00 is the largest sensitivity effect, with unchanged HTF and cooling stage SMA guards and exact 0 K entry error. The result is exploratory only; no winner or default-model promotion was selected, and independent validation remains input-blocked.
- **2026-12-03 / `advanced-operator-boundary-r1-verified`:** Reconciled saved branch evidence and ran deterministic current-source smoke checks. FNO2D requires uniform time/space grids; the path-graph operator accepts a strictly increasing nonuniform spatial grid; both return finite fields with exact time-zero entry preservation. Existing nonuniform/resolution results use interpolated truth, so independent mesh/topology transfer remains open. No training, solver, calibration/test access or promotion occurred.
- **2026-12-03 / `operator-readout-prescreen-committed`:** The fixed-strength protected readout pre-screen is committed in `3894d14`. It remains an OOF sensitivity diagnostic only; independent frozen validation is still required before any readout selection or promotion.
- **2026-12-03 / `advanced-operator-boundary-committed`:** The current-source advanced-operator boundary audit is committed in `5feae63`. FNO2D and path-graph interface checks passed, while independent grid/topology transfer remains open.
- **2026-12-03 / `release-readiness-r1`:** Recorded the static public-presentation audit in `evidence/local_studies/release_readiness_20261203_r1/audit.json`. Required files, bilingual markers, sensitive-text scan and clean-environment evidence pass; licensing, browser, ownership and independent-validation gates remain open as publication-grade boundaries while the approved showcase remains public.
- **2026-12-03 / `local-commit-1fb3274`:** Committed the README terminology cleanup, the corrected operator/release task-flow records and the release-readiness audit evidence. Unrelated historical research artifacts remain unstaged; no GitHub push was made.
- **2026-12-03 / `showcase-logic-r1`:** Replayed the current offline explorer contract. Embedded data, no-external-resource policy, statistics, segment switching, error view, time slider, play/pause and reset all passed across six segments. Real-browser rendering remains open because local-file navigation was denied by browser policy.
- **2026-12-03 / `distribution-integrity-diagnosis`:** The first portable-bundle validation stopped on a stale hash for an existing `docs/DATA_COVERAGE_AUDIT.md`. A complete read-only comparison found 14 stale hashes and zero missing files; the mismatch was confined to later document/script/README edits.
- **2026-12-03 / `distribution-integrity-r1-verified`:** Updated only the 14 measured manifest hashes and reran the validator. Hashes, 1,260 local Markdown links and the known-pattern scan now pass for 4,168 bound files; no model or solver work was performed.
- **2026-12-03 / `public-showcase-sync-prepared`:** Reconciled the public-facing policy and task-flow wording, refreshed the curated distribution manifest to 4,179 bound files, and added the verified HRO 30/100-cycle model-only showcase evidence and replay entry. Public-label, offline explorer and distribution-integrity checks pass; bulk checkpoints and unrelated research outputs remain unstaged.

## 8. Rule for updating this ledger

Every meaningful run, audit, failure, repair, or user decision adds one dated line to the change log and updates exactly one task state. If the next action changes because of new evidence, revise the ordered queue and record why. The ledger must be updated before the next long process starts and after its natural exit, before any new task is selected.
