# WP6 evidence readiness audit — 2026-12-03

## Scope

This audit reconciles the existing WP6 records only. It does not fit a new
model, reveal a new label, or call the physical solver. The authoritative
replay bundle is
`evidence/local_studies/wp6_evidence_readiness_20261203_r6/`.

The audit uses **Parameter 1** and **Parameter 2** in report-facing text. The
legacy material aliases remain only in archived case keys and compatibility
code.

## Verified findings

### Scalar ensemble and finite-sample intervals

- The archived scalar model has five ensemble members and the existing
  37/13/13 train/calibration/test split.
- The nominal 90% simultaneous interval is finite because 13 calibration
  cases give rank 13. The recorded historical test coverage is 1.0 on the 13
  cases.
- The nominal 95% interval requires rank 14 with only 13 calibration cases.
  The correct result is an unbounded interval; replacing it with a smaller
  quantile would be invalid.
- The Parameter 2 OOD AUROC is 1.0 for the detector trained without Parameter
  2, but the known category rule is also perfect. This is a category-separation
  diagnostic, not evidence of general uncertainty detection or a failure
  classifier.
- Aleatoric uncertainty is not identified by the deterministic single-observation
  archive.

The old WP6 r1 manifest also has a reproducibility gap: three binary artifacts
listed in its manifest are absent from the archive, and two recorded artifact
hashes no longer match the files present. The current `data/uq_predictions.npz`
snapshot is bound by hash and supplies the numerical arrays used for the
deterministic checks. The audit records the missing and mismatched historical
entries; it does not rewrite them.

### Parameter transfer and valid-only calibration

- Parameter 1 calibration transferred to the seven Parameter 2 cases is a
  descriptive transfer result. It is not an independent calibration guarantee.
- A one-case Parameter 2 calibration requires rank 2 for 90% coverage and is
  therefore unbounded.
- The valid-only reconciliation contains 54 valid physics cases and 9 invalid
  cases. Eight invalid cases are in training and one is in test; calibration
  contains no invalid case. Removing invalid cases changes the historical
  population but does not establish independent calibration.

### HRO uncertainty and spatial coverage

The HRO ensemble and conformal records remain historical diagnostics:

| Record | Calibration cases | Historical evaluation | Coverage result |
|---|---:|---:|---:|
| Ensemble spread | 2 internal / 4 sealed | 4 sealed cases | Mean two-sigma state 0.222; field 0.535 |
| Conformal diagnostic | 2 internal | 4 sealed cases | State 0.862; field 0.884 at nominal 0.90 |

The spatial profile localizes the failure of the raw spread signal. Parameter 1
has worst time undercoverage of 0.583 in normalized time 0.6–0.8 and worst
radial undercoverage of 0.907 in the outer band 0.8–1.0. Parameter 2 has worst
time undercoverage of 0.906 in time 0.0–0.2 and outer-radial undercoverage of
0.864. These profiles do not authorize engineering limits.

### Active learning and design screening

The archive contains nine fixed-budget replays: random, uncertainty and
composite acquisition, three seeds, and budgets 12, 17 and 22. All replays
reveal 22 cases while leaving 15 unrevealed; calibration cases were never
queried and test metrics were not used for acquisition. No physical solver
calls were made. The records support exploratory comparison only; no strategy
is universally superior.

The archived design audit replayed its selection and reports a normalized
hypervolume gain of 0.00725, but engineering safety is not certified and no
new-design frozen solver confirmation exists.

## Acceptance boundary

The conservative gate rejects all 13 scalar test predictions because the
required evidence set is incomplete. The acceptance matrix disables every
engineering acceptance route. WP6 therefore passes as a bounded research
diagnostic, not as a deployable uncertainty or rejection system.

The following items remain open:

1. An independent, pre-registered calibration cohort.
2. Risk among predictions accepted by a future uncertainty threshold.
3. Material and geometry extrapolation beyond current Parameter 1/Parameter 2
   support.
4. Frozen physical-solver confirmation for new designs.
5. Engineering rejection limits tied to the physical and energy contract.
6. Aleatoric-noise decomposition from repeated or measured observations.

## Verification and provenance

Run the following from the repository root:

```text
python -m py_compile examples/audit_wp6_evidence_readiness.py
python examples/audit_wp6_evidence_readiness.py --output evidence/local_studies/wp6_evidence_readiness_20261203_r6 --verify-only
```

The verification record reports zero fresh training calls and zero fresh
physical-solver calls. Earlier r1–r5 directories are retained as diagnostic
history for the format and manifest issues found while repairing the audit.
