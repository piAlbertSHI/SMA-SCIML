# Grid and geometry generalization boundary — 2026-12-03

## Scope

This is a frozen, read-only reconciliation of the existing FNO2D resolution,
HRO coordinate-query, graph nonuniform-grid and dataset-coverage records. No
new fit, physical solver call or model selection decision was made. The
machine-readable audit is
`evidence/local_studies/grid_geometry_generalization_20261203_r1/`.

## What the existing records support

### FNO2D resolution response

The saved three-seed FNO2D checkpoints were queried on 51, 101 and 201 spatial
points using the 20-field historical held-out cohort. Relative to the 101-point
query:

- 51 points changed future full-field RMSE by **−0.22%**.
- 201 points changed future full-field RMSE by **+0.20%**.
- The exact entry gate remained zero error at all three grids.

Inputs and reference fields were linearly interpolated from the recorded
101-point grid. This establishes numerical resolution robustness for the saved
decoder, not independent mesh transfer.

### HRO coordinate queries

The two saved HRO candidates were replayed on the archived 101-point grid, a
uniform 51-point grid and a nonuniform 51-point grid. The record contains 120
case-stage rows. Future RMSE changes relative to the 101-point query were below
1% in aggregate for both candidates. The two fixed third-cycle cooling stage cases
remain heterogeneous:

| Candidate | Query grid | Parameter 1 Cycle 3 · Cooling stage RMSE | Parameter 2 Cycle 3 · Cooling stage RMSE |
|---|---|---:|---:|
| Protected state control | uniform 51 | 1.100 K | 1.496 K |
| Protected state control | nonuniform 51 | 1.025 K | 1.392 K |
| Fluid-separated balanced | uniform 51 | 1.105 K | 1.450 K |
| Fluid-separated balanced | nonuniform 51 | 1.028 K | 1.338 K |

These are coordinate-query diagnostics. All reference fields are interpolated
from the 101-point archive and the historical cohort is reused.

### Graph operator nonuniform query

The existing graph checkpoint changes from **3.148 K** on the uniform query to
**3.113 K** on the nonuniform query, a relative change of **−1.11%**. Entry
error is exactly zero on both grids. The reference field is again interpolated
from the same uniform archive.

### Dataset support

The current single-cycle archive contains 63 cases: 56 Parameter 1 and 7
Parameter 2 cases, five recorded geometry pairs and one-cycle labels. The
historical multicycle snapshot contains 12 cases. These cohorts provide
within-support geometry and coordinate variation, but no independent mesh,
thickness-ratio or unseen-geometry truth.

## Boundary and next evidence

The records establish implementation robustness for coordinate queries and
small resolution changes. They do not establish:

1. independent mesh or grid generalization;
2. a frozen geometry holdout with a pre-registered split;
3. independent thickness-ratio transfer;
4. geometry transfer to a new material or a third parameter group.

The next meaningful step requires an independent frozen geometry/mesh export
or a new-data decision. Existing interpolation diagnostics should not be
relabelled as independent-grid validation.

## Verification

From the repository root:

```text
python -m py_compile examples/audit_grid_geometry_generalization.py
python examples/audit_grid_geometry_generalization.py --output evidence/local_studies/grid_geometry_generalization_20261203_r1 --verify-only
```

The verification record reports zero fresh training calls and zero fresh
physical-solver calls.
