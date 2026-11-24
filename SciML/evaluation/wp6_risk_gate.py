"""Explicit evidence gate for WP6 prediction acceptance.

The gate is intentionally conservative.  Uncertainty values do not become an
engineering acceptance decision until calibration, domain validation, solver
confirmation, the energy contract and declared engineering limits are all
present in the evidence manifest.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


REQUIRED_EVIDENCE = (
    "independent_calibration",
    "unseen_domain_validation",
    "new_design_solver_confirmation",
    "energy_contract_complete",
    "engineering_limits_declared",
)


def assess_prediction(
    uncertainty,
    uncertainty_limit,
    evidence: Mapping[str, object],
) -> dict[str, object]:
    """Return a deterministic accept/reject decision with explicit reasons."""

    if uncertainty_limit is None or not np.isfinite(uncertainty_limit) or uncertainty_limit <= 0:
        raise ValueError("a positive finite uncertainty limit is required")
    values = np.asarray(uncertainty, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        return {
            "verdict": "reject_invalid_uncertainty",
            "reasons": ["uncertainty_is_empty_or_nonfinite"],
            "max_uncertainty": None,
            "missing_evidence": list(REQUIRED_EVIDENCE),
        }
    maximum = float(np.max(values))
    if np.any(values < 0):
        return {
            "verdict": "reject_invalid_uncertainty",
            "reasons": ["uncertainty_contains_negative_values"],
            "max_uncertainty": maximum,
            "missing_evidence": list(REQUIRED_EVIDENCE),
        }
    missing = [name for name in REQUIRED_EVIDENCE if not bool(evidence.get(name, False))]
    reasons = []
    if maximum > uncertainty_limit:
        reasons.append("uncertainty_exceeds_declared_limit")
    if missing:
        reasons.append("required_evidence_missing")
    return {
        "verdict": "accept" if not reasons else "reject",
        "reasons": reasons,
        "max_uncertainty": maximum,
        "uncertainty_limit": float(uncertainty_limit),
        "missing_evidence": missing,
        "required_evidence": list(REQUIRED_EVIDENCE),
    }
