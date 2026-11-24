"""Strict failure-label binding utilities for scalar cases."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Mapping


class FailureLabelContractError(ValueError):
    """Raised when archived failure metadata is ambiguous or malformed."""


@dataclass(frozen=True)
class FailureLabel:
    case_id: str
    scope: str
    status: str
    failure_stage: str
    failure_class: str
    reason: str


def build_failure_index(rows: Iterable[Mapping[str, object]], *, scope: str | None = None) -> dict[str, FailureLabel]:
    """Build a case index without converting missing rows into passing labels."""

    index: dict[str, FailureLabel] = {}
    for row in rows:
        case_id = str(row.get("physical_case_id", row.get("case_id", ""))).strip()
        row_scope = str(row.get("scope", row.get("event_scope", ""))).strip()
        if not case_id or not row_scope:
            raise FailureLabelContractError("every failure row requires case_id and scope")
        if scope is not None and row_scope != scope:
            continue
        status = str(row.get("status", "")).strip().lower()
        if status not in {"failed", "inconclusive", "passed"}:
            raise FailureLabelContractError(f"invalid failure status for {case_id}: {status!r}")
        label = FailureLabel(
            case_id=case_id,
            scope=row_scope,
            status=status,
            failure_stage=str(row.get("failure_stage", "")).strip(),
            failure_class=str(row.get("failure_class", "")).strip(),
            reason=str(row.get("reason", "")).strip(),
        )
        previous = index.get(case_id)
        if previous is not None and previous != label:
            raise FailureLabelContractError(f"conflicting failure labels for {case_id}")
        index[case_id] = label
    return index


def audit_binding(case_ids: Iterable[str], index: Mapping[str, FailureLabel]) -> dict[str, object]:
    """Report bound and unbound cases while preserving missingness explicitly."""

    ids = [str(case_id) for case_id in case_ids]
    if len(ids) != len(set(ids)):
        raise FailureLabelContractError("scalar case ids must be unique")
    bound = [case_id for case_id in ids if case_id in index]
    unbound = [case_id for case_id in ids if case_id not in index]
    return {
        "case_count": len(ids),
        "bound_count": len(bound),
        "unbound_count": len(unbound),
        "bound_case_ids": bound,
        "unbound_case_ids": unbound,
        "failure_labels_complete": not unbound,
        "missing_labels_are_not_pass_labels": True,
    }
