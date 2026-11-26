"""Audit whether WP2 scalar cases bind to HRO state-field cases."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_SCALAR = ROOT / "data/scalar63.npz"
DEFAULT_HRO = ROOT / "data/historical12_state.npz"
DEFAULT_LABELS = ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_hro_binding_20261126_r1"
SIGNATURE = re.compile(r"_(reca|recas)_\d+_(r\d+_t\d+_p\d+_v\d+_t2p\d+_\d+c)", re.IGNORECASE)


def _signature(case_id: str) -> tuple[str, str] | None:
    match = SIGNATURE.search(case_id)
    if match is None:
        return None
    return match.group(1).lower(), match.group(2).lower()


def _case_ids(path: Path) -> list[str]:
    with np.load(path, allow_pickle=False) as loaded:
        return loaded["case_ids"].astype(str).tolist()


def run(
    scalar_path: Path = DEFAULT_SCALAR,
    hro_path: Path = DEFAULT_HRO,
    labels_path: Path = DEFAULT_LABELS,
    output: Path = DEFAULT_OUTPUT,
) -> dict[str, object]:
    scalar_path = Path(scalar_path).resolve()
    hro_path = Path(hro_path).resolve()
    labels_path = Path(labels_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP2-HRO binding audit directory")
    scalar_ids = _case_ids(scalar_path)
    hro_ids = _case_ids(hro_path)
    exact_intersection = sorted(set(scalar_ids) & set(hro_ids))
    scalar_signatures = {_signature(case_id) for case_id in scalar_ids}
    hro_signatures = {_signature(case_id) for case_id in hro_ids}
    scalar_signatures.discard(None)
    hro_signatures.discard(None)
    signature_intersection = sorted(scalar_signatures & hro_signatures)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    result = {
        "status": "completed_wp2_hro_binding_boundary_audit",
        "scalar_snapshot": str(scalar_path.relative_to(ROOT)).replace("\\", "/"),
        "scalar_snapshot_sha256": sha(scalar_path),
        "hro_snapshot": str(hro_path.relative_to(ROOT)).replace("\\", "/"),
        "hro_snapshot_sha256": sha(hro_path),
        "labels": str(labels_path.relative_to(ROOT)).replace("\\", "/"),
        "labels_sha256": sha(labels_path),
        "scalar_case_count": len(scalar_ids),
        "hro_case_count": len(hro_ids),
        "exact_case_id_intersection": exact_intersection,
        "canonical_signature_intersection": [list(row) for row in signature_intersection],
        "scalar_signature_count": len(scalar_signatures),
        "hro_signature_count": len(hro_signatures),
        "label_reconciliation_status": labels["status"],
        "state_field_failure_binding_established": False,
        "scalar_failure_prediction_authorized_for_hro": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The scalar risk labels and HRO state-field cases are separate cohorts with no exact or canonical design-signature overlap. The WP2 risk model cannot be presented as an HRO failure predictor until a shared case-level binding is exported.",
    }
    if exact_intersection or signature_intersection:
        raise ValueError("Unexpected WP2-HRO case binding overlap")
    output.mkdir(parents=True)
    write(output / "audit.json", result)
    write(output / "protocol.json", {
        "status": "written_before_wp2_hro_binding_audit",
        "scalar_snapshot_sha256": result["scalar_snapshot_sha256"],
        "hro_snapshot_sha256": result["hro_snapshot_sha256"],
        "labels_sha256": result["labels_sha256"],
        "canonical_signature_rule": SIGNATURE.pattern,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    })
    return {
        "status": result["status"],
        "scalar_case_count": result["scalar_case_count"],
        "hro_case_count": result["hro_case_count"],
        "exact_case_id_intersection": 0,
        "canonical_signature_intersection": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    for path_key, hash_key in (("scalar_snapshot", "scalar_snapshot_sha256"), ("hro_snapshot", "hro_snapshot_sha256"), ("labels", "labels_sha256")):
        if sha(ROOT / audit[path_key]) != protocol[hash_key]:
            raise ValueError(f"WP2-HRO binding source changed: {path_key}")
    if audit["exact_case_id_intersection"] or audit["canonical_signature_intersection"]:
        raise ValueError("Binding audit unexpectedly contains overlap")
    if audit["state_field_failure_binding_established"] or audit["scalar_failure_prediction_authorized_for_hro"]:
        raise ValueError("Binding audit cannot authorize HRO failure prediction")
    return {
        "status": "verified_wp2_hro_binding_boundary_audit",
        "scalar_case_count": audit["scalar_case_count"],
        "hro_case_count": audit["hro_case_count"],
        "exact_case_id_intersection": 0,
        "canonical_signature_intersection": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalar", type=Path, default=DEFAULT_SCALAR)
    parser.add_argument("--hro", type=Path, default=DEFAULT_HRO)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.scalar, args.hro, args.labels, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
