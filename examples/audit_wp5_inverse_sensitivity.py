"""Audit provenance and contracts for the saved WP5 sensitivity study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/experiments/wp5_inverse_sensitivity_20261127_r1"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp5_inverse_sensitivity_20261127_r1"
SCHEMES = ("interior_grid", "central_band", "near_boundary")
NOISE_LEVELS = (0.0, 0.003, 0.01, 0.03)


def _load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate(source: Path) -> dict[str, object]:
    protocol = _load(source / "protocol.json")
    summary = _load(source / "summary.json")
    records = _load(source / "records.json")
    if protocol["status"] != "prepared_wp5_controlled_sensitivity":
        raise ValueError("Unexpected WP5 protocol status")
    if summary["status"] != "completed_wp5_controlled_sensitivity":
        raise ValueError("Unexpected WP5 summary status")
    if protocol["manufactured_not_SMA"] is not True or summary["manufactured_not_SMA"] is not True:
        raise ValueError("Manufactured-equation boundary is missing")
    if tuple(protocol["noise_levels_sd"]) != NOISE_LEVELS:
        raise ValueError("Noise grid changed")
    if set(protocol["observation_schemes"]) != set(SCHEMES):
        raise ValueError("Observation scheme set changed")
    if len(records) != len(SCHEMES) * len(NOISE_LEVELS) or summary["record_count"] != len(records):
        raise ValueError("Record count is inconsistent")
    if summary["fresh_solver_calls"] != 0:
        raise ValueError("Fresh solver calls recorded")
    for record in records:
        if record["scheme"] not in SCHEMES or record["noise_sd"] not in NOISE_LEVELS:
            raise ValueError("Unexpected sensitivity record")
        if not all(np.isfinite(record[key]) for key in (
            "identified_diffusivity",
            "relative_parameter_error",
            "dense_field_rmse",
            "dense_field_max_abs",
            "pde_residual_rms",
            "observation_sensitivity_l2",
        )):
            raise ValueError("Non-finite sensitivity record")
    expected_sources = {
        "SciML/models/v12/learning_pinn_inverse.py": ROOT / "SciML/models/v12/learning_pinn_inverse.py",
        "examples/wp5_inverse_sensitivity.py": ROOT / "examples/wp5_inverse_sensitivity.py",
    }
    for relative, path in expected_sources.items():
        if protocol["source_sha256"][relative] != sha(path):
            raise ValueError(f"Source changed: {relative}")
    return {
        "protocol": protocol,
        "summary": summary,
        "records": records,
        "protocol_sha256": sha(source / "protocol.json"),
        "summary_sha256": sha(source / "summary.json"),
        "records_sha256": sha(source / "records.json"),
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP5 sensitivity audit directory")
    checked = _validate(source)
    report = {
        "status": "verified_wp5_controlled_sensitivity",
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "protocol_sha256": checked["protocol_sha256"],
        "summary_sha256": checked["summary_sha256"],
        "records_sha256": checked["records_sha256"],
        "record_count": len(checked["records"]),
        "schemes": list(SCHEMES),
        "noise_levels_sd": list(NOISE_LEVELS),
        "learning_only": True,
        "manufactured_not_SMA": True,
        "fresh_training_calls": checked["summary"]["fresh_training_calls"],
        "fresh_solver_calls": 0,
        "interpretation": "Controlled manufactured-equation sensitivity evidence with fixed noise direction and observation geometry. It remains descriptive and does not establish SMA parameter calibration.",
    }
    output.mkdir(parents=True)
    write(output / "audit.json", report)
    return {
        "status": report["status"],
        "record_count": report["record_count"],
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    report = _load(output / "audit.json")
    source = ROOT / report["source"]
    checked = _validate(source)
    for key in ("protocol_sha256", "summary_sha256", "records_sha256"):
        if report[key] != checked[key]:
            raise ValueError(f"WP5 source hash changed: {key}")
    if report["record_count"] != len(checked["records"]):
        raise ValueError("WP5 record count changed")
    return {
        "status": "verified_wp5_controlled_sensitivity",
        "record_count": report["record_count"],
        "fresh_training_calls": report["fresh_training_calls"],
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
