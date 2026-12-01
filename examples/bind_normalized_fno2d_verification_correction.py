"""Bind post-run verification hardening without repeating scientific fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from examples.fno2d_normalized_operator_parity import (
    ROOT,
    _folds,
    _load_training_only,
    _sha256_file,
    _summary,
    _write_json,
    verify,
)


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1"
UTILITY_PATH = Path(__file__).resolve()
RUNNER_PATH = ROOT / "examples/fno2d_normalized_operator_parity.py"


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bind(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = Path(output).resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("study output must remain inside the repository workspace") from error
    protocol_path = output / "protocol.json"
    summary_path = output / "summary.json"
    correction_path = output / "verification_correction.json"
    if correction_path.exists():
        raise FileExistsError("verification correction already exists; refusing to replace it")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if old_summary.get("status") != "completed_normalized_fno2d_operator_parity":
        raise ValueError("the normalized FNO2D study is not complete")
    if protocol.get("data_contract", {}).get("official_test_labels_loaded") is not False:
        raise ValueError("the protocol does not confirm the sealed test-label boundary")
    if old_summary.get("fresh_solver_calls") != 0 or old_summary.get("official_test_labels_loaded"):
        raise ValueError("the study summary does not satisfy the registered data boundary")

    runner_hash_at_fit = protocol["source_sha256"]["runner"]
    runner_hash_after_hardening = _sha256_file(RUNNER_PATH)
    if runner_hash_at_fit == runner_hash_after_hardening:
        raise ValueError("the recorded runner already matches; a correction is not required")
    correction = {
        "status": "bound_post_run_verification_hardening",
        "protocol_sha256": _sha256_file(protocol_path),
        "training_runner_sha256": runner_hash_at_fit,
        "audit_runner_sha256": runner_hash_after_hardening,
        "audit_utility_path": UTILITY_PATH.relative_to(ROOT).as_posix(),
        "audit_utility_sha256": _sha256_file(UTILITY_PATH),
        "pre_correction_summary_sha256": _sha256_file(summary_path),
        "pre_correction_artifact_manifest_sha256": _canonical_hash(old_summary["artifact_sha256"]),
        "fit_scope": "Only the verifier was extended after the 12 registered fits completed. Model architecture, optimizer, loss, scales used during fitting, fold assignment, seed, update count and fitted checkpoints were not changed or rerun.",
        "verification_extensions": [
            "recompute every fold-local condition, entry-field and residual-target scale from fit rows",
            "validate source, reference-evidence and complete-fold-assignment hashes",
            "validate checkpoint metadata, training-case manifests, update histories and saved optimizer/RNG state",
            "replay every checkpoint, reconstruct pooled metrics, and regenerate the complete artifact inventory",
        ],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
    }
    _write_json(correction_path, correction)

    previous_preflight = old_summary.get("preflight")
    training_data = _load_training_only()
    folds = _folds(training_data)
    rebuilt_summary = _summary(output, training_data, folds, float(old_summary["total_wall_seconds"]))
    if previous_preflight is not None:
        rebuilt_summary["preflight"] = previous_preflight
    _write_json(summary_path, rebuilt_summary)
    verification = verify(output, persist=True)
    rebuilt_summary["verification"] = verification
    _write_json(summary_path, rebuilt_summary)
    return {
        "status": "verified_and_bound_post_run_audit_hardening",
        "output": str(output),
        "training_runner_sha256": runner_hash_at_fit,
        "audit_runner_sha256": runner_hash_after_hardening,
        "verified_neural_checkpoints": verification["verified_neural_checkpoints"],
        "max_replay_difference": verification["max_replay_difference"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "official_test_labels_loaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(bind(args.output), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
