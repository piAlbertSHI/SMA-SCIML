"""Persist and verify the read-only radial-screen source preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .hro_radial_composite_screen import preflight
from .multicycle_multistep import ROOT, write
from SciML.models.v12.multistep_historical import sha


DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_radial_composite_preflight_20261127_r2"
RADIAL_SOURCE = ROOT / "examples/hro_radial_composite_screen.py"


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stable_preflight(report: dict[str, object]) -> dict[str, object]:
    """Return preflight fields that remain invariant after a later run."""
    stable = dict(report)
    stable.pop("output_exists", None)
    return stable


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new radial preflight evidence directory")
    report = {
        "status": "completed_hro_radial_composite_preflight",
        "preflight": preflight(),
        "audit_source_sha256": sha(Path(__file__)),
        "radial_source_sha256": sha(RADIAL_SOURCE),
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_cases_opened": False,
    }
    output.mkdir(parents=True)
    write(output / "preflight.json", report)
    write(output / "manifest.json", {"sha256": {"preflight.json": sha(output / "preflight.json")}})
    return {
        "status": report["status"],
        "source_code_refresh_required": report["preflight"]["source_code_refresh_required"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    report = _read(output / "preflight.json")
    manifest = _read(output / "manifest.json")
    if report["status"] != "completed_hro_radial_composite_preflight":
        raise ValueError("Unexpected radial preflight status")
    if manifest["sha256"]["preflight.json"] != sha(output / "preflight.json"):
        raise ValueError("Radial preflight manifest mismatch")
    if report["audit_source_sha256"] != sha(Path(__file__)):
        raise ValueError("Radial preflight audit source changed")
    if report["radial_source_sha256"] != sha(RADIAL_SOURCE):
        raise ValueError("Radial screen source changed")
    if _stable_preflight(report["preflight"]) != _stable_preflight(preflight()):
        raise ValueError("Radial preflight replay mismatch")
    if report["fresh_training_calls"] != 0 or report["fresh_solver_calls"] != 0:
        raise ValueError("Radial preflight recorded fresh computation")
    return {
        "status": "verified_hro_radial_composite_preflight",
        "source_code_refresh_required": report["preflight"]["source_code_refresh_required"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
