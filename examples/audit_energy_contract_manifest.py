"""Audit the semantic energy manifest gate without training or solver calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from SciML.evaluation.energy_contract_manifest import EnergyContractManifest


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "docs/ENERGY_CONTRACT_MANIFEST_TEMPLATE.json"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/hro_energy_contract_manifest_20261127_r1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate(template: Path) -> dict[str, object]:
    manifest = EnergyContractManifest.load(template)
    status = manifest.status()
    if status["manifest_complete"] or status["autonomous_energy_claim_allowed"]:
        raise ValueError("the blank energy manifest unexpectedly opened the autonomous gate")
    if status["schema_issues"]:
        raise ValueError(f"template contains schema issues: {status['schema_issues']}")
    return {
        "status": "verified_energy_contract_manifest_gate_closed",
        "template": str(template.relative_to(ROOT)).replace("\\", "/"),
        "template_sha256": _sha256(template),
        "manifest_status": status,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "The template is structurally valid but unresolved semantic declarations keep autonomous energy acceptance closed.",
    }


def run(template: Path = DEFAULT_TEMPLATE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    template = Path(template).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"use a new energy manifest audit directory: {output}")
    result = _evaluate(template)
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    protocol = {
        "status": "written_before_energy_contract_manifest_audit",
        "template": result["template"],
        "template_sha256": result["template_sha256"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return {
        "status": result["status"],
        "missing_field_count": len(result["manifest_status"]["missing_fields"]),
        "schema_issue_count": len(result["manifest_status"]["schema_issues"]),
        "fresh_solver_calls": 0,
    }


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    output = Path(output).resolve()
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    template = ROOT / protocol["template"]
    if _sha256(template) != protocol["template_sha256"]:
        raise ValueError("energy manifest template changed")
    expected = _evaluate(template)
    if audit != expected:
        raise ValueError("energy manifest audit replay mismatch")
    return {
        "status": audit["status"],
        "missing_field_count": len(audit["manifest_status"]["missing_fields"]),
        "schema_issue_count": len(audit["manifest_status"]["schema_issues"]),
        "fresh_solver_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.template, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
