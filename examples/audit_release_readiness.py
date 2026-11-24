"""Static release-readiness audit for the private SMA-SCIML repository."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/release_readiness_20261124"
REQUIRED_FILES = (
    "README.md",
    "requirements.txt",
    "CONTRIBUTING.md",
    "docs/QUICKSTART.md",
    "docs/PUBLIC_RELEASE_CHECKLIST.md",
    "docs/DATA_CARD.md",
    "docs/MODELS.md",
    "docs/HRO_RESEARCH_DESIGN.md",
    "assets/showcase/explorer.html",
)
SENSITIVE_PATTERNS = (
    r"(?i)[A-Z]:[\\/]+Users[\\/]",
    r"gh[pousr]_[A-Za-z0-9]{30,}",
    r"github_pat_[A-Za-z0-9_]{30,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"AKIA[A-Z0-9]{16}",
)


def _git_status() -> list[str]:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new release-readiness audit directory")
    missing_files = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    bilingual_markers = {
        "english_project_name": "SMA-SCIML" in readme,
        "chinese_project_description": "弹热制冷" in readme,
        "english_architecture": "Hierarchical Recurrent Operator" in readme,
        "chinese_architecture": "分层循环算子" in readme,
        "english_quickstart": "Quickstart" in readme,
        "chinese_quickstart": "快速开始" in readme,
    }
    scan_files = [ROOT / path for path in REQUIRED_FILES if (ROOT / path).is_file()]
    sensitive_hits = []
    for path in scan_files:
        text = path.read_text(encoding="utf-8", errors="strict")
        for pattern in SENSITIVE_PATTERNS:
            if re.search(pattern, text):
                sensitive_hits.append({"file": path.relative_to(ROOT).as_posix(), "pattern": pattern})
    try:
        git_status = _git_status()
        git_status_error = None
    except (OSError, subprocess.CalledProcessError) as exc:
        git_status = []
        git_status_error = str(exc)
    license_files = [
        path.name
        for path in ROOT.iterdir()
        if path.is_file() and path.name.lower().startswith("license")
    ]
    clean_environment_evidence = ROOT / "evidence/local_studies/release_clean_environment_20261124/audit.json"
    clean_environment_verified = False
    if clean_environment_evidence.is_file():
        clean_environment = json.loads(clean_environment_evidence.read_text(encoding="utf-8"))
        clean_environment_verified = (
            clean_environment.get("status") == "passed_clean_environment_offline_replay"
            and clean_environment.get("requirements_install_exit") == 0
            and clean_environment.get("bundle_validation_exit") == 0
            and clean_environment.get("formal_hro_replay_exit") == 0
        )
    report = {
        "status": "completed_private_release_readiness_audit",
        "repository": "SMA-SCIML",
        "visibility_change_requested": False,
        "required_files_complete": not missing_files,
        "missing_required_files": missing_files,
        "bilingual_markers": bilingual_markers,
        "bilingual_readme_complete": all(bilingual_markers.values()),
        "sensitive_pattern_hits": sensitive_hits,
        "license_files_present": license_files,
        "license_selection_complete": bool(license_files),
        "working_tree_clean": not git_status and git_status_error is None,
        "git_status_entries": git_status,
        "git_status_error": git_status_error,
        "clean_environment_installation_verified": clean_environment_verified,
        "browser_rendering_acceptance": "pending_real_browser_review",
        "ownership_and_redistribution_review": "pending_owner_and_collaborator_review",
        "independent_scientific_validation": "pending",
        "public_release_ready": bool(
            not missing_files
            and all(bilingual_markers.values())
            and not sensitive_hits
            and bool(license_files)
            and not git_status
            and git_status_error is None
        ),
        "interpretation": "The private repository has a complete presentation-oriented inventory when required files and terminology pass, but public release remains closed until licensing, ownership, clean-environment installation and real-browser acceptance are independently completed.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({
        "status": report["status"],
        "required_files_complete": report["required_files_complete"],
        "bilingual_readme_complete": report["bilingual_readme_complete"],
        "sensitive_hit_count": len(report["sensitive_pattern_hits"]),
        "license_selection_complete": report["license_selection_complete"],
        "working_tree_clean": report["working_tree_clean"],
        "public_release_ready": report["public_release_ready"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
