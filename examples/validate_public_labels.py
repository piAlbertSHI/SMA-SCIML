"""Check report-facing Markdown for internal parameter and development labels."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INTERNAL_PARAMETER = re.compile(r"(?i)\brecas?\b")
INTERNAL_VERSION = re.compile(r"(?i)\bV(?:12|13)\b")


def _visible_text(line: str) -> str:
    line = re.sub(r"`[^`]*`", "", line)
    return re.sub(r"\]\((?:<[^>]*>|[^)]*)\)", "]", line)


def run() -> dict:
    paths = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    violations = []
    for path in paths:
        in_fence = False
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            visible = _visible_text(line)
            if INTERNAL_PARAMETER.search(visible) or INTERNAL_VERSION.search(visible):
                violations.append({
                    "file": path.relative_to(ROOT).as_posix(),
                    "line": line_number,
                    "text": line,
                })
    result = {
        "status": "passed_public_label_audit" if not violations else "failed_public_label_audit",
        "files_scanned": len(paths),
        "violations": violations,
        "rule": "Visible report prose uses Parameter 1, Parameter 2 and later public labels; internal keys and link destinations are technical provenance.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print structured JSON output")
    args = parser.parse_args()
    result = run()
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else result["status"])
    if result["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
