"""Check report-facing Markdown for internal parameter and development labels."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INTERNAL_PARAMETER = re.compile(r"(?i)\brecas?\b")
INTERNAL_VERSION = re.compile(r"(?i)\bV(?:12|13)\b")
GENERIC_MODEL_LABEL = re.compile(
    r"(?i)\b(?:new|old)\s+(?:neural\s+)?models?\b|新模型|旧模型|新神经权重|旧神经模型"
)


def _visible_text(line: str) -> str:
    line = re.sub(r"`[^`]*`", "", line)
    return re.sub(r"\]\((?:<[^>]*>|[^)]*)\)", "]", line)


def _asset_visible_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<metadata.*?</metadata>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def run() -> dict:
    paths = [
        ROOT / "README.md",
        ROOT / "archive/README.md",
        ROOT / "archive/presentation/training-report.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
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
            if (
                INTERNAL_PARAMETER.search(visible)
                or INTERNAL_VERSION.search(visible)
                or GENERIC_MODEL_LABEL.search(visible)
            ):
                violations.append({
                    "file": path.relative_to(ROOT).as_posix(),
                    "line": line_number,
                    "text": line,
                })
    asset_paths = sorted((ROOT / "assets").rglob("*.svg")) + sorted((ROOT / "assets").rglob("*.html"))
    for path in asset_paths:
        visible = _asset_visible_text(path)
        for match in INTERNAL_PARAMETER.finditer(visible):
            start = max(0, match.start() - 80)
            end = min(len(visible), match.end() + 80)
            violations.append({
                "file": path.relative_to(ROOT).as_posix(),
                "line": None,
                "text": visible[start:end],
            })
        for match in INTERNAL_VERSION.finditer(visible):
            start = max(0, match.start() - 80)
            end = min(len(visible), match.end() + 80)
            violations.append({
                "file": path.relative_to(ROOT).as_posix(),
                "line": None,
                "text": visible[start:end],
            })
        for match in GENERIC_MODEL_LABEL.finditer(visible):
            start = max(0, match.start() - 80)
            end = min(len(visible), match.end() + 80)
            violations.append({
                "file": path.relative_to(ROOT).as_posix(),
                "line": None,
                "text": visible[start:end],
            })
    result = {
        "status": "passed_public_label_audit" if not violations else "failed_public_label_audit",
        "files_scanned": len(paths) + len(asset_paths),
        "violations": violations,
        "rule": "Visible report prose uses Parameter 1, Parameter 2 and later public labels; generic model labels and internal keys are reserved for technical provenance.",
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
