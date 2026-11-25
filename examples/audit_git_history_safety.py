"""Scan all reachable Git text blobs for known sensitive-text patterns."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/git_history_safety_20261124"
TEXT_SUFFIXES = (".md", ".py", ".json", ".txt", ".yml", ".yaml", ".toml", ".js", ".html", ".css", ".m", ".csv")
PATTERNS = (
    ("absolute_user_path", re.compile(r"(?i)[A-Z]:[\\/]+Users[\\/]")),
    ("github_token", re.compile(r"(?i)(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"AKIA[A-Z0-9]{16}")),
)


def _objects() -> list[tuple[str, str]]:
    result = subprocess.run(
        ["git", "rev-list", "--objects", "--all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    objects = []
    stdout = result.stdout.decode("utf-8", errors="replace")
    for line in stdout.splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2:
            objects.append((parts[0], parts[1]))
    return objects


def _blob_stream(object_ids: list[str]):
    # Keep each request bounded so the parent never fills the child's stdin
    # pipe while waiting to drain stdout on large repositories.
    batch_size = 512
    for start in range(0, len(object_ids), batch_size):
        batch = object_ids[start : start + batch_size]
        result = subprocess.run(
            ["git", "cat-file", "--batch"],
            cwd=ROOT,
            input=("\n".join(batch) + "\n").encode("ascii"),
            capture_output=True,
            check=True,
        )
        payload_stream = result.stdout
        offset = 0
        for object_id in batch:
            header_end = payload_stream.find(b"\n", offset)
            if header_end < 0:
                raise RuntimeError("git cat-file returned a truncated batch")
            fields = payload_stream[offset:header_end].split()
            offset = header_end + 1
            if len(fields) < 3 or fields[1] != b"blob":
                continue
            size = int(fields[2])
            payload = payload_stream[offset : offset + size]
            if len(payload) != size:
                raise RuntimeError("git cat-file returned a truncated blob")
            offset += size
            if payload_stream[offset : offset + 1] == b"\n":
                offset += 1
            yield object_id, size, payload


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new Git history safety audit directory")
    entries = _objects()
    path_by_object: dict[str, list[str]] = {}
    for object_id, path in entries:
        path_by_object.setdefault(object_id, []).append(path)
    object_ids = list(path_by_object)
    text_object_ids = [
        object_id
        for object_id, paths in path_by_object.items()
        if any(path.lower().endswith(TEXT_SUFFIXES) for path in paths)
    ]
    hits: list[dict[str, object]] = []
    scanned = 0
    skipped_large = 0
    for object_id, size, payload in _blob_stream(text_object_ids):
        if size > 5 * 1024 * 1024:
            skipped_large += 1
            continue
        text = payload.decode("utf-8", errors="ignore")
        scanned += 1
        matched = [name for name, pattern in PATTERNS if pattern.search(text)]
        if matched:
            hits.append({"object_id": object_id, "paths": path_by_object[object_id], "patterns": matched})
    report = {
        "status": "completed_git_history_safety_scan",
        "reachable_object_path_entries": len(entries),
        "unique_text_blobs_considered": len(text_object_ids),
        "text_blobs_scanned": scanned,
        "large_blobs_skipped": skipped_large,
        "sensitive_pattern_hit_count": len(hits),
        "hits": hits,
        "scope": "known pattern scan over reachable Git text blobs; not an exhaustive security review",
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "interpretation": "A zero hit count means the listed patterns were absent from scanned text blobs. Ownership, unpublished material and semantic security review remain separate release requirements.",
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
        "reachable_object_path_entries": report["reachable_object_path_entries"],
        "text_blobs_scanned": report["text_blobs_scanned"],
        "sensitive_pattern_hit_count": report["sensitive_pattern_hit_count"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
