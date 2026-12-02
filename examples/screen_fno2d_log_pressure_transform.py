"""Command-line wrapper for the frozen log-pressure FNO2D screen."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from examples import screen_fno2d_log_pressure_transform_core as core
from threadpoolctl import threadpool_limits


def _read_json_value(path: Path) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, (dict, list)):
        raise ValueError(f"expected a JSON object or array in {path}")
    return value


def main() -> None:
    # Training histories are JSON arrays; keep the protocol-bound fit runner
    # unchanged so its recorded SHA-256 remains reproducible.
    core._read_json = _read_json_value
    core.torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        core.main()


if __name__ == "__main__":
    main()
