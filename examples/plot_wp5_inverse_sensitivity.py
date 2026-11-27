"""Render the saved WP5 noise and observation-geometry sensitivity study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/experiments/wp5_inverse_sensitivity_20261127_r1/records.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1"
SCHEMES = ("interior_grid", "central_band", "near_boundary")
SCHEME_LABELS = ("Interior grid", "Central band", "Near boundary")
NOISE_LABELS = ("0", ".003", ".01", ".03")


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    records = json.loads(source.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    matrices = {}
    for metric in ("relative_parameter_error", "dense_field_rmse"):
        matrices[metric] = np.asarray([
            [next(record[metric] for record in records if record["scheme"] == scheme and record["noise_sd"] == noise)
             for noise in (0.0, 0.003, 0.01, 0.03)]
            for scheme in SCHEMES
        ])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.18, top=0.82, wspace=0.38)
    titles = ("Relative diffusivity error", "Dense temperature RMSE")
    labels = ("Relative parameter error", "RMSE")
    image = None
    for axis, metric, title, colorbar_label in zip(axes, matrices, titles, labels):
        image = axis.imshow(matrices[metric], aspect="auto", cmap="viridis")
        axis.set_xticks(range(4), NOISE_LABELS)
        axis.set_yticks(range(3), SCHEME_LABELS)
        axis.set_xlabel("Observation noise SD")
        axis.set_title(title)
        for row in range(3):
            for column in range(4):
                axis.text(column, row, f"{matrices[metric][row, column]:.3f}", ha="center", va="center", fontsize=9, color="white" if matrices[metric][row, column] > np.mean(matrices[metric]) else "black")
        colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label(colorbar_label)
    fig.suptitle("Manufactured-equation inverse sensitivity", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.045, "Fixed seed and normalized noise direction · descriptive WP5 diagnostic", ha="center", fontsize=9)
    svg = output / "wp5_inverse_sensitivity.svg"
    png = output / "wp5_inverse_sensitivity.png"
    fig.savefig(svg, format="svg")
    fig.savefig(png, dpi=200)
    plt.close(fig)
    manifest = {
        "status": "generated_wp5_inverse_sensitivity_figure",
        "source_sha256": sha(source),
        "generator_sha256": sha(Path(__file__).resolve()),
        "artifacts": {path.name: sha(path) for path in (svg, png)},
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    (output / "wp5_inverse_sensitivity_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
