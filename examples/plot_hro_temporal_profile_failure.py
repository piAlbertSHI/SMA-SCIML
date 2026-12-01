"""Render the material and spatiotemporal error trade-off from a saved audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/local_studies/hro_temporal_profile_failure_attribution_20261127_r2/audit.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1"
CANDIDATES = ("protected_state_late_light", "protected_state_late_moderate")
PANELS = (("recA", "sma"), ("recA", "htf"), ("recAS", "sma"), ("recAS", "htf"))
PUBLIC_LABELS = {"recA": "Parameter 1", "recAS": "Parameter 2"}
BIN_LABELS = ("0–.2", ".2–.4", ".4–.6", ".6–.8", ".8–1.0")


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    matrices = [
        np.asarray(report["comparison_to_control"][candidate][material][channel]["time_radius_delta_K"], dtype=float)
        for candidate in CANDIDATES
        for material, channel in PANELS
    ]
    limit = max(float(np.max(np.abs(matrix))) for matrix in matrices)
    limit = max(limit, 1e-6)
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.8), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.15, top=0.84, hspace=0.50, wspace=0.25)
    image = None
    for row_index, candidate in enumerate(CANDIDATES):
        for column_index, (material, channel) in enumerate(PANELS):
            axis = axes[row_index, column_index]
            matrix = np.asarray(
                report["comparison_to_control"][candidate][material][channel]["time_radius_delta_K"],
                dtype=float,
            )
            image = axis.imshow(
                matrix,
                norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit),
                cmap="RdBu_r",
                aspect="auto",
            )
            axis.set_xticks(range(5), BIN_LABELS)
            axis.set_yticks(range(5), BIN_LABELS)
            axis.set_xlabel("Normalized radius")
            candidate_label = candidate.replace("protected_state_", "").replace("_", " ")
            axis.set_ylabel(
                f"{candidate_label}\nNormalized time"
                if column_index == 0
                else "Normalized time"
            )
            axis.set_title(f"{PUBLIC_LABELS[material]} · {channel.upper()}")
            for time_index in range(matrix.shape[0]):
                for radius_index in range(matrix.shape[1]):
                    axis.text(
                        radius_index,
                        time_index,
                        f"{matrix[time_index, radius_index]:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black" if abs(matrix[time_index, radius_index]) < 0.55 * limit else "white",
                    )
            axis.tick_params(axis="both", labelsize=8)
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
        colorbar.set_label("ΔRMSE relative to protected-state control (K)")
    fig.suptitle("Late-time profile trade-off by material and field channel", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.045, "Validation-only diagnostic · negative values indicate lower candidate error", ha="center", fontsize=9)
    svg = output / "hro_temporal_profile_failure_attribution.svg"
    png = output / "hro_temporal_profile_failure_attribution.png"
    fig.savefig(svg, format="svg")
    fig.savefig(png, dpi=200)
    plt.close(fig)
    manifest = {
        "status": "generated_hro_temporal_profile_failure_figure",
        "source_sha256": sha(source),
        "generator_sha256": sha(Path(__file__).resolve()),
        "artifacts": {path.name: sha(path) for path in (svg, png)},
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    (output / "hro_temporal_profile_failure_attribution_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
