"""Render the c3s4 HTF ensemble coverage profile from saved audit data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .multicycle_multistep import ROOT
from SciML.models.v12.multistep_historical import sha


DEFAULT_SOURCE = ROOT / "evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1/summary.json"
DEFAULT_OUTPUT = ROOT / "assets/research_v1"
PUBLIC_LABELS = {"recA": "Parameter 1", "recAS": "Parameter 2"}


def _coverage(row: dict[str, object], key: str) -> np.ndarray:
    return np.asarray([item["two_sigma_coverage"] for item in row[key]], dtype=float)[None, :]


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    source = Path(source).resolve()
    output = Path(output).resolve()
    summary = json.loads(source.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    rows = summary["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.89, bottom=0.17, top=0.86, hspace=0.48, wspace=0.22)
    image = None
    for row_index, row in enumerate(rows):
        for column_index, (key, label) in enumerate((("time_bins", "Normalized time"), ("radius_bins", "Normalized radius"))):
            axis = axes[row_index, column_index]
            image = axis.imshow(
                _coverage(row, key),
                aspect="auto",
                vmin=0.0,
                vmax=1.0,
                cmap="viridis",
            )
            public_label = PUBLIC_LABELS.get(row["material"], str(row["material"]))
            axis.set_yticks([0], [public_label])
            axis.set_xticks(range(5), ["0–.2", ".2–.4", ".4–.6", ".6–.8", ".8–1.0"])
            axis.set_xlabel(label)
            axis.set_title(f"{public_label} · {label.lower()}")
            for index, item in enumerate(row[key]):
                axis.text(index, 0, f"{100 * item['two_sigma_coverage']:.0f}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
            axis.tick_params(axis="y", length=0)
            axis.grid(False)
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
        colorbar.set_label("Empirical coverage within ±2 ensemble σ")
        colorbar.set_ticks([0.0, 0.5, 0.9, 1.0])
        colorbar.set_ticklabels(["0%", "50%", "90%", "100%"])
    fig.suptitle("C3S4 HTF ensemble coverage profile", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.035, "Historical diagnostic · nominal reference 90% · coverage is descriptive", ha="center", fontsize=9)
    svg = output / "wp6_hro_uncertainty_profile.svg"
    png = output / "wp6_hro_uncertainty_profile.png"
    fig.savefig(svg, format="svg")
    fig.savefig(png, dpi=200)
    plt.close(fig)
    manifest = {
        "status": "generated_wp6_hro_uncertainty_profile_figure",
        "source_sha256": sha(source),
        "generator_sha256": sha(Path(__file__).resolve()),
        "artifacts": {path.name: sha(path) for path in (svg, png)},
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
    }
    (output / "wp6_hro_uncertainty_profile_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
