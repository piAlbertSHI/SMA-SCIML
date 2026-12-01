"""Plot held-out SMA readout changes using neutral Parameter labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from .multicycle_multistep import ROOT


DEFAULT_STUDY = ROOT / "evidence/local_studies/hro_parameter_sma_condition_cv_20261201_r1"
DEFAULT_ARCHIVE = ROOT / "evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/derived_multicycle_cases.npz"
DEFAULT_FIGURE = ROOT / "assets/research_v1/hro_parameter_sma_condition_cv_20261201_parameter_labels.png"
PARAMETERS = ("Parameter 1", "Parameter 2")
METRICS = (
    ("c2s4_sma_late_K", "Cycle 2 · late SMA"),
    ("c2s4_sma_future_K", "Cycle 2 · full SMA"),
    ("c1s4_sma_future_K", "Cycle 1 · full SMA"),
    ("c2s4_full_field_future_K", "Cycle 2 · full field"),
)


def _condition_rows(archive_path: Path) -> dict[str, np.ndarray]:
    with np.load(archive_path, allow_pickle=False) as archive:
        case_ids = archive["2cycle_case_ids"].astype(str)
        labels = archive["2cycle_parameter_labels"].astype(str)
        controls = np.asarray(archive["2cycle_control"], dtype=float)
        names = archive["parameter_control_names"].astype(str).tolist()
    if controls.shape != (10, 9) or len(case_ids) != 10 or len(labels) != 10:
        raise ValueError("Expected the audited ten-condition two-cycle archive")
    if set(labels) != set(PARAMETERS):
        raise ValueError("The archive must contain exactly the registered Parameter sets")
    index = {name: i for i, name in enumerate(names)}
    required = ("radius_m", "thickness_m", "pressure_Pa", "flush_volume_target_ratio")
    if any(name not in index for name in required):
        raise ValueError("The archive does not expose the registered geometry and control fields")
    rows = {}
    for case_id, label, control in zip(case_ids, labels, controls):
        rows[hashlib.sha256(case_id.encode("utf-8")).hexdigest()] = np.asarray(
            [control[index[name]] for name in required], dtype=float
        )
    return rows


def plot(study: Path = DEFAULT_STUDY, archive: Path = DEFAULT_ARCHIVE,
         target: Path = DEFAULT_FIGURE) -> Path:
    study, archive, target = Path(study).resolve(), Path(archive).resolve(), Path(target).resolve()
    summary = json.loads((study / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    if summary["status"] != "completed_parameter_sma_condition_cv":
        raise ValueError("Expected the completed parameter-conditioned SMA condition CV")
    if (summary["fresh_solver_calls"] != 0 or summary["fresh_training_branches"] != 30
            or protocol["data_policy"]["fresh_backbone_training"] != 0):
        raise ValueError("Expected the audited 30-branch adapter study without solver/backbone reruns")
    conditions = _condition_rows(archive)

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Preserve existing figure: {target}")

    fig = plt.figure(figsize=(15.8, 6.4))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.035),
                            left=0.31, right=0.965, top=0.83, bottom=0.17, wspace=0.62)
    axes = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]))
    colorbar_axis = fig.add_subplot(grid[0, 2])
    norm = TwoSlopeNorm(vmin=-60.0, vcenter=0.0, vmax=70.0)
    cmap = matplotlib.colormaps["RdYlGn_r"]
    last_image = None
    folds = {label: {} for label in PARAMETERS}
    for row in summary["fold_results"]:
        folds[row["parameter_label"]][int(row["fold"])] = row["heldout_condition_sha256"]

    for ax, label in zip(axes, PARAMETERS):
        aggregate = summary["aggregate"][label]["metrics"]
        values = np.asarray([
            aggregate[metric]["fold_relative_changes"] for metric, _ in METRICS
        ], dtype=float).T * 100.0
        if values.shape != (5, 4):
            raise ValueError(f"Expected five condition folds for {label}")
        fold_hashes = [folds[label][fold] for fold in range(1, 6)]
        if any(value not in conditions for value in fold_hashes):
            raise ValueError(f"Could not map all held-out folds to archived controls for {label}")
        y_labels = []
        for fold, condition_hash in enumerate(fold_hashes, start=1):
            radius_m, thickness_m, pressure_pa, flush_ratio = conditions[condition_hash]
            y_labels.append(
                f"Fold {fold} · R{radius_m * 1000:.0f} / t{thickness_m * 1e6:.0f}\n"
                f"P{pressure_pa / 1e6:.3f} · V{flush_ratio:.3f}"
            )

        last_image = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm,
                               interpolation="nearest", rasterized=True)
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=11)
        ax.set_yticks(np.arange(5), y_labels, fontsize=7.8)
        ax.set_xticks(np.arange(4), [
            "Cycle 2\nlate SMA", "Cycle 2\nfull SMA",
            "Cycle 1\nfull SMA", "Cycle 2\nfull field",
        ], fontsize=8.6)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                value = values[y, x]
                text_color = "white" if abs(value) > 49 else "#23313A"
                ax.text(x, y, f"{value:+.1f}%", ha="center", va="center",
                        fontsize=9.1, fontweight="semibold", color=text_color)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("Held-out condition performance of the stage-4 SMA readout",
                 x=0.075, y=0.985, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.075, 0.925,
             "Candidate versus reference RMSE change · negative values indicate improvement · row labels: R (mm) / t (µm) · P (MPa) / V (flush ratio)",
             ha="left", va="top", fontsize=9.3, color="#4B5960")
    fig.text(0.075, 0.045,
             "Leave-one-condition-out · Parameter 1 and Parameter 2 · four fit conditions · three seeds · archived data only",
             ha="left", fontsize=8.8, color="#4B5960")
    colorbar = fig.colorbar(last_image, cax=colorbar_axis, ticks=(-60, -40, -20, 0, 20, 40, 60))
    colorbar.set_label("RMSE change (%)", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_visible(False)
    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--target", type=Path, default=DEFAULT_FIGURE)
    args = parser.parse_args()
    print(json.dumps({"status": "created_parameter_sma_condition_cv_figure",
                      "figure": str(plot(args.study, args.archive, args.target))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
