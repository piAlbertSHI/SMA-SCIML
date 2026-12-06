"""Plot the joint Parameter 1/Parameter 2 stage-4 SMA improvement maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .hro_internal_validation import VALIDATION_CASE_IDS, _case_subset
from .hro_parameter1_stage4_sma_adapter_screen import _material, _prediction, _source_path
from .merge_parameter_stage4_sma_adapters import (
    DEFAULT_OUTPUT,
    SEEDS,
    _baseline_path,
)
from .multicycle_multistep import ROOT
from .train_hierarchical import training_data
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


JOINT_ROOT = ROOT / "evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3"
JOINT_CANDIDATE = "s{seed}/model.pt"


def run(output: Path | None = None) -> Path:
    output = Path(output or ROOT / "assets/research_v1/parameter_joint_cooling_stage_sma_adapter_error_map.png").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays, all_ids, _ = training_data()
    validation = _case_subset(arrays, all_ids, VALIDATION_CASE_IDS)
    truth = validation["fields"].numpy()
    improvements = []
    labels = ("Parameter 1", "Parameter 2")
    materials = ("recA", "recAS")
    for material in materials:
        index = next(index for index, case_id in enumerate(VALIDATION_CASE_IDS)
                     if _material(case_id) == material)
        baseline_errors = []
        joint_errors = []
        for seed in SEEDS:
            baseline = HierarchicalStateOperator.load(_baseline_path(seed))
            joint = HierarchicalStateOperator.load(JOINT_ROOT / JOINT_CANDIDATE.format(seed=seed))
            baseline_prediction = _prediction(baseline, validation, list(VALIDATION_CASE_IDS))
            joint_prediction = _prediction(joint, validation, list(VALIDATION_CASE_IDS))
            baseline_errors.append(baseline_prediction["fields"][index, 3, 0] - truth[index, 3, 0])
            joint_errors.append(joint_prediction["fields"][index, 3, 0] - truth[index, 3, 0])
        baseline_rmse = np.sqrt(np.mean(np.square(np.asarray(baseline_errors)), axis=0))
        joint_rmse = np.sqrt(np.mean(np.square(np.asarray(joint_errors)), axis=0))
        improvements.append((baseline_rmse - joint_rmse, labels[len(improvements)]))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 160})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    limit = max(float(np.max(np.abs(improvement))) for improvement, _ in improvements)
    times = np.linspace(0.0, 1.0, improvements[0][0].shape[0])
    radius = np.linspace(0.0, 1.0, improvements[0][0].shape[1])
    extent = [radius[0], radius[-1], times[0], times[-1]]
    for axis, (improvement, label) in zip(axes, improvements):
        image = axis.imshow(improvement, origin="lower", aspect="auto", extent=extent,
                            cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_title(f"{label} · joint readout")
        axis.set_xlabel("Normalized radius")
        axis.set_ylabel("Normalized stage time")
        axis.text(0.03, 0.96, f"mean late-stage improvement: {np.mean(improvement[times >= 0.6]):.3f} K",
                  transform=axis.transAxes, va="top", ha="left", fontsize=9,
                  bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"})
        fig.colorbar(image, ax=axis, label="RMSE improvement (K)", fraction=0.046, pad=0.04)
    fig.suptitle("Parameter-specific stage-4 SMA readout improvement", fontsize=14)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(run())
