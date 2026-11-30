"""Plot c3s4 SMA error changes for the joint parameter readout."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .audit_parameter_joint_three_cycle import (
    JOINT_ROOT,
    SEEDS,
    BASELINE_ROOT,
    _infer,
    _material,
)
from .multicycle_multistep import ROOT, data
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator


DEFAULT_OUTPUT = ROOT / "assets/research_v1/parameter_joint_three_cycle_error_map.png"


def run(output: Path = DEFAULT_OUTPUT) -> Path:
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot, _ = data()
    fixed = np.flatnonzero((snapshot["split"] == "test") & (snapshot["cycles"] == 3))
    field_mask = (
        np.isin(snapshot["field_case_index"], fixed)
        & (snapshot["field_cycle"] == 3)
        & (snapshot["field_stage"] == 4)
    )
    maps = []
    labels = ("Parameter 1", "Parameter 2")
    materials = ("recA", "recAS")
    for material, label in zip(materials, labels):
        use = np.asarray([
            field_mask[index] and _material(str(snapshot["case_ids"][case_index])) == material
            for index, case_index in enumerate(snapshot["field_case_index"])
        ])
        baseline_errors = []
        joint_errors = []
        for seed in SEEDS:
            baseline = _infer(HierarchicalStateOperator.load(BASELINE_ROOT / f"s{seed}/model.pt"), snapshot)
            joint = _infer(HierarchicalStateOperator.load(JOINT_ROOT / f"s{seed}/model.pt"), snapshot)
            truth = snapshot["field_truth"][use, 0]
            baseline_errors.append(baseline["field"][use, 0] - truth)
            joint_errors.append(joint["field"][use, 0] - truth)
        baseline_rmse = np.sqrt(np.mean(np.square(np.asarray(baseline_errors)), axis=0))[0]
        joint_rmse = np.sqrt(np.mean(np.square(np.asarray(joint_errors)), axis=0))[0]
        maps.append((baseline_rmse - joint_rmse, label))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 160})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    limit = max(float(np.max(np.abs(values))) for values, _ in maps)
    times = np.linspace(0.0, 1.0, maps[0][0].shape[0])
    radius = np.linspace(0.0, 1.0, maps[0][0].shape[1])
    extent = [radius[0], radius[-1], times[0], times[-1]]
    for axis, (values, label) in zip(axes, maps):
        image = axis.imshow(values, origin="lower", aspect="auto", extent=extent,
                            cmap="coolwarm", vmin=-limit, vmax=limit)
        late = times >= 0.60
        axis.set_title(f"{label} · c3s4 SMA")
        axis.set_xlabel("Normalized radius")
        axis.set_ylabel("Normalized stage time")
        axis.text(0.03, 0.96, f"late-stage mean: {np.mean(values[late]):+.3f} K",
                  transform=axis.transAxes, va="top", ha="left", fontsize=9,
                  bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"})
        fig.colorbar(image, ax=axis, label="RMSE improvement (K)", fraction=0.046, pad=0.04)
    fig.suptitle("Joint parameter readout on archived three-cycle c3s4", fontsize=14)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(run())
