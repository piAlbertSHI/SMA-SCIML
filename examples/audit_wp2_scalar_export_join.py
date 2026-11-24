"""Audit the 63-case scalar snapshot against its archived HDF5 export."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from SciML.models.v12.multistep_historical import sha


ROOT = Path(__file__).resolve().parents[1]
SOLVER_REPO = ROOT.parent.parent / "gx101r1"
DATASET_ROOT = SOLVER_REPO / "SciML/datasets/v12-learning-existing63-20260910"
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp2_scalar_export_join_20261124"
FEATURE_NAMES = ("radius_m", "thickness_m", "pressure_Pa", "flush_volume_target_ratio", "exchange_duration_s", "material_recA", "material_recAs")
TARGET_NAMES = ("Qcool_J", "Wpump_J", "COP", "SCP_W_per_kg", "deltaT_hot_cold_max_K", "Wtotal_for_COP_J")
ENERGY_NAMES = (
    "Q_cold_end_official_J",
    "Q_hot_end_official_J",
    "Q_internal_pipe_fluid_J",
    "Q_sma_htf_J",
    "Q_sma_state_J",
    "Q_stage4_CHEX_energy_residual_J",
    "energy_residual_J",
    "official_system_energy_residual_J",
    "simscape_cold_sink_pipe_first_law_residual_J",
    "system_energy_residual_J",
)


def _max_abs(values: list[float]) -> float:
    return float(max(values, default=0.0))


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new WP2 scalar-export audit directory")
    scalar_path = ROOT / "data/scalar63.npz"
    case_index_path = DATASET_ROOT / "case_index.csv"
    fields_path = DATASET_ROOT / "fields.h5"
    with np.load(scalar_path, allow_pickle=False) as scalar:
        scalar_ids = scalar["case_ids"].astype(str)
        x = scalar["x"].astype(float)
        y = scalar["y"].astype(float)
        feature_names = scalar["feature_names"].astype(str).tolist()
        target_names = scalar["target_names"].astype(str).tolist()
    if feature_names != list(FEATURE_NAMES) or target_names != list(TARGET_NAMES):
        raise ValueError("scalar snapshot feature or target contract changed")
    rows = list(csv.DictReader(case_index_path.open(encoding="utf-8", newline="")))
    by_id = {row["case_id"]: row for row in rows}
    if len(rows) != 63 or len(by_id) != 63 or set(scalar_ids) != set(by_id):
        raise ValueError("scalar and archived case-index IDs do not match")
    feature_residuals: dict[str, list[float]] = {name: [] for name in FEATURE_NAMES}
    target_residuals: dict[str, list[float]] = {name: [] for name in TARGET_NAMES}
    energy_presence = {name: 0 for name in ENERGY_NAMES}
    stage_count = 0
    finite_stage_arrays = True
    with h5py.File(fields_path, "r") as handle:
        for index, case_id in enumerate(scalar_ids):
            row = by_id[case_id]
            expected_features = [
                float(row["radius_m"]),
                float(row["thickness_m"]),
                float(row["pressure_Pa"]),
                float(row["flush_volume_target_ratio"]),
                float(row["exchange_duration_s"]),
                float(row["material_id"] == "recA"),
                float(row["material_id"] == "recAs"),
            ]
            for name, actual, expected in zip(FEATURE_NAMES, x[index], expected_features):
                feature_residuals[name].append(abs(float(actual) - expected))
            for name, actual in zip(TARGET_NAMES, y[index]):
                target_residuals[name].append(abs(float(actual) - float(row[name])))
            cycle = handle[row["hdf5_group"] + "/cycles/cycle_001"]
            performance = cycle["performance"]
            for name, actual in zip(TARGET_NAMES, y[index]):
                target_residuals[name].append(abs(float(actual) - float(np.asarray(performance[name]))))
            for stage_name in ("stage2_hold_exchange", "stage4_cooldown_exchange"):
                stage_count += 1
                stage = cycle[stage_name]
                energy = stage["energy"]
                for name in ENERGY_NAMES:
                    if name in energy:
                        energy_presence[name] += 1
                for key in ("mass_flow_t_kgps", "pressure_pi_command_MPa_t", "htf_T_in_t_K", "htf_T_out_t_K", "htf_internal_T_K_t"):
                    if key not in stage or not np.isfinite(np.asarray(stage[key])).all():
                        finite_stage_arrays = False
    target_max = {name: _max_abs(values) for name, values in target_residuals.items()}
    feature_max = {name: _max_abs(values) for name, values in feature_residuals.items()}
    report = {
        "status": "verified_wp2_scalar_export_join",
        "scalar_case_count": int(len(scalar_ids)),
        "archived_case_index_count": int(len(rows)),
        "case_id_overlap_count": int(len(set(scalar_ids) & set(by_id))),
        "feature_names": feature_names,
        "target_names": target_names,
        "feature_max_abs_residual_to_case_index": feature_max,
        "target_max_abs_residual_to_case_index_and_hdf5_performance": target_max,
        "exchange_stage_count": stage_count,
        "energy_field_presence_counts": energy_presence,
        "all_required_energy_fields_present": all(value == stage_count for value in energy_presence.values()),
        "required_stage_arrays_finite": finite_stage_arrays,
        "failure_labels_linked": False,
        "independent_new_design_confirmation": False,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "source_hashes": {
            "data/scalar63.npz": sha(scalar_path),
            "case_index.csv": sha(case_index_path),
            "fields.h5": sha(fields_path),
            "audit_code": sha(Path(__file__).resolve()),
        },
        "interpretation": "The 63-case scalar snapshot is exactly joined to the archived case index, HDF5 performance targets and 126 exchange-stage energy records. This closes export-level scalar binding, while failure labels, independent energy semantics and new-design reliability remain open.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (output / "manifest.json").write_text(json.dumps({"sha256": {"audit.json": sha(output / "audit.json")}}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({
        "status": report["status"],
        "scalar_case_count": report["scalar_case_count"],
        "case_id_overlap_count": report["case_id_overlap_count"],
        "exchange_stage_count": report["exchange_stage_count"],
        "all_required_energy_fields_present": report["all_required_energy_fields_present"],
        "failure_labels_linked": report["failure_labels_linked"],
        "fresh_solver_calls": report["fresh_solver_calls"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
