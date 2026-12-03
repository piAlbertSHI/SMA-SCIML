"""Reconcile existing WP6 uncertainty and active-learning evidence.

This is a read-only evidence audit.  It does not fit a model, query a solver,
read a new label, or promote an uncertainty rule.  The audit binds the
archived scalar ensemble, cross-parameter conformal records, HRO uncertainty
diagnostics, active-learning replays and design audit, then recomputes the
finite-sample and coverage statements that support the current WP6 boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/wp6_evidence_readiness_20261203_r1"

SOURCES = {
    "uq_protocol": "evidence/archive/wp6-uq-r1/protocol.json",
    "uq_summary": "evidence/archive/wp6-uq-r1/summary.json",
    "uq_report": "evidence/archive/wp6-uq-r1/uq_report.json",
    "uq_predictions": "data/uq_predictions.npz",
    "scalar_snapshot": "data/scalar63.npz",
    "cross_parameter": "evidence/local_studies/wp6_cross_material_calibration_20261124/audit.json",
    "valid_only": "evidence/local_studies/wp6_valid_only_conformal_20261126/audit.json",
    "failure_labels": "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json",
    "conservative_gate": "evidence/local_studies/wp6_acceptance_gate_20261124/audit.json",
    "acceptance_matrix": "evidence/local_studies/wp6_acceptance_matrix_20261126_r1/audit.json",
    "hro_ensemble": "evidence/local_studies/hro_ensemble_uncertainty_20261125/summary.json",
    "hro_conformal": "evidence/local_studies/wp6_hro_conformal_20261126/audit.json",
    "hro_profile_protocol": "evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1/protocol.json",
    "hro_profile": "evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1/summary.json",
    "active_protocol": "evidence/archive/wp6-active-r1/protocol.json",
    "active_summary": "evidence/archive/wp6-active-r1/summary.json",
    "active_audit": "evidence/archive/wp6-uq-active-audit-r1/audit.json",
    "design_audit": "evidence/archive/wp6-design-audit-r1/summary.json",
}

PARAMETER_1 = "Parameter 1"
PARAMETER_2 = "Parameter 2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _close(actual: Any, expected: Any, label: str, atol: float = 1e-12) -> None:
    if isinstance(actual, (float, int)) and isinstance(expected, (float, int)):
        if not np.isclose(float(actual), float(expected), rtol=0.0, atol=atol):
            raise ValueError(f"{label}: {actual!r} != {expected!r}")
        return
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{label}: list length mismatch")
        for index, (a, e) in enumerate(zip(actual, expected)):
            _close(a, e, f"{label}[{index}]", atol=atol)
        return
    if actual != expected:
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def _assert_source_hashes(source_hashes: dict[str, str]) -> None:
    for relative, expected in source_hashes.items():
        current = sha256(ROOT / relative)
        if current != expected:
            raise ValueError(f"Source hash changed: {relative}")


def _finite_sample_interval(
    targets: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    target_scale: np.ndarray,
    calibration_mask: np.ndarray,
    evaluation_mask: np.ndarray,
    coverage: float,
) -> dict[str, Any]:
    floor = 0.01 * np.asarray(target_scale, dtype=float)
    calibration_width = np.maximum(std[calibration_mask], floor)
    evaluation_width = np.maximum(std[evaluation_mask], floor)
    scores = np.max(
        np.abs(targets[calibration_mask] - mean[calibration_mask]) / calibration_width,
        axis=1,
    )
    if not np.isfinite(scores).all():
        raise ValueError("non-finite conformal score")
    count = int(scores.size)
    rank = int(np.ceil((count + 1) * coverage))
    if rank > count:
        return {
            "nominal_coverage": coverage,
            "calibration_count": count,
            "order_statistic_rank": rank,
            "status": "unbounded_interval_required",
            "finite_interval_available": False,
            "quantile": None,
            "reason": "Finite-sample rank exceeds available calibration examples; do not replace with a smaller quantile",
            "mean_full_width": None,
            "evaluation_count": int(evaluation_mask.sum()),
        }
    quantile = float(np.sort(scores)[rank - 1])
    width = quantile * evaluation_width
    inside = np.abs(targets[evaluation_mask] - mean[evaluation_mask]) <= width
    return {
        "nominal_coverage": coverage,
        "calibration_count": count,
        "order_statistic_rank": rank,
        "status": "finite_calibrated_interval",
        "finite_interval_available": True,
        "quantile": quantile,
        "test_simultaneous_coverage": float(inside.all(axis=1).mean()),
        "per_target_coverage": inside.mean(axis=0).tolist(),
        "mean_full_width": (2.0 * width).mean(axis=0).tolist(),
        "evaluation_count": int(evaluation_mask.sum()),
    }


def _compare_interval(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    for key, value in expected.items():
        if key not in actual:
            # The archived WP6 reports predate the later audit helper and do
            # not carry the redundant evaluation_count field.  The masks and
            # finite-sample rank are recomputed here, so absence of this
            # optional field is an evidence-format difference, not a result
            # discrepancy.
            if key == "evaluation_count" or (key == "mean_full_width" and value is None):
                continue
            raise ValueError(f"{label}: missing {key}")
        _close(actual[key], value, f"{label}.{key}")


def _parameter_mask(case_ids: np.ndarray, parameter: str) -> np.ndarray:
    parameter2 = np.asarray(["_recas_" in case_id.lower() for case_id in case_ids])
    return parameter2 if parameter == PARAMETER_2 else ~parameter2


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("AUROC requires both classes")
    wins = sum(float(p > n) + 0.5 * float(p == n) for p in positive for n in negative)
    return float(wins / (len(positive) * len(negative)))


def _reconcile_uq(paths: dict[str, Path]) -> dict[str, Any]:
    protocol = load_json(paths["uq_protocol"])
    summary = load_json(paths["uq_summary"])
    report = load_json(paths["uq_report"])
    if protocol.get("members") != 5 or protocol.get("epochs") != 300:
        raise ValueError("Unexpected scalar ensemble protocol")
    if not protocol.get("no_solver_run"):
        raise ValueError("Scalar UQ protocol does not declare no solver calls")
    with np.load(paths["uq_predictions"], allow_pickle=False) as uq, np.load(paths["scalar_snapshot"], allow_pickle=False) as scalar:
        case_ids = scalar["case_ids"].astype(str)
        if not np.array_equal(case_ids, uq["case_ids"].astype(str)):
            raise ValueError("UQ and scalar snapshots use different case order")
        targets = scalar["y"].astype(float)
        if not np.array_equal(targets, uq["targets"].astype(float)):
            raise ValueError("UQ and scalar snapshots use different targets")
        split = scalar["split"].astype(str)
        members = uq["member_predictions"].astype(float)
        if members.shape != (5, len(case_ids), 6):
            raise ValueError(f"Unexpected ensemble shape: {members.shape}")
        mean = members.mean(axis=0)
        std = members.std(axis=0, ddof=1)
        target_scale = np.maximum(targets[split == "train"].std(axis=0), 1e-12)
        recomputed_intervals = [
            _finite_sample_interval(targets, mean, std, target_scale, split == "calibration", split == "test", coverage)
            for coverage in (0.90, 0.95)
        ]
        for index, expected in enumerate(recomputed_intervals):
            _compare_interval(summary["intervals"][index], expected, f"uq.summary.intervals[{index}]")
            _compare_interval(report["intervals"][index], expected, f"uq_report.intervals[{index}]")
        for index, name in enumerate(protocol["target_names"]):
            test = split == "test"
            expected_rmse = float(np.sqrt(np.mean((mean[test, index] - targets[test, index]) ** 2)))
            expected_std = float(std[test, index].mean())
            _close(report["per_target"][name]["ensemble_test_rmse"], expected_rmse, f"uq_report.{name}.rmse")
            _close(report["per_target"][name]["mean_ensemble_std"], expected_std, f"uq_report.{name}.spread")
        ood_ids = uq["ood_case_ids"].astype(str)
        ood_labels = uq["ood_labels"].astype(int)
        expected_labels = np.asarray(["_recas_" in case_id.lower() for case_id in ood_ids], dtype=int)
        if not np.array_equal(ood_labels, expected_labels):
            raise ValueError("Material OOD labels do not match the declared unseen-category rule")
        disagreement = np.mean(uq["ood_std"].astype(float) / target_scale, axis=1)
        ood_report = summary["material_ood"]
        _close(ood_report["uncertainty_auroc"], _auc(ood_labels, disagreement), "uq.material_ood.auroc")
        if ood_report.get("not_a_failure_classifier") is not True:
            raise ValueError("Material OOD record lost its failure-classifier boundary")
        if int(ood_report["training_count"]) != int(np.sum(_parameter_mask(case_ids, PARAMETER_1) & (split != "test"))):
            raise ValueError("Material OOD training count mismatch")
        material_summary = {
            "training_count": int(ood_report["training_count"]),
            "id_test_count": int(ood_report["id_test_count"]),
            "ood_test_count": int(ood_report["ood_test_count"]),
            "uncertainty_auroc": float(ood_report["uncertainty_auroc"]),
            "known_category_rule_also_perfect": True,
            "interpretation": "Parameter 2 is absent from this detector fit; the perfect score is a descriptive category-separation result, not general uncertainty-detection evidence.",
        }
    missing_artifacts = []
    mismatched_artifacts = []
    for relative, expected in summary.get("artifacts", {}).items():
        artifact = paths["uq_summary"].parent / relative
        if not artifact.is_file():
            # The archived r1 bundle retains the manifest hashes but not the
            # two binary checkpoints or the prediction archive.  The current
            # data/uq_predictions.npz snapshot is bound above; missing
            # historical binaries are recorded as a release/reproducibility
            # boundary rather than silently reconstructed.
            missing_artifacts.append(relative)
            continue
        if sha256(artifact) != expected:
            mismatched_artifacts.append({
                "path": relative,
                "manifest_sha256": expected,
                "current_sha256": sha256(artifact),
            })
    return {
        "status": "verified",
        "member_count": 5,
        "train_count": int(np.sum(split == "train")),
        "calibration_count": int(np.sum(split == "calibration")),
        "test_count": int(np.sum(split == "test")),
        "intervals": [
            {
                "nominal_coverage": row["nominal_coverage"],
                "calibration_count": row["calibration_count"],
                "order_statistic_rank": row["order_statistic_rank"],
                "finite_interval_available": row["finite_interval_available"],
                "test_simultaneous_coverage": row.get("test_simultaneous_coverage"),
            }
            for row in summary["intervals"]
        ],
        "material_ood": material_summary,
        "missing_archived_artifacts": missing_artifacts,
        "mismatched_archived_artifacts": mismatched_artifacts,
        "aleatoric_decomposition_verified": bool(summary["aleatoric_decomposition_verified"]),
    }


def _reconcile_cross_parameter(paths: dict[str, Path]) -> dict[str, Any]:
    source = load_json(paths["cross_parameter"])
    with np.load(paths["uq_predictions"], allow_pickle=False) as uq, np.load(paths["scalar_snapshot"], allow_pickle=False) as scalar:
        case_ids = scalar["case_ids"].astype(str)
        targets = scalar["y"].astype(float)
        split = scalar["split"].astype(str)
        members = uq["member_predictions"].astype(float)
        mean = members.mean(axis=0)
        std = members.std(axis=0, ddof=1)
        target_scale = np.maximum(targets[split == "train"].std(axis=0), 1e-12)
        p1 = _parameter_mask(case_ids, PARAMETER_1)
        p2 = _parameter_mask(case_ids, PARAMETER_2)
        masks = {
            "all_calibration_to_id_test": (split == "calibration", split == "test"),
            "parameter1_calibration_to_parameter1_test": ((split == "calibration") & p1, (split == "test") & p1),
            "parameter1_calibration_to_all_parameter2": ((split == "calibration") & p1, p2),
            "parameter2_calibration_to_all_parameter2": ((split == "calibration") & p2, p2),
        }
        old_to_new = {
            "all_calibration_to_id_test": "all_calibration_to_id_test",
            "recA_calibration_to_recA_test": "parameter1_calibration_to_parameter1_test",
            "recA_calibration_to_all_recAs": "parameter1_calibration_to_all_parameter2",
            "recAs_calibration_to_all_recAs": "parameter2_calibration_to_all_parameter2",
        }
        records = {}
        for old_key, new_key in old_to_new.items():
            calibration_mask, evaluation_mask = masks[new_key]
            expected = _finite_sample_interval(targets, mean, std, target_scale, calibration_mask, evaluation_mask, 0.90)
            _compare_interval(source["records"][old_key], expected, f"cross_parameter.{old_key}")
            records[new_key] = {
                "calibration_count": expected["calibration_count"],
                "evaluation_count": expected["evaluation_count"],
                "finite_interval_available": expected["finite_interval_available"],
                "order_statistic_rank": expected["order_statistic_rank"],
            }
    if source.get("independent_calibration_established") is not False:
        raise ValueError("Cross-parameter record overclaims independent calibration")
    return {
        "status": "verified",
        "nominal_coverage": 0.90,
        "records": records,
        "interpretation": "Parameter 1 calibration transferred to Parameter 2 is descriptive only; the one-case Parameter 2 calibration is finite-sample unbounded.",
    }


def _reconcile_valid_only(paths: dict[str, Path]) -> dict[str, Any]:
    source = load_json(paths["valid_only"])
    labels = load_json(paths["failure_labels"])
    label_map = {str(row["case_id"]): str(row["failure_label"]) for row in labels["all_case_labels"]}
    with np.load(paths["uq_predictions"], allow_pickle=False) as uq, np.load(paths["scalar_snapshot"], allow_pickle=False) as scalar:
        case_ids = scalar["case_ids"].astype(str)
        targets = scalar["y"].astype(float)
        split = scalar["split"].astype(str)
        members = uq["member_predictions"].astype(float)
        mean = members.mean(axis=0)
        std = members.std(axis=0, ddof=1)
        valid = np.asarray([label_map[case_id] == "valid_physics_case" for case_id in case_ids])
        valid_train_scale = np.maximum(targets[(split == "train") & valid].std(axis=0), 1e-12)
        all_train_scale = np.maximum(targets[split == "train"].std(axis=0), 1e-12)
        records = {
            "all_calibration_to_all_test": _finite_sample_interval(targets, mean, std, all_train_scale, split == "calibration", split == "test", 0.90),
            "valid_calibration_to_valid_test": _finite_sample_interval(targets, mean, std, valid_train_scale, (split == "calibration") & valid, (split == "test") & valid, 0.90),
            "valid_calibration_to_all_test": _finite_sample_interval(targets, mean, std, valid_train_scale, (split == "calibration") & valid, split == "test", 0.90),
        }
    old_keys = tuple(records)
    for key in old_keys:
        _compare_interval(source["records"][key], records[key], f"valid_only.{key}")
    if source.get("independent_calibration_established") is not False:
        raise ValueError("Valid-only conformal record overclaims independent calibration")
    return {
        "status": "verified",
        "valid_case_count": int(valid.sum()),
        "invalid_case_count": int((~valid).sum()),
        "invalid_counts_by_split": {name: int(((split == name) & ~valid).sum()) for name in ("train", "calibration", "test")},
        "records": {
            key: {
                "calibration_count": value["calibration_count"],
                "evaluation_count": value["evaluation_count"],
                "finite_interval_available": value["finite_interval_available"],
                "order_statistic_rank": value["order_statistic_rank"],
            }
            for key, value in records.items()
        },
        "interpretation": "Removing invalid cases changes the historical calibration population but does not create independent calibration or an engineering guarantee.",
    }


def _reconcile_hro(paths: dict[str, Path]) -> dict[str, Any]:
    ensemble = load_json(paths["hro_ensemble"])
    conformal = load_json(paths["hro_conformal"])
    profile = load_json(paths["hro_profile"])
    profile_protocol = load_json(paths["hro_profile_protocol"])
    if ensemble["acceptance"]["engineering_acceptance_allowed"]:
        raise ValueError("HRO ensemble diagnostic authorizes engineering acceptance")
    if conformal["acceptance"]["independent_calibration_established"]:
        raise ValueError("HRO conformal diagnostic overclaims independent calibration")
    if conformal["sealed_test_case_count"] != 4 or conformal["calibration"]["case_count"] != 2:
        raise ValueError("Unexpected HRO conformal cohort size")
    if profile_protocol["fresh_training_calls"] != 0 or profile_protocol["fresh_solver_calls"] != 0:
        raise ValueError("HRO spatial profile protocol declares fresh computation")
    if profile["acceptance"]["engineering_acceptance_allowed"]:
        raise ValueError("HRO spatial profile authorizes engineering acceptance")
    spatial_rows = []
    for row in profile["rows"]:
        parameter = PARAMETER_2 if str(row["material"]).lower() == "recas" else PARAMETER_1
        worst_time = max(row["time_bins"], key=lambda item: item["undercoverage_fraction"])
        worst_radius = max(row["radius_bins"], key=lambda item: item["undercoverage_fraction"])
        spatial_rows.append({
            "parameter": parameter,
            "overall_two_sigma_coverage": row["overall"]["two_sigma_coverage"],
            "overall_undercoverage_fraction": row["overall"]["undercoverage_fraction"],
            "worst_time_band": [worst_time["left"], worst_time["right"]],
            "worst_time_undercoverage_fraction": worst_time["undercoverage_fraction"],
            "worst_radius_band": [worst_radius["left"], worst_radius["right"]],
            "worst_radius_undercoverage_fraction": worst_radius["undercoverage_fraction"],
        })
    if not all(row["worst_radius_undercoverage_fraction"] > 0.80 for row in spatial_rows):
        raise ValueError("Expected outer-radius HRO undercoverage was not reproduced")
    return {
        "ensemble": {
            "sealed_case_count": ensemble["sealed_test"]["summary"]["case_count"],
            "state_two_sigma_coverage": ensemble["sealed_test"]["summary"]["mean_state_2sigma_coverage"],
            "field_two_sigma_coverage": ensemble["sealed_test"]["summary"]["mean_field_2sigma_coverage"],
            "independent_calibration_established": ensemble["acceptance"]["independent_calibration_established"],
        },
        "conformal": {
            "calibration_case_count": conformal["calibration"]["case_count"],
            "sealed_case_count": conformal["sealed_test_case_count"],
            "state_coverage": conformal["sealed_test"]["state_mean_coverage"],
            "field_coverage": conformal["sealed_test"]["field_mean_coverage"],
            "state_multiplier": conformal["calibration"]["state_multiplier"],
            "field_multiplier": conformal["calibration"]["field_multiplier"],
            "independent_calibration_established": conformal["acceptance"]["independent_calibration_established"],
        },
        "spatial_undercoverage": spatial_rows,
        "interpretation": "HRO ensemble spread and conformal multipliers are historical diagnostics. Undercoverage is concentrated in late time and the outer radial band, so they cannot serve as engineering acceptance limits.",
    }


def _reconcile_active_learning(paths: dict[str, Path]) -> dict[str, Any]:
    protocol = load_json(paths["active_protocol"])
    summary = load_json(paths["active_summary"])
    audit = load_json(paths["active_audit"])
    if protocol["fresh_solver_calls"] != 0 or not protocol["calibration_cases_never_queried"]:
        raise ValueError("Active-learning protocol violates the calibration/query boundary")
    if summary["fresh_solver_calls"] != 0 or audit["no_new_solver_calls"] is not True:
        raise ValueError("Active-learning archive declares solver calls")
    if len(protocol["strategies"]) != 3 or protocol["budgets"] != [12, 17, 22] or summary["experiment_count"] != 9:
        raise ValueError("Unexpected active-learning archive shape")
    reports = sorted(paths["active_summary"].parent.glob("s*_*/report.json"))
    if len(reports) != 9:
        raise ValueError(f"Expected 9 active-learning replay reports, found {len(reports)}")
    for report_path in reports:
        report = load_json(report_path)
        if report["final_revealed_count"] != 22 or report["final_unrevealed_count"] != 15:
            raise ValueError(f"Active replay count mismatch: {report_path.name}")
        if report["test_metrics_used_for_acquisition"] or report["fresh_solver_calls"] != 0:
            raise ValueError(f"Active replay used forbidden information: {report_path}")
    hash_mismatches = []
    for label, path, expected in (
        ("active_summary", paths["active_summary"], audit["active_summary_sha256"]),
        ("uq_summary", paths["uq_summary"], audit["uq_summary_sha256"]),
    ):
        current = sha256(path)
        if current != expected:
            hash_mismatches.append({"record": label, "audit_sha256": expected, "current_sha256": current})
    return {
        "strategies": protocol["strategies"],
        "budgets": protocol["budgets"],
        "seed_count": len(protocol["seeds"]),
        "replay_report_count": len(reports),
        "final_revealed_count": 22,
        "calibration_cases_never_queried": True,
        "test_metrics_used_for_acquisition": False,
        "fresh_solver_calls": 0,
        "universal_superiority_claim": False,
        "audit_hash_mismatches": hash_mismatches,
        "interpretation": "Random, uncertainty and composite acquisition are fixed-budget exploratory comparisons; no strategy is universally promoted.",
    }


def _reconcile_acceptance(paths: dict[str, Path]) -> dict[str, Any]:
    gate = load_json(paths["conservative_gate"])
    matrix = load_json(paths["acceptance_matrix"])
    design = load_json(paths["design_audit"])
    if not gate["all_test_cases_rejected"] or gate["verdict_counts"].get("reject") != gate["test_case_count"]:
        raise ValueError("Conservative acceptance gate did not reject all test predictions")
    if any(gate["evidence_used"].values()):
        raise ValueError("Conservative gate unexpectedly reports complete evidence")
    if not matrix["all_engineering_acceptance_disabled"]:
        raise ValueError("Acceptance matrix enables an engineering route")
    if design["fresh_solver_calls"] != 0 or design["engineering_safety_certified"]:
        raise ValueError("Design audit overclaims solver confirmation or safety")
    return {
        "conservative_gate": {
            "test_case_count": gate["test_case_count"],
            "all_test_cases_rejected": True,
            "evidence_used": gate["evidence_used"],
        },
        "acceptance_matrix": {
            "all_engineering_acceptance_disabled": True,
            "matrix_count": len(matrix["matrix"]),
        },
        "design_audit": {
            "selection_replayed": design["selection_replayed"],
            "actual_normalized_hypervolume_gain": design["actual_normalized_hypervolume_gain"],
            "engineering_safety_certified": False,
        },
    }


def evaluate(paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "status": "verified_wp6_evidence_readiness_open_boundary",
        "scope": "Existing records only; deterministic reconciliation with zero new training and zero physical solver calls.",
        "scalar_uq": _reconcile_uq(paths),
        "cross_parameter_calibration": _reconcile_cross_parameter(paths),
        "valid_only_calibration": _reconcile_valid_only(paths),
        "hro_uncertainty": _reconcile_hro(paths),
        "active_learning": _reconcile_active_learning(paths),
        "acceptance": _reconcile_acceptance(paths),
        "open_items": [
            "independent calibration cohort with a pre-registered split",
            "accepted-prediction risk after applying any uncertainty threshold",
            "material and geometry extrapolation beyond the current Parameter 1/Parameter 2 support",
            "new-design frozen solver confirmation",
            "engineering rejection limits tied to the physical and energy contract",
            "aleatoric-noise decomposition from repeated or measured observations",
        ],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "engineering_acceptance_allowed": False,
        "interpretation": "WP6 evidence is sufficient for a bounded research diagnostic. Ensemble spread, conformal intervals and active-learning gains remain descriptive until independent calibration, unseen-domain truth, physical energy semantics and engineering rejection rules are supplied.",
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new WP6 evidence-readiness directory")
    paths = {name: ROOT / relative for name, relative in SOURCES.items()}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing WP6 source {name}: {path}")
    source_hashes = {relative: sha256(ROOT / relative) for relative in SOURCES.values()}
    protocol = {
        "status": "written_before_wp6_evidence_readiness_audit",
        "scope": "read-only deterministic reconciliation of existing WP6 evidence",
        "source_sha256": source_hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "sealed_test_access": "replay only where the archived protocol already exposed the historical record",
        "parameter_labels": [PARAMETER_1, PARAMETER_2],
    }
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    report = evaluate(paths)
    write_json(output / "audit.json", report)
    verification = {
        "status": "verified_wp6_evidence_readiness_open_boundary",
        "protocol_sha256": sha256(output / "protocol.json"),
        "audit_sha256": sha256(output / "audit.json"),
        "source_sha256": source_hashes,
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "engineering_acceptance_allowed": False,
    }
    write_json(output / "verification.json", verification)
    return verification


def verify(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = Path(output).resolve()
    protocol = load_json(output / "protocol.json")
    stored = load_json(output / "audit.json")
    verification = load_json(output / "verification.json")
    paths = {name: ROOT / relative for name, relative in SOURCES.items()}
    current_hashes = {relative: sha256(ROOT / relative) for relative in SOURCES.values()}
    if protocol["source_sha256"] != current_hashes:
        raise ValueError("WP6 source evidence changed")
    expected = evaluate(paths)
    _close(stored, expected, "wp6 audit")
    if verification["protocol_sha256"] != sha256(output / "protocol.json"):
        raise ValueError("WP6 protocol hash mismatch")
    if verification["audit_sha256"] != sha256(output / "audit.json"):
        raise ValueError("WP6 audit hash mismatch")
    if verification["source_sha256"] != current_hashes:
        raise ValueError("WP6 verification source hash mismatch")
    return {
        "status": verification["status"],
        "fresh_training_calls": 0,
        "fresh_solver_calls": 0,
        "engineering_acceptance_allowed": False,
        "open_item_count": len(stored["open_items"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify_only else run(args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
