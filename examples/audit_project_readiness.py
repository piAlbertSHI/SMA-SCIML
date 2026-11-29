"""Reconcile the latest WP0-WP6 and private-release evidence boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evidence/local_studies/project_readiness_20261127_r89"


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists():
        raise FileExistsError("use a new project-readiness audit directory")
    evidence_paths = {
        "wp2_scalar_export_join": ROOT / "evidence/local_studies/wp2_scalar_export_join_20261124/audit.json",
        "wp2_failure_labels": ROOT / "evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json",
        "wp3_transition_semantics": ROOT / "evidence/local_studies/wp3_transition_semantics_20261124/audit.json",
        "wp3_runtime_restart": ROOT / "evidence/local_studies/wp3_hro_restart_runtime_20261124/audit.json",
        "wp3_long_horizon": ROOT / "evidence/local_studies/wp3_hro_long_horizon_stability_20261124/audit.json",
        "wp4_operator_branches": ROOT / "evidence/local_studies/operator_branch_comparison_20261124/comparison.json",
        "wp5_identifiability": ROOT / "evidence/local_studies/wp5_identifiability_interval_20261124/summary.json",
        "wp6_acceptance": ROOT / "evidence/local_studies/wp6_acceptance_gate_20261124/audit.json",
        "release_readiness": ROOT / "evidence/local_studies/release_readiness_20261128_r14/audit.json",
        "git_history_safety_current": ROOT / "evidence/local_studies/git_history_safety_20261128_r1/audit.json",
        "wp4_fluid_head_materials": ROOT / "evidence/local_studies/hro_fluid_head_ensemble_materials_20261125_r1/summary.json",
        "energy_observed_readout": ROOT / "evidence/local_studies/archived_energy_readout_v12_20261125_r1/summary.json",
        "wp4_htf_time_radius": ROOT / "evidence/local_studies/hro_ensemble_htf_propagation_20261125_r1/summary.json",
        "wp4_temporal_channel_postselection": ROOT / "evidence/local_studies/hro_temporal_channel_postselection_20261125/summary.json",
        "wp6_hro_ensemble_uncertainty": ROOT / "evidence/local_studies/hro_ensemble_uncertainty_20261125/summary.json",
        "wp2_valid_subset_training": ROOT / "evidence/local_studies/wp2_valid_subset_training_20261125/summary.json",
        "wp4_stage_residual_scale_screen": ROOT / "evidence/experiments/hro_stage_residual_scale_screen_20261126/summary.json",
        "wp4_coordinate_grid_transfer": ROOT / "evidence/local_studies/hro_coordinate_grid_transfer_20261126/summary.json",
        "wp3_ensemble_long_horizon": ROOT / "evidence/local_studies/hro_ensemble_long_horizon_20261126_r2/summary.json",
        "wp3_ensemble_12cycle": ROOT / "evidence/local_studies/hro_ensemble_long_horizon_20261126_r4/summary.json",
        "hro_composite_long_horizon": ROOT / "evidence/local_studies/hro_composite_long_horizon_20261127_r3/summary.json",
        "hro_composite_terminal_memory_profile": ROOT / "evidence/local_studies/hro_composite_terminal_profile_20261127_r4/summary.json",
        "wp6_valid_only_conformal": ROOT / "evidence/local_studies/wp6_valid_only_conformal_20261126/audit.json",
        "wp5_local_thermal_tail": ROOT / "evidence/local_studies/wp5_local_thermal_tail_20261126/audit.json",
        "wp3_hro_case_validity": ROOT / "evidence/local_studies/hro_case_validity_20261126/audit.json",
        "wp4_temporal_profile_screen": ROOT / "evidence/local_studies/hro_temporal_profile_screening_20261126_r1/audit.json",
        "wp4_material_balanced_late_profile": ROOT / "evidence/local_studies/hro_material_balanced_late_screen_20261126_r1/audit.json",
        "wp3_material_transfer": ROOT / "evidence/local_studies/hro_material_transfer_20261126_r1/audit.json",
        "wp3_material_transfer_cases": ROOT / "evidence/local_studies/hro_material_transfer_20261126_r2/audit.json",
        "wp3_material_transfer_replay": ROOT / "evidence/local_studies/hro_material_transfer_20261126_r1/replay.json",
        "wp2_failure_risk_oof": ROOT / "evidence/local_studies/wp2_failure_risk_oof_20261126/audit.json",
        "wp6_hro_conformal": ROOT / "evidence/local_studies/wp6_hro_conformal_20261126/audit.json",
        "wp3_material_context": ROOT / "evidence/local_studies/hro_material_context_screen_20261126_r2/audit.json",
        "wp3_material_context_residual": ROOT / "evidence/local_studies/hro_material_context_screen_20261126_r3/audit.json",
        "wp4_operator_material_stratified": ROOT / "evidence/local_studies/operator_material_stratified_20261126/audit.json",
        "energy_source_semantics_current": ROOT / "evidence/local_studies/hro_energy_source_semantics_20261126_r3/audit.json",
        "wp4_phase_context_screen": ROOT / "evidence/experiments/hro_phase_context_screen_20261126/summary.json",
        "wp2_failure_risk_thresholds": ROOT / "evidence/local_studies/wp2_failure_risk_thresholds_20261126/audit.json",
        "wp4_time_gated_residual_screen": ROOT / "evidence/experiments/hro_time_residual_screen_20261126/summary.json",
        "wp4_time_gated_residual_postselection": ROOT / "evidence/local_studies/hro_time_residual_postselection_20261126/summary.json",
        "release_browser_render_smoke": ROOT / "evidence/local_studies/release_browser_render_smoke_20261125/audit.json",
        "wp4_htf_stage_propagation": ROOT / "evidence/local_studies/hro_htf_stage_propagation_20261126_r2/summary.json",
        "wp4_htf4_state_weight_screen": ROOT / "evidence/experiments/hro_htf4_state_weight_screen_20261126/summary.json",
        "release_presentation_audit": ROOT / "evidence/local_studies/presentation_audit_20261129_r16/audit.json",
        "wp4_recas_stage4_field_weight_screen": ROOT / "evidence/experiments/hro_recas_stage4_field_weight_screen_20261126/summary.json",
        "wp4_recas_transition_residual_screen": ROOT / "evidence/experiments/hro_recas_transition_residual_screen_20261126_r2/summary.json",
        "energy_contract_matrix": ROOT / "evidence/local_studies/hro_energy_contract_matrix_20261126_r1/audit.json",
        "energy_contract_manifest": ROOT / "evidence/local_studies/hro_energy_contract_manifest_20261127_r1/audit.json",
        "wp2_hro_binding": ROOT / "evidence/local_studies/wp2_hro_binding_20261126_r1/audit.json",
        "wp6_acceptance_matrix": ROOT / "evidence/local_studies/wp6_acceptance_matrix_20261126_r1/audit.json",
        "wp6_hro_uncertainty_profile": ROOT / "evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1/summary.json",
        "wp4_temporal_profile_failure_attribution": ROOT / "evidence/local_studies/hro_temporal_profile_failure_attribution_20261127_r2/audit.json",
        "wp4_temporal_entry_anchor_screen": ROOT / "evidence/local_studies/hro_temporal_entry_anchor_screen_20261127_r1/audit.json",
        "wp4_temporal_staged_late_screen": ROOT / "evidence/local_studies/hro_temporal_staged_late_screen_20261127_r1/audit.json",
        "wp5_inverse_sensitivity": ROOT / "evidence/local_studies/wp5_inverse_sensitivity_20261127_r1/audit.json",
        "wp2_wp4_readiness_current": ROOT / "evidence/local_studies/wp2_wp4_readiness_20261127_r1/readiness.json",
        "hro_refinement_readiness_current": ROOT / "evidence/local_studies/hro_refinement_readiness_20261127_r7/readiness.json",
        "hro_composite_delta_localization": ROOT / "evidence/local_studies/hro_composite_candidate_delta_20261127_r1/summary.json",
        "hro_radial_gradient_audit": ROOT / "evidence/local_studies/hro_terminal_sma_radial_gradient_20261127_r2/audit.json",
        "wp4_temporal_material_time_gate_screen": ROOT / "evidence/local_studies/hro_temporal_material_time_gate_screen_20261127_r1/audit.json",
        "wp4_temporal_material_time_gate_attribution": ROOT / "evidence/local_studies/hro_temporal_material_time_gate_attribution_20261127_r1/audit.json",
        "wp4_temporal_material_additive_sma_screen": ROOT / "evidence/local_studies/hro_temporal_material_additive_sma_screen_20261127_r1/audit.json",
        "wp4_temporal_time_gate_screen": ROOT / "evidence/local_studies/hro_temporal_time_gate_screen_20261127_r1/audit.json",
        "hro_radial_composite_preflight": ROOT / "evidence/local_studies/hro_radial_composite_preflight_20261127_r2/preflight.json",
        "wp2_wp4_existing_replay": ROOT / "evidence/local_studies/wp2_wp4_existing_replay_20261127_r1/failure.json",
        "wp2_wp4_archive_components": ROOT / "evidence/local_studies/wp2_wp4_archive_components_20261127_r1/audit.json",
        "wp2_wp4_replay_recovery": ROOT / "evidence/local_studies/wp2_wp4_replay_recovery_20261127_r2/replay.json",
        "wp4_fno2d_resolution_transfer": ROOT / "evidence/local_studies/fno2d_resolution_transfer_20261127_r2/summary.json",
        "hro_c3s4_htf_gradient_localization": ROOT / "evidence/local_studies/hro_c3s4_htf_gradient_localization_20261128_r1/audit.json",
        "hro_htf_mid_proxy_gradient": ROOT / "evidence/local_studies/hro_htf_mid_proxy_gradient_20261128_r1/audit.json",
        "hro_htf_early_outer_tradeoff": ROOT / "evidence/local_studies/hro_htf_early_outer_tradeoff_20261128_r1/summary.json",
        "hro_htf_early_outer_matched_screen": ROOT / "evidence/local_studies/hro_htf_early_outer_matched_20261128_r6/summary.json",
        "hro_htf_early_outer_postselection": ROOT / "evidence/local_studies/hro_htf_early_outer_postselection_20261128_r1/summary.json",
        "hro_htf_mid_matched_preflight": ROOT / "evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/preflight.json",
        "hro_htf_mid_matched_screen": ROOT / "evidence/local_studies/hro_htf_mid_matched_20261128_r1/summary.json",
        "hro_htf_mid_strength_screen": ROOT / "evidence/local_studies/hro_htf_mid_strength_005_20261128_r1/summary.json",
        "hro_htf_mid_boundary_protected_screen": ROOT / "evidence/local_studies/hro_htf_mid_boundary_protected_20261128_r1/summary.json",
        "hro_htf_mid_recas_entry_protected_screen": ROOT / "evidence/local_studies/hro_htf_mid_recas_entry_protected_20261129_r1/summary.json",
        "hro_htf_mid_recas_entry_weight2_screen": ROOT / "evidence/local_studies/hro_htf_mid_recas_entry_weight2_20261129_r1/summary.json",
        "hro_htf_mid_material_stratified_screen": ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_20261129_r1/summary.json",
        "hro_htf_mid_material_stratified_light_screen": ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_light_20261129_r1/summary.json",
        "hro_htf_mid_material_stratified_recas_mid_protected_screen": ROOT / "evidence/local_studies/hro_htf_mid_material_stratified_recas_mid_protected_20261129_r1/summary.json",
        "hro_htf_boundary_balanced_screen": ROOT / "evidence/local_studies/hro_htf_boundary_balanced_20261128_r2/summary.json",
        "hro_htf_boundary_failure_attribution": ROOT / "evidence/local_studies/hro_htf_boundary_failure_attribution_20261128_r1/audit.json",
        "hro_htf_mid_candidate_gradient_localization": ROOT / "evidence/local_studies/hro_htf_mid_candidate_gradient_localization_20261129_r1/audit.json",
        "hro_htf_mid_decoder_auxiliary_screen": ROOT / "evidence/local_studies/hro_htf_mid_decoder_auxiliary_20261129_r1/summary.json",
        "hro_htf_mid_transition4_auxiliary_screen": ROOT / "evidence/local_studies/hro_htf_mid_transition4_auxiliary_20261129_r1/summary.json",
        "hro_htf_stage4_frozen_adapter_screen": ROOT / "evidence/local_studies/hro_htf_stage4_frozen_adapter_20261129_r5/summary.json",
        "hro_htf_stage4_material_adapter_screen": ROOT / "evidence/local_studies/hro_htf_stage4_material_adapter_20261129_r1/summary.json",
    }
    records = {name: _read(path) for name, path in evidence_paths.items()}
    expected_status = {
        "wp2_scalar_export_join": "verified_wp2_scalar_export_join",
        "wp2_failure_labels": "verified_scalar63_failure_labels_reconciled",
        "wp3_transition_semantics": "verified_wp3_explicit_transition_semantics",
        "wp3_runtime_restart": "verified_hro_runtime_restart_exact",
        "wp3_long_horizon": "verified_hro_model_only_six_cycle_stability",
        "wp4_operator_branches": "verified_existing_data_operator_branch_comparison",
        "wp5_identifiability": "completed_wp5_descriptive_identifiability_interval",
        "wp6_acceptance": "verified_wp6_conservative_acceptance_gate",
        "release_readiness": "completed_private_release_readiness_audit",
        "git_history_safety_current": "completed_git_history_safety_scan",
        "wp4_fluid_head_materials": "completed_hro_ensemble_material_stratified_audit",
        "energy_observed_readout": "completed_archived_observed_energy_readout_audit",
        "wp4_htf_time_radius": "completed_hro_ensemble_htf_time_radius_diagnostic",
        "wp4_temporal_channel_postselection": "completed_hro_temporal_channel_postselection_audit",
        "wp6_hro_ensemble_uncertainty": "completed_hro_ensemble_uncertainty_diagnostic",
        "wp2_valid_subset_training": "completed_wp2_valid_subset_training_audit",
        "wp4_stage_residual_scale_screen": "completed_hro_decoder_head_screening",
        "wp4_coordinate_grid_transfer": "completed_hro_coordinate_grid_transfer_audit",
        "wp3_ensemble_long_horizon": "completed_hro_ensemble_long_horizon_audit",
        "wp3_ensemble_12cycle": "completed_hro_ensemble_long_horizon_audit",
        "hro_composite_long_horizon": "completed_hro_composite_long_horizon_audit",
        "hro_composite_terminal_memory_profile": "completed_hro_terminal_memory_profile_audit",
        "wp6_valid_only_conformal": "completed_wp6_valid_only_conformal_audit",
        "wp5_local_thermal_tail": "completed_wp5_local_thermal_tail_audit",
        "wp3_hro_case_validity": "verified_hro_multicycle_case_validity",
        "wp4_temporal_profile_screen": "completed_hro_temporal_profile_screening",
        "wp4_material_balanced_late_profile": "verified_hro_material_balanced_late_profile_screening",
        "wp3_material_transfer": "completed_hro_material_transfer_audit",
        "wp3_material_transfer_cases": "completed_hro_material_transfer_case_diagnostic",
        "wp3_material_transfer_replay": "verified_hro_material_transfer_replay",
        "wp2_failure_risk_oof": "completed_wp2_failure_risk_oof_audit",
        "wp6_hro_conformal": "completed_wp6_hro_conformal_diagnostic",
        "wp3_material_context": "completed_hro_material_context_screen",
        "wp3_material_context_residual": "completed_hro_material_context_screen",
        "wp4_operator_material_stratified": "completed_operator_material_stratified_audit",
        "energy_source_semantics_current": "completed_energy_source_semantics_audit",
        "wp4_phase_context_screen": "completed_hro_decoder_head_screening",
        "wp2_failure_risk_thresholds": "completed_wp2_failure_risk_threshold_audit",
        "wp4_time_gated_residual_screen": "completed_hro_decoder_head_screening",
        "wp4_time_gated_residual_postselection": "completed_hro_time_residual_postselection_audit",
        "release_browser_render_smoke": "completed_local_browser_render_smoke",
        "wp4_htf_stage_propagation": "completed_hro_htf_stage_propagation_audit",
        "wp4_htf4_state_weight_screen": "completed_hro_decoder_head_screening",
        "release_presentation_audit": "passed_presentation_audit",
        "wp4_recas_stage4_field_weight_screen": "completed_hro_decoder_head_screening",
        "wp4_recas_transition_residual_screen": "completed_hro_decoder_head_screening",
        "energy_contract_matrix": "verified_hro_energy_contract_matrix",
        "energy_contract_manifest": "verified_energy_contract_manifest_gate_closed",
        "wp2_hro_binding": "completed_wp2_hro_binding_boundary_audit",
        "wp6_acceptance_matrix": "verified_wp6_acceptance_matrix",
        "wp6_hro_uncertainty_profile": "completed_wp6_hro_uncertainty_profile",
        "wp4_temporal_profile_failure_attribution": "completed_hro_temporal_profile_failure_attribution",
        "wp4_temporal_entry_anchor_screen": "verified_hro_temporal_entry_anchor_screen",
        "wp4_temporal_staged_late_screen": "verified_hro_temporal_staged_late_screen",
        "wp5_inverse_sensitivity": "verified_wp5_controlled_sensitivity",
        "wp2_wp4_readiness_current": "verified_wp2_wp4_current_evidence_boundary",
        "hro_refinement_readiness_current": "verified_hro_refinement_readiness_boundary",
        "hro_composite_delta_localization": "completed_hro_composite_candidate_delta_audit",
        "hro_radial_gradient_audit": "completed_hro_terminal_sma_radial_gradient_conflict_audit",
        "wp4_temporal_material_time_gate_screen": "verified_hro_temporal_material_time_gate_screen",
        "wp4_temporal_material_time_gate_attribution": "completed_hro_temporal_profile_failure_attribution",
        "wp4_temporal_material_additive_sma_screen": "verified_hro_temporal_material_additive_sma_screen",
        "wp4_temporal_time_gate_screen": "verified_hro_temporal_time_gate_screen",
        "hro_radial_composite_preflight": "completed_hro_radial_composite_preflight",
        "wp2_wp4_existing_replay": "failed_before_replay",
        "wp2_wp4_archive_components": "verified_legacy_components_current_replay_missing",
        "wp2_wp4_replay_recovery": "passed_learning_integrity_audit",
        "wp4_fno2d_resolution_transfer": "completed_fno2d_resolution_transfer_diagnostic",
        "hro_c3s4_htf_gradient_localization": "completed_hro_c3s4_htf_gradient_localization",
        "hro_htf_mid_proxy_gradient": "completed_hro_htf_mid_proxy_gradient",
        "hro_htf_early_outer_tradeoff": "completed_hro_htf_early_outer_tradeoff_audit",
        "hro_htf_early_outer_matched_screen": "completed_hro_htf_early_outer_matched_screening_recovered",
        "hro_htf_early_outer_postselection": "completed_hro_htf_early_outer_postselection",
        "hro_htf_mid_matched_preflight": "preflight_hro_htf_mid_matched_screen",
        "hro_htf_mid_matched_screen": "completed_hro_htf_mid_matched_screening",
        "hro_htf_mid_strength_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_boundary_protected_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_recas_entry_protected_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_recas_entry_weight2_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_material_stratified_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_material_stratified_light_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_material_stratified_recas_mid_protected_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_boundary_balanced_screen": "completed_hro_htf_mid_matched_screening",
        "hro_htf_boundary_failure_attribution": "completed_hro_htf_boundary_failure_attribution",
        "hro_htf_mid_candidate_gradient_localization": "completed_hro_htf_mid_candidate_gradient_localization",
        "hro_htf_mid_decoder_auxiliary_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_mid_transition4_auxiliary_screen": "completed_hro_htf_mid_strength_screening",
        "hro_htf_stage4_frozen_adapter_screen": "completed_hro_htf_stage4_frozen_adapter_screen",
        "hro_htf_stage4_material_adapter_screen": "completed_hro_htf_stage4_material_adapter_screen",
    }
    status_checks = {
        name: records[name].get("status") == status
        for name, status in expected_status.items()
    }
    solver_calls = {
        name: int(records[name].get("fresh_solver_calls", 0))
        for name in records
    }
    for name, passed in status_checks.items():
        if not passed:
            raise ValueError(f"unexpected evidence status for {name}: {records[name].get('status')}")
        if solver_calls[name] != 0:
            raise ValueError(f"fresh solver calls recorded in {name}")
    readiness = {
        "status": "verified_project_readiness_current",
        "evidence_status_checks": status_checks,
        "evidence_records": {
            name: {"status": records[name]["status"], "sha256": _sha(path)}
            for name, path in evidence_paths.items()
        },
        "fresh_solver_calls_by_record": solver_calls,
        "fresh_training_calls_by_record": {
            name: int(records[name].get("fresh_training_calls", 0))
            for name in records
        },
        "closed_scopes": [
            "63-case scalar feature, target and HDF5 export binding",
            "explicit state transition and runtime restart replay",
            "six-cycle model-only finite rollout and exact restart continuation",
            "existing-data operator branch comparison",
            "manufactured-equation descriptive WP5 interval audit",
            "conservative WP6 prediction acceptance gate",
            "clean Python environment installation and offline HRO replay",
            "material-stratified post-selection diagnostic for the fluid-separated HRO ensemble",
            "63-case observed energy readout and archive-identity audit",
            "c3s4 HTF time-radius propagation diagnostic",
            "post-selection test-cohort audit of the SMA late-time profile",
            "descriptive HRO ensemble spread and historical-error diagnostic",
            "63-case status-to-source failure-label reconciliation",
            "fixed-budget valid-subset scalar training comparison",
            "single-seed stage-residual scale screening with strict late-SMA gate",
            "continuous-coordinate grid transfer diagnostic over archived fields",
            "three-seed six-cycle model-only ensemble stability diagnostic",
            "three-seed 12-cycle model-only ensemble stability diagnostic",
            "three-seed 12-cycle composite-candidate finite rollout and exact cycle-6 restart replay",
            "terminal stage-4 hidden-memory profile with explicit four-state-first-cycle indexing",
            "valid-only historical conformal interval diagnostic",
            "six-stage local thermal held-tail stability audit",
            "12-case HRO multicycle source-validity and physics-label audit",
            "three-seed late-time field-profile screen with material-stratified rejection evidence",
            "deterministic repair audit of material-balanced late-profile aggregation failure",
            "bidirectional HRO material-holdout transfer audit and case decomposition",
            "exact replay of six material-transfer checkpoints and mixed-material references",
            "leakage-safe WP2 failure-risk OOF diagnostic with explicit rejection gate",
            "two-case HRO conformal interval diagnostic with below-nominal coverage recorded",
            "explicit material-context HRO architecture screen with strict-gate rejection",
            "zero-initialized material-residual HRO repair screen with strict-gate rejection",
            "observed-entry Graph/FNO2D material-stratified held-out audit",
            "current hook-to-export energy semantic gap audit with source hashes",
            "decoder-only phase-context residual screen with strict gate rejection",
            "fixed high-recall WP2 failure-risk threshold diagnostic with acceptance closed",
            "single-seed time-gated HTF residual screen with fixed internal gates",
            "single-seed time-gated HTF residual post-selection replay with promotion boundary preserved",
            "real Microsoft Edge local explorer render smoke with public interaction gate open",
            "HTF-only stage and cycle propagation audit across both fixed three-cycle materials",
            "single-seed HTF4 state-block weighting screen with strict late-SMA and material gates",
            "maintained prose, generated showcase-label and repository-inventory presentation audit",
            "current-tree private release-readiness scan with zero known-pattern hits",
            "reachable Git-history known-pattern scan with one historical absolute-path hit recorded",
            "single-seed recAS stage-4 field-weight screen with strict late-SMA and material gates",
            "zero-initialized recAS-gated stage-4 transition-residual screen with strict rejection",
            "field-level energy contract matrix verification with the energy gate kept closed",
            "semantic energy manifest structural validation with malformed declarations kept behind the closed gate",
            "scalar-risk to HRO state-field binding boundary audit with zero cohort overlap",
            "unified WP6 uncertainty and acceptance boundary matrix with engineering acceptance disabled",
            "c3s4 HTF time-radius uncertainty profile with descriptive coverage limits",
            "global late-time profile failure attribution with material and spatiotemporal deltas",
            "exploratory HTF-entry anchor screen with strict state and material rejection",
            "exploratory staged late-time screen with strict entry-gate rejection",
            "controlled WP5 manufactured-equation noise and observation-geometry sensitivity",
            "current WP2-WP4 evidence boundary reconciliation",
            "composite HRO third-cycle time and radial delta localization",
            "radial-window terminal-SMA gradient conflict diagnostic",
            "material-conditional late-time SMA screen with strict recA protection",
            "material-conditional temporal failure attribution replay",
            "additive recAS late-SMA objective screen with entry-gate rejection",
            "single-seed temporal time-gate screen with exact checkpoint replay",
            "radial-window continuation source preflight with explicit historical source drift",
            "legacy WP2-WP4 component inventory with current replay incompatibility recorded",
            "current WP2-WP4 existing-data replay recovered from the adjacent archived dataset",
            "checkpoint-only c3s4 HTF gradient localization with no selection or promotion",
            "all-radius mid-time HTF proxy gradient alignment audit on the fitting split",
            "early-outer HTF time-radius trade-off audit with material-stratified rejection evidence",
            "matched early-outer HTF continuation gate rejection with exact sampling alignment",
            "historical early-outer HTF post-selection replay with promotion boundary preserved",
            "matched mid-time HTF source preflight with sealed historical test cohort",
            "matched mid-time HTF continuation screen with entry and early-outer rejection evidence",
            "matched stronger mid-time HTF dose-response screen with strict boundary-gate rejection",
            "boundary-protected mid-time HTF screen with early-window preservation and recAS-entry rejection",
            "recAS-entry-protected mid-time HTF screen with seed-wise material-path rejection",
            "recAS-entry protection weight-2 screen with direction-invariance diagnostic",
            "material-stratified HTF screens at strengths 0.05 and 0.02 with recAS-mid protection diagnostic",
            "boundary-balanced HTF continuation screen with early-window improvement and entry-gate rejection",
            "material- and seed-level attribution of matched HTF boundary-gate failures",
            "three-seed FNO2D 51/101/201 point uniform-grid resolution diagnostic with interpolation boundary",
            "frozen stage-4 HTF readout adapter screen with strict material and seed-wise rejection",
            "material-conditioned stage-4 HTF readout adapter screen with exact replay and no promotion",
        ],
        "open_boundaries": [
            "valid-subset failure-label reliability and leakage-safe scalar training policy",
            "physical energy semantics and independent closure residual",
            "SMA-specific parameter calibration and engineering uncertainty",
            "independent material, geometry and grid truth",
            "independent long-horizon truth and hidden-state physical ownership",
            "new-design solver confirmation and engineering limits",
            "real-browser rendering acceptance",
            "code/data/weight licensing and ownership review",
            "independent experimental or FE validation",
        ],
        "public_release_ready": False,
        "github_visibility_change_requested": False,
        "interpretation": "The repository has a reconciled private research and presentation package. Scientific and release boundaries remain explicit and prevent an automatic public-release decision.",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "readiness.json").write_text(json.dumps(readiness, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (output / "manifest.json").write_text(json.dumps({"sha256": {"readiness.json": _sha(output / "readiness.json")}}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return readiness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({
        "status": report["status"],
        "evidence_count": len(report["evidence_status_checks"]),
        "open_boundary_count": len(report["open_boundaries"]),
        "fresh_solver_calls": sum(report["fresh_solver_calls_by_record"].values()),
        "public_release_ready": report["public_release_ready"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
