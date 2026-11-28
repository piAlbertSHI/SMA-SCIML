import unittest

import numpy as np

from SciML.evaluation.archived_energy_readout import ArchivedStageReadout, EnergyContractIncomplete
from SciML.evaluation.energy_contract_manifest import EnergyContractManifest


class ArchivedEnergyReadoutTests(unittest.TestCase):
    def make_readout(self):
        time = np.linspace(0.0, 1.0, 5)
        return ArchivedStageReadout(
            case_id="case",
            cycle=1,
            stage=2,
            time_local_s=time,
            mass_flow_t_kgps=np.full(5, 1.0e-3),
            pressure_pi_command_MPa_t=np.full(5, -2.0e-3),
            htf_T_in_t_K=np.full(5, 300.0),
            htf_T_out_t_K=np.full(5, 299.0),
            htf_internal_T_K_t=np.full((5, 101), 299.5),
            energy={"Q_sma_htf_J": -4.0},
            performance={"Wpump_stage2_J": 1.0},
        )

    def test_observed_readout_is_explicitly_diagnostic(self):
        readout = self.make_readout()
        result = readout.diagnostic_terms(cp_water_J_per_kgK=4180.0, rho_water_kg_per_m3=998.0)
        self.assertTrue(result["diagnostic_only"])
        self.assertGreater(result["observed_port_heat_J"], 0.0)
        self.assertGreater(result["observed_hydraulic_work_J"], 0.0)

    def test_autonomous_contract_refuses_unresolved_semantics(self):
        with self.assertRaises(EnergyContractIncomplete):
            self.make_readout().require_autonomous_energy_contract()

    def test_autonomous_contract_accepts_complete_manifest(self):
        manifest = EnergyContractManifest.from_dict({
            "version": "v1",
            "flow_sign_convention": "positive inlet to outlet",
            "pressure_command_convention": "signed MPa controller command",
            "restart_storage_ownership": "stage end belongs to next stage",
            "environment_heat_method": "independent boundary integral",
            "internal_pipe_fluid_method": "declared carryover method",
            "independent_residual_source": "independent exported terms",
            "independent_residual_formula": "external - storage",
            "port_owners": {
                "stage2_hold_exchange": {"inlet": "cold", "outlet": "hot"},
                "stage4_cooldown_exchange": {"inlet": "hot", "outlet": "chip"},
            },
        })
        self.make_readout().require_autonomous_energy_contract(manifest)

    def test_invalid_internal_field_is_rejected(self):
        readout = self.make_readout()
        readout.htf_internal_T_K_t[0, 0] = np.nan
        with self.assertRaises(ValueError):
            readout.validate()

    def test_schema_issue_is_reported_before_autonomous_claim(self):
        manifest = EnergyContractManifest.from_dict({
            "version": "v1",
            "flow_sign_convention": "positive inlet to outlet",
            "pressure_command_convention": 3,
            "restart_storage_ownership": "stage end belongs to next stage",
            "environment_heat_method": "independent boundary integral",
            "internal_pipe_fluid_method": "declared carryover method",
            "independent_residual_source": "independent exported terms",
            "independent_residual_formula": "external - storage",
            "port_owners": {
                "stage2_hold_exchange": {"inlet": "cold", "outlet": "hot"},
                "stage4_cooldown_exchange": {"inlet": "hot", "outlet": "chip"},
            },
        })
        with self.assertRaisesRegex(EnergyContractIncomplete, "pressure_command_convention"):
            self.make_readout().require_autonomous_energy_contract(manifest)


if __name__ == "__main__":
    unittest.main()
