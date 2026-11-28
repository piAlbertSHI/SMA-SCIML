import unittest

from SciML.evaluation.energy_contract_manifest import EnergyContractManifest


class EnergyContractManifestTests(unittest.TestCase):
    def complete(self):
        return {
            "version": "energy_contract_v1",
            "flow_sign_convention": "positive from SMA inlet to outlet",
            "pressure_command_convention": "MPa command, signed controller output",
            "restart_storage_ownership": "stage-end state belongs to next-stage initial condition",
            "environment_heat_method": "independent boundary integral",
            "internal_pipe_fluid_method": "path_mean_pipe_temperature_carryover_v1",
            "independent_residual_source": "independent exported port and storage terms",
            "independent_residual_formula": "Q_external - delta_U - W_boundary",
            "port_owners": {
                "stage2_hold_exchange": {"inlet": "cold-side SMA inlet", "outlet": "hot-side SMA outlet"},
                "stage4_cooldown_exchange": {"inlet": "hot-side SMA inlet", "outlet": "chip-side SMA outlet"},
            },
        }

    def test_complete_manifest_allows_claim(self):
        manifest = EnergyContractManifest.from_dict(self.complete())
        self.assertTrue(manifest.complete)
        self.assertTrue(manifest.status()["autonomous_energy_claim_allowed"])

    def test_missing_port_owner_keeps_gate_closed(self):
        value = self.complete()
        del value["port_owners"]["stage4_cooldown_exchange"]["outlet"]
        manifest = EnergyContractManifest.from_dict(value)
        self.assertFalse(manifest.complete)
        self.assertIn("port_owners.stage4_cooldown_exchange.outlet", manifest.missing_fields())

    def test_empty_semantics_are_not_inferred(self):
        manifest = EnergyContractManifest.from_dict({"port_owners": {}})
        self.assertFalse(manifest.complete)
        self.assertIn("flow_sign_convention", manifest.missing_fields())

    def test_non_string_semantics_keep_gate_closed(self):
        value = self.complete()
        value["pressure_command_convention"] = 1
        manifest = EnergyContractManifest.from_dict(value)
        self.assertFalse(manifest.complete)
        self.assertIn("pressure_command_convention", manifest.missing_fields())
        self.assertIn("pressure_command_convention", manifest.status()["schema_issues"])

    def test_non_object_port_group_keeps_gate_closed(self):
        value = self.complete()
        value["port_owners"]["stage4_cooldown_exchange"] = []
        manifest = EnergyContractManifest.from_dict(value)
        self.assertFalse(manifest.complete)
        self.assertIn("port_owners.stage4_cooldown_exchange.inlet", manifest.missing_fields())
        self.assertIn("port_owners.stage4_cooldown_exchange", manifest.status()["schema_issues"])


if __name__ == "__main__":
    unittest.main()
