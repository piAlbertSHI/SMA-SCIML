import unittest

from SciML.evaluation.restart_contract_manifest import RestartContractManifest


class RestartContractManifestTests(unittest.TestCase):
    def complete(self):
        return {
            "version": "restart_contract_v1",
            "restart_state_owner": "explicit predicted state after stage5",
            "hidden_storage_owner": "path pipe and side storage carried by declared restart state",
            "inactive_placeholder_policy": "inactive fields are placeholders and cannot be used as observations",
            "restart_observation_authority": "recorded stage-start state overrides request defaults",
            "transition_owners": {
                "stage4_to_next_cycle_stage1": "stage5 mechanical rebalance plus stored side state",
                "stage2_to_stage3": "stage2 end state with unloading transition",
                "stage4_to_stage5": "stage4 end state with cooldown-to-restart storage",
            },
        }

    def test_complete_manifest(self):
        manifest = RestartContractManifest.from_dict(self.complete())
        self.assertTrue(manifest.complete)

    def test_missing_transition_keeps_gate_closed(self):
        value = self.complete()
        del value["transition_owners"]["stage4_to_next_cycle_stage1"]
        manifest = RestartContractManifest.from_dict(value)
        self.assertFalse(manifest.complete)
        self.assertIn("transition_owners.stage4_to_next_cycle_stage1", manifest.missing_fields())

    def test_empty_manifest_is_not_inferred(self):
        manifest = RestartContractManifest.from_dict({"transition_owners": {}})
        self.assertFalse(manifest.complete)


if __name__ == "__main__":
    unittest.main()
