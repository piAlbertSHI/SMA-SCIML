import unittest

from examples.hro_temporal_material_time_gate_screen import CANDIDATES


class HROTemporalMaterialAdditiveSMATests(unittest.TestCase):
    def test_control_and_material_conditional_additive_candidates_are_declared(self):
        self.assertEqual(CANDIDATES["protected_state_control"]["late_time_weight"], 0.0)
        for name in (
            "protected_state_recas_additive_sma_light",
            "protected_state_recas_additive_sma_moderate",
        ):
            settings = CANDIDATES[name]
            self.assertEqual(settings["late_time_weight"], 0.0)
            self.assertEqual(settings["late_time_additive_start"], 0.5)
            self.assertEqual(settings["late_time_additive_channel_weights"], [1.0, 0.0])
            self.assertEqual(settings["late_time_additive_sample_weights"], {"recA": 0.0, "recAS": 1.0})
            self.assertGreater(settings["late_time_additive_weight"], 0.0)


if __name__ == "__main__":
    unittest.main()
