import unittest

from examples.hro_temporal_htf_material_stage_micro import CANDIDATES


class HROTemporalHTFMaterialStageMicroTests(unittest.TestCase):
    def test_micro_weights_are_below_previous_trial(self):
        tiny = CANDIDATES["protected_state_recas_htf_stage4_tiny"]
        small = CANDIDATES["protected_state_recas_htf_stage4_small"]
        self.assertLess(tiny["late_time_weight"], small["late_time_weight"])
        self.assertLess(tiny["material_field_stage_weights"]["recAS"][1], 1.10)
        self.assertLess(small["material_field_stage_weights"]["recAS"][3], 1.25)


if __name__ == "__main__":
    unittest.main()
