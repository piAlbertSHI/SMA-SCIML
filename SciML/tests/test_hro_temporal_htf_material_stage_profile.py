import unittest

from examples.hro_temporal_htf_material_stage_profile import CANDIDATES


class HROTemporalHTFMaterialStageProfileTests(unittest.TestCase):
    def test_rec_as_only_stage_weights_leave_rec_a_unweighted(self):
        weights = CANDIDATES["protected_state_recas_htf_stage4_micro"]["material_field_stage_weights"]
        self.assertEqual(weights["recA"], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(weights["recAS"], [1.0, 1.25, 1.0, 1.5])
        self.assertEqual(CANDIDATES["protected_state_recas_htf_stage4_balanced"]["late_time_weight"], 0.15)


if __name__ == "__main__":
    unittest.main()
