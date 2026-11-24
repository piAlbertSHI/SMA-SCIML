import unittest

from examples.hro_temporal_htf_stage_profile import CANDIDATES


class HROTemporalHTFStageProfileTests(unittest.TestCase):
    def test_candidate_matrix_targets_late_htf_stage_four(self):
        self.assertEqual(CANDIDATES["protected_state_control"].get("late_time_weight"), 0.0)
        self.assertEqual(CANDIDATES["protected_state_htf_stage4_micro"]["late_time_channel_weights"], [0.0, 1.0])
        self.assertEqual(CANDIDATES["protected_state_htf_stage4_micro"]["field_stage_weights"], [1.0, 1.25, 1.0, 1.5])
        self.assertEqual(CANDIDATES["protected_state_htf_stage4_balanced"]["field_stage_weights"], [1.0, 1.15, 1.0, 1.35])


if __name__ == "__main__":
    unittest.main()
