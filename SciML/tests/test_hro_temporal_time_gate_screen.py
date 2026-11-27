import unittest

from examples.hro_temporal_time_gate_screen import CANDIDATES


class HROTemporalTimeGateTests(unittest.TestCase):
    def test_candidates_keep_control_and_gate_late_profile(self):
        self.assertIn("protected_state_control", CANDIDATES)
        self.assertEqual(CANDIDATES["protected_state_control"]["late_time_weight"], 0.0)
        for name in (
            "protected_state_time_gate_light",
            "protected_state_time_gate_moderate",
            "protected_state_time_gate_late",
        ):
            self.assertGreater(CANDIDATES[name]["late_time_weight"], 0.0)
            self.assertGreaterEqual(CANDIDATES[name]["late_time_start"], 0.5)
            self.assertLess(CANDIDATES[name]["late_time_start"], 1.0)


if __name__ == "__main__":
    unittest.main()
