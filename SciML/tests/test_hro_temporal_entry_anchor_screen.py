import unittest

from examples.hro_temporal_sma_late_htf_entry_screen import CANDIDATES, TINY_CANDIDATES


class HROTemporalEntryAnchorTests(unittest.TestCase):
    def test_entry_anchor_profiles_keep_control_and_target_htf(self):
        self.assertIn("protected_state_control", CANDIDATES)
        self.assertIn("protected_state_control", TINY_CANDIDATES)
        self.assertEqual(CANDIDATES["sma_late_htf_entry_micro"]["entry_time_channel_weights"], [0.0, 1.0])
        self.assertEqual(TINY_CANDIDATES["sma_late_htf_entry_tiny"]["entry_time_channel_weights"], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
