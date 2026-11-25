import unittest

from examples.hro_phase_context_screen import CANDIDATES


class HROPhaseContextScreenTests(unittest.TestCase):
    def test_phase_context_screen_keeps_decoder_only_zero_initialized_candidates(self):
        self.assertEqual(
            set(CANDIDATES),
            {
                "protected_state_control",
                "phase_context_residual_025",
                "phase_context_residual_050",
            },
        )
        for name in ("phase_context_residual_025", "phase_context_residual_050"):
            candidate = CANDIDATES[name]
            self.assertTrue(candidate["decoder_phase_context"])
            self.assertTrue(candidate["decoder_phase_context_zero_init"])
        self.assertFalse(CANDIDATES["protected_state_control"]["decoder_phase_context"])


if __name__ == "__main__":
    unittest.main()
