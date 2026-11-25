import unittest

from examples.hro_time_residual_screen import CANDIDATES


class HROTimeResidualScreenTests(unittest.TestCase):
    def test_time_residual_candidate_is_declared_once(self):
        self.assertEqual(set(CANDIDATES), {"protected_state_control", "fluid_time_residual_025"})
        self.assertTrue(CANDIDATES["fluid_time_residual_025"]["decoder_fluid_time_residual_head"])
        self.assertEqual(CANDIDATES["fluid_time_residual_025"]["decoder_fluid_residual_scale"], 0.25)


if __name__ == "__main__":
    unittest.main()
