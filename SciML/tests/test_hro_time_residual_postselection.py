import unittest

from examples.audit_hro_time_residual_postselection import CANDIDATES, SEED


class HROTimeResidualPostselectionTests(unittest.TestCase):
    def test_postselection_uses_fixed_screen_seed_and_candidates(self):
        self.assertEqual(SEED, 20261121)
        self.assertEqual(CANDIDATES, ("protected_state_control", "fluid_time_residual_025"))


if __name__ == "__main__":
    unittest.main()
