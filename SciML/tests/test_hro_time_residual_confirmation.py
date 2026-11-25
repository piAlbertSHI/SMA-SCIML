import unittest

from examples.confirm_hro_time_residual import SELECTED


class HROTimeResidualConfirmationTests(unittest.TestCase):
    def test_confirmation_targets_screen_selected_candidate(self):
        self.assertEqual(SELECTED, "fluid_time_residual_025")


if __name__ == "__main__":
    unittest.main()
