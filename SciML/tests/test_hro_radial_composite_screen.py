import unittest

from examples.hro_radial_composite_screen import (
    AUXILIARY_OBJECTIVES,
    CANDIDATES,
    RADIAL_WINDOW,
)


class HroRadialCompositeScreenTests(unittest.TestCase):
    def test_screen_has_matched_control_and_two_strengths(self):
        self.assertEqual(
            CANDIDATES,
            {
                "radial_continuation_control": 0.0,
                "radial_projection_005": 0.05,
                "radial_projection_010": 0.10,
            },
        )

    def test_terminal_sma_objective_is_radially_windowed(self):
        self.assertEqual(RADIAL_WINDOW, (0.25, 0.80))
        self.assertEqual(AUXILIARY_OBJECTIVES[0]["channel"], 1)
        self.assertEqual(AUXILIARY_OBJECTIVES[1]["channel"], 0)
        self.assertEqual(AUXILIARY_OBJECTIVES[1]["position_window"], [0.25, 0.80])


if __name__ == "__main__":
    unittest.main()
