import unittest

from examples.audit_hro_terminal_sma_radial_gradient_conflict import (
    RADIAL_WINDOWS,
    TERMINAL_START,
)


class HroTerminalSmaRadialGradientTests(unittest.TestCase):
    def test_registered_windows_cover_localized_regions(self):
        self.assertEqual(TERMINAL_START, 0.9)
        self.assertEqual(RADIAL_WINDOWS["mid_radius"], (0.25, 0.80))
        self.assertEqual(RADIAL_WINDOWS["inner_radius"], (0.20, 0.50))
        self.assertEqual(RADIAL_WINDOWS["outer_mid_radius"], (0.60, 0.85))
        for lower, upper in RADIAL_WINDOWS.values():
            self.assertGreaterEqual(lower, 0.0)
            self.assertLessEqual(upper, 1.0)
            self.assertLess(lower, upper)


if __name__ == "__main__":
    unittest.main()
