import unittest

from examples.audit_wp5_inverse_sensitivity import NOISE_LEVELS, SCHEMES


class WP5InverseSensitivityAuditTests(unittest.TestCase):
    def test_fixed_noise_and_geometry_grid(self):
        self.assertEqual(NOISE_LEVELS, (0.0, 0.003, 0.01, 0.03))
        self.assertEqual(SCHEMES, ("interior_grid", "central_band", "near_boundary"))


if __name__ == "__main__":
    unittest.main()
