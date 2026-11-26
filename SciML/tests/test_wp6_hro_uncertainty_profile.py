import unittest

from examples.audit_wp6_hro_uncertainty_profile import RADIUS_EDGES, TIME_EDGES


class WP6HROUncertaintyProfileTests(unittest.TestCase):
    def test_profile_uses_five_time_and_radius_bins(self):
        self.assertEqual(len(TIME_EDGES) - 1, 5)
        self.assertEqual(len(RADIUS_EDGES) - 1, 5)


if __name__ == '__main__':
    unittest.main()
