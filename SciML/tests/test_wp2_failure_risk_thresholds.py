import unittest

from examples.audit_wp2_failure_risk_thresholds import THRESHOLDS


class WP2FailureRiskThresholdTests(unittest.TestCase):
    def test_threshold_grid_is_fixed_and_ordered(self):
        self.assertEqual(THRESHOLDS, (0.05, 0.10, 0.15, 0.20, 0.25, 0.50))
        self.assertEqual(tuple(sorted(THRESHOLDS)), THRESHOLDS)


if __name__ == "__main__":
    unittest.main()
