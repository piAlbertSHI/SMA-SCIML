import unittest

import numpy as np

from examples.audit_hro_htf_stage_propagation import _profile


class HROHTFStagePropagationTests(unittest.TestCase):
    def test_profile_reports_zero_error_and_fixed_bin_count(self):
        profile = _profile(np.zeros((10, 11), dtype=float))
        self.assertEqual(len(profile['time_bin_rmse_K']), 5)
        self.assertEqual(len(profile['radius_bin_rmse_K']), 5)
        self.assertEqual(profile['peak_time_fraction'], 0.0)
        self.assertEqual(profile['peak_radius_fraction'], 0.0)
        self.assertEqual(profile['late_to_future_ratio'], 0.0)


if __name__ == '__main__':
    unittest.main()
