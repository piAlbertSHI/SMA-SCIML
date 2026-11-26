import unittest

import numpy as np

from examples.audit_hro_temporal_profile_failure import _profile


class HROTemporalProfileFailureTests(unittest.TestCase):
    def test_profile_reports_stage_and_spatiotemporal_bins(self):
        values = np.ones((4, 50, 101), dtype=float)
        profile = _profile(values)
        self.assertEqual(len(profile["stage_entry_rmse_K"]), 4)
        self.assertEqual(len(profile["stage_late_rmse_K"]), 4)
        self.assertEqual(len(profile["time_bin_rmse_K"]), 5)
        self.assertEqual(len(profile["radius_bin_rmse_K"]), 5)
        self.assertEqual(np.asarray(profile["time_radius_rmse_K"]).shape, (5, 5))
        self.assertTrue(np.allclose(profile["time_radius_rmse_K"], 1.0))


if __name__ == "__main__":
    unittest.main()
