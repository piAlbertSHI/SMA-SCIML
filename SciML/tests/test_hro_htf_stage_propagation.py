import unittest

import numpy as np

from examples.audit_hro_htf_stage_propagation import _htf_field_error, _profile


class HROHTFStagePropagationTests(unittest.TestCase):
    def test_profile_reports_zero_error_and_fixed_bin_count(self):
        profile = _profile(np.zeros((10, 11), dtype=float))
        self.assertEqual(len(profile['time_bin_rmse_K']), 5)
        self.assertEqual(len(profile['radius_bin_rmse_K']), 5)
        self.assertEqual(profile['peak_time_fraction'], 0.0)
        self.assertEqual(profile['peak_radius_fraction'], 0.0)
        self.assertEqual(profile['late_to_future_ratio'], 0.0)

    def test_htf_profile_excludes_large_sma_channel_error(self):
        predicted = np.zeros((1, 2, 10, 11), dtype=float)
        truth = np.zeros_like(predicted)
        predicted[:, 0] = 100.0
        predicted[:, 1] = 2.0

        htf_error = _htf_field_error(predicted, truth, 0)
        profile = _profile(htf_error)

        np.testing.assert_array_equal(htf_error, np.full((10, 11), 2.0))
        self.assertEqual(profile['entry_rmse_K'], 2.0)
        self.assertEqual(profile['late_rmse_K'], 2.0)

    def test_htf_selector_rejects_unlabeled_channel_shapes(self):
        with self.assertRaisesRegex(ValueError, 'matching'):
            _htf_field_error(np.zeros((1, 2, 10, 11)), np.zeros((1, 2, 10, 10)), 0)
        with self.assertRaisesRegex(ValueError, 'SMA then HTF'):
            _htf_field_error(np.zeros((1, 3, 10, 11)), np.zeros((1, 3, 10, 11)), 0)


if __name__ == '__main__':
    unittest.main()
