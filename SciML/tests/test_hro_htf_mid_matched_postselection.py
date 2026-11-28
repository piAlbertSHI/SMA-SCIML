import unittest

import numpy as np

from examples.audit_hro_htf_mid_matched_postselection import _localized_metrics


class MatchedMidHtfPostselectionTests(unittest.TestCase):
    def test_localized_metrics_expose_mid_and_protected_windows(self):
        field = np.zeros((2, 2, 6, 5), dtype=np.float64)
        prediction = {"field": np.ones_like(field)}
        data = {"field_truth": field}

        metrics = _localized_metrics(prediction, data, np.array([0, 1]))

        for key in (
            "c3s4_htf_future_K",
            "c3s4_htf_entry_K",
            "c3s4_htf_mid_all_K",
            "c3s4_htf_mid_outer_K",
            "c3s4_htf_early_outer_K",
        ):
            self.assertEqual(metrics[key], 1.0)
        self.assertEqual(metrics["mid_interval"], [0.2, 0.6])
        self.assertEqual(metrics["all_radial_interval"], [0.0, 1.0])
        self.assertEqual(len(metrics["c3s4_htf_mid_all_case_values_K"]), 2)
        self.assertEqual(len(metrics["c3s4_htf_mid_outer_case_values_K"]), 2)


if __name__ == "__main__":
    unittest.main()
