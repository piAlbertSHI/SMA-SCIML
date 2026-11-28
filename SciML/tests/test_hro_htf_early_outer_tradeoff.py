import unittest

import numpy as np

from examples.audit_hro_htf_early_outer_tradeoff import _aggregate_rows, _case_metrics


class EarlyOuterTradeoffAuditTests(unittest.TestCase):
    def test_time_and_radial_windows_are_localized(self):
        truth = np.zeros((50, 101), dtype=np.float64)
        prediction = np.zeros_like(truth)
        times = np.linspace(0.0, 1.0, 50)
        positions = np.linspace(0.0, 1.0, 101)
        mid = (times > 0.20) & (times <= 0.60)
        outer = positions >= 0.80
        prediction[np.ix_(mid, outer)] = 2.0

        metrics = _case_metrics(prediction, truth)

        self.assertEqual(metrics["entry_all_K"], 0.0)
        self.assertEqual(metrics["early_all_K"], 0.0)
        self.assertAlmostEqual(metrics["mid_outer_K"], 2.0)
        self.assertGreater(metrics["mid_all_K"], 0.0)
        self.assertEqual(metrics["late_all_K"], 0.0)
        self.assertGreater(metrics["future_outer_K"], 0.0)
        self.assertGreater(metrics["future_all_K"], 0.0)

    def test_seed_aggregate_keeps_seed_values_and_mean_delta(self):
        rows = []
        for seed, reference, candidate in ((1, 2.0, 1.0), (2, 2.0, 3.0), (3, 2.0, 2.0)):
            rows.append({
                "cohort": "validation",
                "case_id": "case_reca",
                "material": "recA",
                "seed": seed,
                "metrics": {
                    "mid_all_K": {
                        "reference_RMSE_K": reference,
                        "candidate_RMSE_K": candidate,
                        "relative_change_percent": 100.0 * (candidate / reference - 1.0),
                    },
                },
            })

        aggregate = _aggregate_rows(rows)

        self.assertEqual(len(aggregate), 1)
        metric = aggregate[0]["metrics"]["mid_all_K"]
        self.assertEqual(metric["per_seed_relative_change_percent"], [-50.0, 50.0, 0.0])
        self.assertAlmostEqual(metric["relative_change_percent"], 0.0)


if __name__ == "__main__":
    unittest.main()
