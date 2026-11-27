import unittest

from examples.hro_htf_multiconstraint_screen import CANDIDATES, _gate_htf


class HtfMulticonstraintScreenTests(unittest.TestCase):
    def test_registered_htf_candidates_are_fixed(self):
        self.assertEqual(
            CANDIDATES,
            {
                "htf_multi_constraint_projection_005": 0.05,
                "htf_multi_constraint_projection_010": 0.10,
            },
        )

    @staticmethod
    def _metrics(late_values, state_mean=1.0, sma_entry=1.0, htf_entry=1.0,
                 rec_a=1.0, rec_as=1.0):
        return {
            "state": {"block": {"mean": state_mean, "values": [state_mean] * 3}},
            "field": {
                "sma_entry_K": {"mean": sma_entry, "values": [sma_entry] * 3},
                "htf_entry_K": {"mean": htf_entry, "values": [htf_entry] * 3},
            },
            "per_material": {
                "recA": {"combined_future_K": {"mean": rec_a, "values": [rec_a] * 3}},
                "recAS": {"combined_future_K": {"mean": rec_as, "values": [rec_as] * 3}},
            },
            "recAS_late_htf_K": {"mean": sum(late_values) / 3, "values": late_values},
        }

    def test_gate_requires_each_seed_htf_non_regression(self):
        aggregate = {
            "ordinary_continuation": self._metrics([1.0, 1.0, 1.0]),
            "htf_multi_constraint_projection_005": self._metrics([0.9, 0.9, 1.1]),
        }
        gates = _gate_htf(aggregate)
        self.assertFalse(gates["candidates"]["htf_multi_constraint_projection_005"]["passed"])
        self.assertIsNone(gates["selected_candidate"])

    def test_gate_accepts_candidate_when_all_protected_metrics_hold(self):
        aggregate = {
            "ordinary_continuation": self._metrics([1.0, 1.0, 1.0]),
            "htf_multi_constraint_projection_010": self._metrics(
                [0.9, 0.95, 0.98], state_mean=1.02, sma_entry=0.99,
                htf_entry=0.98, rec_a=0.99, rec_as=0.98,
            ),
        }
        gates = _gate_htf(aggregate)
        self.assertTrue(gates["candidates"]["htf_multi_constraint_projection_010"]["passed"])
        self.assertEqual(gates["selected_candidate"], "htf_multi_constraint_projection_010")


if __name__ == "__main__":
    unittest.main()
