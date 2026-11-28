import unittest

from examples.hro_htf_mid_matched_screen import _gate


class MatchedMidHtfScreenTests(unittest.TestCase):
    @staticmethod
    def _metric(values):
        return {"mean": sum(values) / len(values), "sd": 0.0, "seeds": [1, 2, 3], "values": values}

    @classmethod
    def _row(cls, value=1.0, mid=1.0, entry=1.0, early=1.0, state=1.0):
        base = {
            "state": {"block": cls._metric([state] * 3)},
            "per_material": {
                "recA": {"combined_future_K": cls._metric([value] * 3)},
                "recAS": {"combined_future_K": cls._metric([value] * 3)},
            },
        }
        windows = {"all": {
            "entry_sma_K": cls._metric([entry] * 3),
            "entry_htf_K": cls._metric([entry] * 3),
            "early_outer_htf_K": cls._metric([early] * 3),
            "mid_htf_all_K": cls._metric([mid] * 3),
            "mid_htf_outer_K": cls._metric([mid] * 3),
        }, "by_material": {}}
        for material in ("recA", "recAS"):
            windows["by_material"][material] = {
                "entry_sma_K": cls._metric([entry] * 3),
                "entry_htf_K": cls._metric([entry] * 3),
                "early_outer_htf_K": cls._metric([early] * 3),
                "mid_htf_all_K": cls._metric([mid] * 3),
                "mid_htf_outer_K": cls._metric([mid] * 3),
            }
        base["window_metrics"] = windows
        return base

    def test_mid_time_regression_rejects_candidate(self):
        aggregate = {
            "matched_continuation_control": self._row(),
            "matched_mid_htf_projection_002": self._row(mid=1.01, early=0.9),
        }
        gates = _gate(aggregate)
        self.assertFalse(gates["candidates"]["matched_mid_htf_projection_002"]["mid_htf_safe_each_seed"])
        self.assertIsNone(gates["selected_candidate"])

    def test_all_matched_gates_select_candidate_by_mid_time(self):
        aggregate = {
            "matched_continuation_control": self._row(),
            "matched_mid_htf_projection_002": self._row(mid=0.99, early=0.9, state=1.02),
        }
        gates = _gate(aggregate)
        self.assertTrue(gates["candidates"]["matched_mid_htf_projection_002"]["passed"])
        self.assertEqual(gates["selected_candidate"], "matched_mid_htf_projection_002")


if __name__ == "__main__":
    unittest.main()
