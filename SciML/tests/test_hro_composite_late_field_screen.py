import unittest

from examples.hro_composite_late_field_screen import AUXILIARY_OBJECTIVES, CANDIDATES, _gate


class CompositeLateFieldScreenTests(unittest.TestCase):
    def test_objective_contains_htf_and_terminal_sma(self):
        self.assertEqual(CANDIDATES, {
            "composite_projection_005": 0.05,
            "composite_projection_010": 0.10,
        })
        self.assertEqual(
            [(item["channel"], item["start_fraction"]) for item in AUXILIARY_OBJECTIVES],
            [(1, 0.5), (0, 0.9)],
        )

    @staticmethod
    def _metrics(values):
        return {
            "state": {"block": {"mean": 1.0, "values": [1.0] * 3}},
            "field": {
                "sma_entry_K": {"mean": 1.0, "values": [1.0] * 3},
                "htf_entry_K": {"mean": 1.0, "values": [1.0] * 3},
            },
            "per_material": {
                "recA": {"combined_future_K": {"mean": 1.0, "values": [1.0] * 3}},
                "recAS": {"combined_future_K": {"mean": 1.0, "values": [1.0] * 3}},
            },
            "recAS_late_sma_K": {"mean": values[0], "values": [values[0]] * 3},
            "recAS_late_htf_K": {"mean": values[1], "values": [values[1]] * 3},
            "recAS_terminal_sma_K": {"mean": values[2], "values": [values[2]] * 3},
        }

    def test_gate_requires_all_three_field_objectives(self):
        aggregate = {
            "ordinary_continuation": self._metrics((1.0, 1.0, 1.0)),
            "composite_projection_005": self._metrics((0.9, 0.9, 1.1)),
        }
        gates = _gate(aggregate)
        self.assertFalse(gates["candidates"]["composite_projection_005"]["passed"])
        self.assertIsNone(gates["selected_candidate"])

    def test_gate_accepts_candidate_when_all_field_objectives_improve(self):
        aggregate = {
            "ordinary_continuation": self._metrics((1.0, 1.0, 1.0)),
            "composite_projection_010": self._metrics((0.9, 0.95, 0.9)),
        }
        gates = _gate(aggregate)
        self.assertTrue(gates["candidates"]["composite_projection_010"]["passed"])
        self.assertEqual(gates["selected_candidate"], "composite_projection_010")


if __name__ == "__main__":
    unittest.main()
