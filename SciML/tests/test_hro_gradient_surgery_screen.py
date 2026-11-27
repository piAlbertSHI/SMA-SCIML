import unittest

from examples.hro_gradient_surgery_screen import (
    CANDIDATES,
    _gate,
    _recas_late_sma_score,
)


class GradientSurgeryScreenTests(unittest.TestCase):
    def test_registered_candidates_and_strengths_are_fixed(self):
        self.assertEqual(
            CANDIDATES,
            {
                "continuation_control": 0.0,
                "gradient_projection_005": 0.05,
                "gradient_projection_010": 0.10,
                "gradient_projection_020": 0.20,
            },
        )

    def test_gate_requires_each_seed_late_sma_non_regression(self):
        # Complete the minimal metric shape consumed by _gate.
        def metrics(late_values, block_mean=1.0, entry=1.0, material=1.0):
            return {
                "state": {"block": {"mean": block_mean, "values": [block_mean] * 3}},
                "field": {
                    "sma_entry_K": {"mean": entry, "values": [entry] * 3},
                    "htf_entry_K": {"mean": entry, "values": [entry] * 3},
                },
                "per_material": {
                    "recA": {"combined_future_K": {"mean": material, "values": [material] * 3}},
                    "recAS": {"combined_future_K": {"mean": material, "values": [material] * 3}},
                },
                "recAS_late_sma_K": {"mean": sum(late_values) / 3, "values": late_values},
            }

        aggregate = {
            "continuation_control": metrics([1.0, 1.0, 1.0]),
            "gradient_projection_005": metrics([0.9, 0.9, 1.1]),
        }
        gates = _gate(aggregate)
        self.assertFalse(gates["candidates"]["gradient_projection_005"]["passed"])
        self.assertIsNone(gates["selected_candidate"])

    def test_gate_accepts_improved_candidate_only_when_all_seeds_improve(self):
        def metrics(late_values, block_mean=1.0, entry=1.0, material=1.0):
            return {
                "state": {"block": {"mean": block_mean, "values": [block_mean] * 3}},
                "field": {
                    "sma_entry_K": {"mean": entry, "values": [entry] * 3},
                    "htf_entry_K": {"mean": entry, "values": [entry] * 3},
                },
                "per_material": {
                    "recA": {"combined_future_K": {"mean": material, "values": [material] * 3}},
                    "recAS": {"combined_future_K": {"mean": material, "values": [material] * 3}},
                },
                "recAS_late_sma_K": {"mean": sum(late_values) / 3, "values": late_values},
            }

        aggregate = {
            "continuation_control": metrics([1.0, 1.0, 1.0]),
            "gradient_projection_005": metrics([0.9, 0.9, 0.9], block_mean=1.02),
        }
        gates = _gate(aggregate)
        self.assertTrue(gates["candidates"]["gradient_projection_005"]["passed"])
        self.assertEqual(gates["selected_candidate"], "gradient_projection_005")


if __name__ == "__main__":
    unittest.main()
