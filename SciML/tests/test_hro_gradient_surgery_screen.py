import unittest
from types import SimpleNamespace

import torch

from examples.hro_gradient_surgery_screen import (
    CANDIDATES,
    _late_field_combo_loss,
    _gate,
    _mask_auxiliary_gradients,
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

    def test_position_window_selects_only_requested_radial_queries(self):
        prediction = {"fields": torch.zeros((2, 1, 2, 2, 4), dtype=torch.float64)}
        truth = torch.zeros_like(prediction["fields"])
        prediction["fields"][0, 0, 0, :, 2] = 2.0
        prediction["fields"][0, 0, 0, :, 3] = 10.0
        model = SimpleNamespace(
            decoder=SimpleNamespace(field_scale=torch.ones(2, dtype=torch.float64)),
        )
        loss = _late_field_combo_loss(
            prediction,
            truth,
            model,
            torch.tensor([0.9, 1.0], dtype=torch.float64),
            ["x_recas_x", "x_reca_x"],
            ({"channel": 0, "start_fraction": 0.9, "position_window": [0.25, 0.5]},),
            positions=torch.tensor([0.0, 0.2, 0.4, 0.8], dtype=torch.float64),
        )
        self.assertAlmostEqual(float(loss), 4.0)

    def test_auxiliary_parameter_module_filter_keeps_only_selected_blocks(self):
        parameters = (
            torch.ones(2, dtype=torch.float64, requires_grad=True),
            torch.ones(3, dtype=torch.float64, requires_grad=True),
        )
        gradients = (torch.full_like(parameters[0], 2.0), torch.full_like(parameters[1], 3.0))
        masked = _mask_auxiliary_gradients(
            gradients, parameters, ("transitions.4", "decoder.query"), ("decoder",)
        )
        self.assertTrue(torch.equal(masked[0], torch.zeros_like(parameters[0])))
        self.assertTrue(torch.equal(masked[1], gradients[1]))

    def test_auxiliary_parameter_module_filter_rejects_unknown_blocks(self):
        parameters = (torch.ones(2, dtype=torch.float64, requires_grad=True),)
        gradients = (torch.ones_like(parameters[0]),)
        with self.assertRaises(ValueError):
            _mask_auxiliary_gradients(
                gradients, parameters, ("decoder.query",), ("missing",)
            )

    def test_time_window_and_all_materials_select_only_requested_region(self):
        fields = torch.zeros((2, 1, 2, 5, 3), dtype=torch.float64)
        fields[0, 0, 1, 1, 2] = 2.0
        fields[1, 0, 1, 2, 2] = 4.0
        fields[0, 0, 1, 0, 2] = 100.0
        fields[0, 0, 1, 3, 2] = 100.0
        fields[0, 0, 1, 1, 0] = 100.0
        model = SimpleNamespace(
            decoder=SimpleNamespace(field_scale=torch.ones(2, dtype=torch.float64)),
        )
        loss = _late_field_combo_loss(
            {"fields": fields},
            torch.zeros_like(fields),
            model,
            torch.tensor([0.0, 0.04, 0.10, 0.21, 1.0], dtype=torch.float64),
            ["x_recas_x", "x_reca_x"],
            ({
                "material": "all",
                "channel": 1,
                "start_fraction": 0.02,
                "end_fraction": 0.20,
                "position_window": [0.8, 1.0],
            },),
            positions=torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
        )
        self.assertAlmostEqual(float(loss), 5.0)

    def test_field_key_selects_only_requested_training_stage(self):
        fields = torch.zeros((1, 4, 2, 2, 3), dtype=torch.float64)
        fields[0, 0, 1, 1, 2] = 100.0
        fields[0, 3, 1, 1, 2] = 2.0
        model = SimpleNamespace(
            decoder=SimpleNamespace(field_scale=torch.ones(2, dtype=torch.float64)),
        )
        loss = _late_field_combo_loss(
            {"fields": fields},
            torch.zeros_like(fields),
            model,
            torch.tensor([0.0, 0.1], dtype=torch.float64),
            ["x_recas_x"],
            ({"channel": 1, "field_keys": ["c2s4"], "start_fraction": 0.1},),
            positions=torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
        )
        self.assertAlmostEqual(float(loss), 4.0 / 3.0)

    def test_unknown_training_field_key_is_rejected(self):
        fields = torch.zeros((1, 4, 2, 2, 2), dtype=torch.float64)
        model = SimpleNamespace(
            decoder=SimpleNamespace(field_scale=torch.ones(2, dtype=torch.float64)),
        )
        with self.assertRaises(ValueError):
            _late_field_combo_loss(
                {"fields": fields},
                fields.clone(),
                model,
                torch.tensor([0.0, 1.0], dtype=torch.float64),
                ["x_recas_x"],
                ({"channel": 1, "field_keys": ["c3s4"]},),
            )

    def test_time_window_must_be_ordered(self):
        fields = torch.zeros((1, 1, 2, 2, 2), dtype=torch.float64)
        model = SimpleNamespace(
            decoder=SimpleNamespace(field_scale=torch.ones(2, dtype=torch.float64)),
        )
        with self.assertRaises(ValueError):
            _late_field_combo_loss(
                {"fields": fields},
                fields.clone(),
                model,
                torch.tensor([0.0, 1.0], dtype=torch.float64),
                ["x_recas_x"],
                ({"channel": 1, "start_fraction": 0.8, "end_fraction": 0.2},),
            )

    def test_position_window_requires_a_selected_query(self):
        prediction = {"fields": torch.zeros((1, 1, 2, 1, 2), dtype=torch.float64)}
        model = SimpleNamespace(
            decoder=SimpleNamespace(field_scale=torch.ones(2, dtype=torch.float64)),
        )
        with self.assertRaises(ValueError):
            _late_field_combo_loss(
                prediction,
                prediction["fields"].clone(),
                model,
                torch.tensor([1.0], dtype=torch.float64),
                ["x_recas_x"],
                ({"channel": 0, "position_window": [0.3, 0.4]},),
                positions=torch.tensor([0.0, 0.8], dtype=torch.float64),
            )


if __name__ == "__main__":
    unittest.main()
