import unittest

import torch

from SciML.models.operators.graph_operator import GraphOperatorConfig, PathGraphSpaceTimeOperator


class GraphOperatorTests(unittest.TestCase):
    def test_shape_exact_entry_and_variable_grid(self):
        torch.manual_seed(7)
        model = PathGraphSpaceTimeOperator(GraphOperatorConfig(width=12, layers=2, condition_dim=3))
        initial = torch.randn(2, 2, 8, dtype=torch.float64)
        condition = torch.randn(2, 3, dtype=torch.float64)
        times = torch.tensor([0.0, 0.1, 0.35, 0.8, 1.0], dtype=torch.float64)
        positions = torch.tensor([0.0, 0.08, 0.31, 0.55, 0.72, 0.86, 0.95, 1.0], dtype=torch.float64)
        prediction = model(initial, condition, times=times, positions=positions)
        self.assertEqual(prediction.shape, (2, 2, 5, 8))
        torch.testing.assert_close(prediction[:, :, 0], initial, rtol=0, atol=0)
        self.assertGreater(model.parameter_report()["trainable"], 0)

    def test_condition_is_required_when_configured(self):
        model = PathGraphSpaceTimeOperator(GraphOperatorConfig(width=8, layers=1, condition_dim=2))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, 5, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
