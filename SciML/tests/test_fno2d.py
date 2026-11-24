import unittest

import torch

from SciML.models.operators.fno2d import FNO2DConfig, SpaceTimeFNO2d


class FNO2DTests(unittest.TestCase):
    def test_shape_and_exact_entry(self):
        torch.manual_seed(4)
        model = SpaceTimeFNO2d(FNO2DConfig(width=8, modes_time=3, modes_space=4, layers=2, condition_dim=3))
        initial = torch.randn(2, 2, 9, dtype=torch.float64)
        condition = torch.randn(2, 3, dtype=torch.float64)
        times = torch.linspace(0, 1, 7, dtype=torch.float64)
        positions = torch.linspace(0, 1, 9, dtype=torch.float64)
        prediction = model(initial, condition, times=times, positions=positions)
        self.assertEqual(prediction.shape, (2, 2, 7, 9))
        torch.testing.assert_close(prediction[:, :, 0], initial, rtol=0, atol=0)
        self.assertGreater(model.parameter_report()["trainable"], 0)

    def test_nonuniform_grid_is_rejected(self):
        model = SpaceTimeFNO2d(FNO2DConfig(width=8, modes_time=3, modes_space=4, layers=1, condition_dim=0))
        initial = torch.zeros(1, 2, 5, dtype=torch.float64)
        with self.assertRaises(ValueError):
            model(initial, times=torch.tensor([0.0, 0.2, 0.7, 1.0], dtype=torch.float64),
                  positions=torch.linspace(0, 1, 5, dtype=torch.float64))

    def test_condition_is_required_when_configured(self):
        model = SpaceTimeFNO2d(FNO2DConfig(width=8, modes_time=3, modes_space=4, layers=1, condition_dim=2))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, 5, dtype=torch.float64))
