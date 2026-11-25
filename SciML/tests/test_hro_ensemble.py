import unittest

import torch

from SciML.models.v12.learning_historical_rollout import HistoricalModel
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig
from SciML.models.v13.hro_ensemble import HROEnsemble


class HROEnsembleTests(unittest.TestCase):
    def test_mean_and_member_dispersion_are_returned(self):
        base = HistoricalModel.load(
            "checkpoints/historical-rollout-r1/s20260910/model.pt"
        )
        config = OperatorConfig(
            width=16,
            attention_heads=4,
            latent_tokens=2,
            attention_layers=1,
            memory_size=24,
            query_chunk=5,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            first = HierarchicalStateOperator(base, config)
            torch.manual_seed(37)
            second = HierarchicalStateOperator(base, config)
        ensemble = HROEnsemble([first, second])
        initial = torch.zeros(1, 515, dtype=torch.float64)
        control = torch.zeros(1, 9, dtype=torch.float64)
        result = ensemble(initial, control, 1)
        self.assertEqual(result["member_count"], 2)
        self.assertEqual(tuple(result["states"].shape), (1, 4, 515))
        self.assertEqual(tuple(result["states_std"].shape), (1, 4, 515))
        self.assertTrue(torch.isfinite(result["states"]).all())
        self.assertTrue(torch.isfinite(result["states_std"]).all())

    def test_requires_matching_member_contracts(self):
        with self.assertRaises(ValueError):
            HROEnsemble([])


if __name__ == "__main__":
    unittest.main()
