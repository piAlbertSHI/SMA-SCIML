import unittest
from pathlib import Path

import numpy as np
import torch

from SciML.models.v12.learning_historical_rollout import HistoricalModel
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig


class MaterialStage4ResidualTests(unittest.TestCase):
    def test_head_requires_material_features_and_is_zero_at_initialization(self):
        root = Path(__file__).resolve().parents[2]
        base = HistoricalModel.load(root / 'checkpoints/historical-rollout-r1/s20260910/model.pt')
        with np.load(root / 'data/historical12_state.npz', allow_pickle=False) as arrays:
            case = int(np.flatnonzero(arrays['split'] == 'train')[0])
            state_rows = arrays['before'][arrays['case_index'] == case]
            initial = torch.tensor(arrays['initial'][case:case + 1])
            control = torch.tensor(arrays['control'][case:case + 1])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            model = HierarchicalStateOperator(
                base,
                OperatorConfig(
                    width=32,
                    attention_heads=4,
                    latent_tokens=4,
                    attention_layers=1,
                    memory_size=48,
                    query_chunk=7,
                    material_stage4_residual_head=True,
                ),
            )
        model.eval()
        with self.assertRaises(ValueError):
            model.step(torch.tensor(state_rows[3:4]), control, 4)
        rec_a = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        rec_as = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        with torch.no_grad():
            out_a = model.step(torch.tensor(state_rows[3:4]), control, 4, material_features=rec_a)
            out_as = model.step(torch.tensor(state_rows[3:4]), control, 4, material_features=rec_as)
        torch.testing.assert_close(out_a['state'], out_as['state'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
