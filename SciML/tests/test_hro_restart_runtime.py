import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from SciML.evaluation.hro_restart_runtime import HIDDEN_WIDTH, STATE_WIDTH, HRORestartPayload


class HRORestartRuntimeTests(unittest.TestCase):
    def test_round_trip_preserves_explicit_and_hidden_state(self):
        state = torch.arange(2 * STATE_WIDTH, dtype=torch.float64).reshape(2, STATE_WIDTH)
        hidden = torch.arange(2 * HIDDEN_WIDTH, dtype=torch.float64).reshape(2, HIDDEN_WIDTH)
        payload = HRORestartPayload.from_tensors(state, hidden, cycle=1, next_stage=5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "restart.npz"
            payload.save(path)
            restored = HRORestartPayload.load(path)
        restored_state, restored_hidden = restored.to_tensors(dtype=torch.float64)
        torch.testing.assert_close(restored_state, state)
        torch.testing.assert_close(restored_hidden, hidden)
        self.assertEqual(restored.next_stage, 5)

    def test_shape_and_finiteness_are_required(self):
        with self.assertRaises(ValueError):
            HRORestartPayload(
                state=np.zeros((1, STATE_WIDTH - 1)),
                hidden=np.zeros((1, HIDDEN_WIDTH)),
                cycle=1,
                next_stage=5,
            ).validate()
        with self.assertRaises(ValueError):
            HRORestartPayload(
                state=np.zeros((1, STATE_WIDTH)),
                hidden=np.full((1, HIDDEN_WIDTH), np.nan),
                cycle=1,
                next_stage=5,
            ).validate()


if __name__ == "__main__":
    unittest.main()
