import unittest

import torch

from examples.audit_hro_late_sma_gradient_conflict import _cosine


class GradientConflictAuditTests(unittest.TestCase):
    def test_cosine_detects_aligned_orthogonal_and_opposed_gradients(self):
        reference = torch.tensor([1.0, 2.0], dtype=torch.float64)
        aligned = _cosine(reference, torch.tensor([2.0, 4.0], dtype=torch.float64))
        orthogonal = _cosine(reference, torch.tensor([2.0, -1.0], dtype=torch.float64))
        opposed = _cosine(reference, torch.tensor([-1.0, -2.0], dtype=torch.float64))
        self.assertAlmostEqual(aligned["cosine"], 1.0)
        self.assertAlmostEqual(orthogonal["cosine"], 0.0)
        self.assertAlmostEqual(opposed["cosine"], -1.0)

    def test_cosine_marks_zero_gradient_as_undefined(self):
        metrics = _cosine(torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
        self.assertIsNone(metrics["cosine"])
        self.assertIsNone(metrics["right_to_left_norm_ratio"])
        self.assertEqual(metrics["right_l2"], torch.sqrt(torch.tensor(3.0, dtype=torch.float64)).item())

    def test_cosine_rejects_different_parameter_dimensions(self):
        with self.assertRaises(ValueError):
            _cosine(torch.ones(2), torch.ones(3))


if __name__ == "__main__":
    unittest.main()
