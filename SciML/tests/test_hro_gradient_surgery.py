import unittest

import torch

from SciML.models.v13.gradient_surgery import (
    project_auxiliary_against_protected_gradients,
    project_conflicting_auxiliary_gradient,
)


class GradientSurgeryTests(unittest.TestCase):
    def test_conflicting_auxiliary_component_is_projected(self):
        base = (torch.tensor([1.0, 0.0], dtype=torch.float64),)
        auxiliary = (torch.tensor([-2.0, 1.0], dtype=torch.float64),)

        combined, report = project_conflicting_auxiliary_gradient(base, auxiliary, 0.5)

        torch.testing.assert_close(combined[0], torch.tensor([1.0, 0.5], dtype=torch.float64))
        self.assertTrue(report["projected"])
        self.assertAlmostEqual(report["base_projected_cosine"], 0.0, places=12)
        self.assertAlmostEqual(float(torch.dot(base[0], combined[0])), 1.0, places=12)

    def test_aligned_auxiliary_gradient_is_left_unchanged(self):
        base = (torch.tensor([1.0, 2.0], dtype=torch.float64),)
        auxiliary = (torch.tensor([2.0, 4.0], dtype=torch.float64),)

        combined, report = project_conflicting_auxiliary_gradient(base, auxiliary, 0.25)

        torch.testing.assert_close(combined[0], torch.tensor([1.5, 3.0], dtype=torch.float64))
        self.assertFalse(report["projected"])
        self.assertAlmostEqual(report["base_auxiliary_cosine"], 1.0)

    def test_unused_parameters_and_zero_base_gradient_are_supported(self):
        base = (torch.zeros(2, dtype=torch.float64), None, None)
        auxiliary = (torch.tensor([1.0, -1.0], dtype=torch.float64),
                     torch.tensor([2.0], dtype=torch.float64), None)

        combined, report = project_conflicting_auxiliary_gradient(base, auxiliary, 0.1)

        torch.testing.assert_close(combined[0], torch.tensor([0.1, -0.1], dtype=torch.float64))
        torch.testing.assert_close(combined[1], torch.tensor([0.2], dtype=torch.float64))
        self.assertIsNone(combined[2])
        self.assertFalse(report["projected"])

    def test_invalid_gradient_pairs_and_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            project_conflicting_auxiliary_gradient((torch.ones(2),), (torch.ones(3),), 1.0)
        with self.assertRaises(ValueError):
            project_conflicting_auxiliary_gradient((torch.ones(2),), (torch.ones(2),), -0.1)
        with self.assertRaises(ValueError):
            project_conflicting_auxiliary_gradient((torch.tensor([float("nan")]),), (None,), 1.0)

    def test_multiple_protected_gradients_are_satisfied_together(self):
        base = (torch.tensor([1.0, 0.0], dtype=torch.float64),)
        entry = (torch.tensor([0.0, 1.0], dtype=torch.float64),)
        auxiliary = (torch.tensor([-2.0, -3.0], dtype=torch.float64),)

        combined, report = project_auxiliary_against_protected_gradients(
            (base, entry), auxiliary, 0.5,
        )

        torch.testing.assert_close(combined[0], torch.tensor([1.0, 0.0], dtype=torch.float64))
        self.assertEqual(report["active_constraint_count"], 2)
        self.assertTrue(all(value >= -1e-12 for value in report["protected_dot_products_after"]))

    def test_multiple_protected_gradients_keep_aligned_auxiliary(self):
        base = (torch.tensor([1.0, 0.0], dtype=torch.float64),)
        entry = (torch.tensor([0.0, 1.0], dtype=torch.float64),)
        auxiliary = (torch.tensor([2.0, 3.0], dtype=torch.float64),)

        combined, report = project_auxiliary_against_protected_gradients(
            (base, entry), auxiliary, 0.5,
        )

        torch.testing.assert_close(combined[0], torch.tensor([2.0, 1.5], dtype=torch.float64))
        self.assertEqual(report["active_constraint_count"], 0)

    def test_multiple_protected_gradients_support_unused_parameters(self):
        base = (torch.tensor([1.0, 0.0], dtype=torch.float64), None)
        entry = (torch.tensor([0.0, 1.0], dtype=torch.float64), None)
        auxiliary = (torch.tensor([-1.0, -1.0], dtype=torch.float64), None)

        combined, report = project_auxiliary_against_protected_gradients(
            (base, entry), auxiliary, 0.1,
        )

        torch.testing.assert_close(combined[0], torch.tensor([1.0, 0.0], dtype=torch.float64))
        self.assertIsNone(combined[1])
        self.assertEqual(report["active_constraint_count"], 2)


if __name__ == "__main__":
    unittest.main()
