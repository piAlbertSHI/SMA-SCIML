import unittest

from SciML.evaluation.failure_label_contract import (
    FailureLabelContractError,
    audit_binding,
    build_failure_index,
)


class FailureLabelContractTests(unittest.TestCase):
    def test_missing_rows_remain_unbound(self):
        result = audit_binding(["a", "b"], {})
        self.assertEqual(result["bound_count"], 0)
        self.assertEqual(result["unbound_count"], 2)
        self.assertTrue(result["missing_labels_are_not_pass_labels"])

    def test_scope_filter_preserves_other_scopes(self):
        index = build_failure_index(
            [
                {"case_id": "a", "scope": "physical_design", "status": "failed"},
                {"case_id": "b", "scope": "solver_validation", "status": "failed"},
            ],
            scope="physical_design",
        )
        self.assertEqual(list(index), ["a"])

    def test_conflicting_duplicate_is_rejected(self):
        with self.assertRaises(FailureLabelContractError):
            build_failure_index(
                [
                    {"case_id": "a", "scope": "physical_design", "status": "failed"},
                    {"case_id": "a", "scope": "physical_design", "status": "passed"},
                ]
            )

    def test_duplicate_scalar_ids_are_rejected(self):
        with self.assertRaises(FailureLabelContractError):
            audit_binding(["a", "a"], {})


if __name__ == "__main__":
    unittest.main()
