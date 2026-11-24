import unittest

from SciML.evaluation.wp6_risk_gate import REQUIRED_EVIDENCE, assess_prediction


class WP6RiskGateTests(unittest.TestCase):
    def complete_evidence(self):
        return {name: True for name in REQUIRED_EVIDENCE}

    def test_incomplete_evidence_rejects_prediction(self):
        result = assess_prediction([0.2, 0.3], 0.5, {})
        self.assertEqual(result["verdict"], "reject")
        self.assertIn("required_evidence_missing", result["reasons"])
        self.assertEqual(set(result["missing_evidence"]), set(REQUIRED_EVIDENCE))

    def test_uncertainty_limit_is_enforced(self):
        result = assess_prediction([0.2, 0.6], 0.5, self.complete_evidence())
        self.assertEqual(result["verdict"], "reject")
        self.assertEqual(result["reasons"], ["uncertainty_exceeds_declared_limit"])

    def test_complete_evidence_and_limit_can_accept(self):
        result = assess_prediction([0.2, 0.3], 0.5, self.complete_evidence())
        self.assertEqual(result["verdict"], "accept")
        self.assertEqual(result["missing_evidence"], [])

    def test_nonfinite_uncertainty_rejects(self):
        result = assess_prediction([float("nan")], 0.5, self.complete_evidence())
        self.assertEqual(result["verdict"], "reject_invalid_uncertainty")


if __name__ == "__main__":
    unittest.main()
