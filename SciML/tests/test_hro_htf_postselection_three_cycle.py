import unittest

from examples.audit_hro_htf_postselection_three_cycle import _compare


class HtfPostselectionThreeCycleAuditTests(unittest.TestCase):
    def test_compare_reports_htf_candidate_change(self):
        base = {
            "state": {"c3s4": {"case_count": 2, "sma_K": {"mean": 1.0, "values": [1.0, 1.0]}}},
            "field": {"c3s4": {"case_count": 2, "htf_K": {"mean": 2.0, "values": [2.0, 2.0]}}},
        }
        candidate = {
            "state": {"c3s4": {"case_count": 2, "sma_K": {"mean": 0.9, "values": [0.9, 0.9]}}},
            "field": {"c3s4": {"case_count": 2, "htf_K": {"mean": 1.8, "values": [1.8, 1.8]}}},
        }
        aggregate = {
            "ordinary_continuation": {"all_test": base, "fixed_three_cycle": base},
            "selected_htf": {"all_test": candidate, "fixed_three_cycle": candidate},
        }
        comparison = _compare(aggregate)
        self.assertAlmostEqual(
            comparison["fixed_three_cycle"]["field"]["c3s4"]["htf_K"]["relative_change"],
            -0.1,
        )


if __name__ == "__main__":
    unittest.main()
