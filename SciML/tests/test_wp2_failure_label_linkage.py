import unittest

from examples.audit_wp2_failure_label_linkage import DEFAULT_SOLVER_REPO


class WP2FailureLabelLinkageTests(unittest.TestCase):
    def test_adjacent_solver_repo_is_declared(self):
        self.assertTrue(str(DEFAULT_SOLVER_REPO).endswith('gx101r1'))


if __name__ == '__main__':
    unittest.main()
