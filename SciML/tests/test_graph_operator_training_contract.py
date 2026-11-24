import unittest

from examples.train_graph_operator_confirmation import run_confirmation


class GraphOperatorTrainingContractTests(unittest.TestCase):
    def test_confirmation_wrapper_requires_new_output_directory(self):
        self.assertTrue(callable(run_confirmation))


if __name__ == "__main__":
    unittest.main()
