import unittest

from examples.audit_hro_composite_terminal_profile import _cycle_bounds


class HROTerminalProfileTests(unittest.TestCase):
    def test_first_cycle_has_four_states_and_later_cycles_have_five(self):
        self.assertEqual(_cycle_bounds(1), (0, 3))
        self.assertEqual(_cycle_bounds(2), (4, 8))
        self.assertEqual(_cycle_bounds(6), (24, 28))
        self.assertEqual(_cycle_bounds(12), (54, 58))

    def test_cycle_numbers_start_at_one(self):
        with self.assertRaises(ValueError):
            _cycle_bounds(0)


if __name__ == "__main__":
    unittest.main()
