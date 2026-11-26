import unittest

from examples.hro_htf4_state_weight_screen import CANDIDATES


class HROHTF4StateWeightTests(unittest.TestCase):
    def test_screen_keeps_selected_fluid_decoder_and_changes_only_htf4_weight(self):
        self.assertTrue(all(candidate.get('decoder_fluid_head') for candidate in CANDIDATES.values()))
        self.assertEqual(CANDIDATES['protected_state_control']['state_block_weights'][2], 1.0)
        self.assertEqual(CANDIDATES['fluid_htf4_state_light']['state_block_weights'][2], 3.0)
        self.assertEqual(CANDIDATES['fluid_htf4_state_moderate']['state_block_weights'][2], 3.5)


if __name__ == '__main__':
    unittest.main()
