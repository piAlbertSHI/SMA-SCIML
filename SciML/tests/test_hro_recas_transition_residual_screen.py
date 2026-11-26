import unittest

from examples.hro_recas_transition_residual_screen import CANDIDATES


class HRORecASTransitionResidualTests(unittest.TestCase):
    def test_screen_declares_zero_initialized_material_transition_head(self):
        self.assertFalse(CANDIDATES['protected_state_control'].get('material_stage4_residual_head', False))
        self.assertTrue(CANDIDATES['recAS_transition_residual_light']['material_stage4_residual_head'])
        self.assertEqual(CANDIDATES['recAS_transition_residual_light']['material_stage4_residual_scale'], 0.10)
        self.assertEqual(CANDIDATES['recAS_transition_residual_moderate']['material_stage4_residual_scale'], 0.25)
        self.assertEqual(CANDIDATES['recAS_transition_residual_light']['material_stage4_gate_index'], 1)


if __name__ == '__main__':
    unittest.main()
