import unittest

from examples.hro_recas_stage4_field_weight_screen import CANDIDATES


class HRORecASStage4FieldWeightTests(unittest.TestCase):
    def test_only_recas_stage4_field_weight_changes(self):
        self.assertTrue(all(candidate.get('decoder_fluid_head') for candidate in CANDIDATES.values()))
        self.assertNotIn('material_field_stage_weights', CANDIDATES['protected_state_control'])
        self.assertEqual(CANDIDATES['recAS_stage4_field_light']['material_field_stage_weights']['recA'], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(CANDIDATES['recAS_stage4_field_light']['material_field_stage_weights']['recAS'], [1.0, 1.0, 1.0, 1.5])
        self.assertEqual(CANDIDATES['recAS_stage4_field_moderate']['material_field_stage_weights']['recAS'], [1.0, 1.0, 1.0, 2.0])


if __name__ == '__main__':
    unittest.main()
