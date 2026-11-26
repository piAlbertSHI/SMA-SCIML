import unittest

from examples.hro_temporal_profile_ablation import CANDIDATES
from examples.hro_material_balanced_late_profile import CANDIDATES as MATERIAL_BALANCED_CANDIDATES


class HROTemporalProfileTests(unittest.TestCase):
    def test_protocol_contains_control_light_and_moderate_profiles(self):
        self.assertEqual(set(CANDIDATES), {
            'protected_state_control',
            'protected_state_late_light',
            'protected_state_late_moderate',
        })
        self.assertEqual(CANDIDATES['protected_state_control']['late_time_weight'], 0.0)
        self.assertEqual(CANDIDATES['protected_state_late_light']['late_time_weight'], 0.25)
        self.assertEqual(CANDIDATES['protected_state_late_moderate']['late_time_weight'], 0.5)

    def test_material_balanced_screen_declares_its_strict_reference(self):
        self.assertIn('protected_state_control', MATERIAL_BALANCED_CANDIDATES)
        self.assertEqual(
            MATERIAL_BALANCED_CANDIDATES['protected_state_control']['late_time_weight'],
            0.0,
        )

    def test_temporal_profile_runner_accepts_a_reduced_exploratory_seed_set(self):
        from examples.hro_temporal_profile_ablation import SEEDS

        self.assertEqual(tuple(SEEDS), (20261121, 20261122, 20261123))


if __name__ == '__main__':
    unittest.main()
