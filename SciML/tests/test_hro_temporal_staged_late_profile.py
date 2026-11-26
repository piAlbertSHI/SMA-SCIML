import unittest

from examples.hro_spatial_ablation import _resolve_loss_settings
from examples.hro_temporal_staged_late_profile import STAGED_LIGHT_SCHEDULE, STAGED_SCHEDULE


class HROTemporalStagedLateProfileTests(unittest.TestCase):
    def test_schedule_switches_only_after_the_protected_phase(self):
        settings = {"loss_schedule": STAGED_SCHEDULE}
        first, first_phase = _resolve_loss_settings(settings, 47, 80)
        second, second_phase = _resolve_loss_settings(settings, 63, 80)
        self.assertEqual(first_phase, 0)
        self.assertEqual(second_phase, 1)
        self.assertEqual(first["late_time_weight"], 0.0)
        self.assertEqual(second["late_time_weight"], 0.15)
        self.assertEqual(STAGED_LIGHT_SCHEDULE[-1]["late_time_weight"], 0.10)


if __name__ == "__main__":
    unittest.main()
