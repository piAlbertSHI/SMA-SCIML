import unittest

from examples.audit_hro_radial_composite_preflight import _stable_preflight
from examples.hro_radial_composite_screen import (
    AUXILIARY_OBJECTIVES,
    CANDIDATES,
    RADIAL_WINDOW,
    preflight,
)


class HroRadialCompositeScreenTests(unittest.TestCase):
    def test_screen_has_matched_control_and_two_strengths(self):
        self.assertEqual(
            CANDIDATES,
            {
                "radial_continuation_control": 0.0,
                "radial_projection_005": 0.05,
                "radial_projection_010": 0.10,
            },
        )

    def test_terminal_sma_objective_is_radially_windowed(self):
        self.assertEqual(RADIAL_WINDOW, (0.25, 0.80))
        self.assertEqual(AUXILIARY_OBJECTIVES[0]["channel"], 1)
        self.assertEqual(AUXILIARY_OBJECTIVES[1]["channel"], 0)
        self.assertEqual(AUXILIARY_OBJECTIVES[1]["position_window"], [0.25, 0.80])

    def test_preflight_validates_registered_source_bundle(self):
        result = preflight()
        self.assertEqual(result["status"], "passed_hro_radial_composite_preflight")
        self.assertEqual(result["fit_case_count"], 6)
        self.assertEqual(result["validation_case_count"], 2)
        self.assertEqual(result["source_checkpoint_count"], 3)
        self.assertIn("source_code_hashes", result)
        self.assertIn("source_code_refresh_required", result)
        self.assertEqual(result["fresh_solver_calls"], 0)

    def test_persisted_preflight_ignores_later_output_creation(self):
        captured = preflight()
        later = dict(captured)
        later["output_exists"] = not captured["output_exists"]
        self.assertEqual(_stable_preflight(captured), _stable_preflight(later))


if __name__ == "__main__":
    unittest.main()
