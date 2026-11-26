import unittest

from examples.verify_wp6_acceptance_matrix import SOURCES


class WP6AcceptanceMatrixTests(unittest.TestCase):
    def test_matrix_tracks_all_current_wp6_sources(self):
        self.assertEqual(set(SOURCES), {
            'conservative_acceptance',
            'ensemble_uncertainty',
            'valid_only_conformal',
            'hro_conformal',
        })


if __name__ == '__main__':
    unittest.main()
