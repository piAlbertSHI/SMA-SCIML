import unittest

from examples.audit_wp2_hro_binding import SIGNATURE


class WP2HROBindingTests(unittest.TestCase):
    def test_signature_requires_material_and_design_parameters(self):
        self.assertIsNotNone(SIGNATURE.search('paper220_reca_002_r32_t160_p0993_v0944_t2p0_1c'))
        self.assertIsNone(SIGNATURE.search('unrelated_case'))


if __name__ == '__main__':
    unittest.main()
