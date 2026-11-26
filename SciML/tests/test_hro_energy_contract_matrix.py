import unittest

from examples.verify_hro_energy_contract_matrix import EXPECTED_OPEN_FIELDS, REQUIRED_FIELDS


class HROEnergyContractMatrixTests(unittest.TestCase):
    def test_contract_declares_required_fields_and_open_semantics(self):
        self.assertEqual(len(REQUIRED_FIELDS), 13)
        self.assertTrue(EXPECTED_OPEN_FIELDS.issubset(set(REQUIRED_FIELDS)))


if __name__ == '__main__':
    unittest.main()
