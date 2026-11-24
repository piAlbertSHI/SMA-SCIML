import unittest

from examples.validate_hro_energy_contract import run


class HROEnergyContractTests(unittest.TestCase):
    def test_contract_remains_open_until_required_fields_exist(self):
        result = run()
        self.assertEqual(result['status'], 'verified_energy_contract_open')
        self.assertGreater(result['missing_field_count'], 0)
        self.assertFalse(result['independent_closure_established'])


if __name__ == '__main__':
    unittest.main()
