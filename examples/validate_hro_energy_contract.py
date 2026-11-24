"""Validate the declared HRO energy contract without claiming closure."""
import argparse
import json
from pathlib import Path

from .multicycle_multistep import ROOT


DEFAULT = ROOT / 'evidence/local_studies/hro_energy_boundary_20261123/contract_schema.json'


def run(path=DEFAULT):
    path = Path(path)
    schema = json.loads(path.read_text())
    required = schema['required_fields']
    missing = [row['name'] for row in required if row['status'] != 'available']
    if not missing:
        raise ValueError('Energy contract unexpectedly reports no missing fields')
    if schema['independent_closure_established']:
        raise ValueError('Independent closure cannot be true while fields are missing')
    if schema['autonomous_field_to_COP_claim']:
        raise ValueError('Autonomous field-to-COP claim cannot be true while closure is open')
    return {
        'status': 'verified_energy_contract_open',
        'required_field_count': len(required),
        'missing_field_count': len(missing),
        'independent_closure_established': False,
        'autonomous_field_to_COP_claim': False,
        'fresh_solver_calls': 0,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schema', type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(run(args.schema), indent=2))
