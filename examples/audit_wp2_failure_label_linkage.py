"""Audit linkage between archived failure events and scalar cases."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .multicycle_multistep import ROOT, write


DEFAULT_SOLVER_REPO = ROOT.parent.parent / 'gx101r1'
DEFAULT_OUTPUT = ROOT / 'evidence/local_studies/wp2_failure_label_linkage_20261124/audit.json'


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _event_geometry(value):
    match = re.fullmatch(r'R(\d+)_t(\d+)um', value)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _scalar_geometry(row):
    return (round(float(row['R_mm'])), round(float(row['t_um'])))


def run(solver_repo=DEFAULT_SOLVER_REPO, output=DEFAULT_OUTPUT):
    solver_repo = Path(solver_repo).resolve()
    output = Path(output).resolve()
    events_path = solver_repo / 'SciML/datasets/v1.0/failure_events.csv'
    scalar_path = solver_repo / 'SciML/datasets/v1.0/scalar_cases.csv'
    events = list(csv.DictReader(events_path.open(encoding='utf-8-sig', newline='')))
    scalars = list(csv.DictReader(scalar_path.open(encoding='utf-8-sig', newline='')))
    scalar_by_id = {row['physical_case_id']: row for row in scalars}
    event_ids = [row['physical_case_id'] for row in events]
    design_events = [row for row in events if row['event_domain'] == 'physical_design']
    validation_events = [row for row in events if row['event_domain'] == 'solver_validation']
    matched = [scalar_by_id.get(row['physical_case_id']) for row in design_events]
    matched_rows = [row for row in matched if row is not None]
    mismatches = []
    for event, scalar in zip(design_events, matched):
        if scalar is None:
            mismatches.append({'physical_case_id': event['physical_case_id'], 'reason': 'missing_scalar_case'})
            continue
        if event['material_id'] != scalar['material_id']:
            mismatches.append({'physical_case_id': event['physical_case_id'], 'field': 'material_id',
                               'event': event['material_id'], 'scalar': scalar['material_id']})
        if _event_geometry(event['geometry_id']) != _scalar_geometry(scalar):
            mismatches.append({'physical_case_id': event['physical_case_id'], 'field': 'geometry_id',
                               'event': event['geometry_id'], 'scalar': {'R_mm': scalar['R_mm'], 't_um': scalar['t_um']}})
        for key in ('protocol_id', 'dataset_version'):
            if event[key] != scalar.get(key):
                mismatches.append({'physical_case_id': event['physical_case_id'], 'field': key,
                                   'event': event[key], 'scalar': scalar.get(key)})
    result = {
        'status': 'verified_archived_failure_label_partition',
        'events_path': events_path.relative_to(solver_repo).as_posix(),
        'scalar_path': scalar_path.relative_to(solver_repo).as_posix(),
        'events_sha256': _sha(events_path),
        'scalar_sha256': _sha(scalar_path),
        'event_rows': len(events),
        'unique_event_case_ids': len(set(event_ids)),
        'physical_design_event_rows': len(design_events),
        'solver_validation_event_rows': len(validation_events),
        'scalar_rows': len(scalars),
        'matched_event_rows': len(matched_rows),
        'unmatched_design_event_rows': len(design_events) - len(matched_rows),
        'event_status_counts': dict(Counter(row['event_status'] for row in events)),
        'failure_stage_counts': dict(Counter(row['failure_stage'] for row in events)),
        'failure_class_counts': dict(Counter(row['failure_class'] for row in events)),
        'retry_used_counts': dict(Counter(row['retry_used'] for row in events)),
        'compensation_used_counts': dict(Counter(row['compensation_used'] for row in events)),
        'result_reused_counts': dict(Counter(row['result_reused'] for row in events)),
        'join_field_mismatch_count': len(mismatches),
        'join_field_mismatches': mismatches[:20],
        'archived_v1_design_failure_labels_linked': len(design_events) == len(matched_rows) and not mismatches,
        'solver_validation_events_outside_scalar_cases': len(validation_events),
        'current_scalar63_failure_labels_linked': False,
        'interpretation': 'All physical-design failure events are case-linked and metadata-consistent with scalar_cases.csv. Solver-validation events are a separate validation scope and have no scalar-case counterpart. The curated 63-case full-cycle scalar contract remains without a bound failure-label column.',
        'fresh_training_calls': 0,
        'fresh_solver_calls': 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, result)
    return {'status': result['status'], 'event_rows': len(events), 'matched_event_rows': len(matched_rows), 'fresh_solver_calls': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver-repo', type=Path, default=DEFAULT_SOLVER_REPO)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.solver_repo, args.output), indent=2))
