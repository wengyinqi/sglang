"""Actual CPU-only 69 observer/contract guards with full file pre/post custody."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True


def identity(path):
    raw = Path(path).read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.freeze.parent
    freeze = json.loads(args.freeze.read_text(encoding='utf-8'))
    before = {name: identity(root / name) for name in freeze['files']}
    if any(before[name][key] != row[key] for name, row in freeze['files'].items() for key in ('bytes', 'sha256')):
        raise ValueError('Final CPU165 closure changed')
    sys.path.insert(0, str(root / 'helpers'))
    import pytest
    args.output.mkdir(parents=True, exist_ok=True)
    xml = args.output / 'tests.xml'
    if xml.exists():
        raise ValueError('CPU165 XML already exists')
    exitcode = pytest.main([str(root / 'helpers/test_staging_observer154.py'), str(root / 'helpers/test_barrier_samecap_diagnostic158.py'), str(root / 'helpers/test_controlled_samecap192.py'), '-q', '-p', 'no:cacheprovider', '--junitxml=' + str(xml)])
    after = {name: identity(root / name) for name in freeze['files']}
    cases = list(ET.parse(xml).getroot().iter('testcase'))
    names = [case.get('name') for case in cases]
    passed = exitcode == 0 and before == after and names == freeze['expected_test_names'] and len(cases) == freeze['expected_test_methods'] == 162 and not any(list(case.iter(tag)) for case in cases for tag in ('error', 'failure', 'skipped'))
    result = {'kind': 'source017_controlled_samecap_actual_CPU197_v1', 'status': 'passed_CPU_only' if passed else 'failed_CPU_only', 'expected_freeze': identity(args.freeze), 'test_methods': len(cases), 'test_names': names, 'exitcode': int(exitcode), 'source_before': before, 'source_after': after, 'actual_XML': identity(xml), 'GPU_execution': False, 'model_execution': False, 'new_pressure_execution': False, 'original_source_or_old_raw_modified': False, 'scope': 'Actual161 synthetic controlled admission, exact authorization, old gates, fail-stop, plus original69 observer/singlepoint guards; CPU synthetic fixture only. No real staging, numerical model, DMA, GPU, capacity or performance result.'}
    with (args.output / 'CPU-tests197.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': passed, 'result': identity(args.output / 'CPU-tests197.json')}))
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
