"""Run real CPU tests/source AST checks and freeze a fresh R4 diagnostic plan."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
import xml.etree.ElementTree as ET
from shadow214 import canonical, require
from prepare214 import file_id


def inventory(root):
    rows = []
    for path in sorted(Path(root).rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.pyo'):
            data = path.read_bytes()
            rows.append({"path": path.relative_to(root).as_posix(), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return rows


class Result(unittest.TextTestResult):
    def startTest(self, test):
        self.started = time.monotonic(); super().startTest(test)
    def stopTest(self, test):
        if not hasattr(self, 'records'): self.records = []
        self.records.append({"test": test.id(), "seconds": time.monotonic() - self.started, "failed": any(t is test for t, _ in self.failures + self.errors)})
        super().stopTest(test)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--source-root', type=Path, required=True); p.add_argument('--model-config', type=Path, required=True); p.add_argument('--reference067', type=Path, required=True); p.add_argument('--original-plan152', type=Path, required=True); p.add_argument('--output-dir', type=Path, required=True); args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    before = inventory(args.source_root)
    local = Path(__file__).parent
    helper_before = inventory(local)
    os.environ['XM214_FROZEN_SOURCE'] = str(args.source_root)
    suite = unittest.defaultTestLoader.discover(str(local), pattern='test_*214.py')
    log = io.StringIO(); result = unittest.TextTestRunner(stream=log, verbosity=2, resultclass=Result).run(suite)
    (args.output_dir / 'CPU-tests214.log').write_text(log.getvalue(), encoding='utf-8')
    xml = ET.Element('testsuite', name='same_trajectory214_CPU', tests=str(result.testsRun), failures=str(len(result.failures)), errors=str(len(result.errors)), skipped=str(len(result.skipped)))
    for row in result.records:
        case = ET.SubElement(xml, 'testcase', name=row['test'], time=str(row['seconds']))
        if row['failed']: ET.SubElement(case, 'failure').text = row['test']
    ET.ElementTree(xml).write(args.output_dir / 'CPU-tests214.xml', encoding='utf-8', xml_declaration=True)
    require(result.wasSuccessful(), 'Actual CPU tests failed')
    require(file_id(args.reference067)['sha256'] == 'c3eede43c0d0132d7d8517122fccb363e3be296e49419922445b7e770fba5690', 'Pinned original full512 input source differs')
    reference = json.loads(args.reference067.read_text())
    rows = [{"rid": 'xm214-fresh-r4-001-row' + str(i), "input_row": i, "prompt_ids": reference['input_ids'][i], "input_source": file_id(args.reference067)} for i in range(4)]
    input_path = args.output_dir / 'R4-real-input-rows214.json'; input_path.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    command = [sys.executable, '-X', 'utf8', str(local / 'prepare214.py'), '--source-root', str(args.source_root), '--model-config', str(args.model_config), '--request-rows', str(input_path), '--original-plan152', str(args.original_plan152), '--original-plan152-sha256', 'b789ef4d069b25707dda95da45c0c093c1b807a84c6dc75611f45d044b323418', '--output-dir', str(args.output_dir / 'prepared-R4'), '--runtime-source-root', '/opt/mpu/ci-stage01/source', '--runtime-output-dir', '/results/results/same-trajectory214-R4-mixed001', '--runtime-tools-dir', '/results/tools/same-trajectory214-cpu001', '--numa-nodes', '0', '--port', '30020']
    built = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
    (args.output_dir / 'CPU-prepare214.log').write_text(built.stdout + built.stderr, encoding='utf-8')
    require(built.returncode == 0, 'Actual CPU prepare/AST API checks failed')
    after = inventory(args.source_root); helper_after = inventory(local)
    require(before == after and helper_before == helper_after, 'Frozen source or helper bytes changed during CPU tests')
    source_inventory = args.output_dir / 'source-noncache-inventory214.json'; source_inventory.write_text(json.dumps(before, indent=2) + '\n', encoding='utf-8')
    receipt = {"kind": 'source017_same_trajectory214_actual_Windows_CPU_receipt', "status": 'passed_actual_CPU_tests_source_AST_and_R4_preparation', "test_count": result.testsRun, "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped), "source_noncache_file_count": len(before), "source_and_helpers_before_after_exact": True, "source_inventory": file_id(source_inventory), "helper_files": helper_after, "XML": file_id(args.output_dir / 'CPU-tests214.xml'), "log": file_id(args.output_dir / 'CPU-tests214.log'), "R4_real_input_rows": file_id(input_path), "prepared_files": inventory(args.output_dir / 'prepared-R4'), "source_AST_scope": 'Unmodified reset/prefill/GQA shared score/selector AST with NumPy shim. API AST checks; no Torch/CUDA execution.', "Graph_scope": 'CPU fake capture COPY/add contract only; actual GPU Graph acquisition not validated', "GPU_executed": False, "full_model_greedy_proof": False, "performance_result": False, "capacity_result": False, "MPU_P2P_proof": False, "original_fixed_reference_gates_still_required": True}
    (args.output_dir / 'CPU-receipt214.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({"status": receipt['status'], "tests": result.testsRun, "source_files": len(before), "receipt": file_id(args.output_dir / 'CPU-receipt214.json')}))


if __name__ == '__main__': main()
