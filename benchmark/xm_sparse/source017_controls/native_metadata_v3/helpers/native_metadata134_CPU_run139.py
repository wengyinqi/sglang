"""Real unittest result and byte witnesses; CPU-only, no server/client launch."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import unittest
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True


def identity(path):
    path = Path(path)
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


class Result(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.records = []
        self.started = {}
    def startTest(self, test):
        self.started[test.id()] = time.monotonic()
        super().startTest(test)
    def addSuccess(self, test):
        self.records.append({"id": test.id(), "status": "passed", "seconds": time.monotonic() - self.started[test.id()]})
        super().addSuccess(test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parent.parent
    source_before = {name: identity(root / "helpers" / name) for name in freeze["tools"]}
    if any(source_before[n][k] != row[k] for n, row in freeze["tools"].items() for k in ("bytes", "sha256")):
        raise ValueError("Exact138 source freeze mismatch")
    raw_root = Path(os.environ.get("XM_FAILED126_ROOT", str(root / "sampling-pressure115-failure130-custody001/raw")))
    fixtures_before = {row["relative_path"]: identity(raw_root / row["relative_path"]) for row in freeze["fixtures"]}
    if any(fixtures_before[r["relative_path"]][k] != r[k] for r in freeze["fixtures"] for k in ("bytes", "sha256")):
        raise ValueError("Originalfailed126 fixtures changed")
    sys.path.insert(0, str(root / "helpers"))
    module = importlib.import_module("test_pressure_native_metadata134")
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(suite)
    source_after = {name: identity(root / "helpers" / name) for name in freeze["tools"]}
    fixtures_after = {row["relative_path"]: identity(raw_root / row["relative_path"]) for row in freeze["fixtures"]}
    names = [record["id"].split(".")[-1] for record in result.records]
    passed = result.wasSuccessful() and names == freeze["expected_test_names"] and result.testsRun == freeze["expected_test_methods"] == 28 and source_before == source_after and fixtures_before == fixtures_after
    xml = ET.Element("testsuites")
    parent = ET.SubElement(xml, "testsuite", name="native_metadata134_CPU", tests=str(result.testsRun), failures=str(len(result.failures)), errors=str(len(result.errors)), skipped=str(len(result.skipped)))
    for record in result.records:
        ET.SubElement(parent, "testcase", name=record["id"].split(".")[-1], classname="test_pressure_native_metadata134.NativeMetadata134Tests", time=str(record["seconds"]))
    for test, error in [*result.failures, *result.errors]:
        case = ET.SubElement(parent, "testcase", name=test.id())
        ET.SubElement(case, "failure").text = error
    with (args.output / "tests.xml").open("xb") as stream:
        stream.write(ET.tostring(xml, encoding="utf-8", xml_declaration=True))
    record = {
        "kind": "native_metadata134_actual_CPU_admission139_v1",
        "status": "passed_CPU_only" if passed else "failed_CPU_only",
        "expected_freeze": identity(args.freeze), "test_methods": result.testsRun, "test_names": names,
        "source_before": source_before, "source_after": source_after,
        "fixture_before": fixtures_before, "fixture_after": fixtures_after,
        "actual_XML": identity(args.output / "tests.xml"),
        "GPU_execution": False, "model_execution": False, "new_pressure_execution": False,
        "originalfailed126_numeric_reference_mismatch_preserved": True,
        "scope": "CPU actual source and originalfailed126 raw replay; sole explicit request_rate Infinity allowed, originalnative11 and all14 full512 SSE/clock revalidated, originalfixedB reference still rejected. No formal pressure/model/GPU/capacity/performance result.",
    }
    write(args.output / "CPU-tests139.json", record)
    print(json.dumps({"passed": passed, "result": identity(args.output / "CPU-tests139.json")}))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
