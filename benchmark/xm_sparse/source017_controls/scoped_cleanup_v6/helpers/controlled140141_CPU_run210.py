"""Actual no-GPU CPU arithmetic/schema/custody test runner for140/141."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True


def identity(path):
    value = Path(path).read_bytes()
    return {"path": str(path), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.freeze.parent
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    before = {name: identity(root / name) for name in freeze["files"]}
    if any(before[name][key] != expected[key] for name, expected in freeze["files"].items() for key in ("bytes", "sha256")):
        raise ValueError("Frozen140/141 CPU import closure changed")
    args.output.mkdir(parents=True, exist_ok=True)
    xml = args.output / "tests.xml"
    if xml.exists():
        raise ValueError("Fresh CPU210 output required")
    os.environ["XM_CPU_TMPDIR"] = str(args.output / "tmp")
    sys.path.insert(0, str(root / "helpers"))
    import pytest
    code = pytest.main([str(root / "helpers/test_controlled_pressure_review140141.py"), "-q", "-p", "no:cacheprovider", "--junitxml=" + str(xml)])
    after = {name: identity(root / name) for name in freeze["files"]}
    cases = list(ET.parse(xml).getroot().iter("testcase"))
    names = [row.get("name") for row in cases]
    passed = code == 0 and before == after and names == freeze["expected_test_names"] and len(cases) == freeze["expected_test_methods"] == 44 and not any(list(row.iter(tag)) for row in cases for tag in ("error", "failure", "skipped"))
    result = {"kind": "source017_controlled140141_actual_CPU210_v1", "status": "passed_CPU_only" if passed else "failed_CPU_only", "expected_freeze": identity(args.freeze), "test_methods": len(cases), "test_names": names, "exitcode": int(code), "source_before": before, "source_after": after, "actual_XML": identity(xml), "GPU_execution": False, "model_execution": False, "new_pressure_execution": False, "original_source_or_old_raw_modified": False, "formal_controlled_positive_fixture": False, "scope": "Only44 CPU arithmetic, explicit byte custody, prepared-plan schema and fail-closed tests. No real controlled GPU/model/P2P/capacity/performance acceptance; final140 positive replay awaits actual fresh190 raw."}
    with (args.output / "CPU-run210.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps({"passed": passed, "result": identity(args.output / "CPU-run210.json")}))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
