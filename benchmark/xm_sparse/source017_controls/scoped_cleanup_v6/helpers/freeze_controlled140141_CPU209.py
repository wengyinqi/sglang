"""Fresh140/141 CPU import closure freeze; never writes source or old raw."""
import ast
import hashlib
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

E = Path(__file__).resolve().parent.parent
H = E / "helpers"


def identity(path):
    data = Path(path).read_bytes()
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    pending = ["source017_native_metadata_pressure_review140.py", "source017_native_metadata_pressure_request_builder141.py", "test_controlled_pressure_review140141.py", "controlled140141_CPU_run210.py", "controlled140141_CPU_host211.py", Path(__file__).name]
    selected = set()
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        path = H / name
        if not path.is_file():
            raise ValueError("Missing140/141 import closure: " + name)
        selected.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            imports = [item.name.split(".")[0] for item in node.names] if isinstance(node, ast.Import) else [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module else []
            pending.extend(item + ".py" for item in imports if (H / (item + ".py")).is_file())
    files = {"helpers/" + name: identity(H / name) for name in sorted(selected)}
    files["helpers/controlled140141-fixtures/prepared190-plan-only.json"] = identity(H / "controlled140141-fixtures/prepared190-plan-only.json")
    xml = E / "controlled140141-Windows-CPU209.xml"
    cases = list(ET.parse(xml).getroot().iter("testcase"))
    if len(cases) != 44 or any(list(row.iter(tag)) for row in cases for tag in ("failure", "error", "skipped")):
        raise ValueError("Actual Windows44 complete XML required")
    freeze = {"kind": "source017_controlled140141_CPU_import_freeze209_v1", "files": files, "tools": files, "expected_test_methods": 44, "expected_test_names": [row.get("name") for row in cases], "Windows_actual_XML": identity(xml), "GPU_execution": False, "model_execution": False, "new_pressure_execution": False, "formal_controlled_positive_fixture": False, "old_raw_or_source_modified": False, "scope": "Independent reader140/builder141 import closure, arithmetic and explicit custody/fail-closed CPU tests only. Native134/135 and producer190 retain their own prior actual CPU evidence. No model, GPU, capacity or performance proof."}
    path = E / "controlled140141-CPU-freeze209.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(freeze, stream, indent=2, allow_nan=False); stream.write("\n")
    archive = E / "controlled140141-CPU-input209.tar.gz"
    with tarfile.open(archive, "x:gz") as package:
        for relative in sorted(files):
            package.add(E / relative, arcname=relative, recursive=False)
        package.add(path, arcname=path.name, recursive=False)
    print(json.dumps({"freeze": identity(path), "archive": identity(archive), "files": len(files), "tests": 44}, indent=2))


if __name__ == "__main__":
    main()
