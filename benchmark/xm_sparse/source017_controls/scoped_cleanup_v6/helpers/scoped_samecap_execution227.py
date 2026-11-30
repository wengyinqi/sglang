"""Fresh externally authorized native190 campaign using cleanup215 only.

Source017, original190/191/043 and all prior raw remain unchanged. The only
runtime substitution is the exact frozen owned teardown implementation.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def identity(path):
    path = Path(path)
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def verify(row):
    actual = identity(row["path"])
    require(all(actual[key] == row[key] for key in ("bytes", "sha256")), "Frozen cleanup dependency changed: " + row["path"])
    return actual


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def teardown_proxy(original_loader, old043_path, successor, binding_path):
    def dispatch(path, name):
        if Path(path).resolve() != Path(old043_path).resolve():
            return original_loader(path, name)
        def stopped(*args, **kwargs):
            require("cache_binding_path" not in kwargs, "Caller may not replace frozen file binding")
            return successor.stop_and_wait_owned(*args, cache_binding_path=binding_path, **kwargs)
        return SimpleNamespace(**{key: getattr(successor, key) for key in dir(successor) if not key.startswith("__") and key != "stop_and_wait_owned"}, stop_and_wait_owned=stopped)
    return dispatch


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    require("--" in argv, "Explicit native-argv boundary required")
    cut = argv.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoped-cleanup-plan", required=True)
    meta = parser.parse_args(argv[:cut])
    native_argv = argv[cut + 1:]
    plan = read(meta.scoped_cleanup_plan)
    require(plan["kind"] == "scoped_cleanup215_controlled_samecap_ninepoint_plan230_v1" and plan["status"] == "prepared_pending_fresh_exact_root_GPU_authorization", "Unreviewed scoped plan kind/status")
    require(native_argv == plan["exact_native_argv"] and len(plan["points"]) == 9, "Exact native9 argv/plan differs")
    auth_path = native_argv[native_argv.index("--root-authorization") + 1]
    require(auth_path == plan["future_authorization_path"] and Path(auth_path).is_file(), "Fresh scoped root authorization required; never reuse190")
    auth = read(auth_path)
    require(auth.get("scoped_cleanup_plan") == identity(meta.scoped_cleanup_plan) and auth.get("executing_wrapper227") == identity(__file__) and auth.get("cleanup_dependencies") == plan["cleanup_dependencies"] and auth.get("exact_external_argv_sha256") == plan["exact_external_argv_sha256"], "Root authorization does not bind exact227 cleanup plan/argv/dependencies")
    require(auth.get("gpu_execution_allowed") is True and auth.get("stop_on_failure") is True and auth.get("accept_without_final_independent_raw_review") is False, "Only exact stop-on-first-failure collection allowed")
    for row in plan["cleanup_dependencies"].values():
        verify(row)
    verify(plan["native_plan"])
    verify(plan["native_runner190"])
    verify(plan["native_contract191"])
    for row in plan["native_import_closure"].values():
        verify(row)
    require(identity(__file__)["sha256"] == plan["executing_wrapper227"]["sha256"], "Wrapper source changed")
    binding_path = plan["cleanup_dependencies"]["model_FD_binding"]["path"]
    binding = read(binding_path)
    require(binding["expected_weights"] == len(binding["files"]) == 16 and binding["model_root"] == "/models/qwen", "Only frozen16 Qwen weight files may be advised")
    helper_dir = Path(plan["cleanup_dependencies"]["worker214"]["path"]).parent
    sys.path.insert(0, str(helper_dir))
    import scoped_model_cache_reclaimer214 as cache
    require(identity(cache.__file__)["sha256"] == plan["cleanup_dependencies"]["worker214"]["sha256"], "Imported worker214 differs")
    # Read-only initial FD verification; the worker repeats this at every advice.
    for row in binding["files"]:
        path = Path(row["path"])
        require(path.parent == Path("/models/qwen") and path.resolve(strict=True) == path and not path.is_symlink(), "Frozen weight path changed")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            require(cache.fstat_identity(os.fstat(descriptor)) == row["actual_FD_identity"], "Mounted model FD differs from prepared identity")
        finally:
            os.close(descriptor)
    native_path = plan["native_runner190"]["path"]
    sys.path.insert(0, str(Path(native_path).parent))
    native = load(native_path, "scoped227_frozen_native190")
    successor = load(plan["cleanup_dependencies"]["adapter215"]["path"], "scoped227_frozen_successor215")
    native.C.load = teardown_proxy(native.C.load, Path(native_argv[native_argv.index("--tools") + 1]) / "source017_owned_teardown043.py", successor, binding_path)
    args = native.parse(native_argv)
    require(args.execute is True, "This externally authorized227 entry requires --execute")
    invocation = {"actual_container_sys_argv": list(sys.argv), "actual_container_proc_cmdline_hex": Path("/proc/self/cmdline").read_bytes().hex(), "executing_wrapper227": identity(__file__), "verified_forwarded_native_argv": native_argv, "declared_host_external_argv": plan["exact_external_argv"], "declared_host_external_argv_sha256": plan["exact_external_argv_sha256"], "host_execution_proof_required_from_outer_supervisor": True}
    entrypath = args.output_dir / "scoped-runtime-wrapper227-entry.json"
    with entrypath.open("x", encoding="utf-8") as stream:
        json.dump({"kind": "scoped227_actual_verified_runtime_entry_v1", "invocation": invocation, "authorization": identity(auth_path), "scoped_cleanup_plan": identity(meta.scoped_cleanup_plan), "cleanup_dependencies": plan["cleanup_dependencies"]}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    returned = native.execute(args)
    native_terminal_path = args.output_dir / "controlled-samecap-campaign-execution-terminal190.json"
    result = {"kind": "scoped_cleanup215_native190_external_wrapper227_terminal_v1", "returncode": returned, "native_original_terminal": identity(native_terminal_path), "native_original_status": read(native_terminal_path)["status"], "scoped_cleanup_plan": identity(meta.scoped_cleanup_plan), "cleanup_dependencies": plan["cleanup_dependencies"], "actual_runtime_entry": identity(entrypath), "invocation": invocation, "original_raw_or_status_modified": False, "model_source_modified": False, "capacity_or_performance_acceptance": False, "scope": "Only frozen owned cleanup215 substituted; native190 full9/dualref/staging/Graph/NUMA/numeric gates and stop-on-failure preserved."}
    output = args.output_dir / "scoped-runtime-wrapper227-terminal.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))
    return returned


if __name__ == "__main__":
    raise SystemExit(main())
