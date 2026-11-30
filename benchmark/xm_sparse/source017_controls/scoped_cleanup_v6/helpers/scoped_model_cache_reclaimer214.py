"""Bounded clean-file cache advice for an explicitly frozen model-file set.

This is a host cleanup adapter, not a model or GPU execution entrypoint. File
contents are never read here. Historical SHA values are tied to fresh FD/stat
identities in preparation; the timed worker rechecks the exact FD identities.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


def require(value, message):
    if not value:
        raise ValueError(message)


def identity(path):
    data = Path(path).read_bytes()
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def fstat_identity(value):
    return {"dev": value.st_dev, "ino": value.st_ino, "size": value.st_size, "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns, "mode": value.st_mode}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_binding(manifest_path, root, expected_sha, output, *, expected_weights=16):
    manifest_id = identity(manifest_path)
    require(manifest_id["sha256"] == expected_sha, "Verified manifest SHA differs")
    manifest = read(manifest_path)
    require(manifest.get("status") == "full-content-fingerprint" and manifest.get("full_checksum") is True, "Full-content historical manifest required")
    root = Path(root).absolute()
    require(root.resolve(strict=True) == root and not root.is_symlink(), "Model root realpath/symlink differs")
    rows = []
    for name, expected in manifest["files"].items():
        if expected["role"] != "weight":
            continue
        require(Path(name).name == name and name not in ("", ".", ".."), "Only explicit model-root regular files allowed")
        path = root / name
        require(path.resolve(strict=True) == path and not path.is_symlink(), "Weight symlink/path escaped manifest")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            observed = os.fstat(fd)
            require(stat.S_ISREG(observed.st_mode) and observed.st_size == expected["size"] and observed.st_mtime_ns == expected["mtime_ns"], "Weight size/mtime changed from historical content fingerprint")
            rows.append({"path": str(path), "historical_content_sha256": expected["sha256"], "actual_FD_identity": fstat_identity(observed)})
        finally:
            os.close(fd)
    require(len(rows) == expected_weights and len({row["path"] for row in rows}) == expected_weights, "Explicit weight list count/uniqueness differs")
    result = {"kind": "frozen_verified_model_file_FD_binding214_v1", "model_root": str(root), "source_manifest": manifest_id, "model_revision": manifest.get("revision"), "expected_weights": expected_weights, "files": rows, "model_payload_read": False, "fresh_weight_SHA_computed": False, "worker": identity(__file__), "scope": "Historical full-content SHA plus fresh dev/inode/size/mtime/ctime regular FD identity; no payload hash in timed cleanup."}
    write_new(output, result)
    return result


def advise_worker(binding_path, events_path, result_path, deadline, *, clock=time.monotonic, adviser=None):
    require(not Path(events_path).exists() and not Path(result_path).exists(), "Fresh worker event/result namespace required")
    binding = read(binding_path)
    require(binding["kind"] == "frozen_verified_model_file_FD_binding214_v1", "Unknown file binding")
    require(binding["worker"]["sha256"] == identity(__file__)["sha256"], "Frozen worker source changed")
    root = Path(binding["model_root"])
    require(root.resolve(strict=True) == root and not root.is_symlink(), "Frozen model root changed")
    require(len(binding["files"]) == binding["expected_weights"] and len({row["path"] for row in binding["files"]}) == binding["expected_weights"], "Frozen file count/duplicates changed")
    adviser = adviser or os.posix_fadvise
    opened, events = [], []
    started = clock()
    result = {"kind": "bounded_frozen_model_file_FADV_DONTNEED_worker214_v1", "status": "failed", "binding": identity(binding_path), "started_monotonic": started, "deadline_monotonic": deadline, "model_payload_read": False, "model_file_modified": False, "unrelated_file_advised": False, "global_drop_cache_called": False, "events": events}
    try:
        require(0 < deadline - started <= 60.0, "Worker deadline must use remaining original60 seconds")
        # Validate the complete set before advising any file.
        for row in binding["files"]:
            require(clock() < deadline, "Deadline expired while validating frozen file FDs")
            path = Path(row["path"])
            require(path.parent == root and path.resolve(strict=True) == path and not path.is_symlink(), "Frozen model file path changed")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            opened.append((fd, row))
            observed = os.fstat(fd)
            require(stat.S_ISREG(observed.st_mode) and fstat_identity(observed) == row["actual_FD_identity"], "Frozen model FD dev/inode/size/mtime/ctime changed")
        with Path(events_path).open("x", encoding="utf-8") as stream:
            for fd, row in opened:
                require(clock() < deadline, "Deadline expired before file advice")
                before_FD = fstat_identity(os.fstat(fd))
                require(before_FD == row["actual_FD_identity"], "Frozen FD changed after whole-set validation and before advice")
                event = {"path": row["path"], "historical_content_sha256": row["historical_content_sha256"], "actual_FD_identity": before_FD, "advice": "POSIX_FADV_DONTNEED", "offset": 0, "length": row["actual_FD_identity"]["size"], "started_monotonic": clock()}
                try:
                    returned = adviser(fd, 0, row["actual_FD_identity"]["size"], os.POSIX_FADV_DONTNEED)
                    require(returned is None or returned == 0, "File advice returned a failure")
                    event["post_advice_FD_identity"] = fstat_identity(os.fstat(fd))
                    require(event["post_advice_FD_identity"] == row["actual_FD_identity"], "Frozen FD changed while advice was in progress")
                    event.update(return_code=0, completed_monotonic=clock())
                except BaseException as error:
                    event.update(failure=type(error).__name__ + ": " + str(error), completed_monotonic=clock())
                    raise
                finally:
                    events.append(event)
                    stream.write(json.dumps(event, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                require(clock() <= deadline, "File advice completed after original60 deadline; no late success")
        result["status"] = "advised_all_frozen_files_within_original_deadline_pending_NUMA_gate"
    except BaseException as error:
        result["failure"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        for fd, _ in opened:
            os.close(fd)
        result["elapsed_seconds"] = clock() - started
        write_new(result_path, result)
    return result


def reclaim(binding_path, output_base, *, deadline, owned_observation, clock=time.monotonic, runner=subprocess.run):
    require(not owned_observation["non_zombie_owned_pids"] and owned_observation["GPU"]["returncode"] == 0 and not owned_observation["GPU"]["processes"], "Cache advice requires originalstop completed and observed owned/non-zombie exit plus GPUempty")
    started = clock()
    remaining = deadline - started
    require(0 < remaining <= 60.0, "Advice must use remaining original60 deadline")
    base = Path(output_base)
    events, result_path = base.with_suffix(".ndjson"), base.with_suffix(".json")
    controller_path = base.with_name(base.name + "-controller.json")
    require(not events.exists() and not result_path.exists() and not controller_path.exists(), "Fresh advice214 namespace required")
    argv = [sys.executable, str(Path(__file__).resolve()), "worker", "--binding", str(binding_path), "--events", str(events), "--result", str(result_path), "--deadline", repr(deadline)]
    record = {"kind": "bounded_advice214_controller_v1", "status": "failed", "exact_argv": argv, "started_monotonic": started, "timeout_seconds": remaining, "deadline_monotonic": deadline, "new_GPU_execution": False, "model_file_modified": False}
    try:
        process = runner(argv, text=True, capture_output=True, timeout=remaining)
        record.update(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)
        require(clock() <= deadline, "Advice worker returned after original60 deadline; no late success")
        require(process.returncode == 0, "Advice worker failed: " + process.stderr[-2000:])
        result = read(result_path)
        require(result["status"] == "advised_all_frozen_files_within_original_deadline_pending_NUMA_gate", "Advice worker did not finish frozen set")
        record["status"] = "passed_worker_advice_pending_unchanged_NUMA_gate"
    except BaseException as error:
        record["failure"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        record["ended_monotonic"] = clock()
        write_new(controller_path, record)
    return {"binding": identity(binding_path), "result": identity(result_path), "events": identity(events), "controller": identity(controller_path), "exact_argv": argv, "timeout_seconds": remaining, "returncode": process.returncode, "deadline_monotonic": deadline, "NUMA_gate_still_required": True, "worker": identity(__file__)}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="operation", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", required=True)
    prep.add_argument("--manifest-sha256", required=True)
    prep.add_argument("--model-root", required=True)
    prep.add_argument("--output", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--binding", required=True)
    worker.add_argument("--events", required=True)
    worker.add_argument("--result", required=True)
    worker.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare_binding(args.manifest, args.model_root, args.manifest_sha256, args.output)
        print(json.dumps({"binding": identity(args.output)}))
    else:
        advise_worker(args.binding, args.events, args.result, args.deadline)
        print(json.dumps({"result": identity(args.result), "events": identity(args.events)}))


if __name__ == "__main__":
    main()
