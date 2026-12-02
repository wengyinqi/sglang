"""Record actual CUDA launches and owners for the full resident tile pipeline."""

import argparse
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

import torch


def verify_launches(kernels):
    attention = [event for event in kernels if "attention_kernel<" in event.get("name", "")]
    merge = [event for event in kernels if "merge_kernel<" in event.get("name", "")]
    assert len(attention) == 1, [event["name"] for event in attention]
    assert len(merge) == 1, [event["name"] for event in merge]
    match = re.search(r"attention_kernel<([^>]+)>", attention[0]["name"])
    assert match, attention[0]["name"]
    parameters = [re.sub(r"\((?:int|bool)\)", "", value).strip()
                  for value in match.group(1).split(",")]
    assert len(parameters) == 4 and parameters[2] in ("false", "0") and parameters[3] == "3", attention[0]["name"]
    return {"attention_kernel_launches": len(attention), "merge_kernel_launches": len(merge)}


def record_with_nsys(args):
    output = args.output_dir / "resident-full"
    subprocess.run([
        str(args.nsys_path), "profile", "--trace=cuda", "--sample=none",
        "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop", "--force-overwrite=true", "--output=" + str(output),
        sys.executable, str(Path(__file__).resolve()), "--cuda-capture",
        "--output-dir", str(args.output_dir),
    ], check=True)
    database = output.with_suffix(".sqlite")
    subprocess.run([
        str(args.nsys_path), "export", "--type=sqlite", "--force-overwrite=true",
        "--output=" + str(database), str(output.with_suffix(".nsys-rep")),
    ], check=True)
    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        name_column = "demangledName" if "demangledName" in columns else "shortName"
        rows = connection.execute(
            "SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            f"JOIN StringIds s ON s.id=k.{name_column} ORDER BY k.start"
        ).fetchall()
    kernels = [{"name": name, "duration_us": (end - start) / 1000}
               for name, start, end in rows]
    launch_counts = verify_launches(kernels)
    receipt_path = args.output_dir / "resident-full-structure.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "numerical_passed"
    receipt.update(status="passed", profiler="Nsight Systems CUDA capture", **launch_counts,
                   kernel_events=kernels, trace=output.with_suffix(".nsys-rep").name,
                   sqlite=database.name)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nsys-path", type=Path)
    parser.add_argument("--cuda-capture", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.nsys_path:
        record_with_nsys(args)
        return
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "test/manual/xm_sparse"))
    from test_fused_resident_first_gpu import ResidentCase

    case = ResidentCase(full_attention=True)
    case.configure([2048, 145, 65, 211], ["frontier"] * 4, 1)
    case.on.kv_chunk_size.fill_(256)
    case.off.kv_chunk_size.fill_(256)
    for _ in range(3):
        case.run(case.on, "on")
    torch.cuda.synchronize()
    kernels = []
    if args.cuda_capture:
        torch.cuda.profiler.start()
        output = case.run(case.on, "on")
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    else:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            output = case.run(case.on, "on")
            torch.cuda.synchronize()
        trace_path = args.output_dir / "resident-full-cuda-trace.json"
        profile.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text())
        kernels = [event for event in trace["traceEvents"] if event.get("cat") == "kernel"]
        verify_launches(kernels)
    expected = case.run(case.off, "off")
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    case.check_full_attention_schedule()
    case.check_refill()
    assert case.on.resident_logits is None
    assert case.on.resident_split_qk_mean is None
    result = {
        "status": "numerical_passed" if args.cuda_capture else "passed",
        "device": torch.cuda.get_device_name(),
        **(verify_launches(kernels) if kernels else {}),
        "kernel_events": [{"name": event["name"], "duration_us": event.get("dur")}
                          for event in kernels],
        "full_scores_workspace_bytes": 0,
        "memory_usage": case.on.memory_usage(),
        "runtime_first_split_stats": case.on.resident_pipeline_stats[0, :, 0].cpu().tolist(),
        "bit_exact_vs_selected_order": True,
        **({"trace": trace_path.name} if not args.cuda_capture else {}),
        "scope": "One actual eager forward; diagnostic kernel durations are not model performance.",
    }
    (args.output_dir / "resident-full-structure.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
