"""Current resident-full/native-CE six-arm, same-cohort Qwen experiment.

Portable planning never starts a model. --execute reuses the existing real
correctness, trace, memory and serving gates without changing kernel code.
"""

import argparse
import hashlib
import importlib.util
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE_COMMIT = "7d894e9baaacacabe0165d824473a782bf6d25a2"
SOURCE_ARCHIVE_SHA256 = (
    "bb83695209b71bd8dac339c389330d3baf23b4ffdb344f0ac54c8c555112ede4"
)
CORE_FINGERPRINT = {
    "files": 1982,
    "sha256": "424ac2987567aaa5c0cb86c5d4032d6a560443b69073cf926c78a62b77f25fad",
}
ARMS = {
    "baseline": "baseline",
    "resident-full": "fused-resident-full",
    "native-on-demand": "gpucommand-on-demand",
    "native-prefetch": "gpucommand-prefetch",
    "combined": "gpucommand-combined-resident-full",
    "protected-combined": "gpucommand-combined-resident-full-protected",
}
PAIRS = tuple(
    (ARMS[left], ARMS[right])
    for left, right in (
        ("baseline", "resident-full"),
        ("baseline", "native-on-demand"),
        ("native-on-demand", "native-prefetch"),
        ("native-prefetch", "combined"),
        ("resident-full", "combined"),
        ("combined", "protected-combined"),
        ("baseline", "combined"),
        ("baseline", "protected-combined"),
    )
)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_arguments(options):
    batch = options.batch_size
    output = options.output_len or (80 if options.phase == "correctness" else 512)
    slots = options.max_total_tokens or (98304 if batch == 4 else 147456)
    forwarded = [
        "--model",
        options.model,
        "--workload",
        str(options.workload),
        "--output-dir",
        str(options.output_dir),
        "--phase",
        options.phase,
        "--arms",
        *ARMS.values(),
        "--input-lens",
        *(["16384"] * batch if options.phase == "correctness" else ["16384"]),
        "--concurrencies",
        *(["1", str(batch)] if options.phase == "correctness" else [str(batch)]),
        "--num-prompts",
        str(batch),
        "--output-len",
        str(output),
        "--max-total-tokens",
        str(slots),
        "--capacity-ratio",
        "2",
        "--repeats",
        "3",
        "--port",
        str(options.port),
        "--prefetch-segment-bytes",
        "1048576",
    ]
    if options.correctness_campaign:
        forwarded += ["--correctness-campaign", str(options.correctness_campaign)]
    if options.execute:
        forwarded += ["--execute"]
    return forwarded


def phase1_contract(batch):
    return {
        "id": "qwen_current_resident_full_native_ce_six_arm_v1",
        "model_core_commit": CORE_COMMIT,
        "model_core_fingerprint": CORE_FINGERPRINT,
        "source_git_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "arm_aliases": ARMS,
        "comparison_pairs": PAIRS,
        "input_tokens": 16384,
        "actual_batch_required": batch,
        "independent_repeats_required": [0, 1, 2],
        "graph_enabled_required": True,
        "top_k": 2048,
        "hot_slots": 4096,
        "page_size": 64,
        "ddr_capacity_ratio": 2,
        "prefetch_segment_bytes": 1048576,
        "performance_output_tokens": 512,
        "correctness_output_tokens": 80,
        "trace_requirements": [
            "complete request cohort and decode ordinals",
            "actual CUDA Graph batch equals requested batch",
            "unchanged physical KV and model core across all arms",
            "native GPFIFO publication, one doorbell per logical list",
            "requested/submitted/completed bytes and command dwords",
            "named Torch/backend/external-RM owners and allocator snapshots",
        ],
        "timing_scope": "Same-cohort NoPD with prefill/staging barrier; HTTP TTFT, TPOT/TBT, stable scheduler intervals and CUDA durations are separate.",
    }


def canonical_git_fingerprint():
    """Read accepted Git blobs and require only CRLF differences locally."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", CORE_COMMIT, "python/sglang"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    suffixes = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc")
    blobs = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
        for member in source.getmembers():
            if member.isfile() and Path(member.name).suffix in suffixes:
                blobs[member.name] = source.extractfile(member).read()
    actual_paths = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "python/sglang").rglob("*")
        if path.is_file() and path.suffix in suffixes
    }
    if actual_paths != set(blobs):
        raise ValueError(
            "Working-tree core file membership differs from accepted Git blobs"
        )
    digest = hashlib.sha256()
    for name, blob in sorted(blobs.items()):
        actual = (ROOT / name).read_bytes()
        if actual.replace(b"\r\n", b"\n") != blob.replace(b"\r\n", b"\n"):
            raise ValueError("Working-tree core differs beyond CRLF: " + name)
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256(blob).digest())
    return {"files": len(blobs), "sha256": digest.hexdigest()}


def source_binding(observed, *, execute=False, platform=None):
    """Windows may plan from verified Git blobs; execution hashes actual bytes."""
    platform = sys.platform if platform is None else platform
    if observed == CORE_FINGERPRINT:
        canonical = observed
        method = "actual_worktree_bytes"
    else:
        if execute or platform != "win32":
            raise ValueError(
                "Phase1 execution requires the accepted actual core: " + str(observed)
            )
        canonical = canonical_git_fingerprint()
        if canonical != CORE_FINGERPRINT:
            raise ValueError(
                "Planning Git blobs differ from accepted Linux core: " + str(canonical)
            )
        method = "windows_crlf_planning_git_blob_verification"
    return {
        "actual_worktree_fingerprint": observed,
        "canonical_git_blob_fingerprint": canonical,
        "core_commit": CORE_COMMIT,
        "binding_method": method,
        "execution_requested": execute,
        "linux_execution_requires_actual_fingerprint": CORE_FINGERPRINT,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("correctness", "performance"), required=True
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(4, 8), default=4)
    parser.add_argument("--output-len", type=int)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--port", type=int, default=31001)
    parser.add_argument("--correctness-campaign", type=Path)
    parser.add_argument("--execute", action="store_true")
    options = parser.parse_args(argv)
    module = load(
        Path(__file__).with_name("batched_dma_campaign.py"), "phase1_batch_campaign"
    )
    campaign = module.load_campaign()
    observed = campaign.source_fingerprint()
    binding = source_binding(observed, execute=options.execute)
    original_make = campaign.make_plan

    def make_plan(args):
        plan = original_make(args)
        plan["phase1_contract"] = phase1_contract(options.batch_size)
        plan["planning_source_binding"] = binding
        return plan

    campaign.make_plan = make_plan
    campaign.main(make_arguments(options))


if __name__ == "__main__":
    main()
