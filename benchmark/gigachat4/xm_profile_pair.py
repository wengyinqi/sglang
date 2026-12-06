"""Run separately gated Nsight B1 diagnostics on GigaChat4 HiSparse CPU DDR."""

import argparse
import sys
from pathlib import Path

import kindex_campaign as campaign
import kindex_diagnostics as diagnostics
import kindex_review as review


RUN, CHECK, read = campaign.RUN, campaign.CHECK, campaign.read
write = RUN.COMMON.write_manifest
ARMS, LENGTH, STEPS = ("resident", "fused-resident"), 16384, 64
SCOPE = (
    "Independent profiling permission from each arm's CPU DDR eager/Graph "
    "greedy/logprob and lifecycle recovery gate. The separate cross-implementation "
    "greedy/logprob check recorded failures; these diagnostics do not accept "
    "the two implementations as output-equivalent."
)


def plan(args):
    campaign.WORKLOAD.load_manifest(args.workload, lengths=[LENGTH], count=1)
    cases = []
    for arm in ARMS:
        root = args.output_dir / arm
        recipe = root / "stage.json"
        envelope = root / "profile-acceptance.json"
        stage = campaign.recipe(arm)
        # Cold eager FA3 can compile after the HTTP process starts. Give the
        # same tenured source enough time to finish the one-time CUDA compile.
        stage["server_args"] += ["--watchdog-timeout", "1200"]
        item = {
            "arm": arm,
            "recipe": str(recipe),
            "stage": stage,
            "acceptance": str(envelope),
            "diagnostic": str(root / "diagnostic.json"),
            "status": "planned",
        }
        for task, output_len, extra in (
            ("lifecycle", 16, ["--lifecycle"]),
            (
                "profile",
                96,
                [
                    "--acceptance",
                    str(envelope),
                    "--profile-steps",
                    str(STEPS),
                    "--profile-stable-steps",
                    "16",
                    "--profile-batch-size",
                    "1",
                    "--profile-concurrency",
                    "1",
                ],
            ),
        ):
            output = root / task
            item[task] = {
                "id": f"{arm}-{task}",
                "arm": arm,
                "task": task,
                "status": "planned",
                "output": str(output),
                "command": campaign.worker_command(
                    args,
                    task,
                    recipe,
                    output,
                    length=LENGTH,
                    count=1,
                    concurrency=1,
                    output_len=output_len,
                    repeats=1,
                    ratio=2,
                    cohort=False,
                    extra=extra,
                ),
            }
        cases.append(item)
    return {
        "schema_version": 1,
        "kind": "gigachat4_xm_diagnostic_b1_pair",
        "status": "planned",
        "scope": SCOPE,
        "performance_result": False,
        "source": CHECK.source_fingerprint(campaign.REPO),
        "tools": campaign.tool_identity(),
        "workload_identity": campaign.identity(args.workload),
        "cases": cases,
    }


def checked_worker(case, manifest):
    worker = review.verify_case(case)
    identity = worker["identity"]
    if (
        worker["task"] != case["task"]
        or worker["cohort_hold"] is not False
        or identity["source"] != manifest["source"]
        or identity["workload_manifest_sha256"]
        != manifest["workload_identity"]["sha256"]
    ):
        raise ValueError(
            "Diagnostic worker did not execute the source/workload contract"
        )
    return identity


def acceptance(item):
    path = Path(item["lifecycle"]["output"]) / "manifest.json"
    model = read(path)
    groups, settings = model["groups"], model["settings"]
    if (
        len(groups) != 2
        or {(group["variant"], group["eager"]) for group in groups}
        != {("cpu", True), ("cpu", False)}
        or settings.get("include_hbm") is not False
        or settings.get("input_lens") != [LENGTH]
        or not 0 <= settings.get("logprob_atol", float("inf")) <= 0.02
    ):
        raise ValueError("Missing independent CPU DDR eager/Graph acceptance groups")
    for group in groups:
        for field in ("comparison_to_cpu_hisparse", "slot_reuse_comparison"):
            comparison = group.get(field, {})
            if (
                comparison.get("exact_greedy_token_match") is not True
                or not 0
                <= comparison.get("max_abs_logprob_error", float("inf"))
                <= 0.02
            ):
                raise ValueError(
                    "Lifecycle runner did not record a strict same-arm comparison"
                )
    step = {"id": "correctness", "kind": "model", "expected_model_stage": item["stage"]}
    job = {"report": str(path)}
    accepted = RUN.load("acceptance").external_result(
        step, job, item["lifecycle"]["returncode"]
    )
    if accepted["status"] != "passed":
        raise ValueError(
            "Lifecycle acceptance failed: " + accepted.get("reason", repr(accepted))
        )
    step.update(status="passed", commands=[job], results=[accepted])
    return {
        "status": "passed",
        "stage": model["stage"],
        "runtime": model["runtime"],
        "steps": [step],
        "evidence_scope": {
            "target_model_correctness_executed": True,
            "comparison": "same_arm_cpu_ddr_eager_graph_and_lifecycle",
        },
    }


def execute_arm(item, manifest, root):
    lifecycle, profile = item["lifecycle"], item["profile"]
    campaign.run_case(lifecycle, root)
    identity = checked_worker(lifecycle, manifest)
    write(Path(item["acceptance"]), acceptance(item))
    campaign.run_case(profile, root)
    if checked_worker(profile, manifest) != identity:
        raise ValueError("Lifecycle and Nsight ran with different execution identity")
    output = Path(profile["output"])
    captured = read(output / "profile.json")
    if (
        captured["configured_decode_steps"] != STEPS
        or captured["profile_variant"] != "cpu"
    ):
        raise ValueError("Nsight did not use the expected CPU DDR decode trigger")
    result = diagnostics.analyze(
        output / "decode.sqlite",
        captured,
        RUN.ANALYZE.load_traces(output / "forward-trace"),
        dependency_spans=True,
    )
    result.update(arm=item["arm"], scope=SCOPE, performance_result=False)
    write(Path(item["diagnostic"]), result)
    if result["actual_batch"] != 1:
        raise ValueError("Nsight did not observe actual B1")
    span = result["attention_dependency_spans"]
    expected = (
        "fused_retrieval_attention"
        if item["arm"].startswith("fused-")
        else "separate_retrieval_and_fa3"
    )
    if span["status"] != "measured" or span.get("path") != expected:
        raise ValueError(
            "Nsight could not attribute the expected eight-layer dependency path"
        )
    return {
        "identity": identity,
        "observed_forward_count": result["observed_forward_count"],
        "parent_child_kernel_spans": span["all_layers"],
        "artifact": campaign.identity(item["diagnostic"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--port", type=int, default=31011)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if Path(args.model).is_dir():
        args.model = str(Path(args.model).resolve())
    args.model_manifest = args.model_manifest.resolve()
    args.workload = args.workload.resolve()
    args.output_dir = args.output_dir.resolve()
    args.request_capacity, args.physical_slots, args.seed = 32, 131072, 1729
    root = args.output_dir
    manifest = plan(args)
    root.mkdir(parents=True, exist_ok=False)
    for item in manifest["cases"]:
        path = Path(item["recipe"])
        path.parent.mkdir()
        write(path, item["stage"])
    path = root / "campaign.json"
    write(path, manifest)
    print(path, flush=True)
    if not args.execute:
        return 0
    if sys.platform != "linux":
        raise RuntimeError("Nsight execution requires Linux CUDA")
    manifest["status"] = "running"
    write(path, manifest)
    for item in manifest["cases"]:
        try:
            item.update(status="passed", result=execute_arm(item, manifest, root))
        except Exception as error:
            item.update(
                status="failed", error=str(error), error_type=type(error).__name__
            )
        write(path, manifest)
    if all(item["status"] == "passed" for item in manifest["cases"]):
        left, right = [item["result"] for item in manifest["cases"]]
        if left["identity"] == right["identity"]:
            manifest["status"] = "passed"
        else:
            manifest.update(
                status="failed", error="Arms did not share execution identity"
            )
    else:
        manifest["status"] = "failed"
    write(path, manifest)
    return 0 if manifest["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
