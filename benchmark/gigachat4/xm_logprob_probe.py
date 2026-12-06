"""Reproduce the first GigaChat4 greedy-token difference with raw top-5 scores."""

import argparse
import itertools
import math
import traceback
import uuid
from pathlib import Path

import kindex_campaign as campaign
import kindex_worker as worker
import real_workload_correctness as gate


LENGTH, OUTPUT_LEN, TOP_LOGPROBS, ATOL = 16384, 48, 5, 0.02
ARMS = ("resident", "fused-resident", "fused-lookahead")
RUN, CHECK = campaign.RUN, campaign.CHECK
write = RUN.COMMON.write_manifest


def normalize(responses, rid):
    (output,) = gate.COMPARE.normalize_outputs(responses, [LENGTH], OUTPUT_LEN)
    meta = responses[0]["meta_info"]
    if meta.get("id") != rid:
        raise ValueError("Response ID did not match the submitted request")
    raw_top = meta.get("output_top_logprobs")
    if not isinstance(raw_top, list) or len(raw_top) != OUTPUT_LEN:
        raise ValueError("Missing one top-logprob row per generated token")
    result = []
    for selected, score, row in zip(output["tokens"], output["logprobs"], raw_top):
        if not isinstance(row, list) or len(row) != TOP_LOGPROBS:
            raise ValueError("Expected exactly five candidates per generated token")
        candidates = []
        for logprob, token_id, token_text in row:
            if type(token_id) is not int or not math.isfinite(logprob):
                raise ValueError("Malformed top-logprob candidate")
            candidates.append(
                {"token_id": token_id, "logprob": logprob, "token_text": token_text}
            )
        ordered = sorted(candidates, key=lambda item: -item["logprob"])
        by_token = {item["token_id"]: item for item in ordered}
        if len(by_token) != TOP_LOGPROBS or selected not in by_token:
            raise ValueError("Top-five candidates do not contain the selected token")
        if abs(by_token[selected]["logprob"] - score) > 1e-6:
            raise ValueError("Selected token score differs from its top-5 score")
        result.append(
            {"selected_id": selected, "selected_logprob": score, "top5": ordered}
        )
    return result


def side(point, own, other):
    scores = {item["token_id"]: item["logprob"] for item in point["top5"]}
    rival = scores.get(other)
    return {
        **point,
        "own_selected_token_logprob": scores[own],
        "other_selected_token_logprob": rival,
        "own_minus_other_logprob": scores[own] - rival if rival is not None else None,
        "top1_minus_top2_logprob": (
            point["top5"][0]["logprob"] - point["top5"][1]["logprob"]
        ),
    }


def compare_pair(left, right, a, b):
    if len(a) != OUTPUT_LEN or len(b) != OUTPUT_LEN:
        raise ValueError("Incomplete GigaChat probe output")
    first = next(
        (
            i
            for i, (x, y) in enumerate(zip(a, b))
            if x["selected_id"] != y["selected_id"]
        ),
        None,
    )
    common = OUTPUT_LEN if first is None else first
    deltas = [
        abs(x["selected_logprob"] - y["selected_logprob"])
        for x, y in zip(a[:common], b[:common])
    ]
    prefix_error = max(deltas, default=None)
    result = {
        "left": left,
        "right": right,
        "exact_greedy_token_match": first is None,
        "first_different_token_index_0based": first,
        "identical_prefix_tokens": common,
        "prefix_selected_logprob_max_abs_delta": prefix_error,
        "prefix_selected_logprob_tokens_above_atol": sum(x > ATOL for x in deltas),
        "logprob_atol": ATOL,
        "strict_comparison_passed": first is None and prefix_error <= ATOL,
    }
    if first is not None:
        x, y = a[first], b[first]
        l_id, r_id = x["selected_id"], y["selected_id"]
        result["at_first_difference"] = {
            "left": side(x, l_id, r_id),
            "right": side(y, r_id, l_id),
        }
    return result


def execute_arm(control, run_root, arm):
    output = run_root / arm
    output.mkdir()
    recipe = output / "stage.json"
    write(recipe, campaign.recipe(arm))
    stage, args = RUN.STAGE.parse_args(
        campaign.forwarded(
            control,
            recipe,
            output,
            length=LENGTH,
            count=1,
            concurrency=1,
            output_len=OUTPUT_LEN,
        )
    )
    identity = gate.verify_target_model(stage, args, control.target_model_manifest)
    RUN.require_cuda(stage, args)
    (row,) = gate.frozen_rows(args)[LENGTH]
    rid = f"xm-logprob-{uuid.uuid4().hex}"
    payload = {
        "input_ids": [row["input_ids"]],
        "rid": [rid],
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": OUTPUT_LEN,
            "ignore_eos": True,
        },
        "return_logprob": True,
        "top_logprobs_num": TOP_LOGPROBS,
        "return_text_in_logprobs": True,
        "stream": False,
    }
    command = worker.launch_command(
        RUN.STAGE.server_command(stage, args, "cpu", LENGTH, 2, eager=control.eager),
        control.request_capacity,
    )
    recipe_id = {key: value for key, value in row.items() if key != "input_ids"}
    write(output / "request.json", payload)
    receipt = {
        "arm": arm,
        "status": "running",
        "identity": identity,
        "document": recipe_id,
        "rid": rid,
        "command": command,
        "eager_requested": control.eager,
        "request_sha256": CHECK.sha(output / "request.json"),
    }
    write(output / "receipt.json", receipt)
    trace = output / "trace"
    process = None
    try:
        with (output / "server.log").open("x", encoding="utf-8") as log:
            process = RUN.COMMON.start_server(
                args,
                command,
                log,
                trace_dir=trace,
                env_updates={
                    "SGLANG_GIGA_KINDEX_COHORT_HOLD": "0",
                    "SGLANG_GIGA_KINDEX_REQUEST_CAPACITY": str(
                        control.request_capacity
                    ),
                    "SGLANG_GIGA_KINDEX_RECEIPT_DIR": str(trace),
                },
            )
            RUN.COMMON.wait_ready(process, args.port, args.startup_timeout)
            info = RUN.COMMON.request_json(args.port, "get_server_info")
            write(output / "server-info.json", info)
            graph_enabled = gate.verify_server_info(
                info, stage, args, {"variant": "cpu", "ratio": 2}, identity
            )
            if graph_enabled == control.eager:
                raise ValueError("Actual server CUDA Graph mode differs from the probe")
            responses = RUN.COMMON.request_json(
                args.port, "generate", payload, timeout=args.benchmark_timeout
            )
            write(output / "response.json", responses)
            receipt["response_sha256"] = CHECK.sha(output / "response.json")
            points = normalize(responses, rid)
            capacity = gate.verify_named_capacity(
                RUN.wait_capacities(
                    str(trace),
                    stage,
                    args,
                    "cpu",
                    2,
                    request_ids=[rid],
                    require_idle=True,
                )
            )
            for rank in capacity:
                shapes = rank["retained_gpu_pool_shapes"]
                active = all(
                    name in shapes
                    for name in (
                        "dsa.xm_fused_attention_workspace.output",
                        "dsa.xm_fused_attention_workspace.split_states",
                        "dsa.xm_fused_main_kv_host_locs",
                    )
                )
                if active != arm.startswith("fused-"):
                    raise ValueError(
                        "Actual named fusion allocations differ from the arm"
                    )
            receipt.update(
                status="complete",
                forward_evidence=gate.forward_evidence(
                    str(trace), [rid], LENGTH, OUTPUT_LEN, graph_enabled
                ),
                capacity=capacity,
                cuda_graph_enabled=graph_enabled,
            )
        return points, receipt
    except Exception as error:
        receipt.update(
            status="failed", error=str(error), traceback=traceback.format_exc()
        )
        raise
    finally:
        try:
            if process is not None:
                RUN.COMMON.stop_server(process)
        except Exception as error:
            receipt.update(status="failed", cleanup_error=str(error))
            raise
        finally:
            write(output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=31011)
    parser.add_argument("--eager", action="store_true", help="Force eager decode")
    control = parser.parse_args()
    control.target_model_manifest, control.model_manifest = control.model_manifest, None
    control.request_capacity = 32
    control.physical_slots = 131072
    control.revision = None
    control.seed = 1729
    gate.register_target_config()
    root = control.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "kind": "gigachat4_xm_greedy_logprob_probe",
        "status": "running",
        "scope": "First frozen 16K token input, one request per arm, 48 greedy outputs",
        "probe_entrypoint_sha256": CHECK.sha(Path(__file__)),
        "arms": [],
    }
    result = root / "report.json"
    outputs = {}
    try:
        for arm in ARMS:
            outputs[arm], receipt = execute_arm(control, root, arm)
            if report["arms"] and any(
                receipt[key] != report["arms"][0][key]
                for key in ("identity", "document", "cuda_graph_enabled")
            ):
                raise ValueError(
                    "Arms used different frozen inputs or execution identity"
                )
            report["arms"].append(receipt)
            write(result, report)
        report["comparisons"] = [
            compare_pair(a, b, outputs[a], outputs[b])
            for a, b in itertools.combinations(ARMS, 2)
        ]
        report["strict_comparison_passed"] = all(
            row["strict_comparison_passed"] for row in report["comparisons"]
        )
        report["status"] = "complete"
        return 0 if report["strict_comparison_passed"] else 2
    except Exception as error:
        report.update(
            status="failed", error=str(error), traceback=traceback.format_exc()
        )
        raise
    finally:
        write(result, report)


if __name__ == "__main__":
    raise SystemExit(main())
