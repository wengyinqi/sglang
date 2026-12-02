"""Real gate planning, complete request selection and fail-closed CPU oracles.

The server below is a deterministic HTTP/trace test double, never GPU evidence.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "gigachat_real_correctness_test", ROOT / "benchmark/gigachat4/real_workload_correctness.py"
)
GATE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GATE)


def fixture(tmp_path, *, count=3, lengths=(8, 16), duplicate=False):
    directory = tmp_path / "workload"
    directory.mkdir()
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_text("test tokenizer", encoding="utf-8")
    tokenizer = {"tokenizer.json": GATE.CHECK.sha(model / "tokenizer.json")}
    manifest = dict(schema_version=1, kind="mpu_real_document_workload", files={},
                    tokenizer_files=tokenizer, vocabulary_size=1000,
                    num_distinct_documents=count, source={"kind": "cpu_test_fixture"})
    for length in lengths:
        rows = []
        for index in range(count):
            tokens = [100 + index] * length
            rows.append(dict(source_id=f"doc-{0 if duplicate else index}", input_ids=tokens,
                             input_sha256=GATE.WORKLOAD.token_sha256(tokens), source_context_sha256="a" * 64))
        target = directory / f"input-{length}.json"
        target.write_text(json.dumps(dict(schema_version=1, kind="mpu_frozen_token_ids",
                                         input_len=length, vocabulary_size=1000,
                                         tokenizer_files=tokenizer, rows=rows)), encoding="utf-8")
        manifest["files"][str(length)] = dict(path=target.name, input_len=length,
                                             num_requests=count, sha256=GATE.CHECK.sha(target))
    path = directory / "workload.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    options = ["--stage", str(ROOT / "benchmark/gigachat4/stage.json"),
               "--model", str(model), "--model-manifest", str(tmp_path / "model-manifest.json"),
               "--workload", str(path), "--input-lens", *map(str, lengths),
               "--num-prompts", str(count), "--output-len", "4", "--concurrencies", "1", "2",
               "--repeats", "3", "--max-total-tokens", "100000",
               "--output-dir", str(tmp_path / "result")]
    return path, options


class Server:
    def __init__(self, monkeypatch, failure=None):
        self.failure = failure
        self.starts, self.stops, self.sent, self.waited = [], [], [], []
        self.current = None
        monkeypatch.setattr(GATE.RUN, "require_cuda", lambda *unused: None)
        monkeypatch.setattr(GATE, "register_target_config", lambda: None)
        monkeypatch.setattr(GATE, "verify_target_model", lambda stage, args, model_manifest: {
            "source_commit": "0" * 40, "source": {"sha256": "b" * 64, "files": 1},
            "model_manifest_sha256": GATE.CHECK.sha(model_manifest) if model_manifest and Path(model_manifest).is_file() else "a" * 64,
            "model_content_fingerprint": "c" * 64,
            "workload_manifest_sha256": args.workload_sha256,
            "workload_tokenizer_files": GATE.WORKLOAD.load_manifest(args.workload)["tokenizer_files"],
            "correctness_entrypoint_sha256": "d" * 64,
            "environment": {"SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "0",
                            "SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC": "1",
                            "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK": "small"},
        })
        monkeypatch.setattr(GATE.RUN, "new_manifest", self.manifest)
        monkeypatch.setattr(GATE.RUN.COMMON, "start_server", self.start)
        monkeypatch.setattr(GATE.RUN.COMMON, "stop_server", lambda process: self.stops.append(process))
        monkeypatch.setattr(GATE.RUN.COMMON, "wait_ready", lambda *unused: None)
        monkeypatch.setattr(GATE.RUN.COMMON, "request_json", self.request)
        monkeypatch.setattr(GATE.RUN, "wait_capacities", self.capacity)

    @staticmethod
    def manifest(stage, args, groups, kind):
        return dict(status="planned", kind=kind, stage=stage, runtime={"scope": "cpu_test_fixture"},
                    workload=GATE.WORKLOAD.load_manifest(args.workload),
                    settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    groups=groups)

    def start(self, args, command, log, *, trace_dir):
        self.current = dict(variant="cpu" if "--enable-hisparse" in command else "hbm",
                            graph="--disable-cuda-graph" not in command, trace=Path(trace_dir), last_ids=[],
                            deterministic="--enable-deterministic-inference" in command,
                            linear_attn_backend=command[command.index("--linear-attn-backend") + 1]
                            if "--linear-attn-backend" in command else "auto",
                            linear_attn_prefill_backend=command[command.index("--linear-attn-prefill-backend") + 1]
                            if "--linear-attn-prefill-backend" in command else "auto",
                            model=args.model, sequence=0,
                            config=GATE.RUN.STAGE.config_for(GATE.RUN.STAGE.load_stage(args.stage), args,
                                                            "cpu", args.capacity_ratios[0]))
        self.current["trace"].mkdir()
        session = dict(type="session", schema_version=1, tp_rank=0, tp_size=1, pp_size=1, dp_size=1,
                       disaggregation_mode="null", enable_mixed_chunk=False, enable_two_batch_overlap=False,
                       speculative_algorithm=None, disable_radix_cache=True, disable_overlap_schedule=True)
        (self.current["trace"] / "forward-0.jsonl").write_text(json.dumps(session) + "\n", encoding="utf-8")
        self.starts.append(copy.deepcopy(self.current))
        return len(self.starts)

    def capacity(self, trace_dir, stage, args, variant, ratio, *, request_ids=None, require_idle=False):
        assert require_idle is True
        assert request_ids is None or request_ids == self.current["last_ids"]
        self.waited.append(copy.deepcopy(request_ids))
        shape = dict(shape=[2, 2], stride=[2, 1], dtype="torch.bfloat16", storage_offset=0,
                     storage_bytes=8, allocation_group=0)
        capacities = [dict(tp_rank=0, tp_size=1, backing_store=variant, physical_compute_slots=100000,
                     compute_kv_bytes=100000, retained_gpu_pool_bytes=8,
                     backing_slots=200000, backing_kv_bytes=200000,
                     requested_capacity_ratio=2, effective_capacity_ratio=2,
                     retained_gpu_pool_shapes={"dsa.main_kv": shape}, reserved_slots=0,
                     used_slots=1 if self.failure == "idle" and request_ids else 0)]
        with (self.current["trace"] / "forward-0.jsonl").open("a", encoding="utf-8") as stream:
            sequence = self.current["sequence"] - 1
            stream.write(json.dumps(dict(type="capacity", after_sequence=sequence, capacity=capacities[0])) + "\n")
            stream.write(json.dumps(dict(type="idle_flush", last_sequence=sequence)) + "\n")
        return capacities

    def request(self, port, route, payload=None, *, timeout=30):
        if route == "get_server_info":
            return dict(model_path=self.current["model"], tp_size=1, ep_size=1,
                        dtype="bfloat16", kv_cache_dtype="bfloat16", dsa_prefill_backend="fa3",
                        dsa_decode_backend="fa3", dsa_topk_backend="flashinfer",
                        enable_deterministic_inference=self.current["deterministic"],
                        linear_attn_backend=self.current["linear_attn_backend"],
                        linear_attn_prefill_backend=self.current["linear_attn_prefill_backend"],
                        disaggregation_mode="null", disable_radix_cache=True,
                        disable_overlap_schedule=True, enable_hisparse=self.current["variant"] == "cpu",
                        hisparse_config=json.dumps(self.current["config"]) if self.current["variant"] == "cpu" else None,
                        cuda_graph_config={"decode": {"backend": "full" if self.current["graph"] else "disabled"}})
        assert route == "generate"
        self.sent.append(copy.deepcopy(payload))
        ids, inputs = payload["rid"], payload["input_ids"]
        self.current["last_ids"] = ids
        if self.failure == "exception":
            raise RuntimeError("test server exception")
        path = self.current["trace"] / "forward-0.jsonl"
        sequence = self.current["sequence"]
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(type="forward", sequence=sequence, forward_mode="extend", request_ids=ids,
                                         extend_lens=[len(tokens) for tokens in inputs], success=True)) + "\n")
            for index in range(payload["sampling_params"]["max_new_tokens"] - 1):
                stream.write(json.dumps(dict(type="forward", sequence=sequence + index + 1, forward_mode="decode",
                                             request_ids=ids, success=True,
                                             actual_cuda_graph=(not self.current["graph"] if self.failure == "graph" else self.current["graph"]))) + "\n")
        self.current["sequence"] += payload["sampling_params"]["max_new_tokens"]
        outputs = []
        for rid, tokens in zip(ids, inputs):
            # Eager/Graph and batch sizes deliberately differ; those outputs
            # must not be incorrectly compared across different gate scopes.
            token = tokens[0] + (100 if self.current["graph"] else 0) + 10 * len(inputs)
            logprob = -0.1
            if self.current["variant"] == "hbm":
                if self.failure == "token":
                    token += 1
                if self.failure == "logprob":
                    logprob -= 0.021
            if self.failure == "nan":
                logprob = float("nan")
            output_len = payload["sampling_params"]["max_new_tokens"]
            outputs.append(dict(meta_info=dict(id="wrong-id" if self.failure == "id" else rid,
                                               prompt_tokens=len(tokens), completion_tokens=output_len,
                                               output_token_logprobs=[[logprob, token]] * output_len)))
        if self.failure == "tail" and len(inputs) == 1:
            return []
        return outputs


def test_default_plan_uses_real_length_buckets_and_32_output_tokens(tmp_path):
    path, options = fixture(tmp_path, count=8, lengths=(8192, 32768))
    for flag in ("--input-lens", "--output-len", "--num-prompts", "--concurrencies", "--repeats"):
        start = options.index(flag)
        end = next((index for index in range(start + 1, len(options)) if options[index].startswith("--")), len(options))
        del options[start:end]
    stage, args, control = GATE.parse_args(options)
    assert args.output_len == 32 and args.input_lens == [8192, 32768]
    assert args.num_prompts == 8 and args.concurrencies == [1, 2] and args.repeats == 3
    assert control.model_manifest.name == "model-manifest.json"
    groups, peak = GATE.make_plan(stage, args)
    assert len(groups) == 4 and peak == 65664
    assert all(len(group["cases"]) == 12 for group in groups)


def test_plan_keeps_all_documents_including_odd_concurrency_tail(tmp_path):
    path, options = fixture(tmp_path)
    stage, args, control = GATE.parse_args(options)
    groups, peak = GATE.make_plan(stage, args)
    assert peak == 128
    for group in groups:
        for case in group["cases"]:
            selected = [ordinal for batch in case["batches"] for ordinal in batch["ordinals"]]
            assert selected == [0, 1, 2]
            if case["concurrency"] == 2:
                assert [batch["ordinals"] for batch in case["batches"]] == [[0, 1], [2]]


def test_plan_rejects_insufficient_peak_capacity_and_repeated_source_documents(tmp_path):
    path, options = fixture(tmp_path)
    stage, args, control = GATE.parse_args(options)
    args.max_total_tokens = 127
    with pytest.raises(ValueError, match="token slots"):
        GATE.make_plan(stage, args)
    duplicate_root = tmp_path / "duplicate"
    duplicate_root.mkdir()
    path, options = fixture(duplicate_root, duplicate=True)
    stage, args, control = GATE.parse_args(options)
    with pytest.raises(ValueError, match="distinct source"):
        GATE.make_plan(stage, args)


def test_requires_workload_and_keeps_logprob_gate_at_most_002(tmp_path):
    path, options = fixture(tmp_path)
    position = options.index("--workload")
    del options[position:position + 2]
    with pytest.raises(ValueError, match="requires --workload"):
        GATE.parse_args(options)
    options += ["--workload", str(path), "--logprob-atol", "0.021"]
    with pytest.raises(ValueError, match="must not exceed"):
        GATE.parse_args(options)


def test_execution_and_independent_restore_validation_cover_every_document_and_same_scope(tmp_path, monkeypatch):
    path, options = fixture(tmp_path)
    server = Server(monkeypatch)
    assert GATE.main(options + ["--execute"]) == 0
    root = tmp_path / "result"
    report = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert len(server.starts) == len(server.stops) == 4
    assert sum(len(payload["input_ids"]) for payload in server.sent) == 144
    assert sum(ids is not None for ids in server.waited) == 120
    assert len({rid for payload in server.sent for rid in payload["rid"]}) == 144
    assert len(report["comparisons"]) == 56
    validated = GATE.validate_results(root)
    assert validated["status"] == "passed" and validated["requests"] == 144
    started = len(server.starts)
    assert GATE.main(options + ["--validate-results", str(root / "manifest.json")]) == 0
    assert len(server.starts) == started
    smaller = options.copy()
    smaller[smaller.index("--num-prompts") + 1] = "2"
    assert GATE.main(smaller + ["--validate-results", str(root / "manifest.json")]) == 1
    original_verifier = GATE.verify_target_model
    monkeypatch.setattr(GATE, "verify_target_model", lambda *args: original_verifier(*args) | {"source_commit": "1" * 40})
    assert GATE.main(options + ["--validate-results", str(root / "manifest.json")]) == 1
    monkeypatch.setattr(GATE, "verify_target_model", original_verifier)
    assert len(server.starts) == started
    # A resolved backend change is rejected independently of a success label.
    changed = copy.deepcopy(report)
    changed["groups"][0]["server_info"]["dsa_decode_backend"] = "triton"
    (root / "manifest.json").write_text(json.dumps(changed), encoding="utf-8")
    assert GATE.validate_results(root)["status"] == "failed"
    # Container paths can be restored on Windows without opening /results.
    remapped = copy.deepcopy(report)
    old_root = Path(report["settings"]["output_dir"])
    def linux_path(value):
        return "/results/baseline-real/" + Path(value).relative_to(old_root).as_posix()
    remapped["settings"]["output_dir"] = "/results/baseline-real"
    remapped["workload_snapshot"]["manifest_path"] = linux_path(remapped["workload_snapshot"]["manifest_path"])
    for group in remapped["groups"]:
        group["trace_dir"] = linux_path(group["trace_dir"])
        for case in group["cases"]:
            for batch in case["batches"]:
                batch["result_path"] = linux_path(batch["result_path"])
    (root / "manifest.json").write_text(json.dumps(remapped), encoding="utf-8")
    assert GATE.validate_results(root)["status"] == "passed"
    # An omitted raw tail is rejected even when the manifest still says success.
    batch = report["groups"][0]["cases"][0]["batches"][-1]
    raw_path = Path(batch["result_path"])
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw["responses"] = []
    raw_path.write_text(json.dumps(raw), encoding="utf-8")
    assert GATE.validate_results(root)["status"] == "failed"


def test_same_path_repeat_divergence_is_a_failure_without_a_cross_storage_pair():
    reference = dict(id="cpu-r0", input_len=8192, concurrency=2, repeat=0,
                     execution_status="success", status="success", documents=[{"source_id": "doc"}],
                     normalized_outputs=[dict(tokens=[7], logprobs=[-0.1])])
    changed = copy.deepcopy(reference)
    changed.update(id="cpu-r1", repeat=1, normalized_outputs=[dict(tokens=[8], logprobs=[-0.1])])
    manifest = {"groups": [dict(variant="cpu", eager=True, status="success", cases=[reference, changed])]}
    assert GATE.compare_cases(manifest, 0.02) is False
    assert changed["status"] == "failed"
    assert manifest["comparisons"][0]["kind"] == "same_path_repeat"


@pytest.mark.parametrize("control,value", [("dsa_topk_backend", "torch"),
                                          ("SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC", "0"),
                                          ("SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK", "large")])
def test_actual_topk_backend_and_deterministic_environment_are_mandatory(tmp_path, monkeypatch, control, value):
    path, options = fixture(tmp_path)
    stage, args, model_control = GATE.parse_args(options)
    server = Server(monkeypatch)
    group = GATE.make_plan(stage, args)[0][0]
    args.output_dir.mkdir()
    server.start(args, group["server_command"], None, trace_dir=group["trace_dir"])
    info = server.request(args.port, "get_server_info")
    identity = GATE.verify_target_model(stage, args, model_control.model_manifest)
    assert GATE.verify_server_info(info, stage, args, group, identity) is False
    if control == "dsa_topk_backend":
        info[control] = value
    else:
        identity["environment"][control] = value
    with pytest.raises(ValueError, match="TopK|dsa_topk_backend"):
        GATE.verify_server_info(info, stage, args, group, identity)


@pytest.mark.parametrize("variant", ["cpu", "hbm"])
@pytest.mark.parametrize("control,value", [("enable_deterministic_inference", False),
                                          ("enable_deterministic_inference", None),
                                          ("enable_deterministic_inference", 1),
                                          ("linear_attn_backend", "flashinfer"),
                                          ("linear_attn_prefill_backend", "flashinfer")])
def test_requested_global_determinism_requires_actual_flag_and_triton_gdn(tmp_path, monkeypatch, variant, control, value):
    path, options = fixture(tmp_path)
    stage, args, model_control = GATE.parse_args(options)
    assert "--enable-deterministic-inference" in stage["server_args"]
    server = Server(monkeypatch)
    group = next(group for group in GATE.make_plan(stage, args)[0]
                 if group["variant"] == variant and group["eager"])
    args.output_dir.mkdir()
    server.start(args, group["server_command"], None, trace_dir=group["trace_dir"])
    info = server.request(args.port, "get_server_info")
    identity = GATE.verify_target_model(stage, args, model_control.model_manifest)
    assert GATE.verify_server_info(info, stage, args, group, identity) is False
    if value is None:
        info.pop(control)
    else:
        info[control] = value
    with pytest.raises(ValueError, match=control):
        GATE.verify_server_info(info, stage, args, group, identity)


@pytest.mark.parametrize("failure", ["token", "logprob", "nan", "tail", "id", "idle", "graph", "exception"])
def test_any_request_trace_or_comparison_failure_is_saved_and_returns_nonzero(tmp_path, monkeypatch, failure):
    path, options = fixture(tmp_path)
    server = Server(monkeypatch, failure)
    assert GATE.main(options + ["--execute"]) == 1
    report = json.loads((tmp_path / "result/manifest.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert len(server.starts) == len(server.stops) == 4
    raws = [json.loads(path.read_text(encoding="utf-8")) for path in (tmp_path / "result/raw").glob("*.json")]
    assert raws and all(raw["payload"]["input_ids"] for raw in raws)
    if failure in ("token", "logprob"):
        assert any(comparison["status"] == "failed" for comparison in report["comparisons"])
        assert all(raw["responses"] for raw in raws)
    else:
        assert any(raw["status"] == "failed" for raw in raws)
    assert GATE.validate_results(tmp_path / "result")["status"] == "failed"
