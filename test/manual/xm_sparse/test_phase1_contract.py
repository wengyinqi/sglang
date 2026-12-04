"""Portable negative controls for phase1 planning and native raw receipts."""

import copy
import hashlib
import importlib.util
import io
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = ROOT / "benchmark/xm_sparse"
spec = importlib.util.spec_from_file_location(
    "phase1_campaign", DIRECTORY / "phase1_campaign.py"
)
PLAN = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = PLAN
spec.loader.exec_module(PLAN)
spec = importlib.util.spec_from_file_location(
    "phase1_review_contract", DIRECTORY / "phase1_review.py"
)
REVIEW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(REVIEW)


def options(phase):
    return SimpleNamespace(
        phase=phase,
        model="/models/qwen",
        workload=Path("/data/frozen/workload.json"),
        output_dir=Path("/results/phase1"),
        batch_size=4,
        output_len=None,
        max_total_tokens=None,
        port=31001,
        correctness_campaign=None,
        execute=False,
    )


def option_value(arguments, name):
    return arguments[arguments.index(name) + 1]


def test_plan_defaults_keep_core_and_native_arms():
    arguments = PLAN.make_arguments(options("performance"))
    assert option_value(arguments, "--output-len") == "512"
    assert option_value(arguments, "--max-total-tokens") == "98304"
    assert option_value(arguments, "--capacity-ratio") == "2"
    assert option_value(arguments, "--num-prompts") == "4"
    assert option_value(arguments, "--repeats") == "3"
    assert "--execute" not in arguments
    assert len(PLAN.ARMS) == 6 and len(PLAN.PAIRS) == 8
    assert all(arm in arguments for arm in PLAN.ARMS.values())
    assert PLAN.phase1_contract(4)["model_core_commit"] == PLAN.CORE_COMMIT


def test_plan_includes_fusion_pair_under_identical_native_prefetch():
    pair = (PLAN.ARMS["native-prefetch"], PLAN.ARMS["combined"])
    assert pair in PLAN.PAIRS
    assert pair in PLAN.phase1_contract(4)["comparison_pairs"]


def test_correctness_has_four_equal_long_inputs_and_cross_page_output():
    arguments = PLAN.make_arguments(options("correctness"))
    start = arguments.index("--input-lens") + 1
    end = arguments.index("--concurrencies")
    assert arguments[start:end] == ["16384"] * 4
    assert option_value(arguments, "--output-len") == "80"


def samples():
    return [
        {
            "arm": arm,
            "repeat": repeat,
            "input_len": 16384,
            "client_concurrency": 4,
            "graph_enabled": True,
            "actual_decode_batch_distribution": {"4": 511},
            "_intervals": {
                ((0, 1, 2, 3), (ordinal,) * 4): {"actual_batch_size": 4}
                for ordinal in range(16)
            },
        }
        for arm in PLAN.ARMS.values()
        for repeat in range(3)
    ]


def test_complete_same_batch_contract_passes():
    REVIEW.validate_samples(samples(), batch=4, output_len=512)


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "shrinking", "eager", "context", "interval"]
)
def test_same_batch_negative_controls(change):
    rows = samples()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif change == "shrinking":
        rows[0]["actual_decode_batch_distribution"] = {"4": 510, "3": 1}
    elif change == "eager":
        rows[0]["graph_enabled"] = False
    elif change == "context":
        rows[0]["input_len"] = 8192
    else:
        next(iter(rows[0]["_intervals"].values()))["actual_batch_size"] = 3
    with pytest.raises(ValueError):
        REVIEW.validate_samples(rows, batch=4, output_len=512)


def capacity(protected=False):
    publications, copies, waits = 2, 3, (2 if protected else 0)
    return {
        "xm_quest_summary_offload": {
            "mechanism": "gpu_commands_cpu_batch_publication",
            "command_producer": "gpu_commands",
            "publication_backend": "hopper_rm_gpfifo",
            "doorbell_backend": "hopper_usermode_mmio",
            "native_graph_count": 0,
            "segment_bytes": 1048576,
            "priority_enabled": protected,
            "prefetch_mode": "lookahead",
            "priority_mechanism": "ce_gpu_command_semaphore_gate",
            "counters": {
                "errors": 0,
                "gpu_errors": 0,
                "host_batch_api_calls": 0,
                "cpu_publication_batches": publications,
                "doorbell_writes": publications,
                "submitted_batches": publications,
                "completed_batches": publications,
                "requested_bytes": 512,
                "submitted_bytes": 512,
                "completed_bytes": 512,
                "gpu_generated_copy_commands": copies,
                "gpu_generated_checkpoint_commands": waits,
                "gpu_generated_command_dwords": 14 * publications
                + 9 * copies
                + 6 * waits,
                "attention_pauses": 2 if protected else 0,
                "attention_resumes": 2 if protected else 0,
            },
        }
    }


@pytest.mark.parametrize("protected", [False, True])
def test_native_receipt_distinguishes_wait_commands(protected):
    arm = PLAN.ARMS["protected-combined" if protected else "combined"]
    result = REVIEW.native_transfer_receipt(capacity(protected), arm)
    assert result["transport"] == "gpu_commands_cpu_batch_publication"


@pytest.mark.parametrize(
    "field",
    [
        "doorbell_writes",
        "completed_bytes",
        "gpu_generated_command_dwords",
        "host_batch_api_calls",
        "attention_resumes",
    ],
)
def test_native_counter_failures_rejected(field):
    record = capacity(True)
    record["xm_quest_summary_offload"]["counters"][field] += 1
    with pytest.raises(ValueError):
        REVIEW.native_transfer_receipt(record, PLAN.ARMS["protected-combined"])


def test_graph_transport_fallback_rejected():
    record = capacity()
    record["xm_quest_summary_offload"]["native_graph_count"] = 1
    with pytest.raises(ValueError):
        REVIEW.native_transfer_receipt(record, PLAN.ARMS["combined"])


def test_baseline_has_no_offload_owner():
    assert REVIEW.native_transfer_receipt({}, "baseline") is None
    with pytest.raises(ValueError):
        REVIEW.native_transfer_receipt(capacity(), "baseline")


def test_Windows_portable_plan_retains_actual_raw_source_fingerprint(monkeypatch):
    observed = {"files": PLAN.CORE_FINGERPRINT["files"], "sha256": "f" * 64}
    monkeypatch.setattr(
        PLAN, "canonical_git_fingerprint", lambda: copy.deepcopy(PLAN.CORE_FINGERPRINT)
    )
    binding = PLAN.source_binding(observed, execute=False, platform="win32")
    assert binding["actual_worktree_fingerprint"] == observed
    assert binding["actual_worktree_fingerprint"] != PLAN.CORE_FINGERPRINT


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_execution_requires_exact_raw_source_even_if_git_canonical_matches(
    monkeypatch, platform
):
    observed = {"files": PLAN.CORE_FINGERPRINT["files"], "sha256": "f" * 64}
    monkeypatch.setattr(
        PLAN, "canonical_git_fingerprint", lambda: copy.deepcopy(PLAN.CORE_FINGERPRINT)
    )
    with pytest.raises(ValueError):
        PLAN.source_binding(observed, execute=True, platform=platform)


def test_nonWindows_plan_requires_exact_raw_source(monkeypatch):
    observed = {"files": PLAN.CORE_FINGERPRINT["files"], "sha256": "f" * 64}
    monkeypatch.setattr(
        PLAN, "canonical_git_fingerprint", lambda: copy.deepcopy(PLAN.CORE_FINGERPRINT)
    )
    with pytest.raises(ValueError):
        PLAN.source_binding(observed, execute=False, platform="linux")


def test_Windows_plan_rejects_wrong_canonical_git_fingerprint(monkeypatch):
    observed = {"files": PLAN.CORE_FINGERPRINT["files"], "sha256": "f" * 64}
    monkeypatch.setattr(PLAN, "canonical_git_fingerprint", lambda: observed)
    with pytest.raises(ValueError):
        PLAN.source_binding(observed, execute=False, platform="win32")


def test_exact_raw_source_binding_retains_observed_bytes(monkeypatch):
    def should_not_need_git():
        raise AssertionError("Exact raw source should not require Git fallback")

    monkeypatch.setattr(PLAN, "canonical_git_fingerprint", should_not_need_git)
    binding = PLAN.source_binding(
        copy.deepcopy(PLAN.CORE_FINGERPRINT), execute=True, platform="linux"
    )
    assert binding["actual_worktree_fingerprint"] == PLAN.CORE_FINGERPRINT


@pytest.fixture
def canonical_git_fixture(tmp_path, monkeypatch):
    name, blob = "python/sglang/a.py", b"value = 1\n"
    local = tmp_path / name
    local.parent.mkdir(parents=True)
    local.write_bytes(blob.replace(b"\n", b"\r\n"))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:") as source:
        member = tarfile.TarInfo(name)
        member.size = len(blob)
        source.addfile(member, io.BytesIO(blob))

    def archived_blobs(command, **kwargs):
        assert command == [
            "git", "archive", "--format=tar", PLAN.CORE_COMMIT, "python/sglang"
        ]
        assert kwargs["cwd"] == tmp_path
        assert kwargs["check"] is True and kwargs["capture_output"] is True
        return SimpleNamespace(stdout=archive.getvalue())

    monkeypatch.setattr(PLAN, "ROOT", tmp_path)
    monkeypatch.setattr(PLAN.subprocess, "run", archived_blobs)
    digest = hashlib.sha256()
    digest.update(name.encode() + b"\0")
    digest.update(hashlib.sha256(blob).digest())
    return tmp_path, local, {"files": 1, "sha256": digest.hexdigest()}


def test_canonical_git_fingerprint_hashes_git_blobs_when_local_EOL_is_CRLF(
    canonical_git_fixture,
):
    _, local, expected = canonical_git_fixture
    assert b"\r\n" in local.read_bytes()
    assert PLAN.canonical_git_fingerprint() == expected


@pytest.mark.parametrize("change", ["contents", "extra_core_file"])
def test_canonical_git_fingerprint_rejects_non_EOL_worktree_changes(
    canonical_git_fixture, change
):
    root, local, _ = canonical_git_fixture
    if change == "contents":
        local.write_bytes(b"value = 2\r\n")
    else:
        (root / "python/sglang/extra.cpp").write_bytes(b"int added;\n")
    with pytest.raises(ValueError):
        PLAN.canonical_git_fingerprint()
