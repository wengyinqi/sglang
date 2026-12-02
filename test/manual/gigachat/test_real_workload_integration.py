"""Offline report integration over complete fake-server gate evidence.

These fixtures exercise saved input/response/trace validation and campaign
identity checks; they are not real model or GPU results.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HELPERS = load("gigachat_real_gate_integration_helpers", "test/manual/gigachat/test_real_workload_correctness.py")
SUMMARY = load("gigachat_real_gate_summary_integration", "benchmark/gigachat4/summarize_results.py")


@pytest.fixture(scope="module")
def complete_campaign(tmp_path_factory):
    directory = tmp_path_factory.mktemp("complete-real-gate")
    workload, options = HELPERS.fixture(directory)
    root = directory / "campaign"
    root.mkdir()
    snapshot = root / "model-snapshot.json"
    snapshot.write_text('{"kind":"cpu_test_fixture","content":"target snapshot"}\n', encoding="utf-8")
    options[options.index("--model-manifest") + 1] = str(snapshot)
    options[options.index("--output-dir") + 1] = str(root / "real-workload-correctness")
    monkeypatch = pytest.MonkeyPatch()
    try:
        server = HELPERS.Server(monkeypatch)
        assert HELPERS.GATE.main(options + ["--execute"]) == 0
        assert len(server.starts) == 4
    finally:
        monkeypatch.undo()
    (root / "performance").mkdir()
    (root / "performance/manifest.json").write_text(json.dumps({"runtime": {"git_commit": "0" * 40}}), encoding="utf-8")
    return root


@pytest.fixture
def campaign(tmp_path, complete_campaign):
    root = tmp_path / "campaign"
    shutil.copytree(complete_campaign, root)
    return root


def test_summary_accepts_complete_gate_with_matching_snapshot_and_source(campaign):
    result = SUMMARY.real_workload_status(campaign)
    assert result["status"] == "success" and result["required"] is True
    verified = result["verification"]
    assert verified["status"] == "passed" and verified["requests"] == 144
    assert len(verified["comparisons"]) == 56


def test_summary_rejects_a_different_campaign_model_snapshot(campaign):
    (campaign / "model-snapshot.json").write_text('{"changed":"snapshot"}\n', encoding="utf-8")
    result = SUMMARY.real_workload_status(campaign)
    assert result["status"] == "invalid" and result["required"] is True
    assert "model snapshot differ" in result["reason"]


def test_summary_rejects_a_different_performance_source_commit(campaign):
    (campaign / "performance/manifest.json").write_text(json.dumps({"runtime": {"git_commit": "1" * 40}}), encoding="utf-8")
    result = SUMMARY.real_workload_status(campaign)
    assert result["status"] == "invalid" and result["required"] is True
    assert "source commits differ" in result["reason"]


def test_summary_resolves_a_linux_absolute_retry_pointer_inside_restored_campaign(campaign):
    name = "real-workload-correctness-retry-cap003"
    shutil.copytree(campaign / "real-workload-correctness", campaign / name)
    (campaign / "real-workload-correctness-result.path").write_text(
        f"/home/user/Workspace/mpu/results/baseline-004/{name}\n", encoding="utf-8"
    )
    result = SUMMARY.real_workload_status(campaign)
    assert result["status"] == "success" and result["required"] is True
    assert Path(result["evidence"]["path"]).parent.name == name


def test_old_baseline_without_real_gate_is_not_recorded_and_not_required(tmp_path):
    result = SUMMARY.real_workload_status(tmp_path)
    assert result == {"status": "not_recorded", "required": False}
