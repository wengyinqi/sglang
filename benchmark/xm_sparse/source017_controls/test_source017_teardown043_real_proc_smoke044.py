"""One real Linux small-PGID smoke; never a GPU or full-Qwen RAM test."""

import json
import os
import sys
from pathlib import Path

import pytest

import source017_teardown043_real_proc_smoke044 as SMOKE


@pytest.mark.skipif(
    sys.platform != "linux", reason="Actual /proc/owned-PGID smoke requires Linux"
)
@pytest.mark.parametrize(
    "leader_exited", [False, True], ids=["live_leader", "leader_exit_leaf_survival"]
)
def test_actual_proc_owned_group_native_stop_and_small_NUMA1_restore(
    tmp_path, leader_exited
):
    source = Path(os.environ["XM_FROZEN_SOURCE_ROOT"])
    output = tmp_path / "real-owned-PGID-smoke044"
    result = SMOKE.run_smoke(source, output, leader_exited=leader_exited)
    assert result["status"] == "passed_CPU_only_real_proc_small_group"
    assert result["total_explicit_child_allocation_bytes"] == 64 << 20
    assert result["actual_GPU_query_proven"] is False
    assert result["real_model_RAM_gate_proven"] is False
    target = Path(os.environ["XM_TEARDOWN_SMOKE_COPY_DIR"]) / (
        "leader_exit_leaf_survival" if leader_exited else "live_leader"
    )
    target.parent.mkdir(exist_ok=True)
    target.mkdir(exist_ok=False)
    for path in output.iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    saved = json.loads((target / "real-proc-smoke044.json").read_text())
    assert saved["original_stop_return_preserved"] is True
    assert saved["leader_exited_before_original_stop"] is leader_exited
