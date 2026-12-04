"""CPU-only classification and same-phase Dense memory-delta contracts."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
for name in ("phase1_campaign", "phase1_diagnostics"):
    if name not in sys.modules:
        dependency = importlib.util.spec_from_file_location(
            name, ROOT / f"benchmark/xm_sparse/{name}.py"
        )
        module = importlib.util.module_from_spec(dependency)
        sys.modules[name] = module
        dependency.loader.exec_module(module)
spec = importlib.util.spec_from_file_location(
    "phase1_memory_matrix_under_test", ROOT / "benchmark/xm_sparse/memory_matrix.py"
)
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)


CATEGORIES = (
    "model_bytes",
    "cache_bytes",
    "unique_backend_bytes",
    "graph_io_bytes",
    "other_bytes",
)


def allocation(group, size, *aliases):
    return {
        "allocation_group": group,
        "storage_bytes": size,
        "alias_names": list(aliases),
    }


def inventory(*allocations):
    return {
        "named_torch_bytes": sum(row["storage_bytes"] for row in allocations),
        "allocations": list(allocations),
    }


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("model_parameters.layer.weight", "model_bytes"),
        ("model_buffers.rope", "model_bytes"),
        ("kv_pool.k", "cache_bytes"),
        ("request_pool.req_to_token", "cache_bytes"),
        ("allocator.free_pages", "cache_bytes"),
        ("hisparse.device_locs", "cache_bytes"),
        ("quest.page_k_bounds", "cache_bytes"),
        ("quest_summary_tier.stage_bounds", "cache_bytes"),
        ("backing_descriptors.ptrs", "cache_bytes"),
        ("attention_backend.workspace", "unique_backend_bytes"),
        ("attention_backend_provider.split_partial", "unique_backend_bytes"),
        ("graph_runner.output_ids", "graph_io_bytes"),
        ("runner_buffers.input_ids", "other_bytes"),
        ("unclassified.scratch", "other_bytes"),
    ],
)
def test_named_allocation_classifies_owner_prefix_once(alias, expected):
    result = M.allocation_categories(inventory(allocation(0, 128, alias)))
    assert set(result) == set(CATEGORIES)
    assert result[expected] == 128
    assert sum(result.values()) == 128
    assert all(value == 0 for key, value in result.items() if key != expected)


@pytest.mark.parametrize(
    "aliases,expected",
    [
        (("attention_backend.plan", "hisparse.plan"), "cache_bytes"),
        (("hisparse.k", "model_parameters.shared"), "model_bytes"),
        (("graph_runner.io", "attention_backend.workspace"), "unique_backend_bytes"),
        (("runner_buffers.io", "graph_runner.io"), "graph_io_bytes"),
        (("graph_runner.io", "quest_summary_tier.stage"), "cache_bytes"),
        (("attention_backend.workspace", "model_buffers.shared"), "model_bytes"),
    ],
)
def test_shared_alias_storage_uses_priority_without_double_counting(aliases, expected):
    result = M.allocation_categories(inventory(allocation(0, 256, *aliases)))
    assert result[expected] == 256
    assert sum(result.values()) == 256


def test_alias_order_does_not_change_global_allocation_category():
    left = allocation(0, 256, "graph_runner.io", "attention_backend.plan", "quest.plan")
    right = copy.deepcopy(left)
    right["alias_names"].reverse()
    assert M.allocation_categories(inventory(left)) == M.allocation_categories(
        inventory(right)
    )


def test_category_totals_conserve_unique_named_storage_inventory():
    rows = inventory(
        allocation(0, 1000, "model_parameters.weight"),
        allocation(1, 200, "kv_pool.k", "attention_backend.plan"),
        allocation(2, 50, "attention_backend.workspace"),
        allocation(3, 30, "graph_runner.output"),
        allocation(4, 20, "runner_buffers.ids"),
    )
    result = M.allocation_categories(rows)
    assert result == dict(zip(CATEGORIES, (1000, 200, 50, 30, 20)))
    assert sum(result.values()) == rows["named_torch_bytes"] == 1300


def test_external_RM_allocation_stays_outside_Torch_categories():
    rows = inventory(allocation(0, 100, "quest_summary_tier.stage"))
    rows["named_external_hbm_bytes"] = 10000
    rows["external_native_allocations"] = {"allocated_prefetch_rm_hbm_bytes": 10000}
    result = M.allocation_categories(rows)
    assert result["cache_bytes"] == 100
    assert sum(result.values()) == 100


def test_reported_named_total_disagreement_is_rejected():
    rows = inventory(allocation(0, 100, "kv_pool.k"))
    rows["named_torch_bytes"] = 101
    with pytest.raises(ValueError):
        M.allocation_categories(rows)


NUMERIC_FIELDS = (
    "named_cache_bytes",
    "unique_backend_bytes",
    "external_rm_hbm_bytes",
    "graph_pool_allocated_bytes",
    "allocated_bytes",
    "reserved_bytes",
    "peak_allocated_bytes",
    "nvml_gpu_total_mib",
)


def phase_row(arm, phase, values):
    return {
        "arm_alias": arm,
        "phase": phase,
        "boundary": "after",
        **dict(zip(NUMERIC_FIELDS, values)),
    }


def test_each_phase_delta_uses_its_own_Dense_reference():
    rows = [
        phase_row("dense", "initialization", (100, 20, 0, 0, 200, 300, 250, 400)),
        phase_row("baseline", "initialization", (150, 30, 40, 10, 300, 500, 450, 550)),
        phase_row("dense", "stable_decode", (150, 30, 0, 500, 600, 800, 1000, 1200)),
        phase_row("baseline", "stable_decode", (180, 25, 40, 450, 700, 900, 950, 1100)),
    ]
    result = M.compare_to_dense(rows)
    by_case = {(row["arm_alias"], row["phase"]): row for row in result}
    for phase in ("initialization", "stable_decode"):
        assert by_case[("dense", phase)]["relative_dense_delta"] == dict.fromkeys(
            NUMERIC_FIELDS, 0
        )
    assert by_case[("baseline", "initialization")]["relative_dense_delta"] == dict(
        zip(NUMERIC_FIELDS, (50, 10, 40, 10, 100, 200, 200, 150))
    )
    assert by_case[("baseline", "stable_decode")]["relative_dense_delta"] == dict(
        zip(NUMERIC_FIELDS, (30, -5, 40, -50, 100, 100, -50, -100))
    )


def test_graph_pool_allocator_peaks_and_NVML_are_separate_observations():
    rows = [
        phase_row("dense", "stable_decode", (100, 20, 0, 5000, 200, 300, 9000, 1000)),
        phase_row("combined", "stable_decode", (80, 10, 50, 10000, 250, 350, 12000, 1100)),
    ]
    result = M.compare_to_dense(rows)
    changed = next(row for row in result if row["arm_alias"] == "combined")
    assert changed["named_cache_bytes"] == 80
    assert changed["unique_backend_bytes"] == 10
    assert changed["external_rm_hbm_bytes"] == 50
    assert changed["graph_pool_allocated_bytes"] == 10000
    assert changed["peak_allocated_bytes"] == 12000
    assert changed["relative_dense_delta"]["named_cache_bytes"] == -20
    assert changed["relative_dense_delta"]["graph_pool_allocated_bytes"] == 5000
    assert changed["relative_dense_delta"]["peak_allocated_bytes"] == 3000


@pytest.mark.parametrize("fault", ["missing", "duplicate"])
def test_missing_or_duplicate_Dense_phase_reference_is_rejected(fault):
    dense = phase_row("dense", "initialization", (100, 20, 0, 0, 200, 300, 250, 400))
    other = phase_row("baseline", "initialization", (150, 30, 40, 10, 300, 500, 450, 550))
    rows = [other] if fault == "missing" else [dense, copy.deepcopy(dense), other]
    with pytest.raises(ValueError):
        M.compare_to_dense(rows)


def test_Dense_reference_from_another_phase_cannot_fill_missing_phase():
    rows = [
        phase_row("dense", "initialization", (100, 20, 0, 0, 200, 300, 250, 400)),
        phase_row("combined", "stable_decode", (180, 25, 40, 450, 700, 900, 950, 1100)),
    ]
    with pytest.raises(ValueError):
        M.compare_to_dense(rows)


@pytest.mark.parametrize("field", ["graph_pool_allocated_bytes", "nvml_gpu_total_mib"])
@pytest.mark.parametrize("missing_arm", ["dense", "combined", "both"])
def test_unobserved_Dense_or_path_metric_retains_unknown_delta(field, missing_arm):
    rows = [
        phase_row("dense", "stable_decode", (100, 20, 0, 5000, 200, 300, 9000, 1000)),
        phase_row("combined", "stable_decode", (80, 10, 50, 10000, 250, 350, 12000, 1100)),
    ]
    for row in rows:
        if row["arm_alias"] == missing_arm or missing_arm == "both":
            row[field] = None
    result = M.compare_to_dense(rows)
    changed = next(row for row in result if row["arm_alias"] == "combined")
    assert changed["relative_dense_delta"][field] is None
    assert changed[field] == rows[1][field]
    assert changed["relative_dense_delta"]["named_cache_bytes"] == -20


def test_same_phase_before_and_after_use_their_own_Dense_boundary():
    rows = [
        phase_row("dense", "stable_decode", (100, 20, 0, 5000, 200, 300, 9000, 1000)),
        phase_row("dense", "stable_decode", (200, 20, 0, 5000, 200, 300, 9000, 1000)),
        phase_row("combined", "stable_decode", (110, 20, 0, 5000, 200, 300, 9000, 1000)),
        phase_row("combined", "stable_decode", (250, 20, 0, 5000, 200, 300, 9000, 1000)),
    ]
    rows[0]["boundary"] = rows[2]["boundary"] = "before"
    result = M.compare_to_dense(rows)
    changed = {row["boundary"]: row for row in result if row["arm_alias"] == "combined"}
    assert changed["before"]["relative_dense_delta"]["named_cache_bytes"] == 10
    assert changed["after"]["relative_dense_delta"]["named_cache_bytes"] == 50


def test_Dense_from_another_boundary_cannot_fill_missing_reference():
    rows = [
        phase_row("dense", "stable_decode", (100, 20, 0, 5000, 200, 300, 9000, 1000)),
        phase_row("combined", "stable_decode", (110, 20, 0, 5000, 200, 300, 9000, 1000)),
    ]
    rows[0]["boundary"] = "before"
    with pytest.raises(ValueError):
        M.compare_to_dense(rows)
