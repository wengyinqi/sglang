"""Independent physical-cap v1 contracts; source017 and frozen060/042 unchanged.

Candidate page scans are CPU source/owner arithmetic. Only fresh actual Graph
allocation calibration can freeze a cap; every later pressure snapshot still
must pass the unchanged named8GiB ceiling and same-R backend calibration.
"""

import json
from pathlib import Path

import source017_capacity_raw_review042 as RAW

R_VALUES = (14, 15, 16, 17)
ARMS = ("baseline", "fused", "combined")
BUDGET = 8 << 30
PAGE = 64
CELL = 98304


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_R(R):
    require(
        type(R) is int and R in R_VALUES,
        "Physical-cap v1 covers exact R14/R15/R16/R17 only",
    )
    return R


def validate_cap(cap):
    require(
        type(cap) is int and 0 < cap <= 98304 and cap % PAGE == 0,
        "Explicit physical cap must be positive64-token pages and at most98304",
    )
    return cap


def actual_cache_function(capacity, *, R, arm):
    """Derive a page-size function from each actual clear/idle owner snapshot."""
    validate_R(R)
    require(arm in ARMS, "Unknown physical-cap arm")
    reviewed = RAW.review_inventory(capacity, arm=arm, R=R)
    T = validate_cap(reviewed["physical_KV_slots"])
    shapes = capacity["gpu_memory_ledger"]["named_compute_shapes"]
    changing = {f"kv.{kind}[{layer}]" for kind in ("k", "v") for layer in range(48)}
    changing |= {
        "capacity_dependent.logical_to_physical",
        "capacity_dependent.allocator_mapping_alias",
        "allocator_dynamic.logical.free_pages",
        "allocator_dynamic.logical.release_pages",
        "allocator_dynamic.physical.free_pages",
        "allocator_dynamic.physical.release_pages",
    }
    require(
        all(name in shapes for name in changing), "Source-sized variable owners missing"
    )
    mapping = shapes["capacity_dependent.logical_to_physical"]
    require(
        mapping["shape"] == [8 * T + 65]
        and mapping["dtype"] == "torch.int64"
        and mapping["storage_bytes"] == 8 * (8 * T + 65),
        "Actual logical-map capacity formula differs",
    )
    alias = shapes["capacity_dependent.allocator_mapping_alias"]
    require(alias == mapping, "Logical-map owner alias no longer exact")
    for pool, expected in (("logical", 8 * T // 64), ("physical", T // 64)):
        free = shapes[f"allocator_dynamic.{pool}.free_pages"]
        release = shapes[f"allocator_dynamic.{pool}.release_pages"]
        require(
            free["shape"] == [expected]
            and free["dtype"] == "torch.int64"
            and free["stride"] == [1]
            and free["storage_offset"] == 0
            and free["storage_bytes"] == expected * 8
            and release["shape"] == [0]
            and release["dtype"] == "torch.int64"
            and release["storage_bytes"] == 0,
            "Only actual clear/idle full allocator owners support this capacity projection",
        )
    variable_groups = {shapes[name]["allocation_group"] for name in changing}
    fixed = 0
    fixed_groups = []
    for group in reviewed["allocation_groups"]:
        if not group["allocation_group"].startswith("cache:"):
            continue
        number = int(group["allocation_group"].split(":")[1])
        if number not in variable_groups:
            require(
                not any(name in changing for name in group["alias_names"]),
                "Variable owner aliases a fixed group",
            )
            fixed += group["bytes"]
            fixed_groups.append(group)
        else:
            require(
                all(name in changing for name in group["alias_names"]),
                "Capacity-varying owner aliases unexpected fixed storage",
            )

    # Source allocator.py clear and hisparse_memory_pool.py mapping allocation;
    # physical K/V owners include64 dummy tokens per layer, counted96 times.
    def evaluate(cap):
        validate_cap(cap)
        return fixed + (cap + 64) * CELL + 8 * (8 * cap + 65) + cap + cap // 8

    require(
        evaluate(T) == reviewed["measured_cache_bytes"],
        "Source-sized actual owner function does not exactly reproduce observed cache",
    )
    return {
        "fixed_named_cache_bytes": fixed,
        "fixed_allocation_groups": fixed_groups,
        "original_physical_tokens": T,
        "original_cache_bytes": reviewed["measured_cache_bytes"],
        "original_backend_unique_bytes": reviewed["measured_unique_backend_bytes"],
        "formula": "fixed + (cap+64)*98304 + 8*(8*cap+65) + cap + cap/8",
        "cache_bytes_per64token_page": 64 * CELL + 64 * 64 + 64 + 8,
        "source_KV_padding_tokens": 64,
        "measured_raw_owner_function": True,
    }, evaluate


def derive_candidates(arm_snapshots, *, R):
    validate_R(R)
    require(
        set(arm_snapshots) == set(ARMS),
        "Same-R actual snapshots from all three arms required",
    )
    arms = {}
    for arm in ARMS:
        rows = arm_snapshots[arm]
        require(isinstance(rows, list) and rows, "Missing actual same-R snapshots")
        functions = [actual_cache_function(capacity, R=R, arm=arm) for capacity in rows]
        require(
            all(item[0]["original_physical_tokens"] == 98304 for item in functions),
            "Candidate source must be same-R uncapped98304 calibration, never old budget-failed pressure",
        )
        backend = max(item[0]["original_backend_unique_bytes"] for item in functions)
        require(
            type(backend) is int and 0 <= backend < BUDGET,
            "Same-R backend calibration exhausts8GiB",
        )
        configured = BUDGET - backend
        pages = []
        for cap in range(64, 98305, 64):
            cache = max(evaluate(cap) for _, evaluate in functions)
            pages.append(
                {
                    "max_total_tokens_cap": cap,
                    "predicted_cache_max_bytes": cache,
                    "calibrated_backend_bytes": backend,
                    "configured_cache_budget_bytes": configured,
                    "predicted_total_max_bytes": cache + backend,
                    "predicted_headroom_bytes": BUDGET - cache - backend,
                    "predicted_fits": cache <= configured,
                }
            )
        fitting = [row for row in pages if row["predicted_fits"]]
        require(fitting, "No candidate physical-cap page fits unchanged8GiB")
        selected = fitting[-1]
        arms[arm] = {
            **selected,
            "same_R_actual_inventory_observations": len(rows),
            "inventory_functions": [item for item, _ in functions],
            "page_scan": pages,
            "actual_safe_cap_verified": False,
            "actual_allocation_calibration_required": True,
        }
    return {
        "kind": "source017_physical_cap_CPU_candidate_scan_v1",
        "status": "candidates_pending_actual_allocation_calibration",
        "R": R,
        "source_marker": RAW.MARKER,
        "source_core": RAW.CORE,
        "source_benchmark": RAW.BENCHMARK_CORE,
        "fixed_named_total_ceiling_bytes": BUDGET,
        "arms": arms,
        "GPU_execution": False,
        "capacity_result": False,
        "performance_result": False,
        "scope": "64-token page scan from source017 sizing of every actual same-R clear/idle named-owner snapshot. This proposes cap values; no fresh allocation or pressure outcome is inferred.",
    }


def review_actual_allocation_observations(trace, *, R, arm, cap, backend):
    validate_R(R)
    validate_cap(cap)
    require(
        type(backend) is int and 0 <= backend < BUDGET,
        "Exact same-R backend calibration required",
    )
    configured = BUDGET - backend
    capacities = [row["capacity"] for row in trace if row.get("type") == "capacity"]
    require(
        capacities
        and all(
            type(capacity.get("used_slots")) is int
            and capacity["used_slots"] == 0
            and type(capacity.get("reserved_slots")) is int
            and capacity["reserved_slots"] == 0
            for capacity in capacities
        ),
        "Allocation-only calibration requires every actual idle used/reserved slot count to be exact integer0",
    )
    observations = RAW.review_observations(
        trace, arm=arm, R=R, configured=configured, calibrated=backend
    )
    require(
        all(row["physical_KV_slots"] == cap for row in observations),
        "Actual physical KV allocation differs from explicit cap; preserve failure, do not freeze or adjust cap",
    )
    return {
        "kind": "source017_physical_cap_actual_allocation_inventory_v1",
        "status": "passed_all_actual_idle_owner_snapshots",
        "R": R,
        "arm": arm,
        "max_total_tokens_cap": cap,
        "actual_physical_KV_slots": cap,
        "calibrated_backend_bytes": backend,
        "configured_cache_budget_bytes": configured,
        "named_total_ceiling_bytes": BUDGET,
        "observations": observations,
        "GPU_model_measurement": True,
        "capacity_result": False,
        "performance_result": False,
        "scope": "Fresh actual allocation/health idle-owner observation only; not full512 correctness, pressure capacity, active-phase peak or performance.",
    }


def validate_frozen_allocation_review(value, *, R):
    validate_R(R)
    require(
        value.get("kind") == "source017_same_R_physical_cap_allocation_strict_review_v1"
        and value.get("status") == "passed"
        and value.get("GPU_model_measurement") is True
        and value.get("synthetic_CPU_fixture") is not True
        and value.get("R") == R
        and type(value.get("R")) is int
        and value.get("source_marker") == RAW.MARKER
        and value.get("source_core") == RAW.CORE
        and value.get("source_benchmark") == RAW.BENCHMARK_CORE
        and value.get("capacity_result") is False
        and value.get("performance_result") is False
        and set(value.get("arms", {})) == set(ARMS),
        "Fresh same-R actual all-arm strict allocation review required; CPU candidates/R14 reuse cannot authorize pressure",
    )
    require(
        value.get("all3_fresh_Graph_allocation_health") is True
        and value.get("original_NUMA_and_owned_teardown_independently_replayed")
        is True,
        "Complete actual Graph allocation and original NUMA/owned gates required",
    )
    for arm in ARMS:
        row = value["arms"][arm]
        cap = validate_cap(row.get("max_total_tokens_cap"))
        backend = row.get("calibrated_backend_bytes")
        require(
            type(backend) is int
            and 0 <= backend < BUDGET
            and row.get("configured_cache_budget_bytes") == BUDGET - backend
            and row.get("actual_physical_KV_slots") == cap
            and row.get("all_observation_cache_backend_total_pass") is True,
            "Frozen cap/backend/configuration/allocation result differs",
        )
    return value
