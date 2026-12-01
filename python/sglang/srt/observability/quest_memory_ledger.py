"""Metadata-only accounting for persistent Quest/HiSparse allocations.

No tensor values, KV copies, kernels, device synchronization or raw addresses
are emitted. This is an inventory of the named owners, not total CUDA memory.
"""

from sglang.srt.observability.mpu_stage_timing import describe_retained_gpu_pools


def cuda_attributes(owner, exclude=()):
    def select(value):
        # CUDA streams/events also have a .device; they are not tensors.
        if callable(getattr(value, "untyped_storage", None)):
            return (
                value
                if getattr(getattr(value, "device", None), "type", None) == "cuda"
                else None
            )
        if isinstance(value, (list, tuple)):
            items = {
                str(i): selected
                for i, item in enumerate(value)
                if (selected := select(item)) is not None
            }
            return items or None
        if isinstance(value, dict):
            items = {
                str(k): selected
                for k, item in value.items()
                if (selected := select(item)) is not None
            }
            return items or None
        return None

    return {
        name: selected
        for name, value in vars(owner).items()
        if name not in exclude and (selected := select(value)) is not None
    }


def allocation_bytes(tensors):
    """Include allocator padding; deduplicate views using host-side metadata."""
    storages = {}

    def visit(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        else:
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            storages[key] = int(storage.nbytes())

    visit(tensors)
    return sum(storages.values())


def add_rm_control_allocation(group, name, size):
    """Append native RM HBM metadata without creating or reading a Torch tensor."""
    if type(size) is not int or size < 0:
        raise ValueError("RM control allocation bytes must be a nonnegative integer")
    if not size:
        return
    shapes = group["retained_gpu_pool_shapes"]
    allocation_group = 1 + max(
        (item["allocation_group"] for item in shapes.values()), default=-1
    )
    shapes[name] = {
        "shape": [size],
        "dtype": "nvidia_rm_byte_storage",
        "stride": [1],
        "storage_offset": 0,
        "storage_bytes": size,
        "allocation_group": allocation_group,
        "allocation_kind": "external_native",
        "owner": "nvidia_rm",
        "included_in_torch_allocated": False,
    }
    group["retained_gpu_pool_bytes"] += size


def collect_quest_memory(coordinator):
    c = coordinator
    pool, backing = c.mem_pool_device, c.mem_pool_host
    # These batch-sized views alias fixed owners: the transfer request buffer
    # and coordinator.num_real_reqs. Inventory their stable owners so a change
    # in actual decode batch does not look like a new persistent allocation.
    selector = cuda_attributes(
        c.quest_algorithm, exclude=("_summary_req_indices", "_summary_active_count")
    )
    tier = getattr(c.quest_algorithm, "bounds_tier", None)
    required = {"running_k_min", "running_k_max"}
    if tier is None:
        required.update(("page_k_bounds", "page_k_min", "page_k_max"))
    else:
        selector["bounds_tier"] = cuda_attributes(tier)
    if not required <= selector.keys():
        raise ValueError(
            "Quest memory ledger requires initialized CUDA selector storage"
        )
    trees = {
        "kv": {"k": pool.k_buffer, "v": pool.v_buffer},
        "fixed": {
            "quest": selector,
            "coordinator": cuda_attributes(c),
            "request_map": c.req_to_token_pool.req_to_token,
            "kv_descriptors": {
                name: getattr(pool, name) for name in ("k_data_ptrs", "v_data_ptrs")
            },
        },
        "capacity_dependent": {
            "logical_to_physical": pool.full_to_hisparse_device_index_mapping,
            "allocator_mapping_alias": c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping,
        },
        "backend_specific": cuda_attributes(backing, exclude=("shards", "_local_refs")),
        "allocator_dynamic": {
            "physical": cuda_attributes(
                c.token_to_kv_pool_allocator.hisparse_attn_allocator
            ),
            "logical": cuda_attributes(
                c.token_to_kv_pool_allocator.logical_attn_allocator
            ),
            "outer": cuda_attributes(
                c.token_to_kv_pool_allocator,
                exclude=("full_to_hisparse_device_index_mapping",),
            ),
        },
    }
    groups = {key: describe_retained_gpu_pools(value) for key, value in trees.items()}
    combined = describe_retained_gpu_pools(trees)
    backing_bytes = allocation_bytes(
        backing.shards
        if c.backing_store == "mpu"
        else [backing.k_buffer, backing.v_buffer]
    )
    transfer_allocations = dict(
        getattr(tier, "transfer_allocation_metadata", {}) if tier is not None else {}
    )
    rm_hbm_bytes = transfer_allocations.get("allocated_prefetch_rm_hbm_bytes", 0)
    named_torch_bytes = combined["retained_gpu_pool_bytes"]
    add_rm_control_allocation(
        groups["backend_specific"], "prefetch_rm_control_hbm", rm_hbm_bytes
    )
    add_rm_control_allocation(
        combined, "backend_specific.prefetch_rm_control_hbm", rm_hbm_bytes
    )
    return {
        **groups["fixed"],
        "allocated_compute_kv_bytes": groups["kv"]["retained_gpu_pool_bytes"],
        "allocated_backing_kv_bytes": backing_bytes,
        "allocated_backing_quest_summary_bytes": (
            allocation_bytes(tier.backing_bounds) if tier is not None else 0
        ),
        "allocated_prefetch_priority_state_bytes": (
            allocation_bytes(tier.priority_gate)
            if tier is not None and hasattr(tier, "priority_gate")
            else 0
        ),
        "allocated_prefetch_command_host_bytes": transfer_allocations.get(
            "allocated_prefetch_command_host_bytes", 0
        ),
        "allocated_prefetch_mapped_queue_host_bytes": transfer_allocations.get(
            "mapped_queue_bytes", 0
        ),
        "allocated_prefetch_rm_hbm_bytes": rm_hbm_bytes,
        "allocated_prefetch_rm_host_bytes": transfer_allocations.get(
            "allocated_prefetch_rm_host_bytes", 0
        ),
        "prefetch_rm_mmio_mapping_bytes": transfer_allocations.get(
            "prefetch_rm_mmio_mapping_bytes", 0
        ),
        "prefetch_transfer_allocations": transfer_allocations,
        "gpu_memory_ledger": {
            "schema_version": 1,
            "contract": "qwen_quest_v1",
            "groups": groups,
            "named_compute_bytes": combined["retained_gpu_pool_bytes"],
            "named_torch_compute_bytes": named_torch_bytes,
            "named_external_compute_bytes": rm_hbm_bytes,
            "named_compute_shapes": combined["retained_gpu_pool_shapes"],
            "rules": {
                "kv": "fixed across variants, ratios and idle snapshots within an input length",
                "fixed": "fixed across variants, ratios and idle snapshots within an input length",
                "capacity_dependent": "logical address map; report growth, require stable within a capacity point",
                "backend_specific": "CPU/MPU descriptors differ; require stable within the same backend and topology",
                "allocator_dynamic": "allocator worklists may change after requests; report each idle snapshot",
            },
            "excludes": [
                "model weights",
                "activations",
                "attention backend workspaces",
                "CUDA graph private pools",
                "CUDA caching allocator reserved but unused memory",
            ],
        },
    }
