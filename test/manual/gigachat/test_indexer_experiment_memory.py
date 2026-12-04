"""Exact metadata-only stage/backing content and unique native allocation tests."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "giga_index_memory_collector",
    ROOT / "python/sglang/srt/observability/experiment_memory.py",
)
MEMORY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MEMORY)


class Device:
    def __init__(self, kind):
        self.type = kind

    def __str__(self):
        return "cuda:0" if self.type == "cuda" else self.type


class Tensor:
    def __init__(self, device, pointer, byte_count, shape, offset=0):
        self.device, self.dtype = Device(device), "torch.uint8"
        self.pointer, self.byte_count, self.shape, self.offset = (
            pointer,
            byte_count,
            shape,
            offset,
        )

    def untyped_storage(self):
        return SimpleNamespace(
            data_ptr=lambda: self.pointer, nbytes=lambda: self.byte_count
        )

    def stride(self):
        return (self.shape[1], 1)

    def storage_offset(self):
        return self.offset

    def element_size(self):
        return 1


def facade():
    pages, width = 2, 8448
    stages = tuple(
        Tensor("cuda", 1, 2 * pages * width, (pages, width), index * pages * width)
        for index in range(2)
    )
    backing = tuple(
        Tensor("cpu", 2, 8 * pages * width, (pages, width), index * pages * width)
        for index in range(8)
    )

    def regions():
        result = []
        for owner, buffers in (("stages", stages), ("backing", backing)):
            for index, tensor in enumerate(buffers):
                for content, offset, per_row in (
                    ("indexer_k_vectors", 0, 8192),
                    ("indexer_k_scales", 8192, 256),
                ):
                    result.append(
                        {
                            "owner": owner,
                            "index": index,
                            "content": content,
                            "logical_content_bytes": pages * per_row,
                            "logical_shape": [pages, 64, 128 if offset == 0 else 1],
                            "geometry": {
                                "layout": "page_keys_then_scales",
                                "rows": pages,
                                "row_stride_bytes": width,
                                "region_offset_within_row_bytes": offset,
                                "region_bytes_per_row": per_row,
                            },
                            "pool_local_layer_id": index
                            if owner == "backing"
                            else None,
                            "model_layer_ids": [3, 11, 19, 27]
                            if owner == "stages" and index == 0
                            else None,
                        }
                    )
        return result

    engine = SimpleNamespace(
        tensor_owners=[],
        allocation_metadata={"allocated_prefetch_rm_hbm_bytes": 2097152},
    )
    cache = SimpleNamespace(
        stages=object(),
        stage_buffers=stages,
        backing_buffers=backing,
        backing=object(),
        buffer=backing,
        engine=engine,
        memory_regions=regions,
    )
    dsa = SimpleNamespace(index_key_cache=cache, kv_buffer=None)
    return SimpleNamespace(
        full_kv_pool=dsa,
        full_attention_layer_id_mapping={3 + index * 4: index for index in range(8)},
    ), cache


def test_two_gpu_stages_eight_host_layers_bind_without_alias_overcount():
    pool, cache = facade()
    trees = MEMORY.collect_model_tensor_trees("gigachat4", kv_pool=pool)
    regions = MEMORY.collect_model_logical_regions("gigachat4", kv_pool=pool)
    snapshot = MEMORY.capture_memory_snapshot(
        {"family": "gigachat4", "phase": "decode", "snapshot_id": "test"},
        trees,
        regions=regions,
        device_types=("cuda", "cpu"),
    )
    assert snapshot["named_storage_bytes_by_device"] == {
        "cuda:0": 2 * 2 * 8448,
        "cpu": 8 * 2 * 8448,
    }
    assert len(snapshot["storages"]) == 2
    assert len(snapshot["logical_regions"]) == 20
    gpu = [
        region for region in snapshot["logical_regions"] if region["device"] == "cuda:0"
    ]
    host = [
        region for region in snapshot["logical_regions"] if region["device"] == "cpu"
    ]
    assert len(gpu) == 4 and len(host) == 16
    assert gpu[0]["model_layer_ids"] == [3, 11, 19, 27]
    assert host[0]["model_layer_ids"] == [3]
    assert sum(region["logical_content_bytes"] for region in gpu) == 2 * 2 * 8448
    assert not any(
        region["adds_physical_allocation"] for region in snapshot["logical_regions"]
    )


def test_cuda_only_inventory_retains_separate_host_content_descriptors():
    pool, cache = facade()
    snapshot = MEMORY.capture_memory_snapshot(
        {"family": "gigachat4", "phase": "initial", "snapshot_id": "cuda-only"},
        MEMORY.collect_model_tensor_trees("gigachat4", kv_pool=pool),
        regions=MEMORY.collect_model_logical_regions("gigachat4", kv_pool=pool),
    )
    assert len(snapshot["logical_regions"]) == 4
    assert len(snapshot["unselected_logical_regions"]) == 16


def test_rm_is_single_external_hbm_allocation():
    pool, cache = facade()
    allocations = MEMORY.collect_indexer_external_allocations("gigachat4", kv_pool=pool)
    assert len(allocations) == 1 and allocations[0]["bytes"] == 2097152
    assert allocations[0]["included_in_tensor_inventory"] is False
    cache.engine.allocation_metadata = {"external_allocations": allocations * 2}
    with pytest.raises(ValueError, match="unique"):
        MEMORY.collect_indexer_external_allocations("gigachat4", kv_pool=pool)


def test_native_host_queue_and_rm_are_unique_command_buffer_is_subset():
    pool, cache = facade()
    cache.engine.allocation_metadata.update(
        allocated_prefetch_mapped_queue_host_bytes=65536,
        allocated_prefetch_command_host_bytes=49152,
        allocated_prefetch_rm_host_bytes=131072,
        prefetch_rm_mmio_mapping_bytes=4096,
    )
    allocations = MEMORY.collect_indexer_external_allocations("gigachat4", kv_pool=pool)
    assert (
        sum(item["bytes"] for item in allocations if item["device_type"] == "cpu")
        == 65536 + 131072
    )
    queue = next(
        item
        for item in allocations
        if item["allocation_id"] == "indexer-prefetch-mapped-queue"
    )
    assert queue["command_buffer_subset_bytes"] == 49152
    assert queue["command_buffer_adds_allocation"] is False
    assert (
        sum(item["bytes"] for item in allocations if item["device_type"] == "cuda")
        == 2097152
    )
