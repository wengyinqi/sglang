"""GPU-produced page descriptors with a CPU batched copy publisher.

Historical Quest BF16 min/max pages stay in pinned DDR. Two fixed HBM layer
stages are populated from GPU-selected active request/page ranges. The native
publisher submits those ranges on its independent copy stream; model replay
contains descriptor producers and completion dependencies, not copy graphs.
"""

from __future__ import annotations

import torch

from sglang.jit_kernel.xm_bounds_batch import (
    HostBatchCopyEngine,
    mapped_host_pointer,
)


class QuestBoundsBatchTier:
    def __init__(
        self,
        shape,
        device,
        *,
        prefetch_mode: str,
        protect: bool = False,
        queue_depth: int = 8,
        segment_bytes: int = 1 << 20,
        command_producer: str = "cpu_ranges",
    ):
        if prefetch_mode not in ("on_demand", "lookahead"):
            raise ValueError("Quest batch offload needs on_demand or lookahead")
        if type(protect) is not bool:
            raise ValueError("Quest batch protection must be a boolean")
        if type(segment_bytes) is not int or not 0 < segment_bytes <= (1 << 63) - 1:
            raise ValueError("Quest batch segment bytes must be a positive integer")
        if command_producer not in ("cpu_ranges", "gpu_commands"):
            raise ValueError(
                "Quest command producer must be cpu_ranges or gpu_commands"
            )
        if len(shape) != 6 or shape[-1] != 2 or min(shape) <= 0:
            raise ValueError("Quest bounds shape must be positive [L,R,P,H,D,2]")
        if command_producer == "gpu_commands" and segment_bytes > 0x7FFFFFFF:
            raise ValueError("gpu_commands segment bytes must fit a positive int32")
        self.device = torch.device(device)
        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.version.hip
        ):
            raise RuntimeError("Quest batch offload requires NVIDIA CUDA")
        self.device_index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        self.device = torch.device("cuda", self.device_index)
        self.layers = shape[0]
        self.prefetch_mode = prefetch_mode
        self.protect = protect
        self.segment_bytes = segment_bytes
        self.command_producer = command_producer
        self.closed = False
        self.backing_bounds = torch.empty(
            shape,
            dtype=torch.bfloat16,
            device="cpu",
            pin_memory=True,
        )
        self.backing_bounds[..., 0].fill_(torch.finfo(torch.bfloat16).max)
        self.backing_bounds[..., 1].fill_(torch.finfo(torch.bfloat16).min)
        with torch.cuda.device(self.device):
            self.backing_uva_ptr = torch.tensor(
                [mapped_host_pointer(self.backing_bounds, self.device_index)],
                dtype=torch.int64,
                device=self.device,
            )
            self.stage_bounds = torch.empty(
                (2, *shape[1:]),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.engine = HostBatchCopyEngine(
                self,
                queue_depth=queue_depth,
                protect=protect,
                segment_bytes=segment_bytes,
                command_producer=command_producer,
            )
            self.priority_gate = self.engine.gate
            # Expose nested native tensor owners to the persistent-memory ledger.
            self.transfer_tensor_owners = self.engine.tensor_owners
            self.transfer_allocation_metadata = dict(self.engine.allocation_metadata)
            torch.cuda.current_stream(self.device).synchronize()
        from sglang.srt.mem_cache.sparsity.prefetch_priority import (
            register_prefetch_controller,
        )

        register_prefetch_controller(self, self.device, protect_enabled=self.protect)

    def begin_step(self):
        self.engine.begin_step()

    def publication_target(self):
        return self.engine.publication_target()

    def wait_forward_publication(self, target):
        self.engine.wait_forward_publication(target)

    def read_layer(self, layer, req_indices, page_counts, active_count=None):
        if not 0 <= layer < self.layers:
            raise ValueError("Quest batch prefetch layer out of bounds")
        self.engine.request_layer(layer, req_indices, page_counts, active_count)
        self.engine.wait_layer(layer)
        if self.prefetch_mode == "lookahead" and layer + 1 < self.layers:
            self.engine.request_layer(layer + 1, req_indices, page_counts, active_count)
        return self.stage_bounds[layer % 2 : layer % 2 + 1]

    def prefetch_next_step(self, req_indices, page_counts, active_count=None):
        """Stage early next-forward layers after all-layer summary publication."""
        if self.prefetch_mode == "lookahead":
            for layer in range(min(2, self.layers)):
                self.engine.request_layer(
                    layer,
                    req_indices,
                    page_counts,
                    active_count,
                    next_step=True,
                )

    def set_protected(
        self,
        protected_operation: bool,
        operation: str = "attention",
        stream=None,
    ):
        if self.protect:
            self.engine.protect(protected_operation, operation=operation, stream=stream)

    def finalize(
        self,
        req_indices,
        running_min,
        running_max,
        counts,
        pages,
        page_size,
        active_count=None,
    ):
        from .quest_bounds_tier_kernel import finalize_bounds

        finalize_bounds(
            self,
            req_indices,
            running_min,
            running_max,
            counts,
            pages,
            page_size,
            active_count=active_count,
        )

    def invalidate_staged_request(self, req_pool_idx):
        """Invalidate generation before a prefill rebuild changes backing pages."""
        if not 0 <= req_pool_idx < self.backing_bounds.shape[1]:
            raise ValueError("Quest request slot out of bounds")
        self.engine.invalidate_request(req_pool_idx)

    def invalidate_request(self, req_pool_idx):
        from .quest_bounds_tier_kernel import invalidate_bounds

        self.invalidate_staged_request(req_pool_idx)
        invalidate_bounds(self, req_pool_idx)

    def statistics(self, *, synchronize=True):
        result = self.engine.statistics(synchronize=synchronize)
        if synchronize:
            # Capacity snapshots must stay unchanged while the worker is idle;
            # its polling count grows without any transfer or capacity change.
            # Non-synchronizing server diagnostics retain this live counter.
            result.pop("cpu_idle_polls", None)
        result["counters"] = {
            name: value
            for name, value in result.items()
            if type(value) is int
            and name
            not in (
                "queue_depth",
                "mapped_queue_bytes",
                "reserved",
                "segment_bytes",
                "max_submitted_segment_bytes",
            )
            and name not in self.transfer_allocation_metadata
        }
        result.update(
            mechanism=(
                "gpu_commands_cpu_batch_publication"
                if self.command_producer == "gpu_commands"
                else "gpu_descriptors_cpu_batched_cuda_memcpy"
            ),
            priority_mechanism=(
                "ce_gpu_command_semaphore_gate"
                if self.protect and self.command_producer == "gpu_commands"
                else (
                    "ce_segment_stream_memory_gate"
                    if self.protect
                    else "independent_copy_stream"
                )
            ),
            priority_operations=(
                ["attention", "dispatch", "combine"] if self.protect else []
            ),
            priority_gate_bytes=self.priority_gate.numel()
            * self.priority_gate.element_size(),
            priority_state_layout=[
                "mask",
                "lock",
                "attention_depth",
                "dispatch_depth",
                "combine_depth",
            ],
            segment_bytes=self.segment_bytes,
            command_producer=self.command_producer,
            logical_batch_counter="submitted_batches",
            physical_submission_counter=(
                "cpu_publication_batches"
                if self.command_producer == "gpu_commands"
                else "host_batch_api_calls"
            ),
            segmentation=(
                "GPU emits byte-bounded copy and semaphore commands"
                if self.command_producer == "gpu_commands"
                else "CPU splits GPU-produced ranges by total byte budget"
            ),
            prefetch_mode=self.prefetch_mode,
            cross_step_prefetch=self.prefetch_mode == "lookahead",
            summary_kind="quest_bf16_min_max",
            copies_preallocated_request_and_context_rows=False,
            backing_bytes=self.backing_bounds.numel()
            * self.backing_bounds.element_size(),
            staging_bytes=self.stage_bounds.numel() * self.stage_bounds.element_size(),
            native_graph_count=0,
        )
        return result

    def close(self):
        if not self.closed:
            from sglang.srt.mem_cache.sparsity.prefetch_priority import (
                unregister_prefetch_controller,
            )

            unregister_prefetch_controller(self)
            self.engine.close()
            self.closed = True
