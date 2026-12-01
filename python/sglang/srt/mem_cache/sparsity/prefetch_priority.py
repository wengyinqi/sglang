"""Order speculative CE prefetch behind attention and MoE communication.

Controllers are opt-in and device-local.  Importing this module, or using a
scope without a controller, does not import or call CUDA.  A scope only queues
gate writes and stream dependencies; it never synchronizes the CPU.
"""

from __future__ import annotations

import threading
import weakref
from contextlib import AbstractContextManager, nullcontext


PREFETCH_PRIORITY_OPERATIONS = ("attention", "dispatch", "combine")
_registrations = {}
_registry_lock = threading.RLock()


def _cuda():
    import torch

    return torch.cuda


def _device_index(device):
    if isinstance(device, int):
        return device
    if device is None:
        return _cuda().current_device()
    if isinstance(device, str):
        kind, _, index = device.partition(":")
        if kind != "cuda":
            return None
        return int(index) if index else _cuda().current_device()
    if device.type != "cuda":
        return None
    return device.index if device.index is not None else _cuda().current_device()


class _Registration:
    def __init__(self, controller, device, protect_enabled):
        controller_id = id(controller)

        def remove(dead_ref):
            with _registry_lock:
                entry = _registrations.get(controller_id)
                if entry is not None and entry.controller_ref is dead_ref:
                    _registrations.pop(controller_id, None)

        self.controller_ref = weakref.ref(controller, remove)
        self.device = device
        self.protect_enabled = protect_enabled
        self.depth = dict.fromkeys(PREFETCH_PRIORITY_OPERATIONS, 0)
        self.gate_stream = {}
        # Retain events for CUDA graphs captured with these controllers.  Each
        # overlap group leases different completion events until its final exit.
        self.gate_events = {}
        self.completion_event_pool = {
            operation: [] for operation in PREFETCH_PRIORITY_OPERATIONS
        }
        self.event_cursor = dict.fromkeys(PREFETCH_PRIORITY_OPERATIONS, 0)
        self.completed_events = {}


def register_prefetch_controller(controller, device, *, protect_enabled=True):
    """Register a weakly held ``set_protected`` controller on one CUDA device."""
    device_index = _device_index(device)
    if device_index is None:
        raise ValueError("Prefetch priority controllers require a CUDA device")
    if not callable(getattr(controller, "set_protected", None)):
        raise TypeError("Prefetch controller must implement set_protected")
    if type(protect_enabled) is not bool:
        raise TypeError("Prefetch priority enablement must be a boolean")
    with _registry_lock:
        existing = _registrations.get(id(controller))
        if existing is not None:
            if existing.device != device_index:
                raise ValueError("A prefetch controller cannot span CUDA devices")
            return
        _registrations[id(controller)] = _Registration(
            controller, device_index, protect_enabled
        )


def unregister_prefetch_controller(controller):
    with _registry_lock:
        _registrations.pop(id(controller), None)


def _controllers_for_device(device, *, priority_only=True):
    # Short-circuit before resolving an implicit CUDA device.
    with _registry_lock:
        candidates = [
            entry
            for entry in _registrations.values()
            if (entry.protect_enabled or not priority_only)
            and entry.controller_ref() is not None
        ]
        if not candidates:
            return []
        device_index = _device_index(device)
        return [entry for entry in candidates if entry.device == device_index]


def begin_prefetch_publication(device=None):
    """Snapshot decode publication targets without waiting for copy payloads.

    The model runner supplies an explicit device index, so resolving these
    mapped-memory checkpoints does not enter CUDA or take its context lock.
    """
    targets = []
    for entry in _controllers_for_device(device, priority_only=False):
        controller = entry.controller_ref()
        if controller is None:
            continue
        publication_target = getattr(controller, "publication_target", None)
        wait_publication = getattr(controller, "wait_forward_publication", None)
        if callable(publication_target) and callable(wait_publication):
            targets.append((entry.controller_ref, publication_target()))
    return targets


def wait_prefetch_publication(targets):
    """Wait only for CPU command publication, using mapped CPU state polling."""
    for controller_ref, target in targets:
        controller = controller_ref()
        if controller is not None:
            controller.wait_forward_publication(target)


class _PriorityScope(AbstractContextManager):
    def __init__(self, operation, entries, stream):
        self.operation = operation
        self.entries = entries
        self.stream = stream
        self.exit_stream = stream
        self.entered = []

    def __enter__(self):
        with _registry_lock:
            try:
                for entry in self.entries:
                    controller = entry.controller_ref()
                    if controller is None:
                        continue
                    first = entry.depth[self.operation] == 0
                    cursor = 0 if first else entry.event_cursor[self.operation]
                    pool = entry.completion_event_pool[self.operation]
                    # Allocate every event before closing the gate. Allocation
                    # failure must leave the controller fully unprotected.
                    if cursor == len(pool):
                        pool.append(_cuda().Event())
                    if first and self.operation not in entry.gate_events:
                        entry.gate_events[self.operation] = _cuda().Event()
                    if first:
                        controller.set_protected(
                            True, operation=self.operation, stream=self.stream
                        )
                        entry.gate_stream[self.operation] = self.stream
                        entry.completed_events[self.operation] = []
                    # Register cleanup as soon as the gate write is queued,
                    # including failures in event.record or stream.wait_event.
                    entry.event_cursor[self.operation] = cursor + 1
                    entry.depth[self.operation] += 1
                    self.entered.append((entry, pool[cursor]))
                    if first:
                        entry.gate_events[self.operation].record(self.stream)
                    else:
                        gate_stream = entry.gate_stream[self.operation]
                        if self.stream != gate_stream:
                            self.stream.wait_event(entry.gate_events[self.operation])
            except BaseException:
                self.__exit__(None, None, None)
                raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        first_error = None
        with _registry_lock:
            while self.entered:
                entry, completion_event = self.entered.pop()
                recorded = False
                try:
                    completion_event.record(self.exit_stream)
                    recorded = True
                except BaseException as error:
                    first_error = first_error or error
                entry.depth[self.operation] -= 1
                completed = entry.completed_events[self.operation]
                if recorded:
                    completed.append(completion_event)
                if entry.depth[self.operation] == 0:
                    # Wait fixed completion points, never all work currently on
                    # another stream: later demand work can itself wait for CE.
                    for previous_event in completed:
                        if previous_event is not completion_event:
                            try:
                                self.exit_stream.wait_event(previous_event)
                            except BaseException as error:
                                first_error = first_error or error
                    controller = entry.controller_ref()
                    if controller is not None:
                        try:
                            controller.set_protected(
                                False, operation=self.operation, stream=self.exit_stream
                            )
                        except BaseException as error:
                            first_error = first_error or error
                    entry.gate_stream.pop(self.operation, None)
                    entry.completed_events.pop(self.operation, None)
        if first_error is not None:
            raise first_error
        return False

    def wait_on_stream(self, stream):
        """Order a communication stream after this scope's fixed gate writes."""
        for entry, _ in self.entered:
            stream.wait_event(entry.gate_events[self.operation])


def prefetch_priority_scope(operation, device=None, stream=None):
    """Protect one stage, with nested and concurrent stream scopes supported.

    Callers launching work on another stream must order that stream after the
    scope's gate-write stream and queue its completion wait before scope exit.
    """
    if operation not in PREFETCH_PRIORITY_OPERATIONS:
        raise ValueError(f"Unknown prefetch priority operation: {operation}")
    entries = _controllers_for_device(device)
    if not entries:
        return nullcontext()
    if stream is None:
        stream = _cuda().current_stream(entries[0].device)
    return _PriorityScope(operation, entries, stream)


def _tensor_signature(tensor):
    if tensor is None:
        return None
    if isinstance(tensor, (tuple, list)):
        return tuple(_tensor_signature(value) for value in tensor)
    return (tuple(tensor.shape), str(tensor.dtype), str(tensor.device))


class _WarmPriorityScope(AbstractContextManager):
    def __init__(self, owner, key, operation, device, stream):
        self.owner = owner
        self.key = key
        self.operation = operation
        self.device = device
        self.stream = stream
        self.inner = None

    def __enter__(self):
        warm_shapes = getattr(self.owner, "_prefetch_priority_warm_shapes", set())
        if self.key in warm_shapes:
            self.inner = prefetch_priority_scope(
                self.operation, device=self.device, stream=self.stream
            )
        elif _cuda().is_current_stream_capturing():
            raise RuntimeError(
                f"Prefetch priority {self.operation} shape must finish eager "
                "warmup before CUDA graph capture"
            )
        else:
            # Cold JIT / allocation paths may synchronize the CPU, while a
            # closed CE gate waits for a later GPU resume. Keep the gate open.
            self.inner = nullcontext()
        self.inner.__enter__()
        self.stream = getattr(self.inner, "stream", self.stream)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if isinstance(self.inner, _PriorityScope):
            # Split dispatch_a/b and combine_a/b can execute on different model
            # streams. Record completion after b's wait, on b's current stream.
            self.inner.exit_stream = _cuda().current_stream(self.device)
        result = self.inner.__exit__(exc_type, exc_value, traceback)
        if exc_type is None:
            if not hasattr(self.owner, "_prefetch_priority_warm_shapes"):
                self.owner._prefetch_priority_warm_shapes = set()
            self.owner._prefetch_priority_warm_shapes.add(self.key)
        return result

    def wait_on_stream(self, stream):
        if isinstance(self.inner, _PriorityScope):
            self.inner.wait_on_stream(stream)


def prefetch_priority_warm_scope(
    owner, operation, *tensors, stream=None, extra_key=None
):
    """Arm a dispatcher stage only after its cold shape finishes successfully."""
    device = tensors[0].device
    if not _controllers_for_device(device):
        return nullcontext()
    if operation not in PREFETCH_PRIORITY_OPERATIONS:
        raise ValueError(f"Unknown prefetch priority operation: {operation}")
    key = (operation, extra_key, tuple(_tensor_signature(value) for value in tensors))
    return _WarmPriorityScope(owner, key, operation, device, stream)
