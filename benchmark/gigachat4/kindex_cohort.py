"""Bounded benchmark decode hold for the NextBatchPlan scheduler."""

import time
from contextlib import contextmanager


def pending_prefill(scheduler):
    queue = getattr(scheduler, "waiting_queue", ())
    pending = any(
        not callable(getattr(req, "finished", None)) or not req.finished()
        for req in queue
    )
    coordinator = getattr(scheduler, "hisparse_coordinator", None)
    staging = bool(coordinator and coordinator.has_ongoing_staging())
    return pending or getattr(scheduler, "chunked_req", None) is not None or staging


class DecodeHold:
    def __init__(self, *, enabled, timeout=120, clock=time.monotonic, emit=None):
        if type(enabled) is not bool or timeout <= 0:
            raise ValueError("Invalid cohort hold configuration")
        self.enabled, self.timeout, self.clock = enabled, timeout, clock
        self.emit = emit or (lambda record: None)
        self.depth, self.since, self.held, self.released = 0, None, 0, 0

    @contextmanager
    def decision(self):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    def prefill_progress(self, plan):
        batch = getattr(plan, "batch_to_run", None)
        if batch is not None and batch.forward_mode.is_extend():
            self.since = self.clock()

    def should_hold(self, scheduler):
        if not self.enabled or not self.depth:
            return False
        if not pending_prefill(scheduler):
            if self.since is not None:
                self.released += 1
                self.emit({"type": "cohort_release", "held_decisions": self.held})
            self.since = None
            return False
        now = self.clock()
        if self.since is None:
            self.since = now
        if now - self.since > self.timeout:
            raise TimeoutError(
                "Decode cohort hold made no prefill progress within its deadline"
            )
        self.held += 1
        return True


def validate_cohort_scheduler(scheduler):
    args = scheduler.server_args
    if (
        getattr(args, "tp_size", None),
        getattr(args, "dp_size", None),
        getattr(args, "pp_size", None),
    ) != (1, 1, 1):
        raise ValueError("Giga cohort requires one compute rank")
    if not getattr(args, "disable_overlap_schedule", False):
        raise ValueError("Giga cohort requires non-overlap scheduling")
    if getattr(args, "disaggregation_mode", "null") not in ("null", None):
        raise ValueError("Giga cohort requires NoPD")
    if getattr(args, "speculative_algorithm", None) is not None:
        raise ValueError("Giga cohort requires ordinary decoding")
    if scheduler.prefill_decode_interval != 0:
        raise ValueError("Giga cohort requires prefill_decode_interval=0")
    if getattr(args, "enable_mixed_chunk", False):
        raise ValueError("Giga cohort requires separate prefill/decode batches")


def install(scheduler_class, *, enabled, timeout=120, emit=None):
    """Hold the decode mutation only within the original scheduler decision."""
    if getattr(scheduler_class, "_giga_kindex_cohort_installed", False):
        raise RuntimeError("Giga cohort was already installed")
    original_next = scheduler_class.get_next_batch_to_run
    original_update = scheduler_class.update_running_batch
    original_prefill = scheduler_class.get_new_batch_prefill

    def state(scheduler):
        value = getattr(scheduler, "_giga_kindex_hold", None)
        if value is None:
            if enabled:
                validate_cohort_scheduler(scheduler)
            value = DecodeHold(enabled=enabled, timeout=timeout, emit=emit)
            scheduler._giga_kindex_hold = value
        return value

    def next_batch(scheduler, *args, **kwargs):
        with state(scheduler).decision():
            return original_next(scheduler, *args, **kwargs)

    def update(scheduler, *args, **kwargs):
        if state(scheduler).should_hold(scheduler):
            return None
        return original_update(scheduler, *args, **kwargs)

    def prefill(scheduler, *args, **kwargs):
        result = original_prefill(scheduler, *args, **kwargs)
        state(scheduler).prefill_progress(result)
        return result

    scheduler_class.get_next_batch_to_run = next_batch
    scheduler_class.update_running_batch = update
    scheduler_class.get_new_batch_prefill = prefill
    scheduler_class._giga_kindex_cohort_installed = True
