// Pure userspace ownership protocol for the independent Hopper CE queue.
// The GPU-independent tests execute these exact transitions with a syscall spy.
#ifndef XM_HOPPER_QUEUE_LIFECYCLE_H
#define XM_HOPPER_QUEUE_LIFECYCLE_H

namespace xm_hopper {

template<class State, class Operations>
int cleanup_owned_queue(State& q, Operations& ops) {
  q.destroying = true;
  if (q.scheduled) {
    if (ops.unschedule(q) != 0) return -1;
    q.scheduled = false;
  }
  if (q.registered) {
    if (ops.unregister_channel(q) != 0) return -1;
    q.registered = false;
  }
  if (q.ce) {
    if (ops.free_ce(q) != 0) return -1;
    q.ce = 0;
  }
  if (q.channel) {
    // Successful channel destruction establishes that no CE execution can
    // still reference the command buffer, ring, USERD or semaphore allocations.
    if (ops.free_channel(q) != 0) return -1;
    q.channel = 0;
  }
  if (q.tsg) {
    if (ops.free_group(q) != 0) return -1;
    q.tsg = 0;
  }
  if (q.control_external_range) {
    if (ops.free_control_range(q) != 0) return -1;
    q.control_external_range = false;
    q.control_gpu = 0;
  }
  if (q.control_cpu) {
    if (ops.unmap_control_cpu(q) != 0) return -1;
    q.control_cpu = nullptr;
    q.ring = q.gpget = q.gpput = nullptr;
  }
  if (q.mmio_cpu) {
    if (ops.unmap_mmio_cpu(q) != 0) return -1;
    q.mmio_cpu = nullptr;
    q.doorbell = nullptr;
  }
  if (q.channel_reserve) {
    if (ops.unmap_channel_reserve(q) != 0) return -1;
    q.channel_reserve = nullptr;
  }
  if (q.usermode) {
    if (ops.free_usermode(q) != 0) return -1;
    q.usermode = 0;
  }
  if (q.control_memory) {
    if (ops.free_control_memory(q) != 0) return -1;
    q.control_memory = 0;
  }
  if (q.primary) {
    if (ops.release_primary(q) != 0) return -1;
    q.primary = nullptr;
  }
  // Linux releases the descriptor even when close reports an error (except
  // EBADF, which already denotes no owner). Never retry a stale descriptor
  // number that another thread could have reused.
  if (q.ctl_fd >= 0) {
    const int fd = q.ctl_fd;
    q.ctl_fd = -1;
    if (ops.close_fd(fd) != 0) return -1;
  }
  if (q.uvm_fd >= 0) {
    const int fd = q.uvm_fd;
    q.uvm_fd = -1;
    if (ops.close_fd(fd) != 0) return -1;
  }
  return 0;
}

template<class State, class Operations, class ReleaseOwner>
int destroy_owned_queue(State& q, Operations& ops, ReleaseOwner release_owner) {
  if (cleanup_owned_queue(q, ops) != 0) return -1;
  release_owner();
  return 0;
}
}  // namespace xm_hopper
#endif
