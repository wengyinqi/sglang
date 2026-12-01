#ifndef XM_HOPPER_QUEUE_H
#define XM_HOPPER_QUEUE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Load this provider with LD_PRELOAD before initializing the CUDA primary context.
// The caller owns command-buffer lifetime and observes its GPU completion word
// before reusing the buffer or destroying the queue. publish never interprets
// the command stream: the complete mixed method stream is produced by the GPU.
int xm_hopper_create(int device, uint64_t* handle);
int xm_hopper_publish(uint64_t handle, uint64_t command_gpu_ptr, uint32_t dwords);
int xm_hopper_destroy(uint64_t handle);
const char* xm_hopper_last_error(void);
const char* xm_hopper_metadata(uint64_t handle);
// [explicit HBM bytes, explicit host bytes, MMIO bytes, publications, doorbells]
int xm_hopper_statistics(uint64_t handle, uint64_t* five_counters);

// The observer snapshot is useful for the independent capability probe.
// It does not expose or modify any CUDA-owned queue state.
const char* xm_hopper_observer_metadata(void);

#ifdef __cplusplus
}
#endif
#endif
