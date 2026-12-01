// Hopper CE command production shared by the GPU kernel and CPU unit probes.
// Native method layouts: NVIDIA open-gpu-kernel-modules 595.99.02,
// class/clc86f.h (host semaphore) and class/clc8b5.h (copy engine).
#pragma once

#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define XM_DMA_HD __host__ __device__
#else
#define XM_DMA_HD
#endif

namespace xm_dma {
struct Stats {
  uint64_t dwords = 0;
  uint64_t copies = 0;
  uint64_t checkpoints = 0;
  uint64_t segments = 0;
  uint64_t max_segment_bytes = 0;
  bool overflow = false;
};

// A range boundary can introduce one extra COPY. This deliberately uses a
// conservative bound so allocation never depends on a captured active count.
XM_DMA_HD inline uint64_t capacity_words(uint64_t ranges, uint64_t max_bytes,
                                         uint64_t cap, bool priority) {
  const uint64_t limit = ~uint64_t{0};
  if (!cap || cap > 0x7fffffffULL || (!ranges && max_bytes)) return 0;
  const uint64_t segments = max_bytes / cap + (max_bytes % cap != 0);
  if (ranges > limit - max_bytes / cap) return 0;
  const uint64_t copies = ranges + max_bytes / cap;
  if (copies > (limit - 14) / 9) return 0;
  uint64_t words = 14 + 9 * copies;
  if (priority) {
    if (segments > (limit - words) / 6) return 0;
    words += 6 * segments;
  }
  return words;
}

struct Encoder {
  uint32_t* words;
  uint64_t capacity;
  uint64_t segment_bytes;
  uint64_t gate;
  uint64_t ready;
  uint64_t completion;
  bool priority;
  Stats stats{};
  uint64_t segment_used = 0;

  XM_DMA_HD void put(uint32_t value) {
    if (stats.dwords >= capacity) { stats.overflow = true; return; }
    words[stats.dwords++] = value;
  }
  XM_DMA_HD static uint32_t method(uint32_t address, uint32_t count, uint32_t subchannel) {
    return (1U << 29) | (count << 16) | (subchannel << 13) | (address >> 2);
  }
  XM_DMA_HD void begin() {
    stats = Stats{};
    segment_used = 0;
    if (!words || !segment_bytes || segment_bytes > 0x7fffffffULL ||
        !ready || !completion || (ready & 3) || (completion & 3) ||
        (priority && (!gate || (gate & 3)))) { stats.overflow = true; return; }
    put(method(0, 1, 4));
    put(0xc8b5); // HOPPER_DMA_COPY_A, subchannel 4.
  }
  XM_DMA_HD void checkpoint() {
    put(method(0x5c, 5, 0));
    put(static_cast<uint32_t>(gate));
    put(static_cast<uint32_t>(gate >> 32));
    put(0); // EQ acquire, 32-bit gate mask == 0.
    put(0);
    put(0x1000); // ACQUIRE_SWITCH_TSG_EN, PAYLOAD_SIZE_32BIT.
    ++stats.checkpoints;
  }
  XM_DMA_HD void append(uint64_t source, uint64_t destination, uint64_t bytes) {
    if (stats.overflow) return;
    if (!source || !destination || source > ~uint64_t{0} - bytes ||
        destination > ~uint64_t{0} - bytes) { stats.overflow = true; return; }
    while (bytes && !stats.overflow) {
      if (!segment_used) {
        ++stats.segments;
        if (priority) checkpoint();
      }
      const uint64_t available = segment_bytes - segment_used;
      const uint64_t amount = bytes < available ? bytes : available;
      put(method(0x400, 4, 4));
      put(static_cast<uint32_t>(source >> 32));
      put(static_cast<uint32_t>(source));
      put(static_cast<uint32_t>(destination >> 32));
      put(static_cast<uint32_t>(destination));
      put(method(0x418, 1, 4));
      put(static_cast<uint32_t>(amount));
      put(method(0x300, 1, 4));
      put(0x182); // NON_PIPELINED, pitch src/dst, virtual addressing.
      ++stats.copies;
      segment_used += amount;
      if (segment_used > stats.max_segment_bytes) stats.max_segment_bytes = segment_used;
      if (segment_used == segment_bytes) segment_used = 0;
      source += amount;
      destination += amount;
      bytes -= amount;
    }
  }
  XM_DMA_HD void release(uint64_t address) {
    put(method(0x240, 3, 4));
    put(static_cast<uint32_t>(address >> 32));
    put(static_cast<uint32_t>(address));
    put(1);
    put(method(0x300, 1, 4));
    put(0xc); // Flush all DMA writes at system scope, then release one word.
  }
  XM_DMA_HD void finish() {
    if (stats.overflow) return;
    release(ready);
    release(completion);
  }
};
} // namespace xm_dma
#undef XM_DMA_HD
