#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xm_bounds {
// The GPU owns the ranges. Publication only splits their contiguous byte spans
// into bounded command segments, preserving each source/destination offset.
template <class Consumer>
void for_each_copy_segment(const void* const* sources, void* const* destinations,
                           const size_t* sizes, size_t count, size_t budget,
                           Consumer consumer) {
  if (!budget) throw std::invalid_argument("Quest segment byte budget must be positive");
  if (!count) return;
  if (!sources || !destinations || !sizes)
    throw std::invalid_argument("Quest segment descriptor arrays are missing");
  std::vector<const void*> segment_sources;
  std::vector<void*> segment_destinations;
  std::vector<size_t> segment_sizes;
  segment_sources.reserve(count);
  segment_destinations.reserve(count);
  segment_sizes.reserve(count);
  size_t used = 0;
  auto flush = [&] {
    if (!used) return;
    consumer(segment_sources, segment_destinations, segment_sizes, used);
    segment_sources.clear();
    segment_destinations.clear();
    segment_sizes.clear();
    used = 0;
  };
  for (size_t index = 0; index < count; ++index) {
    const auto source = reinterpret_cast<uintptr_t>(sources[index]);
    const auto destination = reinterpret_cast<uintptr_t>(destinations[index]);
    const size_t bytes = sizes[index];
    if (!source || !destination || !bytes)
      throw std::invalid_argument("Quest segment descriptor must have nonzero addresses and size");
    if (bytes > std::numeric_limits<uintptr_t>::max() - source ||
        bytes > std::numeric_limits<uintptr_t>::max() - destination)
      throw std::invalid_argument("Quest segment descriptor address overflow");
    for (size_t offset = 0; offset < bytes;) {
      const auto amount = std::min(bytes - offset, budget - used);
      segment_sources.push_back(reinterpret_cast<const void*>(source + offset));
      segment_destinations.push_back(reinterpret_cast<void*>(destination + offset));
      segment_sizes.push_back(amount);
      offset += amount;
      used += amount;
      if (used == budget) flush();
    }
  }
  flush();
}
} // namespace xm_bounds
