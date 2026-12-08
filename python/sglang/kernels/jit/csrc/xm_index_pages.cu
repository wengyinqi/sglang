// Fixed-layout index pages: GPU native Hopper COPY/WAIT commands,
// CPU GPFIFO batch publication and MMIO doorbell, both transfer directions.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "xm_dma_commands.h"

#if CUDART_VERSION < 13000
#error "Index page publication requires CUDA 13 graph memory-operation APIs"
#endif

namespace {
using U64 = unsigned long long;
thread_local std::string last_error;
void rt(cudaError_t status, const char* name) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(status));
}
void dr(CUresult status, const char* name) {
  if (status != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(name) + ": " + (message ? message : "CUDA driver error"));
  }
}
template <class F> int guarded(F function) {
  try { function(); last_error.clear(); return 0; }
  catch (const std::exception& error) { last_error = error.what(); return -1; }
}

// Each field has one writer while the other side reads it. Producer publishes
// state=1 only after __threadfence_system; CPU releases state=0 after its event.
struct alignas(64) Header {
  volatile unsigned state;
  unsigned count;
  unsigned stage;
  unsigned future;
  U64 bytes;
  U64 key;
  unsigned command_dwords;
  unsigned copy_commands;
  unsigned checkpoint_commands;
  unsigned segments;
  U64 max_segment_bytes;
  volatile unsigned completed;
  unsigned padding;
};
static_assert(sizeof(Header) == 64);
struct alignas(64) Control {
  volatile unsigned fatal;
  volatile unsigned closing;
  volatile U64 eager_done;
  volatile U64 eager_batches;
  volatile U64 forward_done;
  volatile U64 forward_batches;
  unsigned padding[6];
};
static_assert(sizeof(Control) == 64);

struct DeviceState {
  unsigned char* queue;
  Control* control;
  U64 stride;
  U64 source;
  U64 destination;
  U64 page_bytes;
  U64 layer_bytes;
  int depth;
  int range_capacity;
  int pages;
  int layers;
  U64* epoch;
  U64* cursor;
  U64* generations;
  U64* stage_generations;
  unsigned* coverage;
  unsigned* scratch;
  U64* keys;
  unsigned* ready;
  U64* counters;
  unsigned* gate; // mask, lock, and attention/dispatch/combine nesting depths
  U64 timeout_cycles;
  U64 command_capacity;
  U64 segment_bytes;
  bool command_mode;
  bool priority;
};

__device__ void fatal(DeviceState state) {
  atomicAdd(state.counters + 10, 1ULL);
  __threadfence_system();
  asm volatile("trap;");
}
__global__ void begin_kernel(DeviceState state) {
  if (state.control->fatal) fatal(state);
  ++*state.epoch;
}
__global__ void invalidate_kernel(DeviceState state, const int* pages, int count) {
  if (state.control->fatal) fatal(state);
  for (int index = threadIdx.x + blockIdx.x * blockDim.x; index < count;
       index += blockDim.x * gridDim.x) {
    const int page = pages[index];
    if (page < 0 || page >= state.pages) fatal(state);
    atomicAdd(state.generations + page, 1ULL);
    atomicAdd(state.counters + 25, 1ULL);
  }
}
__global__ void forward_done_kernel(DeviceState state, const int* active_count) {
  if (state.control->fatal) fatal(state);
  if (active_count && *active_count == 0) return; // Graph warmup / idle padding.
  state.control->forward_batches = *state.cursor;
  __threadfence_system();
  ++state.control->forward_done;
  __threadfence_system();
}
__global__ void check_kernel(DeviceState state, int stage) {
  if (state.control->fatal || state.ready[stage] != 1) fatal(state);
}

__global__ void protect_kernel(DeviceState state, int operation, bool protected_operation) {
  if (state.control->closing) return;
  if (state.control->fatal) fatal(state);
  const U64 start = clock64();
  while (atomicCAS(state.gate + 1, 0U, 1U) != 0) {
    if (clock64() - start > state.timeout_cycles) fatal(state);
    __nanosleep(128);
  }
  if (state.control->closing) {
    atomicExch(state.gate, 0U);
    __threadfence_system();
    atomicExch(state.gate + 1, 0U);
    return;
  }
  unsigned& depth = state.gate[2 + operation];
  if (protected_operation) {
    if (depth == ~0U) fatal(state);
    ++depth;
    atomicOr(state.gate, 1U << operation);
    atomicAdd(state.counters + 11 + operation, 1ULL);
  } else {
    if (!depth) fatal(state);
    if (--depth == 0) atomicAnd(state.gate, ~(1U << operation));
    atomicAdd(state.counters + 14 + operation, 1ULL);
  }
  // Close is allowed while a captured model stream still has gate writes in
  // flight. Its host-visible flag prevents a late close from re-blocking CE.
  if (state.control->closing) atomicExch(state.gate, 0U);
  __threadfence_system();
  atomicExch(state.gate + 1, 0U);
}


constexpr int kPageProducerThreads = 128;
constexpr int kPagesPerWord = 32;
constexpr int kPageProducerWarps = kPageProducerThreads / kPagesPerWord;
constexpr unsigned kAllPageBits = ~0U;

// Only the logical page-table selection is shared within a forward. Dirty
// locations and the stage's actual coverage/generations are checked per call.
struct StepPagePlan {
  U64 epoch;
  const int* table;
  const int* lengths;
  const int* active_count;
  int rows;
  int columns;
};
static_assert(sizeof(StepPagePlan) == 10 * sizeof(unsigned));

// GPU selection is physical-page based. Mark first, then emit runs in physical
// ID order, so fragmented page tables never copy the holes between pages.
__global__ void produce_pages_kernel(
    DeviceState state, int layer, int stage, int direction,
    const int* page_table, const int* seq_lens, int rows, int columns,
    const int* active_count, const int64_t* write_locs, int tokens,
    const int* active_token_count, bool future, bool reuse_step_pages, U64 eager_token) {
  __shared__ Header* header;
  __shared__ U64* sources;
  __shared__ U64* destinations;
  __shared__ U64* sizes;
  __shared__ U64 key;
  __shared__ bool same_key;
  __shared__ bool plan_hit;
  __shared__ unsigned selected_by_warp[kPageProducerWarps];
  __shared__ unsigned needed_by_warp[kPageProducerWarps];
  const int ready_slot = direction * 2 + stage;
  const int word_count = (state.pages - 1) / kPagesPerWord + 1;
  auto* plan = reinterpret_cast<StepPagePlan*>(state.scratch);
  auto* scratch = state.scratch + sizeof(StepPagePlan) / sizeof(unsigned);
  auto* plan_words = scratch + word_count;
  const int active_rows = active_count ? *active_count : rows;
  const int active_tokens = active_token_count ? *active_token_count : tokens;
  if (active_rows < 0 || active_rows > rows || active_tokens < 0 || active_tokens > tokens) {
    if (threadIdx.x == 0) fatal(state);
    return;
  }
  if (threadIdx.x == 0) {
    if (state.control->fatal || state.ready[stage] != 1 ||
        state.ready[2 + stage] != 1) fatal(state);
    const U64 epoch = *state.epoch;
    key = (epoch + static_cast<U64>(future)) * state.layers + layer + 1;
    plan_hit = reuse_step_pages && epoch != 0 && plan->epoch == epoch &&
        plan->table == page_table && plan->lengths == seq_lens &&
        plan->active_count == active_count && plan->rows == rows && plan->columns == columns;
    if (reuse_step_pages) {
      state.counters[plan_hit ? 29 : 28] += 1;
      if (!plan_hit) *plan = {epoch, page_table, seq_lens, active_count, rows, columns};
    }
    same_key = state.keys[stage] == key;
    if (direction && !same_key) fatal(state);
    const U64 ticket = *state.cursor;
    header = reinterpret_cast<Header*>(state.queue + (ticket % state.depth) * state.stride);
    const U64 start = clock64();
    while (header->state != 0) {
      if (state.control->fatal || clock64() - start > state.timeout_cycles) fatal(state);
      __nanosleep(128);
    }
    atomicAdd(state.counters + 9, clock64() - start);
    sources = reinterpret_cast<U64*>(reinterpret_cast<unsigned char*>(header) + sizeof(Header));
    destinations = sources + state.range_capacity;
    sizes = destinations + state.range_capacity;
    state.ready[ready_slot] = 0;
    if (!direction) state.keys[stage] = key;
  }
  __syncthreads();
  auto* coverage = state.coverage + static_cast<U64>(stage) * state.pages;
  auto* stage_generations = state.stage_generations + static_cast<U64>(stage) * state.pages;
  for (int word = threadIdx.x; word < word_count; word += kPageProducerThreads) {
    scratch[word] = 0;
    if (reuse_step_pages && !plan_hit) plan_words[word] = 0;
  }
  if (!direction && !same_key)
    for (U64 page = threadIdx.x; page < static_cast<U64>(state.pages); page += kPageProducerThreads)
      coverage[page] = 0;
  __syncthreads();
  if (!direction && !plan_hit) {
    auto* selected_words = reuse_step_pages ? plan_words : scratch;
    for (U64 index = threadIdx.x; index < static_cast<U64>(active_rows) * columns;
         index += blockDim.x) {
      const int row = index / columns;
      const int column = index % columns;
      const int length = seq_lens[row];
      if (length < 0 || static_cast<U64>(length) > static_cast<U64>(columns) * 64) fatal(state);
      if (column >= (static_cast<U64>(length) + 63) / 64) continue;
      const int page = page_table[index];
      if (page < 0 || page >= state.pages) fatal(state);
      atomicOr(selected_words + page / kPagesPerWord, 1U << (page % kPagesPerWord));
    }
  }
  for (int index = threadIdx.x; index < active_tokens; index += blockDim.x) {
    const int64_t loc = write_locs[index];
    if (loc < 0) continue; // Explicit graph padding; active count gates zero slots.
    const U64 page = static_cast<U64>(loc) / 64;
    if (page >= static_cast<U64>(state.pages)) fatal(state);
    atomicOr(scratch + page / kPagesPerWord, 1U << (page % kPagesPerWord));
  }
  __syncthreads();

  // A warp owns one physical-page word at a time. Filter only set bits and
  // ballot the surviving pages in the original physical order. Accumulate
  // counts here so the writer no longer issues a global atomic for every page.
  const int lane = threadIdx.x % kPagesPerWord;
  const int warp = threadIdx.x / kPagesPerWord;
  unsigned selected = 0, needed = 0;
  for (int word = warp; word < word_count; word += kPageProducerWarps) {
    unsigned marked = 0;
    if (lane == 0) {
      marked = scratch[word];
      if (reuse_step_pages) marked |= plan_words[word];
    }
    marked = __shfl_sync(kAllPageBits, marked, 0);
    if (!marked) continue;
    bool copy = (marked & (1U << lane)) != 0;
    if (copy) {
      const int page = word * kPagesPerWord + lane;
      const U64 generation = state.generations[page];
      const bool resident = coverage[page] && stage_generations[page] == generation;
      if (direction) {
        if (!resident) fatal(state); // Full old page must precede a partial write.
      } else if (resident) {
        copy = false;
      } else {
        coverage[page] = 1;
        stage_generations[page] = generation;
      }
    }
    const unsigned mask = __ballot_sync(kAllPageBits, copy);
    if (lane == 0) {
      scratch[word] = mask;
      selected += __popc(marked);
      needed += __popc(mask);
    }
  }
  if (lane == 0) {
    selected_by_warp[warp] = selected;
    needed_by_warp[warp] = needed;
  }
  __syncthreads();

  // Keep a single writer for the host-mapped command batch and its system
  // fence. It sees only packed words and run boundaries, not individual pages.
  if (threadIdx.x == 0) {
    for (int i = 1; i < kPageProducerWarps; ++i) {
      selected += selected_by_warp[i];
      needed += needed_by_warp[i];
    }
    if (direction) {
      if (needed) atomicAdd(state.counters + 20, static_cast<U64>(needed));
    } else {
      const U64 reused = selected - needed;
      if (reused) {
        atomicAdd(state.counters + 6, reused);
        if (!future) atomicAdd(state.counters + 8, reused);
      }
      if (needed) {
        atomicAdd(state.counters + 19, static_cast<U64>(needed));
        if (same_key) atomicAdd(state.counters + 7, static_cast<U64>(needed));
      }
    }
    unsigned descriptors = 0;
    U64 bytes = 0;
    int run_start = -1;
    auto* words = reinterpret_cast<uint32_t*>(sizes + state.range_capacity);
    xm_dma::Encoder encoder{words, state.command_capacity, state.segment_bytes,
        reinterpret_cast<U64>(state.gate), reinterpret_cast<U64>(state.ready + ready_slot),
        reinterpret_cast<U64>(&header->completed), state.priority};
    auto flush = [&](int end) {
      if (descriptors >= static_cast<unsigned>(state.range_capacity)) fatal(state);
      const U64 offset = static_cast<U64>(run_start) * state.page_bytes;
      const U64 amount = static_cast<U64>(end - run_start) * state.page_bytes;
      const U64 host = state.source + static_cast<U64>(layer) * state.layer_bytes + offset;
      const U64 gpu = state.destination + static_cast<U64>(stage) * state.layer_bytes + offset;
      const U64 source = direction ? gpu : host;
      const U64 destination = direction ? host : gpu;
      sources[descriptors] = source;
      destinations[descriptors] = destination;
      sizes[descriptors++] = amount;
      // Encode directly from registers, without rereading mapped descriptors.
      encoder.append(source, destination, amount);
      bytes += amount;
      run_start = -1;
    };
    if (needed) {
      header->completed = 0;
      encoder.begin();
      for (int word = 0; word < word_count; ++word) {
        const int base = word * kPagesPerWord;
        unsigned mask = scratch[word];
        if (run_start >= 0) {
          if (mask == kAllPageBits) continue; // Run crosses the entire word.
          const int end = __ffs(~mask) - 1;
          flush(base + end);
          mask &= kAllPageBits << end;
        }
        while (mask) {
          const int start = __ffs(mask) - 1;
          const int span = __ffs(~(mask >> start)) - 1;
          run_start = base + start;
          if (span < 0 || start + span == kPagesPerWord) break;
          const int end = start + span;
          flush(base + end);
          mask &= kAllPageBits << end;
        }
      }
      if (run_start >= 0) flush(state.pages);
      encoder.finish();
      if (encoder.stats.overflow || encoder.stats.dwords > 0x1fffffULL) fatal(state);
      header->command_dwords = encoder.stats.dwords;
      header->copy_commands = encoder.stats.copies;
      header->checkpoint_commands = encoder.stats.checkpoints;
      header->segments = encoder.stats.segments;
      header->max_segment_bytes = encoder.stats.max_segment_bytes;
      atomicAdd(state.counters + 21 + direction, 1ULL);
      atomicAdd(state.counters + 23 + direction, encoder.stats.copies);
      atomicAdd(state.counters + 26 + direction, encoder.stats.dwords);
      header->count = descriptors;
      header->bytes = bytes;
      header->stage = ready_slot;
      header->future = future;
      header->key = key;
      ++*state.cursor;
      atomicAdd(state.counters + 0, 1ULL);
      atomicAdd(state.counters + 1, static_cast<U64>(descriptors));
      atomicAdd(state.counters + 2, bytes);
      atomicAdd(state.counters + 17 + direction, bytes);
      if (future) {
        atomicAdd(state.counters + 3, 1ULL);
        atomicAdd(state.counters + 4, bytes);
      }
      __threadfence_system();
      header->state = 1;
    } else {
      atomicAdd(state.counters + 5, 1ULL);
      __threadfence_system();
      state.ready[ready_slot] = 1;
    }
    if (eager_token) {
      state.control->eager_batches = *state.cursor;
      __threadfence_system();
      state.control->eager_done = eager_token;
      __threadfence_system();
    }
  }
}
struct Engine {
  DeviceState state{};
  void* host_queue = nullptr;
  Control* host_control = nullptr;
  int device = 0;
  CUcontext context = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaStream_t recovery_stream = nullptr;
  bool priority_enabled = false;
  size_t segment_bytes = 0;
  U64 eager_issued = 0;
  std::vector<cudaEvent_t> events;
  std::vector<bool> pending;
  std::vector<U64> segment_counts;
  std::vector<std::chrono::steady_clock::time_point> launched;
  std::atomic<bool> stop{false};
  std::atomic<bool> worker_ready{false};
  std::atomic<U64> stats[17]{};
  // Independent from the old CUDA API counters: only the native provider
  // publishes these command buffers, with one actual doorbell per batch.
  std::atomic<U64> command_stats[5]{};
  // CPU atomics consume GPU header counts, without reading any GPU tensor.
  std::atomic<U64> direction_stats[8]{};
  uint64_t hopper = 0;
  using HopperCreate = int (*)(int, uint64_t*);
  using HopperPublish = int (*)(uint64_t, uint64_t, uint32_t);
  using HopperDestroy = int (*)(uint64_t);
  using HopperError = const char* (*)();
  using HopperStats = int (*)(uint64_t, uint64_t*);
  using HopperMetadata = const char* (*)(uint64_t);
  HopperPublish hopper_publish = nullptr;
  HopperDestroy hopper_destroy = nullptr;
  HopperError hopper_error = nullptr;
  HopperStats hopper_statistics = nullptr;
  HopperMetadata hopper_metadata = nullptr;
  std::thread worker;
  std::mutex error_mutex;
  std::string worker_error;

  void trace(const char* phase, U64 value = 0) {
    if (std::getenv("SGLANG_XM_BATCH_DEBUG")) {
      std::fprintf(stderr, "Index page CPU batch %s: %llu\n", phase, value);
      std::fflush(stderr);
    }
  }

  Header* header(int slot) {
    return reinterpret_cast<Header*>(reinterpret_cast<unsigned char*>(host_queue) + slot * state.stride);
  }
  void fail_worker(const std::string& message) {
    { std::lock_guard<std::mutex> lock(error_mutex); worker_error = message; }
    stats[8].fetch_add(1, std::memory_order_relaxed);
    __atomic_store_n(&host_control->fatal, 1U, __ATOMIC_RELEASE);
    // A failure must release CE checkpoint waits from an independent stream.
    if (priority_enabled && recovery_stream) {
      cuStreamWriteValue32(reinterpret_cast<CUstream>(recovery_stream),
                          reinterpret_cast<CUdeviceptr>(state.gate), 0,
                          CU_STREAM_WRITE_VALUE_DEFAULT);
      cuStreamSynchronize(reinterpret_cast<CUstream>(recovery_stream));
    }
    // Release graph waits into an explicit fatal guard. Value 3 is never data-ready.
    for (int stage = 0; stage < 4; ++stage)
      cuStreamWriteValue32(reinterpret_cast<CUstream>(copy_stream),
                          reinterpret_cast<CUdeviceptr>(state.ready + stage), 3,
                          CU_STREAM_WRITE_VALUE_DEFAULT);
  }
  void run() {
    try {
      rt(cudaSetDevice(device), "worker cudaSetDevice");
      dr(cuCtxSetCurrent(context), "worker cuCtxSetCurrent");
      // Model capture can overlap retirement of an earlier eager batch. This
      // thread only touches its independent streams; event queries and async
      // publication must not invalidate another thread's global capture.
      auto capture_mode = cudaStreamCaptureModeRelaxed;
      rt(cudaThreadExchangeStreamCaptureMode(&capture_mode), "publisher capture mode");
      worker_ready.store(true, std::memory_order_release);
      trace("worker initialized");
      U64 next = 0;
      while (!stop.load(std::memory_order_acquire)) {
        bool progress = false;
        for (int slot = 0; slot < state.depth; ++slot) {
          if (!pending[slot]) continue;
          const auto status = state.command_mode
              ? (__atomic_load_n(&header(slot)->completed, __ATOMIC_ACQUIRE) == 1
                    ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY)
              : cuEventQuery(reinterpret_cast<CUevent>(events[slot]));
          if (status == CUDA_SUCCESS) {
            auto* batch = header(slot);
            stats[2].fetch_add(batch->bytes, std::memory_order_relaxed);
            stats[15].fetch_add(segment_counts[slot], std::memory_order_relaxed);
            pending[slot] = false;
            __atomic_store_n(&batch->state, 0U, __ATOMIC_RELEASE);
            // Release last: a drain observing this completed count also sees
            // all byte/segment counters and the retired reusable slot.
            stats[1].fetch_add(1, std::memory_order_release);
            progress = true;
          } else if (status != CUDA_ERROR_NOT_READY) {
            dr(status, "batch completion event");
          } else if (std::chrono::steady_clock::now() - launched[slot] > std::chrono::seconds(30)) {
            throw std::runtime_error("Index page batch copy completion exceeded 30 seconds");
          }
        }
        const int slot = next % state.depth;
        auto* batch = header(slot);
        if (__atomic_load_n(&batch->state, __ATOMIC_ACQUIRE) == 1) {
          trace("logical batch", batch->key);
          if (!batch->count || batch->count > static_cast<unsigned>(state.range_capacity) || batch->stage > 3)
            throw std::runtime_error("Invalid GPU-produced batch header");
          const auto started = std::chrono::steady_clock::now();
          U64 segments = 0;
          if (state.command_mode) {
            if (!batch->command_dwords || batch->command_dwords > state.command_capacity ||
                !batch->copy_commands || !batch->segments ||
                batch->max_segment_bytes > segment_bytes ||
                batch->checkpoint_commands != (priority_enabled ? batch->segments : 0))
              throw std::runtime_error("Invalid GPU-produced native command header");
            // No interpretation, splitting, address rebuilding, stream wait,
            // memcpy API, or graph launch takes place on the publication CPU.
            const uint64_t command_pointer = reinterpret_cast<uint64_t>(state.queue) +
                slot * state.stride + sizeof(Header) + state.range_capacity * 3 * sizeof(U64);
            if (hopper_publish(hopper, command_pointer, batch->command_dwords))
              throw std::runtime_error(std::string("Hopper command publication: ") + hopper_error());
            command_stats[0].fetch_add(1, std::memory_order_relaxed);
            command_stats[1].fetch_add(1, std::memory_order_relaxed);
            command_stats[2].fetch_add(batch->copy_commands, std::memory_order_relaxed);
            command_stats[3].fetch_add(batch->checkpoint_commands, std::memory_order_relaxed);
            command_stats[4].fetch_add(batch->command_dwords, std::memory_order_relaxed);
            const int direction = batch->stage / 2;
            direction_stats[direction * 4].fetch_add(1, std::memory_order_relaxed);
            direction_stats[direction * 4 + 1].fetch_add(batch->bytes, std::memory_order_relaxed);
            direction_stats[direction * 4 + 2].fetch_add(batch->copy_commands, std::memory_order_relaxed);
            direction_stats[direction * 4 + 3].fetch_add(batch->command_dwords, std::memory_order_relaxed);
            segments = batch->segments;
            stats[12].fetch_add(segments, std::memory_order_relaxed);
            stats[13].fetch_add(batch->copy_commands, std::memory_order_relaxed);
            stats[14].fetch_add(batch->checkpoint_commands, std::memory_order_relaxed);
            stats[16].store(std::max<U64>(stats[16].load(), batch->max_segment_bytes));
          }
          stats[3].fetch_add(batch->count, std::memory_order_relaxed);
          stats[4].fetch_add(batch->bytes, std::memory_order_relaxed);
          if (batch->future) {
            stats[5].fetch_add(1, std::memory_order_relaxed);
            stats[6].fetch_add(batch->bytes, std::memory_order_relaxed);
          }
          stats[9].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - started).count(),
                            std::memory_order_relaxed);
          pending[slot] = true;
          segment_counts[slot] = segments;
          launched[slot] = std::chrono::steady_clock::now();
          __atomic_store_n(&batch->state, 2U, __ATOMIC_RELEASE);
          ++next;
          stats[11].fetch_add(1, std::memory_order_release);
          progress = true;
        }
        if (!progress) {
          stats[7].fetch_add(1, std::memory_order_relaxed);
          std::this_thread::yield();
        }
      }
    } catch (const std::exception& error) { fail_worker(error.what()); }
  }
  void assert_healthy() {
    if (__atomic_load_n(&host_control->fatal, __ATOMIC_ACQUIRE)) {
      std::lock_guard<std::mutex> lock(error_mutex);
      throw std::runtime_error(worker_error.empty() ? "Index page CPU batch worker failed" : worker_error);
    }
  }
  void wait_publication(volatile U64* done, volatile U64* batches, U64 target) {
    // A host-blocking pageable D2H can hold CUDA's submission lock. Poll only
    // mapped CPU memory/atomics until all relevant commands have been queued.
    // This is a publication fence, not a payload or GPU-compute completion wait.
    const auto started = std::chrono::steady_clock::now();
    while (__atomic_load_n(done, __ATOMIC_ACQUIRE) < target ||
           stats[11].load(std::memory_order_acquire) <
               __atomic_load_n(batches, __ATOMIC_ACQUIRE)) {
      assert_healthy();
      if (std::chrono::steady_clock::now() - started > std::chrono::seconds(30))
        throw std::runtime_error("Index page CPU command publication fence timed out");
      std::this_thread::yield();
    }
  }
  void drain() {
    // Do not enter a blocking device sync while an abandoned protected scope
    // holds CE waits. Normal scopes enqueue their GPU release without a CPU
    // round trip; this bounded check is only a diagnostic drain safeguard.
    if (priority_enabled) {
      const auto start = std::chrono::steady_clock::now();
      unsigned mask = 0;
      do {
        rt(cudaMemcpyAsync(&mask, state.gate, sizeof(mask), cudaMemcpyDeviceToHost,
                           recovery_stream), "read priority gate for drain");
        rt(cudaStreamSynchronize(recovery_stream), "priority drain check");
        if (!mask) break;
        assert_healthy();
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30))
          throw std::runtime_error("Index page drain has an unreleased protected stage");
        std::this_thread::yield();
      } while (true);
    }
    rt(cudaDeviceSynchronize(), "finish GPU descriptor producers");
    U64 expected = 0;
    rt(cudaMemcpy(&expected, state.cursor, sizeof(expected), cudaMemcpyDeviceToHost),
       "read published batch count");
    // Future descriptors have no consumer wait in their producing graph.
    // Wait for their CPU publication as well as the recorded DMA completion.
    const auto start = std::chrono::steady_clock::now();
    while (stats[11].load(std::memory_order_acquire) < expected ||
           stats[1].load(std::memory_order_acquire) < expected) {
      assert_healthy();
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30))
        throw std::runtime_error("Index page published batch drain exceeded 30 seconds");
      std::this_thread::yield();
    }
    rt(cudaStreamSynchronize(copy_stream), "drain Index page batch-copy stream");
    assert_healthy();
  }
  ~Engine() {
    if (host_control) __atomic_store_n(&host_control->closing, 1U, __ATOMIC_RELEASE);
    // Teardown cannot depend on a model stream which may itself wait for CE.
    if (priority_enabled && recovery_stream) {
      cuStreamWriteValue32(reinterpret_cast<CUstream>(recovery_stream),
                          reinterpret_cast<CUdeviceptr>(state.gate), 0,
                          CU_STREAM_WRITE_VALUE_DEFAULT);
      cudaStreamSynchronize(recovery_stream);
    }
    stop.store(true, std::memory_order_release);
    if (worker.joinable()) worker.join();
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    for (auto event : events) if (event) cudaEventDestroy(event);
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (recovery_stream) cudaStreamDestroy(recovery_stream);
    if (host_queue) cudaFreeHost(host_queue);
    if (host_control) cudaFreeHost(host_control);
  }
};

Engine* engine(uint64_t handle) {
  if (!handle) throw std::invalid_argument("Index page CPU batch engine was closed");
  return reinterpret_cast<Engine*>(handle);
}

// Runtime stream capture APIs changed their signatures in CUDA 13. This source
// intentionally targets that API, and fails compilation on older toolchains.
void wait_ready(Engine* value, int stage, cudaStream_t stream) {
  cudaStreamCaptureStatus capture;
  rt(cudaStreamIsCapturing(stream, &capture), "cudaStreamIsCapturing");
  if (capture == cudaStreamCaptureStatusActive) {
    unsigned long long id = 0;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* dependencies = nullptr;
    size_t count = 0;
    rt(cudaStreamGetCaptureInfo(stream, &capture, &id, &graph, &dependencies, nullptr, &count),
       "cudaStreamGetCaptureInfo");
    CUstreamBatchMemOpParams operation{};
    operation.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    operation.waitValue.address = reinterpret_cast<CUdeviceptr>(value->state.ready + stage);
    operation.waitValue.value = 1;
    operation.waitValue.flags = CU_STREAM_WAIT_VALUE_AND;
    CUDA_BATCH_MEM_OP_NODE_PARAMS params{};
    params.ctx = value->context;
    params.count = 1;
    params.paramArray = &operation;
    CUgraphNode node = nullptr;
    dr(cuGraphAddBatchMemOpNode(&node, reinterpret_cast<CUgraph>(graph),
                              reinterpret_cast<const CUgraphNode*>(dependencies), count, &params),
       "cuGraphAddBatchMemOpNode(completion wait)");
    auto runtime_node = reinterpret_cast<cudaGraphNode_t>(node);
    rt(cudaStreamUpdateCaptureDependencies(stream, &runtime_node, nullptr, 1,
                                           cudaStreamSetCaptureDependencies),
       "cudaStreamUpdateCaptureDependencies");
  } else {
    dr(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                         reinterpret_cast<CUdeviceptr>(value->state.ready + stage),
                         1, CU_STREAM_WAIT_VALUE_AND), "cuStreamWaitValue32");
  }
}
} // namespace

extern "C" const char* xm_pages_last_error() { return last_error.c_str(); }
extern "C" int xm_pages_mapped_pointer(uint64_t host, int device, uint64_t* output) {
  return guarded([&] {
    rt(cudaSetDevice(device), "cudaSetDevice");
    cudaPointerAttributes attributes{};
    rt(cudaPointerGetAttributes(&attributes, reinterpret_cast<void*>(host)), "pinned pointer attributes");
    if (attributes.type != cudaMemoryTypeHost)
      throw std::invalid_argument("Index page bounds backing must be CUDA pinned host memory");
    void* pointer = nullptr;
    rt(cudaHostGetDevicePointer(&pointer, reinterpret_cast<void*>(host), 0), "cudaHostGetDevicePointer");
    *output = reinterpret_cast<uint64_t>(pointer);
  });
}

extern "C" int xm_pages_create(
    uint64_t source, uint64_t destination, uint64_t page_bytes,
    int pages, int layers, int range_capacity, int depth, int device,
    uint64_t epoch, uint64_t cursor, uint64_t generations,
    uint64_t stage_generations, uint64_t coverage, uint64_t keys,
    uint64_t ready, uint64_t counters, uint64_t gate, uint64_t scratch, uint64_t segment_bytes,
    int priority_enabled, uint64_t* output) {
  return guarded([&] {
    if (!source || !destination || !page_bytes || range_capacity < 1 || pages < 1 ||
        layers < 1 || depth < 2 || depth > 1024 || !gate || !scratch ||
        !segment_bytes || segment_bytes > 0x7fffffffULL ||
        page_bytes > ~U64{0} / static_cast<U64>(pages) ||
        page_bytes * pages > ~U64{0} / static_cast<U64>(layers))
      throw std::invalid_argument("Invalid Index page batch geometry");
    rt(cudaSetDevice(device), "cudaSetDevice");
    auto* value = new Engine;
    try {
      value->device = device;
      dr(cuCtxGetCurrent(&value->context), "cuCtxGetCurrent");
      value->state.source = source;
      value->state.destination = destination;
      value->state.page_bytes = page_bytes;
      value->state.layer_bytes = page_bytes * pages;
      value->state.depth = depth;
      value->state.range_capacity = range_capacity;
      value->state.pages = pages;
      value->state.layers = layers;
      value->state.epoch = reinterpret_cast<U64*>(epoch);
      value->state.cursor = reinterpret_cast<U64*>(cursor);
      value->state.generations = reinterpret_cast<U64*>(generations);
      value->state.stage_generations = reinterpret_cast<U64*>(stage_generations);
      value->state.coverage = reinterpret_cast<unsigned*>(coverage);
      value->state.scratch = reinterpret_cast<unsigned*>(scratch);
      value->state.keys = reinterpret_cast<U64*>(keys);
      value->state.ready = reinterpret_cast<unsigned*>(ready);
      value->state.counters = reinterpret_cast<U64*>(counters);
      value->state.gate = reinterpret_cast<unsigned*>(gate);
      value->priority_enabled = priority_enabled != 0;
      value->segment_bytes = segment_bytes;
      value->state.segment_bytes = segment_bytes;
      value->state.priority = priority_enabled != 0;
      value->state.stride = ((sizeof(Header) + range_capacity * 3 * sizeof(U64) + 63) / 64) * 64;
      rt(cudaHostAlloc(&value->host_queue, depth * value->state.stride,
                       cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(descriptor ring)");
      std::memset(value->host_queue, 0, depth * value->state.stride);
      void* queue_device = nullptr;
      rt(cudaHostGetDevicePointer(&queue_device, value->host_queue, 0), "mapped descriptor ring");
      value->state.queue = reinterpret_cast<unsigned char*>(queue_device);
      rt(cudaHostAlloc(&value->host_control, sizeof(Control),
                       cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(control)");
      std::memset(value->host_control, 0, sizeof(Control));
      void* control_device = nullptr;
      rt(cudaHostGetDevicePointer(&control_device, value->host_control, 0), "mapped control");
      value->state.control = reinterpret_cast<Control*>(control_device);
      int clock_rate = 0;
      rt(cudaDeviceGetAttribute(&clock_rate, cudaDevAttrClockRate, device), "device clock rate");
      value->state.timeout_cycles = static_cast<U64>(clock_rate) * 1000ULL * 30ULL;
      rt(cudaStreamCreateWithFlags(&value->copy_stream, cudaStreamNonBlocking), "create batch-copy stream");
      rt(cudaStreamCreateWithFlags(&value->recovery_stream, cudaStreamNonBlocking), "create recovery stream");
      value->events.resize(depth, nullptr);
      value->pending.resize(depth, false);
      value->segment_counts.resize(depth, 0);
      value->launched.resize(depth);
      for (int slot = 0; slot < depth; ++slot)
        rt(cudaEventCreateWithFlags(&value->events[slot], cudaEventDisableTiming), "create batch event");
      value->worker = std::thread([value] { value->run(); });
      // Finish one-time Runtime initialization before model D2H can depend on
      // this worker. Steady-state publication only uses Driver APIs.
      const auto started = std::chrono::steady_clock::now();
      while (!value->worker_ready.load(std::memory_order_acquire)) {
        value->assert_healthy();
        if (std::chrono::steady_clock::now() - started > std::chrono::seconds(10))
          throw std::runtime_error("Index page CPU publisher initialization timed out");
        std::this_thread::yield();
      }
      *output = reinterpret_cast<uint64_t>(value);
    } catch (...) { delete value; throw; }
  });
}
extern "C" int xm_pages_begin(uint64_t handle, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    begin_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(value->state);
    rt(cudaGetLastError(), "begin batch epoch");
  });
}
extern "C" int xm_pages_enable_gpu_commands(uint64_t handle) {
  return guarded([&] {
    auto* value = engine(handle);
    value->assert_healthy();
    if (value->eager_issued || value->stats[11].load() || value->state.command_mode)
      throw std::runtime_error("Configure GPU command buffers once, before any producer/capture");
    auto create = reinterpret_cast<Engine::HopperCreate>(dlsym(RTLD_DEFAULT, "xm_hopper_create"));
    value->hopper_publish = reinterpret_cast<Engine::HopperPublish>(dlsym(RTLD_DEFAULT, "xm_hopper_publish"));
    value->hopper_destroy = reinterpret_cast<Engine::HopperDestroy>(dlsym(RTLD_DEFAULT, "xm_hopper_destroy"));
    value->hopper_error = reinterpret_cast<Engine::HopperError>(dlsym(RTLD_DEFAULT, "xm_hopper_last_error"));
    value->hopper_statistics = reinterpret_cast<Engine::HopperStats>(dlsym(RTLD_DEFAULT, "xm_hopper_statistics"));
    value->hopper_metadata = reinterpret_cast<Engine::HopperMetadata>(dlsym(RTLD_DEFAULT, "xm_hopper_metadata"));
    if (!create || !value->hopper_publish || !value->hopper_destroy || !value->hopper_error ||
        !value->hopper_statistics || !value->hopper_metadata)
      throw std::runtime_error("GPU command mode requires the preloaded Hopper RM publisher; no CUDA API fallback");
    if (value->state.layer_bytes / value->state.pages != value->state.page_bytes)
      throw std::invalid_argument("GPU command geometry exceeds uint64 address arithmetic");
    const auto capacity = xm_dma::capacity_words(value->state.range_capacity, value->state.layer_bytes,
                                                value->segment_bytes, value->priority_enabled);
    if (!capacity || capacity > 0x1fffffULL)
      throw std::invalid_argument("GPU command capacity exceeds one Hopper pushbuffer entry");
    if (create(value->device, &value->hopper))
      throw std::runtime_error(std::string("Hopper queue initialization: ") + value->hopper_error());
    // The observer captures the current CUDA VASpace before this queue is
    // created. Map the pinned source through that same context, never a raw
    // CPU pointer in a different RM address space.
    void* mapped_source = nullptr;
    rt(cudaHostGetDevicePointer(&mapped_source, reinterpret_cast<void*>(value->state.source), 0),
       "map source for native CE address space");
    value->state.source = reinterpret_cast<U64>(mapped_source);
    value->stop.store(true, std::memory_order_release);
    value->worker.join();
    value->state.command_capacity = capacity;
    value->state.stride = ((sizeof(Header) + value->state.range_capacity * 3 * sizeof(U64) +
                           capacity * sizeof(uint32_t) + 63) / 64) * 64;
    rt(cudaFreeHost(value->host_queue), "replace descriptor queue");
    value->host_queue = nullptr;
    rt(cudaHostAlloc(&value->host_queue, value->state.depth * value->state.stride,
                    cudaHostAllocMapped | cudaHostAllocPortable), "allocate native command ring");
    std::memset(value->host_queue, 0, value->state.depth * value->state.stride);
    void* device_queue = nullptr;
    rt(cudaHostGetDevicePointer(&device_queue, value->host_queue, 0), "map native command ring");
    value->state.queue = reinterpret_cast<unsigned char*>(device_queue);
    value->state.command_mode = true;
    value->stop.store(false, std::memory_order_release);
    value->worker_ready.store(false, std::memory_order_release);
    value->worker = std::thread([value] { value->run(); });
    const auto started = std::chrono::steady_clock::now();
    while (!value->worker_ready.load(std::memory_order_acquire)) {
      value->assert_healthy();
      if (std::chrono::steady_clock::now() - started > std::chrono::seconds(10))
        throw std::runtime_error("Native command publisher initialization timed out");
      std::this_thread::yield();
    }
  });
}
extern "C" int xm_pages_command_metadata(uint64_t handle, uint64_t* output) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    output[0] = value->state.command_mode;
    output[1] = value->state.command_capacity;
    output[2] = value->state.stride;
    output[3] = value->state.depth;
    for (int index = 0; index < 5; ++index) output[4 + index] = value->command_stats[index].load();
    std::fill(output + 9, output + 14, 0);
    if (value->hopper && value->hopper_statistics(value->hopper, output + 9))
      throw std::runtime_error(value->hopper_error());
  });
}
extern "C" const char* xm_pages_provider_metadata(uint64_t handle) {
  try {
    auto* value = engine(handle); value->assert_healthy();
    return value->hopper ? value->hopper_metadata(value->hopper) : "{}";
  } catch (const std::exception& error) { last_error = error.what(); return nullptr; }
}
// Snapshot only after publication or a drain, with subsequent producers held
// by the caller. Padding is not copied or submitted; dwords is the GPU prefix.
extern "C" int xm_pages_command_snapshot(uint64_t handle, int slot, uint64_t* metadata,
                                          uint32_t* output, uint64_t capacity) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (!value->state.command_mode || slot < 0 || slot >= value->state.depth)
      throw std::invalid_argument("Invalid command snapshot slot or transport");
    auto* header = value->header(slot);
    const unsigned count = __atomic_load_n(&header->command_dwords, __ATOMIC_ACQUIRE);
    if (count > capacity || count > value->state.command_capacity)
      throw std::invalid_argument("Command snapshot capacity is too small");
    const uint64_t fields[] = {header->state, header->count, header->stage, header->future,
        header->key, header->bytes, count, header->copy_commands, header->checkpoint_commands,
        header->segments, header->max_segment_bytes, header->completed};
    std::copy(fields, fields + 12, metadata);
    auto* words = reinterpret_cast<uint32_t*>(reinterpret_cast<unsigned char*>(header) +
                                               sizeof(Header) + value->state.range_capacity * 3 * sizeof(U64));
    std::copy(words, words + count, output);
  });
}

void submit_pages(Engine* value, int layer, int stage, int direction,
                  uint64_t page_table, uint64_t seq_lens, int rows, int columns,
                  uint64_t active_count, uint64_t locs, int tokens,
                  uint64_t active_tokens, bool future, bool reuse_step_pages, uint64_t stream) {
  value->assert_healthy();
  if (layer < 0 || layer >= value->state.layers || stage != (layer & 1) ||
      rows < 0 || columns < 0 || tokens < 0 || (rows && (!page_table || !seq_lens)) ||
      (tokens && !locs) || (rows && !columns))
    throw std::invalid_argument("Invalid index page request");
  auto target = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus capture;
  rt(cudaStreamIsCapturing(target, &capture), "query page producer capture");
  const U64 eager_token = capture == cudaStreamCaptureStatusActive ? 0 : ++value->eager_issued;
  wait_ready(value, stage, target);
  wait_ready(value, stage + 2, target);
  produce_pages_kernel<<<1, kPageProducerThreads, 0, target>>>(value->state, layer, stage, direction,
      reinterpret_cast<const int*>(page_table), reinterpret_cast<const int*>(seq_lens),
      rows, columns, reinterpret_cast<const int*>(active_count),
      reinterpret_cast<const int64_t*>(locs), tokens,
      reinterpret_cast<const int*>(active_tokens), future, reuse_step_pages, eager_token);
  rt(cudaGetLastError(), "produce index page COPY/WAIT commands");
}
extern "C" int xm_pages_request(
    uint64_t handle, int layer, int stage, uint64_t page_table, uint64_t seq_lens,
    int rows, int columns, uint64_t active_count, uint64_t write_locs,
    int tokens, uint64_t active_tokens, int future, int reuse_step_pages, uint64_t stream) {
  return guarded([&] { submit_pages(engine(handle), layer, stage, 0, page_table, seq_lens,
      rows, columns, active_count, write_locs, tokens, active_tokens, future != 0, reuse_step_pages != 0, stream); });
}
extern "C" int xm_pages_commit(
    uint64_t handle, int layer, int stage, uint64_t locs, int tokens,
    uint64_t active_tokens, uint64_t stream) {
  return guarded([&] { submit_pages(engine(handle), layer, stage, 1, 0, 0, 0, 0,
      0, locs, tokens, active_tokens, false, false, stream); });
}
extern "C" int xm_pages_wait(uint64_t handle, int direction, int stage, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (direction < 0 || direction > 1 || stage < 0 || stage > 1)
      throw std::invalid_argument("Invalid page completion slot");
    auto target = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture;
    rt(cudaStreamIsCapturing(target, &capture), "query page consumer capture");
    if (capture != cudaStreamCaptureStatusActive && value->eager_issued)
      value->wait_publication(&value->host_control->eager_done,
                              &value->host_control->eager_batches, value->eager_issued);
    const int slot = direction * 2 + stage;
    wait_ready(value, slot, target);
    check_kernel<<<1, 1, 0, target>>>(value->state, slot);
    rt(cudaGetLastError(), "page completion fatal guard");
  });
}
extern "C" int xm_pages_invalidate(uint64_t handle, uint64_t pages, int count, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (count < 0 || (count && !pages)) throw std::invalid_argument("Invalid invalidation pages");
    if (!count) return;
    invalidate_kernel<<<(count + 127) / 128, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        value->state, reinterpret_cast<const int*>(pages), count);
    rt(cudaGetLastError(), "invalidate physical page generations");
  });
}
extern "C" int xm_pages_drain(uint64_t handle) {
  return guarded([&] { engine(handle)->drain(); });
}
extern "C" int xm_pages_close_prepare(uint64_t handle) {
  return guarded([&] {
    auto* value = engine(handle);
    __atomic_store_n(&value->host_control->closing, 1U, __ATOMIC_RELEASE);
    if (value->priority_enabled) {
      dr(cuStreamWriteValue32(reinterpret_cast<CUstream>(value->recovery_stream),
                             reinterpret_cast<CUdeviceptr>(value->state.gate), 0,
                             CU_STREAM_WRITE_VALUE_DEFAULT), "release priority for close");
      rt(cudaStreamSynchronize(value->recovery_stream), "finish priority recovery");
    }
  });
}
extern "C" int xm_pages_protect(uint64_t handle, int operation, int protected_operation,
                                uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (!value->priority_enabled || operation < 0 || operation > 2)
      throw std::invalid_argument("Index page priority protection is disabled or operation is invalid");
    protect_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        value->state, operation, protected_operation != 0);
    rt(cudaGetLastError(), "priority semaphore update");
  });
}
extern "C" int xm_pages_mark_forward(uint64_t handle, uint64_t active_count, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    forward_done_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        value->state, reinterpret_cast<const int*>(active_count));
    rt(cudaGetLastError(), "mark forward publication boundary");
  });
}
extern "C" int xm_pages_forward_target(uint64_t handle, uint64_t* output) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    *output = __atomic_load_n(&value->host_control->forward_done, __ATOMIC_ACQUIRE) + 1;
  });
}
extern "C" int xm_pages_publish_wait(uint64_t handle, uint64_t target) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    value->wait_publication(&value->host_control->forward_done,
                            &value->host_control->forward_batches, target);
  });
}
extern "C" int xm_pages_statistics(uint64_t handle, uint64_t* output, int synchronize) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (synchronize) value->drain();
    for (int index = 0; index < 17; ++index) output[index] = value->stats[index].load(std::memory_order_relaxed);
    output[10] = value->state.stride * value->state.depth + sizeof(Control);
  });
}
extern "C" int xm_pages_direction_statistics(uint64_t handle, uint64_t* output) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    for (int index = 0; index < 8; ++index)
      output[index] = value->direction_stats[index].load(std::memory_order_relaxed);
  });
}
extern "C" int xm_pages_destroy(uint64_t handle) {
  return guarded([&] {
    auto* value = engine(handle);
    try {
      rt(cudaSetDevice(value->device), "cudaSetDevice");
      __atomic_store_n(&value->host_control->closing, 1U, __ATOMIC_RELEASE);
      if (value->priority_enabled) {
        dr(cuStreamWriteValue32(reinterpret_cast<CUstream>(value->recovery_stream),
                               reinterpret_cast<CUdeviceptr>(value->state.gate), 0,
                               CU_STREAM_WRITE_VALUE_DEFAULT), "release priority for close");
        rt(cudaStreamSynchronize(value->recovery_stream), "finish priority recovery");
      }
      value->drain();
      value->stop.store(true, std::memory_order_release);
      if (value->worker.joinable()) value->worker.join();
      if (value->hopper) {
        if (value->hopper_destroy(value->hopper))
          throw std::runtime_error(std::string("Native CE teardown: ") + value->hopper_error());
        value->hopper = 0;
      }
    } catch (...) {
      // Stop CPU publication but preserve the engine, command/control pinned
      // buffers, and all GPU address owners. A failed CUDA drain or channel
      // cancellation is not proof that CE has stopped touching these bytes.
      __atomic_store_n(&value->host_control->closing, 1U, __ATOMIC_RELEASE);
      value->stop.store(true, std::memory_order_release);
      if (value->worker.joinable()) value->worker.join();
      throw;
    }
    delete value;
  });
}
