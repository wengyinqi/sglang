// Quest bounds prefetch: GPU native Hopper COPY/WAIT command production,
// CPU GPFIFO batch publication and MMIO doorbell. The prior CUDA 13 segmented
// API path remains available as an experimental control.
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
#include "xm_bounds_segments.h"
#include "xm_dma_commands.h"

#if CUDART_VERSION < 13000
#error "Quest CPU batch publication requires the CUDA 13 batch memcpy API"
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
  U64 request_bytes;
  U64 layer_bytes;
  int depth;
  int requests;
  int pages;
  int layers;
  U64* epoch;
  U64* cursor;
  U64* generations;
  U64* stage_generations;
  int* coverage;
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
__global__ void invalidate_kernel(DeviceState state, int request) {
  if (state.control->fatal) fatal(state);
  ++state.generations[request];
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

// One block compacts contiguous, uncovered complete-page ranges. The CPU never
// walks requests, computes page coverage, or constructs transfer addresses.
__global__ void produce_kernel(
    DeviceState state, int layer, const int64_t* requests,
    const int* page_counts, int rows, const int* active_count, bool future, U64 eager_token) {
  __shared__ Header* header;
  __shared__ U64* sources;
  __shared__ U64* destinations;
  __shared__ U64* sizes;
  __shared__ unsigned descriptors;
  __shared__ U64 bytes;
  __shared__ U64 key;
  __shared__ bool same_key;
  const int stage = layer & 1;
  if (threadIdx.x == 0) {
    if (state.control->fatal || state.ready[stage] != 1) fatal(state);
    key = (*state.epoch + static_cast<U64>(future)) * state.layers + layer + 1;
    same_key = state.keys[stage] == key;
    const U64 ticket = *state.cursor;
    header = reinterpret_cast<Header*>(state.queue + (ticket % state.depth) * state.stride);
    const U64 start = clock64();
    while (header->state != 0) {
      if (state.control->fatal || clock64() - start > state.timeout_cycles) fatal(state);
      __nanosleep(128);
    }
    atomicAdd(state.counters + 9, clock64() - start);
    sources = reinterpret_cast<U64*>(reinterpret_cast<unsigned char*>(header) + sizeof(Header));
    destinations = sources + state.requests;
    sizes = destinations + state.requests;
    descriptors = 0;
    bytes = 0;
    state.ready[stage] = 0;
    state.keys[stage] = key;
  }
  __syncthreads();
  if (!same_key) {
    for (int r = threadIdx.x; r < state.requests; r += blockDim.x)
      state.coverage[stage * state.requests + r] = 0;
  }
  __syncthreads();
  int active_rows = active_count ? *active_count : rows;
  if (active_rows < 0 || active_rows > rows) {
    if (threadIdx.x == 0) fatal(state);
    return;
  }
  for (int index = threadIdx.x; index < active_rows; index += blockDim.x) {
    const int64_t r = requests[index];
    // A negative slot is explicit graph padding; all other out-of-range rows
    // indicate an invalid request list rather than an empty batch.
    if (r < 0) continue;
    if (r >= state.requests) fatal(state);
    const int pages = page_counts[r];
    if (pages < 0 || pages > state.pages) fatal(state);
    const int metadata = stage * state.requests + static_cast<int>(r);
    const U64 generation = state.generations[r];
    const bool matching = same_key && state.stage_generations[metadata] == generation;
    int covered = matching ? state.coverage[metadata] : 0;
    if (covered > pages) covered = 0; // Shrinking/reinitialized page state.
    if (pages > covered) {
      const unsigned descriptor = atomicAdd(&descriptors, 1U);
      if (descriptor >= state.requests) fatal(state);
      const U64 offset = r * state.request_bytes + static_cast<U64>(covered) * state.page_bytes;
      const U64 amount = static_cast<U64>(pages - covered) * state.page_bytes;
      sources[descriptor] = state.source + static_cast<U64>(layer) * state.layer_bytes + offset;
      destinations[descriptor] = state.destination + static_cast<U64>(stage) * state.layer_bytes + offset;
      sizes[descriptor] = amount;
      atomicAdd(&bytes, amount);
      if (covered > 0) atomicAdd(state.counters + 7, 1ULL);
    } else if (pages > 0) {
      atomicAdd(state.counters + 6, 1ULL);
      if (!future && matching) atomicAdd(state.counters + 8, 1ULL);
    }
    state.stage_generations[metadata] = generation;
    state.coverage[metadata] = pages;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (descriptors) {
      if (state.command_mode) {
        auto* words = reinterpret_cast<uint32_t*>(sizes + state.requests);
        header->completed = 0;
        xm_dma::Encoder encoder{words, state.command_capacity, state.segment_bytes,
            reinterpret_cast<U64>(state.gate), reinterpret_cast<U64>(state.ready + stage),
            reinterpret_cast<U64>(&header->completed), state.priority};
        encoder.begin();
        for (unsigned index = 0; index < descriptors; ++index)
          encoder.append(sources[index], destinations[index], sizes[index]);
        encoder.finish();
        if (encoder.stats.overflow || encoder.stats.dwords > 0x1fffffULL) fatal(state);
        header->command_dwords = encoder.stats.dwords;
        header->copy_commands = encoder.stats.copies;
        header->checkpoint_commands = encoder.stats.checkpoints;
        header->segments = encoder.stats.segments;
        header->max_segment_bytes = encoder.stats.max_segment_bytes;
      }
      header->count = descriptors;
      header->bytes = bytes;
      header->stage = stage;
      header->future = future;
      header->key = key;
      ++*state.cursor;
      atomicAdd(state.counters + 0, 1ULL);
      atomicAdd(state.counters + 1, static_cast<U64>(descriptors));
      atomicAdd(state.counters + 2, bytes);
      if (future) {
        atomicAdd(state.counters + 3, 1ULL);
        atomicAdd(state.counters + 4, bytes);
      }
      __threadfence_system();
      header->state = 1;
    } else {
      atomicAdd(state.counters + 5, 1ULL);
      __threadfence_system();
      state.ready[stage] = 1;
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
      std::fprintf(stderr, "Quest CPU batch %s: %llu\n", phase, value);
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
    for (int stage = 0; stage < 2; ++stage)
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
      CUmemcpyAttributes attributes{};
      attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
      size_t attribute_index = 0;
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
            throw std::runtime_error("Quest batch copy completion exceeded 30 seconds");
          }
        }
        const int slot = next % state.depth;
        auto* batch = header(slot);
        if (__atomic_load_n(&batch->state, __ATOMIC_ACQUIRE) == 1) {
          trace("logical batch", batch->key);
          if (!batch->count || batch->count > static_cast<unsigned>(state.requests) || batch->stage > 1)
            throw std::runtime_error("Invalid GPU-produced batch header");
          auto* arrays = reinterpret_cast<unsigned char*>(batch) + sizeof(Header);
          auto* sources = reinterpret_cast<const void* const*>(arrays);
          auto* destinations = reinterpret_cast<void* const*>(arrays + state.requests * sizeof(U64));
          auto* sizes = reinterpret_cast<const size_t*>(arrays + state.requests * 2 * sizeof(U64));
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
                slot * state.stride + sizeof(Header) + state.requests * 3 * sizeof(U64);
            if (hopper_publish(hopper, command_pointer, batch->command_dwords))
              throw std::runtime_error(std::string("Hopper command publication: ") + hopper_error());
            command_stats[0].fetch_add(1, std::memory_order_relaxed);
            command_stats[1].fetch_add(1, std::memory_order_relaxed);
            command_stats[2].fetch_add(batch->copy_commands, std::memory_order_relaxed);
            command_stats[3].fetch_add(batch->checkpoint_commands, std::memory_order_relaxed);
            command_stats[4].fetch_add(batch->command_dwords, std::memory_order_relaxed);
            segments = batch->segments;
            stats[12].fetch_add(segments, std::memory_order_relaxed);
            stats[13].fetch_add(batch->copy_commands, std::memory_order_relaxed);
            stats[14].fetch_add(batch->checkpoint_commands, std::memory_order_relaxed);
            stats[16].store(std::max<U64>(stats[16].load(), batch->max_segment_bytes));
          } else {
            xm_bounds::for_each_copy_segment(sources, destinations, sizes, batch->count,
              segment_bytes, [&](const auto& src, const auto& dst, const auto& amount,
                                 size_t bytes) {
                if (priority_enabled) {
                  dr(cuStreamWaitValue32(reinterpret_cast<CUstream>(copy_stream),
                      reinterpret_cast<CUdeviceptr>(state.gate), 0,
                      CU_STREAM_WAIT_VALUE_EQ), "CE priority checkpoint wait");
                  stats[14].fetch_add(1, std::memory_order_relaxed);
                }
                trace("segment submit begin", bytes);
                // Publication fences keep a host-blocking consumer from
                // holding CUDA's lock while these Driver commands are appended.
                std::vector<CUdeviceptr> source_addresses(src.size()), destination_addresses(src.size());
                for (size_t index = 0; index < src.size(); ++index) {
                  source_addresses[index] = reinterpret_cast<CUdeviceptr>(src[index]);
                  destination_addresses[index] = reinterpret_cast<CUdeviceptr>(dst[index]);
                }
                dr(cuMemcpyBatchAsync(destination_addresses.data(), source_addresses.data(),
                    const_cast<size_t*>(amount.data()), src.size(), &attributes,
                    &attribute_index, 1, reinterpret_cast<CUstream>(copy_stream)), "cuMemcpyBatchAsync");
                trace("segment submitted", bytes);
                ++segments;
                stats[0].fetch_add(1, std::memory_order_relaxed);
                stats[12].fetch_add(1, std::memory_order_relaxed);
                stats[13].fetch_add(src.size(), std::memory_order_relaxed);
                stats[16].store(std::max<U64>(stats[16].load(std::memory_order_relaxed), bytes),
                                std::memory_order_relaxed);
              });
            dr(cuStreamWriteValue32(reinterpret_cast<CUstream>(copy_stream),
                                 reinterpret_cast<CUdeviceptr>(state.ready + batch->stage),
                                 1, CU_STREAM_WRITE_VALUE_DEFAULT), "copy completion stream write");
          trace("completion write submitted");
          dr(cuEventRecord(reinterpret_cast<CUevent>(events[slot]),
                           reinterpret_cast<CUstream>(copy_stream)), "batch completion event record");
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
      throw std::runtime_error(worker_error.empty() ? "Quest CPU batch worker failed" : worker_error);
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
        throw std::runtime_error("Quest CPU command publication fence timed out");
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
          throw std::runtime_error("Quest drain has an unreleased protected stage");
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
        throw std::runtime_error("Quest published batch drain exceeded 30 seconds");
      std::this_thread::yield();
    }
    rt(cudaStreamSynchronize(copy_stream), "drain Quest batch-copy stream");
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
  if (!handle) throw std::invalid_argument("Quest CPU batch engine was closed");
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

extern "C" const char* xm_batch_last_error() { return last_error.c_str(); }
extern "C" int xm_batch_mapped_pointer(uint64_t host, int device, uint64_t* output) {
  return guarded([&] {
    rt(cudaSetDevice(device), "cudaSetDevice");
    cudaPointerAttributes attributes{};
    rt(cudaPointerGetAttributes(&attributes, reinterpret_cast<void*>(host)), "pinned pointer attributes");
    if (attributes.type != cudaMemoryTypeHost)
      throw std::invalid_argument("Quest bounds backing must be CUDA pinned host memory");
    void* pointer = nullptr;
    rt(cudaHostGetDevicePointer(&pointer, reinterpret_cast<void*>(host), 0), "cudaHostGetDevicePointer");
    *output = reinterpret_cast<uint64_t>(pointer);
  });
}

extern "C" int xm_batch_create(
    uint64_t source, uint64_t destination, uint64_t page_bytes,
    int requests, int pages, int layers, int depth, int device,
    uint64_t epoch, uint64_t cursor, uint64_t generations,
    uint64_t stage_generations, uint64_t coverage, uint64_t keys,
    uint64_t ready, uint64_t counters, uint64_t gate, uint64_t segment_bytes,
    int priority_enabled, uint64_t* output) {
  return guarded([&] {
    if (!source || !destination || !page_bytes || requests < 1 || pages < 1 ||
        layers < 2 || depth < 2 || depth > 1024 || !gate || !segment_bytes)
      throw std::invalid_argument("Invalid Quest batch geometry");
    rt(cudaSetDevice(device), "cudaSetDevice");
    auto* value = new Engine;
    try {
      value->device = device;
      dr(cuCtxGetCurrent(&value->context), "cuCtxGetCurrent");
      value->state.source = source;
      value->state.destination = destination;
      value->state.page_bytes = page_bytes;
      value->state.request_bytes = page_bytes * pages;
      value->state.layer_bytes = page_bytes * pages * requests;
      value->state.depth = depth;
      value->state.requests = requests;
      value->state.pages = pages;
      value->state.layers = layers;
      value->state.epoch = reinterpret_cast<U64*>(epoch);
      value->state.cursor = reinterpret_cast<U64*>(cursor);
      value->state.generations = reinterpret_cast<U64*>(generations);
      value->state.stage_generations = reinterpret_cast<U64*>(stage_generations);
      value->state.coverage = reinterpret_cast<int*>(coverage);
      value->state.keys = reinterpret_cast<U64*>(keys);
      value->state.ready = reinterpret_cast<unsigned*>(ready);
      value->state.counters = reinterpret_cast<U64*>(counters);
      value->state.gate = reinterpret_cast<unsigned*>(gate);
      value->priority_enabled = priority_enabled != 0;
      value->segment_bytes = segment_bytes;
      value->state.segment_bytes = segment_bytes;
      value->state.priority = priority_enabled != 0;
      value->state.stride = ((sizeof(Header) + requests * 3 * sizeof(U64) + 63) / 64) * 64;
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
          throw std::runtime_error("Quest CPU publisher initialization timed out");
        std::this_thread::yield();
      }
      *output = reinterpret_cast<uint64_t>(value);
    } catch (...) { delete value; throw; }
  });
}
extern "C" int xm_batch_begin(uint64_t handle, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    begin_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(value->state);
    rt(cudaGetLastError(), "begin batch epoch");
  });
}
extern "C" int xm_batch_enable_gpu_commands(uint64_t handle) {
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
    if (value->state.layer_bytes / value->state.requests / value->state.pages != value->state.page_bytes)
      throw std::invalid_argument("GPU command geometry exceeds uint64 address arithmetic");
    const auto capacity = xm_dma::capacity_words(value->state.requests, value->state.layer_bytes,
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
    value->state.stride = ((sizeof(Header) + value->state.requests * 3 * sizeof(U64) +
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
extern "C" int xm_batch_command_metadata(uint64_t handle, uint64_t* output) {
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
extern "C" const char* xm_batch_provider_metadata(uint64_t handle) {
  try {
    auto* value = engine(handle); value->assert_healthy();
    return value->hopper ? value->hopper_metadata(value->hopper) : "{}";
  } catch (const std::exception& error) { last_error = error.what(); return nullptr; }
}
// Snapshot only after publication or a drain, with subsequent producers held
// by the caller. Padding is not copied or submitted; dwords is the GPU prefix.
extern "C" int xm_batch_command_snapshot(uint64_t handle, int slot, uint64_t* metadata,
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
                                               sizeof(Header) + value->state.requests * 3 * sizeof(U64));
    std::copy(words, words + count, output);
  });
}
extern "C" int xm_batch_request(
    uint64_t handle, int layer, uint64_t requests, uint64_t pages,
    int rows, uint64_t active_count, int future, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (layer < 0 || layer >= value->state.layers || rows < 0 ||
        (rows > value->state.requests && !active_count) ||
        (!requests && rows > 0) || !pages)
      throw std::invalid_argument("Invalid Quest layer request");
    auto target = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture;
    rt(cudaStreamIsCapturing(target, &capture), "query producer capture");
    const U64 eager_token = capture == cudaStreamCaptureStatusActive ? 0 : ++value->eager_issued;
    // Do not reset a semaphore while its older prefetch is still in flight.
    wait_ready(value, layer & 1, target);
    produce_kernel<<<1, 128, 0, target>>>(value->state, layer,
        reinterpret_cast<const int64_t*>(requests), reinterpret_cast<const int*>(pages),
        rows, reinterpret_cast<const int*>(active_count), future != 0, eager_token);
    rt(cudaGetLastError(), "produce Quest batch descriptors");
  });
}
extern "C" int xm_batch_wait(uint64_t handle, int layer, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (layer < 0 || layer >= value->state.layers) throw std::invalid_argument("Invalid Quest wait layer");
    auto target = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture;
    rt(cudaStreamIsCapturing(target, &capture), "query consumer capture");
    if (capture != cudaStreamCaptureStatusActive && value->eager_issued)
      value->wait_publication(&value->host_control->eager_done,
                              &value->host_control->eager_batches, value->eager_issued);
    wait_ready(value, layer & 1, target);
    check_kernel<<<1, 1, 0, target>>>(value->state, layer & 1);
    rt(cudaGetLastError(), "batch completion fatal guard");
  });
}
extern "C" int xm_batch_invalidate(uint64_t handle, int request, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (request < 0 || request >= value->state.requests) throw std::invalid_argument("Invalid Quest request slot");
    invalidate_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(value->state, request);
    rt(cudaGetLastError(), "invalidate request generation");
  });
}
extern "C" int xm_batch_protect(uint64_t handle, int operation, int protected_operation,
                                uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (!value->priority_enabled || operation < 0 || operation > 2)
      throw std::invalid_argument("Quest priority protection is disabled or operation is invalid");
    protect_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        value->state, operation, protected_operation != 0);
    rt(cudaGetLastError(), "priority semaphore update");
  });
}
extern "C" int xm_batch_mark_forward(uint64_t handle, uint64_t active_count, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    forward_done_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        value->state, reinterpret_cast<const int*>(active_count));
    rt(cudaGetLastError(), "mark forward publication boundary");
  });
}
extern "C" int xm_batch_forward_target(uint64_t handle, uint64_t* output) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    *output = __atomic_load_n(&value->host_control->forward_done, __ATOMIC_ACQUIRE) + 1;
  });
}
extern "C" int xm_batch_publish_wait(uint64_t handle, uint64_t target) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    value->wait_publication(&value->host_control->forward_done,
                            &value->host_control->forward_batches, target);
  });
}
extern "C" int xm_batch_statistics(uint64_t handle, uint64_t* output, int synchronize) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (synchronize) value->drain();
    for (int index = 0; index < 17; ++index) output[index] = value->stats[index].load(std::memory_order_relaxed);
    output[10] = value->state.stride * value->state.depth + sizeof(Control);
  });
}
extern "C" int xm_batch_destroy(uint64_t handle) {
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
