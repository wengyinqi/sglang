// GPU descriptor production and CPU batch publication for Quest bounds.
// Payload copies use one cudaMemcpyBatchAsync call per published GPU batch.
// Completion waits are CUDA Graph batch-memop nodes, not SM polling kernels.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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
  U64 reserved[4];
};
static_assert(sizeof(Header) == 64);
struct alignas(64) Control {
  volatile unsigned fatal;
  unsigned padding[15];
};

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
  U64 timeout_cycles;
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
__global__ void check_kernel(DeviceState state, int stage) {
  if (state.control->fatal || state.ready[stage] != 1) fatal(state);
}

// One block compacts contiguous, uncovered complete-page ranges. The CPU never
// walks requests, computes page coverage, or constructs transfer addresses.
__global__ void produce_kernel(
    DeviceState state, int layer, const int64_t* requests,
    const int* page_counts, int rows, const int* active_count, bool future) {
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
  }
}

struct Engine {
  DeviceState state{};
  void* host_queue = nullptr;
  Control* host_control = nullptr;
  int device = 0;
  CUcontext context = nullptr;
  cudaStream_t copy_stream = nullptr;
  std::vector<cudaEvent_t> events;
  std::vector<bool> pending;
  std::vector<std::chrono::steady_clock::time_point> launched;
  std::atomic<bool> stop{false};
  std::atomic<U64> stats[12]{};
  std::thread worker;
  std::mutex error_mutex;
  std::string worker_error;

  Header* header(int slot) {
    return reinterpret_cast<Header*>(reinterpret_cast<unsigned char*>(host_queue) + slot * state.stride);
  }
  void fail_worker(const std::string& message) {
    { std::lock_guard<std::mutex> lock(error_mutex); worker_error = message; }
    stats[8].fetch_add(1, std::memory_order_relaxed);
    __atomic_store_n(&host_control->fatal, 1U, __ATOMIC_RELEASE);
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
      U64 next = 0;
      cudaMemcpyAttributes attributes{};
      attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      size_t attribute_index = 0;
      while (!stop.load(std::memory_order_acquire)) {
        bool progress = false;
        for (int slot = 0; slot < state.depth; ++slot) {
          if (!pending[slot]) continue;
          const auto status = cudaEventQuery(events[slot]);
          if (status == cudaSuccess) {
            auto* batch = header(slot);
            stats[1].fetch_add(1, std::memory_order_relaxed);
            stats[2].fetch_add(batch->bytes, std::memory_order_relaxed);
            pending[slot] = false;
            __atomic_store_n(&batch->state, 0U, __ATOMIC_RELEASE);
            progress = true;
          } else if (status != cudaErrorNotReady) {
            rt(status, "batch completion event");
          } else if (std::chrono::steady_clock::now() - launched[slot] > std::chrono::seconds(30)) {
            throw std::runtime_error("Quest batch copy completion exceeded 30 seconds");
          }
        }
        const int slot = next % state.depth;
        auto* batch = header(slot);
        if (__atomic_load_n(&batch->state, __ATOMIC_ACQUIRE) == 1) {
          if (!batch->count || batch->count > static_cast<unsigned>(state.requests) || batch->stage > 1)
            throw std::runtime_error("Invalid GPU-produced batch header");
          auto* arrays = reinterpret_cast<unsigned char*>(batch) + sizeof(Header);
          auto* sources = reinterpret_cast<const void* const*>(arrays);
          auto* destinations = reinterpret_cast<void* const*>(arrays + state.requests * sizeof(U64));
          auto* sizes = reinterpret_cast<const size_t*>(arrays + state.requests * 2 * sizeof(U64));
          const auto started = std::chrono::steady_clock::now();
          // Exactly one publication API call for the whole GPU-generated list.
          rt(cudaMemcpyBatchAsync(destinations, sources, sizes, batch->count,
                                  &attributes, &attribute_index, 1, copy_stream),
             "cudaMemcpyBatchAsync");
          dr(cuStreamWriteValue32(reinterpret_cast<CUstream>(copy_stream),
                                 reinterpret_cast<CUdeviceptr>(state.ready + batch->stage),
                                 1, CU_STREAM_WRITE_VALUE_DEFAULT), "copy completion stream write");
          rt(cudaEventRecord(events[slot], copy_stream), "batch completion event record");
          stats[0].fetch_add(1, std::memory_order_relaxed);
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
          launched[slot] = std::chrono::steady_clock::now();
          __atomic_store_n(&batch->state, 2U, __ATOMIC_RELEASE);
          ++next;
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
  void drain() {
    rt(cudaDeviceSynchronize(), "finish GPU descriptor producers");
    U64 expected = 0;
    rt(cudaMemcpy(&expected, state.cursor, sizeof(expected), cudaMemcpyDeviceToHost),
       "read published batch count");
    // Future descriptors have no consumer wait in their producing graph.
    // Wait for their CPU publication as well as the recorded DMA completion.
    const auto start = std::chrono::steady_clock::now();
    while (stats[0].load(std::memory_order_acquire) < expected ||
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
    stop.store(true, std::memory_order_release);
    if (worker.joinable()) worker.join();
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    for (auto event : events) if (event) cudaEventDestroy(event);
    if (copy_stream) cudaStreamDestroy(copy_stream);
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
    uint64_t ready, uint64_t counters, uint64_t* output) {
  return guarded([&] {
    if (!source || !destination || !page_bytes || requests < 1 || pages < 1 ||
        layers < 2 || depth < 2 || depth > 1024)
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
      value->events.resize(depth, nullptr);
      value->pending.resize(depth, false);
      value->launched.resize(depth);
      for (int slot = 0; slot < depth; ++slot)
        rt(cudaEventCreateWithFlags(&value->events[slot], cudaEventDisableTiming), "create batch event");
      value->worker = std::thread([value] { value->run(); });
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
    // Do not reset a semaphore while its older prefetch is still in flight.
    wait_ready(value, layer & 1, target);
    produce_kernel<<<1, 128, 0, target>>>(value->state, layer,
        reinterpret_cast<const int64_t*>(requests), reinterpret_cast<const int*>(pages),
        rows, reinterpret_cast<const int*>(active_count), future != 0);
    rt(cudaGetLastError(), "produce Quest batch descriptors");
  });
}
extern "C" int xm_batch_wait(uint64_t handle, int layer, uint64_t stream) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (layer < 0 || layer >= value->state.layers) throw std::invalid_argument("Invalid Quest wait layer");
    auto target = reinterpret_cast<cudaStream_t>(stream);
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
extern "C" int xm_batch_statistics(uint64_t handle, uint64_t* output, int synchronize) {
  return guarded([&] {
    auto* value = engine(handle); value->assert_healthy();
    if (synchronize) value->drain();
    for (int index = 0; index < 12; ++index) output[index] = value->stats[index].load(std::memory_order_relaxed);
    output[10] = value->state.stride * value->state.depth + sizeof(Control);
  });
}
extern "C" int xm_batch_destroy(uint64_t handle) {
  return guarded([&] {
    auto* value = engine(handle);
    rt(cudaSetDevice(value->device), "cudaSetDevice");
    try { value->drain(); }
    catch (...) { delete value; throw; }
    delete value;
  });
}
