#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::gigachat_mla_fused {

// GigaChat4 absorbed BF16 MLA: one 512-element latent V shares the
// same 1152-byte record with its 64-element RoPE K. The latent V also
// participates in the QK product (qv in FA3).
constexpr int kHeads = 32;
constexpr int kLatent = 512;
constexpr int kRope = 64;
constexpr int kRecord = kLatent + kRope;
constexpr int kRecordBytes = kRecord * sizeof(__nv_bfloat16);
// The 16-byte pad preserves TMA/vector alignment and shifts each row by
// four shared-memory banks. Its bytes are neither fetched nor written back.
constexpr int kSharedRecord = kRecord + 16 / sizeof(__nv_bfloat16);
constexpr int kTile = 16;
constexpr int kMaxSplits = 16;
constexpr int kMinSplits = 4;
constexpr int kMaxTopK = 2048;
constexpr int kMaxRowsPerSplit = kMaxTopK / kMinSplits;
constexpr int kStateSize = kLatent + 2;
constexpr int kValueWidth = kLatent / 2;
constexpr int kThreads = 160;  // producer warp + four 16-head/256-value consumers
constexpr unsigned kFullWarp = 0xffffffffu;

using BF16 = __nv_bfloat16;

struct Source {
  int64_t host;  // -1 for a resident HBM record
  int32_t hot;
};

struct Shared {
  alignas(16) BF16 kv[2][kTile][kSharedRecord];
  alignas(8) uint64_t barrier[2];
  Source source[kMaxRowsPerSplit];
};
static_assert(sizeof(Shared) < 48 * 1024);

__device__ __forceinline__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void initialize(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared_address(bar)) : "memory");
}

__device__ __forceinline__ void expect(uint64_t* bar, uint32_t bytes) {
  uint64_t state;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;"
               : "=l"(state) : "r"(shared_address(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void bulk_load(void* to, const void* from, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1], %2, [%3];"
               :: "r"(shared_address(to)), "l"(__cvta_generic_to_global(from)),
                  "n"(kRecordBytes), "r"(shared_address(bar)) : "memory");
}

__device__ __forceinline__ void wait(uint64_t* bar, uint32_t phase) {
  uint32_t done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(shared_address(bar)), "r"(phase) : "memory");
  } while (!done);
}

__device__ __forceinline__ uint32_t pair(BF16 a, BF16 b) {
  return uint32_t(__bfloat16_as_ushort(a)) | (uint32_t(__bfloat16_as_ushort(b)) << 16);
}

__device__ __forceinline__ uint32_t load_pair(const BF16* ptr) {
  return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ void mma(float (&acc)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float row_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(kFullWarp, x, 1));
  return fmaxf(x, __shfl_xor_sync(kFullWarp, x, 2));
}

__device__ __forceinline__ float row_sum(float x) {
  x += __shfl_xor_sync(kFullWarp, x, 1);
  return x + __shfl_xor_sync(kFullWarp, x, 2);
}

__device__ __forceinline__ void issue(
    Shared& sm, int tile, int count, const BF16* host, const BF16* hot, int lane) {
  const int buf = tile & 1, first = tile * kTile;
  const int rows = min(kTile, count - first);
  if (lane == 0) expect(&sm.barrier[buf], rows * kRecordBytes);
  __syncwarp();
  if (lane < rows) {
    const Source source = sm.source[first + lane];
    const BF16* src = (source.host < 0 ? hot + int64_t(source.hot) * kRecord : host + source.host * kRecord);
    bulk_load(sm.kv[buf][lane], src, &sm.barrier[buf]);
  }
}

__global__ __launch_bounds__(kThreads) void gigachat_mla_fused_retrieval_attention(
    const BF16* __restrict__ q_nope,
    const BF16* __restrict__ q_rope,
    int64_t qn_bs, int64_t qn_hs, int64_t qr_bs, int64_t qr_hs,
    BF16* __restrict__ hot,
    const BF16* __restrict__ host,
    int64_t hot_rows, int64_t host_rows,
    const int32_t* __restrict__ hot_locs, int64_t hot_stride,
    const int64_t* __restrict__ host_locs, int64_t host_stride,
    const int32_t* __restrict__ lengths,
    const int32_t* __restrict__ real,
    float* __restrict__ states,
    int top_k, int splits, float scale_log2) {
  const int req = blockIdx.x, split = blockIdx.y;
  if (req >= real[0]) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int group = lane / 4, two = (lane % 4) * 2;
  const int consumer = warp - 1;
  const int query_head = (consumer / 2) * 16 + group;
  const int value_begin = (consumer & 1) * kValueWidth;
  const int nrows = ((top_k + splits * kTile - 1) / (splits * kTile)) * kTile;
  const int first = split * nrows, last = min(first + nrows, min(top_k, lengths[req]));
  const auto* rr_hot = hot_locs + req * hot_stride;
  const auto* rr_host = host_locs + req * host_stride;

  __shared__ Shared sm;
  __shared__ int live;
  if (warp == 0) {
    if (lane == 0) {
      initialize(&sm.barrier[0]);
      initialize(&sm.barrier[1]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    // Keep the per-split order within each class. Fully resident tiles can
    // start attention while the next tile's DDR transactions are in flight.
    int count = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (int start = first; start < last; start += 32) {
        const int col = start + lane;
        const int32_t d = col < last ? rr_hot[col] : -1;
        const int64_t h = col < last ? rr_host[col] : -1;
        const bool take = d >= 0 && d < hot_rows && h >= -1 && h < host_rows && ((h >= 0) == (pass == 1));
        const unsigned mask = __ballot_sync(kFullWarp, take);
        if (take) sm.source[count + __popc(mask & ((1u << lane) - 1u))] = {h, d};
        count += __popc(mask);
      }
    }
    if (lane == 0) live = count;
    __syncwarp();
    if (count) issue(sm, 0, count, host, hot, lane);
  }
  __syncthreads();
  const int tiles = (live + kTile - 1) / kTile;
  float prev_max[2] = {-INFINITY, -INFINITY};
  float denom[2] = {};
  // m16n8 result packing supplies two heads (group and group+8) per lane.
  // A pair of warps computes the same scores and accumulates disjoint value
  // halves. This keeps both M halves in use with 128 instead of 256 live
  // FP32 output registers per lane and preserves the reduction order.
  float output[kValueWidth / 8][4] = {};
  const BF16* qn = warp ? (q_nope + req * qn_bs + query_head * qn_hs) : nullptr;
  const BF16* qr = warp ? (q_rope + req * qr_bs + query_head * qr_hs) : nullptr;

  for (int tile = 0; tile < tiles; ++tile) {
    const int buf = tile & 1, off = tile * kTile;
    const int rows = min(kTile, live - off);
    wait(&sm.barrier[buf], (tile / 2) & 1);
    if (warp == 0) {
      if (tile + 1 < tiles) issue(sm, tile + 1, live, host, hot, lane);
      // Copy raw bytes back only for the rows this CTA fetched, keeping the
      // exact slot/LRU state established by the planner for subsequent steps.
      for (int row = 0; row < rows; ++row) {
        const Source src = sm.source[off + row];
        if (src.host >= 0) {
          const auto* payload = reinterpret_cast<const uint4*>(sm.kv[buf][row]);
          auto* target = reinterpret_cast<uint4*>(hot + int64_t(src.hot) * kRecord);
          for (int vec = lane; vec < kRecordBytes / sizeof(uint4); vec += 32) target[vec] = payload[vec];
        }
      }
    } else {
      float scores[2][4] = {};
      #pragma unroll 1
      for (int k = 0; k < kRecord; k += 16) {
        const bool latent = k < kLatent;
        const int qk = latent ? k : k - kLatent;
        const BF16* q = latent ? qn : qr;
        const int64_t qstride = latent ? qn_hs : qr_hs;
        const uint32_t a[4] = {
            load_pair(q + qk + two), load_pair(q + 8 * qstride + qk + two),
            load_pair(q + qk + two + 8), load_pair(q + 8 * qstride + qk + two + 8)};
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int row = nt * 8 + group;
          const BF16* key = sm.kv[buf][row] + k + two;
          mma(scores[nt], a, row < rows ? load_pair(key) : 0, row < rows ? load_pair(key + 8) : 0);
        }
      }
      BF16 probs[2][4];
      #pragma unroll
      for (int head = 0; head < 2; ++head) {
        const int e = head * 2;
        float maximum = prev_max[head];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            float& score = scores[nt][e + i];
            score = nt * 8 + two + i < rows ? score * scale_log2 : -INFINITY;
            maximum = fmaxf(maximum, score);
          }
        }
        maximum = row_max(maximum);
        const float alpha = exp2f(prev_max[head] - maximum);
        prev_max[head] = maximum;
        float local = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float p = exp2f(scores[nt][e + i] - maximum);
            probs[nt][e + i] = __float2bfloat16(p);
            local += p;
          }
        }
        denom[head] = denom[head] * alpha + row_sum(local);
        #pragma unroll
        for (int n = 0; n < kValueWidth / 8; ++n) {
          output[n][e] *= alpha;
          output[n][e + 1] *= alpha;
        }
      }
      const uint32_t a[4] = {
          pair(probs[0][0], probs[0][1]), pair(probs[0][2], probs[0][3]),
          pair(probs[1][0], probs[1][1]), pair(probs[1][2], probs[1][3])};
      #pragma unroll
      for (int n = 0; n < kValueWidth / 8; ++n) {
        const int col = value_begin + n * 8 + group;
        const auto v = [&](int row) -> BF16 {
          return row < rows ? sm.kv[buf][row][col] : __float2bfloat16(0.0f);
        };
        mma(output[n], a, pair(v(two), v(two + 1)), pair(v(two + 8), v(two + 9)));
      }
    }
    __syncthreads();  // all consumers finished before that payload buffer is reused
  }
  if (warp) {
    #pragma unroll
    for (int head = 0; head < 2; ++head) {
      float* state = states + ((int64_t(req) * kHeads + query_head + head * 8) * splits + split) * kStateSize;
      #pragma unroll
      for (int n = 0; n < kValueWidth / 8; ++n) {
        state[value_begin + n * 8 + two] = output[n][2 * head];
        state[value_begin + n * 8 + two + 1] = output[n][2 * head + 1];
      }
      if (two == 0 && value_begin == 0) {
        state[kLatent] = prev_max[head];
        state[kLatent + 1] = denom[head];
      }
    }
  }
}

__global__ void gigachat_mla_fused_merge(
    const float* __restrict__ states, BF16* __restrict__ out, const int32_t* __restrict__ real, int splits) {
  const int req = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
  BF16* dst = out + (int64_t(req) * kHeads + h) * kLatent;
  if (req >= real[0]) {
    dst[lane] = dst[lane + 256] = __float2bfloat16(0.0f);
    return;
  }
  const float* state = states + (int64_t(req) * kHeads + h) * splits * kStateSize;
  __shared__ float weight[kMaxSplits];
  __shared__ float inv_sum;
  if (lane == 0) {
    float maximum = -INFINITY;
    for (int i = 0; i < splits; ++i) maximum = fmaxf(maximum, state[i * kStateSize + kLatent]);
    float total = 0.0f;
    for (int i = 0; i < splits; ++i) {
      const float* p = state + i * kStateSize;
      weight[i] = p[kLatent + 1] > 0.0f ? exp2f(p[kLatent] - maximum) : 0.0f;
      total = fmaf(p[kLatent + 1], weight[i], total);
    }
    inv_sum = total > 0.0f ? 1.0f / total : 0.0f;
  }
  __syncthreads();
  float p0 = 0.0f, p1 = 0.0f;
  for (int i = 0; i < splits; ++i) {
    const float* p = state + i * kStateSize;
    p0 = fmaf(p[lane], weight[i], p0);
    p1 = fmaf(p[lane + 256], weight[i], p1);
  }
  dst[lane] = __float2bfloat16(p0 * inv_sum);
  dst[lane + 256] = __float2bfloat16(p1 * inv_sum);
}

inline int64_t mapped_source(tvm::ffi::TensorView source) {
  using namespace host;
  cudaPointerAttributes attributes{};
  RuntimeDeviceCheck(cudaPointerGetAttributes(&attributes, source.data_ptr()));
  RuntimeCheck(attributes.type == cudaMemoryTypeHost, "GigaChat MLA backing must be mapped pinned CPU memory");
  RuntimeCheck(attributes.devicePointer != nullptr, "GigaChat MLA pinned backing has no device alias");
  RuntimeCheck(reinterpret_cast<uintptr_t>(attributes.devicePointer) % 16 == 0,
               "GigaChat MLA backing must be 16-byte aligned");
  return reinterpret_cast<int64_t>(attributes.devicePointer);
}

inline void forward(
    tvm::ffi::TensorView q_nope, tvm::ffi::TensorView q_rope, tvm::ffi::TensorView hot,
    int64_t mapped_host, int64_t host_rows, tvm::ffi::TensorView hot_locs,
    tvm::ffi::TensorView host_locs, tvm::ffi::TensorView lengths, tvm::ffi::TensorView real,
    tvm::ffi::TensorView states, tvm::ffi::TensorView output, int64_t splits, double scale) {
  using namespace host;
  const int b = q_nope.shape()[0], top_k = hot_locs.shape()[1];
  RuntimeCheck(b > 0 && top_k > 0 && top_k <= kMaxTopK && top_k % kTile == 0,
               "GigaChat MLA requires nonempty batch and a multiple of 16 top-k up to 2048");
  RuntimeCheck(splits >= kMinSplits && splits <= kMaxSplits &&
               states.shape()[0] >= int64_t(b) * kHeads * splits * kStateSize,
               "GigaChat MLA has invalid split workspace");
  RuntimeCheck(mapped_host != 0 && host_rows > 0 && scale > 0, "Invalid GigaChat MLA source or scale");
  const auto device = LaunchKernel::resolve_device(q_nope.device());
  LaunchKernel(dim3(b, splits), kThreads, device)(gigachat_mla_fused_retrieval_attention,
      static_cast<const BF16*>(q_nope.data_ptr()), static_cast<const BF16*>(q_rope.data_ptr()),
      q_nope.strides()[0], q_nope.strides()[1], q_rope.strides()[0], q_rope.strides()[1],
      static_cast<BF16*>(hot.data_ptr()), reinterpret_cast<const BF16*>(mapped_host),
      hot.shape()[0], host_rows, static_cast<const int32_t*>(hot_locs.data_ptr()), hot_locs.strides()[0],
      static_cast<const int64_t*>(host_locs.data_ptr()), host_locs.strides()[0],
      static_cast<const int32_t*>(lengths.data_ptr()), static_cast<const int32_t*>(real.data_ptr()),
      static_cast<float*>(states.data_ptr()), top_k, static_cast<int>(splits), float(scale * 1.4426950408889634074));
  LaunchKernel(dim3(b, kHeads), 256, device)(gigachat_mla_fused_merge,
      static_cast<const float*>(states.data_ptr()), static_cast<BF16*>(output.data_ptr()),
      static_cast<const int32_t*>(real.data_ptr()), static_cast<int>(splits));
}

}  // namespace sglang::gigachat_mla_fused
