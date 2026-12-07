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
constexpr int kFragment = 16;
// Match the pinned FA3 SM90 BF16 MLA tile (d=64, dv=512). The maximum
// and BF16 probability conversion apply to all 64 selected columns.
constexpr int kTile = 64;
constexpr int kMaxSplits = 16;
constexpr int kMaxTopK = 2048;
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
  alignas(16) BF16 kv[kTile][kSharedRecord];
  alignas(8) uint64_t barrier;
  Source source[kTile];
};
static_assert(sizeof(Shared) > 48 * 1024 && sizeof(Shared) < 80 * 1024);

struct ScoreExchange {
  // [QK warp][tile fragment][MMA A register][lane]. All lane transfers
  // are 32-bit and adjacent in shared memory.
  alignas(16) uint32_t prob[2][kTile / kFragment][4][32];
  float alpha[2][2][32];
  float sum[2][2][32];
};
static_assert(sizeof(Shared) % alignof(ScoreExchange) == 0);
static_assert(2 * sizeof(Shared) + sizeof(ScoreExchange) < 160 * 1024);

template <int TmaStages, bool ReuseQK>
constexpr int kSharedBytes = TmaStages * sizeof(Shared) + (ReuseQK ? sizeof(ScoreExchange) : 0);

__device__ __forceinline__ void wait_for_qk_peer(int head_group) {
  // Barriers 1 and 2 each synchronize one full pair of consumer warps.
  // CTA-wide __syncthreads() uses barrier 0.
  asm volatile("bar.sync %0, 64;" :: "r"(head_group + 1) : "memory");
}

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
  x = fmaxf(x, __shfl_xor_sync(kFullWarp, x, 2));
  return fmaxf(x, __shfl_xor_sync(kFullWarp, x, 1));
}

__device__ __forceinline__ float row_sum(float x) {
  x += __shfl_xor_sync(kFullWarp, x, 2);
  return x + __shfl_xor_sync(kFullWarp, x, 1);
}

__device__ __forceinline__ void issue(
    Shared& sm, int rows, int first, const int32_t* rr_hot, const int64_t* rr_host,
    int64_t hot_rows, int64_t host_rows, const BF16* host, const BF16* hot, int lane) {
  int valid = 0;
  #pragma unroll
  for (int r = lane; r < kTile; r += 32) {
    const int32_t d = r < rows ? rr_hot[first + r] : -1;
    const int64_t h = r < rows ? rr_host[first + r] : -1;
    const bool take = d >= 0 && d < hot_rows && h >= -1 && h < host_rows;
    sm.source[r] = take ? Source{h, d} : Source{-1, -1};
    valid += __popc(__ballot_sync(kFullWarp, take));
  }
  if (lane == 0) expect(&sm.barrier, valid * kRecordBytes);
  __syncwarp();
  // Issue resident transactions first while retaining original selected-column
  // positions. Reordering the weights changes the BF16 quantization windows.
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    #pragma unroll
    for (int r = lane; r < kTile; r += 32) {
      const Source src = sm.source[r];
      if (src.hot >= 0 && ((src.host >= 0) == (pass != 0))) {
        const BF16* ptr = src.host < 0 ? hot + int64_t(src.hot) * kRecord : host + src.host * kRecord;
        bulk_load(sm.kv[r], ptr, &sm.barrier);
      }
    }
    __syncwarp();
  }
}

template <int TmaStages, bool ReuseQK>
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
    float* __restrict__ states, BF16* __restrict__ out,
    int top_k, int splits, float scale_log2) {
  const int req = blockIdx.x, split = blockIdx.y;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  if (req >= real[0]) {
    if (splits == 1) {
      BF16* dst = out + int64_t(req) * kHeads * kLatent;
      for (int i = tid; i < kHeads * kLatent; i += kThreads) dst[i] = __float2bfloat16(0.0f);
    }
    return;
  }

  const int group = lane / 4, two = (lane % 4) * 2;
  const int consumer = warp - 1;
  const int head_group = consumer / 2;
  const int query_head = head_group * 16 + group;
  const int value_begin = (consumer & 1) * kValueWidth;
  const bool owns_qk = !ReuseQK || value_begin == 0;
  const int length = min(top_k, lengths[req]);
  const int total_tiles = (length + kTile - 1) / kTile;
  const int tiles_per_split = (total_tiles + splits - 1) / splits;
  const int first_tile = split * tiles_per_split;
  const int end_tile = min((split + 1) * tiles_per_split, total_tiles);
  const auto* rr_hot = hot_locs + req * hot_stride;
  const auto* rr_host = host_locs + req * host_stride;

  extern __shared__ __align__(16) unsigned char shared_storage[];
  auto* stages = reinterpret_cast<Shared*>(shared_storage);
  auto* exchange = reinterpret_cast<ScoreExchange*>(stages + TmaStages);
  if (tid == 0) {
    #pragma unroll
    for (int stage = 0; stage < TmaStages; ++stage) initialize(&stages[stage].barrier);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  float prev_max[2] = {-INFINITY, -INFINITY};
  // Each lane accumulates its own columns; FA3 does not reduce the
  // denominator across the quad until the split is complete.
  float denom[2] = {};
  // Two consumer warps with the same heads keep separate PV halves.
  float output[kValueWidth / 8][4] = {};
  const BF16* qn = warp ? (q_nope + req * qn_bs + query_head * qn_hs) : nullptr;
  const BF16* qr = warp ? (q_rope + req * qr_bs + query_head * qr_hs) : nullptr;

  if constexpr (TmaStages == 2) {
    if (warp == 0 && end_tile > first_tile) {
      const int first = (end_tile - 1) * kTile;
      issue(stages[0], min(kTile, length - first), first, rr_hot, rr_host, hot_rows, host_rows, host, hot, lane);
    }
    __syncthreads();  // the first tile's source metadata is ready
  }

  // FA3 traverses the original selected columns in descending 64-row tiles.
  for (int tile = end_tile - 1, step = 0; tile >= first_tile; --tile, ++step) {
    const int first = tile * kTile, rows = min(kTile, length - first);
    auto& sm = stages[step % TmaStages];
    const int phase = (step / TmaStages) & 1;
    if constexpr (TmaStages == 1) {
      if (warp == 0) issue(sm, rows, first, rr_hot, rr_host, hot_rows, host_rows, host, hot, lane);
      __syncthreads();  // publishes this tile's source metadata
    }
    wait(&sm.barrier, phase);
    if (warp == 0) {
      if constexpr (TmaStages == 2) {
        if (tile > first_tile) {
          const int next_first = first - kTile;
          issue(stages[(step + 1) % TmaStages], kTile, next_first, rr_hot, rr_host, hot_rows, host_rows, host, hot, lane);
        }
      }
      for (int row = 0; row < rows; ++row) {
        const Source src = sm.source[row];
        if (src.host >= 0) {
          const auto* payload = reinterpret_cast<const uint4*>(sm.kv[row]);
          auto* target = reinterpret_cast<uint4*>(hot + int64_t(src.hot) * kRecord);
          for (int vec = lane; vec < kRecordBytes / sizeof(uint4); vec += 32) target[vec] = payload[vec];
        }
      }
    } else {
      uint32_t weights[kTile / kFragment][4];
      float rescale[2];
      if (owns_qk) {
        float scores[kTile / 8][4] = {};
        // FA3 computes RoPE QK first and accumulates absorbed latent QV
        // into the same score fragment.
        #pragma unroll 1
        for (int k = 0; k < kRecord; k += 16) {
          const bool rope = k < kRope;
          const int qk = rope ? k : k - kRope;
          const int kk = rope ? kLatent + qk : qk;
          const BF16* q = rope ? qr : qn;
          const int64_t qstride = rope ? qr_hs : qn_hs;
          const uint32_t a[4] = {
              load_pair(q + qk + two), load_pair(q + 8 * qstride + qk + two),
              load_pair(q + qk + two + 8), load_pair(q + 8 * qstride + qk + two + 8)};
          #pragma unroll
          for (int nt = 0; nt < kTile / 8; ++nt) {
            const int row = nt * 8 + group;
            const BF16* key = sm.kv[row] + kk + two;
            const bool valid = sm.source[row].hot >= 0;
            mma(scores[nt], a, valid ? load_pair(key) : 0, valid ? load_pair(key + 8) : 0);
          }
        }

        BF16 probs[kTile / 8][4];
        #pragma unroll
        for (int head = 0; head < 2; ++head) {
          const int e = head * 2;
          float maximum = prev_max[head];
          #pragma unroll
          for (int nt = 0; nt < kTile / 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
              float& score = scores[nt][e + i];
              if (sm.source[nt * 8 + two + i].hot < 0) score = -INFINITY;
              maximum = fmaxf(maximum, score);
            }
          }
          maximum = row_max(maximum);
          const float alpha = maximum == -INFINITY ? 0.0f : exp2f((prev_max[head] - maximum) * scale_log2);
          const float max_scaled = maximum == -INFINITY ? 0.0f : maximum * scale_log2;
          prev_max[head] = maximum;
          float local = denom[head] * alpha;
          #pragma unroll
          for (int nt = 0; nt < kTile / 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
              const float p = exp2f(fmaf(scores[nt][e + i], scale_log2, -max_scaled));
              probs[nt][e + i] = __float2bfloat16(p);
              local += p;
            }
          }
          denom[head] = local;
          rescale[head] = alpha;
        }

        #pragma unroll
        for (int fragment = 0; fragment < kTile / kFragment; ++fragment) {
          const int nt = fragment * 2;
          weights[fragment][0] = pair(probs[nt][0], probs[nt][1]);
          weights[fragment][1] = pair(probs[nt][2], probs[nt][3]);
          weights[fragment][2] = pair(probs[nt + 1][0], probs[nt + 1][1]);
          weights[fragment][3] = pair(probs[nt + 1][2], probs[nt + 1][3]);
        }
      }
      if constexpr (ReuseQK) {
        if (owns_qk) {
          #pragma unroll
          for (int fragment = 0; fragment < kTile / kFragment; ++fragment) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) exchange->prob[head_group][fragment][r][lane] = weights[fragment][r];
          }
          #pragma unroll
          for (int head = 0; head < 2; ++head) exchange->alpha[head_group][head][lane] = rescale[head];
        }
        wait_for_qk_peer(head_group);
        if (!owns_qk) {
          #pragma unroll
          for (int fragment = 0; fragment < kTile / kFragment; ++fragment) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) weights[fragment][r] = exchange->prob[head_group][fragment][r][lane];
          }
          #pragma unroll
          for (int head = 0; head < 2; ++head) rescale[head] = exchange->alpha[head_group][head][lane];
        }
      }
      #pragma unroll
      for (int head = 0; head < 2; ++head) {
        #pragma unroll
        for (int n = 0; n < kValueWidth / 8; ++n) {
          output[n][head * 2] *= rescale[head];
          output[n][head * 2 + 1] *= rescale[head];
        }
      }

      #pragma unroll
      for (int fragment = 0; fragment < kTile / kFragment; ++fragment) {
        #pragma unroll
        for (int n = 0; n < kValueWidth / 8; ++n) {
          const int col = value_begin + n * 8 + group;
          const auto v = [&](int r) -> BF16 {
            const int row = fragment * kFragment + r;
            return sm.source[row].hot >= 0 ? sm.kv[row][col] : __float2bfloat16(0.0f);
          };
          mma(output[n], weights[fragment], pair(v(two), v(two + 1)), pair(v(two + 8), v(two + 9)));
        }
      }
    }
    // All warps finished the current stage. In the two-stage path this also
    // publishes the next tile's source metadata; its TMA may still be in flight.
    __syncthreads();
  }

  if (warp) {
    float sums[2];
    if (owns_qk) {
      #pragma unroll
      for (int head = 0; head < 2; ++head) sums[head] = row_sum(denom[head]);
    }
    if constexpr (ReuseQK) {
      if (owns_qk) {
        #pragma unroll
        for (int head = 0; head < 2; ++head) exchange->sum[head_group][head][lane] = sums[head];
      }
      wait_for_qk_peer(head_group);
      if (!owns_qk) {
        #pragma unroll
        for (int head = 0; head < 2; ++head) sums[head] = exchange->sum[head_group][head][lane];
      }
    }
    #pragma unroll
    for (int head = 0; head < 2; ++head) {
      const int head_index = query_head + head * 8;
      const int64_t record = int64_t(req) * kHeads + head_index;
      const float sum = sums[head];
      const float inv = sum > 0.f ? 1.0f / sum : 0.0f;
      if (splits == 1) {
        BF16* dst = out + record * kLatent;
        #pragma unroll
        for (int n = 0; n < kValueWidth / 8; ++n) {
          const int d = value_begin + n * 8 + two;
          dst[d] = __float2bfloat16(output[n][head * 2] * inv);
          dst[d + 1] = __float2bfloat16(output[n][head * 2 + 1] * inv);
        }
      } else {
        float* state = states + (record * splits + split) * kStateSize;
        #pragma unroll
        for (int n = 0; n < kValueWidth / 8; ++n) {
          const int d = value_begin + n * 8 + two;
          state[d] = output[n][head * 2] * inv;
          state[d + 1] = output[n][head * 2 + 1] * inv;
        }
        if (two == 0 && value_begin == 0) {
          // Match FA3's normalized FP32 partial output and natural-log LSE.
          state[kLatent] = sum > 0.0f ? prev_max[head] * (scale_log2 * 0.6931471805599453f) + __logf(sum) : -INFINITY;
        }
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
  if (lane == 0) {
    float maximum = -INFINITY;
    for (int i = 0; i < splits; ++i) maximum = fmaxf(maximum, state[i * kStateSize + kLatent]);
    float total = 0.0f;
    for (int i = 0; i < splits; ++i) {
      const float* p = state + i * kStateSize;
      weight[i] = p[kLatent] > -INFINITY ? expf(p[kLatent] - maximum) : 0.0f;
      total += weight[i];
    }
    float inv_sum = total > 0.0f ? 1.0f / total : 0.0f;
    for (int i = 0; i < splits; ++i) weight[i] *= inv_sum;
  }
  __syncthreads();
  float p0 = 0.0f, p1 = 0.0f;
  for (int i = 0; i < splits; ++i) {
    const float* p = state + i * kStateSize;
    p0 = fmaf(p[lane], weight[i], p0);
    p1 = fmaf(p[lane + 256], weight[i], p1);
  }
  dst[lane] = __float2bfloat16(p0);
  dst[lane + 256] = __float2bfloat16(p1);
}

inline int64_t mapped_source(tvm::ffi::TensorView source) {
  using namespace host;
  cudaPointerAttributes attributes{};
  RuntimeDeviceCheck(cudaPointerGetAttributes(&attributes, source.data_ptr()));
  RuntimeCheck(attributes.type == cudaMemoryTypeHost, "GigaChat MLA backing must be mapped pinned CPU memory");
  RuntimeCheck(attributes.devicePointer != nullptr, "GigaChat MLA pinned backing has no device alias");
  RuntimeCheck(reinterpret_cast<uintptr_t>(attributes.devicePointer) % 16 == 0,
               "GigaChat MLA backing must be 16-byte aligned");
  // Python calls this during setup under the requested CUDA device guard,
  // before warmup/Graph capture; avoid changing function attributes on replay.
  runtime::set_max_dynamic_smem(gigachat_mla_fused_retrieval_attention<1, false>, kSharedBytes<1, false>);
  runtime::set_max_dynamic_smem(gigachat_mla_fused_retrieval_attention<2, false>, kSharedBytes<2, false>);
  runtime::set_max_dynamic_smem(gigachat_mla_fused_retrieval_attention<1, true>, kSharedBytes<1, true>);
  runtime::set_max_dynamic_smem(gigachat_mla_fused_retrieval_attention<2, true>, kSharedBytes<2, true>);
  return reinterpret_cast<int64_t>(attributes.devicePointer);
}

inline void forward(
    tvm::ffi::TensorView q_nope, tvm::ffi::TensorView q_rope, tvm::ffi::TensorView hot,
    int64_t mapped_host, int64_t host_rows, tvm::ffi::TensorView hot_locs,
    tvm::ffi::TensorView host_locs, tvm::ffi::TensorView lengths, tvm::ffi::TensorView real,
    tvm::ffi::TensorView states, tvm::ffi::TensorView output,
    int64_t splits, double scale, int64_t tma_stages, bool reuse_qk) {
  using namespace host;
  const int b = q_nope.shape()[0], top_k = hot_locs.shape()[1];
  RuntimeCheck(b > 0 && top_k > 0 && top_k <= kMaxTopK && top_k % kFragment == 0,
               "GigaChat MLA requires nonempty batch and a multiple of 16 top-k up to 2048");
  RuntimeCheck(splits >= 1 && splits <= kMaxSplits &&
               (splits == 1 || states.shape()[0] >= int64_t(b) * kHeads * splits * kStateSize),
               "GigaChat MLA has invalid split workspace");
  RuntimeCheck(mapped_host != 0 && host_rows > 0 && scale > 0, "Invalid GigaChat MLA source or scale");
  RuntimeCheck(tma_stages == 1 || tma_stages == 2, "GigaChat MLA fused TMA stage count must be 1 or 2");
  const auto device = LaunchKernel::resolve_device(q_nope.device());
  auto launch = [&]<int Stages, bool ReuseQK>() {
    LaunchKernel(dim3(b, splits), kThreads, device, kSharedBytes<Stages, ReuseQK>)(
        gigachat_mla_fused_retrieval_attention<Stages, ReuseQK>,
        static_cast<const BF16*>(q_nope.data_ptr()), static_cast<const BF16*>(q_rope.data_ptr()),
        q_nope.strides()[0], q_nope.strides()[1], q_rope.strides()[0], q_rope.strides()[1],
        static_cast<BF16*>(hot.data_ptr()), reinterpret_cast<const BF16*>(mapped_host),
        hot.shape()[0], host_rows, static_cast<const int32_t*>(hot_locs.data_ptr()), hot_locs.strides()[0],
        static_cast<const int64_t*>(host_locs.data_ptr()), host_locs.strides()[0],
        static_cast<const int32_t*>(lengths.data_ptr()), static_cast<const int32_t*>(real.data_ptr()),
        static_cast<float*>(states.data_ptr()), static_cast<BF16*>(output.data_ptr()), top_k,
        static_cast<int>(splits), float(float(scale) * 1.4426950408889634074));
  };
  if (tma_stages == 1) {
    if (reuse_qk) launch.operator()<1, true>();
    else launch.operator()<1, false>();
  } else {
    if (reuse_qk) launch.operator()<2, true>();
    else launch.operator()<2, false>();
  }
  if (splits != 1) {
    LaunchKernel(dim3(b, kHeads), 256, device)(gigachat_mla_fused_merge,
        static_cast<const float*>(states.data_ptr()), static_cast<BF16*>(output.data_ptr()),
        static_cast<const int32_t*>(real.data_ptr()), static_cast<int>(splits));
  }
}

}  // namespace sglang::gigachat_mla_fused
