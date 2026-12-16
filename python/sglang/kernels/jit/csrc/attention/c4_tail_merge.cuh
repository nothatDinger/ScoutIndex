// SPDX-License-Identifier: Apache-2.0
// CUDA Graph-capturable host-mailbox synchronization and live-slot tail-merge
// kernels for DeepSeek-V4 HiSparse C4 CPU lookahead decode indexing.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

namespace c4_mailbox_layout {

inline constexpr int32_t kDirtyHeaderInts = 4;
inline constexpr int32_t kStepCtrlQwords = 8;
inline constexpr int32_t kMailboxSyncQwords = 16;

// step_ctrl indices:
inline constexpr int32_t kStepSeqIdx = 0;
inline constexpr int32_t kSampleActiveIdx = 1;
inline constexpr int32_t kHasScoredRowsIdx = 2;
inline constexpr int32_t kAbortFlagIdx = 3;
inline constexpr int32_t kL0CopiedTimerIdx = 4;

// mailbox_sync per-layer indices (two 64B cache lines):
inline constexpr int32_t kQReadyIdx = 0;
inline constexpr int32_t kQBeginTimerIdx = 1;
inline constexpr int32_t kQEndTimerIdx = 2;
inline constexpr int32_t kTopkReadyIdx = 8;
inline constexpr int32_t kWaitEnterTimerIdx = 9;
inline constexpr int32_t kWaitExitTimerIdx = 10;
inline constexpr int32_t kMergeDoneTimerIdx = 11;
inline constexpr int32_t kCtaDoneIdx = 12;

}  // namespace c4_mailbox_layout

namespace device::c4_mailbox {

SGL_DEVICE uint64_t globaltimer_ns() {
  uint64_t t = 0;
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__)
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
  return t;
}

SGL_DEVICE uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
  uint64_t val = 0;
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.global.acquire.sys.b64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint64_t*>(ptr);
  __threadfence_system();
#endif
  return val;
}

SGL_DEVICE void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.release.sys.b64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

SGL_DEVICE int32_t ld_cv_i32(const int32_t* ptr) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__)
  uint32_t v = 0;
  asm volatile("ld.global.cv.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<int32_t>(v);
#else
  return *reinterpret_cast<const volatile int32_t*>(ptr);
#endif
}

SGL_DEVICE float ld_cv_f32(const float* ptr) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__)
  float v = 0.0f;
  asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const volatile float*>(ptr);
#endif
}

SGL_DEVICE int4 ld_cv_v4_i32(const int32_t* ptr) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__)
  int4 v;
  asm volatile("ld.global.cv.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
#else
  const volatile int32_t* vp = reinterpret_cast<const volatile int32_t*>(ptr);
  return make_int4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

SGL_DEVICE float4 ld_cv_v4_f32(const float* ptr) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__)
  float4 v;
  asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
#else
  const volatile float* vp = reinterpret_cast<const volatile float*>(ptr);
  return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

SGL_DEVICE void nanosleep_short() {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  __nanosleep(64);
#endif
}

template <bool kIsFnuz>
SGL_DEVICE float fp8_e4m3_byte_to_f32(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b >> 7) << 31;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 0x7u;
  if constexpr (kIsFnuz) {
    if (b == 0x80u) return __uint_as_float(0x7FC00000u);
    if (b == 0x00u) return 0.0f;
    if (exp == 0u) {
      const float mag = static_cast<float>(mant) * (1.0f / 1024.0f);
      return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 119u) << 23) | (mant << 20));
  } else {
    if (exp == 0xFu && mant == 0x7u) return __uint_as_float(sign | 0x7FC00000u);
    if (exp == 0u) {
      if (mant == 0u) return __uint_as_float(sign);
      const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
      return sign ? -mag : mag;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
  }
}

SGL_DEVICE float fp4_e2m1_nibble_to_f32(uint8_t nib) {
  constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 0xFu];
}

SGL_DEVICE float e8m0_byte_to_f32(uint8_t e) {
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

template <typename T>
SGL_DEVICE float weight_to_f32(T v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else if constexpr (std::is_same_v<T, bf16_t>) {
    return __bfloat162float(v);
  } else {
    return __half2float(v);
  }
}

// Strict total order matching c4_mailbox::score_pos_better and c4_topk::select:
// NaN > +inf > finite, ties broken by smaller logical position.
SGL_DEVICE bool score_pos_better(float score_a, int32_t pos_a, float score_b, int32_t pos_b) {
  const bool nan_a = isnan(score_a);
  const bool nan_b = isnan(score_b);
  if (nan_a != nan_b) return nan_a;
  if (nan_a) return pos_a < pos_b;
  if (score_a != score_b) return score_a > score_b;
  return pos_a < pos_b;
}

// Returns true iff slot A is strictly worse (more replaceable) than slot B.
SGL_DEVICE bool slot_is_worse(float val_a, int32_t idx_a, int32_t slot_a, float val_b, int32_t idx_b, int32_t slot_b) {
  if (slot_a < 0) return false;
  if (slot_b < 0) return true;
  const bool empty_a = idx_a < 0;
  const bool empty_b = idx_b < 0;
  if (empty_a != empty_b) return empty_a;
  if (empty_a) return slot_a < slot_b;
  return score_pos_better(val_b, idx_b, val_a, idx_a);
}

}  // namespace device::c4_mailbox

__global__ void
c4_record_q_begin_kernel(const uint64_t* step_ctrl, uint64_t* mailbox_sync, int64_t sync_stride, int32_t slot_idx) {
  using namespace device::c4_mailbox;
  if (ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kSampleActiveIdx]) != 0) {
    uint64_t* sync = mailbox_sync + static_cast<int64_t>(slot_idx) * sync_stride;
    sync[c4_mailbox_layout::kQBeginTimerIdx] = globaltimer_ns();
  }
}

__global__ void
c4_publish_q_ready_kernel(const uint64_t* step_ctrl, uint64_t* mailbox_sync, int64_t sync_stride, int32_t slot_idx) {
  using namespace device::c4_mailbox;
  const uint64_t seq = ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kStepSeqIdx]);
  uint64_t* sync = mailbox_sync + static_cast<int64_t>(slot_idx) * sync_stride;
  if (ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kSampleActiveIdx]) != 0) {
    sync[c4_mailbox_layout::kQEndTimerIdx] = globaltimer_ns();
  }
  st_release_sys_u64(&sync[c4_mailbox_layout::kQReadyIdx], seq);
}

__global__ void c4_record_step_timer_kernel(uint64_t* step_ctrl, int32_t field_idx) {
  using namespace device::c4_mailbox;
  if (ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kSampleActiveIdx]) != 0) {
    st_release_sys_u64(&step_ctrl[field_idx], globaltimer_ns());
  }
}

// One CTA on the prefetch stream, independent of the consumer's wait
// counters and timestamps. Short-circuits immediately before spinning when
// no local row exceeds the hot device buffer capacity.
__global__ void c4_stage_prefetch_kernel(
    const uint64_t* step_ctrl,
    const uint64_t* sync,
    const int32_t* hist_indices,
    const int32_t* dirty_meta,
    int64_t dirty_stride,
    const int32_t* num_real,
    int32_t* local_count,
    int32_t* out,
    int32_t row_start,
    int32_t rows,
    int32_t topk,
    int32_t hot_size) {
  using namespace device::c4_mailbox;
  __shared__ int32_t count;
  if (threadIdx.x == 0) {
    int32_t c = min(rows, max(0, num_real[0] - row_start));
    if (!ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kHasScoredRowsIdx])) c = 0;
    int32_t any_eligible = 0;
    for (int32_t r = 0; r < c; ++r) {
      const int32_t* m = dirty_meta + r * dirty_stride;
      if (ld_cv_i32(m) > hot_size && (ld_cv_i32(m + 1) == 0 || ld_cv_i32(m + 2) == 1)) {
        any_eligible = 1;
        break;
      }
    }
    if (!any_eligible) c = 0;
    const auto seq = ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kStepSeqIdx]);
    while (c && ld_acquire_sys_u64(&sync[c4_mailbox_layout::kTopkReadyIdx]) < seq) {
      if (ld_acquire_sys_u64(&step_ctrl[c4_mailbox_layout::kAbortFlagIdx])) {
        c = 0;
        break;
      }
      nanosleep_short();
    }
    count = c;
    local_count[0] = c;
  }
  __syncthreads();
  // Read each mapped header once per row. Leave shared/interior writes
  // to the authoritative swap after tail merge.
  const int lane = threadIdx.x % 32;
  const bool vec_ok =
      (topk & 3) == 0 && ((reinterpret_cast<uintptr_t>(hist_indices) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
  for (int row = threadIdx.x / 32; row < count; row += blockDim.x / 32) {
    const auto* meta = dirty_meta + row * dirty_stride;
    int eligible = 0;
    if (lane == 0) {
      eligible = ld_cv_i32(meta) > hot_size && (ld_cv_i32(meta + 1) == 0 || ld_cv_i32(meta + 2) == 1);
    }
    eligible = __shfl_sync(0xffffffffu, eligible, 0);
    const int64_t row_off = static_cast<int64_t>(row) * topk;
    if (vec_ok) {
      int4* out4 = reinterpret_cast<int4*>(out + row_off);
      const int32_t* src_row = hist_indices + row_off;
      const int vec_k = topk >> 2;
      const int4 neg1 = make_int4(-1, -1, -1, -1);
      for (int col4 = lane; col4 < vec_k; col4 += 32) {
        out4[col4] = eligible ? ld_cv_v4_i32(src_row + (col4 << 2)) : neg1;
      }
    } else {
      for (int col = lane; col < topk; col += 32) {
        out[row_off + col] = eligible ? ld_cv_i32(hist_indices + row_off + col) : -1;
      }
    }
  }
}

struct C4TailMergeParams {
  const uint64_t* step_ctrl;
  uint64_t* mailbox_sync;
  const int32_t* hist_indices;
  const float* hist_scores;
  const int32_t* dirty_meta;
  const uint8_t* q_bytes;
  const uint8_t* q_scales;
  const void* weights;
  const uint8_t* kv_payload;
  int32_t* out_indices;
  int64_t sync_stride;
  int64_t dirty_stride;
  int64_t kv_page_stride;
  int32_t slot_idx;
  uint32_t valid_rows;
  uint32_t topk;
  uint32_t num_heads;
  uint32_t page_size;
  int32_t num_init_tokens;
  int32_t num_local_tokens;
  float weight_scale;
  bool preshuffle;
};

template <bool kIsFp4, typename WeightT, bool kIsFnuz>
__global__ void __launch_bounds__(256) c4_tail_merge_kernel(const __grid_constant__ C4TailMergeParams params) {
  using namespace device::c4_mailbox;
  constexpr uint32_t kBlockThreads = 256;
  constexpr uint32_t kWarps = kBlockThreads / 32;
  constexpr uint32_t kHeadDim = 128;
  constexpr uint32_t kTile = 16;

  extern __shared__ uint8_t smem_raw[];
  float* s_val = reinterpret_cast<float*>(smem_raw);
  int32_t* s_idx = reinterpret_cast<int32_t*>(s_val + params.topk);

  __shared__ uint64_t s_sample;
  __shared__ int32_t s_meta[4];
  __shared__ float s_key[kHeadDim];
  __shared__ float s_key_scale;
  __shared__ float s_live_score;
  __shared__ float s_warp_score[kWarps];
  __shared__ float s_warp_wval[kWarps];
  __shared__ int32_t s_warp_widx[kWarps];
  __shared__ int32_t s_warp_wslot[kWarps];

  const uint32_t lr = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  // Fused mailbox acquire wait (eliminates separate c4_wait_mailbox_kernel launch).
  uint64_t* sync = params.mailbox_sync + static_cast<int64_t>(params.slot_idx) * params.sync_stride;
  if (tid == 0) {
    const uint64_t sample = ld_acquire_sys_u64(&params.step_ctrl[c4_mailbox_layout::kSampleActiveIdx]);
    const uint64_t has_scored = ld_acquire_sys_u64(&params.step_ctrl[c4_mailbox_layout::kHasScoredRowsIdx]);
    const uint64_t seq = ld_acquire_sys_u64(&params.step_ctrl[c4_mailbox_layout::kStepSeqIdx]);
    s_sample = sample;
    if (sample != 0 && lr == 0) {
      sync[c4_mailbox_layout::kWaitEnterTimerIdx] = globaltimer_ns();
    }
    if (has_scored != 0) {
      while (ld_acquire_sys_u64(&sync[c4_mailbox_layout::kTopkReadyIdx]) < seq) {
        if (ld_acquire_sys_u64(&params.step_ctrl[c4_mailbox_layout::kAbortFlagIdx]) != 0) {
          break;
        }
        nanosleep_short();
      }
    }
    if (sample != 0 && lr == 0) {
      sync[c4_mailbox_layout::kWaitExitTimerIdx] = globaltimer_ns();
    }
  }
  __syncthreads();

  const int32_t* meta = params.dirty_meta + static_cast<int64_t>(lr) * params.dirty_stride;
  if (tid < 4) {
    s_meta[tid] = ld_cv_i32(&meta[tid]);
  }
  __syncthreads();

  const int32_t length = s_meta[0];
  const int32_t dcount = s_meta[1];
  int32_t* dst = params.out_indices + static_cast<int64_t>(lr) * params.topk;
  const bool vec_k_ok = (params.topk & 3u) == 0u;

  if (length <= static_cast<int32_t>(params.topk)) {
    for (uint32_t j = tid; j < params.topk; j += kBlockThreads) {
      dst[j] = (static_cast<int32_t>(j) < length) ? static_cast<int32_t>(j) : -1;
    }
  } else if (dcount <= 0 || lr >= params.valid_rows) {
    const int32_t* src = params.hist_indices + static_cast<int64_t>(lr) * params.topk;
    if (vec_k_ok && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
      int4* dst4 = reinterpret_cast<int4*>(dst);
      const uint32_t vec_k = params.topk >> 2;
      for (uint32_t j4 = tid; j4 < vec_k; j4 += kBlockThreads) {
        dst4[j4] = ld_cv_v4_i32(src + (j4 << 2));
      }
    } else {
      for (uint32_t j = tid; j < params.topk; j += kBlockThreads) {
        dst[j] = ld_cv_i32(&src[j]);
      }
    }
  } else {
    const int32_t* src_idx = params.hist_indices + static_cast<int64_t>(lr) * params.topk;
    const float* src_val = params.hist_scores + static_cast<int64_t>(lr) * params.topk;
    const bool compact = dcount == 1 && params.topk >= 2 && s_meta[3] == 1;
    if (vec_k_ok && (reinterpret_cast<uintptr_t>(src_idx) & 15u) == 0u) {
      int4* s_idx4 = reinterpret_cast<int4*>(s_idx);
      const uint32_t vec_k = params.topk >> 2;
      for (uint32_t j4 = tid; j4 < vec_k; j4 += kBlockThreads) {
        s_idx4[j4] = ld_cv_v4_i32(src_idx + (j4 << 2));
      }
    } else {
      for (uint32_t j = tid; j < params.topk; j += kBlockThreads) {
        s_idx[j] = ld_cv_i32(&src_idx[j]);
      }
    }
    if (compact) {
      if (tid < 2) {
        s_val[tid] = ld_cv_f32(&src_val[tid]);
      }
    } else if (vec_k_ok && (reinterpret_cast<uintptr_t>(src_val) & 15u) == 0u) {
      float4* s_val4 = reinterpret_cast<float4*>(s_val);
      const uint32_t vec_k = params.topk >> 2;
      for (uint32_t j4 = tid; j4 < vec_k; j4 += kBlockThreads) {
        s_val4[j4] = ld_cv_v4_f32(src_val + (j4 << 2));
      }
    } else {
      for (uint32_t j = tid; j < params.topk; j += kBlockThreads) {
        s_val[j] = ld_cv_f32(&src_val[j]);
      }
    }
    __syncthreads();

    const uint8_t* q_row = params.q_bytes + static_cast<int64_t>(lr) * params.num_heads * (kIsFp4 ? 64 : 128);
    const uint8_t* qs_row = kIsFp4 ? (params.q_scales + static_cast<int64_t>(lr) * params.num_heads * 4) : nullptr;
    const WeightT* w_row = static_cast<const WeightT*>(params.weights) + static_cast<int64_t>(lr) * params.num_heads;

    for (int32_t d = 0; d < dcount; ++d) {
      const int32_t logical_pos = ld_cv_i32(&meta[c4_mailbox_layout::kDirtyHeaderInts + 2 * d]);
      const int32_t phys_slot = ld_cv_i32(&meta[c4_mailbox_layout::kDirtyHeaderInts + 2 * d + 1]);
      const bool pinned = (params.num_init_tokens > 0 && logical_pos < params.num_init_tokens) ||
                          (params.num_local_tokens > 0 && logical_pos >= length - params.num_local_tokens);

      if (pinned) {
        if (tid == 0) s_live_score = INFINITY;
        __syncthreads();
      } else {
        const uint32_t page = static_cast<uint32_t>(phys_slot) / params.page_size;
        const uint32_t slot = static_cast<uint32_t>(phys_slot) % params.page_size;
        const uint8_t* page_ptr = params.kv_payload + static_cast<int64_t>(page) * params.kv_page_stride;
        if constexpr (kIsFp4) {
          if (tid < 16 && (reinterpret_cast<uintptr_t>(page_ptr + slot * 64) & 3u) == 0u) {
            const uint32_t packed4 = reinterpret_cast<const uint32_t*>(page_ptr + slot * 64)[tid];
            const uint32_t scale_word = *reinterpret_cast<const uint32_t*>(page_ptr + params.page_size * 64 + slot * 4);
            const uint32_t g = tid >> 2;
            const float sc = e8m0_byte_to_f32(static_cast<uint8_t>((scale_word >> (g * 8)) & 0xFFu));
#pragma unroll
            for (uint32_t b_idx = 0; b_idx < 4; ++b_idx) {
              const uint8_t b = static_cast<uint8_t>((packed4 >> (b_idx * 8)) & 0xFFu);
              const uint32_t base = (tid << 3) + (b_idx << 1);
              s_key[base] = fp4_e2m1_nibble_to_f32(b & 0xFu) * sc;
              s_key[base + 1] = fp4_e2m1_nibble_to_f32(b >> 4) * sc;
            }
          } else if (tid < 64) {
            const uint32_t g = tid >> 4;
            const uint8_t scale_byte = page_ptr[params.page_size * 64 + slot * 4 + g];
            const float sc = e8m0_byte_to_f32(scale_byte);
            const uint8_t b = page_ptr[slot * 64 + tid];
            s_key[2 * tid] = fp4_e2m1_nibble_to_f32(b & 0xFu) * sc;
            s_key[2 * tid + 1] = fp4_e2m1_nibble_to_f32(b >> 4) * sc;
          }
        } else {
          if (!params.preshuffle && (reinterpret_cast<uintptr_t>(page_ptr + slot * 128) & 3u) == 0u) {
            if (tid < 32) {
              const uint32_t packed4 = reinterpret_cast<const uint32_t*>(page_ptr + slot * 128)[tid];
#pragma unroll
              for (uint32_t b_idx = 0; b_idx < 4; ++b_idx) {
                const uint8_t b = static_cast<uint8_t>((packed4 >> (b_idx * 8)) & 0xFFu);
                s_key[(tid << 2) + b_idx] = fp8_e4m3_byte_to_f32<kIsFnuz>(b);
              }
            }
          } else if (tid < 128) {
            uint32_t byte_off = slot * 128 + tid;
            if (params.preshuffle) {
              const uint32_t tile = slot / kTile;
              const uint32_t in_tile = slot % kTile;
              const uint32_t g = tid >> 4;
              const uint32_t j = tid & 15;
              byte_off = ((tile * 8 + g) * kTile + in_tile) * kTile + j;
            }
            s_key[tid] = fp8_e4m3_byte_to_f32<kIsFnuz>(page_ptr[byte_off]);
          }
          if (tid == 0) {
            s_key_scale = *reinterpret_cast<const float*>(page_ptr + params.page_size * 128 + slot * 4);
          }
        }
        __syncthreads();

        float warp_acc = 0.0f;
        for (uint32_t h = warp_id; h < params.num_heads; h += kWarps) {
          float dot = 0.0f;
          if constexpr (kIsFp4) {
            const uint8_t* q_h = q_row + h * 64;
            const uint8_t* qs_h = qs_row + h * 4;
#pragma unroll
            for (uint32_t c = 0; c < 4; ++c) {
              const uint32_t dim = c * 32 + lane;
              const float q_sc = e8m0_byte_to_f32(qs_h[c]);
              const uint8_t qb = q_h[dim >> 1];
              const uint8_t nib = (dim & 1u) ? (qb >> 4) : (qb & 0xFu);
              dot += (fp4_e2m1_nibble_to_f32(nib) * q_sc) * s_key[dim];
            }
          } else {
            const uint8_t* q_h = q_row + h * 128;
#pragma unroll
            for (uint32_t c = 0; c < 4; ++c) {
              const uint32_t dim = c * 32 + lane;
              dot += fp8_e4m3_byte_to_f32<kIsFnuz>(q_h[dim]) * s_key[dim];
            }
          }
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
          }
          if (lane == 0) {
            const float w = weight_to_f32(w_row[h]) * params.weight_scale;
            warp_acc += w * (dot < 0.0f ? 0.0f : dot);
          }
        }
        if (lane == 0) s_warp_score[warp_id] = warp_acc;
        __syncthreads();

        if (tid == 0) {
          float total = 0.0f;
#pragma unroll
          for (uint32_t w = 0; w < kWarps; ++w)
            total += s_warp_score[w];
          if constexpr (!kIsFp4) total *= s_key_scale;
          s_live_score = total;
        }
        __syncthreads();
      }

      if (compact) {
        if (tid == 0) {
          const auto slot = static_cast<uint32_t>(s_val[1]);
          if (slot < params.topk && score_pos_better(s_live_score, logical_pos, s_val[0], s_idx[slot])) {
            s_idx[slot] = logical_pos;
          }
        }
        __syncthreads();
        continue;
      }

      // Parallel reduction across [0, topk) to find the single worst slot.
      float w_val = 0.0f;
      int32_t w_idx = 0;
      int32_t w_slot = -1;
      for (uint32_t j = tid; j < params.topk; j += kBlockThreads) {
        const float cj_val = s_val[j];
        const int32_t cj_idx = s_idx[j];
        const int32_t cj_slot = static_cast<int32_t>(j);
        if (w_slot < 0 || slot_is_worse(cj_val, cj_idx, cj_slot, w_val, w_idx, w_slot)) {
          w_val = cj_val;
          w_idx = cj_idx;
          w_slot = cj_slot;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_val = __shfl_down_sync(0xffffffffu, w_val, offset);
        const int32_t o_idx = __shfl_down_sync(0xffffffffu, w_idx, offset);
        const int32_t o_slot = __shfl_down_sync(0xffffffffu, w_slot, offset);
        if (slot_is_worse(o_val, o_idx, o_slot, w_val, w_idx, w_slot)) {
          w_val = o_val;
          w_idx = o_idx;
          w_slot = o_slot;
        }
      }
      if (lane == 0) {
        s_warp_wval[warp_id] = w_val;
        s_warp_widx[warp_id] = w_idx;
        s_warp_wslot[warp_id] = w_slot;
      }
      __syncthreads();

      if (tid == 0) {
        float best_wval = s_warp_wval[0];
        int32_t best_widx = s_warp_widx[0];
        int32_t best_wslot = s_warp_wslot[0];
#pragma unroll
        for (uint32_t w = 1; w < kWarps; ++w) {
          if (slot_is_worse(s_warp_wval[w], s_warp_widx[w], s_warp_wslot[w], best_wval, best_widx, best_wslot)) {
            best_wval = s_warp_wval[w];
            best_widx = s_warp_widx[w];
            best_wslot = s_warp_wslot[w];
          }
        }
        const float s_live = s_live_score;
        if (best_wslot >= 0 && (best_widx < 0 || score_pos_better(s_live, logical_pos, best_wval, best_widx))) {
          s_idx[best_wslot] = logical_pos;
          s_val[best_wslot] = s_live;
        }
      }
      __syncthreads();
    }

    if (vec_k_ok && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
      int4* dst4 = reinterpret_cast<int4*>(dst);
      const int4* s_idx4 = reinterpret_cast<const int4*>(s_idx);
      const uint32_t vec_k = params.topk >> 2;
      for (uint32_t j4 = tid; j4 < vec_k; j4 += kBlockThreads) {
        dst4[j4] = s_idx4[j4];
      }
    } else {
      for (uint32_t j = tid; j < params.topk; j += kBlockThreads) {
        dst[j] = s_idx[j];
      }
    }
  }

  if (s_sample != 0) {
    __syncthreads();
    if (tid == 0) {
      auto* counter = reinterpret_cast<unsigned long long*>(&sync[c4_mailbox_layout::kCtaDoneIdx]);
      const unsigned long long grid = static_cast<unsigned long long>(gridDim.x);
      if ((atomicAdd(counter, 1ULL) + 1ULL) % grid == 0ULL) {
        st_release_sys_u64(&sync[c4_mailbox_layout::kMergeDoneTimerIdx], globaltimer_ns());
      }
    }
  }
}

struct C4MailboxOps {
  static void stage_prefetch(
      const tvm::ffi::TensorView step_ctrl,
      const tvm::ffi::TensorView mailbox_sync,
      const tvm::ffi::TensorView hist_indices,
      const tvm::ffi::TensorView dirty_meta,
      const tvm::ffi::TensorView num_real,
      const tvm::ffi::TensorView local_count,
      const tvm::ffi::TensorView out,
      int32_t slot_idx,
      int32_t row_start,
      int32_t hot_size) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto K = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t>().with_device<kDLGPU>(device).verify(step_ctrl);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int64_t>().with_device(device).verify(mailbox_sync);
    TensorMatcher({R, K})
        .with_strides({K, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(hist_indices)
        .verify(out);
    TensorMatcher({R, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(dirty_meta);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_real).verify(local_count);
    CHECK_HOST(step_ctrl.size(0) >= c4_mailbox_layout::kStepCtrlQwords);
    CHECK_HOST(mailbox_sync.size(1) >= c4_mailbox_layout::kMailboxSyncQwords);
    CHECK_HOST(dirty_meta.size(1) >= c4_mailbox_layout::kDirtyHeaderInts);
    CHECK_HOST(slot_idx >= 0 && slot_idx < mailbox_sync.size(0));
    CHECK_HOST(row_start >= 0 && hot_size >= K.unwrap() && K.unwrap() > 0);
    LaunchKernel(1, 256, device.unwrap())(
        c4_stage_prefetch_kernel,
        static_cast<const uint64_t*>(step_ctrl.data_ptr()),
        static_cast<const uint64_t*>(mailbox_sync.data_ptr()) + slot_idx * mailbox_sync.stride(0),
        static_cast<const int32_t*>(hist_indices.data_ptr()),
        static_cast<const int32_t*>(dirty_meta.data_ptr()),
        dirty_meta.stride(0),
        static_cast<const int32_t*>(num_real.data_ptr()),
        static_cast<int32_t*>(local_count.data_ptr()),
        static_cast<int32_t*>(out.data_ptr()),
        row_start,
        static_cast<int32_t>(R.unwrap()),
        static_cast<int32_t>(K.unwrap()),
        hot_size);
  }

  static void
  record_q_begin(const tvm::ffi::TensorView step_ctrl, const tvm::ffi::TensorView mailbox_sync, int32_t slot_idx) {
    using namespace host;
    auto L = SymbolicSize{"num_layers"};
    auto S = SymbolicSize{"sync_qwords"};
    auto device = SymbolicDevice{};
    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device).verify(step_ctrl);
    TensorMatcher({L, S}).with_strides({-1, 1}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device).verify(
        mailbox_sync);
    CHECK_HOST(step_ctrl.size(0) >= c4_mailbox_layout::kStepCtrlQwords);
    CHECK_HOST(S.unwrap() >= c4_mailbox_layout::kMailboxSyncQwords);
    CHECK_HOST(slot_idx >= 0 && slot_idx < L.unwrap());
    LaunchKernel(1, 1, device.unwrap())(
        c4_record_q_begin_kernel,
        static_cast<const uint64_t*>(step_ctrl.data_ptr()),
        static_cast<uint64_t*>(mailbox_sync.data_ptr()),
        mailbox_sync.stride(0),
        slot_idx);
  }

  static void
  publish_q_ready(const tvm::ffi::TensorView step_ctrl, const tvm::ffi::TensorView mailbox_sync, int32_t slot_idx) {
    using namespace host;
    auto L = SymbolicSize{"num_layers"};
    auto S = SymbolicSize{"sync_qwords"};
    auto device = SymbolicDevice{};
    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device).verify(step_ctrl);
    TensorMatcher({L, S}).with_strides({-1, 1}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device).verify(
        mailbox_sync);
    CHECK_HOST(step_ctrl.size(0) >= c4_mailbox_layout::kStepCtrlQwords);
    CHECK_HOST(S.unwrap() >= c4_mailbox_layout::kMailboxSyncQwords);
    CHECK_HOST(slot_idx >= 0 && slot_idx < L.unwrap());
    LaunchKernel(1, 1, device.unwrap())(
        c4_publish_q_ready_kernel,
        static_cast<const uint64_t*>(step_ctrl.data_ptr()),
        static_cast<uint64_t*>(mailbox_sync.data_ptr()),
        mailbox_sync.stride(0),
        slot_idx);
  }

  static void record_step_timer(const tvm::ffi::TensorView step_ctrl, int32_t field_idx) {
    using namespace host;
    auto device = SymbolicDevice{};
    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device).verify(step_ctrl);
    CHECK_HOST(field_idx >= 0 && field_idx < step_ctrl.size(0));
    LaunchKernel(1, 1, device.unwrap())(
        c4_record_step_timer_kernel, static_cast<uint64_t*>(step_ctrl.data_ptr()), field_idx);
  }
};

template <bool kIsFp4, typename WeightT, bool kIsFnuz>
struct C4TailMergeKernel {
  static constexpr uint32_t kBlockThreads = 256;

  static void
  run(const tvm::ffi::TensorView step_ctrl,
      const tvm::ffi::TensorView mailbox_sync,
      const tvm::ffi::TensorView hist_indices,
      const tvm::ffi::TensorView hist_scores,
      const tvm::ffi::TensorView dirty_meta,
      const tvm::ffi::TensorView q_bytes,
      const tvm::ffi::TensorView q_scales,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView kv_payload,
      const tvm::ffi::TensorView out_indices,
      int32_t slot_idx,
      int32_t page_size,
      int32_t num_init_tokens,
      int32_t num_local_tokens,
      float weight_scale,
      bool preshuffle) {
    using namespace host;
    auto L = SymbolicSize{"num_layers"};
    auto S = SymbolicSize{"sync_qwords"};
    auto R = SymbolicSize{"local_rows"};
    auto K = SymbolicSize{"topk"};
    auto M = SymbolicSize{"dirty_cols"};
    auto V = SymbolicSize{"valid_rows"};
    auto H = SymbolicSize{"num_heads"};
    auto device = SymbolicDevice{};

    TensorMatcher({-1}).with_strides({1}).with_dtype<int64_t, uint64_t>().with_device<kDLGPU>(device).verify(step_ctrl);
    TensorMatcher({L, S}).with_strides({-1, 1}).with_dtype<int64_t, uint64_t>().with_device(device).verify(
        mailbox_sync);
    TensorMatcher({R, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device).verify(hist_indices);
    TensorMatcher({R, K}).with_strides({K, 1}).with_dtype<float>().with_device(device).verify(hist_scores);
    TensorMatcher({R, M}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(dirty_meta);
    TensorMatcher({V, H, kIsFp4 ? 64 : 128})
        .with_strides({-1, kIsFp4 ? 64 : 128, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(q_bytes);
    if constexpr (kIsFp4) {
      TensorMatcher({V, H, 4}).with_strides({-1, 4, 1}).with_dtype<uint8_t>().with_device(device).verify(q_scales);
    } else {
      TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).verify(q_scales);
    }
    TensorMatcher({V, H}).with_strides({-1, 1}).with_dtype<WeightT>().with_device(device).verify(weights);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).verify(kv_payload);
    TensorMatcher({R, K}).with_strides({K, 1}).with_dtype<int32_t>().with_device(device).verify(out_indices);

    CHECK_HOST(step_ctrl.size(0) >= c4_mailbox_layout::kStepCtrlQwords);
    CHECK_HOST(S.unwrap() >= c4_mailbox_layout::kMailboxSyncQwords);
    CHECK_HOST(M.unwrap() >= c4_mailbox_layout::kDirtyHeaderInts);
    CHECK_HOST(slot_idx >= 0 && slot_idx < L.unwrap());
    CHECK_HOST(V.unwrap() <= R.unwrap());
    CHECK_HOST(page_size >= 16 && page_size % 16 == 0);
    const int64_t min_page_bytes = static_cast<int64_t>(page_size) * (kIsFp4 ? 68 : 132);
    CHECK_HOST(kv_payload.size(1) >= min_page_bytes);

    const uint32_t local_rows = static_cast<uint32_t>(R.unwrap());
    const uint32_t topk = static_cast<uint32_t>(K.unwrap());
    if (local_rows == 0 || topk == 0) return;

    const DLDevice dev = device.unwrap();
    const std::size_t smem_bytes = static_cast<std::size_t>(topk) * (sizeof(float) + sizeof(int32_t));
    static constexpr auto kernel_fn = c4_tail_merge_kernel<kIsFp4, WeightT, kIsFnuz>;
    if (smem_bytes > 48 * 1024) {
      CHECK_CUDA(
          cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }

    const C4TailMergeParams params{
        .step_ctrl = static_cast<const uint64_t*>(step_ctrl.data_ptr()),
        .mailbox_sync = static_cast<uint64_t*>(mailbox_sync.data_ptr()),
        .hist_indices = static_cast<const int32_t*>(hist_indices.data_ptr()),
        .hist_scores = static_cast<const float*>(hist_scores.data_ptr()),
        .dirty_meta = static_cast<const int32_t*>(dirty_meta.data_ptr()),
        .q_bytes = static_cast<const uint8_t*>(q_bytes.data_ptr()),
        .q_scales = kIsFp4 ? static_cast<const uint8_t*>(q_scales.data_ptr()) : nullptr,
        .weights = weights.data_ptr(),
        .kv_payload = static_cast<const uint8_t*>(kv_payload.data_ptr()),
        .out_indices = static_cast<int32_t*>(out_indices.data_ptr()),
        .sync_stride = mailbox_sync.stride(0),
        .dirty_stride = dirty_meta.stride(0),
        .kv_page_stride = kv_payload.stride(0),
        .slot_idx = slot_idx,
        .valid_rows = static_cast<uint32_t>(V.unwrap()),
        .topk = topk,
        .num_heads = static_cast<uint32_t>(H.unwrap()),
        .page_size = static_cast<uint32_t>(page_size),
        .num_init_tokens = num_init_tokens,
        .num_local_tokens = num_local_tokens,
        .weight_scale = weight_scale,
        .preshuffle = preshuffle,
    };
    LaunchKernel(local_rows, kBlockThreads, dev, smem_bytes)(kernel_fn, params);
  }
};

}  // namespace sglang
