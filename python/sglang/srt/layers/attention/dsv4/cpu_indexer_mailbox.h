// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <omp.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#include "cpu_indexer_topk.h"
#ifdef SGLANG_BUILD_C4_AMX
#include "cpu_indexer_amx.h"
#endif

namespace c4_mailbox {

// Shared layout constants between C++ host worker and CUDA c4_tail_merge.cuh.
// Dirty row row_meta[0..3]: [length, dirty_count, tail_only, compact_scores],
// followed by dirty_count pairs of [logical_pos, physical_slot].
inline constexpr int kDirtyHeaderInts = 4;

// Step control uint64_t[8]:
// [0] = step_seq, [1] = sample_active, [2] = has_scored_rows,
// [3] = abort_flag, [4] = chain start, [5] = optional GPU first CSA done (ns).
inline constexpr int kStepCtrlQwords = 8;

// Per-predicted-layer sync uint64_t[16] (two 64-byte cache lines):
// Cache line 0 (GPU -> CPU):
//   [0] = q_ready_seq, [1] = q_begin_globaltimer_ns, [2] = q_end_globaltimer_ns
// Cache line 1 (CPU -> GPU & main-stream timing):
//   [8] = topk_ready_seq, [9] = wait_enter_globaltimer_ns,
//   [10] = wait_exit_globaltimer_ns, [11] = merge_done_globaltimer_ns,
//   [12] = cta_done_counter
inline constexpr int kMailboxSyncQwords = 16;
inline constexpr int kQReadyIdx = 0;
inline constexpr int kQBeginTimerIdx = 1;
inline constexpr int kQEndTimerIdx = 2;
inline constexpr int kTopkReadyIdx = 8;
inline constexpr int kWaitEnterTimerIdx = 9;
inline constexpr int kWaitExitTimerIdx = 10;
inline constexpr int kMergeDoneTimerIdx = 11;
inline constexpr int kCtaDoneIdx = 12;

inline int64_t monotonic_ns() {
#ifdef CLOCK_MONOTONIC
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL +
         static_cast<int64_t>(ts.tv_nsec);
#else
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
#endif
}

inline void cpu_relax() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// Strict total order matching c4_topk::select: NaNs outrank all numbers
// (including +inf), higher scores outrank lower scores, and ties break by
// smaller logical position.
inline bool score_pos_better(float score_a, int32_t pos_a, float score_b,
                             int32_t pos_b) {
  const bool nan_a = std::isnan(score_a);
  const bool nan_b = std::isnan(score_b);
  if (nan_a != nan_b)
    return nan_a;
  if (nan_a)
    return pos_a < pos_b;
  if (score_a != score_b)
    return score_a > score_b;
  return pos_a < pos_b;
}

// Exactly one live candidate can replace at most the worst historical
// winner. Store its score and slot in the first two floats of the row.
inline void compact_worst_from_src(const int32_t *idx, const float *src_scores,
                                   float *dst_scores, int64_t k) {
  int64_t worst = 0;
  for (int64_t j = 1; j < k; ++j)
    if (score_pos_better(src_scores[worst], idx[worst], src_scores[j], idx[j]))
      worst = j;
  dst_scores[0] = src_scores[worst];
  dst_scores[1] = static_cast<float>(worst);
}

inline void compact_worst(const int32_t *idx, float *scores, int64_t k) {
  compact_worst_from_src(idx, scores, scores, k);
}

inline void portable_topk_with_scores(const float *scores, int64_t n, int64_t k,
                                      int32_t *out_idx, float *out_scores,
                                      bool compact = false) {
  static thread_local std::vector<std::pair<float, int32_t>> items;
  items.resize(n);
  for (int64_t i = 0; i < n; ++i)
    items[i] = {scores[i], static_cast<int32_t>(i)};
  auto cmp = [](const std::pair<float, int32_t> &a,
                const std::pair<float, int32_t> &b) {
    return score_pos_better(a.first, a.second, b.first, b.second);
  };
  if (k < n)
    std::nth_element(items.begin(), items.begin() + k, items.end(), cmp);
  if (compact && out_scores) {
    int64_t worst = 0;
    out_idx[0] = items[0].second;
    for (int64_t j = 1; j < k; ++j) {
      out_idx[j] = items[j].second;
      if (score_pos_better(items[worst].first, items[worst].second,
                           items[j].first, items[j].second))
        worst = j;
    }
    out_scores[0] = items[worst].first;
    out_scores[1] = static_cast<float>(worst);
    return;
  }
  for (int64_t j = 0; j < k; ++j) {
    out_idx[j] = items[j].second;
    if (out_scores)
      out_scores[j] = items[j].first;
  }
}

// Populate dirty_meta [B_local, kDirtyHeaderInts + 2 * max_dirty] on CPU.
// Returns true iff at least one local row has length > topk.
inline bool build_dirty_meta(const at::Tensor &page_table,
                             const at::Tensor &lengths_tensor,
                             const std::optional<at::Tensor> &write_locs_opt,
                             int64_t page_size, int64_t topk, int64_t row_start,
                             int64_t num_reqs, at::Tensor &dirty_meta,
                             bool compact_tail) {
  TORCH_CHECK(page_table.device().is_cpu() &&
                  page_table.scalar_type() == at::kInt && page_table.dim() == 2,
              "build_dirty_meta requires CPU int32 2D page_table");
  TORCH_CHECK(lengths_tensor.device().is_cpu() &&
                  (lengths_tensor.scalar_type() == at::kInt ||
                   lengths_tensor.scalar_type() == at::kLong),
              "build_dirty_meta requires CPU int32/int64 lengths");
  TORCH_CHECK(dirty_meta.device().is_cpu() &&
                  dirty_meta.scalar_type() == at::kInt &&
                  dirty_meta.dim() == 2 && dirty_meta.is_contiguous() &&
                  dirty_meta.size(1) >= kDirtyHeaderInts &&
                  (dirty_meta.size(1) - kDirtyHeaderInts) % 2 == 0,
              "invalid dirty_meta tensor");
  TORCH_CHECK(page_size > 0 && topk > 0, "invalid page_size or topk");

  const int64_t local_rows = dirty_meta.size(0);
  const int64_t max_dirty = (dirty_meta.size(1) - kDirtyHeaderInts) / 2;
  const int64_t total_len_rows = lengths_tensor.numel();
  const auto len_contig = lengths_tensor.reshape({-1}).contiguous();
  const bool len_i64 = len_contig.scalar_type() == at::kLong;
  const int64_t *len_p64 =
      len_i64 ? len_contig.const_data_ptr<int64_t>() : nullptr;
  const int32_t *len_p32 =
      len_i64 ? nullptr : len_contig.const_data_ptr<int32_t>();

  // Collect unique non-negative physical write slots once per step.
  std::vector<int64_t> unique_writes;
  int64_t min_write_page = std::numeric_limits<int64_t>::max();
  int64_t max_write_page = -1;
  if (write_locs_opt.has_value() && write_locs_opt->defined() &&
      write_locs_opt->numel() > 0) {
    const auto &wl = *write_locs_opt;
    TORCH_CHECK(wl.device().is_cpu() && (wl.scalar_type() == at::kInt ||
                                         wl.scalar_type() == at::kLong),
                "write_locs must be CPU int32 or int64");
    const auto wl_contig = wl.reshape({-1}).contiguous();
    const int64_t nw = wl_contig.numel();
    unique_writes.reserve(nw);
    if (wl_contig.scalar_type() == at::kLong) {
      const auto *wp = wl_contig.const_data_ptr<int64_t>();
      for (int64_t i = 0; i < nw; ++i)
        if (wp[i] >= 0)
          unique_writes.push_back(wp[i]);
    } else {
      const auto *wp = wl_contig.const_data_ptr<int32_t>();
      for (int64_t i = 0; i < nw; ++i)
        if (wp[i] >= 0)
          unique_writes.push_back(wp[i]);
    }
    std::sort(unique_writes.begin(), unique_writes.end());
    unique_writes.erase(std::unique(unique_writes.begin(), unique_writes.end()),
                        unique_writes.end());
    if (!unique_writes.empty()) {
      min_write_page = unique_writes.front() / page_size;
      max_write_page = unique_writes.back() / page_size;
    }
  }

  const auto pt = page_table.accessor<int32_t, 2>();
  const int64_t stride = dirty_meta.size(1);
  int32_t *meta_base = dirty_meta.data_ptr<int32_t>();
  bool has_scored = false;
  std::vector<std::pair<int32_t, int32_t>> row_dirty;

  for (int64_t lr = 0; lr < local_rows; ++lr) {
    int32_t *meta = meta_base + lr * stride;
    const int64_t gr = row_start + lr;
    if (gr >= num_reqs || gr >= total_len_rows || gr >= pt.size(0)) {
      meta[0] = 0;
      meta[1] = 0;
      meta[2] = 0;
      meta[3] = 0;
      continue;
    }
    const int64_t raw_len = len_i64 ? len_p64[gr] : len_p32[gr];
    const int32_t length = static_cast<int32_t>(std::max<int64_t>(0, raw_len));
    meta[0] = length;
    meta[1] = 0;
    meta[2] = 0;
    meta[3] = 0;
    if (length <= topk)
      continue;
    has_scored = true;
    if (unique_writes.empty())
      continue;

    row_dirty.clear();
    const int64_t num_pages = (length + page_size - 1) / page_size;
    TORCH_CHECK(num_pages <= pt.size(1), "build_dirty_meta: length ", length,
                " (num_pages=", num_pages, ", page_size=", page_size,
                ") exceeds page_table columns (", pt.size(1), ") at row ", gr);
    for (int64_t p_idx = 0; p_idx < num_pages; ++p_idx) {
      const int64_t phys_page = pt[gr][p_idx];
      if (phys_page < min_write_page || phys_page > max_write_page)
        continue;
      const int64_t page_slot_begin = phys_page * page_size;
      const int64_t page_slot_end = page_slot_begin + page_size;
      auto it = std::lower_bound(unique_writes.begin(), unique_writes.end(),
                                 page_slot_begin);
      for (; it != unique_writes.end() && *it < page_slot_end; ++it) {
        const int64_t in_page = *it - page_slot_begin;
        const int64_t logical_pos = p_idx * page_size + in_page;
        if (logical_pos < length) {
          row_dirty.emplace_back(static_cast<int32_t>(logical_pos),
                                 static_cast<int32_t>(*it));
        }
      }
    }
    if (row_dirty.empty())
      continue;
    std::sort(row_dirty.begin(), row_dirty.end());
    TORCH_CHECK(static_cast<int64_t>(row_dirty.size()) <= max_dirty,
                "build_dirty_meta: row dirty slots exceed dirty_meta capacity");
    const int32_t dcount = static_cast<int32_t>(row_dirty.size());
    meta[1] = dcount;
    meta[2] = (dcount == 1 && row_dirty[0].first == length - 1) ? 1 : 0;
    // length > topk here, so a single dirty slot leaves >= K clean
    // candidates. Float32 represents each of these slot numbers exactly.
    meta[3] = compact_tail && dcount == 1 && topk >= 2 && topk <= (1 << 24);
    for (int32_t d = 0; d < dcount; ++d) {
      meta[kDirtyHeaderInts + 2 * d] = row_dirty[d].first;
      meta[kDirtyHeaderInts + 2 * d + 1] = row_dirty[d].second;
    }
  }
  return has_scored;
}

inline float bf16_bits_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float out;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline float e8m0_to_f32(uint8_t exp) {
  const uint32_t u = static_cast<uint32_t>(exp) << 23;
  float out;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

// Per-layer host timing metrics collected by C4MailboxWorker on sampled steps.
struct LayerHostStats {
  int64_t layer_id = 0;
  int64_t rows = 0;
  int64_t slots = 0;
  double q_wait_ms = 0.0;
  double score_ms = 0.0;
  double select_ms = 0.0;
  double cpu_ms = 0.0;
  int64_t submit_ns = 0;
  bool amx = false;
  bool short_lut = false;
  bool pipelined = false;
  bool fused_query = false;
  int64_t avx512_topk_rows = 0;
  int64_t batch_rows = 0;
  int64_t batch_calls = 0;
};

} // namespace c4_mailbox
