// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

#include <omp.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SGLANG_INDEXER_AVX512 1
#endif

#ifdef __linux__
#include <sched.h>
#endif

#include "cpu_indexer_topk.h"
#ifdef SGLANG_BUILD_C4_AMX
#include "cpu_indexer_amx.h"
#endif

#include "cpu_indexer_mailbox.h"

namespace {
constexpr int kHeadDim = 128;
constexpr int kTile = 16;

struct AffinityPlan {
  const int *cores = nullptr;
  int num_cores = 0;
  uint64_t epoch = 0;
  int *observed_cpus = nullptr;
  int observed_capacity = 0;
#ifdef __linux__
  const cpu_set_t *restore_mask = nullptr;
  bool has_restore = false;
#endif
};

inline void apply_thread_affinity(const AffinityPlan *plan, int omp_rank) {
#ifdef __linux__
  if (!plan || plan->epoch == 0)
    return;
  static thread_local uint64_t tl_epoch = 0;
  static thread_local int tl_cpu = -2;
  if (plan->cores && omp_rank >= 0 && omp_rank < plan->num_cores) {
    const int cpu = plan->cores[omp_rank];
    if (tl_epoch != plan->epoch || tl_cpu != cpu) {
      if (cpu >= 0 && cpu < CPU_SETSIZE) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
          tl_epoch = plan->epoch;
          tl_cpu = cpu;
        }
      }
    }
  } else if (tl_cpu >= 0 && plan->has_restore && plan->restore_mask) {
    if (sched_setaffinity(0, sizeof(*plan->restore_mask), plan->restore_mask) ==
        0) {
      tl_epoch = plan->epoch;
      tl_cpu = -1;
    }
  }
  if (plan->observed_cpus && omp_rank >= 0 &&
      omp_rank < plan->observed_capacity) {
    __atomic_store_n(&plan->observed_cpus[omp_rank], sched_getcpu(),
                     __ATOMIC_RELAXED);
  }
#else
  (void)plan;
  (void)omp_rank;
#endif
}

inline bool is_dirty_pos(int64_t pos, const int32_t *dirty_pairs,
                         int32_t dirty_count) {
  if (!dirty_count || pos < dirty_pairs[0] ||
      pos > dirty_pairs[2 * (dirty_count - 1)])
    return false;
  int32_t lo = 0, hi = dirty_count - 1;
  while (lo <= hi) {
    const int32_t mid = (lo + hi) >> 1;
    const int32_t cur = dirty_pairs[2 * mid];
    if (cur == pos)
      return true;
    if (cur < pos)
      lo = mid + 1;
    else
      hi = mid - 1;
  }
  return false;
}

float weighted_score(const float *query, const float *key, const float *weights,
                     int64_t heads) {
  float score = 0;
  for (int64_t h = 0; h < heads; ++h) {
    float dot = 0;
    for (int i = 0; i < kHeadDim; ++i)
      dot += query[h * kHeadDim + i] * key[i];
    score += weights[h] * std::max(dot, 0.0f);
  }
  return score;
}

#ifdef SGLANG_INDEXER_AVX512
__attribute__((target("avx512f"))) float
weighted_score_avx512(const float *query, const float *key,
                      const float *weights, int64_t heads) {
  float score = 0;
  for (int64_t h = 0; h < heads; ++h) {
    const float *q = query + h * kHeadDim;
    __m512 even = _mm512_setzero_ps();
    __m512 odd = _mm512_setzero_ps();
    for (int i = 0; i < kHeadDim; i += 32) {
      even = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_load_ps(key + i),
                             even);
      odd = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                            _mm512_load_ps(key + i + 16), odd);
    }
    float dot = _mm512_reduce_add_ps(_mm512_add_ps(even, odd));
    score = std::fma(weights[h], std::max(dot, 0.0f), score);
  }
  return score;
}

// Each SIMD lane scores one key. Reuse the transposed keys for every head
// and keep the same FMA chains and reduction order as weighted_score_avx512.
__attribute__((target("avx512f"))) void
weighted_tile_avx512(const float *query, const float (&keys)[kTile][kHeadDim],
                     const float *weights, int64_t heads, float *scores) {
  alignas(64) float transposed[kHeadDim][kTile];
  for (int d = 0; d < kHeadDim; ++d)
    for (int token = 0; token < kTile; ++token)
      transposed[d][token] = keys[token][d];

  __m512 total = _mm512_setzero_ps();
  for (int64_t h = 0; h < heads; ++h) {
    const float *q = query + h * kHeadDim;
    __m512 partial[kTile];
    for (int lane = 0; lane < kTile; ++lane) {
      __m512 even = _mm512_setzero_ps();
      __m512 odd = _mm512_setzero_ps();
      for (int d = lane; d < kHeadDim; d += 2 * kTile) {
        even = _mm512_fmadd_ps(_mm512_set1_ps(q[d]),
                               _mm512_load_ps(transposed[d]), even);
        odd = _mm512_fmadd_ps(_mm512_set1_ps(q[d + kTile]),
                              _mm512_load_ps(transposed[d + kTile]), odd);
      }
      partial[lane] = _mm512_add_ps(even, odd);
    }
    for (int half = kTile / 2; half > 0; half /= 2)
      for (int lane = 0; lane < half; ++lane)
        partial[lane] = _mm512_add_ps(partial[lane + half], partial[lane]);
    const __m512 relu = _mm512_max_ps(_mm512_setzero_ps(), partial[0]);
    total = _mm512_fmadd_ps(_mm512_set1_ps(weights[h]), relu, total);
  }
  _mm512_storeu_ps(scores, total);
}
#endif

template <bool FP4> using ScaleType = std::conditional_t<FP4, uint8_t, float>;

template <bool FP4>
void check_inputs(const at::Tensor &query, const at::Tensor &weights,
                  const at::Tensor &keys, const at::Tensor &scales,
                  const at::Tensor &pages, const at::Tensor &values,
                  int threads, bool batched) {
  constexpr int groups = FP4 ? 4 : 8;
  for (const auto *t : {&query, &weights, &keys, &scales, &pages, &values})
    TORCH_CHECK(t->device().is_cpu(), "C4 CPU indexer requires CPU inputs");
  TORCH_CHECK(query.dim() == (batched ? 3 : 2) && query.size(-1) == kHeadDim &&
                  query.size(-2) > 0 && query.is_contiguous(),
              "invalid C4 query");
  TORCH_CHECK(weights.sizes() == query.sizes().slice(0, query.dim() - 1) &&
                  weights.is_contiguous(),
              "invalid weights");
  TORCH_CHECK(keys.dim() == 5 && keys.size(2) == kTile &&
                  keys.size(3) == groups && keys.size(4) == kTile &&
                  keys.stride(4) == 1,
              "invalid packed C4 keys");
  TORCH_CHECK(scales.dim() == 4 &&
                  scales.sizes().slice(0, 3) == keys.sizes().slice(0, 3) &&
                  scales.size(3) == (FP4 ? 4 : 1),
              "invalid C4 scales");
  TORCH_CHECK(values.numel() == (FP4 ? 16 : 256) && values.is_contiguous(),
              "invalid dequantization table");

  TORCH_CHECK(threads >= 1, "C4 CPU indexer needs at least one thread");
  TORCH_CHECK(keys.size(1) > 0 && pages.dim() == (batched ? 2 : 1),
              "invalid C4 page table");
#ifdef SGLANG_BUILD_C4_AMX
  TORCH_CHECK(query.size(-2) == 32 || query.size(-2) == 64,
              "C4 AMX needs 32 or 64 heads");
  const auto &reason = c4_amx::unavailable_reason();
  if (!reason.empty())
    throw c4_amx::Unavailable(reason);
#endif
}

void check_pages(const at::TensorAccessor<int32_t, 1> &table, int64_t length,
                 int64_t page_size, int64_t num_pages) {
  TORCH_CHECK(length >= 0 && length <= page_size * table.size(0),
              "C4 length exceeds its page table");
  for (int64_t p = 0; p < (length + page_size - 1) / page_size; ++p)
    TORCH_CHECK(table[p] >= 0 && table[p] < num_pages, "C4 page out of bounds");
}

template <bool FP4, class Keys, class Scales, class Pages>
void score_tiles(const float *q, const float *w, const Keys &k, const Scales &s,
                 const Pages &table, int64_t length, int64_t heads,
                 const float *lut, float *scores, int64_t begin, int64_t end,
                 const int32_t *dirty_pairs = nullptr,
                 int32_t dirty_count = 0) {
  constexpr int groups = FP4 ? 4 : 8;
  const int64_t page_size = k.size(1) * kTile;
  auto score = weighted_score;
  int stride = 1;
#ifdef SGLANG_INDEXER_AVX512
  if (__builtin_cpu_supports("avx512f")) {
    score = weighted_score_avx512;
    // The transpose pays off when many heads reuse each full tile.
    if (heads >= 32)
      stride = kTile;
  }
#endif
  auto decode = [&](int64_t i, float *key) {
    const int page = table[i / page_size];
    const int slot = i % page_size;
    const auto row = k[page][slot / kTile][slot % kTile];
    const auto sf = s[page][slot / kTile][slot % kTile];
    for (int g = 0; g < groups; ++g) {
      const auto *bytes = row[g].data();
      if constexpr (FP4) {
        const uint32_t bits = uint32_t(sf[g]) << 23;
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        for (int j = 0; j < kTile; ++j) {
          key[32 * g + 2 * j] = lut[bytes[j] & 15] * scale;
          key[32 * g + 2 * j + 1] = lut[bytes[j] >> 4] * scale;
        }
      } else {
        for (int j = 0; j < kTile; ++j)
          key[kTile * g + j] = lut[bytes[j]];
      }
    }
    if constexpr (!FP4)
      return sf[0];
    else
      return 1.0f;
  };
#ifdef SGLANG_INDEXER_AVX512
  const bool contig_tile = k.stride(2) == (FP4 ? 64 : 128);
  const int64_t end_pos = std::min<int64_t>(end * kTile, length);
#endif
  for (int64_t start = begin * kTile; start < end * kTile && start < length;
       start += stride) {
    const int64_t span_end = std::min(start + stride, length);
    const bool span_has_dirty = dirty_count > 0 && span_end > dirty_pairs[0] &&
                                start <= dirty_pairs[2 * (dirty_count - 1)];
#ifdef SGLANG_INDEXER_AVX512
    if (stride == kTile) {
      const int64_t pf_pos = start + 2 * kTile;
      if (pf_pos < end_pos) {
        const int pf_page = table[pf_pos / page_size];
        const int pf_tile_in_page = (pf_pos % page_size) / kTile;
        const auto pf_k = k[pf_page][pf_tile_in_page];
        const auto pf_s = s[pf_page][pf_tile_in_page];
        _mm_prefetch(reinterpret_cast<const char *>(pf_s[0].data()),
                     _MM_HINT_T0);
        if (contig_tile) {
          const char *base = reinterpret_cast<const char *>(pf_k[0][0].data());
          for (int off = 0; off < (FP4 ? 1024 : 2048); off += 64)
            _mm_prefetch(base + off, _MM_HINT_T1);
        } else {
          for (int g = 0; g < groups; ++g)
            for (int t = 0; t < kTile; t += 4)
              _mm_prefetch(reinterpret_cast<const char *>(pf_k[t][g].data()),
                           _MM_HINT_T1);
        }
      }
    }
    if (stride == kTile && length - start >= kTile) {
      alignas(64) float tile[kTile][kHeadDim];
      float factors[kTile];
      bool dirty_mask[kTile]{};
      for (int t = 0; t < kTile; ++t) {
        if (span_has_dirty &&
            is_dirty_pos(start + t, dirty_pairs, dirty_count)) {
          std::memset(tile[t], 0, sizeof(tile[t]));
          factors[t] = 0.0f;
          dirty_mask[t] = true;
        } else {
          factors[t] = decode(start + t, tile[t]);
        }
      }
      weighted_tile_avx512(q, tile, w, heads, scores + start);
      if constexpr (!FP4) {
        for (int t = 0; t < kTile; ++t)
          scores[start + t] = dirty_mask[t]
                                  ? -std::numeric_limits<float>::infinity()
                                  : scores[start + t] * factors[t];
      } else if (span_has_dirty) {
        for (int t = 0; t < kTile; ++t)
          if (dirty_mask[t])
            scores[start + t] = -std::numeric_limits<float>::infinity();
      }
      continue;
    }
#endif
    alignas(64) float key[kHeadDim];
    for (int64_t i = start; i < span_end; ++i) {
      if (span_has_dirty && is_dirty_pos(i, dirty_pairs, dirty_count)) {
        scores[i] = -std::numeric_limits<float>::infinity();
        continue;
      }
      const float factor = decode(i, key);
      scores[i] = score(q, key, w, heads);
      if constexpr (!FP4)
        scores[i] *= factor;
    }
  }
}

// GPU model workers set ATen intra-op parallelism to one. Give only the
// indexer its own team, with enough work per thread to amortize dispatch.
int team_size(int num_threads, int64_t slots) {
  return std::min<int64_t>(num_threads,
                           std::max<int64_t>(1, (slots + 255) / 256));
}

template <bool FP4>
at::Tensor paged_scores(const at::Tensor &query, const at::Tensor &weights,
                        const at::Tensor &keys, const at::Tensor &scales,
                        const at::Tensor &pages, int64_t length,
                        const at::Tensor &values, int num_threads,
                        const std::optional<at::Tensor> &out) {

  using Scale = ScaleType<FP4>;
  check_inputs<FP4>(query, weights, keys, scales, pages, values, num_threads,
                    false);
  const auto table = pages.accessor<int32_t, 1>();
  check_pages(table, length, keys.size(1) * kTile, keys.size(0));
  const auto k = keys.accessor<uint8_t, 5>();
  const auto s = scales.accessor<Scale, 4>();
  const auto *lut = values.const_data_ptr<float>();
  const auto *q = query.const_data_ptr<float>();
  const auto *w = weights.const_data_ptr<float>();
  const auto heads = query.size(0);
  if (out.has_value())
    TORCH_CHECK(out->device().is_cpu() && out->scalar_type() == at::kFloat &&
                    out->dim() == 1 && out->numel() == length &&
                    out->is_contiguous(),
                "C4 logits output must be a contiguous CPU float32 vector of "
                "the scoring length");
  auto logits = out.has_value() ? *out : at::empty({length}, query.options());
  auto *scores = logits.data_ptr<float>();

  const int workers = team_size(num_threads, length);
#ifdef SGLANG_BUILD_C4_AMX
#ifdef SGLANG_INDEXER_AMX
  if (length)
    c4_amx::run<FP4>(q, w, k, s, table, length, heads, lut, workers, scores);
#endif
#else
  const auto tiles = (length + kTile - 1) / kTile;
#pragma omp parallel num_threads(workers) if (workers > 1)
  {
    const int rank = omp_get_thread_num(), team = omp_get_num_threads();
    score_tiles<FP4>(q, w, k, s, table, length, heads, lut, scores,
                     tiles * rank / team, tiles * (rank + 1) / team);
  }
#endif
  return logits;
}

void check_result(const at::Tensor &out, int dim) {
  TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == at::kInt &&
                  out.dim() == dim && out.is_contiguous() && out.size(-1) > 0,
              "C4 TopK requires contiguous CPU int32 output");
}

void aten_topk(const at::Tensor &scores, const at::Tensor &out) {
  auto top = at::topk(scores, out.numel(), -1, true, false);
  out.copy_(std::get<1>(top));
}

// Return whether the vector path was used. Keep the input intact for the
// portable ATen path on machines without the necessary instructions.
bool select_topk(const at::Tensor &scores, const at::Tensor &out) {
  check_result(out, 1);
  TORCH_CHECK(
      scores.device().is_cpu() && scores.dim() == 1 && scores.is_contiguous() &&
          scores.scalar_type() == at::kFloat && scores.numel() >= out.numel() &&
          scores.numel() <= std::numeric_limits<int32_t>::max(),
      "invalid C4 TopK scores");
  if (c4_topk::supported() &&
      c4_topk::select(scores.const_data_ptr<float>(), scores.numel(),
                      out.numel(), c4_topk::workspace(scores.numel()),
                      out.data_ptr<int32_t>()))
    return true;
  aten_topk(scores, out);
  return false;
}

using Row = std::pair<int64_t, int64_t>; // (logical row, valid slots)
using Clock = std::chrono::steady_clock;

// Pack only the ready rows into one work list. The query, page table and
// pinned output stay in original request order, even when rows are skipped.
template <bool FP4>
std::pair<int64_t, int64_t>
batch_topk(const at::Tensor &query, const at::Tensor &weights,
           const at::Tensor &keys, const at::Tensor &scales,
           const at::Tensor &pages, const std::vector<Row> &rows,
           const at::Tensor &values, int num_threads, const at::Tensor &out,
           bool simd, bool profile) {
  using Scale = ScaleType<FP4>;
  check_inputs<FP4>(query, weights, keys, scales, pages, values, num_threads,
                    true);
  check_result(out, 2);
  const auto table = pages.accessor<int32_t, 2>();
  const auto heads = query.size(1), topk = out.size(1);
  const int64_t count = rows.size();
  std::vector<int64_t> offsets(count + 1, 0);
  int64_t previous = -1;
  for (int64_t i = 0; i < count; ++i) {
    const auto [row, length] = rows[i];
    TORCH_CHECK(row > previous && row < query.size(0) && row < table.size(0) &&
                    row < out.size(0),
                "C4 batch rows must be increasing and in bounds");
    TORCH_CHECK(length > topk && length <= std::numeric_limits<int32_t>::max(),
                "C4 batch requires valid scored lengths greater than K");
    check_pages(table[row], length, keys.size(1) * kTile, keys.size(0));
    previous = row;
    offsets[i + 1] = offsets[i] + (length + kTile - 1) / kTile;
  }
  if (!count)
    return {0, 0};
  const auto k = keys.accessor<uint8_t, 5>();
  const auto s = scales.accessor<Scale, 4>();
  const auto *lut = values.const_data_ptr<float>();
  const auto *q = query.const_data_ptr<float>();
  const auto *w = weights.const_data_ptr<float>();

  auto *indices = out.data_ptr<int32_t>();
  const auto tiles = offsets.back(), slots = tiles * kTile;
  const int workers = team_size(num_threads, slots);
  auto logits = at::empty({slots}, query.options());
  float *scores = logits.data_ptr<float>();
  simd = simd && c4_topk::supported();
  float *scratch = simd ? c4_topk::workspace(slots) : nullptr;
  std::vector<uint8_t> selected(count, 0);
  Clock::time_point start_select;
#ifdef SGLANG_INDEXER_AMX
  static thread_local std::vector<c4_amx::PackedQuery> packed_rows;
  if (packed_rows.size() < rows.size())
    packed_rows.resize(count);
  auto *packed = packed_rows.data();
  std::string failure;
#endif
#pragma omp parallel num_threads(workers) if (workers > 1)
  {
#ifdef SGLANG_INDEXER_AMX
    const bool allowed = c4_amx::check_worker(failure);
#pragma omp for schedule(static)
    for (int64_t i = 0; i < count; ++i)
      if (allowed)
        c4_amx::pack_query(packed[i], q + rows[i].first * heads * kHeadDim,
                           heads, lut, FP4);
    // The pack barrier publishes both packed queries and all worker probes.
    const bool ready = failure.empty();
#else
    const bool ready = true;
#endif
    if (ready) {
      // Equal tile ranges balance ragged requests and keep consecutive
      // pages on the same worker. No nested parallel region per row.
      const int rank = omp_get_thread_num(), team = omp_get_num_threads();
      const auto begin = tiles * rank / team, end = tiles * (rank + 1) / team;
      int64_t i = std::upper_bound(offsets.begin(), offsets.end(), begin) -
                  offsets.begin() - 1;
      for (; i < count && offsets[i] < end; ++i) {
        const auto [row, length] = rows[i];
        const auto first = std::max(begin, offsets[i]) - offsets[i];
        const auto last = std::min(end, offsets[i + 1]) - offsets[i];
        auto *dst = scores + offsets[i] * kTile;
#ifdef SGLANG_INDEXER_AMX
        c4_amx::worker<FP4>(packed[i], w + row * heads, k, s, table[row],
                            length, heads, lut, dst, first, last);
#else
        score_tiles<FP4>(q + row * heads * kHeadDim, w + row * heads, k, s,
                         table[row], length, heads, lut, dst, first, last);
#endif
      }
    }
#pragma omp barrier
    if (profile) {
#pragma omp single
      {
        start_select = Clock::now();
      }
    }
    if (ready && simd) {
#pragma omp for schedule(static) nowait
      for (int64_t i = 0; i < count; ++i) {
        const auto [row, length] = rows[i];
        const auto offset = offsets[i] * kTile;
        selected[i] = c4_topk::select(scores + offset, length, topk,
                                      scratch + offset, indices + row * topk);
      }
    }
  }
#ifdef SGLANG_INDEXER_AMX
  if (!failure.empty())
    throw c4_amx::Unavailable(failure);
#endif
  // Run ATen outside OpenMP so its errors propagate normally. This is
  // also the batch-only control when the vector selector is disabled.
  int64_t hits = 0;
  for (int64_t i = 0; i < count; ++i) {
    if (selected[i])
      ++hits;
    else
      aten_topk(logits.narrow(0, offsets[i] * kTile, rows[i].second),
                out[rows[i].first]);
  }
  const auto elapsed =
      profile ? std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - start_select)
                    .count()
              : 0;
  return {hits, elapsed};
}

// Only mailbox FP8 AMX batches opt in. Keep the standalone CPU operators
// and the general (FP4, pinned or shared dirty slots) path unchanged.
struct Fp8Options {
  bool short_lut = false;
  bool pipeline = false;
  bool fused_query = false;
};

struct WeightRows {
  const void *src;
  at::ScalarType dtype;
  float scale;
  int heads;
  float *dst;

  void unpack(int64_t row) const {
    const auto offset = row * heads;
    float *out = dst + offset;
    if (dtype == at::kFloat) {
      const auto *p = static_cast<const float *>(src) + offset;
      for (int h = 0; h < heads; ++h)
        out[h] = p[h] * scale;
    } else if (dtype == at::kBFloat16) {
      const auto *p = static_cast<const uint16_t *>(src) + offset;
      for (int h = 0; h < heads; ++h)
        out[h] = c4_mailbox::bf16_bits_to_f32(p[h]) * scale;
    } else {
      const auto *p = static_cast<const at::Half *>(src) + offset;
      for (int h = 0; h < heads; ++h)
        out[h] = static_cast<float>(p[h]) * scale;
    }
  }
};

struct Fp8Batch {
  Fp8Options options;
  const uint8_t *query = nullptr;
  WeightRows weights{};
  std::function<void()> materialize;
};

struct HistRunMetrics {
  double score_ms = 0.0;
  double select_ms = 0.0;
  bool used_amx = false;
  bool short_lut = false;
  bool pipelined = false;
  bool fused_query = false;
  int64_t avx512_topk_rows = 0;
  int64_t batch_rows = 0;
  int64_t batch_calls = 0;
};

template <bool FP4>
HistRunMetrics hist_topk_raw(
    const float *q_all, const float *w_all, const at::Tensor &keys,
    const at::Tensor &scales, const at::Tensor &pages,
    const int32_t *dirty_meta_base, int64_t dirty_stride, int64_t local_rows,
    int64_t heads, int64_t topk, const float *lut, int num_threads,
    bool try_amx, bool use_simd, bool use_batch, int32_t num_init_tokens,
    int32_t num_local_tokens, bool profile, bool &amx_disabled_sticky,
    int32_t *out_indices, float *out_scores, std::vector<float> &logits_scratch,
    const AffinityPlan *affinity = nullptr, const Fp8Batch *fp8 = nullptr) {
  using Scale = ScaleType<FP4>;
  HistRunMetrics metrics{};
  const auto table = pages.accessor<int32_t, 2>();
  const auto k = keys.accessor<uint8_t, 5>();
  const auto s = scales.accessor<Scale, 4>();
  const int64_t page_size = keys.size(1) * kTile;
  const int64_t num_pages = keys.size(0);
  const bool simd = use_simd && c4_topk::supported();
  const bool no_pin_masks = (num_init_tokens <= 0 && num_local_tokens <= 0);

  bool allow_amx = false;
#ifdef SGLANG_BUILD_C4_AMX
#ifdef SGLANG_INDEXER_AMX
  if (try_amx && !amx_disabled_sticky && (heads == 32 || heads == 64) &&
      c4_amx::unavailable_reason().empty()) {
    allow_amx = true;
  }
#endif
#endif
  (void)try_amx;
  (void)amx_disabled_sticky;

  std::vector<Row> fast_batch;
  std::vector<int64_t> general_rows;
  fast_batch.reserve(local_rows);
  general_rows.reserve(local_rows);

  for (int64_t lr = 0; lr < local_rows; ++lr) {
    const int32_t *meta = dirty_meta_base + lr * dirty_stride;
    const int32_t length = meta[0];
    const int32_t dcount = meta[1];
    const int32_t tail_only = meta[2];
    TORCH_CHECK(!meta[3] || (dcount == 1 && topk >= 2 && length > topk),
                "invalid compact C4 history metadata");
    int32_t *row_idx = out_indices + lr * topk;
    if (length <= topk) {
      for (int64_t j = 0; j < length; ++j)
        row_idx[j] = static_cast<int32_t>(j);
      for (int64_t j = length; j < topk; ++j)
        row_idx[j] = -1;
      continue;
    }
    check_pages(table[lr], length, page_size, num_pages);
    if (use_batch && no_pin_masks && (dcount == 0 || tail_only == 1)) {
      const int64_t clean_len = tail_only ? (length - 1) : length;
      fast_batch.emplace_back(lr, clean_len);
    } else {
      general_rows.push_back(lr);
    }
  }

  // When any row needs the general path, materialize the entire original
  // input once. Also do this if an AMX worker fails after the plan was built.
  const bool fuse = fp8 && fp8->options.fused_query && allow_amx &&
                    general_rows.empty() && !fast_batch.empty();
  if (fp8 && fp8->options.fused_query && !fuse)
    fp8->materialize();

  // If only 1 fast row exists without batch need, still fine to run through
  // fast_batch when use_batch is enabled (avoids extra branches).
  if (!fast_batch.empty()) {
    const int64_t count = static_cast<int64_t>(fast_batch.size());
    std::vector<int64_t> offsets(count + 1, 0);
    for (int64_t i = 0; i < count; ++i)
      offsets[i + 1] = offsets[i] + (fast_batch[i].second + kTile - 1) / kTile;
    const int64_t tiles = offsets.back();
    const int64_t slots = tiles * kTile;
    if (static_cast<int64_t>(logits_scratch.size()) < slots)
      logits_scratch.resize(slots);
    float *scores = logits_scratch.data();
    float *scratch = simd ? c4_topk::workspace(slots) : nullptr;
    std::vector<uint8_t> selected(count, 0);
    const int workers = team_size(num_threads, slots);

    auto run_batch_scoring = [&](bool with_amx) -> bool {
      Clock::time_point t_score_start, t_select_start;
      if (profile)
        t_score_start = Clock::now();
#ifdef SGLANG_INDEXER_AMX
      static thread_local std::vector<c4_amx::PackedQuery> packed_rows;
      if (with_amx && static_cast<int64_t>(packed_rows.size()) < count)
        packed_rows.resize(count);
      auto *packed = with_amx ? packed_rows.data() : nullptr;
      const bool use_short = with_amx && fp8 && fp8->options.short_lut;
      const bool pipeline = with_amx && fp8 && fp8->options.pipeline &&
                            k.stride(2) == 128 && k.stride(3) == 16 &&
                            k.stride(4) == 1;
      std::string failure;
#endif
#pragma omp parallel num_threads(workers) if (workers > 1)
      {
        apply_thread_affinity(affinity, omp_get_thread_num());
#ifdef SGLANG_INDEXER_AMX
        bool worker_ok = true;
        if (with_amx) {
          worker_ok = c4_amx::check_worker(failure);
#pragma omp for schedule(static)
          for (int64_t i = 0; i < count; ++i) {
            if (!worker_ok)
              continue;
            const auto row = fast_batch[i].first;
            if (fuse) {
              const auto *src = fp8->query + row * heads * kHeadDim;
              fp8->weights.unpack(row);
              if (use_short)
                c4_amx::pack_fp8_query<true>(packed[i], src, heads, lut);
              else
                c4_amx::pack_fp8_query<false>(packed[i], src, heads, lut);
            } else {
              c4_amx::pack_query(packed[i], q_all + row * heads * kHeadDim,
                                 heads, lut, FP4);
            }
          }
        }
        const bool ready = !with_amx || failure.empty();
#else
        const bool ready = true;
#endif
        if (ready) {
          const int rank = omp_get_thread_num(), team = omp_get_num_threads();
          const auto begin = tiles * rank / team;
          const auto end = tiles * (rank + 1) / team;
          int64_t i = std::upper_bound(offsets.begin(), offsets.end(), begin) -
                      offsets.begin() - 1;
#ifdef SGLANG_INDEXER_AMX
          if (pipeline)
            c4_amx::begin_tiles();
#endif
          for (; i < count && offsets[i] < end; ++i) {
            const auto [row, clean_len] = fast_batch[i];
            const auto first = std::max(begin, offsets[i]) - offsets[i];
            const auto last = std::min(end, offsets[i + 1]) - offsets[i];
            float *dst = scores + offsets[i] * kTile;
#ifdef SGLANG_INDEXER_AMX
            if (with_amx) {
              const auto *w = w_all + row * heads;
              if constexpr (FP4) {
                c4_amx::worker<true>(packed[i], w, k, s, table[row], clean_len,
                                     heads, lut, dst, first, last);
              } else {
                // Choose the specialization outside the inner tile loop.
                auto run = [&](auto small, auto overlap) {
                  c4_amx::worker<false, decltype(small)::value,
                                 decltype(overlap)::value>(
                      packed[i], w, k, s, table[row], clean_len, heads, lut,
                      dst, first, last);
                };
                if (pipeline) {
                  if (use_short)
                    run(std::true_type{}, std::true_type{});
                  else
                    run(std::false_type{}, std::true_type{});
                } else if (use_short) {
                  run(std::true_type{}, std::false_type{});
                } else {
                  run(std::false_type{}, std::false_type{});
                }
              }
            } else
#endif
            {
              score_tiles<FP4>(q_all + row * heads * kHeadDim,
                               w_all + row * heads, k, s, table[row], clean_len,
                               heads, lut, dst, first, last);
            }
          }
#ifdef SGLANG_INDEXER_AMX
          if (pipeline)
            c4_amx::end_tiles();
#endif
        }
#pragma omp barrier
        if (profile) {
#pragma omp single
          {
            t_select_start = Clock::now();
          }
        }
        if (ready) {
#pragma omp for schedule(static) nowait
          for (int64_t i = 0; i < count; ++i) {
            const auto [row, clean_len] = fast_batch[i];
            const auto offset = offsets[i] * kTile;
            const int32_t *rmeta = dirty_meta_base + row * dirty_stride;
            const bool need_scores = rmeta[1] > 0;
            const bool compact = rmeta[3] == 1;
            int32_t *dst_idx = out_indices + row * topk;
            float *dst_val = need_scores ? (out_scores + row * topk) : nullptr;
            if (clean_len == topk) {
              for (int64_t j = 0; j < topk; ++j) {
                dst_idx[j] = static_cast<int32_t>(j);
                if (dst_val && !compact)
                  dst_val[j] = scores[offset + j];
              }
              if (compact && dst_val)
                c4_mailbox::compact_worst_from_src(dst_idx, scores + offset,
                                                   dst_val, topk);
              selected[i] = 2;
            } else if (simd) {
              selected[i] =
                  c4_topk::select(scores + offset, clean_len, topk,
                                  scratch + offset, dst_idx, dst_val, compact)
                      ? 1
                      : 0;
            }
          }
        }
      }
#ifdef SGLANG_INDEXER_AMX
      if (with_amx && !failure.empty())
        return false;
      metrics.short_lut = use_short;
      metrics.pipelined = pipeline;
      metrics.fused_query = with_amx && fuse;
#endif
      for (int64_t i = 0; i < count; ++i) {
        if (selected[i] == 1) {
          metrics.avx512_topk_rows += 1;
        } else if (selected[i] == 0) {
          const auto [row, clean_len] = fast_batch[i];
          const int32_t *rmeta = dirty_meta_base + row * dirty_stride;
          float *dst_val = (rmeta[1] > 0) ? (out_scores + row * topk) : nullptr;
          c4_mailbox::portable_topk_with_scores(
              scores + offsets[i] * kTile, clean_len, topk,
              out_indices + row * topk, dst_val, rmeta[3] == 1);
        }
      }
      if (profile) {
        const auto t_end = Clock::now();
        metrics.score_ms += std::chrono::duration<double, std::milli>(
                                t_select_start - t_score_start)
                                .count();
        metrics.select_ms +=
            std::chrono::duration<double, std::milli>(t_end - t_select_start)
                .count();
      }
      metrics.batch_calls += 1;
      metrics.batch_rows += count;
      if (with_amx)
        metrics.used_amx = true;
      return true;
    };

    if (allow_amx) {
      if (!run_batch_scoring(true)) {
        amx_disabled_sticky = true;
        allow_amx = false;
        if (fuse)
          fp8->materialize();
        std::fill(selected.begin(), selected.end(), 0);
        run_batch_scoring(false);
      }
    } else {
      run_batch_scoring(false);
    }
  }

  // General per-row path: unbatched mode, pin masks, or interior shared-page
  // dirty slots.
  std::vector<float> clean_scores;
  std::vector<int32_t> clean_pos;
  for (int64_t lr : general_rows) {
    const int32_t *meta = dirty_meta_base + lr * dirty_stride;
    const int32_t length = meta[0];
    const int32_t dcount = meta[1];
    const bool use_tail_trunc = no_pin_masks && (meta[2] == 1);
    const int64_t eval_len = use_tail_trunc ? (length - 1) : length;
    const int32_t *dpairs = (use_tail_trunc || dcount == 0)
                                ? nullptr
                                : (meta + c4_mailbox::kDirtyHeaderInts);
    const int32_t eff_dcount = use_tail_trunc ? 0 : dcount;

    if (static_cast<int64_t>(logits_scratch.size()) < eval_len)
      logits_scratch.resize(eval_len);
    float *scores = logits_scratch.data();
    const int workers = team_size(num_threads, eval_len);
    const float *q_row = q_all + lr * heads * kHeadDim;
    const float *w_row = w_all + lr * heads;

    Clock::time_point t0;
    if (profile)
      t0 = Clock::now();
    bool row_scored = false;
#ifdef SGLANG_BUILD_C4_AMX
#ifdef SGLANG_INDEXER_AMX
    if (allow_amx) {
      try {
        c4_amx::run_with_pin<FP4>(
            q_row, w_row, k, s, table[lr], eval_len, heads, lut, workers,
            scores, dpairs, eff_dcount,
            [affinity](int r) { apply_thread_affinity(affinity, r); });
        row_scored = true;
        metrics.used_amx = true;
      } catch (const c4_amx::Unavailable &) {
        amx_disabled_sticky = true;
        allow_amx = false;
      }
    }
#endif
#endif
    if (!row_scored) {
      const int64_t tiles = (eval_len + kTile - 1) / kTile;
#pragma omp parallel num_threads(workers) if (workers > 1)
      {
        const int rank = omp_get_thread_num(), team = omp_get_num_threads();
        apply_thread_affinity(affinity, rank);
        score_tiles<FP4>(q_row, w_row, k, s, table[lr], eval_len, heads, lut,
                         scores, tiles * rank / team, tiles * (rank + 1) / team,
                         dpairs, eff_dcount);
      }
    }
    if (profile) {
      metrics.score_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      t0 = Clock::now();
    }

    if (num_init_tokens > 0) {
      const int64_t lim = std::min<int64_t>(eval_len, num_init_tokens);
      for (int64_t p = 0; p < lim; ++p)
        if (!is_dirty_pos(p, dpairs, eff_dcount))
          scores[p] = std::numeric_limits<float>::infinity();
    }
    if (num_local_tokens > 0) {
      const int64_t start_p = std::max<int64_t>(0, length - num_local_tokens);
      for (int64_t p = start_p; p < eval_len; ++p)
        if (!is_dirty_pos(p, dpairs, eff_dcount))
          scores[p] = std::numeric_limits<float>::infinity();
    }

    int32_t *dst_idx = out_indices + lr * topk;
    float *dst_val = (dcount > 0) ? (out_scores + lr * topk) : nullptr;
    const bool compact = meta[3] == 1;
    if (eff_dcount == 0) {
      if (eval_len <= topk) {
        for (int64_t j = 0; j < eval_len; ++j) {
          dst_idx[j] = static_cast<int32_t>(j);
          if (dst_val && !compact)
            dst_val[j] = scores[j];
        }
        for (int64_t j = eval_len; j < topk; ++j) {
          dst_idx[j] = -1;
          if (dst_val && !compact)
            dst_val[j] = -std::numeric_limits<float>::infinity();
        }
        if (compact && dst_val) {
          if (eval_len == topk) {
            c4_mailbox::compact_worst_from_src(dst_idx, scores, dst_val, topk);
          } else {
            dst_val[0] = -std::numeric_limits<float>::infinity();
            dst_val[1] = static_cast<float>(eval_len);
          }
        }
      } else if (simd && c4_topk::select(scores, eval_len, topk,
                                         c4_topk::workspace(eval_len), dst_idx,
                                         dst_val, compact)) {
        metrics.avx512_topk_rows += 1;
      } else {
        c4_mailbox::portable_topk_with_scores(scores, eval_len, topk, dst_idx,
                                              dst_val, compact);
      }
    } else {
      const int64_t clean_len = eval_len - eff_dcount;
      clean_scores.resize(clean_len);
      clean_pos.resize(clean_len);
      int32_t di = 0;
      int64_t ci = 0;
      for (int64_t p = 0; p < eval_len; ++p) {
        if (di < eff_dcount && dpairs[2 * di] == p) {
          ++di;
          continue;
        }
        clean_scores[ci] = scores[p];
        clean_pos[ci] = static_cast<int32_t>(p);
        ++ci;
      }
      if (ci <= topk) {
        for (int64_t j = 0; j < ci; ++j) {
          dst_idx[j] = clean_pos[j];
          if (dst_val && !compact)
            dst_val[j] = clean_scores[j];
        }
        for (int64_t j = ci; j < topk; ++j) {
          dst_idx[j] = -1;
          if (dst_val && !compact)
            dst_val[j] = -std::numeric_limits<float>::infinity();
        }
        if (compact && dst_val) {
          if (ci == topk) {
            c4_mailbox::compact_worst_from_src(dst_idx, clean_scores.data(),
                                               dst_val, topk);
          } else {
            dst_val[0] = -std::numeric_limits<float>::infinity();
            dst_val[1] = static_cast<float>(ci);
          }
        }
      } else {
        if (simd && c4_topk::select(clean_scores.data(), ci, topk,
                                    c4_topk::workspace(ci), dst_idx, dst_val,
                                    compact)) {
          metrics.avx512_topk_rows += 1;
        } else {
          c4_mailbox::portable_topk_with_scores(clean_scores.data(), ci, topk,
                                                dst_idx, dst_val, compact);
        }
        for (int64_t j = 0; j < topk; ++j)
          dst_idx[j] = clean_pos[dst_idx[j]];
      }
    }
    if (profile) {
      metrics.select_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
  }
  return metrics;
}

template <bool FP4>
void hist_topk_tensors(const at::Tensor &query, const at::Tensor &weights,
                       const at::Tensor &keys, const at::Tensor &scales,
                       const at::Tensor &pages, const at::Tensor &dirty_meta,
                       const at::Tensor &values, int num_threads,
                       const at::Tensor &out_indices,
                       const at::Tensor &out_scores, bool use_amx,
                       bool use_simd, bool use_batch, int num_init_tokens,
                       int num_local_tokens) {
  check_inputs<FP4>(query, weights, keys, scales, pages, values, num_threads,
                    true);
  check_result(out_indices, 2);
  TORCH_CHECK(out_scores.device().is_cpu() &&
                  out_scores.scalar_type() == at::kFloat &&
                  out_scores.sizes() == out_indices.sizes() &&
                  out_scores.is_contiguous(),
              "invalid C4 out_scores tensor");
  TORCH_CHECK(
      dirty_meta.device().is_cpu() && dirty_meta.scalar_type() == at::kInt &&
          dirty_meta.dim() == 2 && dirty_meta.size(0) == out_indices.size(0) &&
          dirty_meta.size(1) >= c4_mailbox::kDirtyHeaderInts &&
          dirty_meta.is_contiguous(),
      "invalid dirty_meta tensor");
  bool amx_disabled = false;
  std::vector<float> scratch;
  hist_topk_raw<FP4>(
      query.const_data_ptr<float>(), weights.const_data_ptr<float>(), keys,
      scales, pages, dirty_meta.const_data_ptr<int32_t>(), dirty_meta.size(1),
      out_indices.size(0), query.size(1), out_indices.size(1),
      values.const_data_ptr<float>(), num_threads, use_amx, use_simd, use_batch,
      num_init_tokens, num_local_tokens, false, amx_disabled,
      out_indices.data_ptr<int32_t>(), out_scores.data_ptr<float>(), scratch);
}

// CPU reference implementation of the GPU live-slot tail-merge kernel.
template <bool FP4>
void cpu_tail_merge(const at::Tensor &hist_indices,
                    const at::Tensor &hist_scores, const at::Tensor &dirty_meta,
                    const at::Tensor &query, const at::Tensor &weights,
                    const at::Tensor &keys, const at::Tensor &scales,
                    const at::Tensor &values, int num_init_tokens,
                    int num_local_tokens, const at::Tensor &out_indices) {
  using Scale = ScaleType<FP4>;
  constexpr int groups = FP4 ? 4 : 8;
  check_result(hist_indices, 2);
  check_result(out_indices, 2);
  TORCH_CHECK(hist_indices.sizes() == out_indices.sizes() &&
                  hist_scores.sizes() == out_indices.sizes() &&
                  hist_scores.device().is_cpu() &&
                  hist_scores.scalar_type() == at::kFloat &&
                  hist_scores.is_contiguous(),
              "mismatched hist_indices / hist_scores / out_indices");
  TORCH_CHECK(
      dirty_meta.device().is_cpu() && dirty_meta.scalar_type() == at::kInt &&
          dirty_meta.dim() == 2 && dirty_meta.size(0) == out_indices.size(0) &&
          dirty_meta.size(1) >= c4_mailbox::kDirtyHeaderInts &&
          dirty_meta.is_contiguous(),
      "invalid dirty_meta");

  const int64_t local_rows = out_indices.size(0);
  const int64_t topk = out_indices.size(1);
  const int64_t heads = query.size(1);
  const int64_t page_size = keys.size(1) * kTile;
  const auto k = keys.accessor<uint8_t, 5>();
  const auto s = scales.accessor<Scale, 4>();
  const float *lut = values.const_data_ptr<float>();
  const float *q_all = query.const_data_ptr<float>();
  const float *w_all = weights.const_data_ptr<float>();
  const int32_t *meta_base = dirty_meta.const_data_ptr<int32_t>();
  const int64_t stride = dirty_meta.size(1);

  auto score_fn = weighted_score;
#ifdef SGLANG_INDEXER_AVX512
  if (__builtin_cpu_supports("avx512f"))
    score_fn = weighted_score_avx512;
#endif

  std::vector<float> cur_scores(topk);
  for (int64_t lr = 0; lr < local_rows; ++lr) {
    const int32_t *meta = meta_base + lr * stride;
    const int32_t length = meta[0];
    const int32_t dcount = meta[1];
    int32_t *dst = out_indices.data_ptr<int32_t>() + lr * topk;
    if (length <= topk) {
      for (int64_t j = 0; j < length; ++j)
        dst[j] = static_cast<int32_t>(j);
      for (int64_t j = length; j < topk; ++j)
        dst[j] = -1;
      continue;
    }
    std::memcpy(dst, hist_indices.const_data_ptr<int32_t>() + lr * topk,
                topk * sizeof(int32_t));
    if (dcount == 0)
      continue;
    const auto *hist = hist_scores.const_data_ptr<float>() + lr * topk;
    if (!meta[3])
      std::memcpy(cur_scores.data(), hist, topk * sizeof(float));

    const float *q_row = q_all + lr * heads * kHeadDim;
    const float *w_row = w_all + lr * heads;
    for (int32_t d = 0; d < dcount; ++d) {
      const int32_t logical_pos = meta[c4_mailbox::kDirtyHeaderInts + 2 * d];
      const int32_t phys_slot = meta[c4_mailbox::kDirtyHeaderInts + 2 * d + 1];
      float s_live = 0.0f;
      if ((num_init_tokens > 0 && logical_pos < num_init_tokens) ||
          (num_local_tokens > 0 && logical_pos >= length - num_local_tokens)) {
        s_live = std::numeric_limits<float>::infinity();
      } else {
        const int page = phys_slot / page_size;
        const int slot = phys_slot % page_size;
        const auto row = k[page][slot / kTile][slot % kTile];
        const auto sf = s[page][slot / kTile][slot % kTile];
        alignas(64) float key[kHeadDim];
        for (int g = 0; g < groups; ++g) {
          const auto *bytes = row[g].data();
          if constexpr (FP4) {
            const float scale = c4_mailbox::e8m0_to_f32(sf[g]);
            for (int j = 0; j < kTile; ++j) {
              key[32 * g + 2 * j] = lut[bytes[j] & 15] * scale;
              key[32 * g + 2 * j + 1] = lut[bytes[j] >> 4] * scale;
            }
          } else {
            for (int j = 0; j < kTile; ++j)
              key[kTile * g + j] = lut[bytes[j]];
          }
        }
        s_live = score_fn(q_row, key, w_row, heads);
        if constexpr (!FP4)
          s_live *= sf[0];
      }

      if (meta[3]) {
        TORCH_CHECK(topk >= 2 && dcount == 1 && hist[1] >= 0 && hist[1] < topk,
                    "invalid compact Top-K slot");
        const auto slot = static_cast<int64_t>(hist[1]);
        if (c4_mailbox::score_pos_better(s_live, logical_pos, hist[0],
                                         dst[slot]))
          dst[slot] = logical_pos;
        continue;
      }
      int64_t worst = -1;
      for (int64_t j = 0; j < topk; ++j) {
        if (dst[j] < 0) {
          worst = j;
          break;
        }
        if (worst < 0 ||
            c4_mailbox::score_pos_better(cur_scores[worst], dst[worst],
                                         cur_scores[j], dst[j])) {
          worst = j;
        }
      }
      if (dst[worst] < 0 ||
          c4_mailbox::score_pos_better(s_live, logical_pos, cur_scores[worst],
                                       dst[worst])) {
        dst[worst] = logical_pos;
        cur_scores[worst] = s_live;
      }
    }
  }
}

struct C4MailboxPlan {
  struct LayerSlot {
    bool configured = false;
    Fp8Options options;
    int64_t layer_id = 0;
    at::Tensor keys;
    at::Tensor scales;
    at::Tensor values;
    float weight_scale = 1.0f;
    bool split_scales = false;
    at::Tensor in_q;
    at::Tensor in_q_scales;
    at::Tensor in_weights;
    at::Tensor out_indices;
    at::Tensor out_scores;
  };

  C4MailboxPlan(int num_layers, int local_rows, int topk, int heads,
                int page_size, bool fp4, bool short_lut = false,
                bool pipeline = false, bool fused_query = false)
      : options_{short_lut, pipeline, fused_query}, num_layers_(num_layers),
        local_rows_(local_rows), topk_(topk), heads_(heads),
        page_size_(page_size), fp4_(fp4), layers_(num_layers),
        last_stats_(num_layers) {
    TORCH_CHECK(num_layers >= 1 && local_rows >= 1 && topk >= 1 && heads >= 1 &&
                    page_size >= kTile,
                "invalid C4MailboxPlan dimensions");
  }

  void bind_control(const at::Tensor &step_ctrl, const at::Tensor &mailbox_sync,
                    const at::Tensor &dirty_meta) {
    TORCH_CHECK(step_ctrl.device().is_cpu() && step_ctrl.is_contiguous() &&
                    step_ctrl.element_size() == 8 &&
                    step_ctrl.numel() >= c4_mailbox::kStepCtrlQwords,
                "invalid step_ctrl tensor");
    TORCH_CHECK(
        mailbox_sync.device().is_cpu() && mailbox_sync.is_contiguous() &&
            mailbox_sync.element_size() == 8 && mailbox_sync.dim() == 2 &&
            mailbox_sync.size(0) == num_layers_ &&
            mailbox_sync.size(1) >= c4_mailbox::kMailboxSyncQwords,
        "invalid mailbox_sync tensor");
    TORCH_CHECK(dirty_meta.device().is_cpu() &&
                    dirty_meta.scalar_type() == at::kInt &&
                    dirty_meta.is_contiguous() && dirty_meta.dim() == 2 &&
                    dirty_meta.size(0) == local_rows_ &&
                    dirty_meta.size(1) >= c4_mailbox::kDirtyHeaderInts,
                "invalid dirty_meta tensor");
    std::lock_guard<std::mutex> lk(stats_mu_);
    step_ctrl_ = step_ctrl;
    mailbox_sync_ = mailbox_sync;
    dirty_meta_ = dirty_meta;
    step_ctrl_ptr_ = reinterpret_cast<uint64_t *>(step_ctrl_.data_ptr());
    mailbox_sync_ptr_ = reinterpret_cast<uint64_t *>(mailbox_sync_.data_ptr());
    mailbox_sync_stride_ = mailbox_sync_.size(1);
    dirty_meta_ptr_ = dirty_meta_.const_data_ptr<int32_t>();
    dirty_meta_stride_ = dirty_meta_.size(1);
  }

  void configure_layer(int slot_idx, int64_t layer_id, const at::Tensor &keys,
                       const at::Tensor &scales, const at::Tensor &values,
                       float weight_scale, bool split_scales,
                       const at::Tensor &in_q,
                       const std::optional<at::Tensor> &in_q_scales,
                       const at::Tensor &in_weights,
                       const at::Tensor &out_indices,
                       const at::Tensor &out_scores) {
    TORCH_CHECK(slot_idx >= 0 && slot_idx < num_layers_,
                "slot_idx out of bounds");
    TORCH_CHECK(keys.device().is_cpu() && scales.device().is_cpu() &&
                    values.device().is_cpu() && values.is_contiguous(),
                "C4MailboxPlan layer buffers must live on CPU");
    TORCH_CHECK(in_q.device().is_cpu() && in_q.is_contiguous() &&
                    in_q.element_size() == 1 &&
                    in_q.numel() == local_rows_ * heads_ * (fp4_ ? 64 : 128),
                "invalid in_q mailbox tensor");
    if (fp4_) {
      TORCH_CHECK(in_q_scales.has_value() && in_q_scales->defined() &&
                      in_q_scales->device().is_cpu() &&
                      in_q_scales->is_contiguous() &&
                      in_q_scales->element_size() == 1 &&
                      in_q_scales->numel() == local_rows_ * heads_ * 4,
                  "invalid in_q_scales mailbox tensor");
    }
    TORCH_CHECK(in_weights.device().is_cpu() && in_weights.is_contiguous() &&
                    in_weights.numel() == local_rows_ * heads_ &&
                    (in_weights.scalar_type() == at::kFloat ||
                     in_weights.scalar_type() == at::kBFloat16 ||
                     in_weights.scalar_type() == at::kHalf),
                "invalid in_weights mailbox tensor");
    check_result(out_indices, 2);
    TORCH_CHECK(out_indices.size(0) == local_rows_ &&
                    out_indices.size(1) == topk_,
                "out_indices shape mismatch");
    TORCH_CHECK(out_scores.device().is_cpu() &&
                    out_scores.scalar_type() == at::kFloat &&
                    out_scores.is_contiguous() &&
                    out_scores.sizes() == out_indices.sizes(),
                "out_scores shape mismatch");

    std::lock_guard<std::mutex> lk(stats_mu_);
    auto &lay = layers_[slot_idx];
#ifdef SGLANG_INDEXER_AMX
    if (!fp4_) {
      TORCH_CHECK(values.scalar_type() == at::kFloat && values.numel() == 256,
                  "expected the 256-entry FP8 value table");
      lay.options = options_;
      lay.options.short_lut =
          options_.short_lut &&
          c4_amx::sign_symmetric(values.const_data_ptr<float>());
    }
#endif
    lay.layer_id = layer_id;
    lay.keys = keys;
    lay.scales = scales;
    lay.values = values;
    lay.weight_scale = weight_scale;
    lay.split_scales = split_scales;
    lay.in_q = in_q;
    if (in_q_scales.has_value())
      lay.in_q_scales = *in_q_scales;
    lay.in_weights = in_weights;
    lay.out_indices = out_indices;
    lay.out_scores = out_scores;
    lay.configured = true;
  }

  std::vector<c4_mailbox::LayerHostStats> stats_snapshot() {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return last_stats_;
  }

  const Fp8Options options_;
  int num_layers_ = 0;
  int local_rows_ = 0;
  int topk_ = 0;
  int heads_ = 0;
  int page_size_ = 0;
  bool fp4_ = false;

  std::mutex stats_mu_;
  at::Tensor step_ctrl_;
  at::Tensor mailbox_sync_;
  at::Tensor dirty_meta_;
  uint64_t *step_ctrl_ptr_ = nullptr;
  uint64_t *mailbox_sync_ptr_ = nullptr;
  int64_t mailbox_sync_stride_ = 0;
  const int32_t *dirty_meta_ptr_ = nullptr;
  int64_t dirty_meta_stride_ = 0;
  std::vector<LayerSlot> layers_;
  std::vector<c4_mailbox::LayerHostStats> last_stats_;
};

pybind11::list
stats_to_pylist(const std::vector<c4_mailbox::LayerHostStats> &snap) {
  pybind11::list out;
  for (const auto &s : snap) {
    pybind11::dict d;
    d["layer"] = s.layer_id;
    d["rows"] = s.rows;
    d["slots"] = s.slots;
    d["q_wait_ms"] = s.q_wait_ms;
    d["k_wait_ms"] = 0.0;
    d["score_ms"] = s.score_ms;
    d["select_ms"] = s.select_ms;
    d["cpu_ms"] = s.cpu_ms;
    d["submit_ns"] = s.submit_ns;
    d["amx"] = s.amx;
    d["short_lut"] = s.short_lut;
    d["pipelined"] = s.pipelined;
    d["fused_query"] = s.fused_query;
    d["avx512_topk_rows"] = s.avx512_topk_rows;
    d["batch_rows"] = s.batch_rows;
    d["batch_calls"] = s.batch_calls;
    d["deferred"] = 0;
    out.append(std::move(d));
  }
  return out;
}

class C4MailboxWorker {
public:
  C4MailboxWorker() {
    init_restore_affinity();
    worker_ = std::thread([this] { worker_loop(); });
  }

  C4MailboxWorker(int num_layers, int local_rows, int topk, int heads,
                  int page_size, bool fp4)
      : default_plan_(std::make_shared<C4MailboxPlan>(
            num_layers, local_rows, topk, heads, page_size, fp4)),
        q_buf_(local_rows * heads * kHeadDim, 0.0f),
        w_buf_(local_rows * heads, 0.0f) {
    init_restore_affinity();
    worker_ = std::thread([this] { worker_loop(); });
  }

  ~C4MailboxWorker() { close(); }

  void set_core_affinity(const std::vector<int> &cores) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cores == pinned_cores_)
      return;
    pinned_cores_ = cores;
    ++affinity_epoch_;
  }

  std::vector<int> pinned_cores() {
    std::lock_guard<std::mutex> lk(mu_);
    return pinned_cores_;
  }

  std::vector<int> observed_cpus() {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<int> out;
    out.reserve(observed_cpus_.size());
    for (int v : observed_cpus_) {
      if (v >= 0)
        out.push_back(v);
    }
    return out;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_)
        return;
      stopped_ = true;
      if (active_ctrl_ptr_)
        __atomic_store_n(&active_ctrl_ptr_[3], uint64_t{1}, __ATOMIC_RELEASE);
      if (default_plan_ && default_plan_->step_ctrl_ptr_) {
        __atomic_store_n(&default_plan_->step_ctrl_ptr_[3], uint64_t{1},
                         __ATOMIC_RELEASE);
      }
    }
    cv_.notify_all();
    done_cv_.notify_all();
    if (worker_.joinable())
      worker_.join();
  }

  void bind_control(const at::Tensor &step_ctrl, const at::Tensor &mailbox_sync,
                    const at::Tensor &dirty_meta) {
    TORCH_CHECK(default_plan_ != nullptr,
                "bind_control requires default-plan C4MailboxWorker");
    default_plan_->bind_control(step_ctrl, mailbox_sync, dirty_meta);
  }

  void configure_layer(int slot_idx, int64_t layer_id, const at::Tensor &keys,
                       const at::Tensor &scales, const at::Tensor &values,
                       float weight_scale, bool split_scales,
                       const at::Tensor &in_q,
                       const std::optional<at::Tensor> &in_q_scales,
                       const at::Tensor &in_weights,
                       const at::Tensor &out_indices,
                       const at::Tensor &out_scores) {
    TORCH_CHECK(default_plan_ != nullptr,
                "configure_layer requires default-plan C4MailboxWorker");
    default_plan_->configure_layer(
        slot_idx, layer_id, keys, scales, values, weight_scale, split_scales,
        in_q, in_q_scales, in_weights, out_indices, out_scores);
  }

  uint64_t allocate_step_seq() {
    std::lock_guard<std::mutex> lk(mu_);
    return ++issued_step_seq_;
  }

  void kick_plan(const std::shared_ptr<C4MailboxPlan> &plan, uint64_t step_seq,
                 const at::Tensor &page_table_local, int num_threads,
                 bool use_amx, bool use_avx512_topk, bool use_batch,
                 int num_init_tokens, int num_local_tokens,
                 bool record_timing) {
    TORCH_CHECK(plan != nullptr, "kick_plan requires a valid C4MailboxPlan");
    TORCH_CHECK(page_table_local.device().is_cpu() &&
                    page_table_local.scalar_type() == at::kInt &&
                    page_table_local.dim() == 2 &&
                    page_table_local.size(0) == plan->local_rows_,
                "invalid page_table_local");
    {
      std::lock_guard<std::mutex> lk(mu_);
      TORCH_CHECK(!stopped_, "C4MailboxWorker is closed");
      TORCH_CHECK(plan->step_ctrl_ptr_ && plan->mailbox_sync_ptr_ &&
                      plan->dirty_meta_ptr_,
                  "C4MailboxPlan control tensors are not bound");
      TORCH_CHECK(step_seq > pending_step_seq_,
                  "step_seq must increase monotonically");
      if (step_seq > issued_step_seq_)
        issued_step_seq_ = step_seq;
      step_cfg_.plan = plan;
      step_cfg_.step_seq = step_seq;
      step_cfg_.page_table = page_table_local;
      step_cfg_.num_threads = std::max(1, num_threads);
      step_cfg_.use_amx = use_amx;
      step_cfg_.use_avx512_topk = use_avx512_topk;
      step_cfg_.use_batch = use_batch;
      step_cfg_.num_init_tokens = num_init_tokens;
      step_cfg_.num_local_tokens = num_local_tokens;
      step_cfg_.record_timing = record_timing;
      step_cfg_.pinned_cores = pinned_cores_;
      step_cfg_.affinity_epoch = affinity_epoch_;
      active_ctrl_ptr_ = plan->step_ctrl_ptr_;
      pending_step_seq_ = step_seq;
    }
    cv_.notify_one();
  }

  void kick_step(uint64_t step_seq, const at::Tensor &page_table_local,
                 int num_threads, bool use_amx, bool use_avx512_topk,
                 bool use_batch, int num_init_tokens, int num_local_tokens,
                 bool record_timing) {
    TORCH_CHECK(default_plan_ != nullptr,
                "kick_step requires default-plan C4MailboxWorker");
    kick_plan(default_plan_, step_seq, page_table_local, num_threads, use_amx,
              use_avx512_topk, use_batch, num_init_tokens, num_local_tokens,
              record_timing);
  }

  void wait_step(uint64_t step_seq) {
    if (step_seq == 0)
      return;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
      return stopped_ || completed_step_seq_ >= step_seq ||
             !worker_error_.empty();
    });
    if (!worker_error_.empty())
      throw std::runtime_error(worker_error_);
  }

  void wait_idle() {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
      return stopped_ || completed_step_seq_ >= pending_step_seq_ ||
             !worker_error_.empty();
    });
    if (!worker_error_.empty())
      throw std::runtime_error(worker_error_);
  }

  bool amx_disabled() const {
    return __atomic_load_n(&amx_disabled_sticky_, __ATOMIC_ACQUIRE);
  }

  std::vector<c4_mailbox::LayerHostStats> stats_snapshot() {
    TORCH_CHECK(default_plan_ != nullptr,
                "layer_stats requires default-plan C4MailboxWorker");
    return default_plan_->stats_snapshot();
  }

private:
  struct StepConfig {
    std::shared_ptr<C4MailboxPlan> plan;
    uint64_t step_seq = 0;
    at::Tensor page_table;
    int num_threads = 1;
    bool use_amx = false;
    bool use_avx512_topk = false;
    bool use_batch = false;
    int num_init_tokens = 0;
    int num_local_tokens = 0;
    bool record_timing = false;
    std::vector<int> pinned_cores;
    uint64_t affinity_epoch = 0;
  };

  void init_restore_affinity() {
#ifdef __linux__
    CPU_ZERO(&initial_affinity_mask_);
    has_restore_affinity_ = sched_getaffinity(0, sizeof(initial_affinity_mask_),
                                              &initial_affinity_mask_) == 0;
#endif
  }

  WeightRows weight_rows(const C4MailboxPlan &plan,
                         const C4MailboxPlan::LayerSlot &lay) {
    return {lay.in_weights.const_data_ptr(), lay.in_weights.scalar_type(),
            lay.split_scales ? lay.weight_scale : 1.0f, plan.heads_,
            w_buf_.data()};
  }

  void dequantize_layer_inputs(const C4MailboxPlan &plan,
                               const C4MailboxPlan::LayerSlot &lay,
                               const std::vector<int64_t> &scored_rows,
                               int workers, const AffinityPlan *affinity) {
    const int heads = plan.heads_;
    const bool fp4 = plan.fp4_;
    const float *lut = lay.values.const_data_ptr<float>();
    const uint8_t *q_bytes =
        static_cast<const uint8_t *>(lay.in_q.const_data_ptr());
    const uint8_t *qs_bytes =
        fp4 ? static_cast<const uint8_t *>(lay.in_q_scales.const_data_ptr())
            : nullptr;
    const auto weights = weight_rows(plan, lay);
    const int64_t n_rows = static_cast<int64_t>(scored_rows.size());
    const int64_t total_heads = n_rows * heads;
    const bool par_deq = workers > 1 && total_heads >= 64;

#pragma omp parallel num_threads(workers) if (par_deq)
    {
      apply_thread_affinity(affinity, omp_get_thread_num());
#pragma omp for schedule(static)
      for (int64_t rh = 0; rh < total_heads; ++rh) {
        const int64_t lr = scored_rows[rh / heads];
        const int64_t h = rh % heads;
        float *q_head = q_buf_.data() + (lr * heads + h) * kHeadDim;
        if (fp4) {
          const uint8_t *q_src = q_bytes + (lr * heads + h) * 64;
          const uint8_t *s_src = qs_bytes + (lr * heads + h) * 4;
          for (int g = 0; g < 4; ++g) {
            const float sc = c4_mailbox::e8m0_to_f32(s_src[g]);
            const uint8_t *grp = q_src + g * 16;
            float *out_g = q_head + g * 32;
            for (int j = 0; j < 16; ++j) {
              const uint8_t b = grp[j];
              out_g[2 * j] = lut[b & 15] * sc;
              out_g[2 * j + 1] = lut[b >> 4] * sc;
            }
          }
        } else {
          const uint8_t *q_src = q_bytes + (lr * heads + h) * kHeadDim;
          for (int idx = 0; idx < kHeadDim; idx += 4) {
            q_head[idx] = lut[q_src[idx]];
            q_head[idx + 1] = lut[q_src[idx + 1]];
            q_head[idx + 2] = lut[q_src[idx + 2]];
            q_head[idx + 3] = lut[q_src[idx + 3]];
          }
        }
        if (h == 0)
          weights.unpack(lr);
      }
    }
  }

  void worker_loop() {
    std::vector<int64_t> scored_rows;
    std::vector<int> local_observed;
    while (true) {
      StepConfig cfg;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] {
          return stopped_ || pending_step_seq_ > completed_step_seq_;
        });
        if (stopped_)
          return;
        cfg = step_cfg_;
      }

      C4MailboxPlan &plan = *cfg.plan;
      try {
        local_observed.assign(static_cast<std::size_t>(cfg.num_threads), -1);
        AffinityPlan aff_plan{};
        aff_plan.epoch = cfg.affinity_epoch;
        aff_plan.observed_cpus = local_observed.data();
        aff_plan.observed_capacity = static_cast<int>(local_observed.size());
        if (static_cast<int>(cfg.pinned_cores.size()) >= cfg.num_threads) {
          aff_plan.cores = cfg.pinned_cores.data();
          aff_plan.num_cores = cfg.num_threads;
        }
#ifdef __linux__
        aff_plan.restore_mask = &initial_affinity_mask_;
        aff_plan.has_restore = has_restore_affinity_;
#endif
        apply_thread_affinity(&aff_plan, 0);

        const std::size_t q_need =
            static_cast<std::size_t>(plan.local_rows_) * plan.heads_ * kHeadDim;
        const std::size_t w_need =
            static_cast<std::size_t>(plan.local_rows_) * plan.heads_;
        if (q_buf_.size() < q_need)
          q_buf_.resize(q_need, 0.0f);
        if (w_buf_.size() < w_need)
          w_buf_.resize(w_need, 0.0f);

        scored_rows.clear();
        scored_rows.reserve(plan.local_rows_);
        int64_t total_slots = 0;
        for (int64_t lr = 0; lr < plan.local_rows_; ++lr) {
          const int32_t length =
              plan.dirty_meta_ptr_[lr * plan.dirty_meta_stride_];
          if (length > plan.topk_) {
            scored_rows.push_back(lr);
            total_slots += length;
          }
        }
        const int step_workers = team_size(cfg.num_threads, total_slots);

        for (int p = 0; p < plan.num_layers_; ++p) {
          const auto &lay = plan.layers_[p];
          TORCH_CHECK(lay.configured, "unconfigured mailbox layer slot ", p);
          uint64_t *sync_p =
              plan.mailbox_sync_ptr_ + p * plan.mailbox_sync_stride_;
          c4_mailbox::LayerHostStats st{};
          st.layer_id = lay.layer_id;
          st.rows = static_cast<int64_t>(scored_rows.size());
          st.slots = total_slots;

          if (scored_rows.empty()) {
            int32_t *out_idx = lay.out_indices.data_ptr<int32_t>();
            for (int64_t lr = 0; lr < plan.local_rows_; ++lr) {
              const int32_t length =
                  plan.dirty_meta_ptr_[lr * plan.dirty_meta_stride_];
              int32_t *r_idx = out_idx + lr * plan.topk_;
              for (int64_t j = 0; j < length; ++j)
                r_idx[j] = static_cast<int32_t>(j);
              for (int64_t j = length; j < plan.topk_; ++j)
                r_idx[j] = -1;
            }
            if (cfg.record_timing)
              st.submit_ns = c4_mailbox::monotonic_ns();
            __atomic_store_n(&sync_p[c4_mailbox::kTopkReadyIdx], cfg.step_seq,
                             __ATOMIC_RELEASE);
            if (cfg.record_timing) {
              std::lock_guard<std::mutex> slk(plan.stats_mu_);
              plan.last_stats_[p] = st;
            }
            continue;
          }

          const Clock::time_point t_cpu_start = Clock::now();
          uint64_t spins = 0;
          while (__atomic_load_n(&sync_p[c4_mailbox::kQReadyIdx],
                                 __ATOMIC_ACQUIRE) < cfg.step_seq) {
            if (__atomic_load_n(&plan.step_ctrl_ptr_[3], __ATOMIC_ACQUIRE) != 0)
              return;
            if (++spins < 4096) {
              c4_mailbox::cpu_relax();
            } else {
              c4_mailbox::cpu_relax();
              std::this_thread::yield();
            }
          }
          const Clock::time_point t_q_arrived = Clock::now();

          Fp8Batch fp8;
          fp8.options = lay.options;
          auto materialize = [&] {
            dequantize_layer_inputs(plan, lay, scored_rows, step_workers,
                                    &aff_plan);
          };
          if (fp8.options.fused_query) {
            fp8.query = static_cast<const uint8_t *>(lay.in_q.const_data_ptr());
            fp8.weights = weight_rows(plan, lay);
            fp8.materialize = materialize;
          } else {
            materialize();
          }

          bool amx_dis =
              __atomic_load_n(&amx_disabled_sticky_, __ATOMIC_ACQUIRE);
          HistRunMetrics run_m;
          if (plan.fp4_) {
            run_m = hist_topk_raw<true>(
                q_buf_.data(), w_buf_.data(), lay.keys, lay.scales,
                cfg.page_table, plan.dirty_meta_ptr_, plan.dirty_meta_stride_,
                plan.local_rows_, plan.heads_, plan.topk_,
                lay.values.const_data_ptr<float>(), cfg.num_threads,
                cfg.use_amx, cfg.use_avx512_topk, cfg.use_batch,
                cfg.num_init_tokens, cfg.num_local_tokens, cfg.record_timing,
                amx_dis, lay.out_indices.data_ptr<int32_t>(),
                lay.out_scores.data_ptr<float>(), logits_scratch_, &aff_plan);
          } else {
            run_m = hist_topk_raw<false>(
                q_buf_.data(), w_buf_.data(), lay.keys, lay.scales,
                cfg.page_table, plan.dirty_meta_ptr_, plan.dirty_meta_stride_,
                plan.local_rows_, plan.heads_, plan.topk_,
                lay.values.const_data_ptr<float>(), cfg.num_threads,
                cfg.use_amx, cfg.use_avx512_topk, cfg.use_batch,
                cfg.num_init_tokens, cfg.num_local_tokens, cfg.record_timing,
                amx_dis, lay.out_indices.data_ptr<int32_t>(),
                lay.out_scores.data_ptr<float>(), logits_scratch_, &aff_plan,
                &fp8);
          }
          if (amx_dis)
            __atomic_store_n(&amx_disabled_sticky_, true, __ATOMIC_RELEASE);

          if (cfg.record_timing) {
            const Clock::time_point t_done = Clock::now();
            st.submit_ns = c4_mailbox::monotonic_ns();
            st.q_wait_ms = std::chrono::duration<double, std::milli>(
                               t_q_arrived - t_cpu_start)
                               .count();
            st.cpu_ms =
                std::chrono::duration<double, std::milli>(t_done - t_cpu_start)
                    .count();
            st.score_ms = run_m.score_ms;
            st.select_ms = run_m.select_ms;
            st.amx = run_m.used_amx;
            st.short_lut = run_m.short_lut;
            st.pipelined = run_m.pipelined;
            st.fused_query = run_m.fused_query;
            st.avx512_topk_rows = run_m.avx512_topk_rows;
            st.batch_rows = run_m.batch_rows;
            st.batch_calls = run_m.batch_calls;
          }

          __atomic_store_n(&sync_p[c4_mailbox::kTopkReadyIdx], cfg.step_seq,
                           __ATOMIC_RELEASE);
          if (cfg.record_timing) {
            std::lock_guard<std::mutex> slk(plan.stats_mu_);
            plan.last_stats_[p] = st;
          }
        }

        {
          std::lock_guard<std::mutex> lk(mu_);
          observed_cpus_ = local_observed;
          completed_step_seq_ = cfg.step_seq;
        }
        done_cv_.notify_all();
      } catch (const std::exception &exc) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          worker_error_ = exc.what();
          if (plan.step_ctrl_ptr_) {
            __atomic_store_n(&plan.step_ctrl_ptr_[3], uint64_t{1},
                             __ATOMIC_RELEASE);
          }
        }
        done_cv_.notify_all();
        return;
      }
    }
  }

  std::shared_ptr<C4MailboxPlan> default_plan_;
  bool amx_disabled_sticky_ = false;

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  bool stopped_ = false;
  uint64_t issued_step_seq_ = 0;
  uint64_t pending_step_seq_ = 0;
  uint64_t completed_step_seq_ = 0;
  uint64_t *active_ctrl_ptr_ = nullptr;
  std::string worker_error_;
  StepConfig step_cfg_;
  std::vector<int> pinned_cores_;
  std::vector<int> observed_cpus_;
  uint64_t affinity_epoch_ = 0;
#ifdef __linux__
  cpu_set_t initial_affinity_mask_{};
  bool has_restore_affinity_ = false;
#endif

  std::vector<float> q_buf_;
  std::vector<float> w_buf_;
  std::vector<float> logits_scratch_;
  std::thread worker_;
};

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace pybind11::literals;
#ifdef SGLANG_BUILD_C4_AMX
  pybind11::register_local_exception<c4_amx::Unavailable>(m, "AMXUnavailable",
                                                          PyExc_RuntimeError);
  m.def("amx_unavailable_reason", &c4_amx::unavailable_reason);
#endif
  m.def("avx512_topk_available", &c4_topk::supported);
  m.def("select_topk", &select_topk, "scores"_a, "out"_a,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("build_dirty_meta", &c4_mailbox::build_dirty_meta, "page_table"_a,
        "lengths"_a, "write_locs"_a, "page_size"_a, "topk"_a, "row_start"_a,
        "num_reqs"_a, "dirty_meta"_a, "compact_tail"_a = false,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  auto bind_hist = [&](const char *name, auto fn) {
    m.def(name, fn, "query"_a, "weights"_a, "keys"_a, "scales"_a, "pages"_a,
          "dirty_meta"_a, "values"_a, "num_threads"_a, "out_indices"_a,
          "out_scores"_a, "use_amx"_a = false, "use_simd"_a = false,
          "use_batch"_a = false, "num_init_tokens"_a = 0,
          "num_local_tokens"_a = 0,
          pybind11::call_guard<pybind11::gil_scoped_release>());
  };
  bind_hist("fp8_hist_topk", &hist_topk_tensors<false>);
  bind_hist("fp4_hist_topk", &hist_topk_tensors<true>);
  auto bind_merge = [&](const char *name, auto fn) {
    m.def(name, fn, "hist_indices"_a, "hist_scores"_a, "dirty_meta"_a,
          "query"_a, "weights"_a, "keys"_a, "scales"_a, "values"_a,
          "num_init_tokens"_a, "num_local_tokens"_a, "out_indices"_a,
          pybind11::call_guard<pybind11::gil_scoped_release>());
  };
  bind_merge("fp8_tail_merge", &cpu_tail_merge<false>);
  bind_merge("fp4_tail_merge", &cpu_tail_merge<true>);

  pybind11::class_<C4MailboxPlan, std::shared_ptr<C4MailboxPlan>>(
      m, "C4MailboxPlan")
      .def(pybind11::init<int, int, int, int, int, bool, bool, bool, bool>(),
           "num_layers"_a, "local_rows"_a, "topk"_a, "heads"_a, "page_size"_a,
           "fp4"_a = false, "short_lut"_a = false, "pipeline"_a = false,
           "fused_query"_a = false)
      .def("bind_control", &C4MailboxPlan::bind_control, "step_ctrl"_a,
           "mailbox_sync"_a, "dirty_meta"_a)
      .def("configure_layer", &C4MailboxPlan::configure_layer, "slot_idx"_a,
           "layer_id"_a, "keys"_a, "scales"_a, "values"_a, "weight_scale"_a,
           "split_scales"_a, "in_q"_a, "in_q_scales"_a, "in_weights"_a,
           "out_indices"_a, "out_scores"_a)
      .def("layer_stats", [](C4MailboxPlan &self) {
        return stats_to_pylist(self.stats_snapshot());
      });

  pybind11::class_<C4MailboxWorker, std::shared_ptr<C4MailboxWorker>>(
      m, "C4MailboxWorker")
      .def(pybind11::init<>())
      .def(pybind11::init<int, int, int, int, int, bool>(), "num_layers"_a,
           "local_rows"_a, "topk"_a, "heads"_a, "page_size"_a, "fp4"_a = false)
      .def("set_core_affinity", &C4MailboxWorker::set_core_affinity, "cores"_a)
      .def("pinned_cores", &C4MailboxWorker::pinned_cores)
      .def("observed_cpus", &C4MailboxWorker::observed_cpus)
      .def("bind_control", &C4MailboxWorker::bind_control, "step_ctrl"_a,
           "mailbox_sync"_a, "dirty_meta"_a)
      .def("configure_layer", &C4MailboxWorker::configure_layer, "slot_idx"_a,
           "layer_id"_a, "keys"_a, "scales"_a, "values"_a, "weight_scale"_a,
           "split_scales"_a, "in_q"_a, "in_q_scales"_a, "in_weights"_a,
           "out_indices"_a, "out_scores"_a)
      .def("allocate_step_seq", &C4MailboxWorker::allocate_step_seq)
      .def("kick_plan", &C4MailboxWorker::kick_plan, "plan"_a, "step_seq"_a,
           "page_table_local"_a, "num_threads"_a, "use_amx"_a,
           "use_avx512_topk"_a, "use_batch"_a, "num_init_tokens"_a,
           "num_local_tokens"_a, "record_timing"_a = false,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("kick_step", &C4MailboxWorker::kick_step, "step_seq"_a,
           "page_table_local"_a, "num_threads"_a, "use_amx"_a,
           "use_avx512_topk"_a, "use_batch"_a, "num_init_tokens"_a,
           "num_local_tokens"_a, "record_timing"_a = false,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("wait_step", &C4MailboxWorker::wait_step, "step_seq"_a,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("wait_idle", &C4MailboxWorker::wait_idle,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("amx_disabled", &C4MailboxWorker::amx_disabled)
      .def("close", &C4MailboxWorker::close,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("layer_stats", [](C4MailboxWorker &self) {
        return stats_to_pylist(self.stats_snapshot());
      });

  auto bind_batch = [&](const char *name, auto fn) {
    m.def(name, fn, "query"_a, "weights"_a, "keys"_a, "scales"_a, "pages"_a,
          "rows"_a, "values"_a, "num_threads"_a, "out"_a, "simd"_a,
          "profile"_a = false,
          pybind11::call_guard<pybind11::gil_scoped_release>());
  };
  bind_batch("fp8_batch_topk", &batch_topk<false>);
  bind_batch("fp4_batch_topk", &batch_topk<true>);
  auto bind = [&](const char *name, auto fn) {
    m.def(name, fn, "query"_a, "weights"_a, "keys"_a, "scales"_a, "pages"_a,
          "length"_a, "values"_a, "num_threads"_a = 1,
          "out"_a = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
  };
  bind("fp8_scores", &paged_scores<false>);
  bind("fp4_scores", &paged_scores<true>);
}
