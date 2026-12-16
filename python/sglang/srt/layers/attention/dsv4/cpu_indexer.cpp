// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

#include <omp.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SGLANG_INDEXER_AVX512 1
#endif

#include "cpu_indexer_topk.h"
#ifdef SGLANG_BUILD_C4_AMX
#include "cpu_indexer_amx.h"
#endif

namespace {
constexpr int kHeadDim = 128;
constexpr int kTile = 16;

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

#ifndef SGLANG_INDEXER_AMX
template <bool FP4, class Keys, class Scales, class Pages>
void score_tiles(const float *q, const float *w, const Keys &k, const Scales &s,
                 const Pages &table, int64_t length, int64_t heads,
                 const float *lut, float *scores, int64_t begin, int64_t end) {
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
  for (int64_t start = begin * kTile; start < end * kTile && start < length;
       start += stride) {
#ifdef SGLANG_INDEXER_AVX512
    if (stride == kTile && length - start >= kTile) {
      alignas(64) float tile[kTile][kHeadDim];
      float factors[kTile];
      for (int t = 0; t < kTile; ++t)
        factors[t] = decode(start + t, tile[t]);
      weighted_tile_avx512(q, tile, w, heads, scores + start);
      if constexpr (!FP4)
        for (int t = 0; t < kTile; ++t)
          scores[start + t] *= factors[t];
      continue;
    }
#endif
    alignas(64) float key[kHeadDim];
    for (int64_t i = start; i < std::min(start + stride, length); ++i) {
      const float factor = decode(i, key);
      scores[i] = score(q, key, w, heads);
      if constexpr (!FP4)
        scores[i] *= factor;
    }
  }
}
#endif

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
