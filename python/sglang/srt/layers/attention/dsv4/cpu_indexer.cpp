// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SGLANG_INDEXER_AVX512 1
#endif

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

template <bool FP4>
at::Tensor paged_scores(const at::Tensor &query, const at::Tensor &weights,
                        const at::Tensor &keys, const at::Tensor &scales,
                        const at::Tensor &pages, int64_t length,
                        const at::Tensor &values, int num_threads,
                        const std::optional<at::Tensor> &out) {
  using Scale = std::conditional_t<FP4, uint8_t, float>;
  constexpr int groups = FP4 ? 4 : 8;
  for (const auto *t : {&query, &weights, &keys, &scales, &pages, &values})
    TORCH_CHECK(t->device().is_cpu(), "C4 CPU indexer requires CPU inputs");
  TORCH_CHECK(query.dim() == 2 && query.size(1) == kHeadDim &&
                  query.is_contiguous(),
              "invalid C4 query");
  TORCH_CHECK(weights.dim() == 1 && weights.numel() == query.size(0) &&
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
  const int64_t page_size = keys.size(1) * kTile;
  TORCH_CHECK(page_size > 0 && pages.dim() == 1 && length >= 0 &&
                  length <= page_size * pages.numel(),
              "C4 length exceeds its page table");
  TORCH_CHECK(num_threads >= 1, "C4 CPU indexer needs at least one thread");
  const auto table = pages.accessor<int32_t, 1>();
  for (int64_t p = 0; p < (length + page_size - 1) / page_size; ++p)
    TORCH_CHECK(table[p] >= 0 && table[p] < keys.size(0),
                "C4 page out of bounds");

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
#ifndef SGLANG_BUILD_C4_AMX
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
#endif

  // GPU model workers set ATen intra-op parallelism to one. Give only this
  // kernel its own team and leave the process-wide thread setting in place.
  const int workers = std::min<int64_t>(
      num_threads, std::max<int64_t>(1, (length + 255) / 256));
#ifdef SGLANG_BUILD_C4_AMX
  // Keep this entry strict so benchmarks cannot time a silent fallback.
  // The server resolves unsupported hosts and shapes before dispatch.
  TORCH_CHECK(heads == 32 || heads == 64, "C4 AMX needs 32 or 64 heads");
  const auto &reason = c4_amx::unavailable_reason();
  if (!reason.empty())
    throw c4_amx::Unavailable(reason);
#ifdef SGLANG_INDEXER_AMX
  if (length)
    c4_amx::run<FP4>(q, w, k, s, table, length, heads, lut, workers, scores);
#endif
#else
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
  for (int64_t start = 0; start < length; start += stride) {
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
#endif
  return logits;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace pybind11::literals;
#ifdef SGLANG_BUILD_C4_AMX
  pybind11::register_local_exception<c4_amx::Unavailable>(m, "AMXUnavailable",
                                                          PyExc_RuntimeError);
  m.def("amx_unavailable_reason", &c4_amx::unavailable_reason);
#endif
  auto bind = [&](const char *name, auto fn) {
    m.def(name, fn, "query"_a, "weights"_a, "keys"_a, "scales"_a, "pages"_a,
          "length"_a, "values"_a, "num_threads"_a = 1,
          "out"_a = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
  };
  bind("fp8_scores", &paged_scores<false>);
  bind("fp4_scores", &paged_scores<true>);
}
