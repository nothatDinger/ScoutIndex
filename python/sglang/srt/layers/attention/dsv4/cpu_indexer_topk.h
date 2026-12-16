// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace c4_topk {
inline bool supported() {
#ifdef SGLANG_INDEXER_AVX512
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("popcnt");
#else
  return false;
#endif
}

// Scratch belongs to the calling host thread. A batch reserves disjoint slices
// before entering OpenMP, so workers never resize buffers or call ATen.
inline float *workspace(int64_t size) {
  static thread_local std::vector<float> buffer;
  if (size > static_cast<int64_t>(buffer.size()))
    buffer.resize(size);
  return buffer.data();
}

#ifdef SGLANG_INDEXER_AVX512
inline __mmask16 valid(int64_t left) {
  return left >= 16 ? 0xffff : (1u << left) - 1;
}

struct Cutoff {
  float value;
  int64_t ties; // number of equal values needed after all higher scores
};

// Only FP32 scores move. Exact counts decide which partition contains the
// k-th largest value. Strict comparisons keep all its ties in that partition.
__attribute__((target("avx512f,popcnt"))) inline Cutoff
kth(float *data, int64_t n, int64_t k) {
  for (int pass = 0; n > 96 && pass < 10; ++pass) {
    float sample[16];
    for (int j = 0; j < 16; ++j)
      sample[j] = data[(n * (2 * j + 1)) / 32];
    const auto pick = std::min<int64_t>(15, k * 16 / n);
    std::nth_element(sample, sample + pick, sample + 16, std::greater<float>());
    const auto pivot = _mm512_set1_ps(sample[pick]);
    int64_t above = 0, equal = 0;
    for (int64_t i = 0; i < n; i += 16) {
      const auto mask = valid(n - i);
      const auto x = _mm512_maskz_loadu_ps(mask, data + i);
      above += __builtin_popcount(
          _mm512_mask_cmp_ps_mask(mask, x, pivot, _CMP_GT_OQ));
      equal += __builtin_popcount(
          _mm512_mask_cmp_ps_mask(mask, x, pivot, _CMP_EQ_OQ));
    }
    if (above < k && k <= above + equal)
      return {sample[pick], k - above};
    const bool upper = above >= k;
    if (!upper)
      k -= above + equal;
    int64_t pos = 0;
    for (int64_t i = 0; i < n; i += 16) {
      const auto mask = valid(n - i);
      const auto x = _mm512_maskz_loadu_ps(mask, data + i);
      const auto keep =
          upper ? _mm512_mask_cmp_ps_mask(mask, x, pivot, _CMP_GT_OQ)
                : _mm512_mask_cmp_ps_mask(mask, x, pivot, _CMP_LT_OQ);
      _mm512_mask_compressstoreu_ps(data + pos, keep, x);
      pos += __builtin_popcount(keep);
    }
    n = pos;
  }
  // Bound the number of vector scans even on an adversarial distribution.
  std::nth_element(data, data + k - 1, data + n, std::greater<float>());
  const float threshold = data[k - 1];
  const auto higher =
      std::count_if(data, data + k - 1, [=](float x) { return x > threshold; });
  return {threshold, k - higher};
}

// Caller checks supported() and 0 < k <= n <= INT32_MAX. Like ATen's
// largest=True, NaNs outrank all numbers, including positive infinity.
// Break boundary ties by first logical position, independent of the team.
__attribute__((target("avx512f,popcnt"))) inline bool
select(const float *scores, int64_t n, int64_t k, float *scratch, int32_t *out,
       float *out_scores = nullptr, bool compact = false) {
  int64_t nans = 0;
  for (int64_t i = 0; i < n; i += 16) {
    const auto mask = valid(n - i);
    const auto x = _mm512_maskz_loadu_ps(mask, scores + i);
    const auto nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    if (nan) {
      _mm512_mask_compressstoreu_ps(scratch + i - nans, mask & ~nan, x);
      nans += __builtin_popcount(nan);
      if (nans >= k)
        break;
    } else {
      _mm512_mask_storeu_ps(scratch + i - nans, mask, x);
    }
  }
  const bool only_nan = nans >= k;
  auto boundary = only_nan ? Cutoff{0, k} : kth(scratch, n - nans, k - nans);
  const auto cutoff = _mm512_set1_ps(boundary.value);
  auto ids =
      _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  int64_t count = 0;
  for (int64_t i = 0; i < n && count < k; i += 16) {
    const auto mask = valid(n - i);
    const auto x = _mm512_maskz_loadu_ps(mask, scores + i);
    // NLE includes unordered lanes. Reserve room for higher scores in
    // later vectors even when a long run of cutoff ties appears first.
    const auto above =
        only_nan ? 0 : _mm512_mask_cmp_ps_mask(mask, x, cutoff, _CMP_NLE_UQ);
    auto equal = only_nan
                     ? _mm512_mask_cmp_ps_mask(mask, x, x, _CMP_UNORD_Q)
                     : _mm512_mask_cmp_ps_mask(mask, x, cutoff, _CMP_EQ_OQ);
    if (equal) {
      const int available = __builtin_popcount(equal);
      if (available > boundary.ties) {
        // Only one mask per row can straddle the tie quota.
        auto excess = equal;
        for (int j = 0; j < boundary.ties; ++j)
          excess &= excess - 1;
        equal ^= excess;
        boundary.ties = 0;
      } else {
        boundary.ties -= available;
      }
    }
    const auto keep = above | equal;
    const int64_t next = count + __builtin_popcount(keep);
    if (next > k)
      return false;
    if (keep) {
      _mm512_mask_compressstoreu_epi32(out + count, keep, ids);
      if (compact && equal && boundary.ties == 0) {
        // IDs are emitted in logical order. The last retained cutoff tie
        // is the worst slot, including when the cutoff is NaN.
        const unsigned last = 1u << (31 - __builtin_clz(unsigned(equal)));
        const auto slot = count + __builtin_popcount(keep & (last - 1));
        out_scores[0] = scores[i + __builtin_ctz(last)];
        out_scores[1] = static_cast<float>(slot);
      } else if (out_scores && !compact)
        _mm512_mask_compressstoreu_ps(out_scores + count, keep, x);
    }
    count = next;
    ids = _mm512_add_epi32(ids, _mm512_set1_epi32(16));
  }
  return count == k;
}
#else
inline bool select(const float *, int64_t, int64_t, float *, int32_t *,
                   float * = nullptr, bool = false) {
  return false;
}
#endif
} // namespace c4_topk
