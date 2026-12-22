// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

// Keep the extension loadable without AMX. Compile the tile instructions only
// in target-specific functions, including when the host compiler targets
// x86-64.
#if defined(__linux__) && defined(__x86_64__) &&                               \
    ((defined(__clang__) && __clang_major__ >= 16) ||                          \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12))
#define SGLANG_INDEXER_AMX 1
#include <cerrno>
#include <cpuid.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace c4_amx {
struct Unavailable : std::runtime_error {
  explicit Unavailable(const std::string &reason)
      : std::runtime_error("C4 AMX unavailable: " + reason) {}
};

#ifdef SGLANG_INDEXER_AMX
__attribute__((target("xsave"))) inline bool tile_state_enabled() {
  constexpr uint64_t tiles = (1ull << 17) | (1ull << 18); // XTILECFG, XTILEDATA
  return (_xgetbv(0) & tiles) == tiles;
}
#endif

inline std::string probe() {
#ifdef SGLANG_INDEXER_AMX
  unsigned a, b, c, d;
  constexpr unsigned features = (1u << 24) | (1u << 22); // TILE and BF16
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features)
    return "CPUID does not expose AMX-TILE and AMX-BF16";
  if (!__builtin_cpu_supports("avx512f") ||
      !__builtin_cpu_supports("avx512bw") || a < 1 ||
      !__get_cpuid_count(7, 1, &a, &b, &c, &d) || !(a & (1u << 5)))
    return "AMX input packing needs AVX512F, AVX512BW and AVX512_BF16";

  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_OSXSAVE) ||
      !tile_state_enabled())
    return "XCR0 does not enable XTILECFG and XTILEDATA";

  // Linux grants permission to the thread group. Request and verify it on
  // each executing thread before that thread issues its first LDTILECFG.
  // Use the ABI constants so builds with pre-5.16 kernel headers work too.
  constexpr unsigned long get_perm = 0x1022, req_perm = 0x1023, tiledata = 18;
  unsigned long mask = 0;
  if (syscall(SYS_arch_prctl, req_perm, tiledata) != 0 ||
      syscall(SYS_arch_prctl, get_perm, &mask) != 0)
    return "Linux arch_prctl XTILEDATA permission failed, errno " +
           std::to_string(errno);
  if (!(mask & (1ul << tiledata)))
    return "Linux did not grant XTILEDATA permission";
  return {};
#else
  return "AMX scorer requires Linux x86-64 with GCC >= 12 or Clang >= 16";
#endif
}

static const std::string &unavailable_reason() {
  static thread_local const std::string reason = probe();
  return reason;
}

#ifdef SGLANG_INDEXER_AMX
#define C4_PACK __attribute__((target("avx512f,avx512bw,avx512bf16")))
#define C4_TILE                                                                \
  __attribute__((target("avx512f,avx512bw,avx512bf16,amx-tile,amx-bf16")))

struct alignas(64) TileConfig {
  uint8_t palette = 1;
  uint8_t start_row = 0;
  uint8_t reserved[14]{};
  uint16_t col_bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
  uint8_t rows[16] = {16, 16, 16, 16, 16, 16, 16, 16};
};
static_assert(sizeof(TileConfig) == 64);
static_assert(offsetof(TileConfig, col_bytes) == 16 &&
              offsetof(TileConfig, rows) == 48);
inline constexpr TileConfig config{};

// TDPBF16PS consumes 32 BF16s from an A row and 16 packed pairs
// from each B column. The destination holds 16 FP32 accumulators per row.
constexpr bool valid_dot(int dst, int a, int b) {
  return dst != a && dst != b && a != b && config.rows[dst] == 16 &&
         config.rows[a] == config.rows[dst] && config.col_bytes[a] == 64 &&
         config.rows[b] == config.col_bytes[a] / 4 &&
         config.col_bytes[b] == config.col_bytes[dst] &&
         config.col_bytes[dst] == 64;
}
static_assert(valid_dot(0, 4, 5) && valid_dot(1, 4, 6) && valid_dot(2, 4, 5) &&
              valid_dot(3, 4, 6));

// Compute K @ Q.T. Pack Q once per request so the much larger, paged K
// operand can be decoded in row order. Each uint32 holds two adjacent BF16s.
struct alignas(64) PackedQuery {
  uint32_t pairs[4][64][16];
  uint16_t lut[256];
};

C4_PACK inline void pack_lut(PackedQuery &packed, const float *lut) {
  for (int i = 0; i < 256; i += 32)
    _mm512_store_si512(packed.lut + i, (__m512i)_mm512_cvtne2ps_pbh(
                                           _mm512_loadu_ps(lut + i + 16),
                                           _mm512_loadu_ps(lut + i)));
}

C4_PACK inline void pack_query(PackedQuery &packed, const float *q, int heads,
                               const float *lut, bool fp4) {
  const auto offsets = _mm512_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112, 128,
                                         144, 160, 176, 192, 208, 224, 240);
  for (int h = 0; h < heads; ++h) {
    for (int d = 0; d < 128; d += 32) {
      const float *src = q + h * 128 + d;
      const auto pairs =
          _mm512_cvtne2ps_pbh(_mm512_loadu_ps(src + 16), _mm512_loadu_ps(src));
      _mm512_i32scatter_epi32(&packed.pairs[h / 16][d / 2][h % 16], offsets,
                              (__m512i)pairs, 4);
    }
  }
  if (!fp4)
    pack_lut(packed, lut);
}

// Each 16-bit permute indexes 64 entries. Select among four such tables
// using bits 6 and 7 of the FP8 byte, preserving the supplied FP8 format.
C4_PACK inline __m512i decode_fp8(__m256i bytes, const uint16_t *lut) {
  const auto idx = _mm512_cvtepu8_epi16(bytes);
  const auto b6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
  const auto b7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
  const auto *v = reinterpret_cast<const __m512i *>(lut);
  auto a = _mm512_permutex2var_epi16(v[0], idx, v[1]);
  auto b = _mm512_permutex2var_epi16(v[2], idx, v[3]);
  auto c = _mm512_permutex2var_epi16(v[4], idx, v[5]);
  auto d = _mm512_permutex2var_epi16(v[6], idx, v[7]);
  return _mm512_mask_blend_epi16(b7, _mm512_mask_blend_epi16(b6, a, b),
                                 _mm512_mask_blend_epi16(b6, c, d));
}

// The general LUT can be arbitrary. Check its actual sign pairs before
// using the two-table specialization, including signed zero and NaN.
inline bool sign_symmetric(const float *lut) {
  for (int i = 0; i < 128; ++i) {
    uint32_t pos, neg;
    std::memcpy(&pos, lut + i, sizeof(pos));
    std::memcpy(&neg, lut + i + 128, sizeof(neg));
    if ((pos ^ neg) != 0x80000000u)
      return false;
  }
  return true;
}

template <bool Short>
C4_PACK inline __m512i unpack_fp8(__m256i bytes, const uint16_t *lut) {
  if constexpr (!Short)
    return decode_fp8(bytes, lut);
  // Bits 0..5 index a pair of tables. Sign extension puts bit 7 at bit 15.
  const auto idx = _mm512_cvtepi8_epi16(bytes);
  const auto hi = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
  const auto *v = reinterpret_cast<const __m512i *>(lut);
  const auto a = _mm512_permutex2var_epi16(v[0], idx, v[1]);
  const auto b = _mm512_permutex2var_epi16(v[2], idx, v[3]);
  const auto sign = _mm512_and_si512(idx, _mm512_set1_epi16(-32768));
  return _mm512_xor_si512(_mm512_mask_blend_epi16(hi, a, b), sign);
}

// The packed Q and K use exactly the same BF16 rounding of the supplied LUT.
template <bool Short>
C4_PACK inline void pack_fp8_query(PackedQuery &packed, const uint8_t *q,
                                   int heads, const float *lut) {
  pack_lut(packed, lut);
  const auto offsets = _mm512_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112, 128,
                                         144, 160, 176, 192, 208, 224, 240);
  for (int h = 0; h < heads; ++h)
    for (int d = 0; d < 128; d += 32) {
      const auto bytes = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(q + h * 128 + d));
      _mm512_i32scatter_epi32(&packed.pairs[h / 16][d / 2][h % 16], offsets,
                              unpack_fp8<Short>(bytes, packed.lut), 4);
    }
}

C4_PACK inline __m512i decode_fp4(__m128i bytes, uint8_t exponent,
                                  const float *lut) {
  alignas(64) static constexpr uint16_t order[32] = {
      0, 16, 1, 17, 2,  18, 3,  19, 4,  20, 5,  21, 6,  22, 7,  23,
      8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};
  const auto scale =
      _mm512_castsi512_ps(_mm512_set1_epi32(int(exponent) << 23));
  const auto codes = _mm512_cvtepu8_epi32(bytes);
  const auto values = _mm512_loadu_ps(lut);
  const auto lo = _mm512_permutexvar_ps(codes, values);
  const auto hi = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), values);
  const auto bf16 =
      _mm512_cvtne2ps_pbh(_mm512_mul_ps(hi, scale), _mm512_mul_ps(lo, scale));
  return _mm512_permutexvar_epi16(_mm512_load_si512(order), (__m512i)bf16);
}

inline bool is_dirty_slot(int64_t pos, const int32_t *dirty_pairs,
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

// Only used for contiguous FP8 clean spans. The last partial tile can
// share a page with the GPU writer. Never speculate loads past clean_len.
template <bool Short, class Keys, class Pages>
C4_PACK inline void load_clean_tile(uint16_t (&block)[16][128],
                                    const uint16_t *lut, const Keys &keys,
                                    const Pages &pages, int64_t tile,
                                    int64_t length) {
  const int64_t stride = keys.size(1);
  const auto *src = keys[pages[tile / stride]][tile % stride][0][0].data();
  const int valid = std::min<int64_t>(16, length - tile * 16);
  for (int t = 0; t < valid; ++t)
    for (int d = 0; d < 128; d += 32) {
      const auto bytes = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(src + 128 * t + d));
      _mm512_store_si512(block[t] + d, unpack_fp8<Short>(bytes, lut));
    }
  if (valid < 16)
    std::memset(block[valid], 0, (16 - valid) * sizeof(block[0]));
}

C4_TILE inline void begin_tiles() { _tile_loadconfig(&config); }
C4_TILE inline void end_tiles() { _tile_release(); }

template <bool FP4, bool Short = false, bool Pipeline = false, class Keys,
          class Scales, class Pages>
C4_TILE void
worker(const PackedQuery &packed, const float *weights, const Keys &keys,
       const Scales &scales, const Pages &pages, int64_t length, int heads,
       const float *lut, float *scores, int64_t begin, int64_t end,
       const int32_t *dirty_pairs = nullptr, int32_t dirty_count = 0) {
  static_assert(!FP4 || (!Short && !Pipeline));
  alignas(64) uint16_t blocks[Pipeline ? 2 : 1][16][128];
  if constexpr (Pipeline) {
    if (begin < end)
      load_clean_tile<Short>(blocks[begin & 1], packed.lut, keys, pages, begin,
                             length);
  } else {
    begin_tiles();
  }
  const int64_t tiles_per_page = keys.size(1);
  const bool contig_tile = keys.stride(2) == (FP4 ? 64 : 128);
  for (int64_t tile = begin; tile < end; ++tile) {
    const int64_t pf_tile = tile + 2;
    if (pf_tile < end) {
      const int pf_page = pages[pf_tile / tiles_per_page];
      const auto pf_k = keys[pf_page][pf_tile % tiles_per_page];
      const auto pf_s = scales[pf_page][pf_tile % tiles_per_page];
      _mm_prefetch(reinterpret_cast<const char *>(pf_s[0].data()), _MM_HINT_T0);
      if (contig_tile) {
        const char *base = reinterpret_cast<const char *>(pf_k[0][0].data());
        for (int off = 0; off < (FP4 ? 1024 : 2048); off += 64)
          _mm_prefetch(base + off, _MM_HINT_T1);
      } else {
        for (int g = 0; g < (FP4 ? 4 : 8); ++g)
          for (int t = 0; t < 16; t += 4)
            _mm_prefetch(reinterpret_cast<const char *>(pf_k[t][g].data()),
                         _MM_HINT_T1);
      }
    }
    const int page = pages[tile / tiles_per_page];
    const auto keys16 = keys[page][tile % tiles_per_page];
    const auto sf = scales[page][tile % tiles_per_page];
    const int valid = std::min<int64_t>(16, length - tile * 16);
    const bool tile_has_dirty = dirty_count > 0 &&
                                16 * tile + valid > dirty_pairs[0] &&
                                16 * tile <= dirty_pairs[2 * (dirty_count - 1)];
    auto &block = blocks[Pipeline ? tile & 1 : 0];
    if constexpr (!Pipeline) {
      for (int t = 0; t < valid; ++t) {
        if (tile_has_dirty &&
            is_dirty_slot(16 * tile + t, dirty_pairs, dirty_count)) {
          std::memset(block[t], 0, sizeof(block[t]));
          continue;
        }
        const auto row = keys16[t];
        for (int g = 0; g < 4; ++g) {
          __m512i v;
          if constexpr (FP4) {
            v = decode_fp4(_mm_loadu_si128((const __m128i *)row[g].data()),
                           sf[t][g], lut);
          } else {
            // The two groups may be separated in preshuffled pages.
            const auto lo = _mm_loadu_si128((const __m128i *)row[g * 2].data());
            const auto hi =
                _mm_loadu_si128((const __m128i *)row[g * 2 + 1].data());
            v = unpack_fp8<Short>(
                _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1),
                packed.lut);
          }
          _mm512_store_si512(block[t] + 32 * g, v);
        }
      }
      // Never read unwritten tail slots, including pages being appended to.
      if (valid < 16)
        std::memset(block[valid], 0, (16 - valid) * sizeof(block[0]));
    }

    // GCC's tileloadd intrinsic consumes an address via inline assembly.
    // Make all writes to the stack block visible before the first tile load.
    asm volatile("" ::: "memory");
    _tile_zero(0);
    _tile_zero(1);
    if (heads == 64) {
      _tile_zero(2);
      _tile_zero(3);
    }
    // Accumulate all four K slices into the same destination tiles.
    for (int d = 0; d < 128; d += 32) {
      _tile_loadd(4, &block[0][d], 256);
      _tile_loadd(5, packed.pairs[0][d / 2], 64);
      _tile_loadd(6, packed.pairs[1][d / 2], 64);
      _tile_dpbf16ps(0, 4, 5);
      _tile_dpbf16ps(1, 4, 6);
      if (heads == 64) {
        _tile_loadd(5, packed.pairs[2][d / 2], 64);
        _tile_loadd(6, packed.pairs[3][d / 2], 64);
        _tile_dpbf16ps(2, 4, 5);
        _tile_dpbf16ps(3, 4, 6);
      }
    }
    // Decode the next tile while this tile's AMX accumulators are live.
    // The batch owns the tile configuration for the full worker range.
    if constexpr (Pipeline) {
      if (tile + 1 < end)
        load_clean_tile<Short>(blocks[(tile + 1) & 1], packed.lut, keys, pages,
                               tile + 1, length);
    }
    alignas(64) float dots[16][64];
    _tile_stored(0, &dots[0][0], 256);
    _tile_stored(1, &dots[0][16], 256);
    if (heads == 64) {
      _tile_stored(2, &dots[0][32], 256);
      _tile_stored(3, &dots[0][48], 256);
    }
    for (int t = 0; t < valid; ++t) {
      if (tile_has_dirty &&
          is_dirty_slot(16 * tile + t, dirty_pairs, dirty_count)) {
        scores[16 * tile + t] = -std::numeric_limits<float>::infinity();
        continue;
      }
      __m512 total = _mm512_setzero_ps();
      for (int h = 0; h < heads; h += 16) {
        const auto relu =
            _mm512_max_ps(_mm512_setzero_ps(), _mm512_load_ps(dots[t] + h));
        total = _mm512_fmadd_ps(relu, _mm512_loadu_ps(weights + h), total);
      }
      float score = _mm512_reduce_add_ps(total);
      if constexpr (!FP4)
        score *= sf[t][0];
      scores[16 * tile + t] = score;
    }
  }
  if constexpr (!Pipeline)
    end_tiles();
}

// The caller reports failures after the team joins. A failed worker never
// runs a tile instruction, including when it joins an existing OpenMP pool.
inline bool check_worker(std::string &failure) {
  const auto &reason = unavailable_reason();
  if (reason.empty())
    return true;
#pragma omp critical(c4_amx_failure)
  {
    if (failure.empty())
      failure = "OpenMP worker " + std::to_string(omp_get_thread_num()) + ": " +
                reason;
  }
  return false;
}

template <bool FP4, class Keys, class Scales, class Pages, class PinFn>
void run_with_pin(const float *query, const float *weights, const Keys &keys,
                  const Scales &scales, const Pages &pages, int64_t length,
                  int heads, const float *lut, int workers, float *scores,
                  const int32_t *dirty_pairs, int32_t dirty_count,
                  PinFn &&pin_fn) {
  PackedQuery packed;
  pack_query(packed, query, heads, lut, FP4);
  const int64_t tiles = (length + 15) / 16;
  std::string failure;
#pragma omp parallel num_threads(workers) if (workers > 1)
  {
    const int rank = omp_get_thread_num(), team = omp_get_num_threads();
    pin_fn(rank);
    if (check_worker(failure)) {
      worker<FP4>(packed, weights, keys, scales, pages, length, heads, lut,
                  scores, tiles * rank / team, tiles * (rank + 1) / team,
                  dirty_pairs, dirty_count);
    }
  }
  if (!failure.empty())
    throw Unavailable(failure);
}

template <bool FP4, class Keys, class Scales, class Pages>
void run(const float *query, const float *weights, const Keys &keys,
         const Scales &scales, const Pages &pages, int64_t length, int heads,
         const float *lut, int workers, float *scores,
         const int32_t *dirty_pairs = nullptr, int32_t dirty_count = 0) {
  run_with_pin<FP4>(query, weights, keys, scales, pages, length, heads, lut,
                    workers, scores, dirty_pairs, dirty_count, [](int) {});
}

#undef C4_PACK
#undef C4_TILE
#endif
} // namespace c4_amx
