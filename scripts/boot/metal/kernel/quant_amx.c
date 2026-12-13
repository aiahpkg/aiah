// Standalone Intel AMX-INT8 Q8_0 batched GEMM tile kernel (compiled with
// -DAIAH_MULTI_TU=1 -DAIAH_TU_QUANT_AMX=1 -mtune=sapphirerapids).
//
// Strictly 0-ULP bit-exact with dot_q8_0_tile_batch_avx512_vnni:
//   - Weight tiles tmm2/tmm3 hold u = w ^ 0x80 (n_rows x 32 u8, colsb=32, rows=n_rows)
//     for block 0 and block 1 of each 64-element pair, loaded once per pair pi and
//     reused across all 16-token strips b0..b0+15.
//   - Activation tiles tmm4/tmm5 hold VNNI-packed int8 tokens (8 x 64 i8, colsb=64,
//     rows=8, 16 tokens x 4 bytes per k-group) packed with 64B-aligned ZMM stores
//     (zero STLF stalls) and reused across all n_rows rows inside AMX tdpbusd.
//   - Accumulator tiles tmm0/tmm1 compute exact int32 dot products (n_rows x 16 i32),
//     followed by exact bias subtraction (c - xsum) and blk0 -> blk1 FP32 FMA order.
#include "config.h"
#include "core.h"
#include "quant.h"

#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q8_0 && AIAH_ENABLE_BATCH_PREFILL && \
    AIAH_DEF_AMX

typedef struct __attribute__((aligned(64))) {
  uint8_t palette_id;
  uint8_t start_row;
  uint8_t reserved_a[14];
  uint16_t colsb[16];
  uint8_t rows[16];
} AmxTileCfg;

_Static_assert(sizeof(AmxTileCfg) == 64u, "AmxTileCfg must be 64 bytes");

// Transpose up to 16 tokens (each 64 B = 8 dwords blk0 + 8 dwords blk1) into
// two 8x64 B AMX VNNI B-operand tiles using full 64-byte aligned ZMM stores
// so subsequent tileloadd reads have clean 64B->64B store-to-load forwarding.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
amx_pack_x_pair_strip(const int8_t (*__restrict__ x_row)[64], unsigned b0,
                      unsigned nb, int8_t x_blk0[8][64], int8_t x_blk1[8][64]) {
  const __m512i z = _mm512_setzero_si512();
  __m512i w[4][4];
  for (unsigned g = 0u; g < 4u; g++) {
    unsigned base_n = g * 4u;
    __m512i v0 = (base_n + 0u < nb)
                     ? _mm512_load_si512((const void *)x_row[b0 + base_n + 0u])
                     : z;
    __m512i v1 = (base_n + 1u < nb)
                     ? _mm512_load_si512((const void *)x_row[b0 + base_n + 1u])
                     : z;
    __m512i v2 = (base_n + 2u < nb)
                     ? _mm512_load_si512((const void *)x_row[b0 + base_n + 2u])
                     : z;
    __m512i v3 = (base_n + 3u < nb)
                     ? _mm512_load_si512((const void *)x_row[b0 + base_n + 3u])
                     : z;
    __m512i u0 = _mm512_unpacklo_epi32(v0, v1);
    __m512i u1 = _mm512_unpackhi_epi32(v0, v1);
    __m512i u2 = _mm512_unpacklo_epi32(v2, v3);
    __m512i u3 = _mm512_unpackhi_epi32(v2, v3);
    w[g][0] = _mm512_unpacklo_epi64(u0, u2);
    w[g][1] = _mm512_unpackhi_epi64(u0, u2);
    w[g][2] = _mm512_unpacklo_epi64(u1, u3);
    w[g][3] = _mm512_unpackhi_epi64(u1, u3);
  }
  for (unsigned j = 0u; j < 4u; j++) {
    __m512i a = w[0][j];
    __m512i b = w[1][j];
    __m512i c = w[2][j];
    __m512i d = w[3][j];
    __m512i t01_lo = _mm512_shuffle_i64x2(a, b, 0x44);
    __m512i t23_lo = _mm512_shuffle_i64x2(c, d, 0x44);
    _mm512_store_si512((void *)x_blk0[j + 0u],
                       _mm512_shuffle_i64x2(t01_lo, t23_lo, 0x88));
    _mm512_store_si512((void *)x_blk0[j + 4u],
                       _mm512_shuffle_i64x2(t01_lo, t23_lo, 0xdd));
    __m512i t01_hi = _mm512_shuffle_i64x2(a, b, 0xee);
    __m512i t23_hi = _mm512_shuffle_i64x2(c, d, 0xee);
    _mm512_store_si512((void *)x_blk1[j + 0u],
                       _mm512_shuffle_i64x2(t01_hi, t23_hi, 0x88));
    _mm512_store_si512((void *)x_blk1[j + 4u],
                       _mm512_shuffle_i64x2(t01_hi, t23_hi, 0xdd));
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma,amx-tile,"
                      "amx-int8"))) AIAH_API void
dot_q8_0_tile_batch_amx_int8(const uint8_t *base, size_t row_bytes,
                             unsigned n_rows, unsigned width, unsigned batch_n,
                             float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned np = width >> 6;
  if (np == 0u || batch_n == 0u || (n_rows != 16u && n_rows != 8u))
    return;

  AmxTileCfg cfg;
  _mm512_store_si512((void *)&cfg, _mm512_setzero_si512());
  cfg.palette_id = 1u;
  cfg.colsb[0] = 64u;
  cfg.rows[0] = (uint8_t)n_rows;
  cfg.colsb[1] = 64u;
  cfg.rows[1] = (uint8_t)n_rows;
  cfg.colsb[2] = 32u;
  cfg.rows[2] = (uint8_t)n_rows;
  cfg.colsb[3] = 32u;
  cfg.rows[3] = (uint8_t)n_rows;
  cfg.colsb[4] = 64u;
  cfg.rows[4] = 8u;
  cfg.colsb[5] = 64u;
  cfg.rows[5] = 8u;
  _tile_loadconfig(&cfg);

  uint8_t w_blk0[16][32] __attribute__((aligned(64)));
  uint8_t w_blk1[16][32] __attribute__((aligned(64)));
  int8_t x_blk0[8][64] __attribute__((aligned(64)));
  int8_t x_blk1[8][64] __attribute__((aligned(64)));
  int32_t c0[16][16] __attribute__((aligned(64)));
  int32_t c1[16][16] __attribute__((aligned(64)));
  float dw0[16] __attribute__((aligned(64)));
  float dw1[16] __attribute__((aligned(64)));

  const __m256i sign80_256 = _mm256_set1_epi8((char)0x80);
  const __m512 fzero = _mm512_setzero_ps();

  for (unsigned pi = 0u; pi < np; pi++) {
    const int8_t (*x_row)[64] = act_q8_0_t_qs8[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    const int32_t *xs0_row = act_q8_0_t_xsum0[pi];
    const int32_t *xs1_row = act_q8_0_t_xsum1[pi];
    size_t poff = (size_t)pi * 68u;
    int first_pi = (pi == 0u);

    for (unsigned m = 0u; m < n_rows; m += 4u) {
      const uint8_t *p0 = base + (size_t)(m + 0u) * row_bytes + poff;
      const uint8_t *p1 = p0 + row_bytes;
      const uint8_t *p2 = p1 + row_bytes;
      const uint8_t *p3 = p2 + row_bytes;
      if (pi + 1u < np) {
        __builtin_prefetch(p0 + 68, 0, 2);
        __builtin_prefetch(p1 + 68, 0, 2);
        __builtin_prefetch(p2 + 68, 0, 2);
        __builtin_prefetch(p3 + 68, 0, 2);
      }
      uint16_t a0, b0_, a1, b1_, a2, b2_, a3, b3_;
      __builtin_memcpy(&a0, p0 + 0, 2);
      __builtin_memcpy(&b0_, p0 + 34, 2);
      __builtin_memcpy(&a1, p1 + 0, 2);
      __builtin_memcpy(&b1_, p1 + 34, 2);
      __builtin_memcpy(&a2, p2 + 0, 2);
      __builtin_memcpy(&b2_, p2 + 34, 2);
      __builtin_memcpy(&a3, p3 + 0, 2);
      __builtin_memcpy(&b3_, p3 + 34, 2);
      _mm_store_ps(dw0 + m, f16x4_to_ps_f16c(a0, a1, a2, a3));
      _mm_store_ps(dw1 + m, f16x4_to_ps_f16c(b0_, b1_, b2_, b3_));

      _mm256_store_si256(
          (__m256i *)w_blk0[m + 0u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p0 + 2)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk1[m + 0u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p0 + 36)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk0[m + 1u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p1 + 2)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk1[m + 1u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p1 + 36)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk0[m + 2u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p2 + 2)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk1[m + 2u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p2 + 36)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk0[m + 3u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p3 + 2)),
                           sign80_256));
      _mm256_store_si256(
          (__m256i *)w_blk1[m + 3u],
          _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p3 + 36)),
                           sign80_256));
    }

    _tile_loadd(2, w_blk0, 32);
    _tile_loadd(3, w_blk1, 32);

    for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
      unsigned nb = (batch_n - b0 >= 16u) ? 16u : (batch_n - b0);
      amx_pack_x_pair_strip(x_row, b0, nb, x_blk0, x_blk1);

      _tile_zero(0);
      _tile_loadd(4, x_blk0, 64);
      _tile_dpbusd(0, 2, 4);

      _tile_zero(1);
      _tile_loadd(5, x_blk1, 64);
      _tile_dpbusd(1, 3, 5);

      _tile_stored(0, c0, 64);
      _tile_stored(1, c1, 64);

      if (__builtin_expect(nb == 16u, 1)) {
        __m512i v_xs0 = _mm512_loadu_si512((const void *)(xs0_row + b0));
        __m512i v_xs1 = _mm512_loadu_si512((const void *)(xs1_row + b0));
        __m512 v_s0 = _mm512_loadu_ps(s0_row + b0);
        __m512 v_s1 = _mm512_loadu_ps(s1_row + b0);
        if (first_pi) {
          for (unsigned m = 0u; m < n_rows; m++) {
            __m512 d0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_load_si512((const void *)c0[m]), v_xs0));
            __m512 d1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_load_si512((const void *)c1[m]), v_xs1));
            __m512 acc = _mm512_fmadd_ps(
                _mm512_mul_ps(_mm512_set1_ps(dw0[m]), v_s0), d0, fzero);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw1[m]), v_s1),
                                  d1, acc);
            _mm512_storeu_ps(out_tile[m] + b0, acc);
          }
        } else {
          for (unsigned m = 0u; m < n_rows; m++) {
            __m512 d0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_load_si512((const void *)c0[m]), v_xs0));
            __m512 d1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_load_si512((const void *)c1[m]), v_xs1));
            __m512 acc = _mm512_loadu_ps(out_tile[m] + b0);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw0[m]), v_s0),
                                  d0, acc);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw1[m]), v_s1),
                                  d1, acc);
            _mm512_storeu_ps(out_tile[m] + b0, acc);
          }
        }
      } else {
        __mmask16 mask = (__mmask16)((1u << nb) - 1u);
        __m512i v_xs0 = _mm512_maskz_loadu_epi32(mask, xs0_row + b0);
        __m512i v_xs1 = _mm512_maskz_loadu_epi32(mask, xs1_row + b0);
        __m512 v_s0 = _mm512_maskz_loadu_ps(mask, s0_row + b0);
        __m512 v_s1 = _mm512_maskz_loadu_ps(mask, s1_row + b0);
        for (unsigned m = 0u; m < n_rows; m++) {
          __m512 d0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
              _mm512_load_si512((const void *)c0[m]), v_xs0));
          __m512 d1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
              _mm512_load_si512((const void *)c1[m]), v_xs1));
          __m512 acc = first_pi ? fzero
                                : _mm512_maskz_loadu_ps(mask, out_tile[m] + b0);
          acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw0[m]), v_s0), d0,
                                acc);
          acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw1[m]), v_s1), d1,
                                acc);
          _mm512_mask_storeu_ps(out_tile[m] + b0, mask, acc);
        }
      }
    }
  }

  _tile_release();
}

#endif // !AIAH_HOST_TEST && AIAH_ENABLE_Q8_0 && AIAH_ENABLE_BATCH_PREFILL && AIAH_DEF_AMX
