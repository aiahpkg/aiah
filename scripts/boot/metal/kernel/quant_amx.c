// Standalone Intel AMX-INT8 Q8_0 / Q6_K / Q6K_TILE4 batched GEMM tile kernels
// (compiled with -DAIAH_MULTI_TU=1 -DAIAH_TU_QUANT_AMX=1 -mtune=sapphirerapids).
//
// Strictly 0-ULP bit-exact with AVX-512 VNNI:
//   Q8_0:
//     - Weight tiles tmm2/tmm3 hold u = w ^ 0x80 (n_rows x 32 u8, colsb=32,
//       rows=n_rows) for block 0 and block 1 of each 64-element pair.
//     - Activation tiles tmm4/tmm5 hold VNNI-packed int8 tokens (8 x 64 i8).
//     - Accumulator tiles tmm0/tmm1 compute exact int32 dot products, followed
//       by exact bias subtraction (c - xsum) and blk0 -> blk1 FP32 FMA order.
//   Q6_K & Q6K_TILE4:
//     - Weight tiles tmm2/tmm3/tmm6/tmm7 hold unsigned 6-bit quants u in [0,63]
//       (n_rows x 16 u8, colsb=16, rows=n_rows) for 4 sub-blocks per quarter,
//       loaded once per quarter and reused across all 16-token strips.
//     - Activation tiles tmm4/tmm5 hold VNNI-packed signed int8 activations
//       (4 x 64 i8, colsb=64, rows=4 = 16 elements x 16 tokens), decoding u8
//       activations (^ 0x80) and accumulating exact 32*sum(x) bias on the fly.
//     - Accumulator tiles tmm0/tmm1 compute exact int32 dot products per
//       sub-block, followed by exact int32 (c - 32*bsum) * scale accumulation
//       across all 16 sub-blocks and 1 FP32 FMA per super-block.
#include "config.h"
#include "core.h"
#include "quant.h"

#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_BATCH_PREFILL && AIAH_DEF_AMX

typedef struct __attribute__((aligned(64))) {
  uint8_t palette_id;
  uint8_t start_row;
  uint8_t reserved_a[14];
  uint16_t colsb[16];
  uint8_t rows[16];
} AmxTileCfg;

_Static_assert(sizeof(AmxTileCfg) == 64u, "AmxTileCfg must be 64 bytes");

#if AIAH_ENABLE_Q8_0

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
#endif // AIAH_ENABLE_Q8_0

#if AIAH_ENABLE_Q6_K

// Port-5-free AVX-512 unpack of 128 Q6_K elements (8 sub-blocks of 16 u8 in
// [0, 63]): u12 holds sub-blocks [0..3], u34 holds sub-blocks [4..7].
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_q6k_unpack_half(const uint8_t *ql, const uint8_t *qh, __m512i m4,
                    __m512i m30, __m512i sh_lo, __m512i sh_hi, __m512i *u12,
                    __m512i *u34) {
  const __m512i qlv = _mm512_loadu_si512((const void *)ql);
  const __m512i qh512 =
      _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)qh));
  __m512i qh_lo = _mm512_sllv_epi16(qh512, sh_lo);
  __m512i qh_hi = _mm512_srlv_epi16(qh512, sh_hi);
  *u12 = _mm512_or_si512(_mm512_and_si512(qlv, m4),
                         _mm512_and_si512(qh_lo, m30));
  *u34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
                         _mm512_and_si512(qh_hi, m30));
}

// Unpack one Q6_K row's 256 6-bit unsigned quants into 16 sub-block tiles
// w_sb[0..15][m][0..15] using 16-byte aligned stores (clean 16B->16B STLF for
// subsequent tileloadd with colsb=16, stride=16).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_q6k_unpack_row_sb(const uint8_t *ql, const uint8_t *qh, unsigned m,
                      __m512i m4, __m512i m30, __m512i sh_lo, __m512i sh_hi,
                      uint8_t w_sb[16][16][16]) {
  __m512i u0, u1, u2, u3;
  amx_q6k_unpack_half(ql + 0u, qh + 0u, m4, m30, sh_lo, sh_hi, &u0, &u1);
  amx_q6k_unpack_half(ql + 64u, qh + 32u, m4, m30, sh_lo, sh_hi, &u2, &u3);
  _mm_store_si128((__m128i *)w_sb[0][m], _mm512_castsi512_si128(u0));
  _mm_store_si128((__m128i *)w_sb[1][m], _mm512_extracti32x4_epi32(u0, 1));
  _mm_store_si128((__m128i *)w_sb[2][m], _mm512_extracti32x4_epi32(u0, 2));
  _mm_store_si128((__m128i *)w_sb[3][m], _mm512_extracti32x4_epi32(u0, 3));
  _mm_store_si128((__m128i *)w_sb[4][m], _mm512_castsi512_si128(u1));
  _mm_store_si128((__m128i *)w_sb[5][m], _mm512_extracti32x4_epi32(u1, 1));
  _mm_store_si128((__m128i *)w_sb[6][m], _mm512_extracti32x4_epi32(u1, 2));
  _mm_store_si128((__m128i *)w_sb[7][m], _mm512_extracti32x4_epi32(u1, 3));
  _mm_store_si128((__m128i *)w_sb[8][m], _mm512_castsi512_si128(u2));
  _mm_store_si128((__m128i *)w_sb[9][m], _mm512_extracti32x4_epi32(u2, 1));
  _mm_store_si128((__m128i *)w_sb[10][m], _mm512_extracti32x4_epi32(u2, 2));
  _mm_store_si128((__m128i *)w_sb[11][m], _mm512_extracti32x4_epi32(u2, 3));
  _mm_store_si128((__m128i *)w_sb[12][m], _mm512_castsi512_si128(u3));
  _mm_store_si128((__m128i *)w_sb[13][m], _mm512_extracti32x4_epi32(u3, 1));
  _mm_store_si128((__m128i *)w_sb[14][m], _mm512_extracti32x4_epi32(u3, 2));
  _mm_store_si128((__m128i *)w_sb[15][m], _mm512_extracti32x4_epi32(u3, 3));
}

// Transpose up to 16 tokens in AVX-512 quad-interleaved u8 layout
// (prepare_q8_k_block_u8_avx512: qs_row[b] + j*64 holds dword j of all 16
// sub-blocks in lane/dword order {0,4,8,12 | 1,5,9,13 | 2,6,10,14 | 3,7,11,15}
// XORed with 0x80) into 16 canonical 4x64 B AMX VNNI B-operand tiles
// x_strip[sb][j][0..63] using pure 64B-aligned ZMM loads & stores (0 STLF
// stalls). Simultaneously accumulates exact 32*sum(x) into bs32[sb][0..15].
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_pack_x_q6k_strip_u8(const int8_t (*__restrict__ qs_row)[256], unsigned b0,
                        unsigned nb_tok, int8_t x_strip[16][4][64],
                        int32_t bs32[16][16]) {
  const __m512i z = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  const __m512i c32_u8 = _mm512_set1_epi8(32);
  for (unsigned j = 0u; j < 4u; j++) {
    unsigned z_off = j * 64u;
    __m512i w[4][4];
    for (unsigned g = 0u; g < 4u; g++) {
      unsigned base_n = g * 4u;
      __m512i v0 =
          (base_n + 0u < nb_tok)
              ? _mm512_xor_si512(
                    _mm512_load_si512(
                        (const void *)(qs_row[b0 + base_n + 0u] + z_off)),
                    sign80)
              : z;
      __m512i v1 =
          (base_n + 1u < nb_tok)
              ? _mm512_xor_si512(
                    _mm512_load_si512(
                        (const void *)(qs_row[b0 + base_n + 1u] + z_off)),
                    sign80)
              : z;
      __m512i v2 =
          (base_n + 2u < nb_tok)
              ? _mm512_xor_si512(
                    _mm512_load_si512(
                        (const void *)(qs_row[b0 + base_n + 2u] + z_off)),
                    sign80)
              : z;
      __m512i v3 =
          (base_n + 3u < nb_tok)
              ? _mm512_xor_si512(
                    _mm512_load_si512(
                        (const void *)(qs_row[b0 + base_n + 3u] + z_off)),
                    sign80)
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
    for (unsigned m = 0u; m < 4u; m++) {
      unsigned sb_base = m * 4u;
      __m512i a = w[0][m];
      __m512i b = w[1][m];
      __m512i c = w[2][m];
      __m512i d = w[3][m];
      __m512i t01_lo = _mm512_shuffle_i64x2(a, b, 0x44);
      __m512i t23_lo = _mm512_shuffle_i64x2(c, d, 0x44);
      __m512i r0 = _mm512_shuffle_i64x2(t01_lo, t23_lo, 0x88);
      __m512i r1 = _mm512_shuffle_i64x2(t01_lo, t23_lo, 0xdd);
      __m512i t01_hi = _mm512_shuffle_i64x2(a, b, 0xee);
      __m512i t23_hi = _mm512_shuffle_i64x2(c, d, 0xee);
      __m512i r2 = _mm512_shuffle_i64x2(t01_hi, t23_hi, 0x88);
      __m512i r3 = _mm512_shuffle_i64x2(t01_hi, t23_hi, 0xdd);
      _mm512_store_si512((void *)x_strip[sb_base + 0u][j], r0);
      _mm512_store_si512((void *)x_strip[sb_base + 1u][j], r1);
      _mm512_store_si512((void *)x_strip[sb_base + 2u][j], r2);
      _mm512_store_si512((void *)x_strip[sb_base + 3u][j], r3);
      if (j == 0u) {
        _mm512_store_si512((void *)bs32[sb_base + 0u],
                           _mm512_dpbusd_epi32(z, c32_u8, r0));
        _mm512_store_si512((void *)bs32[sb_base + 1u],
                           _mm512_dpbusd_epi32(z, c32_u8, r1));
        _mm512_store_si512((void *)bs32[sb_base + 2u],
                           _mm512_dpbusd_epi32(z, c32_u8, r2));
        _mm512_store_si512((void *)bs32[sb_base + 3u],
                           _mm512_dpbusd_epi32(z, c32_u8, r3));
      } else {
        _mm512_store_si512(
            (void *)bs32[sb_base + 0u],
            _mm512_dpbusd_epi32(
                _mm512_load_si512((const void *)bs32[sb_base + 0u]), c32_u8,
                r0));
        _mm512_store_si512(
            (void *)bs32[sb_base + 1u],
            _mm512_dpbusd_epi32(
                _mm512_load_si512((const void *)bs32[sb_base + 1u]), c32_u8,
                r1));
        _mm512_store_si512(
            (void *)bs32[sb_base + 2u],
            _mm512_dpbusd_epi32(
                _mm512_load_si512((const void *)bs32[sb_base + 2u]), c32_u8,
                r2));
        _mm512_store_si512(
            (void *)bs32[sb_base + 3u],
            _mm512_dpbusd_epi32(
                _mm512_load_si512((const void *)bs32[sb_base + 3u]), c32_u8,
                r3));
      }
    }
  }
}

// Transpose up to 16 tokens in linear signed int8 layout (quant_batch_u8_act
// == 0) into 16 canonical 4x64 B AMX VNNI B-operand tiles x_strip[sb][j][0..63]
// and exact 32*sum(x) bias bs32[sb][0..15].
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_pack_x_q6k_strip_i8(const int8_t (*__restrict__ qs_row)[256], unsigned b0,
                        unsigned nb_tok, int8_t x_strip[16][4][64],
                        int32_t bs32[16][16]) {
  const __m512i z = _mm512_setzero_si512();
  const __m512i c32_u8 = _mm512_set1_epi8(32);
  for (unsigned q = 0u; q < 4u; q++) {
    unsigned q_off = q * 64u;
    unsigned sb_base = q * 4u;
    __m512i w[4][4];
    for (unsigned g = 0u; g < 4u; g++) {
      unsigned base_n = g * 4u;
      __m512i v0 =
          (base_n + 0u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 0u] + q_off))
              : z;
      __m512i v1 =
          (base_n + 1u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 1u] + q_off))
              : z;
      __m512i v2 =
          (base_n + 2u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 2u] + q_off))
              : z;
      __m512i v3 =
          (base_n + 3u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 3u] + q_off))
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
    __m512i a0 = z, a1 = z, a2 = z, a3 = z;
    for (unsigned j = 0u; j < 4u; j++) {
      __m512i a = w[0][j];
      __m512i b = w[1][j];
      __m512i c = w[2][j];
      __m512i d = w[3][j];
      __m512i t01_lo = _mm512_shuffle_i64x2(a, b, 0x44);
      __m512i t23_lo = _mm512_shuffle_i64x2(c, d, 0x44);
      __m512i r0 = _mm512_shuffle_i64x2(t01_lo, t23_lo, 0x88);
      __m512i r1 = _mm512_shuffle_i64x2(t01_lo, t23_lo, 0xdd);
      __m512i t01_hi = _mm512_shuffle_i64x2(a, b, 0xee);
      __m512i t23_hi = _mm512_shuffle_i64x2(c, d, 0xee);
      __m512i r2 = _mm512_shuffle_i64x2(t01_hi, t23_hi, 0x88);
      __m512i r3 = _mm512_shuffle_i64x2(t01_hi, t23_hi, 0xdd);
      _mm512_store_si512((void *)x_strip[sb_base + 0u][j], r0);
      _mm512_store_si512((void *)x_strip[sb_base + 1u][j], r1);
      _mm512_store_si512((void *)x_strip[sb_base + 2u][j], r2);
      _mm512_store_si512((void *)x_strip[sb_base + 3u][j], r3);
      a0 = _mm512_dpbusd_epi32(a0, c32_u8, r0);
      a1 = _mm512_dpbusd_epi32(a1, c32_u8, r1);
      a2 = _mm512_dpbusd_epi32(a2, c32_u8, r2);
      a3 = _mm512_dpbusd_epi32(a3, c32_u8, r3);
    }
    _mm512_store_si512((void *)bs32[sb_base + 0u], a0);
    _mm512_store_si512((void *)bs32[sb_base + 1u], a1);
    _mm512_store_si512((void *)bs32[sb_base + 2u], a2);
    _mm512_store_si512((void *)bs32[sb_base + 3u], a3);
  }
}

// Configure palette 1 AMX tiles for Q6_K / Q6K_TILE4:
//   tmm0, tmm1:             n_rows x 64 B  (int32 accumulators, 16 tokens)
//   tmm2, tmm3, tmm6, tmm7: n_rows x 16 B  (4 sub-blocks of uint8 6-bit weights)
//   tmm4, tmm5:             4 x 64 B       (VNNI-packed int8 activations)
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma,amx-tile,"
                      "amx-int8"))) static inline void
amx_q6k_load_tilecfg(unsigned n_rows) {
  AmxTileCfg cfg;
  _mm512_store_si512((void *)&cfg, _mm512_setzero_si512());
  cfg.palette_id = 1u;
  cfg.colsb[0] = 64u;
  cfg.rows[0] = (uint8_t)n_rows;
  cfg.colsb[1] = 64u;
  cfg.rows[1] = (uint8_t)n_rows;
  cfg.colsb[2] = 16u;
  cfg.rows[2] = (uint8_t)n_rows;
  cfg.colsb[3] = 16u;
  cfg.rows[3] = (uint8_t)n_rows;
  cfg.colsb[4] = 64u;
  cfg.rows[4] = 4u;
  cfg.colsb[5] = 64u;
  cfg.rows[5] = 4u;
  cfg.colsb[6] = 16u;
  cfg.rows[6] = (uint8_t)n_rows;
  cfg.colsb[7] = 16u;
  cfg.rows[7] = (uint8_t)n_rows;
  _tile_loadconfig(&cfg);
}

// Shared AMX-INT8 super-block compute core for Q6_K and Q6K_TILE4:
// Packs each 16-token strip once (handling quad-interleaved u8_act==1 and
// linear i8 u8_act==0 via pure 64B-aligned ZMM loads), runs all 16 sub-blocks
// through AMX tdpbusd accumulating exact int32 sumi in 1 KiB L1d, and emits
// one FP32 FMA per super-block matching AVX-512 VNNI bit-for-bit.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma,amx-tile,"
                      "amx-int8"))) static inline void
amx_q6k_run_superblock(const uint8_t w_sb[16][16][16], const int8_t sc[16][16],
                       const float dw[16],
                       const int8_t (*__restrict__ qs_row)[256],
                       const float *__restrict__ d_row, unsigned n_rows,
                       unsigned batch_n, int first_bi, int u8_act,
                       int8_t x_strip[16][4][64], int32_t bs32[16][16],
                       int32_t c0[16][16], int32_t c1[16][16],
                       int32_t c2[16][16], int32_t c3[16][16],
                       int32_t sumi[16][16],
                       float out_tile[][AIAH_PREFILL_BATCH]) {
  const __m512 fzero = _mm512_setzero_ps();
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned nb_tok = (batch_n - b0 >= 16u) ? 16u : (batch_n - b0);
    if (u8_act)
      amx_pack_x_q6k_strip_u8(qs_row, b0, nb_tok, x_strip, bs32);
    else
      amx_pack_x_q6k_strip_i8(qs_row, b0, nb_tok, x_strip, bs32);

    for (unsigned q = 0u; q < 4u; q++) {
      unsigned sb0 = q * 4u;
      _tile_loadd(2, w_sb[sb0 + 0u], 16);
      _tile_loadd(3, w_sb[sb0 + 1u], 16);
      _tile_loadd(6, w_sb[sb0 + 2u], 16);
      _tile_loadd(7, w_sb[sb0 + 3u], 16);

      _tile_zero(0);
      _tile_loadd(4, x_strip[sb0 + 0u], 64);
      _tile_dpbusd(0, 2, 4);

      _tile_zero(1);
      _tile_loadd(5, x_strip[sb0 + 1u], 64);
      _tile_dpbusd(1, 3, 5);

      _tile_stored(0, c0, 64);
      _tile_stored(1, c1, 64);

      _tile_zero(0);
      _tile_loadd(4, x_strip[sb0 + 2u], 64);
      _tile_dpbusd(0, 6, 4);

      _tile_zero(1);
      _tile_loadd(5, x_strip[sb0 + 3u], 64);
      _tile_dpbusd(1, 7, 5);

      _tile_stored(0, c2, 64);
      _tile_stored(1, c3, 64);

      __m512i bs32_0 = _mm512_load_si512((const void *)bs32[sb0 + 0u]);
      __m512i bs32_1 = _mm512_load_si512((const void *)bs32[sb0 + 1u]);
      __m512i bs32_2 = _mm512_load_si512((const void *)bs32[sb0 + 2u]);
      __m512i bs32_3 = _mm512_load_si512((const void *)bs32[sb0 + 3u]);

      if (q == 0u) {
        for (unsigned m = 0u; m < n_rows; m++) {
          __m512i d0 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c0[m]), bs32_0);
          __m512i d1 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c1[m]), bs32_1);
          __m512i d2 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c2[m]), bs32_2);
          __m512i d3 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c3[m]), bs32_3);
          __m512i p0 =
              _mm512_mullo_epi32(d0, _mm512_set1_epi32((int32_t)sc[m][0]));
          __m512i p1 =
              _mm512_mullo_epi32(d1, _mm512_set1_epi32((int32_t)sc[m][1]));
          __m512i p2 =
              _mm512_mullo_epi32(d2, _mm512_set1_epi32((int32_t)sc[m][2]));
          __m512i p3 =
              _mm512_mullo_epi32(d3, _mm512_set1_epi32((int32_t)sc[m][3]));
          __m512i qsum =
              _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
          _mm512_store_si512((void *)sumi[m], qsum);
        }
      } else if (q < 3u) {
        for (unsigned m = 0u; m < n_rows; m++) {
          __m512i d0 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c0[m]), bs32_0);
          __m512i d1 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c1[m]), bs32_1);
          __m512i d2 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c2[m]), bs32_2);
          __m512i d3 =
              _mm512_sub_epi32(_mm512_load_si512((const void *)c3[m]), bs32_3);
          __m512i p0 = _mm512_mullo_epi32(
              d0, _mm512_set1_epi32((int32_t)sc[m][sb0 + 0u]));
          __m512i p1 = _mm512_mullo_epi32(
              d1, _mm512_set1_epi32((int32_t)sc[m][sb0 + 1u]));
          __m512i p2 = _mm512_mullo_epi32(
              d2, _mm512_set1_epi32((int32_t)sc[m][sb0 + 2u]));
          __m512i p3 = _mm512_mullo_epi32(
              d3, _mm512_set1_epi32((int32_t)sc[m][sb0 + 3u]));
          __m512i qsum =
              _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
          __m512i cur = _mm512_load_si512((const void *)sumi[m]);
          _mm512_store_si512((void *)sumi[m], _mm512_add_epi32(cur, qsum));
        }
      } else {
        if (__builtin_expect(nb_tok == 16u, 1)) {
          __m512 v_d = _mm512_loadu_ps(d_row + b0);
          if (first_bi) {
            for (unsigned m = 0u; m < n_rows; m++) {
              __m512i d0 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c0[m]), bs32_0);
              __m512i d1 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c1[m]), bs32_1);
              __m512i d2 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c2[m]), bs32_2);
              __m512i d3 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c3[m]), bs32_3);
              __m512i p0 =
                  _mm512_mullo_epi32(d0, _mm512_set1_epi32((int32_t)sc[m][12]));
              __m512i p1 =
                  _mm512_mullo_epi32(d1, _mm512_set1_epi32((int32_t)sc[m][13]));
              __m512i p2 =
                  _mm512_mullo_epi32(d2, _mm512_set1_epi32((int32_t)sc[m][14]));
              __m512i p3 =
                  _mm512_mullo_epi32(d3, _mm512_set1_epi32((int32_t)sc[m][15]));
              __m512i qsum = _mm512_add_epi32(_mm512_add_epi32(p0, p1),
                                              _mm512_add_epi32(p2, p3));
              __m512i tot_i = _mm512_add_epi32(
                  _mm512_load_si512((const void *)sumi[m]), qsum);
              __m512 acc = _mm512_fmadd_ps(
                  _mm512_mul_ps(_mm512_set1_ps(dw[m]), v_d),
                  _mm512_cvtepi32_ps(tot_i), fzero);
              _mm512_storeu_ps(out_tile[m] + b0, acc);
            }
          } else {
            for (unsigned m = 0u; m < n_rows; m++) {
              __m512i d0 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c0[m]), bs32_0);
              __m512i d1 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c1[m]), bs32_1);
              __m512i d2 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c2[m]), bs32_2);
              __m512i d3 = _mm512_sub_epi32(
                  _mm512_load_si512((const void *)c3[m]), bs32_3);
              __m512i p0 =
                  _mm512_mullo_epi32(d0, _mm512_set1_epi32((int32_t)sc[m][12]));
              __m512i p1 =
                  _mm512_mullo_epi32(d1, _mm512_set1_epi32((int32_t)sc[m][13]));
              __m512i p2 =
                  _mm512_mullo_epi32(d2, _mm512_set1_epi32((int32_t)sc[m][14]));
              __m512i p3 =
                  _mm512_mullo_epi32(d3, _mm512_set1_epi32((int32_t)sc[m][15]));
              __m512i qsum = _mm512_add_epi32(_mm512_add_epi32(p0, p1),
                                              _mm512_add_epi32(p2, p3));
              __m512i tot_i = _mm512_add_epi32(
                  _mm512_load_si512((const void *)sumi[m]), qsum);
              __m512 acc = _mm512_loadu_ps(out_tile[m] + b0);
              acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw[m]), v_d),
                                    _mm512_cvtepi32_ps(tot_i), acc);
              _mm512_storeu_ps(out_tile[m] + b0, acc);
            }
          }
        } else {
          __mmask16 mask = (__mmask16)((1u << nb_tok) - 1u);
          __m512 v_d = _mm512_maskz_loadu_ps(mask, d_row + b0);
          for (unsigned m = 0u; m < n_rows; m++) {
            __m512i d0 = _mm512_sub_epi32(
                _mm512_load_si512((const void *)c0[m]), bs32_0);
            __m512i d1 = _mm512_sub_epi32(
                _mm512_load_si512((const void *)c1[m]), bs32_1);
            __m512i d2 = _mm512_sub_epi32(
                _mm512_load_si512((const void *)c2[m]), bs32_2);
            __m512i d3 = _mm512_sub_epi32(
                _mm512_load_si512((const void *)c3[m]), bs32_3);
            __m512i p0 =
                _mm512_mullo_epi32(d0, _mm512_set1_epi32((int32_t)sc[m][12]));
            __m512i p1 =
                _mm512_mullo_epi32(d1, _mm512_set1_epi32((int32_t)sc[m][13]));
            __m512i p2 =
                _mm512_mullo_epi32(d2, _mm512_set1_epi32((int32_t)sc[m][14]));
            __m512i p3 =
                _mm512_mullo_epi32(d3, _mm512_set1_epi32((int32_t)sc[m][15]));
            __m512i qsum = _mm512_add_epi32(_mm512_add_epi32(p0, p1),
                                            _mm512_add_epi32(p2, p3));
            __m512i tot_i = _mm512_add_epi32(
                _mm512_load_si512((const void *)sumi[m]), qsum);
            __m512 acc = first_bi
                             ? fzero
                             : _mm512_maskz_loadu_ps(mask, out_tile[m] + b0);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw[m]), v_d),
                                  _mm512_cvtepi32_ps(tot_i), acc);
            _mm512_mask_storeu_ps(out_tile[m] + b0, mask, acc);
          }
        }
      }
    }
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma,amx-tile,"
                      "amx-int8"))) AIAH_API void
dot_q6_k_tile_batch_amx_int8(const uint8_t *__restrict__ base, size_t row_bytes,
                             unsigned n_rows, unsigned width, unsigned batch_n,
                             float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (nb == 0u || batch_n == 0u || (n_rows != 16u && n_rows != 8u))
    return;
  if (batch_n > AIAH_PREFILL_BATCH)
    batch_n = AIAH_PREFILL_BATCH;

  amx_q6k_load_tilecfg(n_rows);

  uint8_t w_sb[16][16][16] __attribute__((aligned(64)));
  int8_t sc[16][16] __attribute__((aligned(64)));
  float dw[16] __attribute__((aligned(64)));
  int8_t x_strip[16][4][64] __attribute__((aligned(64)));
  int32_t bs32[16][16] __attribute__((aligned(64)));
  int32_t c0[16][16] __attribute__((aligned(64)));
  int32_t c1[16][16] __attribute__((aligned(64)));
  int32_t c2[16][16] __attribute__((aligned(64)));
  int32_t c3[16][16] __attribute__((aligned(64)));
  int32_t sumi[16][16] __attribute__((aligned(64)));

  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i sh_lo = _mm512_setr_epi32(
      0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004,
      0x00040004, 0x00040004, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002);
  const __m512i sh_hi = _mm512_setr_epi32(
      0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
      0x00000000, 0x00000000, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002);
  const int u8_act = quant_batch_u8_act;

  for (unsigned bi = 0u; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    int first_bi = (bi == 0u);

    for (unsigned m = 0u; m < n_rows; m += 4u) {
      const uint8_t *p0 = base + (size_t)(m + 0u) * row_bytes + boff;
      const uint8_t *p1 = p0 + row_bytes;
      const uint8_t *p2 = p1 + row_bytes;
      const uint8_t *p3 = p2 + row_bytes;
      if (bi + 1u < nb) {
        __builtin_prefetch(p0 + 210, 0, 2);
        __builtin_prefetch(p0 + 338, 0, 2);
        __builtin_prefetch(p1 + 210, 0, 2);
        __builtin_prefetch(p1 + 338, 0, 2);
        __builtin_prefetch(p2 + 210, 0, 2);
        __builtin_prefetch(p2 + 338, 0, 2);
        __builtin_prefetch(p3 + 210, 0, 2);
        __builtin_prefetch(p3 + 338, 0, 2);
      }
      uint16_t d0b, d1b, d2b, d3b;
      __builtin_memcpy(&d0b, p0 + 208u, 2u);
      __builtin_memcpy(&d1b, p1 + 208u, 2u);
      __builtin_memcpy(&d2b, p2 + 208u, 2u);
      __builtin_memcpy(&d3b, p3 + 208u, 2u);
      _mm_store_ps(dw + m, f16x4_to_ps_f16c(d0b, d1b, d2b, d3b));

      _mm_store_si128((__m128i *)sc[m + 0u],
                      _mm_loadu_si128((const __m128i *)(p0 + 192u)));
      _mm_store_si128((__m128i *)sc[m + 1u],
                      _mm_loadu_si128((const __m128i *)(p1 + 192u)));
      _mm_store_si128((__m128i *)sc[m + 2u],
                      _mm_loadu_si128((const __m128i *)(p2 + 192u)));
      _mm_store_si128((__m128i *)sc[m + 3u],
                      _mm_loadu_si128((const __m128i *)(p3 + 192u)));

      amx_q6k_unpack_row_sb(p0, p0 + 128u, m + 0u, m4, m30, sh_lo, sh_hi, w_sb);
      amx_q6k_unpack_row_sb(p1, p1 + 128u, m + 1u, m4, m30, sh_lo, sh_hi, w_sb);
      amx_q6k_unpack_row_sb(p2, p2 + 128u, m + 2u, m4, m30, sh_lo, sh_hi, w_sb);
      amx_q6k_unpack_row_sb(p3, p3 + 128u, m + 3u, m4, m30, sh_lo, sh_hi, w_sb);
    }

    amx_q6k_run_superblock(w_sb, sc, dw, qs_row, d_row, n_rows, batch_n,
                           first_bi, u8_act, x_strip, bs32, c0, c1, c2, c3,
                           sumi, out_tile);
  }

  _tile_release();
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma,amx-tile,"
                      "amx-int8"))) AIAH_API void
dot_q6_k_tile4_batch_amx_int8(const Q6kTile4Blk *__restrict__ base_blk,
                              unsigned n_rows, unsigned width, unsigned batch_n,
                              float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (nb == 0u || batch_n == 0u || (n_rows != 16u && n_rows != 8u))
    return;
  if (batch_n > AIAH_PREFILL_BATCH)
    batch_n = AIAH_PREFILL_BATCH;

  amx_q6k_load_tilecfg(n_rows);

  uint8_t w_sb[16][16][16] __attribute__((aligned(64)));
  int8_t sc[16][16] __attribute__((aligned(64)));
  float dw[16] __attribute__((aligned(64)));
  int8_t x_strip[16][4][64] __attribute__((aligned(64)));
  int32_t bs32[16][16] __attribute__((aligned(64)));
  int32_t c0[16][16] __attribute__((aligned(64)));
  int32_t c1[16][16] __attribute__((aligned(64)));
  int32_t c2[16][16] __attribute__((aligned(64)));
  int32_t c3[16][16] __attribute__((aligned(64)));
  int32_t sumi[16][16] __attribute__((aligned(64)));

  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i sh_lo = _mm512_setr_epi32(
      0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004,
      0x00040004, 0x00040004, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002);
  const __m512i sh_hi = _mm512_setr_epi32(
      0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
      0x00000000, 0x00000000, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002);
  const int u8_act = quant_batch_u8_act;
  const unsigned n_groups = n_rows >> 2;

  for (unsigned bi = 0u; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    int first_bi = (bi == 0u);

    for (unsigned g = 0u; g < n_groups; g++) {
      unsigned m = g << 2;
      const Q6kTile4Blk *blk = base_blk + (size_t)g * nb + bi;
      if (bi + 1u < nb) {
        const uint8_t *nxt = (const uint8_t *)(blk + 1);
        __builtin_prefetch(nxt + 0, 0, 2);
        __builtin_prefetch(nxt + 256, 0, 2);
        __builtin_prefetch(nxt + 512, 0, 2);
        __builtin_prefetch(nxt + 768, 0, 2);
      }
      _mm_store_ps(dw + m, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d)));
      _mm512_store_si512((void *)sc[m],
                         _mm512_loadu_si512((const void *)blk->scales));
      amx_q6k_unpack_row_sb(blk->ql[0], blk->qh[0], m + 0u, m4, m30, sh_lo,
                            sh_hi, w_sb);
      amx_q6k_unpack_row_sb(blk->ql[1], blk->qh[1], m + 1u, m4, m30, sh_lo,
                            sh_hi, w_sb);
      amx_q6k_unpack_row_sb(blk->ql[2], blk->qh[2], m + 2u, m4, m30, sh_lo,
                            sh_hi, w_sb);
      amx_q6k_unpack_row_sb(blk->ql[3], blk->qh[3], m + 3u, m4, m30, sh_lo,
                            sh_hi, w_sb);
    }

    amx_q6k_run_superblock(w_sb, sc, dw, qs_row, d_row, n_rows, batch_n,
                           first_bi, u8_act, x_strip, bs32, c0, c1, c2, c3,
                           sumi, out_tile);
  }

  _tile_release();
}

#endif // AIAH_ENABLE_Q6_K

#if AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q5_K

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_q4k_unpack(const uint8_t *qs, __m512i m4, __m512i *u0, __m512i *u1,
               __m512i *u2, __m512i *u3) {
  __m512i q0 = _mm512_loadu_si512((const void *)(qs + 0));
  __m512i q1 = _mm512_loadu_si512((const void *)(qs + 64));
  __m512i l0 = _mm512_and_si512(q0, m4);
  __m512i h0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), m4);
  __m512i l1 = _mm512_and_si512(q1, m4);
  __m512i h1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), m4);
  *u0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_castsi512_si256(l0)),
                           _mm512_castsi512_si256(h0), 1);
  *u1 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm512_extracti64x4_epi64(l0, 1)),
      _mm512_extracti64x4_epi64(h0, 1), 1);
  *u2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_castsi512_si256(l1)),
                           _mm512_castsi512_si256(h1), 1);
  *u3 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm512_extracti64x4_epi64(l1, 1)),
      _mm512_extracti64x4_epi64(h1, 1), 1);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_q5k_unpack(const uint8_t *qh_ptr, const uint8_t *qs_ptr, __m512i m4,
               __m512i *u0, __m512i *u1, __m512i *u2, __m512i *u3) {
  amx_q4k_unpack(qs_ptr, m4, u0, u1, u2, u3);
  __m256i qh256 = _mm256_loadu_si256((const __m256i *)qh_ptr);
  __m512i qh512 = _mm512_broadcast_i64x4(qh256);
  const __m512i v16 = _mm512_set1_epi8(16);
  const __m512i mk0 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02),
      1);
  const __m512i mk1 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08),
      1);
  const __m512i mk2 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20),
      1);
  const __m512i mk3 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_set1_epi8(0x40)),
      _mm256_set1_epi8((char)0x80), 1);
  *u0 = _mm512_mask_add_epi8(*u0, _mm512_test_epi8_mask(qh512, mk0), *u0, v16);
  *u1 = _mm512_mask_add_epi8(*u1, _mm512_test_epi8_mask(qh512, mk1), *u1, v16);
  *u2 = _mm512_mask_add_epi8(*u2, _mm512_test_epi8_mask(qh512, mk2), *u2, v16);
  *u3 = _mm512_mask_add_epi8(*u3, _mm512_test_epi8_mask(qh512, mk3), *u3, v16);
}

// Configure palette 1 AMX tiles for Q4_K / Q5_K:
//   tmm0, tmm1:             n_rows x 64 B  (int32 accumulators, 16 tokens)
//   tmm2, tmm3, tmm6, tmm7: n_rows x 32 B  (4 sub-blocks of 32 uint8 weights)
//   tmm4, tmm5:             8 x 64 B       (VNNI-packed int8 activations)
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,amx-tile,"
                      "amx-int8"))) static inline void
amx_q45k_load_tilecfg(unsigned n_rows) {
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
  cfg.colsb[6] = 32u;
  cfg.rows[6] = (uint8_t)n_rows;
  cfg.colsb[7] = 32u;
  cfg.rows[7] = (uint8_t)n_rows;
  _tile_loadconfig(&cfg);
}

// Transpose up to 16 tokens of linear int8 activations (256 elements/token)
// into 8 canonical 8x64 B AMX VNNI B-operand tiles x_strip[sb][0..7][0..63]
// (each sb = 32 elements = 8 dwords x 16 tokens).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_pack_x_q45k_strip(const int8_t (*__restrict__ qs_row)[256], unsigned b0,
                      unsigned nb_tok, int8_t x_strip[8][8][64]) {
  const __m512i z = _mm512_setzero_si512();
  for (unsigned q = 0u; q < 4u; q++) {
    unsigned q_off = q * 64u;
    unsigned sb_base = q * 2u;
    __m512i w[4][4];
    for (unsigned g = 0u; g < 4u; g++) {
      unsigned base_n = g * 4u;
      __m512i v0 =
          (base_n + 0u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 0u] + q_off))
              : z;
      __m512i v1 =
          (base_n + 1u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 1u] + q_off))
              : z;
      __m512i v2 =
          (base_n + 2u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 2u] + q_off))
              : z;
      __m512i v3 =
          (base_n + 3u < nb_tok)
              ? _mm512_load_si512(
                    (const void *)(qs_row[b0 + base_n + 3u] + q_off))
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
      _mm512_store_si512((void *)x_strip[sb_base + 0u][j + 0u],
                         _mm512_shuffle_i64x2(t01_lo, t23_lo, 0x88));
      _mm512_store_si512((void *)x_strip[sb_base + 0u][j + 4u],
                         _mm512_shuffle_i64x2(t01_lo, t23_lo, 0xdd));
      __m512i t01_hi = _mm512_shuffle_i64x2(a, b, 0xee);
      __m512i t23_hi = _mm512_shuffle_i64x2(c, d, 0xee);
      _mm512_store_si512((void *)x_strip[sb_base + 1u][j + 0u],
                         _mm512_shuffle_i64x2(t01_hi, t23_hi, 0x88));
      _mm512_store_si512((void *)x_strip[sb_base + 1u][j + 4u],
                         _mm512_shuffle_i64x2(t01_hi, t23_hi, 0xdd));
    }
  }
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
amx_q45k_unpack_scales_row(const uint8_t *q, uint8_t sc_out[8],
                           uint8_t mn_out[8]) {
  uint32_t q0, q1, q2;
  __builtin_memcpy(&q0, q + 0u, 4u);
  __builtin_memcpy(&q1, q + 4u, 4u);
  __builtin_memcpy(&q2, q + 8u, 4u);
  uint32_t sc_lo = q0 & 0x3f3f3f3fu;
  uint32_t sc_hi = (q2 & 0x0f0f0f0fu) | ((q0 >> 2) & 0x30303030u);
  uint32_t mn_lo = q1 & 0x3f3f3f3fu;
  uint32_t mn_hi = ((q2 >> 4) & 0x0f0f0f0fu) | ((q1 >> 2) & 0x30303030u);
  __builtin_memcpy(sc_out + 0u, &sc_lo, 4u);
  __builtin_memcpy(sc_out + 4u, &sc_hi, 4u);
  __builtin_memcpy(mn_out + 0u, &mn_lo, 4u);
  __builtin_memcpy(mn_out + 4u, &mn_hi, 4u);
}

// Shared AMX-INT8 super-block compute core for Q4_K & Q5_K.
// Strictly 0-ULP non-FMA FP32 accumulation matching q45k_vnni_2rows_strip_body.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,amx-tile,"
                      "amx-int8"))) static inline void
amx_q45k_run_superblock(
    const uint8_t w_sb[8][16][32], const uint8_t sc[16][8],
    const uint8_t mn[16][8], const float dw[16], const float dmw[16],
    const int8_t (*__restrict__ qs_row)[256],
    const int16_t (*__restrict__ bs_row)[16], const float *__restrict__ d_row,
    unsigned n_rows, unsigned batch_n, int first_bi, int8_t x_strip[8][8][64],
    int32_t c0[16][16], int32_t c1[16][16], int32_t c2[16][16],
    int32_t c3[16][16], int32_t sumq[16][16], int32_t bsum32[8][16],
    float out_tile[][AIAH_PREFILL_BATCH]) {
  const __m512 fzero = _mm512_setzero_ps();
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned nb_tok = (batch_n - b0 >= 16u) ? 16u : (batch_n - b0);
    amx_pack_x_q45k_strip(qs_row, b0, nb_tok, x_strip);

    for (unsigned sb = 0u; sb < 8u; sb++) {
      for (unsigned t = 0u; t < nb_tok; t++) {
        bsum32[sb][t] = (int32_t)bs_row[b0 + t][2u * sb] +
                        (int32_t)bs_row[b0 + t][2u * sb + 1u];
      }
      for (unsigned t = nb_tok; t < 16u; t++) {
        bsum32[sb][t] = 0;
      }
    }

    for (unsigned h = 0u; h < 2u; h++) {
      unsigned sb0 = h * 4u;
      _tile_loadd(2, w_sb[sb0 + 0u], 32);
      _tile_loadd(3, w_sb[sb0 + 1u], 32);
      _tile_loadd(6, w_sb[sb0 + 2u], 32);
      _tile_loadd(7, w_sb[sb0 + 3u], 32);

      _tile_zero(0);
      _tile_loadd(4, x_strip[sb0 + 0u], 64);
      _tile_dpbusd(0, 2, 4);

      _tile_zero(1);
      _tile_loadd(5, x_strip[sb0 + 1u], 64);
      _tile_dpbusd(1, 3, 5);

      _tile_stored(0, c0, 64);
      _tile_stored(1, c1, 64);

      _tile_zero(0);
      _tile_loadd(4, x_strip[sb0 + 2u], 64);
      _tile_dpbusd(0, 6, 4);

      _tile_zero(1);
      _tile_loadd(5, x_strip[sb0 + 3u], 64);
      _tile_dpbusd(1, 7, 5);

      _tile_stored(0, c2, 64);
      _tile_stored(1, c3, 64);

      if (h == 0u) {
        for (unsigned m = 0u; m < n_rows; m++) {
          __m512i p0 = _mm512_mullo_epi32(
              _mm512_load_si512((const void *)c0[m]),
              _mm512_set1_epi32((int32_t)sc[m][0]));
          __m512i p1 = _mm512_mullo_epi32(
              _mm512_load_si512((const void *)c1[m]),
              _mm512_set1_epi32((int32_t)sc[m][1]));
          __m512i p2 = _mm512_mullo_epi32(
              _mm512_load_si512((const void *)c2[m]),
              _mm512_set1_epi32((int32_t)sc[m][2]));
          __m512i p3 = _mm512_mullo_epi32(
              _mm512_load_si512((const void *)c3[m]),
              _mm512_set1_epi32((int32_t)sc[m][3]));
          _mm512_store_si512(
              (void *)sumq[m],
              _mm512_add_epi32(_mm512_add_epi32(p0, p1),
                               _mm512_add_epi32(p2, p3)));
        }
      } else {
        __m512i bs0 = _mm512_load_si512((const void *)bsum32[0]);
        __m512i bs1 = _mm512_load_si512((const void *)bsum32[1]);
        __m512i bs2 = _mm512_load_si512((const void *)bsum32[2]);
        __m512i bs3 = _mm512_load_si512((const void *)bsum32[3]);
        __m512i bs4 = _mm512_load_si512((const void *)bsum32[4]);
        __m512i bs5 = _mm512_load_si512((const void *)bsum32[5]);
        __m512i bs6 = _mm512_load_si512((const void *)bsum32[6]);
        __m512i bs7 = _mm512_load_si512((const void *)bsum32[7]);
        if (__builtin_expect(nb_tok == 16u, 1)) {
          __m512 v_d = _mm512_loadu_ps(d_row + b0);
          for (unsigned m = 0u; m < n_rows; m++) {
            __m512i p0 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c0[m]),
                _mm512_set1_epi32((int32_t)sc[m][4]));
            __m512i p1 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c1[m]),
                _mm512_set1_epi32((int32_t)sc[m][5]));
            __m512i p2 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c2[m]),
                _mm512_set1_epi32((int32_t)sc[m][6]));
            __m512i p3 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c3[m]),
                _mm512_set1_epi32((int32_t)sc[m][7]));
            __m512i sq = _mm512_add_epi32(
                _mm512_load_si512((const void *)sumq[m]),
                _mm512_add_epi32(_mm512_add_epi32(p0, p1),
                                 _mm512_add_epi32(p2, p3)));
            __m512i sm0 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs0, _mm512_set1_epi32((int32_t)mn[m][0])),
                _mm512_mullo_epi32(bs1, _mm512_set1_epi32((int32_t)mn[m][1])));
            __m512i sm1 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs2, _mm512_set1_epi32((int32_t)mn[m][2])),
                _mm512_mullo_epi32(bs3, _mm512_set1_epi32((int32_t)mn[m][3])));
            __m512i sm2 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs4, _mm512_set1_epi32((int32_t)mn[m][4])),
                _mm512_mullo_epi32(bs5, _mm512_set1_epi32((int32_t)mn[m][5])));
            __m512i sm3 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs6, _mm512_set1_epi32((int32_t)mn[m][6])),
                _mm512_mullo_epi32(bs7, _mm512_set1_epi32((int32_t)mn[m][7])));
            __m512i sm = _mm512_add_epi32(_mm512_add_epi32(sm0, sm1),
                                          _mm512_add_epi32(sm2, sm3));
            __m512 tq = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_set1_ps(dw[m]), v_d),
                _mm512_cvtepi32_ps(sq));
            __m512 tm = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_set1_ps(dmw[m]), v_d),
                _mm512_cvtepi32_ps(sm));
            __m512 term = _mm512_sub_ps(tq, tm);
            __m512 acc = first_bi
                             ? _mm512_add_ps(fzero, term)
                             : _mm512_add_ps(_mm512_loadu_ps(out_tile[m] + b0),
                                             term);
            _mm512_storeu_ps(out_tile[m] + b0, acc);
          }
        } else {
          __mmask16 mask = (__mmask16)((1u << nb_tok) - 1u);
          __m512 v_d = _mm512_maskz_loadu_ps(mask, d_row + b0);
          for (unsigned m = 0u; m < n_rows; m++) {
            __m512i p0 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c0[m]),
                _mm512_set1_epi32((int32_t)sc[m][4]));
            __m512i p1 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c1[m]),
                _mm512_set1_epi32((int32_t)sc[m][5]));
            __m512i p2 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c2[m]),
                _mm512_set1_epi32((int32_t)sc[m][6]));
            __m512i p3 = _mm512_mullo_epi32(
                _mm512_load_si512((const void *)c3[m]),
                _mm512_set1_epi32((int32_t)sc[m][7]));
            __m512i sq = _mm512_add_epi32(
                _mm512_load_si512((const void *)sumq[m]),
                _mm512_add_epi32(_mm512_add_epi32(p0, p1),
                                 _mm512_add_epi32(p2, p3)));
            __m512i sm0 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs0, _mm512_set1_epi32((int32_t)mn[m][0])),
                _mm512_mullo_epi32(bs1, _mm512_set1_epi32((int32_t)mn[m][1])));
            __m512i sm1 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs2, _mm512_set1_epi32((int32_t)mn[m][2])),
                _mm512_mullo_epi32(bs3, _mm512_set1_epi32((int32_t)mn[m][3])));
            __m512i sm2 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs4, _mm512_set1_epi32((int32_t)mn[m][4])),
                _mm512_mullo_epi32(bs5, _mm512_set1_epi32((int32_t)mn[m][5])));
            __m512i sm3 = _mm512_add_epi32(
                _mm512_mullo_epi32(bs6, _mm512_set1_epi32((int32_t)mn[m][6])),
                _mm512_mullo_epi32(bs7, _mm512_set1_epi32((int32_t)mn[m][7])));
            __m512i sm = _mm512_add_epi32(_mm512_add_epi32(sm0, sm1),
                                          _mm512_add_epi32(sm2, sm3));
            __m512 tq = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_set1_ps(dw[m]), v_d),
                _mm512_cvtepi32_ps(sq));
            __m512 tm = _mm512_mul_ps(
                _mm512_mul_ps(_mm512_set1_ps(dmw[m]), v_d),
                _mm512_cvtepi32_ps(sm));
            __m512 term = _mm512_sub_ps(tq, tm);
            __m512 acc =
                first_bi
                    ? _mm512_add_ps(fzero, term)
                    : _mm512_add_ps(
                          _mm512_maskz_loadu_ps(mask, out_tile[m] + b0), term);
            _mm512_mask_storeu_ps(out_tile[m] + b0, mask, acc);
          }
        }
      }
    }
  }
}

#endif // AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q5_K

#if AIAH_ENABLE_Q4_K
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,amx-tile,"
                      "amx-int8"))) AIAH_API void
dot_q4_k_tile_batch_amx_int8(const uint8_t *__restrict__ base, size_t row_bytes,
                             unsigned n_rows, unsigned width, unsigned batch_n,
                             float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (nb == 0u || batch_n == 0u || (n_rows != 16u && n_rows != 8u))
    return;
  if (batch_n > AIAH_PREFILL_BATCH)
    batch_n = AIAH_PREFILL_BATCH;

  amx_q45k_load_tilecfg(n_rows);

  uint8_t w_sb[8][16][32] __attribute__((aligned(64)));
  uint8_t sc[16][8] __attribute__((aligned(64)));
  uint8_t mn[16][8] __attribute__((aligned(64)));
  float dw[16] __attribute__((aligned(64)));
  float dmw[16] __attribute__((aligned(64)));
  int8_t x_strip[8][8][64] __attribute__((aligned(64)));
  int32_t c0[16][16] __attribute__((aligned(64)));
  int32_t c1[16][16] __attribute__((aligned(64)));
  int32_t c2[16][16] __attribute__((aligned(64)));
  int32_t c3[16][16] __attribute__((aligned(64)));
  int32_t sumq[16][16] __attribute__((aligned(64)));
  int32_t bsum32[8][16] __attribute__((aligned(64)));

  const __m512i m4 = _mm512_set1_epi8(0x0f);

  for (unsigned bi = 0u; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 144u;
    int first_bi = (bi == 0u);

    for (unsigned m = 0u; m < n_rows; m++) {
      const uint8_t *p = base + (size_t)m * row_bytes + boff;
      if (bi + 1u < nb) {
        __builtin_prefetch(p + 144, 0, 2);
        __builtin_prefetch(p + 208, 0, 2);
      }
      uint16_t d_bits, dm_bits;
      __builtin_memcpy(&d_bits, p + 0u, 2u);
      __builtin_memcpy(&dm_bits, p + 2u, 2u);
      dw[m] = f16_to_f32_f16c(d_bits);
      dmw[m] = f16_to_f32_f16c(dm_bits);
      amx_q45k_unpack_scales_row(p + 4u, sc[m], mn[m]);
      __m512i u0, u1, u2, u3;
      amx_q4k_unpack(p + 16u, m4, &u0, &u1, &u2, &u3);
      _mm256_store_si256((__m256i *)w_sb[0][m], _mm512_castsi512_si256(u0));
      _mm256_store_si256((__m256i *)w_sb[1][m],
                         _mm512_extracti64x4_epi64(u0, 1));
      _mm256_store_si256((__m256i *)w_sb[2][m], _mm512_castsi512_si256(u1));
      _mm256_store_si256((__m256i *)w_sb[3][m],
                         _mm512_extracti64x4_epi64(u1, 1));
      _mm256_store_si256((__m256i *)w_sb[4][m], _mm512_castsi512_si256(u2));
      _mm256_store_si256((__m256i *)w_sb[5][m],
                         _mm512_extracti64x4_epi64(u2, 1));
      _mm256_store_si256((__m256i *)w_sb[6][m], _mm512_castsi512_si256(u3));
      _mm256_store_si256((__m256i *)w_sb[7][m],
                         _mm512_extracti64x4_epi64(u3, 1));
    }

    amx_q45k_run_superblock(w_sb, sc, mn, dw, dmw, qs_row, bs_row, d_row,
                            n_rows, batch_n, first_bi, x_strip, c0, c1, c2, c3,
                            sumq, bsum32, out_tile);
  }

  _tile_release();
}
#endif // AIAH_ENABLE_Q4_K

#if AIAH_ENABLE_Q5_K
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,amx-tile,"
                      "amx-int8"))) AIAH_API void
dot_q5_k_tile_batch_amx_int8(const uint8_t *__restrict__ base, size_t row_bytes,
                             unsigned n_rows, unsigned width, unsigned batch_n,
                             float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (nb == 0u || batch_n == 0u || (n_rows != 16u && n_rows != 8u))
    return;
  if (batch_n > AIAH_PREFILL_BATCH)
    batch_n = AIAH_PREFILL_BATCH;

  amx_q45k_load_tilecfg(n_rows);

  uint8_t w_sb[8][16][32] __attribute__((aligned(64)));
  uint8_t sc[16][8] __attribute__((aligned(64)));
  uint8_t mn[16][8] __attribute__((aligned(64)));
  float dw[16] __attribute__((aligned(64)));
  float dmw[16] __attribute__((aligned(64)));
  int8_t x_strip[8][8][64] __attribute__((aligned(64)));
  int32_t c0[16][16] __attribute__((aligned(64)));
  int32_t c1[16][16] __attribute__((aligned(64)));
  int32_t c2[16][16] __attribute__((aligned(64)));
  int32_t c3[16][16] __attribute__((aligned(64)));
  int32_t sumq[16][16] __attribute__((aligned(64)));
  int32_t bsum32[8][16] __attribute__((aligned(64)));

  const __m512i m4 = _mm512_set1_epi8(0x0f);

  for (unsigned bi = 0u; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 176u;
    int first_bi = (bi == 0u);

    for (unsigned m = 0u; m < n_rows; m++) {
      const uint8_t *p = base + (size_t)m * row_bytes + boff;
      if (bi + 1u < nb) {
        __builtin_prefetch(p + 176, 0, 2);
        __builtin_prefetch(p + 240, 0, 2);
      }
      uint16_t d_bits, dm_bits;
      __builtin_memcpy(&d_bits, p + 0u, 2u);
      __builtin_memcpy(&dm_bits, p + 2u, 2u);
      dw[m] = f16_to_f32_f16c(d_bits);
      dmw[m] = f16_to_f32_f16c(dm_bits);
      amx_q45k_unpack_scales_row(p + 4u, sc[m], mn[m]);
      __m512i u0, u1, u2, u3;
      amx_q5k_unpack(p + 16u, p + 48u, m4, &u0, &u1, &u2, &u3);
      _mm256_store_si256((__m256i *)w_sb[0][m], _mm512_castsi512_si256(u0));
      _mm256_store_si256((__m256i *)w_sb[1][m],
                         _mm512_extracti64x4_epi64(u0, 1));
      _mm256_store_si256((__m256i *)w_sb[2][m], _mm512_castsi512_si256(u1));
      _mm256_store_si256((__m256i *)w_sb[3][m],
                         _mm512_extracti64x4_epi64(u1, 1));
      _mm256_store_si256((__m256i *)w_sb[4][m], _mm512_castsi512_si256(u2));
      _mm256_store_si256((__m256i *)w_sb[5][m],
                         _mm512_extracti64x4_epi64(u2, 1));
      _mm256_store_si256((__m256i *)w_sb[6][m], _mm512_castsi512_si256(u3));
      _mm256_store_si256((__m256i *)w_sb[7][m],
                         _mm512_extracti64x4_epi64(u3, 1));
    }

    amx_q45k_run_superblock(w_sb, sc, mn, dw, dmw, qs_row, bs_row, d_row,
                            n_rows, batch_n, first_bi, x_strip, c0, c1, c2, c3,
                            sumq, bsum32, out_tile);
  }

  _tile_release();
}
#endif // AIAH_ENABLE_Q5_K

#if AIAH_ENABLE_Q4_0
// AMX-INT8 Q4_0_4X8 batched GEMM tile kernel (n_rows = 8 or 16, batch_n >= 16).
// Strictly 0-ULP non-FMA FP32 accumulation matching Q4_0_4X8_AVX512_ACC_TOK_PACKED.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,amx-tile,"
                      "amx-int8"))) AIAH_API void
dot_q4_0_4x8_tile_batch_amx_int8(const Q4_0_4x8Blk *__restrict__ base_blk,
                                 unsigned n_rows, unsigned width,
                                 unsigned batch_n, float *__restrict__ out,
                                 unsigned stride) {
  unsigned nb = width >> 5;
  if (nb == 0u || batch_n == 0u || (n_rows != 16u && n_rows != 8u))
    return;
  if (batch_n > AIAH_PREFILL_BATCH)
    batch_n = AIAH_PREFILL_BATCH;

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

  uint8_t w_blk[16][32] __attribute__((aligned(64)));
  float dw[16] __attribute__((aligned(64)));
  int8_t x_blk[8][64] __attribute__((aligned(64)));
  int32_t c0[16][16] __attribute__((aligned(64)));
  int32_t xs_vec[16] __attribute__((aligned(64)));
  float s_vec[16] __attribute__((aligned(64)));

  const unsigned n_groups = n_rows >> 2;
  const __m512 fzero = _mm512_setzero_ps();
  const __m512i z512 = _mm512_setzero_si512();

  for (unsigned bi = 0u; bi < nb; bi++) {
    int first_bi = (bi == 0u);
    for (unsigned g = 0u; g < n_groups; g++) {
      unsigned m = g << 2;
      const Q4_0_4x8Blk *blk = base_blk + (size_t)g * nb + bi;
      if (bi + 1u < nb) {
        __builtin_prefetch((const uint8_t *)(blk + 1u), 0, 2);
      }
      _mm_store_ps(dw + m,
                   _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d)));
      for (unsigned rr = 0u; rr < 4u; rr++) {
        uint64_t lo8, hi8;
        __builtin_memcpy(&lo8, blk->qs + (size_t)rr * 8u, 8u);
        __builtin_memcpy(&hi8, blk->qs + 32u + (size_t)rr * 8u, 8u);
        uint64_t lo_nib_lo = lo8 & 0x0f0f0f0f0f0f0f0full;
        uint64_t lo_nib_hi = hi8 & 0x0f0f0f0f0f0f0f0full;
        uint64_t hi_nib_lo = (lo8 >> 4) & 0x0f0f0f0f0f0f0f0full;
        uint64_t hi_nib_hi = (hi8 >> 4) & 0x0f0f0f0f0f0f0f0full;
        __builtin_memcpy(w_blk[m + rr] + 0u, &lo_nib_lo, 8u);
        __builtin_memcpy(w_blk[m + rr] + 8u, &lo_nib_hi, 8u);
        __builtin_memcpy(w_blk[m + rr] + 16u, &hi_nib_lo, 8u);
        __builtin_memcpy(w_blk[m + rr] + 24u, &hi_nib_hi, 8u);
      }
    }

    _tile_loadd(2, w_blk, 32);

    for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
      unsigned nb_tok = (batch_n - b0 >= 16u) ? 16u : (batch_n - b0);
      __m512i w[4][4];
      for (unsigned g = 0u; g < 4u; g++) {
        unsigned base_n = g * 4u;
        __m256i v0_256 =
            (base_n + 0u < nb_tok)
                ? _mm256_loadu_si256(
                      (const __m256i *)act_q8_0_batch[b0 + base_n + 0u][bi].qs)
                : _mm256_setzero_si256();
        __m256i v1_256 =
            (base_n + 1u < nb_tok)
                ? _mm256_loadu_si256(
                      (const __m256i *)act_q8_0_batch[b0 + base_n + 1u][bi].qs)
                : _mm256_setzero_si256();
        __m256i v2_256 =
            (base_n + 2u < nb_tok)
                ? _mm256_loadu_si256(
                      (const __m256i *)act_q8_0_batch[b0 + base_n + 2u][bi].qs)
                : _mm256_setzero_si256();
        __m256i v3_256 =
            (base_n + 3u < nb_tok)
                ? _mm256_loadu_si256(
                      (const __m256i *)act_q8_0_batch[b0 + base_n + 3u][bi].qs)
                : _mm256_setzero_si256();
        __m512i v0 = _mm512_castsi256_si512(v0_256);
        __m512i v1 = _mm512_castsi256_si512(v1_256);
        __m512i v2 = _mm512_castsi256_si512(v2_256);
        __m512i v3 = _mm512_castsi256_si512(v3_256);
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
        _mm512_store_si512((void *)x_blk[j + 0u],
                           _mm512_shuffle_i64x2(t01_lo, t23_lo, 0x88));
        _mm512_store_si512((void *)x_blk[j + 4u],
                           _mm512_shuffle_i64x2(t01_lo, t23_lo, 0xdd));
      }

      _tile_zero(0);
      _tile_loadd(4, x_blk, 64);
      _tile_dpbusd(0, 2, 4);
      _tile_stored(0, c0, 64);

      for (unsigned t = 0u; t < nb_tok; t++) {
        xs_vec[t] = act_q8_0_xsum_batch[b0 + t][bi] >> 4;
        s_vec[t] = act_q8_0_scale_batch[b0 + t][bi];
      }
      for (unsigned t = nb_tok; t < 16u; t++) {
        xs_vec[t] = 0;
        s_vec[t] = 0.0f;
      }
      __m512i v_xs = _mm512_load_si512((const void *)xs_vec);
      __m512 v_s = _mm512_load_ps(s_vec);
      (void)z512;

      for (unsigned m = 0u; m < n_rows; m++) {
        __m512i s4 =
            _mm512_sub_epi32(_mm512_load_si512((const void *)c0[m]), v_xs);
        __m512 sc = _mm512_mul_ps(_mm512_set1_ps(dw[m]), v_s);
        __m512 term = _mm512_mul_ps(sc, _mm512_cvtepi32_ps(s4));
        float tmp[16] __attribute__((aligned(64)));
        _mm512_store_ps(tmp, first_bi ? _mm512_add_ps(fzero, term) : term);
        for (unsigned t = 0u; t < nb_tok; t++) {
          float *dst = out + (size_t)(b0 + t) * stride + m;
          *dst = first_bi ? tmp[t] : (*dst + tmp[t]);
        }
      }
    }
  }

  _tile_release();
}
#endif // AIAH_ENABLE_Q4_0

#endif // !AIAH_HOST_TEST && AIAH_ENABLE_BATCH_PREFILL && AIAH_DEF_AMX
