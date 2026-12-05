#ifndef AIAH_METAL_KERNEL_QUANT_H
#define AIAH_METAL_KERNEL_QUANT_H

#include "core.h"

enum { QUANT_MAX_WIDTH = 12288, QUANT_Q8K_BLOCKS = QUANT_MAX_WIDTH / 256 };

// Shared activation quantization scratch buffers (aligned for AVX-512/AVX2).
#if AIAH_ENABLE_Q6_K
typedef struct {
  float d;
  int8_t qs[256] __attribute__((aligned(64)));
  int16_t bsums[16] __attribute__((aligned(32)));
} BlockQ8K;

static BlockQ8K act_q8_k_batch[AIAH_PREFILL_BATCH][QUANT_Q8K_BLOCKS]
    __attribute__((aligned(64)));
#define act_q8_k (act_q8_k_batch[0])
#endif

#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
static int8_t act_q8_0_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH]
    __attribute__((aligned(64)));
static float act_q8_0_scale_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32]
    __attribute__((aligned(64)));
#define act_q8_0 (act_q8_0_batch[0])
#define act_q8_0_scale (act_q8_0_scale_batch[0])
#if AIAH_ENABLE_Q4_0
static int32_t act_q4_sum8[QUANT_MAX_WIDTH / 32] __attribute__((aligned(64)));
#endif
#endif

#if AIAH_ENABLE_BF16
static float act_bf16_in[QUANT_MAX_WIDTH];
#endif

#if !defined(AIAH_HOST_TEST) && (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q8_0)
__attribute__((always_inline, target("avx2"))) static inline int32_t
hsum4_lane_epi32_lo(__m128i v) {
  v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
  v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
  return _mm_cvtsi128_si32(v);
}
#endif

// ---------------------------------------------------------------------------
// Q6_K (256-weight super-blocks, 210 bytes: ql[128], qh[64], scales[16], d)
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q6_K
static void dequant_row_q6_k(const uint8_t *p, float *out, unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++) {
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits];
    float *y = out + bi * 256u;
    for (unsigned half = 0; half < 2; half++) {
      for (unsigned l = 0; l < 32; l++) {
        unsigned is = l >> 4;
        int q1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
        y[l + 0] = d * (float)sc[is + 0] * (float)q1;
        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
    p += 210;
  }
}

static inline int nearest_int_q8(float fval) {
  // IEEE-754 round-to-nearest-even matching ggml's nearest_int().
  float val = fval + 12582912.0f;
  return (int)(as_u32(val) & 0x007fffffu) - 0x00400000;
}

static void prepare_q8_k_into(const float *in, BlockQ8K *dst_blocks,
                              unsigned width) {
  // Exact match for ggml's quantize_row_q8_K_ref (signed max, nearest_int).
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++) {
    const float *x = in + bi * 256u;
    float max = 0.0f;
    float amax = 0.0f;
    for (unsigned i = 0; i < 256; i++) {
      float ax = x[i] < 0.0f ? -x[i] : x[i];
      if (ax > amax) {
        amax = ax;
        max = x[i];
      }
    }
    BlockQ8K *dst = &dst_blocks[bi];
    if (amax == 0.0f) {
      dst->d = 0.0f;
      for (unsigned i = 0; i < 256; i++)
        dst->qs[i] = 0;
      for (unsigned s = 0; s < 16; s++)
        dst->bsums[s] = 0;
      continue;
    }
    const float iscale = -127.0f / max;
    for (unsigned s = 0; s < 16; s++) {
      int sum = 0;
      for (unsigned j = 0; j < 16; j++) {
        int q = nearest_int_q8(iscale * x[s * 16 + j]);
        if (q > 127)
          q = 127;
        else if (q < -128)
          q = -128;
        dst->qs[s * 16 + j] = (int8_t)q;
        sum += q;
      }
      dst->bsums[s] = (int16_t)sum;
    }
    dst->d = 1.0f / iscale;
  }
}

static inline void prepare_q8_k(const float *in, unsigned width) {
  prepare_q8_k_into(in, act_q8_k_batch[0], width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static void prepare_q8_k_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  for (unsigned b = 0; b < batch_n; b++)
    prepare_q8_k_into(in_base + (size_t)b * in_stride, act_q8_k_batch[b],
                      width);
}
#endif

static float dot_q6_k_scalar_bx(const uint8_t *p, const BlockQ8K *bx_arr,
                                unsigned width) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    const BlockQ8K *bx = &bx_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits] * bx->d;
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    int32_t isum = 0;
    for (unsigned half = 0; half < 2; half++) {
      int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
      for (unsigned l = 0; l < 16; l++) {
        int u1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4));
        int u2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4));
        int u3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4));
        int u4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4));
        s0 += u1 * qx[l + 0];
        s2 += u2 * qx[l + 32];
        s4 += u3 * qx[l + 64];
        s6 += u4 * qx[l + 96];
      }
      for (unsigned l = 16; l < 32; l++) {
        int u1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4));
        int u2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4));
        int u3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4));
        int u4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4));
        s1 += u1 * qx[l + 0];
        s3 += u2 * qx[l + 32];
        s5 += u3 * qx[l + 64];
        s7 += u4 * qx[l + 96];
      }
      isum += (int32_t)sc[0] * (s0 - 32 * (int32_t)bsums[0]) +
              (int32_t)sc[1] * (s1 - 32 * (int32_t)bsums[1]) +
              (int32_t)sc[2] * (s2 - 32 * (int32_t)bsums[2]) +
              (int32_t)sc[3] * (s3 - 32 * (int32_t)bsums[3]) +
              (int32_t)sc[4] * (s4 - 32 * (int32_t)bsums[4]) +
              (int32_t)sc[5] * (s5 - 32 * (int32_t)bsums[5]) +
              (int32_t)sc[6] * (s6 - 32 * (int32_t)bsums[6]) +
              (int32_t)sc[7] * (s7 - 32 * (int32_t)bsums[7]);
      ql += 64;
      qh += 32;
      sc += 8;
      qx += 128;
      bsums += 8;
    }
    total += d * (float)isum;
    p += 210;
  }
  return total;
}

static inline float dot_q6_k_scalar(const uint8_t *p, unsigned width) {
  return dot_q6_k_scalar_bx(p, act_q8_k_batch[0], width);
}

#ifndef AIAH_HOST_TEST
__attribute__((always_inline, target("avx2"))) static inline int32_t
q6k_avx2_half_dot(__m256i u1, __m256i u2, __m256i u3, __m256i u4,
                  const int8_t *sc, const int8_t *qx, const int16_t *bsums) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256i p1 = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u1, _mm256_load_si256((const __m256i *)(qx + 0))),
      ones16);
  __m256i p2 = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u2, _mm256_load_si256((const __m256i *)(qx + 32))),
      ones16);
  __m256i p3 = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u3, _mm256_load_si256((const __m256i *)(qx + 64))),
      ones16);
  __m256i p4 = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u4, _mm256_load_si256((const __m256i *)(qx + 96))),
      ones16);

  int32_t s0 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p1));
  int32_t s1 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p1, 1));
  int32_t s2 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p2));
  int32_t s3 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p2, 1));
  int32_t s4 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p3));
  int32_t s5 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p3, 1));
  int32_t s6 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p4));
  int32_t s7 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p4, 1));

  return (int32_t)sc[0] * (s0 - 32 * (int32_t)bsums[0]) +
         (int32_t)sc[1] * (s1 - 32 * (int32_t)bsums[1]) +
         (int32_t)sc[2] * (s2 - 32 * (int32_t)bsums[2]) +
         (int32_t)sc[3] * (s3 - 32 * (int32_t)bsums[3]) +
         (int32_t)sc[4] * (s4 - 32 * (int32_t)bsums[4]) +
         (int32_t)sc[5] * (s5 - 32 * (int32_t)bsums[5]) +
         (int32_t)sc[6] * (s6 - 32 * (int32_t)bsums[6]) +
         (int32_t)sc[7] * (s7 - 32 * (int32_t)bsums[7]);
}

__attribute__((target("avx2"))) static float
dot_q6_k_avx2_bx(const uint8_t *p, const BlockQ8K *bx_arr, unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    const BlockQ8K *bx = &bx_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits] * bx->d;
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    int32_t isum = 0;
    for (unsigned half = 0; half < 2; half++) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
      __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);

      __m256i u1 = _mm256_or_si256(
          _mm256_and_si256(ql0, m4),
          _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
      __m256i u2 = _mm256_or_si256(
          _mm256_and_si256(ql1, m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2),
                            4));
      __m256i u3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2),
                            4));
      __m256i u4 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2),
                            4));

      isum += q6k_avx2_half_dot(u1, u2, u3, u4, sc, qx, bsums);
      ql += 64;
      qh += 32;
      sc += 8;
      qx += 128;
      bsums += 8;
    }
    total += d * (float)isum;
    p += 210;
  }
  return total;
}

__attribute__((target("avx2"))) static void
dot_q6_k_2rows_avx2(const uint8_t *p0, const uint8_t *p1, unsigned width,
                    float *out0, float *out1) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  float total0 = 0.0f, total1 = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p0 + 210 * 2, 0, 1);
    __builtin_prefetch(p1 + 210 * 2, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d0_bits, d1_bits;
    __builtin_memcpy(&d0_bits, p0 + 208, sizeof(d0_bits));
    __builtin_memcpy(&d1_bits, p1 + 208, sizeof(d1_bits));
    float d0 = half_value[d0_bits] * bx->d;
    float d1 = half_value[d1_bits] * bx->d;
    const uint8_t *ql_a = p0, *qh_a = p0 + 128;
    const int8_t *sc_a = (const int8_t *)(p0 + 192);
    const uint8_t *ql_b = p1, *qh_b = p1 + 128;
    const int8_t *sc_b = (const int8_t *)(p1 + 192);
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    int32_t isum0 = 0, isum1 = 0;
    for (unsigned half = 0; half < 2; half++) {
      __m256i ql0a = _mm256_loadu_si256((const __m256i *)ql_a);
      __m256i ql1a = _mm256_loadu_si256((const __m256i *)(ql_a + 32));
      __m256i qhva = _mm256_loadu_si256((const __m256i *)qh_a);
      __m256i u1a = _mm256_or_si256(
          _mm256_and_si256(ql0a, m4),
          _mm256_slli_epi16(_mm256_and_si256(qhva, m2), 4));
      __m256i u2a = _mm256_or_si256(
          _mm256_and_si256(ql1a, m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhva, 2), m2),
                            4));
      __m256i u3a = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql0a, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhva, 4), m2),
                            4));
      __m256i u4a = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql1a, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhva, 6), m2),
                            4));
      isum0 += q6k_avx2_half_dot(u1a, u2a, u3a, u4a, sc_a, qx, bsums);

      __m256i ql0b = _mm256_loadu_si256((const __m256i *)ql_b);
      __m256i ql1b = _mm256_loadu_si256((const __m256i *)(ql_b + 32));
      __m256i qhvb = _mm256_loadu_si256((const __m256i *)qh_b);
      __m256i u1b = _mm256_or_si256(
          _mm256_and_si256(ql0b, m4),
          _mm256_slli_epi16(_mm256_and_si256(qhvb, m2), 4));
      __m256i u2b = _mm256_or_si256(
          _mm256_and_si256(ql1b, m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhvb, 2), m2),
                            4));
      __m256i u3b = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql0b, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhvb, 4), m2),
                            4));
      __m256i u4b = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql1b, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhvb, 6), m2),
                            4));
      isum1 += q6k_avx2_half_dot(u1b, u2b, u3b, u4b, sc_b, qx, bsums);

      ql_a += 64;
      qh_a += 32;
      sc_a += 8;
      ql_b += 64;
      qh_b += 32;
      sc_b += 8;
      qx += 128;
      bsums += 8;
    }
    total0 += d0 * (float)isum0;
    total1 += d1 * (float)isum1;
    p0 += 210;
    p1 += 210;
  }
  *out0 = total0;
  *out1 = total1;
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx2"))) static void
dot_q6_k_4tok_avx2(const uint8_t *p, unsigned width, unsigned b0, float *o0,
                   float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  const BlockQ8K *bx0_arr = act_q8_k_batch[b0 + 0];
  const BlockQ8K *bx1_arr = act_q8_k_batch[b0 + 1];
  const BlockQ8K *bx2_arr = act_q8_k_batch[b0 + 2];
  const BlockQ8K *bx3_arr = act_q8_k_batch[b0 + 3];
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    const BlockQ8K *bx0 = &bx0_arr[bi];
    const BlockQ8K *bx1 = &bx1_arr[bi];
    const BlockQ8K *bx2 = &bx2_arr[bi];
    const BlockQ8K *bx3 = &bx3_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = half_value[d_bits];
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    int32_t is0 = 0, is1 = 0, is2 = 0, is3 = 0;
    for (unsigned half = 0; half < 2; half++) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
      __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);

      __m256i u1 = _mm256_or_si256(
          _mm256_and_si256(ql0, m4),
          _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
      __m256i u2 = _mm256_or_si256(
          _mm256_and_si256(ql1, m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2),
                            4));
      __m256i u3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2),
                            4));
      __m256i u4 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
          _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2),
                            4));

      unsigned qoff = half * 128u;
      unsigned boff = half * 8u;
      is0 += q6k_avx2_half_dot(u1, u2, u3, u4, sc, bx0->qs + qoff,
                               bx0->bsums + boff);
      is1 += q6k_avx2_half_dot(u1, u2, u3, u4, sc, bx1->qs + qoff,
                               bx1->bsums + boff);
      is2 += q6k_avx2_half_dot(u1, u2, u3, u4, sc, bx2->qs + qoff,
                               bx2->bsums + boff);
      is3 += q6k_avx2_half_dot(u1, u2, u3, u4, sc, bx3->qs + qoff,
                               bx3->bsums + boff);
      ql += 64;
      qh += 32;
      sc += 8;
    }
    t0 += (dw * bx0->d) * (float)is0;
    t1 += (dw * bx1->d) * (float)is1;
    t2 += (dw * bx2->d) * (float)is2;
    t3 += (dw * bx3->d) * (float)is3;
    p += 210;
  }
  *o0 = t0;
  *o1 = t1;
  *o2 = t2;
  *o3 = t3;
}
#endif

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline int32_t
q6k_vnni_half_dot(__m512i u12, __m512i u34, __m256i sc32, const int8_t *qx,
                  const int16_t *bsums) {
  const __m512i zero = _mm512_setzero_si512();
  __m512i d12 = _mm512_dpbusd_epi32(
      zero, u12, _mm512_load_si512((const void *)(qx + 0)));
  __m512i d34 = _mm512_dpbusd_epi32(
      zero, u34, _mm512_load_si512((const void *)(qx + 64)));

  __m128i l0 = _mm512_extracti32x4_epi32(d12, 0);
  __m128i l1 = _mm512_extracti32x4_epi32(d12, 1);
  __m128i l2 = _mm512_extracti32x4_epi32(d12, 2);
  __m128i l3 = _mm512_extracti32x4_epi32(d12, 3);
  __m128i l4 = _mm512_extracti32x4_epi32(d34, 0);
  __m128i l5 = _mm512_extracti32x4_epi32(d34, 1);
  __m128i l6 = _mm512_extracti32x4_epi32(d34, 2);
  __m128i l7 = _mm512_extracti32x4_epi32(d34, 3);

  __m256i a01 = _mm256_inserti128_si256(_mm256_castsi128_si256(l0), l4, 1);
  __m256i a23 = _mm256_inserti128_si256(_mm256_castsi128_si256(l1), l5, 1);
  __m256i a45 = _mm256_inserti128_si256(_mm256_castsi128_si256(l2), l6, 1);
  __m256i a67 = _mm256_inserti128_si256(_mm256_castsi128_si256(l3), l7, 1);

  __m256i t0 = _mm256_add_epi32(_mm256_unpacklo_epi32(a01, a23),
                                _mm256_unpackhi_epi32(a01, a23));
  __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(a45, a67),
                                _mm256_unpackhi_epi32(a45, a67));
  __m256i sums = _mm256_add_epi32(_mm256_unpacklo_epi64(t0, t1),
                                  _mm256_unpackhi_epi64(t0, t1));

  __m256i bs32 = _mm256_slli_epi32(
      _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)bsums)), 5);
  __m256i weighted = _mm256_mullo_epi32(sc32, _mm256_sub_epi32(sums, bs32));
  __m128i w4 = _mm_add_epi32(_mm256_castsi256_si128(weighted),
                             _mm256_extracti128_si256(weighted, 1));
  return hsum4_lane_epi32_lo(w4);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static float
dot_q6_k_avx512_vnni_bx(const uint8_t *p, const BlockQ8K *bx_arr,
                        unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m2 = _mm512_set1_epi8(0x03);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    const BlockQ8K *bx = &bx_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits] * bx->d;
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    int32_t isum = 0;
    for (unsigned half = 0; half < 2; half++) {
      __m512i qlv = _mm512_loadu_si512((const void *)ql);
      __m256i qh256 = _mm256_loadu_si256((const __m256i *)qh);
      __m512i qh_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256),
                                         _mm256_srli_epi16(qh256, 2), 1);
      __m512i qh_hi = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)),
          _mm256_srli_epi16(qh256, 6), 1);
      __m512i u12 = _mm512_or_si512(
          _mm512_and_si512(qlv, m4),
          _mm512_slli_epi16(_mm512_and_si512(qh_lo, m2), 4));
      __m512i u34 = _mm512_or_si512(
          _mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
          _mm512_slli_epi16(_mm512_and_si512(qh_hi, m2), 4));
      __m256i sc32 =
          _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)sc));
      isum += q6k_vnni_half_dot(u12, u34, sc32, qx, bsums);
      ql += 64;
      qh += 32;
      sc += 8;
      qx += 128;
      bsums += 8;
    }
    total += d * (float)isum;
    p += 210;
  }
  return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q6_k_2rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1, unsigned width,
                           float *out0, float *out1) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m2 = _mm512_set1_epi8(0x03);
  float total0 = 0.0f, total1 = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p0 + 210 * 2, 0, 1);
    __builtin_prefetch(p1 + 210 * 2, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d0_bits, d1_bits;
    __builtin_memcpy(&d0_bits, p0 + 208, sizeof(d0_bits));
    __builtin_memcpy(&d1_bits, p1 + 208, sizeof(d1_bits));
    float d0 = half_value[d0_bits] * bx->d;
    float d1 = half_value[d1_bits] * bx->d;
    const uint8_t *ql_a = p0, *qh_a = p0 + 128;
    const int8_t *sc_a = (const int8_t *)(p0 + 192);
    const uint8_t *ql_b = p1, *qh_b = p1 + 128;
    const int8_t *sc_b = (const int8_t *)(p1 + 192);
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    int32_t isum0 = 0, isum1 = 0;
    for (unsigned half = 0; half < 2; half++) {
      __m512i qlva = _mm512_loadu_si512((const void *)ql_a);
      __m256i qha = _mm256_loadu_si256((const __m256i *)qh_a);
      __m512i qha_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qha),
                                          _mm256_srli_epi16(qha, 2), 1);
      __m512i qha_hi = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_srli_epi16(qha, 4)),
          _mm256_srli_epi16(qha, 6), 1);
      __m512i u12a = _mm512_or_si512(
          _mm512_and_si512(qlva, m4),
          _mm512_slli_epi16(_mm512_and_si512(qha_lo, m2), 4));
      __m512i u34a = _mm512_or_si512(
          _mm512_and_si512(_mm512_srli_epi16(qlva, 4), m4),
          _mm512_slli_epi16(_mm512_and_si512(qha_hi, m2), 4));
      __m256i sc32a =
          _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)sc_a));

      __m512i qlvb = _mm512_loadu_si512((const void *)ql_b);
      __m256i qhb = _mm256_loadu_si256((const __m256i *)qh_b);
      __m512i qhb_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qhb),
                                          _mm256_srli_epi16(qhb, 2), 1);
      __m512i qhb_hi = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_srli_epi16(qhb, 4)),
          _mm256_srli_epi16(qhb, 6), 1);
      __m512i u12b = _mm512_or_si512(
          _mm512_and_si512(qlvb, m4),
          _mm512_slli_epi16(_mm512_and_si512(qhb_lo, m2), 4));
      __m512i u34b = _mm512_or_si512(
          _mm512_and_si512(_mm512_srli_epi16(qlvb, 4), m4),
          _mm512_slli_epi16(_mm512_and_si512(qhb_hi, m2), 4));
      __m256i sc32b =
          _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)sc_b));

      isum0 += q6k_vnni_half_dot(u12a, u34a, sc32a, qx, bsums);
      isum1 += q6k_vnni_half_dot(u12b, u34b, sc32b, qx, bsums);

      ql_a += 64;
      qh_a += 32;
      sc_a += 8;
      ql_b += 64;
      qh_b += 32;
      sc_b += 8;
      qx += 128;
      bsums += 8;
    }
    total0 += d0 * (float)isum0;
    total1 += d1 * (float)isum1;
    p0 += 210;
    p1 += 210;
  }
  *out0 = total0;
  *out1 = total1;
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q6_k_4tok_avx512_vnni(const uint8_t *p, unsigned width, unsigned b0,
                          float *o0, float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m2 = _mm512_set1_epi8(0x03);
  const BlockQ8K *bx0_arr = act_q8_k_batch[b0 + 0];
  const BlockQ8K *bx1_arr = act_q8_k_batch[b0 + 1];
  const BlockQ8K *bx2_arr = act_q8_k_batch[b0 + 2];
  const BlockQ8K *bx3_arr = act_q8_k_batch[b0 + 3];
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    const BlockQ8K *bx0 = &bx0_arr[bi];
    const BlockQ8K *bx1 = &bx1_arr[bi];
    const BlockQ8K *bx2 = &bx2_arr[bi];
    const BlockQ8K *bx3 = &bx3_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = half_value[d_bits];
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    int32_t is0 = 0, is1 = 0, is2 = 0, is3 = 0;
    for (unsigned half = 0; half < 2; half++) {
      __m512i qlv = _mm512_loadu_si512((const void *)ql);
      __m256i qh256 = _mm256_loadu_si256((const __m256i *)qh);
      __m512i qh_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256),
                                         _mm256_srli_epi16(qh256, 2), 1);
      __m512i qh_hi = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)),
          _mm256_srli_epi16(qh256, 6), 1);
      __m512i u12 = _mm512_or_si512(
          _mm512_and_si512(qlv, m4),
          _mm512_slli_epi16(_mm512_and_si512(qh_lo, m2), 4));
      __m512i u34 = _mm512_or_si512(
          _mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
          _mm512_slli_epi16(_mm512_and_si512(qh_hi, m2), 4));
      __m256i sc32 =
          _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)sc));

      unsigned qoff = half * 128u;
      unsigned boff = half * 8u;
      is0 += q6k_vnni_half_dot(u12, u34, sc32, bx0->qs + qoff,
                               bx0->bsums + boff);
      is1 += q6k_vnni_half_dot(u12, u34, sc32, bx1->qs + qoff,
                               bx1->bsums + boff);
      is2 += q6k_vnni_half_dot(u12, u34, sc32, bx2->qs + qoff,
                               bx2->bsums + boff);
      is3 += q6k_vnni_half_dot(u12, u34, sc32, bx3->qs + qoff,
                               bx3->bsums + boff);
      ql += 64;
      qh += 32;
      sc += 8;
    }
    t0 += (dw * bx0->d) * (float)is0;
    t1 += (dw * bx1->d) * (float)is1;
    t2 += (dw * bx2->d) * (float)is2;
    t3 += (dw * bx3->d) * (float)is3;
    p += 210;
  }
  *o0 = t0;
  *o1 = t1;
  *o2 = t2;
  *o3 = t3;
}
#endif
#endif // !AIAH_HOST_TEST

static inline float dot_q6_k_at(const uint8_t *p, unsigned width, unsigned b) {
  const BlockQ8K *bx = act_q8_k_batch[b];
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q6_k_avx512_vnni_bx(p, bx, width);
  if (use_avx2)
    return dot_q6_k_avx2_bx(p, bx, width);
#endif
  return dot_q6_k_scalar_bx(p, bx, width);
}

static inline float dot_q6_k(const uint8_t *p, unsigned width) {
  return dot_q6_k_at(p, width, 0);
}

static inline void dot_q6_k_2rows(const uint8_t *p0, const uint8_t *p1,
                                  unsigned width, float *out0, float *out1) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_2rows_avx512_vnni(p0, p1, width, out0, out1);
    return;
  }
  if (use_avx2) {
    dot_q6_k_2rows_avx2(p0, p1, width, out0, out1);
    return;
  }
#endif
  *out0 = dot_q6_k_scalar_bx(p0, act_q8_k_batch[0], width);
  *out1 = dot_q6_k_scalar_bx(p1, act_q8_k_batch[0], width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q6_k_4tok(const uint8_t *p, unsigned width, unsigned b0,
                                 float *o0, float *o1, float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_4tok_avx512_vnni(p, width, b0, o0, o1, o2, o3);
    return;
  }
  if (use_avx2) {
    dot_q6_k_4tok_avx2(p, width, b0, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_q6_k_scalar_bx(p, act_q8_k_batch[b0 + 0], width);
  *o1 = dot_q6_k_scalar_bx(p, act_q8_k_batch[b0 + 1], width);
  *o2 = dot_q6_k_scalar_bx(p, act_q8_k_batch[b0 + 2], width);
  *o3 = dot_q6_k_scalar_bx(p, act_q8_k_batch[b0 + 3], width);
}
#endif
#endif // AIAH_ENABLE_Q6_K

// ---------------------------------------------------------------------------
// Q8_0 (32-weight blocks, 34 bytes: fp16 d + int8 qs[32])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
static void prepare_q8_0_into(const float *in, int8_t *dst_qs, float *dst_scale,
                              unsigned width) {
  for (unsigned i = 0; i < width; i += 32) {
    float amax = 0.0f;
    for (unsigned j = 0; j < 32; j++) {
      float v = in[i + j] < 0.0f ? -in[i + j] : in[i + j];
      if (v > amax)
        amax = v;
    }
    float scale = amax / 127.0f;
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    dst_scale[i / 32u] = half_value[float_half(scale)];
#if AIAH_ENABLE_Q4_0
    int32_t s8 = 0;
#endif
    for (unsigned j = 0; j < 32; j++) {
      float v = in[i + j] * inv;
      int q = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
      if (q > 127)
        q = 127;
      else if (q < -127)
        q = -127;
      dst_qs[i + j] = (int8_t)q;
#if AIAH_ENABLE_Q4_0
      s8 += q;
#endif
    }
#if AIAH_ENABLE_Q4_0
    act_q4_sum8[i / 32u] = s8 * 8;
#endif
  }
}

static inline void prepare_q8_0(const float *in, unsigned width) {
  prepare_q8_0_into(in, act_q8_0_batch[0], act_q8_0_scale_batch[0], width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static void prepare_q8_0_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  for (unsigned b = 0; b < batch_n; b++)
    prepare_q8_0_into(in_base + (size_t)b * in_stride, act_q8_0_batch[b],
                      act_q8_0_scale_batch[b], width);
}
#endif
#endif

#if AIAH_ENABLE_Q8_0
static float dot_q8_0_scalar_at(const uint8_t *p, const int8_t *x_arr,
                                const float *s_arr, unsigned width) {
  float total = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float scale = half_value[d_bits] * s_arr[i / 32u];
    const int8_t *w = (const int8_t *)(p + 2);
    const int8_t *x = x_arr + i;
    int32_t sum = 0;
    for (unsigned j = 0; j < 32; j++)
      sum += (int32_t)w[j] * (int32_t)x[j];
    total += scale * (float)sum;
    p += 34;
  }
  return total;
}

static inline float dot_q8_0_scalar(const uint8_t *p, unsigned width) {
  return dot_q8_0_scalar_at(p, act_q8_0_batch[0], act_q8_0_scale_batch[0],
                            width);
}

#ifndef AIAH_HOST_TEST
__attribute__((always_inline, target("avx2"))) static inline int32_t
q8_0_avx2_block_sum(__m256i aw, __m256i w, const int8_t *x_ptr) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i x = _mm256_load_si256((const __m256i *)x_ptr);
  __m256i pairs = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
  __m256i sum8 = _mm256_madd_epi16(pairs, ones);
  __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sum8),
                               _mm256_extracti128_si256(sum8, 1));
  return hsum4_lane_epi32_lo(sum4);
}

__attribute__((target("avx2"))) static float
dot_q8_0_avx2_at(const uint8_t *p, const int8_t *x_arr, const float *s_arr,
                 unsigned width) {
  float total = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float scale = half_value[d_bits] * s_arr[i / 32u];
    __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));
    int32_t sum = q8_0_avx2_block_sum(_mm256_abs_epi8(w), w, x_arr + i);
    total += scale * (float)sum;
    p += 34;
  }
  return total;
}

__attribute__((target("avx2"))) static void
dot_q8_0_2rows_avx2(const uint8_t *p0, const uint8_t *p1, unsigned width,
                    float *out0, float *out1) {
  const __m256i ones = _mm256_set1_epi16(1);
  float total0 = 0.0f, total1 = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d0_bits, d1_bits;
    __builtin_memcpy(&d0_bits, p0, sizeof(d0_bits));
    __builtin_memcpy(&d1_bits, p1, sizeof(d1_bits));
    float sx = act_q8_0_scale[i / 32u];
    __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0 + i));

    __m256i w0 = _mm256_loadu_si256((const __m256i *)(p0 + 2));
    __m256i s0_8 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
        ones);
    int32_t s0 = hsum4_lane_epi32_lo(
        _mm_add_epi32(_mm256_castsi256_si128(s0_8),
                      _mm256_extracti128_si256(s0_8, 1)));
    total0 += (half_value[d0_bits] * sx) * (float)s0;

    __m256i w1 = _mm256_loadu_si256((const __m256i *)(p1 + 2));
    __m256i s1_8 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
        ones);
    int32_t s1 = hsum4_lane_epi32_lo(
        _mm_add_epi32(_mm256_castsi256_si128(s1_8),
                      _mm256_extracti128_si256(s1_8, 1)));
    total1 += (half_value[d1_bits] * sx) * (float)s1;

    p0 += 34;
    p1 += 34;
  }
  *out0 = total0;
  *out1 = total1;
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx2"))) static void
dot_q8_0_4tok_avx2(const uint8_t *p, unsigned width, unsigned b0, float *o0,
                   float *o1, float *o2, float *o3) {
  const int8_t *x0 = act_q8_0_batch[b0 + 0];
  const int8_t *x1 = act_q8_0_batch[b0 + 1];
  const int8_t *x2 = act_q8_0_batch[b0 + 2];
  const int8_t *x3 = act_q8_0_batch[b0 + 3];
  const float *s0 = act_q8_0_scale_batch[b0 + 0];
  const float *s1 = act_q8_0_scale_batch[b0 + 1];
  const float *s2 = act_q8_0_scale_batch[b0 + 2];
  const float *s3 = act_q8_0_scale_batch[b0 + 3];
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    unsigned bi = i / 32u;
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float dw = half_value[d_bits];
    __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));
    __m256i aw = _mm256_abs_epi8(w);
    t0 += (dw * s0[bi]) * (float)q8_0_avx2_block_sum(aw, w, x0 + i);
    t1 += (dw * s1[bi]) * (float)q8_0_avx2_block_sum(aw, w, x1 + i);
    t2 += (dw * s2[bi]) * (float)q8_0_avx2_block_sum(aw, w, x2 + i);
    t3 += (dw * s3[bi]) * (float)q8_0_avx2_block_sum(aw, w, x3 + i);
    p += 34;
  }
  *o0 = t0;
  *o1 = t1;
  *o2 = t2;
  *o3 = t3;
}
#endif
#endif // !AIAH_HOST_TEST

static inline float dot_q8_0_at(const uint8_t *p, unsigned width, unsigned b) {
#ifndef AIAH_HOST_TEST
  if (use_avx2)
    return dot_q8_0_avx2_at(p, act_q8_0_batch[b], act_q8_0_scale_batch[b],
                            width);
#endif
  return dot_q8_0_scalar_at(p, act_q8_0_batch[b], act_q8_0_scale_batch[b],
                            width);
}

static inline float dot_q8_0(const uint8_t *p, unsigned width) {
  return dot_q8_0_at(p, width, 0);
}

static inline void dot_q8_0_2rows(const uint8_t *p0, const uint8_t *p1,
                                  unsigned width, float *out0, float *out1) {
#ifndef AIAH_HOST_TEST
  if (use_avx2) {
    dot_q8_0_2rows_avx2(p0, p1, width, out0, out1);
    return;
  }
#endif
  *out0 = dot_q8_0_scalar_at(p0, act_q8_0_batch[0], act_q8_0_scale_batch[0],
                             width);
  *out1 = dot_q8_0_scalar_at(p1, act_q8_0_batch[0], act_q8_0_scale_batch[0],
                             width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q8_0_4tok(const uint8_t *p, unsigned width, unsigned b0,
                                 float *o0, float *o1, float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx2) {
    dot_q8_0_4tok_avx2(p, width, b0, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_q8_0_scalar_at(p, act_q8_0_batch[b0 + 0],
                           act_q8_0_scale_batch[b0 + 0], width);
  *o1 = dot_q8_0_scalar_at(p, act_q8_0_batch[b0 + 1],
                           act_q8_0_scale_batch[b0 + 1], width);
  *o2 = dot_q8_0_scalar_at(p, act_q8_0_batch[b0 + 2],
                           act_q8_0_scale_batch[b0 + 2], width);
  *o3 = dot_q8_0_scalar_at(p, act_q8_0_batch[b0 + 3],
                           act_q8_0_scale_batch[b0 + 3], width);
}
#endif
#endif // AIAH_ENABLE_Q8_0

// ---------------------------------------------------------------------------
// Q4_0 (32-weight blocks, 18 bytes: fp16 d + 16 packed nibble bytes)
// Compiled ONLY when AIAH_ENABLE_Q4_0 == 1 (0 bytes in Qwen3.5 ELF).
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q4_0
static void dequant_row_q4_0(const uint8_t *p, float *out, unsigned width) {
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float d = half_value[d_bits];
    p += 2;
    for (unsigned j = 0; j < 16; j++) {
      out[i + j] = (float)((int)(p[j] & 15u) - 8) * d;
      out[i + 16 + j] = (float)((int)(p[j] >> 4) - 8) * d;
    }
    p += 16;
  }
}

static float dot_q4_0_scalar(const uint8_t *p, unsigned width) {
  float total = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float scale = half_value[d_bits] * act_q8_0_scale[i / 32u];
    const uint8_t *q = p + 2;
    const int8_t *x = act_q8_0 + i;
    int32_t sum = 0;
    for (unsigned j = 0; j < 16; j++) {
      sum += ((int)(q[j] & 15u) - 8) * (int)x[j];
      sum += ((int)(q[j] >> 4) - 8) * (int)x[16 + j];
    }
    total += scale * (float)sum;
    p += 18;
  }
  return total;
}

static inline float dot_q4_0(const uint8_t *p, unsigned width) {
  return dot_q4_0_scalar(p, width);
}
#endif // AIAH_ENABLE_Q4_0

// ---------------------------------------------------------------------------
// Unified SMP-parallel matvec & batched GEMM dispatchers
// ---------------------------------------------------------------------------
static Tensor mv_tensor;
static float *mv_output;

static float matvec_row_dot(Tensor t, unsigned row) {
  const uint8_t *p = tensor_row_addr(t, row);
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K)
    return dot_q6_k(p, t.width);
#endif
#if AIAH_ENABLE_Q8_0
  if (t.type == GGML_TYPE_Q8_0)
    return dot_q8_0(p, t.width);
#endif
#if AIAH_ENABLE_Q4_0
  if (t.type == GGML_TYPE_Q4_0)
    return dot_q4_0(p, t.width);
#endif
#if AIAH_ENABLE_BF16
  if (t.type == GGML_TYPE_BF16) {
    const uint16_t *w = (const uint16_t *)p;
    float sum = 0.0f;
    for (unsigned i = 0; i < t.width; i++)
      sum += act_bf16_in[i] * as_float((uint32_t)w[i] << 16);
    return sum;
  }
#endif
  fail();
  return 0.0f;
}

static void matvec_worker(void) {
  Tensor t = mv_tensor;
  float *out = mv_output;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned chunk = rows > 8192u ? 256u : 32u;
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= rows)
      break;
    unsigned end = start + chunk;
    if (end > rows)
      end = rows;
    unsigned r = start;
#if AIAH_ENABLE_Q6_K
    if (t.type == GGML_TYPE_Q6_K) {
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q6_k_2rows(p0, p0 + row_bytes, t.width, &out[r], &out[r + 1u]);
      }
      if (r < end)
        out[r] = dot_q6_k(base + (size_t)r * row_bytes, t.width);
      continue;
    }
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q8_0_2rows(p0, p0 + row_bytes, t.width, &out[r], &out[r + 1u]);
      }
      if (r < end)
        out[r] = dot_q8_0(base + (size_t)r * row_bytes, t.width);
      continue;
    }
#endif
    for (; r < end; r++)
      out[r] = matvec_row_dot(t, r);
  }
}

static void prepare_input_for_type(uint32_t type, const float *in,
                                   unsigned width) {
#if AIAH_ENABLE_Q6_K
  if (type == GGML_TYPE_Q6_K) {
    prepare_q8_k(in, width);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
  if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0) {
    prepare_q8_0(in, width);
    return;
  }
#endif
#if AIAH_ENABLE_BF16
  if (type == GGML_TYPE_BF16) {
    for (unsigned i = 0; i < width; i++)
      act_bf16_in[i] = in[i];
    return;
  }
#endif
  fail();
}

static void matvec_prepared(Tensor t, float *out) {
  mv_tensor = t;
  mv_output = out;
  run_parallel(matvec_worker);
}

static void matvec(Tensor t, const float *in, float *out) {
  prepare_input_for_type(t.type, in, t.width);
  matvec_prepared(t, out);
}

#if AIAH_ENABLE_BATCH_PREFILL
static unsigned mv_batch_n;
static unsigned mv_batch_stride;

static void matvec_batch_worker(void) {
  Tensor t = mv_tensor;
  float *out = mv_output;
  unsigned batch_n = mv_batch_n;
  unsigned stride = mv_batch_stride;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned chunk = rows > 4096u ? 64u : 32u;
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= rows)
      break;
    unsigned end = start + chunk;
    if (end > rows)
      end = rows;
    for (unsigned r = start; r < end; r++) {
      const uint8_t *p = base + (size_t)r * row_bytes;
      unsigned b = 0;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
        for (; b + 3u < batch_n; b += 4u) {
          float o0, o1, o2, o3;
          dot_q6_k_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
          out[(size_t)(b + 0u) * stride + r] = o0;
          out[(size_t)(b + 1u) * stride + r] = o1;
          out[(size_t)(b + 2u) * stride + r] = o2;
          out[(size_t)(b + 3u) * stride + r] = o3;
        }
        for (; b < batch_n; b++)
          out[(size_t)b * stride + r] = dot_q6_k_at(p, t.width, b);
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
        for (; b + 3u < batch_n; b += 4u) {
          float o0, o1, o2, o3;
          dot_q8_0_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
          out[(size_t)(b + 0u) * stride + r] = o0;
          out[(size_t)(b + 1u) * stride + r] = o1;
          out[(size_t)(b + 2u) * stride + r] = o2;
          out[(size_t)(b + 3u) * stride + r] = o3;
        }
        for (; b < batch_n; b++)
          out[(size_t)b * stride + r] = dot_q8_0_at(p, t.width, b);
        continue;
      }
#endif
      fail();
    }
  }
}

static void matvec_batch_prepared(Tensor t, float *out_base,
                                  unsigned out_stride, unsigned batch_n) {
  mv_tensor = t;
  mv_output = out_base;
  mv_batch_n = batch_n;
  mv_batch_stride = out_stride;
  run_parallel(matvec_batch_worker);
}

static void matvec_batch(Tensor t, const float *in_base, unsigned in_stride,
                         float *out_base, unsigned out_stride,
                         unsigned batch_n) {
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K) {
    prepare_q8_k_batch(in_base, in_stride, batch_n, t.width);
    matvec_batch_prepared(t, out_base, out_stride, batch_n);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (t.type == GGML_TYPE_Q8_0) {
    prepare_q8_0_batch(in_base, in_stride, batch_n, t.width);
    matvec_batch_prepared(t, out_base, out_stride, batch_n);
    return;
  }
#endif
  fail();
}
#endif // AIAH_ENABLE_BATCH_PREFILL

#endif
