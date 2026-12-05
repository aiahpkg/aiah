#ifndef AIAH_METAL_KERNEL_QUANT_H
#define AIAH_METAL_KERNEL_QUANT_H

#include "core.h"

enum { QUANT_MAX_WIDTH = 12288, QUANT_Q8K_BLOCKS = QUANT_MAX_WIDTH / 256 };

// Shared activation quantization scratch buffers (aligned for AVX-512/AVX2).
#if AIAH_ENABLE_Q6_K
typedef struct {
  int8_t qs[256] __attribute__((aligned(64)));
  int16_t bsums[16] __attribute__((aligned(32)));
  float d;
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

__attribute__((always_inline, target("avx2"))) static inline int32_t
hsum8_epi32(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                            _mm256_extracti128_si256(v, 1));
  return hsum4_lane_epi32_lo(s);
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
static const float *prep_batch_in;
static unsigned prep_batch_stride;
static unsigned prep_batch_n;
static unsigned prep_batch_width;

static void prepare_q8_k_batch_worker(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= prep_batch_n)
      break;
    prepare_q8_k_into(prep_batch_in + (size_t)b * prep_batch_stride,
                      act_q8_k_batch[b], prep_batch_width);
  }
}

static void prepare_q8_k_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  if (batch_n < 4u || !ap_workers) {
    for (unsigned b = 0; b < batch_n; b++)
      prepare_q8_k_into(in_base + (size_t)b * in_stride, act_q8_k_batch[b],
                        width);
    return;
  }
  prep_batch_in = in_base;
  prep_batch_stride = in_stride;
  prep_batch_n = batch_n;
  prep_batch_width = width;
  run_parallel(prepare_q8_k_batch_worker);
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
// ---------------------------------------------------------------------------
// AVX2 Q6_K: vectorized hadd_epi32 + permute + mullo_epi32 reduction (#6)
// ---------------------------------------------------------------------------
__attribute__((always_inline, target("avx2"))) static inline int32_t
q6k_avx2_half_dot(__m256i u1, __m256i u2, __m256i u3, __m256i u4,
                  __m256i sc32, const int8_t *qx, const int16_t *bsums) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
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

  __m256i p12 = _mm256_hadd_epi32(p1, p2);
  __m256i p34 = _mm256_hadd_epi32(p3, p4);
  __m256i sums = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(p12, p34), perm);
  __m256i bs32 = _mm256_slli_epi32(
      _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)bsums)), 5);
  return hsum8_epi32(_mm256_mullo_epi32(sc32, _mm256_sub_epi32(sums, bs32)));
}

__attribute__((always_inline, target("avx2"))) static inline void
q6k_avx2_unpack_half(const uint8_t *ql, const uint8_t *qh, __m256i m4,
                     __m256i m2, __m256i *u1, __m256i *u2, __m256i *u3,
                     __m256i *u4) {
  __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
  __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
  __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
  *u1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                        _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
  *u2 = _mm256_or_si256(
      _mm256_and_si256(ql1, m4),
      _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
  *u3 = _mm256_or_si256(
      _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
      _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
  *u4 = _mm256_or_si256(
      _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
      _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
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
      __m256i u1, u2, u3, u4;
      q6k_avx2_unpack_half(ql, qh, m4, m2, &u1, &u2, &u3, &u4);
      __m256i sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)sc));
      isum += q6k_avx2_half_dot(u1, u2, u3, u4, sc32, qx, bsums);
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
dot_q6_k_4rows_avx2(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                    const uint8_t *p3, unsigned width, float *o0, float *o1,
                    float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p0 + 210 * 2, 0, 1);
    __builtin_prefetch(p1 + 210 * 2, 0, 1);
    __builtin_prefetch(p2 + 210 * 2, 0, 1);
    __builtin_prefetch(p3 + 210 * 2, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    float bxd = bx->d;
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    int32_t is0 = 0, is1 = 0, is2 = 0, is3 = 0;
    for (unsigned half = 0; half < 2; half++) {
      const int8_t *qx = bx->qs + half * 128u;
      const int16_t *bsums = bx->bsums + half * 8u;
      unsigned qlo = half * 64u, qho = 128u + half * 32u, sco = 192u + half * 8u;
      __m256i u1, u2, u3, u4, sc32;

      q6k_avx2_unpack_half(p0 + qlo, p0 + qho, m4, m2, &u1, &u2, &u3, &u4);
      sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p0 + sco)));
      is0 += q6k_avx2_half_dot(u1, u2, u3, u4, sc32, qx, bsums);

      q6k_avx2_unpack_half(p1 + qlo, p1 + qho, m4, m2, &u1, &u2, &u3, &u4);
      sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p1 + sco)));
      is1 += q6k_avx2_half_dot(u1, u2, u3, u4, sc32, qx, bsums);

      q6k_avx2_unpack_half(p2 + qlo, p2 + qho, m4, m2, &u1, &u2, &u3, &u4);
      sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p2 + sco)));
      is2 += q6k_avx2_half_dot(u1, u2, u3, u4, sc32, qx, bsums);

      q6k_avx2_unpack_half(p3 + qlo, p3 + qho, m4, m2, &u1, &u2, &u3, &u4);
      sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p3 + sco)));
      is3 += q6k_avx2_half_dot(u1, u2, u3, u4, sc32, qx, bsums);
    }
    t0 += (half_value[d0b] * bxd) * (float)is0;
    t1 += (half_value[d1b] * bxd) * (float)is1;
    t2 += (half_value[d2b] * bxd) * (float)is2;
    t3 += (half_value[d3b] * bxd) * (float)is3;
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  *o0 = t0;
  *o1 = t1;
  *o2 = t2;
  *o3 = t3;
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx2"))) static void
dot_q6_k_batch_avx2(const uint8_t *p, unsigned width, unsigned batch_n,
                    float *out_vals) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = half_value[d_bits];
    int32_t isums[AIAH_PREFILL_BATCH];

    // Half 0 unpacked ONCE across all batch_n tokens.
    __m256i u1, u2, u3, u4;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m2, &u1, &u2, &u3, &u4);
    __m256i sc32 =
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 192)));
    for (unsigned b = 0; b < batch_n; b++) {
      const BlockQ8K *bx = &act_q8_k_batch[b][bi];
      isums[b] = q6k_avx2_half_dot(u1, u2, u3, u4, sc32, bx->qs + 0,
                                   bx->bsums + 0);
    }

    // Half 1 unpacked ONCE across all batch_n tokens.
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m2, &u1, &u2, &u3, &u4);
    sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 200)));
    for (unsigned b = 0; b < batch_n; b++) {
      const BlockQ8K *bx = &act_q8_k_batch[b][bi];
      int32_t isum = isums[b] + q6k_avx2_half_dot(u1, u2, u3, u4, sc32,
                                                  bx->qs + 128, bx->bsums + 8);
      out_vals[b] += (dw * bx->d) * (float)isum;
    }
    p += 210;
  }
}
#endif

// ---------------------------------------------------------------------------
// AVX-512 VNNI Q6_K: vpermw + vpackssdw + vpmaddwd (zero vpmulld, 1x unpack)
// ---------------------------------------------------------------------------
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q6k_vnni_unpack_half(const uint8_t *ql, const uint8_t *qh, __m512i m4,
                     __m512i m2, __m512i *u12, __m512i *u34) {
  __m512i qlv = _mm512_loadu_si512((const void *)ql);
  __m256i qh256 = _mm256_loadu_si256((const __m256i *)qh);
  __m512i qh_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256),
                                     _mm256_srli_epi16(qh256, 2), 1);
  __m512i qh_hi = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)),
      _mm256_srli_epi16(qh256, 6), 1);
  *u12 = _mm512_or_si512(_mm512_and_si512(qlv, m4),
                         _mm512_slli_epi16(_mm512_and_si512(qh_lo, m2), 4));
  *u34 = _mm512_or_si512(
      _mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
      _mm512_slli_epi16(_mm512_and_si512(qh_hi, m2), 4));
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q6k_vnni_expand_scales(const int8_t *sc, __m512i *sq01, __m512i *sq23,
                       __m256i *sc16) {
  __m128i raw = _mm_loadu_si128((const __m128i *)sc);
  __m256i s16 = _mm256_cvtepi8_epi16(raw);
  *sc16 = s16;
  __m512i s16z = _mm512_castsi256_si512(s16);
  // Matches in-lane _mm512_packs_epi32(d12, d34) layout:
  // lane L has [d12[4L..4L+3], d34[4L..4L+3]] -> scales [sc[L]x4, sc[4+L]x4].
  const __m512i idx01 = _mm512_setr_epi32(
      0x00000000, 0x00000000, 0x00040004, 0x00040004, 0x00010001, 0x00010001,
      0x00050005, 0x00050005, 0x00020002, 0x00020002, 0x00060006, 0x00060006,
      0x00030003, 0x00030003, 0x00070007, 0x00070007);
  const __m512i idx23 = _mm512_setr_epi32(
      0x00080008, 0x00080008, 0x000c000c, 0x000c000c, 0x00090009, 0x00090009,
      0x000d000d, 0x000d000d, 0x000a000a, 0x000a000a, 0x000e000e, 0x000e000e,
      0x000b000b, 0x000b000b, 0x000f000f, 0x000f000f);
  *sq01 = _mm512_permutexvar_epi16(idx01, s16z);
  *sq23 = _mm512_permutexvar_epi16(idx23, s16z);
}

// Computes 4 int32 lanes whose sum is the exact Q6_K block integer dot product
// (including the -32*sum(sc*bsums) bias). Safe from i16 saturation because
// every vpdpbusd lane is in [-4*63*128, +4*63*127] = [-32256, +32004].
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline __m128i
q6k_vnni_block_x4(__m512i u12_0, __m512i u34_0, __m512i u12_1, __m512i u34_1,
                  __m512i sq01, __m512i sq23, __m256i sc16,
                  const BlockQ8K *bx) {
  const __m512i zero = _mm512_setzero_si512();
  __m512i d0 = _mm512_dpbusd_epi32(
      zero, u12_0, _mm512_load_si512((const void *)(bx->qs + 0)));
  __m512i d1 = _mm512_dpbusd_epi32(
      zero, u34_0, _mm512_load_si512((const void *)(bx->qs + 64)));
  __m512i acc = _mm512_madd_epi16(_mm512_packs_epi32(d0, d1), sq01);

  __m512i d2 = _mm512_dpbusd_epi32(
      zero, u12_1, _mm512_load_si512((const void *)(bx->qs + 128)));
  __m512i d3 = _mm512_dpbusd_epi32(
      zero, u34_1, _mm512_load_si512((const void *)(bx->qs + 192)));
  acc = _mm512_add_epi32(
      acc, _mm512_madd_epi16(_mm512_packs_epi32(d2, d3), sq23));

  __m256i a256 = _mm256_add_epi32(_mm512_castsi512_si256(acc),
                                  _mm512_extracti64x4_epi64(acc, 1));
  __m256i bias = _mm256_slli_epi32(
      _mm256_madd_epi16(sc16, _mm256_load_si256((const __m256i *)bx->bsums)),
      5);
  a256 = _mm256_sub_epi32(a256, bias);
  return _mm_add_epi32(_mm256_castsi256_si128(a256),
                       _mm256_extracti128_si256(a256, 1));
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
    __m512i sq01, sq23, u12_0, u34_0, u12_1, u34_1;
    __m256i sc16;
    q6k_vnni_expand_scales((const int8_t *)(p + 192), &sq01, &sq23, &sc16);
    q6k_vnni_unpack_half(p + 0, p + 128, m4, m2, &u12_0, &u34_0);
    q6k_vnni_unpack_half(p + 64, p + 160, m4, m2, &u12_1, &u34_1);
    __m128i x4 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
                                   bx);
    total += d * (float)hsum4_lane_epi32_lo(x4);
    p += 210;
  }
  return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q6_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m2 = _mm512_set1_epi8(0x03);
  const __m512i zero = _mm512_setzero_si512();
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p0 + 210 * 2, 0, 1);
    __builtin_prefetch(p1 + 210 * 2, 0, 1);
    __builtin_prefetch(p2 + 210 * 2, 0, 1);
    __builtin_prefetch(p3 + 210 * 2, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    __m128 bxd4 = _mm_set1_ps(bx->d);
    __m512i qx0 = _mm512_load_si512((const void *)(bx->qs + 0));
    __m512i qx1 = _mm512_load_si512((const void *)(bx->qs + 64));
    __m512i qx2 = _mm512_load_si512((const void *)(bx->qs + 128));
    __m512i qx3 = _mm512_load_si512((const void *)(bx->qs + 192));
    __m256i bs16 = _mm256_load_si256((const __m256i *)bx->bsums);

    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = _mm_setr_ps(half_value[d0b], half_value[d1b], half_value[d2b],
                             half_value[d3b]);

#define Q6K_VNNI_ROW_X4(ptr, out_x4)                                           \
  do {                                                                         \
    __m512i sq01_, sq23_, u12_, u34_;                                          \
    __m256i sc16_;                                                             \
    q6k_vnni_expand_scales((const int8_t *)((ptr) + 192), &sq01_, &sq23_,      \
                           &sc16_);                                            \
    q6k_vnni_unpack_half((ptr) + 0, (ptr) + 128, m4, m2, &u12_, &u34_);        \
    __m512i acc_ = _mm512_madd_epi16(                                          \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u12_, qx0),               \
                           _mm512_dpbusd_epi32(zero, u34_, qx1)),              \
        sq01_);                                                                \
    q6k_vnni_unpack_half((ptr) + 64, (ptr) + 160, m4, m2, &u12_, &u34_);       \
    acc_ = _mm512_add_epi32(                                                   \
        acc_, _mm512_madd_epi16(                                               \
                  _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u12_, qx2),     \
                                     _mm512_dpbusd_epi32(zero, u34_, qx3)),    \
                  sq23_));                                                     \
    __m256i a256_ = _mm256_add_epi32(_mm512_castsi512_si256(acc_),             \
                                     _mm512_extracti64x4_epi64(acc_, 1));      \
    a256_ = _mm256_sub_epi32(                                                  \
        a256_, _mm256_slli_epi32(_mm256_madd_epi16(sc16_, bs16), 5));          \
    (out_x4) = _mm_add_epi32(_mm256_castsi256_si128(a256_),                    \
                             _mm256_extracti128_si256(a256_, 1));              \
  } while (0)

    __m128i x0, x1, x2, x3;
    Q6K_VNNI_ROW_X4(p0, x0);
    Q6K_VNNI_ROW_X4(p1, x1);
    Q6K_VNNI_ROW_X4(p2, x2);
    Q6K_VNNI_ROW_X4(p3, x3);
#undef Q6K_VNNI_ROW_X4

    __m128i sums4 =
        _mm_hadd_epi32(_mm_hadd_epi32(x0, x1), _mm_hadd_epi32(x2, x3));
    totals = _mm_add_ps(
        totals, _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sums4)));

    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
// Unpacks each 256-weight Q6_K block ONCE across all batch_n <= 32 tokens,
// computing 4 tokens at a time with vpackssdw + vpmaddwd and shared hadd.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q6_k_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *out_vals) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m2 = _mm512_set1_epi8(0x03);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = half_value[d_bits];
    __m128 dw4 = _mm_set1_ps(dw);
    __m512i sq01, sq23, u12_0, u34_0, u12_1, u34_1;
    __m256i sc16;
    q6k_vnni_expand_scales((const int8_t *)(p + 192), &sq01, &sq23, &sc16);
    q6k_vnni_unpack_half(p + 0, p + 128, m4, m2, &u12_0, &u34_0);
    q6k_vnni_unpack_half(p + 64, p + 160, m4, m2, &u12_1, &u34_1);

    unsigned b = 0;
    for (; b + 3u < batch_n; b += 4u) {
      const BlockQ8K *bx0 = &act_q8_k_batch[b + 0u][bi];
      const BlockQ8K *bx1 = &act_q8_k_batch[b + 1u][bi];
      const BlockQ8K *bx2 = &act_q8_k_batch[b + 2u][bi];
      const BlockQ8K *bx3 = &act_q8_k_batch[b + 3u][bi];
      __m128i x0 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23,
                                     sc16, bx0);
      __m128i x1 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23,
                                     sc16, bx1);
      __m128i x2 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23,
                                     sc16, bx2);
      __m128i x3 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23,
                                     sc16, bx3);
      __m128i sums4 =
          _mm_hadd_epi32(_mm_hadd_epi32(x0, x1), _mm_hadd_epi32(x2, x3));
      __m128 d4 =
          _mm_mul_ps(dw4, _mm_setr_ps(bx0->d, bx1->d, bx2->d, bx3->d));
      __m128 t4 = _mm_loadu_ps(out_vals + b);
      t4 = _mm_add_ps(t4, _mm_mul_ps(d4, _mm_cvtepi32_ps(sums4)));
      _mm_storeu_ps(out_vals + b, t4);
    }
    for (; b < batch_n; b++) {
      const BlockQ8K *bx = &act_q8_k_batch[b][bi];
      __m128i x4 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23,
                                     sc16, bx);
      out_vals[b] += (dw * bx->d) * (float)hsum4_lane_epi32_lo(x4);
    }
    p += 210;
  }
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

static inline void dot_q6_k_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_4rows_avx512_vnni(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
  if (use_avx2) {
    dot_q6_k_4rows_avx2(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_q6_k_scalar_bx(p0, act_q8_k_batch[0], width);
  *o1 = dot_q6_k_scalar_bx(p1, act_q8_k_batch[0], width);
  *o2 = dot_q6_k_scalar_bx(p2, act_q8_k_batch[0], width);
  *o3 = dot_q6_k_scalar_bx(p3, act_q8_k_batch[0], width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q6_k_batch_row(const uint8_t *p, unsigned width,
                                      unsigned batch_n, float *out_vals) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_batch_avx512_vnni(p, width, batch_n, out_vals);
    return;
  }
  if (use_avx2) {
    dot_q6_k_batch_avx2(p, width, batch_n, out_vals);
    return;
  }
#endif
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = dot_q6_k_scalar_bx(p, act_q8_k_batch[b], width);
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
static void prepare_q8_0_batch_worker(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= prep_batch_n)
      break;
    prepare_q8_0_into(prep_batch_in + (size_t)b * prep_batch_stride,
                      act_q8_0_batch[b], act_q8_0_scale_batch[b],
                      prep_batch_width);
  }
}

static void prepare_q8_0_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  if (batch_n < 4u || !ap_workers) {
    for (unsigned b = 0; b < batch_n; b++)
      prepare_q8_0_into(in_base + (size_t)b * in_stride, act_q8_0_batch[b],
                        act_q8_0_scale_batch[b], width);
    return;
  }
  prep_batch_in = in_base;
  prep_batch_stride = in_stride;
  prep_batch_n = batch_n;
  prep_batch_width = width;
  run_parallel(prepare_q8_0_batch_worker);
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
  return hsum8_epi32(_mm256_madd_epi16(pairs, ones));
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
    int32_t s0 = hsum8_epi32(_mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
        ones));
    total0 += (half_value[d0_bits] * sx) * (float)s0;

    __m256i w1 = _mm256_loadu_si256((const __m256i *)(p1 + 2));
    int32_t s1 = hsum8_epi32(_mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
        ones));
    total1 += (half_value[d1_bits] * sx) * (float)s1;

    p0 += 34;
    p1 += 34;
  }
  *out0 = total0;
  *out1 = total1;
}

// ---------------------------------------------------------------------------
// AVX-512 VNNI Q8_0: 64 weights (2 blocks) per vpdpbusd, bit-exact (#4)
// ---------------------------------------------------------------------------
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q8_0_vnni_load2(const uint8_t *p, __m512i *aw, __mmask64 *neg, float *dw0,
                float *dw1) {
  uint16_t d0b, d1b;
  __builtin_memcpy(&d0b, p, sizeof(d0b));
  __builtin_memcpy(&d1b, p + 34, sizeof(d1b));
  *dw0 = half_value[d0b];
  *dw1 = half_value[d1b];
  __m256i w0 = _mm256_loadu_si256((const __m256i *)(p + 2));
  __m256i w1 = _mm256_loadu_si256((const __m256i *)(p + 36));
  __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
  *aw = _mm512_abs_epi8(w);
  *neg = _mm512_movepi8_mask(w);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q8_0_vnni_dot2(__m512i aw, __mmask64 neg, __m512i x, int32_t *s0, int32_t *s1) {
  const __m512i zero = _mm512_setzero_si512();
  // x is in [-127, 127], so -x never overflows; when w==0, aw==0 -> 0*x==0.
  __m512i sx = _mm512_mask_sub_epi8(x, neg, zero, x);
  __m512i prod = _mm512_dpbusd_epi32(zero, aw, sx);
  *s0 = hsum8_epi32(_mm512_castsi512_si256(prod));
  *s1 = hsum8_epi32(_mm512_extracti64x4_epi64(prod, 1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static float
dot_q8_0_avx512_vnni_at(const uint8_t *p, const int8_t *x_arr,
                        const float *s_arr, unsigned width) {
  float total = 0.0f;
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    __builtin_prefetch(p + 68 * 2, 0, 1);
    unsigned bi = i / 32u;
    __m512i aw;
    __mmask64 neg;
    float dw0, dw1;
    q8_0_vnni_load2(p, &aw, &neg, &dw0, &dw1);
    __m512i x = _mm512_load_si512((const void *)(x_arr + i));
    int32_t s0, s1;
    q8_0_vnni_dot2(aw, neg, x, &s0, &s1);
    total += (dw0 * s_arr[bi + 0u]) * (float)s0;
    total += (dw1 * s_arr[bi + 1u]) * (float)s1;
    p += 68;
  }
  if (i < width)
    total += dot_q8_0_avx2_at(p, x_arr + i, s_arr + i / 32u, width - i);
  return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q8_0_2rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1, unsigned width,
                           float *out0, float *out1) {
  float t0 = 0.0f, t1 = 0.0f;
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    __builtin_prefetch(p0 + 68 * 2, 0, 1);
    __builtin_prefetch(p1 + 68 * 2, 0, 1);
    unsigned bi = i / 32u;
    float sx0 = act_q8_0_scale[bi + 0u];
    float sx1 = act_q8_0_scale[bi + 1u];
    __m512i x = _mm512_load_si512((const void *)(act_q8_0 + i));

    __m512i aw;
    __mmask64 neg;
    float dw0, dw1;
    int32_t s0, s1;

    q8_0_vnni_load2(p0, &aw, &neg, &dw0, &dw1);
    q8_0_vnni_dot2(aw, neg, x, &s0, &s1);
    t0 += (dw0 * sx0) * (float)s0;
    t0 += (dw1 * sx1) * (float)s1;

    q8_0_vnni_load2(p1, &aw, &neg, &dw0, &dw1);
    q8_0_vnni_dot2(aw, neg, x, &s0, &s1);
    t1 += (dw0 * sx0) * (float)s0;
    t1 += (dw1 * sx1) * (float)s1;

    p0 += 68;
    p1 += 68;
  }
  if (i < width) {
    t0 += dot_q8_0_avx2_at(p0, act_q8_0 + i, act_q8_0_scale + i / 32u,
                           width - i);
    t1 += dot_q8_0_avx2_at(p1, act_q8_0 + i, act_q8_0_scale + i / 32u,
                           width - i);
  }
  *out0 = t0;
  *out1 = t1;
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q8_0_4tok_avx512_vnni(const uint8_t *p, unsigned width, unsigned b0,
                          float *o0, float *o1, float *o2, float *o3) {
  const int8_t *x0 = act_q8_0_batch[b0 + 0];
  const int8_t *x1 = act_q8_0_batch[b0 + 1];
  const int8_t *x2 = act_q8_0_batch[b0 + 2];
  const int8_t *x3 = act_q8_0_batch[b0 + 3];
  const float *sc0 = act_q8_0_scale_batch[b0 + 0];
  const float *sc1 = act_q8_0_scale_batch[b0 + 1];
  const float *sc2 = act_q8_0_scale_batch[b0 + 2];
  const float *sc3 = act_q8_0_scale_batch[b0 + 3];
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    __builtin_prefetch(p + 68 * 2, 0, 1);
    unsigned bi = i / 32u;
    __m512i aw;
    __mmask64 neg;
    float dw0, dw1;
    q8_0_vnni_load2(p, &aw, &neg, &dw0, &dw1);
    int32_t a0, a1;
    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x0 + i)), &a0,
                   &a1);
    t0 += (dw0 * sc0[bi + 0u]) * (float)a0;
    t0 += (dw1 * sc0[bi + 1u]) * (float)a1;

    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x1 + i)), &a0,
                   &a1);
    t1 += (dw0 * sc1[bi + 0u]) * (float)a0;
    t1 += (dw1 * sc1[bi + 1u]) * (float)a1;

    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x2 + i)), &a0,
                   &a1);
    t2 += (dw0 * sc2[bi + 0u]) * (float)a0;
    t2 += (dw1 * sc2[bi + 1u]) * (float)a1;

    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x3 + i)), &a0,
                   &a1);
    t3 += (dw0 * sc3[bi + 0u]) * (float)a0;
    t3 += (dw1 * sc3[bi + 1u]) * (float)a1;

    p += 68;
  }
  if (i < width) {
    t0 += dot_q8_0_avx2_at(p, x0 + i, sc0 + i / 32u, width - i);
    t1 += dot_q8_0_avx2_at(p, x1 + i, sc1 + i / 32u, width - i);
    t2 += dot_q8_0_avx2_at(p, x2 + i, sc2 + i / 32u, width - i);
    t3 += dot_q8_0_avx2_at(p, x3 + i, sc3 + i / 32u, width - i);
  }
  *o0 = t0;
  *o1 = t1;
  *o2 = t2;
  *o3 = t3;
}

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
  if (use_avx512_vnni)
    return dot_q8_0_avx512_vnni_at(p, act_q8_0_batch[b],
                                   act_q8_0_scale_batch[b], width);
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
  if (use_avx512_vnni) {
    dot_q8_0_2rows_avx512_vnni(p0, p1, width, out0, out1);
    return;
  }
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
  if (use_avx512_vnni) {
    dot_q8_0_4tok_avx512_vnni(p, width, b0, o0, o1, o2, o3);
    return;
  }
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
// Unified SMP-parallel matvec, fused SwiGLU, dual Q8_0, and batched GEMMs
// ---------------------------------------------------------------------------
static Tensor mv_tensor;
static Tensor mv_tensor2;
static float *mv_output;
static float *mv_output2;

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
  unsigned chunk = rows > 8192u ? 256u : (rows <= 64u ? 8u : 32u);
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
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q6_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                       p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                       &out[r + 2u], &out[r + 3u]);
      }
      for (; r < end; r++)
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

#if AIAH_ENABLE_Q6_K && AIAH_ENABLE_SWIGLU
static void matvec_swiglu_worker(void) {
  Tensor tg = mv_tensor;
  Tensor tu = mv_tensor2;
  float *out = mv_output;
  unsigned rows = tg.rows;
  size_t row_bytes = tensor_row_bytes(tg.width, tg.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned chunk = 32u;
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= rows)
      break;
    unsigned end = start + chunk;
    if (end > rows)
      end = rows;
    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      float g0, g1, g2, g3, u0, u1, u2, u3;
      const uint8_t *pg = bg + (size_t)r * row_bytes;
      const uint8_t *pu = bu + (size_t)r * row_bytes;
      dot_q6_k_4rows(pg, pg + row_bytes, pg + row_bytes * 2u,
                     pg + row_bytes * 3u, tg.width, &g0, &g1, &g2, &g3);
      dot_q6_k_4rows(pu, pu + row_bytes, pu + row_bytes * 2u,
                     pu + row_bytes * 3u, tu.width, &u0, &u1, &u2, &u3);
      out[r + 0u] = silu_f(g0) * u0;
      out[r + 1u] = silu_f(g1) * u1;
      out[r + 2u] = silu_f(g2) * u2;
      out[r + 3u] = silu_f(g3) * u3;
    }
    for (; r < end; r++) {
      float g = dot_q6_k(bg + (size_t)r * row_bytes, tg.width);
      float u = dot_q6_k(bu + (size_t)r * row_bytes, tu.width);
      out[r] = silu_f(g) * u;
    }
  }
}

static void matvec_swiglu_prepared(Tensor gate_t, Tensor up_t, float *out) {
  mv_tensor = gate_t;
  mv_tensor2 = up_t;
  mv_output = out;
  run_parallel(matvec_swiglu_worker);
}
#endif

#if AIAH_ENABLE_Q8_0
static void matvec_dual_q8_0_worker(void) {
  Tensor t0 = mv_tensor;
  Tensor t1 = mv_tensor2;
  float *out0 = mv_output;
  float *out1 = mv_output2;
  unsigned rows0 = t0.rows;
  unsigned total_rows = rows0 + t1.rows;
  size_t rb0 = tensor_row_bytes(t0.width, t0.type);
  size_t rb1 = tensor_row_bytes(t1.width, t1.type);
  const uint8_t *b0 = weights_base + t0.offset;
  const uint8_t *b1 = weights_base + t1.offset;
  const unsigned chunk = 8u;
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= total_rows)
      break;
    unsigned end = start + chunk;
    if (end > total_rows)
      end = total_rows;
    for (unsigned idx = start; idx < end; idx++) {
      if (idx < rows0) {
        out0[idx] = dot_q8_0(b0 + (size_t)idx * rb0, t0.width);
      } else {
        unsigned r = idx - rows0;
        out1[r] = dot_q8_0(b1 + (size_t)r * rb1, t1.width);
      }
    }
  }
}

static void matvec_dual_q8_0_prepared(Tensor t0, float *out0, Tensor t1,
                                      float *out1) {
  mv_tensor = t0;
  mv_tensor2 = t1;
  mv_output = out0;
  mv_output2 = out1;
  run_parallel(matvec_dual_q8_0_worker);
}
#endif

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
  unsigned chunk = rows > 4096u ? 64u : (rows <= 64u ? 8u : 32u);
  float vals[AIAH_PREFILL_BATCH];
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= rows)
      break;
    unsigned end = start + chunk;
    if (end > rows)
      end = rows;
    for (unsigned r = start; r < end; r++) {
      const uint8_t *p = base + (size_t)r * row_bytes;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
        dot_q6_k_batch_row(p, t.width, batch_n, vals);
        for (unsigned b = 0; b < batch_n; b++)
          out[(size_t)b * stride + r] = vals[b];
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
        unsigned b = 0;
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

#if AIAH_ENABLE_Q6_K && AIAH_ENABLE_SWIGLU
static void matvec_batch_swiglu_worker(void) {
  Tensor tg = mv_tensor;
  Tensor tu = mv_tensor2;
  float *out = mv_output;
  unsigned batch_n = mv_batch_n;
  unsigned stride = mv_batch_stride;
  unsigned rows = tg.rows;
  size_t row_bytes = tensor_row_bytes(tg.width, tg.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned chunk = 32u;
  float gvals[AIAH_PREFILL_BATCH];
  float uvals[AIAH_PREFILL_BATCH];
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= rows)
      break;
    unsigned end = start + chunk;
    if (end > rows)
      end = rows;
    for (unsigned r = start; r < end; r++) {
      dot_q6_k_batch_row(bg + (size_t)r * row_bytes, tg.width, batch_n, gvals);
      dot_q6_k_batch_row(bu + (size_t)r * row_bytes, tu.width, batch_n, uvals);
      for (unsigned b = 0; b < batch_n; b++)
        out[(size_t)b * stride + r] = silu_f(gvals[b]) * uvals[b];
    }
  }
}

static void matvec_batch_swiglu_prepared(Tensor gate_t, Tensor up_t,
                                         float *out_base, unsigned out_stride,
                                         unsigned batch_n) {
  mv_tensor = gate_t;
  mv_tensor2 = up_t;
  mv_output = out_base;
  mv_batch_n = batch_n;
  mv_batch_stride = out_stride;
  run_parallel(matvec_batch_swiglu_worker);
}
#endif

#if AIAH_ENABLE_Q8_0
static void matvec_batch_dual_q8_0_worker(void) {
  Tensor t0 = mv_tensor;
  Tensor t1 = mv_tensor2;
  float *out0 = mv_output;
  float *out1 = mv_output2;
  unsigned batch_n = mv_batch_n;
  unsigned stride = mv_batch_stride;
  unsigned rows0 = t0.rows;
  unsigned total_rows = rows0 + t1.rows;
  size_t rb0 = tensor_row_bytes(t0.width, t0.type);
  size_t rb1 = tensor_row_bytes(t1.width, t1.type);
  const uint8_t *base0 = weights_base + t0.offset;
  const uint8_t *base1 = weights_base + t1.offset;
  const unsigned chunk = 8u;
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= total_rows)
      break;
    unsigned end = start + chunk;
    if (end > total_rows)
      end = total_rows;
    for (unsigned idx = start; idx < end; idx++) {
      const uint8_t *p;
      float *dst;
      unsigned r, width;
      if (idx < rows0) {
        r = idx;
        p = base0 + (size_t)r * rb0;
        dst = out0;
        width = t0.width;
      } else {
        r = idx - rows0;
        p = base1 + (size_t)r * rb1;
        dst = out1;
        width = t1.width;
      }
      unsigned b = 0;
      for (; b + 3u < batch_n; b += 4u) {
        float o0, o1, o2, o3;
        dot_q8_0_4tok(p, width, b, &o0, &o1, &o2, &o3);
        dst[(size_t)(b + 0u) * stride + r] = o0;
        dst[(size_t)(b + 1u) * stride + r] = o1;
        dst[(size_t)(b + 2u) * stride + r] = o2;
        dst[(size_t)(b + 3u) * stride + r] = o3;
      }
      for (; b < batch_n; b++)
        dst[(size_t)b * stride + r] = dot_q8_0_at(p, width, b);
    }
  }
}

static void matvec_batch_dual_q8_0_prepared(Tensor t0, float *out0, Tensor t1,
                                            float *out1, unsigned stride,
                                            unsigned batch_n) {
  mv_tensor = t0;
  mv_tensor2 = t1;
  mv_output = out0;
  mv_output2 = out1;
  mv_batch_n = batch_n;
  mv_batch_stride = stride;
  run_parallel(matvec_batch_dual_q8_0_worker);
}
#endif
#endif // AIAH_ENABLE_BATCH_PREFILL

#endif
