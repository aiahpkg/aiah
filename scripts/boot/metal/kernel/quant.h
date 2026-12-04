#ifndef AIAH_METAL_KERNEL_QUANT_H
#define AIAH_METAL_KERNEL_QUANT_H

#include "core.h"

enum { QUANT_MAX_WIDTH = 12288 };

// Shared activation quantization scratch buffers (aligned for AVX-512/AVX2).
#if AIAH_ENABLE_Q6_K
typedef struct {
  float d;
  int8_t qs[256] __attribute__((aligned(64)));
  int16_t bsums[16] __attribute__((aligned(32)));
} BlockQ8K;

static BlockQ8K act_q8_k[QUANT_MAX_WIDTH / 256] __attribute__((aligned(64)));
#endif

#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
static int8_t act_q8_0[QUANT_MAX_WIDTH] __attribute__((aligned(64)));
static float act_q8_0_scale[QUANT_MAX_WIDTH / 32] __attribute__((aligned(64)));
#if AIAH_ENABLE_Q4_0
static int32_t act_q4_sum8[QUANT_MAX_WIDTH / 32] __attribute__((aligned(64)));
#endif
#endif

#if AIAH_ENABLE_BF16
static float act_bf16_in[QUANT_MAX_WIDTH];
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

static void prepare_q8_k(const float *in, unsigned width) {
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
    BlockQ8K *dst = &act_q8_k[bi];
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

static float dot_q6_k_scalar(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    const BlockQ8K *bx = &act_q8_k[bi];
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

#ifndef AIAH_HOST_TEST
__attribute__((target("avx2"))) static inline int32_t
hsum4_lane_epi32_lo(__m128i v) {
  v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
  v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
  return _mm_cvtsi128_si32(v);
}

__attribute__((target("avx2"))) static float
dot_q6_k_avx2(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m2 = _mm256_set1_epi8(0x03);
  const __m256i ones16 = _mm256_set1_epi16(1);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    const BlockQ8K *bx = &act_q8_k[bi];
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

      __m256i p1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(u1, _mm256_load_si256((const __m256i *)(qx + 0))),
          ones16);
      __m256i p2 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(u2,
                               _mm256_load_si256((const __m256i *)(qx + 32))),
          ones16);
      __m256i p3 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(u3,
                               _mm256_load_si256((const __m256i *)(qx + 64))),
          ones16);
      __m256i p4 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(u4,
                               _mm256_load_si256((const __m256i *)(qx + 96))),
          ones16);

      int32_t s0 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p1));
      int32_t s1 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p1, 1));
      int32_t s2 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p2));
      int32_t s3 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p2, 1));
      int32_t s4 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p3));
      int32_t s5 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p3, 1));
      int32_t s6 = hsum4_lane_epi32_lo(_mm256_castsi256_si128(p4));
      int32_t s7 = hsum4_lane_epi32_lo(_mm256_extracti128_si256(p4, 1));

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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static float
dot_q6_k_avx512_vnni(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m2 = _mm512_set1_epi8(0x03);
  const __m512i zero = _mm512_setzero_si512();
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 210 * 2, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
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
      // Load 64 bytes of ql = [ql[0..31], ql[32..63]] and broadcast qh[0..31]
      // into both 256-bit halves for parallel u1|u2 and u3|u4 unpacking.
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

      __m512i d12 = _mm512_dpbusd_epi32(
          zero, u12, _mm512_load_si512((const void *)(qx + 0)));
      __m512i d34 = _mm512_dpbusd_epi32(
          zero, u34, _mm512_load_si512((const void *)(qx + 64)));

      // Reduce each 128-bit lane (4 int32s = 16 weights) into one int32.
      __m128i l0 = _mm512_extracti32x4_epi32(d12, 0);
      __m128i l1 = _mm512_extracti32x4_epi32(d12, 1);
      __m128i l2 = _mm512_extracti32x4_epi32(d12, 2);
      __m128i l3 = _mm512_extracti32x4_epi32(d12, 3);
      __m128i l4 = _mm512_extracti32x4_epi32(d34, 0);
      __m128i l5 = _mm512_extracti32x4_epi32(d34, 1);
      __m128i l6 = _mm512_extracti32x4_epi32(d34, 2);
      __m128i l7 = _mm512_extracti32x4_epi32(d34, 3);

      // Pairwise transpose & sum 8 lanes -> 8 int32 sub-block sums in one YMM.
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
      __m256i sc32 =
          _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)sc));
      __m256i weighted = _mm256_mullo_epi32(sc32, _mm256_sub_epi32(sums, bs32));
      __m128i w4 = _mm_add_epi32(_mm256_castsi256_si128(weighted),
                                 _mm256_extracti128_si256(weighted, 1));
      isum += hsum4_lane_epi32_lo(w4);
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
#endif

static inline float dot_q6_k(const uint8_t *p, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q6_k_avx512_vnni(p, width);
  if (use_avx2)
    return dot_q6_k_avx2(p, width);
#endif
  return dot_q6_k_scalar(p, width);
}
#endif // AIAH_ENABLE_Q6_K

// ---------------------------------------------------------------------------
// Q8_0 (32-weight blocks, 34 bytes: fp16 d + int8 qs[32])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
static void prepare_q8_0(const float *in, unsigned width) {
  for (unsigned i = 0; i < width; i += 32) {
    float amax = 0.0f;
    for (unsigned j = 0; j < 32; j++) {
      float v = in[i + j] < 0.0f ? -in[i + j] : in[i + j];
      if (v > amax)
        amax = v;
    }
    float scale = amax / 127.0f;
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    act_q8_0_scale[i / 32u] = half_value[float_half(scale)];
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
      act_q8_0[i + j] = (int8_t)q;
#if AIAH_ENABLE_Q4_0
      s8 += q;
#endif
    }
#if AIAH_ENABLE_Q4_0
    act_q4_sum8[i / 32u] = s8 * 8;
#endif
  }
}
#endif

#if AIAH_ENABLE_Q8_0
static float dot_q8_0_scalar(const uint8_t *p, unsigned width) {
  float total = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float scale = half_value[d_bits] * act_q8_0_scale[i / 32u];
    const int8_t *w = (const int8_t *)(p + 2);
    const int8_t *x = act_q8_0 + i;
    int32_t sum = 0;
    for (unsigned j = 0; j < 32; j++)
      sum += (int32_t)w[j] * (int32_t)x[j];
    total += scale * (float)sum;
    p += 34;
  }
  return total;
}

#ifndef AIAH_HOST_TEST
__attribute__((target("avx2"))) static float
dot_q8_0_avx2(const uint8_t *p, unsigned width) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256 total = _mm256_setzero_ps();
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float scale = half_value[d_bits] * act_q8_0_scale[i / 32u];
    __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));
    __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0 + i));
    __m256i pairs =
        _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
    __m256 dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
    total = _mm256_add_ps(total, _mm256_mul_ps(dots, _mm256_set1_ps(scale)));
    p += 34;
  }
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total),
                          _mm256_extractf128_ps(total, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}
#endif

static inline float dot_q8_0(const uint8_t *p, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx2)
    return dot_q8_0_avx2(p, width);
#endif
  return dot_q8_0_scalar(p, width);
}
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
// Unified SMP-parallel matvec dispatcher across active quantization types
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
  unsigned chunk = rows > 8192u ? 256u : 32u;
  for (;;) {
    unsigned start = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
    if (start >= rows)
      break;
    unsigned end = start + chunk;
    if (end > rows)
      end = rows;
    for (unsigned r = start; r < end; r++)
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

#endif
