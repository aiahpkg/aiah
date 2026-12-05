#ifndef AIAH_METAL_KERNEL_QUANT_H
#define AIAH_METAL_KERNEL_QUANT_H

#include "core.h"

enum { QUANT_MAX_WIDTH = 12288, QUANT_Q8K_BLOCKS = QUANT_MAX_WIDTH / 256 };

// Shared activation quantization scratch buffers (aligned for AVX-512/AVX2).
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K
typedef struct {
  int8_t qs[256] __attribute__((aligned(64)));
  int16_t bsums[16] __attribute__((aligned(32)));
  float d;
} BlockQ8K;

// Double-buffered single-token Q8_K activation banks (2 x 15 KiB, L1d-resident)
// so fused producers (e.g. matvec_swiglu_worker) can quantize their output into
// the alternate bank while all vCPUs are still reading the active input bank.
static BlockQ8K act_q8_k_banks[2][QUANT_Q8K_BLOCKS]
    __attribute__((aligned(64)));
static BlockQ8K *act_q8_k = act_q8_k_banks[0];
static BlockQ8K *act_q8_k_alt = act_q8_k_banks[1];
#if AIAH_ENABLE_BATCH_PREFILL
// Transposed [block][token] so all tokens for block bi are contiguous in L1d.
static BlockQ8K act_q8_k_batch[QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
// Pre-widened int16 activations [block][token][256] for pure vpdpwssd Q6_K GEMM
// (zero vpmovsxbw/vpackssdw/vpmaddwd/bsums in the prefill inner loop).
static int16_t act_q8_k_batch_qs16[QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH][256]
    __attribute__((aligned(64)));
// Contiguous float scale [block][token] for aligned 4-token SIMD loads.
static float act_q8_k_batch_d[QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
#endif
#endif

#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
enum { QUANT_Q8_0_T_MAX_WIDTH = 4096 };
static int8_t act_q8_0_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH]
    __attribute__((aligned(64)));
static float act_q8_0_scale_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32]
    __attribute__((aligned(64)));
#if AIAH_ENABLE_BATCH_PREFILL && AIAH_ENABLE_Q8_0
// Transposed pre-widened int16 Q8_0 batch [pair64][token][64] (16 KiB per pair
// in L1d) for pure-vpdpwssd K-outer tiled Q8_0 GEMM (zero abs/sign/mask_sub).
static int16_t act_q8_0_t_qs16[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH][64]
    __attribute__((aligned(64)));
static float act_q8_0_t_s0[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
static float act_q8_0_t_s1[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
#endif
#define act_q8_0 (act_q8_0_batch[0])
#define act_q8_0_scale (act_q8_0_scale_batch[0])
#if AIAH_ENABLE_Q4_0
static int32_t act_q4_sum8[QUANT_MAX_WIDTH / 32] __attribute__((aligned(64)));
#endif
#endif

#if AIAH_ENABLE_BF16
static float act_bf16_in[QUANT_MAX_WIDTH];
#endif

#if !defined(AIAH_HOST_TEST) &&                                                 \
    (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q8_0)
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

// 4x4 transpose-sum: computes [sum(r0), sum(r1), sum(r2), sum(r3)] using 1-uop
// unpack+add instead of microcoded 3-uop _mm_hadd_epi32 (vphaddd).
__attribute__((always_inline, target("avx2"))) static inline __m128i
hsum4x4_epi32(__m128i r0, __m128i r1, __m128i r2, __m128i r3) {
  __m128i t0 = _mm_unpacklo_epi32(r0, r1);
  __m128i t1 = _mm_unpackhi_epi32(r0, r1);
  __m128i t2 = _mm_unpacklo_epi32(r2, r3);
  __m128i t3 = _mm_unpackhi_epi32(r2, r3);
  __m128i s01 = _mm_add_epi32(t0, t1);
  __m128i s23 = _mm_add_epi32(t2, t3);
  __m128i lo = _mm_unpacklo_epi64(s01, s23);
  __m128i hi = _mm_unpackhi_epi64(s01, s23);
  return _mm_add_epi32(lo, hi);
}

__attribute__((always_inline, target("avx2,f16c"))) static inline float
f16_to_f32_f16c(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

__attribute__((always_inline, target("avx2,f16c"))) static inline __m128
f16x4_to_ps_f16c(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
  __m128i v = _mm_setr_epi16((short)a, (short)b, (short)c, (short)d, 0, 0, 0, 0);
  return _mm_cvtph_ps(v);
}

__attribute__((always_inline)) static inline void
prefetch_q6k_block_l2(const uint8_t *p) {
  // A 210-byte Q6_K block spans 4 cache lines (+0, +64, +128, +192).
  // Prefetch into L2 (locality=2 -> prefetcht1) to hide DRAM latency without
  // polluting L1d where act_q8_k / act_q8_k_batch_qs16 reside.
  __builtin_prefetch(p + 0, 0, 2);
  __builtin_prefetch(p + 64, 0, 2);
  __builtin_prefetch(p + 128, 0, 2);
  __builtin_prefetch(p + 192, 0, 2);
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

#ifndef AIAH_HOST_TEST
// Bit-exact AVX-512 Q8_K block quantizer: preserves exact signed-max tie-break
// and IEEE-754 round-to-nearest-even matching prepare_q8_k_block scalar.
__attribute__((target("avx512f,avx512bw,avx512vl"))) static void
prepare_q8_k_block_avx512(const float *x, BlockQ8K *dst, int16_t *qs16_out) {
  const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
  __m512 vm0 = _mm512_setzero_ps();
  __m512 vm1 = _mm512_setzero_ps();
  for (unsigned i = 0; i < 256u; i += 32u) {
    __m512 a0 = _mm512_castsi512_ps(
        _mm512_and_epi32(_mm512_castps_si512(_mm512_loadu_ps(x + i)), abs_mask));
    __m512 a1 = _mm512_castsi512_ps(_mm512_and_epi32(
        _mm512_castps_si512(_mm512_loadu_ps(x + i + 16u)), abs_mask));
    vm0 = _mm512_max_ps(vm0, a0);
    vm1 = _mm512_max_ps(vm1, a1);
  }
  float amax = _mm512_reduce_max_ps(_mm512_max_ps(vm0, vm1));
  if (amax == 0.0f) {
    dst->d = 0.0f;
    __m512i z = _mm512_setzero_si512();
    _mm512_store_si512((void *)(dst->qs + 0), z);
    _mm512_store_si512((void *)(dst->qs + 64), z);
    _mm512_store_si512((void *)(dst->qs + 128), z);
    _mm512_store_si512((void *)(dst->qs + 192), z);
    _mm256_store_si256((__m256i *)dst->bsums, _mm256_setzero_si256());
    if (qs16_out) {
      for (unsigned k = 0; k < 256u; k += 32u)
        _mm512_store_si512((void *)(qs16_out + k), z);
    }
    return;
  }
  __m512 vamax = _mm512_set1_ps(amax);
  float max = amax;
  for (unsigned i = 0; i < 256u; i += 16u) {
    __m512 v = _mm512_loadu_ps(x + i);
    __m512 av = _mm512_castsi512_ps(
        _mm512_and_epi32(_mm512_castps_si512(v), abs_mask));
    __mmask16 eq = _mm512_cmp_ps_mask(av, vamax, _CMP_EQ_OQ);
    if (eq) {
      max = x[i + (unsigned)__builtin_ctz((unsigned)eq)];
      break;
    }
  }
  const float iscale = -127.0f / max;
  const __m512 viscale = _mm512_set1_ps(iscale);
  const __m512i vmin = _mm512_set1_epi32(-128);
  const __m512i vmax = _mm512_set1_epi32(127);
  for (unsigned s = 0; s < 16u; s++) {
    __m512 v = _mm512_mul_ps(viscale, _mm512_loadu_ps(x + s * 16u));
    __m512i q = _mm512_cvtps_epi32(v);
    q = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, q));
    if (qs16_out) {
      _mm256_store_si256((__m256i *)(qs16_out + s * 16u),
                         _mm512_cvtepi32_epi16(q));
    }
    _mm_store_si128((__m128i *)(dst->qs + s * 16u), _mm512_cvtepi32_epi8(q));
    dst->bsums[s] = (int16_t)_mm512_reduce_add_epi32(q);
  }
  dst->d = 1.0f / iscale;
}
#endif

static inline void prepare_q8_k_block_ex(const float *x, BlockQ8K *dst,
                                         int16_t *qs16_out) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    prepare_q8_k_block_avx512(x, dst, qs16_out);
    return;
  }
#endif
  (void)qs16_out;
  // Exact match for ggml's quantize_row_q8_K_ref (signed max, nearest_int).
  float max = 0.0f;
  float amax = 0.0f;
  for (unsigned i = 0; i < 256; i++) {
    float ax = x[i] < 0.0f ? -x[i] : x[i];
    if (ax > amax) {
      amax = ax;
      max = x[i];
    }
  }
  if (amax == 0.0f) {
    dst->d = 0.0f;
    for (unsigned i = 0; i < 256; i++)
      dst->qs[i] = 0;
    for (unsigned s = 0; s < 16; s++)
      dst->bsums[s] = 0;
    return;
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

static inline void prepare_q8_k_block(const float *x, BlockQ8K *dst) {
  prepare_q8_k_block_ex(x, dst, (int16_t *)0);
}

static void prepare_q8_k(const float *in, unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++)
    prepare_q8_k_block(in + bi * 256u, &act_q8_k[bi]);
}

#if AIAH_ENABLE_BATCH_PREFILL
static void prepare_q8_k_batch_slot(const float *in, unsigned b,
                                    unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++) {
    BlockQ8K *dst = &act_q8_k_batch[bi][b];
    prepare_q8_k_block_ex(in + bi * 256u, dst, act_q8_k_batch_qs16[bi][b]);
    act_q8_k_batch_d[bi][b] = dst->d;
  }
}

static const float *prep_batch_in;
static unsigned prep_batch_stride;
static unsigned prep_batch_n;
static unsigned prep_batch_width;

static void prepare_q8_k_batch_worker(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= prep_batch_n)
      break;
    prepare_q8_k_batch_slot(prep_batch_in + (size_t)b * prep_batch_stride, b,
                            prep_batch_width);
  }
}

static void prepare_q8_k_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  if (batch_n < 4u || !ap_workers) {
    for (unsigned b = 0; b < batch_n; b++)
      prepare_q8_k_batch_slot(in_base + (size_t)b * in_stride, b, width);
    return;
  }
  prep_batch_in = in_base;
  prep_batch_stride = in_stride;
  prep_batch_n = batch_n;
  prep_batch_width = width;
  run_parallel(prepare_q8_k_batch_worker);
}
#endif

static inline int32_t q6k_scalar_block(const uint8_t *p, const BlockQ8K *bx) {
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
  return isum;
}

static float dot_q6_k_scalar(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    total += (half_value[d_bits] * bx->d) * (float)q6k_scalar_block(p, bx);
    p += 210;
  }
  return total;
}

#if AIAH_ENABLE_BATCH_PREFILL
static void dot_q6_k_batch_scalar(const uint8_t *p, unsigned width,
                                  unsigned batch_n, float *out_vals) {
  unsigned nb = width / 256u;
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = half_value[d_bits];
    const BlockQ8K *bx_row = act_q8_k_batch[bi];
    for (unsigned b = 0; b < batch_n; b++)
      out_vals[b] +=
          (dw * bx_row[b].d) * (float)q6k_scalar_block(p, &bx_row[b]);
    p += 210;
  }
}
#endif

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
    __builtin_prefetch(p + 210 * 4, 0, 1);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = half_value[d_bits];
    const BlockQ8K *bx_row = act_q8_k_batch[bi];
    int32_t isums[AIAH_PREFILL_BATCH];

    // Half 0 unpacked ONCE across all batch_n tokens (contiguous in L1d).
    __m256i u1, u2, u3, u4;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m2, &u1, &u2, &u3, &u4);
    __m256i sc32 =
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 192)));
    for (unsigned b = 0; b < batch_n; b++) {
      const BlockQ8K *bx = &bx_row[b];
      isums[b] = q6k_avx2_half_dot(u1, u2, u3, u4, sc32, bx->qs + 0,
                                   bx->bsums + 0);
    }

    // Half 1 unpacked ONCE across all batch_n tokens (contiguous in L1d).
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m2, &u1, &u2, &u3, &u4);
    sc32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 200)));
    for (unsigned b = 0; b < batch_n; b++) {
      const BlockQ8K *bx = &bx_row[b];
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
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q6k_vnni_unpack_half(const uint8_t *ql, const uint8_t *qh, __m512i m4,
                     __m512i m30, __m512i *u12, __m512i *u34) {
  __m512i qlv = _mm512_loadu_si512((const void *)ql);
  __m256i qh256 = _mm256_loadu_si256((const __m256i *)qh);
  // Direct bit placement into [5:4] with mask 0x30 eliminates 512-bit slli(4)
  // and turns bits [5:4] into a zero-shift pass-through (14 -> 9 vector ops).
  __m512i qh_lo = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_slli_epi16(qh256, 4)),
      _mm256_slli_epi16(qh256, 2), 1);
  __m512i qh_hi = _mm512_inserti64x4(_mm512_castsi256_si512(qh256),
                                     _mm256_srli_epi16(qh256, 2), 1);
  *u12 = _mm512_or_si512(_mm512_and_si512(qlv, m4),
                         _mm512_and_si512(qh_lo, m30));
  *u34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
                         _mm512_and_si512(qh_hi, m30));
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
q6k_vnni_block_x4_loaded(__m512i u12_0, __m512i u34_0, __m512i u12_1,
                         __m512i u34_1, __m512i sq01, __m512i sq23,
                         __m256i sc16, __m512i qx0, __m512i qx1, __m512i qx2,
                         __m512i qx3, __m256i bs16) {
  const __m512i zero = _mm512_setzero_si512();
  __m512i acc = _mm512_madd_epi16(
      _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u12_0, qx0),
                         _mm512_dpbusd_epi32(zero, u34_0, qx1)),
      sq01);
  acc = _mm512_add_epi32(
      acc, _mm512_madd_epi16(
               _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u12_1, qx2),
                                  _mm512_dpbusd_epi32(zero, u34_1, qx3)),
               sq23));
  __m256i a256 = _mm256_add_epi32(_mm512_castsi512_si256(acc),
                                  _mm512_extracti64x4_epi64(acc, 1));
  a256 = _mm256_sub_epi32(a256,
                          _mm256_slli_epi32(_mm256_madd_epi16(sc16, bs16), 5));
  return _mm_add_epi32(_mm256_castsi256_si128(a256),
                       _mm256_extracti128_si256(a256, 1));
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline __m128i
q6k_vnni_block_x4(__m512i u12_0, __m512i u34_0, __m512i u12_1, __m512i u34_1,
                  __m512i sq01, __m512i sq23, __m256i sc16,
                  const BlockQ8K *bx) {
  return q6k_vnni_block_x4_loaded(
      u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
      _mm512_load_si512((const void *)(bx->qs + 0)),
      _mm512_load_si512((const void *)(bx->qs + 64)),
      _mm512_load_si512((const void *)(bx->qs + 128)),
      _mm512_load_si512((const void *)(bx->qs + 192)),
      _mm256_load_si256((const __m256i *)bx->bsums));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static float
dot_q6_k_avx512_vnni_bx(const uint8_t *p, const BlockQ8K *bx_arr,
                        unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p + 210 * 3);
    const BlockQ8K *bx = &bx_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = f16_to_f32_f16c(d_bits) * bx->d;
    __m512i sq01, sq23, u12_0, u34_0, u12_1, u34_1;
    __m256i sc16;
    q6k_vnni_expand_scales((const int8_t *)(p + 192), &sq01, &sq23, &sc16);
    q6k_vnni_unpack_half(p + 0, p + 128, m4, m30, &u12_0, &u34_0);
    q6k_vnni_unpack_half(p + 64, p + 160, m4, m30, &u12_1, &u34_1);
    __m128i x4 = q6k_vnni_block_x4(u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
                                   bx);
    total += d * (float)hsum4_lane_epi32_lo(x4);
    p += 210;
  }
  return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q6_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p0 + 210 * 3);
    prefetch_q6k_block_l2(p1 + 210 * 3);
    prefetch_q6k_block_l2(p2 + 210 * 3);
    prefetch_q6k_block_l2(p3 + 210 * 3);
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
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);

#define Q6K_VNNI_ROW_X4(ptr, out_x4)                                           \
  do {                                                                         \
    __m512i sq01_, sq23_, u12_0_, u34_0_, u12_1_, u34_1_;                      \
    __m256i sc16_;                                                             \
    q6k_vnni_expand_scales((const int8_t *)((ptr) + 192), &sq01_, &sq23_,      \
                           &sc16_);                                            \
    q6k_vnni_unpack_half((ptr) + 0, (ptr) + 128, m4, m30, &u12_0_, &u34_0_);   \
    q6k_vnni_unpack_half((ptr) + 64, (ptr) + 160, m4, m30, &u12_1_, &u34_1_);  \
    (out_x4) = q6k_vnni_block_x4_loaded(u12_0_, u34_0_, u12_1_, u34_1_, sq01_, \
                                        sq23_, sc16_, qx0, qx1, qx2, qx3,      \
                                        bs16);                                 \
  } while (0)

    __m128i x0, x1, x2, x3;
    Q6K_VNNI_ROW_X4(p0, x0);
    Q6K_VNNI_ROW_X4(p1, x1);
    Q6K_VNNI_ROW_X4(p2, x2);
    Q6K_VNNI_ROW_X4(p3, x3);
#undef Q6K_VNNI_ROW_X4

    __m128i sums4 = hsum4x4_epi32(x0, x1, x2, x3);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sums4), totals);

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
// Unpacks a 256-weight Q6_K super-block into 8 x __m512i pre-scaled signed
// int16 weights w16 = (u6 - 32) * sc in [-4096, +4096] (zero overflow in int16,
// zero saturation in vpdpwssd). Loads all 16 int8 scales once via vpmovsxbw
// and broadcasts scale pairs via vpermw (eliminating 16 scalar movsbl + 16
// vpbroadcastw + 8 vinserti64x4 per block).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q6k_vnni_unpack_w16(const uint8_t *p, __m512i m4, __m512i m30, __m512i c32,
                    __m512i *w0, __m512i *w1, __m512i *w2, __m512i *w3,
                    __m512i *w4, __m512i *w5, __m512i *w6, __m512i *w7) {
  __m512i u12_0, u34_0, u12_1, u34_1;
  q6k_vnni_unpack_half(p + 0, p + 128, m4, m30, &u12_0, &u34_0);
  q6k_vnni_unpack_half(p + 64, p + 160, m4, m30, &u12_1, &u34_1);
  __m512i s16z = _mm512_castsi256_si512(
      _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p + 192))));
  __m512i idx = _mm512_inserti64x4(_mm512_setzero_si512(),
                                   _mm256_set1_epi16(1), 1);
  const __m512i c2 = _mm512_set1_epi16(2);
#define Q6K_SCALE_PAIR(u256, out_w)                                            \
  do {                                                                         \
    *(out_w) = _mm512_mullo_epi16(                                             \
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(u256), c32),                     \
        _mm512_permutexvar_epi16(idx, s16z));                                  \
    idx = _mm512_add_epi16(idx, c2);                                           \
  } while (0)
  Q6K_SCALE_PAIR(_mm512_castsi512_si256(u12_0), w0);
  Q6K_SCALE_PAIR(_mm512_extracti64x4_epi64(u12_0, 1), w1);
  Q6K_SCALE_PAIR(_mm512_castsi512_si256(u34_0), w2);
  Q6K_SCALE_PAIR(_mm512_extracti64x4_epi64(u34_0, 1), w3);
  Q6K_SCALE_PAIR(_mm512_castsi512_si256(u12_1), w4);
  Q6K_SCALE_PAIR(_mm512_extracti64x4_epi64(u12_1, 1), w5);
  Q6K_SCALE_PAIR(_mm512_castsi512_si256(u34_1), w6);
  *w7 = _mm512_mullo_epi16(
      _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u34_1, 1)),
                       c32),
      _mm512_permutexvar_epi16(idx, s16z));
#undef Q6K_SCALE_PAIR
}

__attribute__((always_inline, target("avx512f,avx512vl"))) static inline __m128i
fold512_to_128_epi32(__m512i a) {
  __m256i y = _mm256_add_epi32(_mm512_castsi512_si256(a),
                               _mm512_extracti64x4_epi64(a, 1));
  return _mm_add_epi32(_mm256_castsi256_si128(y),
                       _mm256_extracti128_si256(y, 1));
}

// 512-bit pre-extract 4-accumulator horizontal reduction: transposes & sums all
// four 128-bit lanes in parallel before a single fold512_to_128_epi32 (13 insns
// / 8 Port-5 uops instead of 25 insns / 14 Port-5 uops).
__attribute__((always_inline, target("avx512f,avx512vl"))) static inline __m128i
hsum4x16_512_epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
  __m512i t0 = _mm512_unpacklo_epi32(a0, a1);
  __m512i t1 = _mm512_unpackhi_epi32(a0, a1);
  __m512i t2 = _mm512_unpacklo_epi32(a2, a3);
  __m512i t3 = _mm512_unpackhi_epi32(a2, a3);
  __m512i s01 = _mm512_add_epi32(t0, t1);
  __m512i s23 = _mm512_add_epi32(t2, t3);
  __m512i lo = _mm512_unpacklo_epi64(s01, s23);
  __m512i hi = _mm512_unpackhi_epi64(s01, s23);
  return fold512_to_128_epi32(_mm512_add_epi32(lo, hi));
}

// Single-row pure-vpdpwssd Q6_K batch kernel (used for odd-row tails).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q6_k_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *out_vals) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi16(32);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p + 210 * 3);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = f16_to_f32_f16c(d_bits);
    __m128 dw4 = _mm_set1_ps(dw);
    __m512i w0, w1, w2, w3, w4, w5, w6, w7;
    q6k_vnni_unpack_w16(p, m4, m30, c32, &w0, &w1, &w2, &w3, &w4, &w5, &w6, &w7);
    const int16_t (*x_row)[256] = act_q8_k_batch_qs16[bi];
    const float *d_row = act_q8_k_batch_d[bi];

    unsigned b = 0;
    for (; b + 3u < batch_n; b += 4u) {
      const int16_t *x0 = x_row[b + 0u];
      const int16_t *x1 = x_row[b + 1u];
      const int16_t *x2 = x_row[b + 2u];
      const int16_t *x3 = x_row[b + 3u];
      __m512i a0 = _mm512_setzero_si512();
      __m512i a1 = _mm512_setzero_si512();
      __m512i a2 = _mm512_setzero_si512();
      __m512i a3 = _mm512_setzero_si512();
#define STEP_1ROW(wk, off)                                                     \
  do {                                                                         \
    a0 = _mm512_dpwssd_epi32(a0, wk, _mm512_load_si512((const void *)(x0 + (off)))); \
    a1 = _mm512_dpwssd_epi32(a1, wk, _mm512_load_si512((const void *)(x1 + (off)))); \
    a2 = _mm512_dpwssd_epi32(a2, wk, _mm512_load_si512((const void *)(x2 + (off)))); \
    a3 = _mm512_dpwssd_epi32(a3, wk, _mm512_load_si512((const void *)(x3 + (off)))); \
  } while (0)
      STEP_1ROW(w0, 0);
      STEP_1ROW(w1, 32);
      STEP_1ROW(w2, 64);
      STEP_1ROW(w3, 96);
      STEP_1ROW(w4, 128);
      STEP_1ROW(w5, 160);
      STEP_1ROW(w6, 192);
      STEP_1ROW(w7, 224);
#undef STEP_1ROW
      __m128i sums4 = hsum4x16_512_epi32(a0, a1, a2, a3);
      __m128 d4 = _mm_mul_ps(dw4, _mm_load_ps(d_row + b));
      __m128 t4 = _mm_loadu_ps(out_vals + b);
      t4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(sums4), t4);
      _mm_storeu_ps(out_vals + b, t4);
    }
    for (; b < batch_n; b++) {
      const int16_t *xb = x_row[b];
      __m512i a = _mm512_setzero_si512();
      a = _mm512_dpwssd_epi32(a, w0, _mm512_load_si512((const void *)(xb + 0)));
      a = _mm512_dpwssd_epi32(a, w1, _mm512_load_si512((const void *)(xb + 32)));
      a = _mm512_dpwssd_epi32(a, w2, _mm512_load_si512((const void *)(xb + 64)));
      a = _mm512_dpwssd_epi32(a, w3, _mm512_load_si512((const void *)(xb + 96)));
      a = _mm512_dpwssd_epi32(a, w4, _mm512_load_si512((const void *)(xb + 128)));
      a = _mm512_dpwssd_epi32(a, w5, _mm512_load_si512((const void *)(xb + 160)));
      a = _mm512_dpwssd_epi32(a, w6, _mm512_load_si512((const void *)(xb + 192)));
      a = _mm512_dpwssd_epi32(a, w7, _mm512_load_si512((const void *)(xb + 224)));
      out_vals[b] +=
          (dw * d_row[b]) * (float)hsum4_lane_epi32_lo(fold512_to_128_epi32(a));
    }
    p += 210;
  }
}

// 2-row x 4-token pure-vpdpwssd Q6_K GEMM:
// 16 pre-scaled int16 weight ZMMs + 8 int32 accumulator ZMMs + 1 x ZMM = 25/32
// ZMMs -> zero inner-loop spills, zero vpackssdw/vpmaddwd/vpermw/bsums/vphaddd.
// Achieves 64 vpdpwssd (2048 MACs) per 32 L1d loads with 8 independent chains.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q6_k_2rows_batch_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                 unsigned width, unsigned batch_n,
                                 float *out0, float *out1) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi16(32);
  for (unsigned b = 0; b < batch_n; b++) {
    out0[b] = 0.0f;
    out1[b] = 0.0f;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p0 + 210 * 3);
    prefetch_q6k_block_l2(p1 + 210 * 3);
    uint16_t d0b, d1b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __m128 dw01 = f16x4_to_ps_f16c(d0b, d1b, 0, 0);
    float dw0 = _mm_cvtss_f32(dw01);
    float dw1 = _mm_cvtss_f32(_mm_shuffle_ps(dw01, dw01, 1));
    __m128 dw0_4 = _mm_shuffle_ps(dw01, dw01, 0x00);
    __m128 dw1_4 = _mm_shuffle_ps(dw01, dw01, 0x55);

    __m512i w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, w0_6, w0_7;
    __m512i w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, w1_6, w1_7;
    q6k_vnni_unpack_w16(p0, m4, m30, c32, &w0_0, &w0_1, &w0_2, &w0_3, &w0_4,
                        &w0_5, &w0_6, &w0_7);
    q6k_vnni_unpack_w16(p1, m4, m30, c32, &w1_0, &w1_1, &w1_2, &w1_3, &w1_4,
                        &w1_5, &w1_6, &w1_7);

    const int16_t (*x_row)[256] = act_q8_k_batch_qs16[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    unsigned b = 0;
    for (; b + 3u < batch_n; b += 4u) {
      const int16_t *x0 = x_row[b + 0u];
      const int16_t *x1 = x_row[b + 1u];
      const int16_t *x2 = x_row[b + 2u];
      const int16_t *x3 = x_row[b + 3u];
      __m512i a00 = _mm512_setzero_si512();
      __m512i a01 = _mm512_setzero_si512();
      __m512i a02 = _mm512_setzero_si512();
      __m512i a03 = _mm512_setzero_si512();
      __m512i a10 = _mm512_setzero_si512();
      __m512i a11 = _mm512_setzero_si512();
      __m512i a12 = _mm512_setzero_si512();
      __m512i a13 = _mm512_setzero_si512();
#define STEP_2ROWS(k, off)                                                     \
  do {                                                                         \
    __m512i xv_ = _mm512_load_si512((const void *)(x0 + (off)));               \
    a00 = _mm512_dpwssd_epi32(a00, w0_##k, xv_);                               \
    a10 = _mm512_dpwssd_epi32(a10, w1_##k, xv_);                               \
    xv_ = _mm512_load_si512((const void *)(x1 + (off)));                       \
    a01 = _mm512_dpwssd_epi32(a01, w0_##k, xv_);                               \
    a11 = _mm512_dpwssd_epi32(a11, w1_##k, xv_);                               \
    xv_ = _mm512_load_si512((const void *)(x2 + (off)));                       \
    a02 = _mm512_dpwssd_epi32(a02, w0_##k, xv_);                               \
    a12 = _mm512_dpwssd_epi32(a12, w1_##k, xv_);                               \
    xv_ = _mm512_load_si512((const void *)(x3 + (off)));                       \
    a03 = _mm512_dpwssd_epi32(a03, w0_##k, xv_);                               \
    a13 = _mm512_dpwssd_epi32(a13, w1_##k, xv_);                               \
  } while (0)
      STEP_2ROWS(0, 0);
      STEP_2ROWS(1, 32);
      STEP_2ROWS(2, 64);
      STEP_2ROWS(3, 96);
      STEP_2ROWS(4, 128);
      STEP_2ROWS(5, 160);
      STEP_2ROWS(6, 192);
      STEP_2ROWS(7, 224);
#undef STEP_2ROWS
      __m128i s0 = hsum4x16_512_epi32(a00, a01, a02, a03);
      __m128i s1 = hsum4x16_512_epi32(a10, a11, a12, a13);
      __m128 bxd4 = _mm_load_ps(d_row + b);
      __m128 t0 = _mm_loadu_ps(out0 + b);
      __m128 t1 = _mm_loadu_ps(out1 + b);
      t0 = _mm_fmadd_ps(_mm_mul_ps(dw0_4, bxd4), _mm_cvtepi32_ps(s0), t0);
      t1 = _mm_fmadd_ps(_mm_mul_ps(dw1_4, bxd4), _mm_cvtepi32_ps(s1), t1);
      _mm_storeu_ps(out0 + b, t0);
      _mm_storeu_ps(out1 + b, t1);
    }
    for (; b < batch_n; b++) {
      const int16_t *xb = x_row[b];
      __m512i a0 = _mm512_setzero_si512();
      __m512i a1 = _mm512_setzero_si512();
#define STEP_2ROWS_TAIL(k, off)                                                \
  do {                                                                         \
    __m512i xv_ = _mm512_load_si512((const void *)(xb + (off)));               \
    a0 = _mm512_dpwssd_epi32(a0, w0_##k, xv_);                                 \
    a1 = _mm512_dpwssd_epi32(a1, w1_##k, xv_);                                 \
  } while (0)
      STEP_2ROWS_TAIL(0, 0);
      STEP_2ROWS_TAIL(1, 32);
      STEP_2ROWS_TAIL(2, 64);
      STEP_2ROWS_TAIL(3, 96);
      STEP_2ROWS_TAIL(4, 128);
      STEP_2ROWS_TAIL(5, 160);
      STEP_2ROWS_TAIL(6, 192);
      STEP_2ROWS_TAIL(7, 224);
#undef STEP_2ROWS_TAIL
      float bxd = d_row[b];
      out0[b] +=
          (dw0 * bxd) * (float)hsum4_lane_epi32_lo(fold512_to_128_epi32(a0));
      out1[b] +=
          (dw1 * bxd) * (float)hsum4_lane_epi32_lo(fold512_to_128_epi32(a1));
    }
    p0 += 210;
    p1 += 210;
  }
}

// L1d-resident 4-row x 4-token pure-vpdpwssd Q6_K strip microkernel:
// Reads 4 pre-unpacked int16 weight rows from L1d (2 KiB) and computes 4x4=16
// independent int32 accumulators (21/32 ZMMs, 0 spills, 128 vpdpwssd = 4096
// MACs per 4-token step, 2x higher activation reuse per load vs 2x4).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_vpdpwssd_4rows_strip(const int16_t *w0, const int16_t *w1,
                         const int16_t *w2, const int16_t *w3, float dw0,
                         float dw1, float dw2, float dw3,
                         const int16_t (*x_row)[256], const float *d_row,
                         unsigned b_start, unsigned b_end, float *out0,
                         float *out1, float *out2, float *out3) {
  __m128 dw0_4 = _mm_set1_ps(dw0);
  __m128 dw1_4 = _mm_set1_ps(dw1);
  __m128 dw2_4 = _mm_set1_ps(dw2);
  __m128 dw3_4 = _mm_set1_ps(dw3);
  unsigned b = b_start;
  for (; b + 3u < b_end; b += 4u) {
    const int16_t *x0 = x_row[b + 0u];
    const int16_t *x1 = x_row[b + 1u];
    const int16_t *x2 = x_row[b + 2u];
    const int16_t *x3 = x_row[b + 3u];
    __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
    __m512i a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
    __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
    __m512i a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
    __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512();
    __m512i a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
    __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512();
    __m512i a32 = _mm512_setzero_si512(), a33 = _mm512_setzero_si512();
#define STEP_4X4(off)                                                          \
  do {                                                                         \
    __m512i rw0_ = _mm512_load_si512((const void *)(w0 + (off)));              \
    __m512i rw1_ = _mm512_load_si512((const void *)(w1 + (off)));              \
    __m512i rw2_ = _mm512_load_si512((const void *)(w2 + (off)));              \
    __m512i rw3_ = _mm512_load_si512((const void *)(w3 + (off)));              \
    __m512i xv_ = _mm512_load_si512((const void *)(x0 + (off)));               \
    a00 = _mm512_dpwssd_epi32(a00, rw0_, xv_);                                 \
    a10 = _mm512_dpwssd_epi32(a10, rw1_, xv_);                                 \
    a20 = _mm512_dpwssd_epi32(a20, rw2_, xv_);                                 \
    a30 = _mm512_dpwssd_epi32(a30, rw3_, xv_);                                 \
    xv_ = _mm512_load_si512((const void *)(x1 + (off)));                       \
    a01 = _mm512_dpwssd_epi32(a01, rw0_, xv_);                                 \
    a11 = _mm512_dpwssd_epi32(a11, rw1_, xv_);                                 \
    a21 = _mm512_dpwssd_epi32(a21, rw2_, xv_);                                 \
    a31 = _mm512_dpwssd_epi32(a31, rw3_, xv_);                                 \
    xv_ = _mm512_load_si512((const void *)(x2 + (off)));                       \
    a02 = _mm512_dpwssd_epi32(a02, rw0_, xv_);                                 \
    a12 = _mm512_dpwssd_epi32(a12, rw1_, xv_);                                 \
    a22 = _mm512_dpwssd_epi32(a22, rw2_, xv_);                                 \
    a32 = _mm512_dpwssd_epi32(a32, rw3_, xv_);                                 \
    xv_ = _mm512_load_si512((const void *)(x3 + (off)));                       \
    a03 = _mm512_dpwssd_epi32(a03, rw0_, xv_);                                 \
    a13 = _mm512_dpwssd_epi32(a13, rw1_, xv_);                                 \
    a23 = _mm512_dpwssd_epi32(a23, rw2_, xv_);                                 \
    a33 = _mm512_dpwssd_epi32(a33, rw3_, xv_);                                 \
  } while (0)
    STEP_4X4(0);
    STEP_4X4(32);
    STEP_4X4(64);
    STEP_4X4(96);
    STEP_4X4(128);
    STEP_4X4(160);
    STEP_4X4(192);
    STEP_4X4(224);
#undef STEP_4X4
    __m128i s0 = hsum4x16_512_epi32(a00, a01, a02, a03);
    __m128i s1 = hsum4x16_512_epi32(a10, a11, a12, a13);
    __m128i s2 = hsum4x16_512_epi32(a20, a21, a22, a23);
    __m128i s3 = hsum4x16_512_epi32(a30, a31, a32, a33);
    __m128 bxd4 = _mm_load_ps(d_row + b);
    _mm_store_ps(
        out0 + b,
        _mm_fmadd_ps(_mm_mul_ps(dw0_4, bxd4), _mm_cvtepi32_ps(s0),
                     _mm_load_ps(out0 + b)));
    _mm_store_ps(
        out1 + b,
        _mm_fmadd_ps(_mm_mul_ps(dw1_4, bxd4), _mm_cvtepi32_ps(s1),
                     _mm_load_ps(out1 + b)));
    _mm_store_ps(
        out2 + b,
        _mm_fmadd_ps(_mm_mul_ps(dw2_4, bxd4), _mm_cvtepi32_ps(s2),
                     _mm_load_ps(out2 + b)));
    _mm_store_ps(
        out3 + b,
        _mm_fmadd_ps(_mm_mul_ps(dw3_4, bxd4), _mm_cvtepi32_ps(s3),
                     _mm_load_ps(out3 + b)));
  }
  for (; b < b_end; b++) {
    const int16_t *xb = x_row[b];
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (unsigned off = 0; off < 256u; off += 32u) {
      __m512i xv = _mm512_load_si512((const void *)(xb + off));
      a0 = _mm512_dpwssd_epi32(a0, _mm512_load_si512((const void *)(w0 + off)),
                               xv);
      a1 = _mm512_dpwssd_epi32(a1, _mm512_load_si512((const void *)(w1 + off)),
                               xv);
      a2 = _mm512_dpwssd_epi32(a2, _mm512_load_si512((const void *)(w2 + off)),
                               xv);
      a3 = _mm512_dpwssd_epi32(a3, _mm512_load_si512((const void *)(w3 + off)),
                               xv);
    }
    __m128i s4 = hsum4x16_512_epi32(a0, a1, a2, a3);
    int32_t sa[4];
    _mm_storeu_si128((__m128i *)sa, s4);
    float bxd = d_row[b];
    out0[b] += (dw0 * bxd) * (float)sa[0];
    out1[b] += (dw1 * bxd) * (float)sa[1];
    out2[b] += (dw2 * bxd) * (float)sa[2];
    out3[b] += (dw3 * bxd) * (float)sa[3];
  }
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q6k_unpack_row_to_w16_buf(const uint8_t *p, __m512i m4, __m512i m30,
                          __m512i c32, int16_t *dst_w, float *out_dw) {
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  *out_dw = f16_to_f32_f16c(db);
  __m512i w0, w1, w2, w3, w4, w5, w6, w7;
  q6k_vnni_unpack_w16(p, m4, m30, c32, &w0, &w1, &w2, &w3, &w4, &w5, &w6, &w7);
  _mm512_store_si512((void *)(dst_w + 0), w0);
  _mm512_store_si512((void *)(dst_w + 32), w1);
  _mm512_store_si512((void *)(dst_w + 64), w2);
  _mm512_store_si512((void *)(dst_w + 96), w3);
  _mm512_store_si512((void *)(dst_w + 128), w4);
  _mm512_store_si512((void *)(dst_w + 160), w5);
  _mm512_store_si512((void *)(dst_w + 192), w6);
  _mm512_store_si512((void *)(dst_w + 224), w7);
}

// K-outer (bi-outer) + 16-token SMT-safe L1d-strip + 4x4 pure-vpdpwssd Q6_K GEMM:
// Unpacks weight rows ONCE per block bi into an 8 KiB L1d buffer W[16][256],
// then sweeps 16-token activation strips (8 KiB act + 8 KiB weights + 1 KiB out
// = 17 KiB/thread -> 34 KiB across 2 SMT siblings < 48 KiB L1d) across all rows
// in 4-row x 4-token blocks (zero SMT L1d evictions, bit-exact bi=0..nb-1 sum).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q6_k_tile_batch_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                unsigned n_rows, unsigned width,
                                unsigned batch_n,
                                float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi16(32);
  int16_t wbuf[16][256] __attribute__((aligned(64)));
  float dw_arr[16] __attribute__((aligned(64)));
  for (unsigned rr = 0; rr < n_rows; rr++) {
    for (unsigned b = 0; b < batch_n; b++)
      out_tile[rr][b] = 0.0f;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    const int16_t (*x_row)[256] = act_q8_k_batch_qs16[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    for (unsigned rr = 0; rr < n_rows; rr++) {
      const uint8_t *p = base + (size_t)rr * row_bytes + boff;
      if (rr + 2u < n_rows)
        prefetch_q6k_block_l2(p + row_bytes * 2u);
      else if (bi + 1u < nb)
        prefetch_q6k_block_l2(base + (size_t)(rr & 1u) * row_bytes + boff +
                              210u);
      q6k_unpack_row_to_w16_buf(p, m4, m30, c32, wbuf[rr], &dw_arr[rr]);
    }
    for (unsigned b0 = 0; b0 < batch_n; b0 += 16u) {
      unsigned b_end = b0 + 16u;
      if (b_end > batch_n)
        b_end = batch_n;
      for (unsigned rr = 0; rr + 3u < n_rows; rr += 4u) {
        q6k_vpdpwssd_4rows_strip(
            wbuf[rr + 0u], wbuf[rr + 1u], wbuf[rr + 2u], wbuf[rr + 3u],
            dw_arr[rr + 0u], dw_arr[rr + 1u], dw_arr[rr + 2u], dw_arr[rr + 3u],
            x_row, d_row, b0, b_end, out_tile[rr + 0u], out_tile[rr + 1u],
            out_tile[rr + 2u], out_tile[rr + 3u]);
      }
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q6_k_swiglu_tile_batch_avx512_vnni(const uint8_t *bg, size_t rbg,
                                       const uint8_t *bu, size_t rbu,
                                       unsigned n_rows, unsigned width,
                                       unsigned batch_n,
                                       float g_tile[][AIAH_PREFILL_BATCH],
                                       float u_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi16(32);
  int16_t wg_buf[8][256] __attribute__((aligned(64)));
  int16_t wu_buf[8][256] __attribute__((aligned(64)));
  float dwg[8] __attribute__((aligned(64)));
  float dwu[8] __attribute__((aligned(64)));
  for (unsigned rr = 0; rr < n_rows; rr++) {
    for (unsigned b = 0; b < batch_n; b++) {
      g_tile[rr][b] = 0.0f;
      u_tile[rr][b] = 0.0f;
    }
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    const int16_t (*x_row)[256] = act_q8_k_batch_qs16[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    for (unsigned rr = 0; rr < n_rows; rr++) {
      const uint8_t *pg = bg + (size_t)rr * rbg + boff;
      const uint8_t *pu = bu + (size_t)rr * rbu + boff;
      if (rr + 1u < n_rows) {
        prefetch_q6k_block_l2(pg + rbg);
        prefetch_q6k_block_l2(pu + rbu);
      } else if (bi + 1u < nb) {
        prefetch_q6k_block_l2(bg + boff + 210u);
        prefetch_q6k_block_l2(bu + boff + 210u);
      }
      q6k_unpack_row_to_w16_buf(pg, m4, m30, c32, wg_buf[rr], &dwg[rr]);
      q6k_unpack_row_to_w16_buf(pu, m4, m30, c32, wu_buf[rr], &dwu[rr]);
    }
    for (unsigned b0 = 0; b0 < batch_n; b0 += 16u) {
      unsigned b_end = b0 + 16u;
      if (b_end > batch_n)
        b_end = batch_n;
      for (unsigned rr = 0; rr + 3u < n_rows; rr += 4u) {
        q6k_vpdpwssd_4rows_strip(
            wg_buf[rr + 0u], wg_buf[rr + 1u], wg_buf[rr + 2u], wg_buf[rr + 3u],
            dwg[rr + 0u], dwg[rr + 1u], dwg[rr + 2u], dwg[rr + 3u], x_row,
            d_row, b0, b_end, g_tile[rr + 0u], g_tile[rr + 1u], g_tile[rr + 2u],
            g_tile[rr + 3u]);
        q6k_vpdpwssd_4rows_strip(
            wu_buf[rr + 0u], wu_buf[rr + 1u], wu_buf[rr + 2u], wu_buf[rr + 3u],
            dwu[rr + 0u], dwu[rr + 1u], dwu[rr + 2u], dwu[rr + 3u], x_row,
            d_row, b0, b_end, u_tile[rr + 0u], u_tile[rr + 1u], u_tile[rr + 2u],
            u_tile[rr + 3u]);
      }
    }
  }
}
#endif
#endif // !AIAH_HOST_TEST

static inline float dot_q6_k(const uint8_t *p, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q6_k_avx512_vnni_bx(p, act_q8_k, width);
  if (use_avx2)
    return dot_q6_k_avx2_bx(p, act_q8_k, width);
#endif
  return dot_q6_k_scalar(p, width);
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
  *o0 = dot_q6_k_scalar(p0, width);
  *o1 = dot_q6_k_scalar(p1, width);
  *o2 = dot_q6_k_scalar(p2, width);
  *o3 = dot_q6_k_scalar(p3, width);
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
  dot_q6_k_batch_scalar(p, width, batch_n, out_vals);
}

static inline void dot_q6_k_2rows_batch(const uint8_t *p0, const uint8_t *p1,
                                        unsigned width, unsigned batch_n,
                                        float *out0, float *out1) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_2rows_batch_avx512_vnni(p0, p1, width, batch_n, out0, out1);
    return;
  }
#endif
  dot_q6_k_batch_row(p0, width, batch_n, out0);
  dot_q6_k_batch_row(p1, width, batch_n, out1);
}
#endif
#endif // AIAH_ENABLE_Q6_K

// ---------------------------------------------------------------------------
// Q4_K (256-weight super-blocks, 144 bytes: fp16 d, fp16 dmin, scales[12], qs[128])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q4_K
static inline void q4k_unpack_scales_mins(const uint8_t *q, uint8_t sc[8],
                                          uint8_t m[8]) {
  for (unsigned j = 0; j < 4u; j++) {
    sc[j] = (uint8_t)(q[j] & 63u);
    m[j] = (uint8_t)(q[j + 4u] & 63u);
  }
  for (unsigned j = 4u; j < 8u; j++) {
    sc[j] = (uint8_t)((q[j + 4u] & 0x0fu) | ((q[j - 4u] >> 6) << 4));
    m[j] = (uint8_t)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
  }
}

static void dequant_row_q4_k(const uint8_t *p, float *out, unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++) {
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float d = half_value[d_bits];
    float dmin = half_value[dm_bits];
    uint8_t sc[8], m[8];
    q4k_unpack_scales_mins(p + 4, sc, m);
    const uint8_t *qs = p + 16;
    float *y = out + bi * 256u;
    for (unsigned g = 0; g < 4u; g++) {
      float d1 = d * (float)sc[g * 2u + 0u];
      float m1 = dmin * (float)m[g * 2u + 0u];
      float d2 = d * (float)sc[g * 2u + 1u];
      float m2 = dmin * (float)m[g * 2u + 1u];
      for (unsigned l = 0; l < 32u; l++) {
        y[l + 0u] = d1 * (float)(qs[l] & 0x0fu) - m1;
        y[l + 32u] = d2 * (float)(qs[l] >> 4) - m2;
      }
      qs += 32;
      y += 64;
    }
    p += 144;
  }
}

static inline void q4k_scalar_block(const uint8_t *p, const BlockQ8K *bx,
                                    int32_t *out_sum_q, int32_t *out_sum_m) {
  uint8_t sc[8], m[8];
  q4k_unpack_scales_mins(p + 4, sc, m);
  const uint8_t *qs = p + 16;
  const int8_t *qx = bx->qs;
  int32_t sum_q = 0;
  int32_t sum_m = 0;
  for (unsigned k = 0; k < 8u; k++)
    sum_m += (int32_t)m[k] * ((int32_t)bx->bsums[2u * k] +
                              (int32_t)bx->bsums[2u * k + 1u]);
  for (unsigned g = 0; g < 4u; g++) {
    int32_t s0 = 0, s1 = 0;
    for (unsigned l = 0; l < 32u; l++) {
      s0 += (int32_t)(qs[l] & 0x0fu) * (int32_t)qx[l];
      s1 += (int32_t)(qs[l] >> 4) * (int32_t)qx[l + 32u];
    }
    sum_q += (int32_t)sc[g * 2u + 0u] * s0 + (int32_t)sc[g * 2u + 1u] * s1;
    qs += 32;
    qx += 64;
  }
  *out_sum_q = sum_q;
  *out_sum_m = sum_m;
}

static float dot_q4_k_scalar(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    int32_t sq, sm;
    q4k_scalar_block(p, bx, &sq, &sm);
    total += (half_value[d_bits] * bx->d) * (float)sq -
             (half_value[dm_bits] * bx->d) * (float)sm;
    p += 144;
  }
  return total;
}

#if AIAH_ENABLE_BATCH_PREFILL
static void dot_q4_k_batch_scalar(const uint8_t *p, unsigned width,
                                  unsigned batch_n, float *out_vals) {
  unsigned nb = width / 256u;
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float dw = half_value[d_bits];
    float dmw = half_value[dm_bits];
    const BlockQ8K *bx_row = act_q8_k_batch[bi];
    for (unsigned b = 0; b < batch_n; b++) {
      int32_t sq, sm;
      q4k_scalar_block(p, &bx_row[b], &sq, &sm);
      out_vals[b] += (dw * bx_row[b].d) * (float)sq -
                     (dmw * bx_row[b].d) * (float)sm;
    }
    p += 144;
  }
}
#endif

#ifndef AIAH_HOST_TEST
// --- AVX2 Q4_K ---
__attribute__((always_inline, target("avx2"))) static inline int32_t
q4k_avx2_pair_dot(__m256i u0, __m256i u1, int32_t sc0, int32_t sc1,
                  const int8_t *qx) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i p0 = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u0, _mm256_load_si256((const __m256i *)(qx + 0))),
      ones);
  __m256i p1 = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u1, _mm256_load_si256((const __m256i *)(qx + 32))),
      ones);
  return sc0 * hsum8_epi32(p0) + sc1 * hsum8_epi32(p1);
}

__attribute__((target("avx2"))) static float
dot_q4_k_avx2(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 144 * 4, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    uint8_t sc[8], m[8];
    q4k_unpack_scales_mins(p + 4, sc, m);
    __m256i m16 = _mm256_setr_epi16(
        m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4], m[4], m[5], m[5],
        m[6], m[6], m[7], m[7]);
    int32_t sm = hsum8_epi32(
        _mm256_madd_epi16(m16, _mm256_load_si256((const __m256i *)bx->bsums)));
    int32_t sq = 0;
    const uint8_t *qs = p + 16;
    const int8_t *qx = bx->qs;
    for (unsigned g = 0; g < 4u; g++) {
      __m256i qv = _mm256_loadu_si256((const __m256i *)qs);
      __m256i u0 = _mm256_and_si256(qv, m4);
      __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
      sq += q4k_avx2_pair_dot(u0, u1, (int32_t)sc[g * 2u],
                              (int32_t)sc[g * 2u + 1u], qx);
      qs += 32;
      qx += 64;
    }
    total += (half_value[d_bits] * bx->d) * (float)sq -
             (half_value[dm_bits] * bx->d) * (float)sm;
    p += 144;
  }
  return total;
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx2"))) static void
dot_q4_k_batch_avx2(const uint8_t *p, unsigned width, unsigned batch_n,
                    float *out_vals) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 144 * 4, 0, 1);
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float dw = half_value[d_bits];
    float dmw = half_value[dm_bits];
    uint8_t sc[8], m[8];
    q4k_unpack_scales_mins(p + 4, sc, m);
    __m256i m16 = _mm256_setr_epi16(
        m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4], m[4], m[5], m[5],
        m[6], m[6], m[7], m[7]);
    const BlockQ8K *bx_row = act_q8_k_batch[bi];
    int32_t sqs[AIAH_PREFILL_BATCH];
    for (unsigned b = 0; b < batch_n; b++)
      sqs[b] = 0;
    const uint8_t *qs = p + 16;
    for (unsigned g = 0; g < 4u; g++) {
      __m256i qv = _mm256_loadu_si256((const __m256i *)qs);
      __m256i u0 = _mm256_and_si256(qv, m4);
      __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
      int32_t s0 = (int32_t)sc[g * 2u + 0u];
      int32_t s1 = (int32_t)sc[g * 2u + 1u];
      for (unsigned b = 0; b < batch_n; b++)
        sqs[b] += q4k_avx2_pair_dot(u0, u1, s0, s1, bx_row[b].qs + g * 64u);
      qs += 32;
    }
    for (unsigned b = 0; b < batch_n; b++) {
      int32_t sm = hsum8_epi32(_mm256_madd_epi16(
          m16, _mm256_load_si256((const __m256i *)bx_row[b].bsums)));
      out_vals[b] += (dw * bx_row[b].d) * (float)sqs[b] -
                     (dmw * bx_row[b].d) * (float)sm;
    }
    p += 144;
  }
}
#endif

// --- AVX-512 VNNI Q4_K: 10-insn unpack + vpackssdw + vpmaddwd ---
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q4k_vnni_unpack(const uint8_t *qs, __m512i m4, __m512i *u0, __m512i *u1,
                __m512i *u2, __m512i *u3) {
  __m512i q0 = _mm512_loadu_si512((const void *)(qs + 0));
  __m512i q1 = _mm512_loadu_si512((const void *)(qs + 64));
  __m512i l0 = _mm512_and_si512(q0, m4);
  __m512i h0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), m4);
  __m512i l1 = _mm512_and_si512(q1, m4);
  __m512i h1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), m4);
  *u0 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm512_castsi512_si256(l0)),
      _mm512_castsi512_si256(h0), 1);
  *u1 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm512_extracti64x4_epi64(l0, 1)),
      _mm512_extracti64x4_epi64(h0, 1), 1);
  *u2 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm512_castsi512_si256(l1)),
      _mm512_castsi512_si256(h1), 1);
  *u3 = _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm512_extracti64x4_epi64(l1, 1)),
      _mm512_extracti64x4_epi64(h1, 1), 1);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q4k_vnni_expand_scales(const uint8_t *q, __m512i *sq01, __m512i *sq23,
                       __m256i *m16) {
  uint8_t sc[8], m[8];
  q4k_unpack_scales_mins(q, sc, m);
  __m128i sc8 = _mm_setr_epi16(sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6],
                               sc[7]);
  __m512i scz = _mm512_castsi128_si512(sc8);
  const __m512i idx01 = _mm512_setr_epi32(
      0x00000000, 0x00000000, 0x00020002, 0x00020002, 0x00000000, 0x00000000,
      0x00020002, 0x00020002, 0x00010001, 0x00010001, 0x00030003, 0x00030003,
      0x00010001, 0x00010001, 0x00030003, 0x00030003);
  const __m512i idx23 = _mm512_setr_epi32(
      0x00040004, 0x00040004, 0x00060006, 0x00060006, 0x00040004, 0x00040004,
      0x00060006, 0x00060006, 0x00050005, 0x00050005, 0x00070007, 0x00070007,
      0x00050005, 0x00050005, 0x00070007, 0x00070007);
  *sq01 = _mm512_permutexvar_epi16(idx01, scz);
  *sq23 = _mm512_permutexvar_epi16(idx23, scz);
  *m16 = _mm256_setr_epi16(m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4],
                           m[4], m[5], m[5], m[6], m[6], m[7], m[7]);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q4k_vnni_block_x4(__m512i u0, __m512i u1, __m512i u2, __m512i u3, __m512i sq01,
                  __m512i sq23, __m256i m16, __m512i qx0, __m512i qx1,
                  __m512i qx2, __m512i qx3, __m256i bs16, __m128i *out_q4,
                  __m128i *out_m4) {
  const __m512i zero = _mm512_setzero_si512();
  __m512i acc = _mm512_madd_epi16(
      _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0, qx0),
                         _mm512_dpbusd_epi32(zero, u1, qx1)),
      sq01);
  acc = _mm512_add_epi32(
      acc, _mm512_madd_epi16(
               _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u2, qx2),
                                  _mm512_dpbusd_epi32(zero, u3, qx3)),
               sq23));
  __m256i a256 = _mm256_add_epi32(_mm512_castsi512_si256(acc),
                                  _mm512_extracti64x4_epi64(acc, 1));
  *out_q4 = _mm_add_epi32(_mm256_castsi256_si128(a256),
                          _mm256_extracti128_si256(a256, 1));
  __m256i m256 = _mm256_madd_epi16(m16, bs16);
  *out_m4 = _mm_add_epi32(_mm256_castsi256_si128(m256),
                          _mm256_extracti128_si256(m256, 1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static float
dot_q4_k_avx512_vnni(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 144 * 4, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    __m512i u0, u1, u2, u3, sq01, sq23;
    __m256i m16;
    q4k_vnni_unpack(p + 16, m4, &u0, &u1, &u2, &u3);
    q4k_vnni_expand_scales(p + 4, &sq01, &sq23, &m16);
    __m128i q4, m4v;
    q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                      _mm512_load_si512((const void *)(bx->qs + 0)),
                      _mm512_load_si512((const void *)(bx->qs + 64)),
                      _mm512_load_si512((const void *)(bx->qs + 128)),
                      _mm512_load_si512((const void *)(bx->qs + 192)),
                      _mm256_load_si256((const __m256i *)bx->bsums), &q4, &m4v);
    total += (half_value[d_bits] * bx->d) * (float)hsum4_lane_epi32_lo(q4) -
             (half_value[dm_bits] * bx->d) * (float)hsum4_lane_epi32_lo(m4v);
    p += 144;
  }
  return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q4_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p0 + 144 * 4, 0, 1);
    __builtin_prefetch(p1 + 144 * 4, 0, 1);
    __builtin_prefetch(p2 + 144 * 4, 0, 1);
    __builtin_prefetch(p3 + 144 * 4, 0, 1);
    const BlockQ8K *bx = &act_q8_k[bi];
    __m128 bxd4 = _mm_set1_ps(bx->d);
    __m512i qx0 = _mm512_load_si512((const void *)(bx->qs + 0));
    __m512i qx1 = _mm512_load_si512((const void *)(bx->qs + 64));
    __m512i qx2 = _mm512_load_si512((const void *)(bx->qs + 128));
    __m512i qx3 = _mm512_load_si512((const void *)(bx->qs + 192));
    __m256i bs16 = _mm256_load_si256((const __m256i *)bx->bsums);

    uint16_t d0b, d1b, d2b, d3b, m0b, m1b, m2b, m3b;
    __builtin_memcpy(&d0b, p0 + 0, 2);
    __builtin_memcpy(&m0b, p0 + 2, 2);
    __builtin_memcpy(&d1b, p1 + 0, 2);
    __builtin_memcpy(&m1b, p1 + 2, 2);
    __builtin_memcpy(&d2b, p2 + 0, 2);
    __builtin_memcpy(&m2b, p2 + 2, 2);
    __builtin_memcpy(&d3b, p3 + 0, 2);
    __builtin_memcpy(&m3b, p3 + 2, 2);
    __m128 dw4 = _mm_setr_ps(half_value[d0b], half_value[d1b], half_value[d2b],
                             half_value[d3b]);
    __m128 dmw4 = _mm_setr_ps(half_value[m0b], half_value[m1b], half_value[m2b],
                              half_value[m3b]);

#define Q4K_VNNI_ROW(ptr, oq, om)                                              \
  do {                                                                         \
    __m512i u0_, u1_, u2_, u3_, sq01_, sq23_;                                  \
    __m256i m16_;                                                              \
    q4k_vnni_unpack((ptr) + 16, m4, &u0_, &u1_, &u2_, &u3_);                   \
    q4k_vnni_expand_scales((ptr) + 4, &sq01_, &sq23_, &m16_);                  \
    q4k_vnni_block_x4(u0_, u1_, u2_, u3_, sq01_, sq23_, m16_, qx0, qx1, qx2,   \
                      qx3, bs16, &(oq), &(om));                                \
  } while (0)

    __m128i q0, m0, q1, m1, q2, m2, q3, m3;
    Q4K_VNNI_ROW(p0, q0, m0);
    Q4K_VNNI_ROW(p1, q1, m1);
    Q4K_VNNI_ROW(p2, q2, m2);
    Q4K_VNNI_ROW(p3, q3, m3);
#undef Q4K_VNNI_ROW

    __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);
    __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);
    __m128 term = _mm_sub_ps(
        _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sq4)),
        _mm_mul_ps(_mm_mul_ps(dmw4, bxd4), _mm_cvtepi32_ps(sm4)));
    totals = _mm_add_ps(totals, term);

    p0 += 144;
    p1 += 144;
    p2 += 144;
    p3 += 144;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
dot_q4_k_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *out_vals) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    __builtin_prefetch(p + 144 * 4, 0, 1);
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, 2);
    __builtin_memcpy(&dm_bits, p + 2, 2);
    float dw = half_value[d_bits];
    float dmw = half_value[dm_bits];
    __m128 dw4 = _mm_set1_ps(dw);
    __m128 dmw4 = _mm_set1_ps(dmw);
    __m512i u0, u1, u2, u3, sq01, sq23;
    __m256i m16;
    q4k_vnni_unpack(p + 16, m4, &u0, &u1, &u2, &u3);
    q4k_vnni_expand_scales(p + 4, &sq01, &sq23, &m16);
    const BlockQ8K *bx_row = act_q8_k_batch[bi];
    unsigned b = 0;
    for (; b + 3u < batch_n; b += 4u) {
      __m128i q0, m0, q1, m1, q2, m2, q3, m3;
      const BlockQ8K *bx0 = &bx_row[b + 0u];
      const BlockQ8K *bx1 = &bx_row[b + 1u];
      const BlockQ8K *bx2 = &bx_row[b + 2u];
      const BlockQ8K *bx3 = &bx_row[b + 3u];
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(bx0->qs + 0)),
                        _mm512_load_si512((const void *)(bx0->qs + 64)),
                        _mm512_load_si512((const void *)(bx0->qs + 128)),
                        _mm512_load_si512((const void *)(bx0->qs + 192)),
                        _mm256_load_si256((const __m256i *)bx0->bsums), &q0,
                        &m0);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(bx1->qs + 0)),
                        _mm512_load_si512((const void *)(bx1->qs + 64)),
                        _mm512_load_si512((const void *)(bx1->qs + 128)),
                        _mm512_load_si512((const void *)(bx1->qs + 192)),
                        _mm256_load_si256((const __m256i *)bx1->bsums), &q1,
                        &m1);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(bx2->qs + 0)),
                        _mm512_load_si512((const void *)(bx2->qs + 64)),
                        _mm512_load_si512((const void *)(bx2->qs + 128)),
                        _mm512_load_si512((const void *)(bx2->qs + 192)),
                        _mm256_load_si256((const __m256i *)bx2->bsums), &q2,
                        &m2);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(bx3->qs + 0)),
                        _mm512_load_si512((const void *)(bx3->qs + 64)),
                        _mm512_load_si512((const void *)(bx3->qs + 128)),
                        _mm512_load_si512((const void *)(bx3->qs + 192)),
                        _mm256_load_si256((const __m256i *)bx3->bsums), &q3,
                        &m3);
      __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);
      __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);
      __m128 bxd4 = _mm_setr_ps(bx0->d, bx1->d, bx2->d, bx3->d);
      __m128 term = _mm_sub_ps(
          _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sq4)),
          _mm_mul_ps(_mm_mul_ps(dmw4, bxd4), _mm_cvtepi32_ps(sm4)));
      _mm_storeu_ps(out_vals + b, _mm_add_ps(_mm_loadu_ps(out_vals + b), term));
    }
    for (; b < batch_n; b++) {
      const BlockQ8K *bx = &bx_row[b];
      __m128i q4, m4v;
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(bx->qs + 0)),
                        _mm512_load_si512((const void *)(bx->qs + 64)),
                        _mm512_load_si512((const void *)(bx->qs + 128)),
                        _mm512_load_si512((const void *)(bx->qs + 192)),
                        _mm256_load_si256((const __m256i *)bx->bsums), &q4,
                        &m4v);
      out_vals[b] += (dw * bx->d) * (float)hsum4_lane_epi32_lo(q4) -
                     (dmw * bx->d) * (float)hsum4_lane_epi32_lo(m4v);
    }
    p += 144;
  }
}
#endif
#endif // !AIAH_HOST_TEST

static inline float dot_q4_k(const uint8_t *p, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q4_k_avx512_vnni(p, width);
  if (use_avx2)
    return dot_q4_k_avx2(p, width);
#endif
  return dot_q4_k_scalar(p, width);
}

static inline void dot_q4_k_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_k_4rows_avx512_vnni(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_q4_k(p0, width);
  *o1 = dot_q4_k(p1, width);
  *o2 = dot_q4_k(p2, width);
  *o3 = dot_q4_k(p3, width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q4_k_batch_row(const uint8_t *p, unsigned width,
                                      unsigned batch_n, float *out_vals) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_k_batch_avx512_vnni(p, width, batch_n, out_vals);
    return;
  }
  if (use_avx2) {
    dot_q4_k_batch_avx2(p, width, batch_n, out_vals);
    return;
  }
#endif
  dot_q4_k_batch_scalar(p, width, batch_n, out_vals);
}
#endif
#endif // AIAH_ENABLE_Q4_K

// ---------------------------------------------------------------------------
// Q8_0 (32-weight blocks, 34 bytes: fp16 d + int8 qs[32])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,avx512bw,avx512vl,f16c"))) static void
prepare_q8_0_into_avx512(const float *in, int8_t *dst_qs, float *dst_scale,
                         unsigned width) {
  const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
  const __m512i sign_mask = _mm512_set1_epi32((int)0x80000000u);
  const __m512i half_bits = _mm512_set1_epi32(0x3f000000); // 0.5f
  const __m512i vmin = _mm512_set1_epi32(-127);
  const __m512i vmax = _mm512_set1_epi32(127);
  for (unsigned i = 0; i < width; i += 32u) {
    __m512 v0 = _mm512_loadu_ps(in + i);
    __m512 v1 = _mm512_loadu_ps(in + i + 16u);
    __m512 a0 = _mm512_castsi512_ps(
        _mm512_and_epi32(_mm512_castps_si512(v0), abs_mask));
    __m512 a1 = _mm512_castsi512_ps(
        _mm512_and_epi32(_mm512_castps_si512(v1), abs_mask));
    float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    float scale = amax / 127.0f;
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    __m128i sh = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT);
    dst_scale[i / 32u] = _mm_cvtss_f32(_mm_cvtph_ps(sh));
    __m512 vinv = _mm512_set1_ps(inv);
    __m512 s0 = _mm512_mul_ps(v0, vinv);
    __m512 s1 = _mm512_mul_ps(v1, vinv);
    __m512 r0 = _mm512_castsi512_ps(_mm512_or_epi32(
        half_bits, _mm512_and_epi32(_mm512_castps_si512(s0), sign_mask)));
    __m512 r1 = _mm512_castsi512_ps(_mm512_or_epi32(
        half_bits, _mm512_and_epi32(_mm512_castps_si512(s1), sign_mask)));
    __m512i q0 = _mm512_cvttps_epi32(_mm512_add_ps(s0, r0));
    __m512i q1 = _mm512_cvttps_epi32(_mm512_add_ps(s1, r1));
    q0 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, q0));
    q1 = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, q1));
    _mm_store_si128((__m128i *)(dst_qs + i), _mm512_cvtepi32_epi8(q0));
    _mm_store_si128((__m128i *)(dst_qs + i + 16u), _mm512_cvtepi32_epi8(q1));
#if AIAH_ENABLE_Q4_0
    act_q4_sum8[i / 32u] =
        (_mm512_reduce_add_epi32(q0) + _mm512_reduce_add_epi32(q1)) * 8;
#endif
  }
}
#endif

static void prepare_q8_0_into(const float *in, int8_t *dst_qs, float *dst_scale,
                              unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    prepare_q8_0_into_avx512(in, dst_qs, dst_scale, width);
    return;
  }
#endif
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
#if AIAH_ENABLE_Q8_0 && !defined(AIAH_HOST_TEST)
__attribute__((target("avx512f,avx512bw"))) static void
widen_q8_0_pair_avx512(const int8_t *src, int16_t *dst) {
  _mm512_store_si512((void *)(dst + 0),
                     _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(src + 0))));
  _mm512_store_si512((void *)(dst + 32),
                     _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(src + 32))));
}
#endif

static void prepare_q8_0_batch_slot(const float *in, unsigned b,
                                    unsigned width) {
  prepare_q8_0_into(in, act_q8_0_batch[b], act_q8_0_scale_batch[b], width);
#if AIAH_ENABLE_Q8_0
  if (width <= QUANT_Q8_0_T_MAX_WIDTH && (width & 63u) == 0u) {
    unsigned np = width >> 6;
    for (unsigned pi = 0; pi < np; pi++) {
      const int8_t *src = act_q8_0_batch[b] + pi * 64u;
      int16_t *dst = act_q8_0_t_qs16[pi][b];
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        widen_q8_0_pair_avx512(src, dst);
      } else
#endif
      {
        for (unsigned j = 0; j < 64u; j++)
          dst[j] = (int16_t)src[j];
      }
      act_q8_0_t_s0[pi][b] = act_q8_0_scale_batch[b][pi * 2u + 0u];
      act_q8_0_t_s1[pi][b] = act_q8_0_scale_batch[b][pi * 2u + 1u];
    }
  }
#endif
}

static void prepare_q8_0_batch_worker(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= prep_batch_n)
      break;
    prepare_q8_0_batch_slot(prep_batch_in + (size_t)b * prep_batch_stride, b,
                            prep_batch_width);
  }
}

static void prepare_q8_0_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  if (batch_n < 4u || !ap_workers) {
    for (unsigned b = 0; b < batch_n; b++)
      prepare_q8_0_batch_slot(in_base + (size_t)b * in_stride, b, width);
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
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q8_0_vnni_load2(const uint8_t *p, __m512i *aw, __mmask64 *neg, float *dw0,
                float *dw1) {
  uint16_t d0b, d1b;
  __builtin_memcpy(&d0b, p, sizeof(d0b));
  __builtin_memcpy(&d1b, p + 34, sizeof(d1b));
  __m128 d2 = f16x4_to_ps_f16c(d0b, d1b, 0, 0);
  *dw0 = _mm_cvtss_f32(d2);
  *dw1 = _mm_cvtss_f32(_mm_shuffle_ps(d2, d2, 1));
  __m256i w0 = _mm256_loadu_si256((const __m256i *)(p + 2));
  __m256i w1 = _mm256_loadu_si256((const __m256i *)(p + 36));
  __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
  *aw = _mm512_abs_epi8(w);
  *neg = _mm512_movepi8_mask(w);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q8_0_vnni_load2_raw(const uint8_t *p, __m512i *aw, __mmask64 *neg,
                    uint16_t *d0b, uint16_t *d1b) {
  __builtin_memcpy(d0b, p, sizeof(*d0b));
  __builtin_memcpy(d1b, p + 34, sizeof(*d1b));
  __m256i w0 = _mm256_loadu_si256((const __m256i *)(p + 2));
  __m256i w1 = _mm256_loadu_si256((const __m256i *)(p + 36));
  __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
  *aw = _mm512_abs_epi8(w);
  *neg = _mm512_movepi8_mask(w);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q8_0_vnni_dot2(__m512i aw, __mmask64 neg, __m512i x, int32_t *s0, int32_t *s1) {
  const __m512i zero = _mm512_setzero_si512();
  // x is in [-127, 127], so -x never overflows; when w==0, aw==0 -> 0*x==0.
  __m512i sx = _mm512_mask_sub_epi8(x, neg, zero, x);
  __m512i prod = _mm512_dpbusd_epi32(zero, aw, sx);
  *s0 = hsum8_epi32(_mm512_castsi512_si256(prod));
  *s1 = hsum8_epi32(_mm512_extracti64x4_epi64(prod, 1));
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q8_0_vnni_dot2_x4(__m512i aw, __mmask64 neg, __m512i x, __m128i *x0,
                  __m128i *x1) {
  const __m512i zero = _mm512_setzero_si512();
  __m512i sx = _mm512_mask_sub_epi8(x, neg, zero, x);
  __m512i prod = _mm512_dpbusd_epi32(zero, aw, sx);
  __m256i lo = _mm512_castsi512_si256(prod);
  __m256i hi = _mm512_extracti64x4_epi64(prod, 1);
  *x0 = _mm_add_epi32(_mm256_castsi256_si128(lo),
                      _mm256_extracti128_si256(lo, 1));
  *x1 = _mm_add_epi32(_mm256_castsi256_si128(hi),
                      _mm256_extracti128_si256(hi, 1));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static float
dot_q8_0_avx512_vnni_at(const uint8_t *p, const int8_t *x_arr,
                        const float *s_arr, unsigned width) {
  float total = 0.0f;
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    __builtin_prefetch(p + 68 * 4, 0, 2);
    __builtin_prefetch(p + 68 * 4 + 64, 0, 2);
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static void
dot_q8_0_2rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1, unsigned width,
                           float *out0, float *out1) {
  float t0 = 0.0f, t1 = 0.0f;
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    __builtin_prefetch(p0 + 68 * 4, 0, 2);
    __builtin_prefetch(p1 + 68 * 4, 0, 2);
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q8_0_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  __m128 totals = _mm_setzero_ps();
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    __builtin_prefetch(p0 + 68 * 4, 0, 2);
    __builtin_prefetch(p0 + 68 * 4 + 64, 0, 2);
    __builtin_prefetch(p1 + 68 * 4, 0, 2);
    __builtin_prefetch(p1 + 68 * 4 + 64, 0, 2);
    __builtin_prefetch(p2 + 68 * 4, 0, 2);
    __builtin_prefetch(p2 + 68 * 4 + 64, 0, 2);
    __builtin_prefetch(p3 + 68 * 4, 0, 2);
    __builtin_prefetch(p3 + 68 * 4 + 64, 0, 2);
    unsigned bi = i / 32u;
    __m128 sx0 = _mm_set1_ps(act_q8_0_scale[bi + 0u]);
    __m128 sx1 = _mm_set1_ps(act_q8_0_scale[bi + 1u]);
    __m512i x = _mm512_load_si512((const void *)(act_q8_0 + i));

    __m512i aw;
    __mmask64 neg;
    uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
    __m128i r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1;

    q8_0_vnni_load2_raw(p0, &aw, &neg, &a0, &b0);
    q8_0_vnni_dot2_x4(aw, neg, x, &r0_0, &r0_1);
    q8_0_vnni_load2_raw(p1, &aw, &neg, &a1, &b1);
    q8_0_vnni_dot2_x4(aw, neg, x, &r1_0, &r1_1);
    q8_0_vnni_load2_raw(p2, &aw, &neg, &a2, &b2);
    q8_0_vnni_dot2_x4(aw, neg, x, &r2_0, &r2_1);
    q8_0_vnni_load2_raw(p3, &aw, &neg, &a3, &b3);
    q8_0_vnni_dot2_x4(aw, neg, x, &r3_0, &r3_1);

    __m128i s0_4 = hsum4x4_epi32(r0_0, r1_0, r2_0, r3_0);
    __m128i s1_4 = hsum4x4_epi32(r0_1, r1_1, r2_1, r3_1);
    __m128 dw0_4 = f16x4_to_ps_f16c(a0, a1, a2, a3);
    __m128 dw1_4 = f16x4_to_ps_f16c(b0, b1, b2, b3);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw0_4, sx0), _mm_cvtepi32_ps(s0_4), totals);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw1_4, sx1), _mm_cvtepi32_ps(s1_4), totals);

    p0 += 68;
    p1 += 68;
    p2 += 68;
    p3 += 68;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  if (i < width) {
    unsigned bi = i / 32u;
    res[0] += dot_q8_0_avx2_at(p0, act_q8_0 + i, act_q8_0_scale + bi, width - i);
    res[1] += dot_q8_0_avx2_at(p1, act_q8_0 + i, act_q8_0_scale + bi, width - i);
    res[2] += dot_q8_0_avx2_at(p2, act_q8_0 + i, act_q8_0_scale + bi, width - i);
    res[3] += dot_q8_0_avx2_at(p3, act_q8_0 + i, act_q8_0_scale + bi, width - i);
  }
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
// Pure-vpdpwssd 2-row Q8_0 pair microkernel: widens 64 int8 weights via 2
// vpmovsxbw (zero abs/sign/mask_sub) and reduces 4 tokens at a time via
// hsum4x16_512_epi32.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q8_0_vpdpwssd_2rows_pair(const uint8_t *p0, const uint8_t *p1,
                         const int16_t (*x_row)[64], const float *s0_row,
                         const float *s1_row, unsigned batch_n, float *out0,
                         float *out1) {
  uint16_t a0, b0, a1, b1;
  __builtin_memcpy(&a0, p0 + 0, 2);
  __builtin_memcpy(&b0, p0 + 34, 2);
  __builtin_memcpy(&a1, p1 + 0, 2);
  __builtin_memcpy(&b1, p1 + 34, 2);
  __m128 dw = f16x4_to_ps_f16c(a0, b0, a1, b1);
  __m128 dw0_0 = _mm_shuffle_ps(dw, dw, 0x00);
  __m128 dw0_1 = _mm_shuffle_ps(dw, dw, 0x55);
  __m128 dw1_0 = _mm_shuffle_ps(dw, dw, 0xaa);
  __m128 dw1_1 = _mm_shuffle_ps(dw, dw, 0xff);
  __m512i w0a = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(p0 + 2)));
  __m512i w0b = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(p0 + 36)));
  __m512i w1a = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(p1 + 2)));
  __m512i w1b = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(p1 + 36)));
  const __m512i zero = _mm512_setzero_si512();
  unsigned b = 0;
  for (; b + 3u < batch_n; b += 4u) {
    __m512i x0a = _mm512_load_si512((const void *)(x_row[b + 0u] + 0));
    __m512i x0b = _mm512_load_si512((const void *)(x_row[b + 0u] + 32));
    __m512i x1a = _mm512_load_si512((const void *)(x_row[b + 1u] + 0));
    __m512i x1b = _mm512_load_si512((const void *)(x_row[b + 1u] + 32));
    __m512i x2a = _mm512_load_si512((const void *)(x_row[b + 2u] + 0));
    __m512i x2b = _mm512_load_si512((const void *)(x_row[b + 2u] + 32));
    __m512i x3a = _mm512_load_si512((const void *)(x_row[b + 3u] + 0));
    __m512i x3b = _mm512_load_si512((const void *)(x_row[b + 3u] + 32));

    __m128i sum00 = hsum4x16_512_epi32(
        _mm512_dpwssd_epi32(zero, w0a, x0a), _mm512_dpwssd_epi32(zero, w0a, x1a),
        _mm512_dpwssd_epi32(zero, w0a, x2a), _mm512_dpwssd_epi32(zero, w0a, x3a));
    __m128i sum01 = hsum4x16_512_epi32(
        _mm512_dpwssd_epi32(zero, w0b, x0b), _mm512_dpwssd_epi32(zero, w0b, x1b),
        _mm512_dpwssd_epi32(zero, w0b, x2b), _mm512_dpwssd_epi32(zero, w0b, x3b));
    __m128i sum10 = hsum4x16_512_epi32(
        _mm512_dpwssd_epi32(zero, w1a, x0a), _mm512_dpwssd_epi32(zero, w1a, x1a),
        _mm512_dpwssd_epi32(zero, w1a, x2a), _mm512_dpwssd_epi32(zero, w1a, x3a));
    __m128i sum11 = hsum4x16_512_epi32(
        _mm512_dpwssd_epi32(zero, w1b, x0b), _mm512_dpwssd_epi32(zero, w1b, x1b),
        _mm512_dpwssd_epi32(zero, w1b, x2b), _mm512_dpwssd_epi32(zero, w1b, x3b));

    __m128 sx0 = _mm_load_ps(s0_row + b);
    __m128 sx1 = _mm_load_ps(s1_row + b);
    __m128 t0 = _mm_loadu_ps(out0 + b);
    t0 = _mm_fmadd_ps(_mm_mul_ps(dw0_0, sx0), _mm_cvtepi32_ps(sum00), t0);
    t0 = _mm_fmadd_ps(_mm_mul_ps(dw0_1, sx1), _mm_cvtepi32_ps(sum01), t0);
    _mm_storeu_ps(out0 + b, t0);

    __m128 t1 = _mm_loadu_ps(out1 + b);
    t1 = _mm_fmadd_ps(_mm_mul_ps(dw1_0, sx0), _mm_cvtepi32_ps(sum10), t1);
    t1 = _mm_fmadd_ps(_mm_mul_ps(dw1_1, sx1), _mm_cvtepi32_ps(sum11), t1);
    _mm_storeu_ps(out1 + b, t1);
  }
  float dwa[4];
  _mm_storeu_ps(dwa, dw);
  for (; b < batch_n; b++) {
    __m512i xa = _mm512_load_si512((const void *)(x_row[b] + 0));
    __m512i xb = _mm512_load_si512((const void *)(x_row[b] + 32));
    __m128i s4 = hsum4x16_512_epi32(
        _mm512_dpwssd_epi32(zero, w0a, xa), _mm512_dpwssd_epi32(zero, w0b, xb),
        _mm512_dpwssd_epi32(zero, w1a, xa), _mm512_dpwssd_epi32(zero, w1b, xb));
    int32_t sa[4];
    _mm_storeu_si128((__m128i *)sa, s4);
    out0[b] += (dwa[0] * s0_row[b]) * (float)sa[0];
    out0[b] += (dwa[1] * s1_row[b]) * (float)sa[1];
    out1[b] += (dwa[2] * s0_row[b]) * (float)sa[2];
    out1[b] += (dwa[3] * s1_row[b]) * (float)sa[3];
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q8_0_2rows_batch_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                 unsigned width, unsigned batch_n,
                                 float *out0, float *out1) {
  unsigned np = width >> 6;
  for (unsigned b = 0; b < batch_n; b++) {
    out0[b] = 0.0f;
    out1[b] = 0.0f;
  }
  for (unsigned pi = 0; pi < np; pi++) {
    __builtin_prefetch(p0 + 68 * 4, 0, 2);
    __builtin_prefetch(p1 + 68 * 4, 0, 2);
    q8_0_vpdpwssd_2rows_pair(p0, p1, act_q8_0_t_qs16[pi], act_q8_0_t_s0[pi],
                             act_q8_0_t_s1[pi], batch_n, out0, out1);
    p0 += 68;
    p1 += 68;
  }
}

// K-outer 16-row tiled pure-vpdpwssd Q8_0 GEMM: keeps each 16 KiB pair slice
// of act_q8_0_t_qs16[pi] 100% L1d-resident across all 16 weight rows.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q8_0_tile_batch_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                unsigned n_rows, unsigned width,
                                unsigned batch_n,
                                float out_tile[][AIAH_PREFILL_BATCH]) {
  unsigned np = width >> 6;
  for (unsigned rr = 0; rr < n_rows; rr++) {
    for (unsigned b = 0; b < batch_n; b++)
      out_tile[rr][b] = 0.0f;
  }
  for (unsigned pi = 0; pi < np; pi++) {
    const int16_t (*x_row)[64] = act_q8_0_t_qs16[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    size_t poff = (size_t)pi * 68u;
    for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
      const uint8_t *p0 = base + (size_t)rr * row_bytes + poff;
      const uint8_t *p1 = p0 + row_bytes;
      if (rr + 3u < n_rows) {
        __builtin_prefetch(p0 + row_bytes * 2u, 0, 2);
        __builtin_prefetch(p1 + row_bytes * 2u, 0, 2);
      } else if (pi + 1u < np) {
        __builtin_prefetch(base + poff + 68u, 0, 2);
        __builtin_prefetch(base + row_bytes + poff + 68u, 0, 2);
      }
      q8_0_vpdpwssd_2rows_pair(p0, p1, x_row, s0_row, s1_row, batch_n,
                               out_tile[rr], out_tile[rr + 1u]);
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static void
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

static inline void dot_q8_0_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q8_0_4rows_avx512_vnni(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
#endif
  dot_q8_0_2rows(p0, p1, width, o0, o1);
  dot_q8_0_2rows(p2, p3, width, o2, o3);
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
static float *model_logits_dst;
static volatile uint32_t mv_argmax_lock __attribute__((aligned(64)));
static int model_argmax_ignore_eos;
static int model_argmax_valid;
static unsigned model_argmax_id;
static float model_argmax_val;
static int model_argmax_has_nan;
static int mv_track_argmax;

static float matvec_row_dot(Tensor t, unsigned row) {
  const uint8_t *p = tensor_row_addr(t, row);
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K)
    return dot_q6_k(p, t.width);
#endif
#if AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q4_K)
    return dot_q4_k(p, t.width);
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

// Hybrid 80% static + 20% dynamic work-stealing range partitioner:
// Gives each vCPU a contiguous static weight stream (~80% of rows, zero atomic
// contention, optimal HW L2/L3 stream prefetcher linearity) while reserving the
// final ~20% for fine-grained stealing so KVM host preemption cannot stall a
// barrier.
static inline int smp_next_range(unsigned tid, unsigned total, unsigned align,
                                 unsigned chunk, int *did_static,
                                 unsigned *out_start, unsigned *out_end) {
  unsigned nw = ap_workers + 1u;
  if (nw == 1u) {
    if (*did_static)
      return 0;
    *did_static = 1;
    *out_start = 0u;
    *out_end = total;
    return total > 0u;
  }
  unsigned static_per = ((total * 4u) / (5u * nw)) & ~(align - 1u);
  if (!*did_static) {
    *did_static = 1;
    if (static_per > 0u) {
      *out_start = tid * static_per;
      *out_end = *out_start + static_per;
      return 1;
    }
  }
  unsigned dyn_base = nw * static_per;
  unsigned off = __atomic_fetch_add(&ap_next, chunk, __ATOMIC_RELAXED);
  unsigned start = dyn_base + off;
  if (start >= total)
    return 0;
  unsigned end = start + chunk;
  if (end > total)
    end = total;
  *out_start = start;
  *out_end = end;
  return 1;
}

static void matvec_worker(unsigned tid) {
  Tensor t = mv_tensor;
  float *out = mv_output;
  int track = mv_track_argmax;
  int ignore_eos = model_argmax_ignore_eos;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned chunk = rows > 8192u ? 512u : (rows <= 64u ? 8u : 32u);
  unsigned local_best_id = 0;
  float local_best_val = -1e30f;
  int local_found = 0;
  int local_nan = 0;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 4u, chunk, &did_static, &start, &end)) {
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
    } else
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q4_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                       p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                       &out[r + 2u], &out[r + 3u]);
      }
      for (; r < end; r++)
        out[r] = dot_q4_k(base + (size_t)r * row_bytes, t.width);
    } else
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q8_0_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                       p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                       &out[r + 2u], &out[r + 3u]);
      }
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q8_0_2rows(p0, p0 + row_bytes, t.width, &out[r], &out[r + 1u]);
      }
      if (r < end)
        out[r] = dot_q8_0(base + (size_t)r * row_bytes, t.width);
    } else
#endif
    {
      for (; r < end; r++)
        out[r] = matvec_row_dot(t, r);
    }
    if (track) {
      for (unsigned i = start; i < end; i++) {
        float v = out[i];
        if (v != v) {
          local_nan = 1;
          continue;
        }
        if (ignore_eos && (i == 248044u || i == 248046u))
          continue;
        if (!local_found || v > local_best_val ||
            (v == local_best_val && i < local_best_id)) {
          local_best_val = v;
          local_best_id = i;
          local_found = 1;
        }
      }
    }
  }
  if (track) {
    while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
#ifndef AIAH_HOST_TEST
      __asm__ volatile("pause");
#endif
    }
    if (local_nan)
      model_argmax_has_nan = 1;
    if (local_found &&
        (!model_argmax_valid || local_best_val > model_argmax_val ||
         (local_best_val == model_argmax_val &&
          local_best_id < model_argmax_id))) {
      model_argmax_val = local_best_val;
      model_argmax_id = local_best_id;
      model_argmax_valid = 1;
    }
    __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
  }
}

static void prepare_input_for_type(uint32_t type, const float *in,
                                   unsigned width) {
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_K) {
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
  run_parallel_tid(matvec_worker);
}

static void matvec(Tensor t, const float *in, float *out) {
  prepare_input_for_type(t.type, in, t.width);
  matvec_prepared(t, out);
}

static void matvec_lm_head(Tensor t, const float *in, float *out) {
  prepare_input_for_type(t.type, in, t.width);
  mv_tensor = t;
  mv_output = out;
  model_argmax_valid = 0;
  model_argmax_id = 0;
  model_argmax_val = -1e30f;
  model_argmax_has_nan = 0;
  mv_argmax_lock = 0;
  mv_track_argmax = 1;
  run_parallel_tid(matvec_worker);
  mv_track_argmax = 0;
}

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
static int mv_swiglu_prep_q8k;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
silu_mul_avx512(float *dst, const float *g, const float *u, unsigned n) {
  unsigned i = 0;
  for (; i + 16u <= n; i += 16u) {
    __m512 gv = _mm512_loadu_ps(g + i);
    __m512 uv = _mm512_loadu_ps(u + i);
    _mm512_storeu_ps(dst + i, _mm512_mul_ps(silu_avx512(gv), uv));
  }
  for (; i < n; i++)
    dst[i] = silu_f(g[i]) * u[i];
}
#endif

static void matvec_swiglu_worker(unsigned tid) {
  Tensor tg = mv_tensor;
  Tensor tu = mv_tensor2;
  float *out = mv_output;
  int prep_q8k = mv_swiglu_prep_q8k;
  unsigned rows = tg.rows;
  size_t rbg = tensor_row_bytes(tg.width, tg.type);
  size_t rbu = tensor_row_bytes(tu.width, tu.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned chunk = 256u;
  float gbuf[256] __attribute__((aligned(64)));
  float ubuf[256] __attribute__((aligned(64)));
  int did_static = 0;
  unsigned range_start, range_end;
  while (smp_next_range(tid, rows, 256u, chunk, &did_static, &range_start,
                        &range_end)) {
    for (unsigned start = range_start; start < range_end; start += chunk) {
      unsigned end = start + chunk;
      if (end > range_end)
        end = range_end;
      unsigned n = end - start;
      unsigned r = 0;
      for (; r + 3u < n; r += 4u) {
        const uint8_t *pg = bg + (size_t)(start + r) * rbg;
#if AIAH_ENABLE_Q4_K
        if (tg.type == GGML_TYPE_Q4_K) {
          dot_q4_k_4rows(pg, pg + rbg, pg + rbg * 2u, pg + rbg * 3u, tg.width,
                         &gbuf[r], &gbuf[r + 1u], &gbuf[r + 2u], &gbuf[r + 3u]);
        } else
#endif
        {
          dot_q6_k_4rows(pg, pg + rbg, pg + rbg * 2u, pg + rbg * 3u, tg.width,
                         &gbuf[r], &gbuf[r + 1u], &gbuf[r + 2u], &gbuf[r + 3u]);
        }
      }
      for (; r < n; r++)
        gbuf[r] = matvec_row_dot(tg, start + r);

      r = 0;
      for (; r + 3u < n; r += 4u) {
        const uint8_t *pu = bu + (size_t)(start + r) * rbu;
#if AIAH_ENABLE_Q4_K
        if (tu.type == GGML_TYPE_Q4_K) {
          dot_q4_k_4rows(pu, pu + rbu, pu + rbu * 2u, pu + rbu * 3u, tu.width,
                         &ubuf[r], &ubuf[r + 1u], &ubuf[r + 2u], &ubuf[r + 3u]);
        } else
#endif
        {
          dot_q6_k_4rows(pu, pu + rbu, pu + rbu * 2u, pu + rbu * 3u, tu.width,
                         &ubuf[r], &ubuf[r + 1u], &ubuf[r + 2u], &ubuf[r + 3u]);
        }
      }
      for (; r < n; r++)
        ubuf[r] = matvec_row_dot(tu, start + r);

#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        silu_mul_avx512(out + start, gbuf, ubuf, n);
      } else
#endif
      {
        for (unsigned i = 0; i < n; i++)
          out[start + i] = silu_f(gbuf[i]) * ubuf[i];
      }
      if (prep_q8k && n == 256u) {
        prepare_q8_k_block(out + start, &act_q8_k_alt[start >> 8]);
      }
    }
  }
}

static void matvec_swiglu_prepared(Tensor gate_t, Tensor up_t, float *out,
                                   int prep_q8k) {
  mv_tensor = gate_t;
  mv_tensor2 = up_t;
  mv_output = out;
  mv_swiglu_prep_q8k = prep_q8k && ((gate_t.rows & 255u) == 0u);
  run_parallel_tid(matvec_swiglu_worker);
  if (mv_swiglu_prep_q8k) {
    BlockQ8K *tmp = act_q8_k;
    act_q8_k = act_q8_k_alt;
    act_q8_k_alt = tmp;
  }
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

// Fused multi-projection dispatcher for up to 4 same-input tensors (e.g.
// attn_qkv + attn_gate + ssm_beta + ssm_alpha or attn_q + attn_k + attn_v)
// in a single SMP barrier.
static Tensor mv_multi_t[4];
static float *mv_multi_out[4];
static unsigned mv_multi_count;
static unsigned mv_multi_offsets[5];

static void matvec_multi_worker(unsigned tid) {
  unsigned n = mv_multi_count;
  unsigned total = mv_multi_offsets[n];
  const unsigned chunk = 32u;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, total, 4u, chunk, &did_static, &start, &end)) {
    unsigned idx = start;
    while (idx < end) {
      unsigned ti = 0;
      while (ti + 1u < n && idx >= mv_multi_offsets[ti + 1u])
        ti++;
      Tensor t = mv_multi_t[ti];
      float *out = mv_multi_out[ti];
      unsigned t_end = mv_multi_offsets[ti + 1u];
      unsigned sub_end = end < t_end ? end : t_end;
      unsigned r = idx - mv_multi_offsets[ti];
      unsigned r_end = sub_end - mv_multi_offsets[ti];
      size_t row_bytes = tensor_row_bytes(t.width, t.type);
      const uint8_t *base = weights_base + t.offset;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q6_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                         &out[r + 2u], &out[r + 3u]);
        }
        for (; r < r_end; r++)
          out[r] = dot_q6_k(base + (size_t)r * row_bytes, t.width);
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q4_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                         &out[r + 2u], &out[r + 3u]);
        }
        for (; r < r_end; r++)
          out[r] = dot_q4_k(base + (size_t)r * row_bytes, t.width);
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q8_0_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                         &out[r + 2u], &out[r + 3u]);
        }
        for (; r + 1u < r_end; r += 2u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q8_0_2rows(p0, p0 + row_bytes, t.width, &out[r], &out[r + 1u]);
        }
        if (r < r_end)
          out[r] = dot_q8_0(base + (size_t)r * row_bytes, t.width);
        idx = sub_end;
        continue;
      }
#endif
      for (; r < r_end; r++)
        out[r] = matvec_row_dot(t, r);
      idx = sub_end;
    }
  }
}

static void matvec_multi_prepared(unsigned count, const Tensor *ts,
                                  float *const *outs) {
  mv_multi_count = count;
  unsigned off = 0;
  for (unsigned i = 0; i < count; i++) {
    mv_multi_t[i] = ts[i];
    mv_multi_out[i] = outs[i];
    mv_multi_offsets[i] = off;
    off += ts[i].rows;
  }
  mv_multi_offsets[count] = off;
  run_parallel_tid(matvec_multi_worker);
}

#if AIAH_ENABLE_BATCH_PREFILL
static unsigned mv_batch_n;
static unsigned mv_batch_stride;
static unsigned mv_multi_strides[4];

static void matvec_batch_worker(unsigned tid) {
  Tensor t = mv_tensor;
  float *out = mv_output;
  unsigned batch_n = mv_batch_n;
  unsigned stride = mv_batch_stride;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned chunk = rows > 4096u ? 64u : (rows <= 64u ? 8u : 32u);
  float vals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float vals1[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 16u, chunk, &did_static, &start, &end)) {
    unsigned r = start;
#if AIAH_ENABLE_Q6_K
    if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni && batch_n >= 8u) {
        float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
        for (; r + 15u < end; r += 16u) {
          dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                          row_bytes, 16u, t.width, batch_n,
                                          tile);
          for (unsigned b = 0; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + r;
            for (unsigned rr = 0; rr < 16u; rr++)
              dst[rr] = tile[rr][b];
          }
        }
      }
#endif
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q6_k_2rows_batch(p0, p0 + row_bytes, t.width, batch_n, vals0,
                             vals1);
        for (unsigned b = 0; b < batch_n; b++) {
          out[(size_t)b * stride + r + 0u] = vals0[b];
          out[(size_t)b * stride + r + 1u] = vals1[b];
        }
      }
      if (r < end) {
        dot_q6_k_batch_row(base + (size_t)r * row_bytes, t.width, batch_n,
                           vals0);
        for (unsigned b = 0; b < batch_n; b++)
          out[(size_t)b * stride + r] = vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      for (; r < end; r++) {
        dot_q4_k_batch_row(base + (size_t)r * row_bytes, t.width, batch_n,
                           vals0);
        for (unsigned b = 0; b < batch_n; b++)
          out[(size_t)b * stride + r] = vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni && t.width <= QUANT_Q8_0_T_MAX_WIDTH &&
          (t.width & 63u) == 0u) {
        if (batch_n >= 8u) {
          float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
          for (; r + 15u < end; r += 16u) {
            dot_q8_0_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                            row_bytes, 16u, t.width, batch_n,
                                            tile);
            for (unsigned b = 0; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              for (unsigned rr = 0; rr < 16u; rr++)
                dst[rr] = tile[rr][b];
            }
          }
        }
        for (; r + 1u < end; r += 2u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q8_0_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, batch_n,
                                           vals0, vals1);
          for (unsigned b = 0; b < batch_n; b++) {
            out[(size_t)b * stride + r + 0u] = vals0[b];
            out[(size_t)b * stride + r + 1u] = vals1[b];
          }
        }
      }
#endif
      for (; r < end; r++) {
        const uint8_t *p = base + (size_t)r * row_bytes;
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
      }
      continue;
    }
#endif
    fail();
  }
}

static void matvec_batch_prepared(Tensor t, float *out_base,
                                  unsigned out_stride, unsigned batch_n) {
  mv_tensor = t;
  mv_output = out_base;
  mv_batch_n = batch_n;
  mv_batch_stride = out_stride;
  run_parallel_tid(matvec_batch_worker);
}

static void matvec_batch_multi_worker(unsigned tid) {
  unsigned n = mv_multi_count;
  unsigned total = mv_multi_offsets[n];
  unsigned batch_n = mv_batch_n;
  const unsigned chunk = 32u;
  float vals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float vals1[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, total, 16u, chunk, &did_static, &start, &end)) {
    unsigned idx = start;
    while (idx < end) {
      unsigned ti = 0;
      while (ti + 1u < n && idx >= mv_multi_offsets[ti + 1u])
        ti++;
      Tensor t = mv_multi_t[ti];
      float *out = mv_multi_out[ti];
      unsigned stride = mv_multi_strides[ti];
      unsigned t_end = mv_multi_offsets[ti + 1u];
      unsigned sub_end = end < t_end ? end : t_end;
      unsigned r = idx - mv_multi_offsets[ti];
      unsigned r_end = sub_end - mv_multi_offsets[ti];
      size_t row_bytes = tensor_row_bytes(t.width, t.type);
      const uint8_t *base = weights_base + t.offset;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni && batch_n >= 8u) {
          float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
          for (; r + 15u < r_end; r += 16u) {
            dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                            row_bytes, 16u, t.width, batch_n,
                                            tile);
            for (unsigned b = 0; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              for (unsigned rr = 0; rr < 16u; rr++)
                dst[rr] = tile[rr][b];
            }
          }
        }
#endif
        for (; r + 1u < r_end; r += 2u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q6_k_2rows_batch(p0, p0 + row_bytes, t.width, batch_n, vals0,
                               vals1);
          for (unsigned b = 0; b < batch_n; b++) {
            out[(size_t)b * stride + r + 0u] = vals0[b];
            out[(size_t)b * stride + r + 1u] = vals1[b];
          }
        }
        if (r < r_end) {
          dot_q6_k_batch_row(base + (size_t)r * row_bytes, t.width, batch_n,
                             vals0);
          for (unsigned b = 0; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
        for (; r < r_end; r++) {
          dot_q4_k_batch_row(base + (size_t)r * row_bytes, t.width, batch_n,
                             vals0);
          for (unsigned b = 0; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni && t.width <= QUANT_Q8_0_T_MAX_WIDTH &&
            (t.width & 63u) == 0u) {
          if (batch_n >= 8u) {
            float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
            for (; r + 15u < r_end; r += 16u) {
              dot_q8_0_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                              row_bytes, 16u, t.width, batch_n,
                                              tile);
              for (unsigned b = 0; b < batch_n; b++) {
                float *dst = out + (size_t)b * stride + r;
                for (unsigned rr = 0; rr < 16u; rr++)
                  dst[rr] = tile[rr][b];
              }
            }
          }
          for (; r + 1u < r_end; r += 2u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            dot_q8_0_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width,
                                             batch_n, vals0, vals1);
            for (unsigned b = 0; b < batch_n; b++) {
              out[(size_t)b * stride + r + 0u] = vals0[b];
              out[(size_t)b * stride + r + 1u] = vals1[b];
            }
          }
        }
#endif
        for (; r < r_end; r++) {
          const uint8_t *p = base + (size_t)r * row_bytes;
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
        }
        idx = sub_end;
        continue;
      }
#endif
      fail();
    }
  }
}

static void matvec_batch_multi_prepared(unsigned count, const Tensor *ts,
                                        float *const *outs,
                                        const unsigned *strides,
                                        unsigned batch_n) {
  mv_multi_count = count;
  mv_batch_n = batch_n;
  unsigned off = 0;
  for (unsigned i = 0; i < count; i++) {
    mv_multi_t[i] = ts[i];
    mv_multi_out[i] = outs[i];
    mv_multi_strides[i] = strides[i];
    mv_multi_offsets[i] = off;
    off += ts[i].rows;
  }
  mv_multi_offsets[count] = off;
  run_parallel_tid(matvec_batch_multi_worker);
}

static void matvec_batch(Tensor t, const float *in_base, unsigned in_stride,
                         float *out_base, unsigned out_stride,
                         unsigned batch_n) {
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q6_K || t.type == GGML_TYPE_Q4_K) {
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

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
static void matvec_batch_swiglu_worker(unsigned tid) {
  Tensor tg = mv_tensor;
  Tensor tu = mv_tensor2;
  float *out = mv_output;
  unsigned batch_n = mv_batch_n;
  unsigned stride = mv_batch_stride;
  unsigned rows = tg.rows;
  size_t rbg = tensor_row_bytes(tg.width, tg.type);
  size_t rbu = tensor_row_bytes(tu.width, tu.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned chunk = 32u;
  float gvals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float uvals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 8u, chunk, &did_static, &start, &end)) {
    unsigned r = start;
#if AIAH_ENABLE_Q6_K && !defined(AIAH_HOST_TEST)
    if (use_avx512_vnni && batch_n >= 8u && tg.type == GGML_TYPE_Q6_K &&
        tu.type == GGML_TYPE_Q6_K) {
      float gtile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
      float utile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
      for (; r + 7u < end; r += 8u) {
        dot_q6_k_swiglu_tile_batch_avx512_vnni(
            bg + (size_t)r * rbg, rbg, bu + (size_t)r * rbu, rbu, 8u, tg.width,
            batch_n, gtile, utile);
        for (unsigned rr = 0; rr < 8u; rr++)
          silu_mul_avx512(gtile[rr], gtile[rr], utile[rr], batch_n);
        for (unsigned b = 0; b < batch_n; b++) {
          float *dst = out + (size_t)b * stride + r;
          for (unsigned rr = 0; rr < 8u; rr++)
            dst[rr] = gtile[rr][b];
        }
      }
    }
#endif
    for (; r < end; r++) {
      const uint8_t *pg = bg + (size_t)r * rbg;
      const uint8_t *pu = bu + (size_t)r * rbu;
#if AIAH_ENABLE_Q6_K
      if (tg.type == GGML_TYPE_Q6_K && tu.type == GGML_TYPE_Q6_K) {
        dot_q6_k_2rows_batch(pg, pu, tg.width, batch_n, gvals0, uvals0);
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          silu_mul_avx512(gvals0, gvals0, uvals0, batch_n);
          for (unsigned b = 0; b < batch_n; b++)
            out[(size_t)b * stride + r] = gvals0[b];
          continue;
        }
#endif
      } else
#endif
      {
#if AIAH_ENABLE_Q4_K
        if (tg.type == GGML_TYPE_Q4_K)
          dot_q4_k_batch_row(pg, tg.width, batch_n, gvals0);
        else
#endif
          dot_q6_k_batch_row(pg, tg.width, batch_n, gvals0);
#if AIAH_ENABLE_Q4_K
        if (tu.type == GGML_TYPE_Q4_K)
          dot_q4_k_batch_row(pu, tu.width, batch_n, uvals0);
        else
#endif
          dot_q6_k_batch_row(pu, tu.width, batch_n, uvals0);
      }
      for (unsigned b = 0; b < batch_n; b++)
        out[(size_t)b * stride + r] = silu_f(gvals0[b]) * uvals0[b];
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
  run_parallel_tid(matvec_batch_swiglu_worker);
}
#endif

// Batched LM head for lossless speculative verification (batch_n <= 16):
// streams the 521 MiB token_embd matrix ONCE across all batch_n tokens,
// computing exact parallel argmax + NaN detection per slot and optionally
// writing slot 0's full logits into slot0_logits (for grammar/budget fallback).
enum { QUANT_SPEC_MAX_BATCH = 16 };
static unsigned mv_lm_batch_n;
static int mv_lm_ignore_eos;
static float *mv_lm_slot0_logits;
static unsigned mv_lm_best_id[QUANT_SPEC_MAX_BATCH];
static float mv_lm_best_val[QUANT_SPEC_MAX_BATCH];
static int mv_lm_found[QUANT_SPEC_MAX_BATCH];
static int mv_lm_nan[QUANT_SPEC_MAX_BATCH];

static void matvec_batch_lm_head_worker(unsigned tid) {
  Tensor t = mv_tensor;
  unsigned batch_n = mv_lm_batch_n;
  int ignore_eos = mv_lm_ignore_eos;
  float *slot0 = mv_lm_slot0_logits;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  const unsigned chunk = 512u;
  float vals0[QUANT_SPEC_MAX_BATCH] __attribute__((aligned(64)));
  float vals1[QUANT_SPEC_MAX_BATCH] __attribute__((aligned(64)));
  unsigned local_id[QUANT_SPEC_MAX_BATCH];
  float local_val[QUANT_SPEC_MAX_BATCH];
  int local_found[QUANT_SPEC_MAX_BATCH];
  int local_nan[QUANT_SPEC_MAX_BATCH];
  for (unsigned b = 0; b < batch_n; b++) {
    local_id[b] = 0;
    local_val[b] = -1e30f;
    local_found[b] = 0;
    local_nan[b] = 0;
  }
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 16u, chunk, &did_static, &start, &end)) {
    unsigned r = start;
#define LM_UPDATE_ROW(row_idx, vals)                                           \
  do {                                                                         \
    unsigned rid_ = (row_idx);                                                 \
    if (slot0)                                                                 \
      slot0[rid_] = (vals)[0];                                                 \
    int skip_ = ignore_eos && (rid_ == 248044u || rid_ == 248046u);            \
    for (unsigned b_ = 0; b_ < batch_n; b_++) {                                \
      float v_ = (vals)[b_];                                                   \
      if (v_ != v_) {                                                          \
        local_nan[b_] = 1;                                                     \
        continue;                                                              \
      }                                                                        \
      if (skip_)                                                               \
        continue;                                                              \
      if (!local_found[b_] || v_ > local_val[b_] ||                            \
          (v_ == local_val[b_] && rid_ < local_id[b_])) {                      \
        local_val[b_] = v_;                                                    \
        local_id[b_] = rid_;                                                   \
        local_found[b_] = 1;                                                   \
      }                                                                        \
    }                                                                          \
  } while (0)
#if AIAH_ENABLE_Q6_K
    if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni && batch_n >= 4u) {
        float lm_tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
        for (; r + 15u < end; r += 16u) {
          dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                          row_bytes, 16u, t.width, batch_n,
                                          lm_tile);
          for (unsigned rr = 0; rr < 16u; rr++)
            LM_UPDATE_ROW(r + rr, lm_tile[rr]);
        }
      }
#endif
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q6_k_2rows_batch(p0, p0 + row_bytes, t.width, batch_n, vals0,
                             vals1);
        LM_UPDATE_ROW(r, vals0);
        LM_UPDATE_ROW(r + 1u, vals1);
      }
      if (r < end) {
        dot_q6_k_batch_row(base + (size_t)r * row_bytes, t.width, batch_n,
                           vals0);
        LM_UPDATE_ROW(r, vals0);
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      for (; r < end; r++) {
        dot_q4_k_batch_row(base + (size_t)r * row_bytes, t.width, batch_n,
                           vals0);
        LM_UPDATE_ROW(r, vals0);
      }
      continue;
    }
#endif
    fail();
#undef LM_UPDATE_ROW
  }
  while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  for (unsigned b = 0; b < batch_n; b++) {
    if (local_nan[b])
      mv_lm_nan[b] = 1;
    if (local_found[b] &&
        (!mv_lm_found[b] || local_val[b] > mv_lm_best_val[b] ||
         (local_val[b] == mv_lm_best_val[b] && local_id[b] < mv_lm_best_id[b]))) {
      mv_lm_best_val[b] = local_val[b];
      mv_lm_best_id[b] = local_id[b];
      mv_lm_found[b] = 1;
    }
  }
  __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
}

static void matvec_batch_lm_head_prepared(Tensor t, unsigned batch_n,
                                          unsigned *argmax_out, int *nan_out,
                                          float *slot0_logits, int ignore_eos) {
  if (!batch_n || batch_n > QUANT_SPEC_MAX_BATCH)
    fail();
  mv_tensor = t;
  mv_lm_batch_n = batch_n;
  mv_lm_ignore_eos = ignore_eos;
  mv_lm_slot0_logits = slot0_logits;
  mv_argmax_lock = 0;
  for (unsigned b = 0; b < batch_n; b++) {
    mv_lm_best_id[b] = 0;
    mv_lm_best_val[b] = -1e30f;
    mv_lm_found[b] = 0;
    mv_lm_nan[b] = 0;
  }
  run_parallel_tid(matvec_batch_lm_head_worker);
  for (unsigned b = 0; b < batch_n; b++) {
    argmax_out[b] = mv_lm_best_id[b];
    nan_out[b] = mv_lm_nan[b];
  }
}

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
