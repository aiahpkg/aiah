#ifndef AIAH_METAL_KERNEL_QUANT_H
#define AIAH_METAL_KERNEL_QUANT_H

#include "core.h"
#include "q6k_tile4.h"
#if AIAH_ENABLE_Q4_0
#include "q4_0_repack.h"
#endif

#ifndef AIAH_ENABLE_AVX512_DUAL_FMA
// Permanently disabled (Playbook Step 154: magic-bias FP32 dual-FMA causes
// 1-3 ULP drift vs integer accumulation). Compile out dead f5 kernels &
// branches to recover ~25 KB of .text.
#define AIAH_ENABLE_AVX512_DUAL_FMA 0
#endif

enum { QUANT_MAX_WIDTH = 12288, QUANT_Q8K_BLOCKS = QUANT_MAX_WIDTH / 256 };

// Cached x86 CPUID vendor check (1 = GenuineIntel, 0 = AMD/other) strictly for
// AVX-512 Q8_0 (Intel 4-row vs Zen 4 2-row strip). NEVER use in Q6_K
// (Graveyard #169: vmovdqa64 is strictly faster on real Ice Lake-SP silicon).
#if AIAH_DEF_MAIN
AIAH_API int quant_is_intel_cached = -1;
#else
extern int quant_is_intel_cached;
#endif

__attribute__((noinline)) static int quant_is_intel_init(void) {
  int v;
#ifdef AIAH_HOST_TEST
  v = 1;
#else
  unsigned a = 0, b, c, d;
  __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
  v = (b == 0x756e6547u && d == 0x49656e69u && c == 0x6c65746eu) ? 1 : 0;
#endif
  __atomic_store_n(&quant_is_intel_cached, v, __ATOMIC_RELAXED);
  return v;
}

__attribute__((always_inline)) static inline int quant_is_intel(void) {
  int v = __atomic_load_n(&quant_is_intel_cached, __ATOMIC_RELAXED);
  if (__builtin_expect(v >= 0, 1))
    return v;
  return quant_is_intel_init();
}

// Shared activation quantization scratch buffers (aligned for AVX-512/AVX2).
#if AIAH_ENABLE_BATCH_PREFILL
enum {
  AIAH_Q8K_QS_STRIDE = AIAH_PREFILL_BATCH + 1,
  AIAH_Q8_0_T_STRIDE = AIAH_PREFILL_BATCH + 1
};
static const float *prep_batch_in;
static unsigned prep_batch_stride;
static unsigned prep_batch_n;
static unsigned prep_batch_width;
#endif

#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q5_K
typedef struct {
  int8_t qs[256] __attribute__((aligned(64)));
  int16_t bsums[16] __attribute__((aligned(32)));
  float d;
} BlockQ8K;

// Double-buffered single-token Q8_K activation banks (2 x 15 KiB, L1d-resident)
// so fused producers (e.g. matvec_swiglu_worker) can quantize their output into
// the alternate bank while all vCPUs are still reading the active input bank.
#if AIAH_DEF_MAIN
AIAH_API BlockQ8K act_q8_k_banks[2][QUANT_Q8K_BLOCKS]
    __attribute__((aligned(64)));
AIAH_API BlockQ8K *act_q8_k = act_q8_k_banks[0];
AIAH_API BlockQ8K *act_q8_k_alt = act_q8_k_banks[1];
#if AIAH_ENABLE_BATCH_PREFILL
// +1 token stagger (129 * 256 B = 33,024 B) breaks exact 32 KiB / 8 KiB
// power-of-2 L1d 12-way set aliasing across bi/pi blocks.
// Double-buffered SoA transposed [block][token] batch Q8_K banks:
// Splits qs[256] and bsums[16] (32 B stride, 2 tokens/cache line) from float d,
// eliminating 32 B/token struct padding and L1d set conflicts.
AIAH_API int8_t act_q8_k_qs_banks[2][QUANT_Q8K_BLOCKS][AIAH_Q8K_QS_STRIDE][256]
    __attribute__((aligned(64)));
AIAH_API int8_t (*act_q8_k_qs)[AIAH_Q8K_QS_STRIDE][256] = act_q8_k_qs_banks[0];
AIAH_API int8_t (*act_q8_k_qs_alt)[AIAH_Q8K_QS_STRIDE][256] =
    act_q8_k_qs_banks[1];
AIAH_API int16_t act_q8_k_bsums_banks[2][QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH][16]
    __attribute__((aligned(64)));
AIAH_API int16_t (*act_q8_k_bsums)[AIAH_PREFILL_BATCH][16] =
    act_q8_k_bsums_banks[0];
AIAH_API int16_t (*act_q8_k_bsums_alt)[AIAH_PREFILL_BATCH][16] =
    act_q8_k_bsums_banks[1];
// Contiguous float scale [block][token] for aligned 4-token SIMD loads.
AIAH_API float act_q8_k_batch_d_banks[2][QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
AIAH_API float (*act_q8_k_batch_d)[AIAH_PREFILL_BATCH] =
    act_q8_k_batch_d_banks[0];
AIAH_API float (*act_q8_k_batch_d_alt)[AIAH_PREFILL_BATCH] =
    act_q8_k_batch_d_banks[1];
#endif
#else
extern BlockQ8K act_q8_k_banks[2][QUANT_Q8K_BLOCKS];
extern BlockQ8K *act_q8_k;
extern BlockQ8K *act_q8_k_alt;
#if AIAH_ENABLE_BATCH_PREFILL
extern int8_t act_q8_k_qs_banks[2][QUANT_Q8K_BLOCKS][AIAH_Q8K_QS_STRIDE][256];
extern int8_t (*act_q8_k_qs)[AIAH_Q8K_QS_STRIDE][256];
extern int8_t (*act_q8_k_qs_alt)[AIAH_Q8K_QS_STRIDE][256];
extern int16_t act_q8_k_bsums_banks[2][QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH][16];
extern int16_t (*act_q8_k_bsums)[AIAH_PREFILL_BATCH][16];
extern int16_t (*act_q8_k_bsums_alt)[AIAH_PREFILL_BATCH][16];
extern float act_q8_k_batch_d_banks[2][QUANT_Q8K_BLOCKS][AIAH_PREFILL_BATCH];
extern float (*act_q8_k_batch_d)[AIAH_PREFILL_BATCH];
extern float (*act_q8_k_batch_d_alt)[AIAH_PREFILL_BATCH];
#endif
#endif
#endif

#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
enum { QUANT_Q8_0_T_MAX_WIDTH = 4096 };
#if AIAH_ENABLE_Q4_0
// Pre-packed 4x8 broadcast Q8_0 activation block (128 B = 2x ZMM = 4x YMM):
//   lo[0..31]  = 4x x[0..7]    (AVX-512 x_lo low256  / AVX2 x0)
//   lo[32..63] = 4x x[8..15]   (AVX-512 x_lo high256 / AVX2 x8)
//   hi[0..31]  = 4x x[16..23]  (AVX-512 x_hi low256  / AVX2 x16)
//   hi[32..63] = 4x x[24..31]  (AVX-512 x_hi high256 / AVX2 x24)
typedef struct __attribute__((aligned(64))) {
  int8_t lo[64];
  int8_t hi[64];
} Q8_0_4x8Blk;
_Static_assert(sizeof(Q8_0_4x8Blk) == 128, "Q8_0_4x8Blk must be 128 B");
#endif
#if AIAH_DEF_MAIN
AIAH_API int8_t act_q8_0_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH]
    __attribute__((aligned(64)));
AIAH_API float act_q8_0_scale_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32]
    __attribute__((aligned(64)));
AIAH_API int32_t act_q8_0_xsum_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32]
    __attribute__((aligned(64)));
#if AIAH_ENABLE_Q4_0
AIAH_API Q8_0_4x8Blk
    act_q8_0_4x8_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32]
    __attribute__((aligned(64)));
#endif
#if AIAH_ENABLE_BATCH_PREFILL && AIAH_ENABLE_Q8_0
// Transposed compact int8 Q8_0 batch [pair64][token][64] (4 KiB per 32-token
// L1d strip) + precomputed 128*sum(x) bias for bit-exact uint8 vpdpbusd Q8_0
// GEMM (2x Port-0 throughput vs int16 vpdpwssd, zero vpmovsxbw, shared with
// AVX2 K-outer Q8_0 tiling).
AIAH_API int8_t act_q8_0_t_qs8[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_Q8_0_T_STRIDE][64]
    __attribute__((aligned(64)));
AIAH_API float act_q8_0_t_s0[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
AIAH_API float act_q8_0_t_s1[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
AIAH_API int32_t act_q8_0_t_xsum0[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
AIAH_API int32_t act_q8_0_t_xsum1[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH]
    __attribute__((aligned(64)));
#endif
#else
extern int8_t act_q8_0_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH];
extern float act_q8_0_scale_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32];
extern int32_t act_q8_0_xsum_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32];
#if AIAH_ENABLE_Q4_0
extern Q8_0_4x8Blk act_q8_0_4x8_batch[AIAH_PREFILL_BATCH][QUANT_MAX_WIDTH / 32];
#endif
#if AIAH_ENABLE_BATCH_PREFILL && AIAH_ENABLE_Q8_0
extern int8_t act_q8_0_t_qs8[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_Q8_0_T_STRIDE][64];
extern float act_q8_0_t_s0[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH];
extern float act_q8_0_t_s1[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH];
extern int32_t act_q8_0_t_xsum0[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH];
extern int32_t act_q8_0_t_xsum1[QUANT_Q8_0_T_MAX_WIDTH / 64][AIAH_PREFILL_BATCH];
#endif
#endif
#define act_q8_0 (act_q8_0_batch[0])
#define act_q8_0_scale (act_q8_0_scale_batch[0])
#define act_q8_0_xsum (act_q8_0_xsum_batch[0])
#if AIAH_ENABLE_Q4_0
#define act_q8_0_4x8 (act_q8_0_4x8_batch[0])
#endif
#endif

#if AIAH_ENABLE_BF16
static float act_bf16_in[QUANT_MAX_WIDTH] __attribute__((aligned(64)));
#if AIAH_ENABLE_BATCH_PREFILL
static const float *act_bf16_batch_ptr;
static unsigned act_bf16_batch_stride;
#endif
#endif

#if !defined(AIAH_HOST_TEST) &&                                                 \
    (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q8_0 ||               \
     AIAH_ENABLE_Q4_0 || AIAH_ENABLE_BF16)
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

// 4x8 256-bit transpose-sum: computes [hsum8(a0), hsum8(a1), hsum8(a2),
// hsum8(a3)] using 1-uop unpack+add instead of microcoded vphaddd.
__attribute__((always_inline, target("avx2"))) static inline __m128i
hsum4x8_256_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
  __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1),
                                 _mm256_unpackhi_epi32(a0, a1));
  __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3),
                                 _mm256_unpackhi_epi32(a2, a3));
  __m256i sum = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23),
                                 _mm256_unpackhi_epi64(s01, s23));
  return _mm_add_epi32(_mm256_castsi256_si128(sum),
                       _mm256_extracti128_si256(sum, 1));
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

// 2-vector 512-bit int32 horizontal reduction: returns [hsum(a0), hsum(a1), ...]
// in 9 insns (5 Port-5 uops) for fused 2-row x 1-token tails.
__attribute__((always_inline, target("avx512f,avx512vl"))) static inline __m128i
hsum2x16_512_epi32(__m512i a0, __m512i a1) {
  __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1),
                               _mm512_unpackhi_epi32(a0, a1));
  __m128i v = fold512_to_128_epi32(s);
  return _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
}

__attribute__((always_inline, target("avx512f,avx512vl"))) static inline __m128
fold512_to_128_ps(__m512 a) {
  __m256 y = _mm256_add_ps(
      _mm512_castps512_ps256(a),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
  return _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
}

__attribute__((always_inline, target("avx512f,avx512vl"))) static inline float
hsum16_ps(__m512 a) {
  __m128 s = fold512_to_128_ps(a);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// 4-vector 512-bit float transpose-reduce: [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
// in 13 insns (vs ~28 insns for 4x _mm512_reduce_add_ps).
__attribute__((always_inline, target("avx512f,avx512vl"))) static inline __m128
hsum4x16_512_ps(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
  __m512 t0 = _mm512_unpacklo_ps(a0, a1);
  __m512 t1 = _mm512_unpackhi_ps(a0, a1);
  __m512 t2 = _mm512_unpacklo_ps(a2, a3);
  __m512 t3 = _mm512_unpackhi_ps(a2, a3);
  __m512 s01 = _mm512_add_ps(t0, t1);
  __m512 s23 = _mm512_add_ps(t2, t3);
  __m512 lo = _mm512_shuffle_ps(s01, s23, 0x44);
  __m512 hi = _mm512_shuffle_ps(s01, s23, 0xee);
  return fold512_to_128_ps(_mm512_add_ps(lo, hi));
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

__attribute__((always_inline)) static inline void
prefetch_q6k_tile4_l2(const Q6kTile4Blk *blk) {
  // An 840-byte Q6kTile4Blk spans 14 contiguous cache lines; prefetch at
  // 128-byte stride into L2 (adjacent-line HW prefetcher pulls odd lines
  // while keeping SW prefetch issue overhead to 7 uops per 4-row block).
  const uint8_t *p = (const uint8_t *)blk;
  __builtin_prefetch(p + 0, 0, 2);
  __builtin_prefetch(p + 128, 0, 2);
  __builtin_prefetch(p + 256, 0, 2);
  __builtin_prefetch(p + 384, 0, 2);
  __builtin_prefetch(p + 512, 0, 2);
  __builtin_prefetch(p + 640, 0, 2);
  __builtin_prefetch(p + 768, 0, 2);
}

__attribute__((always_inline)) static inline void
prefetch_q4k_block_l2(const uint8_t *p) {
  // A 144-byte Q4_K block spans 3 cache lines (+0, +64, +128).
  __builtin_prefetch(p + 0, 0, 2);
  __builtin_prefetch(p + 64, 0, 2);
  __builtin_prefetch(p + 128, 0, 2);
}

__attribute__((always_inline)) static inline void
prefetch_q5k_block_l2(const uint8_t *p) {
  // A 176-byte Q5_K block spans 3 cache lines (+0, +64, +128).
  __builtin_prefetch(p + 0, 0, 2);
  __builtin_prefetch(p + 64, 0, 2);
  __builtin_prefetch(p + 128, 0, 2);
}
#endif

// ---------------------------------------------------------------------------
// Q6_K (256-weight super-blocks, 210 bytes: ql[128], qh[64], scales[16], d)
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q6_K
#ifndef AIAH_HOST_TEST
#if AIAH_DEF_AVX512
AIAH_API void dequant_row_q6_k_avx512(const uint8_t *__restrict__ p,
                                      float *__restrict__ out, unsigned width);
#else
extern void dequant_row_q6_k_avx512(const uint8_t *__restrict__ p,
                                    float *__restrict__ out, unsigned width);
#endif
#if AIAH_DEF_AVX2
AIAH_API void dequant_row_q6_k_avx2(const uint8_t *__restrict__ p,
                                    float *__restrict__ out, unsigned width);
#else
extern void dequant_row_q6_k_avx2(const uint8_t *__restrict__ p,
                                  float *__restrict__ out, unsigned width);
#endif
#endif

static void dequant_row_q6_k(const uint8_t *p, float *out, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dequant_row_q6_k_avx512(p, out, width);
    return;
  }
  if (use_avx2 && use_f16c) {
    dequant_row_q6_k_avx2(p, out, width);
    return;
  }
#endif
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
prepare_q8_k_block_avx512(const float *x, int8_t *qs_dst, int16_t *bsums_dst,
                          float *d_dst) {
  __m512 vmax0 = _mm512_setzero_ps();
  __m512 vmin0 = _mm512_setzero_ps();
  for (unsigned i = 0; i < 256u; i += 32u) {
    __m512 v0 = _mm512_loadu_ps(x + i);
    __m512 v1 = _mm512_loadu_ps(x + i + 16u);
    vmax0 = _mm512_max_ps(vmax0, _mm512_max_ps(v0, v1));
    vmin0 = _mm512_min_ps(vmin0, _mm512_min_ps(v0, v1));
  }
  float max_pos = _mm512_reduce_max_ps(vmax0);
  float min_neg = _mm512_reduce_min_ps(vmin0);
  float amax = max_pos > -min_neg ? max_pos : -min_neg;
  if (amax == 0.0f) {
    *d_dst = 0.0f;
    __m512i z = _mm512_setzero_si512();
    _mm512_store_si512((void *)(qs_dst + 0), z);
    _mm512_store_si512((void *)(qs_dst + 64), z);
    _mm512_store_si512((void *)(qs_dst + 128), z);
    _mm512_store_si512((void *)(qs_dst + 192), z);
    _mm256_store_si256((__m256i *)bsums_dst, _mm256_setzero_si256());
    return;
  }
  float max = (max_pos > -min_neg) ? max_pos : min_neg;
  if (__builtin_expect(max_pos == -min_neg, 0)) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    __m512 vamax = _mm512_set1_ps(amax);
#pragma clang loop unroll(disable)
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
  }
  const float iscale = -127.0f / max;
  const __m512 viscale = _mm512_set1_ps(iscale);
  const __m512i vmin = _mm512_set1_epi32(-128);
  const __m512i vmax = _mm512_set1_epi32(127);
  for (unsigned s = 0; s < 16u; s++) {
    __m512 v = _mm512_mul_ps(viscale, _mm512_loadu_ps(x + s * 16u));
    __m512i q = _mm512_cvtps_epi32(v);
    q = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax, q));
    _mm_store_si128((__m128i *)(qs_dst + s * 16u), _mm512_cvtepi32_epi8(q));
    bsums_dst[s] = (int16_t)_mm512_reduce_add_epi32(q);
  }
  *d_dst = 1.0f / iscale;
}

__attribute__((target("avx2,fma"))) static void
prepare_q8_k_block_avx2(const float *x, int8_t *qs_dst, int16_t *bsums_dst,
                        float *d_dst) {
  __m256 vmax0 = _mm256_setzero_ps();
  __m256 vmin0 = _mm256_setzero_ps();
  for (unsigned i = 0; i < 256u; i += 16u) {
    __m256 v0 = _mm256_loadu_ps(x + i);
    __m256 v1 = _mm256_loadu_ps(x + i + 8u);
    vmax0 = _mm256_max_ps(vmax0, _mm256_max_ps(v0, v1));
    vmin0 = _mm256_min_ps(vmin0, _mm256_min_ps(v0, v1));
  }
  __m128 mx128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
  mx128 = _mm_max_ps(mx128, _mm_movehl_ps(mx128, mx128));
  mx128 = _mm_max_ss(mx128, _mm_shuffle_ps(mx128, mx128, 1));
  float max_pos = _mm_cvtss_f32(mx128);
  __m128 mn128 = _mm_min_ps(_mm256_castps256_ps128(vmin0), _mm256_extractf128_ps(vmin0, 1));
  mn128 = _mm_min_ps(mn128, _mm_movehl_ps(mn128, mn128));
  mn128 = _mm_min_ss(mn128, _mm_shuffle_ps(mn128, mn128, 1));
  float min_neg = _mm_cvtss_f32(mn128);
  float amax = max_pos > -min_neg ? max_pos : -min_neg;
  if (amax == 0.0f) {
    *d_dst = 0.0f;
    __m256i z = _mm256_setzero_si256();
    for (unsigned k = 0; k < 256u; k += 32u)
      _mm256_store_si256((__m256i *)(qs_dst + k), z);
    _mm256_store_si256((__m256i *)bsums_dst, z);
    return;
  }
  float max = (max_pos > -min_neg) ? max_pos : min_neg;
  if (__builtin_expect(max_pos == -min_neg, 0)) {
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    __m256 vamax = _mm256_set1_ps(amax);
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < 256u; i += 8u) {
      __m256 v = _mm256_loadu_ps(x + i);
      __m256 av = _mm256_castsi256_ps(
          _mm256_and_si256(_mm256_castps_si256(v), abs_mask));
      int eq = _mm256_movemask_ps(_mm256_cmp_ps(av, vamax, _CMP_EQ_OQ));
      if (eq) {
        max = x[i + (unsigned)__builtin_ctz((unsigned)eq)];
        break;
      }
    }
  }
  const float iscale = -127.0f / max;
  const __m256 viscale = _mm256_set1_ps(iscale);
  const __m256i vmin = _mm256_set1_epi32(-128);
  const __m256i vmax = _mm256_set1_epi32(127);
  for (unsigned s = 0; s < 16u; s++) {
    __m256i q0 = _mm256_cvtps_epi32(
        _mm256_mul_ps(viscale, _mm256_loadu_ps(x + s * 16u)));
    __m256i q1 = _mm256_cvtps_epi32(
        _mm256_mul_ps(viscale, _mm256_loadu_ps(x + s * 16u + 8u)));
    q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q0));
    q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q1));
    __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0),
                                 _mm256_extracti128_si256(q0, 1));
    __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1),
                                 _mm256_extracti128_si256(q1, 1));
    _mm_store_si128((__m128i *)(qs_dst + s * 16u), _mm_packs_epi16(p0, p1));
    bsums_dst[s] = (int16_t)hsum8_epi32(_mm256_add_epi32(q0, q1));
  }
  *d_dst = 1.0f / iscale;
}
#endif

static inline void prepare_q8_k_block_raw(const float *x, int8_t *qs_dst,
                                          int16_t *bsums_dst, float *d_dst) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    prepare_q8_k_block_avx512(x, qs_dst, bsums_dst, d_dst);
    return;
  }
  if (use_avx2 && use_fma) {
    prepare_q8_k_block_avx2(x, qs_dst, bsums_dst, d_dst);
    return;
  }
#endif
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
    *d_dst = 0.0f;
    for (unsigned i = 0; i < 256; i++)
      qs_dst[i] = 0;
    for (unsigned s = 0; s < 16; s++)
      bsums_dst[s] = 0;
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
      qs_dst[s * 16 + j] = (int8_t)q;
      sum += q;
    }
    bsums_dst[s] = (int16_t)sum;
  }
  *d_dst = 1.0f / iscale;
}

static inline void prepare_q8_k_block(const float *x, BlockQ8K *dst) {
  prepare_q8_k_block_raw(x, dst->qs, dst->bsums, &dst->d);
}

static void prepare_q8_k(const float *in, unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++)
    prepare_q8_k_block(in + bi * 256u, &act_q8_k[bi]);
}

#if AIAH_ENABLE_BATCH_PREFILL
#if AIAH_DEF_MAIN
AIAH_API int quant_batch_u8_act = 0;
#else
extern int quant_batch_u8_act;
#endif

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,avx512bw,avx512vl"))) static void
prepare_q8_k_block_u8_avx512(const float *__restrict__ x,
                             int8_t *__restrict__ qs_dst,
                             float *__restrict__ d_dst) {
  __m512 vmax0 = _mm512_setzero_ps();
  __m512 vmin0 = _mm512_setzero_ps();
  for (unsigned i = 0; i < 256u; i += 32u) {
    __m512 v0 = _mm512_loadu_ps(x + i);
    __m512 v1 = _mm512_loadu_ps(x + i + 16u);
    vmax0 = _mm512_max_ps(vmax0, _mm512_max_ps(v0, v1));
    vmin0 = _mm512_min_ps(vmin0, _mm512_min_ps(v0, v1));
  }
  float max_pos = _mm512_reduce_max_ps(vmax0);
  float min_neg = _mm512_reduce_min_ps(vmin0);
  float amax = max_pos > -min_neg ? max_pos : -min_neg;
  if (amax == 0.0f) {
    *d_dst = 0.0f;
    __m512i z = _mm512_set1_epi8((char)0x80);
    _mm512_store_si512((void *)(qs_dst + 0), z);
    _mm512_store_si512((void *)(qs_dst + 64), z);
    _mm512_store_si512((void *)(qs_dst + 128), z);
    _mm512_store_si512((void *)(qs_dst + 192), z);
    return;
  }
  float max = (max_pos > -min_neg) ? max_pos : min_neg;
  if (__builtin_expect(max_pos == -min_neg, 0)) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    __m512 vamax = _mm512_set1_ps(amax);
#pragma clang loop unroll(disable)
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
  }
  const float iscale = -127.0f / max;
  const __m512 viscale = _mm512_set1_ps(iscale);
  // Clamp to [-127, 127] (identical to [-128, 127] for all finite iscale since
  // |(-127/max)*x[i]| <= 127.000015f) so quad-pair sums stay in [-32512, 32512].
  const __m512i vmin = _mm512_set1_epi32(-127);
  const __m512i vmax = _mm512_set1_epi32(127);
  const __m512i xor80 = _mm512_set1_epi8((char)0x80);
  __m512i a[4];
  for (unsigned g = 0; g < 4u; g++) {
    unsigned base = g * 64u;
    __m512i q0 = _mm512_max_epi32(
        vmin, _mm512_min_epi32(
                  vmax, _mm512_cvtps_epi32(
                            _mm512_mul_ps(viscale, _mm512_loadu_ps(x + base + 0u)))));
    __m512i q1 = _mm512_max_epi32(
        vmin, _mm512_min_epi32(
                  vmax, _mm512_cvtps_epi32(
                            _mm512_mul_ps(viscale, _mm512_loadu_ps(x + base + 16u)))));
    __m512i q2 = _mm512_max_epi32(
        vmin, _mm512_min_epi32(
                  vmax, _mm512_cvtps_epi32(
                            _mm512_mul_ps(viscale, _mm512_loadu_ps(x + base + 32u)))));
    __m512i q3 = _mm512_max_epi32(
        vmin, _mm512_min_epi32(
                  vmax, _mm512_cvtps_epi32(
                            _mm512_mul_ps(viscale, _mm512_loadu_ps(x + base + 48u)))));
    __m256i lo = _mm256_inserti128_si256(
        _mm256_zextsi128_si256(_mm512_cvtepi32_epi8(q0)),
        _mm512_cvtepi32_epi8(q1), 1);
    __m256i hi = _mm256_inserti128_si256(
        _mm256_zextsi128_si256(_mm512_cvtepi32_epi8(q2)),
        _mm512_cvtepi32_epi8(q3), 1);
    a[g] = _mm512_xor_si512(
        _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), xor80);
  }
  // 8-insn in-lane 4x4 dword transpose into quad-interleaved [z0, z1, z2, z3]:
  // z_q holds quad q of all 16 sub-blocks in order {0,4,8,12 | 1,5,9,13 | 2,6,10,14 | 3,7,11,15}.
  __m512i t0 = _mm512_unpacklo_epi32(a[0], a[1]);
  __m512i t1 = _mm512_unpackhi_epi32(a[0], a[1]);
  __m512i t2 = _mm512_unpacklo_epi32(a[2], a[3]);
  __m512i t3 = _mm512_unpackhi_epi32(a[2], a[3]);
  _mm512_store_si512((void *)(qs_dst + 0), _mm512_unpacklo_epi64(t0, t2));
  _mm512_store_si512((void *)(qs_dst + 64), _mm512_unpackhi_epi64(t0, t2));
  _mm512_store_si512((void *)(qs_dst + 128), _mm512_unpacklo_epi64(t1, t3));
  _mm512_store_si512((void *)(qs_dst + 192), _mm512_unpackhi_epi64(t1, t3));
  *d_dst = 1.0f / iscale;
}

__attribute__((target("avx2,fma"))) static void
prepare_q8_k_block_u8_avx2(const float *x, int8_t *qs_dst, float *d_dst) {
  __m256 vmax0 = _mm256_setzero_ps();
  __m256 vmin0 = _mm256_setzero_ps();
  for (unsigned i = 0; i < 256u; i += 16u) {
    __m256 v0 = _mm256_loadu_ps(x + i);
    __m256 v1 = _mm256_loadu_ps(x + i + 8u);
    vmax0 = _mm256_max_ps(vmax0, _mm256_max_ps(v0, v1));
    vmin0 = _mm256_min_ps(vmin0, _mm256_min_ps(v0, v1));
  }
  __m128 mx128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
  mx128 = _mm_max_ps(mx128, _mm_movehl_ps(mx128, mx128));
  mx128 = _mm_max_ss(mx128, _mm_shuffle_ps(mx128, mx128, 1));
  float max_pos = _mm_cvtss_f32(mx128);
  __m128 mn128 = _mm_min_ps(_mm256_castps256_ps128(vmin0), _mm256_extractf128_ps(vmin0, 1));
  mn128 = _mm_min_ps(mn128, _mm_movehl_ps(mn128, mn128));
  mn128 = _mm_min_ss(mn128, _mm_shuffle_ps(mn128, mn128, 1));
  float min_neg = _mm_cvtss_f32(mn128);
  float amax = max_pos > -min_neg ? max_pos : -min_neg;
  if (amax == 0.0f) {
    *d_dst = 0.0f;
    __m256i z = _mm256_set1_epi8((char)0x80);
    for (unsigned k = 0; k < 256u; k += 32u)
      _mm256_store_si256((__m256i *)(qs_dst + k), z);
    return;
  }
  float max = (max_pos > -min_neg) ? max_pos : min_neg;
  if (__builtin_expect(max_pos == -min_neg, 0)) {
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    __m256 vamax = _mm256_set1_ps(amax);
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < 256u; i += 8u) {
      __m256 v = _mm256_loadu_ps(x + i);
      __m256 av = _mm256_castsi256_ps(
          _mm256_and_si256(_mm256_castps_si256(v), abs_mask));
      int eq = _mm256_movemask_ps(_mm256_cmp_ps(av, vamax, _CMP_EQ_OQ));
      if (eq) {
        max = x[i + (unsigned)__builtin_ctz((unsigned)eq)];
        break;
      }
    }
  }
  const float iscale = -127.0f / max;
  const __m256 viscale = _mm256_set1_ps(iscale);
  // Clamp to [-127, 127] (exact match with prepare_q8_k_block_u8_avx512).
  const __m256i vmin = _mm256_set1_epi32(-127);
  const __m256i vmax = _mm256_set1_epi32(127);
  const __m128i xor80 = _mm_set1_epi8((char)0x80);
  for (unsigned s = 0; s < 16u; s++) {
    __m256i q0 = _mm256_cvtps_epi32(
        _mm256_mul_ps(viscale, _mm256_loadu_ps(x + s * 16u)));
    __m256i q1 = _mm256_cvtps_epi32(
        _mm256_mul_ps(viscale, _mm256_loadu_ps(x + s * 16u + 8u)));
    q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q0));
    q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q1));
    __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0),
                                 _mm256_extracti128_si256(q0, 1));
    __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1),
                                 _mm256_extracti128_si256(q1, 1));
    _mm_store_si128((__m128i *)(qs_dst + s * 16u),
                    _mm_xor_si128(_mm_packs_epi16(p0, p1), xor80));
  }
  *d_dst = 1.0f / iscale;
}
#endif // !AIAH_HOST_TEST

static inline void prepare_q8_k_batch_block(const float *x, unsigned bi,
                                            unsigned b) {
  if (quant_batch_u8_act) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni)
      prepare_q8_k_block_u8_avx512(x, act_q8_k_qs[bi][b],
                                   &act_q8_k_batch_d[bi][b]);
    else if (use_avx2 && use_fma)
      prepare_q8_k_block_u8_avx2(x, act_q8_k_qs[bi][b],
                                 &act_q8_k_batch_d[bi][b]);
    else
#endif
    {
      prepare_q8_k_block_raw(x, act_q8_k_qs[bi][b], act_q8_k_bsums[bi][b],
                             &act_q8_k_batch_d[bi][b]);
      for (unsigned k = 0; k < 256u; k++)
        act_q8_k_qs[bi][b][k] = (int8_t)((uint8_t)act_q8_k_qs[bi][b][k] ^ 0x80u);
    }
    return;
  }
  prepare_q8_k_block_raw(x, act_q8_k_qs[bi][b], act_q8_k_bsums[bi][b],
                         &act_q8_k_batch_d[bi][b]);
}

static inline void prepare_q8_k_batch_block_alt(const float *x, unsigned bi,
                                                unsigned b) {
  if (quant_batch_u8_act) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni)
      prepare_q8_k_block_u8_avx512(x, act_q8_k_qs_alt[bi][b],
                                   &act_q8_k_batch_d_alt[bi][b]);
    else if (use_avx2 && use_fma)
      prepare_q8_k_block_u8_avx2(x, act_q8_k_qs_alt[bi][b],
                                 &act_q8_k_batch_d_alt[bi][b]);
    else
#endif
    {
      prepare_q8_k_block_raw(x, act_q8_k_qs_alt[bi][b],
                             act_q8_k_bsums_alt[bi][b],
                             &act_q8_k_batch_d_alt[bi][b]);
      for (unsigned k = 0; k < 256u; k++)
        act_q8_k_qs_alt[bi][b][k] =
            (int8_t)((uint8_t)act_q8_k_qs_alt[bi][b][k] ^ 0x80u);
    }
    return;
  }
  prepare_q8_k_block_raw(x, act_q8_k_qs_alt[bi][b], act_q8_k_bsums_alt[bi][b],
                         &act_q8_k_batch_d_alt[bi][b]);
}

static void prepare_q8_k_batch_slot(const float *in, unsigned b,
                                    unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0; bi < nb; bi++)
    prepare_q8_k_batch_block(in + bi * 256u, bi, b);
}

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

static inline int32_t q6k_tile4_scalar_row_block(const Q6kTile4Blk *blk,
                                                 unsigned rr,
                                                 const int8_t *qx_raw,
                                                 int u8_act) {
  const uint8_t *ql = blk->ql[rr];
  const uint8_t *qh = blk->qh[rr];
  const int8_t *sc = blk->scales[rr];
  int32_t isum = 0;
  for (unsigned half = 0u; half < 2u; half++) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (unsigned l = 0u; l < 16u; l++) {
      int w1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      int w2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      int w3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      int w4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      int x0 = u8_act ? ((int)(uint8_t)qx_raw[l + 0] - 128) : (int)qx_raw[l + 0];
      int x1 =
          u8_act ? ((int)(uint8_t)qx_raw[l + 32] - 128) : (int)qx_raw[l + 32];
      int x2 =
          u8_act ? ((int)(uint8_t)qx_raw[l + 64] - 128) : (int)qx_raw[l + 64];
      int x3 =
          u8_act ? ((int)(uint8_t)qx_raw[l + 96] - 128) : (int)qx_raw[l + 96];
      s0 += w1 * x0;
      s2 += w2 * x1;
      s4 += w3 * x2;
      s6 += w4 * x3;
    }
    for (unsigned l = 16u; l < 32u; l++) {
      int w1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      int w2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      int w3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      int w4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      int x0 = u8_act ? ((int)(uint8_t)qx_raw[l + 0] - 128) : (int)qx_raw[l + 0];
      int x1 =
          u8_act ? ((int)(uint8_t)qx_raw[l + 32] - 128) : (int)qx_raw[l + 32];
      int x2 =
          u8_act ? ((int)(uint8_t)qx_raw[l + 64] - 128) : (int)qx_raw[l + 64];
      int x3 =
          u8_act ? ((int)(uint8_t)qx_raw[l + 96] - 128) : (int)qx_raw[l + 96];
      s1 += w1 * x0;
      s3 += w2 * x1;
      s5 += w3 * x2;
      s7 += w4 * x3;
    }
    isum += (int32_t)sc[0] * s0 + (int32_t)sc[1] * s1 + (int32_t)sc[2] * s2 +
            (int32_t)sc[3] * s3 + (int32_t)sc[4] * s4 + (int32_t)sc[5] * s5 +
            (int32_t)sc[6] * s6 + (int32_t)sc[7] * s7;
    ql += 64;
    qh += 32;
    sc += 8;
    qx_raw += 128;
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

static __attribute__((unused)) float
dot_q6_k_tile4_1tok_row_scalar(const Q6kTile4Blk *blk, unsigned rr,
                               unsigned width) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    const BlockQ8K *bx = &act_q8_k[bi];
    total += (half_value[blk->d[rr]] * bx->d) *
             (float)q6k_tile4_scalar_row_block(blk, rr, bx->qs, 0);
  }
  return total;
}

static __attribute__((unused)) void
dot_q6_k_tile4_1tok_4rows_scalar(const Q6kTile4Blk *blk, unsigned width,
                                 float out4[4]) {
  unsigned nb = width / 256u;
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    const BlockQ8K *bx = &act_q8_k[bi];
    float bxd = bx->d;
    t0 += (half_value[blk->d[0]] * bxd) *
          (float)q6k_tile4_scalar_row_block(blk, 0u, bx->qs, 0);
    t1 += (half_value[blk->d[1]] * bxd) *
          (float)q6k_tile4_scalar_row_block(blk, 1u, bx->qs, 0);
    t2 += (half_value[blk->d[2]] * bxd) *
          (float)q6k_tile4_scalar_row_block(blk, 2u, bx->qs, 0);
    t3 += (half_value[blk->d[3]] * bxd) *
          (float)q6k_tile4_scalar_row_block(blk, 3u, bx->qs, 0);
  }
  out4[0] = t0;
  out4[1] = t1;
  out4[2] = t2;
  out4[3] = t3;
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
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    for (unsigned b = 0; b < batch_n; b++) {
      BlockQ8K tmp;
      __builtin_memcpy(tmp.qs, qs_row[b], 256u);
#ifdef AIAH_HOST_TEST
      if (quant_batch_u8_act) {
        for (unsigned k = 0u; k < 256u; k++)
          tmp.qs[k] = (int8_t)((uint8_t)tmp.qs[k] ^ 0x80u);
      }
#endif
      __builtin_memcpy(tmp.bsums, bs_row[b], 32u);
      tmp.d = d_row[b];
      out_vals[b] += (dw * d_row[b]) * (float)q6k_scalar_block(p, &tmp);
    }
    p += 210;
  }
}

static __attribute__((unused)) void
dot_q6_k_tile4_scalar(const Q6kTile4Blk *blk, unsigned width, unsigned batch_n,
                      float *out_base, size_t out_stride) {
  unsigned nb = width / 256u;
  int u8_act = quant_batch_u8_act;
  for (unsigned b = 0u; b < batch_n; b++) {
    float *dst = out_base + (size_t)b * out_stride;
    dst[0] = 0.0f;
    dst[1] = 0.0f;
    dst[2] = 0.0f;
    dst[3] = 0.0f;
  }
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    const float dw[4] = {half_value[blk->d[0]], half_value[blk->d[1]],
                         half_value[blk->d[2]], half_value[blk->d[3]]};
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    for (unsigned b = 0u; b < batch_n; b++) {
      float *dst = out_base + (size_t)b * out_stride;
      float db = d_row[b];
      for (unsigned rr = 0u; rr < 4u; rr++) {
        int32_t isum = q6k_tile4_scalar_row_block(blk, rr, qs_row[b], u8_act);
        dst[rr] += (dw[rr] * db) * (float)isum;
      }
    }
  }
}

static __attribute__((unused)) void
dot_q6_k_tile4_scalar_add(const Q6kTile4Blk *blk, unsigned width,
                          unsigned batch_n, float *out_base,
                          size_t out_stride) {
  float tmp[AIAH_PREFILL_BATCH][4];
  dot_q6_k_tile4_scalar(blk, width, batch_n, &tmp[0][0], 4u);
  for (unsigned b = 0u; b < batch_n; b++) {
    float *dst = out_base + (size_t)b * out_stride;
    dst[0] += tmp[b][0];
    dst[1] += tmp[b][1];
    dst[2] += tmp[b][2];
    dst[3] += tmp[b][3];
  }
}

static __attribute__((unused)) void
dot_q6_k_tile4_row_scalar(const Q6kTile4Blk *blk, unsigned rr, unsigned width,
                          unsigned batch_n, float *out_vals) {
  unsigned nb = width / 256u;
  int u8_act = quant_batch_u8_act;
  for (unsigned b = 0u; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    float dw = half_value[blk->d[rr]];
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    for (unsigned b = 0u; b < batch_n; b++) {
      int32_t isum = q6k_tile4_scalar_row_block(blk, rr, qs_row[b], u8_act);
      out_vals[b] += (dw * d_row[b]) * (float)isum;
    }
  }
}
#endif

#ifndef AIAH_HOST_TEST
// ---------------------------------------------------------------------------
// AVX2+FMA+F16C Q6_K: exact distributivity vpmaddwd(vpmaddubsw(u, x), sc_16)
// (0 vpackssdw, -33% vpmaddwd, 1 horizontal sum per 256-weight block)
// ---------------------------------------------------------------------------
#if AIAH_DEF_AVX2
// Contiguous 32-byte-aligned AVX2 Q6_K constant table in .rodata (9 vectors =
// 288 B): indexed via a per-half/per-row opaque base pointer so LLVM memory-
// folds vpshufb/vpand/vpaddb directly from L1d instead of hoisting & spilling.
static const int8_t q6k_avx2_consts[9][32] __attribute__((aligned(32))) = {
    // [0] shuf01: lo=sc[0]x8, hi=sc[1]x8
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
    // [1] shuf23: lo=sc[2]x8, hi=sc[3]x8
    {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
    // [2] shuf45: lo=sc[4]x8, hi=sc[5]x8
    {8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,  8,  9,
     10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
    // [3] shuf67: lo=sc[6]x8, hi=sc[7]x8
    {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
     14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
    // [4] shuf_eo: lo=[sc0,sc0,sc2,sc2,sc4,sc4,sc6,sc6], hi=[sc1,sc1,sc3,sc3,sc5,sc5,sc7,sc7]
    {0, 1, 0, 1, 4, 5, 4, 5, 8,  9,  8,  9,  12, 13, 12, 13,
     2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15},
    // [5] m4 (0x0f)
    {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
     15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15},
    // [6] m30 (0x30)
    {48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48,
     48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48},
    // [7] c32 (32)
    {32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
     32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32},
    // [8] c256 (int16_t 256 = {0x00, 0x01})
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
};

#define q6k_avx2_shuf01 (q6k_avx2_consts[0])
#define q6k_avx2_shuf23 (q6k_avx2_consts[1])
#define q6k_avx2_shuf45 (q6k_avx2_consts[2])
#define q6k_avx2_shuf67 (q6k_avx2_consts[3])
#define q6k_avx2_shuf_eo (q6k_avx2_consts[4])

__attribute__((always_inline, target("avx2"))) static inline __m256i
q6k_avx2_expand_half_scales_s256(const int8_t *sc, __m256i *sc01, __m256i *sc23,
                                 __m256i *sc45, __m256i *sc67) {
  const int8_t (*ct)[32] = q6k_avx2_consts;
  __asm__ volatile("" : "+r"(ct));
  __m128i s16 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc));
  __m256i s256 = _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
  *sc01 = _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
  *sc23 = _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
  *sc45 = _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
  *sc67 = _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
  return s256;
}

__attribute__((always_inline, target("avx2"))) static inline void
q6k_avx2_expand_half_scales(const int8_t *sc, __m256i *sc01, __m256i *sc23,
                            __m256i *sc45, __m256i *sc67, __m128i *scm_128) {
  __m256i s256 = q6k_avx2_expand_half_scales_s256(sc, sc01, sc23, sc45, sc67);
  *scm_128 =
      _mm_mullo_epi16(_mm256_castsi256_si128(s256), _mm_set1_epi16(-32));
}

// 10-insn u8 Q6_K half bias vector: computes 8 int32 products
// [sc_s * (sum(u_s) - 512)] for sub-blocks s=0..7 using 4x vpsadbw +
// 3x vpackusdw + vpsubw(256) + vpshufb + vpmaddwd (ZERO vpextrq).
__attribute__((always_inline, target("avx2"))) static inline __m256i
q6k_avx2_u8_half_bias_vec(__m256i u1, __m256i u2, __m256i u3, __m256i u4,
                          __m256i s256, const int8_t (*ct)[32]) {
  const __m256i z = _mm256_setzero_si256();
  __m256i p01 = _mm256_packus_epi32(_mm256_sad_epu8(u1, z),
                                    _mm256_sad_epu8(u2, z));
  __m256i p23 = _mm256_packus_epi32(_mm256_sad_epu8(u3, z),
                                    _mm256_sad_epu8(u4, z));
  __m256i q = _mm256_sub_epi16(_mm256_packus_epi32(p01, p23),
                               _mm256_load_si256((const __m256i *)ct[8]));
  __m256i sc_eo =
      _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[4]));
  return _mm256_madd_epi16(q, sc_eo);
}

__attribute__((always_inline, target("avx2"))) static inline __m128i
q6k_avx2_half_x4(__m256i u1, __m256i u2, __m256i u3, __m256i u4,
                 __m256i sc01, __m256i sc23, __m256i sc45, __m256i sc67,
                 __m128i scm_128, __m256i qx0, __m256i qx1, __m256i qx2,
                 __m256i qx3, __m128i bs8) {
  __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qx0), sc01);
  __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, qx1), sc23);
  __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, qx2), sc45);
  __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u4, qx3), sc67);
  __m256i acc = _mm256_add_epi32(_mm256_add_epi32(a0, a1),
                                 _mm256_add_epi32(a2, a3));
  __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc),
                             _mm256_extracti128_si256(acc, 1));
  return _mm_add_epi32(s4, _mm_madd_epi16(scm_128, bs8));
}

__attribute__((always_inline, target("avx2"))) static inline void
q6k_avx2_unpack_half(const uint8_t *ql, const uint8_t *qh, __m256i m4,
                     __m256i m30, __m256i *u1, __m256i *u2, __m256i *u3,
                     __m256i *u4) {
  __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
  __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
  __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);
  *u1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
  *u2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
  *u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                        _mm256_and_si256(qhv, m30));
  *u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
}

__attribute__((noinline, target("avx2,f16c"))) AIAH_API void
dequant_row_q6_k_avx2(const uint8_t *__restrict__ p, float *__restrict__ out,
                      unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  const __m256i c32 = _mm256_set1_epi8(32);
#define Q6K_DEQ_AVX2_32(w32_, dst_, sc0_, sc1_)                                \
  do {                                                                         \
    __m128i lo_ = _mm256_castsi256_si128((w32_));                              \
    __m128i hi_ = _mm256_extracti128_si256((w32_), 1);                         \
    __m256 ds0_ = _mm256_set1_ps(d * (float)(sc0_));                           \
    __m256 ds1_ = _mm256_set1_ps(d * (float)(sc1_));                           \
    _mm256_storeu_ps(                                                          \
        (dst_) + 0u,                                                           \
        _mm256_mul_ps(ds0_, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_))));   \
    _mm256_storeu_ps(                                                          \
        (dst_) + 8u,                                                           \
        _mm256_mul_ps(                                                         \
            ds0_,                                                              \
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_, 8)))));\
    _mm256_storeu_ps(                                                          \
        (dst_) + 16u,                                                          \
        _mm256_mul_ps(ds1_, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_))));   \
    _mm256_storeu_ps(                                                          \
        (dst_) + 24u,                                                          \
        _mm256_mul_ps(                                                         \
            ds1_,                                                              \
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_, 8)))));\
  } while (0)
  for (unsigned bi = 0u; bi < nb; bi++) {
    const int8_t *sc = (const int8_t *)(p + 192);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = f16_to_f32_f16c(d_bits);
    float *y = out + (size_t)bi * 256u;
    for (unsigned half = 0u; half < 2u; half++) {
      __m256i u1, u2, u3, u4;
      q6k_avx2_unpack_half(p + half * 64u, p + 128u + half * 32u, m4, m30, &u1,
                           &u2, &u3, &u4);
      const int8_t *sch = sc + half * 8u;
      float *yh = y + half * 128u;
      Q6K_DEQ_AVX2_32(_mm256_sub_epi8(u1, c32), yh + 0u, sch[0], sch[1]);
      Q6K_DEQ_AVX2_32(_mm256_sub_epi8(u2, c32), yh + 32u, sch[2], sch[3]);
      Q6K_DEQ_AVX2_32(_mm256_sub_epi8(u3, c32), yh + 64u, sch[4], sch[5]);
      Q6K_DEQ_AVX2_32(_mm256_sub_epi8(u4, c32), yh + 96u, sch[6], sch[7]);
    }
    p += 210;
  }
#undef Q6K_DEQ_AVX2_32
}

__attribute__((target("avx2"))) AIAH_API float
dot_q6_k_avx2_bx(const uint8_t *p, const BlockQ8K *bx_arr, unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p + 210 * 3);
    const BlockQ8K *bx = &bx_arr[bi];
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits] * bx->d;
    __m128i sum4 = _mm_setzero_si128();
    for (unsigned half = 0; half < 2u; half++) {
      const int8_t *qx = bx->qs + half * 128u;
      __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
      __m128i scm_128;
      q6k_avx2_unpack_half(p + half * 64u, p + 128u + half * 32u, m4, m30, &u1,
                           &u2, &u3, &u4);
      q6k_avx2_expand_half_scales((const int8_t *)(p + 192u + half * 8u),
                                  &sc01, &sc23, &sc45, &sc67, &scm_128);
      sum4 = _mm_add_epi32(
          sum4,
          q6k_avx2_half_x4(u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm_128,
                           _mm256_load_si256((const __m256i *)(qx + 0)),
                           _mm256_load_si256((const __m256i *)(qx + 32)),
                           _mm256_load_si256((const __m256i *)(qx + 64)),
                           _mm256_load_si256((const __m256i *)(qx + 96)),
                           _mm_loadu_si128((const __m128i *)(bx->bsums + half * 8u))));
    }
    total += d * (float)hsum4_lane_epi32_lo(sum4);
    p += 210;
  }
  return total;
}

__attribute__((always_inline, target("avx2"))) static inline __m128i
q6k_avx2_row_half_lowreg(const uint8_t *ql, const uint8_t *qh, const int8_t *sc,
                         __m256i m4, __m256i m30, const int8_t *qx,
                         __m128i bs8) {
  __m128i s16 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc));
  __m256i s256 = _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
  __m256i qhv = _mm256_loadu_si256((const __m256i *)qh);

  __m256i ql0 = _mm256_loadu_si256((const __m256i *)ql);
  __m256i u1 = _mm256_or_si256(
      _mm256_and_si256(ql0, m4),
      _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
  __m256i acc = _mm256_madd_epi16(
      _mm256_maddubs_epi16(u1, _mm256_load_si256((const __m256i *)(qx + 0))),
      _mm256_shuffle_epi8(
          s256, _mm256_load_si256((const __m256i *)q6k_avx2_shuf01)));

  __m256i u3 = _mm256_or_si256(
      _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
      _mm256_and_si256(qhv, m30));
  acc = _mm256_add_epi32(
      acc,
      _mm256_madd_epi16(
          _mm256_maddubs_epi16(u3,
                               _mm256_load_si256((const __m256i *)(qx + 64))),
          _mm256_shuffle_epi8(
              s256, _mm256_load_si256((const __m256i *)q6k_avx2_shuf45))));

  __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
  __m256i u2 = _mm256_or_si256(
      _mm256_and_si256(ql1, m4),
      _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
  acc = _mm256_add_epi32(
      acc,
      _mm256_madd_epi16(
          _mm256_maddubs_epi16(u2,
                               _mm256_load_si256((const __m256i *)(qx + 32))),
          _mm256_shuffle_epi8(
              s256, _mm256_load_si256((const __m256i *)q6k_avx2_shuf23))));

  __m256i u4 = _mm256_or_si256(
      _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
      _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
  acc = _mm256_add_epi32(
      acc,
      _mm256_madd_epi16(
          _mm256_maddubs_epi16(u4,
                               _mm256_load_si256((const __m256i *)(qx + 96))),
          _mm256_shuffle_epi8(
              s256, _mm256_load_si256((const __m256i *)q6k_avx2_shuf67))));

  __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc),
                             _mm256_extracti128_si256(acc, 1));
  __m128i bias = _mm_slli_epi32(_mm_madd_epi16(s16, bs8), 5);
  return _mm_sub_epi32(s4, bias);
}

// Low-register full-block (unrolled half 0 + half 1) AVX2 Q6_K single-row dot:
// single 256-bit vpmovsxbw + single 256-bit bsums bias (vpmaddwd << 5),
// memory-folded qx in vpmaddubsw, memory-folded vpshufb scale expansion.
__attribute__((always_inline, target("avx2"))) static inline __m128i
q6k_avx2_row_full_lowreg(const uint8_t *p, __m256i m4, __m256i m30,
                         const int8_t *qx, const int16_t *bsums) {
  const int8_t (*ct)[32] = q6k_avx2_consts;
  __asm__ volatile("" : "+r"(qx), "+r"(bsums), "+r"(ct));
  __m256i sc16 =
      _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p + 192)));
  __m256i acc = _mm256_sub_epi32(
      _mm256_setzero_si256(),
      _mm256_slli_epi32(
          _mm256_madd_epi16(sc16, _mm256_load_si256((const __m256i *)bsums)),
          5));
  // Half 0
  {
    __m256i s256 = _mm256_permute2x128_si256(sc16, sc16, 0x00);
    __m256i qhv = _mm256_loadu_si256((const __m256i *)(p + 128));
    __m256i ql0 = _mm256_loadu_si256((const __m256i *)(p + 0));
    __m256i u1 = _mm256_or_si256(
        _mm256_and_si256(ql0, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u1,
                                 _mm256_load_si256((const __m256i *)(qx + 0))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[0]))));
    __m256i u3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
        _mm256_and_si256(qhv, m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u3,
                                 _mm256_load_si256((const __m256i *)(qx + 64))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[2]))));
    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(p + 32));
    __m256i u2 = _mm256_or_si256(
        _mm256_and_si256(ql1, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u2,
                                 _mm256_load_si256((const __m256i *)(qx + 32))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[1]))));
    __m256i u4 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u4,
                                 _mm256_load_si256((const __m256i *)(qx + 96))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[3]))));
  }
  __asm__ volatile("" : "+x"(acc));
  // Half 1
  {
    const int8_t (*ct1)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct1));
    __m256i s256 = _mm256_permute2x128_si256(sc16, sc16, 0x11);
    __m256i qhv = _mm256_loadu_si256((const __m256i *)(p + 160));
    __m256i ql0 = _mm256_loadu_si256((const __m256i *)(p + 64));
    __m256i u1 = _mm256_or_si256(
        _mm256_and_si256(ql0, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u1, _mm256_load_si256((const __m256i *)(qx + 128))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[0]))));
    __m256i u3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
        _mm256_and_si256(qhv, m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u3, _mm256_load_si256((const __m256i *)(qx + 192))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[2]))));
    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(p + 96));
    __m256i u2 = _mm256_or_si256(
        _mm256_and_si256(ql1, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u2, _mm256_load_si256((const __m256i *)(qx + 160))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[1]))));
    __m256i u4 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u4, _mm256_load_si256((const __m256i *)(qx + 224))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[3]))));
  }
  __m128i res = _mm_add_epi32(_mm256_castsi256_si128(acc),
                              _mm256_extracti128_si256(acc, 1));
  __asm__ volatile("" : "+x"(res));
  return res;
}

// Shared always-inline body for 4-row AVX2 Q6_K single-token microkernels.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
dot_q6_k_4rows_avx2_impl(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned width, const uint8_t *next_p0,
                         size_t next_row_bytes, float out4[4],
                         const BlockQ8K *__restrict__ bx_arr) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const BlockQ8K *bx = &bx_arr[bi];
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    __m128i x0 = q6k_avx2_row_full_lowreg(p0, m4, m30, qx, bsums);
    __m128i x1 = q6k_avx2_row_full_lowreg(p1, m4, m30, qx, bsums);
    __m128i x2 = q6k_avx2_row_full_lowreg(p2, m4, m30, qx, bsums);
    __m128i x3 = q6k_avx2_row_full_lowreg(p3, m4, m30, qx, bsums);
    __m128i sums4 = hsum4x4_epi32(x0, x1, x2, x3);
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    __m128 bxd4 = _mm_set1_ps(bx->d);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sums4), totals);
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  _mm_storeu_ps(out4, totals);
}

// Zero-spill 6-register-ABI 4-row AVX2 Q6_K single-token microkernel.
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_4rows_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                    unsigned width, const uint8_t *next_p0,
                    size_t next_row_bytes, float out4[4]) {
  dot_q6_k_4rows_avx2_impl(base, row_bytes, width, next_p0, next_row_bytes,
                           out4, act_q8_k);
}

// B2 MoE expert-parallel 4-row AVX2 Q6_K microkernel reading a per-tid BlockQ8K
// activation buffer (0-ULP identical to dot_q6_k_4rows_avx2).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_4rows_strided_avx2_bx(const uint8_t *__restrict__ base,
                               size_t row_bytes, unsigned width,
                               const uint8_t *next_p0, size_t next_row_bytes,
                               float out4[4], const BlockQ8K *bx) {
  dot_q6_k_4rows_avx2_impl(base, row_bytes, width, next_p0, next_row_bytes,
                           out4, bx);
}

__attribute__((always_inline, target("avx2"))) static inline __m128i
q6k_avx2_row_full_lowreg_parts(const uint8_t *ql, const uint8_t *qh,
                               const int8_t *sc, __m256i m4, __m256i m30,
                               const int8_t *qx, const int16_t *bsums) {
  const int8_t (*ct)[32] = q6k_avx2_consts;
  __asm__ volatile("" : "+r"(qx), "+r"(bsums), "+r"(ct));
  __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
  __m256i acc = _mm256_sub_epi32(
      _mm256_setzero_si256(),
      _mm256_slli_epi32(
          _mm256_madd_epi16(sc16, _mm256_load_si256((const __m256i *)bsums)),
          5));
  // Half 0
  {
    __m256i s256 = _mm256_permute2x128_si256(sc16, sc16, 0x00);
    __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh + 0));
    __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 0));
    __m256i u1 = _mm256_or_si256(
        _mm256_and_si256(ql0, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u1,
                                 _mm256_load_si256((const __m256i *)(qx + 0))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[0]))));
    __m256i u3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
        _mm256_and_si256(qhv, m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u3,
                                 _mm256_load_si256((const __m256i *)(qx + 64))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[2]))));
    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
    __m256i u2 = _mm256_or_si256(
        _mm256_and_si256(ql1, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u2,
                                 _mm256_load_si256((const __m256i *)(qx + 32))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[1]))));
    __m256i u4 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(u4,
                                 _mm256_load_si256((const __m256i *)(qx + 96))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[3]))));
  }
  __asm__ volatile("" : "+x"(acc));
  // Half 1
  {
    const int8_t (*ct1)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct1));
    __m256i s256 = _mm256_permute2x128_si256(sc16, sc16, 0x11);
    __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh + 32));
    __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + 64));
    __m256i u1 = _mm256_or_si256(
        _mm256_and_si256(ql0, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u1, _mm256_load_si256((const __m256i *)(qx + 128))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[0]))));
    __m256i u3 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
        _mm256_and_si256(qhv, m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u3, _mm256_load_si256((const __m256i *)(qx + 192))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[2]))));
    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + 96));
    __m256i u2 = _mm256_or_si256(
        _mm256_and_si256(ql1, m4),
        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u2, _mm256_load_si256((const __m256i *)(qx + 160))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[1]))));
    __m256i u4 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                u4, _mm256_load_si256((const __m256i *)(qx + 224))),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[3]))));
  }
  __m128i res = _mm_add_epi32(_mm256_castsi256_si128(acc),
                              _mm256_extracti128_si256(acc, 1));
  __asm__ volatile("" : "+x"(res));
  return res;
}

// Single-stream 4-row AVX2 Q6K_TILE4 1-token microkernel reading act_q8_k
// (0-ULP bit-exact with dot_q6_k_4rows_avx2).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_tile4_1tok_avx2(const Q6kTile4Blk *__restrict__ blk, unsigned width,
                         const Q6kTile4Blk *next_blk, float out4[4]) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    if (bi + 2u < nb) {
      prefetch_q6k_tile4_l2(blk + 2);
    } else if (next_blk && bi + 2u - nb < nb) {
      prefetch_q6k_tile4_l2(next_blk + (bi + 2u - nb));
    }
    const BlockQ8K *bx = &act_q8_k[bi];
    const int8_t *qx = bx->qs;
    const int16_t *bsums = bx->bsums;
    __m128i x0 = q6k_avx2_row_full_lowreg_parts(blk->ql[0], blk->qh[0],
                                                blk->scales[0], m4, m30, qx,
                                                bsums);
    __m128i x1 = q6k_avx2_row_full_lowreg_parts(blk->ql[1], blk->qh[1],
                                                blk->scales[1], m4, m30, qx,
                                                bsums);
    __m128i x2 = q6k_avx2_row_full_lowreg_parts(blk->ql[2], blk->qh[2],
                                                blk->scales[2], m4, m30, qx,
                                                bsums);
    __m128i x3 = q6k_avx2_row_full_lowreg_parts(blk->ql[3], blk->qh[3],
                                                blk->scales[3], m4, m30, qx,
                                                bsums);
    __m128i sums4 = hsum4x4_epi32(x0, x1, x2, x3);
    __m128 dw4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
    __m128 bxd4 = _mm_set1_ps(bx->d);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sums4), totals);
  }
  _mm_storeu_ps(out4, totals);
}

#if AIAH_ENABLE_BATCH_PREFILL
// Full-block 1-token u8-activation AVX2 Q6_K dot (unrolled half 0 + half 1,
// 10-insn vpsadbw bias folded directly as acc -= bias << 7, 0 vpextrq).
__attribute__((always_inline, target("avx2"))) static inline __m128i
q6k_avx2_row_full_u8_1tok(const uint8_t *p, __m256i m4, __m256i m30,
                          const int8_t *qx) {
  const int8_t (*ct)[32] = q6k_avx2_consts;
  __asm__ volatile("" : "+r"(qx), "+r"(ct));
  __m256i acc;
  // Half 0
  {
    __m128i s16 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 192)));
    __m256i s256 = _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    __m256i u1, u2, u3, u4;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m30, &u1, &u2, &u3, &u4);
    __m256i bias = _mm256_slli_epi32(
        q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct), 7);
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    acc = _mm256_sub_epi32(
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(qx + 0)),
                                 _mm256_sub_epi8(u1, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[0]))),
        bias);
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(qx + 32)),
                                 _mm256_sub_epi8(u2, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[1]))));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(qx + 64)),
                                 _mm256_sub_epi8(u3, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[2]))));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(qx + 96)),
                                 _mm256_sub_epi8(u4, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct[3]))));
  }
  // Half 1
  {
    const int8_t (*ct1)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct1));
    __m128i s16 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 200)));
    __m256i s256 = _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    __m256i u1, u2, u3, u4;
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m30, &u1, &u2, &u3, &u4);
    __m256i bias = _mm256_slli_epi32(
        q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct1), 7);
    __m256i c32 = _mm256_load_si256((const __m256i *)ct1[7]);
    acc = _mm256_sub_epi32(acc, bias);
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                _mm256_load_si256((const __m256i *)(qx + 128)),
                _mm256_sub_epi8(u1, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[0]))));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                _mm256_load_si256((const __m256i *)(qx + 160)),
                _mm256_sub_epi8(u2, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[1]))));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                _mm256_load_si256((const __m256i *)(qx + 192)),
                _mm256_sub_epi8(u3, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[2]))));
    acc = _mm256_add_epi32(
        acc,
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(
                _mm256_load_si256((const __m256i *)(qx + 224)),
                _mm256_sub_epi8(u4, c32)),
            _mm256_shuffle_epi8(s256,
                                _mm256_load_si256((const __m256i *)ct1[3]))));
  }
  return _mm_add_epi32(_mm256_castsi256_si128(acc),
                       _mm256_extracti128_si256(acc, 1));
}

// Zero-spill 6-reg-ABI 4-row slot-0 u8-activation AVX2 Q6_K microkernel
// for LM-head cur_n==1 fast path and n=1 track==2 decode.
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_4rows_slot0_u8_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                             unsigned width, const uint8_t *next_p0,
                             size_t next_row_bytes, float out4[4]) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t *qx = act_q8_k_qs[bi][0];
    __m128i x0 = q6k_avx2_row_full_u8_1tok(p0, m4, m30, qx);
    __m128i x1 = q6k_avx2_row_full_u8_1tok(p1, m4, m30, qx);
    __m128i x2 = q6k_avx2_row_full_u8_1tok(p2, m4, m30, qx);
    __m128i x3 = q6k_avx2_row_full_u8_1tok(p3, m4, m30, qx);
    __m128i sums4 = hsum4x4_epi32(x0, x1, x2, x3);
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    __m128 bxd4 = _mm_set1_ps(act_q8_k_batch_d[bi][0]);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sums4), totals);
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  _mm_storeu_ps(out4, totals);
}

// 4-token u8 dot + 1-uop unpack+add reduction (peak <= 13 YMMs, ZERO vphaddd).
#define Q6K_AVX2_U8_4TOK_REDUCE(q0_, q1_, q2_, q3_, off_, s4_out_)             \
  do {                                                                         \
    __m256i a0_ = _mm256_madd_epi16(                                           \
        _mm256_maddubs_epi16(                                                  \
            _mm256_load_si256((const __m256i *)((q0_) + (off_) + 0)), u1),     \
        sc01);                                                                 \
    a0_ = _mm256_add_epi32(                                                    \
        a0_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q0_) + (off_) + 32)),     \
                u2),                                                           \
            sc23));                                                            \
    a0_ = _mm256_add_epi32(                                                    \
        a0_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q0_) + (off_) + 64)),     \
                u3),                                                           \
            sc45));                                                            \
    a0_ = _mm256_add_epi32(                                                    \
        a0_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q0_) + (off_) + 96)),     \
                u4),                                                           \
            sc67));                                                            \
    __m256i a1_ = _mm256_madd_epi16(                                           \
        _mm256_maddubs_epi16(                                                  \
            _mm256_load_si256((const __m256i *)((q1_) + (off_) + 0)), u1),     \
        sc01);                                                                 \
    a1_ = _mm256_add_epi32(                                                    \
        a1_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q1_) + (off_) + 32)),     \
                u2),                                                           \
            sc23));                                                            \
    a1_ = _mm256_add_epi32(                                                    \
        a1_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q1_) + (off_) + 64)),     \
                u3),                                                           \
            sc45));                                                            \
    a1_ = _mm256_add_epi32(                                                    \
        a1_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q1_) + (off_) + 96)),     \
                u4),                                                           \
            sc67));                                                            \
    __m256i s01_ = _mm256_add_epi32(_mm256_unpacklo_epi32(a0_, a1_),           \
                                    _mm256_unpackhi_epi32(a0_, a1_));          \
    __m256i a2_ = _mm256_madd_epi16(                                           \
        _mm256_maddubs_epi16(                                                  \
            _mm256_load_si256((const __m256i *)((q2_) + (off_) + 0)), u1),     \
        sc01);                                                                 \
    a2_ = _mm256_add_epi32(                                                    \
        a2_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q2_) + (off_) + 32)),     \
                u2),                                                           \
            sc23));                                                            \
    a2_ = _mm256_add_epi32(                                                    \
        a2_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q2_) + (off_) + 64)),     \
                u3),                                                           \
            sc45));                                                            \
    a2_ = _mm256_add_epi32(                                                    \
        a2_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q2_) + (off_) + 96)),     \
                u4),                                                           \
            sc67));                                                            \
    __m256i a3_ = _mm256_madd_epi16(                                           \
        _mm256_maddubs_epi16(                                                  \
            _mm256_load_si256((const __m256i *)((q3_) + (off_) + 0)), u1),     \
        sc01);                                                                 \
    a3_ = _mm256_add_epi32(                                                    \
        a3_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q3_) + (off_) + 32)),     \
                u2),                                                           \
            sc23));                                                            \
    a3_ = _mm256_add_epi32(                                                    \
        a3_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q3_) + (off_) + 64)),     \
                u3),                                                           \
            sc45));                                                            \
    a3_ = _mm256_add_epi32(                                                    \
        a3_,                                                                   \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((q3_) + (off_) + 96)),     \
                u4),                                                           \
            sc67));                                                            \
    __m256i s23_ = _mm256_add_epi32(_mm256_unpacklo_epi32(a2_, a3_),           \
                                    _mm256_unpackhi_epi32(a2_, a3_));          \
    __m256i sum_ = _mm256_add_epi32(_mm256_unpacklo_epi64(s01_, s23_),         \
                                    _mm256_unpackhi_epi64(s01_, s23_));        \
    (s4_out_) = _mm_add_epi32(_mm256_castsi256_si128(sum_),                    \
                              _mm256_extracti128_si256(sum_, 1));              \
  } while (0)

#define Q6K_AVX2_U8_1TOK_REDUCE(qb_, off_, s1_out_)                            \
  do {                                                                         \
    __m256i a_ = _mm256_madd_epi16(                                            \
        _mm256_maddubs_epi16(                                                  \
            _mm256_load_si256((const __m256i *)((qb_) + (off_) + 0)), u1),     \
        sc01);                                                                 \
    a_ = _mm256_add_epi32(                                                     \
        a_,                                                                    \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((qb_) + (off_) + 32)),     \
                u2),                                                           \
            sc23));                                                            \
    a_ = _mm256_add_epi32(                                                     \
        a_,                                                                    \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((qb_) + (off_) + 64)),     \
                u3),                                                           \
            sc45));                                                            \
    a_ = _mm256_add_epi32(                                                     \
        a_,                                                                    \
        _mm256_madd_epi16(                                                     \
            _mm256_maddubs_epi16(                                              \
                _mm256_load_si256((const __m256i *)((qb_) + (off_) + 96)),     \
                u4),                                                           \
            sc67));                                                            \
    (s1_out_) = hsum8_epi32(a_);                                               \
  } while (0)

// Always-inline helper to unpack one row's 128-elem half into two 64-elem
// quarter slots (weights w0..w1 = u - 32 and expanded int16 scales) and return
// the exact half bias sum B_sum.
__attribute__((always_inline, target("avx2"))) static inline int32_t
q6k_avx2_unpack_row_half_to_qbuf(const uint8_t *__restrict__ ql,
                                 const uint8_t *__restrict__ qh,
                                 const int8_t *__restrict__ sc,
                                 const int8_t (*ct)[32], __m256i *q_lo_w,
                                 __m256i *q_lo_sc, __m256i *q_hi_w,
                                 __m256i *q_hi_sc) {
  __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
  __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
  __m256i u1, u2, u3, u4;
  q6k_avx2_unpack_half(ql, qh, m4, m30, &u1, &u2, &u3, &u4);
  __m128i s16 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc));
  __m256i s256 = _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
  int32_t bsum =
      hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
  __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
  q_lo_w[0] = _mm256_sub_epi8(u1, c32);
  q_lo_w[1] = _mm256_sub_epi8(u2, c32);
  q_hi_w[0] = _mm256_sub_epi8(u3, c32);
  q_hi_w[1] = _mm256_sub_epi8(u4, c32);
  q_lo_sc[0] =
      _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
  q_lo_sc[1] =
      _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
  q_hi_sc[0] =
      _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
  q_hi_sc[1] =
      _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
  return bsum;
}

// 1 KiB L1d-resident unpacked 2-row Q6_K block buffer: stores 2 rows x 8
// chunks (32 weights/chunk + expanded int16 scales) ONCE (32 YMM stores) so
// the token loop keeps acc[2][4] (8 YMMs) 100% register-resident across all
// 8 chunks with 0 stack RMW and 0 vector spills.
typedef struct {
  __m256i w[2][8];
  __m256i sc[2][8];
} Q6kAvx2PairBlk __attribute__((aligned(64)));

__attribute__((always_inline, target("avx2"))) static inline void
q6k_avx2_unpack_2rows_to_blk(const uint8_t *__restrict__ p0,
                             const uint8_t *__restrict__ p1,
                             Q6kAvx2PairBlk *__restrict__ blk,
                             int32_t *B_sum0_out, int32_t *B_sum1_out) {
  const int8_t (*ct)[32] = q6k_avx2_consts;
  __asm__ volatile("" : "+r"(ct));
  int32_t b0 = q6k_avx2_unpack_row_half_to_qbuf(
      p0 + 0, p0 + 128, (const int8_t *)(p0 + 192), ct, &blk->w[0][0],
      &blk->sc[0][0], &blk->w[0][2], &blk->sc[0][2]);
  b0 += q6k_avx2_unpack_row_half_to_qbuf(
      p0 + 64, p0 + 160, (const int8_t *)(p0 + 200), ct, &blk->w[0][4],
      &blk->sc[0][4], &blk->w[0][6], &blk->sc[0][6]);
  int32_t b1 = q6k_avx2_unpack_row_half_to_qbuf(
      p1 + 0, p1 + 128, (const int8_t *)(p1 + 192), ct, &blk->w[1][0],
      &blk->sc[1][0], &blk->w[1][2], &blk->sc[1][2]);
  b1 += q6k_avx2_unpack_row_half_to_qbuf(
      p1 + 64, p1 + 160, (const int8_t *)(p1 + 200), ct, &blk->w[1][4],
      &blk->sc[1][4], &blk->w[1][6], &blk->sc[1][6]);
  *B_sum0_out = b0;
  *B_sum1_out = b1;
}

// Always-inline zero-stack-buffer 1-row u8 AVX2 Q6_K block helper for short
// batches (1 <= n <= 4): runs Half 0 and Half 1 directly from registers into
// 1-XMM int32 partial sums, then reduces + FMAs with 0 spills and 0 stack buf.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q6k_avx2_1row_u8_short_impl(const uint8_t *__restrict__ p,
                            const int8_t *__restrict__ qs_base,
                            const float *__restrict__ d_row, unsigned n,
                            int first_bi, float *__restrict__ out) {
  const int8_t *q0 = qs_base;
  const int8_t *q1 = qs_base + (n > 1u ? 256u : 0u);
  const int8_t *q2 = qs_base + (n > 2u ? 512u : 0u);
  const int8_t *q3 = qs_base + (n > 3u ? 768u : 0u);
  int32_t B_sum;
  __m128i s_h0, s_h1;
  // Half 0
  {
    const int8_t (*ct)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct));
    __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
    __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m30, &u1, &u2, &u3, &u4);
    __m128i s16 =
        _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 192)));
    __m256i s256 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    B_sum = hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
    __asm__ volatile("" : "+r"(B_sum));
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    u1 = _mm256_sub_epi8(u1, c32);
    u2 = _mm256_sub_epi8(u2, c32);
    u3 = _mm256_sub_epi8(u3, c32);
    u4 = _mm256_sub_epi8(u4, c32);
    sc01 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
    sc23 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
    sc45 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
    sc67 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
    if (n >= 3u) {
      Q6K_AVX2_U8_4TOK_REDUCE(q0, q1, q2, q3, 0, s_h0);
    } else if (n == 2u) {
      __m256i a0 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(q0 + 0)),
                               u1),
          sc01);
      a0 = _mm256_add_epi32(
          a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q0 + 32)), u2),
                  sc23));
      a0 = _mm256_add_epi32(
          a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q0 + 64)), u3),
                  sc45));
      a0 = _mm256_add_epi32(
          a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q0 + 96)), u4),
                  sc67));
      __m256i a1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(q1 + 0)),
                               u1),
          sc01);
      a1 = _mm256_add_epi32(
          a1, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q1 + 32)), u2),
                  sc23));
      a1 = _mm256_add_epi32(
          a1, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q1 + 64)), u3),
                  sc45));
      a1 = _mm256_add_epi32(
          a1, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q1 + 96)), u4),
                  sc67));
      __m256i z = _mm256_setzero_si256();
      s_h0 = hsum4x8_256_epi32(a0, a1, z, z);
    } else {
      int32_t s1;
      Q6K_AVX2_U8_1TOK_REDUCE(q0, 0, s1);
      s_h0 = _mm_cvtsi32_si128(s1);
    }
  }
  // Half 1
  {
    const int8_t (*ct)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct));
    __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
    __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m30, &u1, &u2, &u3, &u4);
    __m128i s16 =
        _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 200)));
    __m256i s256 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    B_sum += hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
    __asm__ volatile("" : "+r"(B_sum));
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    u1 = _mm256_sub_epi8(u1, c32);
    u2 = _mm256_sub_epi8(u2, c32);
    u3 = _mm256_sub_epi8(u3, c32);
    u4 = _mm256_sub_epi8(u4, c32);
    sc01 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
    sc23 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
    sc45 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
    sc67 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
    if (n >= 3u) {
      Q6K_AVX2_U8_4TOK_REDUCE(q0, q1, q2, q3, 128, s_h1);
    } else if (n == 2u) {
      __m256i a0 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(q0 + 128)),
                               u1),
          sc01);
      a0 = _mm256_add_epi32(
          a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q0 + 160)), u2),
                  sc23));
      a0 = _mm256_add_epi32(
          a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q0 + 192)), u3),
                  sc45));
      a0 = _mm256_add_epi32(
          a0, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q0 + 224)), u4),
                  sc67));
      __m256i a1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(q1 + 128)),
                               u1),
          sc01);
      a1 = _mm256_add_epi32(
          a1, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q1 + 160)), u2),
                  sc23));
      a1 = _mm256_add_epi32(
          a1, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q1 + 192)), u3),
                  sc45));
      a1 = _mm256_add_epi32(
          a1, _mm256_madd_epi16(
                  _mm256_maddubs_epi16(
                      _mm256_load_si256((const __m256i *)(q1 + 224)), u4),
                  sc67));
      __m256i z = _mm256_setzero_si256();
      s_h1 = hsum4x8_256_epi32(a0, a1, z, z);
    } else {
      int32_t s1;
      Q6K_AVX2_U8_1TOK_REDUCE(q0, 128, s1);
      s_h1 = _mm_cvtsi32_si128(s1);
    }
  }
  int32_t B_r = B_sum * -128;
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  float dw = f16_to_f32_f16c(db);
  __m128i tot_i = _mm_add_epi32(_mm_add_epi32(s_h0, s_h1), _mm_set1_epi32(B_r));
  if (n == 4u) {
    __m128 sc = _mm_mul_ps(_mm_set1_ps(dw), _mm_loadu_ps(d_row));
    __m128 sf = _mm_cvtepi32_ps(tot_i);
    if (first_bi)
      _mm_storeu_ps(out, _mm_mul_ps(sc, sf));
    else
      _mm_storeu_ps(out, _mm_fmadd_ps(sc, sf, _mm_loadu_ps(out)));
  } else if (n == 2u) {
    __m128 db2 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)d_row));
    __m128 sc = _mm_mul_ps(_mm_set1_ps(dw), db2);
    __m128 sf = _mm_cvtepi32_ps(tot_i);
    __m128 res =
        first_bi
            ? _mm_mul_ps(sc, sf)
            : _mm_fmadd_ps(
                  sc, sf,
                  _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)out)));
    _mm_storel_epi64((__m128i *)out, _mm_castps_si128(res));
  } else if (n == 3u) {
    __m128 sc = _mm_mul_ps(_mm_set1_ps(dw), _mm_loadu_ps(d_row));
    __m128 sf = _mm_cvtepi32_ps(tot_i);
    __m128 res =
        first_bi ? _mm_mul_ps(sc, sf)
                 : _mm_fmadd_ps(sc, sf,
                                _mm_setr_ps(out[0], out[1], out[2], 0.0f));
    _mm_storel_epi64((__m128i *)out, _mm_castps_si128(res));
    out[2] = _mm_cvtss_f32(_mm_movehl_ps(res, res));
  } else {
    __m128 sc = _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(d_row[0]));
    __m128 sf = _mm_cvtsi32_ss(_mm_setzero_ps(), _mm_cvtsi128_si32(tot_i));
    if (first_bi)
      _mm_store_ss(out, _mm_mul_ss(sc, sf));
    else
      _mm_store_ss(out, _mm_fmadd_ss(sc, sf, _mm_load_ss(out)));
  }
}

// Always-inline register-resident acc[2][4] AVX2 Q6_K 2-row block kernel:
// loops tokens in groups of 4 keeping acc[2][4] (8 YMMs) 100% register-resident
// across all 8 weight chunks j = 0..7 (0 stack RMW on acc, memory-operand
// vpmaddwd against blk->sc, peak 13-14/16 YMMs -> 0 vector spills), then runs
// hsum4x8_256_epi32 + FP32 FMA directly from registers.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q6k_avx2_2rows_u8_blk_acc4(const Q6kAvx2PairBlk *__restrict__ blk,
                           const float *__restrict__ dw_pair, int32_t B0,
                           int32_t B1, const int8_t *__restrict__ qs_base,
                           const float *__restrict__ d_row, unsigned n,
                           int first_bi, float *__restrict__ out0,
                           float *__restrict__ out1) {
  unsigned k = 0u;
#pragma clang loop unroll(disable)
  for (; k + 3u < n; k += 4u) {
    const int8_t *q0 = qs_base + (size_t)k * 256u;
    __m256i w0 = _mm256_load_si256(&blk->w[0][0]);
    __m256i w1 = _mm256_load_si256(&blk->w[1][0]);
    __m256i x = _mm256_load_si256((const __m256i *)(q0 + 0));
    __m256i a00 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), blk->sc[0][0]);
    __m256i a10 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), blk->sc[1][0]);
    x = _mm256_load_si256((const __m256i *)(q0 + 256));
    __m256i a01 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), blk->sc[0][0]);
    __m256i a11 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), blk->sc[1][0]);
    x = _mm256_load_si256((const __m256i *)(q0 + 512));
    __m256i a02 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), blk->sc[0][0]);
    __m256i a12 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), blk->sc[1][0]);
    x = _mm256_load_si256((const __m256i *)(q0 + 768));
    __m256i a03 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), blk->sc[0][0]);
    __m256i a13 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), blk->sc[1][0]);
#pragma clang loop unroll(disable)
    for (unsigned j = 1u; j < 8u; j++) {
      const int8_t *qj = q0 + (size_t)j * 32u;
      w0 = _mm256_load_si256(&blk->w[0][j]);
      w1 = _mm256_load_si256(&blk->w[1][j]);
      const __m256i *sc0p = &blk->sc[0][j];
      const __m256i *sc1p = &blk->sc[1][j];
      x = _mm256_load_si256((const __m256i *)(qj + 0));
      a00 = _mm256_add_epi32(
          a00, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), *sc0p));
      a10 = _mm256_add_epi32(
          a10, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), *sc1p));
      x = _mm256_load_si256((const __m256i *)(qj + 256));
      a01 = _mm256_add_epi32(
          a01, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), *sc0p));
      a11 = _mm256_add_epi32(
          a11, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), *sc1p));
      x = _mm256_load_si256((const __m256i *)(qj + 512));
      a02 = _mm256_add_epi32(
          a02, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), *sc0p));
      a12 = _mm256_add_epi32(
          a12, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), *sc1p));
      x = _mm256_load_si256((const __m256i *)(qj + 768));
      a03 = _mm256_add_epi32(
          a03, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), *sc0p));
      a13 = _mm256_add_epi32(
          a13, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), *sc1p));
    }
    __m128i r0_4 = hsum4x8_256_epi32(a00, a01, a02, a03);
    __m128i r1_4 = hsum4x8_256_epi32(a10, a11, a12, a13);
    __m128 db4 = _mm_loadu_ps(d_row + k);
    __m128 sc0 = _mm_mul_ps(_mm_broadcast_ss(dw_pair + 0), db4);
    __m128 sc1 = _mm_mul_ps(_mm_broadcast_ss(dw_pair + 1), db4);
    __m128 sf0 = _mm_cvtepi32_ps(_mm_add_epi32(r0_4, _mm_set1_epi32(B0)));
    __m128 sf1 = _mm_cvtepi32_ps(_mm_add_epi32(r1_4, _mm_set1_epi32(B1)));
    if (first_bi) {
      _mm_storeu_ps(out0 + k, _mm_mul_ps(sc0, sf0));
      _mm_storeu_ps(out1 + k, _mm_mul_ps(sc1, sf1));
    } else {
      _mm_storeu_ps(out0 + k, _mm_fmadd_ps(sc0, sf0, _mm_loadu_ps(out0 + k)));
      _mm_storeu_ps(out1 + k, _mm_fmadd_ps(sc1, sf1, _mm_loadu_ps(out1 + k)));
    }
  }
  if (k + 1u < n) {
    const int8_t *q0 = qs_base + (size_t)k * 256u;
    __m256i w0 = _mm256_load_si256(&blk->w[0][0]);
    __m256i w1 = _mm256_load_si256(&blk->w[1][0]);
    __m256i x = _mm256_load_si256((const __m256i *)(q0 + 0));
    __m256i a00 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), blk->sc[0][0]);
    __m256i a10 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), blk->sc[1][0]);
    x = _mm256_load_si256((const __m256i *)(q0 + 256));
    __m256i a01 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), blk->sc[0][0]);
    __m256i a11 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), blk->sc[1][0]);
#pragma clang loop unroll(disable)
    for (unsigned j = 1u; j < 8u; j++) {
      const int8_t *qj = q0 + (size_t)j * 32u;
      w0 = _mm256_load_si256(&blk->w[0][j]);
      w1 = _mm256_load_si256(&blk->w[1][j]);
      const __m256i *sc0p = &blk->sc[0][j];
      const __m256i *sc1p = &blk->sc[1][j];
      x = _mm256_load_si256((const __m256i *)(qj + 0));
      a00 = _mm256_add_epi32(
          a00, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), *sc0p));
      a10 = _mm256_add_epi32(
          a10, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), *sc1p));
      x = _mm256_load_si256((const __m256i *)(qj + 256));
      a01 = _mm256_add_epi32(
          a01, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), *sc0p));
      a11 = _mm256_add_epi32(
          a11, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), *sc1p));
    }
    __m128i r01_4 = hsum4x8_256_epi32(a00, a01, a10, a11);
    __m128i B01_4 = _mm_unpacklo_epi64(_mm_set1_epi32(B0), _mm_set1_epi32(B1));
    __m128 db2 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(d_row + k)));
    __m128 db4 = _mm_movelh_ps(db2, db2);
    __m128 dw4 = _mm_movelh_ps(_mm_broadcast_ss(dw_pair + 0),
                               _mm_broadcast_ss(dw_pair + 1));
    __m128 sc4 = _mm_mul_ps(dw4, db4);
    __m128 sf4 = _mm_cvtepi32_ps(_mm_add_epi32(r01_4, B01_4));
    __m128 res;
    if (first_bi) {
      res = _mm_mul_ps(sc4, sf4);
    } else {
      __m128 c0 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(out0 + k)));
      __m128 c1 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(out1 + k)));
      res = _mm_fmadd_ps(sc4, sf4, _mm_movelh_ps(c0, c1));
    }
    _mm_storel_epi64((__m128i *)(out0 + k), _mm_castps_si128(res));
    _mm_storel_epi64((__m128i *)(out1 + k),
                     _mm_castps_si128(_mm_movehl_ps(res, res)));
    k += 2u;
  }
  if (k < n) {
    const int8_t *q0 = qs_base + (size_t)k * 256u;
    __m256i x = _mm256_load_si256((const __m256i *)(q0 + 0));
    __m256i a00 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(x, _mm256_load_si256(&blk->w[0][0])),
        blk->sc[0][0]);
    __m256i a10 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(x, _mm256_load_si256(&blk->w[1][0])),
        blk->sc[1][0]);
#pragma clang loop unroll(disable)
    for (unsigned j = 1u; j < 8u; j++) {
      x = _mm256_load_si256((const __m256i *)(q0 + (size_t)j * 32u));
      a00 = _mm256_add_epi32(
          a00,
          _mm256_madd_epi16(
              _mm256_maddubs_epi16(x, _mm256_load_si256(&blk->w[0][j])),
              blk->sc[0][j]));
      a10 = _mm256_add_epi32(
          a10,
          _mm256_madd_epi16(
              _mm256_maddubs_epi16(x, _mm256_load_si256(&blk->w[1][j])),
              blk->sc[1][j]));
    }
    int32_t s0 = hsum8_epi32(a00) + B0;
    int32_t s1 = hsum8_epi32(a10) + B1;
    __m128 db1v = _mm_set_ss(d_row[k]);
    __m128 sc0 = _mm_mul_ss(_mm_load_ss(dw_pair + 0), db1v);
    __m128 sc1 = _mm_mul_ss(_mm_load_ss(dw_pair + 1), db1v);
    __m128 sf0 = _mm_cvtsi32_ss(_mm_setzero_ps(), s0);
    __m128 sf1 = _mm_cvtsi32_ss(_mm_setzero_ps(), s1);
    if (first_bi) {
      _mm_store_ss(out0 + k, _mm_mul_ss(sc0, sf0));
      _mm_store_ss(out1 + k, _mm_mul_ss(sc1, sf1));
    } else {
      _mm_store_ss(out0 + k, _mm_fmadd_ss(sc0, sf0, _mm_load_ss(out0 + k)));
      _mm_store_ss(out1 + k, _mm_fmadd_ss(sc1, sf1, _mm_load_ss(out1 + k)));
    }
  }
}

// Always-inline 2-row x 64-elem quarter-block u8-activation AVX2 Q6_K inner
// loop: accumulates 2 rows x 2 tokens per iteration directly into unreduced
// 8-lane __m256i acc[k][0..1] (0 vpunpck*, 0 vextracti128, 0 vphaddd in hot
// loop -> 100% FPP0/FPP3 saturation at ~8.2 cyc/full-block-dot on Zen 3,
// <= 14/16 YMMs -> 0 spills, 2x fewer activation loads, 4x smaller active L1d
// qs working set = 64 B/tok, pointer-bumped += 512 with 0 leal+shlq).
__attribute__((always_inline, target("avx2"))) static inline void
q6k_avx2_2rows_u8_quarter(__m256i w0_a, __m256i w0_b, __m256i w1_a,
                          __m256i w1_b, __m256i sc0_a, __m256i sc0_b,
                          __m256i sc1_a, __m256i sc1_b,
                          const int8_t *__restrict__ qptr, unsigned n,
                          int first_q, __m256i (*__restrict__ acc)[2]) {
  unsigned k = 0;
#pragma clang loop unroll(disable)
  for (; k + 1u < n; k += 2u) {
    __m256i x0 = _mm256_load_si256((const __m256i *)(qptr + 0));
    __m256i x1 = _mm256_load_si256((const __m256i *)(qptr + 32));
    __m256i a00 = _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0_a), sc0_a);
    __m256i b00 = _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w0_b), sc0_b);
    __m256i a10 = _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1_a), sc1_a);
    __m256i b10 = _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1_b), sc1_b);
    __m256i p00 = _mm256_add_epi32(a00, b00);
    __m256i p10 = _mm256_add_epi32(a10, b10);
    if (first_q) {
      _mm256_store_si256(&acc[k][0], p00);
      _mm256_store_si256(&acc[k][1], p10);
    } else {
      __m256i c00 = _mm256_load_si256(&acc[k][0]);
      __m256i c10 = _mm256_load_si256(&acc[k][1]);
      _mm256_store_si256(&acc[k][0], _mm256_add_epi32(c00, p00));
      _mm256_store_si256(&acc[k][1], _mm256_add_epi32(c10, p10));
    }

    __m256i x2 = _mm256_load_si256((const __m256i *)(qptr + 256));
    __m256i x3 = _mm256_load_si256((const __m256i *)(qptr + 288));
    __m256i a01 = _mm256_madd_epi16(_mm256_maddubs_epi16(x2, w0_a), sc0_a);
    __m256i b01 = _mm256_madd_epi16(_mm256_maddubs_epi16(x3, w0_b), sc0_b);
    __m256i a11 = _mm256_madd_epi16(_mm256_maddubs_epi16(x2, w1_a), sc1_a);
    __m256i b11 = _mm256_madd_epi16(_mm256_maddubs_epi16(x3, w1_b), sc1_b);
    __m256i p01 = _mm256_add_epi32(a01, b01);
    __m256i p11 = _mm256_add_epi32(a11, b11);
    if (first_q) {
      _mm256_store_si256(&acc[k + 1u][0], p01);
      _mm256_store_si256(&acc[k + 1u][1], p11);
    } else {
      __m256i c01 = _mm256_load_si256(&acc[k + 1u][0]);
      __m256i c11 = _mm256_load_si256(&acc[k + 1u][1]);
      _mm256_store_si256(&acc[k + 1u][0], _mm256_add_epi32(c01, p01));
      _mm256_store_si256(&acc[k + 1u][1], _mm256_add_epi32(c11, p11));
    }
    qptr += 512;
  }
  if (k < n) {
    __m256i x0 = _mm256_load_si256((const __m256i *)(qptr + 0));
    __m256i x1 = _mm256_load_si256((const __m256i *)(qptr + 32));
    __m256i p00 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0_a), sc0_a),
        _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w0_b), sc0_b));
    __m256i p10 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1_a), sc1_a),
        _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1_b), sc1_b));
    if (first_q) {
      _mm256_store_si256(&acc[k][0], p00);
      _mm256_store_si256(&acc[k][1], p10);
    } else {
      _mm256_store_si256(&acc[k][0],
                         _mm256_add_epi32(_mm256_load_si256(&acc[k][0]), p00));
      _mm256_store_si256(&acc[k][1],
                         _mm256_add_epi32(_mm256_load_si256(&acc[k][1]), p10));
    }
  }
}

// Register-resident bi-outer 4-row x (1..16)-token AVX2 Q6_K speculative
// verify microkernel with direct strided store: pairs rows (p0,p1) then (p2,p3)
// using 2-row x 64-elem quarter-block unreduced acc[16][2] (256 B q1 stash per
// half, one padded hsum4x8_256_epi32 + FMA pass per block, 0 vector spills,
// 0-ULP bit-exact) AND i8 fallback.
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_4rows_spec_strided_avx2(const uint8_t *__restrict__ base,
                                 size_t row_bytes, unsigned width,
                                 unsigned batch_n, const uint8_t *next_p0,
                                 size_t next_row_bytes,
                                 float *__restrict__ out_base,
                                 size_t out_stride) {
  unsigned nb = width / 256u;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  if (__builtin_expect(quant_batch_u8_act, 1)) {
    float tot_r[4][16] __attribute__((aligned(16)));
    for (unsigned rr = 0u; rr < 4u; rr++) {
      _mm_store_ps(&tot_r[rr][0], _mm_setzero_ps());
      _mm_store_ps(&tot_r[rr][4], _mm_setzero_ps());
      _mm_store_ps(&tot_r[rr][8], _mm_setzero_ps());
      _mm_store_ps(&tot_r[rr][12], _mm_setzero_ps());
    }
    __m256i acc[16][2] __attribute__((aligned(64)));
    {
      unsigned n_pad = (batch_n + 3u) & ~3u;
      __m256i z256 = _mm256_setzero_si256();
      for (unsigned b = batch_n; b < n_pad; b++) {
        _mm256_store_si256(&acc[b][0], z256);
        _mm256_store_si256(&acc[b][1], z256);
      }
    }
    struct {
      __m256i w0[2];
      __m256i w1[2];
      __m256i sc0[2];
      __m256i sc1[2];
    } q1_buf __attribute__((aligned(32)));
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 4u < nb) {
        prefetch_q6k_block_l2(p0 + 210 * 4);
        prefetch_q6k_block_l2(p1 + 210 * 4);
        prefetch_q6k_block_l2(p2 + 210 * 4);
        prefetch_q6k_block_l2(p3 + 210 * 4);
      } else if (next_p0 && bi + 4u - nb < nb) {
        size_t noff = (size_t)(bi + 4u - nb) * 210u;
        prefetch_q6k_block_l2(next_p0 + noff);
        prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
        prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
        prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
      }
      const int8_t *qs_base = act_q8_k_qs[bi][0];
      const float *d_row = act_q8_k_batch_d[bi];
      const uint8_t *ptrs[4] = {p0, p1, p2, p3};
#pragma clang loop unroll(disable)
      for (unsigned pair = 0u; pair < 2u; pair++) {
        const uint8_t *pa = ptrs[pair * 2u + 0u];
        const uint8_t *pb = ptrs[pair * 2u + 1u];
        float *tot0 = tot_r[pair * 2u + 0u];
        float *tot1 = tot_r[pair * 2u + 1u];
        int32_t B_sum0, B_sum1;
        // Half 0: run Quarter 0 directly from registers, stash only Quarter 1
        {
          const int8_t (*ct)[32] = q6k_avx2_consts;
          __asm__ volatile("" : "+r"(ct));
          __m256i w0_q0[2], sc0_q0[2], w1_q0[2], sc1_q0[2];
          B_sum0 = q6k_avx2_unpack_row_half_to_qbuf(
              pa + 0, pa + 128, (const int8_t *)(pa + 192), ct, w0_q0, sc0_q0,
              q1_buf.w0, q1_buf.sc0);
          B_sum1 = q6k_avx2_unpack_row_half_to_qbuf(
              pb + 0, pb + 128, (const int8_t *)(pb + 192), ct, w1_q0, sc1_q0,
              q1_buf.w1, q1_buf.sc1);
          __asm__ volatile("" : "+r"(B_sum0), "+r"(B_sum1));
          q6k_avx2_2rows_u8_quarter(w0_q0[0], w0_q0[1], w1_q0[0], w1_q0[1],
                                    sc0_q0[0], sc0_q0[1], sc1_q0[0], sc1_q0[1],
                                    qs_base + 0, batch_n, 1, acc);
          q6k_avx2_2rows_u8_quarter(q1_buf.w0[0], q1_buf.w0[1], q1_buf.w1[0],
                                    q1_buf.w1[1], q1_buf.sc0[0], q1_buf.sc0[1],
                                    q1_buf.sc1[0], q1_buf.sc1[1], qs_base + 64,
                                    batch_n, 0, acc);
        }
        // Half 1: run Quarter 2 directly from registers, stash only Quarter 3
        {
          const int8_t (*ct)[32] = q6k_avx2_consts;
          __asm__ volatile("" : "+r"(ct));
          __m256i w0_q2[2], sc0_q2[2], w1_q2[2], sc1_q2[2];
          B_sum0 += q6k_avx2_unpack_row_half_to_qbuf(
              pa + 64, pa + 160, (const int8_t *)(pa + 200), ct, w0_q2, sc0_q2,
              q1_buf.w0, q1_buf.sc0);
          B_sum1 += q6k_avx2_unpack_row_half_to_qbuf(
              pb + 64, pb + 160, (const int8_t *)(pb + 200), ct, w1_q2, sc1_q2,
              q1_buf.w1, q1_buf.sc1);
          __asm__ volatile("" : "+r"(B_sum0), "+r"(B_sum1));
          q6k_avx2_2rows_u8_quarter(w0_q2[0], w0_q2[1], w1_q2[0], w1_q2[1],
                                    sc0_q2[0], sc0_q2[1], sc1_q2[0], sc1_q2[1],
                                    qs_base + 128, batch_n, 0, acc);
          q6k_avx2_2rows_u8_quarter(q1_buf.w0[0], q1_buf.w0[1], q1_buf.w1[0],
                                    q1_buf.w1[1], q1_buf.sc0[0], q1_buf.sc0[1],
                                    q1_buf.sc1[0], q1_buf.sc1[1], qs_base + 192,
                                    batch_n, 0, acc);
        }
        // Single padded hsum4x8_256_epi32 + FMA pass per block (0 scalar tail)
        int32_t B0 = B_sum0 * -128;
        int32_t B1 = B_sum1 * -128;
        uint16_t db0, db1;
        __builtin_memcpy(&db0, pa + 208, sizeof(db0));
        __builtin_memcpy(&db1, pb + 208, sizeof(db1));
        __m128 dw0_4 = _mm_set1_ps(f16_to_f32_f16c(db0));
        __m128 dw1_4 = _mm_set1_ps(f16_to_f32_f16c(db1));
        __m128i B0_4 = _mm_set1_epi32(B0);
        __m128i B1_4 = _mm_set1_epi32(B1);
#pragma clang loop unroll(disable)
        for (unsigned b = 0u; b < batch_n; b += 4u) {
          __m128i r0_4 = hsum4x8_256_epi32(acc[b + 0u][0], acc[b + 1u][0],
                                           acc[b + 2u][0], acc[b + 3u][0]);
          __m128i r1_4 = hsum4x8_256_epi32(acc[b + 0u][1], acc[b + 1u][1],
                                           acc[b + 2u][1], acc[b + 3u][1]);
          __m128 db4 = _mm_loadu_ps(d_row + b);
          __m128 sc0 = _mm_mul_ps(dw0_4, db4);
          __m128 sc1 = _mm_mul_ps(dw1_4, db4);
          __m128 sf0 = _mm_cvtepi32_ps(_mm_add_epi32(r0_4, B0_4));
          __m128 sf1 = _mm_cvtepi32_ps(_mm_add_epi32(r1_4, B1_4));
          _mm_store_ps(tot0 + b, _mm_fmadd_ps(sc0, sf0, _mm_load_ps(tot0 + b)));
          _mm_store_ps(tot1 + b, _mm_fmadd_ps(sc1, sf1, _mm_load_ps(tot1 + b)));
        }
      }
      p0 += 210;
      p1 += 210;
      p2 += 210;
      p3 += 210;
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      float *dst = out_base + (size_t)b * out_stride;
      dst[0] = tot_r[0][b];
      dst[1] = tot_r[1][b];
      dst[2] = tot_r[2][b];
      dst[3] = tot_r[3][b];
    }
    return;
  }
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  float tot_mem[16][4] __attribute__((aligned(16)));
  for (unsigned b = 0; b < batch_n; b++)
    _mm_store_ps(tot_mem[b], _mm_setzero_ps());
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    int32_t sums[16][4] __attribute__((aligned(16)));
    const uint8_t *ptrs[4] = {p0, p1, p2, p3};
    for (unsigned rr = 0; rr < 4u; rr++) {
      const uint8_t *pr = ptrs[rr];
      __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
      __m128i scm;
      q6k_avx2_unpack_half(pr + 0, pr + 128, m4, m30, &u1, &u2, &u3, &u4);
      q6k_avx2_expand_half_scales((const int8_t *)(pr + 192), &sc01, &sc23,
                                  &sc45, &sc67, &scm);
      for (unsigned b = 0; b < batch_n; b++) {
        const int8_t *qsb = qs_row[b];
        __m128i s4 = q6k_avx2_half_x4(
            u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
            _mm256_load_si256((const __m256i *)(qsb + 0)),
            _mm256_load_si256((const __m256i *)(qsb + 32)),
            _mm256_load_si256((const __m256i *)(qsb + 64)),
            _mm256_load_si256((const __m256i *)(qsb + 96)),
            _mm_loadu_si128((const __m128i *)(bs_row[b] + 0)));
        sums[b][rr] = hsum4_lane_epi32_lo(s4);
      }
      q6k_avx2_unpack_half(pr + 64, pr + 160, m4, m30, &u1, &u2, &u3, &u4);
      q6k_avx2_expand_half_scales((const int8_t *)(pr + 200), &sc01, &sc23,
                                  &sc45, &sc67, &scm);
      for (unsigned b = 0; b < batch_n; b++) {
        const int8_t *qsb = qs_row[b];
        __m128i s4 = q6k_avx2_half_x4(
            u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
            _mm256_load_si256((const __m256i *)(qsb + 128)),
            _mm256_load_si256((const __m256i *)(qsb + 160)),
            _mm256_load_si256((const __m256i *)(qsb + 192)),
            _mm256_load_si256((const __m256i *)(qsb + 224)),
            _mm_loadu_si128((const __m128i *)(bs_row[b] + 8)));
        sums[b][rr] += hsum4_lane_epi32_lo(s4);
      }
    }
    for (unsigned b = 0; b < batch_n; b++) {
      __m128 cur = _mm_load_ps(tot_mem[b]);
      _mm_store_ps(tot_mem[b],
                   _mm_fmadd_ps(_mm_mul_ps(dw4, _mm_set1_ps(d_row[b])),
                                _mm_cvtepi32_ps(_mm_load_si128(
                                    (const __m128i *)sums[b])),
                                cur));
    }
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  for (unsigned b = 0; b < batch_n; b++)
    _mm_storeu_ps(out_base + (size_t)b * out_stride, _mm_load_ps(tot_mem[b]));
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_4rows_spec_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned width, unsigned batch_n,
                         const uint8_t *next_p0, size_t next_row_bytes,
                         float (*__restrict__ out_bx4)[4]) {
  dot_q6_k_4rows_spec_strided_avx2(base, row_bytes, width, batch_n, next_p0,
                                   next_row_bytes, &out_bx4[0][0], 4u);
}

// Cold i8-activation fallback for dot_q6_k_4rows_spec_indexed_strided_avx2.
__attribute__((noinline, target("avx2,fma,f16c"))) static void
dot_q6_k_4rows_spec_indexed_strided_i8_avx2(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *__restrict__ active_idx, unsigned active_n,
    const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride) {
  unsigned nb = width / 256u;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  float tot_mem[16][4] __attribute__((aligned(16)));
  for (unsigned k = 0u; k < active_n; k++)
    _mm_store_ps(tot_mem[k], _mm_setzero_ps());
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0 && bi + 4u - nb < nb) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    int32_t sums[16][4] __attribute__((aligned(16)));
    const uint8_t *ptrs[4] = {p0, p1, p2, p3};
    for (unsigned rr = 0u; rr < 4u; rr++) {
      const uint8_t *pr = ptrs[rr];
      __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
      __m128i scm;
      q6k_avx2_unpack_half(pr + 0, pr + 128, m4, m30, &u1, &u2, &u3, &u4);
      q6k_avx2_expand_half_scales((const int8_t *)(pr + 192), &sc01, &sc23,
                                  &sc45, &sc67, &scm);
      for (unsigned k = 0u; k < active_n; k++) {
        unsigned b = active_idx[k];
        const int8_t *qsb = qs_row[b];
        __m128i s4 = q6k_avx2_half_x4(
            u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
            _mm256_load_si256((const __m256i *)(qsb + 0)),
            _mm256_load_si256((const __m256i *)(qsb + 32)),
            _mm256_load_si256((const __m256i *)(qsb + 64)),
            _mm256_load_si256((const __m256i *)(qsb + 96)),
            _mm_loadu_si128((const __m128i *)(bs_row[b] + 0)));
        sums[k][rr] = hsum4_lane_epi32_lo(s4);
      }
      q6k_avx2_unpack_half(pr + 64, pr + 160, m4, m30, &u1, &u2, &u3, &u4);
      q6k_avx2_expand_half_scales((const int8_t *)(pr + 200), &sc01, &sc23,
                                  &sc45, &sc67, &scm);
      for (unsigned k = 0u; k < active_n; k++) {
        unsigned b = active_idx[k];
        const int8_t *qsb = qs_row[b];
        __m128i s4 = q6k_avx2_half_x4(
            u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
            _mm256_load_si256((const __m256i *)(qsb + 128)),
            _mm256_load_si256((const __m256i *)(qsb + 160)),
            _mm256_load_si256((const __m256i *)(qsb + 192)),
            _mm256_load_si256((const __m256i *)(qsb + 224)),
            _mm_loadu_si128((const __m128i *)(bs_row[b] + 8)));
        sums[k][rr] += hsum4_lane_epi32_lo(s4);
      }
    }
    for (unsigned k = 0u; k < active_n; k++) {
      unsigned b = active_idx[k];
      __m128 cur = _mm_load_ps(tot_mem[k]);
      _mm_store_ps(tot_mem[k],
                   _mm_fmadd_ps(_mm_mul_ps(dw4, _mm_set1_ps(d_row[b])),
                                _mm_cvtepi32_ps(_mm_load_si128(
                                    (const __m128i *)sums[k])),
                                cur));
    }
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  for (unsigned k = 0u; k < active_n; k++)
    _mm_storeu_ps(out_base + (size_t)k * out_stride, _mm_load_ps(tot_mem[k]));
}

// Always-inline 1-row u8-activation indexed AVX2 Q6_K block helper (1..16
// active lanes): processes Half 0 and Half 1 directly from 8 YMM weight/scale
// registers into a 64-byte int32 acc_i[16] with peak <= 13/16 YMMs -> 0 YMM
// vector stack spills (eliminates 1 KiB acc[16][2] + 256 B q1_buf), 0 calls,
// and strict 0-ULP bit-exact parity (including +0.0f sign bit) with
// dot_q6_k_4rows_spec_strided_avx2.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q6k_avx2_1row_u8_indexed_impl(const uint8_t *__restrict__ p,
                              const int8_t (*__restrict__ qs_row)[256],
                              const float *__restrict__ d_comp,
                              const uint8_t *__restrict__ active_idx,
                              unsigned n, float *__restrict__ tot_row) {
  int32_t acc_i[16] __attribute__((aligned(32)));
  int32_t B_sum;
  // Half 0
  {
    const int8_t (*ct)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct));
    __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
    __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m30, &u1, &u2, &u3, &u4);
    __m128i s16 =
        _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 192)));
    __m256i s256 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    B_sum = hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
    __asm__ volatile("" : "+r"(B_sum));
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    u1 = _mm256_sub_epi8(u1, c32);
    u2 = _mm256_sub_epi8(u2, c32);
    u3 = _mm256_sub_epi8(u3, c32);
    u4 = _mm256_sub_epi8(u4, c32);
    sc01 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
    sc23 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
    sc45 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
    sc67 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
    unsigned k = 0u;
#pragma clang loop unroll(disable)
    for (; k + 3u < n; k += 4u) {
      __m128i s4;
      Q6K_AVX2_U8_4TOK_REDUCE(qs_row[active_idx[k + 0u]],
                              qs_row[active_idx[k + 1u]],
                              qs_row[active_idx[k + 2u]],
                              qs_row[active_idx[k + 3u]], 0, s4);
      _mm_store_si128((__m128i *)(acc_i + k), s4);
    }
#pragma clang loop unroll(disable)
    for (; k < n; k++) {
      int32_t s1;
      Q6K_AVX2_U8_1TOK_REDUCE(qs_row[active_idx[k]], 0, s1);
      acc_i[k] = s1;
    }
  }
  // Half 1
  {
    const int8_t (*ct)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct));
    __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
    __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m30, &u1, &u2, &u3, &u4);
    __m128i s16 =
        _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 200)));
    __m256i s256 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    B_sum += hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
    __asm__ volatile("" : "+r"(B_sum));
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    u1 = _mm256_sub_epi8(u1, c32);
    u2 = _mm256_sub_epi8(u2, c32);
    u3 = _mm256_sub_epi8(u3, c32);
    u4 = _mm256_sub_epi8(u4, c32);
    sc01 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
    sc23 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
    sc45 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
    sc67 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
    unsigned k = 0u;
#pragma clang loop unroll(disable)
    for (; k + 3u < n; k += 4u) {
      __m128i s4;
      Q6K_AVX2_U8_4TOK_REDUCE(qs_row[active_idx[k + 0u]],
                              qs_row[active_idx[k + 1u]],
                              qs_row[active_idx[k + 2u]],
                              qs_row[active_idx[k + 3u]], 128, s4);
      _mm_store_si128(
          (__m128i *)(acc_i + k),
          _mm_add_epi32(_mm_load_si128((const __m128i *)(acc_i + k)), s4));
    }
#pragma clang loop unroll(disable)
    for (; k < n; k++) {
      int32_t s1;
      Q6K_AVX2_U8_1TOK_REDUCE(qs_row[active_idx[k]], 128, s1);
      acc_i[k] += s1;
    }
  }
  int32_t B_r = B_sum * -128;
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  float dw = f16_to_f32_f16c(db);
  __m128 dw4 = _mm_set1_ps(dw);
  __m128i B4 = _mm_set1_epi32(B_r);
  unsigned k = 0u;
#pragma clang loop unroll(disable)
  for (; k + 3u < n; k += 4u) {
    __m128 sc = _mm_mul_ps(dw4, _mm_load_ps(d_comp + k));
    __m128 sf = _mm_cvtepi32_ps(_mm_add_epi32(
        _mm_load_si128((const __m128i *)(acc_i + k)), B4));
    _mm_store_ps(tot_row + k, _mm_fmadd_ps(sc, sf, _mm_load_ps(tot_row + k)));
  }
#pragma clang loop unroll(disable)
  for (; k < n; k++) {
    __m128 sc = _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(d_comp[k]));
    __m128 sf = _mm_cvtsi32_ss(_mm_setzero_ps(), acc_i[k] + B_r);
    _mm_store_ss(tot_row + k, _mm_fmadd_ss(sc, sf, _mm_load_ss(tot_row + k)));
  }
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_4rows_spec_indexed_strided_avx2(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *__restrict__ active_idx, unsigned active_n,
    const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride) {
  if (__builtin_expect(!quant_batch_u8_act, 0)) {
    dot_q6_k_4rows_spec_indexed_strided_i8_avx2(base, row_bytes, width,
                                                active_idx, active_n, next_p0,
                                                next_row_bytes, out_base,
                                                out_stride);
    return;
  }
  unsigned nb = width / 256u;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  float tot_r[4][16] __attribute__((aligned(32)));
#pragma clang loop unroll(disable)
  for (unsigned rr = 0u; rr < 4u; rr++) {
#pragma clang loop unroll(disable)
    for (unsigned k = 0u; k < active_n; k++)
      tot_r[rr][k] = 0.0f;
  }
  float d_comp[16] __attribute__((aligned(32)));
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0 && bi + 4u - nb < nb) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    for (unsigned k = 0u; k < active_n; k++)
      d_comp[k] = d_row[active_idx[k]];
    const uint8_t *ptrs[4] = {p0, p1, p2, p3};
#pragma clang loop unroll(disable)
    for (unsigned rr = 0u; rr < 4u; rr++) {
      q6k_avx2_1row_u8_indexed_impl(ptrs[rr], qs_row, d_comp, active_idx,
                                    active_n, tot_r[rr]);
    }
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  for (unsigned k = 0u; k < active_n; k++) {
    float *dst = out_base + (size_t)k * out_stride;
    dst[0] = tot_r[0][k];
    dst[1] = tot_r[1][k];
    dst[2] = tot_r[2][k];
    dst[3] = tot_r[3][k];
  }
}

// Single-stream linear-prefetch 4-row x (1..16)-token AVX2 Q6K_TILE4
// speculative verify microkernel with direct strided store (exact 840 B/tile,
// 1x 64-bit load + vcvtph2ps for d[0..3], 0-ULP bit-exact parity with
// dot_q6_k_4rows_spec_strided_avx2 for both u8 and i8 activation tracks).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_tile4_spec_strided_avx2(const Q6kTile4Blk *__restrict__ blk,
                                 unsigned width, unsigned batch_n,
                                 const Q6kTile4Blk *next_blk,
                                 float *__restrict__ out_base,
                                 size_t out_stride) {
  unsigned nb = width / 256u;
  if (__builtin_expect(quant_batch_u8_act, 1)) {
    float tot_r[4][16] __attribute__((aligned(16)));
    for (unsigned rr = 0u; rr < 4u; rr++) {
      _mm_store_ps(&tot_r[rr][0], _mm_setzero_ps());
      _mm_store_ps(&tot_r[rr][4], _mm_setzero_ps());
      _mm_store_ps(&tot_r[rr][8], _mm_setzero_ps());
      _mm_store_ps(&tot_r[rr][12], _mm_setzero_ps());
    }
    __m256i acc[16][2] __attribute__((aligned(64)));
    {
      unsigned n_pad = (batch_n + 3u) & ~3u;
      __m256i z256 = _mm256_setzero_si256();
      for (unsigned b = batch_n; b < n_pad; b++) {
        _mm256_store_si256(&acc[b][0], z256);
        _mm256_store_si256(&acc[b][1], z256);
      }
    }
    struct {
      __m256i w0[2];
      __m256i w1[2];
      __m256i sc0[2];
      __m256i sc1[2];
    } q1_buf __attribute__((aligned(32)));
    for (unsigned bi = 0u; bi < nb; bi++, blk++) {
      if (bi + 2u < nb) {
        prefetch_q6k_tile4_l2(blk + 2);
      } else if (next_blk && bi + 2u - nb < nb) {
        prefetch_q6k_tile4_l2(next_blk + (bi + 2u - nb));
      }
      const int8_t *qs_base = act_q8_k_qs[bi][0];
      const float *d_row = act_q8_k_batch_d[bi];
      float dw_arr[4] __attribute__((aligned(16)));
      _mm_store_ps(dw_arr,
                   _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d)));
#pragma clang loop unroll(disable)
      for (unsigned pair = 0u; pair < 2u; pair++) {
        unsigned r0 = pair * 2u + 0u;
        unsigned r1 = pair * 2u + 1u;
        float *tot0 = tot_r[r0];
        float *tot1 = tot_r[r1];
        int32_t B_sum0, B_sum1;
        // Half 0: run Quarter 0 directly from registers, stash only Quarter 1
        {
          const int8_t (*ct)[32] = q6k_avx2_consts;
          __asm__ volatile("" : "+r"(ct));
          __m256i w0_q0[2], sc0_q0[2], w1_q0[2], sc1_q0[2];
          B_sum0 = q6k_avx2_unpack_row_half_to_qbuf(
              blk->ql[r0] + 0, blk->qh[r0] + 0, blk->scales[r0] + 0, ct, w0_q0,
              sc0_q0, q1_buf.w0, q1_buf.sc0);
          B_sum1 = q6k_avx2_unpack_row_half_to_qbuf(
              blk->ql[r1] + 0, blk->qh[r1] + 0, blk->scales[r1] + 0, ct, w1_q0,
              sc1_q0, q1_buf.w1, q1_buf.sc1);
          __asm__ volatile("" : "+r"(B_sum0), "+r"(B_sum1));
          q6k_avx2_2rows_u8_quarter(w0_q0[0], w0_q0[1], w1_q0[0], w1_q0[1],
                                    sc0_q0[0], sc0_q0[1], sc1_q0[0], sc1_q0[1],
                                    qs_base + 0, batch_n, 1, acc);
          q6k_avx2_2rows_u8_quarter(q1_buf.w0[0], q1_buf.w0[1], q1_buf.w1[0],
                                    q1_buf.w1[1], q1_buf.sc0[0], q1_buf.sc0[1],
                                    q1_buf.sc1[0], q1_buf.sc1[1], qs_base + 64,
                                    batch_n, 0, acc);
        }
        // Half 1: run Quarter 2 directly from registers, stash only Quarter 3
        {
          const int8_t (*ct)[32] = q6k_avx2_consts;
          __asm__ volatile("" : "+r"(ct));
          __m256i w0_q2[2], sc0_q2[2], w1_q2[2], sc1_q2[2];
          B_sum0 += q6k_avx2_unpack_row_half_to_qbuf(
              blk->ql[r0] + 64, blk->qh[r0] + 32, blk->scales[r0] + 8, ct,
              w0_q2, sc0_q2, q1_buf.w0, q1_buf.sc0);
          B_sum1 += q6k_avx2_unpack_row_half_to_qbuf(
              blk->ql[r1] + 64, blk->qh[r1] + 32, blk->scales[r1] + 8, ct,
              w1_q2, sc1_q2, q1_buf.w1, q1_buf.sc1);
          __asm__ volatile("" : "+r"(B_sum0), "+r"(B_sum1));
          q6k_avx2_2rows_u8_quarter(w0_q2[0], w0_q2[1], w1_q2[0], w1_q2[1],
                                    sc0_q2[0], sc0_q2[1], sc1_q2[0], sc1_q2[1],
                                    qs_base + 128, batch_n, 0, acc);
          q6k_avx2_2rows_u8_quarter(q1_buf.w0[0], q1_buf.w0[1], q1_buf.w1[0],
                                    q1_buf.w1[1], q1_buf.sc0[0], q1_buf.sc0[1],
                                    q1_buf.sc1[0], q1_buf.sc1[1], qs_base + 192,
                                    batch_n, 0, acc);
        }
        int32_t B0 = B_sum0 * -128;
        int32_t B1 = B_sum1 * -128;
        __m128 dw0_4 = _mm_broadcast_ss(&dw_arr[r0]);
        __m128 dw1_4 = _mm_broadcast_ss(&dw_arr[r1]);
        __m128i B0_4 = _mm_set1_epi32(B0);
        __m128i B1_4 = _mm_set1_epi32(B1);
#pragma clang loop unroll(disable)
        for (unsigned b = 0u; b < batch_n; b += 4u) {
          __m128i r0_4 = hsum4x8_256_epi32(acc[b + 0u][0], acc[b + 1u][0],
                                           acc[b + 2u][0], acc[b + 3u][0]);
          __m128i r1_4 = hsum4x8_256_epi32(acc[b + 0u][1], acc[b + 1u][1],
                                           acc[b + 2u][1], acc[b + 3u][1]);
          __m128 db4 = _mm_loadu_ps(d_row + b);
          __m128 sc0 = _mm_mul_ps(dw0_4, db4);
          __m128 sc1 = _mm_mul_ps(dw1_4, db4);
          __m128 sf0 = _mm_cvtepi32_ps(_mm_add_epi32(r0_4, B0_4));
          __m128 sf1 = _mm_cvtepi32_ps(_mm_add_epi32(r1_4, B1_4));
          _mm_store_ps(tot0 + b, _mm_fmadd_ps(sc0, sf0, _mm_load_ps(tot0 + b)));
          _mm_store_ps(tot1 + b, _mm_fmadd_ps(sc1, sf1, _mm_load_ps(tot1 + b)));
        }
      }
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      float *dst = out_base + (size_t)b * out_stride;
      dst[0] = tot_r[0][b];
      dst[1] = tot_r[1][b];
      dst[2] = tot_r[2][b];
      dst[3] = tot_r[3][b];
    }
    return;
  }
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  float tot_mem[16][4] __attribute__((aligned(16)));
  for (unsigned b = 0u; b < batch_n; b++)
    _mm_store_ps(tot_mem[b], _mm_setzero_ps());
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    if (bi + 2u < nb) {
      prefetch_q6k_tile4_l2(blk + 2);
    } else if (next_blk && bi + 2u - nb < nb) {
      prefetch_q6k_tile4_l2(next_blk + (bi + 2u - nb));
    }
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    __m128 dw4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
    int32_t sums[16][4] __attribute__((aligned(16)));
    for (unsigned rr = 0u; rr < 4u; rr++) {
      __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
      __m128i scm;
      q6k_avx2_unpack_half(blk->ql[rr] + 0, blk->qh[rr] + 0, m4, m30, &u1, &u2,
                           &u3, &u4);
      q6k_avx2_expand_half_scales(blk->scales[rr] + 0, &sc01, &sc23, &sc45,
                                  &sc67, &scm);
      for (unsigned b = 0u; b < batch_n; b++) {
        const int8_t *qsb = qs_row[b];
        __m128i s4 = q6k_avx2_half_x4(
            u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
            _mm256_load_si256((const __m256i *)(qsb + 0)),
            _mm256_load_si256((const __m256i *)(qsb + 32)),
            _mm256_load_si256((const __m256i *)(qsb + 64)),
            _mm256_load_si256((const __m256i *)(qsb + 96)),
            _mm_loadu_si128((const __m128i *)(bs_row[b] + 0)));
        sums[b][rr] = hsum4_lane_epi32_lo(s4);
      }
      q6k_avx2_unpack_half(blk->ql[rr] + 64, blk->qh[rr] + 32, m4, m30, &u1,
                           &u2, &u3, &u4);
      q6k_avx2_expand_half_scales(blk->scales[rr] + 8, &sc01, &sc23, &sc45,
                                  &sc67, &scm);
      for (unsigned b = 0u; b < batch_n; b++) {
        const int8_t *qsb = qs_row[b];
        __m128i s4 = q6k_avx2_half_x4(
            u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
            _mm256_load_si256((const __m256i *)(qsb + 128)),
            _mm256_load_si256((const __m256i *)(qsb + 160)),
            _mm256_load_si256((const __m256i *)(qsb + 192)),
            _mm256_load_si256((const __m256i *)(qsb + 224)),
            _mm_loadu_si128((const __m128i *)(bs_row[b] + 8)));
        sums[b][rr] += hsum4_lane_epi32_lo(s4);
      }
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      __m128 cur = _mm_load_ps(tot_mem[b]);
      _mm_store_ps(tot_mem[b],
                   _mm_fmadd_ps(_mm_mul_ps(dw4, _mm_set1_ps(d_row[b])),
                                _mm_cvtepi32_ps(_mm_load_si128(
                                    (const __m128i *)sums[b])),
                                cur));
    }
  }
  for (unsigned b = 0u; b < batch_n; b++)
    _mm_storeu_ps(out_base + (size_t)b * out_stride, _mm_load_ps(tot_mem[b]));
}

// Always-inline 1-row u8-activation AVX2 Q6_K strip kernel (b_end - b_start <=
// 80): compile-time first_bi eliminates vmaskmovps and runtime blending; 1-uop
// unpack+add eliminates vphaddd; 10-insn vpsadbw bias eliminates vpextrq;
// peak <= 13 YMMs -> 0 vector spills, 0 calls.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q6k_avx2_1row_u8_impl(const uint8_t *__restrict__ p,
                      const int8_t (*__restrict__ qs_row)[256],
                      const float *__restrict__ d_row, unsigned b_start,
                      unsigned b_end, int first_bi, float *__restrict__ out) {
  unsigned n = b_end - b_start;
  int32_t acc_i[80] __attribute__((aligned(32)));
  int32_t B_sum;
  // Half 0
  {
    const int8_t (*ct)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct));
    __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
    __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m30, &u1, &u2, &u3, &u4);
    __m128i s16 =
        _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 192)));
    __m256i s256 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    B_sum = hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
    __asm__ volatile("" : "+r"(B_sum));
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    u1 = _mm256_sub_epi8(u1, c32);
    u2 = _mm256_sub_epi8(u2, c32);
    u3 = _mm256_sub_epi8(u3, c32);
    u4 = _mm256_sub_epi8(u4, c32);
    sc01 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
    sc23 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
    sc45 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
    sc67 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
    unsigned k = 0;
#pragma clang loop unroll(disable)
    for (; k + 3u < n; k += 4u) {
      unsigned b = b_start + k;
      __m128i s4;
      Q6K_AVX2_U8_4TOK_REDUCE(qs_row[b + 0u], qs_row[b + 1u], qs_row[b + 2u],
                              qs_row[b + 3u], 0, s4);
      _mm_store_si128((__m128i *)(acc_i + k), s4);
    }
#pragma clang loop unroll(disable)
    for (; k < n; k++) {
      int32_t s1;
      Q6K_AVX2_U8_1TOK_REDUCE(qs_row[b_start + k], 0, s1);
      acc_i[k] = s1;
    }
  }
  // Half 1
  {
    const int8_t (*ct)[32] = q6k_avx2_consts;
    __asm__ volatile("" : "+r"(ct));
    __m256i m4 = _mm256_load_si256((const __m256i *)ct[5]);
    __m256i m30 = _mm256_load_si256((const __m256i *)ct[6]);
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m30, &u1, &u2, &u3, &u4);
    __m128i s16 =
        _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + 200)));
    __m256i s256 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(s16), s16, 1);
    B_sum += hsum8_epi32(q6k_avx2_u8_half_bias_vec(u1, u2, u3, u4, s256, ct));
    __asm__ volatile("" : "+r"(B_sum));
    __m256i c32 = _mm256_load_si256((const __m256i *)ct[7]);
    u1 = _mm256_sub_epi8(u1, c32);
    u2 = _mm256_sub_epi8(u2, c32);
    u3 = _mm256_sub_epi8(u3, c32);
    u4 = _mm256_sub_epi8(u4, c32);
    sc01 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[0]));
    sc23 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[1]));
    sc45 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[2]));
    sc67 =
        _mm256_shuffle_epi8(s256, _mm256_load_si256((const __m256i *)ct[3]));
    unsigned k = 0;
#pragma clang loop unroll(disable)
    for (; k + 3u < n; k += 4u) {
      unsigned b = b_start + k;
      __m128i s4;
      Q6K_AVX2_U8_4TOK_REDUCE(qs_row[b + 0u], qs_row[b + 1u], qs_row[b + 2u],
                              qs_row[b + 3u], 128, s4);
      _mm_store_si128(
          (__m128i *)(acc_i + k),
          _mm_add_epi32(_mm_load_si128((const __m128i *)(acc_i + k)), s4));
    }
#pragma clang loop unroll(disable)
    for (; k < n; k++) {
      int32_t s1;
      Q6K_AVX2_U8_1TOK_REDUCE(qs_row[b_start + k], 128, s1);
      acc_i[k] += s1;
    }
  }
  int32_t B_r = B_sum * -128;
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  float dw = f16_to_f32_f16c(db);
  __m256 dw8 = _mm256_set1_ps(dw);
  __m256i B8 = _mm256_set1_epi32(B_r);
  unsigned k = 0;
#pragma clang loop unroll(disable)
  for (; k + 7u < n; k += 8u) {
    unsigned b = b_start + k;
    __m256 scale = _mm256_mul_ps(dw8, _mm256_loadu_ps(d_row + b));
    __m256 sumf = _mm256_cvtepi32_ps(_mm256_add_epi32(
        _mm256_load_si256((const __m256i *)(acc_i + k)), B8));
    if (first_bi)
      _mm256_storeu_ps(out + b, _mm256_mul_ps(scale, sumf));
    else
      _mm256_storeu_ps(out + b,
                       _mm256_fmadd_ps(scale, sumf, _mm256_loadu_ps(out + b)));
  }
#pragma clang loop unroll(disable)
  for (; k < n; k++) {
    unsigned b = b_start + k;
    __m128 sc = _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(d_row[b]));
    __m128 sf = _mm_cvtsi32_ss(_mm_setzero_ps(), acc_i[k] + B_r);
    if (first_bi)
      _mm_store_ss(out + b, _mm_mul_ss(sc, sf));
    else
      _mm_store_ss(out + b, _mm_fmadd_ss(sc, sf, _mm_load_ss(out + b)));
  }
}

// Cold i8-activation fallback for tile_batch_avx2 when quant_batch_u8_act == 0.
__attribute__((noinline, target("avx2,fma,f16c"))) static void
q6k_avx2_1row_i8_fallback(const uint8_t *p, const int8_t (*qs_row)[256],
                          const int16_t (*bs_row)[16], const float *d_row,
                          unsigned b_start, unsigned b_end, int first_bi,
                          float *out) {
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  unsigned n = b_end - b_start;
  int32_t acc_i[32] __attribute__((aligned(32)));
  {
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    __m128i scm;
    q6k_avx2_unpack_half(p + 0, p + 128, m4, m30, &u1, &u2, &u3, &u4);
    q6k_avx2_expand_half_scales((const int8_t *)(p + 192), &sc01, &sc23, &sc45,
                                &sc67, &scm);
    for (unsigned k = 0; k < n; k++) {
      unsigned b = b_start + k;
      const int8_t *qsb = qs_row[b];
      __m128i s4 = q6k_avx2_half_x4(
          u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
          _mm256_load_si256((const __m256i *)(qsb + 0)),
          _mm256_load_si256((const __m256i *)(qsb + 32)),
          _mm256_load_si256((const __m256i *)(qsb + 64)),
          _mm256_load_si256((const __m256i *)(qsb + 96)),
          _mm_loadu_si128((const __m128i *)(bs_row[b] + 0)));
      acc_i[k] = hsum4_lane_epi32_lo(s4);
    }
  }
  {
    __m256i u1, u2, u3, u4, sc01, sc23, sc45, sc67;
    __m128i scm;
    q6k_avx2_unpack_half(p + 64, p + 160, m4, m30, &u1, &u2, &u3, &u4);
    q6k_avx2_expand_half_scales((const int8_t *)(p + 200), &sc01, &sc23, &sc45,
                                &sc67, &scm);
    for (unsigned k = 0; k < n; k++) {
      unsigned b = b_start + k;
      const int8_t *qsb = qs_row[b];
      __m128i s4 = q6k_avx2_half_x4(
          u1, u2, u3, u4, sc01, sc23, sc45, sc67, scm,
          _mm256_load_si256((const __m256i *)(qsb + 128)),
          _mm256_load_si256((const __m256i *)(qsb + 160)),
          _mm256_load_si256((const __m256i *)(qsb + 192)),
          _mm256_load_si256((const __m256i *)(qsb + 224)),
          _mm_loadu_si128((const __m128i *)(bs_row[b] + 8)));
      acc_i[k] += hsum4_lane_epi32_lo(s4);
    }
  }
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  float dw = f16_to_f32_f16c(db);
  __m128 dw4 = _mm_set1_ps(dw);
  unsigned k = 0;
  for (; k + 3u < n; k += 4u) {
    unsigned b = b_start + k;
    __m128 scale = _mm_mul_ps(dw4, _mm_loadu_ps(d_row + b));
    __m128 sumf = _mm_cvtepi32_ps(_mm_load_si128((const __m128i *)(acc_i + k)));
    if (first_bi)
      _mm_storeu_ps(out + b, _mm_mul_ps(scale, sumf));
    else
      _mm_storeu_ps(out + b,
                    _mm_fmadd_ps(scale, sumf, _mm_loadu_ps(out + b)));
  }
  for (; k < n; k++) {
    unsigned b = b_start + k;
    __m128 sc = _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(d_row[b]));
    __m128 sf = _mm_cvtsi32_ss(_mm_setzero_ps(), acc_i[k]);
    if (first_bi)
      _mm_store_ss(out + b, _mm_mul_ss(sc, sf));
    else
      _mm_store_ss(out + b, _mm_fmadd_ss(sc, sf, _mm_load_ss(out + b)));
  }
}

// Cold 1-row u8 tail for odd n_rows in tile_batch_avx2 (never taken for
// even n_rows = 8; avoids duplicating 1-row code inside 2-row tile kernels).
__attribute__((noinline, target("avx2,fma,f16c"))) static void
q6k_avx2_1row_u8_tail(const uint8_t *__restrict__ p,
                      const int8_t (*__restrict__ qs_row)[256],
                      const float *__restrict__ d_row, unsigned b_start,
                      unsigned b_end, int first_bi, float *__restrict__ out) {
  if (first_bi)
    q6k_avx2_1row_u8_impl(p, qs_row, d_row, b_start, b_end, 1, out);
  else
    q6k_avx2_1row_u8_impl(p, qs_row, d_row, b_start, b_end, 0, out);
}

// Always-inline register-resident acc[2][4] 2-row u8-activation AVX2 Q6_K strip
// kernel (b_end - b_start <= 80): 0-ULP bit-exact with q6k_avx2_1row_u8_impl.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q6k_avx2_2rows_u8_impl(const uint8_t *__restrict__ p0,
                       const uint8_t *__restrict__ p1,
                       const int8_t (*__restrict__ qs_row)[256],
                       const float *__restrict__ d_row, unsigned b_start,
                       unsigned b_end, int first_bi, float *__restrict__ out0,
                       float *__restrict__ out1) {
  unsigned n = b_end - b_start;
  const int8_t *qs_base = qs_row[b_start];
  if (__builtin_expect(n <= 4u, 0)) {
    q6k_avx2_1row_u8_short_impl(p0, qs_base, d_row + b_start, n, first_bi,
                                out0 + b_start);
    q6k_avx2_1row_u8_short_impl(p1, qs_base, d_row + b_start, n, first_bi,
                                out1 + b_start);
    return;
  }
  Q6kAvx2PairBlk blk;
  int32_t B_sum0, B_sum1;
  q6k_avx2_unpack_2rows_to_blk(p0, p1, &blk, &B_sum0, &B_sum1);
  int32_t B0 = B_sum0 * -128;
  int32_t B1 = B_sum1 * -128;
  uint16_t db0, db1;
  __builtin_memcpy(&db0, p0 + 208, sizeof(db0));
  __builtin_memcpy(&db1, p1 + 208, sizeof(db1));
  float dw_pair[2] = {f16_to_f32_f16c(db0), f16_to_f32_f16c(db1)};
  __asm__ volatile("" : "+r"(B0), "+r"(B1));
  q6k_avx2_2rows_u8_blk_acc4(&blk, dw_pair, B0, B1, qs_base, d_row + b_start, n,
                             first_bi, out0 + b_start, out1 + b_start);
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_tile_batch_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned n_rows, unsigned width, unsigned batch_n,
                         float (*__restrict__ out_tile)[AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (__builtin_expect(quant_batch_u8_act, 1)) {
    unsigned b_step = (batch_n <= 80u) ? batch_n : 64u;
    const size_t rb2 = row_bytes * 2u;
    if (nb > 0u) {
      const int8_t (*qs_row)[256] = act_q8_k_qs[0];
      const float *d_row = act_q8_k_batch_d[0];
#pragma clang loop unroll(disable)
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
        unsigned rr = 0;
#pragma clang loop unroll(disable)
        for (; rr + 1u < n_rows; rr += 2u) {
          const uint8_t *p0 = base + (size_t)rr * row_bytes;
          const uint8_t *p1 = p0 + row_bytes;
          if (b0 == 0u) {
            if (rr + 3u < n_rows) {
              prefetch_q6k_block_l2(p0 + rb2);
              prefetch_q6k_block_l2(p1 + rb2);
            } else if (1u < nb) {
              prefetch_q6k_block_l2(base + 210u);
              prefetch_q6k_block_l2(base + row_bytes + 210u);
            }
          }
          q6k_avx2_2rows_u8_impl(p0, p1, qs_row, d_row, b0, b_end, 1,
                                 out_tile[rr], out_tile[rr + 1u]);
        }
        if (__builtin_expect(rr < n_rows, 0)) {
          q6k_avx2_1row_u8_tail(base + (size_t)rr * row_bytes, qs_row, d_row,
                                b0, b_end, 1, out_tile[rr]);
        }
      }
    }
#pragma clang loop unroll(disable)
    for (unsigned bi = 1u; bi < nb; bi++) {
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const float *d_row = act_q8_k_batch_d[bi];
      size_t boff = (size_t)bi * 210u;
#pragma clang loop unroll(disable)
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
        unsigned rr = 0;
#pragma clang loop unroll(disable)
        for (; rr + 1u < n_rows; rr += 2u) {
          const uint8_t *p0 = base + (size_t)rr * row_bytes + boff;
          const uint8_t *p1 = p0 + row_bytes;
          if (b0 == 0u) {
            if (rr + 3u < n_rows) {
              prefetch_q6k_block_l2(p0 + rb2);
              prefetch_q6k_block_l2(p1 + rb2);
            } else if (bi + 1u < nb) {
              prefetch_q6k_block_l2(base + boff + 210u);
              prefetch_q6k_block_l2(base + row_bytes + boff + 210u);
            }
          }
          q6k_avx2_2rows_u8_impl(p0, p1, qs_row, d_row, b0, b_end, 0,
                                 out_tile[rr], out_tile[rr + 1u]);
        }
        if (__builtin_expect(rr < n_rows, 0)) {
          q6k_avx2_1row_u8_tail(base + (size_t)rr * row_bytes + boff, qs_row,
                                d_row, b0, b_end, 0, out_tile[rr]);
        }
      }
    }
    return;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    int first_bi = (bi == 0u);
    for (unsigned b0 = 0; b0 < batch_n; b0 += 32u) {
      unsigned b_end = b0 + 32u;
      if (b_end > batch_n)
        b_end = batch_n;
#pragma clang loop unroll(disable)
      for (unsigned rr = 0; rr < n_rows; rr++) {
        const uint8_t *p = base + (size_t)rr * row_bytes + boff;
        if (b0 == 0u) {
          if (rr + 2u < n_rows)
            prefetch_q6k_block_l2(p + row_bytes * 2u);
          else if (bi + 1u < nb)
            prefetch_q6k_block_l2(base + (size_t)(rr & 1u) * row_bytes + boff +
                                  210u);
        }
        q6k_avx2_1row_i8_fallback(p, qs_row, bs_row, d_row, b0, b_end, first_bi,
                                  out_tile[rr]);
      }
    }
  }
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_swiglu_tile_batch_avx2(
    const uint8_t *__restrict__ bg, size_t rbg,
    const uint8_t *__restrict__ bu, size_t rbu, unsigned n_rows, unsigned width,
    unsigned batch_n, float (*__restrict__ g_tile)[AIAH_PREFILL_BATCH],
    float (*__restrict__ u_tile)[AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (__builtin_expect(quant_batch_u8_act, 1)) {
    unsigned b_step = (batch_n <= 80u) ? batch_n : 64u;
    if (nb > 0u) {
      const int8_t (*qs_row)[256] = act_q8_k_qs[0];
      const float *d_row = act_q8_k_batch_d[0];
      const uint8_t *mbase[2] = {bg, bu};
      const size_t mrb[2] = {rbg, rbu};
      float (*mtile[2])[AIAH_PREFILL_BATCH] = {g_tile, u_tile};
#pragma clang loop unroll(disable)
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
#pragma clang loop unroll(disable)
        for (unsigned gu = 0u; gu < 2u; gu++) {
          const uint8_t *mb = mbase[gu];
          const size_t rb = mrb[gu];
          const size_t rb2 = rb * 2u;
          float (*tile)[AIAH_PREFILL_BATCH] = mtile[gu];
          unsigned rr = 0;
#pragma clang loop unroll(disable)
          for (; rr + 1u < n_rows; rr += 2u) {
            const uint8_t *p0 = mb + (size_t)rr * rb;
            const uint8_t *p1 = p0 + rb;
            if (b0 == 0u) {
              if (rr + 3u < n_rows) {
                prefetch_q6k_block_l2(p0 + rb2);
                prefetch_q6k_block_l2(p1 + rb2);
              } else if (gu == 0u) {
                prefetch_q6k_block_l2(bu);
                prefetch_q6k_block_l2(bu + rbu);
              } else if (1u < nb) {
                prefetch_q6k_block_l2(bg + 210u);
                prefetch_q6k_block_l2(bg + rbg + 210u);
              }
            }
            q6k_avx2_2rows_u8_impl(p0, p1, qs_row, d_row, b0, b_end, 1,
                                   tile[rr], tile[rr + 1u]);
          }
          if (__builtin_expect(rr < n_rows, 0)) {
            q6k_avx2_1row_u8_tail(mb + (size_t)rr * rb, qs_row, d_row, b0,
                                  b_end, 1, tile[rr]);
          }
        }
      }
    }
#pragma clang loop unroll(disable)
    for (unsigned bi = 1u; bi < nb; bi++) {
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const float *d_row = act_q8_k_batch_d[bi];
      size_t boff = (size_t)bi * 210u;
      const uint8_t *mbase[2] = {bg + boff, bu + boff};
      const size_t mrb[2] = {rbg, rbu};
      float (*mtile[2])[AIAH_PREFILL_BATCH] = {g_tile, u_tile};
#pragma clang loop unroll(disable)
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
#pragma clang loop unroll(disable)
        for (unsigned gu = 0u; gu < 2u; gu++) {
          const uint8_t *mb = mbase[gu];
          const size_t rb = mrb[gu];
          const size_t rb2 = rb * 2u;
          float (*tile)[AIAH_PREFILL_BATCH] = mtile[gu];
          unsigned rr = 0;
#pragma clang loop unroll(disable)
          for (; rr + 1u < n_rows; rr += 2u) {
            const uint8_t *p0 = mb + (size_t)rr * rb;
            const uint8_t *p1 = p0 + rb;
            if (b0 == 0u) {
              if (rr + 3u < n_rows) {
                prefetch_q6k_block_l2(p0 + rb2);
                prefetch_q6k_block_l2(p1 + rb2);
              } else if (gu == 0u) {
                prefetch_q6k_block_l2(bu + boff);
                prefetch_q6k_block_l2(bu + rbu + boff);
              } else if (bi + 1u < nb) {
                prefetch_q6k_block_l2(bg + boff + 210u);
                prefetch_q6k_block_l2(bg + rbg + boff + 210u);
              }
            }
            q6k_avx2_2rows_u8_impl(p0, p1, qs_row, d_row, b0, b_end, 0,
                                   tile[rr], tile[rr + 1u]);
          }
          if (__builtin_expect(rr < n_rows, 0)) {
            q6k_avx2_1row_u8_tail(mb + (size_t)rr * rb, qs_row, d_row, b0,
                                  b_end, 0, tile[rr]);
          }
        }
      }
    }
    return;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    int first_bi = (bi == 0u);
    for (unsigned b0 = 0; b0 < batch_n; b0 += 32u) {
      unsigned b_end = b0 + 32u;
      if (b_end > batch_n)
        b_end = batch_n;
#pragma clang loop unroll(disable)
      for (unsigned rr = 0; rr < n_rows; rr++) {
        const uint8_t *pg = bg + (size_t)rr * rbg + boff;
        const uint8_t *pu = bu + (size_t)rr * rbu + boff;
        if (b0 == 0u) {
          if (rr + 1u < n_rows) {
            prefetch_q6k_block_l2(pg + rbg);
            prefetch_q6k_block_l2(pu + rbu);
          } else if (bi + 1u < nb) {
            prefetch_q6k_block_l2(bg + boff + 210u);
            prefetch_q6k_block_l2(bu + boff + 210u);
          }
        }
        q6k_avx2_1row_i8_fallback(pg, qs_row, bs_row, d_row, b0, b_end,
                                  first_bi, g_tile[rr]);
        q6k_avx2_1row_i8_fallback(pu, qs_row, bs_row, d_row, b0, b_end,
                                  first_bi, u_tile[rr]);
      }
    }
  }
}

#undef Q6K_AVX2_U8_4TOK_REDUCE
#undef Q6K_AVX2_U8_1TOK_REDUCE

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q6_k_batch_avx2(const uint8_t *__restrict__ p, unsigned width,
                    unsigned batch_n, float *__restrict__ out_vals) {
  unsigned nb = width / 256u;
  if (__builtin_expect(quant_batch_u8_act, 1)) {
    unsigned b_step = (batch_n <= 80u) ? batch_n : 64u;
    if (nb > 0u) {
      prefetch_q6k_block_l2(p + 210 * 3);
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
        q6k_avx2_1row_u8_impl(p, act_q8_k_qs[0], act_q8_k_batch_d[0], b0, b_end,
                              1, out_vals);
      }
      p += 210;
    }
    for (unsigned bi = 1u; bi < nb; bi++) {
      prefetch_q6k_block_l2(p + 210 * 3);
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
        q6k_avx2_1row_u8_impl(p, act_q8_k_qs[bi], act_q8_k_batch_d[bi], b0,
                              b_end, 0, out_vals);
      }
      p += 210;
    }
    return;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p + 210 * 3);
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    int first_bi = (bi == 0u);
    for (unsigned b0 = 0; b0 < batch_n; b0 += 32u) {
      unsigned b_end = b0 + 32u;
      if (b_end > batch_n)
        b_end = batch_n;
      q6k_avx2_1row_i8_fallback(p, qs_row, bs_row, d_row, b0, b_end, first_bi,
                                out_vals);
    }
    p += 210;
  }
}

// Single-row single-slot AVX2+FMA+F16C Q6_K dot for B3 draft/shortlist probe
// (0-ULP exact FMA parity with dot_q6_k_4rows_spec_avx2 / tile_batch_avx2).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API float
dot_q6_k_batch_slot_avx2(const uint8_t *__restrict__ p, unsigned width,
                         unsigned slot) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i m30 = _mm256_set1_epi8(0x30);
  __m128 tot = _mm_setzero_ps();
  if (__builtin_expect(quant_batch_u8_act, 1)) {
    for (unsigned bi = 0; bi < nb; bi++) {
      prefetch_q6k_block_l2(p + 210 * 3);
      __m128i s4 = q6k_avx2_row_full_u8_1tok(p, m4, m30, act_q8_k_qs[bi][slot]);
      int32_t s = hsum4_lane_epi32_lo(s4);
      uint16_t d_bits;
      __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
      float dw = f16_to_f32_f16c(d_bits);
      __m128 sc =
          _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(act_q8_k_batch_d[bi][slot]));
      tot = _mm_fmadd_ss(sc, _mm_cvtsi32_ss(_mm_setzero_ps(), s), tot);
      p += 210;
    }
    return _mm_cvtss_f32(tot);
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p + 210 * 3);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = f16_to_f32_f16c(d_bits);
    const int8_t *qsb = act_q8_k_qs[bi][slot];
    const int16_t *bsb = act_q8_k_bsums[bi][slot];
    __m128i s4 = q6k_avx2_row_full_lowreg(p, m4, m30, qsb, bsb);
    int32_t s = hsum4_lane_epi32_lo(s4);
    __m128 sc =
        _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(act_q8_k_batch_d[bi][slot]));
    tot = _mm_fmadd_ss(sc, _mm_cvtsi32_ss(_mm_setzero_ps(), s), tot);
    p += 210;
  }
  return _mm_cvtss_f32(tot);
}
#endif
#else
extern float dot_q6_k_avx2_bx(const uint8_t *p, const BlockQ8K *bx_arr,
                              unsigned width);
extern void dot_q6_k_4rows_avx2(const uint8_t *__restrict__ base,
                                size_t row_bytes, unsigned width,
                                const uint8_t *next_p0, size_t next_row_bytes,
                                float out4[4]);
extern void dot_q6_k_4rows_strided_avx2_bx(const uint8_t *__restrict__ base,
                                           size_t row_bytes, unsigned width,
                                           const uint8_t *next_p0,
                                           size_t next_row_bytes, float out4[4],
                                           const BlockQ8K *bx);
extern void dot_q6_k_tile4_1tok_avx2(const Q6kTile4Blk *__restrict__ blk,
                                     unsigned width,
                                     const Q6kTile4Blk *next_blk,
                                     float out4[4]);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q6_k_4rows_slot0_u8_avx2(const uint8_t *__restrict__ base,
                                         size_t row_bytes, unsigned width,
                                         const uint8_t *next_p0,
                                         size_t next_row_bytes, float out4[4]);
extern void dot_q6_k_4rows_spec_strided_avx2(const uint8_t *__restrict__ base,
                                             size_t row_bytes, unsigned width,
                                             unsigned batch_n,
                                             const uint8_t *next_p0,
                                             size_t next_row_bytes,
                                             float *__restrict__ out_base,
                                             size_t out_stride);
extern void dot_q6_k_4rows_spec_avx2(const uint8_t *__restrict__ base,
                                     size_t row_bytes, unsigned width,
                                     unsigned batch_n, const uint8_t *next_p0,
                                     size_t next_row_bytes,
                                     float (*__restrict__ out_bx4)[4]);
extern void dot_q6_k_4rows_spec_indexed_strided_avx2(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *__restrict__ active_idx, unsigned active_n,
    const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride);
extern void dot_q6_k_tile4_spec_strided_avx2(const Q6kTile4Blk *__restrict__ blk,
                                             unsigned width, unsigned batch_n,
                                             const Q6kTile4Blk *next_blk,
                                             float *__restrict__ out_base,
                                             size_t out_stride);
extern void dot_q6_k_tile_batch_avx2(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned n_rows,
    unsigned width, unsigned batch_n,
    float (*__restrict__ tile)[AIAH_PREFILL_BATCH]);
extern void dot_q6_k_swiglu_tile_batch_avx2(
    const uint8_t *__restrict__ bg, size_t rbg, const uint8_t *__restrict__ bu,
    size_t rbu, unsigned n_rows, unsigned width, unsigned batch_n,
    float (*__restrict__ g_tile)[AIAH_PREFILL_BATCH],
    float (*__restrict__ u_tile)[AIAH_PREFILL_BATCH]);
extern void dot_q6_k_batch_avx2(const uint8_t *__restrict__ p, unsigned width,
                                unsigned batch_n, float *__restrict__ out_vals);
extern float dot_q6_k_batch_slot_avx2(const uint8_t *__restrict__ p,
                                      unsigned width, unsigned slot);
#endif
#endif // AIAH_DEF_AVX2

#if AIAH_MULTI_TU && AIAH_ENABLE_Q6_K && AIAH_ENABLE_BATCH_PREFILL
extern void dot_q6_k_tile_batch_amx_int8(const uint8_t *__restrict__ base,
                                         size_t row_bytes, unsigned n_rows,
                                         unsigned width, unsigned batch_n,
                                         float out_tile[][AIAH_PREFILL_BATCH]);
extern void dot_q6_k_tile4_batch_amx_int8(
    const Q6kTile4Blk *__restrict__ base_blk, unsigned n_rows, unsigned width,
    unsigned batch_n, float out_tile[][AIAH_PREFILL_BATCH]);
#endif

// ---------------------------------------------------------------------------
// AVX-512 VNNI Q6_K: vpermw + vpackssdw + vpmaddwd (zero vpmulld, 1x unpack)
// ---------------------------------------------------------------------------
#if AIAH_DEF_AVX512
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q6k_vnni_unpack_half(const uint8_t *ql, const uint8_t *qh, __m512i m4,
                     __m512i m30, __m512i *u12, __m512i *u34) {
  const __m512i qlv = _mm512_loadu_si512((const void *)ql);
  // AVX-512 V2 Port-5-free unpack: vbroadcasti64x4 (0 P5) + vpsllvw/vpsrlvw
  // with [4x16, 2x16] and [0x16, 2x16] shift vectors (-16 P5, -8 P0 / 4 rows).
  const __m512i qh512 =
      _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)qh));
  const __m512i sh_lo = _mm512_setr_epi32(
      0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004,
      0x00040004, 0x00040004, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002);
  const __m512i sh_hi = _mm512_setr_epi32(
      0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
      0x00000000, 0x00000000, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002);
  __m512i qh_lo = _mm512_sllv_epi16(qh512, sh_lo);
  __m512i qh_hi = _mm512_srlv_epi16(qh512, sh_hi);
  *u12 = _mm512_or_si512(_mm512_and_si512(qlv, m4),
                         _mm512_and_si512(qh_lo, m30));
  *u34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
                         _mm512_and_si512(qh_hi, m30));
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dequant_row_q6_k_avx512(const uint8_t *__restrict__ p,
                        float *__restrict__ out, unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi8(32);
  for (unsigned bi = 0u; bi < nb; bi++) {
    const int8_t *sc = (const int8_t *)(p + 192);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = f16_to_f32_f16c(d_bits);
    float *y = out + (size_t)bi * 256u;
    for (unsigned half = 0u; half < 2u; half++) {
      __m512i u12, u34;
      q6k_vnni_unpack_half(p + half * 64u, p + 128u + half * 32u, m4, m30,
                           &u12, &u34);
      __m512i w12 = _mm512_sub_epi8(u12, c32);
      __m512i w34 = _mm512_sub_epi8(u34, c32);
      const int8_t *sch = sc + half * 8u;
      float *yh = y + half * 128u;
      __m512 q0 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_castsi512_si128(w12)));
      __m512 q1 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w12, 1)));
      __m512 q2 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w12, 2)));
      __m512 q3 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w12, 3)));
      _mm512_storeu_ps(yh + 0u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[0]), q0));
      _mm512_storeu_ps(yh + 16u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[1]), q1));
      _mm512_storeu_ps(yh + 32u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[2]), q2));
      _mm512_storeu_ps(yh + 48u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[3]), q3));
      __m512 q4 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_castsi512_si128(w34)));
      __m512 q5 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w34, 1)));
      __m512 q6 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w34, 2)));
      __m512 q7 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w34, 3)));
      _mm512_storeu_ps(yh + 64u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[4]), q4));
      _mm512_storeu_ps(yh + 80u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[5]), q5));
      _mm512_storeu_ps(yh + 96u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[6]), q6));
      _mm512_storeu_ps(yh + 112u,
                       _mm512_mul_ps(_mm512_set1_ps(d * (float)sch[7]), q7));
    }
    p += 210;
  }
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q6k_vnni_expand_scales(const int8_t *sc, __m512i *sq01, __m512i *sq23,
                       __m256i *sc16) {
  __m128i raw = _mm_loadu_si128((const __m128i *)sc);
  *sc16 = _mm256_cvtepi8_epi16(raw);
  // AVX-512 V2 scale expansion: vbroadcasti32x4 (0 P5) + vpshufb (1 P5) +
  // vpsraw $8 (1 P0) replaces 2.0-P5 vpermw, saving -8 P5 per 4 rows.
  // Matches in-lane _mm512_packs_epi32(d12, d34) layout:
  // lane L has [d12[4L..4L+3], d34[4L..4L+3]] -> scales [sc[L]x4, sc[4+L]x4].
  __m512i raw512 = _mm512_broadcast_i32x4(raw);
  const __m512i shuf01 = _mm512_setr_epi32(
      0x00800080, 0x00800080, 0x04800480, 0x04800480, 0x01800180, 0x01800180,
      0x05800580, 0x05800580, 0x02800280, 0x02800280, 0x06800680, 0x06800680,
      0x03800380, 0x03800380, 0x07800780, 0x07800780);
  const __m512i shuf23 = _mm512_setr_epi32(
      0x08800880, 0x08800880, 0x0c800c80, 0x0c800c80, 0x09800980, 0x09800980,
      0x0d800d80, 0x0d800d80, 0x0a800a80, 0x0a800a80, 0x0e800e80, 0x0e800e80,
      0x0b800b80, 0x0b800b80, 0x0f800f80, 0x0f800f80);
  *sq01 = _mm512_srai_epi16(_mm512_shuffle_epi8(raw512, shuf01), 8);
  *sq23 = _mm512_srai_epi16(_mm512_shuffle_epi8(raw512, shuf23), 8);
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
  acc = _mm512_dpwssd_epi32(
      acc,
      _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u12_1, qx2),
                         _mm512_dpbusd_epi32(zero, u34_1, qx3)),
      sq23);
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

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API float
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

// Shared always-inline body for 4-row AVX-512 VNNI Q6_K single-token microkernels.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
dot_q6_k_4rows_strided_avx512_vnni_impl(const uint8_t *__restrict__ base,
                                        size_t row_bytes, unsigned width,
                                        const uint8_t *next_p0,
                                        size_t next_row_bytes, float out4[4],
                                        const BlockQ8K *__restrict__ bx_arr) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const BlockQ8K *bx = &bx_arr[bi];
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
  _mm_storeu_ps(out4, totals);
}

// Zero-spill 6-register-ABI 4-row AVX-512 VNNI Q6_K single-token microkernel.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_strided_avx512_vnni(const uint8_t *__restrict__ base,
                                   size_t row_bytes, unsigned width,
                                   const uint8_t *next_p0,
                                   size_t next_row_bytes, float out4[4]) {
  dot_q6_k_4rows_strided_avx512_vnni_impl(base, row_bytes, width, next_p0,
                                          next_row_bytes, out4, act_q8_k);
}

// B2 MoE expert-parallel 4-row AVX-512 VNNI Q6_K microkernel reading a per-tid
// BlockQ8K activation buffer (0-ULP identical to dot_q6_k_4rows_strided_avx512_vnni).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_strided_avx512_vnni_bx(const uint8_t *__restrict__ base,
                                      size_t row_bytes, unsigned width,
                                      const uint8_t *next_p0,
                                      size_t next_row_bytes, float out4[4],
                                      const BlockQ8K *bx) {
  dot_q6_k_4rows_strided_avx512_vnni_impl(base, row_bytes, width, next_p0,
                                          next_row_bytes, out4, bx);
}

// Single-stream 4-row AVX-512 VNNI Q6K_TILE4 1-token microkernel reading
// act_q8_k (exact 840 B = 0x348 stride, 1x vcvtph2ps, 0-ULP bit-exact with
// dot_q6_k_4rows_strided_avx512_vnni).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_tile4_1tok_avx512_vnni(const Q6kTile4Blk *__restrict__ blk,
                                unsigned width, const Q6kTile4Blk *next_blk,
                                float out4[4]) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    if (bi + 2u < nb) {
      prefetch_q6k_tile4_l2(blk + 2);
    } else if (next_blk && bi + 2u - nb < nb) {
      prefetch_q6k_tile4_l2(next_blk + (bi + 2u - nb));
    }
    const BlockQ8K *bx = &act_q8_k[bi];
    __m128 bxd4 = _mm_set1_ps(bx->d);
    __m512i qx0 = _mm512_load_si512((const void *)(bx->qs + 0));
    __m512i qx1 = _mm512_load_si512((const void *)(bx->qs + 64));
    __m512i qx2 = _mm512_load_si512((const void *)(bx->qs + 128));
    __m512i qx3 = _mm512_load_si512((const void *)(bx->qs + 192));
    __m256i bs16 = _mm256_load_si256((const __m256i *)bx->bsums);
    __m128 dw4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));

#define Q6K_T4_VNNI_1TOK_ROW(rr_, out_x4_)                                     \
  do {                                                                         \
    __m512i sq01_, sq23_, u12_0_, u34_0_, u12_1_, u34_1_;                      \
    __m256i sc16_;                                                             \
    q6k_vnni_expand_scales(blk->scales[(rr_)], &sq01_, &sq23_, &sc16_);        \
    q6k_vnni_unpack_half(blk->ql[(rr_)] + 0, blk->qh[(rr_)] + 0, m4, m30,      \
                         &u12_0_, &u34_0_);                                    \
    q6k_vnni_unpack_half(blk->ql[(rr_)] + 64, blk->qh[(rr_)] + 32, m4, m30,    \
                         &u12_1_, &u34_1_);                                    \
    (out_x4_) = q6k_vnni_block_x4_loaded(u12_0_, u34_0_, u12_1_, u34_1_,       \
                                         sq01_, sq23_, sc16_, qx0, qx1, qx2,   \
                                         qx3, bs16);                           \
  } while (0)

    __m128i x0, x1, x2, x3;
    Q6K_T4_VNNI_1TOK_ROW(0u, x0);
    Q6K_T4_VNNI_1TOK_ROW(1u, x1);
    Q6K_T4_VNNI_1TOK_ROW(2u, x2);
    Q6K_T4_VNNI_1TOK_ROW(3u, x3);
#undef Q6K_T4_VNNI_1TOK_ROW

    __m128i sums4 = hsum4x4_epi32(x0, x1, x2, x3);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sums4), totals);
  }
  _mm_storeu_ps(out4, totals);
}

#if AIAH_ENABLE_BATCH_PREFILL

// Quad-interleaved [z0,z1,z2,z3] Q6_K block unpack for 5-VNNI-uop u8 dot:
// Unpacks signed weights w = u - 32 in [-32, 31], transposes into quad-major
// [wz0..wz3] via 8 single-cycle in-lane vpunpck, precomputes exact per-dword
// bias neg_bw01 = -128*sum(w_q0+w_q1) and neg_bw23 = -128*sum(w_q2+w_q3), and
// packs all 16 sub-block scales into ONE ZMM sq_all matching vpackssdw order.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q6k_vnni_unpack_quad_u8(const uint8_t *__restrict__ p, __m512i *wz0,
                        __m512i *wz1, __m512i *wz2, __m512i *wz3,
                        __m512i *neg_bw01, __m512i *neg_bw23, __m512i *sq_all,
                        float *dw_out) {
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi8(32);
  const __m512i zero = _mm512_setzero_si512();
  static const int32_t vnni_u8_tbl[32] __attribute__((aligned(64))) = {
      0x04800080, 0x0c800880, 0x04800080, 0x0c800880, 0x05800180, 0x0d800980,
      0x05800180, 0x0d800980, 0x06800280, 0x0e800a80, 0x06800280, 0x0e800a80,
      0x07800380, 0x0f800b80, 0x07800380, 0x0f800b80,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u};
  const int32_t *tbl_p = vnni_u8_tbl;
  __asm__ volatile("" : "+r"(tbl_p));
  __m512i u0, u1, u2, u3;
  q6k_vnni_unpack_half(p + 0, p + 128, m4, m30, &u0, &u1);
  q6k_vnni_unpack_half(p + 64, p + 160, m4, m30, &u2, &u3);
  __m512i w0 = _mm512_sub_epi8(u0, c32);
  __m512i w1 = _mm512_sub_epi8(u1, c32);
  __m512i w2 = _mm512_sub_epi8(u2, c32);
  __m512i w3 = _mm512_sub_epi8(u3, c32);
  __m512i t0 = _mm512_unpacklo_epi32(w0, w1);
  __m512i t1 = _mm512_unpackhi_epi32(w0, w1);
  __m512i t2 = _mm512_unpacklo_epi32(w2, w3);
  __m512i t3 = _mm512_unpackhi_epi32(w2, w3);
  __m512i z0 = _mm512_unpacklo_epi64(t0, t2);
  __m512i z1 = _mm512_unpackhi_epi64(t0, t2);
  __m512i z2 = _mm512_unpacklo_epi64(t1, t3);
  __m512i z3 = _mm512_unpackhi_epi64(t1, t3);
  *wz0 = z0;
  *wz1 = z1;
  *wz2 = z2;
  *wz3 = z3;
  // A1 vpaddb + vpsubb 4->2 unpack: each w is in [-32, 31], so s01/s23 lie in
  // [-64, 62] and -s01/-s23 lie in [-62, 64] (0 int8 overflow), cutting 1 cyc
  // off critical path vs post-vpdpbusd vpsubd while keeping vmovdqa64 in dot.
  __m512i c128 = _mm512_load_si512((const void *)(tbl_p + 16));
  __m512i s01 = _mm512_add_epi8(z0, z1);
  __m512i s23 = _mm512_add_epi8(z2, z3);
  *neg_bw01 = _mm512_dpbusd_epi32(zero, c128, _mm512_sub_epi8(zero, s01));
  *neg_bw23 = _mm512_dpbusd_epi32(zero, c128, _mm512_sub_epi8(zero, s23));
  // AVX-512 V2 scale expansion: vbroadcasti32x4 (0 P5) + vpshufb [mem] (1 P5)
  // + vpsraw $8 (1 P0); memory-operand vpshufb frees ZMMs across hot loops.
  __m512i raw512 =
      _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(p + 192)));
  *sq_all = _mm512_srai_epi16(
      _mm512_shuffle_epi8(raw512, _mm512_load_si512((const void *)tbl_p)), 8);
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  *dw_out = f16_to_f32_f16c(db);
}

#if AIAH_ENABLE_AVX512_DUAL_FMA
// B2 Intel Port-5 FMA 0x4B400000 magic-bias Q6_K unpack:
// s0123 = (z0+z1)+(z2+z3) lies strictly in [-128, 124] (0 int8 overflow),
// computing nb_magic = 0x4B400000 - 128*sum(w) in ONE vpdpbusd.
// sc_f = (float)sc[sb_map[l]] and neg_magic_sc = -12582912.0f * sc_f are BOTH
// 100% exact in IEEE-754 float32 (<= 10 mantissa bits), so the Port-5 FMA
// fmadd(sc_f, cast_ps(acc), neg_magic_sc) yields 0-ULP exact (float)(sc*dot).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static inline void
q6k_vnni_unpack_quad_u8_f5(const uint8_t *__restrict__ p, __m512i *wz0,
                           __m512i *wz1, __m512i *wz2, __m512i *wz3,
                           __m512i *nb_magic, __m512 *sc_f_out,
                           __m512 *neg_magic_sc_out, float *dw_out) {
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i c32 = _mm512_set1_epi8(32);
  const __m512i c128 = _mm512_set1_epi8((char)0x80);
  const __m512i zero = _mm512_setzero_si512();
  __m512i u0, u1, u2, u3;
  q6k_vnni_unpack_half(p + 0, p + 128, m4, m30, &u0, &u1);
  q6k_vnni_unpack_half(p + 64, p + 160, m4, m30, &u2, &u3);
  __m512i w0 = _mm512_sub_epi8(u0, c32);
  __m512i w1 = _mm512_sub_epi8(u1, c32);
  __m512i w2 = _mm512_sub_epi8(u2, c32);
  __m512i w3 = _mm512_sub_epi8(u3, c32);
  __m512i t0 = _mm512_unpacklo_epi32(w0, w1);
  __m512i t1 = _mm512_unpackhi_epi32(w0, w1);
  __m512i t2 = _mm512_unpacklo_epi32(w2, w3);
  __m512i t3 = _mm512_unpackhi_epi32(w2, w3);
  __m512i z0 = _mm512_unpacklo_epi64(t0, t2);
  __m512i z1 = _mm512_unpackhi_epi64(t0, t2);
  __m512i z2 = _mm512_unpacklo_epi64(t1, t3);
  __m512i z3 = _mm512_unpackhi_epi64(t1, t3);
  *wz0 = z0;
  *wz1 = z1;
  *wz2 = z2;
  *wz3 = z3;
  __m512i s0123 =
      _mm512_add_epi8(_mm512_add_epi8(z0, z1), _mm512_add_epi8(z2, z3));
  __m512i sum_w128 = _mm512_dpbusd_epi32(zero, c128, s0123);
  *nb_magic = _mm512_sub_epi32(_mm512_set1_epi32(0x4B400000), sum_w128);
  __m128i raw = _mm_loadu_si128((const __m128i *)(p + 192));
  const __m128i shuf_sb =
      _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  __m512 sc_f =
      _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(raw, shuf_sb)));
  *sc_f_out = sc_f;
  *neg_magic_sc_out = _mm512_mul_ps(_mm512_set1_ps(-12582912.0f), sc_f);
  uint16_t db;
  __builtin_memcpy(&db, p + 208, sizeof(db));
  *dw_out = f16_to_f32_f16c(db);
}

// Single-block B2 dot: 4x Port-0 vpdpbusd + 1x Port-5 vfmadd231ps returning
// 16 exact float32 sub-block products (float)(sc[sb] * dot_sb) with 0 ULP error.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,fma"))) static inline __m512
q6k_quad_u8_f5_dot_block(__m512i wz0, __m512i wz1, __m512i wz2, __m512i wz3,
                         __m512i nb_magic, __m512 sc_f, __m512 neg_magic_sc,
                         __m512i x0, __m512i x1, __m512i x2, __m512i x3) {
  __m512i acc = _mm512_dpbusd_epi32(nb_magic, x0, wz0);
  acc = _mm512_dpbusd_epi32(acc, x1, wz1);
  acc = _mm512_dpbusd_epi32(acc, x2, wz2);
  acc = _mm512_dpbusd_epi32(acc, x3, wz3);
  return _mm512_fmadd_ps(sc_f, _mm512_castsi512_ps(acc), neg_magic_sc);
}
#endif

// Single-block 5-VNNI-uop quad-interleaved dot (returns 16 int32 lanes whose
// sum is the exact bias-free integer block dot product).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline __m512i
q6k_quad_u8_dot_block(__m512i wz0, __m512i wz1, __m512i wz2, __m512i wz3,
                      __m512i neg_bw01, __m512i neg_bw23, __m512i sq_all,
                      __m512i x0, __m512i x1, __m512i x2, __m512i x3) {
  __m512i acc01 =
      _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg_bw01, x0, wz0), x1, wz1);
  __m512i acc23 =
      _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(neg_bw23, x2, wz2), x3, wz3);
  return _mm512_madd_epi16(_mm512_packs_epi32(acc01, acc23), sq_all);
}

// Fast 1-token (slot 0) 4-row quad-u8 kernel used when B3 early-mismatch
// pruning shrinks active_limit to 1: loads slot 0 x0..x3 ONCE across 4 rows.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_slot0_u8_avx512_vnni(const uint8_t *__restrict__ base,
                                    size_t row_bytes, unsigned width,
                                    const uint8_t *next_p0,
                                    size_t next_row_bytes,
                                    float *__restrict__ out4) {
  unsigned nb = width / 256u;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t *qsb = act_q8_k_qs[bi][0];
    __m512i x0 = _mm512_load_si512((const void *)(qsb + 0));
    __m512i x1 = _mm512_load_si512((const void *)(qsb + 64));
    __m512i x2 = _mm512_load_si512((const void *)(qsb + 128));
    __m512i x3 = _mm512_load_si512((const void *)(qsb + 192));
    __m128 d0_4 = _mm_set1_ps(act_q8_k_batch_d[bi][0]);
    __m512i w0, w1, w2, w3, nb01, nb23, sq;
    float dw0, dw1, dw2, dw3;
    q6k_vnni_unpack_quad_u8(p0, &w0, &w1, &w2, &w3, &nb01, &nb23, &sq, &dw0);
    __m512i a0 = q6k_quad_u8_dot_block(w0, w1, w2, w3, nb01, nb23, sq, x0, x1, x2, x3);
    q6k_vnni_unpack_quad_u8(p1, &w0, &w1, &w2, &w3, &nb01, &nb23, &sq, &dw1);
    __m512i a1 = q6k_quad_u8_dot_block(w0, w1, w2, w3, nb01, nb23, sq, x0, x1, x2, x3);
    q6k_vnni_unpack_quad_u8(p2, &w0, &w1, &w2, &w3, &nb01, &nb23, &sq, &dw2);
    __m512i a2 = q6k_quad_u8_dot_block(w0, w1, w2, w3, nb01, nb23, sq, x0, x1, x2, x3);
    q6k_vnni_unpack_quad_u8(p3, &w0, &w1, &w2, &w3, &nb01, &nb23, &sq, &dw3);
    __m512i a3 = q6k_quad_u8_dot_block(w0, w1, w2, w3, nb01, nb23, sq, x0, x1, x2, x3);
    __m128i s4 = hsum4x16_512_epi32(a0, a1, a2, a3);
    __m128 dw4 = _mm_setr_ps(dw0, dw1, dw2, dw3);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, d0_4), _mm_cvtepi32_ps(s4), totals);
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  _mm_storeu_ps(out4, totals);
}

#if AIAH_ENABLE_AVX512_DUAL_FMA
// Fast 1-token (slot 0) 4-row quad-u8 B2 kernel (Intel dual-512b FMA):
// Uses exact same 16-lane FP32 accumulation + hsum16_ps as dot_q6_k_batch_slot.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_slot0_u8_f5_avx512_vnni(const uint8_t *__restrict__ base,
                                       size_t row_bytes, unsigned width,
                                       const uint8_t *next_p0,
                                       size_t next_row_bytes,
                                       float *__restrict__ out4) {
  unsigned nb = width / 256u;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t *qsb = act_q8_k_qs[bi][0];
    __m512i x0 = _mm512_load_si512((const void *)(qsb + 0));
    __m512i x1 = _mm512_load_si512((const void *)(qsb + 64));
    __m512i x2 = _mm512_load_si512((const void *)(qsb + 128));
    __m512i x3 = _mm512_load_si512((const void *)(qsb + 192));
    float d0 = act_q8_k_batch_d[bi][0];
    __m512i w0, w1, w2, w3, nbm;
    __m512 scf, nms;
    float dw;
    q6k_vnni_unpack_quad_u8_f5(p0, &w0, &w1, &w2, &w3, &nbm, &scf, &nms, &dw);
    acc0 = _mm512_fmadd_ps(
        _mm512_set1_ps(dw * d0),
        q6k_quad_u8_f5_dot_block(w0, w1, w2, w3, nbm, scf, nms, x0, x1, x2, x3),
        acc0);
    q6k_vnni_unpack_quad_u8_f5(p1, &w0, &w1, &w2, &w3, &nbm, &scf, &nms, &dw);
    acc1 = _mm512_fmadd_ps(
        _mm512_set1_ps(dw * d0),
        q6k_quad_u8_f5_dot_block(w0, w1, w2, w3, nbm, scf, nms, x0, x1, x2, x3),
        acc1);
    q6k_vnni_unpack_quad_u8_f5(p2, &w0, &w1, &w2, &w3, &nbm, &scf, &nms, &dw);
    acc2 = _mm512_fmadd_ps(
        _mm512_set1_ps(dw * d0),
        q6k_quad_u8_f5_dot_block(w0, w1, w2, w3, nbm, scf, nms, x0, x1, x2, x3),
        acc2);
    q6k_vnni_unpack_quad_u8_f5(p3, &w0, &w1, &w2, &w3, &nbm, &scf, &nms, &dw);
    acc3 = _mm512_fmadd_ps(
        _mm512_set1_ps(dw * d0),
        q6k_quad_u8_f5_dot_block(w0, w1, w2, w3, nbm, scf, nms, x0, x1, x2, x3),
        acc3);
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  out4[0] = hsum16_ps(acc0);
  out4[1] = hsum16_ps(acc1);
  out4[2] = hsum16_ps(acc2);
  out4[3] = hsum16_ps(acc3);
}
#endif

// Single-row single-slot quad-u8 dot for B3 Step 0 (0-ULP exact FMA parity
// with both B1 and B2 spec kernels).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API float
dot_q6_k_batch_slot_avx512_vnni(const uint8_t *__restrict__ p, unsigned width,
                                unsigned b) {
  unsigned nb = width / 256u;
  if (quant_batch_u8_act) {
#if AIAH_ENABLE_AVX512_DUAL_FMA
    if (use_avx512_dual_fma) {
      __m512 acc = _mm512_setzero_ps();
      for (unsigned bi = 0; bi < nb; bi++) {
        const int8_t *qsb = act_q8_k_qs[bi][b];
        __m512i w0, w1, w2, w3, nbm;
        __m512 scf, nms;
        float dw;
        q6k_vnni_unpack_quad_u8_f5(p, &w0, &w1, &w2, &w3, &nbm, &scf, &nms,
                                   &dw);
        __m512 prod = q6k_quad_u8_f5_dot_block(
            w0, w1, w2, w3, nbm, scf, nms,
            _mm512_load_si512((const void *)(qsb + 0)),
            _mm512_load_si512((const void *)(qsb + 64)),
            _mm512_load_si512((const void *)(qsb + 128)),
            _mm512_load_si512((const void *)(qsb + 192)));
        acc = _mm512_fmadd_ps(_mm512_set1_ps(dw * act_q8_k_batch_d[bi][b]),
                              prod, acc);
        p += 210;
      }
      return hsum16_ps(acc);
    }
#endif
    __m128 tot = _mm_setzero_ps();
    for (unsigned bi = 0; bi < nb; bi++) {
      const int8_t *qsb = act_q8_k_qs[bi][b];
      __m512i w0, w1, w2, w3, nb01, nb23, sq;
      float dw;
      q6k_vnni_unpack_quad_u8(p, &w0, &w1, &w2, &w3, &nb01, &nb23, &sq, &dw);
      __m512i prod = q6k_quad_u8_dot_block(
          w0, w1, w2, w3, nb01, nb23, sq,
          _mm512_load_si512((const void *)(qsb + 0)),
          _mm512_load_si512((const void *)(qsb + 64)),
          _mm512_load_si512((const void *)(qsb + 128)),
          _mm512_load_si512((const void *)(qsb + 192)));
      int32_t s = hsum4_lane_epi32_lo(fold512_to_128_epi32(prod));
      __m128 sc = _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(act_q8_k_batch_d[bi][b]));
      tot = _mm_fmadd_ss(sc, _mm_cvtsi32_ss(_mm_setzero_ps(), s), tot);
      p += 210;
    }
    return _mm_cvtss_f32(tot);
  }
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  __m128 tot = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = f16_to_f32_f16c(d_bits);
    __m512i u12_0, u34_0, u12_1, u34_1, sq01, sq23;
    __m256i sc16;
    q6k_vnni_unpack_half(p + 0, p + 128, m4, m30, &u12_0, &u34_0);
    q6k_vnni_unpack_half(p + 64, p + 160, m4, m30, &u12_1, &u34_1);
    q6k_vnni_expand_scales((const int8_t *)(p + 192), &sq01, &sq23, &sc16);
    const int8_t *qsb = act_q8_k_qs[bi][b];
    __m128i x4 = q6k_vnni_block_x4_loaded(
        u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
        _mm512_load_si512((const void *)(qsb + 0)),
        _mm512_load_si512((const void *)(qsb + 64)),
        _mm512_load_si512((const void *)(qsb + 128)),
        _mm512_load_si512((const void *)(qsb + 192)),
        _mm256_load_si256((const __m256i *)act_q8_k_bsums[bi][b]));
    int32_t s = hsum4_lane_epi32_lo(x4);
    __m128 sc = _mm_mul_ss(_mm_set_ss(dw), _mm_set_ss(act_q8_k_batch_d[bi][b]));
    tot = _mm_fmadd_ss(sc, _mm_cvtsi32_ss(_mm_setzero_ps(), s), tot);
    p += 210;
  }
  return _mm_cvtss_f32(tot);
}

// A1 Clean vmovdqa64-only 2-row x (1..16)-token quad-u8 step:
// Strictly vmovdqa64 (acc = neg_bw) — ZERO vpxord, ZERO vpsubd, ZERO is_intel
// branch (Graveyard #169). Reads act_q8_k_qs[bi][0..batch_n-1] ONCE per 2 rows
// (-50% L1d loads vs 1-row), packs rem==2 into ONE 100%-full hsum4x16_512_epi32
// and rem==1 / 3rd tok of rem==3 into hsum2x16_512_epi32, keeping tot0/tot1
// register-resident in ZMMs (0 vector spills inside bi loop).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_quad_2rows_u8_spec_step(const uint8_t *__restrict__ p0,
                            const uint8_t *__restrict__ p1,
                            const int8_t (*__restrict__ qs_row)[256],
                            const float *__restrict__ d_row, __mmask16 bmask,
                            unsigned batch_n, __m512 *tot0, __m512 *tot1) {
  __m512i w0_0, w0_1, w0_2, w0_3, nb0_01, nb0_23, sq0;
  __m512i w1_0, w1_1, w1_2, w1_3, nb1_01, nb1_23, sq1;
  float dw0, dw1;
  q6k_vnni_unpack_quad_u8(p0, &w0_0, &w0_1, &w0_2, &w0_3, &nb0_01, &nb0_23,
                          &sq0, &dw0);
  q6k_vnni_unpack_quad_u8(p1, &w1_0, &w1_1, &w1_2, &w1_3, &nb1_01, &nb1_23,
                          &sq1, &dw1);

#define Q6K_2R_2TOK(tb0_, tb1_, s4_out_)                                       \
  do {                                                                         \
    const int8_t *q0_ = qs_row[(tb0_)];                                        \
    const int8_t *q1_ = qs_row[(tb1_)];                                        \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    x0_ = _mm512_load_si512((const void *)(q1_ + 0));                          \
    x1_ = _mm512_load_si512((const void *)(q1_ + 64));                         \
    __m512i a01_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a11_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q1_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q1_ + 192));                        \
    __m512i a01_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a11_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p01_ = _mm512_madd_epi16(_mm512_packs_epi32(a01_01, a01_23), sq0); \
    __m512i p11_ = _mm512_madd_epi16(_mm512_packs_epi32(a11_01, a11_23), sq1); \
    (s4_out_) = hsum4x16_512_epi32(p00_, p01_, p10_, p11_);                    \
  } while (0)

#define Q6K_2R_1TOK(tb0_, s2_out_)                                             \
  do {                                                                         \
    const int8_t *q0_ = qs_row[(tb0_)];                                        \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    (s2_out_) = hsum2x16_512_epi32(p00_, p10_);                                \
  } while (0)

#define Q6K_2R_GROUP4(b0_, sr0_out_, sr1_out_)                                 \
  do {                                                                         \
    unsigned rem_ = batch_n - (b0_);                                           \
    if (__builtin_expect(rem_ >= 4u, 1)) {                                     \
      __m128i s01_, s23_;                                                      \
      Q6K_2R_2TOK((b0_) + 0u, (b0_) + 1u, s01_);                               \
      Q6K_2R_2TOK((b0_) + 2u, (b0_) + 3u, s23_);                               \
      (sr0_out_) = _mm_unpacklo_epi64(s01_, s23_);                             \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, s23_);                             \
    } else if (rem_ == 3u) {                                                   \
      __m128i s01_, s2_;                                                       \
      Q6K_2R_2TOK((b0_) + 0u, (b0_) + 1u, s01_);                               \
      Q6K_2R_1TOK((b0_) + 2u, s2_);                                            \
      (sr0_out_) = _mm_unpacklo_epi64(s01_, s2_);                              \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, _mm_slli_si128(s2_, 4));           \
    } else if (rem_ == 2u) {                                                   \
      __m128i s01_;                                                            \
      Q6K_2R_2TOK((b0_) + 0u, (b0_) + 1u, s01_);                               \
      (sr0_out_) = s01_;                                                       \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, s01_);                             \
    } else {                                                                   \
      __m128i s0_;                                                             \
      Q6K_2R_1TOK((b0_) + 0u, s0_);                                            \
      (sr0_out_) = s0_;                                                        \
      (sr1_out_) = _mm_srli_si128(s0_, 4);                                     \
    }                                                                          \
  } while (0)

  __m128i sr0_0, sr1_0;
  Q6K_2R_GROUP4(0u, sr0_0, sr1_0);
  __m512i sum_r0 = _mm512_castsi128_si512(sr0_0);
  __m512i sum_r1 = _mm512_castsi128_si512(sr1_0);
  if (batch_n > 4u) {
    __m128i sr0_1, sr1_1;
    Q6K_2R_GROUP4(4u, sr0_1, sr1_1);
    sum_r0 = _mm512_inserti32x4(sum_r0, sr0_1, 1);
    sum_r1 = _mm512_inserti32x4(sum_r1, sr1_1, 1);
    if (batch_n > 8u) {
      __m128i sr0_2, sr1_2;
      Q6K_2R_GROUP4(8u, sr0_2, sr1_2);
      sum_r0 = _mm512_inserti32x4(sum_r0, sr0_2, 2);
      sum_r1 = _mm512_inserti32x4(sum_r1, sr1_2, 2);
      if (batch_n > 12u) {
        __m128i sr0_3, sr1_3;
        Q6K_2R_GROUP4(12u, sr0_3, sr1_3);
        sum_r0 = _mm512_inserti32x4(sum_r0, sr0_3, 3);
        sum_r1 = _mm512_inserti32x4(sum_r1, sr1_3, 3);
      }
    }
  }
#undef Q6K_2R_GROUP4
#undef Q6K_2R_1TOK
#undef Q6K_2R_2TOK

  __m512 d16 = _mm512_maskz_loadu_ps(bmask, d_row);
  *tot0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw0), d16),
                          _mm512_cvtepi32_ps(sum_r0), *tot0);
  *tot1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw1), d16),
                          _mm512_cvtepi32_ps(sum_r1), *tot1);
}

// A1 Clean vmovdqa64-only 2-row-outer 4-row x (1..16)-token AVX-512 VNNI
// quad-u8 speculative verify microkernel with direct strided store (0 vector
// spills inside bi loop, 0 STLF, 0 inner calls, -50% L1d activation loads).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_spec_u8_strided_avx512_vnni(const uint8_t *__restrict__ base,
                                           size_t row_bytes, unsigned width,
                                           unsigned batch_n,
                                           const uint8_t *next_p0,
                                           size_t next_row_bytes,
                                           float *__restrict__ out_base,
                                           size_t out_stride) {
  unsigned nb = width / 256u;
  const __mmask16 bmask =
      (batch_n >= 16u) ? (__mmask16)0xffffu : (__mmask16)((1u << batch_n) - 1u);
#pragma clang loop unroll(disable)
  for (unsigned pair = 0u; pair < 2u; pair++) {
    const uint8_t *p0 = base + (size_t)(pair * 2u) * row_bytes;
    const uint8_t *p1 = p0 + row_bytes;
    const uint8_t *np0 =
        (pair == 0u) ? (base + row_bytes * 2u) : next_p0;
    const uint8_t *np1 =
        (pair == 0u) ? (base + row_bytes * 3u)
                     : (next_p0 ? (next_p0 + next_row_bytes)
                                : (const uint8_t *)0);
    __m512 tot0 = _mm512_setzero_ps();
    __m512 tot1 = _mm512_setzero_ps();
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 6u < nb) {
        prefetch_q6k_block_l2(p0 + 210 * 6);
        prefetch_q6k_block_l2(p1 + 210 * 6);
      } else if (np0 && bi + 6u - nb < nb) {
        size_t noff = (size_t)(bi + 6u - nb) * 210u;
        prefetch_q6k_block_l2(np0 + noff);
        prefetch_q6k_block_l2(np1 + noff);
      }
      q6k_quad_2rows_u8_spec_step(p0, p1, act_q8_k_qs[bi], act_q8_k_batch_d[bi],
                                  bmask, batch_n, &tot0, &tot1);
      p0 += 210;
      p1 += 210;
    }

    float *dst_pair = out_base + (size_t)(pair * 2u);
    __m512 t0 = _mm512_unpacklo_ps(tot0, tot1);
    __m512 t1 = _mm512_unpackhi_ps(tot0, tot1);
#define Q6K_STORE_PAIR_LANE(lane_, b0_)                                        \
  do {                                                                         \
    __m128 v0_ = (lane_) == 0 ? _mm512_castps512_ps128(t0)                     \
                              : _mm512_extractf32x4_ps(t0, (lane_));           \
    _mm_storel_pi((__m64 *)(dst_pair + (size_t)((b0_) + 0u) * out_stride),     \
                  v0_);                                                        \
    if (batch_n > (b0_) + 1u)                                                  \
      _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((b0_) + 1u) * out_stride),   \
                    v0_);                                                      \
    if (batch_n > (b0_) + 2u) {                                                \
      __m128 v1_ = (lane_) == 0 ? _mm512_castps512_ps128(t1)                   \
                                : _mm512_extractf32x4_ps(t1, (lane_));         \
      _mm_storel_pi((__m64 *)(dst_pair + (size_t)((b0_) + 2u) * out_stride),   \
                    v1_);                                                      \
      if (batch_n > (b0_) + 3u)                                                \
        _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((b0_) + 3u) * out_stride), \
                      v1_);                                                    \
    }                                                                          \
  } while (0)
    Q6K_STORE_PAIR_LANE(0, 0u);
    if (batch_n > 4u) {
      Q6K_STORE_PAIR_LANE(1, 4u);
      if (batch_n > 8u) {
        Q6K_STORE_PAIR_LANE(2, 8u);
        if (batch_n > 12u) {
          Q6K_STORE_PAIR_LANE(3, 12u);
        }
      }
    }
#undef Q6K_STORE_PAIR_LANE
  }
}

// Compatibility stride-4 wrapper for dot_q6_k_4rows_spec_u8_strided_avx512_vnni.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_spec_u8_avx512_vnni(const uint8_t *__restrict__ base,
                                   size_t row_bytes, unsigned width,
                                   unsigned batch_n, const uint8_t *next_p0,
                                   size_t next_row_bytes,
                                   float (*__restrict__ out_bx4)[4]) {
  dot_q6_k_4rows_spec_u8_strided_avx512_vnni(base, row_bytes, width, batch_n,
                                             next_p0, next_row_bytes,
                                             &out_bx4[0][0], 4u);
}

// Compacted active-lane 2-row x (1..16)-token quad-u8 AVX-512 VNNI step for
// interior-pruned SAMPLER_MULTIREQ batches (O(popcount) work, 0 ZMM spills,
// strict 0-ULP parity with dense q6k_quad_2rows_u8_spec_step).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_quad_2rows_u8_spec_step_indexed(const uint8_t *__restrict__ p0,
                                    const uint8_t *__restrict__ p1,
                                    const int8_t (*__restrict__ qs_row)[256],
                                    const float *__restrict__ d_row,
                                    const uint8_t *__restrict__ active_idx,
                                    __mmask16 bmask, unsigned active_n,
                                    __m512 *tot0, __m512 *tot1) {
  __m512i w0_0, w0_1, w0_2, w0_3, nb0_01, nb0_23, sq0;
  __m512i w1_0, w1_1, w1_2, w1_3, nb1_01, nb1_23, sq1;
  float dw0, dw1;
  q6k_vnni_unpack_quad_u8(p0, &w0_0, &w0_1, &w0_2, &w0_3, &nb0_01, &nb0_23,
                          &sq0, &dw0);
  q6k_vnni_unpack_quad_u8(p1, &w1_0, &w1_1, &w1_2, &w1_3, &nb1_01, &nb1_23,
                          &sq1, &dw1);

#define Q6K_2R_IDX_2TOK(k0_, k1_, s4_out_)                                     \
  do {                                                                         \
    const int8_t *q0_ = qs_row[active_idx[(k0_)]];                             \
    const int8_t *q1_ = qs_row[active_idx[(k1_)]];                             \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    x0_ = _mm512_load_si512((const void *)(q1_ + 0));                          \
    x1_ = _mm512_load_si512((const void *)(q1_ + 64));                         \
    __m512i a01_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a11_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q1_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q1_ + 192));                        \
    __m512i a01_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a11_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p01_ = _mm512_madd_epi16(_mm512_packs_epi32(a01_01, a01_23), sq0); \
    __m512i p11_ = _mm512_madd_epi16(_mm512_packs_epi32(a11_01, a11_23), sq1); \
    (s4_out_) = hsum4x16_512_epi32(p00_, p01_, p10_, p11_);                    \
  } while (0)

#define Q6K_2R_IDX_1TOK(k0_, s2_out_)                                          \
  do {                                                                         \
    const int8_t *q0_ = qs_row[active_idx[(k0_)]];                             \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    (s2_out_) = hsum2x16_512_epi32(p00_, p10_);                                \
  } while (0)

#define Q6K_2R_IDX_GROUP4(k0_, sr0_out_, sr1_out_)                             \
  do {                                                                         \
    unsigned rem_ = active_n - (k0_);                                          \
    if (__builtin_expect(rem_ >= 4u, 1)) {                                     \
      __m128i s01_, s23_;                                                      \
      Q6K_2R_IDX_2TOK((k0_) + 0u, (k0_) + 1u, s01_);                           \
      Q6K_2R_IDX_2TOK((k0_) + 2u, (k0_) + 3u, s23_);                           \
      (sr0_out_) = _mm_unpacklo_epi64(s01_, s23_);                             \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, s23_);                             \
    } else if (rem_ == 3u) {                                                   \
      __m128i s01_, s2_;                                                       \
      Q6K_2R_IDX_2TOK((k0_) + 0u, (k0_) + 1u, s01_);                           \
      Q6K_2R_IDX_1TOK((k0_) + 2u, s2_);                                        \
      (sr0_out_) = _mm_unpacklo_epi64(s01_, s2_);                              \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, _mm_slli_si128(s2_, 4));           \
    } else if (rem_ == 2u) {                                                   \
      __m128i s01_;                                                            \
      Q6K_2R_IDX_2TOK((k0_) + 0u, (k0_) + 1u, s01_);                           \
      (sr0_out_) = s01_;                                                       \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, s01_);                             \
    } else {                                                                   \
      __m128i s0_;                                                             \
      Q6K_2R_IDX_1TOK((k0_) + 0u, s0_);                                        \
      (sr0_out_) = s0_;                                                        \
      (sr1_out_) = _mm_srli_si128(s0_, 4);                                     \
    }                                                                          \
  } while (0)

  __m128i sr0_0, sr1_0;
  Q6K_2R_IDX_GROUP4(0u, sr0_0, sr1_0);
  __m512i sum_r0 = _mm512_castsi128_si512(sr0_0);
  __m512i sum_r1 = _mm512_castsi128_si512(sr1_0);
  if (active_n > 4u) {
    __m128i sr0_1, sr1_1;
    Q6K_2R_IDX_GROUP4(4u, sr0_1, sr1_1);
    sum_r0 = _mm512_inserti32x4(sum_r0, sr0_1, 1);
    sum_r1 = _mm512_inserti32x4(sum_r1, sr1_1, 1);
    if (active_n > 8u) {
      __m128i sr0_2, sr1_2;
      Q6K_2R_IDX_GROUP4(8u, sr0_2, sr1_2);
      sum_r0 = _mm512_inserti32x4(sum_r0, sr0_2, 2);
      sum_r1 = _mm512_inserti32x4(sum_r1, sr1_2, 2);
      if (active_n > 12u) {
        __m128i sr0_3, sr1_3;
        Q6K_2R_IDX_GROUP4(12u, sr0_3, sr1_3);
        sum_r0 = _mm512_inserti32x4(sum_r0, sr0_3, 3);
        sum_r1 = _mm512_inserti32x4(sum_r1, sr1_3, 3);
      }
    }
  }
#undef Q6K_2R_IDX_GROUP4
#undef Q6K_2R_IDX_1TOK
#undef Q6K_2R_IDX_2TOK

  __m512i idx16 =
      _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)active_idx));
  __m512 d16 =
      _mm512_mask_i32gather_ps(_mm512_setzero_ps(), bmask, idx16, d_row, 4);
  *tot0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw0), d16),
                          _mm512_cvtepi32_ps(sum_r0), *tot0);
  *tot1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw1), d16),
                          _mm512_cvtepi32_ps(sum_r1), *tot1);
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *__restrict__ active_idx, unsigned active_n,
    const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride) {
  unsigned nb = width / 256u;
  const __mmask16 bmask = (active_n >= 16u)
                              ? (__mmask16)0xffffu
                              : (__mmask16)((1u << active_n) - 1u);
#pragma clang loop unroll(disable)
  for (unsigned pair = 0u; pair < 2u; pair++) {
    const uint8_t *p0 = base + (size_t)(pair * 2u) * row_bytes;
    const uint8_t *p1 = p0 + row_bytes;
    const uint8_t *np0 =
        (pair == 0u) ? (base + row_bytes * 2u) : next_p0;
    const uint8_t *np1 =
        (pair == 0u) ? (base + row_bytes * 3u)
                     : (next_p0 ? (next_p0 + next_row_bytes)
                                : (const uint8_t *)0);
    __m512 tot0 = _mm512_setzero_ps();
    __m512 tot1 = _mm512_setzero_ps();
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 6u < nb) {
        prefetch_q6k_block_l2(p0 + 210 * 6);
        prefetch_q6k_block_l2(p1 + 210 * 6);
      } else if (np0 && bi + 6u - nb < nb) {
        size_t noff = (size_t)(bi + 6u - nb) * 210u;
        prefetch_q6k_block_l2(np0 + noff);
        prefetch_q6k_block_l2(np1 + noff);
      }
      q6k_quad_2rows_u8_spec_step_indexed(
          p0, p1, act_q8_k_qs[bi], act_q8_k_batch_d[bi], active_idx, bmask,
          active_n, &tot0, &tot1);
      p0 += 210;
      p1 += 210;
    }

    float *dst_pair = out_base + (size_t)(pair * 2u);
    __m512 t0 = _mm512_unpacklo_ps(tot0, tot1);
    __m512 t1 = _mm512_unpackhi_ps(tot0, tot1);
#define Q6K_IDX_STORE_PAIR_LANE(lane_, k0_)                                    \
  do {                                                                         \
    __m128 v0_ = (lane_) == 0 ? _mm512_castps512_ps128(t0)                     \
                              : _mm512_extractf32x4_ps(t0, (lane_));           \
    _mm_storel_pi((__m64 *)(dst_pair + (size_t)((k0_) + 0u) * out_stride),     \
                  v0_);                                                        \
    if (active_n > (k0_) + 1u)                                                 \
      _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((k0_) + 1u) * out_stride),   \
                    v0_);                                                      \
    if (active_n > (k0_) + 2u) {                                               \
      __m128 v1_ = (lane_) == 0 ? _mm512_castps512_ps128(t1)                   \
                                : _mm512_extractf32x4_ps(t1, (lane_));         \
      _mm_storel_pi((__m64 *)(dst_pair + (size_t)((k0_) + 2u) * out_stride),   \
                    v1_);                                                      \
      if (active_n > (k0_) + 3u)                                               \
        _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((k0_) + 3u) * out_stride), \
                      v1_);                                                    \
    }                                                                          \
  } while (0)
    Q6K_IDX_STORE_PAIR_LANE(0, 0u);
    if (active_n > 4u) {
      Q6K_IDX_STORE_PAIR_LANE(1, 4u);
      if (active_n > 8u) {
        Q6K_IDX_STORE_PAIR_LANE(2, 8u);
        if (active_n > 12u) {
          Q6K_IDX_STORE_PAIR_LANE(3, 12u);
        }
      }
    }
#undef Q6K_IDX_STORE_PAIR_LANE
  }
}

// Quad-interleaved [z0,z1,z2,z3] Q6K_TILE4 row unpack fed by pre-loaded
// 1-vmovdqu64 scales vector (exact 0-ULP arithmetic match with
// q6k_vnni_unpack_quad_u8).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q6k_vnni_unpack_quad_u8_tile4_row(const uint8_t *__restrict__ ql,
                                  const uint8_t *__restrict__ qh,
                                  __m512i raw512_sc, __m512i *wz0,
                                  __m512i *wz1, __m512i *wz2, __m512i *wz3,
                                  __m512i *neg_bw01, __m512i *neg_bw23,
                                  __m512i *sq_all) {
  static const int32_t vnni_u8_tbl[112] __attribute__((aligned(64))) = {
      // [0..15]: scale shuffle mask
      0x04800080, 0x0c800880, 0x04800080, 0x0c800880, 0x05800180, 0x0d800980,
      0x05800180, 0x0d800980, 0x06800280, 0x0e800a80, 0x06800280, 0x0e800a80,
      0x07800380, 0x0f800b80, 0x07800380, 0x0f800b80,
      // [16..31]: c128 (0x80)
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u, (int32_t)0x80808080u, (int32_t)0x80808080u,
      (int32_t)0x80808080u,
      // [32..47]: m4 (0x0f)
      0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f,
      0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f,
      0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f,
      // [48..63]: m30 (0x30)
      0x30303030, 0x30303030, 0x30303030, 0x30303030, 0x30303030, 0x30303030,
      0x30303030, 0x30303030, 0x30303030, 0x30303030, 0x30303030, 0x30303030,
      0x30303030, 0x30303030, 0x30303030, 0x30303030,
      // [64..79]: c32 (0x20)
      0x20202020, 0x20202020, 0x20202020, 0x20202020, 0x20202020, 0x20202020,
      0x20202020, 0x20202020, 0x20202020, 0x20202020, 0x20202020, 0x20202020,
      0x20202020, 0x20202020, 0x20202020, 0x20202020,
      // [80..95]: sh_lo ([4x16, 2x16])
      0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004, 0x00040004,
      0x00040004, 0x00040004, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002,
      // [96..111]: sh_hi ([0x16, 2x16])
      0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
      0x00000000, 0x00000000, 0x00020002, 0x00020002, 0x00020002, 0x00020002,
      0x00020002, 0x00020002, 0x00020002, 0x00020002};
  const int32_t *tbl_p = vnni_u8_tbl;
  __asm__ volatile("" : "+r"(tbl_p));
  const __m512i m4 = _mm512_load_si512((const void *)(tbl_p + 32));
  const __m512i m30 = _mm512_load_si512((const void *)(tbl_p + 48));
  const __m512i c32 = _mm512_load_si512((const void *)(tbl_p + 64));
  const __m512i sh_lo = _mm512_load_si512((const void *)(tbl_p + 80));
  const __m512i sh_hi = _mm512_load_si512((const void *)(tbl_p + 96));
  const __m512i zero = _mm512_setzero_si512();
  __m512i ql0 = _mm512_loadu_si512((const void *)(ql + 0));
  __m512i qh0 =
      _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(qh + 0)));
  __m512i u0 = _mm512_or_si512(
      _mm512_and_si512(ql0, m4),
      _mm512_and_si512(_mm512_sllv_epi16(qh0, sh_lo), m30));
  __m512i u1 = _mm512_or_si512(
      _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m4),
      _mm512_and_si512(_mm512_srlv_epi16(qh0, sh_hi), m30));
  __m512i ql1 = _mm512_loadu_si512((const void *)(ql + 64));
  __m512i qh1 =
      _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(qh + 32)));
  __m512i u2 = _mm512_or_si512(
      _mm512_and_si512(ql1, m4),
      _mm512_and_si512(_mm512_sllv_epi16(qh1, sh_lo), m30));
  __m512i u3 = _mm512_or_si512(
      _mm512_and_si512(_mm512_srli_epi16(ql1, 4), m4),
      _mm512_and_si512(_mm512_srlv_epi16(qh1, sh_hi), m30));
  __m512i w0 = _mm512_sub_epi8(u0, c32);
  __m512i w1 = _mm512_sub_epi8(u1, c32);
  __m512i w2 = _mm512_sub_epi8(u2, c32);
  __m512i w3 = _mm512_sub_epi8(u3, c32);
  __m512i t0 = _mm512_unpacklo_epi32(w0, w1);
  __m512i t1 = _mm512_unpackhi_epi32(w0, w1);
  __m512i t2 = _mm512_unpacklo_epi32(w2, w3);
  __m512i t3 = _mm512_unpackhi_epi32(w2, w3);
  __m512i z0 = _mm512_unpacklo_epi64(t0, t2);
  __m512i z1 = _mm512_unpackhi_epi64(t0, t2);
  __m512i z2 = _mm512_unpacklo_epi64(t1, t3);
  __m512i z3 = _mm512_unpackhi_epi64(t1, t3);
  *wz0 = z0;
  *wz1 = z1;
  *wz2 = z2;
  *wz3 = z3;
  __m512i c128 = _mm512_load_si512((const void *)(tbl_p + 16));
  __m512i s01 = _mm512_add_epi8(z0, z1);
  __m512i s23 = _mm512_add_epi8(z2, z3);
  *neg_bw01 = _mm512_dpbusd_epi32(zero, c128, _mm512_sub_epi8(zero, s01));
  *neg_bw23 = _mm512_dpbusd_epi32(zero, c128, _mm512_sub_epi8(zero, s23));
  *sq_all = _mm512_srai_epi16(
      _mm512_shuffle_epi8(raw512_sc, _mm512_load_si512((const void *)tbl_p)),
      8);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_tile4_2rows_u8_spec_step(const uint8_t *__restrict__ ql0,
                             const uint8_t *__restrict__ qh0,
                             __m512i raw_sc0, const uint8_t *__restrict__ ql1,
                             const uint8_t *__restrict__ qh1, __m512i raw_sc1,
                             __m128 dw4, int pair_idx,
                             const int8_t (*__restrict__ qs_row)[256],
                             const float *__restrict__ d_row, __mmask16 bmask,
                             unsigned batch_n, __m512 *tot0, __m512 *tot1) {
  __m512i w0_0, w0_1, w0_2, w0_3, nb0_01, nb0_23, sq0;
  __m512i w1_0, w1_1, w1_2, w1_3, nb1_01, nb1_23, sq1;
  q6k_vnni_unpack_quad_u8_tile4_row(ql0, qh0, raw_sc0, &w0_0, &w0_1, &w0_2,
                                    &w0_3, &nb0_01, &nb0_23, &sq0);
  q6k_vnni_unpack_quad_u8_tile4_row(ql1, qh1, raw_sc1, &w1_0, &w1_1, &w1_2,
                                    &w1_3, &nb1_01, &nb1_23, &sq1);

#define Q6K_T4_2TOK(tb0_, tb1_, s4_out_)                                       \
  do {                                                                         \
    const int8_t *q0_ = qs_row[(tb0_)];                                        \
    const int8_t *q1_ = qs_row[(tb1_)];                                        \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    x0_ = _mm512_load_si512((const void *)(q1_ + 0));                          \
    x1_ = _mm512_load_si512((const void *)(q1_ + 64));                         \
    __m512i a01_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a11_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q1_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q1_ + 192));                        \
    __m512i a01_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a11_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p01_ = _mm512_madd_epi16(_mm512_packs_epi32(a01_01, a01_23), sq0); \
    __m512i p11_ = _mm512_madd_epi16(_mm512_packs_epi32(a11_01, a11_23), sq1); \
    (s4_out_) = hsum4x16_512_epi32(p00_, p01_, p10_, p11_);                    \
  } while (0)

#define Q6K_T4_1TOK(tb0_, s2_out_)                                             \
  do {                                                                         \
    const int8_t *q0_ = qs_row[(tb0_)];                                        \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    (s2_out_) = hsum2x16_512_epi32(p00_, p10_);                                \
  } while (0)

#define Q6K_T4_GROUP4(b0_, sr0_out_, sr1_out_)                                 \
  do {                                                                         \
    unsigned rem_ = batch_n - (b0_);                                           \
    if (__builtin_expect(rem_ >= 4u, 1)) {                                     \
      __m128i s01_, s23_;                                                      \
      Q6K_T4_2TOK((b0_) + 0u, (b0_) + 1u, s01_);                               \
      Q6K_T4_2TOK((b0_) + 2u, (b0_) + 3u, s23_);                               \
      (sr0_out_) = _mm_unpacklo_epi64(s01_, s23_);                             \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, s23_);                             \
    } else if (rem_ == 3u) {                                                   \
      __m128i s01_, s2_;                                                       \
      Q6K_T4_2TOK((b0_) + 0u, (b0_) + 1u, s01_);                               \
      Q6K_T4_1TOK((b0_) + 2u, s2_);                                            \
      (sr0_out_) = _mm_unpacklo_epi64(s01_, s2_);                              \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, _mm_slli_si128(s2_, 4));           \
    } else if (rem_ == 2u) {                                                   \
      __m128i s01_;                                                            \
      Q6K_T4_2TOK((b0_) + 0u, (b0_) + 1u, s01_);                               \
      (sr0_out_) = s01_;                                                       \
      (sr1_out_) = _mm_unpackhi_epi64(s01_, s01_);                             \
    } else {                                                                   \
      __m128i s0_;                                                             \
      Q6K_T4_1TOK((b0_) + 0u, s0_);                                            \
      (sr0_out_) = s0_;                                                        \
      (sr1_out_) = _mm_srli_si128(s0_, 4);                                     \
    }                                                                          \
  } while (0)

  __m128i sr0_0, sr1_0;
  Q6K_T4_GROUP4(0u, sr0_0, sr1_0);
  __m512i sum_r0 = _mm512_castsi128_si512(sr0_0);
  __m512i sum_r1 = _mm512_castsi128_si512(sr1_0);
  if (batch_n > 4u) {
    __m128i sr0_1, sr1_1;
    Q6K_T4_GROUP4(4u, sr0_1, sr1_1);
    sum_r0 = _mm512_inserti32x4(sum_r0, sr0_1, 1);
    sum_r1 = _mm512_inserti32x4(sum_r1, sr1_1, 1);
    if (batch_n > 8u) {
      __m128i sr0_2, sr1_2;
      Q6K_T4_GROUP4(8u, sr0_2, sr1_2);
      sum_r0 = _mm512_inserti32x4(sum_r0, sr0_2, 2);
      sum_r1 = _mm512_inserti32x4(sum_r1, sr1_2, 2);
      if (batch_n > 12u) {
        __m128i sr0_3, sr1_3;
        Q6K_T4_GROUP4(12u, sr0_3, sr1_3);
        sum_r0 = _mm512_inserti32x4(sum_r0, sr0_3, 3);
        sum_r1 = _mm512_inserti32x4(sum_r1, sr1_3, 3);
      }
    }
  }
#undef Q6K_T4_GROUP4
#undef Q6K_T4_1TOK
#undef Q6K_T4_2TOK

  __m512 d16 = _mm512_maskz_loadu_ps(bmask, d_row);
  __m128 dw_s0 = pair_idx == 0 ? dw4 : _mm_permute_ps(dw4, 0xaa);
  __m128 dw_s1 = pair_idx == 0 ? _mm_permute_ps(dw4, 0x55)
                               : _mm_permute_ps(dw4, 0xff);
  __asm__ volatile("" : "+x"(dw_s0), "+x"(dw_s1));
  __m512 dw0_v = _mm512_broadcastss_ps(dw_s0);
  __m512 dw1_v = _mm512_broadcastss_ps(dw_s1);
  *tot0 = _mm512_fmadd_ps(_mm512_mul_ps(dw0_v, d16),
                          _mm512_cvtepi32_ps(sum_r0), *tot0);
  *tot1 = _mm512_fmadd_ps(_mm512_mul_ps(dw1_v, d16),
                          _mm512_cvtepi32_ps(sum_r1), *tot1);
  __asm__ volatile("" : "+v"(*tot0), "+v"(*tot1));
}

// Single-stream linear-prefetch 4-row x (1..16)-token AVX-512 VNNI Q6K_TILE4
// microkernel: reads Q6kTile4Blk sequentially (blk++, exact 840 B = 0x348
// stride, 1 linear HW prefetcher stream, 1x vcvtph2ps for d[0..3], 1x vmovdqu64
// for scales[4][16], 0-ULP bit-exact FMA parity with
// dot_q6_k_4rows_spec_u8_strided_avx512_vnni, 0 ZMM spills).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_tile4_spec_u8_strided_avx512_vnni(const Q6kTile4Blk *__restrict__ blk,
                                           unsigned width, unsigned batch_n,
                                           const Q6kTile4Blk *next_blk,
                                           float *__restrict__ out_base,
                                           size_t out_stride) {
  unsigned nb = width / 256u;
  const __mmask16 bmask =
      (batch_n >= 16u) ? (__mmask16)0xffffu : (__mmask16)((1u << batch_n) - 1u);
  __m512 tot0 = _mm512_setzero_ps();
  __m512 tot1 = _mm512_setzero_ps();
  __m512 tot2 = _mm512_setzero_ps();
  __m512 tot3 = _mm512_setzero_ps();
  for (unsigned bi = 0u; bi < nb; bi++, blk++) {
    if (bi + 2u < nb) {
      prefetch_q6k_tile4_l2(blk + 2);
    } else if (next_blk && bi + 2u - nb < nb) {
      prefetch_q6k_tile4_l2(next_blk + (bi + 2u - nb));
    }
    __m128 dw4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
    __m512i sc_all4 = _mm512_loadu_si512((const void *)blk->scales);
    q6k_tile4_2rows_u8_spec_step(
        blk->ql[0], blk->qh[0], _mm512_shuffle_i32x4(sc_all4, sc_all4, 0x00),
        blk->ql[1], blk->qh[1], _mm512_shuffle_i32x4(sc_all4, sc_all4, 0x55),
        dw4, 0, act_q8_k_qs[bi], act_q8_k_batch_d[bi], bmask, batch_n, &tot0,
        &tot1);
    q6k_tile4_2rows_u8_spec_step(
        blk->ql[2], blk->qh[2], _mm512_shuffle_i32x4(sc_all4, sc_all4, 0xaa),
        blk->ql[3], blk->qh[3], _mm512_shuffle_i32x4(sc_all4, sc_all4, 0xff),
        dw4, 1, act_q8_k_qs[bi], act_q8_k_batch_d[bi], bmask, batch_n, &tot2,
        &tot3);
  }

  // 4x4 in-lane transpose -> 1x 16-byte store per token (vs 2x 8-byte stores).
  __m512 t0 = _mm512_unpacklo_ps(tot0, tot1);
  __m512 t1 = _mm512_unpackhi_ps(tot0, tot1);
  __m512 t2 = _mm512_unpacklo_ps(tot2, tot3);
  __m512 t3 = _mm512_unpackhi_ps(tot2, tot3);
  __m512 c0 = _mm512_castpd_ps(
      _mm512_unpacklo_pd(_mm512_castps_pd(t0), _mm512_castps_pd(t2)));
  __m512 c1 = _mm512_castpd_ps(
      _mm512_unpackhi_pd(_mm512_castps_pd(t0), _mm512_castps_pd(t2)));
  __m512 c2 = _mm512_castpd_ps(
      _mm512_unpacklo_pd(_mm512_castps_pd(t1), _mm512_castps_pd(t3)));
  __m512 c3 = _mm512_castpd_ps(
      _mm512_unpackhi_pd(_mm512_castps_pd(t1), _mm512_castps_pd(t3)));

#define Q6K_T4_STORE_LANE(lane_, b0_)                                          \
  do {                                                                         \
    _mm_storeu_ps(out_base + (size_t)((b0_) + 0u) * out_stride,                \
                  (lane_) == 0 ? _mm512_castps512_ps128(c0)                    \
                               : _mm512_extractf32x4_ps(c0, (lane_)));         \
    if (batch_n > (b0_) + 1u)                                                  \
      _mm_storeu_ps(out_base + (size_t)((b0_) + 1u) * out_stride,              \
                    (lane_) == 0 ? _mm512_castps512_ps128(c1)                  \
                                 : _mm512_extractf32x4_ps(c1, (lane_)));       \
    if (batch_n > (b0_) + 2u)                                                  \
      _mm_storeu_ps(out_base + (size_t)((b0_) + 2u) * out_stride,              \
                    (lane_) == 0 ? _mm512_castps512_ps128(c2)                  \
                                 : _mm512_extractf32x4_ps(c2, (lane_)));       \
    if (batch_n > (b0_) + 3u)                                                  \
      _mm_storeu_ps(out_base + (size_t)((b0_) + 3u) * out_stride,              \
                    (lane_) == 0 ? _mm512_castps512_ps128(c3)                  \
                                 : _mm512_extractf32x4_ps(c3, (lane_)));       \
  } while (0)
  Q6K_T4_STORE_LANE(0, 0u);
  if (batch_n > 4u) {
    Q6K_T4_STORE_LANE(1, 4u);
    if (batch_n > 8u) {
      Q6K_T4_STORE_LANE(2, 8u);
      if (batch_n > 12u) {
        Q6K_T4_STORE_LANE(3, 12u);
      }
    }
  }
#undef Q6K_T4_STORE_LANE
}

#if AIAH_ENABLE_AVX512_DUAL_FMA
// B2 Intel Port-5 FMA 0x4B400000 magic-bias 4-row x (1..8)-token specialized
// microkernels: each processes 1 row at a time (peak <= 26/32 ZMMs -> 0 spills,
// 0 STLF, 0 inner calls, 4 P0 + 2 P5 = 4.0 cyc/block-dot) and reduces via
// hsum16_ps for 0-ULP exact B3 parity with dot_q6_k_batch_slot_avx512_vnni.
#define DEFINE_Q6K_4ROWS_SPEC_U8_F5(N_TOK, DECL_ACC, BODY_ACC, STORE_ACC)      \
  __attribute__((                                                              \
      noinline,                                                                \
      target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void    \
  dot_q6_k_4rows_spec_u8_f5_n##N_TOK(                                          \
      const uint8_t *__restrict__ base, size_t row_bytes, unsigned nb,         \
      unsigned b_start, const uint8_t *next_p0,                                \
      float (*__restrict__ out_bx4)[4]) {                                      \
    for (unsigned rr = 0u; rr < 4u; rr++) {                                    \
      const uint8_t *pr = base + (size_t)rr * row_bytes;                       \
      const uint8_t *np = (rr < 3u) ? (pr + row_bytes) : next_p0;              \
      DECL_ACC                                                                 \
      for (unsigned bi = 0u; bi < nb; bi++) {                                  \
        if (bi + 4u < nb) {                                                    \
          prefetch_q6k_block_l2(pr + 210 * 4);                                 \
        } else if (np) {                                                       \
          prefetch_q6k_block_l2(np + (size_t)(bi + 4u - nb) * 210u);           \
        }                                                                      \
        const int8_t (*qs_row)[256] = act_q8_k_qs[bi];                         \
        const float *d_row = act_q8_k_batch_d[bi];                             \
        __m512i w0, w1, w2, w3, nbm;                                           \
        __m512 scf, nms;                                                       \
        float dw;                                                              \
        q6k_vnni_unpack_quad_u8_f5(pr, &w0, &w1, &w2, &w3, &nbm, &scf, &nms,   \
                                   &dw);                                       \
        BODY_ACC                                                               \
        pr += 210;                                                             \
      }                                                                        \
      STORE_ACC                                                                \
    }                                                                          \
  }

#define F5_STEP(k_, a_)                                                        \
  do {                                                                         \
    const int8_t *q_ = qs_row[b_start + (k_)];                                 \
    __m512 p_ = q6k_quad_u8_f5_dot_block(                                      \
        w0, w1, w2, w3, nbm, scf, nms,                                         \
        _mm512_load_si512((const void *)(q_ + 0)),                             \
        _mm512_load_si512((const void *)(q_ + 64)),                            \
        _mm512_load_si512((const void *)(q_ + 128)),                           \
        _mm512_load_si512((const void *)(q_ + 192)));                          \
    (a_) = _mm512_fmadd_ps(_mm512_set1_ps(dw * d_row[b_start + (k_)]), p_,     \
                           (a_));                                              \
  } while (0)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    1,
    __m512 a0 = _mm512_setzero_ps();,
    F5_STEP(0u, a0);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    2,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    3,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1); F5_STEP(2u, a2);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);
    out_bx4[b_start + 2u][rr] = hsum16_ps(a2);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    4,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(); __m512 a3 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1); F5_STEP(2u, a2); F5_STEP(3u, a3);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);
    out_bx4[b_start + 2u][rr] = hsum16_ps(a2);
    out_bx4[b_start + 3u][rr] = hsum16_ps(a3);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    5,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(); __m512 a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1); F5_STEP(2u, a2); F5_STEP(3u, a3);
    F5_STEP(4u, a4);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);
    out_bx4[b_start + 2u][rr] = hsum16_ps(a2);
    out_bx4[b_start + 3u][rr] = hsum16_ps(a3);
    out_bx4[b_start + 4u][rr] = hsum16_ps(a4);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    6,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(); __m512 a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(); __m512 a5 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1); F5_STEP(2u, a2); F5_STEP(3u, a3);
    F5_STEP(4u, a4); F5_STEP(5u, a5);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);
    out_bx4[b_start + 2u][rr] = hsum16_ps(a2);
    out_bx4[b_start + 3u][rr] = hsum16_ps(a3);
    out_bx4[b_start + 4u][rr] = hsum16_ps(a4);
    out_bx4[b_start + 5u][rr] = hsum16_ps(a5);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    7,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(); __m512 a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(); __m512 a5 = _mm512_setzero_ps();
    __m512 a6 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1); F5_STEP(2u, a2); F5_STEP(3u, a3);
    F5_STEP(4u, a4); F5_STEP(5u, a5); F5_STEP(6u, a6);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);
    out_bx4[b_start + 2u][rr] = hsum16_ps(a2);
    out_bx4[b_start + 3u][rr] = hsum16_ps(a3);
    out_bx4[b_start + 4u][rr] = hsum16_ps(a4);
    out_bx4[b_start + 5u][rr] = hsum16_ps(a5);
    out_bx4[b_start + 6u][rr] = hsum16_ps(a6);)

DEFINE_Q6K_4ROWS_SPEC_U8_F5(
    8,
    __m512 a0 = _mm512_setzero_ps(); __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(); __m512 a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(); __m512 a5 = _mm512_setzero_ps();
    __m512 a6 = _mm512_setzero_ps(); __m512 a7 = _mm512_setzero_ps();,
    F5_STEP(0u, a0); F5_STEP(1u, a1); F5_STEP(2u, a2); F5_STEP(3u, a3);
    F5_STEP(4u, a4); F5_STEP(5u, a5); F5_STEP(6u, a6); F5_STEP(7u, a7);,
    out_bx4[b_start + 0u][rr] = hsum16_ps(a0);
    out_bx4[b_start + 1u][rr] = hsum16_ps(a1);
    out_bx4[b_start + 2u][rr] = hsum16_ps(a2);
    out_bx4[b_start + 3u][rr] = hsum16_ps(a3);
    out_bx4[b_start + 4u][rr] = hsum16_ps(a4);
    out_bx4[b_start + 5u][rr] = hsum16_ps(a5);
    out_bx4[b_start + 6u][rr] = hsum16_ps(a6);
    out_bx4[b_start + 7u][rr] = hsum16_ps(a7);)

#undef F5_STEP
#undef DEFINE_Q6K_4ROWS_SPEC_U8_F5

AIAH_API void
dot_q6_k_4rows_spec_u8_f5_avx512_vnni(const uint8_t *__restrict__ base,
                                      size_t row_bytes, unsigned width,
                                      unsigned batch_n, const uint8_t *next_p0,
                                      size_t next_row_bytes,
                                      float (*__restrict__ out_bx4)[4]) {
  (void)next_row_bytes;
  unsigned nb = width / 256u;
  switch (batch_n) {
  case 1u:
    dot_q6_k_4rows_spec_u8_f5_n1(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 2u:
    dot_q6_k_4rows_spec_u8_f5_n2(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 3u:
    dot_q6_k_4rows_spec_u8_f5_n3(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 4u:
    dot_q6_k_4rows_spec_u8_f5_n4(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 5u:
    dot_q6_k_4rows_spec_u8_f5_n5(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 6u:
    dot_q6_k_4rows_spec_u8_f5_n6(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 7u:
    dot_q6_k_4rows_spec_u8_f5_n7(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  case 8u:
    dot_q6_k_4rows_spec_u8_f5_n8(base, row_bytes, nb, 0u, next_p0, out_bx4);
    return;
  default: {
    dot_q6_k_4rows_spec_u8_f5_n8(base, row_bytes, nb, 0u, base, out_bx4);
    unsigned rem = batch_n - 8u;
    switch (rem) {
    case 1u:
      dot_q6_k_4rows_spec_u8_f5_n1(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    case 2u:
      dot_q6_k_4rows_spec_u8_f5_n2(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    case 3u:
      dot_q6_k_4rows_spec_u8_f5_n3(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    case 4u:
      dot_q6_k_4rows_spec_u8_f5_n4(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    case 5u:
      dot_q6_k_4rows_spec_u8_f5_n5(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    case 6u:
      dot_q6_k_4rows_spec_u8_f5_n6(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    case 7u:
      dot_q6_k_4rows_spec_u8_f5_n7(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    default:
      dot_q6_k_4rows_spec_u8_f5_n8(base, row_bytes, nb, 8u, next_p0, out_bx4);
      break;
    }
    return;
  }
  }
}
#endif

// Legacy i8-activation 4-row x (1..16)-token AVX-512 VNNI speculative verify
// microkernel (called only when quant_batch_u8_act == 0).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_spec_i8_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                   unsigned width, unsigned batch_n,
                                   const uint8_t *next_p0,
                                   size_t next_row_bytes,
                                   float out_bx4[][4]) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i zero = _mm512_setzero_si512();
  const __m256i neg32 = _mm256_set1_epi16(-32);
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  float tot_mem[16][4] __attribute__((aligned(16)));
  for (unsigned b = 0; b < batch_n; b++)
    _mm_store_ps(tot_mem[b], _mm_setzero_ps());
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    int32_t sums[16][4] __attribute__((aligned(16)));
    const uint8_t *ptrs[4] = {p0, p1, p2, p3};
#pragma clang loop unroll(disable)
    for (unsigned rr = 0; rr < 4u; rr++) {
      const uint8_t *pr = ptrs[rr];
      __m512i sq01, sq23, u12_0, u34_0, u12_1, u34_1;
      __m256i sc16;
      q6k_vnni_expand_scales((const int8_t *)(pr + 192), &sq01, &sq23, &sc16);
      __m256i scm = _mm256_mullo_epi16(sc16, neg32);
      q6k_vnni_unpack_half(pr + 0, pr + 128, m4, m30, &u12_0, &u34_0);
      q6k_vnni_unpack_half(pr + 64, pr + 160, m4, m30, &u12_1, &u34_1);
      for (unsigned b = 0; b < batch_n; b++) {
        const int8_t *qsb = qs_row[b];
        __m512i acc = _mm512_zextsi256_si512(_mm256_madd_epi16(
            scm, _mm256_load_si256((const __m256i *)bs_row[b])));
        acc = _mm512_dpwssd_epi32(
            acc,
            _mm512_packs_epi32(
                _mm512_dpbusd_epi32(zero, u12_0,
                                    _mm512_load_si512((const void *)(qsb + 0))),
                _mm512_dpbusd_epi32(
                    zero, u34_0, _mm512_load_si512((const void *)(qsb + 64)))),
            sq01);
        acc = _mm512_dpwssd_epi32(
            acc,
            _mm512_packs_epi32(
                _mm512_dpbusd_epi32(
                    zero, u12_1, _mm512_load_si512((const void *)(qsb + 128))),
                _mm512_dpbusd_epi32(
                    zero, u34_1, _mm512_load_si512((const void *)(qsb + 192)))),
            sq23);
        sums[b][rr] = hsum4_lane_epi32_lo(fold512_to_128_epi32(acc));
      }
    }
    for (unsigned b = 0; b < batch_n; b++) {
      __m128 cur = _mm_load_ps(tot_mem[b]);
      _mm_store_ps(tot_mem[b],
                   _mm_fmadd_ps(_mm_mul_ps(dw4, _mm_set1_ps(d_row[b])),
                                _mm_cvtepi32_ps(_mm_load_si128(
                                    (const __m128i *)sums[b])),
                                cur));
    }
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  for (unsigned b = 0; b < batch_n; b++)
    _mm_storeu_ps(out_bx4[b], _mm_load_ps(tot_mem[b]));
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
    const uint8_t *base, size_t row_bytes, unsigned width,
    const uint8_t *active_idx, unsigned active_n, const uint8_t *next_p0,
    size_t next_row_bytes, float out_kx4[][4]) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i zero = _mm512_setzero_si512();
  const __m256i neg32 = _mm256_set1_epi16(-32);
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  float tot_mem[16][4] __attribute__((aligned(16)));
  for (unsigned k = 0u; k < active_n; k++)
    _mm_store_ps(tot_mem[k], _mm_setzero_ps());
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q6k_block_l2(p0 + 210 * 4);
      prefetch_q6k_block_l2(p1 + 210 * 4);
      prefetch_q6k_block_l2(p2 + 210 * 4);
      prefetch_q6k_block_l2(p3 + 210 * 4);
    } else if (next_p0) {
      size_t noff = (size_t)(bi + 4u - nb) * 210u;
      prefetch_q6k_block_l2(next_p0 + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 2u + noff);
      prefetch_q6k_block_l2(next_p0 + next_row_bytes * 3u + noff);
    }
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    uint16_t d0b, d1b, d2b, d3b;
    __builtin_memcpy(&d0b, p0 + 208, sizeof(d0b));
    __builtin_memcpy(&d1b, p1 + 208, sizeof(d1b));
    __builtin_memcpy(&d2b, p2 + 208, sizeof(d2b));
    __builtin_memcpy(&d3b, p3 + 208, sizeof(d3b));
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    int32_t sums[16][4] __attribute__((aligned(16)));
    const uint8_t *ptrs[4] = {p0, p1, p2, p3};
#pragma clang loop unroll(disable)
    for (unsigned rr = 0u; rr < 4u; rr++) {
      const uint8_t *pr = ptrs[rr];
      __m512i sq01, sq23, u12_0, u34_0, u12_1, u34_1;
      __m256i sc16;
      q6k_vnni_expand_scales((const int8_t *)(pr + 192), &sq01, &sq23, &sc16);
      __m256i scm = _mm256_mullo_epi16(sc16, neg32);
      q6k_vnni_unpack_half(pr + 0, pr + 128, m4, m30, &u12_0, &u34_0);
      q6k_vnni_unpack_half(pr + 64, pr + 160, m4, m30, &u12_1, &u34_1);
      for (unsigned k = 0u; k < active_n; k++) {
        unsigned b = active_idx[k];
        const int8_t *qsb = qs_row[b];
        __m512i acc = _mm512_zextsi256_si512(_mm256_madd_epi16(
            scm, _mm256_load_si256((const __m256i *)bs_row[b])));
        acc = _mm512_dpwssd_epi32(
            acc,
            _mm512_packs_epi32(
                _mm512_dpbusd_epi32(zero, u12_0,
                                    _mm512_load_si512((const void *)(qsb + 0))),
                _mm512_dpbusd_epi32(
                    zero, u34_0, _mm512_load_si512((const void *)(qsb + 64)))),
            sq01);
        acc = _mm512_dpwssd_epi32(
            acc,
            _mm512_packs_epi32(
                _mm512_dpbusd_epi32(
                    zero, u12_1, _mm512_load_si512((const void *)(qsb + 128))),
                _mm512_dpbusd_epi32(
                    zero, u34_1, _mm512_load_si512((const void *)(qsb + 192)))),
            sq23);
        sums[k][rr] = hsum4_lane_epi32_lo(fold512_to_128_epi32(acc));
      }
    }
    for (unsigned k = 0u; k < active_n; k++) {
      unsigned b = active_idx[k];
      __m128 cur = _mm_load_ps(tot_mem[k]);
      _mm_store_ps(tot_mem[k],
                   _mm_fmadd_ps(_mm_mul_ps(dw4, _mm_set1_ps(d_row[b])),
                                _mm_cvtepi32_ps(_mm_load_si128(
                                    (const __m128i *)sums[k])),
                                cur));
    }
    p0 += 210;
    p1 += 210;
    p2 += 210;
    p3 += 210;
  }
  for (unsigned k = 0u; k < active_n; k++)
    _mm_storeu_ps(out_kx4[k], _mm_load_ps(tot_mem[k]));
}

// Dedicated 5-VNNI-uop quad-interleaved 2-row x 4-token prefill microkernel:
// Zero bsums loads, zero runtime branch, zero vpxord, zero scalar B0 bias,
// __restrict__ pointers, 256-bit YMM FP32 epilogue, 0 stack spills.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_quad_2rows_u8_impl(const uint8_t *__restrict__ p0,
                       const uint8_t *__restrict__ p1,
                       const int8_t (*__restrict__ qs_row)[256],
                       const float *__restrict__ d_row, unsigned b_start,
                       unsigned b_end, int first_bi, float *__restrict__ out0,
                       float *__restrict__ out1) {
  __m512i w0_0, w0_1, w0_2, w0_3, nb0_01, nb0_23, sq0;
  __m512i w1_0, w1_1, w1_2, w1_3, nb1_01, nb1_23, sq1;
  float dw0, dw1;
  q6k_vnni_unpack_quad_u8(p0, &w0_0, &w0_1, &w0_2, &w0_3, &nb0_01, &nb0_23,
                          &sq0, &dw0);
  q6k_vnni_unpack_quad_u8(p1, &w1_0, &w1_1, &w1_2, &w1_3, &nb1_01, &nb1_23,
                          &sq1, &dw1);
  const __m256 dw8 = _mm256_setr_ps(dw0, dw0, dw0, dw0, dw1, dw1, dw1, dw1);

#define Q6K_QUAD_2ROWS_2TOK_SUM(tb0, tb1, s4_out)                              \
  do {                                                                         \
    const int8_t *q0_ = qs_row[(tb0)];                                         \
    const int8_t *q1_ = qs_row[(tb1)];                                         \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i a00_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a10_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    __m512i a00_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a10_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p00_ = _mm512_madd_epi16(_mm512_packs_epi32(a00_01, a00_23), sq0); \
    __m512i p10_ = _mm512_madd_epi16(_mm512_packs_epi32(a10_01, a10_23), sq1); \
    x0_ = _mm512_load_si512((const void *)(q1_ + 0));                          \
    x1_ = _mm512_load_si512((const void *)(q1_ + 64));                         \
    __m512i a01_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0_, w0_0), x1_, w0_1);\
    __m512i a11_01 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0_, w1_0), x1_, w1_1);\
    x0_ = _mm512_load_si512((const void *)(q1_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q1_ + 192));                        \
    __m512i a01_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0_, w0_2), x1_, w0_3);\
    __m512i a11_23 =                                                           \
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0_, w1_2), x1_, w1_3);\
    __m512i p01_ = _mm512_madd_epi16(_mm512_packs_epi32(a01_01, a01_23), sq0); \
    __m512i p11_ = _mm512_madd_epi16(_mm512_packs_epi32(a11_01, a11_23), sq1); \
    (s4_out) = hsum4x16_512_epi32(p00_, p01_, p10_, p11_);                     \
  } while (0)

  unsigned b = b_start;
  for (; b + 3u < b_end; b += 4u) {
    __m128i s01, s23;
    Q6K_QUAD_2ROWS_2TOK_SUM(b + 0u, b + 1u, s01);
    Q6K_QUAD_2ROWS_2TOK_SUM(b + 2u, b + 3u, s23);
    __m128i sr0 = _mm_unpacklo_epi64(s01, s23);
    __m128i sr1 = _mm_unpackhi_epi64(s01, s23);
    __m256 fs8 = _mm256_cvtepi32_ps(
        _mm256_inserti128_si256(_mm256_zextsi128_si256(sr0), sr1, 1));
    __m256 d8 = _mm256_broadcast_ps((const __m128 *)(d_row + b));
    __m256 scale8 = _mm256_mul_ps(dw8, d8);
    __m256 res8;
    if (first_bi) {
      res8 = _mm256_mul_ps(scale8, fs8);
    } else {
      __m256 cur8 = _mm256_insertf128_ps(
          _mm256_zextps128_ps256(_mm_loadu_ps(out0 + b)),
          _mm_loadu_ps(out1 + b), 1);
      res8 = _mm256_fmadd_ps(scale8, fs8, cur8);
    }
    _mm_storeu_ps(out0 + b, _mm256_castps256_ps128(res8));
    _mm_storeu_ps(out1 + b, _mm256_extractf128_ps(res8, 1));
  }
  for (; b + 1u < b_end; b += 2u) {
    __m128i s4;
    Q6K_QUAD_2ROWS_2TOK_SUM(b + 0u, b + 1u, s4);
    __m128 fs4 = _mm_cvtepi32_ps(s4);
    __m128 d2 = _mm_castpd_ps(_mm_set1_pd(*(const double *)(d_row + b)));
    __m128 dw4 = _mm_setr_ps(dw0, dw0, dw1, dw1);
    __m128 dw_d2 = _mm_mul_ps(dw4, d2);
    __m128 res;
    if (first_bi) {
      res = _mm_mul_ps(dw_d2, fs4);
    } else {
      __m128 cur = _mm_setzero_ps();
      cur = _mm_loadl_pi(cur, (const __m64 *)(out0 + b));
      cur = _mm_loadh_pi(cur, (const __m64 *)(out1 + b));
      res = _mm_fmadd_ps(dw_d2, fs4, cur);
    }
    _mm_storel_pi((__m64 *)(out0 + b), res);
    _mm_storeh_pi((__m64 *)(out1 + b), res);
  }
#undef Q6K_QUAD_2ROWS_2TOK_SUM
  if (b < b_end) {
    const int8_t *qsb = qs_row[b];
    __m512i x0 = _mm512_load_si512((const void *)(qsb + 0));
    __m512i x1 = _mm512_load_si512((const void *)(qsb + 64));
    __m512i a0_01 =
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_01, x0, w0_0), x1, w0_1);
    __m512i a1_01 =
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_01, x0, w1_0), x1, w1_1);
    x0 = _mm512_load_si512((const void *)(qsb + 128));
    x1 = _mm512_load_si512((const void *)(qsb + 192));
    __m512i a0_23 =
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0_23, x0, w0_2), x1, w0_3);
    __m512i a1_23 =
        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1_23, x0, w1_2), x1, w1_3);
    __m512i p0v = _mm512_madd_epi16(_mm512_packs_epi32(a0_01, a0_23), sq0);
    __m512i p1v = _mm512_madd_epi16(_mm512_packs_epi32(a1_01, a1_23), sq1);
    __m128i s01 = hsum2x16_512_epi32(p0v, p1v);
    int32_t s0 = _mm_cvtsi128_si32(s01);
    int32_t s1 = _mm_extract_epi32(s01, 1);
    float db = d_row[b];
    if (first_bi) {
      out0[b] = (dw0 * db) * (float)s0;
      out1[b] = (dw1 * db) * (float)s1;
    } else {
      out0[b] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw0 * db),
                                           _mm_set_ss((float)s0),
                                           _mm_set_ss(out0[b])));
      out1[b] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw1 * db),
                                           _mm_set_ss((float)s1),
                                           _mm_set_ss(out1[b])));
    }
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q6k_quad_2rows_u8_first(const uint8_t *__restrict__ p0,
                        const uint8_t *__restrict__ p1,
                        const int8_t (*__restrict__ qs_row)[256],
                        const float *__restrict__ d_row, unsigned b_start,
                        unsigned b_end, float *__restrict__ out0,
                        float *__restrict__ out1) {
  q6k_quad_2rows_u8_impl(p0, p1, qs_row, d_row, b_start, b_end, 1, out0, out1);
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q6k_quad_2rows_u8_acc(const uint8_t *__restrict__ p0,
                      const uint8_t *__restrict__ p1,
                      const int8_t (*__restrict__ qs_row)[256],
                      const float *__restrict__ d_row, unsigned b_start,
                      unsigned b_end, float *__restrict__ out0,
                      float *__restrict__ out1) {
  q6k_quad_2rows_u8_impl(p0, p1, qs_row, d_row, b_start, b_end, 0, out0, out1);
}

#if AIAH_ENABLE_AVX512_DUAL_FMA
// B2 Intel Port-5 FMA 0x4B400000 magic-bias 2-row x 4-token prefill microkernel:
// 4x Port-0 vpdpbusd (down from 5 Port-0 uops) + Port-5 FMA magic-bias scaling
// + 13-insn hsum4x16_512_ps (exact 16 P0 / 15 P5 balance = 4.0 cyc/block-dot).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_quad_2rows_u8_f5_impl(const uint8_t *__restrict__ p0,
                          const uint8_t *__restrict__ p1,
                          const int8_t (*__restrict__ qs_row)[256],
                          const float *__restrict__ d_row, unsigned b_start,
                          unsigned b_end, int first_bi,
                          float *__restrict__ out0, float *__restrict__ out1) {
  __m512i w0_0, w0_1, w0_2, w0_3, nb0;
  __m512i w1_0, w1_1, w1_2, w1_3, nb1;
  __m512 sc0, neg0, sc1, neg1;
  float dw0, dw1;
  q6k_vnni_unpack_quad_u8_f5(p0, &w0_0, &w0_1, &w0_2, &w0_3, &nb0, &sc0, &neg0,
                             &dw0);
  q6k_vnni_unpack_quad_u8_f5(p1, &w1_0, &w1_1, &w1_2, &w1_3, &nb1, &sc1, &neg1,
                             &dw1);
  const __m256 dw8 = _mm256_setr_ps(dw0, dw0, dw0, dw0, dw1, dw1, dw1, dw1);

#define Q6K_F5_2ROWS_2TOK_SUM(tb0, tb1, s4_out)                                \
  do {                                                                         \
    const int8_t *q0_ = qs_row[(tb0)];                                         \
    const int8_t *q1_ = qs_row[(tb1)];                                         \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    __m512i i00_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0, x0_, w0_0),    \
                                       x1_, w0_1);                             \
    __m512i i10_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1, x0_, w1_0),    \
                                       x1_, w1_1);                             \
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    i00_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(i00_, x0_, w0_2), x1_,      \
                               w0_3);                                          \
    i10_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(i10_, x0_, w1_2), x1_,      \
                               w1_3);                                          \
    __m512 p00_ = _mm512_fmadd_ps(sc0, _mm512_castsi512_ps(i00_), neg0);       \
    __m512 p10_ = _mm512_fmadd_ps(sc1, _mm512_castsi512_ps(i10_), neg1);       \
    x0_ = _mm512_load_si512((const void *)(q1_ + 0));                          \
    x1_ = _mm512_load_si512((const void *)(q1_ + 64));                         \
    __m512i i01_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb0, x0_, w0_0),    \
                                       x1_, w0_1);                             \
    __m512i i11_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb1, x0_, w1_0),    \
                                       x1_, w1_1);                             \
    x0_ = _mm512_load_si512((const void *)(q1_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q1_ + 192));                        \
    i01_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(i01_, x0_, w0_2), x1_,      \
                               w0_3);                                          \
    i11_ = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(i11_, x0_, w1_2), x1_,      \
                               w1_3);                                          \
    __m512 p01_ = _mm512_fmadd_ps(sc0, _mm512_castsi512_ps(i01_), neg0);       \
    __m512 p11_ = _mm512_fmadd_ps(sc1, _mm512_castsi512_ps(i11_), neg1);       \
    (s4_out) = hsum4x16_512_ps(p00_, p01_, p10_, p11_);                        \
  } while (0)

  unsigned b = b_start;
  for (; b + 3u < b_end; b += 4u) {
    __m128 s01, s23;
    Q6K_F5_2ROWS_2TOK_SUM(b + 0u, b + 1u, s01);
    Q6K_F5_2ROWS_2TOK_SUM(b + 2u, b + 3u, s23);
    __m128 sr0 = _mm_shuffle_ps(s01, s23, 0x44);
    __m128 sr1 = _mm_shuffle_ps(s01, s23, 0xee);
    __m256 fs8 = _mm256_insertf128_ps(_mm256_zextps128_ps256(sr0), sr1, 1);
    __m256 d8 = _mm256_broadcast_ps((const __m128 *)(d_row + b));
    __m256 scale8 = _mm256_mul_ps(dw8, d8);
    __m256 res8;
    if (first_bi) {
      res8 = _mm256_mul_ps(scale8, fs8);
    } else {
      __m256 cur8 = _mm256_insertf128_ps(
          _mm256_zextps128_ps256(_mm_loadu_ps(out0 + b)),
          _mm_loadu_ps(out1 + b), 1);
      res8 = _mm256_fmadd_ps(scale8, fs8, cur8);
    }
    _mm_storeu_ps(out0 + b, _mm256_castps256_ps128(res8));
    _mm_storeu_ps(out1 + b, _mm256_extractf128_ps(res8, 1));
  }
  for (; b + 1u < b_end; b += 2u) {
    __m128 fs4;
    Q6K_F5_2ROWS_2TOK_SUM(b + 0u, b + 1u, fs4);
    __m128 d2 = _mm_castpd_ps(_mm_set1_pd(*(const double *)(d_row + b)));
    __m128 dw4 = _mm_setr_ps(dw0, dw0, dw1, dw1);
    __m128 dw_d2 = _mm_mul_ps(dw4, d2);
    __m128 res;
    if (first_bi) {
      res = _mm_mul_ps(dw_d2, fs4);
    } else {
      __m128 cur = _mm_setzero_ps();
      cur = _mm_loadl_pi(cur, (const __m64 *)(out0 + b));
      cur = _mm_loadh_pi(cur, (const __m64 *)(out1 + b));
      res = _mm_fmadd_ps(dw_d2, fs4, cur);
    }
    _mm_storel_pi((__m64 *)(out0 + b), res);
    _mm_storeh_pi((__m64 *)(out1 + b), res);
  }
#undef Q6K_F5_2ROWS_2TOK_SUM
  if (b < b_end) {
    const int8_t *qsb = qs_row[b];
    __m512i x0 = _mm512_load_si512((const void *)(qsb + 0));
    __m512i x1 = _mm512_load_si512((const void *)(qsb + 64));
    __m512i x2 = _mm512_load_si512((const void *)(qsb + 128));
    __m512i x3 = _mm512_load_si512((const void *)(qsb + 192));
    float s0 = hsum16_ps(
        q6k_quad_u8_f5_dot_block(w0_0, w0_1, w0_2, w0_3, nb0, sc0, neg0, x0, x1,
                                 x2, x3));
    float s1 = hsum16_ps(
        q6k_quad_u8_f5_dot_block(w1_0, w1_1, w1_2, w1_3, nb1, sc1, neg1, x0, x1,
                                 x2, x3));
    float db = d_row[b];
    if (first_bi) {
      out0[b] = (dw0 * db) * s0;
      out1[b] = (dw1 * db) * s1;
    } else {
      out0[b] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw0 * db), _mm_set_ss(s0),
                                           _mm_set_ss(out0[b])));
      out1[b] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw1 * db), _mm_set_ss(s1),
                                           _mm_set_ss(out1[b])));
    }
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q6k_quad_2rows_u8_f5_first(const uint8_t *__restrict__ p0,
                           const uint8_t *__restrict__ p1,
                           const int8_t (*__restrict__ qs_row)[256],
                           const float *__restrict__ d_row, unsigned b_start,
                           unsigned b_end, float *__restrict__ out0,
                           float *__restrict__ out1) {
  q6k_quad_2rows_u8_f5_impl(p0, p1, qs_row, d_row, b_start, b_end, 1, out0,
                            out1);
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q6k_quad_2rows_u8_f5_acc(const uint8_t *__restrict__ p0,
                         const uint8_t *__restrict__ p1,
                         const int8_t (*__restrict__ qs_row)[256],
                         const float *__restrict__ d_row, unsigned b_start,
                         unsigned b_end, float *__restrict__ out0,
                         float *__restrict__ out1) {
  q6k_quad_2rows_u8_f5_impl(p0, p1, qs_row, d_row, b_start, b_end, 0, out0,
                            out1);
}
#endif

// Legacy i8-activation Direct-to-ZMM 2-row x 4-token vpdpbusd Q6_K kernel
// (used only when quant_batch_u8_act == 0).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q6k_vpdpbusd_2rows_direct_impl(const uint8_t *__restrict__ p0,
                               const uint8_t *__restrict__ p1,
                               const int8_t (*__restrict__ qs_row)[256],
                               const int16_t (*__restrict__ bs_row)[16],
                               const float *__restrict__ d_row,
                               unsigned b_start, unsigned b_end, int first_bi,
                               float *__restrict__ out0,
                               float *__restrict__ out1) {
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i zero = _mm512_setzero_si512();

  __m512i u0_0, u0_1, u0_2, u0_3;
  __m512i u1_0, u1_1, u1_2, u1_3;
  q6k_vnni_unpack_half(p0 + 0, p0 + 128, m4, m30, &u0_0, &u0_1);
  q6k_vnni_unpack_half(p0 + 64, p0 + 160, m4, m30, &u0_2, &u0_3);
  q6k_vnni_unpack_half(p1 + 0, p1 + 128, m4, m30, &u1_0, &u1_1);
  q6k_vnni_unpack_half(p1 + 64, p1 + 160, m4, m30, &u1_2, &u1_3);

  __m512i sq01_0, sq23_0, sq01_1, sq23_1;
  __m256i scm0, scm1;
  q6k_vnni_expand_scales((const int8_t *)(p0 + 192), &sq01_0, &sq23_0, &scm0);
  q6k_vnni_expand_scales((const int8_t *)(p1 + 192), &sq01_1, &sq23_1, &scm1);
  const __m256i neg32 = _mm256_set1_epi16(-32);
  scm0 = _mm256_mullo_epi16(scm0, neg32);
  scm1 = _mm256_mullo_epi16(scm1, neg32);
  const __m512i scm01 = _mm512_inserti64x4(_mm512_castsi256_si512(scm0), scm1, 1);

  uint16_t d0_bits, d1_bits;
  __builtin_memcpy(&d0_bits, p0 + 208, sizeof(d0_bits));
  __builtin_memcpy(&d1_bits, p1 + 208, sizeof(d1_bits));
  const float dw0 = f16_to_f32_f16c(d0_bits);
  const float dw1 = f16_to_f32_f16c(d1_bits);
  const __m256 dw8 = _mm256_setr_ps(dw0, dw0, dw0, dw0, dw1, dw1, dw1, dw1);

#define Q6K_2ROWS_2TOK_SUM(tb0, tb1, s4_out)                                   \
  do {                                                                         \
    __m512i m0_ = _mm512_madd_epi16(                                           \
        scm01, _mm512_broadcast_i64x4(                                         \
                   _mm256_load_si256((const __m256i *)bs_row[(tb0)])));        \
    __m512i m1_ = _mm512_madd_epi16(                                           \
        scm01, _mm512_broadcast_i64x4(                                         \
                   _mm256_load_si256((const __m256i *)bs_row[(tb1)])));        \
    __m512i a00_ = _mm512_inserti64x4(zero, _mm512_castsi512_si256(m0_), 0);   \
    __m512i a10_ = _mm512_zextsi256_si512(_mm512_extracti64x4_epi64(m0_, 1));  \
    __m512i a01_ = _mm512_inserti64x4(zero, _mm512_castsi512_si256(m1_), 0);   \
    __m512i a11_ = _mm512_zextsi256_si512(_mm512_extracti64x4_epi64(m1_, 1));  \
    const int8_t *q0_ = qs_row[(tb0)];                                         \
    const int8_t *q1_ = qs_row[(tb1)];                                         \
    __m512i x0_ = _mm512_load_si512((const void *)(q0_ + 0));                  \
    __m512i x1_ = _mm512_load_si512((const void *)(q0_ + 64));                 \
    a00_ = _mm512_dpwssd_epi32(                                                \
        a00_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0_0, x0_),               \
                           _mm512_dpbusd_epi32(zero, u0_1, x1_)),              \
        sq01_0);                                                               \
    a10_ = _mm512_dpwssd_epi32(                                                \
        a10_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u1_0, x0_),               \
                           _mm512_dpbusd_epi32(zero, u1_1, x1_)),              \
        sq01_1);                                                               \
    x0_ = _mm512_load_si512((const void *)(q1_ + 0));                          \
    x1_ = _mm512_load_si512((const void *)(q1_ + 64));                         \
    a01_ = _mm512_dpwssd_epi32(                                                \
        a01_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0_0, x0_),               \
                           _mm512_dpbusd_epi32(zero, u0_1, x1_)),              \
        sq01_0);                                                               \
    a11_ = _mm512_dpwssd_epi32(                                                \
        a11_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u1_0, x0_),               \
                           _mm512_dpbusd_epi32(zero, u1_1, x1_)),              \
        sq01_1);                                                               \
    x0_ = _mm512_load_si512((const void *)(q0_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q0_ + 192));                        \
    a00_ = _mm512_dpwssd_epi32(                                                \
        a00_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0_2, x0_),               \
                           _mm512_dpbusd_epi32(zero, u0_3, x1_)),              \
        sq23_0);                                                               \
    a10_ = _mm512_dpwssd_epi32(                                                \
        a10_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u1_2, x0_),               \
                           _mm512_dpbusd_epi32(zero, u1_3, x1_)),              \
        sq23_1);                                                               \
    x0_ = _mm512_load_si512((const void *)(q1_ + 128));                        \
    x1_ = _mm512_load_si512((const void *)(q1_ + 192));                        \
    a01_ = _mm512_dpwssd_epi32(                                                \
        a01_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0_2, x0_),               \
                           _mm512_dpbusd_epi32(zero, u0_3, x1_)),              \
        sq23_0);                                                               \
    a11_ = _mm512_dpwssd_epi32(                                                \
        a11_,                                                                  \
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u1_2, x0_),               \
                           _mm512_dpbusd_epi32(zero, u1_3, x1_)),              \
        sq23_1);                                                               \
    (s4_out) = hsum4x16_512_epi32(a00_, a01_, a10_, a11_);                     \
  } while (0)

  unsigned b = b_start;
  for (; b + 3u < b_end; b += 4u) {
    __m128i s01, s23;
    Q6K_2ROWS_2TOK_SUM(b + 0u, b + 1u, s01);
    Q6K_2ROWS_2TOK_SUM(b + 2u, b + 3u, s23);
    __m128i sr0 = _mm_unpacklo_epi64(s01, s23);
    __m128i sr1 = _mm_unpackhi_epi64(s01, s23);
    __m256 fs8 = _mm256_cvtepi32_ps(
        _mm256_inserti128_si256(_mm256_zextsi128_si256(sr0), sr1, 1));
    __m256 d8 = _mm256_broadcast_ps((const __m128 *)(d_row + b));
    __m256 scale8 = _mm256_mul_ps(dw8, d8);
    __m256 res8;
    if (first_bi) {
      res8 = _mm256_mul_ps(scale8, fs8);
    } else {
      __m256 cur8 = _mm256_insertf128_ps(
          _mm256_zextps128_ps256(_mm_loadu_ps(out0 + b)),
          _mm_loadu_ps(out1 + b), 1);
      res8 = _mm256_fmadd_ps(scale8, fs8, cur8);
    }
    _mm_storeu_ps(out0 + b, _mm256_castps256_ps128(res8));
    _mm_storeu_ps(out1 + b, _mm256_extractf128_ps(res8, 1));
  }
  for (; b + 1u < b_end; b += 2u) {
    __m128i s4;
    Q6K_2ROWS_2TOK_SUM(b + 0u, b + 1u, s4);
    __m128 fs4 = _mm_cvtepi32_ps(s4);
    __m128 d2 = _mm_castpd_ps(_mm_set1_pd(*(const double *)(d_row + b)));
    __m128 dw4 = _mm_setr_ps(dw0, dw0, dw1, dw1);
    __m128 dw_d2 = _mm_mul_ps(dw4, d2);
    __m128 res;
    if (first_bi) {
      res = _mm_mul_ps(dw_d2, fs4);
    } else {
      __m128 cur = _mm_setzero_ps();
      cur = _mm_loadl_pi(cur, (const __m64 *)(out0 + b));
      cur = _mm_loadh_pi(cur, (const __m64 *)(out1 + b));
      res = _mm_fmadd_ps(dw_d2, fs4, cur);
    }
    _mm_storel_pi((__m64 *)(out0 + b), res);
    _mm_storeh_pi((__m64 *)(out1 + b), res);
  }
#undef Q6K_2ROWS_2TOK_SUM
  if (b < b_end) {
    __m512i m0 = _mm512_madd_epi16(
        scm01, _mm512_broadcast_i64x4(
                   _mm256_load_si256((const __m256i *)bs_row[b])));
    __m512i a0 = _mm512_inserti64x4(zero, _mm512_castsi512_si256(m0), 0);
    __m512i a1 = _mm512_zextsi256_si512(_mm512_extracti64x4_epi64(m0, 1));
    const int8_t *qsb = qs_row[b];
    __m512i qx0 = _mm512_load_si512((const void *)(qsb + 0));
    __m512i qx1 = _mm512_load_si512((const void *)(qsb + 64));
    a0 = _mm512_dpwssd_epi32(
        a0,
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0_0, qx0),
                           _mm512_dpbusd_epi32(zero, u0_1, qx1)),
        sq01_0);
    a1 = _mm512_dpwssd_epi32(
        a1,
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u1_0, qx0),
                           _mm512_dpbusd_epi32(zero, u1_1, qx1)),
        sq01_1);
    __m512i qx2 = _mm512_load_si512((const void *)(qsb + 128));
    __m512i qx3 = _mm512_load_si512((const void *)(qsb + 192));
    a0 = _mm512_dpwssd_epi32(
        a0,
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u0_2, qx2),
                           _mm512_dpbusd_epi32(zero, u0_3, qx3)),
        sq23_0);
    a1 = _mm512_dpwssd_epi32(
        a1,
        _mm512_packs_epi32(_mm512_dpbusd_epi32(zero, u1_2, qx2),
                           _mm512_dpbusd_epi32(zero, u1_3, qx3)),
        sq23_1);
    float bxd = d_row[b];
    float p0v =
        (dw0 * bxd) * (float)hsum4_lane_epi32_lo(fold512_to_128_epi32(a0));
    float p1v =
        (dw1 * bxd) * (float)hsum4_lane_epi32_lo(fold512_to_128_epi32(a1));
    out0[b] = first_bi ? p0v : (out0[b] + p0v);
    out1[b] = first_bi ? p1v : (out1[b] + p1v);
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q6k_vpdpbusd_2rows_direct_first(const uint8_t *p0, const uint8_t *p1,
                                const int8_t (*qs_row)[256],
                                const int16_t (*bs_row)[16], const float *d_row,
                                unsigned b_start, unsigned b_end, float *out0,
                                float *out1) {
  q6k_vpdpbusd_2rows_direct_impl(p0, p1, qs_row, bs_row, d_row, b_start, b_end,
                                 1, out0, out1);
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q6k_vpdpbusd_2rows_direct_acc(const uint8_t *p0, const uint8_t *p1,
                              const int8_t (*qs_row)[256],
                              const int16_t (*bs_row)[16], const float *d_row,
                              unsigned b_start, unsigned b_end, float *out0,
                              float *out1) {
  q6k_vpdpbusd_2rows_direct_impl(p0, p1, qs_row, bs_row, d_row, b_start, b_end,
                                 0, out0, out1);
}

// Single-row vpdpbusd Q6_K batch kernel (used for odd-row tails).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *out_vals) {
  unsigned nb = width / 256u;
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  if (quant_batch_u8_act) {
    for (unsigned bi = 0; bi < nb; bi++) {
      prefetch_q6k_block_l2(p + 210 * 3);
      __m512i w0, w1, w2, w3, nb01, nb23, sq;
      float dw;
      q6k_vnni_unpack_quad_u8(p, &w0, &w1, &w2, &w3, &nb01, &nb23, &sq, &dw);
      __m128 dw4 = _mm_set1_ps(dw);
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const float *d_row = act_q8_k_batch_d[bi];
      unsigned b = 0;
      for (; b + 3u < batch_n; b += 4u) {
        __m512i a0 = q6k_quad_u8_dot_block(
            w0, w1, w2, w3, nb01, nb23, sq,
            _mm512_load_si512((const void *)(qs_row[b + 0u] + 0)),
            _mm512_load_si512((const void *)(qs_row[b + 0u] + 64)),
            _mm512_load_si512((const void *)(qs_row[b + 0u] + 128)),
            _mm512_load_si512((const void *)(qs_row[b + 0u] + 192)));
        __m512i a1 = q6k_quad_u8_dot_block(
            w0, w1, w2, w3, nb01, nb23, sq,
            _mm512_load_si512((const void *)(qs_row[b + 1u] + 0)),
            _mm512_load_si512((const void *)(qs_row[b + 1u] + 64)),
            _mm512_load_si512((const void *)(qs_row[b + 1u] + 128)),
            _mm512_load_si512((const void *)(qs_row[b + 1u] + 192)));
        __m512i a2 = q6k_quad_u8_dot_block(
            w0, w1, w2, w3, nb01, nb23, sq,
            _mm512_load_si512((const void *)(qs_row[b + 2u] + 0)),
            _mm512_load_si512((const void *)(qs_row[b + 2u] + 64)),
            _mm512_load_si512((const void *)(qs_row[b + 2u] + 128)),
            _mm512_load_si512((const void *)(qs_row[b + 2u] + 192)));
        __m512i a3 = q6k_quad_u8_dot_block(
            w0, w1, w2, w3, nb01, nb23, sq,
            _mm512_load_si512((const void *)(qs_row[b + 3u] + 0)),
            _mm512_load_si512((const void *)(qs_row[b + 3u] + 64)),
            _mm512_load_si512((const void *)(qs_row[b + 3u] + 128)),
            _mm512_load_si512((const void *)(qs_row[b + 3u] + 192)));
        __m128i sums4 = hsum4x16_512_epi32(a0, a1, a2, a3);
        __m128 d4 = _mm_mul_ps(dw4, _mm_load_ps(d_row + b));
        _mm_storeu_ps(out_vals + b,
                      _mm_fmadd_ps(d4, _mm_cvtepi32_ps(sums4),
                                   _mm_loadu_ps(out_vals + b)));
      }
      for (; b < batch_n; b++) {
        __m512i a0 = q6k_quad_u8_dot_block(
            w0, w1, w2, w3, nb01, nb23, sq,
            _mm512_load_si512((const void *)(qs_row[b] + 0)),
            _mm512_load_si512((const void *)(qs_row[b] + 64)),
            _mm512_load_si512((const void *)(qs_row[b] + 128)),
            _mm512_load_si512((const void *)(qs_row[b] + 192)));
        int32_t s = hsum4_lane_epi32_lo(fold512_to_128_epi32(a0));
        out_vals[b] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw * d_row[b]),
                                                 _mm_set_ss((float)s),
                                                 _mm_set_ss(out_vals[b])));
      }
      p += 210;
    }
    return;
  }
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p + 210 * 3);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float dw = f16_to_f32_f16c(d_bits);
    __m128 dw4 = _mm_set1_ps(dw);
    __m512i u12_0, u34_0, u12_1, u34_1, sq01, sq23;
    __m256i sc16;
    q6k_vnni_unpack_half(p + 0, p + 128, m4, m30, &u12_0, &u34_0);
    q6k_vnni_unpack_half(p + 64, p + 160, m4, m30, &u12_1, &u34_1);
    q6k_vnni_expand_scales((const int8_t *)(p + 192), &sq01, &sq23, &sc16);
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    unsigned b = 0;
    for (; b + 3u < batch_n; b += 4u) {
      __m128i x0 = q6k_vnni_block_x4_loaded(
          u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
          _mm512_load_si512((const void *)(qs_row[b + 0u] + 0)),
          _mm512_load_si512((const void *)(qs_row[b + 0u] + 64)),
          _mm512_load_si512((const void *)(qs_row[b + 0u] + 128)),
          _mm512_load_si512((const void *)(qs_row[b + 0u] + 192)),
          _mm256_load_si256((const __m256i *)bs_row[b + 0u]));
      __m128i x1 = q6k_vnni_block_x4_loaded(
          u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
          _mm512_load_si512((const void *)(qs_row[b + 1u] + 0)),
          _mm512_load_si512((const void *)(qs_row[b + 1u] + 64)),
          _mm512_load_si512((const void *)(qs_row[b + 1u] + 128)),
          _mm512_load_si512((const void *)(qs_row[b + 1u] + 192)),
          _mm256_load_si256((const __m256i *)bs_row[b + 1u]));
      __m128i x2 = q6k_vnni_block_x4_loaded(
          u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
          _mm512_load_si512((const void *)(qs_row[b + 2u] + 0)),
          _mm512_load_si512((const void *)(qs_row[b + 2u] + 64)),
          _mm512_load_si512((const void *)(qs_row[b + 2u] + 128)),
          _mm512_load_si512((const void *)(qs_row[b + 2u] + 192)),
          _mm256_load_si256((const __m256i *)bs_row[b + 2u]));
      __m128i x3 = q6k_vnni_block_x4_loaded(
          u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
          _mm512_load_si512((const void *)(qs_row[b + 3u] + 0)),
          _mm512_load_si512((const void *)(qs_row[b + 3u] + 64)),
          _mm512_load_si512((const void *)(qs_row[b + 3u] + 128)),
          _mm512_load_si512((const void *)(qs_row[b + 3u] + 192)),
          _mm256_load_si256((const __m256i *)bs_row[b + 3u]));
      __m128i sums4 = hsum4x4_epi32(x0, x1, x2, x3);
      __m128 d4 = _mm_mul_ps(dw4, _mm_load_ps(d_row + b));
      _mm_storeu_ps(out_vals + b,
                    _mm_fmadd_ps(d4, _mm_cvtepi32_ps(sums4),
                                 _mm_loadu_ps(out_vals + b)));
    }
    for (; b < batch_n; b++) {
      __m128i x4 = q6k_vnni_block_x4_loaded(
          u12_0, u34_0, u12_1, u34_1, sq01, sq23, sc16,
          _mm512_load_si512((const void *)(qs_row[b] + 0)),
          _mm512_load_si512((const void *)(qs_row[b] + 64)),
          _mm512_load_si512((const void *)(qs_row[b] + 128)),
          _mm512_load_si512((const void *)(qs_row[b] + 192)),
          _mm256_load_si256((const __m256i *)bs_row[b]));
      out_vals[b] += (dw * d_row[b]) * (float)hsum4_lane_epi32_lo(x4);
    }
    p += 210;
  }
}

// 2-row vpdpbusd Q6_K batch kernel (used for 2-row tails).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_2rows_batch_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                 unsigned width, unsigned batch_n,
                                 float *out0, float *out1) {
  unsigned nb = width / 256u;
  if (quant_batch_u8_act) {
#if AIAH_ENABLE_AVX512_DUAL_FMA
    if (use_avx512_dual_fma) {
      for (unsigned bi = 0; bi < nb; bi++) {
        prefetch_q6k_block_l2(p0 + 210 * 3);
        prefetch_q6k_block_l2(p1 + 210 * 3);
        if (bi == 0u)
          q6k_quad_2rows_u8_f5_first(p0, p1, act_q8_k_qs[bi],
                                     act_q8_k_batch_d[bi], 0u, batch_n, out0,
                                     out1);
        else
          q6k_quad_2rows_u8_f5_acc(p0, p1, act_q8_k_qs[bi],
                                   act_q8_k_batch_d[bi], 0u, batch_n, out0,
                                   out1);
        p0 += 210;
        p1 += 210;
      }
      return;
    }
#endif
    for (unsigned bi = 0; bi < nb; bi++) {
      prefetch_q6k_block_l2(p0 + 210 * 3);
      prefetch_q6k_block_l2(p1 + 210 * 3);
      if (bi == 0u)
        q6k_quad_2rows_u8_first(p0, p1, act_q8_k_qs[bi], act_q8_k_batch_d[bi],
                                0u, batch_n, out0, out1);
      else
        q6k_quad_2rows_u8_acc(p0, p1, act_q8_k_qs[bi], act_q8_k_batch_d[bi],
                              0u, batch_n, out0, out1);
      p0 += 210;
      p1 += 210;
    }
    return;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    prefetch_q6k_block_l2(p0 + 210 * 3);
    prefetch_q6k_block_l2(p1 + 210 * 3);
    if (bi == 0u)
      q6k_vpdpbusd_2rows_direct_first(p0, p1, act_q8_k_qs[bi],
                                      act_q8_k_bsums[bi], act_q8_k_batch_d[bi],
                                      0u, batch_n, out0, out1);
    else
      q6k_vpdpbusd_2rows_direct_acc(p0, p1, act_q8_k_qs[bi], act_q8_k_bsums[bi],
                                    act_q8_k_batch_d[bi], 0u, batch_n, out0,
                                    out1);
    p0 += 210;
    p1 += 210;
  }
}

// K-outer (bi-outer) Q6_K GEMM:
// Hoists invariant strides/pointers and dispatches to B2 Port-5 FMA microkernel
// on Intel dual-512b FMA CPUs, with L1d-staggered act_q8_k_qs_banks (A3).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_tile_batch_avx512_vnni(const uint8_t *__restrict__ base,
                                size_t row_bytes, unsigned n_rows,
                                unsigned width, unsigned batch_n,
                                float out_tile[][AIAH_PREFILL_BATCH]) {
#if AIAH_MULTI_TU
  if (__builtin_expect(use_amx_int8, 0) && batch_n >= 16u &&
      (n_rows == 16u || n_rows == 8u)) {
    dot_q6_k_tile_batch_amx_int8(base, row_bytes, n_rows, width, batch_n,
                                 out_tile);
    return;
  }
#endif
  unsigned nb = width / 256u;
  if (quant_batch_u8_act) {
    const size_t rb2 = row_bytes * 2u;
#if AIAH_ENABLE_AVX512_DUAL_FMA
    const int dual_fma = use_avx512_dual_fma;
#endif
    const unsigned b_step = (batch_n <= 96u) ? batch_n : 64u;
    for (unsigned bi = 0; bi < nb; bi++) {
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const float *d_row = act_q8_k_batch_d[bi];
      const uint8_t *b_base = base + (size_t)bi * 210u;
      const uint8_t *b_next = b_base + 210u;
      int first_bi = (bi == 0u);
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
        const uint8_t *p0 = b_base;
        const uint8_t *p1 = b_base + row_bytes;
#pragma clang loop unroll(disable)
        for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
          if (b0 == 0u) {
            if (rr + 3u < n_rows) {
              prefetch_q6k_block_l2(p0 + rb2);
              prefetch_q6k_block_l2(p1 + rb2);
            } else if (bi + 1u < nb) {
              prefetch_q6k_block_l2(b_next);
              prefetch_q6k_block_l2(b_next + row_bytes);
            }
          }
#if AIAH_ENABLE_AVX512_DUAL_FMA
          if (dual_fma) {
            if (first_bi)
              q6k_quad_2rows_u8_f5_first(p0, p1, qs_row, d_row, b0, b_end,
                                         out_tile[rr + 0u], out_tile[rr + 1u]);
            else
              q6k_quad_2rows_u8_f5_acc(p0, p1, qs_row, d_row, b0, b_end,
                                       out_tile[rr + 0u], out_tile[rr + 1u]);
          } else
#endif
          {
            if (first_bi)
              q6k_quad_2rows_u8_impl(p0, p1, qs_row, d_row, b0, b_end, 1,
                                     out_tile[rr + 0u], out_tile[rr + 1u]);
            else
              q6k_quad_2rows_u8_impl(p0, p1, qs_row, d_row, b0, b_end, 0,
                                     out_tile[rr + 0u], out_tile[rr + 1u]);
          }
          p0 += rb2;
          p1 += rb2;
        }
      }
    }
    return;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    int first_bi = (bi == 0u);
    for (unsigned b0 = 0; b0 < batch_n; b0 += 64u) {
      unsigned b_end = b0 + 64u;
      if (b_end > batch_n)
        b_end = batch_n;
#pragma clang loop unroll(disable)
      for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
        const uint8_t *p0 = base + (size_t)(rr + 0u) * row_bytes + boff;
        const uint8_t *p1 = base + (size_t)(rr + 1u) * row_bytes + boff;
        if (b0 == 0u) {
          if (rr + 3u < n_rows) {
            prefetch_q6k_block_l2(p0 + row_bytes * 2u);
            prefetch_q6k_block_l2(p1 + row_bytes * 2u);
          } else if (bi + 1u < nb) {
            prefetch_q6k_block_l2(base + boff + 210u);
            prefetch_q6k_block_l2(base + row_bytes + boff + 210u);
          }
        }
        if (first_bi)
          q6k_vpdpbusd_2rows_direct_first(p0, p1, qs_row, bs_row, d_row, b0,
                                          b_end, out_tile[rr + 0u],
                                          out_tile[rr + 1u]);
        else
          q6k_vpdpbusd_2rows_direct_acc(p0, p1, qs_row, bs_row, d_row, b0,
                                        b_end, out_tile[rr + 0u],
                                        out_tile[rr + 1u]);
      }
    }
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q6_k_swiglu_tile_batch_avx512_vnni(const uint8_t *__restrict__ bg,
                                       size_t rbg,
                                       const uint8_t *__restrict__ bu,
                                       size_t rbu, unsigned n_rows,
                                       unsigned width, unsigned batch_n,
                                       float g_tile[][AIAH_PREFILL_BATCH],
                                       float u_tile[][AIAH_PREFILL_BATCH]) {
  unsigned nb = width / 256u;
  if (quant_batch_u8_act) {
    const size_t rbg2 = rbg * 2u;
    const size_t rbu2 = rbu * 2u;
#if AIAH_ENABLE_AVX512_DUAL_FMA
    const int dual_fma = use_avx512_dual_fma;
#endif
    const unsigned b_step = (batch_n <= 96u) ? batch_n : 64u;
    for (unsigned bi = 0; bi < nb; bi++) {
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const float *d_row = act_q8_k_batch_d[bi];
      const uint8_t *bg_base = bg + (size_t)bi * 210u;
      const uint8_t *bu_base = bu + (size_t)bi * 210u;
      int first_bi = (bi == 0u);
      for (unsigned b0 = 0; b0 < batch_n; b0 += b_step) {
        unsigned b_end = b0 + b_step;
        if (b_end > batch_n)
          b_end = batch_n;
        // Run all n_rows of bg (ffn_gate) first, then all n_rows of bu
        // (ffn_up): cuts active weight streams 4 -> 2 while keeping 100% L1d
        // qs_row[bi] reuse and 0-ULP identical math.
        const uint8_t *pg0 = bg_base;
        const uint8_t *pg1 = bg_base + rbg;
#pragma clang loop unroll(disable)
        for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
          if (b0 == 0u) {
            if (rr + 3u < n_rows) {
              prefetch_q6k_block_l2(pg0 + rbg2);
              prefetch_q6k_block_l2(pg1 + rbg2);
            } else {
              prefetch_q6k_block_l2(bu_base);
              prefetch_q6k_block_l2(bu_base + rbu);
            }
          }
#if AIAH_ENABLE_AVX512_DUAL_FMA
          if (dual_fma) {
            if (first_bi)
              q6k_quad_2rows_u8_f5_first(pg0, pg1, qs_row, d_row, b0, b_end,
                                         g_tile[rr + 0u], g_tile[rr + 1u]);
            else
              q6k_quad_2rows_u8_f5_acc(pg0, pg1, qs_row, d_row, b0, b_end,
                                       g_tile[rr + 0u], g_tile[rr + 1u]);
          } else
#endif
          {
            if (first_bi)
              q6k_quad_2rows_u8_impl(pg0, pg1, qs_row, d_row, b0, b_end, 1,
                                     g_tile[rr + 0u], g_tile[rr + 1u]);
            else
              q6k_quad_2rows_u8_impl(pg0, pg1, qs_row, d_row, b0, b_end, 0,
                                     g_tile[rr + 0u], g_tile[rr + 1u]);
          }
          pg0 += rbg2;
          pg1 += rbg2;
        }
        const uint8_t *pu0 = bu_base;
        const uint8_t *pu1 = bu_base + rbu;
#pragma clang loop unroll(disable)
        for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
          if (b0 == 0u) {
            if (rr + 3u < n_rows) {
              prefetch_q6k_block_l2(pu0 + rbu2);
              prefetch_q6k_block_l2(pu1 + rbu2);
            } else if (bi + 1u < nb) {
              prefetch_q6k_block_l2(bg_base + 210u);
              prefetch_q6k_block_l2(bg_base + rbg + 210u);
            }
          }
#if AIAH_ENABLE_AVX512_DUAL_FMA
          if (dual_fma) {
            if (first_bi)
              q6k_quad_2rows_u8_f5_first(pu0, pu1, qs_row, d_row, b0, b_end,
                                         u_tile[rr + 0u], u_tile[rr + 1u]);
            else
              q6k_quad_2rows_u8_f5_acc(pu0, pu1, qs_row, d_row, b0, b_end,
                                       u_tile[rr + 0u], u_tile[rr + 1u]);
          } else
#endif
          {
            if (first_bi)
              q6k_quad_2rows_u8_impl(pu0, pu1, qs_row, d_row, b0, b_end, 1,
                                     u_tile[rr + 0u], u_tile[rr + 1u]);
            else
              q6k_quad_2rows_u8_impl(pu0, pu1, qs_row, d_row, b0, b_end, 0,
                                     u_tile[rr + 0u], u_tile[rr + 1u]);
          }
          pu0 += rbu2;
          pu1 += rbu2;
        }
      }
    }
    return;
  }
  for (unsigned bi = 0; bi < nb; bi++) {
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    size_t boff = (size_t)bi * 210u;
    int first_bi = (bi == 0u);
    for (unsigned b0 = 0; b0 < batch_n; b0 += 64u) {
      unsigned b_end = b0 + 64u;
      if (b_end > batch_n)
        b_end = batch_n;
#pragma clang loop unroll(disable)
      for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
        const uint8_t *pg0 = bg + (size_t)(rr + 0u) * rbg + boff;
        const uint8_t *pg1 = bg + (size_t)(rr + 1u) * rbg + boff;
        const uint8_t *pu0 = bu + (size_t)(rr + 0u) * rbu + boff;
        const uint8_t *pu1 = bu + (size_t)(rr + 1u) * rbu + boff;
        if (b0 == 0u) {
          if (rr + 3u < n_rows) {
            prefetch_q6k_block_l2(pg0 + rbg * 2u);
            prefetch_q6k_block_l2(pg1 + rbg * 2u);
            prefetch_q6k_block_l2(pu0 + rbu * 2u);
            prefetch_q6k_block_l2(pu1 + rbu * 2u);
          } else if (bi + 1u < nb) {
            prefetch_q6k_block_l2(bg + boff + 210u);
            prefetch_q6k_block_l2(bg + rbg + boff + 210u);
            prefetch_q6k_block_l2(bu + boff + 210u);
            prefetch_q6k_block_l2(bu + rbu + boff + 210u);
          }
        }
        if (first_bi) {
          q6k_vpdpbusd_2rows_direct_first(pg0, pg1, qs_row, bs_row, d_row, b0,
                                          b_end, g_tile[rr + 0u],
                                          g_tile[rr + 1u]);
          q6k_vpdpbusd_2rows_direct_first(pu0, pu1, qs_row, bs_row, d_row, b0,
                                          b_end, u_tile[rr + 0u],
                                          u_tile[rr + 1u]);
        } else {
          q6k_vpdpbusd_2rows_direct_acc(pg0, pg1, qs_row, bs_row, d_row, b0,
                                        b_end, g_tile[rr + 0u],
                                        g_tile[rr + 1u]);
          q6k_vpdpbusd_2rows_direct_acc(pu0, pu1, qs_row, bs_row, d_row, b0,
                                        b_end, u_tile[rr + 0u],
                                        u_tile[rr + 1u]);
        }
      }
    }
  }
}
#endif
#else
extern float dot_q6_k_avx512_vnni_bx(const uint8_t *p, const BlockQ8K *bx_arr,
                                     unsigned width);
extern void dot_q6_k_4rows_strided_avx512_vnni(const uint8_t *__restrict__ base,
                                               size_t row_bytes, unsigned width,
                                               const uint8_t *next_p0,
                                               size_t next_row_bytes,
                                               float out4[4]);
extern void dot_q6_k_4rows_strided_avx512_vnni_bx(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *next_p0, size_t next_row_bytes, float out4[4],
    const BlockQ8K *bx);
extern void dot_q6_k_tile4_1tok_avx512_vnni(const Q6kTile4Blk *__restrict__ blk,
                                            unsigned width,
                                            const Q6kTile4Blk *next_blk,
                                            float out4[4]);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q6_k_4rows_slot0_u8_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *next_p0, size_t next_row_bytes, float *__restrict__ out4);
#if AIAH_ENABLE_AVX512_DUAL_FMA
extern void dot_q6_k_4rows_slot0_u8_f5_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *next_p0, size_t next_row_bytes, float *__restrict__ out4);
#endif
extern float dot_q6_k_batch_slot_avx512_vnni(const uint8_t *__restrict__ p,
                                             unsigned width, unsigned b);
extern void dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    unsigned batch_n, const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride);
extern void dot_q6_k_4rows_spec_u8_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    unsigned batch_n, const uint8_t *next_p0, size_t next_row_bytes,
    float (*__restrict__ out_bx4)[4]);
extern void dot_q6_k_tile4_spec_u8_strided_avx512_vnni(
    const Q6kTile4Blk *__restrict__ blk, unsigned width, unsigned batch_n,
    const Q6kTile4Blk *next_blk, float *__restrict__ out_base,
    size_t out_stride);
#if AIAH_ENABLE_AVX512_DUAL_FMA
extern void dot_q6_k_4rows_spec_u8_f5_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    unsigned batch_n, const uint8_t *next_p0, size_t next_row_bytes,
    float (*__restrict__ out_bx4)[4]);
#endif
extern void dot_q6_k_4rows_spec_i8_avx512_vnni(const uint8_t *base,
                                               size_t row_bytes, unsigned width,
                                               unsigned batch_n,
                                               const uint8_t *next_p0,
                                               size_t next_row_bytes,
                                               float out_bx4[][4]);
extern void dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    const uint8_t *__restrict__ active_idx, unsigned active_n,
    const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride);
extern void dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
    const uint8_t *base, size_t row_bytes, unsigned width,
    const uint8_t *active_idx, unsigned active_n, const uint8_t *next_p0,
    size_t next_row_bytes, float out_kx4[][4]);
extern void dot_q6_k_batch_avx512_vnni(const uint8_t *p, unsigned width,
                                       unsigned batch_n, float *out_vals);
extern void dot_q6_k_2rows_batch_avx512_vnni(const uint8_t *p0,
                                             const uint8_t *p1, unsigned width,
                                             unsigned batch_n, float *out0,
                                             float *out1);
extern void dot_q6_k_tile_batch_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned n_rows,
    unsigned width, unsigned batch_n, float tile[][AIAH_PREFILL_BATCH]);
extern void dot_q6_k_swiglu_tile_batch_avx512_vnni(
    const uint8_t *__restrict__ bg, size_t rbg, const uint8_t *__restrict__ bu,
    size_t rbu, unsigned n_rows, unsigned width, unsigned batch_n,
    float g_tile[][AIAH_PREFILL_BATCH], float u_tile[][AIAH_PREFILL_BATCH]);
#endif
#endif // AIAH_DEF_AVX512

// Compatibility inline wrapper for legacy 11-arg callers (constant-folds
// strided rows directly into the 6-register-ABI microkernel with 0 stack args).
static inline void dot_q6_k_4rows_avx512_vnni(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    unsigned width, const uint8_t *next_p0, size_t next_row_bytes, float *o0,
    float *o1, float *o2, float *o3) {
  size_t row_bytes = (size_t)(p1 - p0);
  if (__builtin_expect(p2 == p0 + row_bytes * 2u && p3 == p0 + row_bytes * 3u,
                       1)) {
    float out4[4];
    dot_q6_k_4rows_strided_avx512_vnni(p0, row_bytes, width, next_p0,
                                       next_row_bytes, out4);
    *o0 = out4[0];
    *o1 = out4[1];
    *o2 = out4[2];
    *o3 = out4[3];
    return;
  }
  *o0 = dot_q6_k_avx512_vnni_bx(p0, act_q8_k, width);
  *o1 = dot_q6_k_avx512_vnni_bx(p1, act_q8_k, width);
  *o2 = dot_q6_k_avx512_vnni_bx(p2, act_q8_k, width);
  *o3 = dot_q6_k_avx512_vnni_bx(p3, act_q8_k, width);
}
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

static inline void dot_q6_k_tile4_1tok_4rows(const Q6kTile4Blk *blk,
                                             unsigned width,
                                             const Q6kTile4Blk *next_blk,
                                             float out4[4]) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_tile4_1tok_avx512_vnni(blk, width, next_blk, out4);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    dot_q6_k_tile4_1tok_avx2(blk, width, next_blk, out4);
    return;
  }
#endif
  (void)next_blk;
  dot_q6_k_tile4_1tok_4rows_scalar(blk, width, out4);
}

static inline void dot_q6_k_4rows_pf(const uint8_t *p0, const uint8_t *p1,
                                     const uint8_t *p2, const uint8_t *p3,
                                     unsigned width, const uint8_t *next_p0,
                                     size_t next_row_bytes, float *o0,
                                     float *o1, float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_4rows_avx512_vnni(p0, p1, p2, p3, width, next_p0, next_row_bytes,
                               o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    size_t row_bytes = (size_t)(p1 - p0);
    if (__builtin_expect(p2 == p0 + row_bytes * 2u && p3 == p0 + row_bytes * 3u,
                         1)) {
      float out4[4];
      dot_q6_k_4rows_avx2(p0, row_bytes, width, next_p0, next_row_bytes, out4);
      *o0 = out4[0];
      *o1 = out4[1];
      *o2 = out4[2];
      *o3 = out4[3];
      return;
    }
    *o0 = dot_q6_k_avx2_bx(p0, act_q8_k, width);
    *o1 = dot_q6_k_avx2_bx(p1, act_q8_k, width);
    *o2 = dot_q6_k_avx2_bx(p2, act_q8_k, width);
    *o3 = dot_q6_k_avx2_bx(p3, act_q8_k, width);
    return;
  }
  if (use_avx2) {
    *o0 = dot_q6_k_avx2_bx(p0, act_q8_k, width);
    *o1 = dot_q6_k_avx2_bx(p1, act_q8_k, width);
    *o2 = dot_q6_k_avx2_bx(p2, act_q8_k, width);
    *o3 = dot_q6_k_avx2_bx(p3, act_q8_k, width);
    return;
  }
#endif
  (void)next_p0;
  (void)next_row_bytes;
  *o0 = dot_q6_k_scalar(p0, width);
  *o1 = dot_q6_k_scalar(p1, width);
  *o2 = dot_q6_k_scalar(p2, width);
  *o3 = dot_q6_k_scalar(p3, width);
}

static inline void dot_q6_k_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
  dot_q6_k_4rows_pf(p0, p1, p2, p3, width, (const uint8_t *)0, 0u, o0, o1, o2,
                    o3);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q6_k_batch_row(const uint8_t *p, unsigned width,
                                      unsigned batch_n, float *out_vals) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q6_k_batch_avx512_vnni(p, width, batch_n, out_vals);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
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

static inline float dot_q6_k_batch_slot(const uint8_t *p, unsigned width,
                                        unsigned b) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q6_k_batch_slot_avx512_vnni(p, width, b);
  if (use_avx2 && use_fma && use_f16c)
    return dot_q6_k_batch_slot_avx2(p, width, b);
#endif
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits] * act_q8_k_batch_d[bi][b];
    BlockQ8K tmp;
    __builtin_memcpy(tmp.qs, act_q8_k_qs[bi][b], 256u);
    __builtin_memcpy(tmp.bsums, act_q8_k_bsums[bi][b], 32u);
    tmp.d = act_q8_k_batch_d[bi][b];
    total += d * (float)q6k_scalar_block(p, &tmp);
    p += 210;
  }
  return total;
}
#endif
#endif // AIAH_ENABLE_Q6_K

// ---------------------------------------------------------------------------
// Q4_K (256-weight super-blocks, 144 bytes: fp16 d, fp16 dmin, scales[12], qs[128])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q5_K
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
#endif

#if AIAH_ENABLE_Q4_K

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
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    for (unsigned b = 0; b < batch_n; b++) {
      BlockQ8K tmp;
      __builtin_memcpy(tmp.qs, qs_row[b], 256u);
      __builtin_memcpy(tmp.bsums, bs_row[b], 32u);
      tmp.d = d_row[b];
      int32_t sq, sm;
      q4k_scalar_block(p, &tmp, &sq, &sm);
      out_vals[b] +=
          (dw * d_row[b]) * (float)sq - (dmw * d_row[b]) * (float)sm;
    }
    p += 144;
  }
}
#endif

#ifndef AIAH_HOST_TEST
// --- AVX2 Q4_K ---
#if AIAH_DEF_AVX2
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

__attribute__((noinline, target("avx2"))) AIAH_API float
dot_q4_k_avx2(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q4k_block_l2(p + 144 * 4);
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

__attribute__((always_inline, target("avx2"))) static inline __m128i
q4k_avx2_row_q(const uint8_t *__restrict__ p, const int8_t *__restrict__ qx,
               __m256i m4) {
  uint32_t q0, q2;
  __builtin_memcpy(&q0, p + 4, 4);
  __builtin_memcpy(&q2, p + 12, 4);
  uint32_t sc_lo = q0 & 0x3f3f3f3fu;
  uint32_t sc_hi = (q2 & 0x0f0f0f0fu) | ((q0 >> 2) & 0x30303030u);
  uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
  __m256i acc = _mm256_setzero_si256();
  const uint8_t *qs = p + 16;
#pragma clang loop unroll(disable)
  for (unsigned g = 0; g < 4u; g++) {
    __m256i qv = _mm256_loadu_si256((const __m256i *)(qs + g * 32u));
    __m256i u0 = _mm256_and_si256(qv, m4);
    __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
    short s0 = (short)((sc64 >> (g * 16u)) & 0xffu);
    short s1 = (short)((sc64 >> (g * 16u + 8u)) & 0xffu);
    __m256i p0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(
            u0, _mm256_load_si256((const __m256i *)(qx + g * 64u + 0))),
        _mm256_set1_epi16(s0));
    __m256i p1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(
            u1, _mm256_load_si256((const __m256i *)(qx + g * 64u + 32))),
        _mm256_set1_epi16(s1));
    acc = _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
  }
  return _mm_add_epi32(_mm256_castsi256_si128(acc),
                       _mm256_extracti128_si256(acc, 1));
}

__attribute__((always_inline, target("avx2"))) static inline __m128i
q4k_avx2_row_m(const uint8_t *__restrict__ p, __m256i bs16) {
  uint32_t q1, q2;
  __builtin_memcpy(&q1, p + 8, 4);
  __builtin_memcpy(&q2, p + 12, 4);
  uint32_t m_lo = q1 & 0x3f3f3f3fu;
  uint32_t m_hi = ((q2 >> 4) & 0x0f0f0f0fu) | ((q1 >> 2) & 0x30303030u);
  __m128i m8 = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)m_lo),
                                  _mm_cvtsi32_si128((int)m_hi));
  __m128i m8_16 = _mm_cvtepu8_epi16(m8);
  __m256i m16 = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_unpacklo_epi16(m8_16, m8_16)),
      _mm_unpackhi_epi16(m8_16, m8_16), 1);
  __m256i vm = _mm256_madd_epi16(m16, bs16);
  return _mm_add_epi32(_mm256_castsi256_si128(vm),
                       _mm256_extracti128_si256(vm, 1));
}

// 4-row shared-activation AVX2+FMA+F16C Q4_K dot product (0 vec spills, 0 calls,
// 0-ULP bit-exact with dot_q4_k_scalar). Shares L1d-hot act_q8_k[bi] across
// 4 weight rows, multiplies scales directly via vpmaddwd, and uses F16C.
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q4_k_4rows_avx2(const uint8_t *__restrict__ p0,
                    const uint8_t *__restrict__ p1,
                    const uint8_t *__restrict__ p2,
                    const uint8_t *__restrict__ p3, unsigned width, float *o0,
                    float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q4k_block_l2(p0 + 144 * 4);
      prefetch_q4k_block_l2(p1 + 144 * 4);
      prefetch_q4k_block_l2(p2 + 144 * 4);
      prefetch_q4k_block_l2(p3 + 144 * 4);
    }
    const BlockQ8K *bx = &act_q8_k[bi];
    __m256i bs16 = _mm256_load_si256((const __m256i *)bx->bsums);
    __m128i m0 = q4k_avx2_row_m(p0, bs16);
    __m128i m1 = q4k_avx2_row_m(p1, bs16);
    __m128i m2 = q4k_avx2_row_m(p2, bs16);
    __m128i m3 = q4k_avx2_row_m(p3, bs16);
    __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);

    __m128i q0 = q4k_avx2_row_q(p0, bx->qs, m4);
    __m128i q1 = q4k_avx2_row_q(p1, bx->qs, m4);
    __m128i q2 = q4k_avx2_row_q(p2, bx->qs, m4);
    __m128i q3 = q4k_avx2_row_q(p3, bx->qs, m4);
    __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);

    uint16_t d0b, d1b, d2b, d3b, m0b, m1b, m2b, m3b;
    __builtin_memcpy(&d0b, p0 + 0, 2);
    __builtin_memcpy(&m0b, p0 + 2, 2);
    __builtin_memcpy(&d1b, p1 + 0, 2);
    __builtin_memcpy(&m1b, p1 + 2, 2);
    __builtin_memcpy(&d2b, p2 + 0, 2);
    __builtin_memcpy(&m2b, p2 + 2, 2);
    __builtin_memcpy(&d3b, p3 + 0, 2);
    __builtin_memcpy(&m3b, p3 + 2, 2);
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    __m128 dmw4 = f16x4_to_ps_f16c(m0b, m1b, m2b, m3b);
    __m128 bxd4 = _mm_set1_ps(bx->d);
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
__attribute__((noinline, target("avx2"))) AIAH_API void
dot_q4_k_batch_avx2(const uint8_t *p, unsigned width, unsigned batch_n,
                    float *out_vals) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q4k_block_l2(p + 144 * 4);
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float dw = half_value[d_bits];
    float dmw = half_value[dm_bits];
    uint8_t sc[8], m[8];
    q4k_unpack_scales_mins(p + 4, sc, m);
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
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
        sqs[b] += q4k_avx2_pair_dot(u0, u1, s0, s1, qs_row[b] + g * 64u);
      qs += 32;
    }
    __m256i m16 = _mm256_setr_epi16(
        m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4], m[4], m[5], m[5],
        m[6], m[6], m[7], m[7]);
    for (unsigned b = 0; b < batch_n; b++) {
      int32_t sm = hsum8_epi32(_mm256_madd_epi16(
          m16, _mm256_load_si256((const __m256i *)bs_row[b])));
      out_vals[b] += (dw * d_row[b]) * (float)sqs[b] -
                     (dmw * d_row[b]) * (float)sm;
    }
    p += 144;
  }
}

// 4-row x (1..N)-token AVX2+FMA+F16C Q4_K batch microkernel (tiles 16 tokens
// at a time, 0 vector spills, 0 calls, 0-ULP bit-exact vs dot_q4_k_scalar).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q4_k_4rows_spec_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned width, unsigned batch_n,
                         const uint8_t *next_p0, size_t next_row_bytes,
                         float *__restrict__ out_base, size_t out_stride) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned bn = batch_n - b0;
    if (bn > 16u)
      bn = 16u;
    float tot_r[4][16] __attribute__((aligned(32)));
    for (unsigned rr = 0u; rr < 4u; rr++) {
      _mm256_store_ps(&tot_r[rr][0], _mm256_setzero_ps());
      _mm256_store_ps(&tot_r[rr][8], _mm256_setzero_ps());
    }
    const uint8_t *ptrs[4] = {base, base + row_bytes, base + row_bytes * 2u,
                              base + row_bytes * 3u};
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 4u < nb) {
        prefetch_q4k_block_l2(ptrs[0] + 144 * 4);
        prefetch_q4k_block_l2(ptrs[1] + 144 * 4);
        prefetch_q4k_block_l2(ptrs[2] + 144 * 4);
        prefetch_q4k_block_l2(ptrs[3] + 144 * 4);
      } else if (next_p0 && b0 + 16u >= batch_n && bi + 4u - nb < nb) {
        size_t noff = (size_t)(bi + 4u - nb) * 144u;
        prefetch_q4k_block_l2(next_p0 + noff);
        prefetch_q4k_block_l2(next_p0 + next_row_bytes + noff);
        prefetch_q4k_block_l2(next_p0 + next_row_bytes * 2u + noff);
        prefetch_q4k_block_l2(next_p0 + next_row_bytes * 3u + noff);
      }
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
      const float *d_row = act_q8_k_batch_d[bi] + b0;
#pragma clang loop unroll(disable)
      for (unsigned rr = 0u; rr < 4u; rr++) {
        const uint8_t *p = ptrs[rr];
        uint16_t d_bits, dm_bits;
        __builtin_memcpy(&d_bits, p + 0, 2);
        __builtin_memcpy(&dm_bits, p + 2, 2);
        float dw = f16_to_f32_f16c(d_bits);
        float dmw = f16_to_f32_f16c(dm_bits);
        uint8_t sc[8], m[8];
        q4k_unpack_scales_mins(p + 4, sc, m);
        int32_t sqs[16] __attribute__((aligned(16)));
        for (unsigned k = 0u; k < bn; k++)
          sqs[k] = 0;
        const uint8_t *qs = p + 16;
        for (unsigned g = 0u; g < 4u; g++) {
          __m256i qv = _mm256_loadu_si256((const __m256i *)qs);
          __m256i u0 = _mm256_and_si256(qv, m4);
          __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
          int32_t s0 = (int32_t)sc[g * 2u + 0u];
          int32_t s1 = (int32_t)sc[g * 2u + 1u];
          for (unsigned k = 0u; k < bn; k++)
            sqs[k] +=
                q4k_avx2_pair_dot(u0, u1, s0, s1, qs_row[b0 + k] + g * 64u);
          qs += 32;
        }
        __m256i m16 = _mm256_setr_epi16(
            m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4], m[4], m[5],
            m[5], m[6], m[6], m[7], m[7]);
        float *tr = tot_r[rr];
        for (unsigned k = 0u; k < bn; k++) {
          int32_t sm = hsum8_epi32(_mm256_madd_epi16(
              m16, _mm256_load_si256((const __m256i *)bs_row[b0 + k])));
          tr[k] += (dw * d_row[k]) * (float)sqs[k] -
                   (dmw * d_row[k]) * (float)sm;
        }
        ptrs[rr] = p + 144;
      }
    }
    for (unsigned k = 0u; k < bn; k++) {
      float *dst = out_base + (size_t)(b0 + k) * out_stride;
      dst[0] = tot_r[0][k];
      dst[1] = tot_r[1][k];
      dst[2] = tot_r[2][k];
      dst[3] = tot_r[3][k];
    }
  }
}
#endif
#else
extern float dot_q4_k_avx2(const uint8_t *p, unsigned width);
extern void dot_q4_k_4rows_avx2(const uint8_t *__restrict__ p0,
                                const uint8_t *__restrict__ p1,
                                const uint8_t *__restrict__ p2,
                                const uint8_t *__restrict__ p3, unsigned width,
                                float *o0, float *o1, float *o2, float *o3);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q4_k_batch_avx2(const uint8_t *p, unsigned width,
                                unsigned batch_n, float *out_vals);
extern void dot_q4_k_4rows_spec_avx2(const uint8_t *__restrict__ base,
                                     size_t row_bytes, unsigned width,
                                     unsigned batch_n, const uint8_t *next_p0,
                                     size_t next_row_bytes,
                                     float *__restrict__ out_base,
                                     size_t out_stride);
#endif
#endif // AIAH_DEF_AVX2

// --- AVX-512 VNNI Q4_K: 10-insn unpack + vpackssdw + vpmaddwd ---
#if AIAH_DEF_AVX512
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

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API float
dot_q4_k_avx512_vnni(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  float total = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q4k_block_l2(p + 144 * 4);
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
    total += (f16_to_f32_f16c(d_bits) * bx->d) * (float)hsum4_lane_epi32_lo(q4) -
             (f16_to_f32_f16c(dm_bits) * bx->d) * (float)hsum4_lane_epi32_lo(m4v);
    p += 144;
  }
  return total;
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q4_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q4k_block_l2(p0 + 144 * 4);
      prefetch_q4k_block_l2(p1 + 144 * 4);
      prefetch_q4k_block_l2(p2 + 144 * 4);
      prefetch_q4k_block_l2(p3 + 144 * 4);
    }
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
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    __m128 dmw4 = f16x4_to_ps_f16c(m0b, m1b, m2b, m3b);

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
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q4_k_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *out_vals) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  for (unsigned b = 0; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q4k_block_l2(p + 144 * 4);
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, 2);
    __builtin_memcpy(&dm_bits, p + 2, 2);
    float dw = f16_to_f32_f16c(d_bits);
    float dmw = f16_to_f32_f16c(dm_bits);
    __m128 dw4 = _mm_set1_ps(dw);
    __m128 dmw4 = _mm_set1_ps(dmw);
    __m512i u0, u1, u2, u3, sq01, sq23;
    __m256i m16;
    q4k_vnni_unpack(p + 16, m4, &u0, &u1, &u2, &u3);
    q4k_vnni_expand_scales(p + 4, &sq01, &sq23, &m16);
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    unsigned b = 0;
    for (; b + 3u < batch_n; b += 4u) {
      __m128i q0, m0, q1, m1, q2, m2, q3, m3;
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 0u]), &q0,
                        &m0);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 1u]), &q1,
                        &m1);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 2u]), &q2,
                        &m2);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 3u]), &q3,
                        &m3);
      __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);
      __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);
      __m128 bxd4 = _mm_load_ps(d_row + b);
      __m128 term = _mm_sub_ps(
          _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sq4)),
          _mm_mul_ps(_mm_mul_ps(dmw4, bxd4), _mm_cvtepi32_ps(sm4)));
      _mm_storeu_ps(out_vals + b, _mm_add_ps(_mm_loadu_ps(out_vals + b), term));
    }
    for (; b < batch_n; b++) {
      __m128i q4, m4v;
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b]), &q4,
                        &m4v);
      out_vals[b] += (dw * d_row[b]) * (float)hsum4_lane_epi32_lo(q4) -
                     (dmw * d_row[b]) * (float)hsum4_lane_epi32_lo(m4v);
    }
    p += 144;
  }
}

// 4-row x (1..N)-token AVX-512 VNNI Q4_K batch microkernel (2-row-outer over
// 16-token tiles, 0 ZMM spills, 0 calls, 0-ULP bit-exact vs dot_q4_k_scalar).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q4_k_4rows_spec_avx512_vnni(const uint8_t *__restrict__ base,
                                size_t row_bytes, unsigned width,
                                unsigned batch_n, const uint8_t *next_p0,
                                size_t next_row_bytes,
                                float *__restrict__ out_base,
                                size_t out_stride) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned bn = batch_n - b0;
    if (bn > 16u)
      bn = 16u;
    const __mmask16 bmask =
        (bn >= 16u) ? (__mmask16)0xffffu : (__mmask16)((1u << bn) - 1u);
#pragma clang loop unroll(disable)
    for (unsigned pair = 0u; pair < 2u; pair++) {
      const uint8_t *p0 = base + (size_t)(pair * 2u) * row_bytes;
      const uint8_t *p1 = p0 + row_bytes;
      const uint8_t *np0 =
          (pair == 0u) ? (base + row_bytes * 2u) : next_p0;
      const uint8_t *np1 =
          (pair == 0u)
              ? (base + row_bytes * 3u)
              : (next_p0 ? (next_p0 + next_row_bytes) : (const uint8_t *)0);
      __m512 tot0 = _mm512_setzero_ps();
      __m512 tot1 = _mm512_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          prefetch_q4k_block_l2(p0 + 144 * 4);
          prefetch_q4k_block_l2(p1 + 144 * 4);
        } else if (np0 && b0 + 16u >= batch_n && bi + 4u - nb < nb) {
          size_t noff = (size_t)(bi + 4u - nb) * 144u;
          prefetch_q4k_block_l2(np0 + noff);
          prefetch_q4k_block_l2(np1 + noff);
        }
        const int8_t (*qs_row)[256] = act_q8_k_qs[bi] + b0;
        const int16_t (*bs_row)[16] = act_q8_k_bsums[bi] + b0;
        __m512 d16 = _mm512_maskz_loadu_ps(bmask, act_q8_k_batch_d[bi] + b0);

#define Q4K_SPEC_ACCUM_ROW(ptr_, tot_vec_)                                     \
  do {                                                                         \
    uint16_t db_, dmb_;                                                        \
    __builtin_memcpy(&db_, (ptr_) + 0, 2);                                     \
    __builtin_memcpy(&dmb_, (ptr_) + 2, 2);                                    \
    __m512 dw_ = _mm512_set1_ps(f16_to_f32_f16c(db_));                         \
    __m512 dmw_ = _mm512_set1_ps(f16_to_f32_f16c(dmb_));                       \
    __m512i u0_, u1_, u2_, u3_, sq01_, sq23_;                                  \
    __m256i m16_;                                                              \
    q4k_vnni_unpack((ptr_) + 16, m4, &u0_, &u1_, &u2_, &u3_);                  \
    q4k_vnni_expand_scales((ptr_) + 4, &sq01_, &sq23_, &m16_);                 \
    int32_t sq_arr_[16] __attribute__((aligned(64)));                          \
    int32_t sm_arr_[16] __attribute__((aligned(64)));                          \
    unsigned k_ = 0u;                                                          \
    for (; k_ + 3u < bn; k_ += 4u) {                                           \
      __m128i q0_, m0_, q1_, m1_, q2_, m2_, q3_, m3_;                          \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 0u]), &q0_, &m0_);    \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 1u]), &q1_, &m1_);    \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 2u]), &q2_, &m2_);    \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 3u]), &q3_, &m3_);    \
      _mm_store_si128((__m128i *)(sq_arr_ + k_),                               \
                      hsum4x4_epi32(q0_, q1_, q2_, q3_));                      \
      _mm_store_si128((__m128i *)(sm_arr_ + k_),                               \
                      hsum4x4_epi32(m0_, m1_, m2_, m3_));                      \
    }                                                                          \
    for (; k_ < bn; k_++) {                                                    \
      __m128i q0_, m0_;                                                        \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_] + 0)),                   \
          _mm512_load_si512((const void *)(qs_row[k_] + 64)),                  \
          _mm512_load_si512((const void *)(qs_row[k_] + 128)),                 \
          _mm512_load_si512((const void *)(qs_row[k_] + 192)),                 \
          _mm256_load_si256((const __m256i *)bs_row[k_]), &q0_, &m0_);         \
      sq_arr_[k_] = hsum4_lane_epi32_lo(q0_);                                  \
      sm_arr_[k_] = hsum4_lane_epi32_lo(m0_);                                  \
    }                                                                          \
    __m512i sq16_ = _mm512_maskz_load_epi32(bmask, sq_arr_);                   \
    __m512i sm16_ = _mm512_maskz_load_epi32(bmask, sm_arr_);                   \
    __m512 term_ = _mm512_sub_ps(                                              \
        _mm512_mul_ps(_mm512_mul_ps(dw_, d16), _mm512_cvtepi32_ps(sq16_)),     \
        _mm512_mul_ps(_mm512_mul_ps(dmw_, d16), _mm512_cvtepi32_ps(sm16_)));   \
    (tot_vec_) = _mm512_add_ps((tot_vec_), term_);                             \
  } while (0)

        Q4K_SPEC_ACCUM_ROW(p0, tot0);
        Q4K_SPEC_ACCUM_ROW(p1, tot1);
#undef Q4K_SPEC_ACCUM_ROW
        p0 += 144;
        p1 += 144;
      }

      float *dst_pair = out_base + (size_t)b0 * out_stride + (size_t)(pair * 2u);
      __m512 t0 = _mm512_unpacklo_ps(tot0, tot1);
      __m512 t1 = _mm512_unpackhi_ps(tot0, tot1);
#define Q4K_STORE_PAIR_LANE(lane_, k0_)                                        \
  do {                                                                         \
    __m128 v0_ = (lane_) == 0 ? _mm512_castps512_ps128(t0)                     \
                              : _mm512_extractf32x4_ps(t0, (lane_));           \
    _mm_storel_pi((__m64 *)(dst_pair + (size_t)((k0_) + 0u) * out_stride),     \
                  v0_);                                                        \
    if (bn > (k0_) + 1u)                                                       \
      _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((k0_) + 1u) * out_stride),   \
                    v0_);                                                      \
    if (bn > (k0_) + 2u) {                                                     \
      __m128 v1_ = (lane_) == 0 ? _mm512_castps512_ps128(t1)                   \
                                : _mm512_extractf32x4_ps(t1, (lane_));         \
      _mm_storel_pi((__m64 *)(dst_pair + (size_t)((k0_) + 2u) * out_stride),   \
                    v1_);                                                      \
      if (bn > (k0_) + 3u)                                                     \
        _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((k0_) + 3u) * out_stride), \
                      v1_);                                                    \
    }                                                                          \
  } while (0)
      Q4K_STORE_PAIR_LANE(0, 0u);
      if (bn > 4u) {
        Q4K_STORE_PAIR_LANE(1, 4u);
        if (bn > 8u) {
          Q4K_STORE_PAIR_LANE(2, 8u);
          if (bn > 12u) {
            Q4K_STORE_PAIR_LANE(3, 12u);
          }
        }
      }
#undef Q4K_STORE_PAIR_LANE
    }
  }
}
#endif
#else
extern float dot_q4_k_avx512_vnni(const uint8_t *p, unsigned width);
extern void dot_q4_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                       const uint8_t *p2, const uint8_t *p3,
                                       unsigned width, float *o0, float *o1,
                                       float *o2, float *o3);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q4_k_batch_avx512_vnni(const uint8_t *p, unsigned width,
                                       unsigned batch_n, float *out_vals);
extern void dot_q4_k_4rows_spec_avx512_vnni(const uint8_t *__restrict__ base,
                                            size_t row_bytes, unsigned width,
                                            unsigned batch_n,
                                            const uint8_t *next_p0,
                                            size_t next_row_bytes,
                                            float *__restrict__ out_base,
                                            size_t out_stride);
#endif
#endif // AIAH_DEF_AVX512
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
  if (use_avx2 && use_fma && use_f16c) {
    dot_q4_k_4rows_avx2(p0, p1, p2, p3, width, o0, o1, o2, o3);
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

static inline void dot_q4_k_4rows_batch(const uint8_t *base, size_t row_bytes,
                                        unsigned width, unsigned batch_n,
                                        const uint8_t *next_p0,
                                        size_t next_row_bytes, float *out_base,
                                        size_t out_stride) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_k_4rows_spec_avx512_vnni(base, row_bytes, width, batch_n, next_p0,
                                    next_row_bytes, out_base, out_stride);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    dot_q4_k_4rows_spec_avx2(base, row_bytes, width, batch_n, next_p0,
                             next_row_bytes, out_base, out_stride);
    return;
  }
#else
  (void)next_p0;
  (void)next_row_bytes;
#endif
  float tmp[AIAH_PREFILL_BATCH];
  for (unsigned rr = 0u; rr < 4u; rr++) {
    dot_q4_k_batch_scalar(base + (size_t)rr * row_bytes, width, batch_n, tmp);
    for (unsigned b = 0u; b < batch_n; b++)
      out_base[(size_t)b * out_stride + rr] = tmp[b];
  }
}

static inline float dot_q4_k_batch_slot(const uint8_t *p, unsigned width,
                                        unsigned b) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, 2);
    __builtin_memcpy(&dm_bits, p + 2, 2);
    BlockQ8K tmp;
    __builtin_memcpy(tmp.qs, act_q8_k_qs[bi][b], 256u);
    __builtin_memcpy(tmp.bsums, act_q8_k_bsums[bi][b], 32u);
    tmp.d = act_q8_k_batch_d[bi][b];
    int32_t sq, sm;
    q4k_scalar_block(p, &tmp, &sq, &sm);
    total += (half_value[d_bits] * tmp.d) * (float)sq -
             (half_value[dm_bits] * tmp.d) * (float)sm;
    p += 144;
  }
  return total;
}
#endif
#endif // AIAH_ENABLE_Q4_K

// ---------------------------------------------------------------------------
// Q5_K (256-weight super-blocks, 176 bytes: fp16 d, fp16 dmin, scales[12],
// qh[32], qs[128])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q5_K
static void dequant_row_q5_k(const uint8_t *p, float *out, unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0u; bi < nb; bi++) {
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float d = half_value[d_bits];
    float dmin = half_value[dm_bits];
    uint8_t sc[8], m[8];
    q4k_unpack_scales_mins(p + 4, sc, m);
    const uint8_t *qh = p + 16;
    const uint8_t *qs = p + 48;
    float *y = out + bi * 256u;
    uint8_t u1 = 1u;
    uint8_t u2 = 2u;
    for (unsigned g = 0u; g < 4u; g++) {
      float d1 = d * (float)sc[g * 2u + 0u];
      float m1 = dmin * (float)m[g * 2u + 0u];
      float d2 = d * (float)sc[g * 2u + 1u];
      float m2 = dmin * (float)m[g * 2u + 1u];
      for (unsigned l = 0u; l < 32u; l++) {
        uint8_t q0 = (uint8_t)((qs[l] & 0x0fu) + ((qh[l] & u1) ? 16u : 0u));
        uint8_t q1 = (uint8_t)((qs[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
        y[l + 0u] = d1 * (float)q0 - m1;
        y[l + 32u] = d2 * (float)q1 - m2;
      }
      qs += 32;
      y += 64;
      u1 = (uint8_t)(u1 << 2);
      u2 = (uint8_t)(u2 << 2);
    }
    p += 176;
  }
}

static inline void q5k_scalar_block(const uint8_t *p, const BlockQ8K *bx,
                                    int32_t *out_sum_q, int32_t *out_sum_m) {
  uint8_t sc[8], m[8];
  q4k_unpack_scales_mins(p + 4, sc, m);
  const uint8_t *qh = p + 16;
  const uint8_t *qs = p + 48;
  const int8_t *qx = bx->qs;
  int32_t sum_q = 0;
  int32_t sum_m = 0;
  for (unsigned k = 0u; k < 8u; k++)
    sum_m += (int32_t)m[k] * ((int32_t)bx->bsums[2u * k] +
                              (int32_t)bx->bsums[2u * k + 1u]);
  uint8_t u1 = 1u;
  uint8_t u2 = 2u;
  for (unsigned g = 0u; g < 4u; g++) {
    int32_t s0 = 0, s1 = 0;
    for (unsigned l = 0u; l < 32u; l++) {
      int32_t q0 = (int32_t)(qs[l] & 0x0fu) + ((qh[l] & u1) ? 16 : 0);
      int32_t q1 = (int32_t)(qs[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
      s0 += q0 * (int32_t)qx[l];
      s1 += q1 * (int32_t)qx[l + 32u];
    }
    sum_q += (int32_t)sc[g * 2u + 0u] * s0 + (int32_t)sc[g * 2u + 1u] * s1;
    qs += 32;
    qx += 64;
    u1 = (uint8_t)(u1 << 2);
    u2 = (uint8_t)(u2 << 2);
  }
  *out_sum_q = sum_q;
  *out_sum_m = sum_m;
}

static float dot_q5_k_scalar(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    int32_t sq, sm;
    q5k_scalar_block(p, bx, &sq, &sm);
    total += (half_value[d_bits] * bx->d) * (float)sq -
             (half_value[dm_bits] * bx->d) * (float)sm;
    p += 176;
  }
  return total;
}

#if AIAH_ENABLE_BATCH_PREFILL
static void dot_q5_k_batch_scalar(const uint8_t *p, unsigned width,
                                  unsigned batch_n, float *out_vals) {
  unsigned nb = width / 256u;
  for (unsigned b = 0u; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float dw = half_value[d_bits];
    float dmw = half_value[dm_bits];
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    for (unsigned b = 0u; b < batch_n; b++) {
      BlockQ8K tmp;
      __builtin_memcpy(tmp.qs, qs_row[b], 256u);
      __builtin_memcpy(tmp.bsums, bs_row[b], 32u);
      tmp.d = d_row[b];
      int32_t sq, sm;
      q5k_scalar_block(p, &tmp, &sq, &sm);
      out_vals[b] +=
          (dw * d_row[b]) * (float)sq - (dmw * d_row[b]) * (float)sm;
    }
    p += 176;
  }
}

static inline float dot_q5_k_batch_slot(const uint8_t *p, unsigned width,
                                        unsigned b) {
  unsigned nb = width / 256u;
  float total = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, 2);
    __builtin_memcpy(&dm_bits, p + 2, 2);
    BlockQ8K tmp;
    __builtin_memcpy(tmp.qs, act_q8_k_qs[bi][b], 256u);
    __builtin_memcpy(tmp.bsums, act_q8_k_bsums[bi][b], 32u);
    tmp.d = act_q8_k_batch_d[bi][b];
    int32_t sq, sm;
    q5k_scalar_block(p, &tmp, &sq, &sm);
    total += (half_value[d_bits] * tmp.d) * (float)sq -
             (half_value[dm_bits] * tmp.d) * (float)sm;
    p += 176;
  }
  return total;
}
#endif

#ifndef AIAH_HOST_TEST
// --- AVX2 Q5_K ---
#if AIAH_DEF_AVX2
__attribute__((always_inline, target("avx2"))) static inline void
q5k_avx2_unpack_group(const uint8_t *qs, __m256i qh, unsigned g, __m256i m4,
                      __m256i v16, __m256i *u0, __m256i *u1) {
  __m256i qv = _mm256_loadu_si256((const __m256i *)qs);
  __m256i mb0 = _mm256_set1_epi8((char)(uint8_t)(1u << (2u * g)));
  __m256i mb1 = _mm256_set1_epi8((char)(uint8_t)(2u << (2u * g)));
  __m256i h0 =
      _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mb0), mb0), v16);
  __m256i h1 =
      _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mb1), mb1), v16);
  *u0 = _mm256_or_si256(_mm256_and_si256(qv, m4), h0);
  *u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m4), h1);
}

__attribute__((noinline, target("avx2"))) AIAH_API float
dot_q5_k_avx2(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i v16 = _mm256_set1_epi8(16);
  float total = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q5k_block_l2(p + 176 * 4);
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
    __m256i qh = _mm256_loadu_si256((const __m256i *)(p + 16));
    int32_t sq = 0;
    const uint8_t *qs = p + 48;
    const int8_t *qx = bx->qs;
    for (unsigned g = 0u; g < 4u; g++) {
      __m256i u0, u1;
      q5k_avx2_unpack_group(qs, qh, g, m4, v16, &u0, &u1);
      sq += q4k_avx2_pair_dot(u0, u1, (int32_t)sc[g * 2u],
                              (int32_t)sc[g * 2u + 1u], qx);
      qs += 32;
      qx += 64;
    }
    total += (half_value[d_bits] * bx->d) * (float)sq -
             (half_value[dm_bits] * bx->d) * (float)sm;
    p += 176;
  }
  return total;
}

__attribute__((always_inline, target("avx2"))) static inline __m128i
q5k_avx2_row_q(const uint8_t *__restrict__ p, const int8_t *__restrict__ qx,
               __m256i m4, __m256i v16) {
  uint32_t q0, q2;
  __builtin_memcpy(&q0, p + 4, 4);
  __builtin_memcpy(&q2, p + 12, 4);
  uint32_t sc_lo = q0 & 0x3f3f3f3fu;
  uint32_t sc_hi = (q2 & 0x0f0f0f0fu) | ((q0 >> 2) & 0x30303030u);
  uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
  __m256i qh = _mm256_loadu_si256((const __m256i *)(p + 16));
  __m256i acc = _mm256_setzero_si256();
  const uint8_t *qs = p + 48;
#pragma clang loop unroll(disable)
  for (unsigned g = 0u; g < 4u; g++) {
    __m256i u0, u1;
    q5k_avx2_unpack_group(qs + g * 32u, qh, g, m4, v16, &u0, &u1);
    short s0 = (short)((sc64 >> (g * 16u)) & 0xffu);
    short s1 = (short)((sc64 >> (g * 16u + 8u)) & 0xffu);
    __m256i p0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(
            u0, _mm256_load_si256((const __m256i *)(qx + g * 64u + 0))),
        _mm256_set1_epi16(s0));
    __m256i p1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(
            u1, _mm256_load_si256((const __m256i *)(qx + g * 64u + 32))),
        _mm256_set1_epi16(s1));
    acc = _mm256_add_epi32(acc, _mm256_add_epi32(p0, p1));
  }
  return _mm_add_epi32(_mm256_castsi256_si128(acc),
                       _mm256_extracti128_si256(acc, 1));
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q5_k_4rows_avx2(const uint8_t *__restrict__ p0,
                    const uint8_t *__restrict__ p1,
                    const uint8_t *__restrict__ p2,
                    const uint8_t *__restrict__ p3, unsigned width, float *o0,
                    float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i v16 = _mm256_set1_epi8(16);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q5k_block_l2(p0 + 176 * 4);
      prefetch_q5k_block_l2(p1 + 176 * 4);
      prefetch_q5k_block_l2(p2 + 176 * 4);
      prefetch_q5k_block_l2(p3 + 176 * 4);
    }
    const BlockQ8K *bx = &act_q8_k[bi];
    __m256i bs16 = _mm256_load_si256((const __m256i *)bx->bsums);
    __m128i m0 = q4k_avx2_row_m(p0, bs16);
    __m128i m1 = q4k_avx2_row_m(p1, bs16);
    __m128i m2 = q4k_avx2_row_m(p2, bs16);
    __m128i m3 = q4k_avx2_row_m(p3, bs16);
    __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);

    __m128i q0 = q5k_avx2_row_q(p0, bx->qs, m4, v16);
    __m128i q1 = q5k_avx2_row_q(p1, bx->qs, m4, v16);
    __m128i q2 = q5k_avx2_row_q(p2, bx->qs, m4, v16);
    __m128i q3 = q5k_avx2_row_q(p3, bx->qs, m4, v16);
    __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);

    uint16_t d0b, d1b, d2b, d3b, m0b, m1b, m2b, m3b;
    __builtin_memcpy(&d0b, p0 + 0, 2);
    __builtin_memcpy(&m0b, p0 + 2, 2);
    __builtin_memcpy(&d1b, p1 + 0, 2);
    __builtin_memcpy(&m1b, p1 + 2, 2);
    __builtin_memcpy(&d2b, p2 + 0, 2);
    __builtin_memcpy(&m2b, p2 + 2, 2);
    __builtin_memcpy(&d3b, p3 + 0, 2);
    __builtin_memcpy(&m3b, p3 + 2, 2);
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    __m128 dmw4 = f16x4_to_ps_f16c(m0b, m1b, m2b, m3b);
    __m128 bxd4 = _mm_set1_ps(bx->d);
    __m128 term = _mm_sub_ps(
        _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sq4)),
        _mm_mul_ps(_mm_mul_ps(dmw4, bxd4), _mm_cvtepi32_ps(sm4)));
    totals = _mm_add_ps(totals, term);

    p0 += 176;
    p1 += 176;
    p2 += 176;
    p3 += 176;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((noinline, target("avx2"))) AIAH_API void
dot_q5_k_batch_avx2(const uint8_t *p, unsigned width, unsigned batch_n,
                    float *out_vals) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i v16 = _mm256_set1_epi8(16);
  for (unsigned b = 0u; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q5k_block_l2(p + 176 * 4);
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    float dw = half_value[d_bits];
    float dmw = half_value[dm_bits];
    uint8_t sc[8], m[8];
    q4k_unpack_scales_mins(p + 4, sc, m);
    __m256i qh = _mm256_loadu_si256((const __m256i *)(p + 16));
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    int32_t sqs[AIAH_PREFILL_BATCH];
    for (unsigned b = 0u; b < batch_n; b++)
      sqs[b] = 0;
    const uint8_t *qs = p + 48;
    for (unsigned g = 0u; g < 4u; g++) {
      __m256i u0, u1;
      q5k_avx2_unpack_group(qs, qh, g, m4, v16, &u0, &u1);
      int32_t s0 = (int32_t)sc[g * 2u + 0u];
      int32_t s1 = (int32_t)sc[g * 2u + 1u];
      for (unsigned b = 0u; b < batch_n; b++)
        sqs[b] += q4k_avx2_pair_dot(u0, u1, s0, s1, qs_row[b] + g * 64u);
      qs += 32;
    }
    __m256i m16 = _mm256_setr_epi16(
        m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4], m[4], m[5], m[5],
        m[6], m[6], m[7], m[7]);
    for (unsigned b = 0u; b < batch_n; b++) {
      int32_t sm = hsum8_epi32(_mm256_madd_epi16(
          m16, _mm256_load_si256((const __m256i *)bs_row[b])));
      out_vals[b] += (dw * d_row[b]) * (float)sqs[b] -
                     (dmw * d_row[b]) * (float)sm;
    }
    p += 176;
  }
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q5_k_4rows_spec_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned width, unsigned batch_n,
                         const uint8_t *next_p0, size_t next_row_bytes,
                         float *__restrict__ out_base, size_t out_stride) {
  unsigned nb = width / 256u;
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i v16 = _mm256_set1_epi8(16);
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned bn = batch_n - b0;
    if (bn > 16u)
      bn = 16u;
    float tot_r[4][16] __attribute__((aligned(32)));
    for (unsigned rr = 0u; rr < 4u; rr++) {
      _mm256_store_ps(&tot_r[rr][0], _mm256_setzero_ps());
      _mm256_store_ps(&tot_r[rr][8], _mm256_setzero_ps());
    }
    const uint8_t *ptrs[4] = {base, base + row_bytes, base + row_bytes * 2u,
                              base + row_bytes * 3u};
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 4u < nb) {
        prefetch_q5k_block_l2(ptrs[0] + 176 * 4);
        prefetch_q5k_block_l2(ptrs[1] + 176 * 4);
        prefetch_q5k_block_l2(ptrs[2] + 176 * 4);
        prefetch_q5k_block_l2(ptrs[3] + 176 * 4);
      } else if (next_p0 && b0 + 16u >= batch_n && bi + 4u - nb < nb) {
        size_t noff = (size_t)(bi + 4u - nb) * 176u;
        prefetch_q5k_block_l2(next_p0 + noff);
        prefetch_q5k_block_l2(next_p0 + next_row_bytes + noff);
        prefetch_q5k_block_l2(next_p0 + next_row_bytes * 2u + noff);
        prefetch_q5k_block_l2(next_p0 + next_row_bytes * 3u + noff);
      }
      const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
      const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
      const float *d_row = act_q8_k_batch_d[bi] + b0;
#pragma clang loop unroll(disable)
      for (unsigned rr = 0u; rr < 4u; rr++) {
        const uint8_t *p = ptrs[rr];
        uint16_t d_bits, dm_bits;
        __builtin_memcpy(&d_bits, p + 0, 2);
        __builtin_memcpy(&dm_bits, p + 2, 2);
        float dw = f16_to_f32_f16c(d_bits);
        float dmw = f16_to_f32_f16c(dm_bits);
        uint8_t sc[8], m[8];
        q4k_unpack_scales_mins(p + 4, sc, m);
        __m256i qh = _mm256_loadu_si256((const __m256i *)(p + 16));
        int32_t sqs[16] __attribute__((aligned(16)));
        for (unsigned k = 0u; k < bn; k++)
          sqs[k] = 0;
        const uint8_t *qs = p + 48;
        for (unsigned g = 0u; g < 4u; g++) {
          __m256i u0, u1;
          q5k_avx2_unpack_group(qs, qh, g, m4, v16, &u0, &u1);
          int32_t s0 = (int32_t)sc[g * 2u + 0u];
          int32_t s1 = (int32_t)sc[g * 2u + 1u];
          for (unsigned k = 0u; k < bn; k++)
            sqs[k] +=
                q4k_avx2_pair_dot(u0, u1, s0, s1, qs_row[b0 + k] + g * 64u);
          qs += 32;
        }
        __m256i m16 = _mm256_setr_epi16(
            m[0], m[0], m[1], m[1], m[2], m[2], m[3], m[3], m[4], m[4], m[5],
            m[5], m[6], m[6], m[7], m[7]);
        float *tr = tot_r[rr];
        for (unsigned k = 0u; k < bn; k++) {
          int32_t sm = hsum8_epi32(_mm256_madd_epi16(
              m16, _mm256_load_si256((const __m256i *)bs_row[b0 + k])));
          tr[k] += (dw * d_row[k]) * (float)sqs[k] -
                   (dmw * d_row[k]) * (float)sm;
        }
        ptrs[rr] = p + 176;
      }
    }
    for (unsigned k = 0u; k < bn; k++) {
      float *dst = out_base + (size_t)(b0 + k) * out_stride;
      dst[0] = tot_r[0][k];
      dst[1] = tot_r[1][k];
      dst[2] = tot_r[2][k];
      dst[3] = tot_r[3][k];
    }
  }
}
#endif
#else
extern float dot_q5_k_avx2(const uint8_t *p, unsigned width);
extern void dot_q5_k_4rows_avx2(const uint8_t *__restrict__ p0,
                                const uint8_t *__restrict__ p1,
                                const uint8_t *__restrict__ p2,
                                const uint8_t *__restrict__ p3, unsigned width,
                                float *o0, float *o1, float *o2, float *o3);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q5_k_batch_avx2(const uint8_t *p, unsigned width,
                                unsigned batch_n, float *out_vals);
extern void dot_q5_k_4rows_spec_avx2(const uint8_t *__restrict__ base,
                                     size_t row_bytes, unsigned width,
                                     unsigned batch_n, const uint8_t *next_p0,
                                     size_t next_row_bytes,
                                     float *__restrict__ out_base,
                                     size_t out_stride);
#endif
#endif // AIAH_DEF_AVX2

// --- AVX-512 VNNI Q5_K: 4x vptestmb + 4x vpaddb{k} + shared q4k_vnni_block_x4 ---
#if AIAH_DEF_AVX512
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline void
q5k_vnni_unpack(const uint8_t *qh_ptr, const uint8_t *qs_ptr, __m512i m4,
                __m512i *u0, __m512i *u1, __m512i *u2, __m512i *u3) {
  q4k_vnni_unpack(qs_ptr, m4, u0, u1, u2, u3);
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

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API float
dot_q5_k_avx512_vnni(const uint8_t *p, unsigned width) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  float total = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q5k_block_l2(p + 176 * 4);
    const BlockQ8K *bx = &act_q8_k[bi];
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, sizeof(d_bits));
    __builtin_memcpy(&dm_bits, p + 2, sizeof(dm_bits));
    __m512i u0, u1, u2, u3, sq01, sq23;
    __m256i m16;
    q5k_vnni_unpack(p + 16, p + 48, m4, &u0, &u1, &u2, &u3);
    q4k_vnni_expand_scales(p + 4, &sq01, &sq23, &m16);
    __m128i q4, m4v;
    q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                      _mm512_load_si512((const void *)(bx->qs + 0)),
                      _mm512_load_si512((const void *)(bx->qs + 64)),
                      _mm512_load_si512((const void *)(bx->qs + 128)),
                      _mm512_load_si512((const void *)(bx->qs + 192)),
                      _mm256_load_si256((const __m256i *)bx->bsums), &q4, &m4v);
    total += (f16_to_f32_f16c(d_bits) * bx->d) * (float)hsum4_lane_epi32_lo(q4) -
             (f16_to_f32_f16c(dm_bits) * bx->d) * (float)hsum4_lane_epi32_lo(m4v);
    p += 176;
  }
  return total;
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q5_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  __m128 totals = _mm_setzero_ps();
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      prefetch_q5k_block_l2(p0 + 176 * 4);
      prefetch_q5k_block_l2(p1 + 176 * 4);
      prefetch_q5k_block_l2(p2 + 176 * 4);
      prefetch_q5k_block_l2(p3 + 176 * 4);
    }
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
    __m128 dw4 = f16x4_to_ps_f16c(d0b, d1b, d2b, d3b);
    __m128 dmw4 = f16x4_to_ps_f16c(m0b, m1b, m2b, m3b);

#define Q5K_VNNI_ROW(ptr, oq, om)                                              \
  do {                                                                         \
    __m512i u0_, u1_, u2_, u3_, sq01_, sq23_;                                  \
    __m256i m16_;                                                              \
    q5k_vnni_unpack((ptr) + 16, (ptr) + 48, m4, &u0_, &u1_, &u2_, &u3_);       \
    q4k_vnni_expand_scales((ptr) + 4, &sq01_, &sq23_, &m16_);                  \
    q4k_vnni_block_x4(u0_, u1_, u2_, u3_, sq01_, sq23_, m16_, qx0, qx1, qx2,   \
                      qx3, bs16, &(oq), &(om));                                \
  } while (0)

    __m128i q0, m0, q1, m1, q2, m2, q3, m3;
    Q5K_VNNI_ROW(p0, q0, m0);
    Q5K_VNNI_ROW(p1, q1, m1);
    Q5K_VNNI_ROW(p2, q2, m2);
    Q5K_VNNI_ROW(p3, q3, m3);
#undef Q5K_VNNI_ROW

    __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);
    __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);
    __m128 term = _mm_sub_ps(
        _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sq4)),
        _mm_mul_ps(_mm_mul_ps(dmw4, bxd4), _mm_cvtepi32_ps(sm4)));
    totals = _mm_add_ps(totals, term);

    p0 += 176;
    p1 += 176;
    p2 += 176;
    p3 += 176;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q5_k_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *out_vals) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  for (unsigned b = 0u; b < batch_n; b++)
    out_vals[b] = 0.0f;
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb)
      prefetch_q5k_block_l2(p + 176 * 4);
    uint16_t d_bits, dm_bits;
    __builtin_memcpy(&d_bits, p + 0, 2);
    __builtin_memcpy(&dm_bits, p + 2, 2);
    float dw = f16_to_f32_f16c(d_bits);
    float dmw = f16_to_f32_f16c(dm_bits);
    __m128 dw4 = _mm_set1_ps(dw);
    __m128 dmw4 = _mm_set1_ps(dmw);
    __m512i u0, u1, u2, u3, sq01, sq23;
    __m256i m16;
    q5k_vnni_unpack(p + 16, p + 48, m4, &u0, &u1, &u2, &u3);
    q4k_vnni_expand_scales(p + 4, &sq01, &sq23, &m16);
    const int8_t (*qs_row)[256] = act_q8_k_qs[bi];
    const int16_t (*bs_row)[16] = act_q8_k_bsums[bi];
    const float *d_row = act_q8_k_batch_d[bi];
    unsigned b = 0u;
    for (; b + 3u < batch_n; b += 4u) {
      __m128i q0, m0, q1, m1, q2, m2, q3, m3;
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 0u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 0u]), &q0,
                        &m0);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 1u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 1u]), &q1,
                        &m1);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 2u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 2u]), &q2,
                        &m2);
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b + 3u] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b + 3u]), &q3,
                        &m3);
      __m128i sq4 = hsum4x4_epi32(q0, q1, q2, q3);
      __m128i sm4 = hsum4x4_epi32(m0, m1, m2, m3);
      __m128 bxd4 = _mm_load_ps(d_row + b);
      __m128 term = _mm_sub_ps(
          _mm_mul_ps(_mm_mul_ps(dw4, bxd4), _mm_cvtepi32_ps(sq4)),
          _mm_mul_ps(_mm_mul_ps(dmw4, bxd4), _mm_cvtepi32_ps(sm4)));
      _mm_storeu_ps(out_vals + b, _mm_add_ps(_mm_loadu_ps(out_vals + b), term));
    }
    for (; b < batch_n; b++) {
      __m128i q4, m4v;
      q4k_vnni_block_x4(u0, u1, u2, u3, sq01, sq23, m16,
                        _mm512_load_si512((const void *)(qs_row[b] + 0)),
                        _mm512_load_si512((const void *)(qs_row[b] + 64)),
                        _mm512_load_si512((const void *)(qs_row[b] + 128)),
                        _mm512_load_si512((const void *)(qs_row[b] + 192)),
                        _mm256_load_si256((const __m256i *)bs_row[b]), &q4,
                        &m4v);
      out_vals[b] += (dw * d_row[b]) * (float)hsum4_lane_epi32_lo(q4) -
                     (dmw * d_row[b]) * (float)hsum4_lane_epi32_lo(m4v);
    }
    p += 176;
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q5_k_4rows_spec_avx512_vnni(const uint8_t *__restrict__ base,
                                size_t row_bytes, unsigned width,
                                unsigned batch_n, const uint8_t *next_p0,
                                size_t next_row_bytes,
                                float *__restrict__ out_base,
                                size_t out_stride) {
  unsigned nb = width / 256u;
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned bn = batch_n - b0;
    if (bn > 16u)
      bn = 16u;
    const __mmask16 bmask =
        (bn >= 16u) ? (__mmask16)0xffffu : (__mmask16)((1u << bn) - 1u);
#pragma clang loop unroll(disable)
    for (unsigned pair = 0u; pair < 2u; pair++) {
      const uint8_t *p0 = base + (size_t)(pair * 2u) * row_bytes;
      const uint8_t *p1 = p0 + row_bytes;
      const uint8_t *np0 =
          (pair == 0u) ? (base + row_bytes * 2u) : next_p0;
      const uint8_t *np1 =
          (pair == 0u)
              ? (base + row_bytes * 3u)
              : (next_p0 ? (next_p0 + next_row_bytes) : (const uint8_t *)0);
      __m512 tot0 = _mm512_setzero_ps();
      __m512 tot1 = _mm512_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          prefetch_q5k_block_l2(p0 + 176 * 4);
          prefetch_q5k_block_l2(p1 + 176 * 4);
        } else if (np0 && b0 + 16u >= batch_n && bi + 4u - nb < nb) {
          size_t noff = (size_t)(bi + 4u - nb) * 176u;
          prefetch_q5k_block_l2(np0 + noff);
          prefetch_q5k_block_l2(np1 + noff);
        }
        const int8_t (*qs_row)[256] = act_q8_k_qs[bi] + b0;
        const int16_t (*bs_row)[16] = act_q8_k_bsums[bi] + b0;
        __m512 d16 = _mm512_maskz_loadu_ps(bmask, act_q8_k_batch_d[bi] + b0);

#define Q5K_SPEC_ACCUM_ROW(ptr_, tot_vec_)                                     \
  do {                                                                         \
    uint16_t db_, dmb_;                                                        \
    __builtin_memcpy(&db_, (ptr_) + 0, 2);                                     \
    __builtin_memcpy(&dmb_, (ptr_) + 2, 2);                                    \
    __m512 dw_ = _mm512_set1_ps(f16_to_f32_f16c(db_));                         \
    __m512 dmw_ = _mm512_set1_ps(f16_to_f32_f16c(dmb_));                       \
    __m512i u0_, u1_, u2_, u3_, sq01_, sq23_;                                  \
    __m256i m16_;                                                              \
    q5k_vnni_unpack((ptr_) + 16, (ptr_) + 48, m4, &u0_, &u1_, &u2_, &u3_);     \
    q4k_vnni_expand_scales((ptr_) + 4, &sq01_, &sq23_, &m16_);                 \
    int32_t sq_arr_[16] __attribute__((aligned(64)));                          \
    int32_t sm_arr_[16] __attribute__((aligned(64)));                          \
    unsigned k_ = 0u;                                                          \
    for (; k_ + 3u < bn; k_ += 4u) {                                           \
      __m128i q0_, m0_, q1_, m1_, q2_, m2_, q3_, m3_;                          \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 0u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 0u]), &q0_, &m0_);    \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 1u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 1u]), &q1_, &m1_);    \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 2u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 2u]), &q2_, &m2_);    \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 0)),              \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 64)),             \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 128)),            \
          _mm512_load_si512((const void *)(qs_row[k_ + 3u] + 192)),            \
          _mm256_load_si256((const __m256i *)bs_row[k_ + 3u]), &q3_, &m3_);    \
      _mm_store_si128((__m128i *)(sq_arr_ + k_),                               \
                      hsum4x4_epi32(q0_, q1_, q2_, q3_));                      \
      _mm_store_si128((__m128i *)(sm_arr_ + k_),                               \
                      hsum4x4_epi32(m0_, m1_, m2_, m3_));                      \
    }                                                                          \
    for (; k_ < bn; k_++) {                                                    \
      __m128i q0_, m0_;                                                        \
      q4k_vnni_block_x4(                                                       \
          u0_, u1_, u2_, u3_, sq01_, sq23_, m16_,                              \
          _mm512_load_si512((const void *)(qs_row[k_] + 0)),                   \
          _mm512_load_si512((const void *)(qs_row[k_] + 64)),                  \
          _mm512_load_si512((const void *)(qs_row[k_] + 128)),                 \
          _mm512_load_si512((const void *)(qs_row[k_] + 192)),                 \
          _mm256_load_si256((const __m256i *)bs_row[k_]), &q0_, &m0_);         \
      sq_arr_[k_] = hsum4_lane_epi32_lo(q0_);                                  \
      sm_arr_[k_] = hsum4_lane_epi32_lo(m0_);                                  \
    }                                                                          \
    __m512i sq16_ = _mm512_maskz_load_epi32(bmask, sq_arr_);                   \
    __m512i sm16_ = _mm512_maskz_load_epi32(bmask, sm_arr_);                   \
    __m512 term_ = _mm512_sub_ps(                                              \
        _mm512_mul_ps(_mm512_mul_ps(dw_, d16), _mm512_cvtepi32_ps(sq16_)),     \
        _mm512_mul_ps(_mm512_mul_ps(dmw_, d16), _mm512_cvtepi32_ps(sm16_)));   \
    (tot_vec_) = _mm512_add_ps((tot_vec_), term_);                             \
  } while (0)

        Q5K_SPEC_ACCUM_ROW(p0, tot0);
        Q5K_SPEC_ACCUM_ROW(p1, tot1);
#undef Q5K_SPEC_ACCUM_ROW
        p0 += 176;
        p1 += 176;
      }

      float *dst_pair = out_base + (size_t)b0 * out_stride + (size_t)(pair * 2u);
      __m512 t0 = _mm512_unpacklo_ps(tot0, tot1);
      __m512 t1 = _mm512_unpackhi_ps(tot0, tot1);
#define Q5K_STORE_PAIR_LANE(lane_, k0_)                                        \
  do {                                                                         \
    __m128 v0_ = (lane_) == 0 ? _mm512_castps512_ps128(t0)                     \
                              : _mm512_extractf32x4_ps(t0, (lane_));           \
    _mm_storel_pi((__m64 *)(dst_pair + (size_t)((k0_) + 0u) * out_stride),     \
                  v0_);                                                        \
    if (bn > (k0_) + 1u)                                                       \
      _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((k0_) + 1u) * out_stride),   \
                    v0_);                                                      \
    if (bn > (k0_) + 2u) {                                                     \
      __m128 v1_ = (lane_) == 0 ? _mm512_castps512_ps128(t1)                   \
                                : _mm512_extractf32x4_ps(t1, (lane_));         \
      _mm_storel_pi((__m64 *)(dst_pair + (size_t)((k0_) + 2u) * out_stride),   \
                    v1_);                                                      \
      if (bn > (k0_) + 3u)                                                     \
        _mm_storeh_pi((__m64 *)(dst_pair + (size_t)((k0_) + 3u) * out_stride), \
                      v1_);                                                    \
    }                                                                          \
  } while (0)
      Q5K_STORE_PAIR_LANE(0, 0u);
      if (bn > 4u) {
        Q5K_STORE_PAIR_LANE(1, 4u);
        if (bn > 8u) {
          Q5K_STORE_PAIR_LANE(2, 8u);
          if (bn > 12u) {
            Q5K_STORE_PAIR_LANE(3, 12u);
          }
        }
      }
#undef Q5K_STORE_PAIR_LANE
    }
  }
}
#endif
#else
extern float dot_q5_k_avx512_vnni(const uint8_t *p, unsigned width);
extern void dot_q5_k_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                       const uint8_t *p2, const uint8_t *p3,
                                       unsigned width, float *o0, float *o1,
                                       float *o2, float *o3);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q5_k_batch_avx512_vnni(const uint8_t *p, unsigned width,
                                       unsigned batch_n, float *out_vals);
extern void dot_q5_k_4rows_spec_avx512_vnni(const uint8_t *__restrict__ base,
                                            size_t row_bytes, unsigned width,
                                            unsigned batch_n,
                                            const uint8_t *next_p0,
                                            size_t next_row_bytes,
                                            float *__restrict__ out_base,
                                            size_t out_stride);
#endif
#endif // AIAH_DEF_AVX512
#endif // !AIAH_HOST_TEST

static inline float dot_q5_k(const uint8_t *p, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q5_k_avx512_vnni(p, width);
  if (use_avx2)
    return dot_q5_k_avx2(p, width);
#endif
  return dot_q5_k_scalar(p, width);
}

static inline void dot_q5_k_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q5_k_4rows_avx512_vnni(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    dot_q5_k_4rows_avx2(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_q5_k(p0, width);
  *o1 = dot_q5_k(p1, width);
  *o2 = dot_q5_k(p2, width);
  *o3 = dot_q5_k(p3, width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q5_k_batch_row(const uint8_t *p, unsigned width,
                                      unsigned batch_n, float *out_vals) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q5_k_batch_avx512_vnni(p, width, batch_n, out_vals);
    return;
  }
  if (use_avx2) {
    dot_q5_k_batch_avx2(p, width, batch_n, out_vals);
    return;
  }
#endif
  dot_q5_k_batch_scalar(p, width, batch_n, out_vals);
}

static inline void dot_q5_k_4rows_batch(const uint8_t *base, size_t row_bytes,
                                        unsigned width, unsigned batch_n,
                                        const uint8_t *next_p0,
                                        size_t next_row_bytes, float *out_base,
                                        size_t out_stride) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q5_k_4rows_spec_avx512_vnni(base, row_bytes, width, batch_n, next_p0,
                                    next_row_bytes, out_base, out_stride);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    dot_q5_k_4rows_spec_avx2(base, row_bytes, width, batch_n, next_p0,
                             next_row_bytes, out_base, out_stride);
    return;
  }
#else
  (void)next_p0;
  (void)next_row_bytes;
#endif
  float tmp[AIAH_PREFILL_BATCH];
  for (unsigned rr = 0u; rr < 4u; rr++) {
    dot_q5_k_batch_scalar(base + (size_t)rr * row_bytes, width, batch_n, tmp);
    for (unsigned b = 0u; b < batch_n; b++)
      out_base[(size_t)b * out_stride + rr] = tmp[b];
  }
}
#endif
#endif // AIAH_ENABLE_Q5_K

// ---------------------------------------------------------------------------
// Q8_0 (32-weight blocks, 34 bytes: fp16 d + int8 qs[32])
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,avx512bw,avx512vl,f16c"))) static void
prepare_q8_0_into_avx512(const float *in, int8_t *dst_qs, float *dst_scale,
                         int32_t *dst_xsum, unsigned width) {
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
    int32_t qsum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
    dst_xsum[i / 32u] = qsum * 128;
  }
}

__attribute__((target("avx2,f16c"))) static void
prepare_q8_0_into_avx2(const float *in, int8_t *dst_qs, float *dst_scale,
                       int32_t *dst_xsum, unsigned width) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i sign_mask = _mm256_set1_epi32((int)0x80000000u);
  const __m256i half_bits = _mm256_set1_epi32(0x3f000000);
  const __m256i vmin = _mm256_set1_epi32(-127);
  const __m256i vmax = _mm256_set1_epi32(127);
  for (unsigned i = 0; i < width; i += 32u) {
    __m256 v0 = _mm256_loadu_ps(in + i + 0u);
    __m256 v1 = _mm256_loadu_ps(in + i + 8u);
    __m256 v2 = _mm256_loadu_ps(in + i + 16u);
    __m256 v3 = _mm256_loadu_ps(in + i + 24u);
    __m256 vm = _mm256_max_ps(
        _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
        _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm),
                           _mm256_extractf128_ps(vm, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = _mm_cvtss_f32(m4);
    float scale = amax / 127.0f;
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    __m128i sh = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT);
    dst_scale[i / 32u] = _mm_cvtss_f32(_mm_cvtph_ps(sh));
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 s0 = _mm256_mul_ps(v0, vinv);
    __m256 s1 = _mm256_mul_ps(v1, vinv);
    __m256 s2 = _mm256_mul_ps(v2, vinv);
    __m256 s3 = _mm256_mul_ps(v3, vinv);
    __m256i q0 = _mm256_cvttps_epi32(_mm256_add_ps(
        s0, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s0), sign_mask)))));
    __m256i q1 = _mm256_cvttps_epi32(_mm256_add_ps(
        s1, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s1), sign_mask)))));
    __m256i q2 = _mm256_cvttps_epi32(_mm256_add_ps(
        s2, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s2), sign_mask)))));
    __m256i q3 = _mm256_cvttps_epi32(_mm256_add_ps(
        s3, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s3), sign_mask)))));
    q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q0));
    q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q1));
    q2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q2));
    q3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q3));
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xd8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xd8);
    __m256i b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xd8);
    _mm256_storeu_si256((__m256i *)(dst_qs + i), b32);
    int32_t qsum = hsum8_epi32(
        _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
    dst_xsum[i / 32u] = qsum * 128;
  }
}
#if AIAH_ENABLE_BATCH_PREFILL && AIAH_ENABLE_Q8_0
#if AIAH_DEF_AVX512
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,f16c"))) AIAH_API void
prepare_q8_0_t_slice_avx512(const float *in, unsigned b, unsigned p0,
                            unsigned np) {
  const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
  const __m512i sign_mask = _mm512_set1_epi32((int)0x80000000u);
  const __m512i half_bits = _mm512_set1_epi32(0x3f000000);
  const __m512i vmin = _mm512_set1_epi32(-127);
  const __m512i vmax = _mm512_set1_epi32(127);
  for (unsigned pi = p0; pi < p0 + np; pi++) {
    const float *src = in + (size_t)(pi - p0) * 64u;
    int8_t *dst_qs = act_q8_0_t_qs8[pi][b];
    for (unsigned half = 0u; half < 2u; half++) {
      const float *p = src + half * 32u;
      __m512 v0 = _mm512_loadu_ps(p);
      __m512 v1 = _mm512_loadu_ps(p + 16u);
      __m512 a0 = _mm512_castsi512_ps(
          _mm512_and_epi32(_mm512_castps_si512(v0), abs_mask));
      __m512 a1 = _mm512_castsi512_ps(
          _mm512_and_epi32(_mm512_castps_si512(v1), abs_mask));
      float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
      float scale = amax / 127.0f;
      float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
      __m128i sh = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT);
      float sc_f = _mm_cvtss_f32(_mm_cvtph_ps(sh));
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
      _mm_store_si128((__m128i *)(dst_qs + half * 32u),
                      _mm512_cvtepi32_epi8(q0));
      _mm_store_si128((__m128i *)(dst_qs + half * 32u + 16u),
                      _mm512_cvtepi32_epi8(q1));
      int32_t qsum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
      if (half == 0u) {
        act_q8_0_t_s0[pi][b] = sc_f;
        act_q8_0_t_xsum0[pi][b] = qsum * 128;
      } else {
        act_q8_0_t_s1[pi][b] = sc_f;
        act_q8_0_t_xsum1[pi][b] = qsum * 128;
      }
    }
  }
}
#else
extern void prepare_q8_0_t_slice_avx512(const float *in, unsigned b,
                                        unsigned p0, unsigned np);
#endif

#if AIAH_DEF_AVX2
__attribute__((noinline, target("avx2,f16c"))) AIAH_API void
prepare_q8_0_t_slice_avx2(const float *in, unsigned b, unsigned p0,
                          unsigned np) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i sign_mask = _mm256_set1_epi32((int)0x80000000u);
  const __m256i half_bits = _mm256_set1_epi32(0x3f000000);
  const __m256i vmin = _mm256_set1_epi32(-127);
  const __m256i vmax = _mm256_set1_epi32(127);
  for (unsigned pi = p0; pi < p0 + np; pi++) {
    const float *src = in + (size_t)(pi - p0) * 64u;
    int8_t *dst_qs = act_q8_0_t_qs8[pi][b];
    for (unsigned half = 0u; half < 2u; half++) {
      const float *p = src + half * 32u;
      __m256 v0 = _mm256_loadu_ps(p + 0u);
      __m256 v1 = _mm256_loadu_ps(p + 8u);
      __m256 v2 = _mm256_loadu_ps(p + 16u);
      __m256 v3 = _mm256_loadu_ps(p + 24u);
      __m256 vm = _mm256_max_ps(
          _mm256_max_ps(_mm256_and_ps(v0, abs_mask),
                        _mm256_and_ps(v1, abs_mask)),
          _mm256_max_ps(_mm256_and_ps(v2, abs_mask),
                        _mm256_and_ps(v3, abs_mask)));
      __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm),
                             _mm256_extractf128_ps(vm, 1));
      m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
      m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
      float amax = _mm_cvtss_f32(m4);
      float scale = amax / 127.0f;
      float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
      __m128i sh = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT);
      float sc_f = _mm_cvtss_f32(_mm_cvtph_ps(sh));
      __m256 vinv = _mm256_set1_ps(inv);
      __m256 s0 = _mm256_mul_ps(v0, vinv);
      __m256 s1 = _mm256_mul_ps(v1, vinv);
      __m256 s2 = _mm256_mul_ps(v2, vinv);
      __m256 s3 = _mm256_mul_ps(v3, vinv);
      __m256i q0 = _mm256_cvttps_epi32(_mm256_add_ps(
          s0, _mm256_castsi256_ps(_mm256_or_si256(
                  half_bits,
                  _mm256_and_si256(_mm256_castps_si256(s0), sign_mask)))));
      __m256i q1 = _mm256_cvttps_epi32(_mm256_add_ps(
          s1, _mm256_castsi256_ps(_mm256_or_si256(
                  half_bits,
                  _mm256_and_si256(_mm256_castps_si256(s1), sign_mask)))));
      __m256i q2 = _mm256_cvttps_epi32(_mm256_add_ps(
          s2, _mm256_castsi256_ps(_mm256_or_si256(
                  half_bits,
                  _mm256_and_si256(_mm256_castps_si256(s2), sign_mask)))));
      __m256i q3 = _mm256_cvttps_epi32(_mm256_add_ps(
          s3, _mm256_castsi256_ps(_mm256_or_si256(
                  half_bits,
                  _mm256_and_si256(_mm256_castps_si256(s3), sign_mask)))));
      q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q0));
      q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q1));
      q2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q2));
      q3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q3));
      __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xd8);
      __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xd8);
      __m256i b32 =
          _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xd8);
      _mm256_store_si256((__m256i *)(dst_qs + half * 32u), b32);
      if (half == 0u) {
        act_q8_0_t_s0[pi][b] = sc_f;
      } else {
        act_q8_0_t_s1[pi][b] = sc_f;
      }
    }
  }
}
#else
extern void prepare_q8_0_t_slice_avx2(const float *in, unsigned b, unsigned p0,
                                      unsigned np);
#endif
#endif
#endif

__attribute__((noinline)) static void
prepare_q8_0_into(const float *in, int8_t *dst_qs, float *dst_scale,
                  int32_t *dst_xsum, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    prepare_q8_0_into_avx512(in, dst_qs, dst_scale, dst_xsum, width);
    return;
  }
  if (use_avx2 && use_f16c) {
    prepare_q8_0_into_avx2(in, dst_qs, dst_scale, dst_xsum, width);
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
    int32_t qsum = 0;
    for (unsigned j = 0; j < 32; j++) {
      float v = in[i + j] * inv;
      int q = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
      if (q > 127)
        q = 127;
      else if (q < -127)
        q = -127;
      dst_qs[i + j] = (int8_t)q;
      qsum += q;
    }
    dst_xsum[i / 32u] = qsum * 128;
  }
}

#if AIAH_ENABLE_Q4_0
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,avx512bw,avx512vl,f16c"))) static void
prepare_q8_0_4x8_into_avx512(const float *in, int8_t *dst_qs,
                             Q8_0_4x8Blk *dst_4x8, float *dst_scale,
                             int32_t *dst_xsum, unsigned width) {
  const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
  const __m512i sign_mask = _mm512_set1_epi32((int)0x80000000u);
  const __m512i half_bits = _mm512_set1_epi32(0x3f000000);
  const __m512i vmin = _mm512_set1_epi32(-127);
  const __m512i vmax = _mm512_set1_epi32(127);
  for (unsigned i = 0u; i < width; i += 32u) {
    unsigned bi = i >> 5;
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
    dst_scale[bi] = _mm_cvtss_f32(_mm_cvtph_ps(sh));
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
    __m128i b0 = _mm512_cvtepi32_epi8(q0);
    __m128i b1 = _mm512_cvtepi32_epi8(q1);
    _mm_storeu_si128((__m128i *)(dst_qs + i), b0);
    _mm_storeu_si128((__m128i *)(dst_qs + i + 16u), b1);
    __m256i x0 = _mm256_broadcastq_epi64(b0);
    __m256i x8 = _mm256_broadcastq_epi64(_mm_srli_si128(b0, 8));
    __m256i x16 = _mm256_broadcastq_epi64(b1);
    __m256i x24 = _mm256_broadcastq_epi64(_mm_srli_si128(b1, 8));
    _mm512_store_si512((void *)dst_4x8[bi].lo,
                       _mm512_inserti64x4(_mm512_castsi256_si512(x0), x8, 1));
    _mm512_store_si512((void *)dst_4x8[bi].hi,
                       _mm512_inserti64x4(_mm512_castsi256_si512(x16), x24, 1));
    int32_t qsum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
    dst_xsum[bi] = qsum * 128;
  }
}

__attribute__((target("avx2,f16c"))) static void
prepare_q8_0_4x8_into_avx2(const float *in, int8_t *dst_qs,
                           Q8_0_4x8Blk *dst_4x8, float *dst_scale,
                           int32_t *dst_xsum, unsigned width) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i sign_mask = _mm256_set1_epi32((int)0x80000000u);
  const __m256i half_bits = _mm256_set1_epi32(0x3f000000);
  const __m256i vmin = _mm256_set1_epi32(-127);
  const __m256i vmax = _mm256_set1_epi32(127);
  for (unsigned i = 0u; i < width; i += 32u) {
    unsigned bi = i >> 5;
    __m256 v0 = _mm256_loadu_ps(in + i + 0u);
    __m256 v1 = _mm256_loadu_ps(in + i + 8u);
    __m256 v2 = _mm256_loadu_ps(in + i + 16u);
    __m256 v3 = _mm256_loadu_ps(in + i + 24u);
    __m256 vm = _mm256_max_ps(
        _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
        _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm),
                           _mm256_extractf128_ps(vm, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = _mm_cvtss_f32(m4);
    float scale = amax / 127.0f;
    float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    __m128i sh = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT);
    dst_scale[bi] = _mm_cvtss_f32(_mm_cvtph_ps(sh));
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 s0 = _mm256_mul_ps(v0, vinv);
    __m256 s1 = _mm256_mul_ps(v1, vinv);
    __m256 s2 = _mm256_mul_ps(v2, vinv);
    __m256 s3 = _mm256_mul_ps(v3, vinv);
    __m256i q0 = _mm256_cvttps_epi32(_mm256_add_ps(
        s0, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s0), sign_mask)))));
    __m256i q1 = _mm256_cvttps_epi32(_mm256_add_ps(
        s1, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s1), sign_mask)))));
    __m256i q2 = _mm256_cvttps_epi32(_mm256_add_ps(
        s2, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s2), sign_mask)))));
    __m256i q3 = _mm256_cvttps_epi32(_mm256_add_ps(
        s3, _mm256_castsi256_ps(_mm256_or_si256(
                half_bits, _mm256_and_si256(_mm256_castps_si256(s3), sign_mask)))));
    q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q0));
    q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q1));
    q2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q2));
    q3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, q3));
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xd8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xd8);
    __m256i b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xd8);
    _mm256_storeu_si256((__m256i *)(dst_qs + i), b32);
    __m128i b0 = _mm256_castsi256_si128(b32);
    __m128i b1 = _mm256_extracti128_si256(b32, 1);
    _mm256_store_si256((__m256i *)(dst_4x8[bi].lo + 0u),
                       _mm256_broadcastq_epi64(b0));
    _mm256_store_si256((__m256i *)(dst_4x8[bi].lo + 32u),
                       _mm256_broadcastq_epi64(_mm_srli_si128(b0, 8)));
    _mm256_store_si256((__m256i *)(dst_4x8[bi].hi + 0u),
                       _mm256_broadcastq_epi64(b1));
    _mm256_store_si256((__m256i *)(dst_4x8[bi].hi + 32u),
                       _mm256_broadcastq_epi64(_mm_srli_si128(b1, 8)));
    int32_t qsum = hsum8_epi32(
        _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
    dst_xsum[bi] = qsum * 128;
  }
}
#endif

__attribute__((noinline)) static void
prepare_q8_0_4x8_into(const float *in, int8_t *dst_qs, Q8_0_4x8Blk *dst_4x8,
                      float *dst_scale, int32_t *dst_xsum, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    prepare_q8_0_4x8_into_avx512(in, dst_qs, dst_4x8, dst_scale, dst_xsum,
                                 width);
    return;
  }
  if (use_avx2 && use_f16c) {
    prepare_q8_0_4x8_into_avx2(in, dst_qs, dst_4x8, dst_scale, dst_xsum, width);
    return;
  }
#endif
  prepare_q8_0_into(in, dst_qs, dst_scale, dst_xsum, width);
  for (unsigned i = 0u; i < width; i += 32u) {
    unsigned bi = i >> 5;
    for (unsigned r = 0u; r < 4u; r++) {
      __builtin_memcpy(dst_4x8[bi].lo + (size_t)r * 8u, dst_qs + i + 0u, 8u);
      __builtin_memcpy(dst_4x8[bi].lo + 32u + (size_t)r * 8u, dst_qs + i + 8u,
                       8u);
      __builtin_memcpy(dst_4x8[bi].hi + (size_t)r * 8u, dst_qs + i + 16u, 8u);
      __builtin_memcpy(dst_4x8[bi].hi + 32u + (size_t)r * 8u, dst_qs + i + 24u,
                       8u);
    }
  }
}
#endif

static inline void prepare_q8_0(const float *in, unsigned width) {
#if AIAH_ENABLE_Q4_0
  prepare_q8_0_4x8_into(in, act_q8_0_batch[0], act_q8_0_4x8_batch[0],
                        act_q8_0_scale_batch[0], act_q8_0_xsum_batch[0], width);
#else
  prepare_q8_0_into(in, act_q8_0_batch[0], act_q8_0_scale_batch[0],
                    act_q8_0_xsum_batch[0], width);
#endif
}

#if AIAH_ENABLE_BATCH_PREFILL
static void prepare_q8_0_batch_slice(const float *in, unsigned b,
                                     unsigned off, unsigned len) {
#if AIAH_ENABLE_Q8_0
  if (off + len <= QUANT_Q8_0_T_MAX_WIDTH && (off & 63u) == 0u &&
      (len & 63u) == 0u) {
    unsigned p0 = off >> 6;
    unsigned np = len >> 6;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      prepare_q8_0_t_slice_avx512(in, b, p0, np);
      return;
    }
    if (use_avx2 && use_f16c) {
      prepare_q8_0_t_slice_avx2(in, b, p0, np);
      return;
    }
#endif
    for (unsigned pi = p0; pi < p0 + np; pi++) {
      float s_pair[2];
      int32_t xs_pair[2];
      prepare_q8_0_into(in + (size_t)(pi - p0) * 64u, act_q8_0_t_qs8[pi][b],
                        s_pair, xs_pair, 64u);
      act_q8_0_t_s0[pi][b] = s_pair[0];
      act_q8_0_t_s1[pi][b] = s_pair[1];
      act_q8_0_t_xsum0[pi][b] = xs_pair[0];
      act_q8_0_t_xsum1[pi][b] = xs_pair[1];
    }
    return;
  }
#endif
  prepare_q8_0_into(in, act_q8_0_batch[b] + off,
                    act_q8_0_scale_batch[b] + (off >> 5),
                    act_q8_0_xsum_batch[b] + (off >> 5), len);
}

static void prepare_q8_0_batch_slot(const float *in, unsigned b,
                                    unsigned width) {
  prepare_q8_0_batch_slice(in, b, 0u, width);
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
static __attribute__((unused)) void
dequant_row_q8_0(const uint8_t *p, float *out, unsigned width) {
  for (unsigned i = 0u; i < width; i += 32u) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float d = half_value[d_bits];
    const int8_t *qs = (const int8_t *)(p + 2);
    for (unsigned j = 0u; j < 32u; j++)
      out[i + j] = d * (float)qs[j];
    p += 34;
  }
}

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
#if AIAH_DEF_AVX2
__attribute__((always_inline, target("avx2"))) static inline int32_t
q8_0_avx2_block_sum(__m256i aw, __m256i w, const int8_t *x_ptr) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i x = _mm256_load_si256((const __m256i *)x_ptr);
  __m256i pairs = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x, w));
  return hsum8_epi32(_mm256_madd_epi16(pairs, ones));
}

__attribute__((target("avx2"))) AIAH_API float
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

__attribute__((target("avx2"))) AIAH_API void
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

__attribute__((target("avx2,fma,f16c"))) AIAH_API void
dot_q8_0_4rows_avx2(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                    const uint8_t *p3, unsigned width, float *o0, float *o1,
                    float *o2, float *o3) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m128 totals = _mm_setzero_ps();
  for (unsigned i = 0; i < width; i += 32u) {
    if (i + 32u * 4u < width) {
      __builtin_prefetch(p0 + 34 * 4, 0, 2);
      __builtin_prefetch(p1 + 34 * 4, 0, 2);
      __builtin_prefetch(p2 + 34 * 4, 0, 2);
      __builtin_prefetch(p3 + 34 * 4, 0, 2);
    }
    __m128 sx4 = _mm_set1_ps(act_q8_0_scale[i >> 5]);
    __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0 + i));
    uint16_t d0, d1, d2, d3;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __builtin_memcpy(&d2, p2, 2);
    __builtin_memcpy(&d3, p3, 2);
    __m256i w0 = _mm256_loadu_si256((const __m256i *)(p0 + 2));
    __m256i w1 = _mm256_loadu_si256((const __m256i *)(p1 + 2));
    __m256i w2 = _mm256_loadu_si256((const __m256i *)(p2 + 2));
    __m256i w3 = _mm256_loadu_si256((const __m256i *)(p3 + 2));
    __m256i a0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
        ones);
    __m256i a1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
        ones);
    __m256i a2 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x, w2)),
        ones);
    __m256i a3 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x, w3)),
        ones);
    __m128i s4 = hsum4x4_epi32(
        _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1)),
        _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1)),
        _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1)),
        _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1)));
    totals = _mm_fmadd_ps(_mm_mul_ps(f16x4_to_ps_f16c(d0, d1, d2, d3), sx4),
                          _mm_cvtepi32_ps(s4), totals);
    p0 += 34;
    p1 += 34;
    p2 += 34;
    p3 += 34;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

__attribute__((target("avx2,fma,f16c"))) AIAH_API void
matvec_q8_0_range_avx2(const uint8_t *base, size_t row_bytes, unsigned r_start,
                       unsigned r_end, unsigned width, const int8_t *x_arr,
                       const float *s_arr, float *dst) {
  const __m256i ones = _mm256_set1_epi16(1);
  for (unsigned r = r_start; r + 3u < r_end; r += 4u) {
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p1 = p0 + row_bytes;
    const uint8_t *p2 = p1 + row_bytes;
    const uint8_t *p3 = p2 + row_bytes;
    __m128 totals = _mm_setzero_ps();
    for (unsigned i = 0u; i < width; i += 32u) {
      if (i + 32u * 4u < width) {
        __builtin_prefetch(p0 + 34 * 4, 0, 2);
        __builtin_prefetch(p1 + 34 * 4, 0, 2);
        __builtin_prefetch(p2 + 34 * 4, 0, 2);
        __builtin_prefetch(p3 + 34 * 4, 0, 2);
      }
      __m128 sx4 = _mm_set1_ps(s_arr[i >> 5]);
      __m256i x = _mm256_load_si256((const __m256i *)(x_arr + i));
      uint16_t d0, d1, d2, d3;
      __builtin_memcpy(&d0, p0, 2);
      __builtin_memcpy(&d1, p1, 2);
      __builtin_memcpy(&d2, p2, 2);
      __builtin_memcpy(&d3, p3, 2);
      __m256i w0 = _mm256_loadu_si256((const __m256i *)(p0 + 2));
      __m256i w1 = _mm256_loadu_si256((const __m256i *)(p1 + 2));
      __m256i w2 = _mm256_loadu_si256((const __m256i *)(p2 + 2));
      __m256i w3 = _mm256_loadu_si256((const __m256i *)(p3 + 2));
      __m256i a0 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
          ones);
      __m256i a1 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
          ones);
      __m256i a2 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x, w2)),
          ones);
      __m256i a3 = _mm256_madd_epi16(
          _mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x, w3)),
          ones);
      __m128i s4 = hsum4x4_epi32(
          _mm_add_epi32(_mm256_castsi256_si128(a0),
                        _mm256_extracti128_si256(a0, 1)),
          _mm_add_epi32(_mm256_castsi256_si128(a1),
                        _mm256_extracti128_si256(a1, 1)),
          _mm_add_epi32(_mm256_castsi256_si128(a2),
                        _mm256_extracti128_si256(a2, 1)),
          _mm_add_epi32(_mm256_castsi256_si128(a3),
                        _mm256_extracti128_si256(a3, 1)));
      totals = _mm_fmadd_ps(_mm_mul_ps(f16x4_to_ps_f16c(d0, d1, d2, d3), sx4),
                            _mm_cvtepi32_ps(s4), totals);
      p0 += 34;
      p1 += 34;
      p2 += 34;
      p3 += 34;
    }
    _mm_storeu_ps(dst + (r - r_start), totals);
  }
}

#if AIAH_ENABLE_BATCH_PREFILL
// Always-inline 2-row x 4-token single-32-elem-block Q8_0 AVX2 strip helper:
// strictly keeps vpabsb + vpsignb + vpmaddubsw + vpmaddwd (NEVER u8 ^0x80 on
// Q8_0), 4-token hsum4x8_256_epi32 + 2-token pair tail + 1-token tail (0
// vphaddd / 0 vhaddps), peak <= 14/16 YMMs -> 0 vector spills, sequential FP32
// FMA -> 0-ULP exact with dot_q8_0_4rows_avx2 and scalar reference.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q8_0_avx2_2rows_1blk_impl(const uint8_t *__restrict__ w0_ptr,
                          const uint8_t *__restrict__ w1_ptr, __m128 dw0_4,
                          __m128 dw1_4, const int8_t *__restrict__ x_base,
                          const float *__restrict__ s_row, unsigned batch_n,
                          int first_blk, float *__restrict__ out0,
                          float *__restrict__ out1) {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i w0 = _mm256_loadu_si256((const __m256i *)w0_ptr);
  const __m256i w1 = _mm256_loadu_si256((const __m256i *)w1_ptr);
  const __m256i aw0 = _mm256_abs_epi8(w0);
  const __m256i aw1 = _mm256_abs_epi8(w1);
  const int8_t *xp = x_base;
  unsigned t = 0;
#pragma clang loop unroll(disable)
  for (; t + 3u < batch_n; t += 4u) {
    __m256i x0 = _mm256_load_si256((const __m256i *)(xp + 0));
    __m256i r0_0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0)), ones);
    __m256i r1_0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x0, w1)), ones);
    __m256i x1 = _mm256_load_si256((const __m256i *)(xp + 64));
    __m256i r0_1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x1, w0)), ones);
    __m256i r1_1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1)), ones);
    __m256i s0_01 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0_0, r0_1),
                                     _mm256_unpackhi_epi32(r0_0, r0_1));
    __m256i s1_01 = _mm256_add_epi32(_mm256_unpacklo_epi32(r1_0, r1_1),
                                     _mm256_unpackhi_epi32(r1_0, r1_1));

    __m256i x2 = _mm256_load_si256((const __m256i *)(xp + 128));
    __m256i r0_2 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x2, w0)), ones);
    __m256i r1_2 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x2, w1)), ones);
    __m256i x3 = _mm256_load_si256((const __m256i *)(xp + 192));
    __m256i r0_3 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x3, w0)), ones);
    __m256i r1_3 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x3, w1)), ones);
    __m256i s0_23 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0_2, r0_3),
                                     _mm256_unpackhi_epi32(r0_2, r0_3));
    __m256i s1_23 = _mm256_add_epi32(_mm256_unpacklo_epi32(r1_2, r1_3),
                                     _mm256_unpackhi_epi32(r1_2, r1_3));

    __m256i sum0 = _mm256_add_epi32(_mm256_unpacklo_epi64(s0_01, s0_23),
                                    _mm256_unpackhi_epi64(s0_01, s0_23));
    __m128i i0 = _mm_add_epi32(_mm256_castsi256_si128(sum0),
                               _mm256_extracti128_si256(sum0, 1));
    __m256i sum1 = _mm256_add_epi32(_mm256_unpacklo_epi64(s1_01, s1_23),
                                    _mm256_unpackhi_epi64(s1_01, s1_23));
    __m128i i1 = _mm_add_epi32(_mm256_castsi256_si128(sum1),
                               _mm256_extracti128_si256(sum1, 1));

    __m128 sb4 = _mm_loadu_ps(s_row + t);
    __m128 sc0 = _mm_mul_ps(dw0_4, sb4);
    __m128 sc1 = _mm_mul_ps(dw1_4, sb4);
    __m128 f0 = _mm_cvtepi32_ps(i0);
    __m128 f1 = _mm_cvtepi32_ps(i1);
    if (first_blk) {
      _mm_storeu_ps(out0 + t, _mm_mul_ps(sc0, f0));
      _mm_storeu_ps(out1 + t, _mm_mul_ps(sc1, f1));
    } else {
      _mm_storeu_ps(out0 + t, _mm_fmadd_ps(sc0, f0, _mm_loadu_ps(out0 + t)));
      _mm_storeu_ps(out1 + t, _mm_fmadd_ps(sc1, f1, _mm_loadu_ps(out1 + t)));
    }
    xp += 256;
  }
  if (t + 1u < batch_n) {
    __m256i x0 = _mm256_load_si256((const __m256i *)(xp + 0));
    __m256i r0_0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0)), ones);
    __m256i r1_0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x0, w1)), ones);
    __m256i x1 = _mm256_load_si256((const __m256i *)(xp + 64));
    __m256i r0_1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x1, w0)), ones);
    __m256i r1_1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1)), ones);
    __m256i s0_01 = _mm256_add_epi32(_mm256_unpacklo_epi32(r0_0, r0_1),
                                     _mm256_unpackhi_epi32(r0_0, r0_1));
    __m256i s1_01 = _mm256_add_epi32(_mm256_unpacklo_epi32(r1_0, r1_1),
                                     _mm256_unpackhi_epi32(r1_0, r1_1));
    __m256i sum01 = _mm256_add_epi32(_mm256_unpacklo_epi64(s0_01, s1_01),
                                     _mm256_unpackhi_epi64(s0_01, s1_01));
    __m128i i01 = _mm_add_epi32(_mm256_castsi256_si128(sum01),
                                _mm256_extracti128_si256(sum01, 1));
    __m128 sb2 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(s_row + t)));
    __m128 sb4 = _mm_movelh_ps(sb2, sb2);
    __m128 sc4 = _mm_mul_ps(_mm_movelh_ps(dw0_4, dw1_4), sb4);
    __m128 f4 = _mm_cvtepi32_ps(i01);
    __m128 res;
    if (first_blk) {
      res = _mm_mul_ps(sc4, f4);
    } else {
      __m128 c0 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(out0 + t)));
      __m128 c1 = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(out1 + t)));
      res = _mm_fmadd_ps(sc4, f4, _mm_movelh_ps(c0, c1));
    }
    _mm_storel_epi64((__m128i *)(out0 + t), _mm_castps_si128(res));
    _mm_storel_epi64((__m128i *)(out1 + t),
                     _mm_castps_si128(_mm_movehl_ps(res, res)));
    t += 2u;
    xp += 128;
  }
  if (t < batch_n) {
    __m256i xt = _mm256_load_si256((const __m256i *)xp);
    __m256i r0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(xt, w0)), ones);
    __m256i r1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(xt, w1)), ones);
    int32_t i0 = hsum8_epi32(r0);
    int32_t i1 = hsum8_epi32(r1);
    __m128 sbt = _mm_set_ss(s_row[t]);
    __m128 sc0 = _mm_mul_ss(dw0_4, sbt);
    __m128 sc1 = _mm_mul_ss(dw1_4, sbt);
    __m128 f0 = _mm_cvtsi32_ss(_mm_setzero_ps(), i0);
    __m128 f1 = _mm_cvtsi32_ss(_mm_setzero_ps(), i1);
    if (first_blk) {
      _mm_store_ss(out0 + t, _mm_mul_ss(sc0, f0));
      _mm_store_ss(out1 + t, _mm_mul_ss(sc1, f1));
    } else {
      _mm_store_ss(out0 + t, _mm_fmadd_ss(sc0, f0, _mm_load_ss(out0 + t)));
      _mm_store_ss(out1 + t, _mm_fmadd_ss(sc1, f1, _mm_load_ss(out1 + t)));
    }
  }
}

// Always-inline 2-row Q8_0 AVX2 strip helper: 4-token batched sequential FMA,
// ZERO dw[4] stack STLF bounce (_mm_shuffle_ps broadcast directly from XMM),
// ZERO vhaddps, ZERO vphaddd, 0-ULP exact with dot_q8_0_4rows_avx2 and
// dot_q8_0_4rows_spec_avx2.
__attribute__((always_inline, target("avx2,fma,f16c"))) static inline void
q8_0_avx2_2rows_strip_impl(const uint8_t *__restrict__ p0,
                           const uint8_t *__restrict__ p1,
                           const int8_t (*__restrict__ x_row)[64],
                           const float *__restrict__ s0_row,
                           const float *__restrict__ s1_row, unsigned batch_n,
                           int first_pi, float *__restrict__ out0,
                           float *__restrict__ out1) {
  uint16_t a0, b0, a1, b1;
  __builtin_memcpy(&a0, p0 + 0, 2);
  __builtin_memcpy(&b0, p0 + 34, 2);
  __builtin_memcpy(&a1, p1 + 0, 2);
  __builtin_memcpy(&b1, p1 + 34, 2);
  __m128 dwa4 = f16x4_to_ps_f16c(a0, a1, b0, b1);
  __m128 dw0_b0 = _mm_shuffle_ps(dwa4, dwa4, _MM_SHUFFLE(0, 0, 0, 0));
  __m128 dw1_b0 = _mm_shuffle_ps(dwa4, dwa4, _MM_SHUFFLE(1, 1, 1, 1));
  __m128 dw0_b1 = _mm_shuffle_ps(dwa4, dwa4, _MM_SHUFFLE(2, 2, 2, 2));
  __m128 dw1_b1 = _mm_shuffle_ps(dwa4, dwa4, _MM_SHUFFLE(3, 3, 3, 3));
  q8_0_avx2_2rows_1blk_impl(p0 + 2, p1 + 2, dw0_b0, dw1_b0, x_row[0] + 0, s0_row,
                            batch_n, first_pi, out0, out1);
  q8_0_avx2_2rows_1blk_impl(p0 + 36, p1 + 36, dw0_b1, dw1_b1, x_row[0] + 32,
                            s1_row, batch_n, 0, out0, out1);
}

// Compact single-loop pi-outer 4-row x (1..16)-token AVX2 Q8_0 speculative
// verify microkernel: 4 linear HW-prefetchable rows paired as (p0,p1) then
// (p2,p3) via 2-row x 4-token q8_0_avx2_2rows_strip_impl (with STLF-free
// _mm_shuffle_ps broadcast, plus 2-tok pair + 1-tok tail), pi+6 (+0/+64) +
// cross-row SW prefetch, exact vpabsb+vpsignb+vpmaddubsw+vpmaddwd, sequential
// FMA, ZERO vhaddps, 0 calls, 0 spills, 0-ULP bit-exact.
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q8_0_4rows_spec_strided_avx2(const uint8_t *__restrict__ base,
                                 size_t row_bytes, unsigned width,
                                 unsigned batch_n, const uint8_t *next_p0,
                                 size_t next_row_bytes,
                                 float *__restrict__ out_base,
                                 size_t out_stride) {
  unsigned np = width >> 6;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  float tot_r[4][16] __attribute__((aligned(16)));
  for (unsigned rr = 0; rr < 4u; rr++) {
    _mm_store_ps(&tot_r[rr][0], _mm_setzero_ps());
    _mm_store_ps(&tot_r[rr][4], _mm_setzero_ps());
    _mm_store_ps(&tot_r[rr][8], _mm_setzero_ps());
    _mm_store_ps(&tot_r[rr][12], _mm_setzero_ps());
  }

#pragma clang loop unroll(disable)
  for (unsigned pi = 0; pi < np; pi++) {
    if (pi + 6u < np) {
      __builtin_prefetch(p0 + 68 * 6, 0, 2);
      __builtin_prefetch(p0 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p1 + 68 * 6, 0, 2);
      __builtin_prefetch(p1 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p2 + 68 * 6, 0, 2);
      __builtin_prefetch(p2 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p3 + 68 * 6, 0, 2);
      __builtin_prefetch(p3 + 68 * 6 + 64, 0, 2);
    } else if (next_p0 && pi + 6u - np < np) {
      size_t noff = (size_t)(pi + 6u - np) * 68u;
      __builtin_prefetch(next_p0 + noff, 0, 2);
      __builtin_prefetch(next_p0 + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff + 64, 0, 2);
    }
    const int8_t (*x_row)[64] = act_q8_0_t_qs8[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    const uint8_t *ptrs[4] = {p0, p1, p2, p3};
#pragma clang loop unroll(disable)
    for (unsigned pair = 0u; pair < 2u; pair++) {
      q8_0_avx2_2rows_strip_impl(ptrs[pair * 2u + 0u], ptrs[pair * 2u + 1u],
                                 x_row, s0_row, s1_row, batch_n, 0,
                                 tot_r[pair * 2u + 0u], tot_r[pair * 2u + 1u]);
    }
    p0 += 68;
    p1 += 68;
    p2 += 68;
    p3 += 68;
  }
  for (unsigned b = 0; b < batch_n; b++) {
    float *dst = out_base + (size_t)b * out_stride;
    dst[0] = tot_r[0][b];
    dst[1] = tot_r[1][b];
    dst[2] = tot_r[2][b];
    dst[3] = tot_r[3][b];
  }
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q8_0_4rows_spec_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned width, unsigned batch_n,
                         const uint8_t *next_p0, size_t next_row_bytes,
                         float (*__restrict__ out_bx4)[4]) {
  dot_q8_0_4rows_spec_strided_avx2(base, row_bytes, width, batch_n, next_p0,
                                   next_row_bytes, &out_bx4[0][0], 4u);
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
dot_q8_0_tile_batch_avx2(const uint8_t *__restrict__ base, size_t row_bytes,
                         unsigned n_rows, unsigned width, unsigned batch_n,
                         float (*__restrict__ out_tile)[AIAH_PREFILL_BATCH]) {
  unsigned np = width >> 6;
  if (np > 0u) {
    const int8_t (*x_row)[64] = act_q8_0_t_qs8[0];
    const float *s0_row = act_q8_0_t_s0[0];
    const float *s1_row = act_q8_0_t_s1[0];
#pragma clang loop unroll(disable)
    for (unsigned rr = 0; rr + 1u < n_rows; rr += 2u) {
      const uint8_t *p0 = base + (size_t)rr * row_bytes;
      const uint8_t *p1 = p0 + row_bytes;
      if (rr + 3u < n_rows) {
        __builtin_prefetch(p0 + row_bytes * 2u, 0, 2);
        __builtin_prefetch(p1 + row_bytes * 2u, 0, 2);
      } else if (1u < np) {
        __builtin_prefetch(base + 68u, 0, 2);
        __builtin_prefetch(base + row_bytes + 68u, 0, 2);
      }
      q8_0_avx2_2rows_strip_impl(p0, p1, x_row, s0_row, s1_row, batch_n, 1,
                                 out_tile[rr], out_tile[rr + 1u]);
    }
  }
#pragma clang loop unroll(disable)
  for (unsigned pi = 1u; pi < np; pi++) {
    const int8_t (*x_row)[64] = act_q8_0_t_qs8[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    size_t poff = (size_t)pi * 68u;
#pragma clang loop unroll(disable)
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
      q8_0_avx2_2rows_strip_impl(p0, p1, x_row, s0_row, s1_row, batch_n, 0,
                                 out_tile[rr], out_tile[rr + 1u]);
    }
  }
}

__attribute__((target("avx2,fma"))) AIAH_API void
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
    t0 = _mm_cvtss_f32(
        _mm_fmadd_ss(_mm_set_ss(dw * s0[bi]),
                     _mm_set_ss((float)q8_0_avx2_block_sum(aw, w, x0 + i)),
                     _mm_set_ss(t0)));
    t1 = _mm_cvtss_f32(
        _mm_fmadd_ss(_mm_set_ss(dw * s1[bi]),
                     _mm_set_ss((float)q8_0_avx2_block_sum(aw, w, x1 + i)),
                     _mm_set_ss(t1)));
    t2 = _mm_cvtss_f32(
        _mm_fmadd_ss(_mm_set_ss(dw * s2[bi]),
                     _mm_set_ss((float)q8_0_avx2_block_sum(aw, w, x2 + i)),
                     _mm_set_ss(t2)));
    t3 = _mm_cvtss_f32(
        _mm_fmadd_ss(_mm_set_ss(dw * s3[bi]),
                     _mm_set_ss((float)q8_0_avx2_block_sum(aw, w, x3 + i)),
                     _mm_set_ss(t3)));
    p += 34;
  }
  *o0 = t0;
  *o1 = t1;
  *o2 = t2;
  *o3 = t3;
}

__attribute__((target("avx2,fma,f16c"))) AIAH_API float
dot_q8_0_t_slot_fma_avx2(const uint8_t *p, unsigned b, unsigned width) {
  const __m256i ones = _mm256_set1_epi16(1);
  unsigned np = width >> 6;
  __m128 tot = _mm_setzero_ps();
  for (unsigned pi = 0u; pi < np; pi++) {
    uint16_t a0, b0;
    __builtin_memcpy(&a0, p + 0, 2);
    __builtin_memcpy(&b0, p + 34, 2);
    __m128 dw = f16x4_to_ps_f16c(a0, b0, 0u, 0u);
    __m128 dw1 = _mm_shuffle_ps(dw, dw, 0x55);
    const int8_t *xp = act_q8_0_t_qs8[pi][b];
    __m256i w0 = _mm256_loadu_si256((const __m256i *)(p + 2));
    __m256i x0 = _mm256_load_si256((const __m256i *)(xp + 0));
    int32_t s0 = hsum8_epi32(_mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x0, w0)),
        ones));
    __m256i w1 = _mm256_loadu_si256((const __m256i *)(p + 36));
    __m256i x1 = _mm256_load_si256((const __m256i *)(xp + 32));
    int32_t s1 = hsum8_epi32(_mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x1, w1)),
        ones));
    __m128 sc0 = _mm_mul_ss(dw, _mm_set_ss(act_q8_0_t_s0[pi][b]));
    __m128 sc1 = _mm_mul_ss(dw1, _mm_set_ss(act_q8_0_t_s1[pi][b]));
    __m128 f0 = _mm_cvtsi32_ss(_mm_setzero_ps(), s0);
    __m128 f1 = _mm_cvtsi32_ss(_mm_setzero_ps(), s1);
    tot = (pi == 0u) ? _mm_mul_ss(sc0, f0) : _mm_fmadd_ss(sc0, f0, tot);
    tot = _mm_fmadd_ss(sc1, f1, tot);
    p += 68;
  }
  return _mm_cvtss_f32(tot);
}
#endif
#else
extern float dot_q8_0_avx2_at(const uint8_t *p, const int8_t *x_arr,
                              const float *s_arr, unsigned width);
extern void dot_q8_0_2rows_avx2(const uint8_t *p0, const uint8_t *p1,
                                unsigned width, float *out0, float *out1);
extern void dot_q8_0_4rows_avx2(const uint8_t *p0, const uint8_t *p1,
                                const uint8_t *p2, const uint8_t *p3,
                                unsigned width, float *o0, float *o1,
                                float *o2, float *o3);
extern void matvec_q8_0_range_avx2(const uint8_t *base, size_t row_bytes,
                                   unsigned r_start, unsigned r_end,
                                   unsigned width, const int8_t *x_arr,
                                   const float *s_arr, float *dst);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q8_0_4rows_spec_strided_avx2(const uint8_t *__restrict__ base,
                                             size_t row_bytes, unsigned width,
                                             unsigned batch_n,
                                             const uint8_t *next_p0,
                                             size_t next_row_bytes,
                                             float *__restrict__ out_base,
                                             size_t out_stride);
extern void dot_q8_0_4rows_spec_avx2(const uint8_t *__restrict__ base,
                                     size_t row_bytes, unsigned width,
                                     unsigned batch_n, const uint8_t *next_p0,
                                     size_t next_row_bytes,
                                     float (*__restrict__ out_bx4)[4]);
extern void dot_q8_0_tile_batch_avx2(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned n_rows,
    unsigned width, unsigned batch_n,
    float (*__restrict__ tile)[AIAH_PREFILL_BATCH]);
extern void dot_q8_0_4tok_avx2(const uint8_t *p, unsigned width, unsigned b0,
                               float *o0, float *o1, float *o2, float *o3);
extern float dot_q8_0_t_slot_fma_avx2(const uint8_t *p, unsigned b,
                                      unsigned width);
#endif
#endif // AIAH_DEF_AVX2

// ---------------------------------------------------------------------------
// AVX-512 VNNI Q8_0: 64 weights (2 blocks) per vpdpbusd, bit-exact (#4)
// ---------------------------------------------------------------------------
#if AIAH_DEF_AVX512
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API float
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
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

// Exact uint8 vpdpbusd 4-row Q8_0 decode kernel with cross-row L2 prefetch:
// Flips sign bit of int8 weights (u = w ^ 0x80 = w + 128 in [0, 255]) so ONE
// vpdpbusd computes 64 MACs (2 Q8_0 blocks) in 1 Port-0 cycle (2x faster than
// int16 vpdpwssd, zero vpmovsxbw/vpabsb/mask_sub), subtracting precomputed
// 128*sum(x) per 32-element block (100% bit-exact, zero saturation possible).
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q8_0_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           const uint8_t *next_p0, size_t next_row_bytes,
                           float *o0, float *o1, float *o2, float *o3) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  __m128 totals = _mm_setzero_ps();
  unsigned i = 0;
  for (; i + 64u <= width; i += 64u) {
    if (i + 64u * 4u < width) {
      __builtin_prefetch(p0 + 68 * 4, 0, 2);
      __builtin_prefetch(p0 + 68 * 4 + 64, 0, 2);
      __builtin_prefetch(p1 + 68 * 4, 0, 2);
      __builtin_prefetch(p1 + 68 * 4 + 64, 0, 2);
      __builtin_prefetch(p2 + 68 * 4, 0, 2);
      __builtin_prefetch(p2 + 68 * 4 + 64, 0, 2);
      __builtin_prefetch(p3 + 68 * 4, 0, 2);
      __builtin_prefetch(p3 + 68 * 4 + 64, 0, 2);
    } else if (next_p0) {
      size_t noff = (size_t)((i + 64u * 4u - width) >> 6) * 68u;
      if (noff + 68u <= next_row_bytes) {
        __builtin_prefetch(next_p0 + noff, 0, 2);
        __builtin_prefetch(next_p0 + noff + 64, 0, 2);
        __builtin_prefetch(next_p0 + next_row_bytes + noff, 0, 2);
        __builtin_prefetch(next_p0 + next_row_bytes + noff + 64, 0, 2);
        __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff, 0, 2);
        __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff + 64, 0, 2);
        __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff, 0, 2);
        __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff + 64, 0, 2);
      }
    }
    unsigned bi = i / 32u;
    __m128 sx0 = _mm_set1_ps(act_q8_0_scale[bi + 0u]);
    __m128 sx1 = _mm_set1_ps(act_q8_0_scale[bi + 1u]);
    __m128i xs0 = _mm_set1_epi32(act_q8_0_xsum[bi + 0u]);
    __m128i xs1 = _mm_set1_epi32(act_q8_0_xsum[bi + 1u]);
    __m512i x = _mm512_load_si512((const void *)(act_q8_0 + i));

    uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
    __builtin_memcpy(&a0, p0 + 0, 2);
    __builtin_memcpy(&b0, p0 + 34, 2);
    __builtin_memcpy(&a1, p1 + 0, 2);
    __builtin_memcpy(&b1, p1 + 34, 2);
    __builtin_memcpy(&a2, p2 + 0, 2);
    __builtin_memcpy(&b2, p2 + 34, 2);
    __builtin_memcpy(&a3, p3 + 0, 2);
    __builtin_memcpy(&b3, p3 + 34, 2);

#define Q8_0_LOAD_U64(ptr)                                                     \
  _mm512_xor_si512(                                                            \
      _mm512_inserti64x4(                                                      \
          _mm512_castsi256_si512(                                              \
              _mm256_loadu_si256((const __m256i *)((ptr) + 2))),               \
          _mm256_loadu_si256((const __m256i *)((ptr) + 36)), 1),               \
      sign80)

    __m512i q0 = _mm512_dpbusd_epi32(zero, Q8_0_LOAD_U64(p0), x);
    __m512i q1 = _mm512_dpbusd_epi32(zero, Q8_0_LOAD_U64(p1), x);
    __m512i q2 = _mm512_dpbusd_epi32(zero, Q8_0_LOAD_U64(p2), x);
    __m512i q3 = _mm512_dpbusd_epi32(zero, Q8_0_LOAD_U64(p3), x);
#undef Q8_0_LOAD_U64

    __m512i t0 = _mm512_unpacklo_epi32(q0, q1);
    __m512i t1 = _mm512_unpackhi_epi32(q0, q1);
    __m512i t2 = _mm512_unpacklo_epi32(q2, q3);
    __m512i t3 = _mm512_unpackhi_epi32(q2, q3);
    __m512i s01 = _mm512_add_epi32(t0, t1);
    __m512i s23 = _mm512_add_epi32(t2, t3);
    __m512i red = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23),
                                   _mm512_unpackhi_epi64(s01, s23));
    __m256i rlo = _mm512_castsi512_si256(red);
    __m256i rhi = _mm512_extracti64x4_epi64(red, 1);
    __m128i s0_4 = _mm_sub_epi32(
        _mm_add_epi32(_mm256_castsi256_si128(rlo),
                      _mm256_extracti128_si256(rlo, 1)),
        xs0);
    __m128i s1_4 = _mm_sub_epi32(
        _mm_add_epi32(_mm256_castsi256_si128(rhi),
                      _mm256_extracti128_si256(rhi, 1)),
        xs1);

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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
matvec_q8_0_range_avx512_vnni(const uint8_t *base, size_t row_bytes,
                              unsigned r_start, unsigned r_end, unsigned width,
                              const int8_t *x_arr, const float *s_arr,
                              const int32_t *xs_arr, float *dst) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  for (unsigned r = r_start; r + 3u < r_end; r += 4u) {
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p1 = p0 + row_bytes;
    const uint8_t *p2 = p1 + row_bytes;
    const uint8_t *p3 = p2 + row_bytes;
    const uint8_t *next_p0 =
        (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
    __m128 totals = _mm_setzero_ps();
    unsigned i = 0u;
    for (; i + 64u <= width; i += 64u) {
      if (i + 64u * 4u < width) {
        __builtin_prefetch(p0 + 68 * 4, 0, 2);
        __builtin_prefetch(p0 + 68 * 4 + 64, 0, 2);
        __builtin_prefetch(p1 + 68 * 4, 0, 2);
        __builtin_prefetch(p1 + 68 * 4 + 64, 0, 2);
        __builtin_prefetch(p2 + 68 * 4, 0, 2);
        __builtin_prefetch(p2 + 68 * 4 + 64, 0, 2);
        __builtin_prefetch(p3 + 68 * 4, 0, 2);
        __builtin_prefetch(p3 + 68 * 4 + 64, 0, 2);
      } else if (next_p0) {
        size_t noff = (size_t)((i + 64u * 4u - width) >> 6) * 68u;
        if (noff + 68u <= row_bytes) {
          __builtin_prefetch(next_p0 + noff, 0, 2);
          __builtin_prefetch(next_p0 + noff + 64, 0, 2);
          __builtin_prefetch(next_p0 + row_bytes + noff, 0, 2);
          __builtin_prefetch(next_p0 + row_bytes + noff + 64, 0, 2);
          __builtin_prefetch(next_p0 + row_bytes * 2u + noff, 0, 2);
          __builtin_prefetch(next_p0 + row_bytes * 2u + noff + 64, 0, 2);
          __builtin_prefetch(next_p0 + row_bytes * 3u + noff, 0, 2);
          __builtin_prefetch(next_p0 + row_bytes * 3u + noff + 64, 0, 2);
        }
      }
      unsigned bi = i / 32u;
      __m128 sx0 = _mm_set1_ps(s_arr[bi + 0u]);
      __m128 sx1 = _mm_set1_ps(s_arr[bi + 1u]);
      __m128i xs0 = _mm_set1_epi32(xs_arr[bi + 0u]);
      __m128i xs1 = _mm_set1_epi32(xs_arr[bi + 1u]);
      __m512i x = _mm512_load_si512((const void *)(x_arr + i));

      uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
      __builtin_memcpy(&a0, p0 + 0, 2);
      __builtin_memcpy(&b0, p0 + 34, 2);
      __builtin_memcpy(&a1, p1 + 0, 2);
      __builtin_memcpy(&b1, p1 + 34, 2);
      __builtin_memcpy(&a2, p2 + 0, 2);
      __builtin_memcpy(&b2, p2 + 34, 2);
      __builtin_memcpy(&a3, p3 + 0, 2);
      __builtin_memcpy(&b3, p3 + 34, 2);

#define Q8_0_RNG_LOAD_U64(ptr)                                                 \
  _mm512_xor_si512(                                                            \
      _mm512_inserti64x4(                                                      \
          _mm512_castsi256_si512(                                              \
              _mm256_loadu_si256((const __m256i *)((ptr) + 2))),               \
          _mm256_loadu_si256((const __m256i *)((ptr) + 36)), 1),               \
      sign80)

      __m512i q0 = _mm512_dpbusd_epi32(zero, Q8_0_RNG_LOAD_U64(p0), x);
      __m512i q1 = _mm512_dpbusd_epi32(zero, Q8_0_RNG_LOAD_U64(p1), x);
      __m512i q2 = _mm512_dpbusd_epi32(zero, Q8_0_RNG_LOAD_U64(p2), x);
      __m512i q3 = _mm512_dpbusd_epi32(zero, Q8_0_RNG_LOAD_U64(p3), x);
#undef Q8_0_RNG_LOAD_U64

      __m512i t0 = _mm512_unpacklo_epi32(q0, q1);
      __m512i t1 = _mm512_unpackhi_epi32(q0, q1);
      __m512i t2 = _mm512_unpacklo_epi32(q2, q3);
      __m512i t3 = _mm512_unpackhi_epi32(q2, q3);
      __m512i s01 = _mm512_add_epi32(t0, t1);
      __m512i s23 = _mm512_add_epi32(t2, t3);
      __m512i red = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23),
                                     _mm512_unpackhi_epi64(s01, s23));
      __m256i rlo = _mm512_castsi512_si256(red);
      __m256i rhi = _mm512_extracti64x4_epi64(red, 1);
      __m128i s0_4 = _mm_sub_epi32(
          _mm_add_epi32(_mm256_castsi256_si128(rlo),
                        _mm256_extracti128_si256(rlo, 1)),
          xs0);
      __m128i s1_4 = _mm_sub_epi32(
          _mm_add_epi32(_mm256_castsi256_si128(rhi),
                        _mm256_extracti128_si256(rhi, 1)),
          xs1);

      __m128 dw0_4 = f16x4_to_ps_f16c(a0, a1, a2, a3);
      __m128 dw1_4 = f16x4_to_ps_f16c(b0, b1, b2, b3);
      totals = _mm_fmadd_ps(_mm_mul_ps(dw0_4, sx0), _mm_cvtepi32_ps(s0_4),
                            totals);
      totals = _mm_fmadd_ps(_mm_mul_ps(dw1_4, sx1), _mm_cvtepi32_ps(s1_4),
                            totals);

      p0 += 68;
      p1 += 68;
      p2 += 68;
      p3 += 68;
    }
    if (i < width) {
      float res[4];
      _mm_storeu_ps(res, totals);
      unsigned bi = i / 32u;
      res[0] += dot_q8_0_avx2_at(p0, x_arr + i, s_arr + bi, width - i);
      res[1] += dot_q8_0_avx2_at(p1, x_arr + i, s_arr + bi, width - i);
      res[2] += dot_q8_0_avx2_at(p2, x_arr + i, s_arr + bi, width - i);
      res[3] += dot_q8_0_avx2_at(p3, x_arr + i, s_arr + bi, width - i);
      _mm_storeu_ps(dst + (r - r_start), _mm_loadu_ps(res));
    } else {
      _mm_storeu_ps(dst + (r - r_start), totals);
    }
  }
}

#if AIAH_ENABLE_BATCH_PREFILL
// Bit-exact uint8 vpdpbusd 2-row Q8_0 strip microkernel:
// Uses u = w ^ 0x80 so 1 vpdpbusd computes 64 MACs (2 Q8_0 blocks) at 2x
// Port-0 throughput vs int16 vpdpwssd and half the L1d activation footprint
// (4 KiB per 32-token int8 strip, 0 spills, 100% bit-exact int32 arithmetic).
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
q8_0_vpdpbusd_2rows_strip_impl(const uint8_t *__restrict__ p0,
                               const uint8_t *__restrict__ p1,
                               const int8_t (*__restrict__ x_row)[64],
                               const float *__restrict__ s0_row,
                               const float *__restrict__ s1_row,
                               const int32_t *__restrict__ xs0_row,
                               const int32_t *__restrict__ xs1_row,
                               unsigned b_start, unsigned b_end, int first_pi,
                               float *__restrict__ out0,
                               float *__restrict__ out1) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  uint16_t a0, b0, a1, b1;
  __builtin_memcpy(&a0, p0 + 0, 2);
  __builtin_memcpy(&b0, p0 + 34, 2);
  __builtin_memcpy(&a1, p1 + 0, 2);
  __builtin_memcpy(&b1, p1 + 34, 2);
  __m128 dw = f16x4_to_ps_f16c(a0, b0, a1, b1);
  // [dw0_0 x4, dw1_0 x4] and [dw0_1 x4, dw1_1 x4] for 256-bit YMM FP32 FMA.
  __m256 dw_b0 = _mm256_insertf128_ps(
      _mm256_zextps128_ps256(_mm_shuffle_ps(dw, dw, 0x00)),
      _mm_shuffle_ps(dw, dw, 0xaa), 1);
  __m256 dw_b1 = _mm256_insertf128_ps(
      _mm256_zextps128_ps256(_mm_shuffle_ps(dw, dw, 0x55)),
      _mm_shuffle_ps(dw, dw, 0xff), 1);
  __m512i u0 = _mm512_xor_si512(
      _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p0 + 2))),
          _mm256_loadu_si256((const __m256i *)(p0 + 36)), 1),
      sign80);
  __m512i u1 = _mm512_xor_si512(
      _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p1 + 2))),
          _mm256_loadu_si256((const __m256i *)(p1 + 36)), 1),
      sign80);
  unsigned b = b_start;
  for (; b + 3u < b_end; b += 4u) {
    __m512i x0 = _mm512_load_si512((const void *)x_row[b + 0u]);
    __m512i x1 = _mm512_load_si512((const void *)x_row[b + 1u]);
    __m512i x2 = _mm512_load_si512((const void *)x_row[b + 2u]);
    __m512i x3 = _mm512_load_si512((const void *)x_row[b + 3u]);

    __m512i q00 = _mm512_dpbusd_epi32(zero, u0, x0);
    __m512i q01 = _mm512_dpbusd_epi32(zero, u0, x1);
    __m512i q02 = _mm512_dpbusd_epi32(zero, u0, x2);
    __m512i q03 = _mm512_dpbusd_epi32(zero, u0, x3);

    __m512i q10 = _mm512_dpbusd_epi32(zero, u1, x0);
    __m512i q11 = _mm512_dpbusd_epi32(zero, u1, x1);
    __m512i q12 = _mm512_dpbusd_epi32(zero, u1, x2);
    __m512i q13 = _mm512_dpbusd_epi32(zero, u1, x3);

    // Hybrid Port-5 / Port-0 horizontal reduction:
    // Row 0 uses in-lane vpunpck (6 Port-5 shuffles); Row 1 uses Port-0
    // vpsrlq/vpsllq + masked blend + 2 vpunpckq (2 Port-5 shuffles), cutting
    // Port-5 shuffle bottleneck from 16 -> 8 in-lane shuffles and balancing P0/P5.
    __m512i r0a = _mm512_add_epi32(_mm512_unpacklo_epi32(q00, q01),
                                   _mm512_unpackhi_epi32(q00, q01));
    __m512i r0b = _mm512_add_epi32(_mm512_unpacklo_epi32(q02, q03),
                                   _mm512_unpackhi_epi32(q02, q03));
    __m512i r0 = _mm512_add_epi32(_mm512_unpacklo_epi64(r0a, r0b),
                                  _mm512_unpackhi_epi64(r0a, r0b));

    __m512i s10 = _mm512_add_epi32(q10, _mm512_srli_epi64(q10, 32));
    __m512i s11 = _mm512_add_epi32(q11, _mm512_srli_epi64(q11, 32));
    __m512i s12 = _mm512_add_epi32(q12, _mm512_srli_epi64(q12, 32));
    __m512i s13 = _mm512_add_epi32(q13, _mm512_srli_epi64(q13, 32));
    __m512i m1a = _mm512_mask_mov_epi32(s10, (__mmask16)0xaaaa,
                                        _mm512_slli_epi64(s11, 32));
    __m512i m1b = _mm512_mask_mov_epi32(s12, (__mmask16)0xaaaa,
                                        _mm512_slli_epi64(s13, 32));
    __m512i r1 = _mm512_add_epi32(_mm512_unpacklo_epi64(m1a, m1b),
                                  _mm512_unpackhi_epi64(m1a, m1b));

    // Fold 128-bit lane pairs across both rows simultaneously:
    // sum = [r0_blk0, r0_blk1, r1_blk0, r1_blk1] -> YMM sum_b0, sum_b1.
    __m512i sum = _mm512_add_epi32(_mm512_shuffle_i64x2(r0, r1, 0x88),
                                   _mm512_shuffle_i64x2(r0, r1, 0xdd));
    __m256i sum_b0 = _mm512_castsi512_si256(_mm512_shuffle_i64x2(sum, sum, 0x08));
    __m256i sum_b1 = _mm512_castsi512_si256(_mm512_shuffle_i64x2(sum, sum, 0x0d));

    __m256i xs0_8 = _mm256_broadcastsi128_si256(
        _mm_load_si128((const __m128i *)(xs0_row + b)));
    __m256i xs1_8 = _mm256_broadcastsi128_si256(
        _mm_load_si128((const __m128i *)(xs1_row + b)));
    __m256 sx0_8 = _mm256_broadcast_ps((const __m128 *)(s0_row + b));
    __m256 sx1_8 = _mm256_broadcast_ps((const __m128 *)(s1_row + b));
    __m256 fs0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum_b0, xs0_8));
    __m256 fs1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum_b1, xs1_8));
    __m256 t8;
    if (first_pi) {
      t8 = _mm256_fmadd_ps(_mm256_mul_ps(dw_b0, sx0_8), fs0,
                           _mm256_setzero_ps());
    } else {
      __m256 cur8 = _mm256_insertf128_ps(
          _mm256_zextps128_ps256(_mm_loadu_ps(out0 + b)),
          _mm_loadu_ps(out1 + b), 1);
      t8 = _mm256_fmadd_ps(_mm256_mul_ps(dw_b0, sx0_8), fs0, cur8);
    }
    t8 = _mm256_fmadd_ps(_mm256_mul_ps(dw_b1, sx1_8), fs1, t8);
    _mm_storeu_ps(out0 + b, _mm256_castps256_ps128(t8));
    _mm_storeu_ps(out1 + b, _mm256_extractf128_ps(t8, 1));
  }
  float dwa[4];
  _mm_storeu_ps(dwa, dw);
  for (; b < b_end; b++) {
    __m512i x = _mm512_load_si512((const void *)x_row[b]);
    __m512i q0 = _mm512_dpbusd_epi32(zero, u0, x);
    __m512i q1 = _mm512_dpbusd_epi32(zero, u1, x);
    int32_t s00 = hsum8_epi32(_mm512_castsi512_si256(q0)) - xs0_row[b];
    int32_t s01 = hsum8_epi32(_mm512_extracti64x4_epi64(q0, 1)) - xs1_row[b];
    int32_t s10 = hsum8_epi32(_mm512_castsi512_si256(q1)) - xs0_row[b];
    int32_t s11 = hsum8_epi32(_mm512_extracti64x4_epi64(q1, 1)) - xs1_row[b];
    __m128 sc0_0 = _mm_mul_ss(_mm_set_ss(dwa[0]), _mm_set_ss(s0_row[b]));
    __m128 sc0_1 = _mm_mul_ss(_mm_set_ss(dwa[1]), _mm_set_ss(s1_row[b]));
    __m128 sc1_0 = _mm_mul_ss(_mm_set_ss(dwa[2]), _mm_set_ss(s0_row[b]));
    __m128 sc1_1 = _mm_mul_ss(_mm_set_ss(dwa[3]), _mm_set_ss(s1_row[b]));
    __m128 c0 = first_pi ? _mm_setzero_ps() : _mm_set_ss(out0[b]);
    __m128 c1 = first_pi ? _mm_setzero_ps() : _mm_set_ss(out1[b]);
    c0 = _mm_fmadd_ss(sc0_0, _mm_cvtsi32_ss(_mm_setzero_ps(), s00), c0);
    c0 = _mm_fmadd_ss(sc0_1, _mm_cvtsi32_ss(_mm_setzero_ps(), s01), c0);
    c1 = _mm_fmadd_ss(sc1_0, _mm_cvtsi32_ss(_mm_setzero_ps(), s10), c1);
    c1 = _mm_fmadd_ss(sc1_1, _mm_cvtsi32_ss(_mm_setzero_ps(), s11), c1);
    out0[b] = _mm_cvtss_f32(c0);
    out1[b] = _mm_cvtss_f32(c1);
  }
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q8_0_vpdpbusd_2rows_strip_first(const uint8_t *p0, const uint8_t *p1,
                                const int8_t (*x_row)[64], const float *s0_row,
                                const float *s1_row, const int32_t *xs0_row,
                                const int32_t *xs1_row, unsigned b_start,
                                unsigned b_end, float *out0, float *out1) {
  q8_0_vpdpbusd_2rows_strip_impl(p0, p1, x_row, s0_row, s1_row, xs0_row,
                                 xs1_row, b_start, b_end, 1, out0, out1);
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
q8_0_vpdpbusd_2rows_strip_acc(const uint8_t *p0, const uint8_t *p1,
                              const int8_t (*x_row)[64], const float *s0_row,
                              const float *s1_row, const int32_t *xs0_row,
                              const int32_t *xs1_row, unsigned b_start,
                              unsigned b_end, float *out0, float *out1) {
  q8_0_vpdpbusd_2rows_strip_impl(p0, p1, x_row, s0_row, s1_row, xs0_row,
                                 xs1_row, b_start, b_end, 0, out0, out1);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q8_0_2rows_batch_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                 unsigned width, unsigned batch_n,
                                 float *out0, float *out1) {
  unsigned np = width >> 6;
  for (unsigned pi = 0; pi < np; pi++) {
    __builtin_prefetch(p0 + 68 * 4, 0, 2);
    __builtin_prefetch(p1 + 68 * 4, 0, 2);
    if (pi == 0u)
      q8_0_vpdpbusd_2rows_strip_first(
          p0, p1, act_q8_0_t_qs8[pi], act_q8_0_t_s0[pi], act_q8_0_t_s1[pi],
          act_q8_0_t_xsum0[pi], act_q8_0_t_xsum1[pi], 0u, batch_n, out0, out1);
    else
      q8_0_vpdpbusd_2rows_strip_acc(
          p0, p1, act_q8_0_t_qs8[pi], act_q8_0_t_s0[pi], act_q8_0_t_s1[pi],
          act_q8_0_t_xsum0[pi], act_q8_0_t_xsum1[pi], 0u, batch_n, out0, out1);
    p0 += 68;
    p1 += 68;
  }
}

// A4 AMD Zen 4 2-row Q8_0 strip dispatch for 4-row x (1..16)-token speculative
// verify with direct strided store: reads act_q8_0_t_* directly (zero
// Q8_0SpecMeta stack transpose), strict 0-ULP bit-exact with Intel 4-row path.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
dot_q8_0_4rows_spec_zen4_strided_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    unsigned batch_n, const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride) {
  unsigned np = width >> 6;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  float tot_r[4][16] __attribute__((aligned(64)));
  for (unsigned pi = 0u; pi < np; pi++) {
    if (pi + 6u < np) {
      __builtin_prefetch(p0 + 68 * 6, 0, 2);
      __builtin_prefetch(p0 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p1 + 68 * 6, 0, 2);
      __builtin_prefetch(p1 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p2 + 68 * 6, 0, 2);
      __builtin_prefetch(p2 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p3 + 68 * 6, 0, 2);
      __builtin_prefetch(p3 + 68 * 6 + 64, 0, 2);
    } else if (next_p0 && pi + 6u - np < np) {
      size_t noff = (size_t)(pi + 6u - np) * 68u;
      __builtin_prefetch(next_p0 + noff, 0, 2);
      __builtin_prefetch(next_p0 + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff + 64, 0, 2);
    }
    const int8_t (*x_row)[64] = act_q8_0_t_qs8[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    const int32_t *xs0_row = act_q8_0_t_xsum0[pi];
    const int32_t *xs1_row = act_q8_0_t_xsum1[pi];
    if (pi == 0u) {
      q8_0_vpdpbusd_2rows_strip_first(p0, p1, x_row, s0_row, s1_row, xs0_row,
                                      xs1_row, 0u, batch_n, tot_r[0], tot_r[1]);
      q8_0_vpdpbusd_2rows_strip_first(p2, p3, x_row, s0_row, s1_row, xs0_row,
                                      xs1_row, 0u, batch_n, tot_r[2], tot_r[3]);
    } else {
      q8_0_vpdpbusd_2rows_strip_acc(p0, p1, x_row, s0_row, s1_row, xs0_row,
                                    xs1_row, 0u, batch_n, tot_r[0], tot_r[1]);
      q8_0_vpdpbusd_2rows_strip_acc(p2, p3, x_row, s0_row, s1_row, xs0_row,
                                    xs1_row, 0u, batch_n, tot_r[2], tot_r[3]);
    }
    p0 += 68;
    p1 += 68;
    p2 += 68;
    p3 += 68;
  }
  if (np == 0u) {
    for (unsigned b = 0u; b < batch_n; b++) {
      float *dst = out_base + (size_t)b * out_stride;
      dst[0] = 0.0f;
      dst[1] = 0.0f;
      dst[2] = 0.0f;
      dst[3] = 0.0f;
    }
    return;
  }
  for (unsigned b = 0u; b < batch_n; b++) {
    float *dst = out_base + (size_t)b * out_stride;
    dst[0] = tot_r[0][b];
    dst[1] = tot_r[1][b];
    dst[2] = tot_r[2][b];
    dst[3] = tot_r[3][b];
  }
}

// A2 Dedicated pi-inner 4-row x (2..16)-token AVX-512 VNNI Q8_0 speculative
// verify microkernel with direct strided store + AMD Zen 4 2-row strip
// dispatch (!quant_is_intel()): linear HW-prefetchable streams for 4 rows,
// 0 calls, 0 spills, 0 STLF, 0-ULP bit-exact.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q8_0_4rows_spec_strided_avx512_vnni(const uint8_t *__restrict__ base,
                                        size_t row_bytes, unsigned width,
                                        unsigned batch_n,
                                        const uint8_t *next_p0,
                                        size_t next_row_bytes,
                                        float *__restrict__ out_base,
                                        size_t out_stride) {
  if (!quant_is_intel()) {
    dot_q8_0_4rows_spec_zen4_strided_avx512_vnni(
        base, row_bytes, width, batch_n, next_p0, next_row_bytes, out_base,
        out_stride);
    return;
  }
  unsigned np = width >> 6;
  const uint8_t *p0 = base;
  const uint8_t *p1 = base + row_bytes;
  const uint8_t *p2 = base + row_bytes * 2u;
  const uint8_t *p3 = base + row_bytes * 3u;
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  const __m512i idx_dup4 =
      _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  const __m512i idx_dup4_hi =
      _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);

  // Each tot_g holds 4 rows x 4 tokens in row-major order:
  // [r0(t0..3), r1(t0..3), r2(t0..3), r3(t0..3)] so xs0/xs1/sc0/sc1 use pure
  // load-port vbroadcasti32x4/vbroadcastf32x4 (0 Port-5 uops).
  __m512 tot_g0 = _mm512_setzero_ps();
  __m512 tot_g1 = _mm512_setzero_ps();
  __m512 tot_g2 = _mm512_setzero_ps();
  __m512 tot_g3 = _mm512_setzero_ps();

#define Q8_0_SPEC_1ROW_4TOK(u_row_, xv0_, xv1_, xv2_, xv3_, r_out_)            \
  do {                                                                         \
    __m512i p0_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv0_));                 \
    __m512i p1_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv1_));                 \
    __m512i s01_ = _mm512_add_epi32(_mm512_unpacklo_epi32(p0_, p1_),           \
                                    _mm512_unpackhi_epi32(p0_, p1_));          \
    __m512i p2_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv2_));                 \
    __m512i p3_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv3_));                 \
    __m512i s23_ = _mm512_add_epi32(_mm512_unpacklo_epi32(p2_, p3_),           \
                                    _mm512_unpackhi_epi32(p2_, p3_));          \
    (r_out_) = _mm512_add_epi32(_mm512_unpacklo_epi64(s01_, s23_),             \
                                _mm512_unpackhi_epi64(s01_, s23_));            \
  } while (0)

// Hybrid Port-0 horizontal reduction for row 3 only (1 of 4 rows):
// Replaces 4 Port-5 vpunpckd with Port-0 vpsrlq/vpsllq + masked blend to
// balance P5 ~= P0 without overshooting Port-0.
#define Q8_0_SPEC_1ROW_4TOK_P0(u_row_, xv0_, xv1_, xv2_, xv3_, r_out_)         \
  do {                                                                         \
    __m512i p0_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv0_));                 \
    __m512i p1_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv1_));                 \
    __m512i s0_ = _mm512_add_epi32(p0_, _mm512_srli_epi64(p0_, 32));           \
    __m512i s1_ = _mm512_add_epi32(p1_, _mm512_srli_epi64(p1_, 32));           \
    __m512i m01_ = _mm512_mask_mov_epi32(s0_, (__mmask16)0xaaaa,               \
                                         _mm512_slli_epi64(s1_, 32));          \
    __m512i p2_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv2_));                 \
    __m512i p3_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv3_));                 \
    __m512i s2_ = _mm512_add_epi32(p2_, _mm512_srli_epi64(p2_, 32));           \
    __m512i s3_ = _mm512_add_epi32(p3_, _mm512_srli_epi64(p3_, 32));           \
    __m512i m23_ = _mm512_mask_mov_epi32(s2_, (__mmask16)0xaaaa,               \
                                         _mm512_slli_epi64(s3_, 32));          \
    (r_out_) = _mm512_add_epi32(_mm512_unpacklo_epi64(m01_, m23_),             \
                                _mm512_unpackhi_epi64(m01_, m23_));            \
  } while (0)

#define Q8_0_SPEC_1ROW_2TOK(u_row_, xv0_, xv1_, r_out_)                        \
  do {                                                                         \
    __m512i p0_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv0_));                 \
    __m512i p1_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv1_));                 \
    __m512i s01_ = _mm512_add_epi32(_mm512_unpacklo_epi32(p0_, p1_),           \
                                    _mm512_unpackhi_epi32(p0_, p1_));          \
    (r_out_) = _mm512_add_epi32(_mm512_unpacklo_epi64(s01_, zero),             \
                                _mm512_unpackhi_epi64(s01_, zero));            \
  } while (0)

#define Q8_0_SPEC_1ROW_2TOK_P0(u_row_, xv0_, xv1_, r_out_)                     \
  do {                                                                         \
    __m512i p0_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv0_));                 \
    __m512i p1_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv1_));                 \
    __m512i s0_ = _mm512_add_epi32(p0_, _mm512_srli_epi64(p0_, 32));           \
    __m512i s1_ = _mm512_add_epi32(p1_, _mm512_srli_epi64(p1_, 32));           \
    __m512i m01_ = _mm512_mask_mov_epi32(s0_, (__mmask16)0xaaaa,               \
                                         _mm512_slli_epi64(s1_, 32));          \
    (r_out_) = _mm512_add_epi32(_mm512_unpacklo_epi64(m01_, zero),             \
                                _mm512_unpackhi_epi64(m01_, zero));            \
  } while (0)

#define Q8_0_SPEC_1ROW_3TOK(u_row_, xv0_, xv1_, xv2_, r_out_)                  \
  do {                                                                         \
    __m512i p0_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv0_));                 \
    __m512i p1_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv1_));                 \
    __m512i s01_ = _mm512_add_epi32(_mm512_unpacklo_epi32(p0_, p1_),           \
                                    _mm512_unpackhi_epi32(p0_, p1_));          \
    __m512i p2_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv2_));                 \
    __m512i s23_ = _mm512_add_epi32(_mm512_unpacklo_epi32(p2_, zero),          \
                                    _mm512_unpackhi_epi32(p2_, zero));         \
    (r_out_) = _mm512_add_epi32(_mm512_unpacklo_epi64(s01_, s23_),             \
                                _mm512_unpackhi_epi64(s01_, s23_));            \
  } while (0)

#define Q8_0_SPEC_1ROW_3TOK_P0(u_row_, xv0_, xv1_, xv2_, r_out_)               \
  do {                                                                         \
    __m512i p0_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv0_));                 \
    __m512i p1_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv1_));                 \
    __m512i s0_ = _mm512_add_epi32(p0_, _mm512_srli_epi64(p0_, 32));           \
    __m512i s1_ = _mm512_add_epi32(p1_, _mm512_srli_epi64(p1_, 32));           \
    __m512i m01_ = _mm512_mask_mov_epi32(s0_, (__mmask16)0xaaaa,               \
                                         _mm512_slli_epi64(s1_, 32));          \
    __m512i p2_ = _mm512_dpbusd_epi32(zero, (u_row_), (xv2_));                 \
    __m512i s2_ = _mm512_add_epi32(p2_, _mm512_srli_epi64(p2_, 32));           \
    __m512i m23_ = _mm512_maskz_mov_epi32((__mmask16)0x5555, s2_);             \
    (r_out_) = _mm512_add_epi32(_mm512_unpacklo_epi64(m01_, m23_),             \
                                _mm512_unpackhi_epi64(m01_, m23_));            \
  } while (0)

#define Q8_0_SPEC_MERGE4_AND_FMA(b0_, r0_, r1_, r2_, r3_, tot_g_)              \
  do {                                                                         \
    __m512i s01_ =                                                             \
        _mm512_add_epi32(_mm512_shuffle_i64x2((r0_), (r1_), 0x88),             \
                         _mm512_shuffle_i64x2((r0_), (r1_), 0xdd));            \
    __m512i s23_ =                                                             \
        _mm512_add_epi32(_mm512_shuffle_i64x2((r2_), (r3_), 0x88),             \
                         _mm512_shuffle_i64x2((r2_), (r3_), 0xdd));            \
    __m512i sb0_ = _mm512_shuffle_i64x2(s01_, s23_, 0x88);                     \
    __m512i sb1_ = _mm512_shuffle_i64x2(s01_, s23_, 0xdd);                     \
    __m512i xs0_ = _mm512_broadcast_i32x4(                                     \
        _mm_loadu_si128((const __m128i *)(xs0_row + (b0_))));                  \
    __m512i xs1_ = _mm512_broadcast_i32x4(                                     \
        _mm_loadu_si128((const __m128i *)(xs1_row + (b0_))));                  \
    __m512 sc0_ = _mm512_broadcast_f32x4(_mm_loadu_ps(s0_row + (b0_)));        \
    __m512 sc1_ = _mm512_broadcast_f32x4(_mm_loadu_ps(s1_row + (b0_)));        \
    (tot_g_) = _mm512_fmadd_ps(                                                \
        _mm512_mul_ps(dw_b0, sc0_),                                            \
        _mm512_cvtepi32_ps(_mm512_sub_epi32(sb0_, xs0_)), (tot_g_));           \
    (tot_g_) = _mm512_fmadd_ps(                                                \
        _mm512_mul_ps(dw_b1, sc1_),                                            \
        _mm512_cvtepi32_ps(_mm512_sub_epi32(sb1_, xs1_)), (tot_g_));           \
  } while (0)

#define Q8_0_SPEC_GROUP4(b0_, tot_g_)                                          \
  do {                                                                         \
    unsigned rem_ = batch_n - (b0_);                                           \
    if (__builtin_expect(rem_ >= 4u, 1)) {                                     \
      __m512i xv0_ = _mm512_load_si512((const void *)x_row[(b0_) + 0u]);       \
      __m512i xv1_ = _mm512_load_si512((const void *)x_row[(b0_) + 1u]);       \
      __m512i xv2_ = _mm512_load_si512((const void *)x_row[(b0_) + 2u]);       \
      __m512i xv3_ = _mm512_load_si512((const void *)x_row[(b0_) + 3u]);       \
      __m512i r0_, r1_, r2_, r3_;                                              \
      Q8_0_SPEC_1ROW_4TOK(u0, xv0_, xv1_, xv2_, xv3_, r0_);                    \
      Q8_0_SPEC_1ROW_4TOK(u1, xv0_, xv1_, xv2_, xv3_, r1_);                    \
      Q8_0_SPEC_1ROW_4TOK(u2, xv0_, xv1_, xv2_, xv3_, r2_);                    \
      Q8_0_SPEC_1ROW_4TOK_P0(u3, xv0_, xv1_, xv2_, xv3_, r3_);                 \
      Q8_0_SPEC_MERGE4_AND_FMA((b0_), r0_, r1_, r2_, r3_, (tot_g_));           \
    } else if (rem_ == 1u) {                                                   \
      __m512i xv0_ = _mm512_load_si512((const void *)x_row[(b0_) + 0u]);       \
      __m512i q0_ = _mm512_dpbusd_epi32(zero, u0, xv0_);                       \
      __m512i q1_ = _mm512_dpbusd_epi32(zero, u1, xv0_);                       \
      __m512i q2_ = _mm512_dpbusd_epi32(zero, u2, xv0_);                       \
      __m512i q3_ = _mm512_dpbusd_epi32(zero, u3, xv0_);                       \
      __m512i s01_ = _mm512_add_epi32(_mm512_unpacklo_epi32(q0_, q1_),         \
                                      _mm512_unpackhi_epi32(q0_, q1_));        \
      __m512i s23_ = _mm512_add_epi32(_mm512_unpacklo_epi32(q2_, q3_),         \
                                      _mm512_unpackhi_epi32(q2_, q3_));        \
      __m512i rr_ = _mm512_add_epi32(_mm512_unpacklo_epi64(s01_, s23_),        \
                                     _mm512_unpackhi_epi64(s01_, s23_));       \
      __m256i v0_ = _mm256_add_epi32(                                          \
          _mm512_castsi512_si256(_mm512_shuffle_i64x2(rr_, rr_, 0x08)),        \
          _mm512_castsi512_si256(_mm512_shuffle_i64x2(rr_, rr_, 0x0d)));       \
      __m512i sb0_ =                                                           \
          _mm512_permutexvar_epi32(idx_dup4, _mm512_castsi256_si512(v0_));     \
      __m512i sb1_ =                                                           \
          _mm512_permutexvar_epi32(idx_dup4_hi, _mm512_castsi256_si512(v0_));  \
      __m512i xs0_ = _mm512_set1_epi32(xs0_row[(b0_)]);                        \
      __m512i xs1_ = _mm512_set1_epi32(xs1_row[(b0_)]);                        \
      __m512 sc0_ = _mm512_set1_ps(s0_row[(b0_)]);                             \
      __m512 sc1_ = _mm512_set1_ps(s1_row[(b0_)]);                             \
      (tot_g_) = _mm512_fmadd_ps(                                              \
          _mm512_mul_ps(dw_b0, sc0_),                                          \
          _mm512_cvtepi32_ps(_mm512_sub_epi32(sb0_, xs0_)), (tot_g_));         \
      (tot_g_) = _mm512_fmadd_ps(                                              \
          _mm512_mul_ps(dw_b1, sc1_),                                          \
          _mm512_cvtepi32_ps(_mm512_sub_epi32(sb1_, xs1_)), (tot_g_));         \
    } else if (rem_ == 2u) {                                                   \
      __m512i xv0_ = _mm512_load_si512((const void *)x_row[(b0_) + 0u]);       \
      __m512i xv1_ = _mm512_load_si512((const void *)x_row[(b0_) + 1u]);       \
      __m512i r0_, r1_, r2_, r3_;                                              \
      Q8_0_SPEC_1ROW_2TOK(u0, xv0_, xv1_, r0_);                                \
      Q8_0_SPEC_1ROW_2TOK(u1, xv0_, xv1_, r1_);                                \
      Q8_0_SPEC_1ROW_2TOK(u2, xv0_, xv1_, r2_);                                \
      Q8_0_SPEC_1ROW_2TOK_P0(u3, xv0_, xv1_, r3_);                             \
      Q8_0_SPEC_MERGE4_AND_FMA((b0_), r0_, r1_, r2_, r3_, (tot_g_));           \
    } else {                                                                   \
      __m512i xv0_ = _mm512_load_si512((const void *)x_row[(b0_) + 0u]);       \
      __m512i xv1_ = _mm512_load_si512((const void *)x_row[(b0_) + 1u]);       \
      __m512i xv2_ = _mm512_load_si512((const void *)x_row[(b0_) + 2u]);       \
      __m512i r0_, r1_, r2_, r3_;                                              \
      Q8_0_SPEC_1ROW_3TOK(u0, xv0_, xv1_, xv2_, r0_);                          \
      Q8_0_SPEC_1ROW_3TOK(u1, xv0_, xv1_, xv2_, r1_);                          \
      Q8_0_SPEC_1ROW_3TOK(u2, xv0_, xv1_, xv2_, r2_);                          \
      Q8_0_SPEC_1ROW_3TOK_P0(u3, xv0_, xv1_, xv2_, r3_);                       \
      Q8_0_SPEC_MERGE4_AND_FMA((b0_), r0_, r1_, r2_, r3_, (tot_g_));           \
    }                                                                          \
  } while (0)

  for (unsigned pi = 0; pi < np; pi++) {
    if (pi + 6u < np) {
      __builtin_prefetch(p0 + 68 * 6, 0, 2);
      __builtin_prefetch(p0 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p1 + 68 * 6, 0, 2);
      __builtin_prefetch(p1 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p2 + 68 * 6, 0, 2);
      __builtin_prefetch(p2 + 68 * 6 + 64, 0, 2);
      __builtin_prefetch(p3 + 68 * 6, 0, 2);
      __builtin_prefetch(p3 + 68 * 6 + 64, 0, 2);
    } else if (next_p0 && pi + 6u - np < np) {
      size_t noff = (size_t)(pi + 6u - np) * 68u;
      __builtin_prefetch(next_p0 + noff, 0, 2);
      __builtin_prefetch(next_p0 + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 2u + noff + 64, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff, 0, 2);
      __builtin_prefetch(next_p0 + next_row_bytes * 3u + noff + 64, 0, 2);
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
    __m512 dw_b0 = _mm512_permutexvar_ps(
        idx_dup4, _mm512_castps128_ps512(f16x4_to_ps_f16c(a0, a1, a2, a3)));
    __m512 dw_b1 = _mm512_permutexvar_ps(
        idx_dup4,
        _mm512_castps128_ps512(f16x4_to_ps_f16c(b0_, b1_, b2_, b3_)));

    __m512i u0 = _mm512_xor_si512(
        _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p0 + 2))),
            _mm256_loadu_si256((const __m256i *)(p0 + 36)), 1),
        sign80);
    __m512i u1 = _mm512_xor_si512(
        _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p1 + 2))),
            _mm256_loadu_si256((const __m256i *)(p1 + 36)), 1),
        sign80);
    __m512i u2 = _mm512_xor_si512(
        _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p2 + 2))),
            _mm256_loadu_si256((const __m256i *)(p2 + 36)), 1),
        sign80);
    __m512i u3 = _mm512_xor_si512(
        _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p3 + 2))),
            _mm256_loadu_si256((const __m256i *)(p3 + 36)), 1),
        sign80);

    const int8_t (*x_row)[64] = act_q8_0_t_qs8[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    const int32_t *xs0_row = act_q8_0_t_xsum0[pi];
    const int32_t *xs1_row = act_q8_0_t_xsum1[pi];

    Q8_0_SPEC_GROUP4(0u, tot_g0);
    if (batch_n > 4u) {
      Q8_0_SPEC_GROUP4(4u, tot_g1);
      if (batch_n > 8u) {
        Q8_0_SPEC_GROUP4(8u, tot_g2);
        if (batch_n > 12u) {
          Q8_0_SPEC_GROUP4(12u, tot_g3);
        }
      }
    }
    p0 += 68;
    p1 += 68;
    p2 += 68;
    p3 += 68;
  }
#undef Q8_0_SPEC_GROUP4
#undef Q8_0_SPEC_MERGE4_AND_FMA
#undef Q8_0_SPEC_1ROW_3TOK_P0
#undef Q8_0_SPEC_1ROW_3TOK
#undef Q8_0_SPEC_1ROW_2TOK_P0
#undef Q8_0_SPEC_1ROW_2TOK
#undef Q8_0_SPEC_1ROW_4TOK_P0
#undef Q8_0_SPEC_1ROW_4TOK

#define Q8_0_SPEC_STORE4(b0_, tot_g_)                                          \
  do {                                                                         \
    __m128 r0_ = _mm512_castps512_ps128((tot_g_));                             \
    __m128 r1_ = _mm512_extractf32x4_ps((tot_g_), 1);                          \
    __m128 r2_ = _mm512_extractf32x4_ps((tot_g_), 2);                          \
    __m128 r3_ = _mm512_extractf32x4_ps((tot_g_), 3);                          \
    __m128 t0_ = _mm_unpacklo_ps(r0_, r1_);                                    \
    __m128 t1_ = _mm_unpackhi_ps(r0_, r1_);                                    \
    __m128 t2_ = _mm_unpacklo_ps(r2_, r3_);                                    \
    __m128 t3_ = _mm_unpackhi_ps(r2_, r3_);                                    \
    _mm_storeu_ps(out_base + (size_t)((b0_) + 0u) * out_stride,                \
                  _mm_movelh_ps(t0_, t2_));                                    \
    if (batch_n > (b0_) + 1u)                                                  \
      _mm_storeu_ps(out_base + (size_t)((b0_) + 1u) * out_stride,              \
                    _mm_movehl_ps(t2_, t0_));                                  \
    if (batch_n > (b0_) + 2u)                                                  \
      _mm_storeu_ps(out_base + (size_t)((b0_) + 2u) * out_stride,              \
                    _mm_movelh_ps(t1_, t3_));                                  \
    if (batch_n > (b0_) + 3u)                                                  \
      _mm_storeu_ps(out_base + (size_t)((b0_) + 3u) * out_stride,              \
                    _mm_movehl_ps(t3_, t1_));                                  \
  } while (0)

  Q8_0_SPEC_STORE4(0u, tot_g0);
  if (batch_n > 4u)
    Q8_0_SPEC_STORE4(4u, tot_g1);
  if (batch_n > 8u)
    Q8_0_SPEC_STORE4(8u, tot_g2);
  if (batch_n > 12u)
    Q8_0_SPEC_STORE4(12u, tot_g3);
#undef Q8_0_SPEC_STORE4
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q8_0_4rows_spec_avx512_vnni(const uint8_t *__restrict__ base,
                                size_t row_bytes, unsigned width,
                                unsigned batch_n, const uint8_t *next_p0,
                                size_t next_row_bytes,
                                float (*__restrict__ out_bx4)[4]) {
  dot_q8_0_4rows_spec_strided_avx512_vnni(base, row_bytes, width, batch_n,
                                          next_p0, next_row_bytes,
                                          &out_bx4[0][0], 4u);
}

#if AIAH_MULTI_TU
extern void dot_q8_0_tile_batch_amx_int8(const uint8_t *base, size_t row_bytes,
                                         unsigned n_rows, unsigned width,
                                         unsigned batch_n,
                                         float out_tile[][AIAH_PREFILL_BATCH]);
#endif

// K-outer 16-row + 32-token L1d-strip vpdpbusd Q8_0 GEMM (dispatches to
// bare-metal Intel AMX-INT8 on Sapphire Rapids+ when use_amx_int8 is set).
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q8_0_tile_batch_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                unsigned n_rows, unsigned width,
                                unsigned batch_n,
                                float out_tile[][AIAH_PREFILL_BATCH]) {
#if AIAH_MULTI_TU
  if (__builtin_expect(use_amx_int8, 0) && batch_n >= 16u &&
      (n_rows == 16u || n_rows == 8u)) {
    dot_q8_0_tile_batch_amx_int8(base, row_bytes, n_rows, width, batch_n,
                                 out_tile);
    return;
  }
#endif
  unsigned np = width >> 6;
  for (unsigned pi = 0; pi < np; pi++) {
    const int8_t (*x_row)[64] = act_q8_0_t_qs8[pi];
    const float *s0_row = act_q8_0_t_s0[pi];
    const float *s1_row = act_q8_0_t_s1[pi];
    const int32_t *xs0_row = act_q8_0_t_xsum0[pi];
    const int32_t *xs1_row = act_q8_0_t_xsum1[pi];
    size_t poff = (size_t)pi * 68u;
    int first_pi = (pi == 0u);
#pragma clang loop unroll(disable)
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
      if (first_pi)
        q8_0_vpdpbusd_2rows_strip_first(p0, p1, x_row, s0_row, s1_row, xs0_row,
                                        xs1_row, 0u, batch_n, out_tile[rr],
                                        out_tile[rr + 1u]);
      else
        q8_0_vpdpbusd_2rows_strip_acc(p0, p1, x_row, s0_row, s1_row, xs0_row,
                                      xs1_row, 0u, batch_n, out_tile[rr],
                                      out_tile[rr + 1u]);
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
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
    t0 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw0 * sc0[bi + 0u]),
                                    _mm_set_ss((float)a0), _mm_set_ss(t0)));
    t0 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw1 * sc0[bi + 1u]),
                                    _mm_set_ss((float)a1), _mm_set_ss(t0)));

    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x1 + i)), &a0,
                   &a1);
    t1 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw0 * sc1[bi + 0u]),
                                    _mm_set_ss((float)a0), _mm_set_ss(t1)));
    t1 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw1 * sc1[bi + 1u]),
                                    _mm_set_ss((float)a1), _mm_set_ss(t1)));

    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x2 + i)), &a0,
                   &a1);
    t2 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw0 * sc2[bi + 0u]),
                                    _mm_set_ss((float)a0), _mm_set_ss(t2)));
    t2 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw1 * sc2[bi + 1u]),
                                    _mm_set_ss((float)a1), _mm_set_ss(t2)));

    q8_0_vnni_dot2(aw, neg, _mm512_load_si512((const void *)(x3 + i)), &a0,
                   &a1);
    t3 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw0 * sc3[bi + 0u]),
                                    _mm_set_ss((float)a0), _mm_set_ss(t3)));
    t3 = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dw1 * sc3[bi + 1u]),
                                    _mm_set_ss((float)a1), _mm_set_ss(t3)));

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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API float
dot_q8_0_t_slot_fma_avx512_vnni(const uint8_t *p, unsigned b, unsigned width) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  unsigned np = width >> 6;
  __m128 tot = _mm_setzero_ps();
  for (unsigned pi = 0u; pi < np; pi++) {
    uint16_t a0, b0;
    __builtin_memcpy(&a0, p + 0, 2);
    __builtin_memcpy(&b0, p + 34, 2);
    __m128 dw = f16x4_to_ps_f16c(a0, b0, 0u, 0u);
    __m128 dw1 = _mm_shuffle_ps(dw, dw, 0x55);
    __m512i u0 = _mm512_xor_si512(
        _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p + 2))),
            _mm256_loadu_si256((const __m256i *)(p + 36)), 1),
        sign80);
    __m512i x = _mm512_load_si512((const void *)act_q8_0_t_qs8[pi][b]);
    __m512i q0 = _mm512_dpbusd_epi32(zero, u0, x);
    int32_t s0 =
        hsum8_epi32(_mm512_castsi512_si256(q0)) - act_q8_0_t_xsum0[pi][b];
    int32_t s1 = hsum8_epi32(_mm512_extracti64x4_epi64(q0, 1)) -
                 act_q8_0_t_xsum1[pi][b];
    __m128 sc0 = _mm_mul_ss(dw, _mm_set_ss(act_q8_0_t_s0[pi][b]));
    __m128 sc1 = _mm_mul_ss(dw1, _mm_set_ss(act_q8_0_t_s1[pi][b]));
    __m128 f0 = _mm_cvtsi32_ss(_mm_setzero_ps(), s0);
    __m128 f1 = _mm_cvtsi32_ss(_mm_setzero_ps(), s1);
    tot = _mm_fmadd_ss(sc0, f0, tot);
    tot = _mm_fmadd_ss(sc1, f1, tot);
    p += 68;
  }
  return _mm_cvtss_f32(tot);
}
#endif
#else
extern float dot_q8_0_avx512_vnni_at(const uint8_t *p, const int8_t *x_arr,
                                     const float *s_arr, unsigned width);
extern void dot_q8_0_2rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                       unsigned width, float *out0,
                                       float *out1);
extern void dot_q8_0_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                       const uint8_t *p2, const uint8_t *p3,
                                       unsigned width, const uint8_t *next_p0,
                                       size_t next_row_bytes, float *o0,
                                       float *o1, float *o2, float *o3);
extern void matvec_q8_0_range_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                          unsigned r_start, unsigned r_end,
                                          unsigned width, const int8_t *x_arr,
                                          const float *s_arr,
                                          const int32_t *xs_arr, float *dst);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q8_0_2rows_batch_avx512_vnni(const uint8_t *p0,
                                             const uint8_t *p1, unsigned width,
                                             unsigned batch_n, float *out0,
                                             float *out1);
extern void dot_q8_0_4rows_spec_strided_avx512_vnni(
    const uint8_t *__restrict__ base, size_t row_bytes, unsigned width,
    unsigned batch_n, const uint8_t *next_p0, size_t next_row_bytes,
    float *__restrict__ out_base, size_t out_stride);
extern void dot_q8_0_4rows_spec_avx512_vnni(const uint8_t *__restrict__ base,
                                            size_t row_bytes, unsigned width,
                                            unsigned batch_n,
                                            const uint8_t *next_p0,
                                            size_t next_row_bytes,
                                            float (*__restrict__ out_bx4)[4]);
extern void dot_q8_0_tile_batch_avx512_vnni(const uint8_t *base,
                                            size_t row_bytes, unsigned n_rows,
                                            unsigned width, unsigned batch_n,
                                            float tile[][AIAH_PREFILL_BATCH]);
extern void dot_q8_0_4tok_avx512_vnni(const uint8_t *p, unsigned width,
                                      unsigned b0, float *o0, float *o1,
                                      float *o2, float *o3);
extern float dot_q8_0_t_slot_fma_avx512_vnni(const uint8_t *p, unsigned b,
                                             unsigned width);
#endif
#endif // AIAH_DEF_AVX512
#endif // !AIAH_HOST_TEST

#if AIAH_ENABLE_BATCH_PREFILL
static inline float dot_q8_0_t_slot_scalar(const uint8_t *p, unsigned b,
                                           unsigned width) {
  float total = 0.0f;
  unsigned np = width >> 6;
  for (unsigned pi = 0u; pi < np; pi++) {
    const int8_t *xp = act_q8_0_t_qs8[pi][b];
    uint16_t a0, b0;
    __builtin_memcpy(&a0, p + 0, 2);
    __builtin_memcpy(&b0, p + 34, 2);
    const int8_t *w0 = (const int8_t *)(p + 2);
    const int8_t *w1 = (const int8_t *)(p + 36);
    int32_t s0 = 0;
    int32_t s1 = 0;
    for (unsigned j = 0u; j < 32u; j++) {
      s0 += (int32_t)w0[j] * (int32_t)xp[j];
      s1 += (int32_t)w1[j] * (int32_t)xp[32u + j];
    }
    total += (half_value[a0] * act_q8_0_t_s0[pi][b]) * (float)s0;
    total += (half_value[b0] * act_q8_0_t_s1[pi][b]) * (float)s1;
    p += 68;
  }
  return total;
}

static inline float dot_q8_0_t_slot(const uint8_t *p, unsigned b,
                                    unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q8_0_t_slot_fma_avx512_vnni(p, b, width);
  if (use_avx2 && use_fma && use_f16c)
    return dot_q8_0_t_slot_fma_avx2(p, b, width);
#endif
  return dot_q8_0_t_slot_scalar(p, b, width);
}
#endif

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

static inline void dot_q8_0_4rows_pf(const uint8_t *p0, const uint8_t *p1,
                                     const uint8_t *p2, const uint8_t *p3,
                                     unsigned width, const uint8_t *next_p0,
                                     size_t next_row_bytes, float *o0,
                                     float *o1, float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q8_0_4rows_avx512_vnni(p0, p1, p2, p3, width, next_p0, next_row_bytes,
                               o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    dot_q8_0_4rows_avx2(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
#endif
  (void)next_p0;
  (void)next_row_bytes;
  dot_q8_0_2rows(p0, p1, width, o0, o1);
  dot_q8_0_2rows(p2, p3, width, o2, o3);
}

static inline void dot_q8_0_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
  dot_q8_0_4rows_pf(p0, p1, p2, p3, width, (const uint8_t *)0, 0u, o0, o1, o2,
                    o3);
}

static inline void matvec_q8_0_range_packed_dst(
    const uint8_t *base, size_t row_bytes, unsigned r_start, unsigned r_end,
    unsigned width, const int8_t *x_arr, const float *s_arr,
    const int32_t *xs_arr, float *dst) {
  unsigned r = r_start;
  unsigned aligned_end = r_start + ((r_end - r_start) & ~3u);
  if (aligned_end > r_start) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      matvec_q8_0_range_avx512_vnni(base, row_bytes, r_start, aligned_end,
                                    width, x_arr, s_arr, xs_arr, dst);
      r = aligned_end;
    } else if (use_avx2 && use_fma && use_f16c) {
      matvec_q8_0_range_avx2(base, row_bytes, r_start, aligned_end, width,
                             x_arr, s_arr, dst);
      r = aligned_end;
    } else
#endif
    {
      (void)xs_arr;
      for (; r + 3u < aligned_end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        unsigned o = r - r_start;
        dst[o + 0u] = dot_q8_0_scalar_at(p0, x_arr, s_arr, width);
        dst[o + 1u] = dot_q8_0_scalar_at(p0 + row_bytes, x_arr, s_arr, width);
        dst[o + 2u] =
            dot_q8_0_scalar_at(p0 + row_bytes * 2u, x_arr, s_arr, width);
        dst[o + 3u] =
            dot_q8_0_scalar_at(p0 + row_bytes * 3u, x_arr, s_arr, width);
      }
    }
  }
  for (; r < r_end; r++) {
    const uint8_t *p = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      dst[r - r_start] = dot_q8_0_avx512_vnni_at(p, x_arr, s_arr, width);
      continue;
    }
    if (use_avx2) {
      dst[r - r_start] = dot_q8_0_avx2_at(p, x_arr, s_arr, width);
      continue;
    }
#endif
    dst[r - r_start] = dot_q8_0_scalar_at(p, x_arr, s_arr, width);
  }
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q8_0_4tok(const uint8_t *p, unsigned width, unsigned b0,
                                 float *o0, float *o1, float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q8_0_4tok_avx512_vnni(p, width, b0, o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_fma) {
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

#if AIAH_ENABLE_MOE
// Thread-local activation variants for parallel per-vCPU MoE expert evaluation
// (compiled ONLY when AIAH_ENABLE_MOE == 1; 0 bytes in Qwen3.5 / Gemma 4 ELFs).
#ifndef AIAH_HOST_TEST
#if AIAH_DEF_AVX512
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
dot_q8_0_4rows_avx512_vnni_at(const uint8_t *p0, const uint8_t *p1,
                              const uint8_t *p2, const uint8_t *p3,
                              const int8_t *x_arr, const float *s_arr,
                              const int32_t *xs_arr, unsigned width, float *o0,
                              float *o1, float *o2, float *o3) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i sign80 = _mm512_set1_epi8((char)0x80);
  __m128 totals = _mm_setzero_ps();
  unsigned i = 0u;
  for (; i + 64u <= width; i += 64u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 68 * 4, 0, 2);
      __builtin_prefetch(p0 + 68 * 4 + 64, 0, 2);
      __builtin_prefetch(p1 + 68 * 4, 0, 2);
      __builtin_prefetch(p1 + 68 * 4 + 64, 0, 2);
      __builtin_prefetch(p2 + 68 * 4, 0, 2);
      __builtin_prefetch(p2 + 68 * 4 + 64, 0, 2);
      __builtin_prefetch(p3 + 68 * 4, 0, 2);
      __builtin_prefetch(p3 + 68 * 4 + 64, 0, 2);
    }
    unsigned bi = i >> 5;
    __m128 sx0 = _mm_set1_ps(s_arr[bi + 0u]);
    __m128 sx1 = _mm_set1_ps(s_arr[bi + 1u]);
    __m128i xs0 = _mm_set1_epi32(xs_arr[bi + 0u]);
    __m128i xs1 = _mm_set1_epi32(xs_arr[bi + 1u]);
    __m512i x = _mm512_load_si512((const void *)(x_arr + i));

    uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
    __builtin_memcpy(&a0, p0 + 0, 2);
    __builtin_memcpy(&b0, p0 + 34, 2);
    __builtin_memcpy(&a1, p1 + 0, 2);
    __builtin_memcpy(&b1, p1 + 34, 2);
    __builtin_memcpy(&a2, p2 + 0, 2);
    __builtin_memcpy(&b2, p2 + 34, 2);
    __builtin_memcpy(&a3, p3 + 0, 2);
    __builtin_memcpy(&b3, p3 + 34, 2);

#define Q8_0_AT_LOAD_U64(ptr)                                                  \
  _mm512_xor_si512(                                                            \
      _mm512_inserti64x4(                                                      \
          _mm512_castsi256_si512(                                              \
              _mm256_loadu_si256((const __m256i *)((ptr) + 2))),               \
          _mm256_loadu_si256((const __m256i *)((ptr) + 36)), 1),               \
      sign80)

    __m512i q0 = _mm512_dpbusd_epi32(zero, Q8_0_AT_LOAD_U64(p0), x);
    __m512i q1 = _mm512_dpbusd_epi32(zero, Q8_0_AT_LOAD_U64(p1), x);
    __m512i q2 = _mm512_dpbusd_epi32(zero, Q8_0_AT_LOAD_U64(p2), x);
    __m512i q3 = _mm512_dpbusd_epi32(zero, Q8_0_AT_LOAD_U64(p3), x);
#undef Q8_0_AT_LOAD_U64

    __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(q0, q1),
                                   _mm512_unpackhi_epi32(q0, q1));
    __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(q2, q3),
                                   _mm512_unpackhi_epi32(q2, q3));
    __m512i red = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23),
                                   _mm512_unpackhi_epi64(s01, s23));
    __m256i rlo = _mm512_castsi512_si256(red);
    __m256i rhi = _mm512_extracti64x4_epi64(red, 1);
    __m128i s0_4 = _mm_sub_epi32(
        _mm_add_epi32(_mm256_castsi256_si128(rlo),
                      _mm256_extracti128_si256(rlo, 1)),
        xs0);
    __m128i s1_4 = _mm_sub_epi32(
        _mm_add_epi32(_mm256_castsi256_si128(rhi),
                      _mm256_extracti128_si256(rhi, 1)),
        xs1);

    totals = _mm_fmadd_ps(_mm_mul_ps(f16x4_to_ps_f16c(a0, a1, a2, a3), sx0),
                          _mm_cvtepi32_ps(s0_4), totals);
    totals = _mm_fmadd_ps(_mm_mul_ps(f16x4_to_ps_f16c(b0, b1, b2, b3), sx1),
                          _mm_cvtepi32_ps(s1_4), totals);
    p0 += 68;
    p1 += 68;
    p2 += 68;
    p3 += 68;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  if (i < width) {
    unsigned bi = i >> 5;
    res[0] += dot_q8_0_avx2_at(p0, x_arr + i, s_arr + bi, width - i);
    res[1] += dot_q8_0_avx2_at(p1, x_arr + i, s_arr + bi, width - i);
    res[2] += dot_q8_0_avx2_at(p2, x_arr + i, s_arr + bi, width - i);
    res[3] += dot_q8_0_avx2_at(p3, x_arr + i, s_arr + bi, width - i);
  }
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}
#else
extern void dot_q8_0_4rows_avx512_vnni_at(const uint8_t *p0, const uint8_t *p1,
                                          const uint8_t *p2, const uint8_t *p3,
                                          const int8_t *x_arr,
                                          const float *s_arr,
                                          const int32_t *xs_arr, unsigned width,
                                          float *o0, float *o1, float *o2,
                                          float *o3);
#endif

#if AIAH_DEF_AVX2
__attribute__((target("avx2,fma,f16c"))) AIAH_API void
dot_q8_0_4rows_avx2_at(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                       const uint8_t *p3, const int8_t *x_arr,
                       const float *s_arr, unsigned width, float *o0, float *o1,
                       float *o2, float *o3) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m128 totals = _mm_setzero_ps();
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 128u < width) {
      __builtin_prefetch(p0 + 34 * 4, 0, 2);
      __builtin_prefetch(p1 + 34 * 4, 0, 2);
      __builtin_prefetch(p2 + 34 * 4, 0, 2);
      __builtin_prefetch(p3 + 34 * 4, 0, 2);
    }
    __m128 sx4 = _mm_set1_ps(s_arr[i >> 5]);
    __m256i x = _mm256_load_si256((const __m256i *)(x_arr + i));
    uint16_t d0, d1, d2, d3;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __builtin_memcpy(&d2, p2, 2);
    __builtin_memcpy(&d3, p3, 2);
    __m256i w0 = _mm256_loadu_si256((const __m256i *)(p0 + 2));
    __m256i w1 = _mm256_loadu_si256((const __m256i *)(p1 + 2));
    __m256i w2 = _mm256_loadu_si256((const __m256i *)(p2 + 2));
    __m256i w3 = _mm256_loadu_si256((const __m256i *)(p3 + 2));
    __m256i a0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x, w0)),
        ones);
    __m256i a1 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x, w1)),
        ones);
    __m256i a2 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x, w2)),
        ones);
    __m256i a3 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x, w3)),
        ones);
    __m128i s4 = hsum4x8_256_epi32(a0, a1, a2, a3);
    totals = _mm_fmadd_ps(_mm_mul_ps(f16x4_to_ps_f16c(d0, d1, d2, d3), sx4),
                          _mm_cvtepi32_ps(s4), totals);
    p0 += 34;
    p1 += 34;
    p2 += 34;
    p3 += 34;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}
#else
extern void dot_q8_0_4rows_avx2_at(const uint8_t *p0, const uint8_t *p1,
                                   const uint8_t *p2, const uint8_t *p3,
                                   const int8_t *x_arr, const float *s_arr,
                                   unsigned width, float *o0, float *o1,
                                   float *o2, float *o3);
#endif
#endif // !AIAH_HOST_TEST

static inline float dot_q8_0_vec_at(const uint8_t *p, const int8_t *x_arr,
                                    const float *s_arr, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q8_0_avx512_vnni_at(p, x_arr, s_arr, width);
  if (use_avx2)
    return dot_q8_0_avx2_at(p, x_arr, s_arr, width);
#endif
  return dot_q8_0_scalar_at(p, x_arr, s_arr, width);
}

static inline void dot_q8_0_4rows_at(const uint8_t *p0, const uint8_t *p1,
                                     const uint8_t *p2, const uint8_t *p3,
                                     const int8_t *x_arr, const float *s_arr,
                                     const int32_t *xs_arr, unsigned width,
                                     float *o0, float *o1, float *o2,
                                     float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q8_0_4rows_avx512_vnni_at(p0, p1, p2, p3, x_arr, s_arr, xs_arr, width,
                                  o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    dot_q8_0_4rows_avx2_at(p0, p1, p2, p3, x_arr, s_arr, width, o0, o1, o2, o3);
    return;
  }
#endif
  (void)xs_arr;
  *o0 = dot_q8_0_vec_at(p0, x_arr, s_arr, width);
  *o1 = dot_q8_0_vec_at(p1, x_arr, s_arr, width);
  *o2 = dot_q8_0_vec_at(p2, x_arr, s_arr, width);
  *o3 = dot_q8_0_vec_at(p3, x_arr, s_arr, width);
}
#endif // AIAH_ENABLE_MOE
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

static float dot_q4_0_scalar_at(const uint8_t *p, const int8_t *x_arr,
                                const float *s_arr, unsigned width) {
  float total = 0.0f;
  for (unsigned i = 0; i < width; i += 32) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, sizeof(d_bits));
    float scale = half_value[d_bits] * s_arr[i / 32u];
    const uint8_t *q = p + 2;
    const int8_t *x = x_arr + i;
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

static inline float dot_q4_0_scalar(const uint8_t *p, unsigned width) {
  return dot_q4_0_scalar_at(p, act_q8_0, act_q8_0_scale, width);
}

static void dequant_row_q4_0_4x8(const Q4_0_4x8Blk *blks, unsigned lane,
                                 float *out, unsigned width) {
  unsigned nb = width >> 5;
  for (unsigned bi = 0u; bi < nb; bi++) {
    const Q4_0_4x8Blk *blk = &blks[bi];
    float d = half_value[blk->d[lane]];
    const uint8_t *q0 = blk->qs + (size_t)lane * 8u;
    const uint8_t *q1 = blk->qs + 32u + (size_t)lane * 8u;
    unsigned base_i = bi << 5;
    for (unsigned j = 0u; j < 8u; j++) {
      out[base_i + j] = (float)((int)(q0[j] & 15u) - 8) * d;
      out[base_i + 16u + j] = (float)((int)(q0[j] >> 4) - 8) * d;
    }
    for (unsigned j = 0u; j < 8u; j++) {
      out[base_i + 8u + j] = (float)((int)(q1[j] & 15u) - 8) * d;
      out[base_i + 24u + j] = (float)((int)(q1[j] >> 4) - 8) * d;
    }
  }
}

static float dot_q4_0_4x8_1row_scalar_at(const Q4_0_4x8Blk *blks, unsigned lane,
                                         const int8_t *x_arr,
                                         const float *s_arr, unsigned width) {
  float tot = 0.0f;
  unsigned nb = width >> 5;
  for (unsigned bi = 0u; bi < nb; bi++) {
    const Q4_0_4x8Blk *blk = &blks[bi];
    const int8_t *x = x_arr + ((size_t)bi << 5);
    float scale = half_value[blk->d[lane]] * s_arr[bi];
    const uint8_t *q0 = blk->qs + (size_t)lane * 8u;
    const uint8_t *q1 = blk->qs + 32u + (size_t)lane * 8u;
    int32_t sum = 0;
    for (unsigned j = 0u; j < 8u; j++) {
      sum += ((int)(q0[j] & 15u) - 8) * (int)x[j];
      sum += ((int)(q0[j] >> 4) - 8) * (int)x[16u + j];
    }
    for (unsigned j = 0u; j < 8u; j++) {
      sum += ((int)(q1[j] & 15u) - 8) * (int)x[8u + j];
      sum += ((int)(q1[j] >> 4) - 8) * (int)x[24u + j];
    }
    tot += scale * (float)sum;
  }
  return tot;
}

static void dot_q4_0_4x8_4rows_scalar_at(const Q4_0_4x8Blk *blks,
                                         const int8_t *x_arr,
                                         const float *s_arr, unsigned width,
                                         float *o0, float *o1, float *o2,
                                         float *o3) {
  float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned nb = width >> 5;
  for (unsigned bi = 0u; bi < nb; bi++) {
    const Q4_0_4x8Blk *blk = &blks[bi];
    const int8_t *x = x_arr + ((size_t)bi << 5);
    float sx = s_arr[bi];
    for (unsigned rr = 0u; rr < 4u; rr++) {
      float scale = half_value[blk->d[rr]] * sx;
      const uint8_t *q0 = blk->qs + (size_t)rr * 8u;
      const uint8_t *q1 = blk->qs + 32u + (size_t)rr * 8u;
      int32_t sum = 0;
      for (unsigned j = 0u; j < 8u; j++) {
        sum += ((int)(q0[j] & 15u) - 8) * (int)x[j];
        sum += ((int)(q0[j] >> 4) - 8) * (int)x[16u + j];
      }
      for (unsigned j = 0u; j < 8u; j++) {
        sum += ((int)(q1[j] & 15u) - 8) * (int)x[8u + j];
        sum += ((int)(q1[j] >> 4) - 8) * (int)x[24u + j];
      }
      tot[rr] += scale * (float)sum;
    }
  }
  *o0 = tot[0];
  *o1 = tot[1];
  *o2 = tot[2];
  *o3 = tot[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
static void dot_q4_0_batch_scalar(const uint8_t *p, unsigned width,
                                  unsigned batch_n, float *vals) {
  for (unsigned t = 0u; t < batch_n; t++)
    vals[t] = dot_q4_0_scalar_at(p, act_q8_0_batch[t], act_q8_0_scale_batch[t],
                                 width);
}

static void dot_q4_0_4x8_1row_batch_scalar(const Q4_0_4x8Blk *blks,
                                           unsigned lane, unsigned width,
                                           unsigned batch_n, float *vals) {
  for (unsigned t = 0u; t < batch_n; t++) {
    vals[t] = dot_q4_0_4x8_1row_scalar_at(
        blks, lane, act_q8_0_batch[t], act_q8_0_scale_batch[t], width);
  }
}

static void dot_q4_0_4x8_4rows_batch_scalar(const Q4_0_4x8Blk *blks,
                                            unsigned width, unsigned batch_n,
                                            float *out, unsigned stride) {
  for (unsigned t = 0u; t < batch_n; t++) {
    float *dst = out + (size_t)t * stride;
    dot_q4_0_4x8_4rows_scalar_at(blks, act_q8_0_batch[t],
                                 act_q8_0_scale_batch[t], width, &dst[0],
                                 &dst[1], &dst[2], &dst[3]);
  }
}

static void prepare_q4_0_batch_worker(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= prep_batch_n)
      break;
    prepare_q8_0_4x8_into(prep_batch_in + (size_t)b * prep_batch_stride,
                          act_q8_0_batch[b], act_q8_0_4x8_batch[b],
                          act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                          prep_batch_width);
  }
}

static void prepare_q4_0_batch(const float *in_base, unsigned in_stride,
                               unsigned batch_n, unsigned width) {
  if (batch_n < 4u || !ap_workers) {
    for (unsigned b = 0u; b < batch_n; b++)
      prepare_q8_0_4x8_into(in_base + (size_t)b * in_stride, act_q8_0_batch[b],
                            act_q8_0_4x8_batch[b], act_q8_0_scale_batch[b],
                            act_q8_0_xsum_batch[b], width);
    return;
  }
  prep_batch_in = in_base;
  prep_batch_stride = in_stride;
  prep_batch_n = batch_n;
  prep_batch_width = width;
  run_parallel(prepare_q4_0_batch_worker);
}
#endif

#ifndef AIAH_HOST_TEST
__attribute__((always_inline, target("avx2"))) static inline __m256i
q4_0_unpack_1blk_avx2(const uint8_t *p, __m128i mask0f) {
  __m128i qb = _mm_loadu_si128((const __m128i *)(p + 2));
  __m128i lo = _mm_and_si128(qb, mask0f);
  __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

__attribute__((always_inline, target("avx2"))) static inline void
q4_0_store2_ps(float *dst, __m128 v) {
  uint64_t bits = (uint64_t)_mm_cvtsi128_si64(_mm_castps_si128(v));
  __builtin_memcpy(dst, &bits, 8u);
}

__attribute__((always_inline, target("avx2"))) static inline __m128i
q4_0_4x8_pair_reduce_s32_avx2(__m256i s32) {
  __m128i lo128 = _mm256_castsi256_si128(s32);
  __m128i hi128 = _mm256_extracti128_si256(s32, 1);
  __m128i evens = _mm_castps_si128(
      _mm_shuffle_ps(_mm_castsi128_ps(lo128), _mm_castsi128_ps(hi128), 0x88));
  __m128i odds = _mm_castps_si128(
      _mm_shuffle_ps(_mm_castsi128_ps(lo128), _mm_castsi128_ps(hi128), 0xDD));
  return _mm_add_epi32(evens, odds);
}

#if AIAH_DEF_AVX512
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl"))) static inline __m512i
q4_0_unpack_2blk_avx512(const uint8_t *p, __m256i mask0f) {
  __m128i qb0 = _mm_loadu_si128((const __m128i *)(p + 2));
  __m128i qb1 = _mm_loadu_si128((const __m128i *)(p + 20));
  __m256i q01 = _mm256_inserti128_si256(_mm256_castsi128_si256(qb0), qb1, 1);
  __m256i lo01 = _mm256_and_si256(q01, mask0f);
  __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
  __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(lo01), hi01, 1);
  return _mm512_shuffle_i32x4(lh, lh, 0xD8);
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API float
dot_q4_0_avx512_vnni_at(const uint8_t *p, const int8_t *x_arr,
                        const float *s_arr, const int32_t *xs_arr,
                        unsigned width) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  float total = 0.0f;
  unsigned i = 0u;
  for (; i + 64u <= width; i += 64u) {
    unsigned bi = i >> 5;
    uint16_t d0_bits, d1_bits;
    __builtin_memcpy(&d0_bits, p, 2);
    __builtin_memcpy(&d1_bits, p + 18, 2);
    __m512i u = q4_0_unpack_2blk_avx512(p, mask0f);
    __m512i x = _mm512_load_si512((const void *)(x_arr + i));
    __m512i acc = _mm512_dpbusd_epi32(zero, u, x);
    int32_t s0 = hsum8_epi32(_mm512_castsi512_si256(acc)) - (xs_arr[bi] >> 4);
    int32_t s1 = hsum8_epi32(_mm512_extracti64x4_epi64(acc, 1)) -
                 (xs_arr[bi + 1u] >> 4);
    float sc0 = f16_to_f32_f16c(d0_bits) * s_arr[bi];
    float sc1 = f16_to_f32_f16c(d1_bits) * s_arr[bi + 1u];
    total = total + sc0 * (float)s0;
    total = total + sc1 * (float)s1;
    p += 36;
  }
  if (i < width) {
    unsigned bi = i >> 5;
    uint16_t d0_bits;
    __builtin_memcpy(&d0_bits, p, 2);
    __m256i u = q4_0_unpack_1blk_avx2(p, _mm256_castsi256_si128(mask0f));
    __m256i x = _mm256_load_si256((const __m256i *)(x_arr + i));
    __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x);
    int32_t s0 = hsum8_epi32(acc) - (xs_arr[bi] >> 4);
    float sc0 = f16_to_f32_f16c(d0_bits) * s_arr[bi];
    total = total + sc0 * (float)s0;
  }
  return total;
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API float
dot_q4_0_avx512_vnni(const uint8_t *p, unsigned width) {
  return dot_q4_0_avx512_vnni_at(p, act_q8_0, act_q8_0_scale, act_q8_0_xsum,
                                 width);
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_4rows_avx512_vnni_at(const uint8_t *p0, const uint8_t *p1,
                              const uint8_t *p2, const uint8_t *p3,
                              const int8_t *x_arr, const float *s_arr,
                              const int32_t *xs_arr, unsigned width, float *o0,
                              float *o1, float *o2, float *o3) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  __m128 totals = _mm_setzero_ps();
  unsigned i = 0u;
  for (; i + 64u <= width; i += 64u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 144, 0, 2);
      __builtin_prefetch(p1 + 144, 0, 2);
      __builtin_prefetch(p2 + 144, 0, 2);
      __builtin_prefetch(p3 + 144, 0, 2);
    }
    unsigned bi = i >> 5;
    __m512i x = _mm512_load_si512((const void *)(x_arr + i));
    __m512i a0 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p0, mask0f), x);
    __m512i a1 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p1, mask0f), x);
    __m512i a2 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p2, mask0f), x);
    __m512i a3 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p3, mask0f), x);
    __m128i s4_0 = _mm_sub_epi32(
        hsum4x8_256_epi32(_mm512_castsi512_si256(a0), _mm512_castsi512_si256(a1),
                          _mm512_castsi512_si256(a2), _mm512_castsi512_si256(a3)),
        _mm_set1_epi32(xs_arr[bi] >> 4));
    __m128i s4_1 = _mm_sub_epi32(
        hsum4x8_256_epi32(_mm512_extracti64x4_epi64(a0, 1),
                          _mm512_extracti64x4_epi64(a1, 1),
                          _mm512_extracti64x4_epi64(a2, 1),
                          _mm512_extracti64x4_epi64(a3, 1)),
        _mm_set1_epi32(xs_arr[bi + 1u] >> 4));
    uint16_t d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1;
    __builtin_memcpy(&d0_0, p0, 2);
    __builtin_memcpy(&d1_0, p1, 2);
    __builtin_memcpy(&d2_0, p2, 2);
    __builtin_memcpy(&d3_0, p3, 2);
    __builtin_memcpy(&d0_1, p0 + 18, 2);
    __builtin_memcpy(&d1_1, p1 + 18, 2);
    __builtin_memcpy(&d2_1, p2 + 18, 2);
    __builtin_memcpy(&d3_1, p3 + 18, 2);
    __m256 df = _mm256_cvtph_ps(_mm_setr_epi16((short)d0_0, (short)d1_0,
                                               (short)d2_0, (short)d3_0,
                                               (short)d0_1, (short)d1_1,
                                               (short)d2_1, (short)d3_1));
    __m128 sc0 = _mm_mul_ps(_mm256_castps256_ps128(df), _mm_set1_ps(s_arr[bi]));
    totals = _mm_add_ps(totals, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4_0)));
    __m128 sc1 =
        _mm_mul_ps(_mm256_extractf128_ps(df, 1), _mm_set1_ps(s_arr[bi + 1u]));
    totals = _mm_add_ps(totals, _mm_mul_ps(sc1, _mm_cvtepi32_ps(s4_1)));
    p0 += 36;
    p1 += 36;
    p2 += 36;
    p3 += 36;
  }
  if (i < width) {
    unsigned bi = i >> 5;
    __m128i m128 = _mm256_castsi256_si128(mask0f);
    __m256i z256 = _mm256_setzero_si256();
    __m256i x = _mm256_load_si256((const __m256i *)(x_arr + i));
    __m256i a0 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p0, m128), x);
    __m256i a1 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p1, m128), x);
    __m256i a2 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p2, m128), x);
    __m256i a3 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p3, m128), x);
    __m128i s4 = _mm_sub_epi32(hsum4x8_256_epi32(a0, a1, a2, a3),
                               _mm_set1_epi32(xs_arr[bi] >> 4));
    uint16_t d0_0, d1_0, d2_0, d3_0;
    __builtin_memcpy(&d0_0, p0, 2);
    __builtin_memcpy(&d1_0, p1, 2);
    __builtin_memcpy(&d2_0, p2, 2);
    __builtin_memcpy(&d3_0, p3, 2);
    __m128 sc0 = _mm_mul_ps(f16x4_to_ps_f16c(d0_0, d1_0, d2_0, d3_0),
                            _mm_set1_ps(s_arr[bi]));
    totals = _mm_add_ps(totals, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4)));
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                           const uint8_t *p2, const uint8_t *p3, unsigned width,
                           float *o0, float *o1, float *o2, float *o3) {
  dot_q4_0_4rows_avx512_vnni_at(p0, p1, p2, p3, act_q8_0, act_q8_0_scale,
                                act_q8_0_xsum, width, o0, o1, o2, o3);
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
matvec_q4_0_range_avx512_vnni(const uint8_t *base, size_t row_bytes,
                              unsigned r_start, unsigned r_end, unsigned width,
                              const int8_t *x_arr, const float *s_arr,
                              const int32_t *xs_arr, float *out) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  unsigned r = r_start;
  for (; r + 3u < r_end; r += 4u) {
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p1 = p0 + row_bytes;
    const uint8_t *p2 = p1 + row_bytes;
    const uint8_t *p3 = p2 + row_bytes;
    __m128 totals = _mm_setzero_ps();
    unsigned i = 0u;
    for (; i + 64u <= width; i += 64u) {
      if (i + 320u < width) {
        __builtin_prefetch(p0 + 288, 0, 2);
        __builtin_prefetch(p1 + 288, 0, 2);
        __builtin_prefetch(p2 + 288, 0, 2);
        __builtin_prefetch(p3 + 288, 0, 2);
      }
      unsigned bi = i >> 5;
      __m512i x = _mm512_load_si512((const void *)(x_arr + i));
      __m512i a0 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p0, mask0f), x);
      __m512i a1 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p1, mask0f), x);
      __m512i a2 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p2, mask0f), x);
      __m512i a3 = _mm512_dpbusd_epi32(zero, q4_0_unpack_2blk_avx512(p3, mask0f), x);
      __m128i s4_0 = _mm_sub_epi32(
          hsum4x8_256_epi32(_mm512_castsi512_si256(a0), _mm512_castsi512_si256(a1),
                            _mm512_castsi512_si256(a2), _mm512_castsi512_si256(a3)),
          _mm_set1_epi32(xs_arr[bi] >> 4));
      __m128i s4_1 = _mm_sub_epi32(
          hsum4x8_256_epi32(_mm512_extracti64x4_epi64(a0, 1),
                            _mm512_extracti64x4_epi64(a1, 1),
                            _mm512_extracti64x4_epi64(a2, 1),
                            _mm512_extracti64x4_epi64(a3, 1)),
          _mm_set1_epi32(xs_arr[bi + 1u] >> 4));
      uint16_t d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1;
      __builtin_memcpy(&d0_0, p0, 2);
      __builtin_memcpy(&d1_0, p1, 2);
      __builtin_memcpy(&d2_0, p2, 2);
      __builtin_memcpy(&d3_0, p3, 2);
      __builtin_memcpy(&d0_1, p0 + 18, 2);
      __builtin_memcpy(&d1_1, p1 + 18, 2);
      __builtin_memcpy(&d2_1, p2 + 18, 2);
      __builtin_memcpy(&d3_1, p3 + 18, 2);
      __m256 df = _mm256_cvtph_ps(_mm_setr_epi16((short)d0_0, (short)d1_0,
                                                 (short)d2_0, (short)d3_0,
                                                 (short)d0_1, (short)d1_1,
                                                 (short)d2_1, (short)d3_1));
      __m128 sc0 = _mm_mul_ps(_mm256_castps256_ps128(df), _mm_set1_ps(s_arr[bi]));
      totals = _mm_add_ps(totals, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4_0)));
      __m128 sc1 =
          _mm_mul_ps(_mm256_extractf128_ps(df, 1), _mm_set1_ps(s_arr[bi + 1u]));
      totals = _mm_add_ps(totals, _mm_mul_ps(sc1, _mm_cvtepi32_ps(s4_1)));
      p0 += 36;
      p1 += 36;
      p2 += 36;
      p3 += 36;
    }
    if (i < width) {
      unsigned bi = i >> 5;
      __m128i m128 = _mm256_castsi256_si128(mask0f);
      __m256i z256 = _mm256_setzero_si256();
      __m256i x = _mm256_load_si256((const __m256i *)(x_arr + i));
      __m256i a0 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p0, m128), x);
      __m256i a1 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p1, m128), x);
      __m256i a2 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p2, m128), x);
      __m256i a3 = _mm256_dpbusd_epi32(z256, q4_0_unpack_1blk_avx2(p3, m128), x);
      __m128i s4 = _mm_sub_epi32(hsum4x8_256_epi32(a0, a1, a2, a3),
                                 _mm_set1_epi32(xs_arr[bi] >> 4));
      uint16_t d0_0, d1_0, d2_0, d3_0;
      __builtin_memcpy(&d0_0, p0, 2);
      __builtin_memcpy(&d1_0, p1, 2);
      __builtin_memcpy(&d2_0, p2, 2);
      __builtin_memcpy(&d3_0, p3, 2);
      __m128 sc0 = _mm_mul_ps(f16x4_to_ps_f16c(d0_0, d1_0, d2_0, d3_0),
                              _mm_set1_ps(s_arr[bi]));
      totals = _mm_add_ps(totals, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4)));
    }
    _mm_storeu_ps(out + r, totals);
  }
  for (; r < r_end; r++) {
    out[r] = dot_q4_0_avx512_vnni_at(base + (size_t)r * row_bytes, x_arr, s_arr,
                                     xs_arr, width);
  }
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_batch_avx512_vnni(const uint8_t *p, unsigned width, unsigned batch_n,
                           float *vals) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  for (unsigned t = 0u; t < batch_n; t++)
    vals[t] = 0.0f;
  unsigned i = 0u;
  for (; i + 64u <= width; i += 64u) {
    unsigned bi = i >> 5;
    uint16_t d0_bits, d1_bits;
    __builtin_memcpy(&d0_bits, p, 2);
    __builtin_memcpy(&d1_bits, p + 18, 2);
    float d0 = f16_to_f32_f16c(d0_bits);
    float d1 = f16_to_f32_f16c(d1_bits);
    __m512i u = q4_0_unpack_2blk_avx512(p, mask0f);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m512i x = _mm512_load_si512((const void *)(act_q8_0_batch[t] + i));
      __m512i acc = _mm512_dpbusd_epi32(zero, u, x);
      int32_t s0 = hsum8_epi32(_mm512_castsi512_si256(acc)) -
                   (act_q8_0_xsum_batch[t][bi] >> 4);
      int32_t s1 = hsum8_epi32(_mm512_extracti64x4_epi64(acc, 1)) -
                   (act_q8_0_xsum_batch[t][bi + 1u] >> 4);
      float v = vals[t];
      v = v + (d0 * act_q8_0_scale_batch[t][bi]) * (float)s0;
      v = v + (d1 * act_q8_0_scale_batch[t][bi + 1u]) * (float)s1;
      vals[t] = v;
    }
    p += 36;
  }
  if (i < width) {
    unsigned bi = i >> 5;
    uint16_t d0_bits;
    __builtin_memcpy(&d0_bits, p, 2);
    float d0 = f16_to_f32_f16c(d0_bits);
    __m256i u = q4_0_unpack_1blk_avx2(p, _mm256_castsi256_si128(mask0f));
    __m256i z256 = _mm256_setzero_si256();
    for (unsigned t = 0u; t < batch_n; t++) {
      __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0_batch[t] + i));
      __m256i acc = _mm256_dpbusd_epi32(z256, u, x);
      int32_t s0 = hsum8_epi32(acc) - (act_q8_0_xsum_batch[t][bi] >> 4);
      vals[t] = vals[t] + (d0 * act_q8_0_scale_batch[t][bi]) * (float)s0;
    }
  }
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_4rows_batch_avx512_vnni(const uint8_t *p0, size_t row_bytes,
                                 unsigned width, unsigned batch_n, float *out,
                                 unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  const uint8_t *p1 = p0 + row_bytes;
  const uint8_t *p2 = p1 + row_bytes;
  const uint8_t *p3 = p2 + row_bytes;

  if (batch_n <= 8u) {
    __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
    __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
    __m128 tot4 = _mm_setzero_ps(), tot5 = _mm_setzero_ps();
    __m128 tot6 = _mm_setzero_ps(), tot7 = _mm_setzero_ps();

#define Q4_0_AVX512_ACC2_TOK(t_idx_, tot_reg_)                                 \
  do {                                                                         \
    __m512i x_ =                                                               \
        _mm512_load_si512((const void *)(act_q8_0_batch[(t_idx_)] + i));       \
    __m512i a0_ = _mm512_dpbusd_epi32(zero, u0, x_);                           \
    __m512i a1_ = _mm512_dpbusd_epi32(zero, u1, x_);                           \
    __m512i a2_ = _mm512_dpbusd_epi32(zero, u2, x_);                           \
    __m512i a3_ = _mm512_dpbusd_epi32(zero, u3, x_);                           \
    __m128i s4_0_ = _mm_sub_epi32(                                             \
        hsum4x8_256_epi32(_mm512_castsi512_si256(a0_),                         \
                          _mm512_castsi512_si256(a1_),                         \
                          _mm512_castsi512_si256(a2_),                         \
                          _mm512_castsi512_si256(a3_)),                        \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi] >> 4));               \
    __m128i s4_1_ = _mm_sub_epi32(                                             \
        hsum4x8_256_epi32(_mm512_extracti64x4_epi64(a0_, 1),                   \
                          _mm512_extracti64x4_epi64(a1_, 1),                   \
                          _mm512_extracti64x4_epi64(a2_, 1),                   \
                          _mm512_extracti64x4_epi64(a3_, 1)),                  \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi + 1u] >> 4));          \
    __m128 sc0_ =                                                              \
        _mm_mul_ps(d4_0, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi]));     \
    (tot_reg_) = _mm_add_ps((tot_reg_), _mm_mul_ps(sc0_, _mm_cvtepi32_ps(s4_0_))); \
    __m128 sc1_ =                                                              \
        _mm_mul_ps(d4_1, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi + 1u]));\
    (tot_reg_) = _mm_add_ps((tot_reg_), _mm_mul_ps(sc1_, _mm_cvtepi32_ps(s4_1_))); \
  } while (0)

#define Q4_0_AVX512_ACC1_TOK(t_idx_, tot_reg_)                                 \
  do {                                                                         \
    __m256i x_ =                                                               \
        _mm256_load_si256((const __m256i *)(act_q8_0_batch[(t_idx_)] + i));    \
    __m256i a0_ = _mm256_dpbusd_epi32(z256, u0, x_);                           \
    __m256i a1_ = _mm256_dpbusd_epi32(z256, u1, x_);                           \
    __m256i a2_ = _mm256_dpbusd_epi32(z256, u2, x_);                           \
    __m256i a3_ = _mm256_dpbusd_epi32(z256, u3, x_);                           \
    __m128i s4_ = _mm_sub_epi32(                                               \
        hsum4x8_256_epi32(a0_, a1_, a2_, a3_),                                 \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi] >> 4));               \
    __m128 sc0_ =                                                              \
        _mm_mul_ps(d4_0, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi]));     \
    (tot_reg_) = _mm_add_ps((tot_reg_), _mm_mul_ps(sc0_, _mm_cvtepi32_ps(s4_))); \
  } while (0)

    unsigned i = 0u;
    for (; i + 64u <= width; i += 64u) {
      if (i + 256u < width) {
        __builtin_prefetch(p0 + 144, 0, 2);
        __builtin_prefetch(p1 + 144, 0, 2);
        __builtin_prefetch(p2 + 144, 0, 2);
        __builtin_prefetch(p3 + 144, 0, 2);
      }
      unsigned bi = i >> 5;
      uint16_t d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1;
      __builtin_memcpy(&d0_0, p0, 2);
      __builtin_memcpy(&d1_0, p1, 2);
      __builtin_memcpy(&d2_0, p2, 2);
      __builtin_memcpy(&d3_0, p3, 2);
      __builtin_memcpy(&d0_1, p0 + 18, 2);
      __builtin_memcpy(&d1_1, p1 + 18, 2);
      __builtin_memcpy(&d2_1, p2 + 18, 2);
      __builtin_memcpy(&d3_1, p3 + 18, 2);
      __m256 df = _mm256_cvtph_ps(_mm_setr_epi16((short)d0_0, (short)d1_0,
                                                 (short)d2_0, (short)d3_0,
                                                 (short)d0_1, (short)d1_1,
                                                 (short)d2_1, (short)d3_1));
      __m128 d4_0 = _mm256_castps256_ps128(df);
      __m128 d4_1 = _mm256_extractf128_ps(df, 1);
      __m512i u0 = q4_0_unpack_2blk_avx512(p0, mask0f);
      __m512i u1 = q4_0_unpack_2blk_avx512(p1, mask0f);
      __m512i u2 = q4_0_unpack_2blk_avx512(p2, mask0f);
      __m512i u3 = q4_0_unpack_2blk_avx512(p3, mask0f);
      Q4_0_AVX512_ACC2_TOK(0u, tot0);
      if (batch_n > 1u) Q4_0_AVX512_ACC2_TOK(1u, tot1);
      if (batch_n > 2u) Q4_0_AVX512_ACC2_TOK(2u, tot2);
      if (batch_n > 3u) Q4_0_AVX512_ACC2_TOK(3u, tot3);
      if (batch_n > 4u) Q4_0_AVX512_ACC2_TOK(4u, tot4);
      if (batch_n > 5u) Q4_0_AVX512_ACC2_TOK(5u, tot5);
      if (batch_n > 6u) Q4_0_AVX512_ACC2_TOK(6u, tot6);
      if (batch_n > 7u) Q4_0_AVX512_ACC2_TOK(7u, tot7);
      p0 += 36;
      p1 += 36;
      p2 += 36;
      p3 += 36;
    }
    if (i < width) {
      unsigned bi = i >> 5;
      __m128i m128 = _mm256_castsi256_si128(mask0f);
      __m256i z256 = _mm256_setzero_si256();
      uint16_t d0_0, d1_0, d2_0, d3_0;
      __builtin_memcpy(&d0_0, p0, 2);
      __builtin_memcpy(&d1_0, p1, 2);
      __builtin_memcpy(&d2_0, p2, 2);
      __builtin_memcpy(&d3_0, p3, 2);
      __m128 d4_0 = f16x4_to_ps_f16c(d0_0, d1_0, d2_0, d3_0);
      __m256i u0 = q4_0_unpack_1blk_avx2(p0, m128);
      __m256i u1 = q4_0_unpack_1blk_avx2(p1, m128);
      __m256i u2 = q4_0_unpack_1blk_avx2(p2, m128);
      __m256i u3 = q4_0_unpack_1blk_avx2(p3, m128);
      Q4_0_AVX512_ACC1_TOK(0u, tot0);
      if (batch_n > 1u) Q4_0_AVX512_ACC1_TOK(1u, tot1);
      if (batch_n > 2u) Q4_0_AVX512_ACC1_TOK(2u, tot2);
      if (batch_n > 3u) Q4_0_AVX512_ACC1_TOK(3u, tot3);
      if (batch_n > 4u) Q4_0_AVX512_ACC1_TOK(4u, tot4);
      if (batch_n > 5u) Q4_0_AVX512_ACC1_TOK(5u, tot5);
      if (batch_n > 6u) Q4_0_AVX512_ACC1_TOK(6u, tot6);
      if (batch_n > 7u) Q4_0_AVX512_ACC1_TOK(7u, tot7);
    }
#undef Q4_0_AVX512_ACC2_TOK
#undef Q4_0_AVX512_ACC1_TOK

    _mm_storeu_ps(out + (size_t)0u * stride, tot0);
    if (batch_n > 1u) _mm_storeu_ps(out + (size_t)1u * stride, tot1);
    if (batch_n > 2u) _mm_storeu_ps(out + (size_t)2u * stride, tot2);
    if (batch_n > 3u) _mm_storeu_ps(out + (size_t)3u * stride, tot3);
    if (batch_n > 4u) _mm_storeu_ps(out + (size_t)4u * stride, tot4);
    if (batch_n > 5u) _mm_storeu_ps(out + (size_t)5u * stride, tot5);
    if (batch_n > 6u) _mm_storeu_ps(out + (size_t)6u * stride, tot6);
    if (batch_n > 7u) _mm_storeu_ps(out + (size_t)7u * stride, tot7);
    return;
  }

  float acc[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
  unsigned i = 0u;
  for (; i + 64u <= width; i += 64u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 144, 0, 2);
      __builtin_prefetch(p1 + 144, 0, 2);
      __builtin_prefetch(p2 + 144, 0, 2);
      __builtin_prefetch(p3 + 144, 0, 2);
    }
    unsigned bi = i >> 5;
    int first = (i == 0u);
    uint16_t d0_0, d1_0, d2_0, d3_0, d0_1, d1_1, d2_1, d3_1;
    __builtin_memcpy(&d0_0, p0, 2);
    __builtin_memcpy(&d1_0, p1, 2);
    __builtin_memcpy(&d2_0, p2, 2);
    __builtin_memcpy(&d3_0, p3, 2);
    __builtin_memcpy(&d0_1, p0 + 18, 2);
    __builtin_memcpy(&d1_1, p1 + 18, 2);
    __builtin_memcpy(&d2_1, p2 + 18, 2);
    __builtin_memcpy(&d3_1, p3 + 18, 2);
    __m256 df = _mm256_cvtph_ps(_mm_setr_epi16((short)d0_0, (short)d1_0,
                                               (short)d2_0, (short)d3_0,
                                               (short)d0_1, (short)d1_1,
                                               (short)d2_1, (short)d3_1));
    __m128 d4_0 = _mm256_castps256_ps128(df);
    __m128 d4_1 = _mm256_extractf128_ps(df, 1);
    __m512i u0 = q4_0_unpack_2blk_avx512(p0, mask0f);
    __m512i u1 = q4_0_unpack_2blk_avx512(p1, mask0f);
    __m512i u2 = q4_0_unpack_2blk_avx512(p2, mask0f);
    __m512i u3 = q4_0_unpack_2blk_avx512(p3, mask0f);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m512i x = _mm512_load_si512((const void *)(act_q8_0_batch[t] + i));
      __m512i a0 = _mm512_dpbusd_epi32(zero, u0, x);
      __m512i a1 = _mm512_dpbusd_epi32(zero, u1, x);
      __m512i a2 = _mm512_dpbusd_epi32(zero, u2, x);
      __m512i a3 = _mm512_dpbusd_epi32(zero, u3, x);
      __m128i s4_0 = _mm_sub_epi32(
          hsum4x8_256_epi32(_mm512_castsi512_si256(a0), _mm512_castsi512_si256(a1),
                            _mm512_castsi512_si256(a2), _mm512_castsi512_si256(a3)),
          _mm_set1_epi32(act_q8_0_xsum_batch[t][bi] >> 4));
      __m128i s4_1 = _mm_sub_epi32(
          hsum4x8_256_epi32(_mm512_extracti64x4_epi64(a0, 1),
                            _mm512_extracti64x4_epi64(a1, 1),
                            _mm512_extracti64x4_epi64(a2, 1),
                            _mm512_extracti64x4_epi64(a3, 1)),
          _mm_set1_epi32(act_q8_0_xsum_batch[t][bi + 1u] >> 4));
      __m128 tot = first ? _mm_setzero_ps() : _mm_load_ps(acc[t]);
      __m128 sc0 = _mm_mul_ps(d4_0, _mm_set1_ps(act_q8_0_scale_batch[t][bi]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4_0)));
      __m128 sc1 =
          _mm_mul_ps(d4_1, _mm_set1_ps(act_q8_0_scale_batch[t][bi + 1u]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc1, _mm_cvtepi32_ps(s4_1)));
      _mm_store_ps(acc[t], tot);
    }
    p0 += 36;
    p1 += 36;
    p2 += 36;
    p3 += 36;
  }
  if (i < width) {
    unsigned bi = i >> 5;
    int first = (i == 0u);
    __m128i m128 = _mm256_castsi256_si128(mask0f);
    __m256i z256 = _mm256_setzero_si256();
    uint16_t d0_0, d1_0, d2_0, d3_0;
    __builtin_memcpy(&d0_0, p0, 2);
    __builtin_memcpy(&d1_0, p1, 2);
    __builtin_memcpy(&d2_0, p2, 2);
    __builtin_memcpy(&d3_0, p3, 2);
    __m128 d4_0 = f16x4_to_ps_f16c(d0_0, d1_0, d2_0, d3_0);
    __m256i u0 = q4_0_unpack_1blk_avx2(p0, m128);
    __m256i u1 = q4_0_unpack_1blk_avx2(p1, m128);
    __m256i u2 = q4_0_unpack_1blk_avx2(p2, m128);
    __m256i u3 = q4_0_unpack_1blk_avx2(p3, m128);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0_batch[t] + i));
      __m256i a0 = _mm256_dpbusd_epi32(z256, u0, x);
      __m256i a1 = _mm256_dpbusd_epi32(z256, u1, x);
      __m256i a2 = _mm256_dpbusd_epi32(z256, u2, x);
      __m256i a3 = _mm256_dpbusd_epi32(z256, u3, x);
      __m128i s4 = _mm_sub_epi32(hsum4x8_256_epi32(a0, a1, a2, a3),
                                 _mm_set1_epi32(act_q8_0_xsum_batch[t][bi] >> 4));
      __m128 tot = first ? _mm_setzero_ps() : _mm_load_ps(acc[t]);
      __m128 sc0 = _mm_mul_ps(d4_0, _mm_set1_ps(act_q8_0_scale_batch[t][bi]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4)));
      _mm_store_ps(acc[t], tot);
    }
  }
  for (unsigned t = 0u; t < batch_n; t++)
    _mm_storeu_ps(out + (size_t)t * stride, _mm_load_ps(acc[t]));
}

// 2-row tiled AVX-512 VNNI Q4_0 batch microkernel (strictly 0-ULP non-FMA,
// 0 ZMM spills). Unpacks 2 rows x 2 blocks (64 weights) once across all
// batch_n tokens and keeps up to 8 token accumulators in XMM registers.
__attribute__((always_inline, target("avx2"))) static inline __m128i
q4_0_2rows_hsum256_epi32(__m256i a0, __m256i a1) {
  __m128i l0 = _mm_add_epi32(_mm256_castsi256_si128(a0),
                             _mm256_extracti128_si256(a0, 1));
  __m128i l1 = _mm_add_epi32(_mm256_castsi256_si128(a1),
                             _mm256_extracti128_si256(a1, 1));
  __m128i t = _mm_add_epi32(_mm_unpacklo_epi32(l0, l1),
                            _mm_unpackhi_epi32(l0, l1));
  return _mm_add_epi32(t, _mm_unpackhi_epi64(t, t));
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_2rows_batch_avx512_vnni(const uint8_t *p0, size_t row_bytes,
                                 unsigned width, unsigned batch_n, float *out,
                                 unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  const uint8_t *p1 = p0 + row_bytes;

  if (batch_n <= 8u) {
    __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
    __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
    __m128 tot4 = _mm_setzero_ps(), tot5 = _mm_setzero_ps();
    __m128 tot6 = _mm_setzero_ps(), tot7 = _mm_setzero_ps();

#define Q4_0_2R_AVX512_ACC2_TOK(t_idx_, tot_reg_)                              \
  do {                                                                         \
    __m512i x_ =                                                               \
        _mm512_load_si512((const void *)(act_q8_0_batch[(t_idx_)] + i));       \
    __m512i a0_ = _mm512_dpbusd_epi32(zero, u0, x_);                           \
    __m512i a1_ = _mm512_dpbusd_epi32(zero, u1, x_);                           \
    __m128i s2_0_ = _mm_sub_epi32(                                             \
        q4_0_2rows_hsum256_epi32(_mm512_castsi512_si256(a0_),                  \
                                 _mm512_castsi512_si256(a1_)),                 \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi] >> 4));               \
    __m128i s2_1_ = _mm_sub_epi32(                                             \
        q4_0_2rows_hsum256_epi32(_mm512_extracti64x4_epi64(a0_, 1),            \
                                 _mm512_extracti64x4_epi64(a1_, 1)),           \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi + 1u] >> 4));          \
    __m128 sc0_ =                                                              \
        _mm_mul_ps(d2_0, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi]));     \
    (tot_reg_) =                                                               \
        _mm_add_ps((tot_reg_), _mm_mul_ps(sc0_, _mm_cvtepi32_ps(s2_0_)));      \
    __m128 sc1_ =                                                              \
        _mm_mul_ps(d2_1, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi + 1u]));\
    (tot_reg_) =                                                               \
        _mm_add_ps((tot_reg_), _mm_mul_ps(sc1_, _mm_cvtepi32_ps(s2_1_)));      \
  } while (0)

#define Q4_0_2R_AVX512_ACC1_TOK(t_idx_, tot_reg_)                              \
  do {                                                                         \
    __m256i x_ =                                                               \
        _mm256_load_si256((const __m256i *)(act_q8_0_batch[(t_idx_)] + i));    \
    __m256i a0_ = _mm256_dpbusd_epi32(z256, u0, x_);                           \
    __m256i a1_ = _mm256_dpbusd_epi32(z256, u1, x_);                           \
    __m128i s2_ = _mm_sub_epi32(                                               \
        q4_0_2rows_hsum256_epi32(a0_, a1_),                                    \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi] >> 4));               \
    __m128 sc0_ =                                                              \
        _mm_mul_ps(d2_0, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi]));     \
    (tot_reg_) =                                                               \
        _mm_add_ps((tot_reg_), _mm_mul_ps(sc0_, _mm_cvtepi32_ps(s2_)));        \
  } while (0)

    unsigned i = 0u;
    for (; i + 64u <= width; i += 64u) {
      if (i + 256u < width) {
        __builtin_prefetch(p0 + 144, 0, 2);
        __builtin_prefetch(p1 + 144, 0, 2);
      }
      unsigned bi = i >> 5;
      uint16_t d0_0, d1_0, d0_1, d1_1;
      __builtin_memcpy(&d0_0, p0, 2);
      __builtin_memcpy(&d1_0, p1, 2);
      __builtin_memcpy(&d0_1, p0 + 18, 2);
      __builtin_memcpy(&d1_1, p1 + 18, 2);
      __m128 df = f16x4_to_ps_f16c(d0_0, d1_0, d0_1, d1_1);
      __m128 d2_0 = df;
      __m128 d2_1 = _mm_movehl_ps(df, df);
      __m512i u0 = q4_0_unpack_2blk_avx512(p0, mask0f);
      __m512i u1 = q4_0_unpack_2blk_avx512(p1, mask0f);
      Q4_0_2R_AVX512_ACC2_TOK(0u, tot0);
      if (batch_n > 1u) Q4_0_2R_AVX512_ACC2_TOK(1u, tot1);
      if (batch_n > 2u) Q4_0_2R_AVX512_ACC2_TOK(2u, tot2);
      if (batch_n > 3u) Q4_0_2R_AVX512_ACC2_TOK(3u, tot3);
      if (batch_n > 4u) Q4_0_2R_AVX512_ACC2_TOK(4u, tot4);
      if (batch_n > 5u) Q4_0_2R_AVX512_ACC2_TOK(5u, tot5);
      if (batch_n > 6u) Q4_0_2R_AVX512_ACC2_TOK(6u, tot6);
      if (batch_n > 7u) Q4_0_2R_AVX512_ACC2_TOK(7u, tot7);
      p0 += 36;
      p1 += 36;
    }
    if (i < width) {
      unsigned bi = i >> 5;
      __m128i m128 = _mm256_castsi256_si128(mask0f);
      __m256i z256 = _mm256_setzero_si256();
      uint16_t d0_0, d1_0;
      __builtin_memcpy(&d0_0, p0, 2);
      __builtin_memcpy(&d1_0, p1, 2);
      __m128 d2_0 = f16x4_to_ps_f16c(d0_0, d1_0, 0u, 0u);
      __m256i u0 = q4_0_unpack_1blk_avx2(p0, m128);
      __m256i u1 = q4_0_unpack_1blk_avx2(p1, m128);
      Q4_0_2R_AVX512_ACC1_TOK(0u, tot0);
      if (batch_n > 1u) Q4_0_2R_AVX512_ACC1_TOK(1u, tot1);
      if (batch_n > 2u) Q4_0_2R_AVX512_ACC1_TOK(2u, tot2);
      if (batch_n > 3u) Q4_0_2R_AVX512_ACC1_TOK(3u, tot3);
      if (batch_n > 4u) Q4_0_2R_AVX512_ACC1_TOK(4u, tot4);
      if (batch_n > 5u) Q4_0_2R_AVX512_ACC1_TOK(5u, tot5);
      if (batch_n > 6u) Q4_0_2R_AVX512_ACC1_TOK(6u, tot6);
      if (batch_n > 7u) Q4_0_2R_AVX512_ACC1_TOK(7u, tot7);
    }
#undef Q4_0_2R_AVX512_ACC2_TOK
#undef Q4_0_2R_AVX512_ACC1_TOK

    q4_0_store2_ps(out + (size_t)0u * stride, tot0);
    if (batch_n > 1u) q4_0_store2_ps(out + (size_t)1u * stride, tot1);
    if (batch_n > 2u) q4_0_store2_ps(out + (size_t)2u * stride, tot2);
    if (batch_n > 3u) q4_0_store2_ps(out + (size_t)3u * stride, tot3);
    if (batch_n > 4u) q4_0_store2_ps(out + (size_t)4u * stride, tot4);
    if (batch_n > 5u) q4_0_store2_ps(out + (size_t)5u * stride, tot5);
    if (batch_n > 6u) q4_0_store2_ps(out + (size_t)6u * stride, tot6);
    if (batch_n > 7u) q4_0_store2_ps(out + (size_t)7u * stride, tot7);
    return;
  }

  float acc[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
  unsigned i = 0u;
  for (; i + 64u <= width; i += 64u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 144, 0, 2);
      __builtin_prefetch(p1 + 144, 0, 2);
    }
    unsigned bi = i >> 5;
    int first = (i == 0u);
    uint16_t d0_0, d1_0, d0_1, d1_1;
    __builtin_memcpy(&d0_0, p0, 2);
    __builtin_memcpy(&d1_0, p1, 2);
    __builtin_memcpy(&d0_1, p0 + 18, 2);
    __builtin_memcpy(&d1_1, p1 + 18, 2);
    __m128 df = f16x4_to_ps_f16c(d0_0, d1_0, d0_1, d1_1);
    __m128 d2_0 = df;
    __m128 d2_1 = _mm_movehl_ps(df, df);
    __m512i u0 = q4_0_unpack_2blk_avx512(p0, mask0f);
    __m512i u1 = q4_0_unpack_2blk_avx512(p1, mask0f);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m512i x = _mm512_load_si512((const void *)(act_q8_0_batch[t] + i));
      __m512i a0 = _mm512_dpbusd_epi32(zero, u0, x);
      __m512i a1 = _mm512_dpbusd_epi32(zero, u1, x);
      __m128i s2_0 = _mm_sub_epi32(
          q4_0_2rows_hsum256_epi32(_mm512_castsi512_si256(a0),
                                   _mm512_castsi512_si256(a1)),
          _mm_set1_epi32(act_q8_0_xsum_batch[t][bi] >> 4));
      __m128i s2_1 = _mm_sub_epi32(
          q4_0_2rows_hsum256_epi32(_mm512_extracti64x4_epi64(a0, 1),
                                   _mm512_extracti64x4_epi64(a1, 1)),
          _mm_set1_epi32(act_q8_0_xsum_batch[t][bi + 1u] >> 4));
      __m128 tot = first ? _mm_setzero_ps() : _mm_load_ps(acc[t]);
      __m128 sc0 = _mm_mul_ps(d2_0, _mm_set1_ps(act_q8_0_scale_batch[t][bi]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s2_0)));
      __m128 sc1 =
          _mm_mul_ps(d2_1, _mm_set1_ps(act_q8_0_scale_batch[t][bi + 1u]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc1, _mm_cvtepi32_ps(s2_1)));
      _mm_store_ps(acc[t], tot);
    }
    p0 += 36;
    p1 += 36;
  }
  if (i < width) {
    unsigned bi = i >> 5;
    int first = (i == 0u);
    __m128i m128 = _mm256_castsi256_si128(mask0f);
    __m256i z256 = _mm256_setzero_si256();
    uint16_t d0_0, d1_0;
    __builtin_memcpy(&d0_0, p0, 2);
    __builtin_memcpy(&d1_0, p1, 2);
    __m128 d2_0 = f16x4_to_ps_f16c(d0_0, d1_0, 0u, 0u);
    __m256i u0 = q4_0_unpack_1blk_avx2(p0, m128);
    __m256i u1 = q4_0_unpack_1blk_avx2(p1, m128);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0_batch[t] + i));
      __m256i a0 = _mm256_dpbusd_epi32(z256, u0, x);
      __m256i a1 = _mm256_dpbusd_epi32(z256, u1, x);
      __m128i s2 = _mm_sub_epi32(
          q4_0_2rows_hsum256_epi32(a0, a1),
          _mm_set1_epi32(act_q8_0_xsum_batch[t][bi] >> 4));
      __m128 tot = first ? _mm_setzero_ps() : _mm_load_ps(acc[t]);
      __m128 sc0 = _mm_mul_ps(d2_0, _mm_set1_ps(act_q8_0_scale_batch[t][bi]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s2)));
      _mm_store_ps(acc[t], tot);
    }
  }
  for (unsigned t = 0u; t < batch_n; t++)
    q4_0_store2_ps(out + (size_t)t * stride, _mm_load_ps(acc[t]));
}
#endif // AIAH_ENABLE_BATCH_PREFILL

// ---------------------------------------------------------------------------
// Q4_0_4X8 (in-RAM 4-row x 8-byte repacked Q4_0) AVX-512 VNNI microkernels
// Pre-packed L1d Q8_0_4x8Blk loads (0 Port-5 broadcasts/inserts), 8-row unroll
// (2x Q4_0_4x8Blk sharing x_lo/x_hi), 8-token register stripes (0 acc[] stack
// spills), 0 ZMM spills, strict 0-ULP non-FMA parity vs standard GGML Q4_0.
// ---------------------------------------------------------------------------
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline
__m128i
q4_0_4x8_1blk_s4_packed_avx512_vnni(__m512i lo, __m512i hi, __m512i x_lo,
                                    __m512i x_hi, __m512i zero) {
  __m512i acc = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, lo, x_lo), hi,
                                    x_hi);
  __m256i s32 = _mm256_add_epi32(_mm512_castsi512_si256(acc),
                                 _mm512_extracti64x4_epi64(acc, 1));
  return q4_0_4x8_pair_reduce_s32_avx2(s32);
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_4x8_4rows_avx512_vnni_at(const Q4_0_4x8Blk *blks,
                                  const Q8_0_4x8Blk *x4x8, const float *s_arr,
                                  const int32_t *xs_arr, unsigned width,
                                  float *o0, float *o1, float *o2, float *o3) {
  const __m512i mask0f = _mm512_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  __m128 totals = _mm_setzero_ps();
  unsigned nb = width >> 5;
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
      __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
    }
    const Q4_0_4x8Blk *blk = &blks[bi];
    __m512i q = _mm512_loadu_si512((const void *)blk->qs);
    __m512i lo = _mm512_and_si512(q, mask0f);
    __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask0f);
    __m512i x_lo = _mm512_load_si512((const void *)x4x8[bi].lo);
    __m512i x_hi = _mm512_load_si512((const void *)x4x8[bi].hi);
    __m128i s4 = _mm_sub_epi32(
        q4_0_4x8_1blk_s4_packed_avx512_vnni(lo, hi, x_lo, x_hi, zero),
        _mm_set1_epi32(xs_arr[bi] >> 4));
    __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
    __m128 sc = _mm_mul_ps(d4, _mm_set1_ps(s_arr[bi]));
    totals = _mm_add_ps(totals, _mm_mul_ps(sc, _mm_cvtepi32_ps(s4)));
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
matvec_q4_0_4x8_range_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                  unsigned r_start, unsigned r_end,
                                  unsigned width, const Q8_0_4x8Blk *x4x8,
                                  const float *s_arr, const int32_t *xs_arr,
                                  float *dst) {
  const __m512i mask0f = _mm512_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  unsigned nb = width >> 5;
  size_t tile_bytes = row_bytes * 4u;
  unsigned r = r_start;
  // 8-row unrolled microkernel (2x Q4_0_4x8Blk): shares pre-packed x_lo/x_hi
  // L1d loads across 8 rows and hides vcvtph2ps / vaddps latency.
  for (; r + 7u < r_end; r += 8u) {
    const Q4_0_4x8Blk *blks0 =
        (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *blks1 =
        (const Q4_0_4x8Blk *)(base + (size_t)((r >> 2) + 1u) * tile_bytes);
    const Q4_0_4x8Blk *next_blks0 =
        (r + 15u < r_end)
            ? (const Q4_0_4x8Blk *)(base + (size_t)((r >> 2) + 2u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    const Q4_0_4x8Blk *next_blks1 =
        (r + 15u < r_end)
            ? (const Q4_0_4x8Blk *)(base + (size_t)((r >> 2) + 3u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    __m128 totals0 = _mm_setzero_ps();
    __m128 totals1 = _mm_setzero_ps();
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 4u < nb) {
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u] + 64, 0, 2);
      } else if (next_blks0 && bi + 4u - nb < nb) {
        unsigned nbi = bi + 4u - nb;
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi] + 64, 0, 2);
      }
      const Q4_0_4x8Blk *b0 = &blks0[bi];
      const Q4_0_4x8Blk *b1 = &blks1[bi];
      __m512i x_lo = _mm512_load_si512((const void *)x4x8[bi].lo);
      __m512i x_hi = _mm512_load_si512((const void *)x4x8[bi].hi);
      __m128i xs_v = _mm_set1_epi32(xs_arr[bi] >> 4);
      __m128 sx_v = _mm_set1_ps(s_arr[bi]);

      __m512i q0 = _mm512_loadu_si512((const void *)b0->qs);
      __m512i lo0 = _mm512_and_si512(q0, mask0f);
      __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), mask0f);
      __m128i s4_0 = _mm_sub_epi32(
          q4_0_4x8_1blk_s4_packed_avx512_vnni(lo0, hi0, x_lo, x_hi, zero),
          xs_v);
      __m128 d4_0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)b0->d));

      __m512i q1 = _mm512_loadu_si512((const void *)b1->qs);
      __m512i lo1 = _mm512_and_si512(q1, mask0f);
      __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), mask0f);
      __m128i s4_1 = _mm_sub_epi32(
          q4_0_4x8_1blk_s4_packed_avx512_vnni(lo1, hi1, x_lo, x_hi, zero),
          xs_v);
      __m128 d4_1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)b1->d));

      __m128 sc0 = _mm_mul_ps(d4_0, sx_v);
      totals0 = _mm_add_ps(totals0, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4_0)));
      __m128 sc1 = _mm_mul_ps(d4_1, sx_v);
      totals1 = _mm_add_ps(totals1, _mm_mul_ps(sc1, _mm_cvtepi32_ps(s4_1)));
    }
    _mm_storeu_ps(dst + (r - r_start), totals0);
    _mm_storeu_ps(dst + (r - r_start) + 4u, totals1);
  }
  for (; r + 3u < r_end; r += 4u) {
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
    __m128 totals = _mm_setzero_ps();
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 4u < nb) {
        __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
      }
      const Q4_0_4x8Blk *blk = &blks[bi];
      __m512i q = _mm512_loadu_si512((const void *)blk->qs);
      __m512i lo = _mm512_and_si512(q, mask0f);
      __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask0f);
      __m512i x_lo = _mm512_load_si512((const void *)x4x8[bi].lo);
      __m512i x_hi = _mm512_load_si512((const void *)x4x8[bi].hi);
      __m128i s4 = _mm_sub_epi32(
          q4_0_4x8_1blk_s4_packed_avx512_vnni(lo, hi, x_lo, x_hi, zero),
          _mm_set1_epi32(xs_arr[bi] >> 4));
      __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
      __m128 sc = _mm_mul_ps(d4, _mm_set1_ps(s_arr[bi]));
      totals = _mm_add_ps(totals, _mm_mul_ps(sc, _mm_cvtepi32_ps(s4)));
    }
    _mm_storeu_ps(dst + (r - r_start), totals);
  }
}

// Fused 8-row (4 Gate + 4 Up) AVX-512 VNNI Q4_0_4X8 dual-matrix range kernel:
// shares pre-packed x_lo/x_hi loads across Gate and Up and prefetches across
// strip boundaries up to r_limit (0 FMA, strict 0-ULP).
__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
matvec_q4_0_4x8_dual_range_avx512_vnni(
    const uint8_t *base0, const uint8_t *base1, size_t row_bytes,
    unsigned r_start, unsigned r_end, unsigned r_limit, unsigned width,
    const Q8_0_4x8Blk *x4x8, const float *s_arr, const int32_t *xs_arr,
    float *dst0, float *dst1) {
  const __m512i mask0f = _mm512_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  unsigned nb = width >> 5;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = r_start; r + 3u < r_end; r += 4u) {
    const Q4_0_4x8Blk *blks0 =
        (const Q4_0_4x8Blk *)(base0 + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *blks1 =
        (const Q4_0_4x8Blk *)(base1 + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *next_blks0 =
        (r + 7u < r_limit)
            ? (const Q4_0_4x8Blk *)(base0 +
                                    (size_t)((r >> 2) + 1u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    const Q4_0_4x8Blk *next_blks1 =
        (r + 7u < r_limit)
            ? (const Q4_0_4x8Blk *)(base1 +
                                    (size_t)((r >> 2) + 1u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    __m128 totals0 = _mm_setzero_ps();
    __m128 totals1 = _mm_setzero_ps();
    for (unsigned bi = 0u; bi < nb; bi++) {
      if (bi + 4u < nb) {
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u] + 64, 0, 2);
      } else if (next_blks0 && bi + 4u - nb < nb) {
        unsigned nbi = bi + 4u - nb;
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi] + 64, 0, 2);
      }
      const Q4_0_4x8Blk *b0 = &blks0[bi];
      const Q4_0_4x8Blk *b1 = &blks1[bi];
      __m512i x_lo = _mm512_load_si512((const void *)x4x8[bi].lo);
      __m512i x_hi = _mm512_load_si512((const void *)x4x8[bi].hi);
      __m128i xs_v = _mm_set1_epi32(xs_arr[bi] >> 4);
      __m128 sx_v = _mm_set1_ps(s_arr[bi]);

      __m512i q0 = _mm512_loadu_si512((const void *)b0->qs);
      __m512i lo0 = _mm512_and_si512(q0, mask0f);
      __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), mask0f);
      __m128i s4_0 = _mm_sub_epi32(
          q4_0_4x8_1blk_s4_packed_avx512_vnni(lo0, hi0, x_lo, x_hi, zero),
          xs_v);
      __m128 d4_0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)b0->d));

      __m512i q1 = _mm512_loadu_si512((const void *)b1->qs);
      __m512i lo1 = _mm512_and_si512(q1, mask0f);
      __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), mask0f);
      __m128i s4_1 = _mm_sub_epi32(
          q4_0_4x8_1blk_s4_packed_avx512_vnni(lo1, hi1, x_lo, x_hi, zero),
          xs_v);
      __m128 d4_1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)b1->d));

      __m128 sc0 = _mm_mul_ps(d4_0, sx_v);
      totals0 = _mm_add_ps(totals0, _mm_mul_ps(sc0, _mm_cvtepi32_ps(s4_0)));
      __m128 sc1 = _mm_mul_ps(d4_1, sx_v);
      totals1 = _mm_add_ps(totals1, _mm_mul_ps(sc1, _mm_cvtepi32_ps(s4_1)));
    }
    _mm_storeu_ps(dst0 + (r - r_start), totals0);
    _mm_storeu_ps(dst1 + (r - r_start), totals1);
  }
}

#if AIAH_ENABLE_BATCH_PREFILL
#define Q4_0_4X8_AVX512_ACC_TOK_PACKED(x4x8_p_, s_p_, xs_p_, tot_reg_)         \
  do {                                                                         \
    __m512i x_lo_ = _mm512_load_si512((const void *)(x4x8_p_)[bi].lo);         \
    __m512i x_hi_ = _mm512_load_si512((const void *)(x4x8_p_)[bi].hi);         \
    __m128i s4_ = _mm_sub_epi32(                                               \
        q4_0_4x8_1blk_s4_packed_avx512_vnni(lo, hi, x_lo_, x_hi_, zero),       \
        _mm_set1_epi32((xs_p_)[bi] >> 4));                                     \
    __m128 sc_ = _mm_mul_ps(d4, _mm_set1_ps((s_p_)[bi]));                      \
    (tot_reg_) =                                                               \
        _mm_add_ps((tot_reg_), _mm_mul_ps(sc_, _mm_cvtepi32_ps(s4_)));         \
  } while (0)

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_4x8_4rows_batch_avx512_vnni(const Q4_0_4x8Blk *blks, unsigned width,
                                     unsigned batch_n, float *out,
                                     unsigned stride) {
  const __m512i mask0f = _mm512_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  unsigned nb = width >> 5;

  // Tile arbitrary batch_n in 8-token register stripes (t0..t7), eliminating
  // acc[t] stack load/stores with 0 ZMM spills and pure L1d x4x8 loads.
  for (unsigned t0 = 0u; t0 < batch_n; t0 += 8u) {
    unsigned tn = batch_n - t0;
    if (tn > 8u)
      tn = 8u;
    __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
    __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
    __m128 tot4 = _mm_setzero_ps(), tot5 = _mm_setzero_ps();
    __m128 tot6 = _mm_setzero_ps(), tot7 = _mm_setzero_ps();
    if (tn == 8u) {
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        __m512i q = _mm512_loadu_si512((const void *)blk->qs);
        __m512i lo = _mm512_and_si512(q, mask0f);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask0f);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 0u],
                                       act_q8_0_scale_batch[t0 + 0u],
                                       act_q8_0_xsum_batch[t0 + 0u], tot0);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 1u],
                                       act_q8_0_scale_batch[t0 + 1u],
                                       act_q8_0_xsum_batch[t0 + 1u], tot1);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 2u],
                                       act_q8_0_scale_batch[t0 + 2u],
                                       act_q8_0_xsum_batch[t0 + 2u], tot2);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 3u],
                                       act_q8_0_scale_batch[t0 + 3u],
                                       act_q8_0_xsum_batch[t0 + 3u], tot3);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 4u],
                                       act_q8_0_scale_batch[t0 + 4u],
                                       act_q8_0_xsum_batch[t0 + 4u], tot4);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 5u],
                                       act_q8_0_scale_batch[t0 + 5u],
                                       act_q8_0_xsum_batch[t0 + 5u], tot5);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 6u],
                                       act_q8_0_scale_batch[t0 + 6u],
                                       act_q8_0_xsum_batch[t0 + 6u], tot6);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 7u],
                                       act_q8_0_scale_batch[t0 + 7u],
                                       act_q8_0_xsum_batch[t0 + 7u], tot7);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
      _mm_storeu_ps(out + (size_t)(t0 + 3u) * stride, tot3);
      _mm_storeu_ps(out + (size_t)(t0 + 4u) * stride, tot4);
      _mm_storeu_ps(out + (size_t)(t0 + 5u) * stride, tot5);
      _mm_storeu_ps(out + (size_t)(t0 + 6u) * stride, tot6);
      _mm_storeu_ps(out + (size_t)(t0 + 7u) * stride, tot7);
    } else {
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        __m512i q = _mm512_loadu_si512((const void *)blk->qs);
        __m512i lo = _mm512_and_si512(q, mask0f);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask0f);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 0u],
                                       act_q8_0_scale_batch[t0 + 0u],
                                       act_q8_0_xsum_batch[t0 + 0u], tot0);
        if (tn > 1u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 1u],
                                         act_q8_0_scale_batch[t0 + 1u],
                                         act_q8_0_xsum_batch[t0 + 1u], tot1);
        if (tn > 2u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 2u],
                                         act_q8_0_scale_batch[t0 + 2u],
                                         act_q8_0_xsum_batch[t0 + 2u], tot2);
        if (tn > 3u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 3u],
                                         act_q8_0_scale_batch[t0 + 3u],
                                         act_q8_0_xsum_batch[t0 + 3u], tot3);
        if (tn > 4u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 4u],
                                         act_q8_0_scale_batch[t0 + 4u],
                                         act_q8_0_xsum_batch[t0 + 4u], tot4);
        if (tn > 5u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 5u],
                                         act_q8_0_scale_batch[t0 + 5u],
                                         act_q8_0_xsum_batch[t0 + 5u], tot5);
        if (tn > 6u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 6u],
                                         act_q8_0_scale_batch[t0 + 6u],
                                         act_q8_0_xsum_batch[t0 + 6u], tot6);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      if (tn > 1u)
        _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      if (tn > 2u)
        _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
      if (tn > 3u)
        _mm_storeu_ps(out + (size_t)(t0 + 3u) * stride, tot3);
      if (tn > 4u)
        _mm_storeu_ps(out + (size_t)(t0 + 4u) * stride, tot4);
      if (tn > 5u)
        _mm_storeu_ps(out + (size_t)(t0 + 5u) * stride, tot5);
      if (tn > 6u)
        _mm_storeu_ps(out + (size_t)(t0 + 6u) * stride, tot6);
    }
  }
}

__attribute__((
    target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) AIAH_API void
dot_q4_0_4x8_4rows_batch_ptrs_avx512_vnni(
    const Q4_0_4x8Blk *blks, unsigned width, unsigned batch_n,
    const Q8_0_4x8Blk *const *x4x8_ptrs, const float *const *s_ptrs,
    const int32_t *const *xs_ptrs, float *out, unsigned stride) {
  const __m512i mask0f = _mm512_set1_epi8(0x0f);
  const __m512i zero = _mm512_setzero_si512();
  unsigned nb = width >> 5;

  for (unsigned t0 = 0u; t0 < batch_n; t0 += 8u) {
    unsigned tn = batch_n - t0;
    if (tn > 8u)
      tn = 8u;
    __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
    __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
    __m128 tot4 = _mm_setzero_ps(), tot5 = _mm_setzero_ps();
    __m128 tot6 = _mm_setzero_ps(), tot7 = _mm_setzero_ps();
    const Q8_0_4x8Blk *xp0 = x4x8_ptrs[t0 + 0u];
    const float *sp0 = s_ptrs[t0 + 0u];
    const int32_t *xsp0 = xs_ptrs[t0 + 0u];
    const Q8_0_4x8Blk *xp1 = tn > 1u ? x4x8_ptrs[t0 + 1u] : xp0;
    const float *sp1 = tn > 1u ? s_ptrs[t0 + 1u] : sp0;
    const int32_t *xsp1 = tn > 1u ? xs_ptrs[t0 + 1u] : xsp0;
    const Q8_0_4x8Blk *xp2 = tn > 2u ? x4x8_ptrs[t0 + 2u] : xp0;
    const float *sp2 = tn > 2u ? s_ptrs[t0 + 2u] : sp0;
    const int32_t *xsp2 = tn > 2u ? xs_ptrs[t0 + 2u] : xsp0;
    const Q8_0_4x8Blk *xp3 = tn > 3u ? x4x8_ptrs[t0 + 3u] : xp0;
    const float *sp3 = tn > 3u ? s_ptrs[t0 + 3u] : sp0;
    const int32_t *xsp3 = tn > 3u ? xs_ptrs[t0 + 3u] : xsp0;
    const Q8_0_4x8Blk *xp4 = tn > 4u ? x4x8_ptrs[t0 + 4u] : xp0;
    const float *sp4 = tn > 4u ? s_ptrs[t0 + 4u] : sp0;
    const int32_t *xsp4 = tn > 4u ? xs_ptrs[t0 + 4u] : xsp0;
    const Q8_0_4x8Blk *xp5 = tn > 5u ? x4x8_ptrs[t0 + 5u] : xp0;
    const float *sp5 = tn > 5u ? s_ptrs[t0 + 5u] : sp0;
    const int32_t *xsp5 = tn > 5u ? xs_ptrs[t0 + 5u] : xsp0;
    const Q8_0_4x8Blk *xp6 = tn > 6u ? x4x8_ptrs[t0 + 6u] : xp0;
    const float *sp6 = tn > 6u ? s_ptrs[t0 + 6u] : sp0;
    const int32_t *xsp6 = tn > 6u ? xs_ptrs[t0 + 6u] : xsp0;
    const Q8_0_4x8Blk *xp7 = tn > 7u ? x4x8_ptrs[t0 + 7u] : xp0;
    const float *sp7 = tn > 7u ? s_ptrs[t0 + 7u] : sp0;
    const int32_t *xsp7 = tn > 7u ? xs_ptrs[t0 + 7u] : xsp0;
    if (tn == 8u) {
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        __m512i q = _mm512_loadu_si512((const void *)blk->qs);
        __m512i lo = _mm512_and_si512(q, mask0f);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask0f);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp0, sp0, xsp0, tot0);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp1, sp1, xsp1, tot1);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp2, sp2, xsp2, tot2);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp3, sp3, xsp3, tot3);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp4, sp4, xsp4, tot4);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp5, sp5, xsp5, tot5);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp6, sp6, xsp6, tot6);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp7, sp7, xsp7, tot7);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
      _mm_storeu_ps(out + (size_t)(t0 + 3u) * stride, tot3);
      _mm_storeu_ps(out + (size_t)(t0 + 4u) * stride, tot4);
      _mm_storeu_ps(out + (size_t)(t0 + 5u) * stride, tot5);
      _mm_storeu_ps(out + (size_t)(t0 + 6u) * stride, tot6);
      _mm_storeu_ps(out + (size_t)(t0 + 7u) * stride, tot7);
    } else {
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        __m512i q = _mm512_loadu_si512((const void *)blk->qs);
        __m512i lo = _mm512_and_si512(q, mask0f);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask0f);
        Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp0, sp0, xsp0, tot0);
        if (tn > 1u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp1, sp1, xsp1, tot1);
        if (tn > 2u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp2, sp2, xsp2, tot2);
        if (tn > 3u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp3, sp3, xsp3, tot3);
        if (tn > 4u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp4, sp4, xsp4, tot4);
        if (tn > 5u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp5, sp5, xsp5, tot5);
        if (tn > 6u)
          Q4_0_4X8_AVX512_ACC_TOK_PACKED(xp6, sp6, xsp6, tot6);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      if (tn > 1u)
        _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      if (tn > 2u)
        _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
      if (tn > 3u)
        _mm_storeu_ps(out + (size_t)(t0 + 3u) * stride, tot3);
      if (tn > 4u)
        _mm_storeu_ps(out + (size_t)(t0 + 4u) * stride, tot4);
      if (tn > 5u)
        _mm_storeu_ps(out + (size_t)(t0 + 5u) * stride, tot5);
      if (tn > 6u)
        _mm_storeu_ps(out + (size_t)(t0 + 6u) * stride, tot6);
    }
  }
}
#undef Q4_0_4X8_AVX512_ACC_TOK_PACKED
#endif
#else
extern float dot_q4_0_avx512_vnni_at(const uint8_t *p, const int8_t *x_arr,
                                     const float *s_arr, const int32_t *xs_arr,
                                     unsigned width);
extern float dot_q4_0_avx512_vnni(const uint8_t *p, unsigned width);
extern void dot_q4_0_4rows_avx512_vnni_at(const uint8_t *p0, const uint8_t *p1,
                                          const uint8_t *p2, const uint8_t *p3,
                                          const int8_t *x_arr,
                                          const float *s_arr,
                                          const int32_t *xs_arr, unsigned width,
                                          float *o0, float *o1, float *o2,
                                          float *o3);
extern void dot_q4_0_4rows_avx512_vnni(const uint8_t *p0, const uint8_t *p1,
                                       const uint8_t *p2, const uint8_t *p3,
                                       unsigned width, float *o0, float *o1,
                                       float *o2, float *o3);
extern void matvec_q4_0_range_avx512_vnni(const uint8_t *base, size_t row_bytes,
                                          unsigned r_start, unsigned r_end,
                                          unsigned width, const int8_t *x_arr,
                                          const float *s_arr,
                                          const int32_t *xs_arr, float *out);
extern void dot_q4_0_4x8_4rows_avx512_vnni_at(const Q4_0_4x8Blk *blks,
                                              const Q8_0_4x8Blk *x4x8,
                                              const float *s_arr,
                                              const int32_t *xs_arr,
                                              unsigned width, float *o0,
                                              float *o1, float *o2, float *o3);
extern void matvec_q4_0_4x8_range_avx512_vnni(const uint8_t *base,
                                              size_t row_bytes,
                                              unsigned r_start, unsigned r_end,
                                              unsigned width,
                                              const Q8_0_4x8Blk *x4x8,
                                              const float *s_arr,
                                              const int32_t *xs_arr,
                                              float *dst);
extern void matvec_q4_0_4x8_dual_range_avx512_vnni(
    const uint8_t *base0, const uint8_t *base1, size_t row_bytes,
    unsigned r_start, unsigned r_end, unsigned r_limit, unsigned width,
    const Q8_0_4x8Blk *x4x8, const float *s_arr, const int32_t *xs_arr,
    float *dst0, float *dst1);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q4_0_batch_avx512_vnni(const uint8_t *p, unsigned width,
                                       unsigned batch_n, float *vals);
extern void dot_q4_0_2rows_batch_avx512_vnni(const uint8_t *p0,
                                             size_t row_bytes, unsigned width,
                                             unsigned batch_n, float *out,
                                             unsigned stride);
extern void dot_q4_0_4rows_batch_avx512_vnni(const uint8_t *p0,
                                             size_t row_bytes, unsigned width,
                                             unsigned batch_n, float *out,
                                             unsigned stride);
extern void dot_q4_0_4x8_4rows_batch_avx512_vnni(const Q4_0_4x8Blk *blks,
                                                 unsigned width,
                                                 unsigned batch_n, float *out,
                                                 unsigned stride);
extern void dot_q4_0_4x8_4rows_batch_ptrs_avx512_vnni(
    const Q4_0_4x8Blk *blks, unsigned width, unsigned batch_n,
    const Q8_0_4x8Blk *const *x4x8_ptrs, const float *const *s_ptrs,
    const int32_t *const *xs_ptrs, float *out, unsigned stride);
#endif
#endif // AIAH_DEF_AVX512

#if AIAH_DEF_AVX2
__attribute__((target("avx2,f16c"))) AIAH_API float
dot_q4_0_avx2_at(const uint8_t *p, const int8_t *x_arr, const float *s_arr,
                 const int32_t *xs_arr, unsigned width) {
  const __m128i mask0f = _mm_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  float total = 0.0f;
  for (unsigned i = 0u; i < width; i += 32u) {
    unsigned bi = i >> 5;
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, 2);
    __m256i u = q4_0_unpack_1blk_avx2(p, mask0f);
    __m256i x = _mm256_load_si256((const __m256i *)(x_arr + i));
    __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones);
    int32_t s = hsum8_epi32(prod) - (xs_arr[bi] >> 4);
    float sc = f16_to_f32_f16c(d_bits) * s_arr[bi];
    total = total + sc * (float)s;
    p += 18;
  }
  return total;
}

__attribute__((target("avx2,f16c"))) AIAH_API float
dot_q4_0_avx2(const uint8_t *p, unsigned width) {
  return dot_q4_0_avx2_at(p, act_q8_0, act_q8_0_scale, act_q8_0_xsum, width);
}

// 2-row YMM-packed 4-row x 1-block Q4_0 integer dot helper (strictly 0-ULP).
// Packs (row 0 | row 1) and (row 2 | row 3) into 256-bit YMM vectors and
// broadcasts x[0..15] / x[16..31], cutting unpack & Port-5 shuffle ops by ~35%
// and halving vpmaddwd with guaranteed no int16 overflow (|sum| <= 7620).
__attribute__((always_inline, target("avx2"))) static inline __m128i
q4_0_4rows_1blk_s4_avx2(const uint8_t *p0, const uint8_t *p1,
                        const uint8_t *p2, const uint8_t *p3,
                        const int8_t *x_ptr, __m256i mask0f, __m256i ones) {
  __m256i vx_lo =
      _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(x_ptr + 0u)));
  __m256i vx_hi = _mm256_broadcastsi128_si256(
      _mm_load_si128((const __m128i *)(x_ptr + 16u)));

  __m256i q01 = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p0 + 2))),
      _mm_loadu_si128((const __m128i *)(p1 + 2)), 1);
  __m256i lo01 = _mm256_and_si256(q01, mask0f);
  __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
  __m256i s01 = _mm256_madd_epi16(
      _mm256_add_epi16(_mm256_maddubs_epi16(lo01, vx_lo),
                       _mm256_maddubs_epi16(hi01, vx_hi)),
      ones);

  __m256i q23 = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p2 + 2))),
      _mm_loadu_si128((const __m128i *)(p3 + 2)), 1);
  __m256i lo23 = _mm256_and_si256(q23, mask0f);
  __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), mask0f);
  __m256i s23 = _mm256_madd_epi16(
      _mm256_add_epi16(_mm256_maddubs_epi16(lo23, vx_lo),
                       _mm256_maddubs_epi16(hi23, vx_hi)),
      ones);

  __m256i s0213 = _mm256_add_epi32(_mm256_unpacklo_epi32(s01, s23),
                                   _mm256_unpackhi_epi32(s01, s23));
  __m128i a = _mm256_castsi256_si128(s0213);
  __m128i b = _mm256_extracti128_si256(s0213, 1);
  return _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
}

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_4rows_avx2_at(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                       const uint8_t *p3, const int8_t *x_arr,
                       const float *s_arr, const int32_t *xs_arr,
                       unsigned width, float *o0, float *o1, float *o2,
                       float *o3) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  __m128 totals = _mm_setzero_ps();
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 288, 0, 2);
      __builtin_prefetch(p1 + 288, 0, 2);
      __builtin_prefetch(p2 + 288, 0, 2);
      __builtin_prefetch(p3 + 288, 0, 2);
    }
    unsigned bi = i >> 5;
    __m128i s4 = _mm_sub_epi32(
        q4_0_4rows_1blk_s4_avx2(p0, p1, p2, p3, x_arr + i, mask0f, ones),
        _mm_set1_epi32(xs_arr[bi] >> 4));
    uint16_t d0, d1, d2, d3;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __builtin_memcpy(&d2, p2, 2);
    __builtin_memcpy(&d3, p3, 2);
    __m128 sc = _mm_mul_ps(f16x4_to_ps_f16c(d0, d1, d2, d3),
                           _mm_set1_ps(s_arr[bi]));
    totals = _mm_add_ps(totals, _mm_mul_ps(sc, _mm_cvtepi32_ps(s4)));
    p0 += 18;
    p1 += 18;
    p2 += 18;
    p3 += 18;
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_4rows_avx2(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                    const uint8_t *p3, unsigned width, float *o0, float *o1,
                    float *o2, float *o3) {
  dot_q4_0_4rows_avx2_at(p0, p1, p2, p3, act_q8_0, act_q8_0_scale,
                         act_q8_0_xsum, width, o0, o1, o2, o3);
}

__attribute__((target("avx2,f16c"))) AIAH_API void
matvec_q4_0_range_avx2(const uint8_t *base, size_t row_bytes, unsigned r_start,
                       unsigned r_end, unsigned width, const int8_t *x_arr,
                       const float *s_arr, const int32_t *xs_arr, float *out) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  unsigned r = r_start;
  for (; r + 3u < r_end; r += 4u) {
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p1 = p0 + row_bytes;
    const uint8_t *p2 = p1 + row_bytes;
    const uint8_t *p3 = p2 + row_bytes;
    __m128 totals = _mm_setzero_ps();
    for (unsigned i = 0u; i < width; i += 32u) {
      if (i + 256u < width) {
        __builtin_prefetch(p0 + 288, 0, 2);
        __builtin_prefetch(p1 + 288, 0, 2);
        __builtin_prefetch(p2 + 288, 0, 2);
        __builtin_prefetch(p3 + 288, 0, 2);
      }
      unsigned bi = i >> 5;
      __m128i s4 = _mm_sub_epi32(
          q4_0_4rows_1blk_s4_avx2(p0, p1, p2, p3, x_arr + i, mask0f, ones),
          _mm_set1_epi32(xs_arr[bi] >> 4));
      uint16_t d0, d1, d2, d3;
      __builtin_memcpy(&d0, p0, 2);
      __builtin_memcpy(&d1, p1, 2);
      __builtin_memcpy(&d2, p2, 2);
      __builtin_memcpy(&d3, p3, 2);
      __m128 sc = _mm_mul_ps(f16x4_to_ps_f16c(d0, d1, d2, d3),
                             _mm_set1_ps(s_arr[bi]));
      totals = _mm_add_ps(totals, _mm_mul_ps(sc, _mm_cvtepi32_ps(s4)));
      p0 += 18;
      p1 += 18;
      p2 += 18;
      p3 += 18;
    }
    _mm_storeu_ps(out + r, totals);
  }
  for (; r < r_end; r++) {
    out[r] = dot_q4_0_avx2_at(base + (size_t)r * row_bytes, x_arr, s_arr,
                              xs_arr, width);
  }
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_batch_avx2(const uint8_t *p, unsigned width, unsigned batch_n,
                    float *vals) {
  const __m128i mask0f = _mm_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  for (unsigned t = 0u; t < batch_n; t++)
    vals[t] = 0.0f;
  for (unsigned i = 0u; i < width; i += 32u) {
    unsigned bi = i >> 5;
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p, 2);
    float d0 = f16_to_f32_f16c(d_bits);
    __m256i u = q4_0_unpack_1blk_avx2(p, mask0f);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0_batch[t] + i));
      __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), ones);
      int32_t s = hsum8_epi32(prod) - (act_q8_0_xsum_batch[t][bi] >> 4);
      vals[t] = vals[t] + (d0 * act_q8_0_scale_batch[t][bi]) * (float)s;
    }
    p += 18;
  }
}

#define Q4_0_AVX2_ACC_TOK(t_idx_, tot_reg_)                                    \
  do {                                                                         \
    const int8_t *xp_ = act_q8_0_batch[(t_idx_)] + i;                          \
    __m256i vx_ = _mm256_broadcastsi128_si256(                                 \
        _mm_load_si128((const __m128i *)(xp_ + 0u)));                          \
    __m256i p01_ = _mm256_maddubs_epi16(lo01, vx_);                            \
    __m256i p23_ = _mm256_maddubs_epi16(lo23, vx_);                            \
    vx_ = _mm256_broadcastsi128_si256(                                         \
        _mm_load_si128((const __m128i *)(xp_ + 16u)));                         \
    __m256i s01_ = _mm256_madd_epi16(                                          \
        _mm256_add_epi16(p01_, _mm256_maddubs_epi16(hi01, vx_)), ones);        \
    __m256i s23_ = _mm256_madd_epi16(                                          \
        _mm256_add_epi16(p23_, _mm256_maddubs_epi16(hi23, vx_)), ones);        \
    __m256i s0213_ = _mm256_add_epi32(_mm256_unpacklo_epi32(s01_, s23_),       \
                                      _mm256_unpackhi_epi32(s01_, s23_));      \
    __m128i a_ = _mm256_castsi256_si128(s0213_);                               \
    __m128i b_ = _mm256_extracti128_si256(s0213_, 1);                          \
    __m128i s4_ = _mm_sub_epi32(                                               \
        _mm_add_epi32(_mm_unpacklo_epi32(a_, b_), _mm_unpackhi_epi32(a_, b_)), \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi] >> 4));               \
    __m128 sc_ =                                                               \
        _mm_mul_ps(d4, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi]));       \
    (tot_reg_) = _mm_add_ps((tot_reg_), _mm_mul_ps(sc_, _mm_cvtepi32_ps(s4_)));\
  } while (0)

__attribute__((noinline, target("avx2,f16c"))) static void
dot_q4_0_4rows_batch_le4_avx2(const uint8_t *p0, size_t row_bytes,
                              unsigned width, unsigned batch_n, float *out,
                              unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t *p1 = p0 + row_bytes;
  const uint8_t *p2 = p1 + row_bytes;
  const uint8_t *p3 = p2 + row_bytes;
  __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
  __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 288, 0, 2);
      __builtin_prefetch(p1 + 288, 0, 2);
      __builtin_prefetch(p2 + 288, 0, 2);
      __builtin_prefetch(p3 + 288, 0, 2);
    }
    unsigned bi = i >> 5;
    uint16_t d0, d1, d2, d3;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __builtin_memcpy(&d2, p2, 2);
    __builtin_memcpy(&d3, p3, 2);
    __m128 d4 = f16x4_to_ps_f16c(d0, d1, d2, d3);
    __m256i q01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p0 + 2))),
        _mm_loadu_si128((const __m128i *)(p1 + 2)), 1);
    __m256i lo01 = _mm256_and_si256(q01, mask0f);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
    __m256i q23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p2 + 2))),
        _mm_loadu_si128((const __m128i *)(p3 + 2)), 1);
    __m256i lo23 = _mm256_and_si256(q23, mask0f);
    __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), mask0f);
    Q4_0_AVX2_ACC_TOK(0u, tot0);
    if (batch_n > 1u) Q4_0_AVX2_ACC_TOK(1u, tot1);
    if (batch_n > 2u) Q4_0_AVX2_ACC_TOK(2u, tot2);
    if (batch_n > 3u) Q4_0_AVX2_ACC_TOK(3u, tot3);
    p0 += 18;
    p1 += 18;
    p2 += 18;
    p3 += 18;
  }
  _mm_storeu_ps(out + (size_t)0u * stride, tot0);
  if (batch_n > 1u) _mm_storeu_ps(out + (size_t)1u * stride, tot1);
  if (batch_n > 2u) _mm_storeu_ps(out + (size_t)2u * stride, tot2);
  if (batch_n > 3u) _mm_storeu_ps(out + (size_t)3u * stride, tot3);
}

__attribute__((noinline, target("avx2,f16c"))) static void
dot_q4_0_4rows_batch_le8_avx2(const uint8_t *p0, size_t row_bytes,
                              unsigned width, unsigned batch_n, float *out,
                              unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t *p1 = p0 + row_bytes;
  const uint8_t *p2 = p1 + row_bytes;
  const uint8_t *p3 = p2 + row_bytes;
  __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
  __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
  __m128 tot4 = _mm_setzero_ps(), tot5 = _mm_setzero_ps();
  __m128 tot6 = _mm_setzero_ps(), tot7 = _mm_setzero_ps();
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 288, 0, 2);
      __builtin_prefetch(p1 + 288, 0, 2);
      __builtin_prefetch(p2 + 288, 0, 2);
      __builtin_prefetch(p3 + 288, 0, 2);
    }
    unsigned bi = i >> 5;
    uint16_t d0, d1, d2, d3;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __builtin_memcpy(&d2, p2, 2);
    __builtin_memcpy(&d3, p3, 2);
    __m128 d4 = f16x4_to_ps_f16c(d0, d1, d2, d3);
    __m256i q01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p0 + 2))),
        _mm_loadu_si128((const __m128i *)(p1 + 2)), 1);
    __m256i lo01 = _mm256_and_si256(q01, mask0f);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
    __m256i q23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p2 + 2))),
        _mm_loadu_si128((const __m128i *)(p3 + 2)), 1);
    __m256i lo23 = _mm256_and_si256(q23, mask0f);
    __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(q23, 4), mask0f);
    Q4_0_AVX2_ACC_TOK(0u, tot0);
    Q4_0_AVX2_ACC_TOK(1u, tot1);
    Q4_0_AVX2_ACC_TOK(2u, tot2);
    Q4_0_AVX2_ACC_TOK(3u, tot3);
    Q4_0_AVX2_ACC_TOK(4u, tot4);
    if (batch_n > 5u) Q4_0_AVX2_ACC_TOK(5u, tot5);
    if (batch_n > 6u) Q4_0_AVX2_ACC_TOK(6u, tot6);
    if (batch_n > 7u) Q4_0_AVX2_ACC_TOK(7u, tot7);
    p0 += 18;
    p1 += 18;
    p2 += 18;
    p3 += 18;
  }
  _mm_storeu_ps(out + (size_t)0u * stride, tot0);
  _mm_storeu_ps(out + (size_t)1u * stride, tot1);
  _mm_storeu_ps(out + (size_t)2u * stride, tot2);
  _mm_storeu_ps(out + (size_t)3u * stride, tot3);
  _mm_storeu_ps(out + (size_t)4u * stride, tot4);
  if (batch_n > 5u) _mm_storeu_ps(out + (size_t)5u * stride, tot5);
  if (batch_n > 6u) _mm_storeu_ps(out + (size_t)6u * stride, tot6);
  if (batch_n > 7u) _mm_storeu_ps(out + (size_t)7u * stride, tot7);
}
#undef Q4_0_AVX2_ACC_TOK

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_4rows_batch_avx2(const uint8_t *p0, size_t row_bytes, unsigned width,
                          unsigned batch_n, float *out, unsigned stride) {
  if (batch_n <= 4u) {
    dot_q4_0_4rows_batch_le4_avx2(p0, row_bytes, width, batch_n, out, stride);
    return;
  }
  if (batch_n <= 8u) {
    dot_q4_0_4rows_batch_le8_avx2(p0, row_bytes, width, batch_n, out, stride);
    return;
  }
  const __m128i mask0f = _mm_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t *p1 = p0 + row_bytes;
  const uint8_t *p2 = p1 + row_bytes;
  const uint8_t *p3 = p2 + row_bytes;

  float acc[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 128u < width) {
      __builtin_prefetch(p0 + 72, 0, 2);
      __builtin_prefetch(p1 + 72, 0, 2);
      __builtin_prefetch(p2 + 72, 0, 2);
      __builtin_prefetch(p3 + 72, 0, 2);
    }
    unsigned bi = i >> 5;
    int first = (i == 0u);
    uint16_t d0, d1, d2, d3;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __builtin_memcpy(&d2, p2, 2);
    __builtin_memcpy(&d3, p3, 2);
    __m128 d4 = f16x4_to_ps_f16c(d0, d1, d2, d3);
    __m256i u0 = q4_0_unpack_1blk_avx2(p0, mask0f);
    __m256i u1 = q4_0_unpack_1blk_avx2(p1, mask0f);
    __m256i u2 = q4_0_unpack_1blk_avx2(p2, mask0f);
    __m256i u3 = q4_0_unpack_1blk_avx2(p3, mask0f);
    for (unsigned t = 0u; t < batch_n; t++) {
      __m256i x = _mm256_load_si256((const __m256i *)(act_q8_0_batch[t] + i));
      __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x), ones);
      __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x), ones);
      __m256i a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x), ones);
      __m256i a3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x), ones);
      __m128i s4 = _mm_sub_epi32(hsum4x8_256_epi32(a0, a1, a2, a3),
                                 _mm_set1_epi32(act_q8_0_xsum_batch[t][bi] >> 4));
      __m128 tot = first ? _mm_setzero_ps() : _mm_load_ps(acc[t]);
      __m128 sc = _mm_mul_ps(d4, _mm_set1_ps(act_q8_0_scale_batch[t][bi]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc, _mm_cvtepi32_ps(s4)));
      _mm_store_ps(acc[t], tot);
    }
    p0 += 18;
    p1 += 18;
    p2 += 18;
    p3 += 18;
  }
  for (unsigned t = 0u; t < batch_n; t++)
    _mm_storeu_ps(out + (size_t)t * stride, _mm_load_ps(acc[t]));
}

// 2-row tiled AVX2 Q4_0 batch microkernel (strictly 0-ULP non-FMA, 0 YMM spills).
// Packs 2 rows into one YMM (lo01/hi01), leaving 12 YMM/XMM registers free so
// up to 8 tokens accumulate in registers without spilling.
#define Q4_0_2R_AVX2_ACC_TOK(t_idx_, tot_reg_)                                 \
  do {                                                                         \
    const int8_t *xp_ = act_q8_0_batch[(t_idx_)] + i;                          \
    __m256i vx_lo_ = _mm256_broadcastsi128_si256(                              \
        _mm_load_si128((const __m128i *)(xp_ + 0u)));                          \
    __m256i p01_ = _mm256_maddubs_epi16(lo01, vx_lo_);                         \
    __m256i vx_hi_ = _mm256_broadcastsi128_si256(                              \
        _mm_load_si128((const __m128i *)(xp_ + 16u)));                         \
    __m256i s01_ = _mm256_madd_epi16(                                          \
        _mm256_add_epi16(p01_, _mm256_maddubs_epi16(hi01, vx_hi_)), ones);     \
    __m128i a_ = _mm256_castsi256_si128(s01_);                                 \
    __m128i b_ = _mm256_extracti128_si256(s01_, 1);                            \
    __m128i t_ = _mm_add_epi32(_mm_unpacklo_epi32(a_, b_),                     \
                               _mm_unpackhi_epi32(a_, b_));                    \
    __m128i s2_ = _mm_sub_epi32(                                               \
        _mm_add_epi32(t_, _mm_unpackhi_epi64(t_, t_)),                         \
        _mm_set1_epi32(act_q8_0_xsum_batch[(t_idx_)][bi] >> 4));               \
    __m128 sc_ =                                                               \
        _mm_mul_ps(d2, _mm_set1_ps(act_q8_0_scale_batch[(t_idx_)][bi]));       \
    (tot_reg_) =                                                               \
        _mm_add_ps((tot_reg_), _mm_mul_ps(sc_, _mm_cvtepi32_ps(s2_)));         \
  } while (0)

__attribute__((noinline, target("avx2,f16c"))) static void
dot_q4_0_2rows_batch_le8_avx2(const uint8_t *p0, size_t row_bytes,
                              unsigned width, unsigned batch_n, float *out,
                              unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t *p1 = p0 + row_bytes;
  __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
  __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
  __m128 tot4 = _mm_setzero_ps(), tot5 = _mm_setzero_ps();
  __m128 tot6 = _mm_setzero_ps(), tot7 = _mm_setzero_ps();
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 288, 0, 2);
      __builtin_prefetch(p1 + 288, 0, 2);
    }
    unsigned bi = i >> 5;
    uint16_t d0, d1;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __m128 d2 = f16x4_to_ps_f16c(d0, d1, 0u, 0u);
    __m256i q01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p0 + 2))),
        _mm_loadu_si128((const __m128i *)(p1 + 2)), 1);
    __m256i lo01 = _mm256_and_si256(q01, mask0f);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
    Q4_0_2R_AVX2_ACC_TOK(0u, tot0);
    if (batch_n > 1u) Q4_0_2R_AVX2_ACC_TOK(1u, tot1);
    if (batch_n > 2u) Q4_0_2R_AVX2_ACC_TOK(2u, tot2);
    if (batch_n > 3u) Q4_0_2R_AVX2_ACC_TOK(3u, tot3);
    if (batch_n > 4u) Q4_0_2R_AVX2_ACC_TOK(4u, tot4);
    if (batch_n > 5u) Q4_0_2R_AVX2_ACC_TOK(5u, tot5);
    if (batch_n > 6u) Q4_0_2R_AVX2_ACC_TOK(6u, tot6);
    if (batch_n > 7u) Q4_0_2R_AVX2_ACC_TOK(7u, tot7);
    p0 += 18;
    p1 += 18;
  }
  q4_0_store2_ps(out + (size_t)0u * stride, tot0);
  if (batch_n > 1u) q4_0_store2_ps(out + (size_t)1u * stride, tot1);
  if (batch_n > 2u) q4_0_store2_ps(out + (size_t)2u * stride, tot2);
  if (batch_n > 3u) q4_0_store2_ps(out + (size_t)3u * stride, tot3);
  if (batch_n > 4u) q4_0_store2_ps(out + (size_t)4u * stride, tot4);
  if (batch_n > 5u) q4_0_store2_ps(out + (size_t)5u * stride, tot5);
  if (batch_n > 6u) q4_0_store2_ps(out + (size_t)6u * stride, tot6);
  if (batch_n > 7u) q4_0_store2_ps(out + (size_t)7u * stride, tot7);
}
#undef Q4_0_2R_AVX2_ACC_TOK

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_2rows_batch_avx2(const uint8_t *p0, size_t row_bytes, unsigned width,
                          unsigned batch_n, float *out, unsigned stride) {
  if (batch_n <= 8u) {
    dot_q4_0_2rows_batch_le8_avx2(p0, row_bytes, width, batch_n, out, stride);
    return;
  }
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t *p1 = p0 + row_bytes;
  float acc[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
  for (unsigned i = 0u; i < width; i += 32u) {
    if (i + 256u < width) {
      __builtin_prefetch(p0 + 288, 0, 2);
      __builtin_prefetch(p1 + 288, 0, 2);
    }
    unsigned bi = i >> 5;
    int first = (i == 0u);
    uint16_t d0, d1;
    __builtin_memcpy(&d0, p0, 2);
    __builtin_memcpy(&d1, p1, 2);
    __m128 d2 = f16x4_to_ps_f16c(d0, d1, 0u, 0u);
    __m256i q01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(p0 + 2))),
        _mm_loadu_si128((const __m128i *)(p1 + 2)), 1);
    __m256i lo01 = _mm256_and_si256(q01, mask0f);
    __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
    for (unsigned t = 0u; t < batch_n; t++) {
      const int8_t *xp = act_q8_0_batch[t] + i;
      __m256i vx_lo = _mm256_broadcastsi128_si256(
          _mm_load_si128((const __m128i *)(xp + 0u)));
      __m256i p01 = _mm256_maddubs_epi16(lo01, vx_lo);
      __m256i vx_hi = _mm256_broadcastsi128_si256(
          _mm_load_si128((const __m128i *)(xp + 16u)));
      __m256i s01 = _mm256_madd_epi16(
          _mm256_add_epi16(p01, _mm256_maddubs_epi16(hi01, vx_hi)), ones);
      __m128i a = _mm256_castsi256_si128(s01);
      __m128i b = _mm256_extracti128_si256(s01, 1);
      __m128i tr =
          _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
      __m128i s2 = _mm_sub_epi32(
          _mm_add_epi32(tr, _mm_unpackhi_epi64(tr, tr)),
          _mm_set1_epi32(act_q8_0_xsum_batch[t][bi] >> 4));
      __m128 tot = first ? _mm_setzero_ps() : _mm_load_ps(acc[t]);
      __m128 sc = _mm_mul_ps(d2, _mm_set1_ps(act_q8_0_scale_batch[t][bi]));
      tot = _mm_add_ps(tot, _mm_mul_ps(sc, _mm_cvtepi32_ps(s2)));
      _mm_store_ps(acc[t], tot);
    }
    p0 += 18;
    p1 += 18;
  }
  for (unsigned t = 0u; t < batch_n; t++)
    q4_0_store2_ps(out + (size_t)t * stride, _mm_load_ps(acc[t]));
}
#endif // AIAH_ENABLE_BATCH_PREFILL

// ---------------------------------------------------------------------------
// Q4_0_4X8 (in-RAM 4-row x 8-byte repacked Q4_0) AVX2 microkernels
// Pre-packed L1d Q8_0_4x8Blk loads (0 vpbroadcastq), 8-row unroll (2x
// Q4_0_4x8Blk sharing x0/x16 & x8/x24), 4-token register stripes (0 acc[]
// stack spills), single vpmaddwd across 4 rows (max int16 sum = 15240 < 32767),
// 0 YMM spills, strict 0-ULP non-FMA parity vs standard GGML Q4_0.
// ---------------------------------------------------------------------------
__attribute__((always_inline, target("avx2"))) static inline __m128i
q4_0_4x8_1blk_s4_packed_avx2(__m256i lo_a, __m256i hi_a, __m256i lo_b,
                             __m256i hi_b, const Q8_0_4x8Blk *xblk,
                             __m256i ones) {
  __m256i pa = _mm256_maddubs_epi16(
      lo_a, _mm256_load_si256((const __m256i *)(xblk->lo + 0u)));
  pa = _mm256_add_epi16(
      pa, _mm256_maddubs_epi16(
              hi_a, _mm256_load_si256((const __m256i *)(xblk->hi + 0u))));
  pa = _mm256_add_epi16(
      pa, _mm256_maddubs_epi16(
              lo_b, _mm256_load_si256((const __m256i *)(xblk->lo + 32u))));
  pa = _mm256_add_epi16(
      pa, _mm256_maddubs_epi16(
              hi_b, _mm256_load_si256((const __m256i *)(xblk->hi + 32u))));
  __m256i s32 = _mm256_madd_epi16(pa, ones);
  return q4_0_4x8_pair_reduce_s32_avx2(s32);
}

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_4x8_4rows_avx2_at(const Q4_0_4x8Blk *blks, const Q8_0_4x8Blk *x4x8,
                           const float *s_arr, const int32_t *xs_arr,
                           unsigned width, float *o0, float *o1, float *o2,
                           float *o3) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  __m128 totals = _mm_setzero_ps();
  unsigned nb = width >> 5;
  for (unsigned bi = 0u; bi < nb; bi++) {
    if (bi + 4u < nb) {
      __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
      __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
    }
    const Q4_0_4x8Blk *blk = &blks[bi];
    __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
    __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
    __m256i lo_a = _mm256_and_si256(qa, mask0f);
    __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
    __m256i lo_b = _mm256_and_si256(qb, mask0f);
    __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
    __m128i s4 = _mm_sub_epi32(
        q4_0_4x8_1blk_s4_packed_avx2(lo_a, hi_a, lo_b, hi_b, &x4x8[bi], ones),
        _mm_set1_epi32(xs_arr[bi] >> 4));
    __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
    __m128 sc = _mm_mul_ps(d4, _mm_set1_ps(s_arr[bi]));
    totals = _mm_add_ps(totals, _mm_mul_ps(sc, _mm_cvtepi32_ps(s4)));
  }
  float res[4];
  _mm_storeu_ps(res, totals);
  *o0 = res[0];
  *o1 = res[1];
  *o2 = res[2];
  *o3 = res[3];
}

#define Q4_0_4X8_AVX2_8ROW_1BLK(b0_, b1_, xblk_, s_val_, xs_val_, tot8_)       \
  do {                                                                         \
    const Q4_0_4x8Blk *bp0_ = &(b0_);                                          \
    const Q4_0_4x8Blk *bp1_ = &(b1_);                                          \
    const Q8_0_4x8Blk *xb_ = &(xblk_);                                         \
    __m256i x0_ = _mm256_load_si256((const __m256i *)(xb_->lo + 0u));          \
    __m256i x16_ = _mm256_load_si256((const __m256i *)(xb_->hi + 0u));         \
    __m256i qa0_ = _mm256_loadu_si256((const __m256i *)(bp0_->qs + 0u));       \
    __m256i pa0_ = _mm256_add_epi16(                                           \
        _mm256_maddubs_epi16(_mm256_and_si256(qa0_, mask0f), x0_),             \
        _mm256_maddubs_epi16(                                                  \
            _mm256_and_si256(_mm256_srli_epi16(qa0_, 4), mask0f), x16_));      \
    __m256i qa1_ = _mm256_loadu_si256((const __m256i *)(bp1_->qs + 0u));       \
    __m256i pa1_ = _mm256_add_epi16(                                           \
        _mm256_maddubs_epi16(_mm256_and_si256(qa1_, mask0f), x0_),             \
        _mm256_maddubs_epi16(                                                  \
            _mm256_and_si256(_mm256_srli_epi16(qa1_, 4), mask0f), x16_));      \
    __m256i x8_ = _mm256_load_si256((const __m256i *)(xb_->lo + 32u));         \
    __m256i x24_ = _mm256_load_si256((const __m256i *)(xb_->hi + 32u));        \
    __m256i qb0_ = _mm256_loadu_si256((const __m256i *)(bp0_->qs + 32u));      \
    __m256i pb0_ = _mm256_add_epi16(                                           \
        _mm256_maddubs_epi16(_mm256_and_si256(qb0_, mask0f), x8_),             \
        _mm256_maddubs_epi16(                                                  \
            _mm256_and_si256(_mm256_srli_epi16(qb0_, 4), mask0f), x24_));      \
    __m256i s32_0_ = _mm256_madd_epi16(_mm256_add_epi16(pa0_, pb0_), ones);    \
    __m256i qb1_ = _mm256_loadu_si256((const __m256i *)(bp1_->qs + 32u));      \
    __m256i pb1_ = _mm256_add_epi16(                                           \
        _mm256_maddubs_epi16(_mm256_and_si256(qb1_, mask0f), x8_),             \
        _mm256_maddubs_epi16(                                                  \
            _mm256_and_si256(_mm256_srli_epi16(qb1_, 4), mask0f), x24_));      \
    __m256i s32_1_ = _mm256_madd_epi16(_mm256_add_epi16(pa1_, pb1_), ones);    \
    __m256i ev_ = _mm256_castps_si256(_mm256_shuffle_ps(                       \
        _mm256_castsi256_ps(s32_0_), _mm256_castsi256_ps(s32_1_), 0x88));      \
    __m256i od_ = _mm256_castps_si256(_mm256_shuffle_ps(                       \
        _mm256_castsi256_ps(s32_0_), _mm256_castsi256_ps(s32_1_), 0xDD));      \
    __m256i s8_ = _mm256_sub_epi32(_mm256_add_epi32(ev_, od_),                 \
                                   _mm256_set1_epi32((xs_val_) >> 4));         \
    __m128i d8_16_ = _mm_unpacklo_epi32(                                       \
        _mm_loadl_epi64((const __m128i *)bp0_->d),                             \
        _mm_loadl_epi64((const __m128i *)bp1_->d));                            \
    __m256 sc8_ = _mm256_mul_ps(_mm256_cvtph_ps(d8_16_),                       \
                                _mm256_set1_ps(s_val_));                       \
    (tot8_) = _mm256_add_ps((tot8_),                                           \
                            _mm256_mul_ps(sc8_, _mm256_cvtepi32_ps(s8_)));     \
  } while (0)

#define Q4_0_4X8_AVX2_4ROW_1BLK(blk_, xblk_, s_val_, xs_val_, tot_)            \
  do {                                                                         \
    const Q4_0_4x8Blk *bp_ = &(blk_);                                          \
    __m256i qa_ = _mm256_loadu_si256((const __m256i *)(bp_->qs + 0u));         \
    __m256i qb_ = _mm256_loadu_si256((const __m256i *)(bp_->qs + 32u));        \
    __m256i lo_a_ = _mm256_and_si256(qa_, mask0f);                             \
    __m256i hi_a_ = _mm256_and_si256(_mm256_srli_epi16(qa_, 4), mask0f);       \
    __m256i lo_b_ = _mm256_and_si256(qb_, mask0f);                             \
    __m256i hi_b_ = _mm256_and_si256(_mm256_srli_epi16(qb_, 4), mask0f);       \
    __m128i s4_ = _mm_sub_epi32(                                               \
        q4_0_4x8_1blk_s4_packed_avx2(lo_a_, hi_a_, lo_b_, hi_b_, &(xblk_),     \
                                     ones),                                    \
        _mm_set1_epi32((xs_val_) >> 4));                                       \
    __m128 d4_ = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)bp_->d));       \
    __m128 sc_ = _mm_mul_ps(d4_, _mm_set1_ps(s_val_));                         \
    (tot_) = _mm_add_ps((tot_), _mm_mul_ps(sc_, _mm_cvtepi32_ps(s4_)));        \
  } while (0)

__attribute__((target("avx2,f16c"))) AIAH_API void
matvec_q4_0_4x8_range_avx2(const uint8_t *base, size_t row_bytes,
                           unsigned r_start, unsigned r_end, unsigned width,
                           const Q8_0_4x8Blk *x4x8, const float *s_arr,
                           const int32_t *xs_arr, float *dst) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  unsigned nb = width >> 5;
  size_t tile_bytes = row_bytes * 4u;
  unsigned r = r_start;
  // 8-row x 2-block (64-elem) unrolled AVX2 microkernel: packed 256-bit pair
  // reduction + single 8-wide vcvtph2ps + cross-tile tail prefetch for short
  // nb=32/64 rows, <= 10/16 YMM -> 0 vector spills, 0 FMAs (strict 0-ULP).
  for (; r + 7u < r_end; r += 8u) {
    const Q4_0_4x8Blk *blks0 =
        (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *blks1 =
        (const Q4_0_4x8Blk *)(base + (size_t)((r >> 2) + 1u) * tile_bytes);
    const Q4_0_4x8Blk *next_blks0 =
        (r + 15u < r_end)
            ? (const Q4_0_4x8Blk *)(base + (size_t)((r >> 2) + 2u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    const Q4_0_4x8Blk *next_blks1 =
        (r + 15u < r_end)
            ? (const Q4_0_4x8Blk *)(base + (size_t)((r >> 2) + 3u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    __m256 totals8 = _mm256_setzero_ps();
    unsigned bi = 0u;
    for (; bi + 1u < nb; bi += 2u) {
      if (bi + 5u < nb) {
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks0[bi + 5u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 5u] + 64, 0, 2);
      } else if (next_blks0 && bi + 4u >= nb && bi + 5u - nb < nb) {
        unsigned nbi = bi + 4u - nb;
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi + 1u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi + 1u] + 64, 0, 2);
      }
      Q4_0_4X8_AVX2_8ROW_1BLK(blks0[bi + 0u], blks1[bi + 0u], x4x8[bi + 0u],
                              s_arr[bi + 0u], xs_arr[bi + 0u], totals8);
      Q4_0_4X8_AVX2_8ROW_1BLK(blks0[bi + 1u], blks1[bi + 1u], x4x8[bi + 1u],
                              s_arr[bi + 1u], xs_arr[bi + 1u], totals8);
    }
    if (bi < nb) {
      if (next_blks0) {
        __builtin_prefetch((const uint8_t *)&next_blks0[0], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[0] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[0], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[0] + 64, 0, 2);
      }
      Q4_0_4X8_AVX2_8ROW_1BLK(blks0[bi], blks1[bi], x4x8[bi], s_arr[bi],
                              xs_arr[bi], totals8);
    }
    __m128 lo = _mm256_castps256_ps128(totals8);
    __m128 hi = _mm256_extractf128_ps(totals8, 1);
    _mm_storeu_ps(dst + (r - r_start), _mm_movelh_ps(lo, hi));
    _mm_storeu_ps(dst + (r - r_start) + 4u, _mm_movehl_ps(hi, lo));
  }
  for (; r + 3u < r_end; r += 4u) {
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
    __m128 totals = _mm_setzero_ps();
    unsigned bi = 0u;
    for (; bi + 1u < nb; bi += 2u) {
      if (bi + 5u < nb) {
        __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks[bi + 5u] + 64, 0, 2);
      }
      Q4_0_4X8_AVX2_4ROW_1BLK(blks[bi + 0u], x4x8[bi + 0u], s_arr[bi + 0u],
                              xs_arr[bi + 0u], totals);
      Q4_0_4X8_AVX2_4ROW_1BLK(blks[bi + 1u], x4x8[bi + 1u], s_arr[bi + 1u],
                              xs_arr[bi + 1u], totals);
    }
    if (bi < nb) {
      Q4_0_4X8_AVX2_4ROW_1BLK(blks[bi], x4x8[bi], s_arr[bi], xs_arr[bi],
                              totals);
    }
    _mm_storeu_ps(dst + (r - r_start), totals);
  }
}

// Fused 8-row (4 Gate + 4 Up) AVX2 Q4_0_4X8 dual-matrix range kernel: shares
// pre-packed L1d x4x8 loads across Gate & Up, uses single 256-bit pair-reduce
// + single 8-wide vcvtph2ps, and prefetches across strip boundaries up to
// r_limit (0 YMM spills, 0 FMAs, strict 0-ULP).
__attribute__((target("avx2,f16c"))) AIAH_API void
matvec_q4_0_4x8_dual_range_avx2(const uint8_t *base0, const uint8_t *base1,
                                size_t row_bytes, unsigned r_start,
                                unsigned r_end, unsigned r_limit,
                                unsigned width, const Q8_0_4x8Blk *x4x8,
                                const float *s_arr, const int32_t *xs_arr,
                                float *dst0, float *dst1) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  unsigned nb = width >> 5;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = r_start; r + 3u < r_end; r += 4u) {
    const Q4_0_4x8Blk *blks0 =
        (const Q4_0_4x8Blk *)(base0 + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *blks1 =
        (const Q4_0_4x8Blk *)(base1 + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *next_blks0 =
        (r + 7u < r_limit)
            ? (const Q4_0_4x8Blk *)(base0 +
                                    (size_t)((r >> 2) + 1u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    const Q4_0_4x8Blk *next_blks1 =
        (r + 7u < r_limit)
            ? (const Q4_0_4x8Blk *)(base1 +
                                    (size_t)((r >> 2) + 1u) * tile_bytes)
            : (const Q4_0_4x8Blk *)0;
    __m256 totals8 = _mm256_setzero_ps();
    unsigned bi = 0u;
    for (; bi + 1u < nb; bi += 2u) {
      if (bi + 5u < nb) {
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks0[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks0[bi + 5u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u], 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 4u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&blks1[bi + 5u] + 64, 0, 2);
      } else if (next_blks0 && bi + 4u >= nb && bi + 5u - nb < nb) {
        unsigned nbi = bi + 4u - nb;
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[nbi + 1u] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[nbi + 1u] + 64, 0, 2);
      }
      Q4_0_4X8_AVX2_8ROW_1BLK(blks0[bi + 0u], blks1[bi + 0u], x4x8[bi + 0u],
                              s_arr[bi + 0u], xs_arr[bi + 0u], totals8);
      Q4_0_4X8_AVX2_8ROW_1BLK(blks0[bi + 1u], blks1[bi + 1u], x4x8[bi + 1u],
                              s_arr[bi + 1u], xs_arr[bi + 1u], totals8);
    }
    if (bi < nb) {
      if (next_blks0) {
        __builtin_prefetch((const uint8_t *)&next_blks0[0], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks0[0] + 64, 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[0], 0, 2);
        __builtin_prefetch((const uint8_t *)&next_blks1[0] + 64, 0, 2);
      }
      Q4_0_4X8_AVX2_8ROW_1BLK(blks0[bi], blks1[bi], x4x8[bi], s_arr[bi],
                              xs_arr[bi], totals8);
    }
    __m128 lo = _mm256_castps256_ps128(totals8);
    __m128 hi = _mm256_extractf128_ps(totals8, 1);
    _mm_storeu_ps(dst0 + (r - r_start), _mm_movelh_ps(lo, hi));
    _mm_storeu_ps(dst1 + (r - r_start), _mm_movehl_ps(hi, lo));
  }
}
#undef Q4_0_4X8_AVX2_8ROW_1BLK
#undef Q4_0_4X8_AVX2_4ROW_1BLK

#if AIAH_ENABLE_BATCH_PREFILL
#define Q4_0_4X8_AVX2_ACC_TOK_PACKED(x4x8_p_, s_p_, xs_p_, tot_reg_)           \
  do {                                                                         \
    __m128i s4_ = _mm_sub_epi32(                                               \
        q4_0_4x8_1blk_s4_packed_avx2(lo_a, hi_a, lo_b, hi_b, &(x4x8_p_)[bi],   \
                                     ones),                                    \
        _mm_set1_epi32((xs_p_)[bi] >> 4));                                     \
    __m128 sc_ = _mm_mul_ps(d4, _mm_set1_ps((s_p_)[bi]));                      \
    (tot_reg_) =                                                               \
        _mm_add_ps((tot_reg_), _mm_mul_ps(sc_, _mm_cvtepi32_ps(s4_)));         \
  } while (0)

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_4x8_4rows_batch_avx2(const Q4_0_4x8Blk *blks, unsigned width,
                              unsigned batch_n, float *out, unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  unsigned nb = width >> 5;
  // Tile arbitrary batch_n in specialized 4/3/2/1-token register stripes:
  // zero runtime branches inside the bi loop -> 0 XMM/YMM spills, 0 FMAs.
  for (unsigned t0 = 0u; t0 < batch_n; t0 += 4u) {
    unsigned tn = batch_n - t0;
    if (tn > 4u)
      tn = 4u;
    if (tn == 4u) {
      __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
      __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 0u],
                                     act_q8_0_scale_batch[t0 + 0u],
                                     act_q8_0_xsum_batch[t0 + 0u], tot0);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 1u],
                                     act_q8_0_scale_batch[t0 + 1u],
                                     act_q8_0_xsum_batch[t0 + 1u], tot1);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 2u],
                                     act_q8_0_scale_batch[t0 + 2u],
                                     act_q8_0_xsum_batch[t0 + 2u], tot2);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 3u],
                                     act_q8_0_scale_batch[t0 + 3u],
                                     act_q8_0_xsum_batch[t0 + 3u], tot3);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
      _mm_storeu_ps(out + (size_t)(t0 + 3u) * stride, tot3);
    } else if (tn == 3u) {
      __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
      __m128 tot2 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 0u],
                                     act_q8_0_scale_batch[t0 + 0u],
                                     act_q8_0_xsum_batch[t0 + 0u], tot0);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 1u],
                                     act_q8_0_scale_batch[t0 + 1u],
                                     act_q8_0_xsum_batch[t0 + 1u], tot1);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 2u],
                                     act_q8_0_scale_batch[t0 + 2u],
                                     act_q8_0_xsum_batch[t0 + 2u], tot2);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
    } else if (tn == 2u) {
      __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 0u],
                                     act_q8_0_scale_batch[t0 + 0u],
                                     act_q8_0_xsum_batch[t0 + 0u], tot0);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 1u],
                                     act_q8_0_scale_batch[t0 + 1u],
                                     act_q8_0_xsum_batch[t0 + 1u], tot1);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
    } else {
      __m128 tot0 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(act_q8_0_4x8_batch[t0 + 0u],
                                     act_q8_0_scale_batch[t0 + 0u],
                                     act_q8_0_xsum_batch[t0 + 0u], tot0);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
    }
  }
}

__attribute__((target("avx2,f16c"))) AIAH_API void
dot_q4_0_4x8_4rows_batch_ptrs_avx2(const Q4_0_4x8Blk *blks, unsigned width,
                                   unsigned batch_n,
                                   const Q8_0_4x8Blk *const *x4x8_ptrs,
                                   const float *const *s_ptrs,
                                   const int32_t *const *xs_ptrs, float *out,
                                   unsigned stride) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  const __m256i ones = _mm256_set1_epi16(1);
  unsigned nb = width >> 5;
  for (unsigned t0 = 0u; t0 < batch_n; t0 += 4u) {
    unsigned tn = batch_n - t0;
    if (tn > 4u)
      tn = 4u;
    const Q8_0_4x8Blk *xp0 = x4x8_ptrs[t0 + 0u];
    const float *sp0 = s_ptrs[t0 + 0u];
    const int32_t *xsp0 = xs_ptrs[t0 + 0u];
    if (tn == 4u) {
      const Q8_0_4x8Blk *xp1 = x4x8_ptrs[t0 + 1u];
      const float *sp1 = s_ptrs[t0 + 1u];
      const int32_t *xsp1 = xs_ptrs[t0 + 1u];
      const Q8_0_4x8Blk *xp2 = x4x8_ptrs[t0 + 2u];
      const float *sp2 = s_ptrs[t0 + 2u];
      const int32_t *xsp2 = xs_ptrs[t0 + 2u];
      const Q8_0_4x8Blk *xp3 = x4x8_ptrs[t0 + 3u];
      const float *sp3 = s_ptrs[t0 + 3u];
      const int32_t *xsp3 = xs_ptrs[t0 + 3u];
      __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
      __m128 tot2 = _mm_setzero_ps(), tot3 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp0, sp0, xsp0, tot0);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp1, sp1, xsp1, tot1);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp2, sp2, xsp2, tot2);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp3, sp3, xsp3, tot3);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
      _mm_storeu_ps(out + (size_t)(t0 + 3u) * stride, tot3);
    } else if (tn == 3u) {
      const Q8_0_4x8Blk *xp1 = x4x8_ptrs[t0 + 1u];
      const float *sp1 = s_ptrs[t0 + 1u];
      const int32_t *xsp1 = xs_ptrs[t0 + 1u];
      const Q8_0_4x8Blk *xp2 = x4x8_ptrs[t0 + 2u];
      const float *sp2 = s_ptrs[t0 + 2u];
      const int32_t *xsp2 = xs_ptrs[t0 + 2u];
      __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
      __m128 tot2 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp0, sp0, xsp0, tot0);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp1, sp1, xsp1, tot1);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp2, sp2, xsp2, tot2);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
      _mm_storeu_ps(out + (size_t)(t0 + 2u) * stride, tot2);
    } else if (tn == 2u) {
      const Q8_0_4x8Blk *xp1 = x4x8_ptrs[t0 + 1u];
      const float *sp1 = s_ptrs[t0 + 1u];
      const int32_t *xsp1 = xs_ptrs[t0 + 1u];
      __m128 tot0 = _mm_setzero_ps(), tot1 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp0, sp0, xsp0, tot0);
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp1, sp1, xsp1, tot1);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
      _mm_storeu_ps(out + (size_t)(t0 + 1u) * stride, tot1);
    } else {
      __m128 tot0 = _mm_setzero_ps();
      for (unsigned bi = 0u; bi < nb; bi++) {
        if (bi + 4u < nb) {
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u], 0, 2);
          __builtin_prefetch((const uint8_t *)&blks[bi + 4u] + 64, 0, 2);
        }
        const Q4_0_4x8Blk *blk = &blks[bi];
        __m256i qa = _mm256_loadu_si256((const __m256i *)(blk->qs + 0u));
        __m256i qb = _mm256_loadu_si256((const __m256i *)(blk->qs + 32u));
        __m256i lo_a = _mm256_and_si256(qa, mask0f);
        __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), mask0f);
        __m256i lo_b = _mm256_and_si256(qb, mask0f);
        __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask0f);
        __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        Q4_0_4X8_AVX2_ACC_TOK_PACKED(xp0, sp0, xsp0, tot0);
      }
      _mm_storeu_ps(out + (size_t)(t0 + 0u) * stride, tot0);
    }
  }
}
#undef Q4_0_4X8_AVX2_ACC_TOK_PACKED
#endif
#else
extern float dot_q4_0_avx2_at(const uint8_t *p, const int8_t *x_arr,
                              const float *s_arr, const int32_t *xs_arr,
                              unsigned width);
extern float dot_q4_0_avx2(const uint8_t *p, unsigned width);
extern void dot_q4_0_4rows_avx2_at(const uint8_t *p0, const uint8_t *p1,
                                   const uint8_t *p2, const uint8_t *p3,
                                   const int8_t *x_arr, const float *s_arr,
                                   const int32_t *xs_arr, unsigned width,
                                   float *o0, float *o1, float *o2, float *o3);
extern void dot_q4_0_4rows_avx2(const uint8_t *p0, const uint8_t *p1,
                                const uint8_t *p2, const uint8_t *p3,
                                unsigned width, float *o0, float *o1,
                                float *o2, float *o3);
extern void matvec_q4_0_range_avx2(const uint8_t *base, size_t row_bytes,
                                   unsigned r_start, unsigned r_end,
                                   unsigned width, const int8_t *x_arr,
                                   const float *s_arr, const int32_t *xs_arr,
                                   float *out);
extern void dot_q4_0_4x8_4rows_avx2_at(const Q4_0_4x8Blk *blks,
                                       const Q8_0_4x8Blk *x4x8,
                                       const float *s_arr,
                                       const int32_t *xs_arr, unsigned width,
                                       float *o0, float *o1, float *o2,
                                       float *o3);
extern void matvec_q4_0_4x8_range_avx2(const uint8_t *base, size_t row_bytes,
                                       unsigned r_start, unsigned r_end,
                                       unsigned width, const Q8_0_4x8Blk *x4x8,
                                       const float *s_arr,
                                       const int32_t *xs_arr, float *dst);
extern void matvec_q4_0_4x8_dual_range_avx2(
    const uint8_t *base0, const uint8_t *base1, size_t row_bytes,
    unsigned r_start, unsigned r_end, unsigned r_limit, unsigned width,
    const Q8_0_4x8Blk *x4x8, const float *s_arr, const int32_t *xs_arr,
    float *dst0, float *dst1);
#if AIAH_ENABLE_BATCH_PREFILL
extern void dot_q4_0_batch_avx2(const uint8_t *p, unsigned width,
                                unsigned batch_n, float *vals);
extern void dot_q4_0_2rows_batch_avx2(const uint8_t *p0, size_t row_bytes,
                                      unsigned width, unsigned batch_n,
                                      float *out, unsigned stride);
extern void dot_q4_0_4rows_batch_avx2(const uint8_t *p0, size_t row_bytes,
                                      unsigned width, unsigned batch_n,
                                      float *out, unsigned stride);
extern void dot_q4_0_4x8_4rows_batch_avx2(const Q4_0_4x8Blk *blks,
                                          unsigned width, unsigned batch_n,
                                          float *out, unsigned stride);
extern void dot_q4_0_4x8_4rows_batch_ptrs_avx2(
    const Q4_0_4x8Blk *blks, unsigned width, unsigned batch_n,
    const Q8_0_4x8Blk *const *x4x8_ptrs, const float *const *s_ptrs,
    const int32_t *const *xs_ptrs, float *out, unsigned stride);
#endif
#endif // AIAH_DEF_AVX2
#endif // !AIAH_HOST_TEST

static inline float dot_q4_0_at(const uint8_t *p, const int8_t *x_arr,
                                const float *s_arr, const int32_t *xs_arr,
                                unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q4_0_avx512_vnni_at(p, x_arr, s_arr, xs_arr, width);
  if (use_avx2 && use_f16c)
    return dot_q4_0_avx2_at(p, x_arr, s_arr, xs_arr, width);
#endif
  (void)xs_arr;
  return dot_q4_0_scalar_at(p, x_arr, s_arr, width);
}

static inline void dot_q4_0_4rows_at(const uint8_t *p0, const uint8_t *p1,
                                     const uint8_t *p2, const uint8_t *p3,
                                     const int8_t *x_arr, const float *s_arr,
                                     const int32_t *xs_arr, unsigned width,
                                     float *o0, float *o1, float *o2,
                                     float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_0_4rows_avx512_vnni_at(p0, p1, p2, p3, x_arr, s_arr, xs_arr, width,
                                  o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_f16c) {
    dot_q4_0_4rows_avx2_at(p0, p1, p2, p3, x_arr, s_arr, xs_arr, width, o0, o1,
                           o2, o3);
    return;
  }
#endif
  (void)xs_arr;
  *o0 = dot_q4_0_scalar_at(p0, x_arr, s_arr, width);
  *o1 = dot_q4_0_scalar_at(p1, x_arr, s_arr, width);
  *o2 = dot_q4_0_scalar_at(p2, x_arr, s_arr, width);
  *o3 = dot_q4_0_scalar_at(p3, x_arr, s_arr, width);
}

static inline float dot_q4_0(const uint8_t *p, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_q4_0_avx512_vnni(p, width);
  if (use_avx2 && use_f16c)
    return dot_q4_0_avx2(p, width);
#endif
  return dot_q4_0_scalar(p, width);
}

static inline void dot_q4_0_4rows(const uint8_t *p0, const uint8_t *p1,
                                  const uint8_t *p2, const uint8_t *p3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_0_4rows_avx512_vnni(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
  if (use_avx2 && use_f16c) {
    dot_q4_0_4rows_avx2(p0, p1, p2, p3, width, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_q4_0_scalar(p0, width);
  *o1 = dot_q4_0_scalar(p1, width);
  *o2 = dot_q4_0_scalar(p2, width);
  *o3 = dot_q4_0_scalar(p3, width);
}

static inline void matvec_q4_0_range_at(const uint8_t *base, size_t row_bytes,
                                        unsigned r_start, unsigned r_end,
                                        unsigned width, const int8_t *x_arr,
                                        const float *s_arr,
                                        const int32_t *xs_arr, float *out) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_q4_0_range_avx512_vnni(base, row_bytes, r_start, r_end, width, x_arr,
                                  s_arr, xs_arr, out);
    return;
  }
  if (use_avx2 && use_f16c) {
    matvec_q4_0_range_avx2(base, row_bytes, r_start, r_end, width, x_arr, s_arr,
                           xs_arr, out);
    return;
  }
#endif
  (void)xs_arr;
  for (unsigned r = r_start; r < r_end; r++)
    out[r] = dot_q4_0_scalar_at(base + (size_t)r * row_bytes, x_arr, s_arr,
                                width);
}

static inline void dot_q4_0_4x8_4rows_at(const Q4_0_4x8Blk *blks,
                                         const int8_t *x_arr,
                                         const Q8_0_4x8Blk *x4x8,
                                         const float *s_arr,
                                         const int32_t *xs_arr, unsigned width,
                                         float *o0, float *o1, float *o2,
                                         float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_0_4x8_4rows_avx512_vnni_at(blks, x4x8, s_arr, xs_arr, width, o0, o1,
                                      o2, o3);
    return;
  }
  if (use_avx2 && use_f16c) {
    dot_q4_0_4x8_4rows_avx2_at(blks, x4x8, s_arr, xs_arr, width, o0, o1, o2,
                               o3);
    return;
  }
#endif
  (void)x4x8;
  (void)xs_arr;
  dot_q4_0_4x8_4rows_scalar_at(blks, x_arr, s_arr, width, o0, o1, o2, o3);
}

static inline void dot_q4_0_4x8_4rows(const Q4_0_4x8Blk *blks, unsigned width,
                                      float *o0, float *o1, float *o2,
                                      float *o3) {
  dot_q4_0_4x8_4rows_at(blks, act_q8_0, act_q8_0_4x8, act_q8_0_scale,
                        act_q8_0_xsum, width, o0, o1, o2, o3);
}

// Computes Q4_0_4X8 rows [r_start, r_end) into dst[0 .. r_end - r_start - 1]
// using the 8-row unrolled pre-packed L1d microkernel (safe for both output
// slices out + r_start and small L1d stack strip buffers).
static inline void matvec_q4_0_4x8_range_packed_dst(
    const uint8_t *base, size_t row_bytes, unsigned r_start, unsigned r_end,
    unsigned width, const int8_t *x_arr, const Q8_0_4x8Blk *x4x8,
    const float *s_arr, const int32_t *xs_arr, float *dst) {
  size_t tile_bytes = row_bytes * 4u;
  unsigned r = r_start;
  while (r < r_end && (r & 3u) != 0u) {
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
    dst[r - r_start] =
        dot_q4_0_4x8_1row_scalar_at(blks, r & 3u, x_arr, s_arr, width);
    r++;
  }
  unsigned aligned_end = r + ((r_end - r) & ~3u);
  if (aligned_end > r) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      matvec_q4_0_4x8_range_avx512_vnni(base, row_bytes, r, aligned_end, width,
                                        x4x8, s_arr, xs_arr,
                                        dst + (r - r_start));
    } else if (use_avx2 && use_f16c) {
      matvec_q4_0_4x8_range_avx2(base, row_bytes, r, aligned_end, width, x4x8,
                                 s_arr, xs_arr, dst + (r - r_start));
    } else
#endif
    {
      (void)x4x8;
      (void)xs_arr;
      for (unsigned rr = r; rr < aligned_end; rr += 4u) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(rr >> 2) * tile_bytes);
        unsigned o = rr - r_start;
        dot_q4_0_4x8_4rows_scalar_at(blks, x_arr, s_arr, width, &dst[o],
                                     &dst[o + 1u], &dst[o + 2u], &dst[o + 3u]);
      }
    }
    r = aligned_end;
  }
  for (; r < r_end; r++) {
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
    dst[r - r_start] =
        dot_q4_0_4x8_1row_scalar_at(blks, r & 3u, x_arr, s_arr, width);
  }
}

static inline void matvec_q4_0_4x8_dual_range_packed_dst(
    const uint8_t *base0, const uint8_t *base1, size_t row_bytes,
    unsigned r_start, unsigned r_end, unsigned r_limit, unsigned width,
    const int8_t *x_arr, const Q8_0_4x8Blk *x4x8, const float *s_arr,
    const int32_t *xs_arr, float *dst0, float *dst1) {
  size_t tile_bytes = row_bytes * 4u;
  unsigned r = r_start;
  while (r < r_end && (r & 3u) != 0u) {
    const Q4_0_4x8Blk *blks0 =
        (const Q4_0_4x8Blk *)(base0 + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *blks1 =
        (const Q4_0_4x8Blk *)(base1 + (size_t)(r >> 2) * tile_bytes);
    dst0[r - r_start] =
        dot_q4_0_4x8_1row_scalar_at(blks0, r & 3u, x_arr, s_arr, width);
    dst1[r - r_start] =
        dot_q4_0_4x8_1row_scalar_at(blks1, r & 3u, x_arr, s_arr, width);
    r++;
  }
  unsigned aligned_end = r + ((r_end - r) & ~3u);
  if (aligned_end > r) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      matvec_q4_0_4x8_dual_range_avx512_vnni(
          base0, base1, row_bytes, r, aligned_end, r_limit, width, x4x8, s_arr,
          xs_arr, dst0 + (r - r_start), dst1 + (r - r_start));
    } else if (use_avx2 && use_f16c) {
      matvec_q4_0_4x8_dual_range_avx2(base0, base1, row_bytes, r, aligned_end,
                                      r_limit, width, x4x8, s_arr, xs_arr,
                                      dst0 + (r - r_start),
                                      dst1 + (r - r_start));
    } else
#endif
    {
      (void)r_limit;
      (void)x4x8;
      (void)xs_arr;
      for (unsigned rr = r; rr < aligned_end; rr += 4u) {
        const Q4_0_4x8Blk *blks0 =
            (const Q4_0_4x8Blk *)(base0 + (size_t)(rr >> 2) * tile_bytes);
        const Q4_0_4x8Blk *blks1 =
            (const Q4_0_4x8Blk *)(base1 + (size_t)(rr >> 2) * tile_bytes);
        unsigned o = rr - r_start;
        dot_q4_0_4x8_4rows_scalar_at(blks0, x_arr, s_arr, width, &dst0[o],
                                     &dst0[o + 1u], &dst0[o + 2u],
                                     &dst0[o + 3u]);
        dot_q4_0_4x8_4rows_scalar_at(blks1, x_arr, s_arr, width, &dst1[o],
                                     &dst1[o + 1u], &dst1[o + 2u],
                                     &dst1[o + 3u]);
      }
    }
    r = aligned_end;
  }
  for (; r < r_end; r++) {
    const Q4_0_4x8Blk *blks0 =
        (const Q4_0_4x8Blk *)(base0 + (size_t)(r >> 2) * tile_bytes);
    const Q4_0_4x8Blk *blks1 =
        (const Q4_0_4x8Blk *)(base1 + (size_t)(r >> 2) * tile_bytes);
    dst0[r - r_start] =
        dot_q4_0_4x8_1row_scalar_at(blks0, r & 3u, x_arr, s_arr, width);
    dst1[r - r_start] =
        dot_q4_0_4x8_1row_scalar_at(blks1, r & 3u, x_arr, s_arr, width);
  }
}

static inline void matvec_q4_0_4x8_range_at(const uint8_t *base,
                                            size_t row_bytes, unsigned r_start,
                                            unsigned r_end, unsigned width,
                                            const int8_t *x_arr,
                                            const Q8_0_4x8Blk *x4x8,
                                            const float *s_arr,
                                            const int32_t *xs_arr, float *out) {
  matvec_q4_0_4x8_range_packed_dst(base, row_bytes, r_start, r_end, width,
                                   x_arr, x4x8, s_arr, xs_arr, out + r_start);
}

#if AIAH_ENABLE_BATCH_PREFILL
static inline void dot_q4_0_4x8_4rows_batch(const Q4_0_4x8Blk *blks,
                                            unsigned width, unsigned batch_n,
                                            float *out, unsigned stride) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_0_4x8_4rows_batch_avx512_vnni(blks, width, batch_n, out, stride);
    return;
  }
  if (use_avx2 && use_f16c) {
    dot_q4_0_4x8_4rows_batch_avx2(blks, width, batch_n, out, stride);
    return;
  }
#endif
  dot_q4_0_4x8_4rows_batch_scalar(blks, width, batch_n, out, stride);
}

static inline void dot_q4_0_4x8_4rows_batch_ptrs(
    const Q4_0_4x8Blk *blks, unsigned width, unsigned batch_n,
    const int8_t *const *x_ptrs, const Q8_0_4x8Blk *const *x4x8_ptrs,
    const float *const *s_ptrs, const int32_t *const *xs_ptrs, float *out,
    unsigned stride) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_q4_0_4x8_4rows_batch_ptrs_avx512_vnni(blks, width, batch_n, x4x8_ptrs,
                                              s_ptrs, xs_ptrs, out, stride);
    return;
  }
  if (use_avx2 && use_f16c) {
    dot_q4_0_4x8_4rows_batch_ptrs_avx2(blks, width, batch_n, x4x8_ptrs, s_ptrs,
                                       xs_ptrs, out, stride);
    return;
  }
#endif
  (void)x4x8_ptrs;
  (void)xs_ptrs;
  for (unsigned t = 0u; t < batch_n; t++) {
    float *dst = out + (size_t)t * stride;
    dot_q4_0_4x8_4rows_scalar_at(blks, x_ptrs[t], s_ptrs[t], width, &dst[0],
                                 &dst[1], &dst[2], &dst[3]);
  }
}
#endif
#endif // AIAH_ENABLE_Q4_0

// ---------------------------------------------------------------------------
// BF16 (2 bytes/weight, zero-extend u16 -> u32 << 16, exact 16-lane tree)
// Compiled ONLY when AIAH_ENABLE_BF16 == 1 (0 bytes in Qwen3.5 / MoE ELF).
// ---------------------------------------------------------------------------
#if AIAH_ENABLE_BF16
static float dot_bf16_scalar_at(const uint16_t *w, const float *x,
                                unsigned width) {
  float acc[16];
  for (unsigned k = 0u; k < 16u; k++)
    acc[k] = 0.0f;
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    for (unsigned k = 0u; k < 16u; k++) {
      float wf = as_float((uint32_t)w[i + k] << 16);
      acc[k] = acc[k] + x[i + k] * wf;
    }
  }
  // Exact 16 -> 8 -> 4 -> 2 -> 1 tree matching hsum16_ps & hsum16_avx2_ps.
  float y[8];
  for (unsigned k = 0u; k < 8u; k++)
    y[k] = acc[k] + acc[k + 8u];
  float q[4];
  for (unsigned k = 0u; k < 4u; k++)
    q[k] = y[k] + y[k + 4u];
  float p0 = q[0] + q[2];
  float p1 = q[1] + q[3];
  float sum = p0 + p1;
  for (; i < width; i++)
    sum = sum + x[i] * as_float((uint32_t)w[i] << 16);
  return sum;
}

static inline float dot_bf16_scalar(const uint16_t *w, unsigned width) {
  return dot_bf16_scalar_at(w, act_bf16_in, width);
}

#if AIAH_ENABLE_BATCH_PREFILL
static void dot_bf16_batch_scalar(const uint16_t *w, unsigned width,
                                  unsigned batch_n, float *vals) {
  for (unsigned t = 0u; t < batch_n; t++)
    vals[t] = dot_bf16_scalar_at(
        w, act_bf16_batch_ptr + (size_t)t * act_bf16_batch_stride, width);
}
#endif

#ifndef AIAH_HOST_TEST
#if AIAH_DEF_AVX512
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl"))) static inline __m512
bf16_load16_avx512(const uint16_t *w) {
  __m256i w16 = _mm256_loadu_si256((const __m256i *)w);
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(w16), 16));
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) AIAH_API float
dot_bf16_avx512_at(const uint16_t *w, const float *x, unsigned width) {
  __m512 acc = _mm512_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    __m512 wf = bf16_load16_avx512(w + i);
    acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(x + i), wf));
  }
  float sum = hsum16_ps(acc);
  for (; i < width; i++)
    sum = sum + x[i] * as_float((uint32_t)w[i] << 16);
  return sum;
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) AIAH_API float
dot_bf16_avx512(const uint16_t *w, unsigned width) {
  return dot_bf16_avx512_at(w, act_bf16_in, width);
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) AIAH_API void
dot_bf16_4rows_avx512_at(const uint16_t *w0, const uint16_t *w1,
                         const uint16_t *w2, const uint16_t *w3, const float *x,
                         unsigned width, float *o0, float *o1, float *o2,
                         float *o3) {
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps();
  __m512 a3 = _mm512_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    __m512 xv = _mm512_loadu_ps(x + i);
    a0 = _mm512_add_ps(a0, _mm512_mul_ps(xv, bf16_load16_avx512(w0 + i)));
    a1 = _mm512_add_ps(a1, _mm512_mul_ps(xv, bf16_load16_avx512(w1 + i)));
    a2 = _mm512_add_ps(a2, _mm512_mul_ps(xv, bf16_load16_avx512(w2 + i)));
    a3 = _mm512_add_ps(a3, _mm512_mul_ps(xv, bf16_load16_avx512(w3 + i)));
  }
  float s0 = hsum16_ps(a0);
  float s1 = hsum16_ps(a1);
  float s2 = hsum16_ps(a2);
  float s3 = hsum16_ps(a3);
  for (; i < width; i++) {
    float xv = x[i];
    s0 = s0 + xv * as_float((uint32_t)w0[i] << 16);
    s1 = s1 + xv * as_float((uint32_t)w1[i] << 16);
    s2 = s2 + xv * as_float((uint32_t)w2[i] << 16);
    s3 = s3 + xv * as_float((uint32_t)w3[i] << 16);
  }
  *o0 = s0;
  *o1 = s1;
  *o2 = s2;
  *o3 = s3;
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) AIAH_API void
dot_bf16_4rows_avx512(const uint16_t *w0, const uint16_t *w1,
                      const uint16_t *w2, const uint16_t *w3, unsigned width,
                      float *o0, float *o1, float *o2, float *o3) {
  dot_bf16_4rows_avx512_at(w0, w1, w2, w3, act_bf16_in, width, o0, o1, o2, o3);
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx512f,avx512bw,avx512vl"))) AIAH_API void
dot_bf16_batch_avx512(const uint16_t *w, unsigned width, unsigned batch_n,
                      float *vals) {
  const float *xb = act_bf16_batch_ptr;
  unsigned xs = act_bf16_batch_stride;
  unsigned t = 0u;
  for (; t + 7u < batch_n; t += 8u) {
    const float *x0 = xb + (size_t)(t + 0u) * xs;
    const float *x1 = xb + (size_t)(t + 1u) * xs;
    const float *x2 = xb + (size_t)(t + 2u) * xs;
    const float *x3 = xb + (size_t)(t + 3u) * xs;
    const float *x4 = xb + (size_t)(t + 4u) * xs;
    const float *x5 = xb + (size_t)(t + 5u) * xs;
    const float *x6 = xb + (size_t)(t + 6u) * xs;
    const float *x7 = xb + (size_t)(t + 7u) * xs;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
    __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    unsigned i = 0u;
    for (; i + 16u <= width; i += 16u) {
      __m512 wf = bf16_load16_avx512(w + i);
      a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_loadu_ps(x0 + i), wf));
      a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_loadu_ps(x1 + i), wf));
      a2 = _mm512_add_ps(a2, _mm512_mul_ps(_mm512_loadu_ps(x2 + i), wf));
      a3 = _mm512_add_ps(a3, _mm512_mul_ps(_mm512_loadu_ps(x3 + i), wf));
      a4 = _mm512_add_ps(a4, _mm512_mul_ps(_mm512_loadu_ps(x4 + i), wf));
      a5 = _mm512_add_ps(a5, _mm512_mul_ps(_mm512_loadu_ps(x5 + i), wf));
      a6 = _mm512_add_ps(a6, _mm512_mul_ps(_mm512_loadu_ps(x6 + i), wf));
      a7 = _mm512_add_ps(a7, _mm512_mul_ps(_mm512_loadu_ps(x7 + i), wf));
    }
    float s[8] = {hsum16_ps(a0), hsum16_ps(a1), hsum16_ps(a2), hsum16_ps(a3),
                  hsum16_ps(a4), hsum16_ps(a5), hsum16_ps(a6), hsum16_ps(a7)};
    for (; i < width; i++) {
      float wf = as_float((uint32_t)w[i] << 16);
      s[0] = s[0] + x0[i] * wf;
      s[1] = s[1] + x1[i] * wf;
      s[2] = s[2] + x2[i] * wf;
      s[3] = s[3] + x3[i] * wf;
      s[4] = s[4] + x4[i] * wf;
      s[5] = s[5] + x5[i] * wf;
      s[6] = s[6] + x6[i] * wf;
      s[7] = s[7] + x7[i] * wf;
    }
    for (unsigned k = 0u; k < 8u; k++)
      vals[t + k] = s[k];
  }
  for (; t + 3u < batch_n; t += 4u) {
    const float *x0 = xb + (size_t)(t + 0u) * xs;
    const float *x1 = xb + (size_t)(t + 1u) * xs;
    const float *x2 = xb + (size_t)(t + 2u) * xs;
    const float *x3 = xb + (size_t)(t + 3u) * xs;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    unsigned i = 0u;
    for (; i + 16u <= width; i += 16u) {
      __m512 wf = bf16_load16_avx512(w + i);
      a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_loadu_ps(x0 + i), wf));
      a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_loadu_ps(x1 + i), wf));
      a2 = _mm512_add_ps(a2, _mm512_mul_ps(_mm512_loadu_ps(x2 + i), wf));
      a3 = _mm512_add_ps(a3, _mm512_mul_ps(_mm512_loadu_ps(x3 + i), wf));
    }
    float s[4] = {hsum16_ps(a0), hsum16_ps(a1), hsum16_ps(a2), hsum16_ps(a3)};
    for (; i < width; i++) {
      float wf = as_float((uint32_t)w[i] << 16);
      s[0] = s[0] + x0[i] * wf;
      s[1] = s[1] + x1[i] * wf;
      s[2] = s[2] + x2[i] * wf;
      s[3] = s[3] + x3[i] * wf;
    }
    for (unsigned k = 0u; k < 4u; k++)
      vals[t + k] = s[k];
  }
  for (; t < batch_n; t++)
    vals[t] = dot_bf16_avx512_at(w, xb + (size_t)t * xs, width);
}

__attribute__((target("avx512f,avx512bw,avx512vl"))) AIAH_API void
dot_bf16_4rows_batch_avx512(const uint16_t *w0, size_t row_u16, unsigned width,
                            unsigned batch_n, float *out, unsigned stride) {
  const uint16_t *w1 = w0 + row_u16;
  const uint16_t *w2 = w1 + row_u16;
  const uint16_t *w3 = w2 + row_u16;
  const float *xb = act_bf16_batch_ptr;
  unsigned xs = act_bf16_batch_stride;
  unsigned t = 0u;
  for (; t + 3u < batch_n; t += 4u) {
    const float *x0 = xb + (size_t)(t + 0u) * xs;
    const float *x1 = xb + (size_t)(t + 1u) * xs;
    const float *x2 = xb + (size_t)(t + 2u) * xs;
    const float *x3 = xb + (size_t)(t + 3u) * xs;
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(),
           a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(),
           a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(),
           a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(),
           a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
    unsigned i = 0u;
    for (; i + 16u <= width; i += 16u) {
      __m512 wf0 = bf16_load16_avx512(w0 + i);
      __m512 wf1 = bf16_load16_avx512(w1 + i);
      __m512 wf2 = bf16_load16_avx512(w2 + i);
      __m512 wf3 = bf16_load16_avx512(w3 + i);
      __m512 xv0 = _mm512_loadu_ps(x0 + i);
      a00 = _mm512_add_ps(a00, _mm512_mul_ps(xv0, wf0));
      a01 = _mm512_add_ps(a01, _mm512_mul_ps(xv0, wf1));
      a02 = _mm512_add_ps(a02, _mm512_mul_ps(xv0, wf2));
      a03 = _mm512_add_ps(a03, _mm512_mul_ps(xv0, wf3));
      __m512 xv1 = _mm512_loadu_ps(x1 + i);
      a10 = _mm512_add_ps(a10, _mm512_mul_ps(xv1, wf0));
      a11 = _mm512_add_ps(a11, _mm512_mul_ps(xv1, wf1));
      a12 = _mm512_add_ps(a12, _mm512_mul_ps(xv1, wf2));
      a13 = _mm512_add_ps(a13, _mm512_mul_ps(xv1, wf3));
      __m512 xv2 = _mm512_loadu_ps(x2 + i);
      a20 = _mm512_add_ps(a20, _mm512_mul_ps(xv2, wf0));
      a21 = _mm512_add_ps(a21, _mm512_mul_ps(xv2, wf1));
      a22 = _mm512_add_ps(a22, _mm512_mul_ps(xv2, wf2));
      a23 = _mm512_add_ps(a23, _mm512_mul_ps(xv2, wf3));
      __m512 xv3 = _mm512_loadu_ps(x3 + i);
      a30 = _mm512_add_ps(a30, _mm512_mul_ps(xv3, wf0));
      a31 = _mm512_add_ps(a31, _mm512_mul_ps(xv3, wf1));
      a32 = _mm512_add_ps(a32, _mm512_mul_ps(xv3, wf2));
      a33 = _mm512_add_ps(a33, _mm512_mul_ps(xv3, wf3));
    }
    float s[4][4] = {
        {hsum16_ps(a00), hsum16_ps(a01), hsum16_ps(a02), hsum16_ps(a03)},
        {hsum16_ps(a10), hsum16_ps(a11), hsum16_ps(a12), hsum16_ps(a13)},
        {hsum16_ps(a20), hsum16_ps(a21), hsum16_ps(a22), hsum16_ps(a23)},
        {hsum16_ps(a30), hsum16_ps(a31), hsum16_ps(a32), hsum16_ps(a33)},
    };
    for (; i < width; i++) {
      float f0 = as_float((uint32_t)w0[i] << 16);
      float f1 = as_float((uint32_t)w1[i] << 16);
      float f2 = as_float((uint32_t)w2[i] << 16);
      float f3 = as_float((uint32_t)w3[i] << 16);
      const float xvals[4] = {x0[i], x1[i], x2[i], x3[i]};
      for (unsigned k = 0u; k < 4u; k++) {
        s[k][0] = s[k][0] + xvals[k] * f0;
        s[k][1] = s[k][1] + xvals[k] * f1;
        s[k][2] = s[k][2] + xvals[k] * f2;
        s[k][3] = s[k][3] + xvals[k] * f3;
      }
    }
    for (unsigned k = 0u; k < 4u; k++) {
      float *dst = out + (size_t)(t + k) * stride;
      dst[0] = s[k][0];
      dst[1] = s[k][1];
      dst[2] = s[k][2];
      dst[3] = s[k][3];
    }
  }
  for (; t < batch_n; t++) {
    float *dst = out + (size_t)t * stride;
    dot_bf16_4rows_avx512_at(w0, w1, w2, w3, xb + (size_t)t * xs, width,
                             &dst[0], &dst[1], &dst[2], &dst[3]);
  }
}
#endif
#endif // AIAH_DEF_AVX512

#if AIAH_DEF_AVX2
__attribute__((always_inline, target("avx2"))) static inline __m256
bf16_load8_avx2(const uint16_t *w) {
  __m128i w16 = _mm_loadu_si128((const __m128i *)w);
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
}

__attribute__((always_inline, target("avx2"))) static inline float
hsum16_avx2_ps(__m256 lo, __m256 hi) {
  __m256 y = _mm256_add_ps(lo, hi);
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

__attribute__((target("avx2"))) AIAH_API float
dot_bf16_avx2_at(const uint16_t *w, const float *x, unsigned width) {
  __m256 acc_lo = _mm256_setzero_ps();
  __m256 acc_hi = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    acc_lo = _mm256_add_ps(
        acc_lo, _mm256_mul_ps(_mm256_loadu_ps(x + i), bf16_load8_avx2(w + i)));
    acc_hi = _mm256_add_ps(
        acc_hi,
        _mm256_mul_ps(_mm256_loadu_ps(x + i + 8u), bf16_load8_avx2(w + i + 8u)));
  }
  float sum = hsum16_avx2_ps(acc_lo, acc_hi);
  for (; i < width; i++)
    sum = sum + x[i] * as_float((uint32_t)w[i] << 16);
  return sum;
}

__attribute__((target("avx2"))) AIAH_API float
dot_bf16_avx2(const uint16_t *w, unsigned width) {
  return dot_bf16_avx2_at(w, act_bf16_in, width);
}

__attribute__((target("avx2"))) AIAH_API void
dot_bf16_4rows_avx2_at(const uint16_t *w0, const uint16_t *w1,
                       const uint16_t *w2, const uint16_t *w3, const float *x,
                       unsigned width, float *o0, float *o1, float *o2,
                       float *o3) {
  __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
  __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
  __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
  __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    __m256 xl = _mm256_loadu_ps(x + i);
    a0_lo = _mm256_add_ps(a0_lo, _mm256_mul_ps(xl, bf16_load8_avx2(w0 + i)));
    a1_lo = _mm256_add_ps(a1_lo, _mm256_mul_ps(xl, bf16_load8_avx2(w1 + i)));
    a2_lo = _mm256_add_ps(a2_lo, _mm256_mul_ps(xl, bf16_load8_avx2(w2 + i)));
    a3_lo = _mm256_add_ps(a3_lo, _mm256_mul_ps(xl, bf16_load8_avx2(w3 + i)));
    __m256 xh = _mm256_loadu_ps(x + i + 8u);
    a0_hi =
        _mm256_add_ps(a0_hi, _mm256_mul_ps(xh, bf16_load8_avx2(w0 + i + 8u)));
    a1_hi =
        _mm256_add_ps(a1_hi, _mm256_mul_ps(xh, bf16_load8_avx2(w1 + i + 8u)));
    a2_hi =
        _mm256_add_ps(a2_hi, _mm256_mul_ps(xh, bf16_load8_avx2(w2 + i + 8u)));
    a3_hi =
        _mm256_add_ps(a3_hi, _mm256_mul_ps(xh, bf16_load8_avx2(w3 + i + 8u)));
  }
  float s0 = hsum16_avx2_ps(a0_lo, a0_hi);
  float s1 = hsum16_avx2_ps(a1_lo, a1_hi);
  float s2 = hsum16_avx2_ps(a2_lo, a2_hi);
  float s3 = hsum16_avx2_ps(a3_lo, a3_hi);
  for (; i < width; i++) {
    float xv = x[i];
    s0 = s0 + xv * as_float((uint32_t)w0[i] << 16);
    s1 = s1 + xv * as_float((uint32_t)w1[i] << 16);
    s2 = s2 + xv * as_float((uint32_t)w2[i] << 16);
    s3 = s3 + xv * as_float((uint32_t)w3[i] << 16);
  }
  *o0 = s0;
  *o1 = s1;
  *o2 = s2;
  *o3 = s3;
}

__attribute__((target("avx2"))) AIAH_API void
dot_bf16_4rows_avx2(const uint16_t *w0, const uint16_t *w1, const uint16_t *w2,
                    const uint16_t *w3, unsigned width, float *o0, float *o1,
                    float *o2, float *o3) {
  dot_bf16_4rows_avx2_at(w0, w1, w2, w3, act_bf16_in, width, o0, o1, o2, o3);
}

#if AIAH_ENABLE_BATCH_PREFILL
__attribute__((target("avx2"))) AIAH_API void
dot_bf16_batch_avx2(const uint16_t *w, unsigned width, unsigned batch_n,
                    float *vals) {
  const float *xb = act_bf16_batch_ptr;
  unsigned xs = act_bf16_batch_stride;
  unsigned t = 0u;
  for (; t + 3u < batch_n; t += 4u) {
    const float *x0 = xb + (size_t)(t + 0u) * xs;
    const float *x1 = xb + (size_t)(t + 1u) * xs;
    const float *x2 = xb + (size_t)(t + 2u) * xs;
    const float *x3 = xb + (size_t)(t + 3u) * xs;
    __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
    __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
    __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
    __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
    unsigned i = 0u;
    for (; i + 16u <= width; i += 16u) {
      __m256 wl = bf16_load8_avx2(w + i);
      a0_lo = _mm256_add_ps(a0_lo, _mm256_mul_ps(_mm256_loadu_ps(x0 + i), wl));
      a1_lo = _mm256_add_ps(a1_lo, _mm256_mul_ps(_mm256_loadu_ps(x1 + i), wl));
      a2_lo = _mm256_add_ps(a2_lo, _mm256_mul_ps(_mm256_loadu_ps(x2 + i), wl));
      a3_lo = _mm256_add_ps(a3_lo, _mm256_mul_ps(_mm256_loadu_ps(x3 + i), wl));
      __m256 wh = bf16_load8_avx2(w + i + 8u);
      a0_hi = _mm256_add_ps(
          a0_hi, _mm256_mul_ps(_mm256_loadu_ps(x0 + i + 8u), wh));
      a1_hi = _mm256_add_ps(
          a1_hi, _mm256_mul_ps(_mm256_loadu_ps(x1 + i + 8u), wh));
      a2_hi = _mm256_add_ps(
          a2_hi, _mm256_mul_ps(_mm256_loadu_ps(x2 + i + 8u), wh));
      a3_hi = _mm256_add_ps(
          a3_hi, _mm256_mul_ps(_mm256_loadu_ps(x3 + i + 8u), wh));
    }
    float s[4] = {hsum16_avx2_ps(a0_lo, a0_hi), hsum16_avx2_ps(a1_lo, a1_hi),
                  hsum16_avx2_ps(a2_lo, a2_hi), hsum16_avx2_ps(a3_lo, a3_hi)};
    for (; i < width; i++) {
      float wf = as_float((uint32_t)w[i] << 16);
      s[0] = s[0] + x0[i] * wf;
      s[1] = s[1] + x1[i] * wf;
      s[2] = s[2] + x2[i] * wf;
      s[3] = s[3] + x3[i] * wf;
    }
    for (unsigned k = 0u; k < 4u; k++)
      vals[t + k] = s[k];
  }
  for (; t < batch_n; t++)
    vals[t] = dot_bf16_avx2_at(w, xb + (size_t)t * xs, width);
}
#endif
#endif // AIAH_DEF_AVX2
#endif // !AIAH_HOST_TEST

static inline float dot_bf16(const uint16_t *w, unsigned width) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni)
    return dot_bf16_avx512(w, width);
  if (use_avx2)
    return dot_bf16_avx2(w, width);
#endif
  return dot_bf16_scalar(w, width);
}

static inline void dot_bf16_4rows(const uint16_t *w0, const uint16_t *w1,
                                  const uint16_t *w2, const uint16_t *w3,
                                  unsigned width, float *o0, float *o1,
                                  float *o2, float *o3) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    dot_bf16_4rows_avx512(w0, w1, w2, w3, width, o0, o1, o2, o3);
    return;
  }
  if (use_avx2) {
    dot_bf16_4rows_avx2(w0, w1, w2, w3, width, o0, o1, o2, o3);
    return;
  }
#endif
  *o0 = dot_bf16_scalar(w0, width);
  *o1 = dot_bf16_scalar(w1, width);
  *o2 = dot_bf16_scalar(w2, width);
  *o3 = dot_bf16_scalar(w3, width);
}
#endif // AIAH_ENABLE_BF16

// ---------------------------------------------------------------------------
// Unified SMP-parallel matvec, fused SwiGLU, dual Q8_0, and batched GEMMs
// ---------------------------------------------------------------------------
#if AIAH_DEF_MAIN
AIAH_API Tensor mv_tensor;
AIAH_API Tensor mv_tensor2;
AIAH_API float *mv_output;
AIAH_API float *mv_output2;
AIAH_API float *model_logits_dst;
AIAH_API volatile uint32_t mv_argmax_lock __attribute__((aligned(64)));
AIAH_API int model_argmax_ignore_eos;
AIAH_API int model_argmax_valid;
AIAH_API unsigned model_argmax_id;
AIAH_API float model_argmax_val;
AIAH_API int model_argmax_has_nan;
AIAH_API int mv_track_argmax;
#else
extern Tensor mv_tensor;
extern Tensor mv_tensor2;
extern float *mv_output;
extern float *mv_output2;
extern float *model_logits_dst;
extern volatile uint32_t mv_argmax_lock;
extern int model_argmax_ignore_eos;
extern int model_argmax_valid;
extern unsigned model_argmax_id;
extern float model_argmax_val;
extern int model_argmax_has_nan;
extern int mv_track_argmax;
#endif

static float matvec_row_dot(Tensor t, unsigned row) {
  const uint8_t *p = tensor_row_addr(t, row);
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K)
    return dot_q6_k(p, t.width);
  if (t.type == GGML_TYPE_Q6_K_TILE4) {
    size_t rb = tensor_row_bytes(t.width, t.type);
    const Q6kTile4Blk *blk =
        (const Q6kTile4Blk *)(weights_base + t.offset +
                              (size_t)(row & ~3u) * rb);
    return dot_q6_k_tile4_1tok_row_scalar(blk, row & 3u, t.width);
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q4_K)
    return dot_q4_k(p, t.width);
#endif
#if AIAH_ENABLE_Q5_K
  if (t.type == GGML_TYPE_Q5_K)
    return dot_q5_k(p, t.width);
#endif
#if AIAH_ENABLE_Q8_0
  if (t.type == GGML_TYPE_Q8_0)
    return dot_q8_0(p, t.width);
#endif
#if AIAH_ENABLE_Q4_0
  if (t.type == GGML_TYPE_Q4_0)
    return dot_q4_0(p, t.width);
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = tensor_row_bytes(t.width, t.type) * 4u;
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(weights_base + t.offset +
                              (size_t)(row >> 2) * tile_bytes);
    return dot_q4_0_4x8_1row_scalar_at(blks, row & 3u, act_q8_0, act_q8_0_scale,
                                       t.width);
  }
#endif
#if AIAH_ENABLE_BF16
  if (t.type == GGML_TYPE_BF16)
    return dot_bf16((const uint16_t *)p, t.width);
#endif
  fail();
  return 0.0f;
}

// Adaptive hybrid static + dynamic work-stealing range partitioner:
// Gives each vCPU a contiguous static weight stream (80% for total < 4096,
// 65% for total >= 4096 where long projections like ffn_gate/up and lm_head
// benefit from a larger 35% stealing tail to absorb KVM vCPU preemption) while
// preserving alignment and optimal HW L2/L3 stream prefetcher linearity.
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
  unsigned static_per =
      ((total >= 4096u) ? ((total * 13u) / (20u * nw))
                        : ((total * 4u) / (5u * nw))) &
      ~(align - 1u);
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

// 80% (4/5) static range partitioner for aligned 256-row SwiGLU streams:
// on 9216 rows / 4 vCPUs, ((9216*4)/(5*4)) & ~255u = 1792 rows/vCPU (77.8%
// static, leaving 8 dynamic chunks) vs 13/20 rounding down to 1280 (55.6%).
static inline int smp_next_range_static80(unsigned tid, unsigned total,
                                          unsigned align, unsigned chunk,
                                          int *did_static, unsigned *out_start,
                                          unsigned *out_end) {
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

static inline void lm_top2_update(unsigned *best_id, float *best_val,
                                  float *second_val, int *found, unsigned id,
                                  float v) {
  if (*found == 0) {
    *best_val = v;
    *best_id = id;
    *found = 1;
  } else if (v > *best_val || (v == *best_val && id < *best_id)) {
    *second_val = *best_val;
    *best_val = v;
    *best_id = id;
    *found = 2;
  } else if (*found == 1 || v > *second_val) {
    *second_val = v;
    *found = 2;
  }
}

#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
#if AIAH_DEF_AVX512
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
matvec_q6k_16rows_track_avx512(const uint8_t *base, size_t row_bytes,
                               unsigned width, unsigned start, unsigned end,
                               float *out, int ignore_eos,
                               unsigned *best_id_io, float *best_val_io,
                               float *second_val_io, int *found_io,
                               int *nan_io) {
  unsigned r = start;
  unsigned local_best_id = *best_id_io;
  float local_best_val = *best_val_io;
  float local_second_val = *second_val_io;
  int local_found = *found_io;
  int local_nan = *nan_io;
  int used_stream = 0;
  for (; r + 15u < end; r += 16u) {
    float buf[16] __attribute__((aligned(64)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 = p0 + row_bytes * 8u;
    const uint8_t *p12 = p0 + row_bytes * 12u;
    const uint8_t *p16 = (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
    dot_q6_k_4rows_strided_avx512_vnni(p0, row_bytes, width, p4, row_bytes,
                                       &buf[0]);
    dot_q6_k_4rows_strided_avx512_vnni(p4, row_bytes, width, p8, row_bytes,
                                       &buf[4]);
    dot_q6_k_4rows_strided_avx512_vnni(p8, row_bytes, width, p12, row_bytes,
                                       &buf[8]);
    dot_q6_k_4rows_strided_avx512_vnni(p12, row_bytes, width, p16, row_bytes,
                                       &buf[12]);
    __m512 vb = _mm512_load_ps(buf);
    if (out) {
      if ((((uintptr_t)(out + r)) & 63u) == 0u) {
        _mm512_stream_ps(out + r, vb);
        used_stream = 1;
      } else {
        _mm512_storeu_ps(out + r, vb);
      }
    }
    __mmask16 nan_m = _mm512_cmp_ps_mask(vb, vb, _CMP_UNORD_Q);
    if (nan_m)
      local_nan = 1;
    __mmask16 cand_m =
        (local_found >= 2)
            ? _mm512_cmp_ps_mask(vb, _mm512_set1_ps(local_second_val),
                                 _CMP_GE_OQ)
            : (nan_m ^ (uint16_t)0xffffu);
    if (__builtin_expect(cand_m != 0u, 0)) {
      for (unsigned k = 0u; k < 16u; k++) {
        if (!((cand_m >> k) & 1u))
          continue;
        float v = buf[k];
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                       &local_found, id, v);
      }
    }
  }
  if (used_stream)
    _mm_sfence();
  for (; r < end; r++) {
    float v = dot_q6_k_avx512_vnni_bx(base + (size_t)r * row_bytes, act_q8_k, width);
    if (out)
      out[r] = v;
    if (v != v) {
      local_nan = 1;
      continue;
    }
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                   &local_found, r, v);
  }
  *best_id_io = local_best_id;
  *best_val_io = local_best_val;
  *second_val_io = local_second_val;
  *found_io = local_found;
  *nan_io = local_nan;
}

#if AIAH_ENABLE_BATCH_PREFILL
// 0-ULP bit-exact 5-VNNI-uop quad-u8 LM head tracker for n=1 decode/prefill:
// reads act_q8_k_qs[bi][0] / act_q8_k_batch_d[bi][0] via integer-exact
// dot_q6_k_4rows_slot0_u8_avx512_vnni (identical int32 block dots & FP32 FMA
// order to dot_q6_k_4rows_avx512_vnni, zero FP32 lane reassociation).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
matvec_q6k_16rows_track_slot0_u8_avx512(const uint8_t *base, size_t row_bytes,
                                        unsigned width, unsigned start,
                                        unsigned end, float *out,
                                        int ignore_eos, unsigned *best_id_io,
                                        float *best_val_io,
                                        float *second_val_io, int *found_io,
                                        int *nan_io) {
  unsigned r = start;
  unsigned local_best_id = *best_id_io;
  float local_best_val = *best_val_io;
  float local_second_val = *second_val_io;
  int local_found = *found_io;
  int local_nan = *nan_io;
  int used_stream = 0;
  for (; r + 15u < end; r += 16u) {
    float buf[16] __attribute__((aligned(64)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 = p0 + row_bytes * 8u;
    const uint8_t *p12 = p0 + row_bytes * 12u;
    const uint8_t *p16 =
        (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
    dot_q6_k_4rows_slot0_u8_avx512_vnni(p0, row_bytes, width, p4, row_bytes,
                                        &buf[0]);
    dot_q6_k_4rows_slot0_u8_avx512_vnni(p4, row_bytes, width, p8, row_bytes,
                                        &buf[4]);
    dot_q6_k_4rows_slot0_u8_avx512_vnni(p8, row_bytes, width, p12, row_bytes,
                                        &buf[8]);
    dot_q6_k_4rows_slot0_u8_avx512_vnni(p12, row_bytes, width, p16, row_bytes,
                                        &buf[12]);
    __m512 vb = _mm512_load_ps(buf);
    if (out) {
      if ((((uintptr_t)(out + r)) & 63u) == 0u) {
        _mm512_stream_ps(out + r, vb);
        used_stream = 1;
      } else {
        _mm512_storeu_ps(out + r, vb);
      }
    }
    __mmask16 nan_m = _mm512_cmp_ps_mask(vb, vb, _CMP_UNORD_Q);
    if (nan_m)
      local_nan = 1;
    __mmask16 cand_m =
        (local_found >= 2)
            ? _mm512_cmp_ps_mask(vb, _mm512_set1_ps(local_second_val),
                                 _CMP_GE_OQ)
            : (nan_m ^ (uint16_t)0xffffu);
    if (__builtin_expect(cand_m != 0u, 0)) {
      for (unsigned k = 0u; k < 16u; k++) {
        if (!((cand_m >> k) & 1u))
          continue;
        float v = buf[k];
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                       &local_found, id, v);
      }
    }
  }
  if (used_stream)
    _mm_sfence();
  for (; r < end; r++) {
    float v =
        dot_q6_k_batch_slot_avx512_vnni(base + (size_t)r * row_bytes, width, 0u);
    if (out)
      out[r] = v;
    if (v != v) {
      local_nan = 1;
      continue;
    }
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                   &local_found, r, v);
  }
  *best_id_io = local_best_id;
  *best_val_io = local_best_val;
  *second_val_io = local_second_val;
  *found_io = local_found;
  *nan_io = local_nan;
}
#endif
#else
extern void matvec_q6k_16rows_track_avx512(
    const uint8_t *base, size_t row_bytes, unsigned width, unsigned start,
    unsigned end, float *out, int ignore_eos, unsigned *best_id_io,
    float *best_val_io, float *second_val_io, int *found_io, int *nan_io);
#if AIAH_ENABLE_BATCH_PREFILL
extern void matvec_q6k_16rows_track_slot0_u8_avx512(
    const uint8_t *base, size_t row_bytes, unsigned width, unsigned start,
    unsigned end, float *out, int ignore_eos, unsigned *best_id_io,
    float *best_val_io, float *second_val_io, int *found_io, int *nan_io);
#endif
#endif // AIAH_DEF_AVX512

#if AIAH_DEF_AVX2
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
matvec_q6k_8rows_track_avx2(const uint8_t *base, size_t row_bytes,
                            unsigned width, unsigned start, unsigned end,
                            float *out, int ignore_eos, unsigned *best_id_io,
                            float *best_val_io, float *second_val_io,
                            int *found_io, int *nan_io) {
  unsigned r = start;
  unsigned local_best_id = *best_id_io;
  float local_best_val = *best_val_io;
  float local_second_val = *second_val_io;
  int local_found = *found_io;
  int local_nan = *nan_io;
  int used_stream = 0;
  for (; r + 7u < end; r += 8u) {
    float buf[8] __attribute__((aligned(32)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 =
        (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
    dot_q6_k_4rows_avx2(p0, row_bytes, width, p4, row_bytes, &buf[0]);
    dot_q6_k_4rows_avx2(p4, row_bytes, width, p8, row_bytes, &buf[4]);
    __m256 vb = _mm256_load_ps(buf);
    if (out) {
      if ((((uintptr_t)(out + r)) & 31u) == 0u) {
        _mm256_stream_ps(out + r, vb);
        used_stream = 1;
      } else {
        _mm256_storeu_ps(out + r, vb);
      }
    }
    int nan_m = _mm256_movemask_ps(_mm256_cmp_ps(vb, vb, _CMP_UNORD_Q));
    if (nan_m)
      local_nan = 1;
    int cand_m =
        (local_found >= 2)
            ? _mm256_movemask_ps(_mm256_cmp_ps(
                  vb, _mm256_set1_ps(local_second_val), _CMP_GE_OQ))
            : (nan_m ^ 0xff);
    if (__builtin_expect(cand_m != 0, 0)) {
      for (unsigned k = 0u; k < 8u; k++) {
        if (!((cand_m >> k) & 1))
          continue;
        float v = buf[k];
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                       &local_found, id, v);
      }
    }
  }
  if (used_stream)
    _mm_sfence();
  for (; r < end; r++) {
    float v = dot_q6_k_avx2_bx(base + (size_t)r * row_bytes, act_q8_k, width);
    if (out)
      out[r] = v;
    if (v != v) {
      local_nan = 1;
      continue;
    }
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                   &local_found, r, v);
  }
  *best_id_io = local_best_id;
  *best_val_io = local_best_val;
  *second_val_io = local_second_val;
  *found_io = local_found;
  *nan_io = local_nan;
}

#if AIAH_ENABLE_BATCH_PREFILL
// 0-ULP bit-exact slot-0 u8 AVX2 LM-head tracker for n=1 decode/prefill:
// reads act_q8_k_qs[bi][0] / act_q8_k_batch_d[bi][0] via 6-reg-ABI
// dot_q6_k_4rows_slot0_u8_avx2.
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
matvec_q6k_8rows_track_slot0_u8_avx2(const uint8_t *base, size_t row_bytes,
                                     unsigned width, unsigned start,
                                     unsigned end, float *out, int ignore_eos,
                                     unsigned *best_id_io, float *best_val_io,
                                     float *second_val_io, int *found_io,
                                     int *nan_io) {
  unsigned r = start;
  unsigned local_best_id = *best_id_io;
  float local_best_val = *best_val_io;
  float local_second_val = *second_val_io;
  int local_found = *found_io;
  int local_nan = *nan_io;
  int used_stream = 0;
  for (; r + 7u < end; r += 8u) {
    float buf[8] __attribute__((aligned(32)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 =
        (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
    dot_q6_k_4rows_slot0_u8_avx2(p0, row_bytes, width, p4, row_bytes, &buf[0]);
    dot_q6_k_4rows_slot0_u8_avx2(p4, row_bytes, width, p8, row_bytes, &buf[4]);
    __m256 vb = _mm256_load_ps(buf);
    if (out) {
      if ((((uintptr_t)(out + r)) & 31u) == 0u) {
        _mm256_stream_ps(out + r, vb);
        used_stream = 1;
      } else {
        _mm256_storeu_ps(out + r, vb);
      }
    }
    int nan_m = _mm256_movemask_ps(_mm256_cmp_ps(vb, vb, _CMP_UNORD_Q));
    if (nan_m)
      local_nan = 1;
    int cand_m =
        (local_found >= 2)
            ? _mm256_movemask_ps(_mm256_cmp_ps(
                  vb, _mm256_set1_ps(local_second_val), _CMP_GE_OQ))
            : (nan_m ^ 0xff);
    if (__builtin_expect(cand_m != 0, 0)) {
      for (unsigned k = 0u; k < 8u; k++) {
        if (!((cand_m >> k) & 1))
          continue;
        float v = buf[k];
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                       &local_found, id, v);
      }
    }
  }
  if (used_stream)
    _mm_sfence();
  for (; r < end; r++) {
    float v =
        dot_q6_k_batch_slot_avx2(base + (size_t)r * row_bytes, width, 0u);
    if (out)
      out[r] = v;
    if (v != v) {
      local_nan = 1;
      continue;
    }
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    lm_top2_update(&local_best_id, &local_best_val, &local_second_val,
                   &local_found, r, v);
  }
  *best_id_io = local_best_id;
  *best_val_io = local_best_val;
  *second_val_io = local_second_val;
  *found_io = local_found;
  *nan_io = local_nan;
}
#endif
#else
extern void matvec_q6k_8rows_track_avx2(const uint8_t *base, size_t row_bytes,
                                        unsigned width, unsigned start,
                                        unsigned end, float *out,
                                        int ignore_eos, unsigned *best_id_io,
                                        float *best_val_io,
                                        float *second_val_io, int *found_io,
                                        int *nan_io);
#if AIAH_ENABLE_BATCH_PREFILL
extern void matvec_q6k_8rows_track_slot0_u8_avx2(
    const uint8_t *base, size_t row_bytes, unsigned width, unsigned start,
    unsigned end, float *out, int ignore_eos, unsigned *best_id_io,
    float *best_val_io, float *second_val_io, int *found_io, int *nan_io);
#endif
#endif // AIAH_DEF_AVX2
#endif

// Insertion-sort helper for descending Top-4 tracking with exact lowest-ID
// tie-breaking: (v > vals[k] || (v == vals[k] && id < ids[k])).
static inline void quant_top4_insert(unsigned ids[4], float vals[4],
                                     unsigned *n_io, unsigned id, float v) {
  unsigned n = *n_io;
  if (n == 4u && (v < vals[3] || (v == vals[3] && id >= ids[3])))
    return;
  unsigned pos = (n < 4u) ? n : 3u;
  if (n < 4u)
    *n_io = n + 1u;
  while (pos > 0u &&
         (v > vals[pos - 1u] || (v == vals[pos - 1u] && id < ids[pos - 1u]))) {
    vals[pos] = vals[pos - 1u];
    ids[pos] = ids[pos - 1u];
    pos--;
  }
  vals[pos] = v;
  ids[pos] = id;
}

#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
// A6 Top-4 tracking variant for MTP / draft shortlist confidence gating +
// B3 Row-0 runner-up prune feedback: tracks sorted Top-4 (ids, vals) with
// 1 threshold scalar in the hot vector loop (0 vector spills).
#if AIAH_DEF_AVX512
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) AIAH_API void
matvec_q6k_16rows_track_top4_avx512(const uint8_t *base, size_t row_bytes,
                                    unsigned width, unsigned start,
                                    unsigned end, int ignore_eos,
                                    unsigned top_ids[4], float top_vals[4],
                                    unsigned *top_n_io) {
  unsigned r = start;
  unsigned local_n = *top_n_io;
  for (; r + 15u < end; r += 16u) {
    float buf[16] __attribute__((aligned(64)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 = p0 + row_bytes * 8u;
    const uint8_t *p12 = p0 + row_bytes * 12u;
    const uint8_t *p16 =
        (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
    dot_q6_k_4rows_strided_avx512_vnni(p0, row_bytes, width, p4, row_bytes,
                                       &buf[0]);
    dot_q6_k_4rows_strided_avx512_vnni(p4, row_bytes, width, p8, row_bytes,
                                       &buf[4]);
    dot_q6_k_4rows_strided_avx512_vnni(p8, row_bytes, width, p12, row_bytes,
                                       &buf[8]);
    dot_q6_k_4rows_strided_avx512_vnni(p12, row_bytes, width, p16, row_bytes,
                                       &buf[12]);
    __m512 vb = _mm512_load_ps(buf);
    __mmask16 cand_m;
    if (__builtin_expect(local_n == 4u, 1)) {
      float cut_val = top_vals[3];
      cand_m = _mm512_cmp_ps_mask(vb, _mm512_set1_ps(cut_val), _CMP_GE_OQ);
    } else {
      __mmask16 nan_m = _mm512_cmp_ps_mask(vb, vb, _CMP_UNORD_Q);
      cand_m = nan_m ^ (uint16_t)0xffffu;
    }
    if (__builtin_expect(cand_m != 0u, 0)) {
      for (unsigned k = 0u; k < 16u; k++) {
        if (!((cand_m >> k) & 1u))
          continue;
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        quant_top4_insert(top_ids, top_vals, &local_n, id, buf[k]);
      }
    }
  }
  for (; r < end; r++) {
    float v =
        dot_q6_k_avx512_vnni_bx(base + (size_t)r * row_bytes, act_q8_k, width);
    if (v != v)
      continue;
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    quant_top4_insert(top_ids, top_vals, &local_n, r, v);
  }
  *top_n_io = local_n;
}
#else
extern void matvec_q6k_16rows_track_top4_avx512(
    const uint8_t *base, size_t row_bytes, unsigned width, unsigned start,
    unsigned end, int ignore_eos, unsigned top_ids[4], float top_vals[4],
    unsigned *top_n_io);
#endif // AIAH_DEF_AVX512

#if AIAH_DEF_AVX2
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
matvec_q6k_8rows_track_top4_avx2(const uint8_t *base, size_t row_bytes,
                                 unsigned width, unsigned start, unsigned end,
                                 int ignore_eos, unsigned top_ids[4],
                                 float top_vals[4], unsigned *top_n_io) {
  unsigned r = start;
  unsigned local_n = *top_n_io;
  for (; r + 7u < end; r += 8u) {
    float buf[8] __attribute__((aligned(32)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 =
        (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
    dot_q6_k_4rows_avx2(p0, row_bytes, width, p4, row_bytes, &buf[0]);
    dot_q6_k_4rows_avx2(p4, row_bytes, width, p8, row_bytes, &buf[4]);
    __m256 vb = _mm256_load_ps(buf);
    int cand_m;
    if (__builtin_expect(local_n == 4u, 1)) {
      float cut_val = top_vals[3];
      cand_m = _mm256_movemask_ps(
          _mm256_cmp_ps(vb, _mm256_set1_ps(cut_val), _CMP_GE_OQ));
    } else {
      int nan_m = _mm256_movemask_ps(_mm256_cmp_ps(vb, vb, _CMP_UNORD_Q));
      cand_m = nan_m ^ 0xff;
    }
    if (__builtin_expect(cand_m != 0, 0)) {
      for (unsigned k = 0u; k < 8u; k++) {
        if (!((cand_m >> k) & 1))
          continue;
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        quant_top4_insert(top_ids, top_vals, &local_n, id, buf[k]);
      }
    }
  }
  for (; r < end; r++) {
    float v = dot_q6_k_avx2_bx(base + (size_t)r * row_bytes, act_q8_k, width);
    if (v != v)
      continue;
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    quant_top4_insert(top_ids, top_vals, &local_n, r, v);
  }
  *top_n_io = local_n;
}
#else
extern void matvec_q6k_8rows_track_top4_avx2(
    const uint8_t *base, size_t row_bytes, unsigned width, unsigned start,
    unsigned end, int ignore_eos, unsigned top_ids[4], float top_vals[4],
    unsigned *top_n_io);
#endif // AIAH_DEF_AVX2
#endif

#if AIAH_DEF_MAIN
__attribute__((noinline)) AIAH_API void
matvec_worker_direct(unsigned tid, Tensor t, float *out,
                                 int track) {
  int ignore_eos = model_argmax_ignore_eos;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned chunk = rows > 8192u ? 512u : (rows <= 64u ? 8u : 32u);
  unsigned local_best_id = 0;
  float local_best_val = -1e30f;
  float local_second_val = -1e30f;
  (void)local_second_val;
  int local_found = 0;
  int local_nan = 0;
  int did_static = 0;
  unsigned start, end;
#if AIAH_ENABLE_Q6_K
  unsigned row_align = (track && t.type == GGML_TYPE_Q6_K) ? 16u : 4u;
#else
  unsigned row_align = (track == 2) ? 16u : 4u;
#endif
  while (smp_next_range(tid, rows, row_align, chunk, &did_static, &start,
                        &end)) {
    unsigned r = start;
    int tracked_inline = 0;
#if AIAH_ENABLE_Q6_K
    if (t.type == GGML_TYPE_Q6_K) {
#if !defined(AIAH_HOST_TEST)
#if AIAH_ENABLE_BATCH_PREFILL
      if (track == 2 && quant_batch_u8_act && use_avx512_vnni) {
        tracked_inline = 1;
        matvec_q6k_16rows_track_slot0_u8_avx512(
            base, row_bytes, t.width, start, end, out, ignore_eos,
            &local_best_id, &local_best_val, &local_second_val, &local_found,
            &local_nan);
      } else if (track == 2 && quant_batch_u8_act && use_avx2 && use_fma &&
                 use_f16c) {
        tracked_inline = 1;
        matvec_q6k_8rows_track_slot0_u8_avx2(
            base, row_bytes, t.width, start, end, out, ignore_eos,
            &local_best_id, &local_best_val, &local_second_val, &local_found,
            &local_nan);
      } else
#endif
      if (track && use_avx512_vnni) {
        tracked_inline = 1;
        matvec_q6k_16rows_track_avx512(base, row_bytes, t.width, start, end,
                                       out, ignore_eos, &local_best_id,
                                       &local_best_val, &local_second_val,
                                       &local_found, &local_nan);
      } else if (track && use_avx2 && use_fma && use_f16c) {
        tracked_inline = 1;
        matvec_q6k_8rows_track_avx2(base, row_bytes, t.width, start, end, out,
                                    ignore_eos, &local_best_id, &local_best_val,
                                    &local_second_val, &local_found,
                                    &local_nan);
      } else
#endif
      if (track && !out) {
        tracked_inline = 1;
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q6_k_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                            p0 + row_bytes * 3u, t.width, np0, row_bytes,
                            &b4[0], &b4[1], &b4[2], &b4[3]);
          for (unsigned k = 0; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = dot_q6_k(base + (size_t)r * row_bytes, t.width);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          for (; r + 3u < end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_strided_avx512_vnni(p0, row_bytes, t.width, np0,
                                               row_bytes, &out[r]);
          }
          for (; r < end; r++)
            out[r] = dot_q6_k_avx512_vnni_bx(base + (size_t)r * row_bytes,
                                             act_q8_k, t.width);
        } else if (use_avx2 && use_fma && use_f16c) {
          for (; r + 3u < end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_avx2(p0, row_bytes, t.width, np0, row_bytes,
                                &out[r]);
          }
          for (; r < end; r++)
            out[r] = dot_q6_k_avx2_bx(base + (size_t)r * row_bytes, act_q8_k,
                                      t.width);
        } else
#endif
        {
          for (; r + 3u < end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                              p0 + row_bytes * 3u, t.width, np0, row_bytes,
                              &out[r], &out[r + 1u], &out[r + 2u],
                              &out[r + 3u]);
          }
          for (; r < end; r++)
            out[r] = dot_q6_k(base + (size_t)r * row_bytes, t.width);
        }
      }
    } else if (t.type == GGML_TYPE_Q6_K_TILE4) {
      if (track && !out) {
        tracked_inline = 1;
        while (r < end && (r & 3u) != 0u) {
          float v = matvec_row_dot(t, r);
          if (v != v) { local_nan = 1; r++; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) { r++; continue; }
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
          r++;
        }
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          const Q6kTile4Blk *nblk =
              (r + 7u < end)
                  ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                  : (const Q6kTile4Blk *)0;
          dot_q6_k_tile4_1tok_4rows(blk, t.width, nblk, b4);
          for (unsigned k = 0; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = matvec_row_dot(t, r);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
        while (r < end && (r & 3u) != 0u) {
          out[r] = matvec_row_dot(t, r);
          r++;
        }
        for (; r + 3u < end; r += 4u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          const Q6kTile4Blk *nblk =
              (r + 7u < end)
                  ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                  : (const Q6kTile4Blk *)0;
          dot_q6_k_tile4_1tok_4rows(blk, t.width, nblk, &out[r]);
        }
        for (; r < end; r++)
          out[r] = matvec_row_dot(t, r);
      }
    } else
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      if (track && !out) {
        tracked_inline = 1;
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q4_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &b4[0], &b4[1], &b4[2],
                         &b4[3]);
          for (unsigned k = 0; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = dot_q4_k(base + (size_t)r * row_bytes, t.width);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
        for (; r + 3u < end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q4_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                         &out[r + 2u], &out[r + 3u]);
        }
        for (; r < end; r++)
          out[r] = dot_q4_k(base + (size_t)r * row_bytes, t.width);
      }
    } else
#endif
#if AIAH_ENABLE_Q5_K
    if (t.type == GGML_TYPE_Q5_K) {
      if (track && !out) {
        tracked_inline = 1;
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q5_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &b4[0], &b4[1], &b4[2],
                         &b4[3]);
          for (unsigned k = 0; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = dot_q5_k(base + (size_t)r * row_bytes, t.width);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
        for (; r + 3u < end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q5_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                         &out[r + 2u], &out[r + 3u]);
        }
        for (; r < end; r++)
          out[r] = dot_q5_k(base + (size_t)r * row_bytes, t.width);
      }
    } else
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q8_0_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                          p0 + row_bytes * 3u, t.width, np0, row_bytes,
                          &out[r], &out[r + 1u], &out[r + 2u], &out[r + 3u]);
      }
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q8_0_2rows(p0, p0 + row_bytes, t.width, &out[r], &out[r + 1u]);
      }
      if (r < end)
        out[r] = dot_q8_0(base + (size_t)r * row_bytes, t.width);
    } else
#endif
#if AIAH_ENABLE_Q4_0
    if (t.type == GGML_TYPE_Q4_0_4X8) {
      if (track && !out) {
        tracked_inline = 1;
        for (unsigned s = r; s < end; s += 64u) {
          unsigned e = s + 64u;
          if (e > end)
            e = end;
          float lbuf[64] __attribute__((aligned(64)));
          matvec_q4_0_4x8_range_packed_dst(base, row_bytes, s, e, t.width,
                                           act_q8_0, act_q8_0_4x8,
                                           act_q8_0_scale, act_q8_0_xsum, lbuf);
          unsigned cnt = e - s;
          for (unsigned k = 0u; k < cnt; k++) {
            float v = lbuf[k];
            unsigned id = s + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
      } else {
        matvec_q4_0_4x8_range_at(base, row_bytes, r, end, t.width, act_q8_0,
                                 act_q8_0_4x8, act_q8_0_scale, act_q8_0_xsum,
                                 out);
      }
    } else if (t.type == GGML_TYPE_Q4_0) {
      if (track && !out) {
        tracked_inline = 1;
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q4_0_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &b4[0], &b4[1], &b4[2],
                         &b4[3]);
          for (unsigned k = 0u; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = dot_q4_0(base + (size_t)r * row_bytes, t.width);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
        matvec_q4_0_range_at(base, row_bytes, r, end, t.width, act_q8_0,
                             act_q8_0_scale, act_q8_0_xsum, out);
      }
    } else
#endif
#if AIAH_ENABLE_BF16
    if (t.type == GGML_TYPE_BF16) {
      if (track && !out) {
        tracked_inline = 1;
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_bf16_4rows((const uint16_t *)p0,
                         (const uint16_t *)(p0 + row_bytes),
                         (const uint16_t *)(p0 + row_bytes * 2u),
                         (const uint16_t *)(p0 + row_bytes * 3u), t.width,
                         &b4[0], &b4[1], &b4[2], &b4[3]);
          for (unsigned k = 0u; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) { local_nan = 1; continue; }
            if (ignore_eos && aiah_is_eos_id(id)) continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v; local_best_id = id; local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = dot_bf16((const uint16_t *)(base + (size_t)r * row_bytes),
                             t.width);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
        for (; r + 3u < end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_bf16_4rows((const uint16_t *)p0,
                         (const uint16_t *)(p0 + row_bytes),
                         (const uint16_t *)(p0 + row_bytes * 2u),
                         (const uint16_t *)(p0 + row_bytes * 3u), t.width,
                         &out[r], &out[r + 1u], &out[r + 2u], &out[r + 3u]);
        }
        for (; r < end; r++)
          out[r] = dot_bf16((const uint16_t *)(base + (size_t)r * row_bytes),
                            t.width);
      }
    } else
#endif
    {
      if (track && !out) {
        tracked_inline = 1;
        for (; r < end; r++) {
          float v = matvec_row_dot(t, r);
          if (v != v) { local_nan = 1; continue; }
          if (ignore_eos && aiah_is_eos_id(r)) continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v; local_best_id = r; local_found = 1;
          }
        }
      } else {
        for (; r < end; r++)
          out[r] = matvec_row_dot(t, r);
      }
    }
    if (track && !tracked_inline) {
      for (unsigned i = start; i < end; i++) {
        float v = out[i];
        if (v != v) {
          local_nan = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(i))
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

static void matvec_worker(unsigned tid) {
  matvec_worker_direct(tid, mv_tensor, mv_output, mv_track_argmax);
}
#else
extern void matvec_worker_direct(unsigned tid, Tensor t, float *out, int track);
#endif

static void prepare_input_for_type(uint32_t type, const float *in,
                                   unsigned width) {
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4 ||
      type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K) {
    prepare_q8_k(in, width);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0 || AIAH_ENABLE_Q4_0
  if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 ||
      type == GGML_TYPE_Q4_0_4X8) {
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

#if AIAH_DEF_MAIN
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
#endif

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
static int mv_swiglu_prep_q8k;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static inline void
silu_mul_avx512(float *dst, const float *g, const float *u, unsigned n) {
  unsigned i = 0;
  for (; i + 16u <= n; i += 16u) {
    __m512 gv = _mm512_loadu_ps(g + i);
    __m512 uv = _mm512_loadu_ps(u + i);
    _mm512_storeu_ps(dst + i, _mm512_mul_ps(silu_avx512(gv), uv));
  }
  if (i < n) {
    __mmask16 m = (__mmask16)((1u << (n - i)) - 1u);
    __m512 gv = _mm512_maskz_loadu_ps(m, g + i);
    __m512 uv = _mm512_maskz_loadu_ps(m, u + i);
    _mm512_mask_storeu_ps(dst + i, m, _mm512_mul_ps(silu_avx512(gv), uv));
  }
}

__attribute__((target("avx2,fma"))) static inline void
silu_mul_avx2(float *dst, const float *g, const float *u, unsigned n) {
  unsigned i = 0;
  for (; i + 8u <= n; i += 8u) {
    __m256 gv = _mm256_loadu_ps(g + i);
    __m256 uv = _mm256_loadu_ps(u + i);
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(silu_avx2(gv), uv));
  }
  if (i < n) {
    unsigned rem = n - i;
    float gt[8] = {0.0f}, ut[8] = {0.0f}, dt[8];
    for (unsigned k = 0u; k < rem; k++) {
      gt[k] = g[i + k];
      ut[k] = u[i + k];
    }
    _mm256_storeu_ps(
        dt, _mm256_mul_ps(silu_avx2(_mm256_loadu_ps(gt)), _mm256_loadu_ps(ut)));
    for (unsigned k = 0u; k < rem; k++)
      dst[i + k] = dt[k];
  }
}
#endif

#if AIAH_DEF_MAIN
__attribute__((noinline)) AIAH_API void
matvec_swiglu_worker_direct(unsigned tid, Tensor tg, Tensor tu,
                                        float *out, int prep_q8k) {
  unsigned rows = tg.rows;
  size_t rbg = tensor_row_bytes(tg.width, tg.type);
  size_t rbu = tensor_row_bytes(tu.width, tu.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned align = prep_q8k ? 256u : 64u;
  const unsigned chunk = prep_q8k ? 256u : 64u;
  float gbuf[256] __attribute__((aligned(64)));
  float ubuf[256] __attribute__((aligned(64)));
  int did_static = 0;
  unsigned range_start, range_end;
  while (smp_next_range(tid, rows, align, chunk, &did_static, &range_start,
                        &range_end)) {
    for (unsigned start = range_start; start < range_end; start += chunk) {
      unsigned end = start + chunk;
      if (end > range_end)
        end = range_end;
      unsigned n = end - start;
      unsigned r = 0;
#if AIAH_ENABLE_Q4_K
      if (tg.type == GGML_TYPE_Q4_K) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pg = bg + (size_t)(start + r) * rbg;
          dot_q4_k_4rows(pg, pg + rbg, pg + rbg * 2u, pg + rbg * 3u, tg.width,
                         &gbuf[r], &gbuf[r + 1u], &gbuf[r + 2u], &gbuf[r + 3u]);
        }
        for (; r < n; r++)
          gbuf[r] = dot_q4_k(bg + (size_t)(start + r) * rbg, tg.width);
      } else
#endif
#if AIAH_ENABLE_Q5_K
      if (tg.type == GGML_TYPE_Q5_K) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pg = bg + (size_t)(start + r) * rbg;
          dot_q5_k_4rows(pg, pg + rbg, pg + rbg * 2u, pg + rbg * 3u, tg.width,
                         &gbuf[r], &gbuf[r + 1u], &gbuf[r + 2u], &gbuf[r + 3u]);
        }
        for (; r < n; r++)
          gbuf[r] = dot_q5_k(bg + (size_t)(start + r) * rbg, tg.width);
      } else
#endif
#if AIAH_ENABLE_Q6_K
      if (tg.type == GGML_TYPE_Q6_K_TILE4) {
        while (r < n && ((start + r) & 3u) != 0u) {
          gbuf[r] = matvec_row_dot(tg, start + r);
          r++;
        }
        for (; r + 3u < n; r += 4u) {
          const Q6kTile4Blk *pg =
              (const Q6kTile4Blk *)(bg + (size_t)(start + r) * rbg);
          const Q6kTile4Blk *nblk =
              (r + 7u < n)
                  ? (const Q6kTile4Blk *)(bg + (size_t)(start + r + 4u) * rbg)
                  : (tu.type == GGML_TYPE_Q6_K_TILE4
                         ? (const Q6kTile4Blk *)(bu + (size_t)start * rbu)
                         : (const Q6kTile4Blk *)0);
          dot_q6_k_tile4_1tok_4rows(pg, tg.width, nblk, &gbuf[r]);
        }
        for (; r < n; r++)
          gbuf[r] = matvec_row_dot(tg, start + r);
      } else
#endif
#if AIAH_ENABLE_Q6_K && !defined(AIAH_HOST_TEST)
      if (use_avx512_vnni) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pg = bg + (size_t)(start + r) * rbg;
          const uint8_t *np0 =
              (r + 7u < n) ? (pg + rbg * 4u) : (bu + (size_t)start * rbu);
          size_t nrb = (r + 7u < n) ? rbg : rbu;
          dot_q6_k_4rows_strided_avx512_vnni(pg, rbg, tg.width, np0, nrb,
                                             &gbuf[r]);
        }
        for (; r < n; r++)
          gbuf[r] = dot_q6_k_avx512_vnni_bx(bg + (size_t)(start + r) * rbg,
                                            act_q8_k, tg.width);
      } else if (use_avx2 && use_fma && use_f16c) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pg = bg + (size_t)(start + r) * rbg;
          const uint8_t *np0 =
              (r + 7u < n) ? (pg + rbg * 4u) : (bu + (size_t)start * rbu);
          size_t nrb = (r + 7u < n) ? rbg : rbu;
          dot_q6_k_4rows_avx2(pg, rbg, tg.width, np0, nrb, &gbuf[r]);
        }
        for (; r < n; r++)
          gbuf[r] = dot_q6_k_avx2_bx(bg + (size_t)(start + r) * rbg, act_q8_k,
                                     tg.width);
      } else
#endif
      {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pg = bg + (size_t)(start + r) * rbg;
          const uint8_t *np0 =
              (r + 7u < n) ? (pg + rbg * 4u) : (bu + (size_t)start * rbu);
          size_t nrb = (r + 7u < n) ? rbg : rbu;
          dot_q6_k_4rows_pf(pg, pg + rbg, pg + rbg * 2u, pg + rbg * 3u,
                            tg.width, np0, nrb, &gbuf[r], &gbuf[r + 1u],
                            &gbuf[r + 2u], &gbuf[r + 3u]);
        }
        for (; r < n; r++)
          gbuf[r] = matvec_row_dot(tg, start + r);
      }

      r = 0;
#if AIAH_ENABLE_Q4_K
      if (tu.type == GGML_TYPE_Q4_K) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pu = bu + (size_t)(start + r) * rbu;
          dot_q4_k_4rows(pu, pu + rbu, pu + rbu * 2u, pu + rbu * 3u, tu.width,
                         &ubuf[r], &ubuf[r + 1u], &ubuf[r + 2u], &ubuf[r + 3u]);
        }
        for (; r < n; r++)
          ubuf[r] = dot_q4_k(bu + (size_t)(start + r) * rbu, tu.width);
      } else
#endif
#if AIAH_ENABLE_Q5_K
      if (tu.type == GGML_TYPE_Q5_K) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pu = bu + (size_t)(start + r) * rbu;
          dot_q5_k_4rows(pu, pu + rbu, pu + rbu * 2u, pu + rbu * 3u, tu.width,
                         &ubuf[r], &ubuf[r + 1u], &ubuf[r + 2u], &ubuf[r + 3u]);
        }
        for (; r < n; r++)
          ubuf[r] = dot_q5_k(bu + (size_t)(start + r) * rbu, tu.width);
      } else
#endif
#if AIAH_ENABLE_Q6_K
      if (tu.type == GGML_TYPE_Q6_K_TILE4) {
        while (r < n && ((start + r) & 3u) != 0u) {
          ubuf[r] = matvec_row_dot(tu, start + r);
          r++;
        }
        for (; r + 3u < n; r += 4u) {
          const Q6kTile4Blk *pu =
              (const Q6kTile4Blk *)(bu + (size_t)(start + r) * rbu);
          const Q6kTile4Blk *nblk =
              (r + 7u < n)
                  ? (const Q6kTile4Blk *)(bu + (size_t)(start + r + 4u) * rbu)
                  : ((start + chunk < range_end &&
                      tg.type == GGML_TYPE_Q6_K_TILE4)
                         ? (const Q6kTile4Blk *)(bg +
                                                 (size_t)(start + chunk) * rbg)
                         : (const Q6kTile4Blk *)0);
          dot_q6_k_tile4_1tok_4rows(pu, tu.width, nblk, &ubuf[r]);
        }
        for (; r < n; r++)
          ubuf[r] = matvec_row_dot(tu, start + r);
      } else
#endif
#if AIAH_ENABLE_Q6_K && !defined(AIAH_HOST_TEST)
      if (use_avx512_vnni) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pu = bu + (size_t)(start + r) * rbu;
          const uint8_t *np0 =
              (r + 7u < n) ? (pu + rbu * 4u)
                           : ((start + chunk < range_end)
                                  ? (bg + (size_t)(start + chunk) * rbg)
                                  : (const uint8_t *)0);
          size_t nrb = (r + 7u < n) ? rbu : rbg;
          dot_q6_k_4rows_strided_avx512_vnni(pu, rbu, tu.width, np0, nrb,
                                             &ubuf[r]);
        }
        for (; r < n; r++)
          ubuf[r] = dot_q6_k_avx512_vnni_bx(bu + (size_t)(start + r) * rbu,
                                            act_q8_k, tu.width);
      } else if (use_avx2 && use_fma && use_f16c) {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pu = bu + (size_t)(start + r) * rbu;
          const uint8_t *np0 =
              (r + 7u < n) ? (pu + rbu * 4u)
                           : ((start + chunk < range_end)
                                  ? (bg + (size_t)(start + chunk) * rbg)
                                  : (const uint8_t *)0);
          size_t nrb = (r + 7u < n) ? rbu : rbg;
          dot_q6_k_4rows_avx2(pu, rbu, tu.width, np0, nrb, &ubuf[r]);
        }
        for (; r < n; r++)
          ubuf[r] = dot_q6_k_avx2_bx(bu + (size_t)(start + r) * rbu, act_q8_k,
                                     tu.width);
      } else
#endif
      {
        for (; r + 3u < n; r += 4u) {
          const uint8_t *pu = bu + (size_t)(start + r) * rbu;
          const uint8_t *np0 =
              (r + 7u < n) ? (pu + rbu * 4u)
                           : ((start + chunk < range_end)
                                  ? (bg + (size_t)(start + chunk) * rbg)
                                  : (const uint8_t *)0);
          size_t nrb = (r + 7u < n) ? rbu : rbg;
          dot_q6_k_4rows_pf(pu, pu + rbu, pu + rbu * 2u, pu + rbu * 3u,
                            tu.width, np0, nrb, &ubuf[r], &ubuf[r + 1u],
                            &ubuf[r + 2u], &ubuf[r + 3u]);
        }
        for (; r < n; r++)
          ubuf[r] = matvec_row_dot(tu, start + r);
      }

      float *dst = (prep_q8k && n == 256u) ? gbuf : (out + start);
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        silu_mul_avx512(dst, gbuf, ubuf, n);
      } else if (use_avx2 && use_fma) {
        silu_mul_avx2(dst, gbuf, ubuf, n);
      } else
#endif
      {
        for (unsigned i = 0; i < n; i++)
          dst[i] = silu_f(gbuf[i]) * ubuf[i];
      }
      if (prep_q8k && n == 256u) {
        prepare_q8_k_block(dst, &act_q8_k_alt[start >> 8]);
      }
    }
  }
}

static void matvec_swiglu_worker(unsigned tid) {
  matvec_swiglu_worker_direct(tid, mv_tensor, mv_tensor2, mv_output,
                              mv_swiglu_prep_q8k);
}
#else
extern void matvec_swiglu_worker_direct(unsigned tid, Tensor tg, Tensor tu,
                                        float *out, int prep_q8k);
#endif

static inline void smp_barrier_reset_swap_q8k(unsigned *local_sense) {
  if (!ap_workers) {
    ap_next = 0u;
    BlockQ8K *tmp = act_q8_k;
    act_q8_k = act_q8_k_alt;
    act_q8_k_alt = tmp;
    return;
  }
  unsigned target = ap_workers + 1u;
  unsigned next_sense = *local_sense ^ 1u;
  *local_sense = next_sense;
  if (__atomic_add_fetch(&ap_bar_count, 1u, __ATOMIC_ACQ_REL) == target) {
    BlockQ8K *tmp = act_q8_k;
    act_q8_k = act_q8_k_alt;
    act_q8_k_alt = tmp;
    __atomic_store_n(&ap_next, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ap_bar_count, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ap_bar_sense, next_sense, __ATOMIC_RELEASE);
    return;
  }
  while (__atomic_load_n(&ap_bar_sense, __ATOMIC_ACQUIRE) != next_sense) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
}

#if AIAH_DEF_MAIN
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
#if AIAH_DEF_MAIN
AIAH_API Tensor mv_multi_t[4];
AIAH_API float *mv_multi_out[4];
AIAH_API unsigned mv_multi_count;
AIAH_API unsigned mv_multi_offsets[5];

__attribute__((noinline)) AIAH_API void matvec_multi_worker(unsigned tid) {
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
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_strided_avx512_vnni(p0, row_bytes, t.width, np0,
                                               row_bytes, &out[r]);
          }
          for (; r < r_end; r++)
            out[r] = dot_q6_k_avx512_vnni_bx(base + (size_t)r * row_bytes,
                                             act_q8_k, t.width);
        } else if (use_avx2 && use_fma && use_f16c) {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_avx2(p0, row_bytes, t.width, np0, row_bytes,
                                &out[r]);
          }
          for (; r < r_end; r++)
            out[r] = dot_q6_k_avx2_bx(base + (size_t)r * row_bytes, act_q8_k,
                                      t.width);
        } else
#endif
        {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                              p0 + row_bytes * 3u, t.width, np0, row_bytes,
                              &out[r], &out[r + 1u], &out[r + 2u],
                              &out[r + 3u]);
          }
          for (; r < r_end; r++)
            out[r] = dot_q6_k(base + (size_t)r * row_bytes, t.width);
        }
        idx = sub_end;
        continue;
      }
      if (t.type == GGML_TYPE_Q6_K_TILE4) {
        while (r < r_end && (r & 3u) != 0u) {
          out[r] = matvec_row_dot(t, r);
          r++;
        }
        for (; r + 3u < r_end; r += 4u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          const Q6kTile4Blk *nblk =
              (r + 7u < r_end)
                  ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                  : (const Q6kTile4Blk *)0;
          dot_q6_k_tile4_1tok_4rows(blk, t.width, nblk, &out[r]);
        }
        for (; r < r_end; r++)
          out[r] = matvec_row_dot(t, r);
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
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q5_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &out[r], &out[r + 1u],
                         &out[r + 2u], &out[r + 3u]);
        }
        for (; r < r_end; r++)
          out[r] = dot_q5_k(base + (size_t)r * row_bytes, t.width);
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q8_0_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                            p0 + row_bytes * 3u, t.width, np0, row_bytes,
                            &out[r], &out[r + 1u], &out[r + 2u], &out[r + 3u]);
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
#if AIAH_ENABLE_Q4_0
      if (t.type == GGML_TYPE_Q4_0_4X8) {
        matvec_q4_0_4x8_range_at(base, row_bytes, r, r_end, t.width, act_q8_0,
                                 act_q8_0_4x8, act_q8_0_scale, act_q8_0_xsum,
                                 out);
        idx = sub_end;
        continue;
      }
      if (t.type == GGML_TYPE_Q4_0) {
        matvec_q4_0_range_at(base, row_bytes, r, r_end, t.width, act_q8_0,
                             act_q8_0_scale, act_q8_0_xsum, out);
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
#else
extern Tensor mv_multi_t[4];
extern float *mv_multi_out[4];
extern unsigned mv_multi_count;
extern unsigned mv_multi_offsets[5];
extern void matvec_multi_worker(unsigned tid);
#endif

#if AIAH_ENABLE_BATCH_PREFILL
#if AIAH_DEF_MAIN
AIAH_API unsigned mv_batch_n;
AIAH_API unsigned mv_batch_stride;
AIAH_API unsigned mv_multi_strides[4];
#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
// Per-vCPU L2-resident 256-row SwiGLU staging buffer (64 KiB/vCPU): shared
// across native AVX-512 and AVX2 SwiGLU workers (single BSS allocation).
AIAH_API float swiglu_blk_buf[MAX_WORKERS + 1u][AIAH_PREFILL_BATCH][256]
    __attribute__((aligned(64)));
#endif
#else
extern unsigned mv_batch_n;
extern unsigned mv_batch_stride;
extern unsigned mv_multi_strides[4];
#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
extern float swiglu_blk_buf[MAX_WORKERS + 1u][AIAH_PREFILL_BATCH][256];
#endif
#endif

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
static inline void swap_q8k_batch_banks(void) {
  int8_t (*tmp_qs)[AIAH_Q8K_QS_STRIDE][256] = act_q8_k_qs;
  act_q8_k_qs = act_q8_k_qs_alt;
  act_q8_k_qs_alt = tmp_qs;
  int16_t (*tmp_bs)[AIAH_PREFILL_BATCH][16] = act_q8_k_bsums;
  act_q8_k_bsums = act_q8_k_bsums_alt;
  act_q8_k_bsums_alt = tmp_bs;
  float (*tmp_d)[AIAH_PREFILL_BATCH] = act_q8_k_batch_d;
  act_q8_k_batch_d = act_q8_k_batch_d_alt;
  act_q8_k_batch_d_alt = tmp_d;
}

static inline void smp_barrier_reset_swap_q8k_batch(unsigned *local_sense) {
  if (!ap_workers) {
    ap_next = 0u;
    swap_q8k_batch_banks();
    return;
  }
  unsigned target = ap_workers + 1u;
  unsigned next_sense = *local_sense ^ 1u;
  *local_sense = next_sense;
  if (__atomic_add_fetch(&ap_bar_count, 1u, __ATOMIC_ACQ_REL) == target) {
    swap_q8k_batch_banks();
    __atomic_store_n(&ap_next, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ap_bar_count, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ap_bar_sense, next_sense, __ATOMIC_RELEASE);
    return;
  }
  while (__atomic_load_n(&ap_bar_sense, __ATOMIC_ACQUIRE) != next_sense) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
}
#endif

// Batched LM head for lossless speculative verification (batch_n <= 64):
// streams the 521 MiB token_embd matrix ONCE across all batch_n tokens,
// computing exact parallel argmax + NaN detection per slot and optionally
// writing slot 0's full logits into slot0_logits (for grammar/budget fallback).
enum { QUANT_SPEC_MAX_BATCH = 64 };
#define MV_LM_MAX_RUNNER_UPS 3u
typedef struct {
  volatile unsigned val;
  uint8_t pad[60];
} MvLmActiveLimitLine;
_Static_assert(sizeof(MvLmActiveLimitLine) == 64u,
               "MvLmActiveLimitLine must be 64 bytes");
typedef struct {
  uint64_t val;
  uint8_t pad[56];
} MvLmSlotPruneLine;
_Static_assert(sizeof(MvLmSlotPruneLine) == 64u,
               "MvLmSlotPruneLine must be 64 bytes");
#if AIAH_DEF_MAIN
AIAH_API unsigned mv_lm_batch_n;
AIAH_API int mv_lm_ignore_eos;
AIAH_API float *mv_lm_slot0_logits;
AIAH_API int mv_lm_slot0_has_i8;
AIAH_API unsigned mv_lm_best_id[QUANT_SPEC_MAX_BATCH];
AIAH_API float mv_lm_best_val[QUANT_SPEC_MAX_BATCH];
AIAH_API float mv_lm_second_val[QUANT_SPEC_MAX_BATCH];
AIAH_API float mv_lm_slot_margin[QUANT_SPEC_MAX_BATCH];
AIAH_API int mv_lm_found[QUANT_SPEC_MAX_BATCH];
AIAH_API int mv_lm_nan[QUANT_SPEC_MAX_BATCH];
// B3 Exact Early-Mismatch Slot Pruning state:
// active_limit shrinks monotonically whenever any vCPU proves argmax[b] != draft[b].
// Isolated on its own 64-byte cache line so relaxed loads/CAS never false-share
// with mv_lm_prune_start/end or mv_lm_draft_*.
AIAH_API MvLmActiveLimitLine mv_lm_active_limit_line
#ifndef AIAH_HOST_TEST
    __asm__("mv_lm_active_limit")
#endif
    __attribute__((aligned(64)));
// Per-slot B3 suffix pruning bitmask for SAMPLER_MULTIREQ (own 64-byte line):
// once slot r's token off+j is beaten by a row scoring above draft[r][j],
// mv_lm_prune_suffix_mask[off+j] (bits off+j+1..off+cnt-1) is OR'd in.
AIAH_API MvLmSlotPruneLine mv_lm_slot_prune_line
#ifndef AIAH_HOST_TEST
    __asm__("mv_lm_slot_prune")
#endif
    __attribute__((aligned(64)));
AIAH_API int mv_lm_multireq_prune_mode = 0;
AIAH_API uint64_t mv_lm_prune_suffix_mask[QUANT_SPEC_MAX_BATCH];
AIAH_API unsigned mv_lm_prune_start;
AIAH_API unsigned mv_lm_prune_end;
AIAH_API unsigned mv_lm_draft_tok[QUANT_SPEC_MAX_BATCH];
AIAH_API float mv_lm_draft_logit[QUANT_SPEC_MAX_BATCH];
AIAH_API int mv_lm_draft_valid[QUANT_SPEC_MAX_BATCH];
AIAH_API unsigned mv_lm_runner_up[QUANT_SPEC_MAX_BATCH][MV_LM_MAX_RUNNER_UPS];
AIAH_API uint8_t mv_lm_runner_up_count[QUANT_SPEC_MAX_BATCH];
AIAH_API unsigned mv_lm_recent_ids[16];
AIAH_API unsigned mv_lm_recent_pos;
// F3 Exact Grammar Subset & Forced-Slot Skip hooks (default 0 -> no-op):
AIAH_API uint64_t mv_lm_forced_skip_mask = 0ull;
AIAH_API const uint32_t *mv_lm_subset_ids = (const uint32_t *)0;
AIAH_API unsigned mv_lm_subset_count = 0u;
#else
extern unsigned mv_lm_batch_n;
extern int mv_lm_ignore_eos;
extern float *mv_lm_slot0_logits;
extern int mv_lm_slot0_has_i8;
extern unsigned mv_lm_best_id[QUANT_SPEC_MAX_BATCH];
extern float mv_lm_best_val[QUANT_SPEC_MAX_BATCH];
extern float mv_lm_second_val[QUANT_SPEC_MAX_BATCH];
extern float mv_lm_slot_margin[QUANT_SPEC_MAX_BATCH];
extern int mv_lm_found[QUANT_SPEC_MAX_BATCH];
extern int mv_lm_nan[QUANT_SPEC_MAX_BATCH];
extern MvLmActiveLimitLine mv_lm_active_limit_line
#ifndef AIAH_HOST_TEST
    __asm__("mv_lm_active_limit")
#endif
    ;
extern MvLmSlotPruneLine mv_lm_slot_prune_line
#ifndef AIAH_HOST_TEST
    __asm__("mv_lm_slot_prune")
#endif
    ;
extern int mv_lm_multireq_prune_mode;
extern uint64_t mv_lm_prune_suffix_mask[QUANT_SPEC_MAX_BATCH];
extern unsigned mv_lm_prune_start;
extern unsigned mv_lm_prune_end;
extern unsigned mv_lm_draft_tok[QUANT_SPEC_MAX_BATCH];
extern float mv_lm_draft_logit[QUANT_SPEC_MAX_BATCH];
extern int mv_lm_draft_valid[QUANT_SPEC_MAX_BATCH];
extern unsigned mv_lm_runner_up[QUANT_SPEC_MAX_BATCH][MV_LM_MAX_RUNNER_UPS];
extern uint8_t mv_lm_runner_up_count[QUANT_SPEC_MAX_BATCH];
extern unsigned mv_lm_recent_ids[16];
extern unsigned mv_lm_recent_pos;
extern uint64_t mv_lm_forced_skip_mask;
extern const uint32_t *mv_lm_subset_ids;
extern unsigned mv_lm_subset_count;
#endif
#define mv_lm_active_limit (mv_lm_active_limit_line.val)
#define mv_lm_slot_prune (mv_lm_slot_prune_line.val)

static inline void mv_lm_clear_runner_ups(unsigned n) {
  if (n > QUANT_SPEC_MAX_BATCH)
    n = QUANT_SPEC_MAX_BATCH;
  for (unsigned b = 0u; b < n; b++)
    mv_lm_runner_up_count[b] = 0u;
}

static inline void lm_shrink_active_limit(unsigned new_lim) {
  unsigned old_lim = __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
  while (new_lim < old_lim) {
    if (__atomic_compare_exchange_n(&mv_lm_active_limit, &old_lim, new_lim, 1,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      break;
  }
}

static inline uint64_t lm_cur_skip_mask(uint64_t forced_skip) {
  if (__builtin_expect(mv_lm_multireq_prune_mode == 0, 1))
    return forced_skip;
  return forced_skip | __atomic_load_n(&mv_lm_slot_prune, __ATOMIC_RELAXED);
}

static inline unsigned lm_effective_cur_n(unsigned cur_n,
                                          uint64_t forced_skip) {
  if (__builtin_expect(forced_skip == 0ull, 1) || cur_n == 0u)
    return cur_n;
  uint64_t mask = (cur_n >= 64u) ? ~0ull : ((1ull << cur_n) - 1ull);
  uint64_t rem = mask & ~forced_skip;
  if (!rem)
    return 0u;
  return 64u - (unsigned)__builtin_clzll(rem);
}

static inline unsigned lm_compact_active_lanes(unsigned cur_n,
                                               uint64_t skip_mask,
                                               uint8_t active_idx[16]) {
  if (cur_n == 0u)
    return 0u;
  unsigned lim = cur_n > 16u ? 16u : cur_n;
  uint64_t mask = (1ull << lim) - 1ull;
  uint64_t rem = mask & ~skip_mask;
  unsigned cnt = 0u;
  while (rem) {
    unsigned bit = (unsigned)__builtin_ctzll(rem);
    active_idx[cnt++] = (uint8_t)bit;
    rem &= rem - 1ull;
  }
  uint8_t pad = cnt > 0u ? active_idx[0] : 0u;
  for (unsigned k = cnt; k < 16u; k++)
    active_idx[k] = pad;
  return cnt;
}

// Compacts arbitrary active lanes across 0..cur_n-1 (cur_n <= 64) into
// active_idx[0..15] whenever popcount(active) <= 16. Returns popcount(active)
// (0 if all skipped; > 16 if uncompactable into a 16-lane tile).
static inline unsigned lm_compact_active_lanes_le16(unsigned cur_n,
                                                    uint64_t skip_mask,
                                                    uint8_t active_idx[16]) {
  if (cur_n == 0u)
    return 0u;
  uint64_t mask = (cur_n >= 64u) ? ~0ull : ((1ull << cur_n) - 1ull);
  uint64_t rem = mask & ~skip_mask;
  unsigned cnt = (unsigned)__builtin_popcountll(rem);
  if (cnt == 0u || cnt > 16u)
    return cnt;
  unsigned out = 0u;
  while (rem) {
    unsigned bit = (unsigned)__builtin_ctzll(rem);
    active_idx[out++] = (uint8_t)bit;
    rem &= rem - 1ull;
  }
  uint8_t pad = active_idx[0];
  for (unsigned k = out; k < 16u; k++)
    active_idx[k] = pad;
  return out;
}

static inline unsigned lm_check_prune(unsigned cur_n, uint64_t forced_skip,
                                      const unsigned *local_id,
                                      const float *local_val,
                                      const int *local_found) {
  unsigned p_start = mv_lm_prune_start;
  unsigned p_end = mv_lm_prune_end;
  if (cur_n <= 1u || p_start >= p_end)
    return cur_n;
  if (__builtin_expect(mv_lm_multireq_prune_mode != 0, 0)) {
    uint64_t slot_prune = __atomic_load_n(&mv_lm_slot_prune, __ATOMIC_RELAXED);
    uint64_t eff_skip = forced_skip | slot_prune;
    unsigned lim = (p_end < cur_n) ? p_end : cur_n;
    for (unsigned b = p_start; b < lim; b++) {
      uint64_t smask = mv_lm_prune_suffix_mask[b];
      if (!smask || ((eff_skip >> b) & 1ull) ||
          ((slot_prune & smask) == smask) || !mv_lm_draft_valid[b] ||
          !local_found[b])
        continue;
      unsigned dtok = mv_lm_draft_tok[b];
      if (local_id[b] == dtok)
        continue;
      float dval = mv_lm_draft_logit[b];
      if (local_val[b] > dval ||
          (local_val[b] == dval && local_id[b] < dtok)) {
        slot_prune =
            __atomic_fetch_or(&mv_lm_slot_prune, smask, __ATOMIC_RELAXED) |
            smask;
        eff_skip = forced_skip | slot_prune;
      }
    }
    return lm_effective_cur_n(cur_n, eff_skip);
  }
  if (p_end > cur_n - 1u)
    p_end = cur_n - 1u;
  for (unsigned b = p_start; b < p_end; b++) {
    if (((forced_skip >> b) & 1ull) || !mv_lm_draft_valid[b] || !local_found[b])
      continue;
    unsigned dtok = mv_lm_draft_tok[b];
    if (local_id[b] == dtok)
      continue;
    float dval = mv_lm_draft_logit[b];
    if (local_val[b] > dval || (local_val[b] == dval && local_id[b] < dtok)) {
      unsigned new_lim = b + 1u;
      lm_shrink_active_limit(new_lim);
      return new_lim;
    }
  }
  return cur_n;
}

// ============================================================================
// Native AVX-512 batch & LM-head workers (compiled in quant_avx512.c with
// -mtune=icelake-server, zero cross-TU calls to AVX-512 dot kernels).
// ============================================================================
#ifndef AIAH_HOST_TEST
#if AIAH_DEF_AVX512
__attribute__((noinline, target("avx512f"))) static void
store_tile16_avx512(const float tile[][AIAH_PREFILL_BATCH], float *out,
                    unsigned stride, unsigned col_off, unsigned batch_n) {
  unsigned b = 0u;
  for (; b + 15u < batch_n; b += 16u) {
    __m512 r0 = _mm512_loadu_ps(&tile[0][b]);
    __m512 r1 = _mm512_loadu_ps(&tile[1][b]);
    __m512 r2 = _mm512_loadu_ps(&tile[2][b]);
    __m512 r3 = _mm512_loadu_ps(&tile[3][b]);
    __m512 t0 = _mm512_unpacklo_ps(r0, r1);
    __m512 t1 = _mm512_unpackhi_ps(r0, r1);
    __m512 t2 = _mm512_unpacklo_ps(r2, r3);
    __m512 t3 = _mm512_unpackhi_ps(r2, r3);
    __m512 s0 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s1 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s2 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s3 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

    __m512 r4 = _mm512_loadu_ps(&tile[4][b]);
    __m512 r5 = _mm512_loadu_ps(&tile[5][b]);
    __m512 r6 = _mm512_loadu_ps(&tile[6][b]);
    __m512 r7 = _mm512_loadu_ps(&tile[7][b]);
    __m512 t4 = _mm512_unpacklo_ps(r4, r5);
    __m512 t5 = _mm512_unpackhi_ps(r4, r5);
    __m512 t6 = _mm512_unpacklo_ps(r6, r7);
    __m512 t7 = _mm512_unpackhi_ps(r6, r7);
    __m512 s4 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s5 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s6 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s7 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    __m512 r8 = _mm512_loadu_ps(&tile[8][b]);
    __m512 r9 = _mm512_loadu_ps(&tile[9][b]);
    __m512 r10 = _mm512_loadu_ps(&tile[10][b]);
    __m512 r11 = _mm512_loadu_ps(&tile[11][b]);
    __m512 t8 = _mm512_unpacklo_ps(r8, r9);
    __m512 t9 = _mm512_unpackhi_ps(r8, r9);
    __m512 t10 = _mm512_unpacklo_ps(r10, r11);
    __m512 t11 = _mm512_unpackhi_ps(r10, r11);
    __m512 s8 = _mm512_shuffle_ps(t8, t10, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s9 = _mm512_shuffle_ps(t8, t10, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s10 = _mm512_shuffle_ps(t9, t11, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s11 = _mm512_shuffle_ps(t9, t11, _MM_SHUFFLE(3, 2, 3, 2));

    __m512 r12 = _mm512_loadu_ps(&tile[12][b]);
    __m512 r13 = _mm512_loadu_ps(&tile[13][b]);
    __m512 r14 = _mm512_loadu_ps(&tile[14][b]);
    __m512 r15 = _mm512_loadu_ps(&tile[15][b]);
    __m512 t12 = _mm512_unpacklo_ps(r12, r13);
    __m512 t13 = _mm512_unpackhi_ps(r12, r13);
    __m512 t14 = _mm512_unpacklo_ps(r14, r15);
    __m512 t15 = _mm512_unpackhi_ps(r14, r15);
    __m512 s12 = _mm512_shuffle_ps(t12, t14, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s13 = _mm512_shuffle_ps(t12, t14, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s14 = _mm512_shuffle_ps(t13, t15, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s15 = _mm512_shuffle_ps(t13, t15, _MM_SHUFFLE(3, 2, 3, 2));

    float *d0 = out + (size_t)b * stride + col_off;
#define ST16_EMIT4(sa_, sb_, sc_, sd_, off_)                                   \
  do {                                                                         \
    __m512 u0_ = _mm512_shuffle_f32x4((sa_), (sb_), 0x88);                     \
    __m512 u1_ = _mm512_shuffle_f32x4((sa_), (sb_), 0xdd);                     \
    __m512 u2_ = _mm512_shuffle_f32x4((sc_), (sd_), 0x88);                     \
    __m512 u3_ = _mm512_shuffle_f32x4((sc_), (sd_), 0xdd);                     \
    _mm512_storeu_ps(d0 + (size_t)((off_) + 0u) * stride,                      \
                     _mm512_shuffle_f32x4(u0_, u2_, 0x88));                    \
    _mm512_storeu_ps(d0 + (size_t)((off_) + 4u) * stride,                      \
                     _mm512_shuffle_f32x4(u1_, u3_, 0x88));                    \
    _mm512_storeu_ps(d0 + (size_t)((off_) + 8u) * stride,                      \
                     _mm512_shuffle_f32x4(u0_, u2_, 0xdd));                    \
    _mm512_storeu_ps(d0 + (size_t)((off_) + 12u) * stride,                     \
                     _mm512_shuffle_f32x4(u1_, u3_, 0xdd));                    \
  } while (0)
    ST16_EMIT4(s0, s4, s8, s12, 0u);
    ST16_EMIT4(s1, s5, s9, s13, 1u);
    ST16_EMIT4(s2, s6, s10, s14, 2u);
    ST16_EMIT4(s3, s7, s11, s15, 3u);
#undef ST16_EMIT4
  }
  for (; b + 3u < batch_n; b += 4u) {
    __m512 r0 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[0][b])),
                               _mm_loadu_ps(&tile[4][b]), 1),
            _mm_loadu_ps(&tile[8][b]), 2),
        _mm_loadu_ps(&tile[12][b]), 3);
    __m512 r1 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[1][b])),
                               _mm_loadu_ps(&tile[5][b]), 1),
            _mm_loadu_ps(&tile[9][b]), 2),
        _mm_loadu_ps(&tile[13][b]), 3);
    __m512 r2 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[2][b])),
                               _mm_loadu_ps(&tile[6][b]), 1),
            _mm_loadu_ps(&tile[10][b]), 2),
        _mm_loadu_ps(&tile[14][b]), 3);
    __m512 r3 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[3][b])),
                               _mm_loadu_ps(&tile[7][b]), 1),
            _mm_loadu_ps(&tile[11][b]), 2),
        _mm_loadu_ps(&tile[15][b]), 3);
    __m512 t0 = _mm512_unpacklo_ps(r0, r1);
    __m512 t1 = _mm512_unpackhi_ps(r0, r1);
    __m512 t2 = _mm512_unpacklo_ps(r2, r3);
    __m512 t3 = _mm512_unpackhi_ps(r2, r3);
    float *d0 = out + (size_t)b * stride + col_off;
    _mm512_storeu_ps(d0 + (size_t)0 * stride,
                     _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)));
    _mm512_storeu_ps(d0 + (size_t)1 * stride,
                     _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)));
    _mm512_storeu_ps(d0 + (size_t)2 * stride,
                     _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)));
    _mm512_storeu_ps(d0 + (size_t)3 * stride,
                     _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)));
  }
  for (; b < batch_n; b++) {
    float *dst = out + (size_t)b * stride + col_off;
    for (unsigned rr = 0u; rr < 16u; rr++)
      dst[rr] = tile[rr][b];
  }
}

__attribute__((noinline, target("avx512f,avx512vl"))) static void
store_tile8_avx512(const float tile[][AIAH_PREFILL_BATCH], float *out,
                   unsigned stride, unsigned col_off, unsigned batch_n) {
  unsigned b = 0u;
  for (; b + 7u < batch_n; b += 8u) {
    __m256 r0 = _mm256_loadu_ps(&tile[0][b]);
    __m256 r1 = _mm256_loadu_ps(&tile[1][b]);
    __m256 r2 = _mm256_loadu_ps(&tile[2][b]);
    __m256 r3 = _mm256_loadu_ps(&tile[3][b]);
    __m256 r4 = _mm256_loadu_ps(&tile[4][b]);
    __m256 r5 = _mm256_loadu_ps(&tile[5][b]);
    __m256 r6 = _mm256_loadu_ps(&tile[6][b]);
    __m256 r7 = _mm256_loadu_ps(&tile[7][b]);
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    float *d0 = out + (size_t)b * stride + col_off;
    _mm256_storeu_ps(d0 + (size_t)0 * stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(d0 + (size_t)1 * stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(d0 + (size_t)2 * stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(d0 + (size_t)3 * stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(d0 + (size_t)4 * stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(d0 + (size_t)5 * stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(d0 + (size_t)6 * stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(d0 + (size_t)7 * stride, _mm256_permute2f128_ps(s3, s7, 0x31));
  }
  if (b + 3u < batch_n) {
    __m256 r04 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[0][b])),
        _mm_loadu_ps(&tile[4][b]), 1);
    __m256 r15 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[1][b])),
        _mm_loadu_ps(&tile[5][b]), 1);
    __m256 r26 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[2][b])),
        _mm_loadu_ps(&tile[6][b]), 1);
    __m256 r37 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[3][b])),
        _mm_loadu_ps(&tile[7][b]), 1);
    __m256 t0 = _mm256_unpacklo_ps(r04, r15);
    __m256 t1 = _mm256_unpackhi_ps(r04, r15);
    __m256 t2 = _mm256_unpacklo_ps(r26, r37);
    __m256 t3 = _mm256_unpackhi_ps(r26, r37);
    float *d0 = out + (size_t)b * stride + col_off;
    _mm256_storeu_ps(d0 + (size_t)0 * stride,
                     _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)));
    _mm256_storeu_ps(d0 + (size_t)1 * stride,
                     _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)));
    _mm256_storeu_ps(d0 + (size_t)2 * stride,
                     _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)));
    _mm256_storeu_ps(d0 + (size_t)3 * stride,
                     _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)));
    b += 4u;
  }
  for (; b < batch_n; b++) {
    float *dst = out + (size_t)b * stride + col_off;
    for (unsigned rr = 0u; rr < 8u; rr++)
      dst[rr] = tile[rr][b];
  }
}

// 0-ULP residual-accumulating 16-row tile store: out[b*stride + col_off + rr]
// += tile[rr][b] in-register via AVX-512 vaddps (-ffp-contract=off).
__attribute__((noinline, target("avx512f"))) static void
store_tile16_add_avx512(const float tile[][AIAH_PREFILL_BATCH], float *out,
                        unsigned stride, unsigned col_off, unsigned batch_n) {
  unsigned b = 0u;
  for (; b + 15u < batch_n; b += 16u) {
    __m512 r0 = _mm512_loadu_ps(&tile[0][b]);
    __m512 r1 = _mm512_loadu_ps(&tile[1][b]);
    __m512 r2 = _mm512_loadu_ps(&tile[2][b]);
    __m512 r3 = _mm512_loadu_ps(&tile[3][b]);
    __m512 t0 = _mm512_unpacklo_ps(r0, r1);
    __m512 t1 = _mm512_unpackhi_ps(r0, r1);
    __m512 t2 = _mm512_unpacklo_ps(r2, r3);
    __m512 t3 = _mm512_unpackhi_ps(r2, r3);
    __m512 s0 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s1 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s2 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s3 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

    __m512 r4 = _mm512_loadu_ps(&tile[4][b]);
    __m512 r5 = _mm512_loadu_ps(&tile[5][b]);
    __m512 r6 = _mm512_loadu_ps(&tile[6][b]);
    __m512 r7 = _mm512_loadu_ps(&tile[7][b]);
    __m512 t4 = _mm512_unpacklo_ps(r4, r5);
    __m512 t5 = _mm512_unpackhi_ps(r4, r5);
    __m512 t6 = _mm512_unpacklo_ps(r6, r7);
    __m512 t7 = _mm512_unpackhi_ps(r6, r7);
    __m512 s4 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s5 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s6 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s7 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    __m512 r8 = _mm512_loadu_ps(&tile[8][b]);
    __m512 r9 = _mm512_loadu_ps(&tile[9][b]);
    __m512 r10 = _mm512_loadu_ps(&tile[10][b]);
    __m512 r11 = _mm512_loadu_ps(&tile[11][b]);
    __m512 t8 = _mm512_unpacklo_ps(r8, r9);
    __m512 t9 = _mm512_unpackhi_ps(r8, r9);
    __m512 t10 = _mm512_unpacklo_ps(r10, r11);
    __m512 t11 = _mm512_unpackhi_ps(r10, r11);
    __m512 s8 = _mm512_shuffle_ps(t8, t10, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s9 = _mm512_shuffle_ps(t8, t10, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s10 = _mm512_shuffle_ps(t9, t11, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s11 = _mm512_shuffle_ps(t9, t11, _MM_SHUFFLE(3, 2, 3, 2));

    __m512 r12 = _mm512_loadu_ps(&tile[12][b]);
    __m512 r13 = _mm512_loadu_ps(&tile[13][b]);
    __m512 r14 = _mm512_loadu_ps(&tile[14][b]);
    __m512 r15 = _mm512_loadu_ps(&tile[15][b]);
    __m512 t12 = _mm512_unpacklo_ps(r12, r13);
    __m512 t13 = _mm512_unpackhi_ps(r12, r13);
    __m512 t14 = _mm512_unpacklo_ps(r14, r15);
    __m512 t15 = _mm512_unpackhi_ps(r14, r15);
    __m512 s12 = _mm512_shuffle_ps(t12, t14, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s13 = _mm512_shuffle_ps(t12, t14, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 s14 = _mm512_shuffle_ps(t13, t15, _MM_SHUFFLE(1, 0, 1, 0));
    __m512 s15 = _mm512_shuffle_ps(t13, t15, _MM_SHUFFLE(3, 2, 3, 2));

    float *d0 = out + (size_t)b * stride + col_off;
#define ST16_ADD_EMIT4(sa_, sb_, sc_, sd_, off_)                               \
  do {                                                                         \
    __m512 u0_ = _mm512_shuffle_f32x4((sa_), (sb_), 0x88);                     \
    __m512 u1_ = _mm512_shuffle_f32x4((sa_), (sb_), 0xdd);                     \
    __m512 u2_ = _mm512_shuffle_f32x4((sc_), (sd_), 0x88);                     \
    __m512 u3_ = _mm512_shuffle_f32x4((sc_), (sd_), 0xdd);                     \
    float *p0_ = d0 + (size_t)((off_) + 0u) * stride;                          \
    float *p4_ = d0 + (size_t)((off_) + 4u) * stride;                          \
    float *p8_ = d0 + (size_t)((off_) + 8u) * stride;                          \
    float *p12_ = d0 + (size_t)((off_) + 12u) * stride;                        \
    _mm512_storeu_ps(p0_, _mm512_add_ps(_mm512_loadu_ps(p0_),                  \
                                        _mm512_shuffle_f32x4(u0_, u2_, 0x88)));\
    _mm512_storeu_ps(p4_, _mm512_add_ps(_mm512_loadu_ps(p4_),                  \
                                        _mm512_shuffle_f32x4(u1_, u3_, 0x88)));\
    _mm512_storeu_ps(p8_, _mm512_add_ps(_mm512_loadu_ps(p8_),                  \
                                        _mm512_shuffle_f32x4(u0_, u2_, 0xdd)));\
    _mm512_storeu_ps(p12_,                                                     \
                     _mm512_add_ps(_mm512_loadu_ps(p12_),                      \
                                   _mm512_shuffle_f32x4(u1_, u3_, 0xdd)));     \
  } while (0)
    ST16_ADD_EMIT4(s0, s4, s8, s12, 0u);
    ST16_ADD_EMIT4(s1, s5, s9, s13, 1u);
    ST16_ADD_EMIT4(s2, s6, s10, s14, 2u);
    ST16_ADD_EMIT4(s3, s7, s11, s15, 3u);
#undef ST16_ADD_EMIT4
  }
  for (; b + 3u < batch_n; b += 4u) {
    __m512 r0 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[0][b])),
                               _mm_loadu_ps(&tile[4][b]), 1),
            _mm_loadu_ps(&tile[8][b]), 2),
        _mm_loadu_ps(&tile[12][b]), 3);
    __m512 r1 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[1][b])),
                               _mm_loadu_ps(&tile[5][b]), 1),
            _mm_loadu_ps(&tile[9][b]), 2),
        _mm_loadu_ps(&tile[13][b]), 3);
    __m512 r2 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[2][b])),
                               _mm_loadu_ps(&tile[6][b]), 1),
            _mm_loadu_ps(&tile[10][b]), 2),
        _mm_loadu_ps(&tile[14][b]), 3);
    __m512 r3 = _mm512_insertf32x4(
        _mm512_insertf32x4(
            _mm512_insertf32x4(_mm512_castps128_ps512(_mm_loadu_ps(&tile[3][b])),
                               _mm_loadu_ps(&tile[7][b]), 1),
            _mm_loadu_ps(&tile[11][b]), 2),
        _mm_loadu_ps(&tile[15][b]), 3);
    __m512 t0 = _mm512_unpacklo_ps(r0, r1);
    __m512 t1 = _mm512_unpackhi_ps(r0, r1);
    __m512 t2 = _mm512_unpacklo_ps(r2, r3);
    __m512 t3 = _mm512_unpackhi_ps(r2, r3);
    float *d0 = out + (size_t)b * stride + col_off;
    float *p0 = d0 + (size_t)0 * stride;
    float *p1 = d0 + (size_t)1 * stride;
    float *p2 = d0 + (size_t)2 * stride;
    float *p3 = d0 + (size_t)3 * stride;
    _mm512_storeu_ps(
        p0, _mm512_add_ps(_mm512_loadu_ps(p0),
                          _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0))));
    _mm512_storeu_ps(
        p1, _mm512_add_ps(_mm512_loadu_ps(p1),
                          _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2))));
    _mm512_storeu_ps(
        p2, _mm512_add_ps(_mm512_loadu_ps(p2),
                          _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0))));
    _mm512_storeu_ps(
        p3, _mm512_add_ps(_mm512_loadu_ps(p3),
                          _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2))));
  }
  for (; b < batch_n; b++) {
    float *dst = out + (size_t)b * stride + col_off;
    for (unsigned rr = 0u; rr < 16u; rr++)
      dst[rr] += tile[rr][b];
  }
}

__attribute__((noinline)) AIAH_API void
matvec_batch_range_direct_avx512(Tensor t, unsigned r_start, unsigned r_end,
                                 float *out, unsigned out_row_base,
                                 unsigned stride, unsigned batch_n) {
  if (r_end > t.rows)
    r_end = t.rows;
  if (r_start >= r_end || batch_n == 0u)
    return;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  float vals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float vals1[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  unsigned r = r_start;
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K) {
    if (batch_n >= 2u && batch_n <= 16u) {
      float out4[16][4] __attribute__((aligned(16)));
      int u8_act = quant_batch_u8_act;
      if (u8_act) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
              p0, row_bytes, t.width, batch_n, np0, row_bytes,
              out + (r - out_row_base), stride);
        }
      } else {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q6_k_4rows_spec_i8_avx512_vnni(p0, row_bytes, t.width, batch_n,
                                             np0, row_bytes, out4);
          unsigned col = r - out_row_base;
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + col;
            dst[0] = out4[b][0];
            dst[1] = out4[b][1];
            dst[2] = out4[b][2];
            dst[3] = out4[b][3];
          }
        }
      }
    } else if (batch_n >= 17u) {
      float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
      for (; r + 15u < r_end; r += 16u) {
        dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes, row_bytes,
                                        16u, t.width, batch_n, tile);
        store_tile16_avx512(tile, out, stride, r - out_row_base, batch_n);
      }
      if (r + 7u < r_end) {
        dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes, row_bytes,
                                        8u, t.width, batch_n, tile);
        store_tile8_avx512(tile, out, stride, r - out_row_base, batch_n);
        r += 8u;
      }
    }
    for (; r + 1u < r_end; r += 2u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q6_k_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, batch_n,
                                       vals0, vals1);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++) {
        out[(size_t)b * stride + col + 0u] = vals0[b];
        out[(size_t)b * stride + col + 1u] = vals1[b];
      }
    }
    if (r < r_end) {
      dot_q6_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width, batch_n,
                                 vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
  if (t.type == GGML_TYPE_Q6_K_TILE4) {
    while (r < r_end && (r & 3u) != 0u) {
      const Q6kTile4Blk *blk =
          (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
      dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
      r++;
    }
#if AIAH_MULTI_TU
    if (__builtin_expect(use_amx_int8, 0) && batch_n >= 16u &&
        r + 7u < r_end) {
      float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
      for (; r + 15u < r_end; r += 16u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
        dot_q6_k_tile4_batch_amx_int8(blk, 16u, t.width, batch_n, tile);
        store_tile16_avx512(tile, out, stride, r - out_row_base, batch_n);
      }
      if (r + 7u < r_end) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
        dot_q6_k_tile4_batch_amx_int8(blk, 8u, t.width, batch_n, tile);
        store_tile8_avx512(tile, out, stride, r - out_row_base, batch_n);
        r += 8u;
      }
    }
#endif
    if (quant_batch_u8_act && batch_n >= 1u && batch_n <= 16u) {
      for (; r + 3u < r_end; r += 4u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
        const Q6kTile4Blk *nblk =
            (r + 7u < r_end)
                ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                : (const Q6kTile4Blk *)0;
        dot_q6_k_tile4_spec_u8_strided_avx512_vnni(
            blk, t.width, batch_n, nblk, out + (r - out_row_base), stride);
      }
    } else {
      for (; r + 3u < r_end; r += 4u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
        dot_q6_k_tile4_scalar(blk, t.width, batch_n, out + (r - out_row_base),
                              stride);
      }
    }
    for (; r < r_end; r++) {
      const Q6kTile4Blk *blk =
          (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
      dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q4_K) {
    for (; r + 3u < r_end; r += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      const uint8_t *np0 =
          (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
      dot_q4_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, batch_n, np0,
                                      row_bytes, out + (r - out_row_base),
                                      stride);
    }
    for (; r < r_end; r++) {
      dot_q4_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width, batch_n,
                                 vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q5_K
  if (t.type == GGML_TYPE_Q5_K) {
    for (; r + 3u < r_end; r += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      const uint8_t *np0 =
          (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
      dot_q5_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, batch_n, np0,
                                      row_bytes, out + (r - out_row_base),
                                      stride);
    }
    for (; r < r_end; r++) {
      dot_q5_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width, batch_n,
                                 vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (t.type == GGML_TYPE_Q8_0) {
    if (t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u) {
      if (batch_n >= 2u && batch_n <= 16u) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q8_0_4rows_spec_strided_avx512_vnni(
              p0, row_bytes, t.width, batch_n, np0, row_bytes,
              out + (r - out_row_base), stride);
        }
      } else if (batch_n >= 17u) {
        float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
        for (; r + 15u < r_end; r += 16u) {
          dot_q8_0_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                          row_bytes, 16u, t.width, batch_n,
                                          tile);
          store_tile16_avx512(tile, out, stride, r - out_row_base, batch_n);
        }
        if (r + 7u < r_end) {
          dot_q8_0_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                          row_bytes, 8u, t.width, batch_n,
                                          tile);
          store_tile8_avx512(tile, out, stride, r - out_row_base, batch_n);
          r += 8u;
        }
      }
      for (; r + 1u < r_end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q8_0_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, batch_n,
                                         vals0, vals1);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++) {
          out[(size_t)b * stride + col + 0u] = vals0[b];
          out[(size_t)b * stride + col + 1u] = vals1[b];
        }
      }
      if (r < r_end) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q8_0_2rows_batch_avx512_vnni(p0, p0, t.width, batch_n, vals0,
                                         vals1);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + col] = vals0[b];
      }
      return;
    }
    for (; r < r_end; r++) {
      const uint8_t *p = base + (size_t)r * row_bytes;
      unsigned col = r - out_row_base;
      unsigned b = 0u;
      for (; b + 3u < batch_n; b += 4u) {
        float o0, o1, o2, o3;
        dot_q8_0_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
        out[(size_t)(b + 0u) * stride + col] = o0;
        out[(size_t)(b + 1u) * stride + col] = o1;
        out[(size_t)(b + 2u) * stride + col] = o2;
        out[(size_t)(b + 3u) * stride + col] = o3;
      }
      for (; b < batch_n; b++)
        out[(size_t)b * stride + col] = dot_q8_0_at(p, t.width, b);
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q4_0
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = row_bytes * 4u;
    while (r < r_end && (r & 3u) != 0u) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_1row_batch_scalar(blks, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
      r++;
    }
    for (; r + 3u < r_end; r += 4u) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_4rows_batch_avx512_vnni(blks, t.width, batch_n,
                                           out + (r - out_row_base), stride);
    }
    for (; r < r_end; r++) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_1row_batch_scalar(blks, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
  if (t.type == GGML_TYPE_Q4_0) {
    for (; r + 3u < r_end; r += 4u) {
      dot_q4_0_4rows_batch_avx512_vnni(base + (size_t)r * row_bytes, row_bytes,
                                       t.width, batch_n,
                                       out + (r - out_row_base), stride);
    }
    for (; r + 1u < r_end; r += 2u) {
      dot_q4_0_2rows_batch_avx512_vnni(base + (size_t)r * row_bytes, row_bytes,
                                       t.width, batch_n,
                                       out + (r - out_row_base), stride);
    }
    for (; r < r_end; r++) {
      dot_q4_0_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width, batch_n,
                                 vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_BF16
  if (t.type == GGML_TYPE_BF16) {
    size_t row_u16 = row_bytes >> 1;
    for (; r + 3u < r_end; r += 4u) {
      dot_bf16_4rows_batch_avx512(
          (const uint16_t *)(base + (size_t)r * row_bytes), row_u16, t.width,
          batch_n, out + (r - out_row_base), stride);
    }
    for (; r < r_end; r++) {
      dot_bf16_batch_avx512((const uint16_t *)(base + (size_t)r * row_bytes),
                            t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
  fail();
}

__attribute__((noinline)) AIAH_API void
matvec_batch_worker_direct_avx512(unsigned tid, Tensor t, float *out,
                                  unsigned stride, unsigned batch_n) {
  unsigned rows = t.rows;
  unsigned chunk = rows > 4096u ? 64u : (rows <= 64u ? 8u : 32u);
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 16u, chunk, &did_static, &start, &end)) {
    matvec_batch_range_direct_avx512(t, start, end, out, 0u, stride, batch_n);
  }
}

__attribute__((noinline)) AIAH_API void
matvec_batch_add_worker_direct_avx512(unsigned tid, Tensor t, float *out,
                                      unsigned stride, unsigned batch_n) {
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
      if (batch_n >= 2u && batch_n <= 16u) {
        float tmp4[16][4] __attribute__((aligned(16)));
        int u8_act = quant_batch_u8_act;
        if (u8_act) {
          for (; r + 3u < end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                p0, row_bytes, t.width, batch_n, np0, row_bytes, &tmp4[0][0],
                4u);
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              _mm_storeu_ps(dst,
                            _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
            }
          }
        } else {
          for (; r + 3u < end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_spec_i8_avx512_vnni(p0, row_bytes, t.width, batch_n,
                                               np0, row_bytes, tmp4);
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              _mm_storeu_ps(dst,
                            _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
            }
          }
        }
      } else if (batch_n >= 17u) {
        float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
        for (; r + 15u < end; r += 16u) {
          dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                          row_bytes, 16u, t.width, batch_n,
                                          tile);
          store_tile16_add_avx512(tile, out, stride, r, batch_n);
        }
      }
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q6_k_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, batch_n,
                                         vals0, vals1);
        for (unsigned b = 0u; b < batch_n; b++) {
          out[(size_t)b * stride + r + 0u] += vals0[b];
          out[(size_t)b * stride + r + 1u] += vals1[b];
        }
      }
      if (r < end) {
        dot_q6_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                   batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
    if (t.type == GGML_TYPE_Q6_K_TILE4) {
      while (r < end && (r & 3u) != 0u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
        dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
        r++;
      }
#if AIAH_MULTI_TU
      if (__builtin_expect(use_amx_int8, 0) && batch_n >= 16u &&
          r + 15u < end) {
        float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
        for (; r + 15u < end; r += 16u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          dot_q6_k_tile4_batch_amx_int8(blk, 16u, t.width, batch_n, tile);
          store_tile16_add_avx512(tile, out, stride, r, batch_n);
        }
      }
#endif
      if (quant_batch_u8_act && batch_n >= 1u && batch_n <= 16u) {
        float tmp4[16][4] __attribute__((aligned(16)));
        for (; r + 3u < end; r += 4u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          const Q6kTile4Blk *nblk =
              (r + 7u < end)
                  ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                  : (const Q6kTile4Blk *)0;
          dot_q6_k_tile4_spec_u8_strided_avx512_vnni(blk, t.width, batch_n,
                                                     nblk, &tmp4[0][0], 4u);
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + r;
            _mm_storeu_ps(dst,
                          _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
          }
        }
      } else {
        for (; r + 3u < end; r += 4u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          dot_q6_k_tile4_scalar_add(blk, t.width, batch_n, out + r, stride);
        }
      }
      for (; r < end; r++) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
        dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      float tmp4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q4_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, batch_n, np0,
                                        row_bytes, &tmp4[0][0], 4u);
        for (unsigned b = 0u; b < batch_n; b++) {
          float *dst = out + (size_t)b * stride + r;
          _mm_storeu_ps(dst,
                        _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
        }
      }
      for (; r < end; r++) {
        dot_q4_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                   batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q5_K
    if (t.type == GGML_TYPE_Q5_K) {
      float tmp4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q5_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, batch_n, np0,
                                        row_bytes, &tmp4[0][0], 4u);
        for (unsigned b = 0u; b < batch_n; b++) {
          float *dst = out + (size_t)b * stride + r;
          _mm_storeu_ps(dst,
                        _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
        }
      }
      for (; r < end; r++) {
        dot_q5_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                   batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
      if (t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u) {
        if (batch_n >= 2u && batch_n <= 16u) {
          float tmp4[16][4] __attribute__((aligned(16)));
          for (; r + 3u < end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q8_0_4rows_spec_strided_avx512_vnni(
                p0, row_bytes, t.width, batch_n, np0, row_bytes, &tmp4[0][0],
                4u);
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              _mm_storeu_ps(dst,
                            _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
            }
          }
        } else if (batch_n >= 17u) {
          float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
          for (; r + 15u < end; r += 16u) {
            dot_q8_0_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                            row_bytes, 16u, t.width, batch_n,
                                            tile);
            store_tile16_add_avx512(tile, out, stride, r, batch_n);
          }
        }
        for (; r + 1u < end; r += 2u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q8_0_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, batch_n,
                                           vals0, vals1);
          for (unsigned b = 0u; b < batch_n; b++) {
            out[(size_t)b * stride + r + 0u] += vals0[b];
            out[(size_t)b * stride + r + 1u] += vals1[b];
          }
        }
        if (r < end) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q8_0_2rows_batch_avx512_vnni(p0, p0, t.width, batch_n, vals0,
                                           vals1);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] += vals0[b];
        }
        continue;
      }
      for (; r < end; r++) {
        const uint8_t *p = base + (size_t)r * row_bytes;
        unsigned b = 0u;
        for (; b + 3u < batch_n; b += 4u) {
          float o0, o1, o2, o3;
          dot_q8_0_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
          out[(size_t)(b + 0u) * stride + r] += o0;
          out[(size_t)(b + 1u) * stride + r] += o1;
          out[(size_t)(b + 2u) * stride + r] += o2;
          out[(size_t)(b + 3u) * stride + r] += o3;
        }
        for (; b < batch_n; b++)
          out[(size_t)b * stride + r] += dot_q8_0_at(p, t.width, b);
      }
      continue;
    }
#endif
    fail();
  }
}

__attribute__((noinline)) AIAH_API void
matvec_batch_multi_worker_avx512(unsigned tid) {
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
      unsigned ti = 0u;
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
        if (batch_n >= 2u && batch_n <= 16u) {
          float out4[16][4] __attribute__((aligned(16)));
          int u8_act = quant_batch_u8_act;
          if (u8_act) {
            for (; r + 3u < r_end; r += 4u) {
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                  p0, row_bytes, t.width, batch_n, np0, row_bytes, out + r,
                  stride);
            }
          } else {
            for (; r + 3u < r_end; r += 4u) {
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q6_k_4rows_spec_i8_avx512_vnni(p0, row_bytes, t.width,
                                                 batch_n, np0, row_bytes, out4);
              for (unsigned b = 0u; b < batch_n; b++) {
                float *dst = out + (size_t)b * stride + r;
                dst[0] = out4[b][0];
                dst[1] = out4[b][1];
                dst[2] = out4[b][2];
                dst[3] = out4[b][3];
              }
            }
          }
        } else if (batch_n >= 17u) {
          float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
          for (; r + 15u < r_end; r += 16u) {
            dot_q6_k_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                            row_bytes, 16u, t.width, batch_n,
                                            tile);
            store_tile16_avx512(tile, out, stride, r, batch_n);
          }
        }
        for (; r + 1u < r_end; r += 2u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q6_k_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, batch_n,
                                           vals0, vals1);
          for (unsigned b = 0u; b < batch_n; b++) {
            out[(size_t)b * stride + r + 0u] = vals0[b];
            out[(size_t)b * stride + r + 1u] = vals1[b];
          }
        }
        if (r < r_end) {
          dot_q6_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                     batch_n, vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
      if (t.type == GGML_TYPE_Q6_K_TILE4) {
        matvec_batch_range_direct_avx512(t, r, r_end, out, 0u, stride, batch_n);
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q4_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, batch_n, np0,
                                          row_bytes, out + r, stride);
        }
        for (; r < r_end; r++) {
          dot_q4_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                     batch_n, vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
        for (; r + 3u < r_end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q5_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, batch_n, np0,
                                          row_bytes, out + r, stride);
        }
        for (; r < r_end; r++) {
          dot_q5_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                     batch_n, vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
        if (t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u) {
          if (batch_n >= 2u && batch_n <= 16u) {
            for (; r + 3u < r_end; r += 4u) {
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q8_0_4rows_spec_strided_avx512_vnni(p0, row_bytes, t.width,
                                                      batch_n, np0, row_bytes,
                                                      out + r, stride);
            }
          } else if (batch_n >= 17u) {
            float tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
            for (; r + 15u < r_end; r += 16u) {
              dot_q8_0_tile_batch_avx512_vnni(base + (size_t)r * row_bytes,
                                              row_bytes, 16u, t.width, batch_n,
                                              tile);
              store_tile16_avx512(tile, out, stride, r, batch_n);
            }
          }
          for (; r + 1u < r_end; r += 2u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            dot_q8_0_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width,
                                             batch_n, vals0, vals1);
            for (unsigned b = 0u; b < batch_n; b++) {
              out[(size_t)b * stride + r + 0u] = vals0[b];
              out[(size_t)b * stride + r + 1u] = vals1[b];
            }
          }
        }
        for (; r < r_end; r++) {
          const uint8_t *p = base + (size_t)r * row_bytes;
          unsigned b = 0u;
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

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
__attribute__((noinline)) AIAH_API void
matvec_batch_swiglu_worker_direct_avx512(unsigned tid, Tensor tg, Tensor tu,
                                         float *out, unsigned stride,
                                         unsigned batch_n, int prep_q8k) {
  unsigned rows = tg.rows;
  size_t rbg = tensor_row_bytes(tg.width, tg.type);
  size_t rbu = tensor_row_bytes(tu.width, tu.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned align = prep_q8k ? 256u : 8u;
  const unsigned chunk = prep_q8k ? 256u : 32u;
  float gvals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float uvals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float (*local_blk)[256] = swiglu_blk_buf[tid];
  int did_static = 0;
  unsigned range_start, range_end;
  while (smp_next_range_static80(tid, rows, align, chunk, &did_static,
                                 &range_start, &range_end)) {
    for (unsigned blk_start = range_start; blk_start < range_end;
         blk_start += chunk) {
      unsigned blk_end = blk_start + chunk;
      if (blk_end > range_end)
        blk_end = range_end;
      int use_local = prep_q8k && (blk_end - blk_start == 256u);
      unsigned r = blk_start;
#if AIAH_ENABLE_Q6_K
      if (batch_n >= 2u && batch_n <= 16u && tg.type == GGML_TYPE_Q6_K &&
          tu.type == GGML_TYPE_Q6_K) {
        float g4[16][4] __attribute__((aligned(16)));
        float u4[16][4] __attribute__((aligned(16)));
        float u_blk[16][256] __attribute__((aligned(64)));
        int u8_act = quant_batch_u8_act;
        if (use_local) {
          const uint8_t *bu_blk = bu + (size_t)blk_start * rbu;
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            int has_next = (r + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pg + rbg * 4u) : bu_blk;
            size_t next_rb = has_next ? rbg : rbu;
            unsigned loc = r - blk_start;
            if (u8_act) {
              dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                  pg, rbg, tg.width, batch_n, next_p, next_rb,
                  &local_blk[0][loc], 256u);
            } else {
              dot_q6_k_4rows_spec_i8_avx512_vnni(pg, rbg, tg.width, batch_n,
                                                 next_p, next_rb, g4);
              for (unsigned b = 0u; b < batch_n; b++)
                __builtin_memcpy(local_blk[b] + loc, g4[b], 16u);
            }
          }
          const uint8_t *next_bg_blk =
              (blk_end + 3u < range_end) ? (bg + (size_t)blk_end * rbg)
                                         : (const uint8_t *)0;
          for (unsigned ru = blk_start; ru + 3u < blk_end; ru += 4u) {
            const uint8_t *pu = bu + (size_t)ru * rbu;
            int has_next = (ru + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pu + rbu * 4u) : next_bg_blk;
            size_t next_rb = has_next ? rbu : rbg;
            unsigned loc = ru - blk_start;
            if (u8_act) {
              dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                  pu, rbu, tu.width, batch_n, next_p, next_rb, &u_blk[0][loc],
                  256u);
            } else {
              dot_q6_k_4rows_spec_i8_avx512_vnni(pu, rbu, tu.width, batch_n,
                                                 next_p, next_rb, u4);
              for (unsigned b = 0u; b < batch_n; b++)
                __builtin_memcpy(u_blk[b] + loc, u4[b], 16u);
            }
          }
          for (unsigned b = 0u; b < batch_n; b++)
            silu_mul_avx512(local_blk[b], local_blk[b], u_blk[b], 256u);
        } else {
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            const uint8_t *pu = bu + (size_t)r * rbu;
            const uint8_t *next_pg =
                (r + 7u < blk_end) ? (pg + rbg * 4u) : (const uint8_t *)0;
            if (u8_act) {
              dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                  pg, rbg, tg.width, batch_n, pu, rbu, &g4[0][0], 4u);
              dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                  pu, rbu, tu.width, batch_n, next_pg, rbg, &u4[0][0], 4u);
            } else {
              dot_q6_k_4rows_spec_i8_avx512_vnni(pg, rbg, tg.width, batch_n, pu,
                                                 rbu, g4);
              dot_q6_k_4rows_spec_i8_avx512_vnni(pu, rbu, tu.width, batch_n,
                                                 next_pg, rbg, u4);
            }
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      } else if (batch_n >= 17u && tg.type == GGML_TYPE_Q6_K &&
                 tu.type == GGML_TYPE_Q6_K) {
        struct {
          float g[8][AIAH_PREFILL_BATCH];
          float pad[64];
          float u[8][AIAH_PREFILL_BATCH];
        } gu __attribute__((aligned(64)));
        for (; r + 7u < blk_end; r += 8u) {
          dot_q6_k_swiglu_tile_batch_avx512_vnni(
              bg + (size_t)r * rbg, rbg, bu + (size_t)r * rbu, rbu, 8u,
              tg.width, batch_n, gu.g, gu.u);
          for (unsigned rr = 0u; rr < 8u; rr++)
            silu_mul_avx512(gu.g[rr], gu.g[rr], gu.u[rr], batch_n);
          if (use_local) {
            store_tile8_avx512(gu.g, &local_blk[0][0], 256u, r - blk_start,
                               batch_n);
          } else {
            store_tile8_avx512(gu.g, out, stride, r, batch_n);
          }
        }
      } else if (batch_n >= 1u && batch_n <= 16u && (r & 3u) == 0u &&
                 tg.type == GGML_TYPE_Q6_K_TILE4 &&
                 tu.type == GGML_TYPE_Q6_K_TILE4) {
        float g4[16][4] __attribute__((aligned(16)));
        float u4[16][4] __attribute__((aligned(16)));
        float u_blk[16][256] __attribute__((aligned(64)));
        int u8_act = quant_batch_u8_act;
        if (use_local) {
          const Q6kTile4Blk *bu_blk =
              (const Q6kTile4Blk *)(bu + (size_t)blk_start * rbu);
          for (; r + 3u < blk_end; r += 4u) {
            const Q6kTile4Blk *pg =
                (const Q6kTile4Blk *)(bg + (size_t)r * rbg);
            const Q6kTile4Blk *next_p =
                (r + 7u < blk_end)
                    ? (const Q6kTile4Blk *)(bg + (size_t)(r + 4u) * rbg)
                    : bu_blk;
            unsigned loc = r - blk_start;
            if (u8_act) {
              dot_q6_k_tile4_spec_u8_strided_avx512_vnni(
                  pg, tg.width, batch_n, next_p, &local_blk[0][loc], 256u);
            } else {
              dot_q6_k_tile4_scalar(pg, tg.width, batch_n, &local_blk[0][loc],
                                    256u);
            }
          }
          const Q6kTile4Blk *next_bg_blk =
              (blk_end + 3u < range_end)
                  ? (const Q6kTile4Blk *)(bg + (size_t)blk_end * rbg)
                  : (const Q6kTile4Blk *)0;
          for (unsigned ru = blk_start; ru + 3u < blk_end; ru += 4u) {
            const Q6kTile4Blk *pu =
                (const Q6kTile4Blk *)(bu + (size_t)ru * rbu);
            const Q6kTile4Blk *next_p =
                (ru + 7u < blk_end)
                    ? (const Q6kTile4Blk *)(bu + (size_t)(ru + 4u) * rbu)
                    : next_bg_blk;
            unsigned loc = ru - blk_start;
            if (u8_act) {
              dot_q6_k_tile4_spec_u8_strided_avx512_vnni(
                  pu, tu.width, batch_n, next_p, &u_blk[0][loc], 256u);
            } else {
              dot_q6_k_tile4_scalar(pu, tu.width, batch_n, &u_blk[0][loc],
                                    256u);
            }
          }
          for (unsigned b = 0u; b < batch_n; b++)
            silu_mul_avx512(local_blk[b], local_blk[b], u_blk[b], 256u);
        } else {
          for (; r + 3u < blk_end; r += 4u) {
            const Q6kTile4Blk *pg =
                (const Q6kTile4Blk *)(bg + (size_t)r * rbg);
            const Q6kTile4Blk *pu =
                (const Q6kTile4Blk *)(bu + (size_t)r * rbu);
            const Q6kTile4Blk *next_pg =
                (r + 7u < blk_end)
                    ? (const Q6kTile4Blk *)(bg + (size_t)(r + 4u) * rbg)
                    : (const Q6kTile4Blk *)0;
            if (u8_act) {
              dot_q6_k_tile4_spec_u8_strided_avx512_vnni(pg, tg.width, batch_n,
                                                         pu, &g4[0][0], 4u);
              dot_q6_k_tile4_spec_u8_strided_avx512_vnni(
                  pu, tu.width, batch_n, next_pg, &u4[0][0], 4u);
            } else {
              dot_q6_k_tile4_scalar(pg, tg.width, batch_n, &g4[0][0], 4u);
              dot_q6_k_tile4_scalar(pu, tu.width, batch_n, &u4[0][0], 4u);
            }
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      } else if (batch_n >= 17u && (r & 3u) == 0u &&
                 tg.type == GGML_TYPE_Q6_K_TILE4 &&
                 tu.type == GGML_TYPE_Q6_K_TILE4) {
#if AIAH_MULTI_TU
        if (__builtin_expect(use_amx_int8, 0) && r + 7u < blk_end) {
          struct {
            float g[8][AIAH_PREFILL_BATCH];
            float pad[64];
            float u[8][AIAH_PREFILL_BATCH];
          } gu __attribute__((aligned(64)));
          for (; r + 7u < blk_end; r += 8u) {
            dot_q6_k_tile4_batch_amx_int8(
                (const Q6kTile4Blk *)(bg + (size_t)r * rbg), 8u, tg.width,
                batch_n, gu.g);
            dot_q6_k_tile4_batch_amx_int8(
                (const Q6kTile4Blk *)(bu + (size_t)r * rbu), 8u, tu.width,
                batch_n, gu.u);
            for (unsigned rr = 0u; rr < 8u; rr++)
              silu_mul_avx512(gu.g[rr], gu.g[rr], gu.u[rr], batch_n);
            if (use_local) {
              store_tile8_avx512(gu.g, &local_blk[0][0], 256u, r - blk_start,
                                 batch_n);
            } else {
              store_tile8_avx512(gu.g, out, stride, r, batch_n);
            }
          }
        }
#endif
        if (r + 3u < blk_end) {
          float g4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
          float u4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
          for (; r + 3u < blk_end; r += 4u) {
            dot_q6_k_tile4_scalar((const Q6kTile4Blk *)(bg + (size_t)r * rbg),
                                  tg.width, batch_n, &g4[0][0], 4u);
            dot_q6_k_tile4_scalar((const Q6kTile4Blk *)(bu + (size_t)r * rbu),
                                  tu.width, batch_n, &u4[0][0], 4u);
            unsigned loc = r - blk_start;
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = use_local ? (local_blk[b] + loc)
                                     : (out + (size_t)b * stride + r);
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      }
#endif
#if AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q5_K
      if (((0
#if AIAH_ENABLE_Q4_K
            || tg.type == GGML_TYPE_Q4_K
#endif
#if AIAH_ENABLE_Q5_K
            || tg.type == GGML_TYPE_Q5_K
#endif
            ) &&
           (0
#if AIAH_ENABLE_Q4_K
            || tu.type == GGML_TYPE_Q4_K
#endif
#if AIAH_ENABLE_Q5_K
            || tu.type == GGML_TYPE_Q5_K
#endif
            )) &&
          r + 3u < blk_end) {
        if (use_local && batch_n <= 16u) {
          float u_blk[16][256] __attribute__((aligned(64)));
          const uint8_t *bu_blk = bu + (size_t)blk_start * rbu;
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            int has_next = (r + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pg + rbg * 4u) : bu_blk;
            size_t next_rb = has_next ? rbg : rbu;
            unsigned loc = r - blk_start;
#if AIAH_ENABLE_Q4_K
            if (tg.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx512_vnni(pg, rbg, tg.width, batch_n,
                                              next_p, next_rb,
                                              &local_blk[0][loc], 256u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx512_vnni(pg, rbg, tg.width, batch_n,
                                              next_p, next_rb,
                                              &local_blk[0][loc], 256u);
#else
              fail();
#endif
          }
          const uint8_t *next_bg_blk =
              (blk_end + 3u < range_end) ? (bg + (size_t)blk_end * rbg)
                                         : (const uint8_t *)0;
          for (unsigned ru = blk_start; ru + 3u < blk_end; ru += 4u) {
            const uint8_t *pu = bu + (size_t)ru * rbu;
            int has_next = (ru + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pu + rbu * 4u) : next_bg_blk;
            size_t next_rb = has_next ? rbu : rbg;
            unsigned loc = ru - blk_start;
#if AIAH_ENABLE_Q4_K
            if (tu.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx512_vnni(pu, rbu, tu.width, batch_n,
                                              next_p, next_rb, &u_blk[0][loc],
                                              256u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx512_vnni(pu, rbu, tu.width, batch_n,
                                              next_p, next_rb, &u_blk[0][loc],
                                              256u);
#else
              fail();
#endif
          }
          for (unsigned b = 0u; b < batch_n; b++)
            silu_mul_avx512(local_blk[b], local_blk[b], u_blk[b], 256u);
        } else {
          float g4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
          float u4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            const uint8_t *pu = bu + (size_t)r * rbu;
            const uint8_t *next_pg =
                (r + 7u < blk_end) ? (pg + rbg * 4u) : (const uint8_t *)0;
#if AIAH_ENABLE_Q4_K
            if (tg.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx512_vnni(pg, rbg, tg.width, batch_n, pu,
                                              rbu, &g4[0][0], 4u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx512_vnni(pg, rbg, tg.width, batch_n, pu,
                                              rbu, &g4[0][0], 4u);
#else
              fail();
#endif
#if AIAH_ENABLE_Q4_K
            if (tu.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx512_vnni(pu, rbu, tu.width, batch_n,
                                              next_pg, rbg, &u4[0][0], 4u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx512_vnni(pu, rbu, tu.width, batch_n,
                                              next_pg, rbg, &u4[0][0], 4u);
#else
              fail();
#endif
            unsigned loc = r - blk_start;
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = use_local ? (local_blk[b] + loc)
                                     : (out + (size_t)b * stride + r);
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      }
#endif
      for (; r < blk_end; r++) {
        const uint8_t *pg = bg + (size_t)r * rbg;
        const uint8_t *pu = bu + (size_t)r * rbu;
        unsigned loc = r - blk_start;
#if AIAH_ENABLE_Q6_K
        if (tg.type == GGML_TYPE_Q6_K && tu.type == GGML_TYPE_Q6_K) {
          dot_q6_k_2rows_batch_avx512_vnni(pg, pu, tg.width, batch_n, gvals0,
                                           uvals0);
          silu_mul_avx512(gvals0, gvals0, uvals0, batch_n);
          if (use_local) {
            for (unsigned b = 0u; b < batch_n; b++)
              local_blk[b][loc] = gvals0[b];
          } else {
            for (unsigned b = 0u; b < batch_n; b++)
              out[(size_t)b * stride + r] = gvals0[b];
          }
          continue;
        }
#endif
#if AIAH_ENABLE_Q6_K
        if (tg.type == GGML_TYPE_Q6_K_TILE4)
          dot_q6_k_tile4_row_scalar(
              (const Q6kTile4Blk *)(bg + (size_t)(r & ~3u) * rbg), r & 3u,
              tg.width, batch_n, gvals0);
        else
#endif
#if AIAH_ENABLE_Q4_K
        if (tg.type == GGML_TYPE_Q4_K)
          dot_q4_k_batch_avx512_vnni(pg, tg.width, batch_n, gvals0);
        else
#endif
#if AIAH_ENABLE_Q5_K
        if (tg.type == GGML_TYPE_Q5_K)
          dot_q5_k_batch_avx512_vnni(pg, tg.width, batch_n, gvals0);
        else
#endif
          dot_q6_k_batch_avx512_vnni(pg, tg.width, batch_n, gvals0);
#if AIAH_ENABLE_Q6_K
        if (tu.type == GGML_TYPE_Q6_K_TILE4)
          dot_q6_k_tile4_row_scalar(
              (const Q6kTile4Blk *)(bu + (size_t)(r & ~3u) * rbu), r & 3u,
              tu.width, batch_n, uvals0);
        else
#endif
#if AIAH_ENABLE_Q4_K
        if (tu.type == GGML_TYPE_Q4_K)
          dot_q4_k_batch_avx512_vnni(pu, tu.width, batch_n, uvals0);
        else
#endif
#if AIAH_ENABLE_Q5_K
        if (tu.type == GGML_TYPE_Q5_K)
          dot_q5_k_batch_avx512_vnni(pu, tu.width, batch_n, uvals0);
        else
#endif
          dot_q6_k_batch_avx512_vnni(pu, tu.width, batch_n, uvals0);
        if (use_local) {
          for (unsigned b = 0u; b < batch_n; b++)
            local_blk[b][loc] = silu_f(gvals0[b]) * uvals0[b];
        } else {
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = silu_f(gvals0[b]) * uvals0[b];
        }
      }
      if (use_local) {
        unsigned bi = blk_start >> 8;
        for (unsigned b = 0u; b < batch_n; b++)
          prepare_q8_k_batch_block_alt(local_blk[b], bi, b);
      }
    }
  }
}
#endif

// Generalized row-major AVX-512 16-row LM-head argmax update for batch_n <= 64
// (up to 4 ZMM chunks, 0-ULP exact tie-breaking, NaN tracking on EOS & normal
// rows, optional forced_skip_mask).
__attribute__((noinline, target("avx512f"))) static void
lm_update_tile16_avx512(unsigned r_base,
                        const float lm_tile[16][AIAH_PREFILL_BATCH],
                        unsigned batch_n, int ignore_eos, float *slot0,
                        uint64_t forced_skip_mask, unsigned *local_id,
                        float *local_val, float *local_second_val,
                        int *local_found, int *local_nan) {
  if (slot0) {
    __m512 v0 = _mm512_setr_ps(
        lm_tile[0][0], lm_tile[1][0], lm_tile[2][0], lm_tile[3][0],
        lm_tile[4][0], lm_tile[5][0], lm_tile[6][0], lm_tile[7][0],
        lm_tile[8][0], lm_tile[9][0], lm_tile[10][0], lm_tile[11][0],
        lm_tile[12][0], lm_tile[13][0], lm_tile[14][0], lm_tile[15][0]);
    if (((uintptr_t)(slot0 + r_base) & 63u) == 0u)
      _mm512_stream_ps(slot0 + r_base, v0);
    else
      _mm512_storeu_ps(slot0 + r_base, v0);
  }
  unsigned eos_mask = ignore_eos ? aiah_eos_tile_mask(r_base, 16u) : 0u;
  const __m512i zero_i = _mm512_setzero_si512();
  const __m512i one_i = _mm512_set1_epi32(1);
  const __m512i two_i = _mm512_set1_epi32(2);
  for (unsigned b0 = 0u; b0 < batch_n; b0 += 16u) {
    unsigned rem = batch_n - b0;
    __mmask16 m = (rem >= 16u) ? (__mmask16)0xffffu
                               : (__mmask16)((1u << rem) - 1u);
    __mmask16 skip_m = (__mmask16)((forced_skip_mask >> b0) & 0xffffu);
    m &= (__mmask16)~skip_m;
    if (!m)
      continue;
    __m512 best_v = _mm512_maskz_loadu_ps(m, local_val + b0);
    __m512 second_v = _mm512_maskz_loadu_ps(m, local_second_val + b0);
    __m512i best_id = _mm512_maskz_loadu_epi32(m, local_id + b0);
    __m512i found_cnt = _mm512_maskz_loadu_epi32(m, local_found + b0);
    __mmask16 found_m = _mm512_mask_cmpneq_epi32_mask(m, found_cnt, zero_i);
    __mmask16 found2_m = _mm512_mask_cmpge_epi32_mask(m, found_cnt, two_i);
    __mmask16 nan_m = 0;
    for (unsigned rr = 0u; rr < 16u; rr++) {
      __m512 v = _mm512_loadu_ps(lm_tile[rr] + b0);
      __mmask16 rnan = _mm512_mask_cmp_ps_mask(m, v, v, _CMP_UNORD_Q);
      nan_m |= rnan;
      if ((eos_mask >> rr) & 1u)
        continue;
      __mmask16 valid_m = m & (__mmask16)~rnan;
      __mmask16 need2 = valid_m & (__mmask16)~found2_m;
      __mmask16 ge2 = _mm512_mask_cmp_ps_mask(found2_m & valid_m, v, second_v,
                                              _CMP_GE_OQ);
      __mmask16 cand = ge2 | need2;
      if (__builtin_expect(cand != 0u, 0)) {
        __m512i rid_v = _mm512_set1_epi32((int)(r_base + rr));
        __mmask16 unfound = valid_m & (__mmask16)~found_m;
        __mmask16 f_cand = cand & found_m;
        __mmask16 gt_best =
            _mm512_mask_cmp_ps_mask(f_cand, v, best_v, _CMP_GT_OQ);
        __mmask16 eq_best =
            _mm512_mask_cmp_ps_mask(f_cand, v, best_v, _CMP_EQ_OQ);
        __mmask16 lt_id = _mm512_mask_cmplt_epu32_mask(eq_best, rid_v, best_id);
        __mmask16 upd_best = unfound | gt_best | lt_id;
        __mmask16 demote = upd_best & found_m;
        __mmask16 not_best = f_cand & (__mmask16)~upd_best;
        __mmask16 gt_sec = _mm512_mask_cmp_ps_mask(
            not_best & found2_m, v, second_v, _CMP_GT_OQ);
        __mmask16 upd_sec_direct = (not_best & (__mmask16)~found2_m) | gt_sec;
        second_v = _mm512_mask_mov_ps(second_v, demote, best_v);
        second_v = _mm512_mask_mov_ps(second_v, upd_sec_direct, v);
        best_v = _mm512_mask_mov_ps(best_v, upd_best, v);
        best_id = _mm512_mask_mov_epi32(best_id, upd_best, rid_v);
        found2_m |= demote | upd_sec_direct;
        found_m |= upd_best;
      }
    }
    _mm512_mask_storeu_ps(local_val + b0, m, best_v);
    _mm512_mask_storeu_ps(local_second_val + b0, m, second_v);
    _mm512_mask_storeu_epi32(local_id + b0, m, best_id);
    __m512i out_found = _mm512_mask_mov_epi32(zero_i, found_m, one_i);
    out_found = _mm512_mask_mov_epi32(out_found, found2_m, two_i);
    _mm512_mask_storeu_epi32(local_found + b0, m, out_found);
    if (__builtin_expect(nan_m != 0u, 0))
      _mm512_mask_storeu_epi32(local_nan + b0, nan_m, one_i);
  }
}

__attribute__((noinline, target("avx512f"))) static void
lm_update_tbuf16_avx512(unsigned r_base, const float t_buf[][16],
                        unsigned batch_n, int ignore_eos, float *slot0,
                        uint64_t forced_skip_mask, unsigned *local_id,
                        float *local_val, float *local_second_val,
                        int *local_found, int *local_nan) {
  if (slot0) {
    __m512 v0 = _mm512_load_ps(t_buf[0]);
    if (((uintptr_t)(slot0 + r_base) & 63u) == 0u)
      _mm512_stream_ps(slot0 + r_base, v0);
    else
      _mm512_storeu_ps(slot0 + r_base, v0);
  }
  __mmask16 eos_mask = 0;
  if (ignore_eos)
    eos_mask = (__mmask16)aiah_eos_tile_mask(r_base, 16u);
  for (unsigned b = 0u; b < batch_n; b++) {
    if ((forced_skip_mask >> b) & 1ull)
      continue;
    __m512 vb = _mm512_load_ps(t_buf[b]);
    __mmask16 nan_m = _mm512_cmp_ps_mask(vb, vb, _CMP_UNORD_Q);
    if (nan_m)
      local_nan[b] = 1;
    __mmask16 cand_m =
        (local_found[b] >= 2)
            ? _mm512_cmp_ps_mask(vb, _mm512_set1_ps(local_second_val[b]),
                                 _CMP_GE_OQ)
            : (__mmask16)(~nan_m);
    cand_m &= (__mmask16)~(eos_mask | nan_m);
    if (__builtin_expect(cand_m != 0u, 0)) {
      for (unsigned rr = 0u; rr < 16u; rr++) {
        if (!((cand_m >> rr) & 1u))
          continue;
        lm_top2_update(&local_id[b], &local_val[b], &local_second_val[b],
                       &local_found[b], r_base + rr, t_buf[b][rr]);
      }
    }
  }
}

__attribute__((noinline, target("avx512f"))) static void
lm_update_tbuf16_indexed_avx512(unsigned r_base, const float t_buf[][16],
                                const uint8_t *active_idx, unsigned active_n,
                                int ignore_eos, float *slot0,
                                unsigned *local_id, float *local_val,
                                float *local_second_val, int *local_found,
                                int *local_nan) {
  if (slot0 && active_n > 0u && active_idx[0] == 0u) {
    __m512 v0 = _mm512_load_ps(t_buf[0]);
    if (((uintptr_t)(slot0 + r_base) & 63u) == 0u)
      _mm512_stream_ps(slot0 + r_base, v0);
    else
      _mm512_storeu_ps(slot0 + r_base, v0);
  }
  __mmask16 eos_mask = 0;
  if (ignore_eos)
    eos_mask = (__mmask16)aiah_eos_tile_mask(r_base, 16u);
  for (unsigned k = 0u; k < active_n; k++) {
    unsigned b = active_idx[k];
    __m512 vb = _mm512_load_ps(t_buf[k]);
    __mmask16 nan_m = _mm512_cmp_ps_mask(vb, vb, _CMP_UNORD_Q);
    if (nan_m)
      local_nan[b] = 1;
    __mmask16 cand_m =
        (local_found[b] >= 2)
            ? _mm512_cmp_ps_mask(vb, _mm512_set1_ps(local_second_val[b]),
                                 _CMP_GE_OQ)
            : (__mmask16)(~nan_m);
    cand_m &= (__mmask16)~(eos_mask | nan_m);
    if (__builtin_expect(cand_m != 0u, 0)) {
      for (unsigned rr = 0u; rr < 16u; rr++) {
        if (!((cand_m >> rr) & 1u))
          continue;
        lm_top2_update(&local_id[b], &local_val[b], &local_second_val[b],
                       &local_found[b], r_base + rr, t_buf[k][rr]);
      }
    }
  }
}

__attribute__((noinline)) AIAH_API void
matvec_batch_lm_head_worker_avx512(unsigned tid) {
  if (tid == 0u)
    mv_lm_clear_runner_ups(QUANT_SPEC_MAX_BATCH);
  Tensor t = mv_tensor;
  unsigned batch_n = mv_lm_batch_n;
  int ignore_eos = mv_lm_ignore_eos;
  uint64_t forced_skip = mv_lm_forced_skip_mask;
  uint64_t active_mask =
      (batch_n >= 64u) ? ~0ull : ((1ull << batch_n) - 1ull);
  if ((active_mask & ~forced_skip) == 0ull)
    return;
  float *slot0 = (forced_skip & 1ull) ? (float *)0 : mv_lm_slot0_logits;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  float vals0[QUANT_SPEC_MAX_BATCH] __attribute__((aligned(64)));
  float vals1[QUANT_SPEC_MAX_BATCH] __attribute__((aligned(64)));
  unsigned local_id[QUANT_SPEC_MAX_BATCH];
  float local_val[QUANT_SPEC_MAX_BATCH];
  float local_second_val[QUANT_SPEC_MAX_BATCH];
  int local_found[QUANT_SPEC_MAX_BATCH];
  int local_nan[QUANT_SPEC_MAX_BATCH];
  for (unsigned b = 0u; b < batch_n; b++) {
    local_id[b] = 0u;
    local_val[b] = -1e30f;
    local_second_val[b] = -1e30f;
    local_found[b] = 0;
    local_nan[b] = 0;
  }

#define LM_UPDATE_ROW_AVX512(row_idx, vals, n_active, skip_mask)               \
  do {                                                                         \
    unsigned rid_ = (row_idx);                                                 \
    if (slot0)                                                                 \
      slot0[rid_] = (vals)[0];                                                 \
    int skip_ = ignore_eos && aiah_is_eos_id(rid_);                            \
    unsigned lim_ = (n_active);                                                \
    uint64_t sm_ = (skip_mask);                                                \
    for (unsigned b_ = 0u; b_ < lim_; b_++) {                                  \
      if ((sm_ >> b_) & 1ull)                                                  \
        continue;                                                              \
      float v_ = (vals)[b_];                                                   \
      if (v_ != v_) {                                                          \
        local_nan[b_] = 1;                                                     \
        continue;                                                              \
      }                                                                        \
      if (skip_)                                                               \
        continue;                                                              \
      lm_top2_update(&local_id[b_], &local_val[b_], &local_second_val[b_],     \
                     &local_found[b_], rid_, v_);                              \
    }                                                                          \
  } while (0)

  unsigned nw = ap_workers + 1u;
  // F3 Exact Grammar Subset fast path (<= 128 candidate vocab rows):
  unsigned subset_n = mv_lm_subset_count;
  const uint32_t *subset_ids = mv_lm_subset_ids;
  if (subset_n > 0u && subset_n <= 128u && subset_ids != (const uint32_t *)0) {
    unsigned eff_n = lm_effective_cur_n(batch_n, forced_skip);
    int slot0_i8 = mv_lm_slot0_has_i8;
    for (unsigned si = tid; si < subset_n; si += nw) {
      unsigned rid = subset_ids[si];
      if (rid >= rows)
        continue;
      const uint8_t *pr = base + (size_t)rid * row_bytes;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
        if (eff_n == 1u && slot0_i8)
          vals0[0] = dot_q6_k_avx512_vnni_bx(pr, act_q8_k, t.width);
        else
          dot_q6_k_batch_avx512_vnni(pr, t.width, eff_n, vals0);
        LM_UPDATE_ROW_AVX512(rid, vals0, eff_n, forced_skip);
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
        dot_q4_k_batch_avx512_vnni(pr, t.width, eff_n, vals0);
        LM_UPDATE_ROW_AVX512(rid, vals0, eff_n, forced_skip);
        continue;
      }
#endif
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
        dot_q5_k_batch_avx512_vnni(pr, t.width, eff_n, vals0);
        LM_UPDATE_ROW_AVX512(rid, vals0, eff_n, forced_skip);
        continue;
      }
#endif
      fail();
    }
    goto merge_results_avx512;
  }

  {
    const unsigned chunk = 512u;
    int two_phase = (rows > 16384u && mv_lm_prune_start < mv_lm_prune_end);
    unsigned p2_off = two_phase ? 16384u : 0u;
    unsigned p2_rows = rows - p2_off;
    unsigned p2_chunk = two_phase ? 128u : chunk;
    unsigned p1_per = two_phase ? ((16384u / nw) & ~15u) : 0u;
    unsigned p1_s = tid * p1_per;
    unsigned p1_e = (tid + 1u == nw) ? 16384u : (p1_s + p1_per);
    int phase = two_phase ? 0 : 1;
    int did_static = 0;
    unsigned start, end;
    for (;;) {
      if (phase == 0) {
        phase = 1;
        start = p1_s;
        end = p1_e;
        if (start >= end)
          continue;
      } else {
        if (!smp_next_range(tid, p2_rows, 16u, p2_chunk, &did_static, &start,
                            &end))
          break;
        start += p2_off;
        end += p2_off;
      }
      uint64_t skip0 = lm_cur_skip_mask(forced_skip);
      unsigned cur0 = lm_effective_cur_n(
          __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED), skip0);
      if (cur0 == 0u)
        break;
      unsigned r = start;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
        int u8_act = quant_batch_u8_act;
        int slot0_i8 = mv_lm_slot0_has_i8;
        if (cur0 == 1u && (slot0_i8 || u8_act)) {
          if (slot0_i8) {
            matvec_q6k_16rows_track_avx512(base, row_bytes, t.width, r, end,
                                           slot0, ignore_eos, &local_id[0],
                                           &local_val[0], &local_second_val[0],
                                           &local_found[0], &local_nan[0]);
          } else {
            matvec_q6k_16rows_track_slot0_u8_avx512(
                base, row_bytes, t.width, r, end, slot0, ignore_eos,
                &local_id[0], &local_val[0], &local_second_val[0],
                &local_found[0], &local_nan[0]);
          }
          continue;
        }
        if (batch_n >= 2u && batch_n <= 16u) {
          float t_buf[16][16] __attribute__((aligned(64)));
          float out4[16][4] __attribute__((aligned(16)));
          for (; r + 15u < end; r += 16u) {
            unsigned raw_n =
                __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
            uint64_t skip_now = lm_cur_skip_mask(forced_skip);
            unsigned cur_n = lm_effective_cur_n(raw_n, skip_now);
            if (cur_n == 0u) {
              r = end;
              break;
            }
            if (cur_n == 1u && (slot0_i8 || u8_act)) {
              if (slot0_i8) {
                matvec_q6k_16rows_track_avx512(
                    base, row_bytes, t.width, r, end, slot0, ignore_eos,
                    &local_id[0], &local_val[0], &local_second_val[0],
                    &local_found[0], &local_nan[0]);
              } else {
                matvec_q6k_16rows_track_slot0_u8_avx512(
                    base, row_bytes, t.width, r, end, slot0, ignore_eos,
                    &local_id[0], &local_val[0], &local_second_val[0],
                    &local_found[0], &local_nan[0]);
              }
              r = end;
              break;
            }
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *p4 = p0 + row_bytes * 4u;
            const uint8_t *p8 = p0 + row_bytes * 8u;
            const uint8_t *p12 = p0 + row_bytes * 12u;
            const uint8_t *p16 =
                (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
            uint8_t active_idx[16] __attribute__((aligned(16)));
            unsigned active_n =
                __builtin_expect(skip_now == 0ull, 1)
                    ? cur_n
                    : lm_compact_active_lanes(cur_n, skip_now, active_idx);
            if (__builtin_expect(active_n < cur_n, 0)) {
              if (u8_act) {
                dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                    p0, row_bytes, t.width, active_idx, active_n, p4, row_bytes,
                    &t_buf[0][0], 16u);
                dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                    p4, row_bytes, t.width, active_idx, active_n, p8, row_bytes,
                    &t_buf[0][4], 16u);
                dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                    p8, row_bytes, t.width, active_idx, active_n, p12,
                    row_bytes, &t_buf[0][8], 16u);
                dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                    p12, row_bytes, t.width, active_idx, active_n, p16,
                    row_bytes, &t_buf[0][12], 16u);
              } else {
                dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                    p0, row_bytes, t.width, active_idx, active_n, p4, row_bytes,
                    out4);
                for (unsigned k = 0u; k < active_n; k++)
                  __builtin_memcpy(&t_buf[k][0], out4[k], 16u);
                dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                    p4, row_bytes, t.width, active_idx, active_n, p8, row_bytes,
                    out4);
                for (unsigned k = 0u; k < active_n; k++)
                  __builtin_memcpy(&t_buf[k][4], out4[k], 16u);
                dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                    p8, row_bytes, t.width, active_idx, active_n, p12,
                    row_bytes, out4);
                for (unsigned k = 0u; k < active_n; k++)
                  __builtin_memcpy(&t_buf[k][8], out4[k], 16u);
                dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                    p12, row_bytes, t.width, active_idx, active_n, p16,
                    row_bytes, out4);
                for (unsigned k = 0u; k < active_n; k++)
                  __builtin_memcpy(&t_buf[k][12], out4[k], 16u);
              }
              lm_update_tbuf16_indexed_avx512(
                  r, t_buf, active_idx, active_n, ignore_eos, slot0, local_id,
                  local_val, local_second_val, local_found, local_nan);
            } else {
              if (u8_act) {
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p0, row_bytes, t.width, cur_n, p4, row_bytes, &t_buf[0][0],
                    16u);
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p4, row_bytes, t.width, cur_n, p8, row_bytes, &t_buf[0][4],
                    16u);
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p8, row_bytes, t.width, cur_n, p12, row_bytes, &t_buf[0][8],
                    16u);
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p12, row_bytes, t.width, cur_n, p16, row_bytes,
                    &t_buf[0][12], 16u);
              } else {
                dot_q6_k_4rows_spec_i8_avx512_vnni(p0, row_bytes, t.width,
                                                   cur_n, p4, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][0], out4[b], 16u);
                dot_q6_k_4rows_spec_i8_avx512_vnni(p4, row_bytes, t.width,
                                                   cur_n, p8, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][4], out4[b], 16u);
                dot_q6_k_4rows_spec_i8_avx512_vnni(p8, row_bytes, t.width,
                                                   cur_n, p12, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][8], out4[b], 16u);
                dot_q6_k_4rows_spec_i8_avx512_vnni(p12, row_bytes, t.width,
                                                   cur_n, p16, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][12], out4[b], 16u);
              }
              lm_update_tbuf16_avx512(r, t_buf, cur_n, ignore_eos, slot0,
                                      skip_now, local_id, local_val,
                                      local_second_val, local_found, local_nan);
            }
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
          if (slot0)
            _mm_sfence();
        } else if (batch_n >= 17u) {
          float lm_tile[16][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
          float t_buf[16][16] __attribute__((aligned(64)));
          float out4[16][4] __attribute__((aligned(16)));
          for (; r + 15u < end; r += 16u) {
            unsigned raw_n =
                __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
            uint64_t skip_now = lm_cur_skip_mask(forced_skip);
            unsigned cur_n = lm_effective_cur_n(raw_n, skip_now);
            if (cur_n == 0u) {
              r = end;
              break;
            }
            if (cur_n == 1u && (slot0_i8 || u8_act)) {
              if (slot0_i8) {
                matvec_q6k_16rows_track_avx512(
                    base, row_bytes, t.width, r, end, slot0, ignore_eos,
                    &local_id[0], &local_val[0], &local_second_val[0],
                    &local_found[0], &local_nan[0]);
              } else {
                matvec_q6k_16rows_track_slot0_u8_avx512(
                    base, row_bytes, t.width, r, end, slot0, ignore_eos,
                    &local_id[0], &local_val[0], &local_second_val[0],
                    &local_found[0], &local_nan[0]);
              }
              r = end;
              break;
            }
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *p4 = p0 + row_bytes * 4u;
            const uint8_t *p8 = p0 + row_bytes * 8u;
            const uint8_t *p12 = p0 + row_bytes * 12u;
            const uint8_t *p16 =
                (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
            uint8_t active_idx[16] __attribute__((aligned(16)));
            unsigned active_n =
                __builtin_expect(skip_now == 0ull, 1)
                    ? cur_n
                    : lm_compact_active_lanes_le16(cur_n, skip_now, active_idx);
            if (__builtin_expect(active_n == 0u, 0)) {
              r = end;
              break;
            }
            if (active_n <= 16u) {
              if (__builtin_expect(active_n < cur_n, 0)) {
                if (u8_act) {
                  dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                      p0, row_bytes, t.width, active_idx, active_n, p4,
                      row_bytes, &t_buf[0][0], 16u);
                  dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                      p4, row_bytes, t.width, active_idx, active_n, p8,
                      row_bytes, &t_buf[0][4], 16u);
                  dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                      p8, row_bytes, t.width, active_idx, active_n, p12,
                      row_bytes, &t_buf[0][8], 16u);
                  dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                      p12, row_bytes, t.width, active_idx, active_n, p16,
                      row_bytes, &t_buf[0][12], 16u);
                } else {
                  dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                      p0, row_bytes, t.width, active_idx, active_n, p4,
                      row_bytes, out4);
                  for (unsigned k = 0u; k < active_n; k++)
                    __builtin_memcpy(&t_buf[k][0], out4[k], 16u);
                  dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                      p4, row_bytes, t.width, active_idx, active_n, p8,
                      row_bytes, out4);
                  for (unsigned k = 0u; k < active_n; k++)
                    __builtin_memcpy(&t_buf[k][4], out4[k], 16u);
                  dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                      p8, row_bytes, t.width, active_idx, active_n, p12,
                      row_bytes, out4);
                  for (unsigned k = 0u; k < active_n; k++)
                    __builtin_memcpy(&t_buf[k][8], out4[k], 16u);
                  dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                      p12, row_bytes, t.width, active_idx, active_n, p16,
                      row_bytes, out4);
                  for (unsigned k = 0u; k < active_n; k++)
                    __builtin_memcpy(&t_buf[k][12], out4[k], 16u);
                }
                lm_update_tbuf16_indexed_avx512(
                    r, t_buf, active_idx, active_n, ignore_eos, slot0, local_id,
                    local_val, local_second_val, local_found, local_nan);
              } else if (u8_act) {
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p0, row_bytes, t.width, cur_n, p4, row_bytes, &t_buf[0][0],
                    16u);
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p4, row_bytes, t.width, cur_n, p8, row_bytes, &t_buf[0][4],
                    16u);
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p8, row_bytes, t.width, cur_n, p12, row_bytes, &t_buf[0][8],
                    16u);
                dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                    p12, row_bytes, t.width, cur_n, p16, row_bytes,
                    &t_buf[0][12], 16u);
                lm_update_tbuf16_avx512(r, t_buf, cur_n, ignore_eos, slot0,
                                        skip_now, local_id, local_val,
                                        local_second_val, local_found,
                                        local_nan);
              } else {
                dot_q6_k_4rows_spec_i8_avx512_vnni(p0, row_bytes, t.width,
                                                   cur_n, p4, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][0], out4[b], 16u);
                dot_q6_k_4rows_spec_i8_avx512_vnni(p4, row_bytes, t.width,
                                                   cur_n, p8, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][4], out4[b], 16u);
                dot_q6_k_4rows_spec_i8_avx512_vnni(p8, row_bytes, t.width,
                                                   cur_n, p12, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][8], out4[b], 16u);
                dot_q6_k_4rows_spec_i8_avx512_vnni(p12, row_bytes, t.width,
                                                   cur_n, p16, row_bytes, out4);
                for (unsigned b = 0u; b < cur_n; b++)
                  __builtin_memcpy(&t_buf[b][12], out4[b], 16u);
                lm_update_tbuf16_avx512(r, t_buf, cur_n, ignore_eos, slot0,
                                        skip_now, local_id, local_val,
                                        local_second_val, local_found,
                                        local_nan);
              }
            } else {
              dot_q6_k_tile_batch_avx512_vnni(p0, row_bytes, 16u, t.width,
                                              cur_n, lm_tile);
              lm_update_tile16_avx512(r, lm_tile, cur_n, ignore_eos, slot0,
                                      skip_now, local_id, local_val,
                                      local_second_val, local_found, local_nan);
            }
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
          if (slot0)
            _mm_sfence();
        }
        for (; r + 1u < end; r += 2u) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n == 0u) {
            r = end;
            break;
          }
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q6_k_2rows_batch_avx512_vnni(p0, p0 + row_bytes, t.width, cur_n,
                                           vals0, vals1);
          LM_UPDATE_ROW_AVX512(r, vals0, cur_n, skip_now);
          LM_UPDATE_ROW_AVX512(r + 1u, vals1, cur_n, skip_now);
          if (cur_n > 1u)
            (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                 local_found);
        }
        if (r < end) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n > 0u) {
            dot_q6_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                       cur_n, vals0);
            LM_UPDATE_ROW_AVX512(r, vals0, cur_n, skip_now);
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
        }
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
        if (batch_n <= 16u) {
          float t_buf[16][16] __attribute__((aligned(64)));
          for (; r + 15u < end; r += 16u) {
            uint64_t skip_now = lm_cur_skip_mask(forced_skip);
            unsigned cur_n = lm_effective_cur_n(
                __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                skip_now);
            if (cur_n == 0u) {
              r = end;
              break;
            }
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *p4 = p0 + row_bytes * 4u;
            const uint8_t *p8 = p0 + row_bytes * 8u;
            const uint8_t *p12 = p0 + row_bytes * 12u;
            const uint8_t *p16 =
                (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
            dot_q4_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, cur_n, p4,
                                            row_bytes, &t_buf[0][0], 16u);
            dot_q4_k_4rows_spec_avx512_vnni(p4, row_bytes, t.width, cur_n, p8,
                                            row_bytes, &t_buf[0][4], 16u);
            dot_q4_k_4rows_spec_avx512_vnni(p8, row_bytes, t.width, cur_n, p12,
                                            row_bytes, &t_buf[0][8], 16u);
            dot_q4_k_4rows_spec_avx512_vnni(p12, row_bytes, t.width, cur_n, p16,
                                            row_bytes, &t_buf[0][12], 16u);
            lm_update_tbuf16_avx512(r, t_buf, cur_n, ignore_eos, slot0,
                                    skip_now, local_id, local_val,
                                    local_second_val, local_found, local_nan);
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
          if (slot0)
            _mm_sfence();
        } else {
          float out4[QUANT_SPEC_MAX_BATCH][4] __attribute__((aligned(16)));
          for (; r + 3u < end; r += 4u) {
            uint64_t skip_now = lm_cur_skip_mask(forced_skip);
            unsigned cur_n = lm_effective_cur_n(
                __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                skip_now);
            if (cur_n == 0u) {
              r = end;
              break;
            }
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q4_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, cur_n, np0,
                                            row_bytes, &out4[0][0], 4u);
            for (unsigned rr = 0u; rr < 4u; rr++) {
              for (unsigned b = 0u; b < cur_n; b++)
                vals0[b] = out4[b][rr];
              LM_UPDATE_ROW_AVX512(r + rr, vals0, cur_n, skip_now);
            }
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
        }
        for (; r < end; r++) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n == 0u)
            break;
          dot_q4_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                     cur_n, vals0);
          LM_UPDATE_ROW_AVX512(r, vals0, cur_n, skip_now);
        }
        continue;
      }
#endif
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
        if (batch_n <= 16u) {
          float t_buf[16][16] __attribute__((aligned(64)));
          for (; r + 15u < end; r += 16u) {
            uint64_t skip_now = lm_cur_skip_mask(forced_skip);
            unsigned cur_n = lm_effective_cur_n(
                __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                skip_now);
            if (cur_n == 0u) {
              r = end;
              break;
            }
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *p4 = p0 + row_bytes * 4u;
            const uint8_t *p8 = p0 + row_bytes * 8u;
            const uint8_t *p12 = p0 + row_bytes * 12u;
            const uint8_t *p16 =
                (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
            dot_q5_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, cur_n, p4,
                                            row_bytes, &t_buf[0][0], 16u);
            dot_q5_k_4rows_spec_avx512_vnni(p4, row_bytes, t.width, cur_n, p8,
                                            row_bytes, &t_buf[0][4], 16u);
            dot_q5_k_4rows_spec_avx512_vnni(p8, row_bytes, t.width, cur_n, p12,
                                            row_bytes, &t_buf[0][8], 16u);
            dot_q5_k_4rows_spec_avx512_vnni(p12, row_bytes, t.width, cur_n, p16,
                                            row_bytes, &t_buf[0][12], 16u);
            lm_update_tbuf16_avx512(r, t_buf, cur_n, ignore_eos, slot0,
                                    skip_now, local_id, local_val,
                                    local_second_val, local_found, local_nan);
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
          if (slot0)
            _mm_sfence();
        } else {
          float out4[QUANT_SPEC_MAX_BATCH][4] __attribute__((aligned(16)));
          for (; r + 3u < end; r += 4u) {
            uint64_t skip_now = lm_cur_skip_mask(forced_skip);
            unsigned cur_n = lm_effective_cur_n(
                __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                skip_now);
            if (cur_n == 0u) {
              r = end;
              break;
            }
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q5_k_4rows_spec_avx512_vnni(p0, row_bytes, t.width, cur_n, np0,
                                            row_bytes, &out4[0][0], 4u);
            for (unsigned rr = 0u; rr < 4u; rr++) {
              for (unsigned b = 0u; b < cur_n; b++)
                vals0[b] = out4[b][rr];
              LM_UPDATE_ROW_AVX512(r + rr, vals0, cur_n, skip_now);
            }
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
        }
        for (; r < end; r++) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n == 0u)
            break;
          dot_q5_k_batch_avx512_vnni(base + (size_t)r * row_bytes, t.width,
                                     cur_n, vals0);
          LM_UPDATE_ROW_AVX512(r, vals0, cur_n, skip_now);
        }
        continue;
      }
#endif
      fail();
    }
  }
#undef LM_UPDATE_ROW_AVX512

merge_results_avx512:
  {
    uint64_t final_skip = lm_cur_skip_mask(forced_skip);
    while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
      __asm__ volatile("pause");
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      if ((final_skip >> b) & 1ull)
        continue;
      if (local_nan[b])
        mv_lm_nan[b] = 1;
      if (local_found[b] >= 1) {
        lm_top2_update(&mv_lm_best_id[b], &mv_lm_best_val[b],
                       &mv_lm_second_val[b], &mv_lm_found[b], local_id[b],
                       local_val[b]);
      }
      if (local_found[b] >= 2) {
        lm_top2_update(&mv_lm_best_id[b], &mv_lm_best_val[b],
                       &mv_lm_second_val[b], &mv_lm_found[b], 0xffffffffu,
                       local_second_val[b]);
      }
    }
    __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
  }
  if (slot0)
    _mm_sfence();
}
#else
extern void matvec_batch_range_direct_avx512(Tensor t, unsigned r_start,
                                             unsigned r_end, float *out,
                                             unsigned out_row_base,
                                             unsigned stride, unsigned batch_n);
extern void matvec_batch_worker_direct_avx512(unsigned tid, Tensor t,
                                              float *out, unsigned stride,
                                              unsigned batch_n);
extern void matvec_batch_add_worker_direct_avx512(unsigned tid, Tensor t,
                                                  float *out, unsigned stride,
                                                  unsigned batch_n);
extern void matvec_batch_multi_worker_avx512(unsigned tid);
#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
extern void matvec_batch_swiglu_worker_direct_avx512(unsigned tid, Tensor tg,
                                                     Tensor tu, float *out,
                                                     unsigned stride,
                                                     unsigned batch_n,
                                                     int prep_q8k);
#endif
extern void matvec_batch_lm_head_worker_avx512(unsigned tid);
#endif // AIAH_DEF_AVX512
#endif // !AIAH_HOST_TEST

// ============================================================================
// Native AVX2 + scalar fallback batch & LM-head workers (compiled in
// quant_avx2.c with -mtune=znver3, zero cross-TU calls to AVX2 dot kernels).
// ============================================================================
#if AIAH_DEF_AVX2
#ifndef AIAH_HOST_TEST
__attribute__((noinline, target("avx2"))) static void
store_tile8_avx2(const float tile[][AIAH_PREFILL_BATCH], float *out,
                 unsigned stride, unsigned col_off, unsigned batch_n) {
  unsigned b = 0u;
  for (; b + 7u < batch_n; b += 8u) {
    __m256 r0 = _mm256_loadu_ps(&tile[0][b]);
    __m256 r1 = _mm256_loadu_ps(&tile[1][b]);
    __m256 r2 = _mm256_loadu_ps(&tile[2][b]);
    __m256 r3 = _mm256_loadu_ps(&tile[3][b]);
    __m256 r4 = _mm256_loadu_ps(&tile[4][b]);
    __m256 r5 = _mm256_loadu_ps(&tile[5][b]);
    __m256 r6 = _mm256_loadu_ps(&tile[6][b]);
    __m256 r7 = _mm256_loadu_ps(&tile[7][b]);
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    float *d0 = out + (size_t)b * stride + col_off;
    _mm256_storeu_ps(d0 + (size_t)0 * stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(d0 + (size_t)1 * stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(d0 + (size_t)2 * stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(d0 + (size_t)3 * stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(d0 + (size_t)4 * stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(d0 + (size_t)5 * stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(d0 + (size_t)6 * stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(d0 + (size_t)7 * stride, _mm256_permute2f128_ps(s3, s7, 0x31));
  }
  if (b + 3u < batch_n) {
    __m256 r04 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[0][b])),
        _mm_loadu_ps(&tile[4][b]), 1);
    __m256 r15 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[1][b])),
        _mm_loadu_ps(&tile[5][b]), 1);
    __m256 r26 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[2][b])),
        _mm_loadu_ps(&tile[6][b]), 1);
    __m256 r37 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[3][b])),
        _mm_loadu_ps(&tile[7][b]), 1);
    __m256 t0 = _mm256_unpacklo_ps(r04, r15);
    __m256 t1 = _mm256_unpackhi_ps(r04, r15);
    __m256 t2 = _mm256_unpacklo_ps(r26, r37);
    __m256 t3 = _mm256_unpackhi_ps(r26, r37);
    float *d0 = out + (size_t)b * stride + col_off;
    _mm256_storeu_ps(d0 + (size_t)0 * stride,
                     _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)));
    _mm256_storeu_ps(d0 + (size_t)1 * stride,
                     _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)));
    _mm256_storeu_ps(d0 + (size_t)2 * stride,
                     _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)));
    _mm256_storeu_ps(d0 + (size_t)3 * stride,
                     _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)));
    b += 4u;
  }
  for (; b < batch_n; b++) {
    float *dst = out + (size_t)b * stride + col_off;
    for (unsigned rr = 0u; rr < 8u; rr++)
      dst[rr] = tile[rr][b];
  }
}

// 0-ULP residual-accumulating 8-row tile store: out[b*stride + col_off + rr]
// += tile[rr][b] in-register via AVX2 vaddps (-ffp-contract=off).
__attribute__((noinline, target("avx2"))) static void
store_tile8_add_avx2(const float tile[][AIAH_PREFILL_BATCH], float *out,
                     unsigned stride, unsigned col_off, unsigned batch_n) {
  unsigned b = 0u;
  for (; b + 7u < batch_n; b += 8u) {
    __m256 r0 = _mm256_loadu_ps(&tile[0][b]);
    __m256 r1 = _mm256_loadu_ps(&tile[1][b]);
    __m256 r2 = _mm256_loadu_ps(&tile[2][b]);
    __m256 r3 = _mm256_loadu_ps(&tile[3][b]);
    __m256 r4 = _mm256_loadu_ps(&tile[4][b]);
    __m256 r5 = _mm256_loadu_ps(&tile[5][b]);
    __m256 r6 = _mm256_loadu_ps(&tile[6][b]);
    __m256 r7 = _mm256_loadu_ps(&tile[7][b]);
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    float *d0 = out + (size_t)b * stride + col_off;
    float *p0 = d0 + (size_t)0 * stride;
    float *p1 = d0 + (size_t)1 * stride;
    float *p2 = d0 + (size_t)2 * stride;
    float *p3 = d0 + (size_t)3 * stride;
    float *p4 = d0 + (size_t)4 * stride;
    float *p5 = d0 + (size_t)5 * stride;
    float *p6 = d0 + (size_t)6 * stride;
    float *p7 = d0 + (size_t)7 * stride;
    _mm256_storeu_ps(p0, _mm256_add_ps(_mm256_loadu_ps(p0),
                                       _mm256_permute2f128_ps(s0, s4, 0x20)));
    _mm256_storeu_ps(p1, _mm256_add_ps(_mm256_loadu_ps(p1),
                                       _mm256_permute2f128_ps(s1, s5, 0x20)));
    _mm256_storeu_ps(p2, _mm256_add_ps(_mm256_loadu_ps(p2),
                                       _mm256_permute2f128_ps(s2, s6, 0x20)));
    _mm256_storeu_ps(p3, _mm256_add_ps(_mm256_loadu_ps(p3),
                                       _mm256_permute2f128_ps(s3, s7, 0x20)));
    _mm256_storeu_ps(p4, _mm256_add_ps(_mm256_loadu_ps(p4),
                                       _mm256_permute2f128_ps(s0, s4, 0x31)));
    _mm256_storeu_ps(p5, _mm256_add_ps(_mm256_loadu_ps(p5),
                                       _mm256_permute2f128_ps(s1, s5, 0x31)));
    _mm256_storeu_ps(p6, _mm256_add_ps(_mm256_loadu_ps(p6),
                                       _mm256_permute2f128_ps(s2, s6, 0x31)));
    _mm256_storeu_ps(p7, _mm256_add_ps(_mm256_loadu_ps(p7),
                                       _mm256_permute2f128_ps(s3, s7, 0x31)));
  }
  if (b + 3u < batch_n) {
    __m256 r04 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[0][b])),
        _mm_loadu_ps(&tile[4][b]), 1);
    __m256 r15 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[1][b])),
        _mm_loadu_ps(&tile[5][b]), 1);
    __m256 r26 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[2][b])),
        _mm_loadu_ps(&tile[6][b]), 1);
    __m256 r37 = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(&tile[3][b])),
        _mm_loadu_ps(&tile[7][b]), 1);
    __m256 t0 = _mm256_unpacklo_ps(r04, r15);
    __m256 t1 = _mm256_unpackhi_ps(r04, r15);
    __m256 t2 = _mm256_unpacklo_ps(r26, r37);
    __m256 t3 = _mm256_unpackhi_ps(r26, r37);
    float *d0 = out + (size_t)b * stride + col_off;
    float *p0 = d0 + (size_t)0 * stride;
    float *p1 = d0 + (size_t)1 * stride;
    float *p2 = d0 + (size_t)2 * stride;
    float *p3 = d0 + (size_t)3 * stride;
    _mm256_storeu_ps(
        p0, _mm256_add_ps(_mm256_loadu_ps(p0),
                          _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0))));
    _mm256_storeu_ps(
        p1, _mm256_add_ps(_mm256_loadu_ps(p1),
                          _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2))));
    _mm256_storeu_ps(
        p2, _mm256_add_ps(_mm256_loadu_ps(p2),
                          _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0))));
    _mm256_storeu_ps(
        p3, _mm256_add_ps(_mm256_loadu_ps(p3),
                          _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2))));
    b += 4u;
  }
  for (; b < batch_n; b++) {
    float *dst = out + (size_t)b * stride + col_off;
    for (unsigned rr = 0u; rr < 8u; rr++)
      dst[rr] += tile[rr][b];
  }
}
#endif

#if AIAH_ENABLE_Q8_0
__attribute__((noinline)) static float
dot_q8_0_t_scalar_at(const uint8_t *p, unsigned width, unsigned b) {
  unsigned np = width >> 6;
  float total = 0.0f;
  for (unsigned pi = 0u; pi < np; pi++) {
    const int8_t *x = act_q8_0_t_qs8[pi][b];
    uint16_t d0, d1;
    __builtin_memcpy(&d0, p + 0, 2);
    __builtin_memcpy(&d1, p + 34, 2);
    int32_t s0 = 0, s1 = 0;
    const int8_t *w0 = (const int8_t *)(p + 2);
    const int8_t *w1 = (const int8_t *)(p + 36);
    for (unsigned j = 0u; j < 32u; j++) {
      s0 += (int32_t)w0[j] * (int32_t)x[j];
      s1 += (int32_t)w1[j] * (int32_t)x[32u + j];
    }
    total += (half_value[d0] * act_q8_0_t_s0[pi][b]) * (float)s0;
    total += (half_value[d1] * act_q8_0_t_s1[pi][b]) * (float)s1;
    p += 68;
  }
  return total;
}
#endif

__attribute__((noinline)) AIAH_API void
matvec_batch_range_direct_avx2(Tensor t, unsigned r_start, unsigned r_end,
                               float *out, unsigned out_row_base,
                               unsigned stride, unsigned batch_n) {
  if (r_end > t.rows)
    r_end = t.rows;
  if (r_start >= r_end || batch_n == 0u)
    return;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  float vals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float vals1[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  unsigned r = r_start;
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
    if (use_avx2 && use_fma && use_f16c && batch_n >= 2u && batch_n <= 16u) {
      for (; r + 3u < r_end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q6_k_4rows_spec_strided_avx2(p0, row_bytes, t.width, batch_n, np0,
                                         row_bytes, out + (r - out_row_base),
                                         stride);
      }
    } else if (use_avx2 && use_fma && use_f16c && batch_n >= 17u) {
      float tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
      for (; r + 7u < r_end; r += 8u) {
        dot_q6_k_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes, 8u,
                                 t.width, batch_n, tile);
        store_tile8_avx2(tile, out, stride, r - out_row_base, batch_n);
      }
    }
#endif
    for (; r + 1u < r_end; r += 2u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
      if (use_avx2 && use_fma && use_f16c) {
        dot_q6_k_batch_avx2(p0, t.width, batch_n, vals0);
        dot_q6_k_batch_avx2(p0 + row_bytes, t.width, batch_n, vals1);
      } else
#endif
      {
        dot_q6_k_batch_scalar(p0, t.width, batch_n, vals0);
        dot_q6_k_batch_scalar(p0 + row_bytes, t.width, batch_n, vals1);
      }
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++) {
        out[(size_t)b * stride + col + 0u] = vals0[b];
        out[(size_t)b * stride + col + 1u] = vals1[b];
      }
    }
    if (r < r_end) {
      const uint8_t *pr = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
      if (use_avx2 && use_fma && use_f16c)
        dot_q6_k_batch_avx2(pr, t.width, batch_n, vals0);
      else
#endif
        dot_q6_k_batch_scalar(pr, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
  if (t.type == GGML_TYPE_Q6_K_TILE4) {
    while (r < r_end && (r & 3u) != 0u) {
      const Q6kTile4Blk *blk =
          (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
      dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
      r++;
    }
#ifndef AIAH_HOST_TEST
    if (use_avx2 && use_fma && use_f16c && batch_n >= 1u && batch_n <= 16u) {
      for (; r + 3u < r_end; r += 4u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
        const Q6kTile4Blk *nblk =
            (r + 7u < r_end)
                ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                : (const Q6kTile4Blk *)0;
        dot_q6_k_tile4_spec_strided_avx2(blk, t.width, batch_n, nblk,
                                         out + (r - out_row_base), stride);
      }
    } else
#endif
    {
      for (; r + 3u < r_end; r += 4u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
        dot_q6_k_tile4_scalar(blk, t.width, batch_n, out + (r - out_row_base),
                              stride);
      }
    }
    for (; r < r_end; r++) {
      const Q6kTile4Blk *blk =
          (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
      dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q4_K) {
#ifndef AIAH_HOST_TEST
    if (use_avx2 && use_fma && use_f16c) {
      for (; r + 3u < r_end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q4_k_4rows_spec_avx2(p0, row_bytes, t.width, batch_n, np0,
                                 row_bytes, out + (r - out_row_base), stride);
      }
      for (; r < r_end; r++) {
        dot_q4_k_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                            vals0);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + col] = vals0[b];
      }
      return;
    }
#endif
    for (; r < r_end; r++) {
      dot_q4_k_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                            vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q5_K
  if (t.type == GGML_TYPE_Q5_K) {
#ifndef AIAH_HOST_TEST
    if (use_avx2 && use_fma && use_f16c) {
      for (; r + 3u < r_end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q5_k_4rows_spec_avx2(p0, row_bytes, t.width, batch_n, np0,
                                 row_bytes, out + (r - out_row_base), stride);
      }
      for (; r < r_end; r++) {
        dot_q5_k_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                            vals0);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + col] = vals0[b];
      }
      return;
    }
#endif
    for (; r < r_end; r++) {
      dot_q5_k_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                            vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (t.type == GGML_TYPE_Q8_0) {
    if (t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u) {
#ifndef AIAH_HOST_TEST
      if (use_avx2 && use_fma && use_f16c) {
        if (batch_n >= 2u && batch_n <= 16u) {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q8_0_4rows_spec_strided_avx2(p0, row_bytes, t.width, batch_n,
                                             np0, row_bytes,
                                             out + (r - out_row_base), stride);
          }
        } else if (batch_n >= 17u) {
          float tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
          for (; r + 7u < r_end; r += 8u) {
            dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                     8u, t.width, batch_n, tile);
            store_tile8_avx2(tile, out, stride, r - out_row_base, batch_n);
          }
        }
        if (r < r_end) {
          float tile2[2][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
          for (; r + 1u < r_end; r += 2u) {
            dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                     2u, t.width, batch_n, tile2);
            unsigned col = r - out_row_base;
            for (unsigned b = 0u; b < batch_n; b++) {
              out[(size_t)b * stride + col + 0u] = tile2[0][b];
              out[(size_t)b * stride + col + 1u] = tile2[1][b];
            }
          }
          if (r < r_end) {
            dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, 0u, 2u,
                                     t.width, batch_n, tile2);
            unsigned col = r - out_row_base;
            for (unsigned b = 0u; b < batch_n; b++)
              out[(size_t)b * stride + col] = tile2[0][b];
          }
        }
        return;
      }
#endif
      for (; r < r_end; r++) {
        unsigned col = r - out_row_base;
        const uint8_t *p = base + (size_t)r * row_bytes;
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + col] = dot_q8_0_t_scalar_at(p, t.width, b);
      }
      return;
    }
    for (; r < r_end; r++) {
      const uint8_t *p = base + (size_t)r * row_bytes;
      unsigned col = r - out_row_base;
      unsigned b = 0u;
      for (; b + 3u < batch_n; b += 4u) {
        float o0, o1, o2, o3;
        dot_q8_0_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
        out[(size_t)(b + 0u) * stride + col] = o0;
        out[(size_t)(b + 1u) * stride + col] = o1;
        out[(size_t)(b + 2u) * stride + col] = o2;
        out[(size_t)(b + 3u) * stride + col] = o3;
      }
      for (; b < batch_n; b++)
        out[(size_t)b * stride + col] = dot_q8_0_at(p, t.width, b);
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q4_0
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = row_bytes * 4u;
    while (r < r_end && (r & 3u) != 0u) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_1row_batch_scalar(blks, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
      r++;
    }
    for (; r + 3u < r_end; r += 4u) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_4rows_batch(blks, t.width, batch_n,
                               out + (r - out_row_base), stride);
    }
    for (; r < r_end; r++) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_1row_batch_scalar(blks, r & 3u, t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
  if (t.type == GGML_TYPE_Q4_0) {
#ifndef AIAH_HOST_TEST
    if (use_avx2 && use_f16c) {
      // For 5..8-token batches on 16-register AVX2, 2-row YMM-packed tiling
      // holds all 8 token accumulators in registers with 0 spills and avoids
      // 4-row YMM pressure; for <= 4 or > 8, 4-row maximizes activation reuse.
      if (batch_n >= 5u && batch_n <= 8u) {
        for (; r + 1u < r_end; r += 2u) {
          dot_q4_0_2rows_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                    t.width, batch_n, out + (r - out_row_base),
                                    stride);
        }
      } else {
        for (; r + 3u < r_end; r += 4u) {
          dot_q4_0_4rows_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                    t.width, batch_n, out + (r - out_row_base),
                                    stride);
        }
        for (; r + 1u < r_end; r += 2u) {
          dot_q4_0_2rows_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                    t.width, batch_n, out + (r - out_row_base),
                                    stride);
        }
      }
      for (; r < r_end; r++) {
        dot_q4_0_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                            vals0);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + col] = vals0[b];
      }
      return;
    }
#endif
    for (; r < r_end; r++) {
      dot_q4_0_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                            vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
#if AIAH_ENABLE_BF16
  if (t.type == GGML_TYPE_BF16) {
#ifndef AIAH_HOST_TEST
    if (use_avx2) {
      for (; r < r_end; r++) {
        dot_bf16_batch_avx2((const uint16_t *)(base + (size_t)r * row_bytes),
                            t.width, batch_n, vals0);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + col] = vals0[b];
      }
      return;
    }
#endif
    for (; r < r_end; r++) {
      dot_bf16_batch_scalar((const uint16_t *)(base + (size_t)r * row_bytes),
                            t.width, batch_n, vals0);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++)
        out[(size_t)b * stride + col] = vals0[b];
    }
    return;
  }
#endif
  fail();
}

__attribute__((noinline)) AIAH_API void
matvec_batch_worker_direct_avx2(unsigned tid, Tensor t, float *out,
                                unsigned stride, unsigned batch_n) {
  unsigned rows = t.rows;
  unsigned chunk = rows > 4096u ? 64u : (rows <= 64u ? 8u : 32u);
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 16u, chunk, &did_static, &start, &end)) {
    matvec_batch_range_direct_avx2(t, start, end, out, 0u, stride, batch_n);
  }
}

__attribute__((noinline)) AIAH_API void
matvec_batch_add_worker_direct_avx2(unsigned tid, Tensor t, float *out,
                                    unsigned stride, unsigned batch_n) {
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
      if (use_avx2 && use_fma && use_f16c && batch_n >= 2u && batch_n <= 16u) {
        float tmp4[16][4] __attribute__((aligned(16)));
        for (; r + 3u < end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q6_k_4rows_spec_strided_avx2(p0, row_bytes, t.width, batch_n, np0,
                                           row_bytes, &tmp4[0][0], 4u);
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + r;
            _mm_storeu_ps(dst,
                          _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
          }
        }
      } else if (use_avx2 && use_fma && use_f16c && batch_n >= 17u) {
        float tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
        for (; r + 7u < end; r += 8u) {
          dot_q6_k_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes, 8u,
                                   t.width, batch_n, tile);
          store_tile8_add_avx2(tile, out, stride, r, batch_n);
        }
      }
#endif
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          dot_q6_k_batch_avx2(p0, t.width, batch_n, vals0);
          dot_q6_k_batch_avx2(p0 + row_bytes, t.width, batch_n, vals1);
        } else
#endif
        {
          dot_q6_k_batch_scalar(p0, t.width, batch_n, vals0);
          dot_q6_k_batch_scalar(p0 + row_bytes, t.width, batch_n, vals1);
        }
        for (unsigned b = 0u; b < batch_n; b++) {
          out[(size_t)b * stride + r + 0u] += vals0[b];
          out[(size_t)b * stride + r + 1u] += vals1[b];
        }
      }
      if (r < end) {
        const uint8_t *pr = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c)
          dot_q6_k_batch_avx2(pr, t.width, batch_n, vals0);
        else
#endif
          dot_q6_k_batch_scalar(pr, t.width, batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
    if (t.type == GGML_TYPE_Q6_K_TILE4) {
      while (r < end && (r & 3u) != 0u) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
        dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
        r++;
      }
#ifndef AIAH_HOST_TEST
      if (use_avx2 && use_fma && use_f16c && batch_n >= 1u && batch_n <= 16u) {
        float tmp4[16][4] __attribute__((aligned(16)));
        for (; r + 3u < end; r += 4u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          const Q6kTile4Blk *nblk =
              (r + 7u < end)
                  ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
                  : (const Q6kTile4Blk *)0;
          dot_q6_k_tile4_spec_strided_avx2(blk, t.width, batch_n, nblk,
                                           &tmp4[0][0], 4u);
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + r;
            _mm_storeu_ps(dst,
                          _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
          }
        }
      } else
#endif
      {
        for (; r + 3u < end; r += 4u) {
          const Q6kTile4Blk *blk =
              (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
          dot_q6_k_tile4_scalar_add(blk, t.width, batch_n, out + r, stride);
        }
      }
      for (; r < end; r++) {
        const Q6kTile4Blk *blk =
            (const Q6kTile4Blk *)(base + (size_t)(r & ~3u) * row_bytes);
        dot_q6_k_tile4_row_scalar(blk, r & 3u, t.width, batch_n, vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
#ifndef AIAH_HOST_TEST
      if (use_avx2 && use_fma && use_f16c) {
        float tmp4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
        for (; r + 3u < end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q4_k_4rows_spec_avx2(p0, row_bytes, t.width, batch_n, np0,
                                   row_bytes, &tmp4[0][0], 4u);
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + r;
            _mm_storeu_ps(dst,
                          _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
          }
        }
        for (; r < end; r++) {
          dot_q4_k_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                              vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] += vals0[b];
        }
        continue;
      }
#endif
      for (; r < end; r++) {
        dot_q4_k_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                              vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q5_K
    if (t.type == GGML_TYPE_Q5_K) {
#ifndef AIAH_HOST_TEST
      if (use_avx2 && use_fma && use_f16c) {
        float tmp4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
        for (; r + 3u < end; r += 4u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          const uint8_t *np0 =
              (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
          dot_q5_k_4rows_spec_avx2(p0, row_bytes, t.width, batch_n, np0,
                                   row_bytes, &tmp4[0][0], 4u);
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = out + (size_t)b * stride + r;
            _mm_storeu_ps(dst,
                          _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
          }
        }
        for (; r < end; r++) {
          dot_q5_k_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                              vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] += vals0[b];
        }
        continue;
      }
#endif
      for (; r < end; r++) {
        dot_q5_k_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                              vals0);
        for (unsigned b = 0u; b < batch_n; b++)
          out[(size_t)b * stride + r] += vals0[b];
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
      if (t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          if (batch_n >= 2u && batch_n <= 16u) {
            float tmp4[16][4] __attribute__((aligned(16)));
            for (; r + 3u < end; r += 4u) {
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q8_0_4rows_spec_strided_avx2(p0, row_bytes, t.width, batch_n,
                                               np0, row_bytes, &tmp4[0][0], 4u);
              for (unsigned b = 0u; b < batch_n; b++) {
                float *dst = out + (size_t)b * stride + r;
                _mm_storeu_ps(
                    dst, _mm_add_ps(_mm_loadu_ps(dst), _mm_load_ps(tmp4[b])));
              }
            }
          } else if (batch_n >= 17u) {
            float tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
            for (; r + 7u < end; r += 8u) {
              dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                       8u, t.width, batch_n, tile);
              store_tile8_add_avx2(tile, out, stride, r, batch_n);
            }
          }
          if (r < end) {
            float tile2[2][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
            for (; r + 1u < end; r += 2u) {
              dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                       2u, t.width, batch_n, tile2);
              for (unsigned b = 0u; b < batch_n; b++) {
                out[(size_t)b * stride + r + 0u] += tile2[0][b];
                out[(size_t)b * stride + r + 1u] += tile2[1][b];
              }
            }
            if (r < end) {
              dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, 0u, 2u,
                                       t.width, batch_n, tile2);
              for (unsigned b = 0u; b < batch_n; b++)
                out[(size_t)b * stride + r] += tile2[0][b];
            }
          }
          continue;
        }
#endif
        for (; r < end; r++) {
          const uint8_t *p = base + (size_t)r * row_bytes;
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] += dot_q8_0_t_scalar_at(p, t.width, b);
        }
        continue;
      }
      for (; r < end; r++) {
        const uint8_t *p = base + (size_t)r * row_bytes;
        unsigned b = 0u;
        for (; b + 3u < batch_n; b += 4u) {
          float o0, o1, o2, o3;
          dot_q8_0_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
          out[(size_t)(b + 0u) * stride + r] += o0;
          out[(size_t)(b + 1u) * stride + r] += o1;
          out[(size_t)(b + 2u) * stride + r] += o2;
          out[(size_t)(b + 3u) * stride + r] += o3;
        }
        for (; b < batch_n; b++)
          out[(size_t)b * stride + r] += dot_q8_0_at(p, t.width, b);
      }
      continue;
    }
#endif
    fail();
  }
}

__attribute__((noinline)) AIAH_API void
matvec_batch_multi_worker_avx2(unsigned tid) {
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
      unsigned ti = 0u;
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
        if (use_avx2 && use_fma && use_f16c && batch_n >= 2u &&
            batch_n <= 16u) {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_spec_strided_avx2(p0, row_bytes, t.width, batch_n,
                                             np0, row_bytes, out + r, stride);
          }
        } else if (use_avx2 && use_fma && use_f16c && batch_n >= 17u) {
          float tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
          for (; r + 7u < r_end; r += 8u) {
            dot_q6_k_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                     8u, t.width, batch_n, tile);
            store_tile8_avx2(tile, out, stride, r, batch_n);
          }
        }
#endif
        for (; r + 1u < r_end; r += 2u) {
          const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
            dot_q6_k_batch_avx2(p0, t.width, batch_n, vals0);
            dot_q6_k_batch_avx2(p0 + row_bytes, t.width, batch_n, vals1);
          } else
#endif
          {
            dot_q6_k_batch_scalar(p0, t.width, batch_n, vals0);
            dot_q6_k_batch_scalar(p0 + row_bytes, t.width, batch_n, vals1);
          }
          for (unsigned b = 0u; b < batch_n; b++) {
            out[(size_t)b * stride + r + 0u] = vals0[b];
            out[(size_t)b * stride + r + 1u] = vals1[b];
          }
        }
        if (r < r_end) {
          const uint8_t *pr = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c)
            dot_q6_k_batch_avx2(pr, t.width, batch_n, vals0);
          else
#endif
            dot_q6_k_batch_scalar(pr, t.width, batch_n, vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
      if (t.type == GGML_TYPE_Q6_K_TILE4) {
        matvec_batch_range_direct_avx2(t, r, r_end, out, 0u, stride, batch_n);
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q4_k_4rows_spec_avx2(p0, row_bytes, t.width, batch_n, np0,
                                     row_bytes, out + r, stride);
          }
          for (; r < r_end; r++) {
            dot_q4_k_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                                vals0);
            for (unsigned b = 0u; b < batch_n; b++)
              out[(size_t)b * stride + r] = vals0[b];
          }
          idx = sub_end;
          continue;
        }
#endif
        for (; r < r_end; r++) {
          dot_q4_k_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                                vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          for (; r + 3u < r_end; r += 4u) {
            const uint8_t *p0 = base + (size_t)r * row_bytes;
            const uint8_t *np0 =
                (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
            dot_q5_k_4rows_spec_avx2(p0, row_bytes, t.width, batch_n, np0,
                                     row_bytes, out + r, stride);
          }
          for (; r < r_end; r++) {
            dot_q5_k_batch_avx2(base + (size_t)r * row_bytes, t.width, batch_n,
                                vals0);
            for (unsigned b = 0u; b < batch_n; b++)
              out[(size_t)b * stride + r] = vals0[b];
          }
          idx = sub_end;
          continue;
        }
#endif
        for (; r < r_end; r++) {
          dot_q5_k_batch_scalar(base + (size_t)r * row_bytes, t.width, batch_n,
                                vals0);
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = vals0[b];
        }
        idx = sub_end;
        continue;
      }
#endif
#if AIAH_ENABLE_Q8_0
      if (t.type == GGML_TYPE_Q8_0) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c && batch_n >= 2u &&
            t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u) {
          if (batch_n <= 16u) {
            for (; r + 3u < r_end; r += 4u) {
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < r_end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q8_0_4rows_spec_strided_avx2(p0, row_bytes, t.width, batch_n,
                                               np0, row_bytes, out + r, stride);
            }
          } else {
            float tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
            for (; r + 7u < r_end; r += 8u) {
              dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                       8u, t.width, batch_n, tile);
              store_tile8_avx2(tile, out, stride, r, batch_n);
            }
          }
          if (r + 1u < r_end) {
            float tile2[2][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
            for (; r + 1u < r_end; r += 2u) {
              dot_q8_0_tile_batch_avx2(base + (size_t)r * row_bytes, row_bytes,
                                       2u, t.width, batch_n, tile2);
              for (unsigned b = 0u; b < batch_n; b++) {
                out[(size_t)b * stride + r + 0u] = tile2[0][b];
                out[(size_t)b * stride + r + 1u] = tile2[1][b];
              }
            }
          }
        }
#endif
        for (; r < r_end; r++) {
          const uint8_t *p = base + (size_t)r * row_bytes;
          unsigned b = 0u;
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

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
__attribute__((noinline)) AIAH_API void
matvec_batch_swiglu_worker_direct_avx2(unsigned tid, Tensor tg, Tensor tu,
                                       float *out, unsigned stride,
                                       unsigned batch_n, int prep_q8k) {
  unsigned rows = tg.rows;
  size_t rbg = tensor_row_bytes(tg.width, tg.type);
  size_t rbu = tensor_row_bytes(tu.width, tu.type);
  const uint8_t *bg = weights_base + tg.offset;
  const uint8_t *bu = weights_base + tu.offset;
  const unsigned align = prep_q8k ? 256u : 8u;
  const unsigned chunk = prep_q8k ? 256u : 32u;
  float gvals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float uvals0[AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
  float (*local_blk)[256] = swiglu_blk_buf[tid];
  int did_static = 0;
  unsigned range_start, range_end;
  while (smp_next_range_static80(tid, rows, align, chunk, &did_static,
                                 &range_start, &range_end)) {
    for (unsigned blk_start = range_start; blk_start < range_end;
         blk_start += chunk) {
      unsigned blk_end = blk_start + chunk;
      if (blk_end > range_end)
        blk_end = range_end;
      int use_local = prep_q8k && (blk_end - blk_start == 256u);
      unsigned r = blk_start;
#if AIAH_ENABLE_Q6_K && !defined(AIAH_HOST_TEST)
      if (use_avx2 && use_fma && use_f16c && batch_n >= 2u && batch_n <= 16u &&
          tg.type == GGML_TYPE_Q6_K && tu.type == GGML_TYPE_Q6_K) {
        float g4[16][4] __attribute__((aligned(16)));
        float u4[16][4] __attribute__((aligned(16)));
        float u_blk[16][256] __attribute__((aligned(32)));
        if (use_local) {
          const uint8_t *bu_blk = bu + (size_t)blk_start * rbu;
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            int has_next = (r + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pg + rbg * 4u) : bu_blk;
            size_t next_rb = has_next ? rbg : rbu;
            dot_q6_k_4rows_spec_strided_avx2(pg, rbg, tg.width, batch_n, next_p,
                                             next_rb,
                                             &local_blk[0][r - blk_start],
                                             256u);
          }
          const uint8_t *next_bg_blk =
              (blk_end + 3u < range_end) ? (bg + (size_t)blk_end * rbg)
                                         : (const uint8_t *)0;
          for (unsigned ru = blk_start; ru + 3u < blk_end; ru += 4u) {
            const uint8_t *pu = bu + (size_t)ru * rbu;
            int has_next = (ru + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pu + rbu * 4u) : next_bg_blk;
            size_t next_rb = has_next ? rbu : rbg;
            dot_q6_k_4rows_spec_strided_avx2(pu, rbu, tu.width, batch_n, next_p,
                                             next_rb, &u_blk[0][ru - blk_start],
                                             256u);
          }
          for (unsigned b = 0u; b < batch_n; b++)
            silu_mul_avx2(local_blk[b], local_blk[b], u_blk[b], 256u);
        } else {
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            const uint8_t *pu = bu + (size_t)r * rbu;
            const uint8_t *next_pg =
                (r + 7u < blk_end) ? (pg + rbg * 4u) : (const uint8_t *)0;
            dot_q6_k_4rows_spec_strided_avx2(pg, rbg, tg.width, batch_n, pu,
                                             rbu, &g4[0][0], 4u);
            dot_q6_k_4rows_spec_strided_avx2(pu, rbu, tu.width, batch_n,
                                             next_pg, rbg, &u4[0][0], 4u);
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      } else if (use_avx2 && use_fma && use_f16c && batch_n >= 17u &&
                 tg.type == GGML_TYPE_Q6_K && tu.type == GGML_TYPE_Q6_K) {
        struct {
          float g[8][AIAH_PREFILL_BATCH];
          float pad[64];
          float u[8][AIAH_PREFILL_BATCH];
        } gu __attribute__((aligned(64)));
        for (; r + 7u < blk_end; r += 8u) {
          dot_q6_k_swiglu_tile_batch_avx2(bg + (size_t)r * rbg, rbg,
                                          bu + (size_t)r * rbu, rbu, 8u,
                                          tg.width, batch_n, gu.g, gu.u);
          for (unsigned rr = 0u; rr < 8u; rr++)
            silu_mul_avx2(gu.g[rr], gu.g[rr], gu.u[rr], batch_n);
          if (use_local) {
            store_tile8_avx2(gu.g, &local_blk[0][0], 256u, r - blk_start,
                             batch_n);
          } else {
            store_tile8_avx2(gu.g, out, stride, r, batch_n);
          }
        }
      } else if (use_avx2 && use_fma && use_f16c && batch_n >= 1u &&
                 batch_n <= 16u && (r & 3u) == 0u &&
                 tg.type == GGML_TYPE_Q6_K_TILE4 &&
                 tu.type == GGML_TYPE_Q6_K_TILE4) {
        float g4[16][4] __attribute__((aligned(16)));
        float u4[16][4] __attribute__((aligned(16)));
        float u_blk[16][256] __attribute__((aligned(32)));
        if (use_local) {
          const Q6kTile4Blk *bu_blk =
              (const Q6kTile4Blk *)(bu + (size_t)blk_start * rbu);
          for (; r + 3u < blk_end; r += 4u) {
            const Q6kTile4Blk *pg =
                (const Q6kTile4Blk *)(bg + (size_t)r * rbg);
            const Q6kTile4Blk *next_p =
                (r + 7u < blk_end)
                    ? (const Q6kTile4Blk *)(bg + (size_t)(r + 4u) * rbg)
                    : bu_blk;
            dot_q6_k_tile4_spec_strided_avx2(pg, tg.width, batch_n, next_p,
                                             &local_blk[0][r - blk_start],
                                             256u);
          }
          const Q6kTile4Blk *next_bg_blk =
              (blk_end + 3u < range_end)
                  ? (const Q6kTile4Blk *)(bg + (size_t)blk_end * rbg)
                  : (const Q6kTile4Blk *)0;
          for (unsigned ru = blk_start; ru + 3u < blk_end; ru += 4u) {
            const Q6kTile4Blk *pu =
                (const Q6kTile4Blk *)(bu + (size_t)ru * rbu);
            const Q6kTile4Blk *next_p =
                (ru + 7u < blk_end)
                    ? (const Q6kTile4Blk *)(bu + (size_t)(ru + 4u) * rbu)
                    : next_bg_blk;
            dot_q6_k_tile4_spec_strided_avx2(pu, tu.width, batch_n, next_p,
                                             &u_blk[0][ru - blk_start], 256u);
          }
          for (unsigned b = 0u; b < batch_n; b++)
            silu_mul_avx2(local_blk[b], local_blk[b], u_blk[b], 256u);
        } else {
          for (; r + 3u < blk_end; r += 4u) {
            const Q6kTile4Blk *pg =
                (const Q6kTile4Blk *)(bg + (size_t)r * rbg);
            const Q6kTile4Blk *pu =
                (const Q6kTile4Blk *)(bu + (size_t)r * rbu);
            const Q6kTile4Blk *next_pg =
                (r + 7u < blk_end)
                    ? (const Q6kTile4Blk *)(bg + (size_t)(r + 4u) * rbg)
                    : (const Q6kTile4Blk *)0;
            dot_q6_k_tile4_spec_strided_avx2(pg, tg.width, batch_n, pu,
                                             &g4[0][0], 4u);
            dot_q6_k_tile4_spec_strided_avx2(pu, tu.width, batch_n, next_pg,
                                             &u4[0][0], 4u);
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = out + (size_t)b * stride + r;
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      }
#endif
#if AIAH_ENABLE_Q6_K
      if ((r & 3u) == 0u && r + 3u < blk_end &&
          tg.type == GGML_TYPE_Q6_K_TILE4 && tu.type == GGML_TYPE_Q6_K_TILE4) {
        float g4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
        float u4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
        for (; r + 3u < blk_end; r += 4u) {
          dot_q6_k_tile4_scalar((const Q6kTile4Blk *)(bg + (size_t)r * rbg),
                                tg.width, batch_n, &g4[0][0], 4u);
          dot_q6_k_tile4_scalar((const Q6kTile4Blk *)(bu + (size_t)r * rbu),
                                tu.width, batch_n, &u4[0][0], 4u);
          unsigned loc = r - blk_start;
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = use_local ? (local_blk[b] + loc)
                                   : (out + (size_t)b * stride + r);
            dst[0] = silu_f(g4[b][0]) * u4[b][0];
            dst[1] = silu_f(g4[b][1]) * u4[b][1];
            dst[2] = silu_f(g4[b][2]) * u4[b][2];
            dst[3] = silu_f(g4[b][3]) * u4[b][3];
          }
        }
      }
#endif
#if (AIAH_ENABLE_Q4_K || AIAH_ENABLE_Q5_K) && !defined(AIAH_HOST_TEST)
      if (use_avx2 && use_fma && use_f16c &&
          ((0
#if AIAH_ENABLE_Q4_K
            || tg.type == GGML_TYPE_Q4_K
#endif
#if AIAH_ENABLE_Q5_K
            || tg.type == GGML_TYPE_Q5_K
#endif
            ) &&
           (0
#if AIAH_ENABLE_Q4_K
            || tu.type == GGML_TYPE_Q4_K
#endif
#if AIAH_ENABLE_Q5_K
            || tu.type == GGML_TYPE_Q5_K
#endif
            )) &&
          r + 3u < blk_end) {
        if (use_local && batch_n <= 16u) {
          float u_blk[16][256] __attribute__((aligned(32)));
          const uint8_t *bu_blk = bu + (size_t)blk_start * rbu;
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            int has_next = (r + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pg + rbg * 4u) : bu_blk;
            size_t next_rb = has_next ? rbg : rbu;
            unsigned loc = r - blk_start;
#if AIAH_ENABLE_Q4_K
            if (tg.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx2(pg, rbg, tg.width, batch_n, next_p,
                                       next_rb, &local_blk[0][loc], 256u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx2(pg, rbg, tg.width, batch_n, next_p,
                                       next_rb, &local_blk[0][loc], 256u);
#else
              fail();
#endif
          }
          const uint8_t *next_bg_blk =
              (blk_end + 3u < range_end) ? (bg + (size_t)blk_end * rbg)
                                         : (const uint8_t *)0;
          for (unsigned ru = blk_start; ru + 3u < blk_end; ru += 4u) {
            const uint8_t *pu = bu + (size_t)ru * rbu;
            int has_next = (ru + 7u < blk_end);
            const uint8_t *next_p = has_next ? (pu + rbu * 4u) : next_bg_blk;
            size_t next_rb = has_next ? rbu : rbg;
            unsigned loc = ru - blk_start;
#if AIAH_ENABLE_Q4_K
            if (tu.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx2(pu, rbu, tu.width, batch_n, next_p,
                                       next_rb, &u_blk[0][loc], 256u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx2(pu, rbu, tu.width, batch_n, next_p,
                                       next_rb, &u_blk[0][loc], 256u);
#else
              fail();
#endif
          }
          for (unsigned b = 0u; b < batch_n; b++)
            silu_mul_avx2(local_blk[b], local_blk[b], u_blk[b], 256u);
        } else {
          float g4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
          float u4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
          for (; r + 3u < blk_end; r += 4u) {
            const uint8_t *pg = bg + (size_t)r * rbg;
            const uint8_t *pu = bu + (size_t)r * rbu;
            const uint8_t *next_pg =
                (r + 7u < blk_end) ? (pg + rbg * 4u) : (const uint8_t *)0;
#if AIAH_ENABLE_Q4_K
            if (tg.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx2(pg, rbg, tg.width, batch_n, pu, rbu,
                                       &g4[0][0], 4u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx2(pg, rbg, tg.width, batch_n, pu, rbu,
                                       &g4[0][0], 4u);
#else
              fail();
#endif
#if AIAH_ENABLE_Q4_K
            if (tu.type == GGML_TYPE_Q4_K)
              dot_q4_k_4rows_spec_avx2(pu, rbu, tu.width, batch_n, next_pg, rbg,
                                       &u4[0][0], 4u);
            else
#endif
#if AIAH_ENABLE_Q5_K
              dot_q5_k_4rows_spec_avx2(pu, rbu, tu.width, batch_n, next_pg, rbg,
                                       &u4[0][0], 4u);
#else
              fail();
#endif
            unsigned loc = r - blk_start;
            for (unsigned b = 0u; b < batch_n; b++) {
              float *dst = use_local ? (local_blk[b] + loc)
                                     : (out + (size_t)b * stride + r);
              dst[0] = silu_f(g4[b][0]) * u4[b][0];
              dst[1] = silu_f(g4[b][1]) * u4[b][1];
              dst[2] = silu_f(g4[b][2]) * u4[b][2];
              dst[3] = silu_f(g4[b][3]) * u4[b][3];
            }
          }
        }
      }
#endif
      for (; r < blk_end; r++) {
        const uint8_t *pg = bg + (size_t)r * rbg;
        const uint8_t *pu = bu + (size_t)r * rbu;
        unsigned loc = r - blk_start;
#if AIAH_ENABLE_Q6_K
        if (tg.type == GGML_TYPE_Q6_K && tu.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
            dot_q6_k_batch_avx2(pg, tg.width, batch_n, gvals0);
            dot_q6_k_batch_avx2(pu, tu.width, batch_n, uvals0);
            silu_mul_avx2(gvals0, gvals0, uvals0, batch_n);
            if (use_local) {
              for (unsigned b = 0u; b < batch_n; b++)
                local_blk[b][loc] = gvals0[b];
            } else {
              for (unsigned b = 0u; b < batch_n; b++)
                out[(size_t)b * stride + r] = gvals0[b];
            }
            continue;
          }
#endif
          dot_q6_k_batch_scalar(pg, tg.width, batch_n, gvals0);
          dot_q6_k_batch_scalar(pu, tu.width, batch_n, uvals0);
        } else
#endif
        {
#if AIAH_ENABLE_Q6_K
          if (tg.type == GGML_TYPE_Q6_K_TILE4)
            dot_q6_k_tile4_row_scalar(
                (const Q6kTile4Blk *)(bg + (size_t)(r & ~3u) * rbg), r & 3u,
                tg.width, batch_n, gvals0);
          else
#endif
#if AIAH_ENABLE_Q4_K
          if (tg.type == GGML_TYPE_Q4_K)
            dot_q4_k_batch_row(pg, tg.width, batch_n, gvals0);
          else
#endif
#if AIAH_ENABLE_Q5_K
          if (tg.type == GGML_TYPE_Q5_K)
            dot_q5_k_batch_row(pg, tg.width, batch_n, gvals0);
          else
#endif
            dot_q6_k_batch_row(pg, tg.width, batch_n, gvals0);
#if AIAH_ENABLE_Q6_K
          if (tu.type == GGML_TYPE_Q6_K_TILE4)
            dot_q6_k_tile4_row_scalar(
                (const Q6kTile4Blk *)(bu + (size_t)(r & ~3u) * rbu), r & 3u,
                tu.width, batch_n, uvals0);
          else
#endif
#if AIAH_ENABLE_Q4_K
          if (tu.type == GGML_TYPE_Q4_K)
            dot_q4_k_batch_row(pu, tu.width, batch_n, uvals0);
          else
#endif
#if AIAH_ENABLE_Q5_K
          if (tu.type == GGML_TYPE_Q5_K)
            dot_q5_k_batch_row(pu, tu.width, batch_n, uvals0);
          else
#endif
            dot_q6_k_batch_row(pu, tu.width, batch_n, uvals0);
        }
        if (use_local) {
          for (unsigned b = 0u; b < batch_n; b++)
            local_blk[b][loc] = silu_f(gvals0[b]) * uvals0[b];
        } else {
          for (unsigned b = 0u; b < batch_n; b++)
            out[(size_t)b * stride + r] = silu_f(gvals0[b]) * uvals0[b];
        }
      }
      if (use_local) {
        unsigned bi = blk_start >> 8;
        for (unsigned b = 0u; b < batch_n; b++)
          prepare_q8_k_batch_block_alt(local_blk[b], bi, b);
      }
    }
  }
}
#endif

#ifndef AIAH_HOST_TEST
// Zero-transpose row-major 8-wide AVX2 LM-head tile update for batch_n <= 64:
// matches lm_update_tile16_avx512 with exact unsigned lowest-ID tie-breaking,
// ignore_eos, NaN tracking on EOS & normal rows, slot0 streaming, and optional
// forced_skip_mask (0 stack t_buf, 0 store_tile8_avx2 transpose).
__attribute__((noinline, target("avx2"))) static void
lm_update_tile8_avx2(unsigned r_base,
                     const float lm_tile[8][AIAH_PREFILL_BATCH],
                     unsigned batch_n, int ignore_eos, float *slot0,
                     uint64_t forced_skip_mask, unsigned *local_id,
                     float *local_val, float *local_second_val,
                     int *local_found, int *local_nan) {
  if (slot0) {
    __m256 vs0 = _mm256_setr_ps(
        lm_tile[0][0], lm_tile[1][0], lm_tile[2][0], lm_tile[3][0],
        lm_tile[4][0], lm_tile[5][0], lm_tile[6][0], lm_tile[7][0]);
    if ((((uintptr_t)(slot0 + r_base)) & 31u) == 0u)
      _mm256_stream_ps(slot0 + r_base, vs0);
    else
      _mm256_storeu_ps(slot0 + r_base, vs0);
  }
  unsigned eos_mask = ignore_eos ? aiah_eos_tile_mask(r_base, 8u) : 0u;
  unsigned b0 = 0u;
  for (; b0 + 7u < batch_n; b0 += 8u) {
    unsigned skip_byte = (unsigned)((forced_skip_mask >> b0) & 0xffu);
    if (skip_byte == 0xffu)
      continue;
    int active_bits = (int)(~skip_byte & 0xffu);
    __m256 second_v = _mm256_loadu_ps(local_second_val + b0);
    int found2_bits = 0;
    for (unsigned k = 0u; k < 8u; k++) {
      if (((active_bits >> k) & 1) && local_found[b0 + k] >= 2)
        found2_bits |= (1 << k);
    }
    int nan_bits = 0;
    for (unsigned rr = 0u; rr < 8u; rr++) {
      __m256 v = _mm256_loadu_ps(lm_tile[rr] + b0);
      __m256 rnan_v = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
      int rnan_bits = _mm256_movemask_ps(rnan_v) & active_bits;
      nan_bits |= rnan_bits;
      if ((eos_mask >> rr) & 1u)
        continue;
      int valid_bits = active_bits & ~rnan_bits;
      int need2_bits = valid_bits & ~found2_bits;
      int ge2_bits =
          _mm256_movemask_ps(_mm256_cmp_ps(v, second_v, _CMP_GE_OQ)) &
          found2_bits & valid_bits;
      int cand_bits = ge2_bits | need2_bits;
      if (__builtin_expect(cand_bits != 0, 0)) {
        unsigned rid = r_base + rr;
        for (unsigned k = 0u; k < 8u; k++) {
          if (!((cand_bits >> k) & 1))
            continue;
          unsigned b = b0 + k;
          lm_top2_update(&local_id[b], &local_val[b], &local_second_val[b],
                         &local_found[b], rid, lm_tile[rr][b]);
          if (local_found[b] >= 2)
            found2_bits |= (1 << k);
        }
        second_v = _mm256_loadu_ps(local_second_val + b0);
      }
    }
    if (__builtin_expect(nan_bits != 0, 0)) {
      for (unsigned k = 0u; k < 8u; k++)
        if ((nan_bits >> k) & 1)
          local_nan[b0 + k] = 1;
    }
  }
  for (unsigned b = b0; b < batch_n; b++) {
    if ((forced_skip_mask >> b) & 1ull)
      continue;
    unsigned bid = local_id[b];
    float bval = local_val[b];
    float bsec = local_second_val[b];
    int bfound = local_found[b];
    int bnan = local_nan[b];
    for (unsigned rr = 0u; rr < 8u; rr++) {
      float v = lm_tile[rr][b];
      if (v != v) {
        bnan = 1;
        continue;
      }
      if ((eos_mask >> rr) & 1u)
        continue;
      lm_top2_update(&bid, &bval, &bsec, &bfound, r_base + rr, v);
    }
    local_id[b] = bid;
    local_val[b] = bval;
    local_second_val[b] = bsec;
    local_found[b] = bfound;
    local_nan[b] = bnan;
  }
}

__attribute__((noinline, target("avx2"))) static void
lm_update_tbuf8_avx2(unsigned r_base, const float t_buf[][8], unsigned batch_n,
                     int ignore_eos, float *slot0, uint64_t forced_skip_mask,
                     unsigned *local_id, float *local_val,
                     float *local_second_val, int *local_found,
                     int *local_nan) {
  if (slot0) {
    __m256 vs0 = _mm256_load_ps(t_buf[0]);
    if ((((uintptr_t)(slot0 + r_base)) & 31u) == 0u)
      _mm256_stream_ps(slot0 + r_base, vs0);
    else
      _mm256_storeu_ps(slot0 + r_base, vs0);
  }
  int eos_mask = 0;
  if (ignore_eos)
    eos_mask = (int)aiah_eos_tile_mask(r_base, 8u);
  for (unsigned b = 0u; b < batch_n; b++) {
    if ((forced_skip_mask >> b) & 1ull)
      continue;
    __m256 vb = _mm256_load_ps(t_buf[b]);
    int nan_m = _mm256_movemask_ps(_mm256_cmp_ps(vb, vb, _CMP_UNORD_Q));
    if (nan_m)
      local_nan[b] = 1;
    int cand_m =
        (local_found[b] >= 2)
            ? _mm256_movemask_ps(_mm256_cmp_ps(
                  vb, _mm256_set1_ps(local_second_val[b]), _CMP_GE_OQ))
            : (nan_m ^ 0xff);
    cand_m &= ~(eos_mask | nan_m);
    if (__builtin_expect(cand_m != 0, 0)) {
      for (unsigned rr = 0u; rr < 8u; rr++) {
        if (!((cand_m >> rr) & 1))
          continue;
        lm_top2_update(&local_id[b], &local_val[b], &local_second_val[b],
                       &local_found[b], r_base + rr, t_buf[b][rr]);
      }
    }
  }
}

__attribute__((noinline, target("avx2"))) static void
lm_update_tbuf8_indexed_avx2(unsigned r_base, const float t_buf[][8],
                             const uint8_t *active_idx, unsigned active_n,
                             int ignore_eos, float *slot0, unsigned *local_id,
                             float *local_val, float *local_second_val,
                             int *local_found, int *local_nan) {
  if (slot0 && active_n > 0u && active_idx[0] == 0u) {
    __m256 vs0 = _mm256_load_ps(t_buf[0]);
    if ((((uintptr_t)(slot0 + r_base)) & 31u) == 0u)
      _mm256_stream_ps(slot0 + r_base, vs0);
    else
      _mm256_storeu_ps(slot0 + r_base, vs0);
  }
  int eos_mask = 0;
  if (ignore_eos)
    eos_mask = (int)aiah_eos_tile_mask(r_base, 8u);
  for (unsigned k = 0u; k < active_n; k++) {
    unsigned b = active_idx[k];
    __m256 vb = _mm256_load_ps(t_buf[k]);
    int nan_m = _mm256_movemask_ps(_mm256_cmp_ps(vb, vb, _CMP_UNORD_Q));
    if (nan_m)
      local_nan[b] = 1;
    int cand_m =
        (local_found[b] >= 2)
            ? _mm256_movemask_ps(_mm256_cmp_ps(
                  vb, _mm256_set1_ps(local_second_val[b]), _CMP_GE_OQ))
            : (nan_m ^ 0xff);
    cand_m &= ~(eos_mask | nan_m);
    if (__builtin_expect(cand_m != 0, 0)) {
      for (unsigned rr = 0u; rr < 8u; rr++) {
        if (!((cand_m >> rr) & 1))
          continue;
        lm_top2_update(&local_id[b], &local_val[b], &local_second_val[b],
                       &local_found[b], r_base + rr, t_buf[k][rr]);
      }
    }
  }
}
#endif

__attribute__((noinline)) AIAH_API void
matvec_batch_lm_head_worker_avx2(unsigned tid) {
  if (tid == 0u)
    mv_lm_clear_runner_ups(QUANT_SPEC_MAX_BATCH);
  Tensor t = mv_tensor;
  unsigned batch_n = mv_lm_batch_n;
  int ignore_eos = mv_lm_ignore_eos;
  uint64_t forced_skip = mv_lm_forced_skip_mask;
  uint64_t active_mask =
      (batch_n >= 64u) ? ~0ull : ((1ull << batch_n) - 1ull);
  if ((active_mask & ~forced_skip) == 0ull)
    return;
  float *slot0 = (forced_skip & 1ull) ? (float *)0 : mv_lm_slot0_logits;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  float vals0[QUANT_SPEC_MAX_BATCH] __attribute__((aligned(64)));
  float vals1[QUANT_SPEC_MAX_BATCH] __attribute__((aligned(64)));
  unsigned local_id[QUANT_SPEC_MAX_BATCH];
  float local_val[QUANT_SPEC_MAX_BATCH];
  float local_second_val[QUANT_SPEC_MAX_BATCH];
  int local_found[QUANT_SPEC_MAX_BATCH];
  int local_nan[QUANT_SPEC_MAX_BATCH];
  for (unsigned b = 0u; b < batch_n; b++) {
    local_id[b] = 0u;
    local_val[b] = -1e30f;
    local_second_val[b] = -1e30f;
    local_found[b] = 0;
    local_nan[b] = 0;
  }

#define LM_UPDATE_ROW_AVX2(row_idx, vals, n_active, skip_mask)                 \
  do {                                                                         \
    unsigned rid_ = (row_idx);                                                 \
    if (slot0)                                                                 \
      slot0[rid_] = (vals)[0];                                                 \
    int skip_ = ignore_eos && aiah_is_eos_id(rid_);                            \
    unsigned lim_ = (n_active);                                                \
    uint64_t sm_ = (skip_mask);                                                \
    for (unsigned b_ = 0u; b_ < lim_; b_++) {                                  \
      if ((sm_ >> b_) & 1ull)                                                  \
        continue;                                                              \
      float v_ = (vals)[b_];                                                   \
      if (v_ != v_) {                                                          \
        local_nan[b_] = 1;                                                     \
        continue;                                                              \
      }                                                                        \
      if (skip_)                                                               \
        continue;                                                              \
      lm_top2_update(&local_id[b_], &local_val[b_], &local_second_val[b_],     \
                     &local_found[b_], rid_, v_);                              \
    }                                                                          \
  } while (0)

  unsigned nw = ap_workers + 1u;
  // F3 Exact Grammar Subset fast path (<= 128 candidate vocab rows):
  unsigned subset_n = mv_lm_subset_count;
  const uint32_t *subset_ids = mv_lm_subset_ids;
  if (subset_n > 0u && subset_n <= 128u && subset_ids != (const uint32_t *)0) {
    unsigned eff_n = lm_effective_cur_n(batch_n, forced_skip);
    int slot0_i8 = mv_lm_slot0_has_i8;
    for (unsigned si = tid; si < subset_n; si += nw) {
      unsigned rid = subset_ids[si];
      if (rid >= rows)
        continue;
      const uint8_t *pr = base + (size_t)rid * row_bytes;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          if (eff_n == 1u && slot0_i8)
            vals0[0] = dot_q6_k_avx2_bx(pr, act_q8_k, t.width);
          else
            dot_q6_k_batch_avx2(pr, t.width, eff_n, vals0);
        } else
#endif
        {
          if (eff_n == 1u && slot0_i8)
            vals0[0] = dot_q6_k_scalar(pr, t.width);
          else
            dot_q6_k_batch_scalar(pr, t.width, eff_n, vals0);
        }
        LM_UPDATE_ROW_AVX2(rid, vals0, eff_n, forced_skip);
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
        dot_q4_k_batch_row(pr, t.width, eff_n, vals0);
        LM_UPDATE_ROW_AVX2(rid, vals0, eff_n, forced_skip);
        continue;
      }
#endif
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
        dot_q5_k_batch_row(pr, t.width, eff_n, vals0);
        LM_UPDATE_ROW_AVX2(rid, vals0, eff_n, forced_skip);
        continue;
      }
#endif
      fail();
    }
    goto merge_results_avx2;
  }

  {
    const unsigned chunk = 512u;
    int two_phase = (rows > 16384u && mv_lm_prune_start < mv_lm_prune_end);
    unsigned p2_off = two_phase ? 16384u : 0u;
    unsigned p2_rows = rows - p2_off;
    unsigned p2_chunk = two_phase ? 128u : chunk;
    unsigned p1_per = two_phase ? ((16384u / nw) & ~15u) : 0u;
    unsigned p1_s = tid * p1_per;
    unsigned p1_e = (tid + 1u == nw) ? 16384u : (p1_s + p1_per);
    int phase = two_phase ? 0 : 1;
    int did_static = 0;
    unsigned start, end;
    for (;;) {
      if (phase == 0) {
        phase = 1;
        start = p1_s;
        end = p1_e;
        if (start >= end)
          continue;
      } else {
        if (!smp_next_range(tid, p2_rows, 16u, p2_chunk, &did_static, &start,
                            &end))
          break;
        start += p2_off;
        end += p2_off;
      }
      uint64_t skip0 = lm_cur_skip_mask(forced_skip);
      unsigned cur0 = lm_effective_cur_n(
          __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED), skip0);
      if (cur0 == 0u)
        break;
      unsigned r = start;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          int u8_act = quant_batch_u8_act;
          int slot0_i8 = mv_lm_slot0_has_i8;
          if (cur0 == 1u && (slot0_i8 || u8_act)) {
            if (slot0_i8) {
              matvec_q6k_8rows_track_avx2(base, row_bytes, t.width, r, end,
                                          slot0, ignore_eos, &local_id[0],
                                          &local_val[0], &local_second_val[0],
                                          &local_found[0], &local_nan[0]);
            } else {
              matvec_q6k_8rows_track_slot0_u8_avx2(
                  base, row_bytes, t.width, r, end, slot0, ignore_eos,
                  &local_id[0], &local_val[0], &local_second_val[0],
                  &local_found[0], &local_nan[0]);
            }
            continue;
          }
          if (batch_n >= 2u && batch_n <= 16u) {
            float t_buf[16][8] __attribute__((aligned(32)));
            for (; r + 7u < end; r += 8u) {
              unsigned raw_n =
                  __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
              uint64_t skip_now = lm_cur_skip_mask(forced_skip);
              unsigned cur_n = lm_effective_cur_n(raw_n, skip_now);
              if (cur_n == 0u) {
                r = end;
                break;
              }
              if (cur_n == 1u && (slot0_i8 || u8_act)) {
                if (slot0_i8) {
                  matvec_q6k_8rows_track_avx2(
                      base, row_bytes, t.width, r, end, slot0, ignore_eos,
                      &local_id[0], &local_val[0], &local_second_val[0],
                      &local_found[0], &local_nan[0]);
                } else {
                  matvec_q6k_8rows_track_slot0_u8_avx2(
                      base, row_bytes, t.width, r, end, slot0, ignore_eos,
                      &local_id[0], &local_val[0], &local_second_val[0],
                      &local_found[0], &local_nan[0]);
                }
                r = end;
                break;
              }
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *p4 = p0 + row_bytes * 4u;
              const uint8_t *p8 =
                  (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
              uint8_t active_idx[16] __attribute__((aligned(16)));
              unsigned active_n =
                  __builtin_expect(skip_now == 0ull, 1)
                      ? cur_n
                      : lm_compact_active_lanes(cur_n, skip_now, active_idx);
              if (__builtin_expect(active_n < cur_n, 0)) {
                dot_q6_k_4rows_spec_indexed_strided_avx2(
                    p0, row_bytes, t.width, active_idx, active_n, p4, row_bytes,
                    &t_buf[0][0], 8u);
                dot_q6_k_4rows_spec_indexed_strided_avx2(
                    p4, row_bytes, t.width, active_idx, active_n, p8, row_bytes,
                    &t_buf[0][4], 8u);
                lm_update_tbuf8_indexed_avx2(
                    r, t_buf, active_idx, active_n, ignore_eos, slot0, local_id,
                    local_val, local_second_val, local_found, local_nan);
              } else {
                dot_q6_k_4rows_spec_strided_avx2(p0, row_bytes, t.width, cur_n,
                                                 p4, row_bytes, &t_buf[0][0],
                                                 8u);
                dot_q6_k_4rows_spec_strided_avx2(p4, row_bytes, t.width, cur_n,
                                                 p8, row_bytes, &t_buf[0][4],
                                                 8u);
                lm_update_tbuf8_avx2(r, t_buf, cur_n, ignore_eos, slot0,
                                     skip_now, local_id, local_val,
                                     local_second_val, local_found, local_nan);
              }
              if (cur_n > 1u)
                (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                     local_found);
            }
            if (slot0)
              _mm_sfence();
          } else if (batch_n >= 17u) {
            float lm_tile[8][AIAH_PREFILL_BATCH] __attribute__((aligned(32)));
            float t_buf[16][8] __attribute__((aligned(32)));
            for (; r + 7u < end; r += 8u) {
              unsigned raw_n =
                  __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
              uint64_t skip_now = lm_cur_skip_mask(forced_skip);
              unsigned cur_n = lm_effective_cur_n(raw_n, skip_now);
              if (cur_n == 0u) {
                r = end;
                break;
              }
              if (cur_n == 1u && (slot0_i8 || u8_act)) {
                if (slot0_i8) {
                  matvec_q6k_8rows_track_avx2(
                      base, row_bytes, t.width, r, end, slot0, ignore_eos,
                      &local_id[0], &local_val[0], &local_second_val[0],
                      &local_found[0], &local_nan[0]);
                } else {
                  matvec_q6k_8rows_track_slot0_u8_avx2(
                      base, row_bytes, t.width, r, end, slot0, ignore_eos,
                      &local_id[0], &local_val[0], &local_second_val[0],
                      &local_found[0], &local_nan[0]);
                }
                r = end;
                break;
              }
              uint8_t active_idx[16] __attribute__((aligned(16)));
              unsigned active_n =
                  __builtin_expect(skip_now == 0ull, 1)
                      ? cur_n
                      : lm_compact_active_lanes_le16(cur_n, skip_now,
                                                     active_idx);
              if (__builtin_expect(active_n == 0u, 0)) {
                r = end;
                break;
              }
              if (active_n <= 16u) {
                const uint8_t *p0 = base + (size_t)r * row_bytes;
                const uint8_t *p4 = p0 + row_bytes * 4u;
                const uint8_t *p8 =
                    (r + 11u < end) ? (p0 + row_bytes * 8u)
                                    : (const uint8_t *)0;
                if (__builtin_expect(active_n < cur_n, 0)) {
                  dot_q6_k_4rows_spec_indexed_strided_avx2(
                      p0, row_bytes, t.width, active_idx, active_n, p4,
                      row_bytes, &t_buf[0][0], 8u);
                  dot_q6_k_4rows_spec_indexed_strided_avx2(
                      p4, row_bytes, t.width, active_idx, active_n, p8,
                      row_bytes, &t_buf[0][4], 8u);
                  lm_update_tbuf8_indexed_avx2(
                      r, t_buf, active_idx, active_n, ignore_eos, slot0,
                      local_id, local_val, local_second_val, local_found,
                      local_nan);
                } else {
                  dot_q6_k_4rows_spec_strided_avx2(p0, row_bytes, t.width,
                                                   cur_n, p4, row_bytes,
                                                   &t_buf[0][0], 8u);
                  dot_q6_k_4rows_spec_strided_avx2(p4, row_bytes, t.width,
                                                   cur_n, p8, row_bytes,
                                                   &t_buf[0][4], 8u);
                  lm_update_tbuf8_avx2(r, t_buf, cur_n, ignore_eos, slot0,
                                       skip_now, local_id, local_val,
                                       local_second_val, local_found,
                                       local_nan);
                }
              } else {
                dot_q6_k_tile_batch_avx2(base + (size_t)r * row_bytes,
                                         row_bytes, 8u, t.width, cur_n,
                                         lm_tile);
                lm_update_tile8_avx2(r, lm_tile, cur_n, ignore_eos, slot0,
                                     skip_now, local_id, local_val,
                                     local_second_val, local_found, local_nan);
              }
              if (cur_n > 1u)
                (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                     local_found);
            }
            if (slot0)
              _mm_sfence();
          }
        }
#endif
        for (; r + 1u < end; r += 2u) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n == 0u) {
            r = end;
            break;
          }
          const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
            dot_q6_k_batch_avx2(p0, t.width, cur_n, vals0);
            dot_q6_k_batch_avx2(p0 + row_bytes, t.width, cur_n, vals1);
          } else
#endif
          {
            dot_q6_k_batch_scalar(p0, t.width, cur_n, vals0);
            dot_q6_k_batch_scalar(p0 + row_bytes, t.width, cur_n, vals1);
          }
          LM_UPDATE_ROW_AVX2(r, vals0, cur_n, skip_now);
          LM_UPDATE_ROW_AVX2(r + 1u, vals1, cur_n, skip_now);
          if (cur_n > 1u)
            (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                 local_found);
        }
        if (r < end) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n > 0u) {
            const uint8_t *pr = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
            if (use_avx2 && use_fma && use_f16c)
              dot_q6_k_batch_avx2(pr, t.width, cur_n, vals0);
            else
#endif
              dot_q6_k_batch_scalar(pr, t.width, cur_n, vals0);
            LM_UPDATE_ROW_AVX2(r, vals0, cur_n, skip_now);
            if (cur_n > 1u)
              (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                   local_found);
          }
        }
        continue;
      }
#endif
#if AIAH_ENABLE_Q4_K
      if (t.type == GGML_TYPE_Q4_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          if (batch_n <= 16u) {
            float t_buf[16][8] __attribute__((aligned(32)));
            for (; r + 7u < end; r += 8u) {
              uint64_t skip_now = lm_cur_skip_mask(forced_skip);
              unsigned cur_n = lm_effective_cur_n(
                  __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                  skip_now);
              if (cur_n == 0u) {
                r = end;
                break;
              }
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *p4 = p0 + row_bytes * 4u;
              const uint8_t *p8 =
                  (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
              dot_q4_k_4rows_spec_avx2(p0, row_bytes, t.width, cur_n, p4,
                                       row_bytes, &t_buf[0][0], 8u);
              dot_q4_k_4rows_spec_avx2(p4, row_bytes, t.width, cur_n, p8,
                                       row_bytes, &t_buf[0][4], 8u);
              lm_update_tbuf8_avx2(r, t_buf, cur_n, ignore_eos, slot0, skip_now,
                                   local_id, local_val, local_second_val,
                                   local_found, local_nan);
              if (cur_n > 1u)
                (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                     local_found);
            }
            if (slot0)
              _mm_sfence();
          } else {
            float out4[QUANT_SPEC_MAX_BATCH][4] __attribute__((aligned(16)));
            for (; r + 3u < end; r += 4u) {
              uint64_t skip_now = lm_cur_skip_mask(forced_skip);
              unsigned cur_n = lm_effective_cur_n(
                  __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                  skip_now);
              if (cur_n == 0u) {
                r = end;
                break;
              }
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q4_k_4rows_spec_avx2(p0, row_bytes, t.width, cur_n, np0,
                                       row_bytes, &out4[0][0], 4u);
              for (unsigned rr = 0u; rr < 4u; rr++) {
                for (unsigned b = 0u; b < cur_n; b++)
                  vals0[b] = out4[b][rr];
                LM_UPDATE_ROW_AVX2(r + rr, vals0, cur_n, skip_now);
              }
              if (cur_n > 1u)
                (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                     local_found);
            }
          }
        }
#endif
        for (; r < end; r++) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n == 0u)
            break;
          dot_q4_k_batch_row(base + (size_t)r * row_bytes, t.width, cur_n,
                             vals0);
          LM_UPDATE_ROW_AVX2(r, vals0, cur_n, skip_now);
          if (cur_n > 1u)
            (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                 local_found);
        }
        continue;
      }
#endif
#if AIAH_ENABLE_Q5_K
      if (t.type == GGML_TYPE_Q5_K) {
#ifndef AIAH_HOST_TEST
        if (use_avx2 && use_fma && use_f16c) {
          if (batch_n <= 16u) {
            float t_buf[16][8] __attribute__((aligned(32)));
            for (; r + 7u < end; r += 8u) {
              uint64_t skip_now = lm_cur_skip_mask(forced_skip);
              unsigned cur_n = lm_effective_cur_n(
                  __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                  skip_now);
              if (cur_n == 0u) {
                r = end;
                break;
              }
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *p4 = p0 + row_bytes * 4u;
              const uint8_t *p8 =
                  (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
              dot_q5_k_4rows_spec_avx2(p0, row_bytes, t.width, cur_n, p4,
                                       row_bytes, &t_buf[0][0], 8u);
              dot_q5_k_4rows_spec_avx2(p4, row_bytes, t.width, cur_n, p8,
                                       row_bytes, &t_buf[0][4], 8u);
              lm_update_tbuf8_avx2(r, t_buf, cur_n, ignore_eos, slot0, skip_now,
                                   local_id, local_val, local_second_val,
                                   local_found, local_nan);
              if (cur_n > 1u)
                (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                     local_found);
            }
            if (slot0)
              _mm_sfence();
          } else {
            float out4[QUANT_SPEC_MAX_BATCH][4] __attribute__((aligned(16)));
            for (; r + 3u < end; r += 4u) {
              uint64_t skip_now = lm_cur_skip_mask(forced_skip);
              unsigned cur_n = lm_effective_cur_n(
                  __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
                  skip_now);
              if (cur_n == 0u) {
                r = end;
                break;
              }
              const uint8_t *p0 = base + (size_t)r * row_bytes;
              const uint8_t *np0 =
                  (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
              dot_q5_k_4rows_spec_avx2(p0, row_bytes, t.width, cur_n, np0,
                                       row_bytes, &out4[0][0], 4u);
              for (unsigned rr = 0u; rr < 4u; rr++) {
                for (unsigned b = 0u; b < cur_n; b++)
                  vals0[b] = out4[b][rr];
                LM_UPDATE_ROW_AVX2(r + rr, vals0, cur_n, skip_now);
              }
              if (cur_n > 1u)
                (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                     local_found);
            }
          }
        }
#endif
        for (; r < end; r++) {
          uint64_t skip_now = lm_cur_skip_mask(forced_skip);
          unsigned cur_n = lm_effective_cur_n(
              __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED),
              skip_now);
          if (cur_n == 0u)
            break;
          dot_q5_k_batch_row(base + (size_t)r * row_bytes, t.width, cur_n,
                             vals0);
          LM_UPDATE_ROW_AVX2(r, vals0, cur_n, skip_now);
          if (cur_n > 1u)
            (void)lm_check_prune(cur_n, forced_skip, local_id, local_val,
                                 local_found);
        }
        continue;
      }
#endif
      fail();
    }
  }
#undef LM_UPDATE_ROW_AVX2

merge_results_avx2:
  {
    uint64_t final_skip = lm_cur_skip_mask(forced_skip);
    while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
#ifndef AIAH_HOST_TEST
      __asm__ volatile("pause");
#endif
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      if ((final_skip >> b) & 1ull)
        continue;
      if (local_nan[b])
        mv_lm_nan[b] = 1;
      if (local_found[b] >= 1) {
        lm_top2_update(&mv_lm_best_id[b], &mv_lm_best_val[b],
                       &mv_lm_second_val[b], &mv_lm_found[b], local_id[b],
                       local_val[b]);
      }
      if (local_found[b] >= 2) {
        lm_top2_update(&mv_lm_best_id[b], &mv_lm_best_val[b],
                       &mv_lm_second_val[b], &mv_lm_found[b], 0xffffffffu,
                       local_second_val[b]);
      }
    }
    __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
  }
}
#else
extern void matvec_batch_range_direct_avx2(Tensor t, unsigned r_start,
                                           unsigned r_end, float *out,
                                           unsigned out_row_base,
                                           unsigned stride, unsigned batch_n);
extern void matvec_batch_worker_direct_avx2(unsigned tid, Tensor t, float *out,
                                            unsigned stride, unsigned batch_n);
extern void matvec_batch_add_worker_direct_avx2(unsigned tid, Tensor t,
                                                float *out, unsigned stride,
                                                unsigned batch_n);
extern void matvec_batch_multi_worker_avx2(unsigned tid);
#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
extern void matvec_batch_swiglu_worker_direct_avx2(unsigned tid, Tensor tg,
                                                   Tensor tu, float *out,
                                                   unsigned stride,
                                                   unsigned batch_n,
                                                   int prep_q8k);
#endif
extern void matvec_batch_lm_head_worker_avx2(unsigned tid);
#endif // AIAH_DEF_AVX2

// ============================================================================
// Top-level ISA dispatchers, batched prep_draft, and single-TU wrappers.
// ============================================================================
#if AIAH_DEF_MAIN
AIAH_API void matvec_batch_range_direct(Tensor t, unsigned r_start,
                                        unsigned r_end, float *out,
                                        unsigned out_row_base, unsigned stride,
                                        unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_batch_range_direct_avx512(t, r_start, r_end, out, out_row_base,
                                     stride, batch_n);
    return;
  }
#endif
  matvec_batch_range_direct_avx2(t, r_start, r_end, out, out_row_base, stride,
                                 batch_n);
}

AIAH_API void matvec_batch_worker_direct(unsigned tid, Tensor t, float *out,
                                         unsigned stride, unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_batch_worker_direct_avx512(tid, t, out, stride, batch_n);
    return;
  }
#endif
  matvec_batch_worker_direct_avx2(tid, t, out, stride, batch_n);
}

AIAH_API void matvec_batch_add_worker_direct(unsigned tid, Tensor t, float *out,
                                             unsigned stride,
                                             unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_batch_add_worker_direct_avx512(tid, t, out, stride, batch_n);
    return;
  }
#endif
  matvec_batch_add_worker_direct_avx2(tid, t, out, stride, batch_n);
}

AIAH_API void matvec_batch_multi_worker(unsigned tid) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_batch_multi_worker_avx512(tid);
    return;
  }
#endif
  matvec_batch_multi_worker_avx2(tid);
}

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
AIAH_API void matvec_batch_swiglu_worker_direct(unsigned tid, Tensor tg,
                                                Tensor tu, float *out,
                                                unsigned stride,
                                                unsigned batch_n,
                                                int prep_q8k) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_batch_swiglu_worker_direct_avx512(tid, tg, tu, out, stride, batch_n,
                                             prep_q8k);
    return;
  }
#endif
  matvec_batch_swiglu_worker_direct_avx2(tid, tg, tu, out, stride, batch_n,
                                         prep_q8k);
}
#endif

AIAH_API void mv_lm_record_recent(unsigned id) {
  if (id < 32u)
    return;
  for (unsigned i = 0u; i < 16u; i++) {
    if (mv_lm_recent_ids[i] == id)
      return;
  }
  mv_lm_recent_ids[mv_lm_recent_pos & 15u] = id;
  mv_lm_recent_pos = (mv_lm_recent_pos + 1u) & 15u;
}

// Single-pass B3 pre-scan (0 extra barriers):
// Each vCPU owns its own draft slots (b = p_start + tid; b += nw), evaluates
// draft_tok[b] + MTP runner-ups, and probes <= 28 shortlist tokens (recent >= 32
// + family high-freq; drops redundant rows 0..31 already covered by first 2
// tiles of Phase 1) directly against its local draft logit `v`.
AIAH_API void matvec_batch_lm_head_prep_draft(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  Tensor t = mv_tensor;
  unsigned p_start = mv_lm_prune_start;
  unsigned p_end = mv_lm_prune_end;
  int ignore_eos = mv_lm_ignore_eos;
  uint64_t forced_skip = mv_lm_forced_skip_mask;
  if (p_start >= p_end || mv_lm_subset_count > 0u)
    return;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;

#if AIAH_ENABLE_Q6_K
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
  static const unsigned hi_freq[] = {
      198u, 220u, 264u, 279u, 311u, 323u,
      369u, 389u, AIAH_EOS_ID_0, AIAH_EOS_ID_1, AIAH_THINK_START_ID,
      AIAH_THINK_END_ID};
#else
  static const unsigned hi_freq[] = {
      AIAH_EOS_ID_0, AIAH_EOS_ID_1
#ifdef AIAH_EOS_ID_2
      , AIAH_EOS_ID_2
#endif
  };
#endif
  const unsigned n_hi_freq =
      (unsigned)(sizeof(hi_freq) / sizeof(hi_freq[0]));
  unsigned probe_ids[32];
  unsigned n_probe = 0u;
  for (unsigned i = 0u; i < 16u; i++) {
    unsigned rid = mv_lm_recent_ids[i];
    if (rid < 32u)
      continue;
    int dup = 0;
    for (unsigned j = 0u; j < n_hi_freq; j++) {
      if (hi_freq[j] == rid) {
        dup = 1;
        break;
      }
    }
    if (!dup)
      probe_ids[n_probe++] = rid;
  }
  for (unsigned i = 0u; i < n_hi_freq; i++)
    probe_ids[n_probe++] = hi_freq[i];
#else
  (void)row_bytes;
  (void)base;
#endif

  int mr_mode = mv_lm_multireq_prune_mode;
  for (unsigned b = p_start + tid; b < p_end; b += nw) {
    if (!mr_mode &&
        b + 1u >= __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED))
      break;
    uint64_t smask = mr_mode ? mv_lm_prune_suffix_mask[b] : 0ull;
    if (mr_mode) {
      uint64_t sp = __atomic_load_n(&mv_lm_slot_prune, __ATOMIC_RELAXED);
      if (!smask || (((forced_skip | sp) >> b) & 1ull) ||
          ((sp & smask) == smask)) {
        mv_lm_draft_valid[b] = 0;
        continue;
      }
    } else if ((forced_skip >> b) & 1ull) {
      mv_lm_draft_valid[b] = 0;
      continue;
    }
    unsigned dtok = mv_lm_draft_tok[b];
    if (dtok >= t.rows || (ignore_eos && aiah_is_eos_id(dtok))) {
      mv_lm_draft_valid[b] = 0;
      continue;
    }
    float v = 0.0f;
    int ok = 0;
#if AIAH_ENABLE_Q6_K
    if (t.type == GGML_TYPE_Q6_K) {
      v = dot_q6_k_batch_slot(base + (size_t)dtok * row_bytes, t.width, b);
      ok = 1;
    }
#endif
#if AIAH_ENABLE_Q5_K
    if (t.type == GGML_TYPE_Q5_K) {
      v = dot_q5_k_batch_slot(base + (size_t)dtok * row_bytes, t.width, b);
      ok = 1;
    }
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      v = dot_q4_k_batch_slot(base + (size_t)dtok * row_bytes, t.width, b);
      ok = 1;
    }
#endif
#if AIAH_ENABLE_Q8_0
    if (t.type == GGML_TYPE_Q8_0) {
      v = dot_q8_0_t_slot(base + (size_t)dtok * row_bytes, b, t.width);
      ok = 1;
    }
#endif
    if (ok && v == v) {
      mv_lm_draft_logit[b] = v;
      mv_lm_draft_valid[b] = 1;
#if AIAH_ENABLE_Q6_K
      if (t.type == GGML_TYPE_Q6_K) {
        int pruned = 0;
        unsigned n_ru = mv_lm_runner_up_count[b];
        if (n_ru > MV_LM_MAX_RUNNER_UPS)
          n_ru = MV_LM_MAX_RUNNER_UPS;
        for (unsigned ri = 0u; ri < n_ru; ri++) {
          unsigned rid = mv_lm_runner_up[b][ri];
          if (rid >= t.rows || rid == dtok ||
              (ignore_eos && aiah_is_eos_id(rid)))
            continue;
          float pv =
              dot_q6_k_batch_slot(base + (size_t)rid * row_bytes, t.width, b);
          if (pv == pv && (pv > v || (pv == v && rid < dtok))) {
            if (mr_mode)
              (void)__atomic_fetch_or(&mv_lm_slot_prune, smask,
                                      __ATOMIC_RELAXED);
            else
              lm_shrink_active_limit(b + 1u);
            pruned = 1;
            break;
          }
        }
        if (!pruned) {
          for (unsigned pi = 0u; pi < n_probe; pi++) {
            if ((pi & 7u) == 0u) {
              if (mr_mode) {
                uint64_t sp =
                    __atomic_load_n(&mv_lm_slot_prune, __ATOMIC_RELAXED);
                if (((sp >> b) & 1ull) || ((sp & smask) == smask))
                  break;
              } else if (b + 1u >= __atomic_load_n(&mv_lm_active_limit,
                                                   __ATOMIC_RELAXED)) {
                break;
              }
            }
            unsigned rid = probe_ids[pi];
            if (rid >= t.rows || rid == dtok ||
                (ignore_eos && aiah_is_eos_id(rid)))
              continue;
            float pv =
                dot_q6_k_batch_slot(base + (size_t)rid * row_bytes, t.width, b);
            if (pv == pv && (pv > v || (pv == v && rid < dtok))) {
              if (mr_mode)
                (void)__atomic_fetch_or(&mv_lm_slot_prune, smask,
                                        __ATOMIC_RELAXED);
              else
                lm_shrink_active_limit(b + 1u);
              break;
            }
          }
        }
      }
#endif
    } else {
      mv_lm_draft_valid[b] = 0;
    }
  }
}

AIAH_API void matvec_batch_lm_head_worker(unsigned tid) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    matvec_batch_lm_head_worker_avx512(tid);
    return;
  }
#endif
  matvec_batch_lm_head_worker_avx2(tid);
}

static __attribute__((unused)) void matvec_batch_worker(unsigned tid) {
  matvec_batch_worker_direct(tid, mv_tensor, mv_output, mv_batch_stride,
                             mv_batch_n);
}

static __attribute__((unused)) void
matvec_batch_prepared(Tensor t, float *out_base, unsigned out_stride,
                      unsigned batch_n) {
  mv_tensor = t;
  mv_output = out_base;
  mv_batch_n = batch_n;
  mv_batch_stride = out_stride;
  run_parallel_tid(matvec_batch_worker);
}

static __attribute__((unused)) void
matvec_batch_multi_prepared(unsigned count, const Tensor *ts,
                            float *const *outs, const unsigned *strides,
                            unsigned batch_n) {
  mv_multi_count = count;
  mv_batch_n = batch_n;
  unsigned off = 0u;
  for (unsigned i = 0u; i < count; i++) {
    mv_multi_t[i] = ts[i];
    mv_multi_out[i] = outs[i];
    mv_multi_strides[i] = strides[i];
    mv_multi_offsets[i] = off;
    off += ts[i].rows;
  }
  mv_multi_offsets[count] = off;
  run_parallel_tid(matvec_batch_multi_worker);
}

static __attribute__((unused)) void
prepare_batch_for_type(uint32_t type, const float *in_base, unsigned in_stride,
                       unsigned batch_n, unsigned width) {
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4 ||
      type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K) {
    prepare_q8_k_batch(in_base, in_stride, batch_n, width);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (type == GGML_TYPE_Q8_0) {
    prepare_q8_0_batch(in_base, in_stride, batch_n, width);
    return;
  }
#endif
#if AIAH_ENABLE_Q4_0
  if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_0_4X8) {
    prepare_q4_0_batch(in_base, in_stride, batch_n, width);
    return;
  }
#endif
#if AIAH_ENABLE_BF16
  if (type == GGML_TYPE_BF16) {
    act_bf16_batch_ptr = in_base;
    act_bf16_batch_stride = in_stride;
    return;
  }
#endif
  fail();
}

static __attribute__((unused)) void
matvec_batch(Tensor t, const float *in_base, unsigned in_stride,
             float *out_base, unsigned out_stride, unsigned batch_n) {
  prepare_batch_for_type(t.type, in_base, in_stride, batch_n, t.width);
  matvec_batch_prepared(t, out_base, out_stride, batch_n);
}

#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
static __attribute__((unused)) void matvec_batch_swiglu_worker(unsigned tid) {
  matvec_batch_swiglu_worker_direct(tid, mv_tensor, mv_tensor2, mv_output,
                                    mv_batch_stride, mv_batch_n,
                                    mv_swiglu_prep_q8k);
}

static __attribute__((unused)) void
matvec_batch_swiglu_prepared(Tensor gate_t, Tensor up_t, float *out_base,
                             unsigned out_stride, unsigned batch_n,
                             int prep_q8k) {
  mv_tensor = gate_t;
  mv_tensor2 = up_t;
  mv_output = out_base;
  mv_batch_n = batch_n;
  mv_batch_stride = out_stride;
  mv_swiglu_prep_q8k = prep_q8k && ((gate_t.rows & 255u) == 0u);
  run_parallel_tid(matvec_batch_swiglu_worker);
  if (mv_swiglu_prep_q8k)
    swap_q8k_batch_banks();
}
#endif

static __attribute__((unused)) void
matvec_batch_lm_head_prepared(Tensor t, unsigned batch_n, unsigned *argmax_out,
                              int *nan_out, float *slot0_logits,
                              int ignore_eos) {
  if (!batch_n || batch_n > QUANT_SPEC_MAX_BATCH)
    fail();
  mv_tensor = t;
  mv_lm_batch_n = batch_n;
  mv_lm_ignore_eos = ignore_eos;
  mv_lm_slot0_logits = slot0_logits;
  mv_lm_slot0_has_i8 = 0;
  mv_lm_active_limit = batch_n;
  mv_lm_multireq_prune_mode = 0;
  mv_lm_slot_prune = 0ull;
  mv_lm_prune_start = 0u;
  mv_lm_prune_end = 0u;
  mv_argmax_lock = 0u;
  for (unsigned b = 0u; b < batch_n; b++) {
    mv_lm_best_id[b] = 0u;
    mv_lm_best_val[b] = -1e30f;
    mv_lm_second_val[b] = -1e30f;
    mv_lm_found[b] = 0;
    mv_lm_nan[b] = 0;
  }
  run_parallel_tid(matvec_batch_lm_head_worker);
  for (unsigned b = 0u; b < batch_n; b++) {
    argmax_out[b] = mv_lm_best_id[b];
    nan_out[b] = mv_lm_nan[b];
  }
}

#if AIAH_ENABLE_Q8_0
static __attribute__((unused)) void matvec_batch_dual_q8_0_worker(void) {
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
      unsigned b = 0u;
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

static __attribute__((unused)) void
matvec_batch_dual_q8_0_prepared(Tensor t0, float *out0, Tensor t1, float *out1,
                                unsigned stride, unsigned batch_n) {
  mv_tensor = t0;
  mv_tensor2 = t1;
  mv_output = out0;
  mv_output2 = out1;
  mv_batch_n = batch_n;
  mv_batch_stride = stride;
  run_parallel(matvec_batch_dual_q8_0_worker);
}
#endif
#else
extern void matvec_batch_range_direct(Tensor t, unsigned r_start,
                                      unsigned r_end, float *out,
                                      unsigned out_row_base, unsigned stride,
                                      unsigned batch_n);
extern void matvec_batch_worker_direct(unsigned tid, Tensor t, float *out,
                                       unsigned stride, unsigned batch_n);
extern void matvec_batch_add_worker_direct(unsigned tid, Tensor t, float *out,
                                           unsigned stride, unsigned batch_n);
extern void matvec_batch_multi_worker(unsigned tid);
#if (AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q5_K || AIAH_ENABLE_Q4_K) && AIAH_ENABLE_SWIGLU
extern void matvec_batch_swiglu_worker_direct(unsigned tid, Tensor tg,
                                              Tensor tu, float *out,
                                              unsigned stride, unsigned batch_n,
                                              int prep_q8k);
#endif
extern void mv_lm_record_recent(unsigned id);
extern void matvec_batch_lm_head_prep_draft(unsigned tid);
extern void matvec_batch_lm_head_worker(unsigned tid);
#endif // AIAH_DEF_MAIN
#endif // AIAH_ENABLE_BATCH_PREFILL

#endif
