/*
 * aiah-mtp-pack: Fast 4-thread Qwen3.5-4B native MTP BF16 -> Q6_K packer.
 *
 * Usage: aiah-mtp-pack <shard1.bin> <shard2.bin> <out_mtp.bin>
 *
 * Converts the 7 GemmaRMSNorm BF16 vectors to F32 with +1.0f folded and
 * quantizes the 8 BF16 projection matrices to GGML Q6_K (210 B per 256 elems)
 * in parallel across 4 threads using runtime-dispatched AVX-512 / AVX2 SIMD
 * and direct mmap I/O.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AIAH_MTP_HAS_X86_SIMD 1
#else
#define AIAH_MTP_HAS_X86_SIMD 0
#endif

#define AIAH_MTP_MAGIC 0x3150544Du /* "MTP1" */
#define AIAH_MTP_VERSION 1u
#define AIAH_MTP_HEADER_BYTES 4096u
#define AIAH_GGML_TYPE_Q6_K 14u
#define AIAH_Q6_K_BLOCK_ELEMS 256u
#define AIAH_Q6_K_BLOCK_BYTES 210u

#define AIAH_MTP_HIDDEN 2560u
#define AIAH_MTP_FFN 9216u
#define AIAH_MTP_Q_DIM 8192u
#define AIAH_MTP_KV_DIM 1024u
#define AIAH_MTP_O_IN 4096u
#define AIAH_MTP_HEAD_DIM 256u

#define SHARD1_EXPECTED_BYTES 141557760ull
#define SHARD2_EXPECTED_BYTES 99641344ull

#define PACK_THREADS 4u
#define ROW_CHUNK 64u

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t hidden;       /* 2560 */
  uint32_t ffn;          /* 9216 */
  uint32_t q_dim;        /* 8192 */
  uint32_t kv_dim;       /* 1024 */
  uint32_t o_in;         /* 4096 */
  uint32_t head_dim;     /* 256 */
  uint32_t weight_type;  /* 14 = GGML_TYPE_Q6_K */
  uint32_t reserved;
  uint64_t total_bytes;
  /* 7 F32 norm offsets (ALREADY +1.0f folded from GemmaRMSNorm!), 64-byte aligned: */
  uint64_t off_pre_fc_norm_emb; /* [2560] F32 */
  uint64_t off_pre_fc_norm_hid; /* [2560] F32 */
  uint64_t off_input_ln;        /* [2560] F32 */
  uint64_t off_post_attn_ln;    /* [2560] F32 */
  uint64_t off_q_norm;          /* [256]  F32 */
  uint64_t off_k_norm;          /* [256]  F32 */
  uint64_t off_final_norm;      /* [2560] F32 */
  /* 8 Q6_K matrix offsets (row-major, 210 B per 256 elements), 64-byte aligned: */
  uint64_t off_fc;        /* [2560, 5120] Q6_K */
  uint64_t off_q_proj;    /* [8192, 2560] Q6_K */
  uint64_t off_k_proj;    /* [1024, 2560] Q6_K */
  uint64_t off_v_proj;    /* [1024, 2560] Q6_K */
  uint64_t off_o_proj;    /* [2560, 4096] Q6_K */
  uint64_t off_gate_proj; /* [9216, 2560] Q6_K */
  uint64_t off_up_proj;   /* [9216, 2560] Q6_K */
  uint64_t off_down_proj; /* [2560, 9216] Q6_K */
} AiahMtpHeader;

_Static_assert(sizeof(AiahMtpHeader) == 168u, "AiahMtpHeader layout mismatch");
_Static_assert(offsetof(AiahMtpHeader, total_bytes) == 40u, "total_bytes alignment mismatch");

static inline uint64_t align64(uint64_t v) {
  return (v + 63ull) & ~63ull;
}

static inline float bf16_to_f32(uint16_t u) {
  uint32_t bits = (uint32_t)u << 16;
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

/* Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even. */
static inline uint16_t f32_to_f16(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t exp = (bits >> 23) & 0xffu;
  uint32_t mant = bits & 0x007fffffu;

  if (exp == 0xffu) {
    /* Inf or NaN */
    if (mant != 0u) {
      return (uint16_t)(sign | 0x7e00u | (mant >> 13));
    }
    return (uint16_t)(sign | 0x7c00u);
  }

  int32_t unbiased = (int32_t)exp - 127;
  if (unbiased > 15) {
    /* Clamp overflow to max finite fp16 (65504.0) rather than Inf for safe scales. */
    return (uint16_t)(sign | 0x7bffu);
  }
  if (unbiased < -14) {
    /* Subnormal or underflow to signed zero. */
    if (unbiased < -25) {
      return (uint16_t)sign;
    }
    uint32_t full_mant = mant | 0x00800000u;
    uint32_t shift = (uint32_t)(-14 - unbiased) + 13u;
    uint32_t half_mant = full_mant >> shift;
    uint32_t rem = full_mant & ((1u << shift) - 1u);
    uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) {
      half_mant++;
    }
    return (uint16_t)(sign | half_mant);
  }

  uint32_t h_exp = (uint32_t)(unbiased + 15);
  uint32_t h_mant = mant >> 13;
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
    h_mant++;
    if (h_mant == 0x0400u) {
      h_mant = 0u;
      h_exp++;
      if (h_exp >= 31u) {
        return (uint16_t)(sign | 0x7bffu);
      }
    }
  }
  return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

/* Exact IEEE-754 binary16 -> binary32 conversion. */
static inline float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
  uint32_t mant = (uint32_t)(h & 0x03ffu);
  uint32_t bits;

  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03ffu;
      bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }

  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static inline int clamp_i32(int v, int lo, int hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

typedef void (*quantize_block_fn)(const uint16_t *src_bf16, uint8_t *dst);

/*
 * Quantize one 256-element block from BF16 to exact GGML Q6_K layout:
 *   ql[128], qh[64], scales[16], fp16 d  (210 bytes total)
 * Bit packing matches scripts/boot/metal/kernel/quant.h dequant_row_q6_k().
 */
static void quantize_block_q6_k_scalar(const uint16_t *src_bf16, uint8_t *dst) {
  float x[256];
  float sb_scale[16];
  float max_abs_scale = 0.0f;

  for (unsigned i = 0; i < 256u; i++) {
    x[i] = bf16_to_f32(src_bf16[i]);
  }

  for (unsigned ib = 0; ib < 16u; ib++) {
    const float *xb = x + ib * 16u;
    float amax = 0.0f;
    float max_val = 0.0f;
    for (unsigned j = 0; j < 16u; j++) {
      float ax = fabsf(xb[j]);
      if (ax > amax) {
        amax = ax;
        max_val = xb[j];
      }
    }
    if (amax == 0.0f) {
      sb_scale[ib] = 0.0f;
      continue;
    }

    float iscale = -32.0f / max_val;
    float sumlx = 0.0f;
    float suml2 = 0.0f;
    for (unsigned j = 0; j < 16u; j++) {
      int l = clamp_i32((int)lrintf(iscale * xb[j]), -32, 31);
      sumlx += xb[j] * (float)l;
      suml2 += (float)(l * l);
    }
    float scale = (suml2 > 0.0f) ? (sumlx / suml2) : (1.0f / iscale);
    if (scale != 0.0f) {
      float inv = 1.0f / scale;
      float slx = 0.0f;
      float sl2 = 0.0f;
      for (unsigned j = 0; j < 16u; j++) {
        int l = clamp_i32((int)lrintf(inv * xb[j]), -32, 31);
        slx += xb[j] * (float)l;
        sl2 += (float)(l * l);
      }
      if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
        scale = slx / sl2;
      }
    }
    sb_scale[ib] = scale;
    float as = fabsf(scale);
    if (as > max_abs_scale) {
      max_abs_scale = as;
    }
  }

  if (max_abs_scale == 0.0f) {
    memset(dst, 0, AIAH_Q6_K_BLOCK_BYTES);
    return;
  }

  uint16_t d_bits = f32_to_f16(max_abs_scale / 127.0f);
  float d = f16_to_f32(d_bits);
  if (d == 0.0f) {
    memset(dst, 0, AIAH_Q6_K_BLOCK_BYTES);
    return;
  }

  uint8_t *ql = dst;
  uint8_t *qh = dst + 128u;
  int8_t *sc = (int8_t *)(dst + 192u);
  uint8_t u[256];
  float inv_d = 1.0f / d;

  for (unsigned ib = 0; ib < 16u; ib++) {
    int isc = clamp_i32((int)lrintf(sb_scale[ib] * inv_d), -127, 127);
    sc[ib] = (int8_t)isc;
    float eff = d * (float)isc;
    if (eff == 0.0f) {
      for (unsigned j = 0; j < 16u; j++) {
        u[ib * 16u + j] = 32u;
      }
    } else {
      float inv_eff = 1.0f / eff;
      const float *xb = x + ib * 16u;
      for (unsigned j = 0; j < 16u; j++) {
        int q = clamp_i32((int)lrintf(xb[j] * inv_eff), -32, 31);
        u[ib * 16u + j] = (uint8_t)(q + 32);
      }
    }
  }

  for (unsigned half = 0; half < 2u; half++) {
    uint8_t *ql_h = ql + half * 64u;
    uint8_t *qh_h = qh + half * 32u;
    const uint8_t *u_h = u + half * 128u;
    for (unsigned l = 0; l < 32u; l++) {
      uint8_t u1 = u_h[l + 0u];
      uint8_t u2 = u_h[l + 32u];
      uint8_t u3 = u_h[l + 64u];
      uint8_t u4 = u_h[l + 96u];
      ql_h[l] = (uint8_t)((u1 & 0x0fu) | ((u3 & 0x0fu) << 4));
      ql_h[l + 32u] = (uint8_t)((u2 & 0x0fu) | ((u4 & 0x0fu) << 4));
      qh_h[l] = (uint8_t)(((u1 >> 4) & 3u) |
                          (((u2 >> 4) & 3u) << 2) |
                          (((u3 >> 4) & 3u) << 4) |
                          (((u4 >> 4) & 3u) << 6));
    }
  }

  memcpy(dst + 208u, &d_bits, sizeof(d_bits));
}

#if AIAH_MTP_HAS_X86_SIMD

#define PACK_Q6_K_BITS_AVX2(u_arr, ql_ptr, qh_ptr)                                 \
  do {                                                                             \
    const __m256i mask0f = _mm256_set1_epi8(0x0f);                                 \
    const __m256i maskf0 = _mm256_set1_epi8((char)0xf0);                           \
    const __m256i mask03 = _mm256_set1_epi8(0x03);                                 \
    const __m256i mask0c = _mm256_set1_epi8(0x0c);                                 \
    const __m256i mask30 = _mm256_set1_epi8(0x30);                                 \
    const __m256i maskc0 = _mm256_set1_epi8((char)0xc0);                           \
    for (unsigned half = 0; half < 2u; half++) {                                   \
      const uint8_t *u_h = (u_arr) + half * 128u;                                  \
      uint8_t *ql_h = (ql_ptr) + half * 64u;                                       \
      uint8_t *qh_h = (qh_ptr) + half * 32u;                                       \
      __m256i u1 = _mm256_load_si256((const __m256i *)(u_h + 0u));                 \
      __m256i u2 = _mm256_load_si256((const __m256i *)(u_h + 32u));                \
      __m256i u3 = _mm256_load_si256((const __m256i *)(u_h + 64u));                \
      __m256i u4 = _mm256_load_si256((const __m256i *)(u_h + 96u));                \
      __m256i ql0 = _mm256_or_si256(_mm256_and_si256(u1, mask0f),                  \
                                    _mm256_and_si256(_mm256_slli_epi16(u3, 4), maskf0)); \
      __m256i ql1 = _mm256_or_si256(_mm256_and_si256(u2, mask0f),                  \
                                    _mm256_and_si256(_mm256_slli_epi16(u4, 4), maskf0)); \
      __m256i qh0 = _mm256_or_si256(                                               \
          _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(u1, 4), mask03),      \
                          _mm256_and_si256(_mm256_srli_epi16(u2, 2), mask0c)),     \
          _mm256_or_si256(_mm256_and_si256(u3, mask30),                            \
                          _mm256_and_si256(_mm256_slli_epi16(u4, 2), maskc0)));    \
      _mm256_storeu_si256((__m256i *)ql_h, ql0);                                   \
      _mm256_storeu_si256((__m256i *)(ql_h + 32u), ql1);                           \
      _mm256_storeu_si256((__m256i *)qh_h, qh0);                                   \
    }                                                                              \
  } while (0)

__attribute__((target("avx2,fma")))
static inline float hmax_ps_avx2(__m256 v) {
  __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  __m128 m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
  return _mm_cvtss_f32(m32);
}

__attribute__((target("avx2,fma")))
static inline float hsum_ps_avx2(__m256 v) {
  __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  __m128 s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
  __m128 s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
  return _mm_cvtss_f32(s32);
}

__attribute__((target("avx2,fma")))
static inline int32_t hsum_epi32_avx2(__m256i v) {
  __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  __m128i s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
  __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1));
  return _mm_cvtsi128_si32(s32);
}

__attribute__((target("avx2,fma")))
static void quantize_block_q6_k_avx2(const uint16_t *src_bf16, uint8_t *dst) {
  _Alignas(32) float x[256];
  float sb_scale[16];
  float max_abs_scale = 0.0f;

  for (unsigned i = 0; i < 256u; i += 8u) {
    __m128i raw = _mm_loadu_si128((const __m128i *)(src_bf16 + i));
    __m256i u32 = _mm256_cvtepu16_epi32(raw);
    __m256 f32 = _mm256_castsi256_ps(_mm256_slli_epi32(u32, 16));
    _mm256_store_ps(x + i, f32);
  }

  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256i vmin = _mm256_set1_epi32(-32);
  const __m256i vmax_q = _mm256_set1_epi32(31);
  const __m256i v32 = _mm256_set1_epi32(32);

  for (unsigned ib = 0; ib < 16u; ib++) {
    const float *xb = x + ib * 16u;
    __m256 vx0 = _mm256_load_ps(xb);
    __m256 vx1 = _mm256_load_ps(xb + 8u);
    __m256 va0 = _mm256_andnot_ps(sign_mask, vx0);
    __m256 va1 = _mm256_andnot_ps(sign_mask, vx1);
    float amax = hmax_ps_avx2(_mm256_max_ps(va0, va1));
    if (amax == 0.0f) {
      sb_scale[ib] = 0.0f;
      continue;
    }

    __m256 vamax = _mm256_set1_ps(amax);
    int m0 = _mm256_movemask_ps(_mm256_cmp_ps(va0, vamax, _CMP_EQ_OQ));
    int idx = m0 ? __builtin_ctz((unsigned)m0)
                 : (8 + __builtin_ctz((unsigned)_mm256_movemask_ps(
                            _mm256_cmp_ps(va1, vamax, _CMP_EQ_OQ))));
    float max_val = xb[idx];

    float iscale = -32.0f / max_val;
    __m256 visc = _mm256_set1_ps(iscale);
    __m256i l0 = _mm256_max_epi32(vmin, _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(visc, vx0)), vmax_q));
    __m256i l1 = _mm256_max_epi32(vmin, _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(visc, vx1)), vmax_q));
    float sumlx = hsum_ps_avx2(_mm256_add_ps(_mm256_mul_ps(vx0, _mm256_cvtepi32_ps(l0)),
                                             _mm256_mul_ps(vx1, _mm256_cvtepi32_ps(l1))));
    float suml2 = (float)hsum_epi32_avx2(_mm256_add_epi32(_mm256_mullo_epi32(l0, l0),
                                                          _mm256_mullo_epi32(l1, l1)));
    float scale = (suml2 > 0.0f) ? (sumlx / suml2) : (1.0f / iscale);
    if (scale != 0.0f) {
      __m256 vinv = _mm256_set1_ps(1.0f / scale);
      __m256i r0 = _mm256_max_epi32(vmin, _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(vinv, vx0)), vmax_q));
      __m256i r1 = _mm256_max_epi32(vmin, _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(vinv, vx1)), vmax_q));
      float slx = hsum_ps_avx2(_mm256_add_ps(_mm256_mul_ps(vx0, _mm256_cvtepi32_ps(r0)),
                                             _mm256_mul_ps(vx1, _mm256_cvtepi32_ps(r1))));
      float sl2 = (float)hsum_epi32_avx2(_mm256_add_epi32(_mm256_mullo_epi32(r0, r0),
                                                          _mm256_mullo_epi32(r1, r1)));
      if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
        scale = slx / sl2;
      }
    }
    sb_scale[ib] = scale;
    float as = fabsf(scale);
    if (as > max_abs_scale) {
      max_abs_scale = as;
    }
  }

  if (max_abs_scale == 0.0f) {
    memset(dst, 0, AIAH_Q6_K_BLOCK_BYTES);
    return;
  }

  uint16_t d_bits = f32_to_f16(max_abs_scale / 127.0f);
  float d = f16_to_f32(d_bits);
  if (d == 0.0f) {
    memset(dst, 0, AIAH_Q6_K_BLOCK_BYTES);
    return;
  }

  uint8_t *ql = dst;
  uint8_t *qh = dst + 128u;
  int8_t *sc = (int8_t *)(dst + 192u);
  _Alignas(32) uint8_t u[256];
  float inv_d = 1.0f / d;
  const __m128i u_zero = _mm_set1_epi8(32);

  for (unsigned ib = 0; ib < 16u; ib++) {
    int isc = clamp_i32((int)lrintf(sb_scale[ib] * inv_d), -127, 127);
    sc[ib] = (int8_t)isc;
    float eff = d * (float)isc;
    if (eff == 0.0f) {
      _mm_store_si128((__m128i *)(u + ib * 16u), u_zero);
    } else {
      __m256 vinv = _mm256_set1_ps(1.0f / eff);
      const float *xb = x + ib * 16u;
      __m256i q0 = _mm256_add_epi32(
          _mm256_max_epi32(vmin, _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(xb), vinv)), vmax_q)),
          v32);
      __m256i q1 = _mm256_add_epi32(
          _mm256_max_epi32(vmin, _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(xb + 8u), vinv)), vmax_q)),
          v32);
      __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
      __m128i packed = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
      _mm_store_si128((__m128i *)(u + ib * 16u), packed);
    }
  }

  PACK_Q6_K_BITS_AVX2(u, ql, qh);
  memcpy(dst + 208u, &d_bits, sizeof(d_bits));
}

__attribute__((target("avx512f,avx2,fma")))
static inline float hmax_ps_avx512(__m512 v) {
  __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
  __m256 m256 = _mm256_max_ps(_mm512_castps512_ps256(v), hi);
  __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
  __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  __m128 m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
  return _mm_cvtss_f32(m32);
}

__attribute__((target("avx512f,avx2,fma")))
static inline float hsum_ps_avx512(__m512 v) {
  __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
  __m256 s256 = _mm256_add_ps(_mm512_castps512_ps256(v), hi);
  __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
  __m128 s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
  __m128 s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
  return _mm_cvtss_f32(s32);
}

__attribute__((target("avx512f,avx2,fma")))
static inline int32_t hsum_epi32_avx512(__m512i v) {
  __m256i s256 = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
  __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
  __m128i s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
  __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1));
  return _mm_cvtsi128_si32(s32);
}

__attribute__((target("avx512f,avx2,fma")))
static void quantize_block_q6_k_avx512(const uint16_t *src_bf16, uint8_t *dst) {
  _Alignas(64) float x[256];
  float sb_scale[16];
  float max_abs_scale = 0.0f;

  for (unsigned i = 0; i < 256u; i += 16u) {
    __m256i raw = _mm256_loadu_si256((const __m256i *)(src_bf16 + i));
    __m512i u32 = _mm512_cvtepu16_epi32(raw);
    __m512 f32 = _mm512_castsi512_ps(_mm512_slli_epi32(u32, 16));
    _mm512_store_ps(x + i, f32);
  }

  const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
  const __m512i vmin = _mm512_set1_epi32(-32);
  const __m512i vmax_q = _mm512_set1_epi32(31);
  const __m512i v32 = _mm512_set1_epi32(32);

  for (unsigned ib = 0; ib < 16u; ib++) {
    const float *xb = x + ib * 16u;
    __m512 vx = _mm512_load_ps(xb);
    __m512 vabs = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(vx), abs_mask));
    float amax = hmax_ps_avx512(vabs);
    if (amax == 0.0f) {
      sb_scale[ib] = 0.0f;
      continue;
    }

    __mmask16 eq = _mm512_cmp_ps_mask(vabs, _mm512_set1_ps(amax), _CMP_EQ_OQ);
    int idx = __builtin_ctz((unsigned)eq);
    float max_val = xb[idx];

    float iscale = -32.0f / max_val;
    __m512i vl = _mm512_max_epi32(
        vmin, _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_set1_ps(iscale), vx)), vmax_q));
    float sumlx = hsum_ps_avx512(_mm512_mul_ps(vx, _mm512_cvtepi32_ps(vl)));
    float suml2 = (float)hsum_epi32_avx512(_mm512_mullo_epi32(vl, vl));
    float scale = (suml2 > 0.0f) ? (sumlx / suml2) : (1.0f / iscale);
    if (scale != 0.0f) {
      __m512i vr = _mm512_max_epi32(
          vmin, _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_set1_ps(1.0f / scale), vx)), vmax_q));
      float slx = hsum_ps_avx512(_mm512_mul_ps(vx, _mm512_cvtepi32_ps(vr)));
      float sl2 = (float)hsum_epi32_avx512(_mm512_mullo_epi32(vr, vr));
      if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
        scale = slx / sl2;
      }
    }
    sb_scale[ib] = scale;
    float as = fabsf(scale);
    if (as > max_abs_scale) {
      max_abs_scale = as;
    }
  }

  if (max_abs_scale == 0.0f) {
    memset(dst, 0, AIAH_Q6_K_BLOCK_BYTES);
    return;
  }

  uint16_t d_bits = f32_to_f16(max_abs_scale / 127.0f);
  float d = f16_to_f32(d_bits);
  if (d == 0.0f) {
    memset(dst, 0, AIAH_Q6_K_BLOCK_BYTES);
    return;
  }

  uint8_t *ql = dst;
  uint8_t *qh = dst + 128u;
  int8_t *sc = (int8_t *)(dst + 192u);
  _Alignas(32) uint8_t u[256];
  float inv_d = 1.0f / d;
  const __m128i u_zero = _mm_set1_epi8(32);

  for (unsigned ib = 0; ib < 16u; ib++) {
    int isc = clamp_i32((int)lrintf(sb_scale[ib] * inv_d), -127, 127);
    sc[ib] = (int8_t)isc;
    float eff = d * (float)isc;
    if (eff == 0.0f) {
      _mm_store_si128((__m128i *)(u + ib * 16u), u_zero);
    } else {
      __m512 vx = _mm512_load_ps(x + ib * 16u);
      __m512i vq = _mm512_add_epi32(
          _mm512_max_epi32(
              vmin,
              _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(vx, _mm512_set1_ps(1.0f / eff))), vmax_q)),
          v32);
      _mm_store_si128((__m128i *)(u + ib * 16u), _mm512_cvtepi32_epi8(vq));
    }
  }

  PACK_Q6_K_BITS_AVX2(u, ql, qh);
  memcpy(dst + 208u, &d_bits, sizeof(d_bits));
}

#endif /* AIAH_MTP_HAS_X86_SIMD */

static quantize_block_fn select_quantize_fn(void) {
#if AIAH_MTP_HAS_X86_SIMD
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") &&
      __builtin_cpu_supports("avx2") &&
      __builtin_cpu_supports("fma")) {
    return quantize_block_q6_k_avx512;
  }
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return quantize_block_q6_k_avx2;
  }
#endif
  return quantize_block_q6_k_scalar;
}

typedef struct {
  const uint16_t *src;
  uint8_t *dst;
  uint32_t rows;
  uint32_t cols;
} MatrixTask;

typedef struct {
  const MatrixTask *tasks;
  size_t num_tasks;
  size_t *task_chunk_prefix;
  size_t total_chunks;
  quantize_block_fn quantize_fn;
  atomic_size_t next_chunk;
} PackWork;

static void *pack_worker(void *arg) {
  PackWork *work = (PackWork *)arg;
  quantize_block_fn qfn = work->quantize_fn;
  for (;;) {
    size_t chunk_idx = atomic_fetch_add_explicit(&work->next_chunk, 1u, memory_order_relaxed);
    if (chunk_idx >= work->total_chunks) {
      break;
    }
    size_t ti = 0;
    while (ti + 1u < work->num_tasks && chunk_idx >= work->task_chunk_prefix[ti + 1u]) {
      ti++;
    }
    const MatrixTask *t = &work->tasks[ti];
    size_t local_chunk = chunk_idx - work->task_chunk_prefix[ti];
    uint32_t r0 = (uint32_t)(local_chunk * ROW_CHUNK);
    uint32_t r1 = r0 + ROW_CHUNK;
    if (r1 > t->rows) {
      r1 = t->rows;
    }
    uint32_t nb = t->cols / AIAH_Q6_K_BLOCK_ELEMS;
    size_t row_q6_bytes = (size_t)nb * AIAH_Q6_K_BLOCK_BYTES;
    for (uint32_t r = r0; r < r1; r++) {
      const uint16_t *src_row = t->src + (size_t)r * t->cols;
      uint8_t *dst_row = t->dst + (size_t)r * row_q6_bytes;
      for (uint32_t bi = 0; bi < nb; bi++) {
        qfn(src_row + (size_t)bi * AIAH_Q6_K_BLOCK_ELEMS,
            dst_row + (size_t)bi * AIAH_Q6_K_BLOCK_BYTES);
      }
    }
  }
  return NULL;
}

static const uint8_t *mmap_readonly_file(const char *path, uint64_t expected_bytes) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    fprintf(stderr, "aiah-mtp-pack: open(%s): %s\n", path, strerror(errno));
    return NULL;
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    fprintf(stderr, "aiah-mtp-pack: fstat(%s): %s\n", path, strerror(errno));
    close(fd);
    return NULL;
  }
  if (!S_ISREG(st.st_mode) || (uint64_t)st.st_size != expected_bytes) {
    fprintf(stderr,
            "aiah-mtp-pack: %s has size %lld, expected %llu\n",
            path,
            (long long)st.st_size,
            (unsigned long long)expected_bytes);
    close(fd);
    return NULL;
  }
  void *ptr = mmap(NULL, (size_t)expected_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) {
    fprintf(stderr, "aiah-mtp-pack: mmap(%s): %s\n", path, strerror(errno));
    return NULL;
  }
#ifdef MADV_SEQUENTIAL
  (void)madvise(ptr, (size_t)expected_bytes, MADV_SEQUENTIAL);
#endif
  return (const uint8_t *)ptr;
}

static uint8_t *mmap_output_file(const char *path, size_t len, int *out_fd) {
  int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    fprintf(stderr, "aiah-mtp-pack: open(%s): %s\n", path, strerror(errno));
    return NULL;
  }
  if (ftruncate(fd, (off_t)len) != 0) {
    fprintf(stderr, "aiah-mtp-pack: ftruncate(%s, %zu): %s\n", path, len, strerror(errno));
    close(fd);
    return NULL;
  }
  void *ptr = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    fprintf(stderr, "aiah-mtp-pack: mmap(%s): %s\n", path, strerror(errno));
    close(fd);
    return NULL;
  }
  *out_fd = fd;
  return (uint8_t *)ptr;
}

static void convert_norm_bf16_plus1(const uint8_t *src_bytes, float *dst, uint32_t count) {
  const uint16_t *src = (const uint16_t *)src_bytes;
  for (uint32_t i = 0; i < count; i++) {
    uint16_t u;
    memcpy(&u, src + i, sizeof(u));
    dst[i] = bf16_to_f32(u) + 1.0f;
  }
}

static inline uint64_t q6k_matrix_bytes(uint32_t rows, uint32_t cols) {
  return (uint64_t)rows * (uint64_t)(cols / AIAH_Q6_K_BLOCK_ELEMS) * AIAH_Q6_K_BLOCK_BYTES;
}

#ifndef AIAH_MTP_PACK_NO_MAIN
int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "Usage: %s <shard1.bin> <shard2.bin> <out_mtp.bin>\n", argv[0]);
    return 2;
  }

  const uint8_t *shard1 = mmap_readonly_file(argv[1], SHARD1_EXPECTED_BYTES);
  if (!shard1) return 1;
  const uint8_t *shard2 = mmap_readonly_file(argv[2], SHARD2_EXPECTED_BYTES);
  if (!shard2) {
    munmap((void *)shard1, (size_t)SHARD1_EXPECTED_BYTES);
    return 1;
  }

  AiahMtpHeader hdr;
  memset(&hdr, 0, sizeof(hdr));
  hdr.magic = AIAH_MTP_MAGIC;
  hdr.version = AIAH_MTP_VERSION;
  hdr.hidden = AIAH_MTP_HIDDEN;
  hdr.ffn = AIAH_MTP_FFN;
  hdr.q_dim = AIAH_MTP_Q_DIM;
  hdr.kv_dim = AIAH_MTP_KV_DIM;
  hdr.o_in = AIAH_MTP_O_IN;
  hdr.head_dim = AIAH_MTP_HEAD_DIM;
  hdr.weight_type = AIAH_GGML_TYPE_Q6_K;
  hdr.reserved = 0u;

  uint64_t off = AIAH_MTP_HEADER_BYTES;
  hdr.off_pre_fc_norm_emb = off; off = align64(off + (uint64_t)AIAH_MTP_HIDDEN * sizeof(float));
  hdr.off_pre_fc_norm_hid = off; off = align64(off + (uint64_t)AIAH_MTP_HIDDEN * sizeof(float));
  hdr.off_input_ln = off;        off = align64(off + (uint64_t)AIAH_MTP_HIDDEN * sizeof(float));
  hdr.off_post_attn_ln = off;    off = align64(off + (uint64_t)AIAH_MTP_HIDDEN * sizeof(float));
  hdr.off_q_norm = off;          off = align64(off + (uint64_t)AIAH_MTP_HEAD_DIM * sizeof(float));
  hdr.off_k_norm = off;          off = align64(off + (uint64_t)AIAH_MTP_HEAD_DIM * sizeof(float));
  hdr.off_final_norm = off;      off = align64(off + (uint64_t)AIAH_MTP_HIDDEN * sizeof(float));

  hdr.off_fc = off;        off = align64(off + q6k_matrix_bytes(AIAH_MTP_HIDDEN, AIAH_MTP_HIDDEN * 2u));
  hdr.off_q_proj = off;    off = align64(off + q6k_matrix_bytes(AIAH_MTP_Q_DIM, AIAH_MTP_HIDDEN));
  hdr.off_k_proj = off;    off = align64(off + q6k_matrix_bytes(AIAH_MTP_KV_DIM, AIAH_MTP_HIDDEN));
  hdr.off_v_proj = off;    off = align64(off + q6k_matrix_bytes(AIAH_MTP_KV_DIM, AIAH_MTP_HIDDEN));
  hdr.off_o_proj = off;    off = align64(off + q6k_matrix_bytes(AIAH_MTP_HIDDEN, AIAH_MTP_O_IN));
  hdr.off_gate_proj = off; off = align64(off + q6k_matrix_bytes(AIAH_MTP_FFN, AIAH_MTP_HIDDEN));
  hdr.off_up_proj = off;   off = align64(off + q6k_matrix_bytes(AIAH_MTP_FFN, AIAH_MTP_HIDDEN));
  hdr.off_down_proj = off; off = align64(off + q6k_matrix_bytes(AIAH_MTP_HIDDEN, AIAH_MTP_FFN));
  hdr.total_bytes = off;

  int out_fd = -1;
  uint8_t *out = mmap_output_file(argv[3], (size_t)hdr.total_bytes, &out_fd);
  if (!out) {
    munmap((void *)shard1, (size_t)SHARD1_EXPECTED_BYTES);
    munmap((void *)shard2, (size_t)SHARD2_EXPECTED_BYTES);
    return 1;
  }

  memcpy(out, &hdr, sizeof(hdr));

  /* 7 GemmaRMSNorm BF16 vectors -> F32 with +1.0f folded. */
  convert_norm_bf16_plus1(shard2 + 99631104u, (float *)(out + hdr.off_pre_fc_norm_emb), AIAH_MTP_HIDDEN);
  convert_norm_bf16_plus1(shard2 + 99636224u, (float *)(out + hdr.off_pre_fc_norm_hid), AIAH_MTP_HIDDEN);
  convert_norm_bf16_plus1(shard2 + 26214400u, (float *)(out + hdr.off_input_ln), AIAH_MTP_HIDDEN);
  convert_norm_bf16_plus1(shard2 + 26219520u, (float *)(out + hdr.off_post_attn_ln), AIAH_MTP_HIDDEN);
  convert_norm_bf16_plus1(shard2 + 52439552u, (float *)(out + hdr.off_q_norm), AIAH_MTP_HEAD_DIM);
  convert_norm_bf16_plus1(shard2 + 26224640u, (float *)(out + hdr.off_k_norm), AIAH_MTP_HEAD_DIM);
  convert_norm_bf16_plus1(shard2 + 99625984u, (float *)(out + hdr.off_final_norm), AIAH_MTP_HIDDEN);

  /* 8 BF16 projection matrices -> Q6_K in parallel across 4 threads. */
  const MatrixTask tasks[8] = {
      {(const uint16_t *)(shard2 + 0u), out + hdr.off_fc, AIAH_MTP_HIDDEN, AIAH_MTP_HIDDEN * 2u},
      {(const uint16_t *)(shard2 + 52440064u), out + hdr.off_q_proj, AIAH_MTP_Q_DIM, AIAH_MTP_HIDDEN},
      {(const uint16_t *)(shard2 + 26225152u), out + hdr.off_k_proj, AIAH_MTP_KV_DIM, AIAH_MTP_HIDDEN},
      {(const uint16_t *)(shard2 + 94383104u), out + hdr.off_v_proj, AIAH_MTP_KV_DIM, AIAH_MTP_HIDDEN},
      {(const uint16_t *)(shard2 + 31468032u), out + hdr.off_o_proj, AIAH_MTP_HIDDEN, AIAH_MTP_O_IN},
      {(const uint16_t *)(shard1 + 47185920u), out + hdr.off_gate_proj, AIAH_MTP_FFN, AIAH_MTP_HIDDEN},
      {(const uint16_t *)(shard1 + 94371840u), out + hdr.off_up_proj, AIAH_MTP_FFN, AIAH_MTP_HIDDEN},
      {(const uint16_t *)(shard1 + 0u), out + hdr.off_down_proj, AIAH_MTP_HIDDEN, AIAH_MTP_FFN},
  };

  size_t prefix[8];
  size_t total_chunks = 0;
  for (size_t i = 0; i < 8u; i++) {
    prefix[i] = total_chunks;
    total_chunks += (tasks[i].rows + ROW_CHUNK - 1u) / ROW_CHUNK;
  }

  PackWork work;
  work.tasks = tasks;
  work.num_tasks = 8u;
  work.task_chunk_prefix = prefix;
  work.total_chunks = total_chunks;
  work.quantize_fn = select_quantize_fn();
  atomic_init(&work.next_chunk, 0u);

  pthread_t threads[PACK_THREADS - 1u];
  size_t started = 0;
  for (size_t i = 0; i < PACK_THREADS - 1u; i++) {
    if (pthread_create(&threads[i], NULL, pack_worker, &work) == 0) {
      started++;
    } else {
      break;
    }
  }
  pack_worker(&work);
  for (size_t i = 0; i < started; i++) {
    pthread_join(threads[i], NULL);
  }

  int rc = 0;
  if (munmap(out, (size_t)hdr.total_bytes) != 0) {
    fprintf(stderr, "aiah-mtp-pack: munmap(%s): %s\n", argv[3], strerror(errno));
    rc = 1;
  }
  if (close(out_fd) != 0) {
    fprintf(stderr, "aiah-mtp-pack: close(%s): %s\n", argv[3], strerror(errno));
    rc = 1;
  }
  munmap((void *)shard1, (size_t)SHARD1_EXPECTED_BYTES);
  munmap((void *)shard2, (size_t)SHARD2_EXPECTED_BYTES);
  return rc;
}
#endif /* AIAH_MTP_PACK_NO_MAIN */
