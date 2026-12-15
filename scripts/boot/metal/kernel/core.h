#ifndef AIAH_METAL_KERNEL_CORE_H
#define AIAH_METAL_KERNEL_CORE_H

#include "config.h"
#include <stddef.h>
#include <stdint.h>

#ifdef AIAH_HOST_TEST
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#else
#include <immintrin.h>
#include "../layout.h"

#if AIAH_DEF_MAIN
void *memcpy(void *dst, const void *src, size_t n) {
  void *ret = dst;
  __asm__ volatile("rep movsb" : "+D"(dst), "+S"(src), "+c"(n) : : "memory");
  return ret;
}

void *memset(void *dst, int c, size_t n) {
  void *ret = dst;
  __asm__ volatile("rep stosb"
                   : "+D"(dst), "+c"(n)
                   : "a"((unsigned char)c)
                   : "memory");
  return ret;
}
#else
extern void *memcpy(void *dst, const void *src, size_t n);
extern void *memset(void *dst, int c, size_t n);
#endif
#endif

typedef struct {
  uint64_t offset;
  uint32_t width;
  uint32_t rows;
  uint32_t type;
} Tensor;

typedef struct {
  uint64_t offset;
  uint32_t width;
  uint32_t rows;
  uint32_t experts;
  uint32_t type;
  uint64_t expert_stride;
} Tensor3D;

// Model buffer pointer and byte size. In bare-metal mode these map to the
// pinned high-memory GPA; in host-test mode the harness initializes them.
#ifdef AIAH_HOST_TEST
static const uint8_t *model_mem;
static uint64_t model_total_bytes;
#else
static const uint8_t *const model_mem = (const uint8_t *)(uintptr_t)MODEL_BASE;
static const uint64_t model_total_bytes = (uint64_t)MODEL_BYTES;
#endif

#if AIAH_DEF_MAIN
AIAH_API const uint8_t *weights_base;
AIAH_API float half_value[65536];
AIAH_API int use_avx2, use_fma, use_f16c, use_avx512_vnni, use_avx512_dual_fma;
AIAH_API int use_amx_int8;
AIAH_API float model_argmax_margin = 0.0f;
#else
extern const uint8_t *weights_base;
extern float half_value[65536];
extern int use_avx2, use_fma, use_f16c, use_avx512_vnni, use_avx512_dual_fma;
extern int use_amx_int8;
extern float model_argmax_margin;
#endif

static inline float as_float(uint32_t bits) {
  union {
    uint32_t u;
    float f;
  } v = {.u = bits};
  return v.f;
}

static inline uint32_t as_u32(float f) {
  union {
    float f;
    uint32_t u;
  } v = {.f = f};
  return v.u;
}

#if AIAH_DEF_MAIN
AIAH_API void init_half(void) {
  for (unsigned i = 0; i < 65536; i++) {
    unsigned e = (i >> 10) & 31, m = i & 1023;
    float f = e == 0 ? m * 0x1p-24f
                     : as_float(((e == 31 ? 255 : e + 112) << 23) | (m << 13));
    half_value[i] = (i & 0x8000u) ? -f : f;
  }
}

// Round float32 to IEEE 754 binary16 (ties to even, handles subnormals).
AIAH_API uint16_t float_half(float x) {
  uint32_t u = as_u32(x);
  unsigned sign = (u >> 16) & 0x8000u;
  unsigned abs = u & 0x7fffffffu;
  unsigned h;
  if (abs >= 0x47800000u) {
    h = 0x7c00u;
  } else if (abs < 0x38800000u) {
    unsigned exp = abs >> 23;
    if (exp < 102u) {
      h = 0u;
    } else {
      unsigned bits = (abs & 0x7fffffu) | 0x800000u;
      unsigned shift = 126u - exp;
      h = (bits + (1u << (shift - 1u)) - 1u + ((bits >> shift) & 1u)) >> shift;
    }
  } else {
    h = (abs - 0x38000000u + 4095u + ((abs >> 13) & 1u)) >> 13;
  }
  return (uint16_t)(sign | h);
}

// Freestanding serial I/O and exit primitives.
AIAH_API void put(char c) {
#ifdef AIAH_HOST_TEST
  putchar((unsigned char)c);
#else
  unsigned char ready;
  do {
    __asm__ volatile("inb %w1,%0" : "=a"(ready) : "d"(0x3fd));
  } while (!(ready & 32));
  __asm__ volatile("outb %0,%w1" ::"a"(c), "d"(0x3f8));
#endif
}

AIAH_API void print_len(const char *s, size_t len) {
#ifdef AIAH_HOST_TEST
  fwrite(s, 1, len, stdout);
#else
  // Batch up to 16 bytes per rep outsb (matches 16550 FIFO depth and cuts
  // aiah-kvm / QEMU serial VM exits by ~16x while staying 100% UART-safe).
  while (len > 0) {
    size_t chunk = len > 16u ? 16u : len;
    unsigned char ready;
    do {
      __asm__ volatile("inb %w1,%0" : "=a"(ready) : "d"(0x3fd));
    } while (!(ready & 32));
    const char *p = s;
    size_t cnt = chunk;
    __asm__ volatile("rep outsb" : "+S"(p), "+c"(cnt) : "d"(0x3f8) : "memory");
    s += chunk;
    len -= chunk;
  }
#endif
}

AIAH_API void print(const char *s) {
  size_t len = 0;
  while (s[len])
    len++;
  print_len(s, len);
}

AIAH_API void number(unsigned n) {
  char buf[16];
  unsigned i = sizeof(buf);
  do {
    buf[--i] = (char)('0' + (n % 10u));
    n /= 10u;
  } while (n);
  print_len(buf + i, sizeof(buf) - i);
}

AIAH_API void print_token_line(unsigned id) {
  char buf[24];
  unsigned pos = 0;
  buf[pos++] = 't';
  buf[pos++] = 'o';
  buf[pos++] = 'k';
  buf[pos++] = 'e';
  buf[pos++] = 'n';
  buf[pos++] = ' ';
  char tmp[12];
  unsigned ti = 0;
  do {
    tmp[ti++] = (char)('0' + (id % 10u));
    id /= 10u;
  } while (id);
  while (ti > 0)
    buf[pos++] = tmp[--ti];
  buf[pos++] = '\n';
  print_len(buf, pos);
}

AIAH_API void stop(unsigned status) {
#ifdef AIAH_HOST_TEST
  fflush(stdout);
  exit(status == 16 ? 0 : (int)status);
#else
  __asm__ volatile("outl %0,%w1" ::"a"(status), "d"(0xf4));
  for (;;)
    __asm__ volatile("hlt");
#endif
}

AIAH_API void fail(void) {
  print("Invalid model or boot input\n");
  stop(1);
}
#else
extern void init_half(void);
extern uint16_t float_half(float x);
extern void put(char c);
extern void print_len(const char *s, size_t len);
extern void print(const char *s);
extern void number(unsigned n);
extern void print_token_line(unsigned id);
extern void stop(unsigned status);
extern void fail(void);
#endif

static inline uint64_t rdtsc_now(void) {
#ifdef AIAH_HOST_TEST
  return 0;
#else
  unsigned lo, hi;
  __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
#endif
}

static inline uint64_t aiah_rdtsc(void) {
#if !defined(AIAH_HOST_TEST) && defined(__x86_64__)
  uint32_t lo, hi;
  __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
  return 0ull;
#endif
}

// Freestanding elementary math (float32 accuracy without libm).
static inline float root(float v) {
#ifdef AIAH_HOST_TEST
  return sqrtf(v);
#else
  return __builtin_sqrtf(v);
#endif
}

#if AIAH_DEF_MAIN
AIAH_API float exponential(float x) {
  if (x < -87.0f)
    return 0.0f;
  if (x > 88.0f)
    return 3.4028234e38f;
  float scaled = x * 1.4426950408889634f;
  int n = (int)(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
  float r = x - (float)n * 0.6931471805599453f;
  float poly =
      1.0f +
      r * (1.0f +
           r * (0.5f +
                r * (0.16666667f +
                     r * (0.041666668f +
                          r * (0.008333334f + r * 0.0013888889f)))));
  int exp_bits = 127 + n;
  if (exp_bits <= 0) {
    // Handle subnormal scaling cleanly via two halves.
    float half1 = as_float((uint32_t)(127 + (n / 2)) << 23);
    float half2 = as_float((uint32_t)(127 + (n - n / 2)) << 23);
    return (half1 * half2) * poly;
  }
  return as_float((uint32_t)exp_bits << 23) * poly;
}

AIAH_API float natural_log(float x) {
  if (x <= 0.0f)
    return -87.0f;
  uint32_t u = as_u32(x);
  int e = (int)((u >> 23) & 0xffu) - 127;
  float m = as_float((u & 0x007fffffu) | 0x3f800000u);
  if (m > 1.41421356237f) {
    m *= 0.5f;
    e += 1;
  }
  float t = (m - 1.0f) / (m + 1.0f);
  float t2 = t * t;
  float poly =
      2.0f * t *
      (1.0f + t2 * (0.33333334f +
                    t2 * (0.2f + t2 * (0.14285715f + t2 * 0.11111111f))));
  return poly + (float)e * 0.6931471805599453f;
}
#else
extern float exponential(float x);
extern float natural_log(float x);
#endif

static inline float sigmoid_f(float x) {
  if (x >= 0.0f) {
    return 1.0f / (1.0f + exponential(-x));
  }
  float e = exponential(x);
  return e / (1.0f + e);
}

static inline float silu_f(float x) { return x * sigmoid_f(x); }

#ifndef AIAH_HOST_TEST
// 16-wide AVX-512 FMA exp/sigmoid/SiLU matching core.h exponential() polynomial.
__attribute__((always_inline, target("avx512f,fma"))) static inline __m512
exp_avx512(__m512 x) {
  const __m512 lo = _mm512_set1_ps(-87.0f);
  const __m512 hi = _mm512_set1_ps(88.0f);
  __mmask16 is_zero = _mm512_cmp_ps_mask(x, lo, _CMP_LT_OQ);
  __mmask16 is_max = _mm512_cmp_ps_mask(x, hi, _CMP_GT_OQ);
  __m512 xc = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
  __m512 scaled = _mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634f));
  __m512i ni = _mm512_cvtps_epi32(scaled);
  __m512 nf = _mm512_cvtepi32_ps(ni);
  __m512 r = _mm512_fnmadd_ps(nf, _mm512_set1_ps(0.6931471805599453f), xc);
  __m512 poly = _mm512_set1_ps(0.0013888889f);
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(0.008333334f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(0.041666668f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(0.16666667f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(0.5f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f));
  poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.0f));
  __m512i exp_bits = _mm512_add_epi32(ni, _mm512_set1_epi32(127));
  __mmask16 sub = _mm512_cmp_epi32_mask(exp_bits, _mm512_setzero_si512(), _MM_CMPINT_LE);
  __m512i clamped_exp = _mm512_max_epi32(exp_bits, _mm512_set1_epi32(1));
  __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(clamped_exp, 23));
  __m512 res = _mm512_mul_ps(pow2, poly);
  if (__builtin_expect(sub != 0, 0)) {
    __m512i n_half = _mm512_srai_epi32(ni, 1);
    __m512i n_rem = _mm512_sub_epi32(ni, n_half);
    __m512 h1 = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(n_half, _mm512_set1_epi32(127)), 23));
    __m512 h2 = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(n_rem, _mm512_set1_epi32(127)), 23));
    res = _mm512_mask_mov_ps(res, sub, _mm512_mul_ps(_mm512_mul_ps(h1, h2), poly));
  }
  res = _mm512_mask_mov_ps(res, is_zero, _mm512_setzero_ps());
  res = _mm512_mask_mov_ps(res, is_max, _mm512_set1_ps(3.4028234e38f));
  return res;
}

__attribute__((always_inline, target("avx512f,fma"))) static inline __m512
sigmoid_avx512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  __mmask16 pos = _mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ);
  __m512 neg_abs = _mm512_mask_sub_ps(x, pos, zero, x);
  __m512 e = exp_avx512(neg_abs);
  __m512 denom = _mm512_add_ps(one, e);
  __m512 num = _mm512_mask_mov_ps(e, pos, one);
  return _mm512_div_ps(num, denom);
}

__attribute__((always_inline, target("avx512f,fma"))) static inline __m512
silu_avx512(__m512 x) {
  return _mm512_mul_ps(x, sigmoid_avx512(x));
}

#if AIAH_DEF_MAIN
__attribute__((target("avx512f,fma"))) static void
rms_norm_avx512(float *out, const float *in, const float *w, unsigned dim,
                float eps) {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  unsigned i = 0;
  for (; i + 32u <= dim; i += 32u) {
    __m512 v0 = _mm512_loadu_ps(in + i);
    __m512 v1 = _mm512_loadu_ps(in + i + 16u);
    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
    acc1 = _mm512_fmadd_ps(v1, v1, acc1);
  }
  for (; i + 16u <= dim; i += 16u) {
    __m512 v0 = _mm512_loadu_ps(in + i);
    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < dim; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)dim + eps);
  __m512 vinv = _mm512_set1_ps(inv);
  i = 0;
  for (; i + 16u <= dim; i += 16u) {
    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(in + i), vinv);
    _mm512_storeu_ps(out + i, _mm512_mul_ps(v, _mm512_loadu_ps(w + i)));
  }
  for (; i < dim; i++)
    out[i] = in[i] * inv * w[i];
}

__attribute__((target("avx512f,fma"))) static void
add_rms_norm_avx512(float *x, const float *delta, float *out, const float *w,
                    unsigned dim, float eps) {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  unsigned i = 0;
  for (; i + 32u <= dim; i += 32u) {
    __m512 v0 = _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(delta + i));
    __m512 v1 = _mm512_add_ps(_mm512_loadu_ps(x + i + 16u),
                              _mm512_loadu_ps(delta + i + 16u));
    _mm512_storeu_ps(x + i, v0);
    _mm512_storeu_ps(x + i + 16u, v1);
    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
    acc1 = _mm512_fmadd_ps(v1, v1, acc1);
  }
  for (; i + 16u <= dim; i += 16u) {
    __m512 v0 = _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(delta + i));
    _mm512_storeu_ps(x + i, v0);
    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < dim; i++) {
    float v = x[i] + delta[i];
    x[i] = v;
    sum += v * v;
  }
  float inv = 1.0f / root(sum / (float)dim + eps);
  __m512 vinv = _mm512_set1_ps(inv);
  i = 0;
  for (; i + 16u <= dim; i += 16u) {
    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv);
    _mm512_storeu_ps(out + i, _mm512_mul_ps(v, _mm512_loadu_ps(w + i)));
  }
  for (; i < dim; i++)
    out[i] = x[i] * inv * w[i];
}

__attribute__((target("avx512f,fma"))) static void
l2_norm_inplace_avx512(float *v, unsigned dim, float eps) {
  __m512d s0 = _mm512_setzero_pd();
  __m512d s1 = _mm512_setzero_pd();
  unsigned i = 0;
  for (; i + 16u <= dim; i += 16u) {
    __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(v + i));
    __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(v + i + 8u));
    s0 = _mm512_fmadd_pd(d0, d0, s0);
    s1 = _mm512_fmadd_pd(d1, d1, s1);
  }
  double sum = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
  for (; i < dim; i++)
    sum += (double)v[i] * (double)v[i];
  float norm = root((float)sum);
  float scale = 1.0f / (norm > eps ? norm : eps);
  __m512 vsc = _mm512_set1_ps(scale);
  i = 0;
  for (; i + 16u <= dim; i += 16u)
    _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), vsc));
  for (; i < dim; i++)
    v[i] *= scale;
}
#endif

// 8-wide AVX2+FMA exp/sigmoid/SiLU & norm primitives (mirrors AVX-512 path for
// non-AVX-512 Zen3/Haswell/Skylake CPUs).
__attribute__((always_inline, target("avx2"))) static inline float
hsum8_ps_core(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256
exp_avx2(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-87.0f);
  const __m256 hi = _mm256_set1_ps(88.0f);
  __m256 is_zero = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
  __m256 is_max = _mm256_cmp_ps(x, hi, _CMP_GT_OQ);
  __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 scaled = _mm256_mul_ps(xc, _mm256_set1_ps(1.4426950408889634f));
  __m256i ni = _mm256_cvtps_epi32(scaled);
  __m256 nf = _mm256_cvtepi32_ps(ni);
  __m256 r = _mm256_fnmadd_ps(nf, _mm256_set1_ps(0.6931471805599453f), xc);
  __m256 poly = _mm256_set1_ps(0.0013888889f);
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.008333334f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.041666668f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.16666667f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.5f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0f));
  __m256i exp_bits = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
  __m256i sub_mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(1), exp_bits);
  __m256i clamped_exp = _mm256_max_epi32(exp_bits, _mm256_set1_epi32(1));
  __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(clamped_exp, 23));
  __m256 res = _mm256_mul_ps(pow2, poly);
  if (__builtin_expect(_mm256_movemask_epi8(sub_mask) != 0, 0)) {
    __m256i n_half = _mm256_srai_epi32(ni, 1);
    __m256i n_rem = _mm256_sub_epi32(ni, n_half);
    __m256 h1 = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(n_half, _mm256_set1_epi32(127)), 23));
    __m256 h2 = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(n_rem, _mm256_set1_epi32(127)), 23));
    res = _mm256_blendv_ps(res, _mm256_mul_ps(_mm256_mul_ps(h1, h2), poly),
                           _mm256_castsi256_ps(sub_mask));
  }
  res = _mm256_blendv_ps(res, _mm256_setzero_ps(), is_zero);
  res = _mm256_blendv_ps(res, _mm256_set1_ps(3.4028234e38f), is_max);
  return res;
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256
sigmoid_avx2(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  __m256 pos = _mm256_cmp_ps(x, zero, _CMP_GE_OQ);
  __m256 neg_abs = _mm256_blendv_ps(x, _mm256_sub_ps(zero, x), pos);
  __m256 e = exp_avx2(neg_abs);
  __m256 denom = _mm256_add_ps(one, e);
  __m256 num = _mm256_blendv_ps(e, one, pos);
  return _mm256_div_ps(num, denom);
}

__attribute__((always_inline, target("avx2,fma"))) static inline __m256
silu_avx2(__m256 x) {
  return _mm256_mul_ps(x, sigmoid_avx2(x));
}

#if AIAH_DEF_MAIN
__attribute__((target("avx2,fma"))) static void
rms_norm_avx2(float *out, const float *in, const float *w, unsigned dim,
              float eps) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with rms_norm_avx512).
  __m256 acc0_lo = _mm256_setzero_ps();
  __m256 acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps();
  __m256 acc1_hi = _mm256_setzero_ps();
  unsigned i = 0;
  for (; i + 32u <= dim; i += 32u) {
    __m256 v0l = _mm256_loadu_ps(in + i + 0u);
    __m256 v0h = _mm256_loadu_ps(in + i + 8u);
    __m256 v1l = _mm256_loadu_ps(in + i + 16u);
    __m256 v1h = _mm256_loadu_ps(in + i + 24u);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
    acc1_lo = _mm256_fmadd_ps(v1l, v1l, acc1_lo);
    acc1_hi = _mm256_fmadd_ps(v1h, v1h, acc1_hi);
  }
  for (; i + 16u <= dim; i += 16u) {
    __m256 v0l = _mm256_loadu_ps(in + i + 0u);
    __m256 v0h = _mm256_loadu_ps(in + i + 8u);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
  }
  __m256 s_lo = _mm256_add_ps(acc0_lo, acc1_lo);
  __m256 s_hi = _mm256_add_ps(acc0_hi, acc1_hi);
  float sum = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
  for (; i < dim; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)dim + eps);
  __m256 vinv = _mm256_set1_ps(inv);
  i = 0;
  for (; i + 8u <= dim; i += 8u) {
    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(in + i), vinv);
    _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
  }
  for (; i < dim; i++)
    out[i] = in[i] * inv * w[i];
}

__attribute__((target("avx2,fma"))) static void
add_rms_norm_avx2(float *x, const float *delta, float *out, const float *w,
                  unsigned dim, float eps) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with add_rms_norm_avx512).
  __m256 acc0_lo = _mm256_setzero_ps();
  __m256 acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps();
  __m256 acc1_hi = _mm256_setzero_ps();
  unsigned i = 0;
  for (; i + 32u <= dim; i += 32u) {
    __m256 v0l =
        _mm256_add_ps(_mm256_loadu_ps(x + i + 0u), _mm256_loadu_ps(delta + i + 0u));
    __m256 v0h =
        _mm256_add_ps(_mm256_loadu_ps(x + i + 8u), _mm256_loadu_ps(delta + i + 8u));
    __m256 v1l = _mm256_add_ps(_mm256_loadu_ps(x + i + 16u),
                               _mm256_loadu_ps(delta + i + 16u));
    __m256 v1h = _mm256_add_ps(_mm256_loadu_ps(x + i + 24u),
                               _mm256_loadu_ps(delta + i + 24u));
    _mm256_storeu_ps(x + i + 0u, v0l);
    _mm256_storeu_ps(x + i + 8u, v0h);
    _mm256_storeu_ps(x + i + 16u, v1l);
    _mm256_storeu_ps(x + i + 24u, v1h);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
    acc1_lo = _mm256_fmadd_ps(v1l, v1l, acc1_lo);
    acc1_hi = _mm256_fmadd_ps(v1h, v1h, acc1_hi);
  }
  for (; i + 16u <= dim; i += 16u) {
    __m256 v0l =
        _mm256_add_ps(_mm256_loadu_ps(x + i + 0u), _mm256_loadu_ps(delta + i + 0u));
    __m256 v0h =
        _mm256_add_ps(_mm256_loadu_ps(x + i + 8u), _mm256_loadu_ps(delta + i + 8u));
    _mm256_storeu_ps(x + i + 0u, v0l);
    _mm256_storeu_ps(x + i + 8u, v0h);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
  }
  __m256 s_lo = _mm256_add_ps(acc0_lo, acc1_lo);
  __m256 s_hi = _mm256_add_ps(acc0_hi, acc1_hi);
  float sum = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
  for (; i < dim; i++) {
    float v = x[i] + delta[i];
    x[i] = v;
    sum += v * v;
  }
  float inv = 1.0f / root(sum / (float)dim + eps);
  __m256 vinv = _mm256_set1_ps(inv);
  i = 0;
  for (; i + 8u <= dim; i += 8u) {
    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
    _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
  }
  for (; i < dim; i++)
    out[i] = x[i] * inv * w[i];
}

__attribute__((target("avx2,fma"))) static void
l2_norm_inplace_avx2(float *v, unsigned dim, float eps) {
  // 4x4-wide f64 accumulators emulate the exact 2x8-wide AVX-512 reduction tree
  // (0-ULP bit-exact with l2_norm_inplace_avx512).
  __m256d s0_lo = _mm256_setzero_pd();
  __m256d s0_hi = _mm256_setzero_pd();
  __m256d s1_lo = _mm256_setzero_pd();
  __m256d s1_hi = _mm256_setzero_pd();
  unsigned i = 0;
  for (; i + 16u <= dim; i += 16u) {
    __m256d d0l = _mm256_cvtps_pd(_mm_loadu_ps(v + i + 0u));
    __m256d d0h = _mm256_cvtps_pd(_mm_loadu_ps(v + i + 4u));
    __m256d d1l = _mm256_cvtps_pd(_mm_loadu_ps(v + i + 8u));
    __m256d d1h = _mm256_cvtps_pd(_mm_loadu_ps(v + i + 12u));
    s0_lo = _mm256_fmadd_pd(d0l, d0l, s0_lo);
    s0_hi = _mm256_fmadd_pd(d0h, d0h, s0_hi);
    s1_lo = _mm256_fmadd_pd(d1l, d1l, s1_lo);
    s1_hi = _mm256_fmadd_pd(d1h, d1h, s1_hi);
  }
  __m256d st =
      _mm256_add_pd(_mm256_add_pd(s0_lo, s1_lo), _mm256_add_pd(s0_hi, s1_hi));
  __m128d sl = _mm_add_pd(_mm256_castpd256_pd128(st),
                          _mm256_extractf128_pd(st, 1));
  double sum = _mm_cvtsd_f64(_mm_add_sd(sl, _mm_unpackhi_pd(sl, sl)));
  for (; i < dim; i++)
    sum += (double)v[i] * (double)v[i];
  float norm = root((float)sum);
  float scale = 1.0f / (norm > eps ? norm : eps);
  __m256 vsc = _mm256_set1_ps(scale);
  i = 0;
  for (; i + 8u <= dim; i += 8u)
    _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vsc));
  for (; i < dim; i++)
    v[i] *= scale;
}
#endif
#endif

static inline float softplus_f(float x) {
  // Numerically stable log(1 + exp(x)) matching ggml_softplus.
  if (x > 20.0f)
    return x;
  if (x < -20.0f)
    return exponential(x);
  return natural_log(1.0f + exponential(x));
}

// High-accuracy freestanding sin/cos for RoPE angle computation.
#if AIAH_DEF_MAIN
AIAH_API void sincos_f(double angle, float *s_out, float *c_out) {
  const double two_pi = 6.283185307179586476925286766559;
  const double pi = 3.1415926535897932384626433832795;
  const double half_pi = 1.5707963267948966192313216916398;
  long long k = (long long)(angle / two_pi);
  double x = angle - (double)k * two_pi;
  if (x > pi)
    x -= two_pi;
  else if (x < -pi)
    x += two_pi;
  int sign_c = 1;
  if (x > half_pi) {
    x = pi - x;
    sign_c = -1;
  } else if (x < -half_pi) {
    x = -pi - x;
    sign_c = -1;
  }
  double x2 = x * x;
  double s =
      x * (1.0 -
           x2 * (1.0 / 6.0 -
                 x2 * (1.0 / 120.0 -
                       x2 * (1.0 / 5040.0 - x2 * (1.0 / 362880.0)))));
  double c =
      1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 -
                              x2 * (1.0 / 720.0 -
                                    x2 * (1.0 / 40320.0 -
                                          x2 * (1.0 / 3628800.0)))));
  *s_out = (float)s;
  *c_out = (float)(sign_c * c);
}
#else
extern void sincos_f(double angle, float *s_out, float *c_out);
#endif

static inline float power_d(double base, double exp_val) {
  // base^exp_val via exp(exp_val * ln(base)) in double precision for RoPE freq.
  // Use simple double-precision ln/exp for exact RoPE inverse frequencies.
  if (base <= 0.0)
    return 0.0f;
  union {
    double d;
    uint64_t u;
  } v = {.d = base};
  int e = (int)((v.u >> 52) & 0x7ffu) - 1023;
  v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
  double m = v.d;
  if (m > 1.4142135623730951) {
    m *= 0.5;
    e += 1;
  }
  double t = (m - 1.0) / (m + 1.0);
  double t2 = t * t;
  double lnm =
      2.0 * t *
      (1.0 +
       t2 * (1.0 / 3.0 +
             t2 * (1.0 / 5.0 +
                   t2 * (1.0 / 7.0 +
                         t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 / 13.0))))));
  double ln_base = lnm + (double)e * 0.693147180559945309417;
  double y = exp_val * ln_base;
  double sc = y * 1.44269504088896340736;
  int n = (int)(sc >= 0.0 ? sc + 0.5 : sc - 0.5);
  double r = y - (double)n * 0.693147180559945309417;
  double p =
      1.0 +
      r * (1.0 +
           r * (0.5 +
                r * (1.0 / 6.0 +
                     r * (1.0 / 24.0 +
                          r * (1.0 / 120.0 +
                               r * (1.0 / 720.0 +
                                    r * (1.0 / 5040.0 + r / 40320.0)))))));
  union {
    uint64_t u;
    double d;
  } pw = {.u = (uint64_t)(1023 + n) << 52};
  return (float)(pw.d * p);
}

#if AIAH_DEF_MAIN
__attribute__((noinline)) AIAH_API void rms_norm(float *out, const float *in,
                                                 const float *w, unsigned dim,
                                                 float eps) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && dim >= 32u) {
    rms_norm_avx512(out, in, w, dim, eps);
    return;
  }
  if (use_avx2 && use_fma && dim >= 32u) {
    rms_norm_avx2(out, in, w, dim, eps);
    return;
  }
#endif
  float sum = 0.0f;
  for (unsigned i = 0; i < dim; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)dim + eps);
  for (unsigned i = 0; i < dim; i++)
    out[i] = in[i] * inv * w[i];
}

__attribute__((noinline)) AIAH_API void
add_rms_norm(float *x, const float *delta, float *out, const float *w,
             unsigned dim, float eps) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && dim >= 32u) {
    add_rms_norm_avx512(x, delta, out, w, dim, eps);
    return;
  }
  if (use_avx2 && use_fma && dim >= 32u) {
    add_rms_norm_avx2(x, delta, out, w, dim, eps);
    return;
  }
#endif
  float sum = 0.0f;
  for (unsigned i = 0; i < dim; i++) {
    float v = x[i] + delta[i];
    x[i] = v;
    sum += v * v;
  }
  float inv = 1.0f / root(sum / (float)dim + eps);
  for (unsigned i = 0; i < dim; i++)
    out[i] = x[i] * inv * w[i];
}

__attribute__((noinline)) AIAH_API void l2_norm_inplace(float *v, unsigned dim,
                                                        float eps) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && dim >= 16u) {
    l2_norm_inplace_avx512(v, dim, eps);
    return;
  }
  if (use_avx2 && use_fma && dim >= 16u) {
    l2_norm_inplace_avx2(v, dim, eps);
    return;
  }
#endif
  double sum = 0.0;
  for (unsigned i = 0; i < dim; i++)
    sum += (double)v[i] * (double)v[i];
  float norm = root((float)sum);
  float scale = 1.0f / (norm > eps ? norm : eps);
  for (unsigned i = 0; i < dim; i++)
    v[i] *= scale;
}

// GGUF v3 binary header cursor (64-bit offsets).
AIAH_API uint64_t gguf_cursor;

AIAH_API uint64_t gguf_take(uint64_t size) {
  if (size > model_total_bytes - gguf_cursor)
    fail();
  uint64_t at = gguf_cursor;
  gguf_cursor += size;
  return at;
}

AIAH_API uint32_t gguf_u32(void) {
  uint32_t value;
  __builtin_memcpy(&value, model_mem + gguf_take(sizeof(value)), sizeof(value));
  return value;
}

AIAH_API uint64_t gguf_u64(void) {
  uint64_t value;
  __builtin_memcpy(&value, model_mem + gguf_take(sizeof(value)), sizeof(value));
  return value;
}

AIAH_API uint64_t gguf_string_pos(uint32_t *len_out) {
  uint64_t len = gguf_u64();
  if (len > 0x1000000ull)
    fail();
  *len_out = (uint32_t)len;
  return gguf_take(len);
}

AIAH_API int str_equals(const char *a, const char *b) {
  while (*b && *a == *b) {
    a++;
    b++;
  }
  return !*a && !*b;
}

AIAH_API int model_string_is(uint64_t at, uint32_t length, const char *name) {
  uint32_t i = 0;
  while (i < length && name[i] && model_mem[at + i] == (uint8_t)name[i])
    i++;
  return i == length && !name[i];
}

AIAH_API void gguf_skip(uint32_t type) {
  static const uint32_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (type == 8) {
    uint32_t len;
    (void)gguf_string_pos(&len);
    return;
  }
  if (type == 9) {
    uint32_t sub = gguf_u32();
    uint64_t count = gguf_u64();
    if (sub == 9)
      fail();
    if (sub < sizeof(sizes) / sizeof(*sizes) && sizes[sub] != 0) {
      gguf_take(count * (uint64_t)sizes[sub]);
      return;
    }
    for (uint64_t i = 0; i < count; i++)
      gguf_skip(sub);
    return;
  }
  if (type >= sizeof(sizes) / sizeof(*sizes))
    fail();
  gguf_take(sizes[type]);
}
#else
extern void rms_norm(float *out, const float *in, const float *w, unsigned dim,
                     float eps);
extern void add_rms_norm(float *x, const float *delta, float *out,
                         const float *w, unsigned dim, float eps);
extern void l2_norm_inplace(float *v, unsigned dim, float eps);
extern uint64_t gguf_cursor;
extern uint64_t gguf_take(uint64_t size);
extern uint32_t gguf_u32(void);
extern uint64_t gguf_u64(void);
extern uint64_t gguf_string_pos(uint32_t *len_out);
extern int str_equals(const char *a, const char *b);
extern int model_string_is(uint64_t at, uint32_t length, const char *name);
extern void gguf_skip(uint32_t type);
#endif

// Non-fatal generalized GGUF v3 reader for optional companion models (e.g.
// Qwen3.5-0.8B draft). Sets err=1 on any bounds/format issue instead of calling
// fail(), so the guest gracefully falls back to primary-only execution.
typedef struct {
  const uint8_t *mem;
  uint64_t total_bytes;
  uint64_t cursor;
  int err;
} GgufReader;

static inline uint64_t gguf_r_take(GgufReader *r, uint64_t size) {
  if (r->err || size > r->total_bytes - r->cursor) {
    r->err = 1;
    return 0;
  }
  uint64_t at = r->cursor;
  r->cursor += size;
  return at;
}

static inline uint32_t gguf_r_u32(GgufReader *r) {
  uint64_t at = gguf_r_take(r, sizeof(uint32_t));
  if (r->err)
    return 0;
  uint32_t value;
  __builtin_memcpy(&value, r->mem + at, sizeof(value));
  return value;
}

static inline uint64_t gguf_r_u64(GgufReader *r) {
  uint64_t at = gguf_r_take(r, sizeof(uint64_t));
  if (r->err)
    return 0;
  uint64_t value;
  __builtin_memcpy(&value, r->mem + at, sizeof(value));
  return value;
}

static inline uint64_t gguf_r_string_pos(GgufReader *r, uint32_t *len_out) {
  uint64_t len = gguf_r_u64(r);
  if (r->err || len > 0x1000000ull) {
    r->err = 1;
    *len_out = 0;
    return 0;
  }
  *len_out = (uint32_t)len;
  return gguf_r_take(r, len);
}

static inline void gguf_r_skip(GgufReader *r, uint32_t type) {
  static const uint32_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (r->err)
    return;
  if (type == 8u) {
    uint32_t len;
    (void)gguf_r_string_pos(r, &len);
    return;
  }
  if (type == 9u) {
    uint32_t sub = gguf_r_u32(r);
    uint64_t count = gguf_r_u64(r);
    if (r->err || sub == 9u) {
      r->err = 1;
      return;
    }
    if (sub < sizeof(sizes) / sizeof(*sizes) && sizes[sub] != 0u) {
      if (count > (r->total_bytes - r->cursor) / (uint64_t)sizes[sub]) {
        r->err = 1;
        return;
      }
      (void)gguf_r_take(r, count * (uint64_t)sizes[sub]);
      return;
    }
    for (uint64_t i = 0; i < count && !r->err; i++)
      gguf_r_skip(r, sub);
    return;
  }
  if (type >= sizeof(sizes) / sizeof(*sizes)) {
    r->err = 1;
    return;
  }
  (void)gguf_r_take(r, sizes[type]);
}

static inline size_t tensor_row_bytes_safe(uint32_t width, uint32_t type) {
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4)
    return (width & 255u) == 0u ? ((size_t)width / 256u) * 210u : 0u;
  if (type == GGML_TYPE_Q5_K)
    return (width & 255u) == 0u ? ((size_t)width / 256u) * 176u : 0u;
  if (type == GGML_TYPE_Q4_K)
    return (width & 255u) == 0u ? ((size_t)width / 256u) * 144u : 0u;
  if (type == GGML_TYPE_Q8_0)
    return (width & 31u) == 0u ? ((size_t)width / 32u) * 34u : 0u;
  if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_0_4X8)
    return (width & 31u) == 0u ? ((size_t)width / 32u) * 18u : 0u;
  if (type == GGML_TYPE_BF16 || type == GGML_TYPE_F16)
    return (size_t)width * 2u;
  if (type == GGML_TYPE_F32)
    return (size_t)width * 4u;
  return 0u;
}

static inline uint64_t tensor_row_bytes_for_type(uint32_t width,
                                                 uint32_t type) {
  switch (type) {
  case GGML_TYPE_F32:
    return (uint64_t)width * 4ull;
  case GGML_TYPE_F16:
  case GGML_TYPE_BF16:
    return (uint64_t)width * 2ull;
  case GGML_TYPE_Q4_0:
  case GGML_TYPE_Q4_0_4X8:
    return (width & 31u) == 0u ? ((uint64_t)width / 32ull) * 18ull : 0ull;
  case GGML_TYPE_Q8_0:
    return (width & 31u) == 0u ? ((uint64_t)width / 32ull) * 34ull : 0ull;
  case GGML_TYPE_Q4_K:
    return (width & 255u) == 0u ? ((uint64_t)width / 256ull) * 144ull : 0ull;
  case GGML_TYPE_Q5_K:
    return (width & 255u) == 0u ? ((uint64_t)width / 256ull) * 176ull : 0ull;
  case GGML_TYPE_Q6_K:
  case GGML_TYPE_Q6_K_TILE4:
    return (width & 255u) == 0u ? ((uint64_t)width / 256ull) * 210ull : 0ull;
  default:
    return 0ull;
  }
}

// Construct a 3D stacked-expert tensor descriptor matching GGUF v3 layout
// [in_dim, expert_ffn_dim, n_experts] (blk.%u.ffn_{gate,up,down}_exps.weight).
static inline Tensor3D tensor3d_from_gguf(uint64_t offset, uint32_t width,
                                          uint32_t rows, uint32_t experts,
                                          uint32_t type) {
  uint64_t row_bytes = tensor_row_bytes_for_type(width, type);
  if (row_bytes == 0ull || rows == 0u || experts == 0u)
    fail();
  Tensor3D t;
  t.offset = offset;
  t.width = width;
  t.rows = rows;
  t.experts = experts;
  t.type = type;
  t.expert_stride = (uint64_t)rows * row_bytes;
  return t;
}

static inline Tensor tensor3d_slice(const Tensor3D *t, uint32_t expert) {
  if (!t || expert >= t->experts)
    fail();
  Tensor slice;
  slice.offset = t->offset + (uint64_t)expert * t->expert_stride;
  slice.width = t->width;
  slice.rows = t->rows;
  slice.type = t->type;
  return slice;
}

static inline const float *tensor_f32(Tensor t) {
  return (const float *)(weights_base + t.offset);
}

static inline size_t tensor_row_bytes(uint32_t width, uint32_t type) {
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4)
    return ((size_t)width / 256u) * 210u;
  if (type == GGML_TYPE_Q5_K)
    return ((size_t)width / 256u) * 176u;
  if (type == GGML_TYPE_Q4_K)
    return ((size_t)width / 256u) * 144u;
  if (type == GGML_TYPE_Q8_0)
    return ((size_t)width / 32u) * 34u;
  if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_0_4X8)
    return ((size_t)width / 32u) * 18u;
  if (type == GGML_TYPE_BF16 || type == GGML_TYPE_F16)
    return (size_t)width * 2u;
  if (type == GGML_TYPE_F32)
    return (size_t)width * 4u;
  fail();
  return 0;
}

static inline const uint8_t *tensor_row_addr(Tensor t, uint32_t row) {
  return weights_base + t.offset +
         (size_t)row * tensor_row_bytes(t.width, t.type);
}

#if AIAH_DEF_MAIN
AIAH_API void fault_tensor(Tensor t) {
  if (!t.width || !t.rows)
    return;
  size_t bytes = (size_t)t.rows * tensor_row_bytes(t.width, t.type);
  const volatile uint8_t *p = weights_base + t.offset;
  for (size_t i = 0; i < bytes; i += 2097152u)
    (void)p[i];
  (void)p[bytes - 1u];
}

// Fast SIMD checkpoint copy & zero for bare-metal RAM snapshots.
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f"))) static void
copy_checkpoint_bytes_avx512(void *dst, const void *src, size_t bytes) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i = 0;
  if (bytes >= 65536u) {
    uintptr_t mis = (uintptr_t)d & 63u;
    if (mis) {
      size_t pre = 64u - mis;
      if (pre > bytes)
        pre = bytes;
      for (; i < pre; i++)
        d[i] = s[i];
    }
    for (; i + 256u <= bytes; i += 256u) {
      __m512i v0 = _mm512_loadu_si512((const void *)(s + i + 0));
      __m512i v1 = _mm512_loadu_si512((const void *)(s + i + 64));
      __m512i v2 = _mm512_loadu_si512((const void *)(s + i + 128));
      __m512i v3 = _mm512_loadu_si512((const void *)(s + i + 192));
      _mm512_stream_si512((__m512i *)(d + i + 0), v0);
      _mm512_stream_si512((__m512i *)(d + i + 64), v1);
      _mm512_stream_si512((__m512i *)(d + i + 128), v2);
      _mm512_stream_si512((__m512i *)(d + i + 192), v3);
    }
    for (; i + 64u <= bytes; i += 64u) {
      __m512i v = _mm512_loadu_si512((const void *)(s + i));
      _mm512_stream_si512((__m512i *)(d + i), v);
    }
    _mm_sfence();
  } else {
    for (; i + 256u <= bytes; i += 256u) {
      __m512i v0 = _mm512_loadu_si512((const void *)(s + i + 0));
      __m512i v1 = _mm512_loadu_si512((const void *)(s + i + 64));
      __m512i v2 = _mm512_loadu_si512((const void *)(s + i + 128));
      __m512i v3 = _mm512_loadu_si512((const void *)(s + i + 192));
      _mm512_storeu_si512((void *)(d + i + 0), v0);
      _mm512_storeu_si512((void *)(d + i + 64), v1);
      _mm512_storeu_si512((void *)(d + i + 128), v2);
      _mm512_storeu_si512((void *)(d + i + 192), v3);
    }
    for (; i + 64u <= bytes; i += 64u) {
      __m512i v = _mm512_loadu_si512((const void *)(s + i));
      _mm512_storeu_si512((void *)(d + i), v);
    }
  }
  for (; i + 8u <= bytes; i += 8u) {
    uint64_t v;
    __builtin_memcpy(&v, s + i, sizeof(v));
    __builtin_memcpy(d + i, &v, sizeof(v));
  }
  for (; i < bytes; i++)
    d[i] = s[i];
}

__attribute__((target("avx512f"))) static void
zero_bytes_avx512(void *dst, size_t bytes) {
  uint8_t *d = (uint8_t *)dst;
  __m512i z = _mm512_setzero_si512();
  size_t i = 0;
  if (bytes >= 65536u) {
    uintptr_t mis = (uintptr_t)d & 63u;
    if (mis) {
      size_t pre = 64u - mis;
      if (pre > bytes)
        pre = bytes;
      for (; i < pre; i++)
        d[i] = 0;
    }
    for (; i + 256u <= bytes; i += 256u) {
      _mm512_stream_si512((__m512i *)(d + i + 0), z);
      _mm512_stream_si512((__m512i *)(d + i + 64), z);
      _mm512_stream_si512((__m512i *)(d + i + 128), z);
      _mm512_stream_si512((__m512i *)(d + i + 192), z);
    }
    for (; i + 64u <= bytes; i += 64u)
      _mm512_stream_si512((__m512i *)(d + i), z);
    _mm_sfence();
  } else {
    for (; i + 256u <= bytes; i += 256u) {
      _mm512_storeu_si512((void *)(d + i + 0), z);
      _mm512_storeu_si512((void *)(d + i + 64), z);
      _mm512_storeu_si512((void *)(d + i + 128), z);
      _mm512_storeu_si512((void *)(d + i + 192), z);
    }
    for (; i + 64u <= bytes; i += 64u)
      _mm512_storeu_si512((void *)(d + i), z);
  }
  for (; i + 8u <= bytes; i += 8u) {
    uint64_t zv = 0;
    __builtin_memcpy(d + i, &zv, sizeof(zv));
  }
  for (; i < bytes; i++)
    d[i] = 0;
}

__attribute__((target("avx2"))) static void
copy_checkpoint_bytes_avx2(void *dst, const void *src, size_t bytes) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i = 0;
  if (bytes >= 65536u) {
    uintptr_t mis = (uintptr_t)d & 31u;
    if (mis) {
      size_t pre = 32u - mis;
      if (pre > bytes)
        pre = bytes;
      for (; i < pre; i++)
        d[i] = s[i];
    }
    for (; i + 128u <= bytes; i += 128u) {
      __m256i v0 = _mm256_loadu_si256((const __m256i *)(s + i + 0));
      __m256i v1 = _mm256_loadu_si256((const __m256i *)(s + i + 32));
      __m256i v2 = _mm256_loadu_si256((const __m256i *)(s + i + 64));
      __m256i v3 = _mm256_loadu_si256((const __m256i *)(s + i + 96));
      _mm256_stream_si256((__m256i *)(d + i + 0), v0);
      _mm256_stream_si256((__m256i *)(d + i + 32), v1);
      _mm256_stream_si256((__m256i *)(d + i + 64), v2);
      _mm256_stream_si256((__m256i *)(d + i + 96), v3);
    }
    for (; i + 32u <= bytes; i += 32u) {
      __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
      _mm256_stream_si256((__m256i *)(d + i), v);
    }
    _mm_sfence();
  } else {
    for (; i + 128u <= bytes; i += 128u) {
      __m256i v0 = _mm256_loadu_si256((const __m256i *)(s + i + 0));
      __m256i v1 = _mm256_loadu_si256((const __m256i *)(s + i + 32));
      __m256i v2 = _mm256_loadu_si256((const __m256i *)(s + i + 64));
      __m256i v3 = _mm256_loadu_si256((const __m256i *)(s + i + 96));
      _mm256_storeu_si256((__m256i *)(d + i + 0), v0);
      _mm256_storeu_si256((__m256i *)(d + i + 32), v1);
      _mm256_storeu_si256((__m256i *)(d + i + 64), v2);
      _mm256_storeu_si256((__m256i *)(d + i + 96), v3);
    }
    for (; i + 32u <= bytes; i += 32u) {
      __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
      _mm256_storeu_si256((__m256i *)(d + i), v);
    }
  }
  for (; i + 8u <= bytes; i += 8u) {
    uint64_t v;
    __builtin_memcpy(&v, s + i, sizeof(v));
    __builtin_memcpy(d + i, &v, sizeof(v));
  }
  for (; i < bytes; i++)
    d[i] = s[i];
}

__attribute__((target("avx2"))) static void
zero_bytes_avx2(void *dst, size_t bytes) {
  uint8_t *d = (uint8_t *)dst;
  __m256i z = _mm256_setzero_si256();
  size_t i = 0;
  if (bytes >= 65536u) {
    uintptr_t mis = (uintptr_t)d & 31u;
    if (mis) {
      size_t pre = 32u - mis;
      if (pre > bytes)
        pre = bytes;
      for (; i < pre; i++)
        d[i] = 0;
    }
    for (; i + 128u <= bytes; i += 128u) {
      _mm256_stream_si256((__m256i *)(d + i + 0), z);
      _mm256_stream_si256((__m256i *)(d + i + 32), z);
      _mm256_stream_si256((__m256i *)(d + i + 64), z);
      _mm256_stream_si256((__m256i *)(d + i + 96), z);
    }
    for (; i + 32u <= bytes; i += 32u)
      _mm256_stream_si256((__m256i *)(d + i), z);
    _mm_sfence();
  } else {
    for (; i + 128u <= bytes; i += 128u) {
      _mm256_storeu_si256((__m256i *)(d + i + 0), z);
      _mm256_storeu_si256((__m256i *)(d + i + 32), z);
      _mm256_storeu_si256((__m256i *)(d + i + 64), z);
      _mm256_storeu_si256((__m256i *)(d + i + 96), z);
    }
    for (; i + 32u <= bytes; i += 32u)
      _mm256_storeu_si256((__m256i *)(d + i), z);
  }
  for (; i + 8u <= bytes; i += 8u) {
    uint64_t zv = 0;
    __builtin_memcpy(d + i, &zv, sizeof(zv));
  }
  for (; i < bytes; i++)
    d[i] = 0;
}
#endif

AIAH_API void copy_bytes_single(void *dst, const void *src, size_t bytes) {
#ifdef AIAH_HOST_TEST
  memcpy(dst, src, bytes);
#else
  __asm__ volatile("" ::: "memory");
  if (use_avx512_vnni) {
    copy_checkpoint_bytes_avx512(dst, src, bytes);
  } else if (use_avx2) {
    copy_checkpoint_bytes_avx2(dst, src, bytes);
  } else {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
      uint64_t v;
      __builtin_memcpy(&v, s + i, sizeof(v));
      __builtin_memcpy(d + i, &v, sizeof(v));
    }
    for (; i < bytes; i++)
      d[i] = s[i];
  }
  __asm__ volatile("" ::: "memory");
#endif
}

AIAH_API void zero_bytes_single(void *dst, size_t bytes) {
#ifdef AIAH_HOST_TEST
  memset(dst, 0, bytes);
#else
  __asm__ volatile("" ::: "memory");
  if (use_avx512_vnni) {
    zero_bytes_avx512(dst, bytes);
  } else if (use_avx2) {
    zero_bytes_avx2(dst, bytes);
  } else {
    uint8_t *d = (uint8_t *)dst;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
      uint64_t zv = 0;
      __builtin_memcpy(d + i, &zv, sizeof(zv));
    }
    for (; i < bytes; i++)
      d[i] = 0;
  }
  __asm__ volatile("" ::: "memory");
#endif
}

#ifndef AIAH_HOST_TEST
// Micro-probe (< 2 us) distinguishing Intel server dual-512b FMA (Port 0 VNNI
// + Port 5 512b FMA in parallel: ratio ~1.0x) from single-512b FMA CPUs
// (Port 0 serialized: ratio ~2.0x). Only called on GenuineIntel + AVX512-VNNI.
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,fma"))) static int
probe_avx512_dual_fma(void) {
  __m512i u = _mm512_set1_epi8(1);
  __m512i w = _mm512_set1_epi8(2);
  __m512 fa = _mm512_set1_ps(1.0001f);
  __m512 fb = _mm512_set1_ps(0.9999f);
  uint64_t best_vnni = ~0ull;
  uint64_t best_both = ~0ull;
#define PROBE_RDTSC(out_u64)                                                   \
  do {                                                                         \
    uint32_t lo_, hi_;                                                         \
    __asm__ volatile("lfence\n\trdtsc" : "=a"(lo_), "=d"(hi_) : : "memory");   \
    (out_u64) = ((uint64_t)hi_ << 32) | (uint64_t)lo_;                         \
  } while (0)
  for (unsigned trial = 0; trial < 3u; trial++) {
    __m512i a0 = u, a1 = u, a2 = u, a3 = u, a4 = u, a5 = u;
    uint64_t t0, t1, t2, t3;
    PROBE_RDTSC(t0);
    for (unsigned i = 0; i < 64u; i++) {
      a0 = _mm512_dpbusd_epi32(a0, u, w);
      a1 = _mm512_dpbusd_epi32(a1, u, w);
      a2 = _mm512_dpbusd_epi32(a2, u, w);
      a3 = _mm512_dpbusd_epi32(a3, u, w);
      a4 = _mm512_dpbusd_epi32(a4, u, w);
      a5 = _mm512_dpbusd_epi32(a5, u, w);
      __asm__ volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4),
                       "+v"(a5));
    }
    PROBE_RDTSC(t1);
    uint64_t dt_v = t1 - t0;
    if (dt_v < best_vnni)
      best_vnni = dt_v;

    __m512 f0 = fa, f1 = fa, f2 = fa, f3 = fa, f4 = fa, f5 = fa;
    PROBE_RDTSC(t2);
    for (unsigned i = 0; i < 64u; i++) {
      a0 = _mm512_dpbusd_epi32(a0, u, w);
      f0 = _mm512_fmadd_ps(f0, fb, fa);
      a1 = _mm512_dpbusd_epi32(a1, u, w);
      f1 = _mm512_fmadd_ps(f1, fb, fa);
      a2 = _mm512_dpbusd_epi32(a2, u, w);
      f2 = _mm512_fmadd_ps(f2, fb, fa);
      a3 = _mm512_dpbusd_epi32(a3, u, w);
      f3 = _mm512_fmadd_ps(f3, fb, fa);
      a4 = _mm512_dpbusd_epi32(a4, u, w);
      f4 = _mm512_fmadd_ps(f4, fb, fa);
      a5 = _mm512_dpbusd_epi32(a5, u, w);
      f5 = _mm512_fmadd_ps(f5, fb, fa);
      __asm__ volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4),
                       "+v"(a5), "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3),
                       "+v"(f4), "+v"(f5));
    }
    PROBE_RDTSC(t3);
    uint64_t dt_b = t3 - t2;
    if (dt_b < best_both)
      best_both = dt_b;
  }
#undef PROBE_RDTSC
  return (best_vnni > 0ull && best_both * 10ull < best_vnni * 15ull) ? 1 : 0;
}
#endif

// CPUID & SIMD enablement (bare-metal x86_64 only).
AIAH_API int enable_simd(void) {
#ifdef AIAH_HOST_TEST
  use_avx2 = 0;
  use_fma = 0;
  use_f16c = 0;
  use_avx512_vnni = 0;
  use_avx512_dual_fma = 0;
  use_amx_int8 = 0;
  return 0;
#else
  unsigned a = 0, b, c, d;
  __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
  int is_intel = (b == 0x756e6547u && d == 0x49656e69u && c == 0x6c65746eu);
  (void)is_intel;
  a = 1;
  __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
  if ((c & ((1u << 26) | (1u << 28))) != ((1u << 26) | (1u << 28)))
    return 0;
  unsigned leaf1_c = c;
  a = 7;
  c = 0;
  __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
  if (!(b & (1u << 5)))
    return 0;
  int avx512f = (b & (1u << 16)) != 0;
  int avx512bw = (b & (1u << 30)) != 0;
  int avx512vl = (b & (1u << 31)) != 0;
  int avx512_vnni = (c & (1u << 11)) != 0;
  int amx_tile = (d & (1u << 24)) != 0;
  int amx_int8 = (d & (1u << 25)) != 0;
  int f16c = (leaf1_c & (1u << 29)) != 0;
  int fma = (leaf1_c & (1u << 12)) != 0;
  uintptr_t cr4;
  __asm__ volatile("mov %%cr4,%0" : "=r"(cr4));
  cr4 |= (uintptr_t)1 << 18;
  __asm__ volatile("mov %0,%%cr4" ::"r"(cr4) : "memory");
  __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
  if (avx512f && avx512bw && avx512vl && avx512_vnni && f16c && fma) {
    int amx_ok = 0;
    if (amx_tile && amx_int8) {
      unsigned xcr0_lo = 0x0Du, xb, xc = 0u, xd;
      __asm__ volatile("cpuid"
                       : "+a"(xcr0_lo), "=b"(xb), "+c"(xc), "=d"(xd));
      if ((xcr0_lo & 0x60000u) == 0x60000u)
        amx_ok = 1;
    }
    if (amx_ok) {
      __asm__ volatile("xsetbv" ::"a"(a | 0x600E7u), "d"(d), "c"(0) : "memory");
      use_amx_int8 = 1;
    } else {
      __asm__ volatile("xsetbv" ::"a"(a | 0xE7u), "d"(d), "c"(0) : "memory");
      use_amx_int8 = 0;
    }
    use_avx512_vnni = 1;
    // Keep strictly 0-ULP Q6_K summation order; B2 lane-reassociated FMA
    // introduces 1-3 ULP drift that can flip tokens over 250+ thinking steps.
    use_avx512_dual_fma = 0;
  } else {
    __asm__ volatile("xsetbv" ::"a"(a | 7u), "d"(d), "c"(0) : "memory");
    use_avx512_vnni = 0;
    use_avx512_dual_fma = 0;
    use_amx_int8 = 0;
  }
  use_fma = fma;
  use_f16c = f16c;
  return 1;
#endif
}
#else
extern void fault_tensor(Tensor t);
extern void copy_bytes_single(void *dst, const void *src, size_t bytes);
extern void zero_bytes_single(void *dst, size_t bytes);
extern int enable_simd(void);
#endif

// Generic 4-vCPU SMP work-queue dispatcher (shared across model families).
enum {
  APIC_BASE = 0xffe00000u,
  TRAMPOLINE_BASE = 0x7000u,
  MAX_WORKERS = 4
};

typedef void (*ApWorkFn)(void);
typedef void (*ApTidWorkFn)(unsigned tid);

typedef enum {
  AP_LIFECYCLE_STOPPED = 0,
  AP_LIFECYCLE_BOOTING,
  AP_LIFECYCLE_RUNNING,
  AP_LIFECYCLE_IDLE,
  AP_LIFECYCLE_HALTING,
} ApLifecycle;

// Isolate hot SMP atomics onto separate 64-byte cache lines to eliminate
// false sharing during work-stealing (__atomic_fetch_add on ap_next) and
// completion barriers (ap_done).
#if AIAH_DEF_MAIN
AIAH_API volatile unsigned ap_next __attribute__((aligned(64)));
AIAH_API volatile unsigned ap_done __attribute__((aligned(64)));
AIAH_API volatile unsigned ap_epoch __attribute__((aligned(64)));
AIAH_API volatile unsigned ap_bar_count __attribute__((aligned(64)));
AIAH_API volatile unsigned ap_bar_sense __attribute__((aligned(64)));
AIAH_API volatile unsigned ap_ready;
AIAH_API volatile ApLifecycle ap_lifecycle = AP_LIFECYCLE_STOPPED;
AIAH_API volatile ApWorkFn ap_work_fn;
AIAH_API volatile ApTidWorkFn ap_tid_work_fn;
AIAH_API unsigned ap_workers;

#ifndef AIAH_HOST_TEST
extern unsigned char ap_trampoline_start[], ap_trampoline_end[];
extern unsigned char ap_trampoline_gdtr[], ap_trampoline_pdpt[];
extern unsigned char ap_trampoline_far[], ap_trampoline_far64[],
    ap_trampoline_worker[];
extern unsigned char ap_trampoline_stack[], ap_trampoline_index[];
extern unsigned char ap_trampoline_pm[], ap_trampoline_lm[];
static unsigned char ap_stacks[MAX_WORKERS][131072]
    __attribute__((aligned(16)));

static volatile unsigned apic_reg(unsigned offset) {
  return *(volatile unsigned *)(uintptr_t)(APIC_BASE + offset);
}
static void apic_write(unsigned offset, unsigned value) {
  *(volatile unsigned *)(uintptr_t)(APIC_BASE + offset) = value;
  (void)apic_reg(0x20);
}
static void wait_icr(void) {
  unsigned n = 10000000;
  while ((apic_reg(0x300) & (1u << 12)) && --n)
    __asm__ volatile("pause");
}

static void ap_worker(unsigned tid) {
  (void)enable_simd();
  unsigned seen = 0;
  __atomic_add_fetch(&ap_ready, 1, __ATOMIC_RELEASE);
  for (;;) {
    unsigned current;
    unsigned idle_spins = 0u;
    for (;;) {
      ApLifecycle state = __atomic_load_n(&ap_lifecycle, __ATOMIC_ACQUIRE);
      if (state == AP_LIFECYCLE_HALTING) {
        for (;;)
          __asm__ volatile("hlt");
      }
      if (state == AP_LIFECYCLE_IDLE) {
        __asm__ volatile("outl %0,%w1" ::"a"(1u), "d"(0xf5));
        idle_spins = 0u;
        continue;
      }
      current = __atomic_load_n(&ap_epoch, __ATOMIC_ACQUIRE);
      if (current != seen)
        break;
      if (idle_spins < 4096u) {
        __asm__ volatile("pause");
        idle_spins++;
      } else {
        if ((idle_spins & 255u) == 0u) {
          __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u),
                           "Nd"((uint16_t)0xf5u)
                           : "memory");
        } else {
          __asm__ volatile("pause");
        }
        idle_spins = 4096u + ((idle_spins + 1u) & 255u);
      }
    }
    seen = current;
    ApTidWorkFn tfn = __atomic_load_n(&ap_tid_work_fn, __ATOMIC_ACQUIRE);
    if (tfn) {
      tfn(tid);
    } else {
      ApWorkFn fn = __atomic_load_n(&ap_work_fn, __ATOMIC_ACQUIRE);
      if (fn)
        fn();
    }
    __atomic_add_fetch(&ap_done, 1, __ATOMIC_RELEASE);
  }
}

static void stop_aps(void) {
  if (__atomic_load_n(&ap_lifecycle, __ATOMIC_ACQUIRE) == AP_LIFECYCLE_STOPPED)
    return;
  __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_HALTING, __ATOMIC_RELEASE);
  ap_workers = 0;
}

static void start_aps(unsigned requested) {
  if (requested < 2 || requested > MAX_WORKERS || !use_avx2)
    return;
  unsigned char *image = (unsigned char *)(uintptr_t)TRAMPOLINE_BASE;
  unsigned size = (unsigned)(ap_trampoline_end - ap_trampoline_start);
  for (unsigned i = 0; i < size; i++)
    image[i] = ap_trampoline_start[i];
  *(unsigned *)(image + (ap_trampoline_gdtr - ap_trampoline_start) + 2) =
      TRAMPOLINE_BASE + (unsigned)(ap_trampoline_gdtr - ap_trampoline_start) -
      32u;
  extern unsigned char pml4[];
  *(unsigned *)(image + (ap_trampoline_pdpt - ap_trampoline_start)) =
      (unsigned)(uintptr_t)pml4;
  *(unsigned *)(image + (ap_trampoline_far - ap_trampoline_start)) =
      TRAMPOLINE_BASE + (unsigned)(ap_trampoline_pm - ap_trampoline_start);
  *(unsigned *)(image + (ap_trampoline_far64 - ap_trampoline_start)) =
      TRAMPOLINE_BASE + (unsigned)(ap_trampoline_lm - ap_trampoline_start);
  *(unsigned *)(image + (ap_trampoline_worker - ap_trampoline_start)) =
      (unsigned)(uintptr_t)ap_worker;
  *(unsigned *)(image + (ap_trampoline_index - ap_trampoline_start)) = 0;
  *(unsigned *)(image + (ap_trampoline_stack - ap_trampoline_start)) =
      (unsigned)(uintptr_t)ap_stacks;
  __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_BOOTING, __ATOMIC_RELEASE);
  apic_write(0xf0, apic_reg(0xf0) | 0x100u | 0xffu);
  apic_write(0x310, 0);
  apic_write(0x300, 0x000c4500u);
  wait_icr();
  apic_write(0x300, 0x000c8500u);
  wait_icr();
  for (unsigned attempt = 0; attempt < 2; attempt++) {
    if (ap_ready >= requested - 1)
      break;
    apic_write(0x310, 0);
    apic_write(0x300, 0x000c0607u);
    wait_icr();
    for (volatile unsigned d = 0; d < 1000000; d++) {
      if (ap_ready >= requested - 1)
        break;
      __asm__ volatile("pause");
    }
  }
  unsigned spins = 100000000;
  while (ap_ready < requested - 1 && --spins)
    __asm__ volatile("pause");
  if (ap_ready == requested - 1) {
    ap_workers = ap_ready;
    __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_RUNNING, __ATOMIC_RELEASE);
  } else {
    stop_aps();
  }
  if (ap_workers) {
    print("SMP workers ready: ");
    number(ap_workers + 1);
    put('\n');
  } else {
    print("SMP unavailable; using one CPU\n");
  }
  if (use_avx512_vnni)
    print("ISA: avx512-vnni\n");
  else if (use_avx2 && use_f16c)
    print("ISA: avx2-f16c\n");
  else if (use_avx2)
    print("ISA: avx2\n");
  else
    print("ISA: ssse3\n");
}
#else
static inline void stop_aps(void) {}
static inline void start_aps(unsigned requested) { (void)requested; }
#endif

AIAH_API void run_parallel(ApWorkFn fn) {
  if (!ap_workers) {
    ap_next = 0;
    fn();
    return;
  }
  __atomic_store_n(&ap_tid_work_fn, (ApTidWorkFn)0, __ATOMIC_RELAXED);
  __atomic_store_n(&ap_work_fn, fn, __ATOMIC_RELEASE);
  __atomic_store_n(&ap_next, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&ap_done, 0, __ATOMIC_RELAXED);
  __atomic_add_fetch(&ap_epoch, 1, __ATOMIC_RELEASE);
  fn();
  while (__atomic_load_n(&ap_done, __ATOMIC_ACQUIRE) < ap_workers) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  __atomic_store_n(&ap_work_fn, (ApWorkFn)0, __ATOMIC_RELEASE);
}

AIAH_API void run_parallel_tid(ApTidWorkFn fn) {
  if (!ap_workers) {
    ap_next = 0;
    fn(0u);
    return;
  }
  __atomic_store_n(&ap_work_fn, (ApWorkFn)0, __ATOMIC_RELAXED);
  __atomic_store_n(&ap_tid_work_fn, fn, __ATOMIC_RELEASE);
  __atomic_store_n(&ap_next, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&ap_done, 0, __ATOMIC_RELAXED);
  __atomic_add_fetch(&ap_epoch, 1, __ATOMIC_RELEASE);
  fn(0u);
  while (__atomic_load_n(&ap_done, __ATOMIC_ACQUIRE) < ap_workers) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  __atomic_store_n(&ap_tid_work_fn, (ApTidWorkFn)0, __ATOMIC_RELEASE);
}
#else
extern volatile unsigned ap_next;
extern volatile unsigned ap_done;
extern volatile unsigned ap_epoch;
extern volatile unsigned ap_bar_count;
extern volatile unsigned ap_bar_sense;
extern volatile unsigned ap_ready;
extern volatile ApLifecycle ap_lifecycle;
extern volatile ApWorkFn ap_work_fn;
extern volatile ApTidWorkFn ap_tid_work_fn;
extern unsigned ap_workers;
extern void run_parallel(ApWorkFn fn);
extern void run_parallel_tid(ApTidWorkFn fn);
#endif

// Sense-reversing cache-line barrier for persistent single-epoch workers:
// resets ap_next on the last arriving thread right before releasing all vCPUs.
static inline int smp_barrier_reset(unsigned *local_sense) {
  if (!ap_workers) {
    ap_next = 0u;
    return 1;
  }
  unsigned target = ap_workers + 1u;
  unsigned next_sense = *local_sense ^ 1u;
  *local_sense = next_sense;
  if (__atomic_add_fetch(&ap_bar_count, 1u, __ATOMIC_ACQ_REL) == target) {
    __atomic_store_n(&ap_next, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ap_bar_count, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ap_bar_sense, next_sense, __ATOMIC_RELEASE);
    return 1;
  }
  while (__atomic_load_n(&ap_bar_sense, __ATOMIC_ACQUIRE) != next_sense) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  return 0;
}

#if AIAH_DEF_MAIN
static uint8_t *par_mem_dst;
static const uint8_t *par_mem_src;
static size_t par_mem_bytes;

static void par_copy_worker(void) {
  const size_t chunk = 262144u; // 256 KiB stripes across all vCPUs
  size_t total = par_mem_bytes;
  uint8_t *dst = par_mem_dst;
  const uint8_t *src = par_mem_src;
  for (;;) {
    unsigned idx = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    size_t off = (size_t)idx * chunk;
    if (off >= total)
      break;
    size_t n = total - off;
    if (n > chunk)
      n = chunk;
    copy_bytes_single(dst + off, src + off, n);
  }
}

static void par_zero_worker(void) {
  const size_t chunk = 262144u;
  size_t total = par_mem_bytes;
  uint8_t *dst = par_mem_dst;
  for (;;) {
    unsigned idx = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    size_t off = (size_t)idx * chunk;
    if (off >= total)
      break;
    size_t n = total - off;
    if (n > chunk)
      n = chunk;
    zero_bytes_single(dst + off, n);
  }
}

AIAH_API void copy_checkpoint_bytes(void *dst, const void *src, size_t bytes) {
  if (!ap_workers || bytes < 524288u) {
    copy_bytes_single(dst, src, bytes);
    return;
  }
  par_mem_dst = (uint8_t *)dst;
  par_mem_src = (const uint8_t *)src;
  par_mem_bytes = bytes;
  run_parallel(par_copy_worker);
}

AIAH_API void zero_checkpoint_bytes(void *dst, size_t bytes) {
  if (!ap_workers || bytes < 524288u) {
    zero_bytes_single(dst, bytes);
    return;
  }
  par_mem_dst = (uint8_t *)dst;
  par_mem_bytes = bytes;
  run_parallel(par_zero_worker);
}
#else
extern void copy_checkpoint_bytes(void *dst, const void *src, size_t bytes);
extern void zero_checkpoint_bytes(void *dst, size_t bytes);
#endif

#define SAMPLER_STREAM_PROGRESS_OFFSET 192u
#define SAMPLER_STREAM_MAGIC 0x5354524du
#define SAMPLER_STREAM_YIELD_PORT 0xf6u

typedef struct {
  uint32_t magic;
  uint32_t state;
  uint64_t verified_end;
  uint64_t total_bytes;
  uint64_t wait_cycles;
} StreamProgressState;

static inline int stream_weights_is_active(void) {
#if !defined(AIAH_HOST_TEST) && defined(SAMPLER_SYNC_BASE)
  const volatile StreamProgressState *s =
      (const volatile StreamProgressState *)(uintptr_t)(SAMPLER_SYNC_BASE +
                                                        SAMPLER_STREAM_PROGRESS_OFFSET);
  if (__builtin_expect(
          __atomic_load_n(&s->magic, __ATOMIC_RELAXED) != SAMPLER_STREAM_MAGIC,
          1)) {
    return 0;
  }
  uint32_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
  return st == 1u || st == 3u;
#else
  return 0;
#endif
}

static inline int stream_weights_wait(uint64_t required_end_off) {
#if !defined(AIAH_HOST_TEST) && defined(SAMPLER_SYNC_BASE)
  if (__builtin_expect(!stream_weights_is_active(), 1)) {
    return 0;
  }
  volatile StreamProgressState *s =
      (volatile StreamProgressState *)(uintptr_t)(SAMPLER_SYNC_BASE +
                                                  SAMPLER_STREAM_PROGRESS_OFFSET);
  uint64_t t0 = 0ull;
  int waited = 0;
  for (;;) {
    uint32_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
    if (st == 2u || st == 0u) {
      if (waited) {
        __atomic_fetch_add(&s->wait_cycles, aiah_rdtsc() - t0,
                           __ATOMIC_RELAXED);
      }
      return 0;
    }
    if (st == 3u) {
      if (waited) {
        __atomic_fetch_add(&s->wait_cycles, aiah_rdtsc() - t0,
                           __ATOMIC_RELAXED);
      }
      fail();
    }
    uint64_t vend = __atomic_load_n(&s->verified_end, __ATOMIC_ACQUIRE);
    if (vend >= required_end_off) {
      if (waited) {
        __atomic_fetch_add(&s->wait_cycles, aiah_rdtsc() - t0,
                           __ATOMIC_RELAXED);
      }
      return 0;
    }
    if (!waited) {
      t0 = aiah_rdtsc();
      waited = 1;
    }
    __asm__ volatile("outb %0,%w1" ::"a"((uint8_t)0),
                     "d"((uint16_t)SAMPLER_STREAM_YIELD_PORT));
  }
#else
  (void)required_end_off;
  return 0;
#endif
}

#endif
