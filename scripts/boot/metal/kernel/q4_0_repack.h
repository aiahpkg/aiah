#ifndef AIAH_METAL_KERNEL_Q4_0_REPACK_H
#define AIAH_METAL_KERNEL_Q4_0_REPACK_H

#include <stddef.h>
#include <stdint.h>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(AIAH_MODEL_FAMILY) &&  \
    (defined(__GNUC__) || defined(__clang__))
#define AIAH_Q4_0_REPACK_HAVE_X86_AVX2 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define AIAH_Q4_0_REPACK_HAVE_X86_AVX2 0
#endif

enum {
  AIAH_Q4_0_BLK_ELEMS = 32,
  AIAH_Q4_0_BLK_BYTES = 18,
  AIAH_Q4_0_4X8_ROWS = 4,
  AIAH_Q4_0_4X8_BLK_BYTES = 72,
  AIAH_GGML_TYPE_Q4_0_4X8 = 129
};

// Zero-bloat 4-row x 8-byte interleaved Q4_0 block tile (exact 72 B = 4 x 18 B).
// Packed sequentially for bi = 0 .. nb-1 per 4-row group rg = 0 .. rows/4 - 1,
// collapsing 4 strided weight pointers into 1 linear hardware-prefetch stream
// and enabling single-load 4-row AVX-512 VNNI / AVX2 nibble dots with 0% DRAM
// overhead and strict 0-ULP bit-exact parity vs standard GGML Q4_0:
//   - d[4]:       8 B -> 1x 64-bit load + vcvtph2ps (rows 0..3 fp16 scales)
//   - qs[0..31]:  [r0[0..7], r1[0..7], r2[0..7], r3[0..7]]   (low: 0..7,  hi: 16..23)
//   - qs[32..63]: [r0[8..15], r1[8..15], r2[8..15], r3[8..15]] (low: 8..15, hi: 24..31)
typedef struct {
  uint16_t d[4];
  uint8_t qs[64];
} Q4_0_4x8Blk;

_Static_assert(sizeof(Q4_0_4x8Blk) == 72,
               "Q4_0_4x8Blk must be exact 72 B (0% DRAM overhead)");
_Static_assert(offsetof(Q4_0_4x8Blk, d) == 0, "Q4_0_4x8Blk.d offset");
_Static_assert(offsetof(Q4_0_4x8Blk, qs) == 8, "Q4_0_4x8Blk.qs offset");

static inline void q4_0_repack_4rows_blocks_scalar(
    const uint8_t *__restrict__ s0, const uint8_t *__restrict__ s1,
    const uint8_t *__restrict__ s2, const uint8_t *__restrict__ s3,
    unsigned nb, uint8_t *__restrict__ dst) {
  for (unsigned bi = 0u; bi < nb; bi++) {
    uint16_t d[4];
    uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
    __builtin_memcpy(&d[0], s0, 2u);
    __builtin_memcpy(&d[1], s1, 2u);
    __builtin_memcpy(&d[2], s2, 2u);
    __builtin_memcpy(&d[3], s3, 2u);
    __builtin_memcpy(&a0, s0 + 2u, 8u);
    __builtin_memcpy(&a1, s1 + 2u, 8u);
    __builtin_memcpy(&a2, s2 + 2u, 8u);
    __builtin_memcpy(&a3, s3 + 2u, 8u);
    __builtin_memcpy(&b0, s0 + 10u, 8u);
    __builtin_memcpy(&b1, s1 + 10u, 8u);
    __builtin_memcpy(&b2, s2 + 10u, 8u);
    __builtin_memcpy(&b3, s3 + 10u, 8u);
    __builtin_memcpy(dst + 0u, d, 8u);
    __builtin_memcpy(dst + 8u, &a0, 8u);
    __builtin_memcpy(dst + 16u, &a1, 8u);
    __builtin_memcpy(dst + 24u, &a2, 8u);
    __builtin_memcpy(dst + 32u, &a3, 8u);
    __builtin_memcpy(dst + 40u, &b0, 8u);
    __builtin_memcpy(dst + 48u, &b1, 8u);
    __builtin_memcpy(dst + 56u, &b2, 8u);
    __builtin_memcpy(dst + 64u, &b3, 8u);
    s0 += 18u;
    s1 += 18u;
    s2 += 18u;
    s3 += 18u;
    dst += 72u;
  }
}

#if AIAH_Q4_0_REPACK_HAVE_X86_AVX2
static inline int q4_0_repack_has_avx2(void) {
  static int cached = -1;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v >= 0)
    return v;
  int ok = 0;
  unsigned eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
  if (__get_cpuid_max(0u, 0) >= 7u && __get_cpuid(1u, &eax, &ebx, &ecx, &edx)) {
    unsigned osxsave_avx = (1u << 27) | (1u << 28);
    if ((ecx & osxsave_avx) == osxsave_avx) {
      unsigned xlo = 0u, xhi = 0u;
      __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
      if ((xlo & 0x6u) == 0x6u &&
          __get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) {
        ok = (ebx & (1u << 5)) != 0u;
      }
    }
  }
  __atomic_store_n(&cached, ok, __ATOMIC_RELAXED);
  return ok;
}

static inline __attribute__((always_inline, target("avx2"))) __m256i
q4_0_repack_pair128_avx2(__m128i lo, __m128i hi) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __attribute__((always_inline, target("avx2"))) __m128i
q4_0_repack_load_d4_avx2(const uint8_t *s0, const uint8_t *s1,
                         const uint8_t *s2, const uint8_t *s3) {
  uint16_t d0, d1, d2, d3;
  __builtin_memcpy(&d0, s0, 2u);
  __builtin_memcpy(&d1, s1, 2u);
  __builtin_memcpy(&d2, s2, 2u);
  __builtin_memcpy(&d3, s3, 2u);
  uint64_t packed = (uint64_t)d0 | ((uint64_t)d1 << 16) |
                    ((uint64_t)d2 << 32) | ((uint64_t)d3 << 48);
  return _mm_cvtsi64_si128((long long)packed);
}

// Assembles 4 consecutive Q4_0_4x8 blocks (288 B = 9 x 32 B) from 4 raw Q4_0
// rows directly into 9 YMM vectors in registers (0 STLF stalls).
#define Q4_0_REPACK_ASSEMBLE_4BLKS_AVX2(s0_, s1_, s2_, s3_, y0_, y1_, y2_,    \
                                        y3_, y4_, y5_, y6_, y7_, y8_)          \
  do {                                                                         \
    __m128i vd0_ = q4_0_repack_load_d4_avx2((s0_), (s1_), (s2_), (s3_));       \
    __m128i q0_ = _mm_loadu_si128((const __m128i *)((s0_) + 2u));              \
    __m128i q1_ = _mm_loadu_si128((const __m128i *)((s1_) + 2u));              \
    __m128i q2_ = _mm_loadu_si128((const __m128i *)((s2_) + 2u));              \
    __m128i q3_ = _mm_loadu_si128((const __m128i *)((s3_) + 2u));              \
    __m128i a0_01_ = _mm_unpacklo_epi64(q0_, q1_);                             \
    __m128i a0_23_ = _mm_unpacklo_epi64(q2_, q3_);                             \
    __m128i b0_01_ = _mm_unpackhi_epi64(q0_, q1_);                             \
    __m128i b0_23_ = _mm_unpackhi_epi64(q2_, q3_);                             \
    (y0_) = q4_0_repack_pair128_avx2(_mm_unpacklo_epi64(vd0_, a0_01_),         \
                                     _mm_alignr_epi8(a0_23_, a0_01_, 8));      \
    (y1_) = q4_0_repack_pair128_avx2(_mm_alignr_epi8(b0_01_, a0_23_, 8),       \
                                     _mm_alignr_epi8(b0_23_, b0_01_, 8));      \
    __m128i vd1_ = q4_0_repack_load_d4_avx2((s0_) + 18u, (s1_) + 18u,          \
                                            (s2_) + 18u, (s3_) + 18u);         \
    q0_ = _mm_loadu_si128((const __m128i *)((s0_) + 20u));                     \
    q1_ = _mm_loadu_si128((const __m128i *)((s1_) + 20u));                     \
    q2_ = _mm_loadu_si128((const __m128i *)((s2_) + 20u));                     \
    q3_ = _mm_loadu_si128((const __m128i *)((s3_) + 20u));                     \
    __m128i a1_01_ = _mm_unpacklo_epi64(q0_, q1_);                             \
    __m128i a1_23_ = _mm_unpacklo_epi64(q2_, q3_);                             \
    __m128i b1_01_ = _mm_unpackhi_epi64(q0_, q1_);                             \
    __m128i b1_23_ = _mm_unpackhi_epi64(q2_, q3_);                             \
    (y2_) = q4_0_repack_pair128_avx2(_mm_alignr_epi8(vd1_, b0_23_, 8),         \
                                     a1_01_);                                  \
    (y3_) = q4_0_repack_pair128_avx2(a1_23_, b1_01_);                          \
    __m128i vd2_ = q4_0_repack_load_d4_avx2((s0_) + 36u, (s1_) + 36u,          \
                                            (s2_) + 36u, (s3_) + 36u);         \
    q0_ = _mm_loadu_si128((const __m128i *)((s0_) + 38u));                     \
    q1_ = _mm_loadu_si128((const __m128i *)((s1_) + 38u));                     \
    q2_ = _mm_loadu_si128((const __m128i *)((s2_) + 38u));                     \
    q3_ = _mm_loadu_si128((const __m128i *)((s3_) + 38u));                     \
    __m128i a2_01_ = _mm_unpacklo_epi64(q0_, q1_);                             \
    __m128i a2_23_ = _mm_unpacklo_epi64(q2_, q3_);                             \
    __m128i b2_01_ = _mm_unpackhi_epi64(q0_, q1_);                             \
    __m128i b2_23_ = _mm_unpackhi_epi64(q2_, q3_);                             \
    (y4_) = q4_0_repack_pair128_avx2(b1_23_, _mm_unpacklo_epi64(vd2_, a2_01_));\
    (y5_) = q4_0_repack_pair128_avx2(_mm_alignr_epi8(a2_23_, a2_01_, 8),       \
                                     _mm_alignr_epi8(b2_01_, a2_23_, 8));      \
    __m128i vd3_ = q4_0_repack_load_d4_avx2((s0_) + 54u, (s1_) + 54u,          \
                                            (s2_) + 54u, (s3_) + 54u);         \
    q0_ = _mm_loadu_si128((const __m128i *)((s0_) + 56u));                     \
    q1_ = _mm_loadu_si128((const __m128i *)((s1_) + 56u));                     \
    q2_ = _mm_loadu_si128((const __m128i *)((s2_) + 56u));                     \
    q3_ = _mm_loadu_si128((const __m128i *)((s3_) + 56u));                     \
    __m128i a3_01_ = _mm_unpacklo_epi64(q0_, q1_);                             \
    __m128i a3_23_ = _mm_unpacklo_epi64(q2_, q3_);                             \
    __m128i b3_01_ = _mm_unpackhi_epi64(q0_, q1_);                             \
    __m128i b3_23_ = _mm_unpackhi_epi64(q2_, q3_);                             \
    (y6_) = q4_0_repack_pair128_avx2(_mm_alignr_epi8(b2_23_, b2_01_, 8),       \
                                     _mm_alignr_epi8(vd3_, b2_23_, 8));        \
    (y7_) = q4_0_repack_pair128_avx2(a3_01_, a3_23_);                          \
    (y8_) = q4_0_repack_pair128_avx2(b3_01_, b3_23_);                          \
  } while (0)

// Vectorized 4-block (288 B = 9 x 32 B) temporal AVX2 repacker using regular
// _mm256_storeu_si256 (0 sfence, 0 partial-line WC flushes; optimal for
// in-place L1-hot repacks and small tiles).
static __attribute__((noinline, target("avx2"))) void
q4_0_repack_4rows_to_4x8_avx2(const uint8_t *__restrict__ src_base,
                              size_t row_bytes, unsigned width,
                              uint8_t *__restrict__ dst_4x8) {
  unsigned nb = width / 32u;
  const uint8_t *__restrict__ s0 = src_base;
  const uint8_t *__restrict__ s1 = s0 + row_bytes;
  const uint8_t *__restrict__ s2 = s1 + row_bytes;
  const uint8_t *__restrict__ s3 = s2 + row_bytes;
  uint8_t *__restrict__ dst = dst_4x8;
  unsigned bi = 0u;

  for (; bi + 4u <= nb; bi += 4u) {
    if (bi + 12u < nb) {
      __builtin_prefetch(s0 + 216u, 0, 0);
      __builtin_prefetch(s1 + 216u, 0, 0);
      __builtin_prefetch(s2 + 216u, 0, 0);
      __builtin_prefetch(s3 + 216u, 0, 0);
    }
    __m256i y0, y1, y2, y3, y4, y5, y6, y7, y8;
    Q4_0_REPACK_ASSEMBLE_4BLKS_AVX2(s0, s1, s2, s3, y0, y1, y2, y3, y4, y5, y6,
                                    y7, y8);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 0u), y0);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 32u), y1);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 64u), y2);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 96u), y3);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 128u), y4);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 160u), y5);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 192u), y6);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 224u), y7);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 256u), y8);
    s0 += 72u;
    s1 += 72u;
    s2 += 72u;
    s3 += 72u;
    dst += 288u;
  }

  if (bi < nb) {
    q4_0_repack_4rows_blocks_scalar(s0, s1, s2, s3, nb - bi, dst);
  }
}

// Vectorized 8-block (576 B = 9 x 64 B exact full cache lines) non-temporal
// AVX2 repacker for optional opt-in cold out-of-place buffers.
static __attribute__((noinline, unused, target("avx2"))) void
q4_0_repack_4rows_to_4x8_nt_avx2(const uint8_t *__restrict__ src_base,
                                 size_t row_bytes, unsigned width,
                                 uint8_t *__restrict__ dst_4x8) {
  unsigned nb = width / 32u;
  const uint8_t *__restrict__ s0 = src_base;
  const uint8_t *__restrict__ s1 = s0 + row_bytes;
  const uint8_t *__restrict__ s2 = s1 + row_bytes;
  const uint8_t *__restrict__ s3 = s2 + row_bytes;
  uint8_t *__restrict__ dst = dst_4x8;
  unsigned bi = 0u;

  // Since 72 == 8 (mod 64), any 8-byte aligned dst reaches exact 64-byte
  // cache-line alignment in at most 7 scalar head blocks. Only emit NT stores
  // when at least one full 576 B (9 x 64 B) stripe fits, guaranteeing zero
  // shared cache lines between temporal head/tail stores and NT stripes.
  int can_stream = 0;
  if (((uintptr_t)dst & 7u) == 0u) {
    unsigned rem64 = (unsigned)((uintptr_t)dst & 63u);
    unsigned head = rem64 ? ((64u - rem64) >> 3) : 0u;
    if (head + 8u <= nb) {
      if (head > 0u) {
        q4_0_repack_4rows_blocks_scalar(s0, s1, s2, s3, head, dst);
        s0 += (size_t)head * 18u;
        s1 += (size_t)head * 18u;
        s2 += (size_t)head * 18u;
        s3 += (size_t)head * 18u;
        dst += (size_t)head * 72u;
        bi += head;
      }
      can_stream = 1;
    }
  }

  if (can_stream) {
    for (; bi + 8u <= nb; bi += 8u) {
      if (bi + 16u < nb) {
        __builtin_prefetch(s0 + 288u, 0, 0);
        __builtin_prefetch(s1 + 288u, 0, 0);
        __builtin_prefetch(s2 + 288u, 0, 0);
        __builtin_prefetch(s3 + 288u, 0, 0);
      }
      __m256i y0, y1, y2, y3, y4, y5, y6, y7, y8;
      Q4_0_REPACK_ASSEMBLE_4BLKS_AVX2(s0, s1, s2, s3, y0, y1, y2, y3, y4, y5,
                                      y6, y7, y8);
      _mm256_stream_si256((__m256i *)(void *)(dst + 0u), y0);
      _mm256_stream_si256((__m256i *)(void *)(dst + 32u), y1);
      _mm256_stream_si256((__m256i *)(void *)(dst + 64u), y2);
      _mm256_stream_si256((__m256i *)(void *)(dst + 96u), y3);
      _mm256_stream_si256((__m256i *)(void *)(dst + 128u), y4);
      _mm256_stream_si256((__m256i *)(void *)(dst + 160u), y5);
      _mm256_stream_si256((__m256i *)(void *)(dst + 192u), y6);
      _mm256_stream_si256((__m256i *)(void *)(dst + 224u), y7);
      _mm256_stream_si256((__m256i *)(void *)(dst + 256u), y8);
      Q4_0_REPACK_ASSEMBLE_4BLKS_AVX2(s0 + 72u, s1 + 72u, s2 + 72u, s3 + 72u,
                                      y0, y1, y2, y3, y4, y5, y6, y7, y8);
      _mm256_stream_si256((__m256i *)(void *)(dst + 288u), y0);
      _mm256_stream_si256((__m256i *)(void *)(dst + 320u), y1);
      _mm256_stream_si256((__m256i *)(void *)(dst + 352u), y2);
      _mm256_stream_si256((__m256i *)(void *)(dst + 384u), y3);
      _mm256_stream_si256((__m256i *)(void *)(dst + 416u), y4);
      _mm256_stream_si256((__m256i *)(void *)(dst + 448u), y5);
      _mm256_stream_si256((__m256i *)(void *)(dst + 480u), y6);
      _mm256_stream_si256((__m256i *)(void *)(dst + 512u), y7);
      _mm256_stream_si256((__m256i *)(void *)(dst + 544u), y8);
      s0 += 144u;
      s1 += 144u;
      s2 += 144u;
      s3 += 144u;
      dst += 576u;
    }
  }

  for (; bi + 4u <= nb; bi += 4u) {
    __m256i y0, y1, y2, y3, y4, y5, y6, y7, y8;
    Q4_0_REPACK_ASSEMBLE_4BLKS_AVX2(s0, s1, s2, s3, y0, y1, y2, y3, y4, y5, y6,
                                    y7, y8);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 0u), y0);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 32u), y1);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 64u), y2);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 96u), y3);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 128u), y4);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 160u), y5);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 192u), y6);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 224u), y7);
    _mm256_storeu_si256((__m256i *)(void *)(dst + 256u), y8);
    s0 += 72u;
    s1 += 72u;
    s2 += 72u;
    s3 += 72u;
    dst += 288u;
  }

  if (bi < nb) {
    q4_0_repack_4rows_blocks_scalar(s0, s1, s2, s3, nb - bi, dst);
  }
}
#undef Q4_0_REPACK_ASSEMBLE_4BLKS_AVX2
#endif

// Issue a single store fence after one or more nofence NT matrix repacks.
static inline void q4_0_repack_fence(void) {
#if AIAH_Q4_0_REPACK_HAVE_X86_AVX2
  if (q4_0_repack_has_avx2()) {
    _mm_sfence();
  }
#endif
}

// Repack 4 consecutive raw Q4_0 rows (src_base + rr * row_bytes, rr = 0..3)
// into nb = width / 32 contiguous Q4_0_4x8Blk blocks at dst_4x8 using temporal
// AVX2 stores (0 sfence, cache-friendly for in-place and small tiles).
static inline void q4_0_repack_4rows_to_4x8(const uint8_t *__restrict__ src_base,
                                            size_t row_bytes, unsigned width,
                                            uint8_t *__restrict__ dst_4x8) {
#if AIAH_Q4_0_REPACK_HAVE_X86_AVX2
  if (width >= 128u && q4_0_repack_has_avx2()) {
    q4_0_repack_4rows_to_4x8_avx2(src_base, row_bytes, width, dst_4x8);
    return;
  }
#endif
  unsigned nb = width / 32u;
  const uint8_t *__restrict__ s0 = src_base;
  const uint8_t *__restrict__ s1 = s0 + row_bytes;
  const uint8_t *__restrict__ s2 = s1 + row_bytes;
  const uint8_t *__restrict__ s3 = s2 + row_bytes;
  q4_0_repack_4rows_blocks_scalar(s0, s1, s2, s3, nb, dst_4x8);
}

// Out-of-place 4-row repacker using 64 B-aligned 576 B NT stripes without
// per-tile sfence; caller must invoke q4_0_repack_fence() before reading dst.
static inline void
q4_0_repack_4rows_to_4x8_nt_nofence(const uint8_t *__restrict__ src_base,
                                    size_t row_bytes, unsigned width,
                                    uint8_t *__restrict__ dst_4x8) {
#if AIAH_Q4_0_REPACK_HAVE_X86_AVX2
  if (width >= 256u && q4_0_repack_has_avx2()) {
    q4_0_repack_4rows_to_4x8_nt_avx2(src_base, row_bytes, width, dst_4x8);
    return;
  }
#endif
  q4_0_repack_4rows_to_4x8(src_base, row_bytes, width, dst_4x8);
}

// Inverse of q4_0_repack_4rows_to_4x8: unpack nb contiguous Q4_0_4x8Blk
// blocks back into 4 consecutive raw Q4_0 rows (100% bit-exact lossless).
static inline void q4_0_unpack_4x8_to_4rows(const uint8_t *src_4x8,
                                            unsigned width, uint8_t *dst_base,
                                            size_t row_bytes) {
  unsigned nb = width / 32u;
  for (unsigned bi = 0u; bi < nb; bi++) {
    Q4_0_4x8Blk blk;
    __builtin_memcpy(&blk, src_4x8 + (size_t)bi * sizeof(Q4_0_4x8Blk),
                     sizeof(Q4_0_4x8Blk));
    size_t boff = (size_t)bi * 18u;
    for (unsigned rr = 0u; rr < 4u; rr++) {
      uint8_t *dst = dst_base + (size_t)rr * row_bytes + boff;
      __builtin_memcpy(dst + 0u, &blk.d[rr], 2u);
      __builtin_memcpy(dst + 2u, blk.qs + (size_t)rr * 8u, 8u);
      __builtin_memcpy(dst + 10u, blk.qs + 32u + (size_t)rr * 8u, 8u);
    }
  }
}

// Repack an entire Q4_0 matrix (rows % 4 == 0, width % 32 == 0) into
// Q4_0_4X8. Defaults to regular temporal AVX2 `_mm256_storeu_si256` stores to
// avoid L3 cache eviction and WC-buffer stalls on newly zero-faulted anonymous
// pages (define AIAH_Q4_0_REPACK_USE_NT=1 to opt into non-temporal stores).
static inline int q4_0_repack_matrix_to_4x8_nofence(const uint8_t *src,
                                                    unsigned rows,
                                                    unsigned width,
                                                    uint8_t *dst) {
  if ((rows & 3u) != 0u || (width & 31u) != 0u)
    return -1;
  size_t row_bytes = ((size_t)width / 32u) * 18u;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
#if defined(AIAH_Q4_0_REPACK_USE_NT) && AIAH_Q4_0_REPACK_USE_NT
    q4_0_repack_4rows_to_4x8_nt_nofence(src + (size_t)r * row_bytes, row_bytes,
                                        width,
                                        dst + (size_t)(r / 4u) * tile_bytes);
#else
    q4_0_repack_4rows_to_4x8(src + (size_t)r * row_bytes, row_bytes, width,
                             dst + (size_t)(r / 4u) * tile_bytes);
#endif
  }
  return 0;
}

// Repack an entire Q4_0 matrix (rows % 4 == 0, width % 32 == 0) into
// Q4_0_4X8 with identical byte length (0% DRAM overhead).
static inline int q4_0_repack_matrix_to_4x8(const uint8_t *src, unsigned rows,
                                            unsigned width, uint8_t *dst) {
  int rc = q4_0_repack_matrix_to_4x8_nofence(src, rows, width, dst);
#if defined(AIAH_Q4_0_REPACK_USE_NT) && AIAH_Q4_0_REPACK_USE_NT
  if (rc == 0) {
    q4_0_repack_fence();
  }
#endif
  return rc;
}

// Repack an entire Q4_0 matrix in-place (0 extra RAM beyond a 4-row L1d-hot
// tile_scratch of size 4 * (width / 32) * 18 bytes).
static inline int q4_0_repack_matrix_to_4x8_inplace(uint8_t *mat, unsigned rows,
                                                    unsigned width,
                                                    uint8_t *tile_scratch) {
  if ((rows & 3u) != 0u || (width & 31u) != 0u || tile_scratch == NULL)
    return -1;
  size_t row_bytes = ((size_t)width / 32u) * 18u;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
    uint8_t *tile = mat + (size_t)r * row_bytes;
    __builtin_memcpy(tile_scratch, tile, tile_bytes);
    q4_0_repack_4rows_to_4x8(tile_scratch, row_bytes, width, tile);
  }
  return 0;
}

// Unpack an entire Q4_0_4X8 matrix back to standard row-major Q4_0.
static inline int q4_0_unpack_matrix_from_4x8(const uint8_t *src, unsigned rows,
                                              unsigned width, uint8_t *dst) {
  if ((rows & 3u) != 0u || (width & 31u) != 0u)
    return -1;
  size_t row_bytes = ((size_t)width / 32u) * 18u;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
    q4_0_unpack_4x8_to_4rows(src + (size_t)(r / 4u) * tile_bytes, width,
                             dst + (size_t)r * row_bytes, row_bytes);
  }
  return 0;
}

#endif // AIAH_METAL_KERNEL_Q4_0_REPACK_H
