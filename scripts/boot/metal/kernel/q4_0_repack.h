#ifndef AIAH_METAL_KERNEL_Q4_0_REPACK_H
#define AIAH_METAL_KERNEL_Q4_0_REPACK_H

#include <stddef.h>
#include <stdint.h>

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

// Repack 4 consecutive raw Q4_0 rows (src_base + rr * row_bytes, rr = 0..3)
// into nb = width / 32 contiguous Q4_0_4x8Blk blocks at dst_4x8.
// dst_4x8 must not overlap src_base.
static inline void q4_0_repack_4rows_to_4x8(const uint8_t *__restrict__ src_base,
                                            size_t row_bytes, unsigned width,
                                            uint8_t *__restrict__ dst_4x8) {
  unsigned nb = width / 32u;
  const uint8_t *__restrict__ s0 = src_base;
  const uint8_t *__restrict__ s1 = s0 + row_bytes;
  const uint8_t *__restrict__ s2 = s1 + row_bytes;
  const uint8_t *__restrict__ s3 = s2 + row_bytes;
  uint8_t *__restrict__ dst = dst_4x8;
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
// Q4_0_4X8 with identical byte length (0% DRAM overhead).
static inline int q4_0_repack_matrix_to_4x8(const uint8_t *src, unsigned rows,
                                            unsigned width, uint8_t *dst) {
  if ((rows & 3u) != 0u || (width & 31u) != 0u)
    return -1;
  size_t row_bytes = ((size_t)width / 32u) * 18u;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
    q4_0_repack_4rows_to_4x8(src + (size_t)r * row_bytes, row_bytes, width,
                             dst + (size_t)(r / 4u) * tile_bytes);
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
