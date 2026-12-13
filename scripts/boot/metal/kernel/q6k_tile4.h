#ifndef AIAH_METAL_KERNEL_Q6K_TILE4_H
#define AIAH_METAL_KERNEL_Q6K_TILE4_H

#include <stddef.h>
#include <stdint.h>

enum {
  AIAH_Q6K_BLK_ELEMS = 256,
  AIAH_Q6K_BLK_BYTES = 210,
  AIAH_Q6K_TILE4_ROWS = 4,
  AIAH_Q6K_TILE4_BLK_BYTES = 840,
  AIAH_GGML_TYPE_Q6_K_TILE4 = 128
};

// Zero-bloat 4-row interleaved Q6_K superblock tile (exact 840 B = 4 x 210 B).
// Packed sequentially for bi = 0 .. nb-1 per 4-row group rg = 0 .. rows/4 - 1,
// collapsing 4 strided weight pointers into 1 linear hardware-prefetch stream:
//   - d[4]:         8 B -> 1x 64-bit load + vcvtph2ps
//   - scales[4][16]: 64 B -> 1x cache line / 1x vmovdqu64 ZMM load
//   - ql[4][128]:  512 B -> contiguous low-nibble payloads for rows 0..3
//   - qh[4][64]:   256 B -> contiguous high-2-bit payloads for rows 0..3
typedef struct {
  uint16_t d[4];
  int8_t scales[4][16];
  uint8_t ql[4][128];
  uint8_t qh[4][64];
} Q6kTile4Blk;

_Static_assert(sizeof(Q6kTile4Blk) == 840,
               "Q6kTile4Blk must be exact 840 B (0% DRAM overhead)");
_Static_assert(offsetof(Q6kTile4Blk, d) == 0, "Q6kTile4Blk.d offset");
_Static_assert(offsetof(Q6kTile4Blk, scales) == 8, "Q6kTile4Blk.scales offset");
_Static_assert(offsetof(Q6kTile4Blk, ql) == 72, "Q6kTile4Blk.ql offset");
_Static_assert(offsetof(Q6kTile4Blk, qh) == 584, "Q6kTile4Blk.qh offset");

// Repack 4 consecutive raw Q6_K rows (src_base + rr * row_bytes, rr = 0..3)
// into nb = width / 256 contiguous Q6kTile4Blk superblocks at dst_tile4.
// dst_tile4 must not overlap src_base.
static inline void q6k_repack_4rows_to_tile4(const uint8_t *src_base,
                                             size_t row_bytes, unsigned width,
                                             uint8_t *dst_tile4) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0u; bi < nb; bi++) {
    Q6kTile4Blk blk;
    size_t boff = (size_t)bi * 210u;
    for (unsigned rr = 0u; rr < 4u; rr++) {
      const uint8_t *src = src_base + (size_t)rr * row_bytes + boff;
      __builtin_memcpy(&blk.d[rr], src + 208u, 2u);
      __builtin_memcpy(blk.scales[rr], src + 192u, 16u);
      __builtin_memcpy(blk.ql[rr], src + 0u, 128u);
      __builtin_memcpy(blk.qh[rr], src + 128u, 64u);
    }
    __builtin_memcpy(dst_tile4 + (size_t)bi * sizeof(Q6kTile4Blk), &blk,
                     sizeof(Q6kTile4Blk));
  }
}

// Inverse of q6k_repack_4rows_to_tile4: unpack nb contiguous Q6kTile4Blk
// superblocks back into 4 consecutive raw Q6_K rows (100% bit-exact lossless).
static inline void q6k_unpack_tile4_to_4rows(const uint8_t *src_tile4,
                                             unsigned width, uint8_t *dst_base,
                                             size_t row_bytes) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0u; bi < nb; bi++) {
    Q6kTile4Blk blk;
    __builtin_memcpy(&blk, src_tile4 + (size_t)bi * sizeof(Q6kTile4Blk),
                     sizeof(Q6kTile4Blk));
    size_t boff = (size_t)bi * 210u;
    for (unsigned rr = 0u; rr < 4u; rr++) {
      uint8_t *dst = dst_base + (size_t)rr * row_bytes + boff;
      __builtin_memcpy(dst + 0u, blk.ql[rr], 128u);
      __builtin_memcpy(dst + 128u, blk.qh[rr], 64u);
      __builtin_memcpy(dst + 192u, blk.scales[rr], 16u);
      __builtin_memcpy(dst + 208u, &blk.d[rr], 2u);
    }
  }
}

// Repack an entire Q6_K matrix (rows % 4 == 0, width % 256 == 0) into
// Q6K_TILE4 with identical byte length (0% DRAM overhead).
static inline int q6k_repack_matrix_to_tile4(const uint8_t *src, unsigned rows,
                                             unsigned width, uint8_t *dst) {
  if ((rows & 3u) != 0u || (width & 255u) != 0u)
    return -1;
  size_t row_bytes = ((size_t)width / 256u) * 210u;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
    q6k_repack_4rows_to_tile4(src + (size_t)r * row_bytes, row_bytes, width,
                              dst + (size_t)(r / 4u) * tile_bytes);
  }
  return 0;
}

// Unpack an entire Q6K_TILE4 matrix back to standard row-major Q6_K.
static inline int q6k_unpack_matrix_from_tile4(const uint8_t *src,
                                               unsigned rows, unsigned width,
                                               uint8_t *dst) {
  if ((rows & 3u) != 0u || (width & 255u) != 0u)
    return -1;
  size_t row_bytes = ((size_t)width / 256u) * 210u;
  size_t tile_bytes = row_bytes * 4u;
  for (unsigned r = 0u; r < rows; r += 4u) {
    q6k_unpack_tile4_to_4rows(src + (size_t)(r / 4u) * tile_bytes, width,
                              dst + (size_t)r * row_bytes, row_bytes);
  }
  return 0;
}

#endif // AIAH_METAL_KERNEL_Q6K_TILE4_H
