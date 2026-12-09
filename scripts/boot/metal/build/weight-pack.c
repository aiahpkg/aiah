/*
 * aiah-weight-pack: Zero-bloat Q6_K <-> Q6K_TILE4 weight inspector, repacker,
 * and 0-ULP round-trip verifier (exact 840 B per 4-row x 256-elem tile).
 *
 * Usage:
 *   aiah-weight-pack --self-test
 *   aiah-weight-pack inspect <model.gguf>
 *   aiah-weight-pack repack <in.q6k> <out.tile4> <rows> <width> [--verify]
 *   aiah-weight-pack unpack <in.tile4> <out.q6k> <rows> <width>
 *
 * Compile with -DAIAH_WEIGHT_PACK_NO_MAIN to embed as a library.
 */
#define _POSIX_C_SOURCE 200809L

#include "../kernel/q6k_tile4.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define AIAH_GGUF_MAGIC 0x46554747u /* "GGUF" */
#define AIAH_GGML_TYPE_Q6_K 14u

static inline uint32_t f32_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return u;
}

/* Exact IEEE-754 binary16 -> binary32 conversion (matches kernel init_half). */
static inline float wp_f16_to_f32(uint16_t h) {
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

/* Reference integer dot for one raw 210-byte Q6_K superblock. */
static int32_t wp_q6k_raw_block_dot(const uint8_t *p, const int8_t *qx) {
  const uint8_t *ql = p;
  const uint8_t *qh = p + 128;
  const int8_t *sc = (const int8_t *)(p + 192);
  int32_t isum = 0;

  for (unsigned half = 0u; half < 2u; half++) {
    int32_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned l = 0u; l < 16u; l++) {
      int w1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      int w2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      int w3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      int w4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      s[0] += w1 * (int)qx[l + 0];
      s[2] += w2 * (int)qx[l + 32];
      s[4] += w3 * (int)qx[l + 64];
      s[6] += w4 * (int)qx[l + 96];
    }
    for (unsigned l = 16u; l < 32u; l++) {
      int w1 = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      int w2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      int w3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      int w4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      s[1] += w1 * (int)qx[l + 0];
      s[3] += w2 * (int)qx[l + 32];
      s[5] += w3 * (int)qx[l + 64];
      s[7] += w4 * (int)qx[l + 96];
    }
    for (unsigned k = 0u; k < 8u; k++) {
      isum += (int32_t)sc[k] * s[k];
    }
    ql += 64;
    qh += 32;
    sc += 8;
    qx += 128;
  }
  return isum;
}

/* Reference integer dot for row rr (0..3) of one 840-byte Q6kTile4Blk. */
static int32_t wp_q6k_tile4_block_dot(const Q6kTile4Blk *blk, unsigned rr,
                                      const int8_t *qx_raw, int u8_act) {
  const uint8_t *ql = blk->ql[rr];
  const uint8_t *qh = blk->qh[rr];
  const int8_t *sc = blk->scales[rr];
  int32_t isum = 0;

  for (unsigned half = 0u; half < 2u; half++) {
    int32_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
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
      s[0] += w1 * x0;
      s[2] += w2 * x1;
      s[4] += w3 * x2;
      s[6] += w4 * x3;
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
      s[1] += w1 * x0;
      s[3] += w2 * x1;
      s[5] += w3 * x2;
      s[7] += w4 * x3;
    }
    for (unsigned k = 0u; k < 8u; k++) {
      isum += (int32_t)sc[k] * s[k];
    }
    ql += 64;
    qh += 32;
    sc += 8;
    qx_raw += 128;
  }
  return isum;
}

static uint64_t wp_xorshift64(uint64_t *state) {
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return x;
}

/* Fill buffer with random valid Q6_K superblocks (finite FP16 scales). */
static void wp_fill_random_q6k(uint8_t *buf, size_t n_blocks, uint64_t *rng) {
  for (size_t bi = 0u; bi < n_blocks; bi++) {
    uint8_t *blk = buf + bi * AIAH_Q6K_BLK_BYTES;
    for (unsigned i = 0u; i < 208u; i++) {
      blk[i] = (uint8_t)(wp_xorshift64(rng) & 0xffu);
    }
    /* Finite non-NaN/Inf FP16 scale in exponent range [8..18] */
    uint64_t r = wp_xorshift64(rng);
    uint16_t sign = (uint16_t)((r & 1u) << 15);
    uint16_t exp = (uint16_t)((8u + ((r >> 1) % 11u)) << 10);
    uint16_t mant = (uint16_t)((r >> 8) & 0x03ffu);
    uint16_t d = (uint16_t)(sign | exp | mant);
    memcpy(blk + 208u, &d, sizeof(d));
  }
}

/*
 * Validate 100% lossless byte round-trip AND 0-ULP bit-exact dot parity
 * between raw Q6_K and Q6K_TILE4 across batch_n tokens (both i8 and u8 acts).
 */
static int wp_validate_tile4_matrix(const uint8_t *raw, const uint8_t *tile4,
                                    unsigned rows, unsigned width,
                                    unsigned batch_n, uint64_t seed) {
  if ((rows & 3u) != 0u || (width & 255u) != 0u || batch_n == 0u) {
    return -1;
  }
  unsigned nb = width / 256u;
  size_t row_bytes = (size_t)nb * AIAH_Q6K_BLK_BYTES;
  size_t total_bytes = (size_t)rows * row_bytes;

  /* 1. Lossless byte-for-byte unpack round-trip */
  uint8_t *unpacked = (uint8_t *)malloc(total_bytes);
  if (!unpacked) {
    return -1;
  }
  if (q6k_unpack_matrix_from_tile4(tile4, rows, width, unpacked) != 0) {
    free(unpacked);
    return -1;
  }
  if (memcmp(raw, unpacked, total_bytes) != 0) {
    fprintf(stderr, "FAIL: unpack round-trip byte mismatch!\n");
    free(unpacked);
    return -1;
  }
  free(unpacked);

  /* 2. 0-ULP bit-exact dot product parity (i8 + u8 activation encodings) */
  size_t act_qs_bytes = (size_t)nb * batch_n * 256u;
  int8_t *act_i8 = (int8_t *)malloc(act_qs_bytes);
  int8_t *act_u8 = (int8_t *)malloc(act_qs_bytes);
  float *act_d = (float *)malloc((size_t)nb * batch_n * sizeof(float));
  if (!act_i8 || !act_u8 || !act_d) {
    free(act_i8);
    free(act_u8);
    free(act_d);
    return -1;
  }

  uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ull;
  for (size_t i = 0u; i < act_qs_bytes; i++) {
    int v = (int)(wp_xorshift64(&rng) % 255u) - 127; /* [-127, 127] */
    act_i8[i] = (int8_t)v;
    act_u8[i] = (int8_t)((uint8_t)(int8_t)v ^ 0x80u);
  }
  for (size_t i = 0u; i < (size_t)nb * batch_n; i++) {
    int mag = (int)(wp_xorshift64(&rng) % 2001u) - 1000;
    act_d[i] = (float)mag * 1.25e-4f;
  }

  for (unsigned r = 0u; r < rows; r += 4u) {
    const Q6kTile4Blk *tbase =
        (const Q6kTile4Blk *)(tile4 + (size_t)r * row_bytes);
    for (unsigned b = 0u; b < batch_n; b++) {
      float raw_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float t4_i8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float t4_u8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (unsigned bi = 0u; bi < nb; bi++) {
        size_t aidx = ((size_t)bi * batch_n + b);
        const int8_t *qi = act_i8 + aidx * 256u;
        const int8_t *qu = act_u8 + aidx * 256u;
        float db = act_d[aidx];
        const Q6kTile4Blk *blk = &tbase[bi];
        for (unsigned rr = 0u; rr < 4u; rr++) {
          const uint8_t *pr =
              raw + (size_t)(r + rr) * row_bytes + (size_t)bi * 210u;
          uint16_t d_bits;
          memcpy(&d_bits, pr + 208u, sizeof(d_bits));
          float dw_raw = wp_f16_to_f32(d_bits);
          float dw_t4 = wp_f16_to_f32(blk->d[rr]);
          int32_t s_raw = wp_q6k_raw_block_dot(pr, qi);
          int32_t s_i8 = wp_q6k_tile4_block_dot(blk, rr, qi, 0);
          int32_t s_u8 = wp_q6k_tile4_block_dot(blk, rr, qu, 1);
          if (s_raw != s_i8 || s_raw != s_u8) {
            fprintf(stderr,
                    "FAIL: int32 dot mismatch at r=%u b=%u bi=%u (%d vs %d/%d)\n",
                    r + rr, b, bi, s_raw, s_i8, s_u8);
            free(act_i8);
            free(act_u8);
            free(act_d);
            return -1;
          }
          raw_out[rr] += (dw_raw * db) * (float)s_raw;
          t4_i8[rr] += (dw_t4 * db) * (float)s_i8;
          t4_u8[rr] += (dw_t4 * db) * (float)s_u8;
        }
      }
      for (unsigned rr = 0u; rr < 4u; rr++) {
        uint32_t u_raw = f32_bits(raw_out[rr]);
        uint32_t u_i8 = f32_bits(t4_i8[rr]);
        uint32_t u_u8 = f32_bits(t4_u8[rr]);
        if (u_raw != u_i8 || u_raw != u_u8) {
          fprintf(stderr,
                  "FAIL: float 0-ULP mismatch at r=%u b=%u "
                  "(raw=0x%08x i8=0x%08x u8=0x%08x)\n",
                  r + rr, b, u_raw, u_i8, u_u8);
          free(act_i8);
          free(act_u8);
          free(act_d);
          return -1;
        }
      }
    }
  }

  free(act_i8);
  free(act_u8);
  free(act_d);
  return 0;
}

static int wp_run_self_test(void) {
  static const struct {
    unsigned rows;
    unsigned width;
    unsigned batch_n;
  } cases[] = {
      {16u, 256u, 1u},
      {32u, 2560u, 8u},
      {16u, 4096u, 16u},
      {8u, 9216u, 13u},
  };
  const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
  uint64_t rng = 0x517cc1b727220a95ull;

  printf("aiah-weight-pack self-test: sizeof(Q6kTile4Blk)=%zu B (0%% bloat)\n",
         sizeof(Q6kTile4Blk));
  for (size_t ci = 0u; ci < n_cases; ci++) {
    unsigned rows = cases[ci].rows;
    unsigned width = cases[ci].width;
    unsigned batch_n = cases[ci].batch_n;
    size_t row_bytes = ((size_t)width / 256u) * AIAH_Q6K_BLK_BYTES;
    size_t total_bytes = (size_t)rows * row_bytes;

    uint8_t *raw = (uint8_t *)malloc(total_bytes);
    uint8_t *tile4 = (uint8_t *)malloc(total_bytes);
    if (!raw || !tile4) {
      free(raw);
      free(tile4);
      fprintf(stderr, "OOM in self-test\n");
      return 1;
    }
    wp_fill_random_q6k(raw, (size_t)rows * (width / 256u), &rng);
    if (q6k_repack_matrix_to_tile4(raw, rows, width, tile4) != 0) {
      fprintf(stderr, "repack failed for %ux%u\n", rows, width);
      free(raw);
      free(tile4);
      return 1;
    }
    if (wp_validate_tile4_matrix(raw, tile4, rows, width, batch_n,
                                 0x123456789abcdef0ull + ci) != 0) {
      free(raw);
      free(tile4);
      return 1;
    }
    printf("  PASS [%ux%u, batch_n=%u]: %zu B -> %zu B (lossless + 0-ULP)\n",
           rows, width, batch_n, total_bytes, total_bytes);
    free(raw);
    free(tile4);
  }
  printf("ALL SELF-TESTS PASSED (0-ULP bit-exact, 0%% DRAM overhead)\n");
  return 0;
}

/* --- Minimal GGUF v3 inspector for Q6_K -> Q6K_TILE4 eligibility --- */

typedef struct {
  FILE *fp;
  int err;
} GgufStream;

static int gs_read(GgufStream *g, void *dst, size_t n) {
  if (g->err)
    return -1;
  if (n > 0u && fread(dst, 1u, n, g->fp) != n) {
    g->err = 1;
    return -1;
  }
  return 0;
}

static int gs_skip(GgufStream *g, uint64_t n) {
  if (g->err)
    return -1;
  if (n > 0ull && fseeko(g->fp, (off_t)n, SEEK_CUR) != 0) {
    g->err = 1;
    return -1;
  }
  return 0;
}

static uint32_t gs_u32(GgufStream *g) {
  uint32_t v = 0u;
  (void)gs_read(g, &v, sizeof(v));
  return v;
}

static uint64_t gs_u64(GgufStream *g) {
  uint64_t v = 0ull;
  (void)gs_read(g, &v, sizeof(v));
  return v;
}

static void gs_skip_value(GgufStream *g, uint32_t vtype) {
  static const uint8_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (g->err)
    return;
  if (vtype == 8u) { /* STRING */
    uint64_t len = gs_u64(g);
    (void)gs_skip(g, len);
    return;
  }
  if (vtype == 9u) { /* ARRAY */
    uint32_t etype = gs_u32(g);
    uint64_t count = gs_u64(g);
    if (etype < sizeof(sizes) && sizes[etype] != 0u) {
      (void)gs_skip(g, count * (uint64_t)sizes[etype]);
    } else {
      for (uint64_t i = 0ull; i < count && !g->err; i++) {
        gs_skip_value(g, etype);
      }
    }
    return;
  }
  if (vtype >= sizeof(sizes) || sizes[vtype] == 0u) {
    g->err = 1;
    return;
  }
  (void)gs_skip(g, sizes[vtype]);
}

static int wp_inspect_gguf(const char *path) {
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno));
    return 1;
  }
  GgufStream g = {fp, 0};
  uint32_t magic = gs_u32(&g);
  uint32_t version = gs_u32(&g);
  if (g.err || magic != AIAH_GGUF_MAGIC || version < 2u || version > 3u) {
    fprintf(stderr, "Invalid GGUF file: %s (magic=0x%08x ver=%u)\n", path,
            magic, version);
    fclose(fp);
    return 1;
  }
  uint64_t n_tensors = gs_u64(&g);
  uint64_t n_kv = gs_u64(&g);
  for (uint64_t i = 0ull; i < n_kv && !g.err; i++) {
    uint64_t klen = gs_u64(&g);
    (void)gs_skip(&g, klen);
    uint32_t vtype = gs_u32(&g);
    gs_skip_value(&g, vtype);
  }

  uint64_t q6k_tensors = 0ull;
  uint64_t tile4_eligible = 0ull;
  uint64_t q6k_bytes = 0ull;
  uint64_t eligible_bytes = 0ull;
  uint64_t eligible_tiles = 0ull;

  for (uint64_t i = 0ull; i < n_tensors && !g.err; i++) {
    uint64_t nlen = gs_u64(&g);
    char name[128];
    uint64_t take = nlen < sizeof(name) - 1u ? nlen : sizeof(name) - 1u;
    (void)gs_read(&g, name, (size_t)take);
    name[take] = '\0';
    if (nlen > take) {
      (void)gs_skip(&g, nlen - take);
    }
    uint32_t ndims = gs_u32(&g);
    uint64_t dims[4] = {1ull, 1ull, 1ull, 1ull};
    for (uint32_t d = 0u; d < ndims && !g.err; d++) {
      uint64_t v = gs_u64(&g);
      if (d < 4u)
        dims[d] = v;
    }
    uint32_t ttype = gs_u32(&g);
    uint64_t toff = gs_u64(&g);
    (void)toff;

    if (ttype == AIAH_GGML_TYPE_Q6_K || ttype == AIAH_GGML_TYPE_Q6_K_TILE4) {
      uint64_t width = dims[0];
      uint64_t rows = (ndims >= 2u) ? dims[1] : 1ull;
      uint64_t layers = (ndims >= 3u) ? dims[2] : 1ull;
      uint64_t bytes = (width / 256ull) * AIAH_Q6K_BLK_BYTES * rows * layers;
      q6k_tensors++;
      q6k_bytes += bytes;
      int eligible =
          (ndims == 2u && (rows & 3ull) == 0ull && (width & 255ull) == 0ull);
      if (eligible) {
        tile4_eligible++;
        eligible_bytes += bytes;
        eligible_tiles += (rows / 4ull) * (width / 256ull);
      }
      printf("  %-44s [%5" PRIu64 " x %5" PRIu64 "] type=%3u %10" PRIu64
             " B %s\n",
             name, rows, width, ttype, bytes,
             eligible ? "TILE4-ELIGIBLE" : "raw-only");
    }
  }
  fclose(fp);
  if (g.err) {
    fprintf(stderr, "Error parsing GGUF tensor table: %s\n", path);
    return 1;
  }
  printf("Summary (%s): %" PRIu64 " Q6_K tensors (%" PRIu64 " B), %" PRIu64
         " TILE4-eligible (%" PRIu64 " B, %" PRIu64
         " tiles x 840 B, 0%% overhead)\n",
         path, q6k_tensors, q6k_bytes, tile4_eligible, eligible_bytes,
         eligible_tiles);
  return 0;
}

static int wp_read_exact_file(const char *path, uint8_t **out_buf,
                              size_t expected_bytes) {
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno));
    return -1;
  }
  struct stat st;
  if (fstat(fileno(fp), &st) != 0 || (uint64_t)st.st_size != expected_bytes) {
    fprintf(stderr, "Size mismatch for %s: expected %zu B\n", path,
            expected_bytes);
    fclose(fp);
    return -1;
  }
  uint8_t *buf = (uint8_t *)malloc(expected_bytes);
  if (!buf) {
    fclose(fp);
    return -1;
  }
  if (fread(buf, 1u, expected_bytes, fp) != expected_bytes) {
    fprintf(stderr, "Short read on %s\n", path);
    free(buf);
    fclose(fp);
    return -1;
  }
  fclose(fp);
  *out_buf = buf;
  return 0;
}

static int wp_write_exact_file(const char *path, const uint8_t *buf,
                               size_t bytes) {
  FILE *fp = fopen(path, "wb");
  if (!fp) {
    fprintf(stderr, "Failed to create %s: %s\n", path, strerror(errno));
    return -1;
  }
  if (fwrite(buf, 1u, bytes, fp) != bytes) {
    fprintf(stderr, "Short write on %s\n", path);
    fclose(fp);
    return -1;
  }
  if (fclose(fp) != 0) {
    fprintf(stderr, "Failed to close %s: %s\n", path, strerror(errno));
    return -1;
  }
  return 0;
}

static int wp_cmd_convert(const char *in_path, const char *out_path,
                          unsigned rows, unsigned width, int to_tile4,
                          int verify) {
  if (rows == 0u || width == 0u || (rows & 3u) != 0u || (width & 255u) != 0u) {
    fprintf(stderr, "Invalid shape %ux%u (need rows%%4==0 and width%%256==0)\n",
            rows, width);
    return 1;
  }
  size_t total_bytes =
      (size_t)rows * ((size_t)width / 256u) * AIAH_Q6K_BLK_BYTES;
  uint8_t *in_buf = NULL;
  if (wp_read_exact_file(in_path, &in_buf, total_bytes) != 0) {
    return 1;
  }
  uint8_t *out_buf = (uint8_t *)malloc(total_bytes);
  if (!out_buf) {
    free(in_buf);
    return 1;
  }
  int rc = to_tile4
               ? q6k_repack_matrix_to_tile4(in_buf, rows, width, out_buf)
               : q6k_unpack_matrix_from_tile4(in_buf, rows, width, out_buf);
  if (rc != 0) {
    fprintf(stderr, "Conversion failed\n");
    free(in_buf);
    free(out_buf);
    return 1;
  }
  if (to_tile4 && verify) {
    if (wp_validate_tile4_matrix(in_buf, out_buf, rows, width, 8u,
                                 0xfeedfacecafebeefull) != 0) {
      free(in_buf);
      free(out_buf);
      return 1;
    }
  }
  if (wp_write_exact_file(out_path, out_buf, total_bytes) != 0) {
    free(in_buf);
    free(out_buf);
    return 1;
  }
  printf("%s %s -> %s (%ux%u, %zu B, 0%% bloat%s)\n",
         to_tile4 ? "Repacked Q6_K->Q6K_TILE4" : "Unpacked Q6K_TILE4->Q6_K",
         in_path, out_path, rows, width, total_bytes,
         (to_tile4 && verify) ? ", 0-ULP verified" : "");
  free(in_buf);
  free(out_buf);
  return 0;
}

#ifndef AIAH_WEIGHT_PACK_NO_MAIN
static void wp_usage(const char *argv0) {
  fprintf(stderr,
          "Usage:\n"
          "  %s --self-test\n"
          "  %s inspect <model.gguf>\n"
          "  %s repack <in.q6k> <out.tile4> <rows> <width> [--verify]\n"
          "  %s unpack <in.tile4> <out.q6k> <rows> <width>\n",
          argv0, argv0, argv0, argv0);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    wp_usage(argv[0]);
    return 1;
  }
  if (strcmp(argv[1], "--self-test") == 0) {
    return wp_run_self_test();
  }
  if (strcmp(argv[1], "inspect") == 0 && argc == 3) {
    return wp_inspect_gguf(argv[2]);
  }
  if (strcmp(argv[1], "repack") == 0 && (argc == 6 || argc == 7)) {
    unsigned rows = (unsigned)strtoul(argv[4], NULL, 10);
    unsigned width = (unsigned)strtoul(argv[5], NULL, 10);
    int verify = (argc == 7 && strcmp(argv[6], "--verify") == 0);
    if (argc == 7 && !verify) {
      wp_usage(argv[0]);
      return 1;
    }
    return wp_cmd_convert(argv[2], argv[3], rows, width, 1, verify);
  }
  if (strcmp(argv[1], "unpack") == 0 && argc == 6) {
    unsigned rows = (unsigned)strtoul(argv[4], NULL, 10);
    unsigned width = (unsigned)strtoul(argv[5], NULL, 10);
    return wp_cmd_convert(argv[2], argv[3], rows, width, 0, 0);
  }
  wp_usage(argv[0]);
  return 1;
}
#endif /* AIAH_WEIGHT_PACK_NO_MAIN */
