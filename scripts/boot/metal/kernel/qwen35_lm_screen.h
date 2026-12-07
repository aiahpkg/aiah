#ifndef AIAH_METAL_KERNEL_QWEN35_LM_SCREEN_H
#define AIAH_METAL_KERNEL_QWEN35_LM_SCREEN_H

// B1 Exact 0-ULP 4-Bit Quad-Interleaved Q6_K-MSB LM-Head Screening + Row-0
// Shortlist Probe for Qwen3.5-4B (QWEN_HIDDEN = 2560, QWEN_VOCAB = 248320).
//
// Mathematical guarantee (0-ULP bit-exact argmax parity with exact dot_q6_k):
//   For every Q6_K row v (nb = 10 super-blocks, 2560 elements):
//     - Each 6-bit weight q in [-32, 31] (u = q + 32 in [0, 63]) is quantized to
//       4-bit MSB q_hi in [-8, 7]: u_hi = min((u + 2) >> 2, 15), q_hi = u_hi - 8.
//     - Residual r[i] = d * sc[sb] * (q[i] - 4 * q_hi[i]).
//     - Precomputed row radius:
//         rho_v = (1 + 1e-4) * ||r||_2 + 1e-4 * ||w||_2
//       (or +INF if any super-block scale d is non-finite, forcing exact eval).
//   For any quantized Q8_K activation x_hat (d_x[bi] * qx[bi]):
//     - Exact 4-bit score: s_4b(v, b) = sum_bi (d[bi] * (4 * d_x[bi])) * S_4b[bi]
//     - Upper bound: UB(v, b) = s_4b(v, b) + rho_v * x_norm[b]
//       where x_norm[b] = (1 + 1e-5) * ||x_hat_b||_2 (or +INF if non-finite /
//       overflow-risk / subnormal).
//     - By Cauchy-Schwarz + Higham FP32 rounding bound (gamma_12 < 7.2e-7 << 1e-4),
//       L_exact(v, b) <= UB(v, b) holds for 100% of finite rows and activations.
//     - Any row with !(UB(v, b) < thresh[b]) (including ties and NaN) is
//       evaluated with the EXACT unapproximated dot_q6_k_batch_slot_avx512_vnni.

enum {
  QWEN_LM_SCREEN_NB = QWEN_HIDDEN / 256,   // 10
  QWEN_LM_SCREEN_VOCAB = QWEN_VOCAB,       // 248320
  QWEN_LM_SCREEN_MAX_BATCH = 13,
  QWEN_LM_SCREEN_BUILD_CHUNK = 4096,
  QWEN_LM_SCREEN_MIN_CAP = 368u * 1024u * 1024u,
};

typedef struct {
  // Quad-interleaved 4-bit unsigned nibbles u_hi = q_hi + 8 in [0, 15]:
  //   qs[0..63]  : low nibble = quad 0, high nibble = quad 1
  //   qs[64..127]: low nibble = quad 2, high nibble = quad 3
  // Byte order within each 64B half matches prepare_q8_k_block_u8_avx512's
  // dword sub-block permutation sb_map = {0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15}.
  uint8_t qs[128];
  // Q6_K int8 scales pre-permuted in sb_map order for 1-insn vpmovsxbd load.
  int8_t scales[16];
  // Exact binary16 super-block scale d from Q6_K block.
  uint16_t d_bits;
} __attribute__((packed)) QwenLmScreenBlock;

_Static_assert(sizeof(QwenLmScreenBlock) == 146u,
               "QwenLmScreenBlock must be 146 bytes");

typedef struct {
  QwenLmScreenBlock blocks[QWEN_LM_SCREEN_NB]; // 1,460 bytes
  float rho;                                   // + 4 bytes = 1,464 bytes (8B aligned)
} QwenLmScreenRow;

_Static_assert(sizeof(QwenLmScreenRow) == 1464u,
               "QwenLmScreenRow must be 1464 bytes");

#define QWEN_LM_SCREEN_TABLE_BYTES                                             \
  ((size_t)QWEN_LM_SCREEN_VOCAB * sizeof(QwenLmScreenRow))

static QwenLmScreenRow *qwen_lm_screen_ptr;
static int qwen_lm_screen_built;

// Compact L1d/L2 activation screening buffers (~55 KiB total in .bss):
//   - Slot-0 dedicated contiguous buffers for n=1 decode (3.2 KiB, 0 L1d alias).
//   - Batched buffers with stride 17 (4,352 B) to avoid 4 KiB L1d set conflicts.
static int8_t qwen_lm_act_qx0[QWEN_LM_SCREEN_NB][256]
    __attribute__((aligned(64)));
static int32_t qwen_lm_act_bsum8_0[QWEN_LM_SCREEN_NB][16]
    __attribute__((aligned(64)));
static float qwen_lm_act_dx4_0[QWEN_LM_SCREEN_NB]
    __attribute__((aligned(64)));

static int8_t qwen_lm_act_qx[QWEN_LM_SCREEN_NB][17][256]
    __attribute__((aligned(64)));
static int32_t qwen_lm_act_bsum8[QWEN_LM_SCREEN_NB][17][16]
    __attribute__((aligned(64)));
static float qwen_lm_act_dx4[QWEN_LM_SCREEN_NB][16]
    __attribute__((aligned(64)));
static float qwen_lm_act_xnorm[16] __attribute__((aligned(64)));

// Monotonically non-decreasing shared exact-logit thresholds across vCPUs
// (raw IEEE-754 float bits, initialized to -INFINITY = 0xff800000u).
static volatile uint32_t qwen_lm_shared_best_bits[16]
    __attribute__((aligned(64)));

// Small ring of recent winning token IDs probed at Stage 0 (< 2 us).
static unsigned qwen_lm_recent_ids[4];
static unsigned qwen_lm_recent_pos;

// Fixed high-frequency Qwen3.5 probe tokens (in addition to rows 0..31).
static const unsigned qwen_lm_probe_extra[] = {
    198u,    // \n
    220u,    // space
    264u,    // " a"
    279u,    // " the"
    311u,    // " to"
    323u,    // " and"
    369u,    // " for"
    389u,    // " on"
    248044u, // <|endoftext|>
    248046u, // <|im_end|>
    248068u, // <think>
    248069u, // </think>
};

static const uint8_t qwen_lm_sb_map[16] = {
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
};

static inline int qwen_lm_is_finite_f32(float x) {
  return (as_u32(x) & 0x7f800000u) != 0x7f800000u;
}

static inline float qwen_lm_pos_inf_f32(void) { return as_float(0x7f800000u); }
static inline float qwen_lm_neg_inf_f32(void) { return as_float(0xff800000u); }

static inline void qwen_lm_record_recent(unsigned id) {
  if (id >= QWEN_LM_SCREEN_VOCAB)
    return;
  for (unsigned i = 0u; i < 4u; i++) {
    if (qwen_lm_recent_ids[i] == id)
      return;
  }
  qwen_lm_recent_ids[qwen_lm_recent_pos & 3u] = id;
  qwen_lm_recent_pos++;
}

static inline void qwen_lm_publish_shared_best(unsigned b, float val) {
  if (val != val)
    return;
  uint32_t new_bits = as_u32(val);
  uint32_t old_bits =
      __atomic_load_n(&qwen_lm_shared_best_bits[b], __ATOMIC_RELAXED);
  while (val > as_float(old_bits)) {
    if (__atomic_compare_exchange_n(&qwen_lm_shared_best_bits[b], &old_bits,
                                    new_bits, 1, __ATOMIC_RELAXED,
                                    __ATOMIC_RELAXED))
      break;
  }
}

// ---------------------------------------------------------------------------
// Portable scalar table builder (used on host tests & as bit-exact reference)
// ---------------------------------------------------------------------------
static void qwen_lm_screen_build_row_scalar(const uint8_t *__restrict__ p,
                                            QwenLmScreenRow *__restrict__ out) {
  double r_norm2 = 0.0;
  double w_norm2 = 0.0;
  int non_finite = 0;

  for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
    const uint8_t *ql = p;
    const uint8_t *qh = p + 128;
    const int8_t *sc = (const int8_t *)(p + 192);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
    float d = half_value[d_bits];
    if (!qwen_lm_is_finite_f32(d))
      non_finite = 1;

    uint8_t u_hi_arr[256];
    int32_t r_sq_sb[16];
    int32_t w_sq_sb[16];
    for (unsigned s = 0u; s < 16u; s++) {
      r_sq_sb[s] = 0;
      w_sq_sb[s] = 0;
    }

    for (unsigned half = 0u; half < 2u; half++) {
      const uint8_t *ql_h = ql + half * 64u;
      const uint8_t *qh_h = qh + half * 32u;
      unsigned base_idx = half * 128u;
      for (unsigned l = 0u; l < 32u; l++) {
        unsigned u1 = (unsigned)(ql_h[l] & 0x0fu) |
                      (((unsigned)(qh_h[l] >> 0) & 3u) << 4);
        unsigned u2 = (unsigned)(ql_h[l + 32u] & 0x0fu) |
                      (((unsigned)(qh_h[l] >> 2) & 3u) << 4);
        unsigned u3 = (unsigned)(ql_h[l] >> 4) |
                      (((unsigned)(qh_h[l] >> 4) & 3u) << 4);
        unsigned u4 = (unsigned)(ql_h[l + 32u] >> 4) |
                      (((unsigned)(qh_h[l] >> 6) & 3u) << 4);
        unsigned us[4] = {u1, u2, u3, u4};
        unsigned idxs[4] = {base_idx + l + 0u, base_idx + l + 32u,
                            base_idx + l + 64u, base_idx + l + 96u};
        for (unsigned k = 0u; k < 4u; k++) {
          unsigned u = us[k];
          unsigned idx = idxs[k];
          unsigned u_hi = (u + 2u) >> 2;
          if (u_hi > 15u)
            u_hi = 15u;
          u_hi_arr[idx] = (uint8_t)u_hi;
          int q = (int)u - 32;
          int dq = (int)u - (int)(u_hi << 2); // == q - 4 * (u_hi - 8)
          unsigned sb = idx >> 4;
          r_sq_sb[sb] += dq * dq;
          w_sq_sb[sb] += q * q;
        }
      }
    }

    QwenLmScreenBlock *blk = &out->blocks[bi];
    blk->d_bits = d_bits;
    double blk_r2 = 0.0;
    double blk_w2 = 0.0;
    for (unsigned d_lane = 0u; d_lane < 16u; d_lane++) {
      unsigned sb = qwen_lm_sb_map[d_lane];
      int sc_v = (int)sc[sb];
      blk->scales[d_lane] = (int8_t)sc_v;
      double sc2 = (double)sc_v * (double)sc_v;
      blk_r2 += sc2 * (double)r_sq_sb[sb];
      blk_w2 += sc2 * (double)w_sq_sb[sb];
      unsigned sb_base = sb * 16u;
      for (unsigned j = 0u; j < 4u; j++) {
        uint8_t q0 = u_hi_arr[sb_base + 0u + j];
        uint8_t q1 = u_hi_arr[sb_base + 4u + j];
        uint8_t q2 = u_hi_arr[sb_base + 8u + j];
        uint8_t q3 = u_hi_arr[sb_base + 12u + j];
        blk->qs[d_lane * 4u + j] = (uint8_t)(q0 | (uint8_t)(q1 << 4));
        blk->qs[64u + d_lane * 4u + j] = (uint8_t)(q2 | (uint8_t)(q3 << 4));
      }
    }
    if (!non_finite) {
      double d2 = (double)d * (double)d;
      r_norm2 += d2 * blk_r2;
      w_norm2 += d2 * blk_w2;
    }
    p += 210;
  }

  if (non_finite) {
    out->rho = qwen_lm_pos_inf_f32();
  } else {
    float rn = (r_norm2 > 0.0)
                   ? ((float)r_norm2 > 0.0f ? root((float)r_norm2) : 1e-18f)
                   : 0.0f;
    float wn = (w_norm2 > 0.0)
                   ? ((float)w_norm2 > 0.0f ? root((float)w_norm2) : 1e-18f)
                   : 0.0f;
    out->rho = (1.0f + 1e-4f) * rn + 1e-4f * wn;
  }
}

#ifndef AIAH_HOST_TEST
// ---------------------------------------------------------------------------
// AVX-512 VNNI one-time parallel 4-bit MSB table builder (~30-40 ms across 4 vCPUs)
// Produces 100% bit-identical qs[128], scales[16], d_bits to scalar builder.
// ---------------------------------------------------------------------------
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl"))) static inline void
qwen_lm_unpack_q6k_half_u8(const uint8_t *__restrict__ ql,
                           const uint8_t *__restrict__ qh, __m512i m4,
                           __m512i m30, __m512i *u12, __m512i *u34) {
  __m512i qlv = _mm512_loadu_si512((const void *)ql);
  __m256i qh256 = _mm256_loadu_si256((const __m256i *)qh);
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

// Reduces 4 ZMMs where lane L of r_g holds 4 dwords for sub-block (4*g + L)
// into 16 int32 sub-block sums in sb_map order {0,4,8,12, 1,5,9,13, ...}.
__attribute__((always_inline,
               target("avx512f,avx512vl"))) static inline __m512i
qwen_lm_reduce_4x16_to_sb_map(__m512i r0, __m512i r1, __m512i r2, __m512i r3) {
  __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(r0, r1),
                                 _mm512_unpackhi_epi32(r0, r1));
  __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(r2, r3),
                                 _mm512_unpackhi_epi32(r2, r3));
  return _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23),
                          _mm512_unpackhi_epi64(s01, s23));
}

__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
qwen_lm_screen_build_range_avx512(const uint8_t *__restrict__ embd_base,
                                  QwenLmScreenRow *__restrict__ table,
                                  unsigned r_start, unsigned r_end) {
  const __m512i m4 = _mm512_set1_epi8(0x0f);
  const __m512i m30 = _mm512_set1_epi8(0x30);
  const __m512i m1f = _mm512_set1_epi8(0x1f);
  const __m512i c2 = _mm512_set1_epi8(2);
  const __m512i c15 = _mm512_set1_epi8(15);
  const __m512i c32 = _mm512_set1_epi8(32);
  const __m512i mfc = _mm512_set1_epi8((char)0xfc);
  const __m512i zero = _mm512_setzero_si512();
  const __m128i shuf_sb =
      _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const size_t row_bytes = (size_t)QWEN_LM_SCREEN_NB * 210u;

  for (unsigned row = r_start; row < r_end; row++) {
    const uint8_t *p = embd_base + (size_t)row * row_bytes;
    if (row + 2u < r_end) {
      const uint8_t *pf = p + row_bytes * 2u;
      for (unsigned off = 0u; off < 2100u; off += 256u)
        __builtin_prefetch(pf + off, 0, 2);
    }
    QwenLmScreenRow *out = &table[row];
    double r_norm2 = 0.0;
    double w_norm2 = 0.0;
    int non_finite = 0;

    for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
      __m512i u0, u1, u2, u3;
      qwen_lm_unpack_q6k_half_u8(p + 0, p + 128, m4, m30, &u0, &u1);
      qwen_lm_unpack_q6k_half_u8(p + 64, p + 160, m4, m30, &u2, &u3);

      // u_hi = min((u + 2) >> 2, 15) in [0, 15].
      __m512i uh0 = _mm512_min_epu8(
          _mm512_and_si512(_mm512_srli_epi16(_mm512_add_epi8(u0, c2), 2), m1f),
          c15);
      __m512i uh1 = _mm512_min_epu8(
          _mm512_and_si512(_mm512_srli_epi16(_mm512_add_epi8(u1, c2), 2), m1f),
          c15);
      __m512i uh2 = _mm512_min_epu8(
          _mm512_and_si512(_mm512_srli_epi16(_mm512_add_epi8(u2, c2), 2), m1f),
          c15);
      __m512i uh3 = _mm512_min_epu8(
          _mm512_and_si512(_mm512_srli_epi16(_mm512_add_epi8(u3, c2), 2), m1f),
          c15);

      // Quad-interleaved transpose matching act_q8_k_qs[bi][b] layout.
      __m512i t0 = _mm512_unpacklo_epi32(uh0, uh1);
      __m512i t1 = _mm512_unpackhi_epi32(uh0, uh1);
      __m512i t2 = _mm512_unpacklo_epi32(uh2, uh3);
      __m512i t3 = _mm512_unpackhi_epi32(uh2, uh3);
      __m512i z0 = _mm512_unpacklo_epi64(t0, t2);
      __m512i z1 = _mm512_unpackhi_epi64(t0, t2);
      __m512i z2 = _mm512_unpacklo_epi64(t1, t3);
      __m512i z3 = _mm512_unpackhi_epi64(t1, t3);

      QwenLmScreenBlock *blk = &out->blocks[bi];
      _mm512_storeu_si512((void *)(blk->qs + 0),
                          _mm512_or_si512(z0, _mm512_slli_epi16(z1, 4)));
      _mm512_storeu_si512((void *)(blk->qs + 64),
                          _mm512_or_si512(z2, _mm512_slli_epi16(z3, 4)));

      __m128i sc_perm = _mm_shuffle_epi8(
          _mm_loadu_si128((const __m128i *)(p + 192)), shuf_sb);
      _mm_storeu_si128((__m128i *)blk->scales, sc_perm);

      uint16_t d_bits;
      __builtin_memcpy(&d_bits, p + 208, sizeof(d_bits));
      blk->d_bits = d_bits;
      float d = f16_to_f32_f16c(d_bits);
      if (!qwen_lm_is_finite_f32(d)) {
        non_finite = 1;
        p += 210;
        continue;
      }

      // Exact residual dq = u - 4*u_hi in [-2, 3], abs(dq) in [0, 3].
      // Note (uh << 2) masked with 0xfc avoids cross-byte bleed in slli_epi16.
      __m512i adq0 = _mm512_abs_epi8(_mm512_sub_epi8(
          u0, _mm512_and_si512(_mm512_slli_epi16(uh0, 2), mfc)));
      __m512i adq1 = _mm512_abs_epi8(_mm512_sub_epi8(
          u1, _mm512_and_si512(_mm512_slli_epi16(uh1, 2), mfc)));
      __m512i adq2 = _mm512_abs_epi8(_mm512_sub_epi8(
          u2, _mm512_and_si512(_mm512_slli_epi16(uh2, 2), mfc)));
      __m512i adq3 = _mm512_abs_epi8(_mm512_sub_epi8(
          u3, _mm512_and_si512(_mm512_slli_epi16(uh3, 2), mfc)));

      __m512i r_sb = qwen_lm_reduce_4x16_to_sb_map(
          _mm512_dpbusd_epi32(zero, adq0, adq0),
          _mm512_dpbusd_epi32(zero, adq1, adq1),
          _mm512_dpbusd_epi32(zero, adq2, adq2),
          _mm512_dpbusd_epi32(zero, adq3, adq3));

      // Exact weight norm abs(q) = abs(u - 32) in [0, 32].
      __m512i aq0 = _mm512_abs_epi8(_mm512_sub_epi8(u0, c32));
      __m512i aq1 = _mm512_abs_epi8(_mm512_sub_epi8(u1, c32));
      __m512i aq2 = _mm512_abs_epi8(_mm512_sub_epi8(u2, c32));
      __m512i aq3 = _mm512_abs_epi8(_mm512_sub_epi8(u3, c32));

      __m512i w_sb = qwen_lm_reduce_4x16_to_sb_map(
          _mm512_dpbusd_epi32(zero, aq0, aq0),
          _mm512_dpbusd_epi32(zero, aq1, aq1),
          _mm512_dpbusd_epi32(zero, aq2, aq2),
          _mm512_dpbusd_epi32(zero, aq3, aq3));

      __m512i sc32 = _mm512_cvtepi8_epi32(sc_perm);
      __m512i sc_sq = _mm512_mullo_epi32(sc32, sc32);
      // r_sb[i] <= 144, sc_sq[i] <= 16384 -> total <= 37.7M (exact int32).
      int32_t blk_r_i = hsum4_lane_epi32_lo(
          fold512_to_128_epi32(_mm512_mullo_epi32(r_sb, sc_sq)));
      // w_sb[i] <= 16384, sc_sq[i] <= 16384 -> product exact in float (< 2^28).
      __m512 sc_sq_f = _mm512_cvtepi32_ps(sc_sq);
      float blk_w_f =
          _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(w_sb), sc_sq_f));
      double d2 = (double)d * (double)d;
      r_norm2 += d2 * (double)blk_r_i;
      w_norm2 += d2 * (double)blk_w_f;
      p += 210;
    }

    if (non_finite) {
      out->rho = qwen_lm_pos_inf_f32();
    } else {
      float rn = (r_norm2 > 0.0)
                     ? ((float)r_norm2 > 0.0f ? root((float)r_norm2) : 1e-18f)
                     : 0.0f;
      float wn = (w_norm2 > 0.0)
                     ? ((float)w_norm2 > 0.0f ? root((float)w_norm2) : 1e-18f)
                     : 0.0f;
      out->rho = (1.0f + 1e-4f) * rn + 1e-4f * wn;
    }
  }
}
#endif // !AIAH_HOST_TEST

static void qwen_lm_screen_build_range(unsigned r_start, unsigned r_end) {
  const uint8_t *embd_base = weights_base + qwen_embeddings.offset;
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    qwen_lm_screen_build_range_avx512(embd_base, qwen_lm_screen_ptr, r_start,
                                      r_end);
    return;
  }
#endif
  const size_t row_bytes = (size_t)QWEN_LM_SCREEN_NB * 210u;
  for (unsigned row = r_start; row < r_end; row++) {
    qwen_lm_screen_build_row_scalar(embd_base + (size_t)row * row_bytes,
                                    &qwen_lm_screen_ptr[row]);
  }
}

// ---------------------------------------------------------------------------
// Stage 0 Activation Prep: convert quad-interleaved u8 act_q8_k_qs[bi][b]
// into signed qx_i8, precomputed -8*bsum, d_x4 = 4*d_x, and exact ||x_hat||_2.
// ---------------------------------------------------------------------------
static void qwen_lm_screen_prep_slot_scalar(
    const int8_t (*__restrict__ qs_src)[256], const float *__restrict__ d_src,
    int8_t (*__restrict__ qx_dst)[256], int32_t (*__restrict__ bsum8_dst)[16],
    float *__restrict__ dx4_dst, float *__restrict__ xnorm_out) {
  double norm2 = 0.0;
  int non_finite = 0;
  for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
    float dx = d_src[bi];
    if (!qwen_lm_is_finite_f32(dx))
      non_finite = 1;
    dx4_dst[bi] = 4.0f * dx;
    const uint8_t *src = (const uint8_t *)qs_src[bi];
    int8_t *dst = qx_dst[bi];
    int64_t sum_q2 = 0;
    for (unsigned d_lane = 0u; d_lane < 16u; d_lane++) {
      int32_t bs = 0;
      for (unsigned q = 0u; q < 4u; q++) {
        for (unsigned j = 0u; j < 4u; j++) {
          unsigned off = q * 64u + d_lane * 4u + j;
          int8_t v = (int8_t)(src[off] ^ 0x80u);
          dst[off] = v;
          bs += (int32_t)v;
          sum_q2 += (int64_t)v * (int64_t)v;
        }
      }
      bsum8_dst[bi][d_lane] = -8 * bs;
    }
    if (!non_finite)
      norm2 += (double)dx * (double)dx * (double)sum_q2;
  }
  if (non_finite || !(norm2 < 1e36) || (norm2 > 0.0 && norm2 < 1e-30)) {
    *xnorm_out = qwen_lm_pos_inf_f32();
  } else {
    *xnorm_out = (norm2 == 0.0) ? 0.0f : (root((float)norm2) * (1.0f + 1e-5f));
  }
}

#ifndef AIAH_HOST_TEST
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static void
qwen_lm_screen_prep_slot_avx512(unsigned b, int to_slot0_buf) {
  const __m512i xor80 = _mm512_set1_epi8((char)0x80);
  const __m512i c8 = _mm512_set1_epi8(8);
  const __m512i zero = _mm512_setzero_si512();
  double norm2 = 0.0;
  int non_finite = 0;
  for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
    float dx = act_q8_k_batch_d[bi][b];
    if (!qwen_lm_is_finite_f32(dx))
      non_finite = 1;
    if (to_slot0_buf)
      qwen_lm_act_dx4_0[bi] = 4.0f * dx;
    else
      qwen_lm_act_dx4[bi][b] = 4.0f * dx;

    const int8_t *src = act_q8_k_qs[bi][b];
    int8_t *dst = to_slot0_buf ? qwen_lm_act_qx0[bi] : qwen_lm_act_qx[bi][b];
    int32_t *bs_dst =
        to_slot0_buf ? qwen_lm_act_bsum8_0[bi] : qwen_lm_act_bsum8[bi][b];

    __m512i q0 = _mm512_xor_si512(_mm512_load_si512((const void *)(src + 0)),
                                  xor80);
    __m512i q1 = _mm512_xor_si512(_mm512_load_si512((const void *)(src + 64)),
                                  xor80);
    __m512i q2 = _mm512_xor_si512(_mm512_load_si512((const void *)(src + 128)),
                                  xor80);
    __m512i q3 = _mm512_xor_si512(_mm512_load_si512((const void *)(src + 192)),
                                  xor80);
    _mm512_store_si512((void *)(dst + 0), q0);
    _mm512_store_si512((void *)(dst + 64), q1);
    _mm512_store_si512((void *)(dst + 128), q2);
    _mm512_store_si512((void *)(dst + 192), q3);

    __m512i s8 = _mm512_dpbusd_epi32(zero, c8, q0);
    s8 = _mm512_dpbusd_epi32(s8, c8, q1);
    s8 = _mm512_dpbusd_epi32(s8, c8, q2);
    s8 = _mm512_dpbusd_epi32(s8, c8, q3);
    _mm512_store_si512((void *)bs_dst, _mm512_sub_epi32(zero, s8));

    // Exact sum(q^2) via int16 vpmaddwd (100% safe even if q == -128).
    __m512i w0l = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q0));
    __m512i w0h = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q0, 1));
    __m512i w1l = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q1));
    __m512i w1h = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q1, 1));
    __m512i w2l = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q2));
    __m512i w2h = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q2, 1));
    __m512i w3l = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q3));
    __m512i w3h = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q3, 1));
    __m512i sq = _mm512_add_epi32(
        _mm512_add_epi32(_mm512_madd_epi16(w0l, w0l),
                         _mm512_madd_epi16(w0h, w0h)),
        _mm512_add_epi32(_mm512_madd_epi16(w1l, w1l),
                         _mm512_madd_epi16(w1h, w1h)));
    sq = _mm512_add_epi32(
        sq, _mm512_add_epi32(
                _mm512_add_epi32(_mm512_madd_epi16(w2l, w2l),
                                 _mm512_madd_epi16(w2h, w2h)),
                _mm512_add_epi32(_mm512_madd_epi16(w3l, w3l),
                                 _mm512_madd_epi16(w3h, w3h))));
    int32_t sum_q2 = hsum4_lane_epi32_lo(fold512_to_128_epi32(sq));
    if (!non_finite)
      norm2 += (double)dx * (double)dx * (double)sum_q2;
  }
  if (non_finite || !(norm2 < 1e36) || (norm2 > 0.0 && norm2 < 1e-30)) {
    qwen_lm_act_xnorm[b] = qwen_lm_pos_inf_f32();
  } else {
    qwen_lm_act_xnorm[b] =
        (norm2 == 0.0) ? 0.0f : (root((float)norm2) * (1.0f + 1e-5f));
  }
}
#endif // !AIAH_HOST_TEST

// ---------------------------------------------------------------------------
// Scalar exact reference of the 4-bit MSB score (for host verification)
// ---------------------------------------------------------------------------
static float qwen_lm_screen_dot_row_scalar(
    const QwenLmScreenRow *__restrict__ row,
    const int8_t (*__restrict__ qx)[256],
    const int32_t (*__restrict__ bsum8)[16],
    const float *__restrict__ dx4) {
  float tot = 0.0f;
  for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
    const QwenLmScreenBlock *blk = &row->blocks[bi];
    float dw = half_value[blk->d_bits];
    int32_t blk_sum = 0;
    for (unsigned d_lane = 0u; d_lane < 16u; d_lane++) {
      int32_t acc = bsum8[bi][d_lane];
      for (unsigned j = 0u; j < 4u; j++) {
        uint8_t b01 = blk->qs[d_lane * 4u + j];
        uint8_t b23 = blk->qs[64u + d_lane * 4u + j];
        int32_t u0 = (int32_t)(b01 & 0x0fu);
        int32_t u1 = (int32_t)(b01 >> 4);
        int32_t u2 = (int32_t)(b23 & 0x0fu);
        int32_t u3 = (int32_t)(b23 >> 4);
        acc += u0 * (int32_t)qx[bi][0u + d_lane * 4u + j];
        acc += u1 * (int32_t)qx[bi][64u + d_lane * 4u + j];
        acc += u2 * (int32_t)qx[bi][128u + d_lane * 4u + j];
        acc += u3 * (int32_t)qx[bi][192u + d_lane * 4u + j];
      }
      blk_sum += acc * (int32_t)blk->scales[d_lane];
    }
    float sc = dw * dx4[bi];
    tot += sc * (float)blk_sum;
  }
  return tot;
}

#ifndef AIAH_HOST_TEST
// ---------------------------------------------------------------------------
// Spill-free AVX-512 VNNI 4-row 4-bit MSB screening kernels (vec_spills == 0)
// ---------------------------------------------------------------------------
__attribute__((always_inline)) static inline void
qwen_lm_prefetch_screen_blk_l2(const QwenLmScreenBlock *blk) {
  const uint8_t *p = (const uint8_t *)blk;
  __builtin_prefetch(p + 0, 0, 2);
  __builtin_prefetch(p + 64, 0, 2);
  __builtin_prefetch(p + 128, 0, 2);
}

__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni"))) static inline __m512i
qwen_lm_screen_block_dot_1tok(const QwenLmScreenBlock *__restrict__ blk,
                              __m512i m0f, __m512i bs, __m512i x0, __m512i x1,
                              __m512i x2, __m512i x3) {
  __m512i p01 = _mm512_loadu_si512((const void *)(blk->qs + 0));
  __m512i p23 = _mm512_loadu_si512((const void *)(blk->qs + 64));
  __m512i u0 = _mm512_and_si512(p01, m0f);
  __m512i u1 = _mm512_and_si512(_mm512_srli_epi16(p01, 4), m0f);
  __m512i acc = _mm512_dpbusd_epi32(bs, u0, x0);
  acc = _mm512_dpbusd_epi32(acc, u1, x1);
  __m512i u2 = _mm512_and_si512(p23, m0f);
  __m512i u3 = _mm512_and_si512(_mm512_srli_epi16(p23, 4), m0f);
  acc = _mm512_dpbusd_epi32(acc, u2, x2);
  acc = _mm512_dpbusd_epi32(acc, u3, x3);
  __m512i sc =
      _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)blk->scales));
  return _mm512_mullo_epi32(acc, sc);
}

// 4-row 1-token 4-bit MSB screen: returns 4-bit mask of rows with !(UB < thresh).
// Peak ~15/32 ZMMs (0 vector spills).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static unsigned
qwen_lm_screen_4rows_1tok_avx512(const QwenLmScreenRow *__restrict__ base,
                                 const QwenLmScreenRow *__restrict__ next_base,
                                 float x_norm, float thresh) {
  const __m512i m0f = _mm512_set1_epi8(0x0f);
  const QwenLmScreenBlock *b0 = base[0].blocks;
  const QwenLmScreenBlock *b1 = base[1].blocks;
  const QwenLmScreenBlock *b2 = base[2].blocks;
  const QwenLmScreenBlock *b3 = base[3].blocks;
  __m128 totals = _mm_setzero_ps();

  for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
    if (bi + 4u < QWEN_LM_SCREEN_NB) {
      qwen_lm_prefetch_screen_blk_l2(&b0[bi + 4u]);
      qwen_lm_prefetch_screen_blk_l2(&b1[bi + 4u]);
      qwen_lm_prefetch_screen_blk_l2(&b2[bi + 4u]);
      qwen_lm_prefetch_screen_blk_l2(&b3[bi + 4u]);
    } else if (next_base) {
      unsigned nbi = bi + 4u - QWEN_LM_SCREEN_NB;
      qwen_lm_prefetch_screen_blk_l2(&next_base[0].blocks[nbi]);
      qwen_lm_prefetch_screen_blk_l2(&next_base[1].blocks[nbi]);
      qwen_lm_prefetch_screen_blk_l2(&next_base[2].blocks[nbi]);
      qwen_lm_prefetch_screen_blk_l2(&next_base[3].blocks[nbi]);
    }
    const int8_t *qsb = qwen_lm_act_qx0[bi];
    __m512i x0 = _mm512_load_si512((const void *)(qsb + 0));
    __m512i x1 = _mm512_load_si512((const void *)(qsb + 64));
    __m512i x2 = _mm512_load_si512((const void *)(qsb + 128));
    __m512i x3 = _mm512_load_si512((const void *)(qsb + 192));
    __m512i bs = _mm512_load_si512((const void *)qwen_lm_act_bsum8_0[bi]);
    __m128 dx4 = _mm_set1_ps(qwen_lm_act_dx4_0[bi]);

    __m512i a0 = qwen_lm_screen_block_dot_1tok(&b0[bi], m0f, bs, x0, x1, x2, x3);
    __m512i a1 = qwen_lm_screen_block_dot_1tok(&b1[bi], m0f, bs, x0, x1, x2, x3);
    __m512i a2 = qwen_lm_screen_block_dot_1tok(&b2[bi], m0f, bs, x0, x1, x2, x3);
    __m512i a3 = qwen_lm_screen_block_dot_1tok(&b3[bi], m0f, bs, x0, x1, x2, x3);
    __m128i s4 = hsum4x16_512_epi32(a0, a1, a2, a3);
    __m128 dw4 = f16x4_to_ps_f16c(b0[bi].d_bits, b1[bi].d_bits, b2[bi].d_bits,
                                  b3[bi].d_bits);
    totals = _mm_fmadd_ps(_mm_mul_ps(dw4, dx4), _mm_cvtepi32_ps(s4), totals);
  }
  __m128 vrho = _mm_setr_ps(base[0].rho, base[1].rho, base[2].rho, base[3].rho);
  __m128 vub = _mm_fmadd_ps(vrho, _mm_set1_ps(x_norm), totals);
  return (unsigned)_mm_movemask_ps(
      _mm_cmp_ps(vub, _mm_set1_ps(thresh), _CMP_NLT_UQ));
}

// Inlined 1-row x (2..13)-slot 4-bit MSB step: unpacks u0..u3 & sc32 ONCE per
// super-block and evaluates all active batch slots without vector spills.
__attribute__((always_inline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static inline void
qwen_lm_screen_1row_spec_step(const QwenLmScreenBlock *__restrict__ blk,
                              __m512i m0f,
                              const int8_t (*__restrict__ qx_bi)[256],
                              const int32_t (*__restrict__ bs_bi)[16],
                              __m512 d16, unsigned cur_n, __m512 *tot_r) {
  __m512i p01 = _mm512_loadu_si512((const void *)(blk->qs + 0));
  __m512i p23 = _mm512_loadu_si512((const void *)(blk->qs + 64));
  __m512i u0 = _mm512_and_si512(p01, m0f);
  __m512i u1 = _mm512_and_si512(_mm512_srli_epi16(p01, 4), m0f);
  __m512i u2 = _mm512_and_si512(p23, m0f);
  __m512i u3 = _mm512_and_si512(_mm512_srli_epi16(p23, 4), m0f);
  __m512i sc32 =
      _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)blk->scales));
  float dw = f16_to_f32_f16c(blk->d_bits);

#define QLS_SLOT_DOT(b_idx_, out_v_)                                           \
  do {                                                                         \
    const int8_t *q_ = qx_bi[(b_idx_)];                                        \
    __m512i a_ = _mm512_load_si512((const void *)bs_bi[(b_idx_)]);             \
    a_ = _mm512_dpbusd_epi32(a_, u0, _mm512_load_si512((const void *)(q_ + 0)));   \
    a_ = _mm512_dpbusd_epi32(a_, u1, _mm512_load_si512((const void *)(q_ + 64)));  \
    a_ = _mm512_dpbusd_epi32(a_, u2, _mm512_load_si512((const void *)(q_ + 128))); \
    a_ = _mm512_dpbusd_epi32(a_, u3, _mm512_load_si512((const void *)(q_ + 192))); \
    (out_v_) = _mm512_mullo_epi32(a_, sc32);                                   \
  } while (0)

  __m512i zero = _mm512_setzero_si512();
  __m512i a0, a1, a2, a3;
  QLS_SLOT_DOT(0u, a0);
  QLS_SLOT_DOT(1u, a1);
  if (cur_n > 2u) {
    QLS_SLOT_DOT(2u, a2);
  } else {
    a2 = zero;
  }
  if (cur_n > 3u) {
    QLS_SLOT_DOT(3u, a3);
  } else {
    a3 = zero;
  }
  __m512i sum16 = _mm512_castsi128_si512(hsum4x16_512_epi32(a0, a1, a2, a3));

  if (cur_n > 4u) {
    QLS_SLOT_DOT(4u, a0);
    if (cur_n > 5u) {
      QLS_SLOT_DOT(5u, a1);
    } else {
      a1 = zero;
    }
    if (cur_n > 6u) {
      QLS_SLOT_DOT(6u, a2);
    } else {
      a2 = zero;
    }
    if (cur_n > 7u) {
      QLS_SLOT_DOT(7u, a3);
    } else {
      a3 = zero;
    }
    sum16 = _mm512_inserti32x4(sum16, hsum4x16_512_epi32(a0, a1, a2, a3), 1);
  }
  if (cur_n > 8u) {
    QLS_SLOT_DOT(8u, a0);
    if (cur_n > 9u) {
      QLS_SLOT_DOT(9u, a1);
    } else {
      a1 = zero;
    }
    if (cur_n > 10u) {
      QLS_SLOT_DOT(10u, a2);
    } else {
      a2 = zero;
    }
    if (cur_n > 11u) {
      QLS_SLOT_DOT(11u, a3);
    } else {
      a3 = zero;
    }
    sum16 = _mm512_inserti32x4(sum16, hsum4x16_512_epi32(a0, a1, a2, a3), 2);
  }
  if (cur_n > 12u) {
    QLS_SLOT_DOT(12u, a0);
    __m128i g3 =
        _mm_cvtsi32_si128(hsum4_lane_epi32_lo(fold512_to_128_epi32(a0)));
    sum16 = _mm512_inserti32x4(sum16, g3, 3);
  }
#undef QLS_SLOT_DOT

  *tot_r = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw), d16),
                           _mm512_cvtepi32_ps(sum16), *tot_r);
}

// 4-row x (2..13)-slot 4-bit MSB screen: packs four 16-bit survivor masks
// (one per row, bits [0..cur_n-1]) into a single uint64_t (0 == all pruned).
// Peak ~20/32 ZMMs (0 vector spills).
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static uint64_t
qwen_lm_screen_4rows_spec_avx512(const QwenLmScreenRow *__restrict__ base,
                                 const QwenLmScreenRow *__restrict__ next_base,
                                 unsigned cur_n,
                                 const float *__restrict__ thresh16) {
  const __m512i m0f = _mm512_set1_epi8(0x0f);
  const QwenLmScreenBlock *b0 = base[0].blocks;
  const QwenLmScreenBlock *b1 = base[1].blocks;
  const QwenLmScreenBlock *b2 = base[2].blocks;
  const QwenLmScreenBlock *b3 = base[3].blocks;
  __m512 tot0 = _mm512_setzero_ps();
  __m512 tot1 = _mm512_setzero_ps();
  __m512 tot2 = _mm512_setzero_ps();
  __m512 tot3 = _mm512_setzero_ps();

  for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++) {
    if (bi + 4u < QWEN_LM_SCREEN_NB) {
      qwen_lm_prefetch_screen_blk_l2(&b0[bi + 4u]);
      qwen_lm_prefetch_screen_blk_l2(&b1[bi + 4u]);
      qwen_lm_prefetch_screen_blk_l2(&b2[bi + 4u]);
      qwen_lm_prefetch_screen_blk_l2(&b3[bi + 4u]);
    } else if (next_base) {
      unsigned nbi = bi + 4u - QWEN_LM_SCREEN_NB;
      qwen_lm_prefetch_screen_blk_l2(&next_base[0].blocks[nbi]);
      qwen_lm_prefetch_screen_blk_l2(&next_base[1].blocks[nbi]);
      qwen_lm_prefetch_screen_blk_l2(&next_base[2].blocks[nbi]);
      qwen_lm_prefetch_screen_blk_l2(&next_base[3].blocks[nbi]);
    }
    const int8_t (*qx_bi)[256] = qwen_lm_act_qx[bi];
    const int32_t (*bs_bi)[16] = qwen_lm_act_bsum8[bi];
    __m512 d16 = _mm512_load_ps(qwen_lm_act_dx4[bi]);
    qwen_lm_screen_1row_spec_step(&b0[bi], m0f, qx_bi, bs_bi, d16, cur_n, &tot0);
    qwen_lm_screen_1row_spec_step(&b1[bi], m0f, qx_bi, bs_bi, d16, cur_n, &tot1);
    qwen_lm_screen_1row_spec_step(&b2[bi], m0f, qx_bi, bs_bi, d16, cur_n, &tot2);
    qwen_lm_screen_1row_spec_step(&b3[bi], m0f, qx_bi, bs_bi, d16, cur_n, &tot3);
  }

  __m512 vxnorm = _mm512_load_ps(qwen_lm_act_xnorm);
  __m512 vthresh = _mm512_load_ps(thresh16);
  __mmask16 active_mask = (__mmask16)((1u << cur_n) - 1u);

  __m512 ub0 = _mm512_fmadd_ps(_mm512_set1_ps(base[0].rho), vxnorm, tot0);
  __m512 ub1 = _mm512_fmadd_ps(_mm512_set1_ps(base[1].rho), vxnorm, tot1);
  __m512 ub2 = _mm512_fmadd_ps(_mm512_set1_ps(base[2].rho), vxnorm, tot2);
  __m512 ub3 = _mm512_fmadd_ps(_mm512_set1_ps(base[3].rho), vxnorm, tot3);

  uint64_t m0 =
      (uint64_t)(_mm512_cmp_ps_mask(ub0, vthresh, _CMP_NLT_UQ) & active_mask);
  uint64_t m1 =
      (uint64_t)(_mm512_cmp_ps_mask(ub1, vthresh, _CMP_NLT_UQ) & active_mask);
  uint64_t m2 =
      (uint64_t)(_mm512_cmp_ps_mask(ub2, vthresh, _CMP_NLT_UQ) & active_mask);
  uint64_t m3 =
      (uint64_t)(_mm512_cmp_ps_mask(ub3, vthresh, _CMP_NLT_UQ) & active_mask);
  return m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
}

// ---------------------------------------------------------------------------
// B3 Early-Mismatch Prune helper (exact match with quant.h lm_check_prune)
// ---------------------------------------------------------------------------
static inline unsigned qwen_lm_check_prune(unsigned cur_n,
                                           const unsigned *local_id,
                                           const float *local_val,
                                           const int *local_found) {
  unsigned p_start = mv_lm_prune_start;
  unsigned p_end = mv_lm_prune_end;
  if (cur_n <= 1u || p_start >= p_end)
    return cur_n;
  if (p_end > cur_n - 1u)
    p_end = cur_n - 1u;
  for (unsigned b = p_start; b < p_end; b++) {
    if (!mv_lm_draft_valid[b] || !local_found[b])
      continue;
    unsigned dtok = mv_lm_draft_tok[b];
    if (local_id[b] == dtok)
      continue;
    float dval = mv_lm_draft_logit[b];
    if (local_val[b] > dval || (local_val[b] == dval && local_id[b] < dtok)) {
      unsigned new_lim = b + 1u;
      unsigned old_lim =
          __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
      while (new_lim < old_lim) {
        if (__atomic_compare_exchange_n(&mv_lm_active_limit, &old_lim, new_lim,
                                        1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
          break;
      }
      return new_lim;
    }
  }
  return cur_n;
}

static inline void qwen_lm_probe_eval_slot(unsigned b, unsigned rid,
                                           const uint8_t *embd_base,
                                           size_t row_bytes, int ignore_eos,
                                           unsigned *best_id, float *best_val,
                                           int *found, int *has_nan) {
  if (rid >= QWEN_LM_SCREEN_VOCAB)
    return;
  float v = dot_q6_k_batch_slot_avx512_vnni(
      embd_base + (size_t)rid * row_bytes, QWEN_HIDDEN, b);
  if (v != v) {
    *has_nan = 1;
    return;
  }
  if (ignore_eos && (rid == 248044u || rid == 248046u))
    return;
  if (!*found || v > *best_val || (v == *best_val && rid < *best_id)) {
    *best_val = v;
    *best_id = rid;
    *found = 1;
  }
}

// ---------------------------------------------------------------------------
// n = 1 Screened Exact 0-ULP LM Head (Stage 0 Probe + Parallel 4-Bit Scan)
// ---------------------------------------------------------------------------
static void qwen_lm_screen_1tok_stage0(int ignore_eos) {
  qwen_lm_screen_prep_slot_avx512(0u, 1);

  const uint8_t *embd_base = weights_base + qwen_embeddings.offset;
  const size_t row_bytes = (size_t)QWEN_LM_SCREEN_NB * 210u;
  unsigned best_id = 0u;
  float best_val = -1e30f;
  int found = 0;
  int has_nan = 0;

  for (unsigned r = 0u; r < 32u; r++) {
    qwen_lm_probe_eval_slot(0u, r, embd_base, row_bytes, ignore_eos, &best_id,
                            &best_val, &found, &has_nan);
  }
  for (unsigned i = 0u;
       i < sizeof(qwen_lm_probe_extra) / sizeof(qwen_lm_probe_extra[0]); i++) {
    qwen_lm_probe_eval_slot(0u, qwen_lm_probe_extra[i], embd_base, row_bytes,
                            ignore_eos, &best_id, &best_val, &found, &has_nan);
  }
  for (unsigned i = 0u; i < 4u; i++) {
    unsigned rid = qwen_lm_recent_ids[i];
    if (rid >= 32u) {
      qwen_lm_probe_eval_slot(0u, rid, embd_base, row_bytes, ignore_eos,
                              &best_id, &best_val, &found, &has_nan);
    }
  }

  model_argmax_has_nan = has_nan;
  if (found) {
    model_argmax_id = best_id;
    model_argmax_val = best_val;
    model_argmax_valid = 1;
    __atomic_store_n(&qwen_lm_shared_best_bits[0], as_u32(best_val),
                     __ATOMIC_RELAXED);
  } else {
    __atomic_store_n(&qwen_lm_shared_best_bits[0], 0xff800000u,
                     __ATOMIC_RELAXED);
  }
}

__attribute__((noinline)) static void
qwen_lm_screen_1tok_worker(unsigned tid) {
  int ignore_eos = model_argmax_ignore_eos;
  const uint8_t *embd_base = weights_base + qwen_embeddings.offset;
  const size_t row_bytes = (size_t)QWEN_LM_SCREEN_NB * 210u;
  const QwenLmScreenRow *table = qwen_lm_screen_ptr;
  const float x_norm = qwen_lm_act_xnorm[0];

  unsigned local_best_id = 0u;
  float local_best_val = -1e30f;
  int local_found = 0;
  int local_nan = 0;
  float thresh =
      as_float(__atomic_load_n(&qwen_lm_shared_best_bits[0], __ATOMIC_RELAXED));

  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, QWEN_LM_SCREEN_VOCAB, 16u, 512u, &did_static,
                        &start, &end)) {
    float sb = as_float(
        __atomic_load_n(&qwen_lm_shared_best_bits[0], __ATOMIC_RELAXED));
    if (sb > thresh)
      thresh = sb;

    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      const QwenLmScreenRow *srow = &table[r];
      const QwenLmScreenRow *next_srow =
          (r + 7u < end) ? &table[r + 4u] : (const QwenLmScreenRow *)0;
      unsigned mask =
          qwen_lm_screen_4rows_1tok_avx512(srow, next_srow, x_norm, thresh);
      if (__builtin_expect(mask != 0u, 0)) {
        while (mask) {
          unsigned k = (unsigned)__builtin_ctz(mask);
          mask &= mask - 1u;
          unsigned rid = r + k;
          float v = dot_q6_k_batch_slot_avx512_vnni(
              embd_base + (size_t)rid * row_bytes, QWEN_HIDDEN, 0u);
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && (rid == 248044u || rid == 248046u))
            continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && rid < local_best_id)) {
            local_best_val = v;
            local_best_id = rid;
            local_found = 1;
            if (v > thresh) {
              thresh = v;
              qwen_lm_publish_shared_best(0u, v);
            }
          }
        }
      }
    }
    for (; r < end; r++) {
      float v = dot_q6_k_batch_slot_avx512_vnni(
          embd_base + (size_t)r * row_bytes, QWEN_HIDDEN, 0u);
      if (v != v) {
        local_nan = 1;
        continue;
      }
      if (ignore_eos && (r == 248044u || r == 248046u))
        continue;
      if (!local_found || v > local_best_val ||
          (v == local_best_val && r < local_best_id)) {
        local_best_val = v;
        local_best_id = r;
        local_found = 1;
        if (v > thresh) {
          thresh = v;
          qwen_lm_publish_shared_best(0u, v);
        }
      }
    }
  }

  while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
    __asm__ volatile("pause");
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

// ---------------------------------------------------------------------------
// batch_n = 2..13 Screened Exact 0-ULP LM Head (Stage 0 + Parallel 4-Bit Scan)
// ---------------------------------------------------------------------------
static void qwen_lm_screen_spec_stage0(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  unsigned batch_n = mv_lm_batch_n;
  unsigned p_start = mv_lm_prune_start;
  unsigned p_end = mv_lm_prune_end;
  int ignore_eos = mv_lm_ignore_eos;
  const uint8_t *embd_base = weights_base + qwen_embeddings.offset;
  const size_t row_bytes = (size_t)QWEN_LM_SCREEN_NB * 210u;

  if (tid == 0u) {
    for (unsigned b = batch_n; b < 16u; b++) {
      qwen_lm_act_xnorm[b] = 0.0f;
      __atomic_store_n(&qwen_lm_shared_best_bits[b], 0xff800000u,
                       __ATOMIC_RELAXED);
      for (unsigned bi = 0u; bi < QWEN_LM_SCREEN_NB; bi++)
        qwen_lm_act_dx4[bi][b] = 0.0f;
    }
  }

  for (unsigned b = tid; b < batch_n; b += nw) {
    // Prepare batched 4-bit screening buffers + slot-0 dedicated copy for b==0
    // (used when B3 early-mismatch pruning shrinks active_limit down to 1).
    qwen_lm_screen_prep_slot_avx512(b, 0);
    if (b == 0u)
      qwen_lm_screen_prep_slot_avx512(0u, 1);

    unsigned best_id = 0u;
    float best_val = -1e30f;
    int found = 0;
    int has_nan = 0;

    // Evaluate exact draft token logit for prune-eligible slots first.
    if (b >= p_start && b < p_end) {
      unsigned dtok = mv_lm_draft_tok[b];
      if (dtok < QWEN_LM_SCREEN_VOCAB &&
          !(ignore_eos && (dtok == 248044u || dtok == 248046u))) {
        float dv = dot_q6_k_batch_slot_avx512_vnni(
            embd_base + (size_t)dtok * row_bytes, QWEN_HIDDEN, b);
        if (dv == dv) {
          mv_lm_draft_logit[b] = dv;
          mv_lm_draft_valid[b] = 1;
          best_id = dtok;
          best_val = dv;
          found = 1;
        } else {
          mv_lm_draft_valid[b] = 0;
          has_nan = 1;
        }
      } else {
        mv_lm_draft_valid[b] = 0;
      }
    }

    // Row-0 Shortlist Probe: seed high initial best_val AND catch early
    // mismatches against draft_tok[b] BEFORE scanning row 0!
    for (unsigned r = 0u; r < 32u; r++) {
      qwen_lm_probe_eval_slot(b, r, embd_base, row_bytes, ignore_eos, &best_id,
                              &best_val, &found, &has_nan);
    }
    for (unsigned i = 0u;
         i < sizeof(qwen_lm_probe_extra) / sizeof(qwen_lm_probe_extra[0]);
         i++) {
      qwen_lm_probe_eval_slot(b, qwen_lm_probe_extra[i], embd_base, row_bytes,
                              ignore_eos, &best_id, &best_val, &found,
                              &has_nan);
    }
    for (unsigned i = 0u; i < 4u; i++) {
      unsigned rid = qwen_lm_recent_ids[i];
      if (rid >= 32u) {
        qwen_lm_probe_eval_slot(b, rid, embd_base, row_bytes, ignore_eos,
                                &best_id, &best_val, &found, &has_nan);
      }
    }

    mv_lm_nan[b] = has_nan;
    if (found) {
      mv_lm_best_id[b] = best_id;
      mv_lm_best_val[b] = best_val;
      mv_lm_found[b] = 1;
      __atomic_store_n(&qwen_lm_shared_best_bits[b], as_u32(best_val),
                       __ATOMIC_RELAXED);
    } else {
      __atomic_store_n(&qwen_lm_shared_best_bits[b], 0xff800000u,
                       __ATOMIC_RELAXED);
    }

    // Immediate row-0 active_limit shrink if a probe token already beat draft[b].
    if (b >= p_start && b < p_end && mv_lm_draft_valid[b] && found) {
      unsigned dtok = mv_lm_draft_tok[b];
      float dval = mv_lm_draft_logit[b];
      if (best_id != dtok &&
          (best_val > dval || (best_val == dval && best_id < dtok))) {
        unsigned new_lim = b + 1u;
        unsigned old_lim =
            __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
        while (new_lim < old_lim) {
          if (__atomic_compare_exchange_n(&mv_lm_active_limit, &old_lim,
                                          new_lim, 1, __ATOMIC_RELAXED,
                                          __ATOMIC_RELAXED))
            break;
        }
      }
    }
  }
}

__attribute__((noinline)) static void
qwen_lm_screen_spec_worker(unsigned tid) {
  unsigned batch_n = mv_lm_batch_n;
  int ignore_eos = mv_lm_ignore_eos;
  const uint8_t *embd_base = weights_base + qwen_embeddings.offset;
  const size_t row_bytes = (size_t)QWEN_LM_SCREEN_NB * 210u;
  const QwenLmScreenRow *table = qwen_lm_screen_ptr;

  unsigned local_id[QUANT_SPEC_MAX_BATCH];
  float local_val[QUANT_SPEC_MAX_BATCH];
  int local_found[QUANT_SPEC_MAX_BATCH];
  int local_nan[QUANT_SPEC_MAX_BATCH];
  float thresh[16] __attribute__((aligned(64)));

  for (unsigned b = 0u; b < 16u; b++) {
    thresh[b] = qwen_lm_neg_inf_f32();
  }
  for (unsigned b = 0u; b < batch_n; b++) {
    local_id[b] = 0u;
    local_val[b] = -1e30f;
    local_found[b] = 0;
    local_nan[b] = 0;
    thresh[b] = as_float(
        __atomic_load_n(&qwen_lm_shared_best_bits[b], __ATOMIC_RELAXED));
  }

  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, QWEN_LM_SCREEN_VOCAB, 16u, 512u, &did_static,
                        &start, &end)) {
    unsigned cur_n = __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
    for (unsigned b = 0u; b < cur_n; b++) {
      float sb = as_float(
          __atomic_load_n(&qwen_lm_shared_best_bits[b], __ATOMIC_RELAXED));
      if (sb > thresh[b])
        thresh[b] = sb;
    }

    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      cur_n = __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
      const QwenLmScreenRow *srow = &table[r];
      const QwenLmScreenRow *next_srow =
          (r + 7u < end) ? &table[r + 4u] : (const QwenLmScreenRow *)0;

      if (cur_n == 1u) {
        unsigned mask = qwen_lm_screen_4rows_1tok_avx512(
            srow, next_srow, qwen_lm_act_xnorm[0], thresh[0]);
        if (__builtin_expect(mask != 0u, 0)) {
          while (mask) {
            unsigned k = (unsigned)__builtin_ctz(mask);
            mask &= mask - 1u;
            unsigned rid = r + k;
            float v = dot_q6_k_batch_slot_avx512_vnni(
                embd_base + (size_t)rid * row_bytes, QWEN_HIDDEN, 0u);
            if (v != v) {
              local_nan[0] = 1;
              continue;
            }
            if (ignore_eos && (rid == 248044u || rid == 248046u))
              continue;
            if (!local_found[0] || v > local_val[0] ||
                (v == local_val[0] && rid < local_id[0])) {
              local_val[0] = v;
              local_id[0] = rid;
              local_found[0] = 1;
              if (v > thresh[0]) {
                thresh[0] = v;
                qwen_lm_publish_shared_best(0u, v);
              }
            }
          }
        }
        continue;
      }

      uint64_t surv =
          qwen_lm_screen_4rows_spec_avx512(srow, next_srow, cur_n, thresh);
      if (__builtin_expect(surv != 0ull, 0)) {
        for (unsigned k = 0u; k < 4u; k++) {
          unsigned m = (unsigned)((surv >> (k * 16u)) & 0xffffu);
          if (!m)
            continue;
          unsigned rid = r + k;
          int skip_eos = ignore_eos && (rid == 248044u || rid == 248046u);
          const uint8_t *erow = embd_base + (size_t)rid * row_bytes;
          while (m) {
            unsigned b = (unsigned)__builtin_ctz(m);
            m &= m - 1u;
            float v = dot_q6_k_batch_slot_avx512_vnni(erow, QWEN_HIDDEN, b);
            if (v != v) {
              local_nan[b] = 1;
              continue;
            }
            if (skip_eos)
              continue;
            if (!local_found[b] || v > local_val[b] ||
                (v == local_val[b] && rid < local_id[b])) {
              local_val[b] = v;
              local_id[b] = rid;
              local_found[b] = 1;
              if (v > thresh[b]) {
                thresh[b] = v;
                qwen_lm_publish_shared_best(b, v);
              }
            }
          }
        }
        (void)qwen_lm_check_prune(cur_n, local_id, local_val, local_found);
      }
    }

    for (; r < end; r++) {
      cur_n = __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
      int skip_eos = ignore_eos && (r == 248044u || r == 248046u);
      const uint8_t *erow = embd_base + (size_t)r * row_bytes;
      for (unsigned b = 0u; b < cur_n; b++) {
        float v = dot_q6_k_batch_slot_avx512_vnni(erow, QWEN_HIDDEN, b);
        if (v != v) {
          local_nan[b] = 1;
          continue;
        }
        if (skip_eos)
          continue;
        if (!local_found[b] || v > local_val[b] ||
            (v == local_val[b] && r < local_id[b])) {
          local_val[b] = v;
          local_id[b] = r;
          local_found[b] = 1;
          if (v > thresh[b]) {
            thresh[b] = v;
            qwen_lm_publish_shared_best(b, v);
          }
        }
      }
      if (cur_n > 1u)
        (void)qwen_lm_check_prune(cur_n, local_id, local_val, local_found);
    }
  }

  while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
    __asm__ volatile("pause");
  }
  for (unsigned b = 0u; b < batch_n; b++) {
    if (local_nan[b])
      mv_lm_nan[b] = 1;
    if (local_found[b] &&
        (!mv_lm_found[b] || local_val[b] > mv_lm_best_val[b] ||
         (local_val[b] == mv_lm_best_val[b] &&
          local_id[b] < mv_lm_best_id[b]))) {
      mv_lm_best_val[b] = local_val[b];
      mv_lm_best_id[b] = local_id[b];
      mv_lm_found[b] = 1;
    }
  }
  __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
}
#endif // !AIAH_HOST_TEST

#endif // AIAH_METAL_KERNEL_QWEN35_LM_SCREEN_H
