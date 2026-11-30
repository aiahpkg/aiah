// tvbox patch: repacked 1-bit Q1_0 (PrismML Bonsai, group 128, w = d * (+1 | -1)) kernel for ARM dotprod
// without i8mm (Cortex-A55), against Q8_K activations.
// Upstream's Q1_0 path expands every 8 sign bits through a 256-entry table (a scalar load + vector insert per
// byte) before each vdot. Here the bits are stored as bit planes: one 16-byte vector holds 8 chunks of
// 4 rows x 4 weights, and vtstq_u8 against (1 << k) turns plane k straight into a 0 / -1 mask for
// vdotq_laneq. With T = sum over set bits of (-1) * a, the dot is d * (2 * sum_set a - sum a) = d * (-2T - S),
// S = the 128-group's activation sum (from bsums). Two NEON ops per 16 multiply-adds (gemv), no table.
//
// Compact scales: Bonsai's per-128 scales are all positive and within 0.44-1.0x of their row's largest
// (measured on 5 tensors of Bonsai-8B), so each is stored as 1 byte, d = dmin_row + q * dstep_row, with the two
// fp16 row parameters once per row: mean error 0.1 % of the scale, about fp16's own rounding. 17 bytes per 128
// weights instead of 18 (-5.6 %), which is what makes Bonsai-8B fit in this box's RAM.
// Layout, per group of 8 rows (q1tv_group_bytes = 32 + K/256 * 272 bytes):
//   ggml_half dmin[8], dstep[8]                   row j's scale parameters
//   then K/256 blocks of block_q1_0x8c:
//     d[g*8 + j]                    = row j's 8-bit scale code of 128-group g (g = 0, 1)
//     qs[(q*2 + h)*16 + jj*4 + i]   bit k = sign of row h*4 + jj, element 32q + 4k + i   (q = 0..7, k = 0..7)
struct block_q1_0x8c { uint8_t d[16]; uint8_t qs[256]; };
static_assert(sizeof(block_q1_0x8c) == 272, "q1_0x8c size");

static inline size_t q1tv_group_bytes(int64_t k) { return 32 + (size_t) (k / QK_K) * sizeof(block_q1_0x8c); }

static int repack_q1_0_to_q1x8_tv(struct ggml_tensor * t, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q1_0);
    const int nrow = ggml_nrows(t);
    const int nb128 = t->ne[0] / 128, nb = t->ne[0] / QK_K;
    GGML_ASSERT(data_size == (size_t) nrow * nb128 * sizeof(block_q1_0));
    if (t->ne[1] % 8 != 0 || t->ne[0] % QK_K != 0) {
        return -1;
    }
    const block_q1_0 * src = (const block_q1_0 *) data;
    uint8_t * dst = (uint8_t *) t->data;
    for (int r = 0; r < nrow; r += 8) {
        ggml_half * hdr = (ggml_half *) dst;
        float mn[8], st[8];
        for (int j = 0; j < 8; j++) {
            float lo = INFINITY, hi = -INFINITY;
            for (int b = 0; b < nb128; b++) {
                const float d = GGML_CPU_FP16_TO_FP32(src[(size_t) (r + j) * nb128 + b].d);
                lo = std::min(lo, d); hi = std::max(hi, d);
            }
            hdr[j]     = GGML_CPU_FP32_TO_FP16(lo);
            hdr[8 + j] = GGML_CPU_FP32_TO_FP16((hi - lo) / 255.0f);
            mn[j] = GGML_CPU_FP16_TO_FP32(hdr[j]);
            st[j] = GGML_CPU_FP16_TO_FP32(hdr[8 + j]);
        }
        block_q1_0x8c * out = (block_q1_0x8c *) (dst + 32);
        for (int b = 0; b < nb; b++) {
            block_q1_0x8c o;
            memset(o.qs, 0, sizeof o.qs);
            for (int j = 0; j < 8; j++) {
                for (int g = 0; g < 2; g++) {
                    const block_q1_0 * in = &src[(size_t) (r + j) * nb128 + b * 2 + g];
                    const float d = GGML_CPU_FP16_TO_FP32(in->d);
                    const int q = st[j] > 0 ? (int) lroundf((d - mn[j]) / st[j]) : 0;
                    o.d[g * 8 + j] = (uint8_t) std::max(0, std::min(255, q));
                    for (int m = 0; m < 128; m++) {
                        if (!((in->qs[m / 8] >> (m % 8)) & 1)) {
                            continue;
                        }
                        const int e = g * 128 + m, qq = e / 32, k = (e % 32) / 4, i = e % 4;
                        o.qs[(qq * 2 + j / 4) * 16 + (j % 4) * 4 + i] |= (uint8_t) (1u << k);
                    }
                }
            }
            out[b] = o;
        }
        dst += q1tv_group_bytes(t->ne[0]);
    }
    return 0;
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define Q1TV_M(B, K) vreinterpretq_s8_u8(vtstq_u8((B), vdupq_n_u8(1u << (K))))
// row scales of 128-group g of block w for rows 0-3 / 4-7: dmin + code * dstep
#define Q1TV_SCALES(W, G, D0, D1) \
    const uint16x8_t dq16 = vmovl_u8(vld1_u8((W).d + (G) * 8)); \
    const float32x4_t D0 = vfmaq_f32(mn0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(dq16))), st0); \
    const float32x4_t D1 = vfmaq_f32(mn1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(dq16))), st1);

static void ggml_gemv_q1_0_8x4_q8_K_tv(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(bs); GGML_UNUSED(nr);
    const int nb = n / QK_K;
    const block_q8_K * y = (const block_q8_K *) vy;
    for (int x = 0; x < nc / 8; x++) {
        const uint8_t * grp = (const uint8_t *) vx + (size_t) x * q1tv_group_bytes(n);
        const __fp16 * hdr = (const __fp16 *) grp;
        const float32x4_t mn0 = vcvt_f32_f16(vld1_f16(hdr)), mn1 = vcvt_f32_f16(vld1_f16(hdr + 4));
        const float32x4_t st0 = vcvt_f32_f16(vld1_f16(hdr + 8)), st1 = vcvt_f32_f16(vld1_f16(hdr + 12));
        const block_q1_0x8c * w = (const block_q1_0x8c *) (grp + 32);
        float32x4_t f0 = vdupq_n_f32(0), f1 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const int8_t * q8 = y[b].qs;
            const uint8_t * qs = w[b].qs;
            const float yd = y[b].d;
            for (int g = 0; g < 2; g++) {
                // 4 accumulator chains (even / odd bit planes) to hide the vdot latency
                int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0), e0 = vdupq_n_s32(0), e1 = vdupq_n_s32(0);
                for (int q = 4 * g; q < 4 * g + 4; q++) {
                    const int8x16_t a0 = vld1q_s8(q8 + 32 * q), a1 = vld1q_s8(q8 + 32 * q + 16);
                    const uint8x16_t b0 = vld1q_u8(qs + q * 32), b1 = vld1q_u8(qs + q * 32 + 16);
                    c0 = vdotq_laneq_s32(c0, Q1TV_M(b0, 0), a0, 0); c1 = vdotq_laneq_s32(c1, Q1TV_M(b1, 0), a0, 0);
                    e0 = vdotq_laneq_s32(e0, Q1TV_M(b0, 1), a0, 1); e1 = vdotq_laneq_s32(e1, Q1TV_M(b1, 1), a0, 1);
                    c0 = vdotq_laneq_s32(c0, Q1TV_M(b0, 2), a0, 2); c1 = vdotq_laneq_s32(c1, Q1TV_M(b1, 2), a0, 2);
                    e0 = vdotq_laneq_s32(e0, Q1TV_M(b0, 3), a0, 3); e1 = vdotq_laneq_s32(e1, Q1TV_M(b1, 3), a0, 3);
                    c0 = vdotq_laneq_s32(c0, Q1TV_M(b0, 4), a1, 0); c1 = vdotq_laneq_s32(c1, Q1TV_M(b1, 4), a1, 0);
                    e0 = vdotq_laneq_s32(e0, Q1TV_M(b0, 5), a1, 1); e1 = vdotq_laneq_s32(e1, Q1TV_M(b1, 5), a1, 1);
                    c0 = vdotq_laneq_s32(c0, Q1TV_M(b0, 6), a1, 2); c1 = vdotq_laneq_s32(c1, Q1TV_M(b1, 6), a1, 2);
                    e0 = vdotq_laneq_s32(e0, Q1TV_M(b0, 7), a1, 3); e1 = vdotq_laneq_s32(e1, Q1TV_M(b1, 7), a1, 3);
                }
                c0 = vaddq_s32(c0, e0); c1 = vaddq_s32(c1, e1);
                const int16x8_t bsv = vld1q_s16(y[b].bsums + 8 * g);
                const int32x4_t ys = vdupq_n_s32(vaddlvq_s16(bsv));
                // -2T - S
                const int32x4_t i0 = vnegq_s32(vaddq_s32(vshlq_n_s32(c0, 1), ys)), i1 = vnegq_s32(vaddq_s32(vshlq_n_s32(c1, 1), ys));
                Q1TV_SCALES(w[b], g, wd0, wd1)
                f0 = vfmaq_f32(f0, vmulq_n_f32(wd0, yd), vcvtq_f32_s32(i0));
                f1 = vfmaq_f32(f1, vmulq_n_f32(wd1, yd), vcvtq_f32_s32(i1));
            }
        }
        vst1q_f32(s + x * 8, f0);
        vst1q_f32(s + x * 8 + 4, f1);
    }
}

// gemm: 4 activation rows in the block_q8_Kx4 layout (elements 4c..4c+3 of the 4 rows = 16 bytes at qs + 16c,
// row r = lane r; bsums[(sb/4)*16 + r*4 + sb%4]). Each mask vector feeds 4 dot products.
static void ggml_gemm_q1_0_8x4_q8_K_tv(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;
    for (int yb = 0; yb < nr / 4; yb++) {
        const block_q8_Kx4 * a = (const block_q8_Kx4 *) vy + (size_t) yb * nb;
        for (int x = 0; x < nc / 8; x++) {
            const uint8_t * grp = (const uint8_t *) vx + (size_t) x * q1tv_group_bytes(n);
            const __fp16 * hdr = (const __fp16 *) grp;
            const float32x4_t mn0 = vcvt_f32_f16(vld1_f16(hdr)), mn1 = vcvt_f32_f16(vld1_f16(hdr + 4));
            const float32x4_t st0 = vcvt_f32_f16(vld1_f16(hdr + 8)), st1 = vcvt_f32_f16(vld1_f16(hdr + 12));
            const block_q1_0x8c * w = (const block_q1_0x8c *) (grp + 32);
            float32x4_t f[4][2];
            for (int r = 0; r < 4; r++) { f[r][0] = vdupq_n_f32(0); f[r][1] = vdupq_n_f32(0); }
            for (int b = 0; b < nb; b++) {
                const int8_t * q8 = a[b].qs;
                const uint8_t * qs = w[b].qs;
                for (int g = 0; g < 2; g++) {
                    int32x4_t c[4][2];
                    for (int r = 0; r < 4; r++) { c[r][0] = vdupq_n_s32(0); c[r][1] = vdupq_n_s32(0); }
                    for (int q = 4 * g; q < 4 * g + 4; q++) {
                        const uint8x16_t b0 = vld1q_u8(qs + q * 32), b1 = vld1q_u8(qs + q * 32 + 16);
#define Q1TV_G(K) { const int8x16_t m0 = Q1TV_M(b0, K), m1 = Q1TV_M(b1, K); const int8x16_t av = vld1q_s8(q8 + 16 * (8 * q + (K))); \
                        c[0][0] = vdotq_laneq_s32(c[0][0], m0, av, 0); c[0][1] = vdotq_laneq_s32(c[0][1], m1, av, 0); \
                        c[1][0] = vdotq_laneq_s32(c[1][0], m0, av, 1); c[1][1] = vdotq_laneq_s32(c[1][1], m1, av, 1); \
                        c[2][0] = vdotq_laneq_s32(c[2][0], m0, av, 2); c[2][1] = vdotq_laneq_s32(c[2][1], m1, av, 2); \
                        c[3][0] = vdotq_laneq_s32(c[3][0], m0, av, 3); c[3][1] = vdotq_laneq_s32(c[3][1], m1, av, 3); }
                        Q1TV_G(0) Q1TV_G(1) Q1TV_G(2) Q1TV_G(3) Q1TV_G(4) Q1TV_G(5) Q1TV_G(6) Q1TV_G(7)
#undef Q1TV_G
                    }
                    Q1TV_SCALES(w[b], g, wd0, wd1)
                    for (int r = 0; r < 4; r++) {
                        int32_t ysum = 0;
                        for (int sb = 8 * g; sb < 8 * g + 8; sb++) { ysum += a[b].bsums[(sb / 4) * 16 + r * 4 + sb % 4]; }
                        const int32x4_t ys = vdupq_n_s32(ysum);
                        const int32x4_t i0 = vnegq_s32(vaddq_s32(vshlq_n_s32(c[r][0], 1), ys));
                        const int32x4_t i1 = vnegq_s32(vaddq_s32(vshlq_n_s32(c[r][1], 1), ys));
                        f[r][0] = vfmaq_f32(f[r][0], vmulq_n_f32(wd0, a[b].d[r]), vcvtq_f32_s32(i0));
                        f[r][1] = vfmaq_f32(f[r][1], vmulq_n_f32(wd1, a[b].d[r]), vcvtq_f32_s32(i1));
                    }
                }
            }
            for (int r = 0; r < 4; r++) {
                vst1q_f32(s + (size_t) (yb * 4 + r) * bs + x * 8,     f[r][0]);
                vst1q_f32(s + (size_t) (yb * 4 + r) * bs + x * 8 + 4, f[r][1]);
            }
        }
    }
}
#undef Q1TV_SCALES
#undef Q1TV_M
#else
static void ggml_gemv_q1_0_8x4_q8_K_tv(int, float *, size_t, const void *, const void *, int, int) { GGML_ABORT("q1 8x4 needs dotprod"); }
static void ggml_gemm_q1_0_8x4_q8_K_tv(int, float *, size_t, const void *, const void *, int, int) { GGML_ABORT("q1 8x4 needs dotprod"); }
#endif
