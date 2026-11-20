// tvbox: flash attention over a Q8_0 KV cache, for long chats on in-order ARM (EXPERIMENT.md section 19). Stock code does, per q head
// and per context token: a dot product through a function pointer, expf, a full V dequantize and a V accumulate, about 1400 cycles,
// i.e. 0.21 ms per context token on Bonsai-8B: at 1000 tokens as much as the whole rest of the model. Here:
//  1. all K dots first, per KV head (K rows are shared by rk2 q heads and read once), in integer with sdot;
//  2. the softmax maximum M is then known up front, so rows with s < M + ln(eps) are skipped: no expf and no V work for them;
//  3. V accumulated for the survivors only.
// GGML_FA_EPS=0 keeps every row, same result as stock up to float rounding. GGML_FA_Q8=0 = stock.
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
static bool ggml_flash_attn_q8_tv(const ggml_compute_params * params, ggml_tensor * dst) {
    static const bool on = getenv("GGML_FA_Q8") == nullptr || atoi(getenv("GGML_FA_Q8")) != 0;
    static const float eps = getenv("GGML_FA_EPS") ? (float) atof(getenv("GGML_FA_EPS")) : 1e-4f;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    float scale = 1.0f, max_bias = 0.0f, softcap = 0.0f;
    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (float *) dst->op_params + 2, sizeof(float));
    if (!on || sinks || max_bias != 0.0f || softcap != 0.0f || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 ||
        k->ne[0] != v->ne[0] || k->ne[0] % 128 != 0 || q->ne[0] != k->ne[0] || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || k->ne[2] != v->ne[2] || q->ne[2] % k->ne[2] != 0) {
        return false;
    }
    const int ith = params->ith;
    const int64_t DK = k->ne[0], N = q->ne[1], n_head = q->ne[2], n_kv = k->ne[1], n_hkv = k->ne[2], rk = n_head / n_hkv;
    const int64_t nb_blk = DK / 32;
    GGML_ASSERT(nb_blk <= 16 && rk <= 16);
    const int64_t n_chunk = N * n_hkv;
    if (ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, 0);
    }
    ggml_barrier(params->threadpool);
    static thread_local std::vector<float> sv;
    sv.resize(n_kv * rk);
    const float ln_eps = eps > 0.0f ? logf(eps) : -INFINITY;
    ggml_from_float_t const q_from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    block_q8_0 qb[16][16];
    float32x4_t V[1024 / 4];
    GGML_ASSERT(DK <= 1024);
    while (true) {
        const int64_t c = ggml_threadpool_chunk_add(params->threadpool, 1);
        if (c >= n_chunk) {
            break;
        }
        const int64_t iq1 = c / n_hkv, ik2 = c % n_hkv;
        for (int64_t r = 0; r < rk; r++) {
            q_from_float((const float *) ((const char *) q->data + iq1 * q->nb[1] + (ik2 * rk + r) * q->nb[2]), qb[r], DK);
        }
        const ggml_fp16_t * mp0 = mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1]) : nullptr;
        const bool mask_per_head = mask && mask->ne[2] > 1;
        // 1. dots: rows ic x q heads r
        const char * k0 = (const char *) k->data + ik2 * k->nb[2];
        for (int64_t ic = 0; ic < n_kv; ic++) {
            const block_q8_0 * kb = (const block_q8_0 *) (k0 + ic * k->nb[1]);
            for (int64_t r = 0; r < rk; r++) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int64_t b = 0; b + 4 <= nb_blk; b += 4) {
                    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
                    #define FAQ8_B(S, B) S = vdotq_s32(S, vld1q_s8(kb[b + (B)].qs), vld1q_s8(qb[r][b + (B)].qs)); S = vdotq_s32(S, vld1q_s8(kb[b + (B)].qs + 16), vld1q_s8(qb[r][b + (B)].qs + 16));
                    FAQ8_B(s0, 0) FAQ8_B(s1, 1) FAQ8_B(s2, 2) FAQ8_B(s3, 3)
                    #undef FAQ8_B
                    const int32x4_t sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    const float dk[4] = { GGML_CPU_FP16_TO_FP32(kb[b].d), GGML_CPU_FP16_TO_FP32(kb[b + 1].d), GGML_CPU_FP16_TO_FP32(kb[b + 2].d), GGML_CPU_FP16_TO_FP32(kb[b + 3].d) };
                    const float dq[4] = { GGML_CPU_FP16_TO_FP32(qb[r][b].d), GGML_CPU_FP16_TO_FP32(qb[r][b + 1].d), GGML_CPU_FP16_TO_FP32(qb[r][b + 2].d), GGML_CPU_FP16_TO_FP32(qb[r][b + 3].d) };
                    acc = vfmaq_f32(acc, vmulq_f32(vld1q_f32(dk), vld1q_f32(dq)), vcvtq_f32_s32(sum));
                }
                sv[ic * rk + r] = vaddvq_f32(acc) * scale;
            }
        }
        // 2-3. per q head: maximum, survivors, V
        const char * v0 = (const char *) v->data + ik2 * v->nb[2];
        for (int64_t r = 0; r < rk; r++) {
            const int64_t h = ik2 * rk + r;
            const ggml_fp16_t * mp = mask_per_head ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] + (h % mask->ne[2]) * mask->nb[2]) : mp0;
            float M = -INFINITY;
            for (int64_t ic = 0; ic < n_kv; ic++) {
                float s = sv[ic * rk + r];
                if (mp) {
                    const float mv = GGML_CPU_FP16_TO_FP32(mp[ic]);
                    if (mv == -INFINITY) { sv[ic * rk + r] = -INFINITY; continue; }
                    s += mv;
                    sv[ic * rk + r] = s;
                }
                if (s > M) { M = s; }
            }
            float S = 0.0f;
            for (int i = 0; i < DK / 4; i++) { V[i] = vdupq_n_f32(0.0f); }
            const float t = M + ln_eps;
            for (int64_t ic = 0; ic < n_kv; ic++) {
                const float s = sv[ic * rk + r];
                if (!(s >= t) || s == -INFINITY) { continue; }
                const float vs = expf(s - M);
                S += vs;
                const block_q8_0 * vb = (const block_q8_0 *) (v0 + ic * v->nb[1]);
                for (int64_t b = 0; b < nb_blk; b++) {
                    const float w = vs * GGML_CPU_FP16_TO_FP32(vb[b].d);
                    const int8x16_t a0 = vld1q_s8(vb[b].qs), a1 = vld1q_s8(vb[b].qs + 16);
                    const int16x8_t a[4] = { vmovl_s8(vget_low_s8(a0)), vmovl_high_s8(a0), vmovl_s8(vget_low_s8(a1)), vmovl_high_s8(a1) };
                    float32x4_t * Vb = V + b * 8;
                    for (int j = 0; j < 4; j++) {
                        Vb[j * 2]     = vmlaq_n_f32(Vb[j * 2],     vcvtq_f32_s32(vmovl_s16(vget_low_s16(a[j]))),  w);
                        Vb[j * 2 + 1] = vmlaq_n_f32(Vb[j * 2 + 1], vcvtq_f32_s32(vmovl_high_s16(a[j])), w);
                    }
                }
            }
            const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
            float * out = (float *) ((char *) dst->data + (h + iq1 * dst->ne[1]) * dst->nb[1]);
            for (int i = 0; i < DK / 4; i++) { vst1q_f32(out + i * 4, vmulq_n_f32(V[i], S_inv)); }
        }
    }
    return true;
}
#else
static bool ggml_flash_attn_q8_tv(const ggml_compute_params *, ggml_tensor *) { return false; }
#endif
