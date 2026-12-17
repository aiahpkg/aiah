#ifndef AIAH_METAL_KERNEL_GEMMA4_C
#define AIAH_METAL_KERNEL_GEMMA4_C

#include "quant.h"
#include "batch_slots.h"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4

// Compile-time optional Gemma 4 E2B graph wired to Aiah's shared kernel
// fundamentals (core.h + quant.h + main.c). Zero bytes are emitted in default
// Qwen3.5 builds.
enum {
  GEMMA_HIDDEN = 1536,
  GEMMA_LAYERS = 35,
  GEMMA_LOCAL = 256,
  GEMMA_HEADS = 8,
  GEMMA_MAX_HEAD = 512,
  GEMMA_KV_LAYERS = 15,
  GEMMA_LOCAL_WINDOW = 512,
  GEMMA_LOCAL_LAYERS = 12,
  GEMMA_GLOBAL_LAYERS = 3,
  GEMMA_VOCAB = 262144,
  GEMMA_FFN_MAX = 12288,
};

typedef struct {
  Tensor attn_norm, attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v,
      attn_output, post_attention_norm, ffn_norm, ffn_up, ffn_gate, ffn_down,
      post_ffw_norm, inp_gate, proj, post_norm, layer_output_scale;
} GemmaLayer;

static GemmaLayer gemma_layers[GEMMA_LAYERS];
static Tensor g_embeddings, g_per_embeddings, g_per_projection, g_per_norm,
    g_frequencies, g_output_norm;
static float g_final_softcap = 30.0f;

static double g_rope_inv_local[GEMMA_LOCAL / 2];
static double g_rope_inv_global[128];
static int g_rope_inv_ready;

// Cached per-position sin/cos tables for 1-token decode (shared read-only
// across all 4 vCPUs and all 35 layers inside the single-epoch worker).
static float g_rope_sin_local[GEMMA_LOCAL / 2] __attribute__((aligned(64)));
static float g_rope_cos_local[GEMMA_LOCAL / 2] __attribute__((aligned(64)));
static float g_rope_sin_global[128] __attribute__((aligned(64)));
static float g_rope_cos_global[128] __attribute__((aligned(64)));
static unsigned g_rope_cache_pos;
static int g_rope_cache_valid;

// Batched activation buffers (slot 0 aliases single-token decode paths to
// keep total .bss lean, well below the 56 MiB sampler_logits boundary).
static float g_x_batch[AIAH_PREFILL_BATCH][GEMMA_HIDDEN]
    __attribute__((aligned(64)));
static float g_normed_batch[AIAH_PREFILL_BATCH][GEMMA_HIDDEN]
    __attribute__((aligned(64)));
static float g_tmp_batch[AIAH_PREFILL_BATCH][GEMMA_HIDDEN]
    __attribute__((aligned(64)));
static float g_per_input_batch[AIAH_PREFILL_BATCH][GEMMA_LAYERS * GEMMA_LOCAL]
    __attribute__((aligned(64)));
static float g_per_token_batch[AIAH_PREFILL_BATCH][GEMMA_LAYERS * GEMMA_LOCAL]
    __attribute__((aligned(64)));
static float g_q_batch[AIAH_PREFILL_BATCH][GEMMA_HEADS * GEMMA_MAX_HEAD]
    __attribute__((aligned(64)));
static float g_attended_batch[AIAH_PREFILL_BATCH][GEMMA_HEADS * GEMMA_MAX_HEAD]
    __attribute__((aligned(64)));
static float g_k_batch[AIAH_PREFILL_BATCH][GEMMA_MAX_HEAD]
    __attribute__((aligned(64)));
static float g_v_batch[AIAH_PREFILL_BATCH][GEMMA_MAX_HEAD]
    __attribute__((aligned(64)));
static float g_gate_batch[AIAH_PREFILL_BATCH][GEMMA_FFN_MAX]
    __attribute__((aligned(64)));
static float g_up_batch[AIAH_PREFILL_BATCH][GEMMA_FFN_MAX]
    __attribute__((aligned(64)));
static float vocab_logits[GEMMA_VOCAB] __attribute__((aligned(64)));

// Lightweight O(n * GEMMA_LOCAL_LAYERS) ring-window checkpoint for overwritten
// local SWA KV slots: enables both 0-ULP parallel attention across ring-window
// wrap-around boundaries and O(n) speculative rollback without copying the
// full 12 MiB ring buffer.
static float g_spec_local_k_save[GEMMA_LOCAL_LAYERS][AIAH_PREFILL_BATCH]
                                [GEMMA_LOCAL] __attribute__((aligned(64)));
static float g_spec_local_v_save[GEMMA_LOCAL_LAYERS][AIAH_PREFILL_BATCH]
                                [GEMMA_LOCAL] __attribute__((aligned(64)));
static unsigned g_spec_pos0;
static unsigned g_spec_n;
static int g_spec_valid;

#define g_x (g_x_batch[0])
#define g_normed (g_normed_batch[0])
#define g_tmp (g_tmp_batch[0])
#define g_per_input (g_per_input_batch[0])
#define g_per_token (g_per_token_batch[0])
#define g_q (g_q_batch[0])
#define g_attended (g_attended_batch[0])
#define g_gate (g_gate_batch[0])
#define g_up (g_up_batch[0])

static float *g_local_keys;   // [12][512][256]
static float *g_local_values; // [12][512][256]
static uint16_t *g_global_keys[GEMMA_GLOBAL_LAYERS];
static uint16_t *g_global_values[GEMMA_GLOBAL_LAYERS];
static uint8_t *g_local_ckpt_ptr;
static float *g_scores;
static unsigned g_scores_slots;
static unsigned g_active_context;

// 4-way continuous batching private RAM slots (1..AIAH_MAX_CONCURRENT_REQS):
// global KV shares Slot 0 [0..shared_prefix_len-1] zero-copy; local SWA ring
// buffers (12 MiB per slot) are snapshotted from Slot 0 via OP_SNAPSHOT_DN_SLOT.
#define GEMMA_RAM_CACHE_MAX_TOKENS 1024u
static float *g_slot_local_keys[AIAH_MAX_CONCURRENT_REQS];
static float *g_slot_local_values[AIAH_MAX_CONCURRENT_REQS];
static uint16_t *g_slot_global_keys[AIAH_MAX_CONCURRENT_REQS]
                                   [GEMMA_GLOBAL_LAYERS];
static uint16_t *g_slot_global_values[AIAH_MAX_CONCURRENT_REQS]
                                     [GEMMA_GLOBAL_LAYERS];
static unsigned g_slot_max_tokens;
static int g_ram_cache_ready;
static MultiReqSpecPlan g_mrs_last_plan;

#define GEMMA_LOCAL_CACHE_BYTES                                                \
  ((size_t)GEMMA_LOCAL_LAYERS * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL * sizeof(float))

static inline int model_end_of_generation(unsigned id) {
  return aiah_is_eos_id(id);
}

static inline unsigned model_vocab_size(void) { return GEMMA_VOCAB; }

static inline float gemma_gelu(float v) {
  float z = 1.5957691216f * v * (1.0f + 0.044715f * v * v);
  if (z < -16.0f)
    return 0.0f;
  if (z > 16.0f)
    return v;
  return v / (1.0f + exponential(-z));
}

static inline float gemma_apply_softcap(float v) {
  if (g_final_softcap <= 0.0f || v != v)
    return v;
  float sc = v / g_final_softcap;
  if (sc > 10.0f)
    return g_final_softcap;
  if (sc < -10.0f)
    return -g_final_softcap;
  float e = exponential(2.0f * sc);
  return g_final_softcap * ((e - 1.0f) / (e + 1.0f));
}

// ---------------------------------------------------------------------------
// Vectorized AVX-512 / AVX2 math, activation, norm, and attention primitives
// ---------------------------------------------------------------------------
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
gemma_rms_unit_avx512(float *out, const float *in, unsigned n) {
  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  unsigned i = 0u;
  for (; i + 32u <= n; i += 32u) {
    __m512 v0 = _mm512_loadu_ps(in + i);
    __m512 v1 = _mm512_loadu_ps(in + i + 16u);
    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
    acc1 = _mm512_fmadd_ps(v1, v1, acc1);
  }
  for (; i + 16u <= n; i += 16u) {
    __m512 v0 = _mm512_loadu_ps(in + i);
    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
  }
  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  for (; i < n; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)n + 1e-6f);
  __m512 vinv = _mm512_set1_ps(inv);
  i = 0u;
  for (; i + 16u <= n; i += 16u)
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(in + i), vinv));
  for (; i < n; i++)
    out[i] = in[i] * inv;
}

__attribute__((target("avx2,fma"))) static void
gemma_rms_unit_avx2(float *out, const float *in, unsigned n) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with gemma_rms_unit_avx512).
  __m256 acc0_lo = _mm256_setzero_ps();
  __m256 acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps();
  __m256 acc1_hi = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 32u <= n; i += 32u) {
    __m256 v0l = _mm256_loadu_ps(in + i + 0u);
    __m256 v0h = _mm256_loadu_ps(in + i + 8u);
    __m256 v1l = _mm256_loadu_ps(in + i + 16u);
    __m256 v1h = _mm256_loadu_ps(in + i + 24u);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
    acc1_lo = _mm256_fmadd_ps(v1l, v1l, acc1_lo);
    acc1_hi = _mm256_fmadd_ps(v1h, v1h, acc1_hi);
  }
  for (; i + 16u <= n; i += 16u) {
    __m256 v0l = _mm256_loadu_ps(in + i + 0u);
    __m256 v0h = _mm256_loadu_ps(in + i + 8u);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
  }
  __m256 s_lo = _mm256_add_ps(acc0_lo, acc1_lo);
  __m256 s_hi = _mm256_add_ps(acc0_hi, acc1_hi);
  float sum = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
  for (; i < n; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)n + 1e-6f);
  __m256 vinv = _mm256_set1_ps(inv);
  i = 0u;
  for (; i + 8u <= n; i += 8u)
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(in + i), vinv));
  for (; i < n; i++)
    out[i] = in[i] * inv;
}

__attribute__((target("avx512f,fma"))) static void
gemma_gelu_mul_avx512(float *dst, const float *gate, const float *up,
                      unsigned n) {
  const __m512 c_1595 = _mm512_set1_ps(1.5957691216f);
  const __m512 c_0447 = _mm512_set1_ps(0.044715f);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  const __m512 neg16 = _mm512_set1_ps(-16.0f);
  const __m512 pos16 = _mm512_set1_ps(16.0f);
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m512 v = _mm512_loadu_ps(gate + i);
    __m512 u = _mm512_loadu_ps(up + i);
    __m512 v2 = _mm512_mul_ps(v, v);
    __m512 inner = _mm512_add_ps(one, _mm512_mul_ps(c_0447, v2));
    __m512 z = _mm512_mul_ps(_mm512_mul_ps(c_1595, v), inner);
    __mmask16 lo_m = _mm512_cmp_ps_mask(z, neg16, _CMP_LT_OQ);
    __mmask16 hi_m = _mm512_cmp_ps_mask(z, pos16, _CMP_GT_OQ);
    __m512 zc = _mm512_min_ps(_mm512_max_ps(z, neg16), pos16);
    __m512 e = exp_avx512(_mm512_sub_ps(zero, zc));
    __m512 g = _mm512_div_ps(v, _mm512_add_ps(one, e));
    g = _mm512_mask_mov_ps(g, lo_m, zero);
    g = _mm512_mask_mov_ps(g, hi_m, v);
    _mm512_storeu_ps(dst + i, _mm512_mul_ps(g, u));
  }
  for (; i < n; i++)
    dst[i] = gemma_gelu(gate[i]) * up[i];
}

__attribute__((target("avx2,fma"))) static void
gemma_gelu_mul_avx2(float *dst, const float *gate, const float *up,
                    unsigned n) {
  const __m256 c_1595 = _mm256_set1_ps(1.5957691216f);
  const __m256 c_0447 = _mm256_set1_ps(0.044715f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 neg16 = _mm256_set1_ps(-16.0f);
  const __m256 pos16 = _mm256_set1_ps(16.0f);
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m256 v = _mm256_loadu_ps(gate + i);
    __m256 u = _mm256_loadu_ps(up + i);
    __m256 v2 = _mm256_mul_ps(v, v);
    __m256 inner = _mm256_add_ps(one, _mm256_mul_ps(c_0447, v2));
    __m256 z = _mm256_mul_ps(_mm256_mul_ps(c_1595, v), inner);
    __m256 lo_m = _mm256_cmp_ps(z, neg16, _CMP_LT_OQ);
    __m256 hi_m = _mm256_cmp_ps(z, pos16, _CMP_GT_OQ);
    __m256 zc = _mm256_min_ps(_mm256_max_ps(z, neg16), pos16);
    __m256 e = exp_avx2(_mm256_sub_ps(zero, zc));
    __m256 g = _mm256_div_ps(v, _mm256_add_ps(one, e));
    g = _mm256_blendv_ps(g, zero, lo_m);
    g = _mm256_blendv_ps(g, v, hi_m);
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(g, u));
  }
  for (; i < n; i++)
    dst[i] = gemma_gelu(gate[i]) * up[i];
}

__attribute__((target("avx512f,fma"))) static void
gemma_apply_softcap_vec_avx512(float *buf, unsigned n, float cap) {
  const __m512 vcap = _mm512_set1_ps(cap);
  const __m512 vncap = _mm512_set1_ps(-cap);
  const __m512 pos10 = _mm512_set1_ps(10.0f);
  const __m512 neg10 = _mm512_set1_ps(-10.0f);
  const __m512 two = _mm512_set1_ps(2.0f);
  const __m512 one = _mm512_set1_ps(1.0f);
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m512 v = _mm512_loadu_ps(buf + i);
    __mmask16 is_nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    __m512 sc = _mm512_div_ps(v, vcap);
    __mmask16 hi_m = _mm512_cmp_ps_mask(sc, pos10, _CMP_GT_OQ);
    __mmask16 lo_m = _mm512_cmp_ps_mask(sc, neg10, _CMP_LT_OQ);
    __m512 scc = _mm512_min_ps(_mm512_max_ps(sc, neg10), pos10);
    __m512 e = exp_avx512(_mm512_mul_ps(two, scc));
    __m512 res = _mm512_mul_ps(
        vcap, _mm512_div_ps(_mm512_sub_ps(e, one), _mm512_add_ps(e, one)));
    res = _mm512_mask_mov_ps(res, hi_m, vcap);
    res = _mm512_mask_mov_ps(res, lo_m, vncap);
    res = _mm512_mask_mov_ps(res, is_nan, v);
    _mm512_storeu_ps(buf + i, res);
  }
  for (; i < n; i++)
    buf[i] = gemma_apply_softcap(buf[i]);
}

__attribute__((target("avx2,fma"))) static void
gemma_apply_softcap_vec_avx2(float *buf, unsigned n, float cap) {
  const __m256 vcap = _mm256_set1_ps(cap);
  const __m256 vncap = _mm256_set1_ps(-cap);
  const __m256 pos10 = _mm256_set1_ps(10.0f);
  const __m256 neg10 = _mm256_set1_ps(-10.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 one = _mm256_set1_ps(1.0f);
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m256 v = _mm256_loadu_ps(buf + i);
    __m256 is_nan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    __m256 sc = _mm256_div_ps(v, vcap);
    __m256 hi_m = _mm256_cmp_ps(sc, pos10, _CMP_GT_OQ);
    __m256 lo_m = _mm256_cmp_ps(sc, neg10, _CMP_LT_OQ);
    __m256 scc = _mm256_min_ps(_mm256_max_ps(sc, neg10), pos10);
    __m256 e = exp_avx2(_mm256_mul_ps(two, scc));
    __m256 res = _mm256_mul_ps(
        vcap, _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one)));
    res = _mm256_blendv_ps(res, vcap, hi_m);
    res = _mm256_blendv_ps(res, vncap, lo_m);
    res = _mm256_blendv_ps(res, v, is_nan);
    _mm256_storeu_ps(buf + i, res);
  }
  for (; i < n; i++)
    buf[i] = gemma_apply_softcap(buf[i]);
}

__attribute__((target("avx512f"))) static void
gemma_vec_add_avx512(float *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u)
    _mm512_storeu_ps(
        dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
  for (; i < n; i++)
    dst[i] += src[i];
}

__attribute__((target("avx2"))) static void
gemma_vec_add_avx2(float *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u)
    _mm256_storeu_ps(
        dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
  for (; i < n; i++)
    dst[i] += src[i];
}

__attribute__((target("avx512f"))) static void
gemma_vec_add_scale_avx512(float *dst, const float *src, float scale,
                           unsigned n) {
  __m512 vs = _mm512_set1_ps(scale);
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m512 sum = _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i));
    _mm512_storeu_ps(dst + i, _mm512_mul_ps(sum, vs));
  }
  for (; i < n; i++)
    dst[i] = (dst[i] + src[i]) * scale;
}

__attribute__((target("avx2"))) static void
gemma_vec_add_scale_avx2(float *dst, const float *src, float scale,
                         unsigned n) {
  __m256 vs = _mm256_set1_ps(scale);
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m256 sum = _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i));
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(sum, vs));
  }
  for (; i < n; i++)
    dst[i] = (dst[i] + src[i]) * scale;
}

__attribute__((target("avx512f,f16c"))) static void
gemma_store_f16_avx512(uint16_t *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m256i h = _mm512_cvtps_ph(_mm512_loadu_ps(src + i),
                                _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_si256((__m256i *)(dst + i), h);
  }
  for (; i < n; i++)
    dst[i] = float_half(src[i]);
}

__attribute__((target("avx2,f16c"))) static void
gemma_store_f16_avx2(uint16_t *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128((__m128i *)(dst + i), h);
  }
  for (; i < n; i++)
    dst[i] = float_half(src[i]);
}

__attribute__((target("avx512f,f16c"))) static void
gemma_round_f16_to_f32_avx512(float *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m256i h = _mm512_cvtps_ph(_mm512_loadu_ps(src + i),
                                _MM_FROUND_TO_NEAREST_INT);
    _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h));
  }
  for (; i < n; i++)
    dst[i] = half_value[float_half(src[i])];
}

__attribute__((target("avx2,f16c"))) static void
gemma_round_f16_to_f32_avx2(float *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
  }
  for (; i < n; i++)
    dst[i] = half_value[float_half(src[i])];
}

__attribute__((target("avx512f"))) static void
gemma_rope_apply_avx512(float *v, unsigned half, unsigned rot,
                        const float *sin_tbl, const float *cos_tbl) {
  unsigned i = 0u;
  for (; i + 16u <= rot; i += 16u) {
    __m512 a = _mm512_loadu_ps(v + i);
    __m512 b = _mm512_loadu_ps(v + i + half);
    __m512 s = _mm512_loadu_ps(sin_tbl + i);
    __m512 c = _mm512_loadu_ps(cos_tbl + i);
    _mm512_storeu_ps(v + i,
                     _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s)));
    _mm512_storeu_ps(v + i + half,
                     _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c)));
  }
  for (; i < rot; i++) {
    float a = v[i], b = v[i + half], s = sin_tbl[i], c = cos_tbl[i];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
  }
}

__attribute__((target("avx2"))) static void
gemma_rope_apply_avx2(float *v, unsigned half, unsigned rot,
                      const float *sin_tbl, const float *cos_tbl) {
  unsigned i = 0u;
  for (; i + 8u <= rot; i += 8u) {
    __m256 a = _mm256_loadu_ps(v + i);
    __m256 b = _mm256_loadu_ps(v + i + half);
    __m256 s = _mm256_loadu_ps(sin_tbl + i);
    __m256 c = _mm256_loadu_ps(cos_tbl + i);
    _mm256_storeu_ps(v + i,
                     _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
    _mm256_storeu_ps(v + i + half,
                     _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)));
  }
  for (; i < rot; i++) {
    float a = v[i], b = v[i + half], s = sin_tbl[i], c = cos_tbl[i];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
  }
}

__attribute__((target("avx512f,fma"))) static float
gemma_dot_f32_avx512(const float *a, const float *b, unsigned n) {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  unsigned d = 0u;
  for (; d + 32u <= n; d += 32u) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d + 16u),
                         _mm512_loadu_ps(b + d + 16u), s1);
  }
  for (; d + 16u <= n; d += 16u)
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), s0);
  float dot = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
  for (; d < n; d++)
    dot += a[d] * b[d];
  return dot;
}

__attribute__((target("avx2,fma"))) static float
gemma_dot_f32_avx2(const float *a, const float *b, unsigned n) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with gemma_dot_f32_avx512).
  __m256 s0_lo = _mm256_setzero_ps();
  __m256 s0_hi = _mm256_setzero_ps();
  __m256 s1_lo = _mm256_setzero_ps();
  __m256 s1_hi = _mm256_setzero_ps();
  unsigned d = 0u;
  for (; d + 32u <= n; d += 32u) {
    s0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 0u),
                            _mm256_loadu_ps(b + d + 0u), s0_lo);
    s0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8u),
                            _mm256_loadu_ps(b + d + 8u), s0_hi);
    s1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16u),
                            _mm256_loadu_ps(b + d + 16u), s1_lo);
    s1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24u),
                            _mm256_loadu_ps(b + d + 24u), s1_hi);
  }
  for (; d + 16u <= n; d += 16u) {
    s0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 0u),
                            _mm256_loadu_ps(b + d + 0u), s0_lo);
    s0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8u),
                            _mm256_loadu_ps(b + d + 8u), s0_hi);
  }
  __m256 s_lo = _mm256_add_ps(s0_lo, s1_lo);
  __m256 s_hi = _mm256_add_ps(s0_hi, s1_hi);
  float dot = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
  for (; d < n; d++)
    dot += a[d] * b[d];
  return dot;
}

__attribute__((target("avx512f,fma,f16c"))) static float
gemma_dot_f16_avx512(const float *q, const uint16_t *k, unsigned n) {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  unsigned d = 0u;
  for (; d + 32u <= n; d += 32u) {
    __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d)));
    __m512 k1 =
        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d + 16u)));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), k0, s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d + 16u), k1, s1);
  }
  for (; d + 16u <= n; d += 16u) {
    __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d)));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), k0, s0);
  }
  float dot = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
  for (; d < n; d++)
    dot += q[d] * half_value[k[d]];
  return dot;
}

__attribute__((target("avx2,fma,f16c"))) static float
gemma_dot_f16_avx2(const float *q, const uint16_t *k, unsigned n) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with gemma_dot_f16_avx512).
  __m256 s0_lo = _mm256_setzero_ps();
  __m256 s0_hi = _mm256_setzero_ps();
  __m256 s1_lo = _mm256_setzero_ps();
  __m256 s1_hi = _mm256_setzero_ps();
  unsigned d = 0u;
  for (; d + 32u <= n; d += 32u) {
    __m256 k0l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0u)));
    __m256 k0h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8u)));
    __m256 k1l =
        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 16u)));
    __m256 k1h =
        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 24u)));
    s0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 0u), k0l, s0_lo);
    s0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8u), k0h, s0_hi);
    s1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 16u), k1l, s1_lo);
    s1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 24u), k1h, s1_hi);
  }
  for (; d + 16u <= n; d += 16u) {
    __m256 k0l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0u)));
    __m256 k0h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8u)));
    s0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 0u), k0l, s0_lo);
    s0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8u), k0h, s0_hi);
  }
  __m256 s_lo = _mm256_add_ps(s0_lo, s1_lo);
  __m256 s_hi = _mm256_add_ps(s0_hi, s1_hi);
  float dot = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
  for (; d < n; d++)
    dot += q[d] * half_value[k[d]];
  return dot;
}

__attribute__((target("avx512f,fma"))) static void
gemma_axpy_f32_avx512(float *o, const float *v, float w, unsigned n) {
  __m512 vw = _mm512_set1_ps(w);
  unsigned d = 0u;
  for (; d + 32u <= n; d += 32u) {
    _mm512_storeu_ps(
        o + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + d), _mm512_loadu_ps(o + d)));
    _mm512_storeu_ps(o + d + 16u,
                     _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + d + 16u),
                                     _mm512_loadu_ps(o + d + 16u)));
  }
  for (; d + 16u <= n; d += 16u)
    _mm512_storeu_ps(
        o + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + d), _mm512_loadu_ps(o + d)));
  for (; d < n; d++)
    o[d] += w * v[d];
}

__attribute__((target("avx2,fma"))) static void
gemma_axpy_f32_avx2(float *o, const float *v, float w, unsigned n) {
  __m256 vw = _mm256_set1_ps(w);
  unsigned d = 0u;
  for (; d + 16u <= n; d += 16u) {
    _mm256_storeu_ps(
        o + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(o + d)));
    _mm256_storeu_ps(o + d + 8u,
                     _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d + 8u),
                                     _mm256_loadu_ps(o + d + 8u)));
  }
  for (; d + 8u <= n; d += 8u)
    _mm256_storeu_ps(
        o + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(o + d)));
  for (; d < n; d++)
    o[d] += w * v[d];
}

__attribute__((target("avx512f,fma,f16c"))) static void
gemma_axpy_f16_avx512(float *o, const uint16_t *v, float w, unsigned n) {
  __m512 vw = _mm512_set1_ps(w);
  unsigned d = 0u;
  for (; d + 32u <= n; d += 32u) {
    __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v + d)));
    __m512 v1 =
        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v + d + 16u)));
    _mm512_storeu_ps(o + d, _mm512_fmadd_ps(vw, v0, _mm512_loadu_ps(o + d)));
    _mm512_storeu_ps(o + d + 16u,
                     _mm512_fmadd_ps(vw, v1, _mm512_loadu_ps(o + d + 16u)));
  }
  for (; d + 16u <= n; d += 16u) {
    __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v + d)));
    _mm512_storeu_ps(o + d, _mm512_fmadd_ps(vw, v0, _mm512_loadu_ps(o + d)));
  }
  for (; d < n; d++)
    o[d] += w * half_value[v[d]];
}

__attribute__((target("avx2,fma,f16c"))) static void
gemma_axpy_f16_avx2(float *o, const uint16_t *v, float w, unsigned n) {
  __m256 vw = _mm256_set1_ps(w);
  unsigned d = 0u;
  for (; d + 16u <= n; d += 16u) {
    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
    __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d + 8u)));
    _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(o + d)));
    _mm256_storeu_ps(o + d + 8u,
                     _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(o + d + 8u)));
  }
  for (; d + 8u <= n; d += 8u) {
    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
    _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(o + d)));
  }
  for (; d < n; d++)
    o[d] += w * half_value[v[d]];
}

__attribute__((target("avx512f,fma"))) static float
gemma_softmax_exp_avx512(float *scores, unsigned len, float max_s) {
  __m512 vmax = _mm512_set1_ps(max_s);
  __m512 vsum = _mm512_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= len; i += 16u) {
    __m512 e = exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + i), vmax));
    _mm512_storeu_ps(scores + i, e);
    vsum = _mm512_add_ps(vsum, e);
  }
  float sum = _mm512_reduce_add_ps(vsum);
  for (; i < len; i++) {
    float e = exponential(scores[i] - max_s);
    scores[i] = e;
    sum += e;
  }
  return sum;
}

__attribute__((target("avx2,fma"))) static float
gemma_softmax_exp_avx2(float *scores, unsigned len, float max_s) {
  // 2x8-wide stride-16 loop emulates the exact 16-wide AVX-512 reduction tree
  // and tail boundary (0-ULP bit-exact with gemma_softmax_exp_avx512).
  __m256 vmax = _mm256_set1_ps(max_s);
  __m256 vsum_lo = _mm256_setzero_ps();
  __m256 vsum_hi = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= len; i += 16u) {
    __m256 el = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + i + 0u), vmax));
    __m256 eh = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + i + 8u), vmax));
    _mm256_storeu_ps(scores + i + 0u, el);
    _mm256_storeu_ps(scores + i + 8u, eh);
    vsum_lo = _mm256_add_ps(vsum_lo, el);
    vsum_hi = _mm256_add_ps(vsum_hi, eh);
  }
  float sum = hsum8_ps_core(_mm256_add_ps(vsum_lo, vsum_hi));
  for (; i < len; i++) {
    float e = exponential(scores[i] - max_s);
    scores[i] = e;
    sum += e;
  }
  return sum;
}
#endif // !AIAH_HOST_TEST

static inline void gemma_rms(float *out, const float *in, unsigned n,
                             const float *w) {
  if (w) {
    rms_norm(out, in, w, n, 1e-6f);
    return;
  }
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 32u) {
    gemma_rms_unit_avx512(out, in, n);
    return;
  }
  if (use_avx2 && use_fma && n >= 32u) {
    gemma_rms_unit_avx2(out, in, n);
    return;
  }
#endif
  float sum = 0.0f;
  for (unsigned i = 0u; i < n; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)n + 1e-6f);
  for (unsigned i = 0u; i < n; i++)
    out[i] = in[i] * inv;
}

static inline void gemma_gelu_mul(float *dst, const float *gate,
                                  const float *up, unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    gemma_gelu_mul_avx512(dst, gate, up, n);
    return;
  }
  if (use_avx2 && use_fma && n >= 8u) {
    gemma_gelu_mul_avx2(dst, gate, up, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] = gemma_gelu(gate[i]) * up[i];
}

static inline void gemma_apply_softcap_vec(float *buf, unsigned n) {
  if (g_final_softcap <= 0.0f)
    return;
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    gemma_apply_softcap_vec_avx512(buf, n, g_final_softcap);
    return;
  }
  if (use_avx2 && use_fma && n >= 8u) {
    gemma_apply_softcap_vec_avx2(buf, n, g_final_softcap);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    buf[i] = gemma_apply_softcap(buf[i]);
}

static inline void gemma_vec_add(float *dst, const float *src, unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    gemma_vec_add_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && n >= 8u) {
    gemma_vec_add_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] += src[i];
}

static inline void gemma_vec_add_scale(float *dst, const float *src,
                                       float scale, unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    gemma_vec_add_scale_avx512(dst, src, scale, n);
    return;
  }
  if (use_avx2 && n >= 8u) {
    gemma_vec_add_scale_avx2(dst, src, scale, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] = (dst[i] + src[i]) * scale;
}

static inline void gemma_store_f16_vec(uint16_t *dst, const float *src,
                                       unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    gemma_store_f16_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && use_f16c && n >= 8u) {
    gemma_store_f16_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] = float_half(src[i]);
}

static inline void gemma_round_f16_to_f32_vec(float *dst, const float *src,
                                              unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    gemma_round_f16_to_f32_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && use_f16c && n >= 8u) {
    gemma_round_f16_to_f32_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] = half_value[float_half(src[i])];
}

static void gemma_dequant_row(Tensor t, unsigned row, float *out) {
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = tensor_row_bytes(t.width, t.type) * 4u;
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(weights_base + t.offset +
                              (size_t)(row >> 2) * tile_bytes);
    dequant_row_q4_0_4x8(blks, row & 3u, out, t.width);
    return;
  }
  const uint8_t *p = tensor_row_addr(t, row);
  if (t.type == GGML_TYPE_Q4_0) {
    dequant_row_q4_0(p, out, t.width);
  } else if (t.type == GGML_TYPE_Q8_0) {
    for (unsigned i = 0u; i < t.width; i += 32u) {
      uint16_t d_bits;
      __builtin_memcpy(&d_bits, p, sizeof(d_bits));
      float d = half_value[d_bits];
      const int8_t *qs = (const int8_t *)(p + 2);
      for (unsigned j = 0u; j < 32u; j++)
        out[i + j] = (float)qs[j] * d;
      p += 34;
    }
  } else if (t.type == GGML_TYPE_BF16) {
    const uint16_t *w = (const uint16_t *)p;
    for (unsigned i = 0u; i < t.width; i++)
      out[i] = as_float((uint32_t)w[i] << 16);
  } else {
    fail();
  }
}

static void gemma_init_rope_inv(void) {
  const float *freqs = g_frequencies.width ? tensor_f32(g_frequencies) : 0;
  for (unsigned i = 0u; i < GEMMA_LOCAL / 2u; i++) {
    g_rope_inv_local[i] =
        (double)power_d(10000.0, -(double)(2u * i) / (double)GEMMA_LOCAL);
  }
  for (unsigned i = 0u; i < 128u; i++) {
    g_rope_inv_global[i] =
        freqs ? (1.0 / (double)freqs[i])
              : (double)power_d(1000000.0, -(double)(2u * i) / 256.0);
  }
  g_rope_inv_ready = 1;
}

static void gemma_prepare_rope_cache(unsigned pos) {
  if (!g_rope_inv_ready)
    gemma_init_rope_inv();
  double p = (double)pos;
  for (unsigned i = 0u; i < GEMMA_LOCAL / 2u; i++)
    sincos_f(p * g_rope_inv_local[i], &g_rope_sin_local[i],
             &g_rope_cos_local[i]);
  for (unsigned i = 0u; i < 128u; i++)
    sincos_f(p * g_rope_inv_global[i], &g_rope_sin_global[i],
             &g_rope_cos_global[i]);
  g_rope_cache_pos = pos;
  g_rope_cache_valid = 1;
}

static void gemma_register_tensor(const char *name, Tensor t) {
#define BIND(key, dest)                                                        \
  if (str_equals(name, key ".weight")) {                                       \
    dest = t;                                                                  \
    return;                                                                    \
  }
  if (name[0] == 'b' && name[1] == 'l' && name[2] == 'k' && name[3] == '.') {
    name += 4;
    unsigned n = 0;
    while (*name >= '0' && *name <= '9')
      n = n * 10u + (unsigned)(*name++ - '0');
    if (*name++ != '.' || n >= GEMMA_LAYERS)
      fail();
    GemmaLayer *l = &gemma_layers[n];
    BIND("attn_norm", l->attn_norm);
    BIND("attn_q", l->attn_q);
    BIND("attn_q_norm", l->attn_q_norm);
    BIND("attn_k", l->attn_k);
    BIND("attn_k_norm", l->attn_k_norm);
    BIND("attn_v", l->attn_v);
    BIND("attn_output", l->attn_output);
    BIND("post_attention_norm", l->post_attention_norm);
    BIND("ffn_norm", l->ffn_norm);
    BIND("ffn_up", l->ffn_up);
    BIND("ffn_gate", l->ffn_gate);
    BIND("ffn_down", l->ffn_down);
    BIND("post_ffw_norm", l->post_ffw_norm);
    BIND("inp_gate", l->inp_gate);
    BIND("proj", l->proj);
    BIND("post_norm", l->post_norm);
    BIND("layer_output_scale", l->layer_output_scale);
  } else {
    BIND("token_embd", g_embeddings);
    BIND("per_layer_token_embd", g_per_embeddings);
    BIND("per_layer_model_proj", g_per_projection);
    BIND("per_layer_proj_norm", g_per_norm);
    BIND("rope_freqs", g_frequencies);
    BIND("output_norm", g_output_norm);
  }
#undef BIND
  fail();
}

static void model_index(void) {
  gguf_cursor = 0;
  if (gguf_u32() != 0x46554747u || gguf_u32() != 3u)
    fail();
  uint64_t nt = gguf_u64();
  uint64_t nk = gguf_u64();
  for (uint64_t i = 0; i < nk; i++) {
    uint32_t klen;
    uint64_t kat = gguf_string_pos(&klen);
    uint32_t type = gguf_u32();
    if (model_string_is(kat, klen, "gemma4.final_logit_softcapping") &&
        type == 6u) {
      g_final_softcap = as_float(gguf_u32());
    } else {
      gguf_skip(type);
    }
  }
  for (uint64_t i = 0; i < nt; i++) {
    uint32_t len;
    uint64_t at = gguf_string_pos(&len);
    char name[96];
    if (!len || len >= sizeof(name))
      fail();
    for (uint32_t j = 0; j < len; j++)
      name[j] = (char)model_mem[at + j];
    name[len] = 0;
    uint32_t dims = gguf_u32();
    if (dims != 1u && dims != 2u)
      fail();
    Tensor t = {0};
    t.width = (uint32_t)gguf_u64();
    t.rows = dims == 2u ? (uint32_t)gguf_u64() : 1u;
    t.type = gguf_u32();
    t.offset = gguf_u64();
    gemma_register_tensor(name, t);
  }
  weights_base = model_mem + ((gguf_cursor + 31ull) & ~31ull);
  gemma_init_rope_inv();
}

static void gemma_fault_worker(void) {
  for (;;) {
    unsigned i = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (i >= GEMMA_LAYERS)
      break;
    const GemmaLayer *l = &gemma_layers[i];
    fault_tensor(l->attn_q);
    fault_tensor(l->attn_k);
    fault_tensor(l->attn_v);
    fault_tensor(l->attn_output);
    fault_tensor(l->ffn_up);
    fault_tensor(l->ffn_gate);
    fault_tensor(l->ffn_down);
    fault_tensor(l->inp_gate);
    fault_tensor(l->proj);
  }
}

static void model_fault_weights(void) {
  fault_tensor(g_embeddings);
  fault_tensor(g_per_projection);
  run_parallel(gemma_fault_worker);
}

static void model_init_cache(uintptr_t storage_base, size_t storage_capacity,
                             unsigned ctx) {
  size_t kv_per = (size_t)ctx * GEMMA_MAX_HEAD * sizeof(uint16_t);
  size_t base_need =
      kv_per * 2u * GEMMA_GLOBAL_LAYERS + GEMMA_LOCAL_CACHE_BYTES * 4u;
  size_t score_per = (size_t)ctx * sizeof(float);
  if (base_need + score_per > storage_capacity)
    fail();
  size_t avail_slots = (storage_capacity - base_need) / score_per;
  unsigned max_slots = MAX_WORKERS + 1u;
  g_scores_slots =
      avail_slots > max_slots ? max_slots : (unsigned)avail_slots;
  g_active_context = ctx;
  g_spec_valid = 0;
  g_rope_cache_valid = 0;
  uintptr_t ptr = storage_base;
  for (unsigned i = 0; i < GEMMA_GLOBAL_LAYERS; i++) {
    g_global_keys[i] = (uint16_t *)ptr;
    ptr += kv_per;
    g_global_values[i] = (uint16_t *)ptr;
    ptr += kv_per;
  }
  g_local_ckpt_ptr = (uint8_t *)ptr;
  ptr += GEMMA_LOCAL_CACHE_BYTES * 2u;
  g_local_keys = (float *)ptr;
  ptr += GEMMA_LOCAL_CACHE_BYTES;
  g_local_values = (float *)ptr;
  ptr += GEMMA_LOCAL_CACHE_BYTES;
  g_scores = (float *)ptr;
  ptr += (size_t)g_scores_slots * score_per;

  // Carve up to AIAH_MAX_CONCURRENT_REQS private RAM slots (each 12 MiB local
  // SWA ring + global suffix KV) from remaining CACHE_STORAGE_BASE capacity.
  g_ram_cache_ready = 0;
  g_slot_max_tokens = 0u;
  g_mrs_last_plan.n_reqs = 0u;
  for (unsigned s = 0u; s < AIAH_MAX_CONCURRENT_REQS; s++) {
    g_slot_local_keys[s] = (float *)0;
    g_slot_local_values[s] = (float *)0;
    for (unsigned gi = 0u; gi < GEMMA_GLOBAL_LAYERS; gi++) {
      g_slot_global_keys[s][gi] = (uint16_t *)0;
      g_slot_global_values[s][gi] = (uint16_t *)0;
    }
  }
  size_t used = (size_t)(ptr - storage_base);
  size_t rem = (used < storage_capacity) ? (storage_capacity - used) : 0u;
  size_t local_all =
      (size_t)AIAH_MAX_CONCURRENT_REQS * GEMMA_LOCAL_CACHE_BYTES * 2u;
  size_t global_per_tok_all = (size_t)AIAH_MAX_CONCURRENT_REQS * 2u *
                              GEMMA_GLOBAL_LAYERS * GEMMA_MAX_HEAD *
                              sizeof(uint16_t);
  if (rem >= local_all + global_per_tok_all) {
    size_t fit_toks = (rem - local_all) / global_per_tok_all;
    unsigned max_tok =
        ctx < GEMMA_RAM_CACHE_MAX_TOKENS ? ctx : GEMMA_RAM_CACHE_MAX_TOKENS;
    if (fit_toks < max_tok)
      max_tok = (unsigned)fit_toks;
    if (max_tok > 0u) {
      size_t g_kv_per = (size_t)max_tok * GEMMA_MAX_HEAD * sizeof(uint16_t);
      for (unsigned s = 0u; s < AIAH_MAX_CONCURRENT_REQS; s++) {
        g_slot_local_keys[s] = (float *)ptr;
        ptr += GEMMA_LOCAL_CACHE_BYTES;
        g_slot_local_values[s] = (float *)ptr;
        ptr += GEMMA_LOCAL_CACHE_BYTES;
        for (unsigned gi = 0u; gi < GEMMA_GLOBAL_LAYERS; gi++) {
          g_slot_global_keys[s][gi] = (uint16_t *)ptr;
          ptr += g_kv_per;
          g_slot_global_values[s][gi] = (uint16_t *)ptr;
          ptr += g_kv_per;
        }
      }
      g_slot_max_tokens = max_tok;
      g_ram_cache_ready = 1;
    }
  }
}

static void model_checkpoint(int restore) {
  if (restore) {
    copy_checkpoint_bytes(g_local_keys, g_local_ckpt_ptr,
                          GEMMA_LOCAL_CACHE_BYTES);
    copy_checkpoint_bytes(g_local_values,
                          g_local_ckpt_ptr + GEMMA_LOCAL_CACHE_BYTES,
                          GEMMA_LOCAL_CACHE_BYTES);
  } else {
    copy_checkpoint_bytes(g_local_ckpt_ptr, g_local_keys,
                          GEMMA_LOCAL_CACHE_BYTES);
    copy_checkpoint_bytes(g_local_ckpt_ptr + GEMMA_LOCAL_CACHE_BYTES,
                          g_local_values, GEMMA_LOCAL_CACHE_BYTES);
  }
}

static void gemma_rope(float *v, unsigned n, unsigned pos, int full) {
  if (!g_rope_inv_ready)
    gemma_init_rope_inv();
  unsigned half = n / 2u;
  unsigned rot = full ? 128u : half;
  if (g_rope_cache_valid && g_rope_cache_pos == pos && rot == 128u) {
    const float *sin_tbl = full ? g_rope_sin_global : g_rope_sin_local;
    const float *cos_tbl = full ? g_rope_cos_global : g_rope_cos_local;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      gemma_rope_apply_avx512(v, half, rot, sin_tbl, cos_tbl);
      return;
    }
    if (use_avx2) {
      gemma_rope_apply_avx2(v, half, rot, sin_tbl, cos_tbl);
      return;
    }
#endif
    for (unsigned i = 0u; i < rot; i++) {
      float a = v[i], b = v[i + half], s = sin_tbl[i], c = cos_tbl[i];
      v[i] = a * c - b * s;
      v[i + half] = a * s + b * c;
    }
    return;
  }
  const double *inv_tbl =
      (rot == 128u) ? (full ? g_rope_inv_global : g_rope_inv_local) : 0;
  const float *freqs =
      (!inv_tbl && full && g_frequencies.width) ? tensor_f32(g_frequencies) : 0;
  for (unsigned i = 0u; i < rot; i++) {
    double inv =
        inv_tbl
            ? inv_tbl[i]
            : (freqs ? (1.0 / (double)freqs[i])
                     : (double)power_d(full ? 1000000.0 : 10000.0,
                                       -(double)(2u * i) / (double)(rot * 2u)));
    float s, c;
    sincos_f((double)pos * inv, &s, &c);
    float a = v[i], b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
  }
}

static inline float *gemma_local_k(unsigned source, unsigned pos) {
  return g_local_keys +
         ((size_t)(source - source / 5u) * GEMMA_LOCAL_WINDOW +
          (pos % GEMMA_LOCAL_WINDOW)) *
             GEMMA_LOCAL;
}

static inline float *gemma_local_v(unsigned source, unsigned pos) {
  return g_local_values +
         ((size_t)(source - source / 5u) * GEMMA_LOCAL_WINDOW +
          (pos % GEMMA_LOCAL_WINDOW)) *
             GEMMA_LOCAL;
}

// 0-ULP shared single-head attention used by 1-token decode, 4-vCPU batched
// prefill/speculative verification, and 4-way continuous batching (slot_idx >= 0
// with zero-copy Shared-Prefix Radix global KV and private local SWA ring).
static void gemma_attn_head_compute_ex(float *qh, float *oh, float *scores,
                                       const float *qn, unsigned source,
                                       int full, unsigned n, unsigned pos,
                                       unsigned pos0, unsigned batch_n,
                                       int slot_idx, unsigned shared_p,
                                       unsigned save_off) {
  gemma_rms(qh, qh, n, qn);
  gemma_rope(qh, n, pos, full);
  unsigned start =
      (!full && pos >= GEMMA_LOCAL_WINDOW) ? (pos - GEMMA_LOCAL_WINDOW + 1u) : 0u;
#ifndef AIAH_HOST_TEST
  unsigned len = pos - start + 1u;
#endif
  int is_global = (source % 5u == 4u);
  unsigned gi = source / 5u;
  unsigned li = source - gi;
  unsigned batch_end = pos0 + batch_n;
  float max_s = -1e30f;

  if (is_global) {
    const uint16_t *k_shared = g_global_keys[gi];
    const uint16_t *k_priv =
        (slot_idx >= 0) ? g_slot_global_keys[slot_idx][gi] : k_shared;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      for (unsigned t = start; t <= pos; t++) {
        const uint16_t *kt =
            (slot_idx >= 0 && t >= shared_p)
                ? (k_priv + (size_t)(t - shared_p) * GEMMA_MAX_HEAD)
                : (k_shared + (size_t)t * GEMMA_MAX_HEAD);
        float dot = gemma_dot_f16_avx512(qh, kt, n);
        scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
    } else if (use_avx2 && use_fma && use_f16c) {
      for (unsigned t = start; t <= pos; t++) {
        const uint16_t *kt =
            (slot_idx >= 0 && t >= shared_p)
                ? (k_priv + (size_t)(t - shared_p) * GEMMA_MAX_HEAD)
                : (k_shared + (size_t)t * GEMMA_MAX_HEAD);
        float dot = gemma_dot_f16_avx2(qh, kt, n);
        scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
    } else
#endif
    {
      for (unsigned t = start; t <= pos; t++) {
        const uint16_t *kt =
            (slot_idx >= 0 && t >= shared_p)
                ? (k_priv + (size_t)(t - shared_p) * GEMMA_MAX_HEAD)
                : (k_shared + (size_t)t * GEMMA_MAX_HEAD);
        float dot = 0.0f;
        for (unsigned d = 0u; d < n; d++)
          dot += qh[d] * half_value[kt[d]];
        scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
    }
  } else {
    const float *lk_base =
        (slot_idx >= 0) ? g_slot_local_keys[slot_idx] : g_local_keys;
    const float *lk_layer =
        lk_base + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      for (unsigned t = start; t <= pos; t++) {
        const float *kt =
            (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
                ? g_spec_local_k_save[li][save_off + (t + GEMMA_LOCAL_WINDOW - pos0)]
                : (lk_layer + (size_t)(t % GEMMA_LOCAL_WINDOW) * GEMMA_LOCAL);
        float dot = gemma_dot_f32_avx512(qh, kt, n);
        scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
    } else if (use_avx2 && use_fma) {
      for (unsigned t = start; t <= pos; t++) {
        const float *kt =
            (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
                ? g_spec_local_k_save[li][save_off + (t + GEMMA_LOCAL_WINDOW - pos0)]
                : (lk_layer + (size_t)(t % GEMMA_LOCAL_WINDOW) * GEMMA_LOCAL);
        float dot = gemma_dot_f32_avx2(qh, kt, n);
        scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
    } else
#endif
    {
      for (unsigned t = start; t <= pos; t++) {
        const float *kt =
            (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
                ? g_spec_local_k_save[li][save_off + (t + GEMMA_LOCAL_WINDOW - pos0)]
                : (lk_layer + (size_t)(t % GEMMA_LOCAL_WINDOW) * GEMMA_LOCAL);
        float dot = 0.0f;
        for (unsigned d = 0u; d < n; d++)
          dot += qh[d] * kt[d];
        scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
    }
  }

  float sum_exp;
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && len >= 16u) {
    sum_exp = gemma_softmax_exp_avx512(scores + start, len, max_s);
  } else if (use_avx2 && use_fma && len >= 16u) {
    sum_exp = gemma_softmax_exp_avx2(scores + start, len, max_s);
  } else
#endif
  {
    sum_exp = 0.0f;
    for (unsigned t = start; t <= pos; t++) {
      scores[t] = exponential(scores[t] - max_s);
      sum_exp += scores[t];
    }
  }

  memset(oh, 0, (size_t)n * sizeof(float));
  float inv = 1.0f / sum_exp;
  if (is_global) {
    const uint16_t *v_shared = g_global_values[gi];
    const uint16_t *v_priv =
        (slot_idx >= 0) ? g_slot_global_values[slot_idx][gi] : v_shared;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      for (unsigned t = start; t <= pos; t++) {
        const uint16_t *vt =
            (slot_idx >= 0 && t >= shared_p)
                ? (v_priv + (size_t)(t - shared_p) * GEMMA_MAX_HEAD)
                : (v_shared + (size_t)t * GEMMA_MAX_HEAD);
        gemma_axpy_f16_avx512(oh, vt, scores[t] * inv, n);
      }
    } else if (use_avx2 && use_fma && use_f16c) {
      for (unsigned t = start; t <= pos; t++) {
        const uint16_t *vt =
            (slot_idx >= 0 && t >= shared_p)
                ? (v_priv + (size_t)(t - shared_p) * GEMMA_MAX_HEAD)
                : (v_shared + (size_t)t * GEMMA_MAX_HEAD);
        gemma_axpy_f16_avx2(oh, vt, scores[t] * inv, n);
      }
    } else
#endif
    {
      for (unsigned t = start; t <= pos; t++) {
        float w = scores[t] * inv;
        const uint16_t *vt =
            (slot_idx >= 0 && t >= shared_p)
                ? (v_priv + (size_t)(t - shared_p) * GEMMA_MAX_HEAD)
                : (v_shared + (size_t)t * GEMMA_MAX_HEAD);
        for (unsigned d = 0u; d < n; d++)
          oh[d] += w * half_value[vt[d]];
      }
    }
  } else {
    const float *lv_base =
        (slot_idx >= 0) ? g_slot_local_values[slot_idx] : g_local_values;
    const float *lv_layer =
        lv_base + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      for (unsigned t = start; t <= pos; t++) {
        const float *vt =
            (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
                ? g_spec_local_v_save[li][save_off + (t + GEMMA_LOCAL_WINDOW - pos0)]
                : (lv_layer + (size_t)(t % GEMMA_LOCAL_WINDOW) * GEMMA_LOCAL);
        gemma_axpy_f32_avx512(oh, vt, scores[t] * inv, n);
      }
    } else if (use_avx2 && use_fma) {
      for (unsigned t = start; t <= pos; t++) {
        const float *vt =
            (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
                ? g_spec_local_v_save[li][save_off + (t + GEMMA_LOCAL_WINDOW - pos0)]
                : (lv_layer + (size_t)(t % GEMMA_LOCAL_WINDOW) * GEMMA_LOCAL);
        gemma_axpy_f32_avx2(oh, vt, scores[t] * inv, n);
      }
    } else
#endif
    {
      for (unsigned t = start; t <= pos; t++) {
        float w = scores[t] * inv;
        const float *vt =
            (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
                ? g_spec_local_v_save[li][save_off + (t + GEMMA_LOCAL_WINDOW - pos0)]
                : (lv_layer + (size_t)(t % GEMMA_LOCAL_WINDOW) * GEMMA_LOCAL);
        for (unsigned d = 0u; d < n; d++)
          oh[d] += w * vt[d];
      }
    }
  }
}

static inline void gemma_attn_head_compute(float *qh, float *oh, float *scores,
                                           const float *qn, unsigned source,
                                           int full, unsigned n, unsigned pos,
                                           unsigned pos0, unsigned batch_n) {
  gemma_attn_head_compute_ex(qh, oh, scores, qn, source, full, n, pos, pos0,
                             batch_n, -1, 0u, 0u);
}

// ---------------------------------------------------------------------------
// Fused Q4_0 / Q8_0 / BF16 1-token matvec, GeGLU, and LM-head workers
// ---------------------------------------------------------------------------
static inline void gemma_prepare_multi_input(const Tensor *ts, unsigned count,
                                             const float *in) {
  int did_q8_0 = 0;
  int did_bf16 = 0;
  for (unsigned i = 0u; i < count; i++) {
    uint32_t ty = ts[i].type;
    if (ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_Q4_0_4X8 ||
        ty == GGML_TYPE_Q8_0) {
      if (!did_q8_0) {
        prepare_q8_0(in, ts[i].width);
        did_q8_0 = 1;
      }
    } else if (ty == GGML_TYPE_BF16) {
      if (!did_bf16) {
        prepare_input_for_type(GGML_TYPE_BF16, in, ts[i].width);
        did_bf16 = 1;
      }
    } else {
      prepare_input_for_type(ty, in, ts[i].width);
    }
  }
}

static inline void gemma_matvec_rows_1tok_dst(Tensor t, unsigned r_start,
                                              unsigned r_end, float *dst) {
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned r = r_start;
  unsigned o = 0u;
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    matvec_q4_0_4x8_range_packed_dst(base, row_bytes, r_start, r_end, t.width,
                                     act_q8_0, act_q8_0_4x8, act_q8_0_scale,
                                     act_q8_0_xsum, dst);
  } else if (t.type == GGML_TYPE_Q4_0) {
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q4_0_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                     p0 + row_bytes * 3u, t.width, &dst[o], &dst[o + 1u],
                     &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] = dot_q4_0(base + (size_t)r * row_bytes, t.width);
  } else if (t.type == GGML_TYPE_Q8_0) {
    matvec_q8_0_range_packed_dst(base, row_bytes, r_start, r_end, t.width,
                                 act_q8_0, act_q8_0_scale, act_q8_0_xsum, dst);
  } else if (t.type == GGML_TYPE_BF16) {
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_bf16_4rows((const uint16_t *)p0, (const uint16_t *)(p0 + row_bytes),
                     (const uint16_t *)(p0 + row_bytes * 2u),
                     (const uint16_t *)(p0 + row_bytes * 3u), t.width, &dst[o],
                     &dst[o + 1u], &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] =
          dot_bf16((const uint16_t *)(base + (size_t)r * row_bytes), t.width);
  } else {
    for (; r < r_end; r++, o++)
      dst[o] = matvec_row_dot(t, r);
  }
}

static void gemma_matvec_1tok_direct(unsigned tid, Tensor t, float *out) {
  unsigned rows = t.rows;
  unsigned chunk = rows > 8192u ? 512u : (rows <= 64u ? 8u : 32u);
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 4u, chunk, &did_static, &start, &end))
    gemma_matvec_rows_1tok_dst(t, start, end, out + start);
}

static void gemma_per_proj_1tok_direct(unsigned tid, Tensor proj, float *out,
                                       float r_hid) {
  unsigned rows = proj.rows;
  unsigned chunk = 64u;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 4u, chunk, &did_static, &start, &end)) {
    gemma_matvec_rows_1tok_dst(proj, start, end, out + start);
    for (unsigned j = start; j < end; j++)
      out[j] /= r_hid;
  }
}

static void gemma_matvec_multi_1tok_direct(unsigned tid, unsigned count,
                                           const Tensor *ts,
                                           float *const *outs) {
  unsigned offsets[4];
  unsigned total = 0u;
  for (unsigned i = 0u; i < count; i++) {
    offsets[i] = total;
    total += ts[i].rows;
  }
  offsets[count] = total;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, total, 4u, 32u, &did_static, &start, &end)) {
    unsigned idx = start;
    while (idx < end) {
      unsigned ti = 0u;
      while (ti + 1u < count && idx >= offsets[ti + 1u])
        ti++;
      unsigned t_end = offsets[ti + 1u];
      unsigned sub_end = end < t_end ? end : t_end;
      unsigned r = idx - offsets[ti];
      unsigned r_end = sub_end - offsets[ti];
      gemma_matvec_rows_1tok_dst(ts[ti], r, r_end, outs[ti] + r);
      idx = sub_end;
    }
  }
}

static void gemma_ffn_geglu_1tok_direct(unsigned tid, Tensor tg, Tensor tu,
                                        float *out) {
  unsigned rows = tg.rows;
  float gbuf[64] __attribute__((aligned(64)));
  float ubuf[64] __attribute__((aligned(64)));
  int did_static = 0;
  unsigned range_start, range_end;
  while (
      smp_next_range(tid, rows, 64u, 64u, &did_static, &range_start, &range_end)) {
    int dual_q4x8 = (tg.type == GGML_TYPE_Q4_0_4X8 &&
                     tu.type == GGML_TYPE_Q4_0_4X8 && tg.width == tu.width);
    const uint8_t *g_base = weights_base + tg.offset;
    const uint8_t *u_base = weights_base + tu.offset;
    size_t gu_row_bytes =
        dual_q4x8 ? tensor_row_bytes(tg.width, tg.type) : 0u;
    for (unsigned s = range_start; s < range_end; s += 64u) {
      unsigned e = s + 64u;
      if (e > range_end)
        e = range_end;
      unsigned cnt = e - s;
      if (dual_q4x8) {
        matvec_q4_0_4x8_dual_range_packed_dst(
            g_base, u_base, gu_row_bytes, s, e, range_end, tg.width, act_q8_0,
            act_q8_0_4x8, act_q8_0_scale, act_q8_0_xsum, gbuf, ubuf);
      } else {
        gemma_matvec_rows_1tok_dst(tg, s, e, gbuf);
        gemma_matvec_rows_1tok_dst(tu, s, e, ubuf);
      }
      gemma_gelu_mul(out + s, gbuf, ubuf, cnt);
    }
  }
}

// Parallel 4-vCPU 1-token LM head:
// - When logits_out == 0 (greedy decode): skips 1 MiB logit writes AND skips
//   262,144 softcap exp() calls (tanh(v / cap) is strictly monotonic; caller
//   applies softcap once to the single winner model_argmax_val).
// - When logits_out != 0 (host sampler): writes directly into logits_out,
//   applies vectorized softcap in L1/L2 across all 4 vCPUs, and computes
//   exact argmax + NaN detection in the same pass.
static void gemma_lm_head_1tok_direct(unsigned tid, float *logits_out) {
  Tensor t = g_embeddings;
  unsigned n_vocab = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  int ignore_eos = model_argmax_ignore_eos;
  unsigned local_best_id = 0u;
  float local_best_val = -1e30f;
  int local_found = 0;
  int local_nan = 0;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, n_vocab, 4u, 512u, &did_static, &start, &end)) {
    if (logits_out != (float *)0) {
      gemma_matvec_rows_1tok_dst(t, start, end, logits_out + start);
      gemma_apply_softcap_vec(logits_out + start, end - start);
      for (unsigned i = start; i < end; i++) {
        float v = logits_out[i];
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
    } else {
      unsigned r = start;
      if (t.type == GGML_TYPE_Q8_0) {
        for (unsigned s = r; s < end; s += 64u) {
          unsigned e = s + 64u;
          if (e > end)
            e = end;
          float lbuf[64] __attribute__((aligned(64)));
          matvec_q8_0_range_packed_dst(base, row_bytes, s, e, t.width, act_q8_0,
                                       act_q8_0_scale, act_q8_0_xsum, lbuf);
          unsigned cnt = e - s;
          for (unsigned k = 0u; k < cnt; k++) {
            float v = lbuf[k];
            unsigned id = s + k;
            if (v != v) {
              local_nan = 1;
              continue;
            }
            if (ignore_eos && aiah_is_eos_id(id))
              continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v;
              local_best_id = id;
              local_found = 1;
            }
          }
        }
      } else if (t.type == GGML_TYPE_Q4_0_4X8) {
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
            if (v != v) {
              local_nan = 1;
              continue;
            }
            if (ignore_eos && aiah_is_eos_id(id))
              continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v;
              local_best_id = id;
              local_found = 1;
            }
          }
        }
      } else if (t.type == GGML_TYPE_Q4_0) {
        for (; r + 3u < end; r += 4u) {
          float b4[4];
          const uint8_t *p0 = base + (size_t)r * row_bytes;
          dot_q4_0_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                         p0 + row_bytes * 3u, t.width, &b4[0], &b4[1], &b4[2],
                         &b4[3]);
          for (unsigned k = 0u; k < 4u; k++) {
            float v = b4[k];
            unsigned id = r + k;
            if (v != v) {
              local_nan = 1;
              continue;
            }
            if (ignore_eos && aiah_is_eos_id(id))
              continue;
            if (!local_found || v > local_best_val ||
                (v == local_best_val && id < local_best_id)) {
              local_best_val = v;
              local_best_id = id;
              local_found = 1;
            }
          }
        }
        for (; r < end; r++) {
          float v = dot_q4_0(base + (size_t)r * row_bytes, t.width);
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(r))
            continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v;
            local_best_id = r;
            local_found = 1;
          }
        }
      } else {
        for (; r < end; r++) {
          float v = matvec_row_dot(t, r);
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(r))
            continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && r < local_best_id)) {
            local_best_val = v;
            local_best_id = r;
            local_found = 1;
          }
        }
      }
    }
  }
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

// ---------------------------------------------------------------------------
// Persistent single-epoch 1-token forward worker (0 extra epoch dispatches
// across all 35 layers + per_layer_model_proj + LM head).
// ---------------------------------------------------------------------------
static unsigned g_1tok_token;
static unsigned g_1tok_pos;
static int g_1tok_compute_logits;

static void gemma_1tok_epoch_worker(unsigned tid) {
  unsigned sense = 0u;
  unsigned token = g_1tok_token;
  unsigned pos = g_1tok_pos;
  int compute_logits = g_1tok_compute_logits;
  unsigned depth = compute_logits ? GEMMA_LAYERS : GEMMA_KV_LAYERS;
  Tensor proj = g_per_projection;
  proj.rows =
      GEMMA_LOCAL * (compute_logits ? GEMMA_LAYERS : (GEMMA_KV_LAYERS - 1u));
  float r_hid = root((float)GEMMA_HIDDEN);
  float r_loc = root((float)GEMMA_LOCAL);
  float inv_r2 = 1.0f / root(2.0f);
  int par_attn = (g_scores_slots >= ap_workers + 1u);

  if (tid == 0u) {
    gemma_dequant_row(g_embeddings, token, g_x);
    for (unsigned j = 0u; j < GEMMA_HIDDEN; j++)
      g_x[j] *= r_hid;
    gemma_dequant_row(g_per_embeddings, token, g_per_token);
    gemma_prepare_rope_cache(pos);
    g_spec_valid = 0;
    prepare_input_for_type(proj.type, g_x, proj.width);
  }
  smp_barrier_reset(&sense);

  gemma_per_proj_1tok_direct(tid, proj, g_per_input, r_hid);
  smp_barrier_reset(&sense);

  for (unsigned il = 0u; il < depth; il++) {
    const GemmaLayer *l = &gemma_layers[il];
    unsigned n = l->attn_q.rows / GEMMA_HEADS;
    int full = (n == GEMMA_MAX_HEAD);
    unsigned source = il < GEMMA_KV_LAYERS ? il : (full ? 14u : 13u);
    int cache_only = (!compute_logits) && (il + 1u == depth);

    Tensor qkv_t[3];
    float *qkv_out[3];
    unsigned qkv_n = 0u;
    if (il == source) {
      if (!cache_only) {
        qkv_t[qkv_n] = l->attn_q;
        qkv_out[qkv_n++] = g_q;
      }
      qkv_t[qkv_n] = l->attn_k;
      qkv_out[qkv_n++] = g_k_batch[0];
      if (l->attn_v.width) {
        qkv_t[qkv_n] = l->attn_v;
        qkv_out[qkv_n++] = g_v_batch[0];
      }
    } else {
      qkv_t[0] = l->attn_q;
      qkv_out[0] = g_q;
      qkv_n = 1u;
    }

    if (tid == 0u) {
      gemma_rms(g_normed, g_x, GEMMA_HIDDEN, tensor_f32(l->attn_norm));
      gemma_prepare_multi_input(qkv_t, qkv_n, g_normed);
    }
    smp_barrier_reset(&sense);

    if (qkv_n > 1u)
      gemma_matvec_multi_1tok_direct(tid, qkv_n, qkv_t, qkv_out);
    else
      gemma_matvec_1tok_direct(tid, qkv_t[0], qkv_out[0]);
    smp_barrier_reset(&sense);

    if (il == source) {
      if (tid == 0u) {
        if (!l->attn_v.width)
          memcpy(g_v_batch[0], g_k_batch[0], (size_t)n * sizeof(float));
        gemma_rms(g_v_batch[0], g_v_batch[0], n, 0);
        gemma_rms(g_k_batch[0], g_k_batch[0], n, tensor_f32(l->attn_k_norm));
        gemma_rope(g_k_batch[0], n, pos, full);
        if (source % 5u == 4u) {
          unsigned gi = source / 5u;
          uint16_t *kd = g_global_keys[gi] + (size_t)pos * GEMMA_MAX_HEAD;
          uint16_t *vd = g_global_values[gi] + (size_t)pos * GEMMA_MAX_HEAD;
          gemma_store_f16_vec(kd, g_k_batch[0], n);
          gemma_store_f16_vec(vd, g_v_batch[0], n);
        } else {
          float *kd = gemma_local_k(source, pos);
          float *vd = gemma_local_v(source, pos);
          gemma_round_f16_to_f32_vec(kd, g_k_batch[0], n);
          gemma_round_f16_to_f32_vec(vd, g_v_batch[0], n);
        }
      }
      smp_barrier_reset(&sense);
      if (cache_only)
        return;
    }

    const float *qn = tensor_f32(l->attn_q_norm);
    if (par_attn) {
      float *scores = g_scores + (size_t)tid * g_active_context;
      for (;;) {
        unsigned h = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (h >= GEMMA_HEADS)
          break;
        gemma_attn_head_compute(g_q + h * n, g_attended + h * n, scores, qn,
                                source, full, n, pos, pos, 1u);
      }
    } else if (tid == 0u) {
      for (unsigned h = 0u; h < GEMMA_HEADS; h++) {
        gemma_attn_head_compute(g_q + h * n, g_attended + h * n, g_scores, qn,
                                source, full, n, pos, pos, 1u);
      }
    }
    smp_barrier_reset(&sense);

    if (tid == 0u)
      prepare_input_for_type(l->attn_output.type, g_attended,
                             l->attn_output.width);
    smp_barrier_reset(&sense);

    gemma_matvec_1tok_direct(tid, l->attn_output, g_tmp);
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      gemma_rms(g_tmp, g_tmp, GEMMA_HIDDEN,
                tensor_f32(l->post_attention_norm));
      add_rms_norm(g_x, g_tmp, g_normed, tensor_f32(l->ffn_norm), GEMMA_HIDDEN,
                   1e-6f);
      Tensor ffn_pair[2] = {l->ffn_gate, l->ffn_up};
      gemma_prepare_multi_input(ffn_pair, 2u, g_normed);
    }
    smp_barrier_reset(&sense);

    gemma_ffn_geglu_1tok_direct(tid, l->ffn_gate, l->ffn_up, g_up);
    smp_barrier_reset(&sense);

    if (tid == 0u)
      prepare_input_for_type(l->ffn_down.type, g_up, l->ffn_down.width);
    smp_barrier_reset(&sense);

    gemma_matvec_1tok_direct(tid, l->ffn_down, g_tmp);
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      gemma_rms(g_tmp, g_tmp, GEMMA_HIDDEN, tensor_f32(l->post_ffw_norm));
      gemma_vec_add(g_x, g_tmp, GEMMA_HIDDEN);
      float *part = g_per_input + il * GEMMA_LOCAL;
      gemma_rms(part, part, GEMMA_LOCAL, tensor_f32(g_per_norm));
      const float *ptok = g_per_token + il * GEMMA_LOCAL;
      for (unsigned j = 0u; j < GEMMA_LOCAL; j++)
        part[j] = (part[j] + r_loc * ptok[j]) * inv_r2;
      prepare_input_for_type(l->inp_gate.type, g_x, l->inp_gate.width);
    }
    smp_barrier_reset(&sense);

    gemma_matvec_1tok_direct(tid, l->inp_gate, g_gate);
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      const float *part = g_per_input + il * GEMMA_LOCAL;
      gemma_gelu_mul(g_gate, g_gate, part, GEMMA_LOCAL);
      prepare_input_for_type(l->proj.type, g_gate, l->proj.width);
    }
    smp_barrier_reset(&sense);

    gemma_matvec_1tok_direct(tid, l->proj, g_tmp);
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      gemma_rms(g_tmp, g_tmp, GEMMA_HIDDEN, tensor_f32(l->post_norm));
      float lscale = tensor_f32(l->layer_output_scale)[0];
      gemma_vec_add_scale(g_x, g_tmp, lscale, GEMMA_HIDDEN);
    }
    // Next iteration's tid==0 block (or LM-head prep below) reads g_x on tid==0
    // before the barrier, so no extra barrier is needed here.
  }

  if (compute_logits) {
    if (tid == 0u) {
      gemma_rms(g_normed, g_x, GEMMA_HIDDEN, tensor_f32(g_output_norm));
      prepare_input_for_type(g_embeddings.type, g_normed, g_embeddings.width);
      model_argmax_valid = 0;
      model_argmax_id = 0u;
      model_argmax_val = -1e30f;
      model_argmax_has_nan = 0;
      mv_argmax_lock = 0u;
    }
    smp_barrier_reset(&sense);
    gemma_lm_head_1tok_direct(tid, model_logits_dst);
  }
}

// ---------------------------------------------------------------------------
// Persistent single-epoch batched forward worker (prefill + spec verify + LM
// head in ONE run_parallel_tid epoch across all 35 layers, fusing QKV and
// Gate+Up+GeGLU and parallelizing norms, quantization, and KV writes).
// ---------------------------------------------------------------------------
static inline void gemma_prepare_batch_slot(uint32_t ty, const float *in,
                                            unsigned slot, unsigned width) {
  if (ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_Q4_0_4X8) {
    prepare_q8_0_4x8_into(in, act_q8_0_batch[slot], act_q8_0_4x8_batch[slot],
                          act_q8_0_scale_batch[slot], act_q8_0_xsum_batch[slot],
                          width);
    return;
  }
  if (ty == GGML_TYPE_Q8_0) {
    prepare_q8_0_batch_slot(in, slot, width);
    return;
  }
  if (ty == GGML_TYPE_BF16)
    return;
  fail();
}

static inline void gemma_prepare_multi_batch_slot(const Tensor *ts,
                                                  unsigned count,
                                                  const float *in,
                                                  unsigned slot,
                                                  unsigned active_n) {
  if (active_n == 1u) {
    gemma_prepare_multi_input(ts, count, in);
    return;
  }
  int did_q4 = 0;
  int did_q8 = 0;
  for (unsigned i = 0u; i < count; i++) {
    uint32_t ty = ts[i].type;
    if (ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_Q4_0_4X8) {
      if (!did_q4) {
        prepare_q8_0_4x8_into(in, act_q8_0_batch[slot],
                              act_q8_0_4x8_batch[slot],
                              act_q8_0_scale_batch[slot],
                              act_q8_0_xsum_batch[slot], ts[i].width);
        did_q4 = 1;
      }
    } else if (ty == GGML_TYPE_Q8_0) {
      if (!did_q8) {
        if (!did_q4 || (ts[i].width <= QUANT_Q8_0_T_MAX_WIDTH &&
                        (ts[i].width & 63u) == 0u)) {
          prepare_q8_0_batch_slot(in, slot, ts[i].width);
        }
        did_q8 = 1;
      }
    } else if (ty != GGML_TYPE_BF16) {
      fail();
    }
  }
}

static inline void gemma_set_bf16_batch_ptr(const Tensor *ts, unsigned count,
                                            const float *in_base,
                                            unsigned in_stride) {
  for (unsigned i = 0u; i < count; i++) {
    if (ts[i].type == GGML_TYPE_BF16) {
      act_bf16_batch_ptr = in_base;
      act_bf16_batch_stride = in_stride;
      return;
    }
  }
}

static void gemma_matvec_batch_direct(unsigned tid, Tensor t, float *out_base,
                                      unsigned out_stride, unsigned active_n) {
  if (active_n == 1u) {
    gemma_matvec_1tok_direct(tid, t, out_base);
    return;
  }
  unsigned rows = t.rows;
  unsigned chunk = rows > 4096u ? 64u : (rows <= 64u ? 8u : 32u);
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, 4u, chunk, &did_static, &start, &end)) {
    matvec_batch_range_direct(t, start, end, out_base, 0u, out_stride,
                              active_n);
  }
}

static void gemma_matvec_multi_batch_direct(unsigned tid, unsigned count,
                                            const Tensor *ts,
                                            float *const *outs,
                                            const unsigned *strides,
                                            unsigned active_n) {
  if (active_n == 1u) {
    gemma_matvec_multi_1tok_direct(tid, count, ts, outs);
    return;
  }
  unsigned offsets[4];
  unsigned total = 0u;
  for (unsigned i = 0u; i < count; i++) {
    offsets[i] = total;
    total += ts[i].rows;
  }
  offsets[count] = total;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, total, 4u, 32u, &did_static, &start, &end)) {
    unsigned idx = start;
    while (idx < end) {
      unsigned ti = 0u;
      while (ti + 1u < count && idx >= offsets[ti + 1u])
        ti++;
      unsigned t_end = offsets[ti + 1u];
      unsigned sub_end = end < t_end ? end : t_end;
      unsigned r = idx - offsets[ti];
      unsigned r_end = sub_end - offsets[ti];
      matvec_batch_range_direct(ts[ti], r, r_end, outs[ti], 0u, strides[ti],
                                active_n);
      idx = sub_end;
    }
  }
}

static void gemma_ffn_geglu_batch_direct(unsigned tid, Tensor tg, Tensor tu,
                                         unsigned b_off, unsigned active_n) {
  if (active_n == 1u) {
    gemma_ffn_geglu_1tok_direct(tid, tg, tu, g_up_batch[b_off]);
    return;
  }
  unsigned rows = tg.rows;
  int did_static = 0;
  unsigned range_start, range_end;
  while (
      smp_next_range(tid, rows, 64u, 64u, &did_static, &range_start, &range_end)) {
    for (unsigned s = range_start; s < range_end; s += 64u) {
      unsigned e = s + 64u;
      if (e > range_end)
        e = range_end;
      unsigned cnt = e - s;
      matvec_batch_range_direct(tg, s, e, g_gate_batch[b_off], 0u,
                                GEMMA_FFN_MAX, active_n);
      matvec_batch_range_direct(tu, s, e, g_up_batch[b_off], 0u, GEMMA_FFN_MAX,
                                active_n);
      for (unsigned bi = 0u; bi < active_n; bi++) {
        unsigned b = b_off + bi;
        gemma_gelu_mul(g_up_batch[b] + s, g_gate_batch[b] + s,
                       g_up_batch[b] + s, cnt);
      }
    }
  }
}

static void gemma_lm_head_batch_spec_worker(unsigned tid, unsigned *sense);

typedef struct {
  const unsigned *tokens;
  unsigned batch_n;
  unsigned pos0;
  int mode;
  unsigned single_lm_slot;
  uint64_t lm_skip_mask;
  const MultiReqSpecPlan *multireq_plan;
} GemmaBatchCtx;

static GemmaBatchCtx g_batch_ctx;

// Single-epoch Gemma 4 forward worker for `batch_n` tokens starting at `pos0`:
//   mode == 0: prefix-only KV cache fill (layers 0..GEMMA_KV_LAYERS-1).
//   mode == 1: full prefill + last-token logits (all tokens through KV layers;
//              last token `batch_n - 1` completes post-KV layer 14 + 15..34 +
//              1-token LM head).
//   mode == 2: all `batch_n` tokens through all 35 layers + batched spec LM
//              head (supports both 1-slot spec and 4-way SAMPLER_MULTIREQ).
static void gemma_forward_batch_worker(unsigned tid) {
  unsigned sense = 0u;
  const MultiReqSpecPlan *mr_plan = g_batch_ctx.multireq_plan;
  unsigned mr_shared_p = mr_plan ? mr_plan->shared_prefix_len : 0u;
  const unsigned *tokens = g_batch_ctx.tokens;
  unsigned batch_n = g_batch_ctx.batch_n;
  unsigned pos0 = g_batch_ctx.pos0;
  int mode = g_batch_ctx.mode;
  unsigned depth = (mode == 0) ? GEMMA_KV_LAYERS : GEMMA_LAYERS;
  Tensor proj = g_per_projection;
  proj.rows =
      GEMMA_LOCAL * ((mode == 0) ? (GEMMA_KV_LAYERS - 1u) : GEMMA_LAYERS);
  float r_hid = root((float)GEMMA_HIDDEN);
  float r_loc = root((float)GEMMA_LOCAL);
  float inv_r2 = 1.0f / root(2.0f);
  int par_attn = (g_scores_slots >= ap_workers + 1u);

  if (tid == 0u) {
    if (!g_rope_inv_ready)
      gemma_init_rope_inv();
    g_rope_cache_valid = 0;
    g_spec_pos0 = pos0;
    g_spec_n = batch_n;
    g_spec_valid = (mr_plan == (const MultiReqSpecPlan *)0) ? 1 : 0;
    gemma_set_bf16_batch_ptr(&proj, 1u, g_x_batch[0], GEMMA_HIDDEN);
  }
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (b >= batch_n)
      break;
    gemma_dequant_row(g_embeddings, tokens[b], g_x_batch[b]);
    for (unsigned j = 0u; j < GEMMA_HIDDEN; j++)
      g_x_batch[b][j] *= r_hid;
    gemma_dequant_row(g_per_embeddings, tokens[b], g_per_token_batch[b]);
    if (batch_n == 1u)
      prepare_input_for_type(proj.type, g_x_batch[0], proj.width);
    else
      gemma_prepare_batch_slot(proj.type, g_x_batch[b], b, proj.width);
  }
  smp_barrier_reset(&sense);

  {
    int did_static = 0;
    unsigned start, end;
    while (smp_next_range(tid, proj.rows, 4u, 64u, &did_static, &start, &end)) {
      if (batch_n == 1u) {
        gemma_matvec_rows_1tok_dst(proj, start, end,
                                   g_per_input_batch[0] + start);
        for (unsigned j = start; j < end; j++)
          g_per_input_batch[0][j] /= r_hid;
      } else {
        matvec_batch_range_direct(proj, start, end, g_per_input_batch[0], 0u,
                                  GEMMA_LAYERS * GEMMA_LOCAL, batch_n);
        for (unsigned b = 0u; b < batch_n; b++) {
          for (unsigned j = start; j < end; j++)
            g_per_input_batch[b][j] /= r_hid;
        }
      }
    }
  }
  smp_barrier_reset(&sense);

  for (unsigned il = 0u; il < depth; il++) {
    const GemmaLayer *l = &gemma_layers[il];
    unsigned n = l->attn_q.rows / GEMMA_HEADS;
    int full = (n == GEMMA_MAX_HEAD);
    unsigned source = il < GEMMA_KV_LAYERS ? il : (full ? 14u : 13u);
    int cache_only = (mode == 0) && (il + 1u == depth);
    int tail_single = (mode == 1) && (il + 1u >= GEMMA_KV_LAYERS);
    unsigned single_slot = g_batch_ctx.single_lm_slot;
    if (single_slot >= batch_n)
      single_slot = batch_n - 1u;
    unsigned kv_n = (il == source) ? batch_n : 0u;
    unsigned b_off = tail_single ? single_slot : 0u;
    unsigned active_n = tail_single ? 1u : batch_n;
    const float *an = tensor_f32(l->attn_norm);

    if (il == source && !tail_single) {
      Tensor qkv_t[3];
      float *qkv_out[3];
      unsigned qkv_stride[3];
      unsigned qkv_n = 0u;
      if (!cache_only) {
        qkv_t[qkv_n] = l->attn_q;
        qkv_out[qkv_n] = g_q_batch[0];
        qkv_stride[qkv_n++] = GEMMA_HEADS * GEMMA_MAX_HEAD;
      }
      qkv_t[qkv_n] = l->attn_k;
      qkv_out[qkv_n] = g_k_batch[0];
      qkv_stride[qkv_n++] = GEMMA_MAX_HEAD;
      if (l->attn_v.width) {
        qkv_t[qkv_n] = l->attn_v;
        qkv_out[qkv_n] = g_v_batch[0];
        qkv_stride[qkv_n++] = GEMMA_MAX_HEAD;
      }
      if (tid == 0u)
        gemma_set_bf16_batch_ptr(qkv_t, qkv_n, g_normed_batch[0], GEMMA_HIDDEN);
      for (;;) {
        unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (b >= batch_n)
          break;
        gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, an);
        gemma_prepare_multi_batch_slot(qkv_t, qkv_n, g_normed_batch[b], b,
                                       batch_n);
      }
      smp_barrier_reset(&sense);

      if (qkv_n > 1u)
        gemma_matvec_multi_batch_direct(tid, qkv_n, qkv_t, qkv_out, qkv_stride,
                                        batch_n);
      else
        gemma_matvec_batch_direct(tid, qkv_t[0], qkv_out[0], qkv_stride[0],
                                  batch_n);
      smp_barrier_reset(&sense);
    } else if (il == source) {
      // tail_single == 1 on the final KV layer (mode == 1, batch_n > 1):
      // compute K/V fused for all batch_n tokens, then Q for last token b_off.
      Tensor kv_t[2];
      float *kv_out[2];
      unsigned kv_stride[2];
      unsigned kv_cnt = 0u;
      kv_t[kv_cnt] = l->attn_k;
      kv_out[kv_cnt] = g_k_batch[0];
      kv_stride[kv_cnt++] = GEMMA_MAX_HEAD;
      if (l->attn_v.width) {
        kv_t[kv_cnt] = l->attn_v;
        kv_out[kv_cnt] = g_v_batch[0];
        kv_stride[kv_cnt++] = GEMMA_MAX_HEAD;
      }
      if (tid == 0u)
        gemma_set_bf16_batch_ptr(kv_t, kv_cnt, g_normed_batch[0], GEMMA_HIDDEN);
      for (;;) {
        unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (b >= batch_n)
          break;
        gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, an);
        gemma_prepare_multi_batch_slot(kv_t, kv_cnt, g_normed_batch[b], b,
                                       batch_n);
      }
      smp_barrier_reset(&sense);

      if (kv_cnt > 1u)
        gemma_matvec_multi_batch_direct(tid, kv_cnt, kv_t, kv_out, kv_stride,
                                        batch_n);
      else
        gemma_matvec_batch_direct(tid, kv_t[0], kv_out[0], kv_stride[0],
                                  batch_n);
      smp_barrier_reset(&sense);
    } else {
      if (tid == 0u)
        gemma_set_bf16_batch_ptr(&l->attn_q, 1u, g_normed_batch[b_off],
                                 GEMMA_HIDDEN);
      for (;;) {
        unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (bi >= active_n)
          break;
        unsigned b = b_off + bi;
        gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, an);
        if (active_n == 1u)
          prepare_input_for_type(l->attn_q.type, g_normed_batch[b],
                                 l->attn_q.width);
        else
          gemma_prepare_batch_slot(l->attn_q.type, g_normed_batch[b], bi,
                                   l->attn_q.width);
      }
      smp_barrier_reset(&sense);

      gemma_matvec_batch_direct(tid, l->attn_q, g_q_batch[b_off],
                                GEMMA_HEADS * GEMMA_MAX_HEAD, active_n);
      smp_barrier_reset(&sense);
    }

    if (il == source) {
      const float *kn = tensor_f32(l->attn_k_norm);
      int is_global = (source % 5u == 4u);
      unsigned gi = source / 5u;
      unsigned li = source - gi;
      for (;;) {
        unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (b >= kv_n)
          break;
        unsigned pos = mr_plan ? mr_plan->positions[b] : (pos0 + b);
        if (!l->attn_v.width)
          memcpy(g_v_batch[b], g_k_batch[b], (size_t)n * sizeof(float));
        gemma_rms(g_v_batch[b], g_v_batch[b], n, 0);
        gemma_rms(g_k_batch[b], g_k_batch[b], n, kn);
        gemma_rope(g_k_batch[b], n, pos, full);
        if (mr_plan) {
          unsigned r_tok = mr_plan->req_of_tok[b];
          unsigned sidx = mr_plan->slot_ids[r_tok] - 1u;
          if (is_global) {
            unsigned rel_pos = pos - mr_shared_p;
            uint16_t *kd =
                g_slot_global_keys[sidx][gi] + (size_t)rel_pos * GEMMA_MAX_HEAD;
            uint16_t *vd = g_slot_global_values[sidx][gi] +
                           (size_t)rel_pos * GEMMA_MAX_HEAD;
            gemma_store_f16_vec(kd, g_k_batch[b], n);
            gemma_store_f16_vec(vd, g_v_batch[b], n);
          } else {
            size_t loff =
                ((size_t)li * GEMMA_LOCAL_WINDOW + (pos % GEMMA_LOCAL_WINDOW)) *
                GEMMA_LOCAL;
            float *kd = g_slot_local_keys[sidx] + loff;
            float *vd = g_slot_local_values[sidx] + loff;
            memcpy(g_spec_local_k_save[li][b], kd,
                   (size_t)GEMMA_LOCAL * sizeof(float));
            memcpy(g_spec_local_v_save[li][b], vd,
                   (size_t)GEMMA_LOCAL * sizeof(float));
            gemma_round_f16_to_f32_vec(kd, g_k_batch[b], n);
            gemma_round_f16_to_f32_vec(vd, g_v_batch[b], n);
          }
        } else if (is_global) {
          uint16_t *kd = g_global_keys[gi] + (size_t)pos * GEMMA_MAX_HEAD;
          uint16_t *vd = g_global_values[gi] + (size_t)pos * GEMMA_MAX_HEAD;
          gemma_store_f16_vec(kd, g_k_batch[b], n);
          gemma_store_f16_vec(vd, g_v_batch[b], n);
        } else {
          float *kd = gemma_local_k(source, pos);
          float *vd = gemma_local_v(source, pos);
          memcpy(g_spec_local_k_save[li][b], kd,
                 (size_t)GEMMA_LOCAL * sizeof(float));
          memcpy(g_spec_local_v_save[li][b], vd,
                 (size_t)GEMMA_LOCAL * sizeof(float));
          gemma_round_f16_to_f32_vec(kd, g_k_batch[b], n);
          gemma_round_f16_to_f32_vec(vd, g_v_batch[b], n);
        }
      }
      if (tail_single && !cache_only && tid == 0u) {
        prepare_input_for_type(l->attn_q.type, g_normed_batch[b_off],
                               l->attn_q.width);
      }
      smp_barrier_reset(&sense);
      if (cache_only)
        return;
      if (tail_single) {
        gemma_matvec_1tok_direct(tid, l->attn_q, g_q_batch[b_off]);
        smp_barrier_reset(&sense);
      }
    }

    const float *qn = tensor_f32(l->attn_q_norm);
    if (par_attn) {
      float *scores = g_scores + (size_t)tid * g_active_context;
      unsigned total_tasks = active_n * GEMMA_HEADS;
      for (;;) {
        unsigned task = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (task >= total_tasks)
          break;
        unsigned bi = task / GEMMA_HEADS;
        unsigned h = task % GEMMA_HEADS;
        unsigned b = b_off + bi;
        if (mr_plan) {
          unsigned r_tok = mr_plan->req_of_tok[b];
          int sidx = (int)(mr_plan->slot_ids[r_tok] - 1u);
          gemma_attn_head_compute_ex(
              g_q_batch[b] + h * n, g_attended_batch[b] + h * n, scores, qn,
              source, full, n, mr_plan->positions[b],
              mr_plan->base_positions[r_tok], mr_plan->token_counts[r_tok],
              sidx, mr_shared_p, mr_plan->token_offsets[r_tok]);
        } else {
          gemma_attn_head_compute(g_q_batch[b] + h * n,
                                  g_attended_batch[b] + h * n, scores, qn,
                                  source, full, n, pos0 + b, pos0, batch_n);
        }
      }
    } else if (tid == 0u) {
      for (unsigned bi = 0u; bi < active_n; bi++) {
        unsigned b = b_off + bi;
        for (unsigned h = 0u; h < GEMMA_HEADS; h++) {
          if (mr_plan) {
            unsigned r_tok = mr_plan->req_of_tok[b];
            int sidx = (int)(mr_plan->slot_ids[r_tok] - 1u);
            gemma_attn_head_compute_ex(
                g_q_batch[b] + h * n, g_attended_batch[b] + h * n, g_scores, qn,
                source, full, n, mr_plan->positions[b],
                mr_plan->base_positions[r_tok], mr_plan->token_counts[r_tok],
                sidx, mr_shared_p, mr_plan->token_offsets[r_tok]);
          } else {
            gemma_attn_head_compute(g_q_batch[b] + h * n,
                                    g_attended_batch[b] + h * n, g_scores, qn,
                                    source, full, n, pos0 + b, pos0, batch_n);
          }
        }
      }
    }
    smp_barrier_reset(&sense);

    if (tid == 0u)
      gemma_set_bf16_batch_ptr(&l->attn_output, 1u, g_attended_batch[b_off],
                               GEMMA_HEADS * GEMMA_MAX_HEAD);
    for (;;) {
      unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (bi >= active_n)
        break;
      unsigned b = b_off + bi;
      if (active_n == 1u)
        prepare_input_for_type(l->attn_output.type, g_attended_batch[b],
                               l->attn_output.width);
      else
        gemma_prepare_batch_slot(l->attn_output.type, g_attended_batch[b], bi,
                                 l->attn_output.width);
    }
    smp_barrier_reset(&sense);

    gemma_matvec_batch_direct(tid, l->attn_output, g_tmp_batch[b_off],
                              GEMMA_HIDDEN, active_n);
    smp_barrier_reset(&sense);

    {
      const float *pan = tensor_f32(l->post_attention_norm);
      const float *pn = tensor_f32(g_per_norm);
      const float *fn = tensor_f32(l->ffn_norm);
      Tensor ffn_pair[2] = {l->ffn_gate, l->ffn_up};
      if (tid == 0u)
        gemma_set_bf16_batch_ptr(ffn_pair, 2u, g_normed_batch[b_off],
                                 GEMMA_HIDDEN);
      for (;;) {
        unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (bi >= active_n)
          break;
        unsigned b = b_off + bi;
        gemma_rms(g_tmp_batch[b], g_tmp_batch[b], GEMMA_HIDDEN, pan);
        add_rms_norm(g_x_batch[b], g_tmp_batch[b], g_normed_batch[b], fn,
                     GEMMA_HIDDEN, 1e-6f);
        float *part = g_per_input_batch[b] + il * GEMMA_LOCAL;
        gemma_rms(part, part, GEMMA_LOCAL, pn);
        const float *ptok = g_per_token_batch[b] + il * GEMMA_LOCAL;
        for (unsigned j = 0u; j < GEMMA_LOCAL; j++)
          part[j] = (part[j] + r_loc * ptok[j]) * inv_r2;
        gemma_prepare_multi_batch_slot(ffn_pair, 2u, g_normed_batch[b], bi,
                                       active_n);
      }
    }
    smp_barrier_reset(&sense);

    gemma_ffn_geglu_batch_direct(tid, l->ffn_gate, l->ffn_up, b_off, active_n);
    smp_barrier_reset(&sense);

    if (tid == 0u)
      gemma_set_bf16_batch_ptr(&l->ffn_down, 1u, g_up_batch[b_off],
                               GEMMA_FFN_MAX);
    for (;;) {
      unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (bi >= active_n)
        break;
      unsigned b = b_off + bi;
      if (active_n == 1u)
        prepare_input_for_type(l->ffn_down.type, g_up_batch[b],
                               l->ffn_down.width);
      else
        gemma_prepare_batch_slot(l->ffn_down.type, g_up_batch[b], bi,
                                 l->ffn_down.width);
    }
    smp_barrier_reset(&sense);

    gemma_matvec_batch_direct(tid, l->ffn_down, g_tmp_batch[b_off],
                              GEMMA_HIDDEN, active_n);
    smp_barrier_reset(&sense);

    {
      const float *pfn = tensor_f32(l->post_ffw_norm);
      if (tid == 0u)
        gemma_set_bf16_batch_ptr(&l->inp_gate, 1u, g_x_batch[b_off],
                                 GEMMA_HIDDEN);
      for (;;) {
        unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (bi >= active_n)
          break;
        unsigned b = b_off + bi;
        gemma_rms(g_tmp_batch[b], g_tmp_batch[b], GEMMA_HIDDEN, pfn);
        gemma_vec_add(g_x_batch[b], g_tmp_batch[b], GEMMA_HIDDEN);
        if (active_n == 1u)
          prepare_input_for_type(l->inp_gate.type, g_x_batch[b],
                                 l->inp_gate.width);
        else
          gemma_prepare_batch_slot(l->inp_gate.type, g_x_batch[b], bi,
                                   l->inp_gate.width);
      }
    }
    smp_barrier_reset(&sense);

    gemma_matvec_batch_direct(tid, l->inp_gate, g_gate_batch[b_off],
                              GEMMA_FFN_MAX, active_n);
    smp_barrier_reset(&sense);

    if (tid == 0u)
      gemma_set_bf16_batch_ptr(&l->proj, 1u, g_gate_batch[b_off],
                               GEMMA_FFN_MAX);
    for (;;) {
      unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (bi >= active_n)
        break;
      unsigned b = b_off + bi;
      const float *part = g_per_input_batch[b] + il * GEMMA_LOCAL;
      gemma_gelu_mul(g_gate_batch[b], g_gate_batch[b], part, GEMMA_LOCAL);
      if (active_n == 1u)
        prepare_input_for_type(l->proj.type, g_gate_batch[b], l->proj.width);
      else
        gemma_prepare_batch_slot(l->proj.type, g_gate_batch[b], bi,
                                 l->proj.width);
    }
    smp_barrier_reset(&sense);

    gemma_matvec_batch_direct(tid, l->proj, g_tmp_batch[b_off], GEMMA_HIDDEN,
                              active_n);
    smp_barrier_reset(&sense);

    {
      const float *postn = tensor_f32(l->post_norm);
      float lscale = tensor_f32(l->layer_output_scale)[0];
      for (;;) {
        unsigned bi = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (bi >= active_n)
          break;
        unsigned b = b_off + bi;
        gemma_rms(g_tmp_batch[b], g_tmp_batch[b], GEMMA_HIDDEN, postn);
        gemma_vec_add_scale(g_x_batch[b], g_tmp_batch[b], lscale, GEMMA_HIDDEN);
      }
    }
    smp_barrier_reset(&sense);
  }

  if (mode == 1) {
    unsigned single_slot = g_batch_ctx.single_lm_slot;
    if (single_slot >= batch_n)
      single_slot = batch_n - 1u;
    if (tid == 0u) {
      gemma_rms(g_normed_batch[0], g_x_batch[single_slot], GEMMA_HIDDEN,
                tensor_f32(g_output_norm));
      prepare_input_for_type(g_embeddings.type, g_normed_batch[0],
                             g_embeddings.width);
      model_argmax_valid = 0;
      model_argmax_id = 0u;
      model_argmax_val = -1e30f;
      model_argmax_has_nan = 0;
      mv_argmax_lock = 0u;
    }
    smp_barrier_reset(&sense);
    gemma_lm_head_1tok_direct(tid, model_logits_dst);
  } else if (mode == 2) {
    const float *on = tensor_f32(g_output_norm);
    uint64_t pre_skip = g_batch_ctx.lm_skip_mask;
    if (tid == 0u) {
      gemma_set_bf16_batch_ptr(&g_embeddings, 1u, g_normed_batch[0],
                               GEMMA_HIDDEN);
      mv_argmax_lock = 0u;
    }
    for (;;) {
      unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (b >= batch_n)
        break;
      if ((pre_skip >> b) & 1ull)
        continue;
      gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, on);
      gemma_prepare_batch_slot(g_embeddings.type, g_normed_batch[b], b,
                               g_embeddings.width);
      if (b == 0u && g_embeddings.type == GGML_TYPE_Q8_0 &&
          g_embeddings.width <= QUANT_Q8_0_T_MAX_WIDTH &&
          (g_embeddings.width & 63u) == 0u) {
        prepare_q8_0_into(g_normed_batch[0], act_q8_0_batch[0],
                          act_q8_0_scale_batch[0], act_q8_0_xsum_batch[0],
                          g_embeddings.width);
      }
    }
    smp_barrier_reset(&sense);
    gemma_lm_head_batch_spec_worker(tid, &sense);
  }
}

// ---------------------------------------------------------------------------
// Single-dispatch 4-vCPU batched speculative LM head with B3 exact early-
// mismatch suffix pruning (0-ULP bit-exact parity)
// ---------------------------------------------------------------------------
typedef struct {
  unsigned batch_n;
  int ignore_eos;
  float *slot0_logits;
  unsigned prune_start;
  unsigned prune_end;
  int multireq_prune_mode;
  unsigned active_limit __attribute__((aligned(64)));
  uint64_t slot_prune __attribute__((aligned(64)));
  uint64_t prune_suffix_mask[AIAH_PREFILL_BATCH];
  unsigned draft_tok[AIAH_PREFILL_BATCH];
  float draft_logit[AIAH_PREFILL_BATCH];
  int draft_valid[AIAH_PREFILL_BATCH];
  unsigned best_id[AIAH_PREFILL_BATCH];
  float best_val[AIAH_PREFILL_BATCH];
  int found[AIAH_PREFILL_BATCH];
  int has_nan[AIAH_PREFILL_BATCH];
} GemmaSpecLmCtx;

static GemmaSpecLmCtx g_spec_lm_ctx;
static unsigned g_spec_prune_cap = 0xffffffffu;

static inline __attribute__((unused)) void
gemma_spec_set_prune_cap(unsigned max_prune_end) {
  g_spec_prune_cap = max_prune_end;
}

static inline void gemma_lm_shrink_active_limit(unsigned new_lim) {
  unsigned cur = __atomic_load_n(&g_spec_lm_ctx.active_limit, __ATOMIC_RELAXED);
  while (new_lim < cur) {
    if (__atomic_compare_exchange_n(&g_spec_lm_ctx.active_limit, &cur, new_lim,
                                    1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      return;
    }
  }
}

static inline uint64_t gemma_lm_cur_skip_mask(void) {
  if (__builtin_expect(g_spec_lm_ctx.multireq_prune_mode == 0, 1))
    return 0ull;
  return __atomic_load_n(&g_spec_lm_ctx.slot_prune, __ATOMIC_RELAXED);
}

static inline unsigned gemma_lm_effective_cur_n(unsigned cur_n,
                                                uint64_t skip_mask) {
  if (__builtin_expect(skip_mask == 0ull, 1) || cur_n == 0u)
    return cur_n;
  uint64_t mask = (cur_n >= 64u) ? ~0ull : ((1ull << cur_n) - 1ull);
  uint64_t rem = mask & ~skip_mask;
  if (!rem)
    return 0u;
  return 64u - (unsigned)__builtin_clzll(rem);
}

static inline unsigned gemma_lm_check_prune(unsigned cur_n,
                                            const unsigned *local_id,
                                            const float *local_val,
                                            const int *local_found) {
  unsigned p_start = g_spec_lm_ctx.prune_start;
  unsigned p_end = g_spec_lm_ctx.prune_end;
  if (cur_n <= 1u || p_start >= p_end)
    return cur_n;
  if (__builtin_expect(g_spec_lm_ctx.multireq_prune_mode != 0, 0)) {
    uint64_t slot_prune =
        __atomic_load_n(&g_spec_lm_ctx.slot_prune, __ATOMIC_RELAXED);
    unsigned lim = (p_end < cur_n) ? p_end : cur_n;
    for (unsigned b = p_start; b < lim; b++) {
      uint64_t smask = g_spec_lm_ctx.prune_suffix_mask[b];
      if (!smask || ((slot_prune >> b) & 1ull) ||
          ((slot_prune & smask) == smask) || !g_spec_lm_ctx.draft_valid[b] ||
          !local_found[b]) {
        continue;
      }
      unsigned dtok = g_spec_lm_ctx.draft_tok[b];
      if (local_id[b] == dtok)
        continue;
      float dval = g_spec_lm_ctx.draft_logit[b];
      if (local_val[b] > dval ||
          (local_val[b] == dval && local_id[b] < dtok)) {
        slot_prune =
            __atomic_fetch_or(&g_spec_lm_ctx.slot_prune, smask,
                              __ATOMIC_RELAXED) |
            smask;
      }
    }
    return gemma_lm_effective_cur_n(cur_n, slot_prune);
  }
  if (p_end > cur_n - 1u)
    p_end = cur_n - 1u;
  for (unsigned b = p_start; b < p_end; b++) {
    if (!g_spec_lm_ctx.draft_valid[b] || !local_found[b])
      continue;
    unsigned dtok = g_spec_lm_ctx.draft_tok[b];
    if (local_id[b] == dtok)
      continue;
    float dval = g_spec_lm_ctx.draft_logit[b];
    if (local_val[b] > dval || (local_val[b] == dval && local_id[b] < dtok)) {
      unsigned new_lim = b + 1u;
      gemma_lm_shrink_active_limit(new_lim);
      return new_lim;
    }
  }
  return cur_n;
}

static float gemma_spec_eval_draft_row(Tensor t, unsigned row, unsigned b) {
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  if (t.type == GGML_TYPE_Q8_0) {
    const uint8_t *p = base + (size_t)row * row_bytes;
    if (t.width <= QUANT_Q8_0_T_MAX_WIDTH && (t.width & 63u) == 0u)
      return dot_q8_0_t_slot(p, b, t.width);
    return dot_q8_0_at(p, t.width, b);
  }
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = row_bytes * 4u;
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(base + (size_t)(row >> 2) * tile_bytes);
    float v4[4];
    dot_q4_0_4x8_4rows_at(blks, act_q8_0_batch[b], act_q8_0_4x8_batch[b],
                          act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                          t.width, &v4[0], &v4[1], &v4[2], &v4[3]);
    return v4[row & 3u];
  }
  if (t.type == GGML_TYPE_Q4_0) {
    return dot_q4_0_at(base + (size_t)row * row_bytes, act_q8_0_batch[b],
                       act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                       t.width);
  }
  float tmp_vals[AIAH_PREFILL_BATCH];
  matvec_batch_range_direct(t, row, row + 1u, tmp_vals, row, 1u, b + 1u);
  return tmp_vals[b];
}

static inline void gemma_lm_spec_scan_range(
    Tensor t, const uint8_t *base, size_t row_bytes, unsigned start,
    unsigned end, int ignore_eos, float *slot0, uint64_t skip_now,
    unsigned *cur_n_io, unsigned *local_id, float *local_val, int *local_found,
    int *local_nan) {
  float t4[AIAH_PREFILL_BATCH][4] __attribute__((aligned(16)));
  float lbuf[64] __attribute__((aligned(64)));
  unsigned cur_n = *cur_n_io;
  if (cur_n == 0u)
    return;
  unsigned r = start;
#ifndef AIAH_HOST_TEST
  if (cur_n == 1u && t.type == GGML_TYPE_Q8_0) {
    for (unsigned s = r; s < end; s += 64u) {
      unsigned e = s + 64u;
      if (e > end)
        e = end;
      matvec_q8_0_range_packed_dst(base, row_bytes, s, e, t.width,
                                   act_q8_0_batch[0], act_q8_0_scale_batch[0],
                                   act_q8_0_xsum_batch[0], lbuf);
      unsigned cnt = e - s;
      if (slot0 != (float *)0) {
        for (unsigned k = 0u; k < cnt; k++)
          slot0[s + k] = lbuf[k];
      }
      for (unsigned k = 0u; k < cnt; k++) {
        float v = lbuf[k];
        unsigned id = s + k;
        if (v != v) {
          local_nan[0] = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        if (!local_found[0] || v > local_val[0] ||
            (v == local_val[0] && id < local_id[0])) {
          local_val[0] = v;
          local_id[0] = id;
          local_found[0] = 1;
        }
      }
    }
    if (slot0 != (float *)0)
      gemma_apply_softcap_vec(slot0 + start, end - start);
    return;
  }
  if (cur_n == 1u && t.type == GGML_TYPE_Q4_0_4X8) {
    for (unsigned s = r; s < end; s += 64u) {
      unsigned e = s + 64u;
      if (e > end)
        e = end;
      matvec_q4_0_4x8_range_packed_dst(
          base, row_bytes, s, e, t.width, act_q8_0_batch[0],
          act_q8_0_4x8_batch[0], act_q8_0_scale_batch[0],
          act_q8_0_xsum_batch[0], lbuf);
      unsigned cnt = e - s;
      if (slot0 != (float *)0) {
        for (unsigned k = 0u; k < cnt; k++)
          slot0[s + k] = lbuf[k];
      }
      for (unsigned k = 0u; k < cnt; k++) {
        float v = lbuf[k];
        unsigned id = s + k;
        if (v != v) {
          local_nan[0] = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        if (!local_found[0] || v > local_val[0] ||
            (v == local_val[0] && id < local_id[0])) {
          local_val[0] = v;
          local_id[0] = id;
          local_found[0] = 1;
        }
      }
    }
    if (slot0 != (float *)0)
      gemma_apply_softcap_vec(slot0 + start, end - start);
    return;
  }
  if (t.type == GGML_TYPE_Q8_0 && cur_n <= 16u && (t.width & 63u) == 0u &&
      t.width <= QUANT_Q8_0_T_MAX_WIDTH &&
      (use_avx512_vnni || (use_avx2 && use_fma && use_f16c))) {
    for (; r + 3u < end; r += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      const uint8_t *np0 =
          (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
      if (use_avx512_vnni) {
        dot_q8_0_4rows_spec_strided_avx512_vnni(
            p0, row_bytes, t.width, cur_n, np0, row_bytes, &t4[0][0], 4u);
      } else {
        dot_q8_0_4rows_spec_strided_avx2(p0, row_bytes, t.width, cur_n, np0,
                                         row_bytes, &t4[0][0], 4u);
      }
      if (slot0 != (float *)0) {
        slot0[r + 0u] = t4[0][0];
        slot0[r + 1u] = t4[0][1];
        slot0[r + 2u] = t4[0][2];
        slot0[r + 3u] = t4[0][3];
      }
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((skip_now >> b) & 1ull)
          continue;
        for (unsigned k = 0u; k < 4u; k++) {
          float v = t4[b][k];
          unsigned id = r + k;
          if (v != v) {
            local_nan[b] = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(id))
            continue;
          if (!local_found[b] || v > local_val[b] ||
              (v == local_val[b] && id < local_id[b])) {
            local_val[b] = v;
            local_id[b] = id;
            local_found[b] = 1;
          }
        }
      }
    }
  } else if (t.type == GGML_TYPE_Q4_0_4X8) {
    uint64_t eff_skip = (slot0 != (float *)0) ? (skip_now & ~1ull) : skip_now;
    unsigned active_idx[AIAH_PREFILL_BATCH];
    const int8_t *x_ptrs[AIAH_PREFILL_BATCH];
    const Q8_0_4x8Blk *x4x8_ptrs[AIAH_PREFILL_BATCH];
    const float *s_ptrs[AIAH_PREFILL_BATCH];
    const int32_t *xs_ptrs[AIAH_PREFILL_BATCH];
    unsigned active_n = 0u;
    int compacted = 0;
    if (eff_skip != 0ull) {
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((eff_skip >> b) & 1ull)
          continue;
        active_idx[active_n] = b;
        x_ptrs[active_n] = act_q8_0_batch[b];
        x4x8_ptrs[active_n] = act_q8_0_4x8_batch[b];
        s_ptrs[active_n] = act_q8_0_scale_batch[b];
        xs_ptrs[active_n] = act_q8_0_xsum_batch[b];
        active_n++;
      }
      if (active_n == 0u) {
        *cur_n_io = 0u;
        return;
      }
      compacted = (active_n < cur_n);
    } else {
      active_n = cur_n;
    }
    if (active_n == 1u) {
      unsigned b0 = compacted ? active_idx[0] : 0u;
      for (unsigned s = r; s < end; s += 64u) {
        unsigned e = s + 64u;
        if (e > end)
          e = end;
        matvec_q4_0_4x8_range_packed_dst(
            base, row_bytes, s, e, t.width, act_q8_0_batch[b0],
            act_q8_0_4x8_batch[b0], act_q8_0_scale_batch[b0],
            act_q8_0_xsum_batch[b0], lbuf);
        unsigned cnt = e - s;
        if (slot0 != (float *)0 && b0 == 0u) {
          for (unsigned k = 0u; k < cnt; k++)
            slot0[s + k] = lbuf[k];
        }
        if ((skip_now >> b0) & 1ull)
          continue;
        for (unsigned k = 0u; k < cnt; k++) {
          float v = lbuf[k];
          unsigned id = s + k;
          if (v != v) {
            local_nan[b0] = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(id))
            continue;
          if (!local_found[b0] || v > local_val[b0] ||
              (v == local_val[b0] && id < local_id[b0])) {
            local_val[b0] = v;
            local_id[b0] = id;
            local_found[b0] = 1;
          }
        }
      }
      r = end;
    } else if (compacted) {
      size_t tile_bytes = row_bytes * 4u;
      for (; r + 3u < end; r += 4u) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
        dot_q4_0_4x8_4rows_batch_ptrs(blks, t.width, active_n, x_ptrs,
                                      x4x8_ptrs, s_ptrs, xs_ptrs, &t4[0][0],
                                      4u);
        if (slot0 != (float *)0) {
          slot0[r + 0u] = t4[0][0];
          slot0[r + 1u] = t4[0][1];
          slot0[r + 2u] = t4[0][2];
          slot0[r + 3u] = t4[0][3];
        }
        for (unsigned ai = 0u; ai < active_n; ai++) {
          unsigned b = active_idx[ai];
          if ((skip_now >> b) & 1ull)
            continue;
          for (unsigned k = 0u; k < 4u; k++) {
            float v = t4[ai][k];
            unsigned id = r + k;
            if (v != v) {
              local_nan[b] = 1;
              continue;
            }
            if (ignore_eos && aiah_is_eos_id(id))
              continue;
            if (!local_found[b] || v > local_val[b] ||
                (v == local_val[b] && id < local_id[b])) {
              local_val[b] = v;
              local_id[b] = id;
              local_found[b] = 1;
            }
          }
        }
      }
    } else {
      size_t tile_bytes = row_bytes * 4u;
      for (; r + 3u < end; r += 4u) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
        dot_q4_0_4x8_4rows_batch(blks, t.width, cur_n, &t4[0][0], 4u);
        if (slot0 != (float *)0) {
          slot0[r + 0u] = t4[0][0];
          slot0[r + 1u] = t4[0][1];
          slot0[r + 2u] = t4[0][2];
          slot0[r + 3u] = t4[0][3];
        }
        for (unsigned b = 0u; b < cur_n; b++) {
          if ((skip_now >> b) & 1ull)
            continue;
          for (unsigned k = 0u; k < 4u; k++) {
            float v = t4[b][k];
            unsigned id = r + k;
            if (v != v) {
              local_nan[b] = 1;
              continue;
            }
            if (ignore_eos && aiah_is_eos_id(id))
              continue;
            if (!local_found[b] || v > local_val[b] ||
                (v == local_val[b] && id < local_id[b])) {
              local_val[b] = v;
              local_id[b] = id;
              local_found[b] = 1;
            }
          }
        }
      }
    }
  } else if (t.type == GGML_TYPE_Q4_0 &&
             (use_avx512_vnni || (use_avx2 && use_f16c))) {
    for (; r + 3u < end; r += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      if (use_avx512_vnni) {
        dot_q4_0_4rows_batch_avx512_vnni(p0, row_bytes, t.width, cur_n,
                                         &t4[0][0], 4u);
      } else if (cur_n >= 5u && cur_n <= 8u) {
        dot_q4_0_2rows_batch_avx2(p0, row_bytes, t.width, cur_n, &t4[0][0], 4u);
        dot_q4_0_2rows_batch_avx2(p0 + row_bytes * 2u, row_bytes, t.width,
                                  cur_n, &t4[0][2], 4u);
      } else {
        dot_q4_0_4rows_batch_avx2(p0, row_bytes, t.width, cur_n, &t4[0][0], 4u);
      }
      if (slot0 != (float *)0) {
        slot0[r + 0u] = t4[0][0];
        slot0[r + 1u] = t4[0][1];
        slot0[r + 2u] = t4[0][2];
        slot0[r + 3u] = t4[0][3];
      }
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((skip_now >> b) & 1ull)
          continue;
        for (unsigned k = 0u; k < 4u; k++) {
          float v = t4[b][k];
          unsigned id = r + k;
          if (v != v) {
            local_nan[b] = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(id))
            continue;
          if (!local_found[b] || v > local_val[b] ||
              (v == local_val[b] && id < local_id[b])) {
            local_val[b] = v;
            local_id[b] = id;
            local_found[b] = 1;
          }
        }
      }
    }
  }
#else
  (void)base;
  (void)row_bytes;
  (void)lbuf;
#endif
  for (; r < end; r += 4u) {
    unsigned r_end = r + 4u;
    if (r_end > end)
      r_end = end;
    unsigned cnt = r_end - r;
    matvec_batch_range_direct(t, r, r_end, &t4[0][0], r, 4u, cur_n);
    if (slot0 != (float *)0) {
      for (unsigned k = 0u; k < cnt; k++)
        slot0[r + k] = t4[0][k];
    }
    for (unsigned b = 0u; b < cur_n; b++) {
      if ((skip_now >> b) & 1ull)
        continue;
      for (unsigned k = 0u; k < cnt; k++) {
        float v = t4[b][k];
        unsigned id = r + k;
        if (v != v) {
          local_nan[b] = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        if (!local_found[b] || v > local_val[b] ||
            (v == local_val[b] && id < local_id[b])) {
          local_val[b] = v;
          local_id[b] = id;
          local_found[b] = 1;
        }
      }
    }
  }
  if (slot0 != (float *)0)
    gemma_apply_softcap_vec(slot0 + start, end - start);
  if (cur_n > 1u) {
    unsigned pruned =
        gemma_lm_check_prune(cur_n, local_id, local_val, local_found);
    unsigned shared_lim = gemma_lm_effective_cur_n(
        __atomic_load_n(&g_spec_lm_ctx.active_limit, __ATOMIC_RELAXED),
        gemma_lm_cur_skip_mask());
    *cur_n_io = pruned < shared_lim ? pruned : shared_lim;
  }
}

static void gemma_lm_head_batch_spec_worker(unsigned tid, unsigned *sense) {
  Tensor t = g_embeddings;
  unsigned n_vocab = t.rows;
  unsigned batch_n = g_spec_lm_ctx.batch_n;
  int ignore_eos = g_spec_lm_ctx.ignore_eos;
  float *slot0 = g_spec_lm_ctx.slot0_logits;
  unsigned nw = ap_workers + 1u;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;

  // Stage 0 (B3 Draft-First Pre-Pass): evaluate the exact 1-row draft logit
  // for each prunable slot in parallel (~0.002 ms total) before scanning the
  // 262,144-row vocabulary so rejected suffix slots prune within <1% of vocab.
  unsigned p_start = g_spec_lm_ctx.prune_start;
  unsigned p_end = g_spec_lm_ctx.prune_end;
  int mr_prune = g_spec_lm_ctx.multireq_prune_mode;
  if (p_start < p_end) {
    for (unsigned b = p_start + tid; b < p_end; b += nw) {
      if (mr_prune && g_spec_lm_ctx.prune_suffix_mask[b] == 0ull)
        continue;
      unsigned dtok =
          mr_prune ? g_spec_lm_ctx.draft_tok[b] : g_batch_ctx.tokens[b + 1u];
      if (dtok < n_vocab && !(ignore_eos && aiah_is_eos_id(dtok))) {
        float dv = gemma_spec_eval_draft_row(t, dtok, b);
        if (dv == dv) {
          g_spec_lm_ctx.draft_tok[b] = dtok;
          g_spec_lm_ctx.draft_logit[b] = dv;
          g_spec_lm_ctx.draft_valid[b] = 1;
        }
      }
    }
    smp_barrier_reset(sense);
  }

  unsigned local_id[AIAH_PREFILL_BATCH];
  float local_val[AIAH_PREFILL_BATCH];
  int local_found[AIAH_PREFILL_BATCH];
  int local_nan[AIAH_PREFILL_BATCH];
  for (unsigned b = 0u; b < batch_n; b++) {
    local_id[b] = 0u;
    local_val[b] = -1e30f;
    local_found[b] = 0;
    local_nan[b] = 0;
  }

  unsigned cur_n = batch_n;
  int two_phase = (n_vocab > 16384u && p_start < p_end);
  unsigned p2_off = two_phase ? 16384u : 0u;
  unsigned p2_rows = n_vocab - p2_off;

  // Phase 1: static 4-way stripe over the high-frequency [0..16384) prefix in
  // 128-row sub-tiles so rejected drafts shrink active_limit immediately.
  if (two_phase) {
    unsigned p1_per = (16384u / nw) & ~15u;
    unsigned p1_s = tid * p1_per;
    unsigned p1_e = (tid + 1u == nw) ? 16384u : (p1_s + p1_per);
    for (unsigned s = p1_s; s < p1_e; s += 128u) {
      unsigned e = s + 128u;
      if (e > p1_e)
        e = p1_e;
      uint64_t skip_now = gemma_lm_cur_skip_mask();
      unsigned shared_lim = gemma_lm_effective_cur_n(
          __atomic_load_n(&g_spec_lm_ctx.active_limit, __ATOMIC_RELAXED),
          skip_now);
      if (shared_lim < cur_n)
        cur_n = shared_lim;
      if (cur_n == 0u)
        break;
      gemma_lm_spec_scan_range(t, base, row_bytes, s, e, ignore_eos, slot0,
                               skip_now, &cur_n, local_id, local_val,
                               local_found, local_nan);
    }
  }

  // Phase 2: dynamic work-stealing over remaining rows [p2_off..n_vocab).
  int did_static = 0;
  unsigned start, end;
  unsigned p2_chunk = two_phase ? 256u : 512u;
  while (smp_next_range(tid, p2_rows, 4u, p2_chunk, &did_static, &start, &end)) {
    unsigned rs = p2_off + start;
    unsigned re = p2_off + end;
    unsigned step = (p_start < p_end && cur_n > 1u) ? 128u : (re - rs);
    for (unsigned s = rs; s < re; s += step) {
      unsigned e = s + step;
      if (e > re)
        e = re;
      uint64_t skip_now = gemma_lm_cur_skip_mask();
      unsigned shared_lim = gemma_lm_effective_cur_n(
          __atomic_load_n(&g_spec_lm_ctx.active_limit, __ATOMIC_RELAXED),
          skip_now);
      if (shared_lim < cur_n)
        cur_n = shared_lim;
      if (cur_n == 0u)
        break;
      gemma_lm_spec_scan_range(t, base, row_bytes, s, e, ignore_eos, slot0,
                               skip_now, &cur_n, local_id, local_val,
                               local_found, local_nan);
    }
    if (cur_n == 0u)
      break;
  }

  uint64_t final_skip = gemma_lm_cur_skip_mask();
  while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  unsigned merge_n = gemma_lm_effective_cur_n(
      __atomic_load_n(&g_spec_lm_ctx.active_limit, __ATOMIC_RELAXED),
      final_skip);
  if (merge_n > cur_n)
    merge_n = cur_n;
  for (unsigned b = 0u; b < merge_n; b++) {
    if ((final_skip >> b) & 1ull)
      continue;
    if (local_nan[b])
      g_spec_lm_ctx.has_nan[b] = 1;
    if (local_found[b] &&
        (!g_spec_lm_ctx.found[b] || local_val[b] > g_spec_lm_ctx.best_val[b] ||
         (local_val[b] == g_spec_lm_ctx.best_val[b] &&
          local_id[b] < g_spec_lm_ctx.best_id[b]))) {
      g_spec_lm_ctx.best_val[b] = local_val[b];
      g_spec_lm_ctx.best_id[b] = local_id[b];
      g_spec_lm_ctx.found[b] = 1;
    }
  }
  __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
}

// ---------------------------------------------------------------------------
// Shared model family entry points (9-symbol contract + batch/spec verify)
// ---------------------------------------------------------------------------
static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  if (pos >= g_active_context)
    fail();
  g_1tok_token = token;
  g_1tok_pos = pos;
  g_1tok_compute_logits = compute_logits;
  model_argmax_valid = 0;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(gemma_1tok_epoch_worker);
  g_rope_cache_valid = 0;
  if (compute_logits && model_logits_dst == (float *)0 && model_argmax_valid)
    model_argmax_val = gemma_apply_softcap(model_argmax_val);
}

static void model_forward_batch_ex(const unsigned *tokens, unsigned n,
                                   unsigned pos0, int compute_last_logits) {
  if (n == 0u || n > AIAH_PREFILL_BATCH || pos0 + n > g_active_context)
    fail();
  g_batch_ctx.tokens = tokens;
  g_batch_ctx.batch_n = n;
  g_batch_ctx.pos0 = pos0;
  g_batch_ctx.mode = compute_last_logits ? 1 : 0;
  g_batch_ctx.single_lm_slot = n - 1u;
  g_batch_ctx.lm_skip_mask = 0ull;
  g_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
  model_argmax_valid = 0;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(gemma_forward_batch_worker);
  if (compute_last_logits && model_logits_dst == (float *)0 &&
      model_argmax_valid)
    model_argmax_val = gemma_apply_softcap(model_argmax_val);
}

static void model_forward_batch(const unsigned *tokens, unsigned n,
                                unsigned pos0) {
  model_forward_batch_ex(tokens, n, pos0, 0);
}

static __attribute__((unused)) void
model_forward_batch_last_logits(const unsigned *tokens, unsigned n,
                                unsigned pos0) {
  model_forward_batch_ex(tokens, n, pos0, 1);
}

static __attribute__((unused)) void
model_forward_batch_spec(const unsigned *tokens, unsigned batch_n,
                         unsigned start_pos, unsigned *argmax_out,
                         int *nan_out, float *slot0_logits, int ignore_eos,
                         float *slot0_best_val_out) {
  if (batch_n == 0u || batch_n > AIAH_PREFILL_BATCH ||
      start_pos + batch_n > g_active_context)
    fail();
  uint64_t batch_mask = (batch_n >= 64u) ? ~0ull : ((1ull << batch_n) - 1ull);
  uint64_t lm_skip = mv_lm_forced_skip_mask & batch_mask;
  mv_lm_forced_skip_mask = 0ull;
  if ((lm_skip & 1ull) != 0ull)
    slot0_logits = (float *)0;
  uint64_t unforced_mask = batch_mask & ~lm_skip;
  if (unforced_mask == 0ull) {
    g_spec_prune_cap = 0xffffffffu;
    g_batch_ctx.tokens = tokens;
    g_batch_ctx.batch_n = batch_n;
    g_batch_ctx.pos0 = start_pos;
    g_batch_ctx.mode = 0;
    g_batch_ctx.single_lm_slot = batch_n - 1u;
    g_batch_ctx.lm_skip_mask = lm_skip;
    g_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
    model_argmax_valid = 0;
    mv_argmax_lock = 0u;
    ap_bar_count = 0u;
    ap_bar_sense = 0u;
    run_parallel_tid(gemma_forward_batch_worker);
    for (unsigned b = 0u; b < batch_n; b++) {
      if (argmax_out)
        argmax_out[b] = (b + 1u < batch_n) ? tokens[b + 1u] : 0u;
      if (nan_out)
        nan_out[b] = 0;
    }
    if (slot0_best_val_out)
      *slot0_best_val_out = 0.0f;
    return;
  }
  if ((unforced_mask & (unforced_mask - 1ull)) == 0ull) {
    unsigned only_slot = (unsigned)__builtin_ctzll(unforced_mask);
    float *saved_logits_dst = model_logits_dst;
    int saved_ignore_eos = model_argmax_ignore_eos;
    g_spec_prune_cap = 0xffffffffu;
    model_logits_dst = (only_slot == 0u) ? slot0_logits : (float *)0;
    model_argmax_ignore_eos = ignore_eos;
    g_batch_ctx.tokens = tokens;
    g_batch_ctx.batch_n = batch_n;
    g_batch_ctx.pos0 = start_pos;
    g_batch_ctx.mode = 1;
    g_batch_ctx.single_lm_slot = only_slot;
    g_batch_ctx.lm_skip_mask = lm_skip;
    g_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
    model_argmax_valid = 0;
    mv_argmax_lock = 0u;
    ap_bar_count = 0u;
    ap_bar_sense = 0u;
    run_parallel_tid(gemma_forward_batch_worker);
    model_logits_dst = saved_logits_dst;
    model_argmax_ignore_eos = saved_ignore_eos;
    for (unsigned b = 0u; b < batch_n; b++) {
      if (b == only_slot)
        continue;
      if (argmax_out)
        argmax_out[b] = (b + 1u < batch_n) ? tokens[b + 1u] : 0u;
      if (nan_out)
        nan_out[b] = 0;
    }
    if (argmax_out)
      argmax_out[only_slot] = model_argmax_valid ? model_argmax_id : 0u;
    if (nan_out)
      nan_out[only_slot] = model_argmax_has_nan;
    if (slot0_best_val_out) {
      *slot0_best_val_out =
          (only_slot == 0u && model_argmax_valid)
              ? ((slot0_logits == (float *)0)
                     ? gemma_apply_softcap(model_argmax_val)
                     : model_argmax_val)
              : 0.0f;
    }
    return;
  }
  g_batch_ctx.tokens = tokens;
  g_batch_ctx.batch_n = batch_n;
  g_batch_ctx.pos0 = start_pos;
  g_batch_ctx.mode = 2;
  g_batch_ctx.single_lm_slot = batch_n - 1u;
  g_batch_ctx.lm_skip_mask = lm_skip;
  g_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
  g_spec_lm_ctx.batch_n = batch_n;
  g_spec_lm_ctx.ignore_eos = ignore_eos;
  g_spec_lm_ctx.slot0_logits = slot0_logits;
  unsigned p_start = (slot0_logits == (float *)0) ? 0u : 1u;
  unsigned p_end = (batch_n > 1u) ? (batch_n - 1u) : 0u;
  if (g_embeddings.type == GGML_TYPE_Q8_0 &&
      (g_embeddings.width > QUANT_Q8_0_T_MAX_WIDTH ||
       (g_embeddings.width & 63u) != 0u)) {
    p_end = 0u;
  }
  if (g_spec_prune_cap < p_end)
    p_end = g_spec_prune_cap;
  g_spec_prune_cap = 0xffffffffu;
  g_spec_lm_ctx.prune_start = p_start;
  g_spec_lm_ctx.prune_end = p_end;
  g_spec_lm_ctx.multireq_prune_mode = (lm_skip != 0ull) ? 1 : 0;
  g_spec_lm_ctx.active_limit = batch_n;
  g_spec_lm_ctx.slot_prune = lm_skip;
  for (unsigned b = 0u; b < batch_n; b++) {
    g_spec_lm_ctx.prune_suffix_mask[b] = 0ull;
    g_spec_lm_ctx.draft_tok[b] = 0u;
    g_spec_lm_ctx.draft_logit[b] = 0.0f;
    g_spec_lm_ctx.draft_valid[b] = 0;
    g_spec_lm_ctx.best_id[b] = 0u;
    g_spec_lm_ctx.best_val[b] = -1e30f;
    g_spec_lm_ctx.found[b] = 0;
    g_spec_lm_ctx.has_nan[b] = 0;
  }
  if (lm_skip != 0ull && p_start < p_end) {
    for (unsigned b = p_start; b < p_end; b++) {
      if ((lm_skip >> b) & 1ull)
        continue;
      uint64_t smask =
          (((1ull << (batch_n - 1u - b)) - 1ull) << (b + 1u)) & ~lm_skip;
      if (smask == 0ull)
        continue;
      g_spec_lm_ctx.draft_tok[b] = tokens[b + 1u];
      g_spec_lm_ctx.prune_suffix_mask[b] = smask;
    }
  }
  model_argmax_valid = 0;
  mv_argmax_lock = 0u;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(gemma_forward_batch_worker);

  for (unsigned b = 0u; b < batch_n; b++) {
    if ((lm_skip >> b) & 1ull) {
      if (argmax_out)
        argmax_out[b] = (b + 1u < batch_n) ? tokens[b + 1u] : 0u;
      if (nan_out)
        nan_out[b] = 0;
    } else {
      if (argmax_out)
        argmax_out[b] = g_spec_lm_ctx.best_id[b];
      if (nan_out)
        nan_out[b] = g_spec_lm_ctx.has_nan[b];
    }
  }
  if (slot0_best_val_out) {
    *slot0_best_val_out =
        (!(lm_skip & 1ull) && g_spec_lm_ctx.found[0])
            ? gemma_apply_softcap(g_spec_lm_ctx.best_val[0])
            : 0.0f;
  }
}

static __attribute__((unused)) void
model_spec_rollback(unsigned pos, unsigned k, unsigned batch_n) {
  if (!g_spec_valid)
    return;
  unsigned pos0 = g_spec_pos0;
  unsigned n = g_spec_n;
  g_spec_valid = 0;
  if (k >= batch_n || pos != pos0 || batch_n != n)
    return;
  unsigned wipe_from = pos0 + k;
  unsigned wipe_n = batch_n - k;
  // Restore overwritten sliding-window local KV slots in O(n * 12) bytes.
  for (unsigned li = 0u; li < GEMMA_LOCAL_LAYERS; li++) {
    float *k_layer =
        g_local_keys + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
    float *v_layer =
        g_local_values + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
    for (unsigned b = k; b < batch_n; b++) {
      unsigned slot = (pos0 + b) % GEMMA_LOCAL_WINDOW;
      memcpy(k_layer + (size_t)slot * GEMMA_LOCAL, g_spec_local_k_save[li][b],
             (size_t)GEMMA_LOCAL * sizeof(float));
      memcpy(v_layer + (size_t)slot * GEMMA_LOCAL, g_spec_local_v_save[li][b],
             (size_t)GEMMA_LOCAL * sizeof(float));
    }
  }
  // Zero rejected global KV slots for clean hygiene.
  size_t global_bytes = (size_t)wipe_n * GEMMA_MAX_HEAD * sizeof(uint16_t);
  for (unsigned gi = 0u; gi < GEMMA_GLOBAL_LAYERS; gi++) {
    memset(g_global_keys[gi] + (size_t)wipe_from * GEMMA_MAX_HEAD, 0,
           global_bytes);
    memset(g_global_values[gi] + (size_t)wipe_from * GEMMA_MAX_HEAD, 0,
           global_bytes);
  }
}

static __attribute__((unused)) unsigned model_multireq_max_slot_tokens(void) {
  return g_ram_cache_ready ? g_slot_max_tokens : 0u;
}

static __attribute__((unused)) void
model_multireq_reset_slot(unsigned slot_id) {
  if (!g_ram_cache_ready || slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS)
    fail();
  unsigned s = slot_id - 1u;
  memset(g_slot_local_keys[s], 0, GEMMA_LOCAL_CACHE_BYTES);
  memset(g_slot_local_values[s], 0, GEMMA_LOCAL_CACHE_BYTES);
  size_t g_kv_per = (size_t)g_slot_max_tokens * GEMMA_MAX_HEAD * sizeof(uint16_t);
  for (unsigned gi = 0u; gi < GEMMA_GLOBAL_LAYERS; gi++) {
    memset(g_slot_global_keys[s][gi], 0, g_kv_per);
    memset(g_slot_global_values[s][gi], 0, g_kv_per);
  }
}

static __attribute__((unused)) void
model_multireq_snapshot_dn_slot(unsigned slot_id) {
  if (!g_ram_cache_ready || slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS)
    fail();
  unsigned s = slot_id - 1u;
  // Snapshot Slot 0's 12 MiB local SWA ring buffer into private slot `s`;
  // global KV [0..shared_prefix_len-1] is shared zero-copy from Slot 0.
  copy_checkpoint_bytes(g_slot_local_keys[s], g_local_keys,
                        GEMMA_LOCAL_CACHE_BYTES);
  copy_checkpoint_bytes(g_slot_local_values[s], g_local_values,
                        GEMMA_LOCAL_CACHE_BYTES);
}

static __attribute__((unused)) void
model_multireq_spec_commit(const uint32_t *accept_counts) {
  if (!accept_counts || !g_ram_cache_ready || g_mrs_last_plan.n_reqs == 0u)
    fail();
  unsigned sp = g_mrs_last_plan.shared_prefix_len;
  for (uint32_t r = 0u; r < g_mrs_last_plan.n_reqs; r++) {
    uint32_t cnt = g_mrs_last_plan.token_counts[r];
    uint32_t acc = accept_counts[r];
    if (acc > cnt)
      fail();
    if (acc == cnt)
      continue;
    unsigned s = g_mrs_last_plan.slot_ids[r] - 1u;
    unsigned base_pos = g_mrs_last_plan.base_positions[r];
    unsigned off = g_mrs_last_plan.token_offsets[r];
    for (unsigned li = 0u; li < GEMMA_LOCAL_LAYERS; li++) {
      float *k_layer =
          g_slot_local_keys[s] + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
      float *v_layer = g_slot_local_values[s] +
                       (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
      for (uint32_t k = acc; k < cnt; k++) {
        unsigned ring_slot = (base_pos + k) % GEMMA_LOCAL_WINDOW;
        memcpy(k_layer + (size_t)ring_slot * GEMMA_LOCAL,
               g_spec_local_k_save[li][off + k],
               (size_t)GEMMA_LOCAL * sizeof(float));
        memcpy(v_layer + (size_t)ring_slot * GEMMA_LOCAL,
               g_spec_local_v_save[li][off + k],
               (size_t)GEMMA_LOCAL * sizeof(float));
      }
    }
    unsigned wipe_rel = (base_pos - sp) + acc;
    unsigned wipe_n = cnt - acc;
    size_t global_bytes = (size_t)wipe_n * GEMMA_MAX_HEAD * sizeof(uint16_t);
    for (unsigned gi = 0u; gi < GEMMA_GLOBAL_LAYERS; gi++) {
      memset(g_slot_global_keys[s][gi] + (size_t)wipe_rel * GEMMA_MAX_HEAD, 0,
             global_bytes);
      memset(g_slot_global_values[s][gi] + (size_t)wipe_rel * GEMMA_MAX_HEAD, 0,
             global_bytes);
    }
  }
}

static void model_forward_batch_multi_req_spec_impl(
    const MultiReqSpecPlan *plan, float *logits_out, uint32_t *argmax_out,
    uint32_t *nan_mask, const MultiReqAutoCommitExt *ac_cfg,
    uint32_t *accept_counts_out, int *did_commit_out) {
  int direct_commit =
      plan && (plan->reserved & AIAH_MULTIREQ_SPEC_FLAG_DIRECT_COMMIT) != 0u;
  uint32_t max_total = direct_commit ? AIAH_MULTIREQ_MAX_DIRECT_TOTAL
                                     : AIAH_MULTIREQ_MAX_SPEC_TOTAL;
  uint32_t max_per_req = direct_commit ? AIAH_MULTIREQ_MAX_DIRECT_PER_REQ
                                       : AIAH_MULTIREQ_MAX_SPEC_PER_REQ;
  if (!plan || !g_ram_cache_ready || plan->n_reqs == 0u ||
      plan->n_reqs > AIAH_MAX_CONCURRENT_REQS || plan->total_tokens == 0u ||
      plan->total_tokens > max_total ||
      plan->total_tokens > AIAH_PREFILL_BATCH || logits_out != (float *)0) {
    fail();
  }
  uint32_t shared_p = plan->shared_prefix_len;
  uint32_t seen_slots = 0u;
  for (uint32_t r = 0u; r < plan->n_reqs; r++) {
    uint32_t slot_id = plan->slot_ids[r];
    uint32_t base_pos = plan->base_positions[r];
    uint32_t cnt = plan->token_counts[r];
    uint32_t off = plan->token_offsets[r];
    if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS || cnt == 0u ||
        cnt > max_per_req || off + cnt > plan->total_tokens ||
        base_pos < shared_p) {
      fail();
    }
    uint32_t slot_bit = 1u << (slot_id - 1u);
    if ((seen_slots & slot_bit) != 0u)
      fail();
    seen_slots |= slot_bit;
    uint32_t last_pos = base_pos + cnt - 1u;
    if ((last_pos - shared_p) >= g_slot_max_tokens ||
        last_pos >= g_active_context) {
      fail();
    }
  }

  unsigned total = plan->total_tokens;
  g_mrs_last_plan = *plan;
  for (uint32_t r = 0u; r < plan->n_reqs; r++) {
    uint32_t off = plan->token_offsets[r];
    uint32_t cnt = plan->token_counts[r];
    uint32_t base_pos = plan->base_positions[r];
    for (uint32_t j = 0u; j < cnt; j++) {
      g_mrs_last_plan.positions[off + j] = base_pos + j;
      g_mrs_last_plan.req_of_tok[off + j] = r;
    }
  }
  uint64_t lm_skip =
      (logits_out == (float *)0) ? batch_slots_spec_lm_skip_mask(plan) : 0ull;
  uint64_t lm_active_mask =
      (total >= 64u) ? ~0ull : ((1ull << total) - 1ull);
  int skip_all_lm = (logits_out == (float *)0) &&
                    ((lm_active_mask & ~lm_skip) == 0ull);
  g_batch_ctx.tokens = g_mrs_last_plan.tokens;
  g_batch_ctx.batch_n = total;
  g_batch_ctx.pos0 = 0u;
  g_batch_ctx.mode = skip_all_lm ? 0 : 2;
  g_batch_ctx.single_lm_slot = total - 1u;
  g_batch_ctx.lm_skip_mask = skip_all_lm ? 0ull : lm_skip;
  g_batch_ctx.multireq_plan = &g_mrs_last_plan;
  g_spec_lm_ctx.batch_n = total;
  g_spec_lm_ctx.ignore_eos = model_argmax_ignore_eos;
  g_spec_lm_ctx.slot0_logits = (float *)0;
  g_spec_lm_ctx.prune_start = 0u;
  g_spec_lm_ctx.prune_end = 0u;
  g_spec_lm_ctx.multireq_prune_mode = (!skip_all_lm && lm_skip != 0ull) ? 1 : 0;
  g_spec_lm_ctx.active_limit = total;
  g_spec_lm_ctx.slot_prune = skip_all_lm ? 0ull : lm_skip;
  for (unsigned b = 0u; b < total; b++) {
    g_spec_lm_ctx.prune_suffix_mask[b] = 0ull;
    g_spec_lm_ctx.draft_tok[b] = 0u;
    g_spec_lm_ctx.draft_logit[b] = 0.0f;
    g_spec_lm_ctx.draft_valid[b] = 0;
    g_spec_lm_ctx.best_id[b] = 0u;
    g_spec_lm_ctx.best_val[b] = -1e30f;
    g_spec_lm_ctx.found[b] = 0;
    g_spec_lm_ctx.has_nan[b] = 0;
  }
  if ((plan->reserved & AIAH_MULTIREQ_SPEC_FLAG_B3_PRUNE) != 0u &&
      !(g_embeddings.type == GGML_TYPE_Q8_0 &&
        (g_embeddings.width > QUANT_Q8_0_T_MAX_WIDTH ||
         (g_embeddings.width & 63u) != 0u))) {
    int any_spec = 0;
    for (uint32_t r = 0u; r < plan->n_reqs; r++) {
      uint32_t off = plan->token_offsets[r];
      uint32_t cnt = plan->token_counts[r];
      if (cnt <= 1u)
        continue;
      uint32_t reason_limit = cnt;
      if (ac_cfg && ac_cfg->end_think_tok != 0u &&
          ac_cfg->reasoning_rem[r] != AIAH_MULTIREQ_REASONING_INACTIVE &&
          ac_cfg->reasoning_rem[r] < reason_limit) {
        reason_limit = ac_cfg->reasoning_rem[r];
      }
      for (uint32_t j = 0u; j + 1u < cnt; j++) {
        uint32_t b = off + j;
        if (j >= reason_limit) {
          g_spec_lm_ctx.prune_suffix_mask[b] = 0ull;
          continue;
        }
        g_spec_lm_ctx.draft_tok[b] = plan->tokens[off + j + 1u];
        g_spec_lm_ctx.draft_valid[b] = 0;
        g_spec_lm_ctx.prune_suffix_mask[b] =
            (((1ull << (cnt - 1u - j)) - 1ull) << (off + j + 1u));
        any_spec = 1;
      }
    }
    if (any_spec) {
      g_spec_lm_ctx.multireq_prune_mode = 1;
      g_spec_lm_ctx.prune_start = 0u;
      g_spec_lm_ctx.prune_end = total;
    }
  }
  model_argmax_valid = 0;
  mv_argmax_lock = 0u;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(gemma_forward_batch_worker);
  g_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;

  uint32_t mask = 0u;
  uint32_t local_argmax[AIAH_MULTIREQ_MAX_DIRECT_TOTAL] = {0u};
  for (unsigned b = 0u; b < total; b++) {
    uint32_t bid = g_spec_lm_ctx.found[b] ? g_spec_lm_ctx.best_id[b] : 0u;
    local_argmax[b] = bid;
    if (argmax_out)
      argmax_out[b] = bid;
    if (g_spec_lm_ctx.has_nan[b])
      mask |= (1u << (b & 31u));
  }
  if (nan_mask)
    *nan_mask = mask;

  int did_commit = 0;
  if (ac_cfg != (const MultiReqAutoCommitExt *)0 && mask == 0u) {
    uint32_t acc[AIAH_MAX_CONCURRENT_REQS] = {0u};
    batch_slots_compute_accept_counts(plan, local_argmax, ac_cfg, acc);
    model_multireq_spec_commit(acc);
    did_commit = 1;
    if (accept_counts_out) {
      for (uint32_t r = 0u; r < plan->n_reqs; r++)
        accept_counts_out[r] = acc[r];
    }
  }
  if (did_commit_out)
    *did_commit_out = did_commit;
}

static __attribute__((unused)) void
model_forward_batch_multi_req_spec(const MultiReqSpecPlan *plan,
                                   float *logits_out, uint32_t *argmax_out,
                                   uint32_t *nan_mask) {
  model_forward_batch_multi_req_spec_impl(
      plan, logits_out, argmax_out, nan_mask,
      (const MultiReqAutoCommitExt *)0, (uint32_t *)0, (int *)0);
}

static __attribute__((unused)) void
model_forward_batch_multi_req_spec_autocommit(
    const MultiReqSpecPlan *plan, uint32_t *argmax_out, uint32_t *nan_mask,
    const MultiReqAutoCommitExt *ac_cfg, uint32_t *accept_counts_out,
    int *did_commit_out) {
  model_forward_batch_multi_req_spec_impl(plan, (float *)0, argmax_out,
                                          nan_mask, ac_cfg, accept_counts_out,
                                          did_commit_out);
}

static __attribute__((unused)) void
model_forward_batch_multi_req(const MultiReqBatchPlan *plan, float *logits_out,
                              uint32_t *argmax_out, uint32_t *nan_mask) {
  if (!plan || plan->n_active == 0u || plan->n_active > AIAH_MAX_CONCURRENT_REQS)
    fail();
  uint32_t counts[AIAH_MAX_CONCURRENT_REQS];
  const uint32_t *ptrs[AIAH_MAX_CONCURRENT_REQS];
  for (uint32_t r = 0u; r < plan->n_active; r++) {
    counts[r] = 1u;
    ptrs[r] = &plan->tokens[r];
  }
  MultiReqSpecPlan splan;
  uint32_t built = batch_slots_build_spec_plan(
      plan->n_active, plan->shared_prefix_len, plan->slot_ids, plan->positions,
      ptrs, counts, &splan);
  if (built != plan->n_active)
    fail();
  model_forward_batch_multi_req_spec(&splan, logits_out, argmax_out, nan_mask);
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#endif
