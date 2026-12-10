#ifndef AIAH_METAL_KERNEL_MOE_MODEL_C
#define AIAH_METAL_KERNEL_MOE_MODEL_C

#include "quant.h"
#include "moe.h"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE

// Zero-allocation, strictly 0-ULP RAM-resident Mixture-of-Experts model family
// supporting OLMoE-1B-7B (64 experts, top-8, softmax, full-width QK-norm) and
// Qwen3-MoE / Qwen3.5-MoE / Qwen2-MoE (softmax or sigmoid+bias gating,
// norm_topk_prob, routed_scaling_factor, per-head QK-norm, optional shared
// expert with optional sigmoid gate).
//
// Compiled ONLY when AIAH_MODEL_FAMILY == AIAH_MODEL_MOE (0 bytes emitted into
// dense Qwen3.5 and Gemma 4 ELFs).

#ifndef MODEL_VOCAB
#define MODEL_VOCAB 50304u
#endif

enum {
  MOE_MAX_LAYERS = 48u,
  MOE_MAX_HIDDEN = 4096u,
  MOE_MAX_FFN = 4096u,
  MOE_MAX_BATCH_MODEL = 64u,
  MOE_MAX_VOCAB = 152064u,
  MOE_MAX_HEADS = 64u,
  MOE_MAX_HEAD_DIM = 256u,
  MOE_RANK_STRIDE_MAX = MOE_MAX_HIDDEN + 16u,
  MOE_LM_TILE_ROWS = 256u,
};

_Static_assert(MOE_MAX_BATCH_MODEL <= AIAH_PREFILL_BATCH,
               "MOE_MAX_BATCH_MODEL must fit in AIAH_PREFILL_BATCH");
_Static_assert(MOE_MAX_BATCH_MODEL <= MOE_MAX_BATCH,
               "MOE_MAX_BATCH_MODEL must fit in moe.h MOE_MAX_BATCH");

typedef struct {
  // Pre-attention norm & GQA/MHA attention projections
  Tensor attn_norm;
  Tensor attn_q;
  Tensor attn_q_bias;
  Tensor attn_q_norm;
  Tensor attn_k;
  Tensor attn_k_bias;
  Tensor attn_k_norm;
  Tensor attn_v;
  Tensor attn_v_bias;
  Tensor attn_output;
  // Post-attention / pre-FFN norm
  Tensor ffn_norm;
  // MoE router weight [hidden, n_experts] + optional bias [n_experts]
  Tensor ffn_gate_inp;
  Tensor ffn_gate_inp_b;
  // Stacked 3D routed expert weights:
  //   gate/up: [hidden, expert_ffn, n_experts]
  //   down:    [expert_ffn, hidden, n_experts]
  Tensor3D ffn_gate_exps;
  Tensor3D ffn_up_exps;
  Tensor3D ffn_down_exps;
  // Optional shared expert (Qwen2-MoE / Qwen3.5-MoE / DeepSeek)
  Tensor ffn_gate_shexp;
  Tensor ffn_up_shexp;
  Tensor ffn_down_shexp;
  Tensor ffn_gate_inp_shexp;
} MoeLayer;

// Dynamic model configuration discovered from GGUF v3 header in model_index().
static MoeLayer moe_layers[MOE_MAX_LAYERS];
static Tensor moe_embeddings;
static Tensor moe_output_norm;
static Tensor moe_output;
static Tensor moe_rope_freqs;

static char moe_arch[32];
static unsigned moe_n_layers;
static unsigned moe_hidden;
static unsigned moe_n_heads;
static unsigned moe_n_kv_heads;
static unsigned moe_head_dim;
static unsigned moe_q_dim;
static unsigned moe_kv_dim;
static unsigned moe_rope_dim;
static unsigned moe_n_experts;
static unsigned moe_top_k;
static unsigned moe_expert_ffn;
static unsigned moe_shared_ffn;
static unsigned moe_n_vocab = MODEL_VOCAB;
static float moe_rms_eps = 1e-5f;
static float moe_rope_freq_base = 10000.0f;
static MoeRouterConfig moe_router_cfg;

static int moe_has_gguf_eos;
static unsigned moe_gguf_eos_id;
static int moe_has_gguf_eot;
static unsigned moe_gguf_eot_id;

// Telemetry for Innovation #2 (expert-budget speculative horizon) & tests.
static uint32_t moe_last_batch_max_unique;
static uint32_t moe_last_batch_sum_unique;
static uint64_t moe_total_expert_loads;
static uint64_t moe_total_routed_evals;

// Static .bss activation scratch buffers (zero heap allocation, ~25 MiB total,
// well within the 55 MiB low-RAM ELF limit below SAMPLER_LOGITS_BASE = 56 MiB).
static float moe_x[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN]
    __attribute__((aligned(64)));
static float moe_normed[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN]
    __attribute__((aligned(64)));
static float moe_tmp[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN]
    __attribute__((aligned(64)));

typedef union {
  struct {
    float q[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
    float k[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
    float v[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
    float attended[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
  } attn;
  struct {
    float gather_in[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
    float exp_gate[MOE_MAX_BATCH_MODEL][MOE_MAX_FFN];
    float exp_up[MOE_MAX_BATCH_MODEL][MOE_MAX_FFN];
    float exp_down[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
    float shared_out[MOE_MAX_BATCH_MODEL][MOE_MAX_HIDDEN];
  } ffn;
} MoeScratchUnion;

static MoeScratchUnion moe_scratch __attribute__((aligned(64)));

// Strided per-rank expert output buffer with +16-float (+64 B) L1d bank stagger.
static float moe_rank_out[(size_t)MOE_MAX_BATCH_MODEL * MOE_MAX_TOP_K *
                          MOE_RANK_STRIDE_MAX] __attribute__((aligned(64)));

static float moe_router_logits[MOE_MAX_BATCH_MODEL][MOE_MAX_EXPERTS]
    __attribute__((aligned(64)));
static MoeRouteResult moe_route_res __attribute__((aligned(64)));
static MoeExpertGroup moe_expert_grp __attribute__((aligned(64)));

static float moe_rope_inv_freq[MOE_MAX_HEAD_DIM / 2u]
    __attribute__((aligned(64)));
static float moe_rope_cos[MOE_MAX_BATCH_MODEL][MOE_MAX_HEAD_DIM / 2u]
    __attribute__((aligned(64)));
static float moe_rope_sin[MOE_MAX_BATCH_MODEL][MOE_MAX_HEAD_DIM / 2u]
    __attribute__((aligned(64)));
static float moe_lm_tile[MOE_MAX_BATCH_MODEL][MOE_LM_TILE_ROWS]
    __attribute__((aligned(64)));

// Per-vCPU L1d/L2-private expert FFN scratch buffers (zero large stack arrays
// on AP stacks; 148 KiB total .bss, 64-byte aligned, zero false sharing).
static float moe_exp_g_tid[MAX_WORKERS][MOE_MAX_FFN]
    __attribute__((aligned(64)));
static float moe_exp_u_tid[MAX_WORKERS][MOE_MAX_FFN]
    __attribute__((aligned(64)));
static int8_t moe_exp_q8_tid[MAX_WORKERS][MOE_MAX_FFN]
    __attribute__((aligned(64)));
static float moe_exp_q8_scale_tid[MAX_WORKERS][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));
static int32_t moe_exp_q8_xsum_tid[MAX_WORKERS][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));

static float vocab_logits[MOE_MAX_VOCAB] __attribute__((aligned(64)));

// FP16 KV cache pointers inside CACHE_STORAGE_BASE (64 MiB .. 2 GiB low RAM).
static uint16_t *moe_kv_k[MOE_MAX_LAYERS];
static uint16_t *moe_kv_v[MOE_MAX_LAYERS];
static float *moe_scores;
static unsigned moe_active_context;

// ---------------------------------------------------------------------------
// 9-symbol model contract helpers
// ---------------------------------------------------------------------------
static inline int model_end_of_generation(unsigned id) {
  if (moe_has_gguf_eos && id == moe_gguf_eos_id)
    return 1;
  if (moe_has_gguf_eot && id == moe_gguf_eot_id)
    return 1;
  return aiah_is_eos_id(id);
}

static inline unsigned model_vocab_size(void) { return moe_n_vocab; }

// ---------------------------------------------------------------------------
// Innovation #2: Expert-Budget Speculative Horizon Helper
// ---------------------------------------------------------------------------
// Dynamically trims speculative draft length K when unique active experts per
// layer spike above 2.5x or 3.0x top_k, bounding expert DRAM bandwidth strictly
// below dense verification cost. Pure integer arithmetic, strictly monotonic.
static inline uint32_t moe_adaptive_draft_limit(uint32_t last_unique_experts,
                                                uint32_t top_k,
                                                uint32_t n_experts,
                                                uint32_t max_draft) {
  if (max_draft <= 1u || top_k == 0u || n_experts == 0u ||
      last_unique_experts == 0u) {
    return max_draft;
  }
  uint32_t u =
      last_unique_experts > n_experts ? n_experts : last_unique_experts;
  if ((uint64_t)u > 4ull * (uint64_t)top_k) {
    return 1u;
  }
  if ((uint64_t)u > 3ull * (uint64_t)top_k) {
    uint32_t lim = max_draft / 3u;
    return lim < 1u ? 1u : lim;
  }
  if (2ull * (uint64_t)u > 5ull * (uint64_t)top_k) {
    uint32_t lim = max_draft / 2u;
    return lim < 1u ? 1u : lim;
  }
  return max_draft;
}

// ---------------------------------------------------------------------------
// Unified 0-ULP dequantization & single/batch matvec (Q6_K/Q4_K/Q8_0/Q4_0/F16/F32)
// ---------------------------------------------------------------------------
static void moe_dequant_row(Tensor t, unsigned row, float *out) {
  const uint8_t *p = tensor_row_addr(t, row);
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K) {
    dequant_row_q6_k(p, out, t.width);
    return;
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q4_K) {
    dequant_row_q4_k(p, out, t.width);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (t.type == GGML_TYPE_Q8_0) {
    for (unsigned i = 0u; i < t.width; i += 32u) {
      uint16_t d_bits;
      __builtin_memcpy(&d_bits, p, sizeof(d_bits));
      float d = half_value[d_bits];
      const int8_t *qs = (const int8_t *)(p + 2);
      for (unsigned j = 0u; j < 32u; j++)
        out[i + j] = (float)qs[j] * d;
      p += 34;
    }
    return;
  }
#endif
#if AIAH_ENABLE_Q4_0
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = tensor_row_bytes(t.width, t.type) * 4u;
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(weights_base + t.offset +
                              (size_t)(row >> 2) * tile_bytes);
    dequant_row_q4_0_4x8(blks, row & 3u, out, t.width);
    return;
  }
  if (t.type == GGML_TYPE_Q4_0) {
    dequant_row_q4_0(p, out, t.width);
    return;
  }
#endif
  if (t.type == GGML_TYPE_F16) {
    const uint16_t *w = (const uint16_t *)p;
    for (unsigned i = 0u; i < t.width; i++)
      out[i] = half_value[w[i]];
    return;
  }
  if (t.type == GGML_TYPE_F32) {
    const float *w = (const float *)p;
    for (unsigned i = 0u; i < t.width; i++)
      out[i] = w[i];
    return;
  }
  fail();
}

// SMP worker state for F32 / F16 / Q4_0 batched matvec (0-ULP bit-exact with
// single-token evaluation while streaming each weight row ONCE across batch_n).
static Tensor moe_mv_t;
static const float *moe_mv_in;
static unsigned moe_mv_in_stride;
static float *moe_mv_out;
static unsigned moe_mv_out_stride;
static unsigned moe_mv_batch_n;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,avx512vl,fma"))) static float
moe_dot_f32_avx512(const float *w, const float *x, unsigned width) {
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  unsigned i = 0u;
  for (; i + 32u <= width; i += 32u) {
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i + 16u),
                         _mm512_loadu_ps(x + i + 16u), a1);
  }
  for (; i + 16u <= width; i += 16u)
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), a0);
  float sum = hsum16_ps(_mm512_add_ps(a0, a1));
  for (; i < width; i++)
    sum += w[i] * x[i];
  return sum;
}

__attribute__((target("avx2,fma"))) static float
moe_dot_f32_avx2(const float *w, const float *x, unsigned width) {
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8u),
                         _mm256_loadu_ps(x + i + 8u), a1);
  }
  for (; i + 8u <= width; i += 8u)
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
  float sum = hsum8_ps_core(_mm256_add_ps(a0, a1));
  for (; i < width; i++)
    sum += w[i] * x[i];
  return sum;
}

__attribute__((target("avx512f,avx512vl,fma,f16c"))) static float
moe_dot_f16_avx512(const uint16_t *w, const float *x, unsigned width) {
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  unsigned i = 0u;
  for (; i + 32u <= width; i += 32u) {
    __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w + i)));
    __m512 w1 =
        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w + i + 16u)));
    a0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i), a0);
    a1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + i + 16u), a1);
  }
  for (; i + 16u <= width; i += 16u) {
    __m512 w0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w + i)));
    a0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i), a0);
  }
  float sum = hsum16_ps(_mm512_add_ps(a0, a1));
  for (; i < width; i++)
    sum += half_value[w[i]] * x[i];
  return sum;
}

__attribute__((target("avx2,fma,f16c"))) static float
moe_dot_f16_avx2(const uint16_t *w, const float *x, unsigned width) {
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 16u <= width; i += 16u) {
    __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
    __m256 w1 =
        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8u)));
    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8u), a1);
  }
  for (; i + 8u <= width; i += 8u) {
    __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
  }
  float sum = hsum8_ps_core(_mm256_add_ps(a0, a1));
  for (; i < width; i++)
    sum += half_value[w[i]] * x[i];
  return sum;
}
#endif

static void moe_matvec_fp_range(Tensor t, const float *in_base,
                                unsigned in_stride, float *out_base,
                                unsigned out_stride, unsigned batch_n,
                                unsigned start, unsigned end) {
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  if (t.type == GGML_TYPE_F32) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni && width >= 32u) {
      for (unsigned r = start; r < end; r++) {
        const float *w = (const float *)(base + (size_t)r * row_bytes);
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + r] = moe_dot_f32_avx512(w, x, width);
        }
      }
      return;
    }
    if (use_avx2 && use_fma && width >= 16u) {
      for (unsigned r = start; r < end; r++) {
        const float *w = (const float *)(base + (size_t)r * row_bytes);
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + r] = moe_dot_f32_avx2(w, x, width);
        }
      }
      return;
    }
#endif
    for (unsigned r = start; r < end; r++) {
      const float *w = (const float *)(base + (size_t)r * row_bytes);
      for (unsigned b = 0u; b < batch_n; b++) {
        const float *x = in_base + (size_t)b * in_stride;
        float sum = 0.0f;
        for (unsigned i = 0u; i < width; i++)
          sum += w[i] * x[i];
        out_base[(size_t)b * out_stride + r] = sum;
      }
    }
  } else if (t.type == GGML_TYPE_F16) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni && width >= 32u) {
      for (unsigned r = start; r < end; r++) {
        const uint16_t *w = (const uint16_t *)(base + (size_t)r * row_bytes);
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + r] = moe_dot_f16_avx512(w, x, width);
        }
      }
      return;
    }
    if (use_avx2 && use_fma && use_f16c && width >= 16u) {
      for (unsigned r = start; r < end; r++) {
        const uint16_t *w = (const uint16_t *)(base + (size_t)r * row_bytes);
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + r] = moe_dot_f16_avx2(w, x, width);
        }
      }
      return;
    }
#endif
    for (unsigned r = start; r < end; r++) {
      const uint16_t *w = (const uint16_t *)(base + (size_t)r * row_bytes);
      for (unsigned b = 0u; b < batch_n; b++) {
        const float *x = in_base + (size_t)b * in_stride;
        float sum = 0.0f;
        for (unsigned i = 0u; i < width; i++)
          sum += half_value[w[i]] * x[i];
        out_base[(size_t)b * out_stride + r] = sum;
      }
    }
  } else {
    fail();
  }
}

static void moe_matvec_fp_worker(unsigned tid) {
  Tensor t = moe_mv_t;
  int did_static = 0;
  unsigned start, end;
  unsigned chunk = t.rows <= 64u ? 4u : 32u;
  while (smp_next_range(tid, t.rows, 1u, chunk, &did_static, &start, &end)) {
    moe_matvec_fp_range(t, moe_mv_in, moe_mv_in_stride, moe_mv_out,
                        moe_mv_out_stride, moe_mv_batch_n, start, end);
  }
}

static void moe_prepare_batch_for_type(uint32_t type, const float *in_base,
                                       unsigned in_stride, unsigned width,
                                       unsigned batch_n) {
  if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16)
    return;
  if (batch_n == 1u) {
    prepare_input_for_type(type, in_base, width);
    return;
  }
  prepare_batch_for_type(type, in_base, in_stride, batch_n, width);
}

static void moe_matvec_batch_prepared(Tensor t, const float *in_base,
                                      unsigned in_stride, float *out_base,
                                      unsigned out_stride, unsigned batch_n) {
  if (batch_n == 0u)
    return;
  if (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16) {
    if (ap_workers && t.rows >= 64u) {
      moe_mv_t = t;
      moe_mv_in = in_base;
      moe_mv_in_stride = in_stride;
      moe_mv_out = out_base;
      moe_mv_out_stride = out_stride;
      moe_mv_batch_n = batch_n;
      run_parallel_tid(moe_matvec_fp_worker);
    } else {
      moe_matvec_fp_range(t, in_base, in_stride, out_base, out_stride, batch_n,
                          0u, t.rows);
    }
    return;
  }
  if (batch_n == 1u) {
    matvec_prepared(t, out_base);
    return;
  }
  matvec_batch_prepared(t, out_base, out_stride, batch_n);
}

static void moe_matvec_batch(Tensor t, const float *in_base, unsigned in_stride,
                             float *out_base, unsigned out_stride,
                             unsigned batch_n) {
  moe_prepare_batch_for_type(t.type, in_base, in_stride, t.width, batch_n);
  moe_matvec_batch_prepared(t, in_base, in_stride, out_base, out_stride,
                            batch_n);
}

static void moe_matvec(Tensor t, const float *in, float *out) {
  moe_matvec_batch(t, in, t.width, out, t.rows, 1u);
}

// ---------------------------------------------------------------------------
// Dynamic GGUF v3 metadata & tensor discovery (OLMoE + Qwen3-MoE / Qwen3.5-MoE)
// ---------------------------------------------------------------------------
static int moe_gguf_is_int_type(uint32_t type) {
  return type == 0u || type == 1u || type == 2u || type == 3u || type == 4u ||
         type == 5u || type == 7u || type == 10u || type == 11u;
}

static int moe_gguf_is_float_type(uint32_t type) {
  return type == 6u || type == 12u;
}

static uint32_t moe_gguf_read_u32_any(uint32_t type) {
  if (type == 0u || type == 1u || type == 7u) {
    uint8_t v = model_mem[gguf_take(1u)];
    return (uint32_t)v;
  }
  if (type == 2u || type == 3u) {
    uint16_t v;
    __builtin_memcpy(&v, model_mem + gguf_take(2u), sizeof(v));
    return (uint32_t)v;
  }
  if (type == 4u || type == 5u) {
    return gguf_u32();
  }
  if (type == 10u || type == 11u) {
    return (uint32_t)gguf_u64();
  }
  fail();
  return 0u;
}

static float moe_gguf_read_f32_any(uint32_t type) {
  if (type == 6u) {
    return as_float(gguf_u32());
  }
  if (type == 12u) {
    union {
      uint64_t u;
      double d;
    } v = {.u = gguf_u64()};
    return (float)v.d;
  }
  fail();
  return 0.0f;
}

static int moe_key_suffix_is(uint64_t at, uint32_t len, const char *suffix) {
  // Match "<arch>.<suffix>" while ignoring non-architecture namespaces.
  uint32_t dot = 0u;
  while (dot < len && model_mem[at + dot] != (uint8_t)'.')
    dot++;
  if (dot == 0u || dot >= len)
    return 0;
  if (model_string_is(at, dot, "general") ||
      model_string_is(at, dot, "tokenizer") ||
      model_string_is(at, dot, "quantize"))
    return 0;
  return model_string_is(at + dot + 1u, len - dot - 1u, suffix);
}

static void moe_register_tensor_2d(const char *name, Tensor t) {
#define BIND_W(key, dest)                                                      \
  if (str_equals(name, key ".weight")) {                                       \
    dest = t;                                                                  \
    return;                                                                    \
  }
#define BIND_EXACT(key, dest)                                                  \
  if (str_equals(name, key)) {                                                 \
    dest = t;                                                                  \
    return;                                                                    \
  }
  if (name[0] == 'b' && name[1] == 'l' && name[2] == 'k' && name[3] == '.') {
    const char *p = name + 4;
    unsigned n = 0u;
    if (*p < '0' || *p > '9')
      fail();
    while (*p >= '0' && *p <= '9')
      n = n * 10u + (unsigned)(*p++ - '0');
    if (*p++ != '.' || n >= MOE_MAX_LAYERS)
      fail();
    name = p;
    MoeLayer *l = &moe_layers[n];
    BIND_W("attn_norm", l->attn_norm);
    BIND_W("attn_q", l->attn_q);
    BIND_EXACT("attn_q.bias", l->attn_q_bias);
    BIND_W("attn_q_norm", l->attn_q_norm);
    BIND_W("attn_k", l->attn_k);
    BIND_EXACT("attn_k.bias", l->attn_k_bias);
    BIND_W("attn_k_norm", l->attn_k_norm);
    BIND_W("attn_v", l->attn_v);
    BIND_EXACT("attn_v.bias", l->attn_v_bias);
    BIND_W("attn_output", l->attn_output);
    BIND_W("ffn_norm", l->ffn_norm);
    BIND_W("post_attention_norm", l->ffn_norm);
    BIND_W("ffn_gate_inp", l->ffn_gate_inp);
    BIND_EXACT("ffn_gate_inp.bias", l->ffn_gate_inp_b);
    BIND_W("ffn_gate_inp_b", l->ffn_gate_inp_b);
    BIND_EXACT("ffn_gate_inp_b", l->ffn_gate_inp_b);
    BIND_EXACT("exp_probs_b.bias", l->ffn_gate_inp_b);
    BIND_W("exp_probs_b", l->ffn_gate_inp_b);
    BIND_EXACT("exp_probs_b", l->ffn_gate_inp_b);
    BIND_W("ffn_gate_shexp", l->ffn_gate_shexp);
    BIND_W("ffn_up_shexp", l->ffn_up_shexp);
    BIND_W("ffn_down_shexp", l->ffn_down_shexp);
    BIND_W("ffn_gate_inp_shexp", l->ffn_gate_inp_shexp);
    return;
  }
  BIND_W("token_embd", moe_embeddings);
  BIND_W("output_norm", moe_output_norm);
  BIND_W("output", moe_output);
  BIND_W("rope_freqs", moe_rope_freqs);
#undef BIND_W
#undef BIND_EXACT
}

static void moe_register_tensor_3d(const char *name, Tensor3D t3d) {
  if (!(name[0] == 'b' && name[1] == 'l' && name[2] == 'k' && name[3] == '.'))
    return;
  const char *p = name + 4;
  unsigned n = 0u;
  if (*p < '0' || *p > '9')
    fail();
  while (*p >= '0' && *p <= '9')
    n = n * 10u + (unsigned)(*p++ - '0');
  if (*p++ != '.' || n >= MOE_MAX_LAYERS)
    fail();
  MoeLayer *l = &moe_layers[n];
  if (str_equals(p, "ffn_gate_exps.weight")) {
    l->ffn_gate_exps = t3d;
    return;
  }
  if (str_equals(p, "ffn_up_exps.weight")) {
    l->ffn_up_exps = t3d;
    return;
  }
  if (str_equals(p, "ffn_down_exps.weight")) {
    l->ffn_down_exps = t3d;
    return;
  }
}

static void model_index(void) {
  memset(moe_layers, 0, sizeof(moe_layers));
  memset(&moe_embeddings, 0, sizeof(moe_embeddings));
  memset(&moe_output_norm, 0, sizeof(moe_output_norm));
  memset(&moe_output, 0, sizeof(moe_output));
  memset(&moe_rope_freqs, 0, sizeof(moe_rope_freqs));
  memset(moe_arch, 0, sizeof(moe_arch));

  moe_n_layers = 0u;
  moe_hidden = 0u;
  moe_n_heads = 0u;
  moe_n_kv_heads = 0u;
  moe_head_dim = 0u;
  moe_rope_dim = 0u;
  moe_n_experts = 0u;
  moe_top_k = 0u;
  moe_expert_ffn = 0u;
  moe_shared_ffn = 0u;
  moe_n_vocab = MODEL_VOCAB;
  moe_rms_eps = 1e-5f;
  moe_rope_freq_base = 10000.0f;
  moe_has_gguf_eos = 0;
  moe_gguf_eos_id = 0u;
  moe_has_gguf_eot = 0;
  moe_gguf_eot_id = 0u;
  moe_last_batch_max_unique = 0u;
  moe_last_batch_sum_unique = 0u;
  moe_total_expert_loads = 0ull;
  moe_total_routed_evals = 0ull;

  int has_rms_eps = 0;
  int has_rope_base = 0;
  int has_gating_func = 0;
  int has_norm_topk = 0;
  int gating_mode = MOE_GATE_SOFTMAX;
  int norm_topk_prob = 0;
  float routed_scale = 1.0f;
  uint64_t gguf_align = 32ull;
  unsigned ffn_length_fallback = 0u;

  gguf_cursor = 0;
  if (gguf_u32() != 0x46554747u || gguf_u32() != 3u)
    fail();
  uint64_t nt = gguf_u64();
  uint64_t nk = gguf_u64();
  for (uint64_t i = 0; i < nk; i++) {
    uint32_t klen;
    uint64_t kat = gguf_string_pos(&klen);
    uint32_t type = gguf_u32();
    if (model_string_is(kat, klen, "general.architecture") && type == 8u) {
      uint32_t vlen;
      uint64_t vat = gguf_string_pos(&vlen);
      uint32_t copy_n = vlen < (sizeof(moe_arch) - 1u)
                            ? vlen
                            : (uint32_t)(sizeof(moe_arch) - 1u);
      for (uint32_t j = 0u; j < copy_n; j++)
        moe_arch[j] = (char)model_mem[vat + j];
      moe_arch[copy_n] = 0;
    } else if (model_string_is(kat, klen, "general.alignment") &&
               moe_gguf_is_int_type(type)) {
      uint32_t align = moe_gguf_read_u32_any(type);
      if (align >= 1u && (align & (align - 1u)) == 0u)
        gguf_align = (uint64_t)align;
    } else if (model_string_is(kat, klen, "tokenizer.ggml.eos_token_id") &&
               moe_gguf_is_int_type(type)) {
      moe_gguf_eos_id = moe_gguf_read_u32_any(type);
      moe_has_gguf_eos = 1;
    } else if (model_string_is(kat, klen, "tokenizer.ggml.eot_token_id") &&
               moe_gguf_is_int_type(type)) {
      moe_gguf_eot_id = moe_gguf_read_u32_any(type);
      moe_has_gguf_eot = 1;
    } else if (moe_key_suffix_is(kat, klen, "block_count") &&
               moe_gguf_is_int_type(type)) {
      moe_n_layers = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "embedding_length") &&
               moe_gguf_is_int_type(type)) {
      moe_hidden = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "attention.head_count") &&
               moe_gguf_is_int_type(type)) {
      moe_n_heads = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "attention.head_count_kv") &&
               moe_gguf_is_int_type(type)) {
      moe_n_kv_heads = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "attention.key_length") &&
               moe_gguf_is_int_type(type)) {
      moe_head_dim = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen,
                                 "attention.layer_norm_rms_epsilon") &&
               moe_gguf_is_float_type(type)) {
      moe_rms_eps = moe_gguf_read_f32_any(type);
      has_rms_eps = 1;
    } else if (moe_key_suffix_is(kat, klen, "rope.freq_base") &&
               moe_gguf_is_float_type(type)) {
      moe_rope_freq_base = moe_gguf_read_f32_any(type);
      has_rope_base = 1;
    } else if (moe_key_suffix_is(kat, klen, "rope.dimension_count") &&
               moe_gguf_is_int_type(type)) {
      moe_rope_dim = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_count") &&
               moe_gguf_is_int_type(type)) {
      moe_n_experts = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_used_count") &&
               moe_gguf_is_int_type(type)) {
      moe_top_k = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_feed_forward_length") &&
               moe_gguf_is_int_type(type)) {
      moe_expert_ffn = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "feed_forward_length") &&
               moe_gguf_is_int_type(type)) {
      ffn_length_fallback = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen,
                                 "expert_shared_feed_forward_length") &&
               moe_gguf_is_int_type(type)) {
      moe_shared_ffn = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_gating_func") &&
               moe_gguf_is_int_type(type)) {
      uint32_t gf = moe_gguf_read_u32_any(type);
      gating_mode = (gf == 2u) ? MOE_GATE_SIGMOID : MOE_GATE_SOFTMAX;
      has_gating_func = 1;
    } else if (moe_key_suffix_is(kat, klen, "expert_weights_norm") &&
               moe_gguf_is_int_type(type)) {
      norm_topk_prob = moe_gguf_read_u32_any(type) != 0u ? 1 : 0;
      has_norm_topk = 1;
    } else if (moe_key_suffix_is(kat, klen, "expert_weights_scale") &&
               moe_gguf_is_float_type(type)) {
      routed_scale = moe_gguf_read_f32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "vocab_size") &&
               moe_gguf_is_int_type(type)) {
      moe_n_vocab = moe_gguf_read_u32_any(type);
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
    for (uint32_t j = 0u; j < len; j++)
      name[j] = (char)model_mem[at + j];
    name[len] = 0;
    uint32_t dims = gguf_u32();
    if (dims == 1u || dims == 2u) {
      Tensor t = {0};
      t.width = (uint32_t)gguf_u64();
      t.rows = dims == 2u ? (uint32_t)gguf_u64() : 1u;
      t.type = gguf_u32();
      t.offset = gguf_u64();
      moe_register_tensor_2d(name, t);
    } else if (dims == 3u) {
      uint32_t ne0 = (uint32_t)gguf_u64();
      uint32_t ne1 = (uint32_t)gguf_u64();
      uint32_t ne2 = (uint32_t)gguf_u64();
      uint32_t ttype = gguf_u32();
      uint64_t toff = gguf_u64();
      Tensor3D t3d = tensor3d_from_gguf(toff, ne0, ne1, ne2, ttype);
      moe_register_tensor_3d(name, t3d);
    } else {
      fail();
    }
  }
  weights_base =
      model_mem + ((gguf_cursor + gguf_align - 1ull) & ~(gguf_align - 1ull));

  // Infer architecture-specific defaults when metadata keys were omitted.
  int is_qwen_moe = str_equals(moe_arch, "qwen3moe") ||
                    str_equals(moe_arch, "qwen3_moe") ||
                    str_equals(moe_arch, "qwen35moe") ||
                    str_equals(moe_arch, "qwen2moe");
  if (!has_rms_eps)
    moe_rms_eps = is_qwen_moe ? 1e-6f : 1e-5f;
  if (!has_rope_base)
    moe_rope_freq_base = is_qwen_moe ? 1000000.0f : 10000.0f;
  if (!has_norm_topk)
    norm_topk_prob = is_qwen_moe ? 1 : 0;
  if (!has_gating_func)
    gating_mode = MOE_GATE_SOFTMAX;

  // Infer missing structural dimensions from discovered tensors.
  if (!moe_hidden)
    moe_hidden = moe_embeddings.width;
  if (!moe_n_vocab)
    moe_n_vocab = moe_output.rows ? moe_output.rows : moe_embeddings.rows;
  else if (moe_output.rows)
    moe_n_vocab = moe_output.rows;
  else if (moe_embeddings.rows)
    moe_n_vocab = moe_embeddings.rows;

  if (!moe_n_layers) {
    for (unsigned l = 0u; l < MOE_MAX_LAYERS; l++) {
      if (moe_layers[l].attn_q.width)
        moe_n_layers = l + 1u;
    }
  }
  if (!moe_n_layers || moe_n_layers > MOE_MAX_LAYERS || !moe_hidden ||
      moe_hidden > MOE_MAX_HIDDEN || !moe_n_vocab ||
      moe_n_vocab > MOE_MAX_VOCAB)
    fail();
  if (!moe_embeddings.width || !moe_output_norm.width)
    fail();

  if (!moe_n_kv_heads)
    moe_n_kv_heads = moe_n_heads;
  if (!moe_n_heads || moe_n_heads > MOE_MAX_HEADS || !moe_n_kv_heads ||
      moe_n_kv_heads > moe_n_heads || (moe_n_heads % moe_n_kv_heads) != 0u)
    fail();
  if (!moe_head_dim) {
    moe_head_dim = moe_layers[0].attn_q.rows / moe_n_heads;
  }
  if (!moe_head_dim || moe_head_dim > MOE_MAX_HEAD_DIM ||
      (moe_head_dim & 1u) != 0u)
    fail();
  moe_q_dim = moe_n_heads * moe_head_dim;
  moe_kv_dim = moe_n_kv_heads * moe_head_dim;
  if (moe_q_dim > MOE_MAX_HIDDEN || moe_kv_dim > MOE_MAX_HIDDEN)
    fail();

  if (!moe_rope_dim)
    moe_rope_dim = moe_head_dim;
  if (moe_rope_dim > moe_head_dim || (moe_rope_dim & 1u) != 0u)
    fail();

  if (!moe_n_experts)
    moe_n_experts = moe_layers[0].ffn_gate_exps.experts;
  if (!moe_expert_ffn)
    moe_expert_ffn = moe_layers[0].ffn_gate_exps.rows
                         ? moe_layers[0].ffn_gate_exps.rows
                         : ffn_length_fallback;
  if (!moe_shared_ffn && moe_layers[0].ffn_gate_shexp.rows)
    moe_shared_ffn = moe_layers[0].ffn_gate_shexp.rows;

  if (!moe_n_experts || moe_n_experts > MOE_MAX_EXPERTS || !moe_top_k ||
      moe_top_k > MOE_MAX_TOP_K || moe_top_k > moe_n_experts ||
      !moe_expert_ffn || moe_expert_ffn > MOE_MAX_FFN ||
      moe_shared_ffn > MOE_MAX_FFN)
    fail();

  // Validate required tensors on every layer.
  for (unsigned il = 0u; il < moe_n_layers; il++) {
    const MoeLayer *l = &moe_layers[il];
    if (!l->attn_norm.width || !l->attn_q.width || !l->attn_k.width ||
        !l->attn_v.width || !l->attn_output.width || !l->ffn_norm.width ||
        !l->ffn_gate_inp.width || !l->ffn_gate_exps.width ||
        !l->ffn_up_exps.width || !l->ffn_down_exps.width)
      fail();
    if (l->ffn_gate_exps.experts != moe_n_experts ||
        l->ffn_up_exps.experts != moe_n_experts ||
        l->ffn_down_exps.experts != moe_n_experts)
      fail();
  }

  moe_router_cfg.n_experts = moe_n_experts;
  moe_router_cfg.top_k = moe_top_k;
  moe_router_cfg.gating_mode = gating_mode;
  moe_router_cfg.norm_topk_prob = norm_topk_prob;
  moe_router_cfg.routed_scaling_factor = routed_scale;

  // Precompute RoPE inverse frequencies (NeoX / split-half convention).
  const float *custom_freqs =
      moe_rope_freqs.width ? tensor_f32(moe_rope_freqs) : (const float *)0;
  unsigned rope_half = moe_rope_dim / 2u;
  for (unsigned d = 0u; d < rope_half; d++) {
    moe_rope_inv_freq[d] =
        custom_freqs
            ? (1.0f / custom_freqs[d])
            : power_d((double)moe_rope_freq_base,
                      -(double)(2u * d) / (double)moe_rope_dim);
  }
}

// ---------------------------------------------------------------------------
// Weight pre-faulting, KV cache initialization, and checkpoints
// ---------------------------------------------------------------------------
static void moe_fault_tensor3d(Tensor3D t3d) {
  if (!t3d.width || !t3d.rows || !t3d.experts)
    return;
  size_t bytes = (size_t)t3d.experts * (size_t)t3d.expert_stride;
  const volatile uint8_t *p = weights_base + t3d.offset;
  for (size_t i = 0u; i < bytes; i += 2097152u)
    (void)p[i];
  (void)p[bytes - 1u];
}

static void moe_fault_worker(void) {
  for (;;) {
    unsigned il = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (il >= moe_n_layers)
      break;
    const MoeLayer *l = &moe_layers[il];
    fault_tensor(l->attn_q);
    fault_tensor(l->attn_k);
    fault_tensor(l->attn_v);
    fault_tensor(l->attn_output);
    fault_tensor(l->ffn_gate_inp);
    moe_fault_tensor3d(l->ffn_gate_exps);
    moe_fault_tensor3d(l->ffn_up_exps);
    moe_fault_tensor3d(l->ffn_down_exps);
    fault_tensor(l->ffn_gate_shexp);
    fault_tensor(l->ffn_up_shexp);
    fault_tensor(l->ffn_down_shexp);
    fault_tensor(l->ffn_gate_inp_shexp);
  }
}

static void model_fault_weights(void) {
  fault_tensor(moe_embeddings);
  if (moe_output.width)
    fault_tensor(moe_output);
  run_parallel(moe_fault_worker);
}

static void model_init_cache(uintptr_t storage_base, size_t storage_capacity,
                             unsigned ctx) {
  if (!ctx || !moe_n_layers || !moe_kv_dim)
    fail();
  size_t kv_per = (size_t)ctx * moe_kv_dim * sizeof(uint16_t);
  size_t kv_total = kv_per * 2u * moe_n_layers;
  size_t scores_bytes = (size_t)MAX_WORKERS * ctx * sizeof(float);
  if (kv_total + scores_bytes > storage_capacity)
    fail();
  moe_active_context = ctx;
  uintptr_t ptr = storage_base;
  for (unsigned il = 0u; il < moe_n_layers; il++) {
    moe_kv_k[il] = (uint16_t *)ptr;
    ptr += kv_per;
    moe_kv_v[il] = (uint16_t *)ptr;
    ptr += kv_per;
  }
  moe_scores = (float *)ptr;
}

static void model_checkpoint(int restore) {
  // Pure full-attention KV cache lives directly in CACHE_STORAGE_BASE; no
  // local/recurrent state copy is required.
  (void)restore;
}

static inline __attribute__((unused)) void
model_spec_rollback(unsigned start_pos, unsigned accept_steps,
                    unsigned batch_n) {
  if (accept_steps >= batch_n)
    return;
  unsigned wipe_from = start_pos + accept_steps;
  unsigned wipe_n = batch_n - accept_steps;
  if (wipe_from + wipe_n > moe_active_context)
    fail();
  size_t head_stride = (size_t)moe_active_context * moe_head_dim;
  size_t row_bytes = (size_t)wipe_n * moe_head_dim * sizeof(uint16_t);
  for (unsigned il = 0u; il < moe_n_layers; il++) {
    for (unsigned kvh = 0u; kvh < moe_n_kv_heads; kvh++) {
      size_t off = (size_t)kvh * head_stride + (size_t)wipe_from * moe_head_dim;
      memset(moe_kv_k[il] + off, 0, row_bytes);
      memset(moe_kv_v[il] + off, 0, row_bytes);
    }
  }
}

// ---------------------------------------------------------------------------
// SIMD vector helpers (residual add, F16C KV store, RoPE, SwiGLU)
// ---------------------------------------------------------------------------
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f"))) static void
moe_add_inplace_avx512(float *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 32u <= n; i += 32u) {
    _mm512_storeu_ps(dst + i,
                     _mm512_add_ps(_mm512_loadu_ps(dst + i),
                                   _mm512_loadu_ps(src + i)));
    _mm512_storeu_ps(dst + i + 16u,
                     _mm512_add_ps(_mm512_loadu_ps(dst + i + 16u),
                                   _mm512_loadu_ps(src + i + 16u)));
  }
  for (; i + 16u <= n; i += 16u) {
    _mm512_storeu_ps(dst + i,
                     _mm512_add_ps(_mm512_loadu_ps(dst + i),
                                   _mm512_loadu_ps(src + i)));
  }
  for (; i < n; i++)
    dst[i] += src[i];
}

__attribute__((target("avx2"))) static void
moe_add_inplace_avx2(float *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    _mm256_storeu_ps(dst + i,
                     _mm256_add_ps(_mm256_loadu_ps(dst + i),
                                   _mm256_loadu_ps(src + i)));
    _mm256_storeu_ps(dst + i + 8u,
                     _mm256_add_ps(_mm256_loadu_ps(dst + i + 8u),
                                   _mm256_loadu_ps(src + i + 8u)));
  }
  for (; i + 8u <= n; i += 8u) {
    _mm256_storeu_ps(dst + i,
                     _mm256_add_ps(_mm256_loadu_ps(dst + i),
                                   _mm256_loadu_ps(src + i)));
  }
  for (; i < n; i++)
    dst[i] += src[i];
}

__attribute__((target("avx512f,f16c"))) static void
moe_f32_to_f16_avx512(uint16_t *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m256i h =
        _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_si256((__m256i *)(dst + i), h);
  }
  for (; i < n; i++)
    dst[i] = float_half(src[i]);
}

__attribute__((target("avx2,f16c"))) static void
moe_f32_to_f16_avx2(uint16_t *dst, const float *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m128i h =
        _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128((__m128i *)(dst + i), h);
  }
  for (; i < n; i++)
    dst[i] = float_half(src[i]);
}

__attribute__((target("avx512f"))) static void
moe_apply_rope_vec_avx512(float *v, const float *cos_t, const float *sin_t,
                          unsigned half) {
  unsigned d = 0u;
  for (; d + 16u <= half; d += 16u) {
    __m512 va = _mm512_loadu_ps(v + d);
    __m512 vb = _mm512_loadu_ps(v + d + half);
    __m512 vc = _mm512_loadu_ps(cos_t + d);
    __m512 vs = _mm512_loadu_ps(sin_t + d);
    _mm512_storeu_ps(v + d,
                     _mm512_sub_ps(_mm512_mul_ps(va, vc), _mm512_mul_ps(vb, vs)));
    _mm512_storeu_ps(v + d + half,
                     _mm512_add_ps(_mm512_mul_ps(va, vs), _mm512_mul_ps(vb, vc)));
  }
  for (; d < half; d++) {
    float a = v[d], b = v[d + half], c = cos_t[d], s = sin_t[d];
    v[d] = a * c - b * s;
    v[d + half] = a * s + b * c;
  }
}

__attribute__((target("avx2"))) static void
moe_apply_rope_vec_avx2(float *v, const float *cos_t, const float *sin_t,
                        unsigned half) {
  unsigned d = 0u;
  for (; d + 8u <= half; d += 8u) {
    __m256 va = _mm256_loadu_ps(v + d);
    __m256 vb = _mm256_loadu_ps(v + d + half);
    __m256 vc = _mm256_loadu_ps(cos_t + d);
    __m256 vs = _mm256_loadu_ps(sin_t + d);
    _mm256_storeu_ps(v + d,
                     _mm256_sub_ps(_mm256_mul_ps(va, vc), _mm256_mul_ps(vb, vs)));
    _mm256_storeu_ps(v + d + half,
                     _mm256_add_ps(_mm256_mul_ps(va, vs), _mm256_mul_ps(vb, vc)));
  }
  for (; d < half; d++) {
    float a = v[d], b = v[d + half], c = cos_t[d], s = sin_t[d];
    v[d] = a * c - b * s;
    v[d + half] = a * s + b * c;
  }
}
#endif

static inline void moe_add_inplace(float *dst, const float *src, unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    moe_add_inplace_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && n >= 8u) {
    moe_add_inplace_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] += src[i];
}

static inline void moe_f32_to_f16(uint16_t *dst, const float *src, unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && n >= 16u) {
    moe_f32_to_f16_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && use_f16c && n >= 8u) {
    moe_f32_to_f16_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] = float_half(src[i]);
}

static inline void moe_silu_mul(float *dst, const float *g, const float *u,
                                unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    silu_mul_avx512(dst, g, u, n);
    return;
  }
  if (use_avx2 && use_fma) {
    silu_mul_avx2(dst, g, u, n);
    return;
  }
#endif
  for (unsigned k = 0u; k < n; k++)
    dst[k] = silu_f(g[k]) * u[k];
}

// ---------------------------------------------------------------------------
// Attention + RoPE + FP16 KV Cache (strictly 0-ULP shared 1-token / batch path)
// ---------------------------------------------------------------------------
static inline void moe_apply_rope_vec(float *v, const float *cos_t,
                                      const float *sin_t) {
  unsigned half = moe_rope_dim / 2u;
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && half >= 16u) {
    moe_apply_rope_vec_avx512(v, cos_t, sin_t, half);
    return;
  }
  if (use_avx2 && half >= 8u) {
    moe_apply_rope_vec_avx2(v, cos_t, sin_t, half);
    return;
  }
#endif
  for (unsigned d = 0u; d < half; d++) {
    float a = v[d];
    float b = v[d + half];
    float c = cos_t[d];
    float s = sin_t[d];
    v[d] = a * c - b * s;
    v[d + half] = a * s + b * c;
  }
}

#ifndef AIAH_HOST_TEST
__attribute__((noinline, target("avx512f,avx512vl,fma,f16c"))) static void
moe_attn_head_compute_avx512(const float *__restrict__ qh,
                             const uint16_t *__restrict__ k_head_base,
                             const uint16_t *__restrict__ v_head_base,
                             unsigned pos, unsigned head_dim, float scale,
                             float *__restrict__ scores,
                             float *__restrict__ oh) {
  unsigned len = pos + 1u;
  float max_s = -1e30f;
  for (unsigned t = 0u; t < len; t++) {
    const uint16_t *kt = k_head_base + (size_t)t * head_dim;
    if (t + 2u < len)
      __builtin_prefetch(kt + (size_t)2u * head_dim, 0, 1);
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    unsigned d = 0u;
    for (; d + 32u <= head_dim; d += 32u) {
      __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kt + d)));
      __m512 k1 =
          _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kt + d + 16u)));
      a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d), k0, a0);
      a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d + 16u), k1, a1);
    }
    for (; d + 16u <= head_dim; d += 16u) {
      __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kt + d)));
      a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d), k0, a0);
    }
    float dot = hsum16_ps(_mm512_add_ps(a0, a1));
    for (; d < head_dim; d++)
      dot += qh[d] * half_value[kt[d]];
    dot *= scale;
    scores[t] = dot;
    if (dot > max_s)
      max_s = dot;
  }

  __m512 vmax = _mm512_set1_ps(max_s);
  __m512 vsum = _mm512_setzero_ps();
  unsigned t = 0u;
  for (; t + 16u <= len; t += 16u) {
    __m512 w = exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + t), vmax));
    _mm512_storeu_ps(scores + t, w);
    vsum = _mm512_add_ps(vsum, w);
  }
  float sum_exp = hsum16_ps(vsum);
  for (; t < len; t++) {
    float e = exponential(scores[t] - max_s);
    scores[t] = e;
    sum_exp += e;
  }

  float inv = 1.0f / sum_exp;
  unsigned blk = 0u;
  for (; blk + 128u <= head_dim; blk += 128u) {
    __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
    __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
    __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
    __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
    for (unsigned ti = 0u; ti < len; ti++) {
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim + blk;
      if (ti + 2u < len)
        __builtin_prefetch(vt + (size_t)2u * head_dim, 0, 1);
      __m512 vw = _mm512_set1_ps(scores[ti] * inv);
      o0 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 0u))),
          o0);
      o1 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 16u))),
          o1);
      o2 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 32u))),
          o2);
      o3 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 48u))),
          o3);
      o4 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 64u))),
          o4);
      o5 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 80u))),
          o5);
      o6 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 96u))),
          o6);
      o7 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 112u))),
          o7);
    }
    _mm512_storeu_ps(oh + blk + 0u, o0);
    _mm512_storeu_ps(oh + blk + 16u, o1);
    _mm512_storeu_ps(oh + blk + 32u, o2);
    _mm512_storeu_ps(oh + blk + 48u, o3);
    _mm512_storeu_ps(oh + blk + 64u, o4);
    _mm512_storeu_ps(oh + blk + 80u, o5);
    _mm512_storeu_ps(oh + blk + 96u, o6);
    _mm512_storeu_ps(oh + blk + 112u, o7);
  }
  for (; blk + 64u <= head_dim; blk += 64u) {
    __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
    __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
    for (unsigned ti = 0u; ti < len; ti++) {
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim + blk;
      __m512 vw = _mm512_set1_ps(scores[ti] * inv);
      o0 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 0u))),
          o0);
      o1 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 16u))),
          o1);
      o2 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 32u))),
          o2);
      o3 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 48u))),
          o3);
    }
    _mm512_storeu_ps(oh + blk + 0u, o0);
    _mm512_storeu_ps(oh + blk + 16u, o1);
    _mm512_storeu_ps(oh + blk + 32u, o2);
    _mm512_storeu_ps(oh + blk + 48u, o3);
  }
  for (; blk + 16u <= head_dim; blk += 16u) {
    __m512 o0 = _mm512_setzero_ps();
    for (unsigned ti = 0u; ti < len; ti++) {
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim + blk;
      __m512 vw = _mm512_set1_ps(scores[ti] * inv);
      o0 = _mm512_fmadd_ps(
          vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)vt)), o0);
    }
    _mm512_storeu_ps(oh + blk, o0);
  }
  if (blk < head_dim) {
    for (unsigned d = blk; d < head_dim; d++)
      oh[d] = 0.0f;
    for (unsigned ti = 0u; ti < len; ti++) {
      float w = scores[ti] * inv;
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim;
      for (unsigned d = blk; d < head_dim; d++)
        oh[d] += w * half_value[vt[d]];
    }
  }
}

__attribute__((noinline, target("avx2,fma"))) static float
moe_exp_sub_sum_avx2(float *__restrict__ scores, unsigned len, float max_s) {
  __m256 vmax = _mm256_set1_ps(max_s);
  __m256 vsum = _mm256_setzero_ps();
  unsigned t = 0u;
  for (; t + 8u <= len; t += 8u) {
    __m256 w = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + t), vmax));
    _mm256_storeu_ps(scores + t, w);
    vsum = _mm256_add_ps(vsum, w);
  }
  float sum_exp = hsum8_ps_core(vsum);
  for (; t < len; t++) {
    float e = exponential(scores[t] - max_s);
    scores[t] = e;
    sum_exp += e;
  }
  return sum_exp;
}

__attribute__((noinline, target("avx2,fma,f16c"))) static void
moe_attn_head_compute_avx2(const float *__restrict__ qh,
                           const uint16_t *__restrict__ k_head_base,
                           const uint16_t *__restrict__ v_head_base,
                           unsigned pos, unsigned head_dim, float scale,
                           float *__restrict__ scores,
                           float *__restrict__ oh) {
  unsigned len = pos + 1u;
  float max_s = -1e30f;
  for (unsigned t = 0u; t < len; t++) {
    const uint16_t *kt = k_head_base + (size_t)t * head_dim;
    if (t + 2u < len)
      __builtin_prefetch(kt + (size_t)2u * head_dim, 0, 1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    unsigned d = 0u;
    for (; d + 16u <= head_dim; d += 16u) {
      __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d)));
      __m256 k1 =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8u)));
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), k0, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8u), k1, a1);
    }
    for (; d + 8u <= head_dim; d += 8u) {
      __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d)));
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), k0, a0);
    }
    float dot = hsum8_ps_core(_mm256_add_ps(a0, a1));
    for (; d < head_dim; d++)
      dot += qh[d] * half_value[kt[d]];
    dot *= scale;
    scores[t] = dot;
    if (dot > max_s)
      max_s = dot;
  }

  float sum_exp = moe_exp_sub_sum_avx2(scores, len, max_s);

  float inv = 1.0f / sum_exp;
  unsigned blk = 0u;
  for (; blk + 64u <= head_dim; blk += 64u) {
    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
    __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
    __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
    __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
    for (unsigned ti = 0u; ti < len; ti++) {
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim + blk;
      if (ti + 2u < len)
        __builtin_prefetch(vt + (size_t)2u * head_dim, 0, 1);
      __m256 vw = _mm256_set1_ps(scores[ti] * inv);
      o0 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 0u))),
          o0);
      o1 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 8u))),
          o1);
      o2 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 16u))),
          o2);
      o3 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 24u))),
          o3);
      o4 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 32u))),
          o4);
      o5 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 40u))),
          o5);
      o6 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 48u))),
          o6);
      o7 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 56u))),
          o7);
    }
    _mm256_storeu_ps(oh + blk + 0u, o0);
    _mm256_storeu_ps(oh + blk + 8u, o1);
    _mm256_storeu_ps(oh + blk + 16u, o2);
    _mm256_storeu_ps(oh + blk + 24u, o3);
    _mm256_storeu_ps(oh + blk + 32u, o4);
    _mm256_storeu_ps(oh + blk + 40u, o5);
    _mm256_storeu_ps(oh + blk + 48u, o6);
    _mm256_storeu_ps(oh + blk + 56u, o7);
  }
  for (; blk + 8u <= head_dim; blk += 8u) {
    __m256 o0 = _mm256_setzero_ps();
    for (unsigned ti = 0u; ti < len; ti++) {
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim + blk;
      __m256 vw = _mm256_set1_ps(scores[ti] * inv);
      o0 = _mm256_fmadd_ps(
          vw, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)vt)), o0);
    }
    _mm256_storeu_ps(oh + blk, o0);
  }
  if (blk < head_dim) {
    for (unsigned d = blk; d < head_dim; d++)
      oh[d] = 0.0f;
    for (unsigned ti = 0u; ti < len; ti++) {
      float w = scores[ti] * inv;
      const uint16_t *vt = v_head_base + (size_t)ti * head_dim;
      for (unsigned d = blk; d < head_dim; d++)
        oh[d] += w * half_value[vt[d]];
    }
  }
}
#endif

static void moe_attn_head_compute(const float *qh, const uint16_t *k_head_base,
                                  const uint16_t *v_head_base, unsigned pos,
                                  unsigned head_dim, float scale, float *scores,
                                  float *oh) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && head_dim >= 16u) {
    moe_attn_head_compute_avx512(qh, k_head_base, v_head_base, pos, head_dim,
                                 scale, scores, oh);
    return;
  }
  if (use_avx2 && use_fma && use_f16c && head_dim >= 8u) {
    moe_attn_head_compute_avx2(qh, k_head_base, v_head_base, pos, head_dim,
                               scale, scores, oh);
    return;
  }
#endif
  float max_s = -1e30f;
  for (unsigned t = 0u; t <= pos; t++) {
    const uint16_t *kt = k_head_base + (size_t)t * head_dim;
    float dot = 0.0f;
    for (unsigned d = 0u; d < head_dim; d++)
      dot += qh[d] * half_value[kt[d]];
    dot *= scale;
    scores[t] = dot;
    if (dot > max_s)
      max_s = dot;
  }
  float sum_exp = 0.0f;
  for (unsigned t = 0u; t <= pos; t++) {
    float e = exponential(scores[t] - max_s);
    scores[t] = e;
    sum_exp += e;
  }
  for (unsigned d = 0u; d < head_dim; d++)
    oh[d] = 0.0f;
  float inv = 1.0f / sum_exp;
  for (unsigned t = 0u; t <= pos; t++) {
    float w = scores[t] * inv;
    const uint16_t *vt = v_head_base + (size_t)t * head_dim;
    for (unsigned d = 0u; d < head_dim; d++)
      oh[d] += w * half_value[vt[d]];
  }
}

static unsigned moe_attn_cur_layer;
static unsigned moe_attn_start_pos;
static unsigned moe_attn_batch_n;
static float moe_attn_scale;

static void moe_attn_heads_worker(unsigned tid) {
  unsigned il = moe_attn_cur_layer;
  unsigned start_pos = moe_attn_start_pos;
  unsigned batch_n = moe_attn_batch_n;
  unsigned n_heads = moe_n_heads;
  unsigned head_dim = moe_head_dim;
  unsigned group_sz = n_heads / moe_n_kv_heads;
  size_t kv_head_stride = (size_t)moe_active_context * head_dim;
  float scale = moe_attn_scale;
  float *scores = moe_scores + (size_t)tid * moe_active_context;
  unsigned total = batch_n * n_heads;

  for (;;) {
    unsigned idx = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (idx >= total)
      break;
    unsigned b = idx / n_heads;
    unsigned h = idx - b * n_heads;
    unsigned kvh = h / group_sz;
    const float *qh = moe_scratch.attn.q[b] + (size_t)h * head_dim;
    float *oh = moe_scratch.attn.attended[b] + (size_t)h * head_dim;
    const uint16_t *kb = moe_kv_k[il] + (size_t)kvh * kv_head_stride;
    const uint16_t *vb = moe_kv_v[il] + (size_t)kvh * kv_head_stride;
    moe_attn_head_compute(qh, kb, vb, start_pos + b, head_dim, scale, scores,
                          oh);
  }
}

static void moe_attention_batch(unsigned il, unsigned batch_n,
                                unsigned start_pos) {
  const MoeLayer *l = &moe_layers[il];
  unsigned hidden = moe_hidden;
  unsigned head_dim = moe_head_dim;
  unsigned n_heads = moe_n_heads;
  unsigned n_kv = moe_n_kv_heads;
  unsigned q_dim = moe_q_dim;
  unsigned kv_dim = moe_kv_dim;
  const float *an_w = tensor_f32(l->attn_norm);

  for (unsigned b = 0u; b < batch_n; b++)
    rms_norm(moe_normed[b], moe_x[b], an_w, hidden, moe_rms_eps);

  // Q, K, V projections: fuse into ONE matvec_multi barrier for 1-token decode
  // when Q/K/V share a quantized weight type (3 barriers -> 1 barrier/layer).
  if (batch_n == 1u && l->attn_q.type == l->attn_k.type &&
      l->attn_q.type == l->attn_v.type && l->attn_q.type != GGML_TYPE_F32 &&
      l->attn_q.type != GGML_TYPE_F16) {
    prepare_input_for_type(l->attn_q.type, moe_normed[0], hidden);
    const Tensor qkv_ts[3] = {l->attn_q, l->attn_k, l->attn_v};
    float *const qkv_outs[3] = {moe_scratch.attn.q[0], moe_scratch.attn.k[0],
                                moe_scratch.attn.v[0]};
    matvec_multi_prepared(3u, qkv_ts, qkv_outs);
  } else {
    moe_prepare_batch_for_type(l->attn_q.type, moe_normed[0], MOE_MAX_HIDDEN,
                               hidden, batch_n);
    moe_matvec_batch_prepared(l->attn_q, moe_normed[0], MOE_MAX_HIDDEN,
                              moe_scratch.attn.q[0], MOE_MAX_HIDDEN, batch_n);
    if (l->attn_k.type != l->attn_q.type) {
      moe_prepare_batch_for_type(l->attn_k.type, moe_normed[0], MOE_MAX_HIDDEN,
                                 hidden, batch_n);
    }
    moe_matvec_batch_prepared(l->attn_k, moe_normed[0], MOE_MAX_HIDDEN,
                              moe_scratch.attn.k[0], MOE_MAX_HIDDEN, batch_n);
    if (l->attn_v.type != l->attn_k.type) {
      moe_prepare_batch_for_type(l->attn_v.type, moe_normed[0], MOE_MAX_HIDDEN,
                                 hidden, batch_n);
    }
    moe_matvec_batch_prepared(l->attn_v, moe_normed[0], MOE_MAX_HIDDEN,
                              moe_scratch.attn.v[0], MOE_MAX_HIDDEN, batch_n);
  }

  // Optional QKV biases (Qwen2-MoE) + optional QK-norm (OLMoE full-width OR
  // Qwen3-MoE per-head depending on tensor ne[0]) + RoPE + FP16 KV store.
  const float *qb =
      l->attn_q_bias.width ? tensor_f32(l->attn_q_bias) : (const float *)0;
  const float *kb =
      l->attn_k_bias.width ? tensor_f32(l->attn_k_bias) : (const float *)0;
  const float *vb =
      l->attn_v_bias.width ? tensor_f32(l->attn_v_bias) : (const float *)0;
  const float *qn =
      l->attn_q_norm.width ? tensor_f32(l->attn_q_norm) : (const float *)0;
  const float *kn =
      l->attn_k_norm.width ? tensor_f32(l->attn_k_norm) : (const float *)0;
  size_t kv_head_stride = (size_t)moe_active_context * head_dim;

  for (unsigned b = 0u; b < batch_n; b++) {
    unsigned pos = start_pos + b;
    float *q_tok = moe_scratch.attn.q[b];
    float *k_tok = moe_scratch.attn.k[b];
    float *v_tok = moe_scratch.attn.v[b];
    if (qb)
      moe_add_inplace(q_tok, qb, q_dim);
    if (kb)
      moe_add_inplace(k_tok, kb, kv_dim);
    if (vb)
      moe_add_inplace(v_tok, vb, kv_dim);
    if (qn) {
      if (l->attn_q_norm.width == q_dim) {
        rms_norm(q_tok, q_tok, qn, q_dim, moe_rms_eps);
      } else if (l->attn_q_norm.width == head_dim) {
        for (unsigned h = 0u; h < n_heads; h++)
          rms_norm(q_tok + (size_t)h * head_dim, q_tok + (size_t)h * head_dim,
                   qn, head_dim, moe_rms_eps);
      } else {
        fail();
      }
    }
    if (kn) {
      if (l->attn_k_norm.width == kv_dim) {
        rms_norm(k_tok, k_tok, kn, kv_dim, moe_rms_eps);
      } else if (l->attn_k_norm.width == head_dim) {
        for (unsigned kvh = 0u; kvh < n_kv; kvh++)
          rms_norm(k_tok + (size_t)kvh * head_dim,
                   k_tok + (size_t)kvh * head_dim, kn, head_dim, moe_rms_eps);
      } else {
        fail();
      }
    }
    const float *cos_t = moe_rope_cos[b];
    const float *sin_t = moe_rope_sin[b];
    for (unsigned h = 0u; h < n_heads; h++)
      moe_apply_rope_vec(q_tok + (size_t)h * head_dim, cos_t, sin_t);
    for (unsigned kvh = 0u; kvh < n_kv; kvh++) {
      float *kh = k_tok + (size_t)kvh * head_dim;
      const float *vh = v_tok + (size_t)kvh * head_dim;
      moe_apply_rope_vec(kh, cos_t, sin_t);
      uint16_t *kd = moe_kv_k[il] + (size_t)kvh * kv_head_stride +
                     (size_t)pos * head_dim;
      uint16_t *vd = moe_kv_v[il] + (size_t)kvh * kv_head_stride +
                     (size_t)pos * head_dim;
      moe_f32_to_f16(kd, kh, head_dim);
      moe_f32_to_f16(vd, vh, head_dim);
    }
  }

  // Causal attention across all (token, head) pairs.
  moe_attn_cur_layer = il;
  moe_attn_start_pos = start_pos;
  moe_attn_batch_n = batch_n;
  moe_attn_scale = 1.0f / root((float)head_dim);
  if (ap_workers && batch_n * n_heads >= 4u)
    run_parallel_tid(moe_attn_heads_worker);
  else {
    ap_next = 0u;
    moe_attn_heads_worker(0u);
  }

  // Output projection + vectorized residual add.
  moe_matvec_batch(l->attn_output, moe_scratch.attn.attended[0], MOE_MAX_HIDDEN,
                   moe_tmp[0], MOE_MAX_HIDDEN, batch_n);
  for (unsigned b = 0u; b < batch_n; b++)
    moe_add_inplace(moe_x[b], moe_tmp[b], hidden);
}

// ---------------------------------------------------------------------------
// Parallel Expert-Level FFN Worker (1 SMP barrier per layer for m == 1 experts)
// ---------------------------------------------------------------------------
static inline int moe_type_supports_local_q8_0(uint32_t type) {
  return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_0_4X8 ||
         type == GGML_TYPE_Q8_0;
}

static void moe_matvec_local_q8_0(Tensor t, const int8_t *x_arr,
                                  const float *s_arr, const int32_t *xs_arr,
                                  float *out) {
  unsigned rows = t.rows;
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned r = 0u;
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    matvec_q4_0_4x8_range_at(base, row_bytes, 0u, rows, width, x_arr, s_arr,
                             xs_arr, out);
    return;
  }
  if (t.type == GGML_TYPE_Q4_0) {
    matvec_q4_0_range_at(base, row_bytes, 0u, rows, width, x_arr, s_arr, xs_arr,
                         out);
    return;
  }
  if (t.type == GGML_TYPE_Q8_0) {
    for (; r + 3u < rows; r += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q8_0_4rows_at(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                        p0 + row_bytes * 3u, x_arr, s_arr, xs_arr, width,
                        &out[r], &out[r + 1u], &out[r + 2u], &out[r + 3u]);
    }
    for (; r < rows; r++)
      out[r] =
          dot_q8_0_vec_at(base + (size_t)r * row_bytes, x_arr, s_arr, width);
    return;
  }
  fail();
}

static unsigned moe_exp_cur_layer;
static uint32_t moe_exp_m1_start;
static uint32_t moe_exp_m1_end;

// Runs ALL m == 1 active experts in parallel across vCPUs (0 large stack arrays:
// per-vCPU L1d-private scratch lives in static .bss indexed by tid).
static void moe_experts_m1_worker(unsigned tid) {
  const MoeLayer *l = &moe_layers[moe_exp_cur_layer];
  unsigned hidden = moe_hidden;
  unsigned top_k = moe_top_k;
  unsigned ffn_dim = l->ffn_gate_exps.rows;
  size_t rank_stride = (size_t)hidden + 16u;
  uint32_t start = moe_exp_m1_start;
  uint32_t end = moe_exp_m1_end;
  uint32_t nw = ap_workers + 1u;

  float *g_loc = moe_exp_g_tid[tid];
  float *u_loc = moe_exp_u_tid[tid];
  int8_t *q8_loc = moe_exp_q8_tid[tid];
  float *sc_loc = moe_exp_q8_scale_tid[tid];
  int32_t *xs_loc = moe_exp_q8_xsum_tid[tid];

  for (;;) {
    uint32_t rel = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    uint32_t ai = start + rel;
    if (ai >= end)
      break;
    uint32_t e = moe_expert_grp.active_experts[ai];
    uint16_t off = moe_expert_grp.group_offset[e];
    uint32_t b = moe_expert_grp.tok_idx[off];
    uint32_t r = moe_expert_grp.tok_rank[off];

    Tensor t_gate = tensor3d_slice(&l->ffn_gate_exps, e);
    Tensor t_up = tensor3d_slice(&l->ffn_up_exps, e);
    Tensor t_down = tensor3d_slice(&l->ffn_down_exps, e);

    // Prefetch up weights into L2 before gate projection.
    const uint8_t *pu = weights_base + t_up.offset;
    for (size_t cl = 0u; cl < 256u; cl += 64u) {
      if (cl < (size_t)l->ffn_up_exps.expert_stride)
        __builtin_prefetch(pu + cl, 0, 2);
    }

    const int8_t *x_in = act_q8_0_batch[b];
    const float *s_in = act_q8_0_scale_batch[b];
    const int32_t *xs_in = act_q8_0_xsum_batch[b];

    moe_matvec_local_q8_0(t_gate, x_in, s_in, xs_in, g_loc);

    // Prefetch down weights into L2 before up projection.
    const uint8_t *pd = weights_base + t_down.offset;
    for (size_t cl = 0u; cl < 256u; cl += 64u) {
      if (cl < (size_t)l->ffn_down_exps.expert_stride)
        __builtin_prefetch(pd + cl, 0, 2);
    }

    moe_matvec_local_q8_0(t_up, x_in, s_in, xs_in, u_loc);

    // L1d-local vectorized SwiGLU + thread-local Q8_0 activation quantization.
    moe_silu_mul(g_loc, g_loc, u_loc, ffn_dim);
    prepare_q8_0_into(g_loc, q8_loc, sc_loc, xs_loc, ffn_dim);

    // Prefetch next expert likely claimed by this vCPU before down projection.
    if (ai + nw < end) {
      uint32_t next_e = moe_expert_grp.active_experts[ai + nw];
      Tensor ng = tensor3d_slice(&l->ffn_gate_exps, next_e);
      Tensor nu = tensor3d_slice(&l->ffn_up_exps, next_e);
      const uint8_t *png = weights_base + ng.offset;
      const uint8_t *pnu = weights_base + nu.offset;
      for (size_t cl = 0u; cl < 256u; cl += 64u) {
        if (cl < (size_t)l->ffn_gate_exps.expert_stride)
          __builtin_prefetch(png + cl, 0, 2);
        if (cl < (size_t)l->ffn_up_exps.expert_stride)
          __builtin_prefetch(pnu + cl, 0, 2);
      }
    }

    float *dst = moe_rank_out + ((size_t)b * top_k + r) * rank_stride;
    moe_matvec_local_q8_0(t_down, q8_loc, sc_loc, xs_loc, dst);
  }
}

// ---------------------------------------------------------------------------
// Expert-Coalesced Batch & Speculative MoE FFN (strictly 0-ULP vs 1-token)
// ---------------------------------------------------------------------------
static void moe_ffn_batch(unsigned il, unsigned batch_n) {
  const MoeLayer *l = &moe_layers[il];
  unsigned hidden = moe_hidden;
  unsigned n_experts = moe_n_experts;
  unsigned top_k = moe_top_k;
  unsigned ffn_dim = l->ffn_gate_exps.rows;
  size_t rank_stride = (size_t)hidden + 16u;

  // 1. Pre-FFN RMSNorm.
  const float *fn_w = tensor_f32(l->ffn_norm);
  for (unsigned b = 0u; b < batch_n; b++)
    rms_norm(moe_normed[b], moe_x[b], fn_w, hidden, moe_rms_eps);

  // 2. Router logits -> 0-ULP top-k routing -> CSR expert grouping.
  moe_matvec_batch(l->ffn_gate_inp, moe_normed[0], MOE_MAX_HIDDEN,
                   moe_router_logits[0], MOE_MAX_EXPERTS, batch_n);
  const float *rbias =
      l->ffn_gate_inp_b.width ? tensor_f32(l->ffn_gate_inp_b) : (const float *)0;
  moe_route_batch(moe_router_logits[0], MOE_MAX_EXPERTS, rbias, &moe_router_cfg,
                  batch_n, &moe_route_res);
  moe_group_tokens_sorted(&moe_route_res, batch_n, n_experts, top_k,
                          &moe_expert_grp);

  // Update expert coalescing telemetry (used by Innovation #2 & verification).
  if (moe_expert_grp.n_active > moe_last_batch_max_unique)
    moe_last_batch_max_unique = moe_expert_grp.n_active;
  moe_last_batch_sum_unique += moe_expert_grp.n_active;
  moe_total_expert_loads += (uint64_t)moe_expert_grp.n_active;
  moe_total_routed_evals += (uint64_t)batch_n * (uint64_t)top_k;

  // 3. Partition active experts (already sorted by group_count descending):
  //    - [0 .. m1_start): coalesced batched experts (m >= 2), or all experts
  //      when weight types are Q6_K/Q4_K or tail count < nw.
  //    - [m1_start .. n_active): all m == 1 experts executed in ONE parallel
  //      SMP pass (eliminates 368/384 SMP barriers/token on OLMoE 1-tok!).
  uint32_t n_active = moe_expert_grp.n_active;
  uint32_t m1_start = n_active;
  int can_local_m1 = moe_type_supports_local_q8_0(l->ffn_gate_exps.type) &&
                     moe_type_supports_local_q8_0(l->ffn_up_exps.type) &&
                     moe_type_supports_local_q8_0(l->ffn_down_exps.type);
  if (can_local_m1) {
    uint32_t first_m1 = 0u;
    while (first_m1 < n_active &&
           moe_expert_grp.group_count[moe_expert_grp.active_experts[first_m1]] >
               1u) {
      first_m1++;
    }
    uint32_t n_m1 = n_active - first_m1;
    if (n_m1 > 0u && (n_m1 >= ap_workers + 1u || !ap_workers))
      m1_start = first_m1;
  }

  for (uint32_t ai = 0u; ai < m1_start; ai++) {
    uint32_t e = moe_expert_grp.active_experts[ai];
    uint16_t off = moe_expert_grp.group_offset[e];
    uint16_t m = moe_expert_grp.group_count[e];

    Tensor t_gate = tensor3d_slice(&l->ffn_gate_exps, e);
    Tensor t_up = tensor3d_slice(&l->ffn_up_exps, e);
    Tensor t_down = tensor3d_slice(&l->ffn_down_exps, e);

    // Software L2 prefetch on the first 4 cache lines (256 B) of expert[ai + 1]
    // gate_exps and up_exps slices before computing expert[ai]'s projections.
    if (ai + 1u < m1_start) {
      uint32_t next_e = moe_expert_grp.active_experts[ai + 1u];
      Tensor next_gate = tensor3d_slice(&l->ffn_gate_exps, next_e);
      Tensor next_up = tensor3d_slice(&l->ffn_up_exps, next_e);
      const uint8_t *pg = weights_base + next_gate.offset;
      const uint8_t *pu = weights_base + next_up.offset;
      size_t gate_bytes = (size_t)l->ffn_gate_exps.expert_stride;
      size_t up_bytes = (size_t)l->ffn_up_exps.expert_stride;
      for (size_t cl = 0u; cl < 256u; cl += 64u) {
        if (cl < gate_bytes)
          __builtin_prefetch(pg + cl, 0, 2);
        if (cl < up_bytes)
          __builtin_prefetch(pu + cl, 0, 2);
      }
    }

    // Gather the m tokens' post-attn normed hidden vectors into a contiguous
    // m x hidden batch buffer.
    for (uint32_t j = 0u; j < m; j++) {
      uint32_t b = moe_expert_grp.tok_idx[off + j];
      memcpy(moe_scratch.ffn.gather_in[j], moe_normed[b],
             (size_t)hidden * sizeof(float));
    }

    // Batched gate & up projections (reuse prepared input when types match).
    moe_prepare_batch_for_type(t_gate.type, moe_scratch.ffn.gather_in[0],
                               MOE_MAX_HIDDEN, hidden, m);
    moe_matvec_batch_prepared(t_gate, moe_scratch.ffn.gather_in[0],
                              MOE_MAX_HIDDEN, moe_scratch.ffn.exp_gate[0],
                              MOE_MAX_FFN, m);
    if (t_up.type != t_gate.type) {
      moe_prepare_batch_for_type(t_up.type, moe_scratch.ffn.gather_in[0],
                                 MOE_MAX_HIDDEN, hidden, m);
    }
    moe_matvec_batch_prepared(t_up, moe_scratch.ffn.gather_in[0],
                              MOE_MAX_HIDDEN, moe_scratch.ffn.exp_up[0],
                              MOE_MAX_FFN, m);

    // Vectorized SwiGLU activation: silu(gate) * up (0-ULP with m == 1 worker).
    for (uint32_t j = 0u; j < m; j++) {
      moe_silu_mul(moe_scratch.ffn.exp_gate[j], moe_scratch.ffn.exp_gate[j],
                   moe_scratch.ffn.exp_up[j], ffn_dim);
    }

    // Batched down projection + scatter into strided rank_out slots.
    moe_matvec_batch(t_down, moe_scratch.ffn.exp_gate[0], MOE_MAX_FFN,
                     moe_scratch.ffn.exp_down[0], MOE_MAX_HIDDEN, m);
    for (uint32_t j = 0u; j < m; j++) {
      uint32_t b = moe_expert_grp.tok_idx[off + j];
      uint32_t r = moe_expert_grp.tok_rank[off + j];
      float *dst = moe_rank_out + ((size_t)b * top_k + r) * rank_stride;
      memcpy(dst, moe_scratch.ffn.exp_down[j], (size_t)hidden * sizeof(float));
    }
  }

  // Parallel per-vCPU dispatch for all m == 1 experts (1 SMP barrier total!).
  if (m1_start < n_active) {
    if (batch_n == 1u) {
      prepare_q8_0_into(moe_normed[0], act_q8_0_batch[0],
                        act_q8_0_scale_batch[0], act_q8_0_xsum_batch[0],
                        hidden);
    } else {
      uint64_t tok_mask = 0ull;
      for (uint32_t ai = m1_start; ai < n_active; ai++) {
        uint32_t e = moe_expert_grp.active_experts[ai];
        uint16_t off = moe_expert_grp.group_offset[e];
        tok_mask |= 1ull << moe_expert_grp.tok_idx[off];
      }
      if (__builtin_popcountll(tok_mask) >= 4 && ap_workers) {
        prepare_q4_0_batch(moe_normed[0], MOE_MAX_HIDDEN, batch_n, hidden);
      } else {
        while (tok_mask) {
          unsigned b = (unsigned)__builtin_ctzll(tok_mask);
          tok_mask &= tok_mask - 1ull;
          prepare_q8_0_into(moe_normed[b], act_q8_0_batch[b],
                            act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                            hidden);
        }
      }
    }
    moe_exp_cur_layer = il;
    moe_exp_m1_start = m1_start;
    moe_exp_m1_end = n_active;
    run_parallel_tid(moe_experts_m1_worker);
  }

  // 4. Optional shared expert (with optional sigmoid gate).
  const float *shared_ptr = (const float *)0;
  if (l->ffn_gate_shexp.width != 0u) {
    unsigned sh_dim = l->ffn_gate_shexp.rows;
    if (batch_n == 1u && l->ffn_gate_shexp.type == l->ffn_up_shexp.type &&
        l->ffn_gate_shexp.type != GGML_TYPE_F32 &&
        l->ffn_gate_shexp.type != GGML_TYPE_F16) {
      prepare_input_for_type(l->ffn_gate_shexp.type, moe_normed[0], hidden);
      const Tensor sh_ts[2] = {l->ffn_gate_shexp, l->ffn_up_shexp};
      float *const sh_outs[2] = {moe_scratch.ffn.exp_gate[0],
                                 moe_scratch.ffn.exp_up[0]};
      matvec_multi_prepared(2u, sh_ts, sh_outs);
    } else {
      moe_prepare_batch_for_type(l->ffn_gate_shexp.type, moe_normed[0],
                                 MOE_MAX_HIDDEN, hidden, batch_n);
      moe_matvec_batch_prepared(l->ffn_gate_shexp, moe_normed[0],
                                MOE_MAX_HIDDEN, moe_scratch.ffn.exp_gate[0],
                                MOE_MAX_FFN, batch_n);
      if (l->ffn_up_shexp.type != l->ffn_gate_shexp.type) {
        moe_prepare_batch_for_type(l->ffn_up_shexp.type, moe_normed[0],
                                   MOE_MAX_HIDDEN, hidden, batch_n);
      }
      moe_matvec_batch_prepared(l->ffn_up_shexp, moe_normed[0], MOE_MAX_HIDDEN,
                                moe_scratch.ffn.exp_up[0], MOE_MAX_FFN,
                                batch_n);
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      moe_silu_mul(moe_scratch.ffn.exp_gate[b], moe_scratch.ffn.exp_gate[b],
                   moe_scratch.ffn.exp_up[b], sh_dim);
    }
    moe_matvec_batch(l->ffn_down_shexp, moe_scratch.ffn.exp_gate[0],
                     MOE_MAX_FFN, moe_scratch.ffn.shared_out[0], MOE_MAX_HIDDEN,
                     batch_n);
    if (l->ffn_gate_inp_shexp.width != 0u) {
      float sh_gates[MOE_MAX_BATCH_MODEL];
      moe_matvec_batch(l->ffn_gate_inp_shexp, moe_normed[0], MOE_MAX_HIDDEN,
                       sh_gates, 1u, batch_n);
      for (unsigned b = 0u; b < batch_n; b++) {
        float sg = sigmoid_f(sh_gates[b]);
        float *so = moe_scratch.ffn.shared_out[b];
        for (unsigned i = 0u; i < hidden; i++)
          so[i] *= sg;
      }
    }
    shared_ptr = moe_scratch.ffn.shared_out[0];
  }

  // 5. Deterministic 0-ULP rank-ordered weighted reduction + residual add.
  moe_weighted_reduce_add_shared_strided(
      moe_rank_out, rank_stride, &moe_route_res, shared_ptr, MOE_MAX_HIDDEN,
      batch_n, top_k, hidden, moe_tmp[0], MOE_MAX_HIDDEN);
  for (unsigned b = 0u; b < batch_n; b++)
    moe_add_inplace(moe_x[b], moe_tmp[b], hidden);
}

// ---------------------------------------------------------------------------
// Core forward passes: 1-token, batch prefill, and speculative batch verify
// ---------------------------------------------------------------------------
static void moe_run_layers(const unsigned *tokens, unsigned batch_n,
                           unsigned start_pos) {
  if (batch_n == 0u || batch_n > MOE_MAX_BATCH_MODEL ||
      start_pos + batch_n > moe_active_context)
    fail();
  moe_last_batch_max_unique = 0u;
  moe_last_batch_sum_unique = 0u;

  unsigned half = moe_rope_dim / 2u;
  for (unsigned b = 0u; b < batch_n; b++) {
    if (tokens[b] >= moe_n_vocab)
      fail();
    moe_dequant_row(moe_embeddings, tokens[b], moe_x[b]);
    unsigned pos = start_pos + b;
    for (unsigned d = 0u; d < half; d++) {
      sincos_f((double)pos * (double)moe_rope_inv_freq[d], &moe_rope_sin[b][d],
               &moe_rope_cos[b][d]);
    }
  }
  for (unsigned il = 0u; il < moe_n_layers; il++) {
    moe_attention_batch(il, batch_n, start_pos);
    moe_ffn_batch(il, batch_n);
  }
}

static inline Tensor moe_lm_head_tensor(void) {
  return moe_output.width ? moe_output : moe_embeddings;
}

static void moe_run_lm_head_1tok(const float *x_in) {
  rms_norm(moe_normed[0], x_in, tensor_f32(moe_output_norm), moe_hidden,
           moe_rms_eps);
  Tensor lm = moe_lm_head_tensor();
#ifndef AIAH_HOST_TEST
  if (lm.type != GGML_TYPE_F32 && lm.type != GGML_TYPE_F16 &&
      (!model_argmax_ignore_eos ||
       ((!moe_has_gguf_eos || aiah_is_eos_id(moe_gguf_eos_id)) &&
        (!moe_has_gguf_eot || aiah_is_eos_id(moe_gguf_eot_id))))) {
    float *lm_out = model_logits_dst
                        ? model_logits_dst
                        : (lm.type == GGML_TYPE_Q8_0 ? vocab_logits
                                                     : (float *)0);
    matvec_lm_head(lm, moe_normed[0], lm_out);
    return;
  }
#endif
  moe_matvec(lm, moe_normed[0], vocab_logits);
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  moe_run_layers(&token, 1u, pos);
  model_argmax_valid = 0;
  if (compute_logits)
    moe_run_lm_head_1tok(moe_x[0]);
}

static void model_forward_batch_ex(const unsigned *tokens, unsigned batch_n,
                                   unsigned start_pos,
                                   int compute_last_logits) {
  moe_run_layers(tokens, batch_n, start_pos);
  model_argmax_valid = 0;
  if (compute_last_logits)
    moe_run_lm_head_1tok(moe_x[batch_n - 1u]);
}

static void model_forward_batch(const unsigned *tokens, unsigned batch_n,
                                unsigned start_pos) {
  model_forward_batch_ex(tokens, batch_n, start_pos, 0);
}

static __attribute__((unused)) void
model_forward_batch_last_logits(const unsigned *tokens, unsigned batch_n,
                                unsigned start_pos) {
  model_forward_batch_ex(tokens, batch_n, start_pos, 1);
}

// 1-barrier parallel quantized speculative LM-head worker (supports Q4_0, Q6_K,
// Q8_0, Q4_K — replaces 197 tiled SMP barriers with 1 barrier and parallelizes
// argmax across all vCPUs).
static Tensor moe_spec_lm_t;
static unsigned moe_spec_lm_batch_n;
static float *moe_spec_lm_slot0;
static int moe_spec_lm_ignore_eos;
static unsigned moe_spec_best_id[MOE_MAX_BATCH_MODEL];
static float moe_spec_best_v[MOE_MAX_BATCH_MODEL];
static int moe_spec_found[MOE_MAX_BATCH_MODEL];
static int moe_spec_has_nan[MOE_MAX_BATCH_MODEL];

static void moe_lm_spec_worker(unsigned tid) {
  Tensor lm = moe_spec_lm_t;
  unsigned n_vocab = lm.rows;
  unsigned width = lm.width;
  unsigned batch_n = moe_spec_lm_batch_n;
  float *slot0 = moe_spec_lm_slot0;
  int ignore_eos = moe_spec_lm_ignore_eos;
  size_t row_bytes = tensor_row_bytes(width, lm.type);
  const uint8_t *base = weights_base + lm.offset;

  unsigned local_best_id[MOE_MAX_BATCH_MODEL];
  float local_best_v[MOE_MAX_BATCH_MODEL];
  int local_found[MOE_MAX_BATCH_MODEL];
  int local_nan[MOE_MAX_BATCH_MODEL];
  for (unsigned b = 0u; b < batch_n; b++) {
    local_best_id[b] = 0u;
    local_best_v[b] = -1e30f;
    local_found[b] = 0;
    local_nan[b] = 0;
  }

  if (lm.type == GGML_TYPE_Q4_0_4X8) {
    float tmp4[MOE_MAX_BATCH_MODEL][4] __attribute__((aligned(16)));
    float tmp1[MOE_MAX_BATCH_MODEL] __attribute__((aligned(16)));
    size_t tile_bytes = row_bytes * 4u;
    int did_static = 0;
    unsigned start, end;
    while (smp_next_range(tid, n_vocab, 4u, 512u, &did_static, &start, &end)) {
      unsigned r = start;
      for (; r + 3u < end; r += 4u) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
        dot_q4_0_4x8_4rows_batch(blks, width, batch_n, &tmp4[0][0], 4u);
        if (slot0) {
          slot0[r + 0u] = tmp4[0][0];
          slot0[r + 1u] = tmp4[0][1];
          slot0[r + 2u] = tmp4[0][2];
          slot0[r + 3u] = tmp4[0][3];
        }
        for (unsigned b = 0u; b < batch_n; b++) {
          for (unsigned k = 0u; k < 4u; k++) {
            unsigned v = r + k;
            float val = tmp4[b][k];
            if (val != val) {
              local_nan[b] = 1;
              continue;
            }
            if (ignore_eos && model_end_of_generation(v))
              continue;
            if (!local_found[b] || val > local_best_v[b] ||
                (val == local_best_v[b] && v < local_best_id[b])) {
              local_best_v[b] = val;
              local_best_id[b] = v;
              local_found[b] = 1;
            }
          }
        }
      }
      for (; r < end; r++) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
        dot_q4_0_4x8_1row_batch_scalar(blks, r & 3u, width, batch_n, tmp1);
        if (slot0)
          slot0[r] = tmp1[0];
        for (unsigned b = 0u; b < batch_n; b++) {
          float val = tmp1[b];
          if (val != val) {
            local_nan[b] = 1;
            continue;
          }
          if (ignore_eos && model_end_of_generation(r))
            continue;
          if (!local_found[b] || val > local_best_v[b] ||
              (val == local_best_v[b] && r < local_best_id[b])) {
            local_best_v[b] = val;
            local_best_id[b] = r;
            local_found[b] = 1;
          }
        }
      }
    }
  } else if (lm.type == GGML_TYPE_Q4_0) {
    float tmp4[MOE_MAX_BATCH_MODEL][4] __attribute__((aligned(16)));
    float tmp1[MOE_MAX_BATCH_MODEL] __attribute__((aligned(16)));
    int did_static = 0;
    unsigned start, end;
    while (smp_next_range(tid, n_vocab, 4u, 512u, &did_static, &start, &end)) {
      unsigned r = start;
      for (; r + 3u < end; r += 4u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          dot_q4_0_4rows_batch_avx512_vnni(p0, row_bytes, width, batch_n,
                                           &tmp4[0][0], 4u);
        } else if (use_avx2 && use_f16c) {
          if (batch_n >= 5u && batch_n <= 8u) {
            dot_q4_0_2rows_batch_avx2(p0, row_bytes, width, batch_n,
                                      &tmp4[0][0], 4u);
            dot_q4_0_2rows_batch_avx2(p0 + row_bytes * 2u, row_bytes, width,
                                      batch_n, &tmp4[0][2], 4u);
          } else {
            dot_q4_0_4rows_batch_avx2(p0, row_bytes, width, batch_n,
                                      &tmp4[0][0], 4u);
          }
        } else
#endif
        {
          for (unsigned k = 0u; k < 4u; k++) {
            dot_q4_0_batch_scalar(p0 + (size_t)k * row_bytes, width, batch_n,
                                  tmp1);
            for (unsigned b = 0u; b < batch_n; b++)
              tmp4[b][k] = tmp1[b];
          }
        }
        if (slot0) {
          slot0[r + 0u] = tmp4[0][0];
          slot0[r + 1u] = tmp4[0][1];
          slot0[r + 2u] = tmp4[0][2];
          slot0[r + 3u] = tmp4[0][3];
        }
        for (unsigned b = 0u; b < batch_n; b++) {
          for (unsigned k = 0u; k < 4u; k++) {
            unsigned v = r + k;
            float val = tmp4[b][k];
            if (val != val) {
              local_nan[b] = 1;
              continue;
            }
            if (ignore_eos && model_end_of_generation(v))
              continue;
            if (!local_found[b] || val > local_best_v[b] ||
                (val == local_best_v[b] && v < local_best_id[b])) {
              local_best_v[b] = val;
              local_best_id[b] = v;
              local_found[b] = 1;
            }
          }
        }
      }
      for (; r + 1u < end; r += 2u) {
        const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          dot_q4_0_2rows_batch_avx512_vnni(p0, row_bytes, width, batch_n,
                                           &tmp4[0][0], 4u);
        } else if (use_avx2 && use_f16c) {
          dot_q4_0_2rows_batch_avx2(p0, row_bytes, width, batch_n, &tmp4[0][0],
                                    4u);
        } else
#endif
        {
          for (unsigned k = 0u; k < 2u; k++) {
            dot_q4_0_batch_scalar(p0 + (size_t)k * row_bytes, width, batch_n,
                                  tmp1);
            for (unsigned b = 0u; b < batch_n; b++)
              tmp4[b][k] = tmp1[b];
          }
        }
        if (slot0) {
          slot0[r + 0u] = tmp4[0][0];
          slot0[r + 1u] = tmp4[0][1];
        }
        for (unsigned b = 0u; b < batch_n; b++) {
          for (unsigned k = 0u; k < 2u; k++) {
            unsigned v = r + k;
            float val = tmp4[b][k];
            if (val != val) {
              local_nan[b] = 1;
              continue;
            }
            if (ignore_eos && model_end_of_generation(v))
              continue;
            if (!local_found[b] || val > local_best_v[b] ||
                (val == local_best_v[b] && v < local_best_id[b])) {
              local_best_v[b] = val;
              local_best_id[b] = v;
              local_found[b] = 1;
            }
          }
        }
      }
      for (; r < end; r++) {
        const uint8_t *p = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni)
          dot_q4_0_batch_avx512_vnni(p, width, batch_n, tmp1);
        else if (use_avx2 && use_f16c)
          dot_q4_0_batch_avx2(p, width, batch_n, tmp1);
        else
#endif
          dot_q4_0_batch_scalar(p, width, batch_n, tmp1);
        if (slot0)
          slot0[r] = tmp1[0];
        for (unsigned b = 0u; b < batch_n; b++) {
          float val = tmp1[b];
          if (val != val) {
            local_nan[b] = 1;
            continue;
          }
          if (ignore_eos && model_end_of_generation(r))
            continue;
          if (!local_found[b] || val > local_best_v[b] ||
              (val == local_best_v[b] && r < local_best_id[b])) {
            local_best_v[b] = val;
            local_best_id[b] = r;
            local_found[b] = 1;
          }
        }
      }
    }
  } else {
    enum { SPEC_LM_SUB = 64u };
    float sub_tile[MOE_MAX_BATCH_MODEL][SPEC_LM_SUB]
        __attribute__((aligned(64)));
    int did_static = 0;
    unsigned start, end;
    while (smp_next_range(tid, n_vocab, 4u, 512u, &did_static, &start, &end)) {
      for (unsigned r0 = start; r0 < end; r0 += SPEC_LM_SUB) {
        unsigned r1 = r0 + SPEC_LM_SUB;
        if (r1 > end)
          r1 = end;
        unsigned cnt = r1 - r0;
        matvec_batch_range_direct(lm, r0, r1, &sub_tile[0][0], r0, SPEC_LM_SUB,
                                  batch_n);
        if (slot0)
          memcpy(slot0 + r0, sub_tile[0], (size_t)cnt * sizeof(float));
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *row = sub_tile[b];
          for (unsigned j = 0u; j < cnt; j++) {
            unsigned v = r0 + j;
            float val = row[j];
            if (val != val) {
              local_nan[b] = 1;
              continue;
            }
            if (ignore_eos && model_end_of_generation(v))
              continue;
            if (!local_found[b] || val > local_best_v[b] ||
                (val == local_best_v[b] && v < local_best_id[b])) {
              local_best_v[b] = val;
              local_best_id[b] = v;
              local_found[b] = 1;
            }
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
  for (unsigned b = 0u; b < batch_n; b++) {
    if (local_nan[b])
      moe_spec_has_nan[b] = 1;
    if (local_found[b] &&
        (!moe_spec_found[b] || local_best_v[b] > moe_spec_best_v[b] ||
         (local_best_v[b] == moe_spec_best_v[b] &&
          local_best_id[b] < moe_spec_best_id[b]))) {
      moe_spec_best_v[b] = local_best_v[b];
      moe_spec_best_id[b] = local_best_id[b];
      moe_spec_found[b] = 1;
    }
  }
  __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
}

static __attribute__((unused)) void
model_forward_batch_spec(const unsigned *tokens, unsigned batch_n,
                         unsigned start_pos, unsigned *argmax_out,
                         int *nan_out, float *slot0_logits, int ignore_eos,
                         float *slot0_best_val_out) {
  if (batch_n == 0u || batch_n > MOE_MAX_BATCH_MODEL ||
      start_pos + batch_n > moe_active_context)
    fail();
  moe_run_layers(tokens, batch_n, start_pos);
  model_argmax_valid = 0;

  const float *on_w = tensor_f32(moe_output_norm);
  for (unsigned b = 0u; b < batch_n; b++)
    rms_norm(moe_normed[b], moe_x[b], on_w, moe_hidden, moe_rms_eps);

  Tensor lm = moe_lm_head_tensor();
  unsigned n_vocab = moe_n_vocab;

  if (lm.type != GGML_TYPE_F32 && lm.type != GGML_TYPE_F16) {
    moe_prepare_batch_for_type(lm.type, moe_normed[0], MOE_MAX_HIDDEN,
                               moe_hidden, batch_n);
    for (unsigned b = 0u; b < batch_n; b++) {
      moe_spec_best_id[b] = 0u;
      moe_spec_best_v[b] = -1e30f;
      moe_spec_found[b] = 0;
      moe_spec_has_nan[b] = 0;
    }
    moe_spec_lm_t = lm;
    moe_spec_lm_batch_n = batch_n;
    moe_spec_lm_slot0 = slot0_logits;
    moe_spec_lm_ignore_eos = ignore_eos;
    mv_argmax_lock = 0u;
    run_parallel_tid(moe_lm_spec_worker);
    for (unsigned b = 0u; b < batch_n; b++) {
      if (argmax_out)
        argmax_out[b] = moe_spec_best_id[b];
      if (nan_out)
        nan_out[b] = moe_spec_has_nan[b];
    }
    if (slot0_best_val_out)
      *slot0_best_val_out = moe_spec_found[0] ? moe_spec_best_v[0] : 0.0f;
    return;
  }

  unsigned best_id[MOE_MAX_BATCH_MODEL];
  float best_v[MOE_MAX_BATCH_MODEL];
  int found[MOE_MAX_BATCH_MODEL];
  int has_nan[MOE_MAX_BATCH_MODEL];
  for (unsigned b = 0u; b < batch_n; b++) {
    best_id[b] = 0u;
    best_v[b] = -1e30f;
    found[b] = 0;
    has_nan[b] = 0;
  }

  moe_prepare_batch_for_type(lm.type, moe_normed[0], MOE_MAX_HIDDEN, moe_hidden,
                             batch_n);
  size_t row_bytes = tensor_row_bytes(lm.width, lm.type);
  for (unsigned r0 = 0u; r0 < n_vocab; r0 += MOE_LM_TILE_ROWS) {
    unsigned r_cnt = n_vocab - r0;
    if (r_cnt > MOE_LM_TILE_ROWS)
      r_cnt = MOE_LM_TILE_ROWS;
    Tensor tile_t = lm;
    tile_t.offset = lm.offset + (uint64_t)r0 * row_bytes;
    tile_t.rows = r_cnt;
    moe_matvec_batch_prepared(tile_t, moe_normed[0], MOE_MAX_HIDDEN,
                              moe_lm_tile[0], MOE_LM_TILE_ROWS, batch_n);
    if (slot0_logits != (float *)0) {
      memcpy(slot0_logits + r0, moe_lm_tile[0], (size_t)r_cnt * sizeof(float));
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      const float *row = moe_lm_tile[b];
      for (unsigned j = 0u; j < r_cnt; j++) {
        unsigned v = r0 + j;
        float val = row[j];
        if (val != val) {
          has_nan[b] = 1;
          continue;
        }
        if (ignore_eos && model_end_of_generation(v))
          continue;
        if (!found[b] || val > best_v[b]) {
          best_v[b] = val;
          best_id[b] = v;
          found[b] = 1;
        }
      }
    }
  }
  for (unsigned b = 0u; b < batch_n; b++) {
    if (argmax_out)
      argmax_out[b] = best_id[b];
    if (nan_out)
      nan_out[b] = has_nan[b];
  }
  if (slot0_best_val_out)
    *slot0_best_val_out = found[0] ? best_v[0] : 0.0f;
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
#endif // AIAH_METAL_KERNEL_MOE_MODEL_C
