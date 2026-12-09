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
static float moe_lm_tile[MOE_MAX_BATCH_MODEL][MOE_LM_TILE_ROWS]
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

static void moe_matvec_fp_worker(unsigned tid) {
  Tensor t = moe_mv_t;
  const float *in_base = moe_mv_in;
  unsigned in_stride = moe_mv_in_stride;
  float *out_base = moe_mv_out;
  unsigned out_stride = moe_mv_out_stride;
  unsigned batch_n = moe_mv_batch_n;
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  int did_static = 0;
  unsigned start, end;
  unsigned chunk = t.rows <= 64u ? 4u : 32u;
  while (smp_next_range(tid, t.rows, 1u, chunk, &did_static, &start, &end)) {
    if (t.type == GGML_TYPE_F32) {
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
}

#if AIAH_ENABLE_Q4_0
static void moe_matvec_q4_0_batch_worker(unsigned tid) {
  Tensor t = moe_mv_t;
  float *out_base = moe_mv_out;
  unsigned out_stride = moe_mv_out_stride;
  unsigned batch_n = moe_mv_batch_n;
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  float acc[MOE_MAX_BATCH_MODEL];
  int did_static = 0;
  unsigned start, end;
  unsigned chunk = t.rows <= 64u ? 4u : 32u;
  while (smp_next_range(tid, t.rows, 1u, chunk, &did_static, &start, &end)) {
    for (unsigned r = start; r < end; r++) {
      for (unsigned b = 0u; b < batch_n; b++)
        acc[b] = 0.0f;
      const uint8_t *bp = base + (size_t)r * row_bytes;
      for (unsigned i = 0u; i < width; i += 32u) {
        uint16_t d_bits;
        __builtin_memcpy(&d_bits, bp, sizeof(d_bits));
        float dw = half_value[d_bits];
        const uint8_t *q = bp + 2;
        unsigned blk = i >> 5;
        for (unsigned b = 0u; b < batch_n; b++) {
          float scale = dw * act_q8_0_scale_batch[b][blk];
          const int8_t *x = act_q8_0_batch[b] + i;
          int32_t sum = 0;
          for (unsigned j = 0u; j < 16u; j++) {
            sum += ((int)(q[j] & 15u) - 8) * (int)x[j];
            sum += ((int)(q[j] >> 4) - 8) * (int)x[16u + j];
          }
          acc[b] += scale * (float)sum;
        }
        bp += 18;
      }
      for (unsigned b = 0u; b < batch_n; b++)
        out_base[(size_t)b * out_stride + r] = acc[b];
    }
  }
}
#endif

static void moe_prepare_batch_for_type(uint32_t type, const float *in_base,
                                       unsigned in_stride, unsigned width,
                                       unsigned batch_n) {
  if (batch_n == 1u) {
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16)
      return;
    prepare_input_for_type(type, in_base, width);
    return;
  }
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_K) {
    prepare_q8_k_batch(in_base, in_stride, batch_n, width);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (type == GGML_TYPE_Q8_0) {
    prepare_q8_0_batch(in_base, in_stride, batch_n, width);
    return;
  }
#endif
#if AIAH_ENABLE_Q4_0
  if (type == GGML_TYPE_Q4_0) {
    for (unsigned b = 0u; b < batch_n; b++) {
      prepare_q8_0_into(in_base + (size_t)b * in_stride, act_q8_0_batch[b],
                        act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b], width);
    }
    return;
  }
#endif
  if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16)
    return;
  fail();
}

static void moe_matvec_batch_prepared(Tensor t, const float *in_base,
                                      unsigned in_stride, float *out_base,
                                      unsigned out_stride, unsigned batch_n) {
  if (batch_n == 0u)
    return;
  if (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16) {
    moe_mv_t = t;
    moe_mv_in = in_base;
    moe_mv_in_stride = in_stride;
    moe_mv_out = out_base;
    moe_mv_out_stride = out_stride;
    moe_mv_batch_n = batch_n;
    if (ap_workers && t.rows >= 64u)
      run_parallel_tid(moe_matvec_fp_worker);
    else
      moe_matvec_fp_worker(0u);
    return;
  }
  if (batch_n == 1u) {
    matvec_prepared(t, out_base);
    return;
  }
#if AIAH_ENABLE_Q4_0
  if (t.type == GGML_TYPE_Q4_0) {
    moe_mv_t = t;
    moe_mv_out = out_base;
    moe_mv_out_stride = out_stride;
    moe_mv_batch_n = batch_n;
    if (ap_workers && t.rows >= 32u)
      run_parallel_tid(moe_matvec_q4_0_batch_worker);
    else
      moe_matvec_q4_0_batch_worker(0u);
    return;
  }
#endif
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
  // Find first '.' so "<arch>.<suffix>" matches regardless of architecture name.
  uint32_t dot = 0u;
  while (dot < len && model_mem[at + dot] != (uint8_t)'.')
    dot++;
  if (dot >= len)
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
    } else if (model_string_is(kat, klen, "tokenizer.ggml.eos_token_id")) {
      moe_gguf_eos_id = moe_gguf_read_u32_any(type);
      moe_has_gguf_eos = 1;
    } else if (model_string_is(kat, klen, "tokenizer.ggml.eot_token_id")) {
      moe_gguf_eot_id = moe_gguf_read_u32_any(type);
      moe_has_gguf_eot = 1;
    } else if (moe_key_suffix_is(kat, klen, "block_count")) {
      moe_n_layers = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "embedding_length")) {
      moe_hidden = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "attention.head_count")) {
      moe_n_heads = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "attention.head_count_kv")) {
      moe_n_kv_heads = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "attention.key_length")) {
      moe_head_dim = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen,
                                 "attention.layer_norm_rms_epsilon")) {
      moe_rms_eps = moe_gguf_read_f32_any(type);
      has_rms_eps = 1;
    } else if (moe_key_suffix_is(kat, klen, "rope.freq_base")) {
      moe_rope_freq_base = moe_gguf_read_f32_any(type);
      has_rope_base = 1;
    } else if (moe_key_suffix_is(kat, klen, "rope.dimension_count")) {
      moe_rope_dim = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_count")) {
      moe_n_experts = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_used_count")) {
      moe_top_k = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_feed_forward_length")) {
      moe_expert_ffn = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen,
                                 "expert_shared_feed_forward_length")) {
      moe_shared_ffn = moe_gguf_read_u32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "expert_gating_func")) {
      uint32_t gf = moe_gguf_read_u32_any(type);
      gating_mode = (gf == 2u) ? MOE_GATE_SIGMOID : MOE_GATE_SOFTMAX;
      has_gating_func = 1;
    } else if (moe_key_suffix_is(kat, klen, "expert_weights_norm")) {
      norm_topk_prob = moe_gguf_read_u32_any(type) != 0u ? 1 : 0;
      has_norm_topk = 1;
    } else if (moe_key_suffix_is(kat, klen, "expert_weights_scale")) {
      routed_scale = moe_gguf_read_f32_any(type);
    } else if (moe_key_suffix_is(kat, klen, "vocab_size")) {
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
  weights_base = model_mem + ((gguf_cursor + 31ull) & ~31ull);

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
    moe_expert_ffn = moe_layers[0].ffn_gate_exps.rows;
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
// Attention + RoPE + FP16 KV Cache (strictly 0-ULP shared 1-token / batch path)
// ---------------------------------------------------------------------------
static inline void moe_apply_rope_vec(float *v, unsigned pos) {
  unsigned half = moe_rope_dim / 2u;
  for (unsigned d = 0u; d < half; d++) {
    float s, c;
    sincos_f((double)pos * (double)moe_rope_inv_freq[d], &s, &c);
    float a = v[d];
    float b = v[d + half];
    v[d] = a * c - b * s;
    v[d + half] = a * s + b * c;
  }
}

static void moe_attn_head_compute(const float *qh, const uint16_t *k_head_base,
                                  const uint16_t *v_head_base, unsigned pos,
                                  unsigned head_dim, float scale, float *scores,
                                  float *oh) {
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

  // Q, K, V projections (reuse activation quantization when types match).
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
    if (qb) {
      for (unsigned i = 0u; i < q_dim; i++)
        q_tok[i] += qb[i];
    }
    if (kb) {
      for (unsigned i = 0u; i < kv_dim; i++)
        k_tok[i] += kb[i];
    }
    if (vb) {
      for (unsigned i = 0u; i < kv_dim; i++)
        v_tok[i] += vb[i];
    }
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
    for (unsigned h = 0u; h < n_heads; h++)
      moe_apply_rope_vec(q_tok + (size_t)h * head_dim, pos);
    for (unsigned kvh = 0u; kvh < n_kv; kvh++) {
      float *kh = k_tok + (size_t)kvh * head_dim;
      const float *vh = v_tok + (size_t)kvh * head_dim;
      moe_apply_rope_vec(kh, pos);
      uint16_t *kd = moe_kv_k[il] + (size_t)kvh * kv_head_stride +
                     (size_t)pos * head_dim;
      uint16_t *vd = moe_kv_v[il] + (size_t)kvh * kv_head_stride +
                     (size_t)pos * head_dim;
      for (unsigned d = 0u; d < head_dim; d++) {
        kd[d] = float_half(kh[d]);
        vd[d] = float_half(vh[d]);
      }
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

  // Output projection + residual add.
  moe_matvec_batch(l->attn_output, moe_scratch.attn.attended[0], MOE_MAX_HIDDEN,
                   moe_tmp[0], MOE_MAX_HIDDEN, batch_n);
  for (unsigned b = 0u; b < batch_n; b++) {
    for (unsigned i = 0u; i < hidden; i++)
      moe_x[b][i] += moe_tmp[b][i];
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

  // 3. Stream each active expert ONCE from DRAM across all m tokens routed to
  //    it, in hot-expert (group_count descending) order with L2 prefetching of
  //    the next active expert's gate/up slices.
  for (uint32_t ai = 0u; ai < moe_expert_grp.n_active; ai++) {
    uint32_t e = moe_expert_grp.active_experts[ai];
    uint16_t off = moe_expert_grp.group_offset[e];
    uint16_t m = moe_expert_grp.group_count[e];

    Tensor t_gate = tensor3d_slice(&l->ffn_gate_exps, e);
    Tensor t_up = tensor3d_slice(&l->ffn_up_exps, e);
    Tensor t_down = tensor3d_slice(&l->ffn_down_exps, e);

    // Software L2 prefetch on the first 4 cache lines (256 B) of expert[ai + 1]
    // gate_exps and up_exps slices before computing expert[ai]'s projections.
    if (ai + 1u < moe_expert_grp.n_active) {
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

    // SwiGLU activation: silu(gate) * up (strictly 0-ULP scalar match).
    for (uint32_t j = 0u; j < m; j++) {
      float *g = moe_scratch.ffn.exp_gate[j];
      const float *u = moe_scratch.ffn.exp_up[j];
      for (unsigned k = 0u; k < ffn_dim; k++)
        g[k] = silu_f(g[k]) * u[k];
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

  // 4. Optional shared expert (with optional sigmoid gate).
  const float *shared_ptr = (const float *)0;
  if (l->ffn_gate_shexp.width != 0u) {
    unsigned sh_dim = l->ffn_gate_shexp.rows;
    moe_prepare_batch_for_type(l->ffn_gate_shexp.type, moe_normed[0],
                               MOE_MAX_HIDDEN, hidden, batch_n);
    moe_matvec_batch_prepared(l->ffn_gate_shexp, moe_normed[0], MOE_MAX_HIDDEN,
                              moe_scratch.ffn.exp_gate[0], MOE_MAX_FFN,
                              batch_n);
    if (l->ffn_up_shexp.type != l->ffn_gate_shexp.type) {
      moe_prepare_batch_for_type(l->ffn_up_shexp.type, moe_normed[0],
                                 MOE_MAX_HIDDEN, hidden, batch_n);
    }
    moe_matvec_batch_prepared(l->ffn_up_shexp, moe_normed[0], MOE_MAX_HIDDEN,
                              moe_scratch.ffn.exp_up[0], MOE_MAX_FFN, batch_n);
    for (unsigned b = 0u; b < batch_n; b++) {
      float *g = moe_scratch.ffn.exp_gate[b];
      const float *u = moe_scratch.ffn.exp_up[b];
      for (unsigned k = 0u; k < sh_dim; k++)
        g[k] = silu_f(g[k]) * u[k];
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
  for (unsigned b = 0u; b < batch_n; b++) {
    for (unsigned i = 0u; i < hidden; i++)
      moe_x[b][i] += moe_tmp[b][i];
  }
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

  for (unsigned b = 0u; b < batch_n; b++) {
    if (tokens[b] >= moe_n_vocab)
      fail();
    moe_dequant_row(moe_embeddings, tokens[b], moe_x[b]);
  }
  for (unsigned il = 0u; il < moe_n_layers; il++) {
    moe_attention_batch(il, batch_n, start_pos);
    moe_ffn_batch(il, batch_n);
  }
}

static inline Tensor moe_lm_head_tensor(void) {
  return moe_output.width ? moe_output : moe_embeddings;
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  moe_run_layers(&token, 1u, pos);
  model_argmax_valid = 0;
  if (compute_logits) {
    rms_norm(moe_normed[0], moe_x[0], tensor_f32(moe_output_norm), moe_hidden,
             moe_rms_eps);
    moe_matvec(moe_lm_head_tensor(), moe_normed[0], vocab_logits);
  }
}

static void model_forward_batch_ex(const unsigned *tokens, unsigned batch_n,
                                   unsigned start_pos,
                                   int compute_last_logits) {
  moe_run_layers(tokens, batch_n, start_pos);
  model_argmax_valid = 0;
  if (compute_last_logits) {
    unsigned last = batch_n - 1u;
    rms_norm(moe_normed[0], moe_x[last], tensor_f32(moe_output_norm),
             moe_hidden, moe_rms_eps);
    moe_matvec(moe_lm_head_tensor(), moe_normed[0], vocab_logits);
  }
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

static __attribute__((unused)) void
model_forward_batch_spec(const unsigned *tokens, unsigned batch_n,
                         unsigned start_pos, float *logits_out,
                         unsigned *argmax_out, uint32_t *nan_mask_lo,
                         uint32_t *nan_mask_hi) {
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
  int ignore_eos = model_argmax_ignore_eos;
  uint64_t nan_mask = 0ull;

  if (logits_out != (float *)0) {
    moe_matvec_batch(lm, moe_normed[0], MOE_MAX_HIDDEN, logits_out, n_vocab,
                     batch_n);
    memcpy(vocab_logits, logits_out, (size_t)n_vocab * sizeof(float));
    for (unsigned b = 0u; b < batch_n; b++) {
      const float *row = logits_out + (size_t)b * n_vocab;
      unsigned best_id = 0u;
      float best_v = -1e30f;
      int has_nan = 0;
      for (unsigned v = 0u; v < n_vocab; v++) {
        float val = row[v];
        if (val != val) {
          has_nan = 1;
          continue;
        }
        if (ignore_eos && model_end_of_generation(v))
          continue;
        if (val > best_v) {
          best_v = val;
          best_id = v;
        }
      }
      if (argmax_out)
        argmax_out[b] = best_id;
      if (has_nan)
        nan_mask |= (1ull << b);
    }
  } else {
    unsigned best_id[MOE_MAX_BATCH_MODEL];
    float best_v[MOE_MAX_BATCH_MODEL];
    for (unsigned b = 0u; b < batch_n; b++) {
      best_id[b] = 0u;
      best_v[b] = -1e30f;
    }
    moe_prepare_batch_for_type(lm.type, moe_normed[0], MOE_MAX_HIDDEN,
                               moe_hidden, batch_n);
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
      memcpy(vocab_logits + r0, moe_lm_tile[0], (size_t)r_cnt * sizeof(float));
      for (unsigned b = 0u; b < batch_n; b++) {
        const float *row = moe_lm_tile[b];
        for (unsigned j = 0u; j < r_cnt; j++) {
          unsigned v = r0 + j;
          float val = row[j];
          if (val != val) {
            nan_mask |= (1ull << b);
            continue;
          }
          if (ignore_eos && model_end_of_generation(v))
            continue;
          if (val > best_v[b]) {
            best_v[b] = val;
            best_id[b] = v;
          }
        }
      }
    }
    if (argmax_out) {
      for (unsigned b = 0u; b < batch_n; b++)
        argmax_out[b] = best_id[b];
    }
  }

  if (nan_mask_lo)
    *nan_mask_lo = (uint32_t)(nan_mask & 0xffffffffull);
  if (nan_mask_hi)
    *nan_mask_hi = (uint32_t)(nan_mask >> 32);
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
#endif // AIAH_METAL_KERNEL_MOE_MODEL_C
