#ifndef AIAH_METAL_KERNEL_GEMMA4_C
#define AIAH_METAL_KERNEL_GEMMA4_C

#include "quant.h"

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
  GEMMA_LM_TILE_ROWS = 256,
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
static float g_lm_tile[AIAH_PREFILL_BATCH][GEMMA_LM_TILE_ROWS]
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

static void gemma_rms(float *out, const float *in, unsigned n, const float *w) {
  float sum = 0.0f;
  for (unsigned i = 0; i < n; i++)
    sum += in[i] * in[i];
  float inv = 1.0f / root(sum / (float)n + 1e-6f);
  for (unsigned i = 0; i < n; i++)
    out[i] = in[i] * inv * (w ? w[i] : 1.0f);
}

static void gemma_dequant_row(Tensor t, unsigned row, float *out) {
  const uint8_t *p = tensor_row_addr(t, row);
  if (t.type == GGML_TYPE_Q4_0) {
    dequant_row_q4_0(p, out, t.width);
  } else if (t.type == GGML_TYPE_Q8_0) {
    for (unsigned i = 0; i < t.width; i += 32) {
      uint16_t d_bits;
      __builtin_memcpy(&d_bits, p, sizeof(d_bits));
      float d = half_value[d_bits];
      const int8_t *qs = (const int8_t *)(p + 2);
      for (unsigned j = 0; j < 32; j++)
        out[i + j] = (float)qs[j] * d;
      p += 34;
    }
  } else if (t.type == GGML_TYPE_BF16) {
    const uint16_t *w = (const uint16_t *)p;
    for (unsigned i = 0; i < t.width; i++)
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
  const double *inv_tbl =
      (rot == 128u) ? (full ? g_rope_inv_global : g_rope_inv_local) : 0;
  const float *freqs =
      (!inv_tbl && full && g_frequencies.width) ? tensor_f32(g_frequencies) : 0;
  for (unsigned i = 0; i < rot; i++) {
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

// 0-ULP shared single-head attention used by both 1-token decode and 4-vCPU
// batched prefill / speculative verification. When batch_n > 1 wraps a local
// sliding-window ring buffer, overwritten pre-batch slots are transparently
// served from g_spec_local_{k,v}_save[li][t + GEMMA_LOCAL_WINDOW - pos0].
static void gemma_attn_head_compute(float *qh, float *oh, float *scores,
                                    const float *qn, unsigned source, int full,
                                    unsigned n, unsigned pos, unsigned pos0,
                                    unsigned batch_n) {
  gemma_rms(qh, qh, n, qn);
  gemma_rope(qh, n, pos, full);
  unsigned start =
      (!full && pos >= GEMMA_LOCAL_WINDOW) ? (pos - GEMMA_LOCAL_WINDOW + 1u) : 0u;
  int is_global = (source % 5u == 4u);
  unsigned gi = source / 5u;
  unsigned li = source - gi;
  unsigned batch_end = pos0 + batch_n;
  float max_s = -1e30f;
  for (unsigned t = start; t <= pos; t++) {
    float dot = 0.0f;
    if (is_global) {
      const uint16_t *kt = g_global_keys[gi] + (size_t)t * GEMMA_MAX_HEAD;
      for (unsigned d = 0; d < n; d++)
        dot += qh[d] * half_value[kt[d]];
    } else {
      const float *kt =
          (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
              ? g_spec_local_k_save[li][t + GEMMA_LOCAL_WINDOW - pos0]
              : gemma_local_k(source, t);
      for (unsigned d = 0; d < n; d++)
        dot += qh[d] * kt[d];
    }
    scores[t] = dot;
    if (dot > max_s)
      max_s = dot;
  }
  float sum_exp = 0.0f;
  for (unsigned t = start; t <= pos; t++) {
    scores[t] = exponential(scores[t] - max_s);
    sum_exp += scores[t];
  }
  for (unsigned d = 0; d < n; d++)
    oh[d] = 0.0f;
  float inv = 1.0f / sum_exp;
  for (unsigned t = start; t <= pos; t++) {
    float w = scores[t] * inv;
    if (is_global) {
      const uint16_t *vt = g_global_values[gi] + (size_t)t * GEMMA_MAX_HEAD;
      for (unsigned d = 0; d < n; d++)
        oh[d] += w * half_value[vt[d]];
    } else {
      const float *vt =
          (batch_n > 1u && t < pos0 && t + GEMMA_LOCAL_WINDOW < batch_end)
              ? g_spec_local_v_save[li][t + GEMMA_LOCAL_WINDOW - pos0]
              : gemma_local_v(source, t);
      for (unsigned d = 0; d < n; d++)
        oh[d] += w * vt[d];
    }
  }
}

typedef struct {
  const float *qn;
  unsigned source;
  int full;
  unsigned n;
  unsigned pos0;
  unsigned batch_n;
  unsigned b_offset;
  unsigned active_n;
} GemmaAttnBatchCtx;

static GemmaAttnBatchCtx g_attn_ctx;

static void gemma_attn_batch_worker(unsigned tid) {
  const GemmaAttnBatchCtx ctx = g_attn_ctx;
  float *scores = g_scores + (size_t)tid * g_active_context;
  unsigned total_tasks = ctx.active_n * GEMMA_HEADS;
  for (;;) {
    unsigned task = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (task >= total_tasks)
      break;
    unsigned bi = task / GEMMA_HEADS;
    unsigned h = task % GEMMA_HEADS;
    unsigned b = ctx.b_offset + bi;
    gemma_attn_head_compute(g_q_batch[b] + h * ctx.n,
                            g_attended_batch[b] + h * ctx.n, scores, ctx.qn,
                            ctx.source, ctx.full, ctx.n, ctx.pos0 + b, ctx.pos0,
                            ctx.batch_n);
  }
}

static void gemma_run_attention(const float *qn, unsigned source, int full,
                                unsigned n, unsigned pos0, unsigned batch_n,
                                unsigned b_offset, unsigned active_n) {
  if (ap_workers && g_scores_slots >= ap_workers + 1u &&
      active_n * GEMMA_HEADS >= 8u) {
    g_attn_ctx.qn = qn;
    g_attn_ctx.source = source;
    g_attn_ctx.full = full;
    g_attn_ctx.n = n;
    g_attn_ctx.pos0 = pos0;
    g_attn_ctx.batch_n = batch_n;
    g_attn_ctx.b_offset = b_offset;
    g_attn_ctx.active_n = active_n;
    run_parallel_tid(gemma_attn_batch_worker);
    return;
  }
  for (unsigned bi = 0u; bi < active_n; bi++) {
    unsigned b = b_offset + bi;
    for (unsigned h = 0u; h < GEMMA_HEADS; h++) {
      gemma_attn_head_compute(g_q_batch[b] + h * n,
                              g_attended_batch[b] + h * n, g_scores, qn, source,
                              full, n, pos0 + b, pos0, batch_n);
    }
  }
}

// Run Gemma 4 transformer layers for `batch_n` tokens starting at `pos0`.
//   mode == 0: prefix-only KV cache fill (layers 0..GEMMA_KV_LAYERS-1, returns
//              after writing KV on layer GEMMA_KV_LAYERS-1).
//   mode == 1: full prefill + last-token logits (all tokens through KV layers;
//              only last token `batch_n - 1` completes layer 14 rest + 15..34).
//   mode == 2: all `batch_n` tokens through all 35 layers (1-token decode with
//              logits or speculative verification).
static void gemma_run_layers(const uint32_t *tokens, unsigned batch_n,
                             unsigned pos0, int mode) {
  if (batch_n == 0u || batch_n > AIAH_PREFILL_BATCH ||
      pos0 + batch_n > g_active_context)
    fail();
  float r_hid = root((float)GEMMA_HIDDEN);
  for (unsigned b = 0u; b < batch_n; b++) {
    gemma_dequant_row(g_embeddings, tokens[b], g_x_batch[b]);
    for (unsigned j = 0u; j < GEMMA_HIDDEN; j++)
      g_x_batch[b][j] *= r_hid;
    gemma_dequant_row(g_per_embeddings, tokens[b], g_per_token_batch[b]);
  }

  unsigned depth = (mode == 0) ? GEMMA_KV_LAYERS : GEMMA_LAYERS;
  Tensor proj = g_per_projection;
  proj.rows =
      GEMMA_LOCAL * ((mode == 0) ? (GEMMA_KV_LAYERS - 1u) : GEMMA_LAYERS);
  if (batch_n == 1u) {
    matvec(proj, g_x_batch[0], g_per_input_batch[0]);
  } else {
    matvec_batch(proj, g_x_batch[0], GEMMA_HIDDEN, g_per_input_batch[0],
                 GEMMA_LAYERS * GEMMA_LOCAL, batch_n);
  }
  for (unsigned b = 0u; b < batch_n; b++) {
    for (unsigned j = 0u; j < proj.rows; j++)
      g_per_input_batch[b][j] /= r_hid;
  }

  g_spec_pos0 = pos0;
  g_spec_n = batch_n;
  g_spec_valid = 1;

  float r_loc = root((float)GEMMA_LOCAL);
  float inv_r2 = 1.0f / root(2.0f);

  for (unsigned il = 0u; il < depth; il++) {
    const GemmaLayer *l = &gemma_layers[il];
    unsigned n = l->attn_q.rows / GEMMA_HEADS;
    int full = n == GEMMA_MAX_HEAD;
    unsigned source = il < GEMMA_KV_LAYERS ? il : (full ? 14u : 13u);
    int cache_only = (mode == 0) && (il + 1u == depth);
    // In mode == 1 (last-token logits only), layers >= GEMMA_KV_LAYERS - 1
    // only need post-KV computation for the last token `batch_n - 1`.
    int tail_single = (mode == 1) && (il + 1u >= GEMMA_KV_LAYERS);
    unsigned kv_n = (il == source) ? batch_n : 0u;
    unsigned b_off = tail_single ? (batch_n - 1u) : 0u;
    unsigned active_n = tail_single ? 1u : batch_n;
    unsigned norm_b0 = (il == source) ? 0u : b_off;
    unsigned norm_n = (il == source) ? batch_n : active_n;

    const float *an = tensor_f32(l->attn_norm);
    for (unsigned b = norm_b0; b < norm_b0 + norm_n; b++)
      gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, an);

    uint32_t norm_prep_type = 0xffffffffu;
    unsigned norm_prep_b0 = 0xffffffffu;
    unsigned norm_prep_n = 0u;

    if (il == source) {
      if (kv_n == 1u) {
        matvec(l->attn_k, g_normed_batch[0], g_k_batch[0]);
        if (l->attn_v.width) {
          matvec(l->attn_v, g_normed_batch[0], g_v_batch[0]);
        } else {
          for (unsigned j = 0u; j < n; j++)
            g_v_batch[0][j] = g_k_batch[0][j];
        }
      } else {
        prepare_batch_for_type(l->attn_k.type, g_normed_batch[0], GEMMA_HIDDEN,
                               kv_n, GEMMA_HIDDEN);
        norm_prep_type = l->attn_k.type;
        norm_prep_b0 = 0u;
        norm_prep_n = kv_n;
        matvec_batch_prepared(l->attn_k, g_k_batch[0], GEMMA_MAX_HEAD, kv_n);
        if (l->attn_v.width) {
          if (l->attn_v.type != norm_prep_type) {
            prepare_batch_for_type(l->attn_v.type, g_normed_batch[0],
                                   GEMMA_HIDDEN, kv_n, GEMMA_HIDDEN);
            norm_prep_type = l->attn_v.type;
          }
          matvec_batch_prepared(l->attn_v, g_v_batch[0], GEMMA_MAX_HEAD, kv_n);
        } else {
          for (unsigned b = 0u; b < kv_n; b++)
            for (unsigned j = 0u; j < n; j++)
              g_v_batch[b][j] = g_k_batch[b][j];
        }
      }

      const float *kn = tensor_f32(l->attn_k_norm);
      int is_global = (source % 5u == 4u);
      unsigned gi = source / 5u;
      unsigned li = source - gi;
      for (unsigned b = 0u; b < kv_n; b++) {
        unsigned pos = pos0 + b;
        gemma_rms(g_v_batch[b], g_v_batch[b], n, 0);
        gemma_rms(g_k_batch[b], g_k_batch[b], n, kn);
        gemma_rope(g_k_batch[b], n, pos, full);
        if (is_global) {
          uint16_t *kd = g_global_keys[gi] + (size_t)pos * GEMMA_MAX_HEAD;
          uint16_t *vd = g_global_values[gi] + (size_t)pos * GEMMA_MAX_HEAD;
          for (unsigned j = 0u; j < n; j++) {
            kd[j] = float_half(g_k_batch[b][j]);
            vd[j] = float_half(g_v_batch[b][j]);
          }
        } else {
          float *kd = gemma_local_k(source, pos);
          float *vd = gemma_local_v(source, pos);
          // Save overwritten ring-buffer slot before storing the new token's
          // K/V so both wrap-around attention and model_spec_rollback stay
          // 0-ULP exact in O(batch_n * GEMMA_LOCAL_LAYERS) bytes.
          memcpy(g_spec_local_k_save[li][b], kd,
                 (size_t)GEMMA_LOCAL * sizeof(float));
          memcpy(g_spec_local_v_save[li][b], vd,
                 (size_t)GEMMA_LOCAL * sizeof(float));
          for (unsigned j = 0u; j < n; j++) {
            kd[j] = half_value[float_half(g_k_batch[b][j])];
            vd[j] = half_value[float_half(g_v_batch[b][j])];
          }
        }
      }
    }
    if (cache_only)
      return;

    if (active_n == 1u) {
      matvec(l->attn_q, g_normed_batch[b_off], g_q_batch[b_off]);
    } else {
      if (l->attn_q.type != norm_prep_type || norm_prep_b0 != b_off ||
          norm_prep_n != active_n) {
        prepare_batch_for_type(l->attn_q.type, g_normed_batch[b_off],
                               GEMMA_HIDDEN, active_n, GEMMA_HIDDEN);
      }
      matvec_batch_prepared(l->attn_q, g_q_batch[b_off],
                            GEMMA_HEADS * GEMMA_MAX_HEAD, active_n);
    }

    gemma_run_attention(tensor_f32(l->attn_q_norm), source, full, n, pos0,
                        batch_n, b_off, active_n);

    if (active_n == 1u) {
      matvec(l->attn_output, g_attended_batch[b_off], g_tmp_batch[b_off]);
    } else {
      matvec_batch(l->attn_output, g_attended_batch[b_off],
                   GEMMA_HEADS * GEMMA_MAX_HEAD, g_tmp_batch[b_off],
                   GEMMA_HIDDEN, active_n);
    }

    const float *pan = tensor_f32(l->post_attention_norm);
    const float *pn = tensor_f32(g_per_norm);
    const float *fn = tensor_f32(l->ffn_norm);
    for (unsigned b = b_off; b < b_off + active_n; b++) {
      gemma_rms(g_tmp_batch[b], g_tmp_batch[b], GEMMA_HIDDEN, pan);
      for (unsigned j = 0u; j < GEMMA_HIDDEN; j++)
        g_x_batch[b][j] += g_tmp_batch[b][j];

      float *part = g_per_input_batch[b] + il * GEMMA_LOCAL;
      gemma_rms(part, part, GEMMA_LOCAL, pn);
      const float *ptok = g_per_token_batch[b] + il * GEMMA_LOCAL;
      for (unsigned j = 0u; j < GEMMA_LOCAL; j++)
        part[j] = (part[j] + r_loc * ptok[j]) * inv_r2;

      gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, fn);
    }

    if (active_n == 1u) {
      matvec(l->ffn_gate, g_normed_batch[b_off], g_gate_batch[b_off]);
      matvec(l->ffn_up, g_normed_batch[b_off], g_up_batch[b_off]);
    } else {
      prepare_batch_for_type(l->ffn_gate.type, g_normed_batch[b_off],
                             GEMMA_HIDDEN, active_n, GEMMA_HIDDEN);
      matvec_batch_prepared(l->ffn_gate, g_gate_batch[b_off], GEMMA_FFN_MAX,
                            active_n);
      if (l->ffn_up.type != l->ffn_gate.type) {
        prepare_batch_for_type(l->ffn_up.type, g_normed_batch[b_off],
                               GEMMA_HIDDEN, active_n, GEMMA_HIDDEN);
      }
      matvec_batch_prepared(l->ffn_up, g_up_batch[b_off], GEMMA_FFN_MAX,
                            active_n);
    }

    for (unsigned b = b_off; b < b_off + active_n; b++) {
      for (unsigned j = 0u; j < l->ffn_up.rows; j++)
        g_up_batch[b][j] *= gemma_gelu(g_gate_batch[b][j]);
    }

    if (active_n == 1u) {
      matvec(l->ffn_down, g_up_batch[b_off], g_tmp_batch[b_off]);
    } else {
      matvec_batch(l->ffn_down, g_up_batch[b_off], GEMMA_FFN_MAX,
                   g_tmp_batch[b_off], GEMMA_HIDDEN, active_n);
    }

    const float *pfn = tensor_f32(l->post_ffw_norm);
    for (unsigned b = b_off; b < b_off + active_n; b++) {
      gemma_rms(g_tmp_batch[b], g_tmp_batch[b], GEMMA_HIDDEN, pfn);
      for (unsigned j = 0u; j < GEMMA_HIDDEN; j++)
        g_x_batch[b][j] += g_tmp_batch[b][j];
    }

    if (active_n == 1u) {
      matvec(l->inp_gate, g_x_batch[b_off], g_gate_batch[b_off]);
    } else {
      matvec_batch(l->inp_gate, g_x_batch[b_off], GEMMA_HIDDEN,
                   g_gate_batch[b_off], GEMMA_FFN_MAX, active_n);
    }

    for (unsigned b = b_off; b < b_off + active_n; b++) {
      const float *part = g_per_input_batch[b] + il * GEMMA_LOCAL;
      for (unsigned j = 0u; j < GEMMA_LOCAL; j++)
        g_gate_batch[b][j] = gemma_gelu(g_gate_batch[b][j]) * part[j];
    }

    if (active_n == 1u) {
      matvec(l->proj, g_gate_batch[b_off], g_tmp_batch[b_off]);
    } else {
      matvec_batch(l->proj, g_gate_batch[b_off], GEMMA_FFN_MAX,
                   g_tmp_batch[b_off], GEMMA_HIDDEN, active_n);
    }

    const float *postn = tensor_f32(l->post_norm);
    float lscale = tensor_f32(l->layer_output_scale)[0];
    for (unsigned b = b_off; b < b_off + active_n; b++) {
      gemma_rms(g_tmp_batch[b], g_tmp_batch[b], GEMMA_HIDDEN, postn);
      for (unsigned j = 0u; j < GEMMA_HIDDEN; j++)
        g_x_batch[b][j] = (g_x_batch[b][j] + g_tmp_batch[b][j]) * lscale;
    }
  }
}

static void gemma_compute_single_logits(unsigned slot) {
  gemma_rms(g_normed_batch[0], g_x_batch[slot], GEMMA_HIDDEN,
            tensor_f32(g_output_norm));
  matvec(g_embeddings, g_normed_batch[0], vocab_logits);
  unsigned n_vocab = g_embeddings.rows;
  if (g_final_softcap > 0.0f) {
    for (unsigned i = 0u; i < n_vocab; i++)
      vocab_logits[i] = gemma_apply_softcap(vocab_logits[i]);
  }
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  uint32_t tok = token;
  gemma_run_layers(&tok, 1u, pos, compute_logits ? 2 : 0);
  model_argmax_valid = 0;
  if (compute_logits)
    gemma_compute_single_logits(0u);
}

static void model_forward_batch_ex(const uint32_t *tokens, unsigned n,
                                   unsigned pos0, int compute_last_logits) {
  gemma_run_layers(tokens, n, pos0, compute_last_logits ? 1 : 0);
  model_argmax_valid = 0;
  if (compute_last_logits)
    gemma_compute_single_logits(n - 1u);
}

static void model_forward_batch(const uint32_t *tokens, unsigned n,
                                unsigned pos0) {
  model_forward_batch_ex(tokens, n, pos0, 0);
}

static __attribute__((unused)) void
model_forward_batch_last_logits(const uint32_t *tokens, unsigned n,
                                unsigned pos0) {
  model_forward_batch_ex(tokens, n, pos0, 1);
}

static __attribute__((unused)) void
model_forward_batch_spec(const uint32_t *tokens, unsigned n, unsigned pos0,
                         float *logits_out, uint32_t *argmax_out,
                         uint32_t *nan_mask_lo, uint32_t *nan_mask_hi) {
  gemma_run_layers(tokens, n, pos0, 2);
  model_argmax_valid = 0;

  const float *on = tensor_f32(g_output_norm);
  for (unsigned b = 0u; b < n; b++)
    gemma_rms(g_normed_batch[b], g_x_batch[b], GEMMA_HIDDEN, on);

  unsigned n_vocab = g_embeddings.rows;
  int ignore_eos = model_argmax_ignore_eos;
  uint64_t nan_mask = 0ull;

  if (logits_out != (float *)0) {
    if (n == 1u) {
      matvec(g_embeddings, g_normed_batch[0], logits_out);
    } else {
      matvec_batch(g_embeddings, g_normed_batch[0], GEMMA_HIDDEN, logits_out,
                   n_vocab, n);
    }
    for (unsigned b = 0u; b < n; b++) {
      float *row = logits_out + (size_t)b * n_vocab;
      unsigned best_id = 0u;
      float best_v = -1e30f;
      int found = 0;
      int has_nan = 0;
      for (unsigned v = 0u; v < n_vocab; v++) {
        float val = gemma_apply_softcap(row[v]);
        row[v] = val;
        if (val != val) {
          has_nan = 1;
          continue;
        }
        if (ignore_eos && model_end_of_generation(v))
          continue;
        if (!found || val > best_v) {
          best_v = val;
          best_id = v;
          found = 1;
        }
      }
      if (argmax_out)
        argmax_out[b] = best_id;
      if (has_nan)
        nan_mask |= (1ull << b);
    }
    memcpy(vocab_logits, logits_out, (size_t)n_vocab * sizeof(float));
  } else {
    unsigned best_id[AIAH_PREFILL_BATCH];
    float best_v[AIAH_PREFILL_BATCH];
    int found[AIAH_PREFILL_BATCH];
    for (unsigned b = 0u; b < n; b++) {
      best_id[b] = 0u;
      best_v[b] = -1e30f;
      found[b] = 0;
    }
    prepare_batch_for_type(g_embeddings.type, g_normed_batch[0], GEMMA_HIDDEN,
                           n, GEMMA_HIDDEN);
    size_t row_bytes = tensor_row_bytes(g_embeddings.width, g_embeddings.type);
    for (unsigned r0 = 0u; r0 < n_vocab; r0 += GEMMA_LM_TILE_ROWS) {
      unsigned r_cnt = n_vocab - r0;
      if (r_cnt > GEMMA_LM_TILE_ROWS)
        r_cnt = GEMMA_LM_TILE_ROWS;
      Tensor tile_t = g_embeddings;
      tile_t.offset = g_embeddings.offset + (uint64_t)r0 * row_bytes;
      tile_t.rows = r_cnt;
      matvec_batch_prepared(tile_t, g_lm_tile[0], GEMMA_LM_TILE_ROWS, n);
      for (unsigned b = 0u; b < n; b++) {
        float *row = g_lm_tile[b];
        for (unsigned j = 0u; j < r_cnt; j++) {
          unsigned v = r0 + j;
          float val = gemma_apply_softcap(row[j]);
          row[j] = val;
          if (val != val) {
            nan_mask |= (1ull << b);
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
      memcpy(vocab_logits + r0, g_lm_tile[0], (size_t)r_cnt * sizeof(float));
    }
    if (argmax_out) {
      for (unsigned b = 0u; b < n; b++)
        argmax_out[b] = best_id[b];
    }
  }

  if (nan_mask_lo)
    *nan_mask_lo = (uint32_t)(nan_mask & 0xffffffffu);
  if (nan_mask_hi)
    *nan_mask_hi = (uint32_t)(nan_mask >> 32);
}

static __attribute__((unused)) void model_spec_rollback(unsigned accepted_pos) {
  if (!g_spec_valid)
    return;
  unsigned pos0 = g_spec_pos0;
  unsigned n = g_spec_n;
  g_spec_valid = 0;
  if (accepted_pos >= pos0 + n)
    return;
  unsigned b_start = accepted_pos > pos0 ? (accepted_pos - pos0) : 0u;
  unsigned wipe_from = pos0 + b_start;
  unsigned wipe_n = n - b_start;
  // Restore overwritten sliding-window local KV slots in O(n * 12) bytes.
  for (unsigned li = 0u; li < GEMMA_LOCAL_LAYERS; li++) {
    float *k_layer =
        g_local_keys + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
    float *v_layer =
        g_local_values + (size_t)li * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL;
    for (unsigned b = b_start; b < n; b++) {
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

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#endif
