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

static float g_x[GEMMA_HIDDEN], g_normed[GEMMA_HIDDEN], g_tmp[GEMMA_HIDDEN];
static float g_per_input[GEMMA_LAYERS * GEMMA_LOCAL];
static float g_per_token[GEMMA_LAYERS * GEMMA_LOCAL];
static float g_q[GEMMA_HEADS * GEMMA_MAX_HEAD];
static float g_attended[GEMMA_HEADS * GEMMA_MAX_HEAD];
static float g_gate[GEMMA_FFN_MAX], g_up[GEMMA_FFN_MAX];
static float vocab_logits[GEMMA_VOCAB] __attribute__((aligned(64)));

static float *g_local_keys;   // [12][512][256]
static float *g_local_values; // [12][512][256]
static uint16_t *g_global_keys[GEMMA_GLOBAL_LAYERS];
static uint16_t *g_global_values[GEMMA_GLOBAL_LAYERS];
static uint8_t *g_local_ckpt_ptr;
static float *g_scores;
static unsigned g_active_context;

#define GEMMA_LOCAL_CACHE_BYTES                                                \
  ((size_t)GEMMA_LOCAL_LAYERS * GEMMA_LOCAL_WINDOW * GEMMA_LOCAL * sizeof(float))

static inline int model_end_of_generation(unsigned id) {
  return id == 1u || id == 50u || id == 106u;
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
  size_t need = kv_per * 2u * GEMMA_GLOBAL_LAYERS +
                GEMMA_LOCAL_CACHE_BYTES * 4u + (size_t)ctx * sizeof(float);
  if (need > storage_capacity)
    fail();
  g_active_context = ctx;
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
  unsigned half = n / 2u;
  unsigned rot = full ? 128u : half;
  const float *freqs = full && g_frequencies.width ? tensor_f32(g_frequencies) : 0;
  for (unsigned i = 0; i < rot; i++) {
    double inv = freqs ? (1.0 / (double)freqs[i])
                       : (double)power_d(full ? 1000000.0 : 10000.0,
                                         -(double)(2u * i) / (double)(rot * 2u));
    float s, c;
    sincos_f((double)pos * inv, &s, &c);
    float a = v[i], b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
  }
}

static float *gemma_local_k(unsigned source, unsigned pos) {
  return g_local_keys +
         ((size_t)(source - source / 5u) * GEMMA_LOCAL_WINDOW +
          (pos % GEMMA_LOCAL_WINDOW)) *
             GEMMA_LOCAL;
}

static float *gemma_local_v(unsigned source, unsigned pos) {
  return g_local_values +
         ((size_t)(source - source / 5u) * GEMMA_LOCAL_WINDOW +
          (pos % GEMMA_LOCAL_WINDOW)) *
             GEMMA_LOCAL;
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  gemma_dequant_row(g_embeddings, token, g_x);
  float r_hid = root((float)GEMMA_HIDDEN);
  for (unsigned j = 0; j < GEMMA_HIDDEN; j++)
    g_x[j] *= r_hid;
  gemma_dequant_row(g_per_embeddings, token, g_per_token);

  unsigned depth = compute_logits ? GEMMA_LAYERS : GEMMA_KV_LAYERS;
  Tensor proj = g_per_projection;
  proj.rows = GEMMA_LOCAL * (compute_logits ? GEMMA_LAYERS : GEMMA_KV_LAYERS - 1u);
  matvec(proj, g_x, g_per_input);
  for (unsigned j = 0; j < proj.rows; j++)
    g_per_input[j] /= r_hid;

  for (unsigned il = 0; il < depth; il++) {
    const GemmaLayer *l = &gemma_layers[il];
    unsigned n = l->attn_q.rows / GEMMA_HEADS;
    int full = n == GEMMA_MAX_HEAD;
    unsigned source = il < GEMMA_KV_LAYERS ? il : (full ? 14u : 13u);
    int cache_only = !compute_logits && il + 1u == depth;

    gemma_rms(g_normed, g_x, GEMMA_HIDDEN, tensor_f32(l->attn_norm));
    if (il == source) {
      float k_row[GEMMA_MAX_HEAD], v_row[GEMMA_MAX_HEAD];
      matvec(l->attn_k, g_normed, k_row);
      if (l->attn_v.width)
        matvec(l->attn_v, g_normed, v_row);
      else
        for (unsigned j = 0; j < n; j++)
          v_row[j] = k_row[j];
      gemma_rms(v_row, v_row, n, 0);
      gemma_rms(k_row, k_row, n, tensor_f32(l->attn_k_norm));
      gemma_rope(k_row, n, pos, full);
      if (source % 5u == 4u) {
        uint16_t *kd = g_global_keys[source / 5u] + (size_t)pos * GEMMA_MAX_HEAD;
        uint16_t *vd = g_global_values[source / 5u] + (size_t)pos * GEMMA_MAX_HEAD;
        for (unsigned j = 0; j < n; j++) {
          kd[j] = float_half(k_row[j]);
          vd[j] = float_half(v_row[j]);
        }
      } else {
        float *kd = gemma_local_k(source, pos);
        float *vd = gemma_local_v(source, pos);
        for (unsigned j = 0; j < n; j++) {
          kd[j] = half_value[float_half(k_row[j])];
          vd[j] = half_value[float_half(v_row[j])];
        }
      }
    }
    if (cache_only)
      return;

    matvec(l->attn_q, g_normed, g_q);
    const float *qn = tensor_f32(l->attn_q_norm);
    for (unsigned h = 0; h < GEMMA_HEADS; h++) {
      float *qh = g_q + h * n;
      gemma_rms(qh, qh, n, qn);
      gemma_rope(qh, n, pos, full);
      unsigned start =
          (!full && pos >= GEMMA_LOCAL_WINDOW) ? (pos - GEMMA_LOCAL_WINDOW + 1u) : 0u;
      float max_s = -1e30f;
      for (unsigned t = start; t <= pos; t++) {
        float dot = 0.0f;
        if (source % 5u == 4u) {
          const uint16_t *kt = g_global_keys[source / 5u] + (size_t)t * GEMMA_MAX_HEAD;
          for (unsigned d = 0; d < n; d++)
            dot += qh[d] * half_value[kt[d]];
        } else {
          const float *kt = gemma_local_k(source, t);
          for (unsigned d = 0; d < n; d++)
            dot += qh[d] * kt[d];
        }
        g_scores[t] = dot;
        if (dot > max_s)
          max_s = dot;
      }
      float sum_exp = 0.0f;
      for (unsigned t = start; t <= pos; t++) {
        g_scores[t] = exponential(g_scores[t] - max_s);
        sum_exp += g_scores[t];
      }
      float *oh = g_attended + h * n;
      for (unsigned d = 0; d < n; d++)
        oh[d] = 0.0f;
      float inv = 1.0f / sum_exp;
      for (unsigned t = start; t <= pos; t++) {
        float w = g_scores[t] * inv;
        if (source % 5u == 4u) {
          const uint16_t *vt = g_global_values[source / 5u] + (size_t)t * GEMMA_MAX_HEAD;
          for (unsigned d = 0; d < n; d++)
            oh[d] += w * half_value[vt[d]];
        } else {
          const float *vt = gemma_local_v(source, t);
          for (unsigned d = 0; d < n; d++)
            oh[d] += w * vt[d];
        }
      }
    }
    matvec(l->attn_output, g_attended, g_tmp);
    gemma_rms(g_tmp, g_tmp, GEMMA_HIDDEN, tensor_f32(l->post_attention_norm));
    for (unsigned j = 0; j < GEMMA_HIDDEN; j++)
      g_x[j] += g_tmp[j];

    float *part = g_per_input + il * GEMMA_LOCAL;
    gemma_rms(part, part, GEMMA_LOCAL, tensor_f32(g_per_norm));
    float r_loc = root((float)GEMMA_LOCAL), inv_r2 = 1.0f / root(2.0f);
    for (unsigned j = 0; j < GEMMA_LOCAL; j++)
      part[j] = (part[j] + r_loc * g_per_token[il * GEMMA_LOCAL + j]) * inv_r2;

    gemma_rms(g_normed, g_x, GEMMA_HIDDEN, tensor_f32(l->ffn_norm));
    matvec(l->ffn_gate, g_normed, g_gate);
    matvec(l->ffn_up, g_normed, g_up);
    for (unsigned j = 0; j < l->ffn_up.rows; j++)
      g_up[j] *= gemma_gelu(g_gate[j]);
    matvec(l->ffn_down, g_up, g_tmp);
    gemma_rms(g_tmp, g_tmp, GEMMA_HIDDEN, tensor_f32(l->post_ffw_norm));
    for (unsigned j = 0; j < GEMMA_HIDDEN; j++)
      g_x[j] += g_tmp[j];

    matvec(l->inp_gate, g_x, g_gate);
    for (unsigned j = 0; j < GEMMA_LOCAL; j++)
      g_gate[j] = gemma_gelu(g_gate[j]) * part[j];
    matvec(l->proj, g_gate, g_tmp);
    gemma_rms(g_tmp, g_tmp, GEMMA_HIDDEN, tensor_f32(l->post_norm));
    float lscale = tensor_f32(l->layer_output_scale)[0];
    for (unsigned j = 0; j < GEMMA_HIDDEN; j++)
      g_x[j] = (g_x[j] + g_tmp[j]) * lscale;
  }

  if (compute_logits) {
    gemma_rms(g_normed, g_x, GEMMA_HIDDEN, tensor_f32(g_output_norm));
    matvec(g_embeddings, g_normed, vocab_logits);
    if (g_final_softcap > 0.0f) {
      for (unsigned i = 0; i < GEMMA_VOCAB; i++) {
        float sc = vocab_logits[i] / g_final_softcap;
        if (sc > 10.0f)
          vocab_logits[i] = g_final_softcap;
        else if (sc < -10.0f)
          vocab_logits[i] = -g_final_softcap;
        else {
          float e = exponential(2.0f * sc);
          vocab_logits[i] = g_final_softcap * ((e - 1.0f) / (e + 1.0f));
        }
      }
    }
  }
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#endif
