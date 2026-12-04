#ifndef AIAH_METAL_KERNEL_QWEN35_C
#define AIAH_METAL_KERNEL_QWEN35_C

#include "quant.h"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35

enum {
  QWEN_HIDDEN = 2560,
  QWEN_LAYERS = 32,
  QWEN_FFN = 9216,
  QWEN_VOCAB = 248320,
  QWEN_FULL_INTERVAL = 4,
  QWEN_FULL_LAYERS = 8,
  QWEN_LIN_LAYERS = 24,
  QWEN_HEADS = 16,
  QWEN_KV_HEADS = 4,
  QWEN_HEAD_DIM = 256,
  QWEN_KV_DIM = QWEN_KV_HEADS * QWEN_HEAD_DIM, // 1024
  QWEN_ROPE_DIM = 64,
  QWEN_ROPE_HALF = QWEN_ROPE_DIM / 2, // 32
  QWEN_SSM_CONV_K = 4,
  QWEN_SSM_STATE = 128,
  QWEN_SSM_K_HEADS = 16,
  QWEN_SSM_V_HEADS = 32,
  QWEN_SSM_KEY_DIM = QWEN_SSM_K_HEADS * QWEN_SSM_STATE, // 2048
  QWEN_SSM_VAL_DIM = QWEN_SSM_V_HEADS * QWEN_SSM_STATE, // 4096
  QWEN_SSM_CONV_DIM = QWEN_SSM_KEY_DIM * 2 + QWEN_SSM_VAL_DIM, // 8192
  QWEN_EOS_ENDOFTEXT = 248044,
  QWEN_EOS_IM_END = 248046,
};

#define QWEN_RMS_EPS 1e-6f
#define QWEN_ROPE_THETA 10000000.0
#define QWEN_DN_SCALE 0.08838834764831845f // 1 / sqrt(128)
#define QWEN_ATTN_SCALE 0.0625f            // 1 / sqrt(256)

typedef struct {
  Tensor attn_norm;
  Tensor post_attention_norm;
  Tensor ffn_gate;
  Tensor ffn_up;
  Tensor ffn_down;
  // Full-attention tensors (layers 3, 7, 11, 15, 19, 23, 27, 31)
  Tensor attn_q;
  Tensor attn_q_norm;
  Tensor attn_k;
  Tensor attn_k_norm;
  Tensor attn_v;
  Tensor attn_output;
  // Linear-attention (Gated DeltaNet) tensors (remaining 24 layers)
  Tensor attn_qkv;
  Tensor attn_gate;
  Tensor ssm_conv1d;
  Tensor ssm_dt;
  Tensor ssm_a;
  Tensor ssm_beta;
  Tensor ssm_alpha;
  Tensor ssm_norm;
  Tensor ssm_out;
} QwenLayer;

static QwenLayer qwen_layers[QWEN_LAYERS];
static Tensor qwen_embeddings;
static Tensor qwen_output_norm;

// Compact BSS activation scratch (~2.2 MiB total — well under 56 MiB limit).
static float x_buf[QWEN_HIDDEN] __attribute__((aligned(64)));
static float normed_buf[QWEN_HIDDEN] __attribute__((aligned(64)));
static float tmp_buf[QWEN_HIDDEN] __attribute__((aligned(64)));
static float q_full_buf[QWEN_HEADS * QWEN_HEAD_DIM * 2]
    __attribute__((aligned(64)));
static float q_buf[QWEN_HEADS * QWEN_HEAD_DIM] __attribute__((aligned(64)));
static float k_buf[QWEN_KV_DIM] __attribute__((aligned(64)));
static float v_buf[QWEN_KV_DIM] __attribute__((aligned(64)));
static float attn_gate_buf[QWEN_HEADS * QWEN_HEAD_DIM]
    __attribute__((aligned(64)));
static float attended_buf[QWEN_HEADS * QWEN_HEAD_DIM]
    __attribute__((aligned(64)));
static float qkv_buf[QWEN_SSM_CONV_DIM] __attribute__((aligned(64)));
static float qkv_conv_buf[QWEN_SSM_CONV_DIM] __attribute__((aligned(64)));
static float z_buf[QWEN_SSM_VAL_DIM] __attribute__((aligned(64)));
static float dn_out_buf[QWEN_SSM_VAL_DIM] __attribute__((aligned(64)));
static float beta_raw_buf[QWEN_SSM_V_HEADS] __attribute__((aligned(64)));
static float alpha_raw_buf[QWEN_SSM_V_HEADS] __attribute__((aligned(64)));
static float dn_beta_buf[QWEN_SSM_V_HEADS] __attribute__((aligned(64)));
static float dn_gexp_buf[QWEN_SSM_V_HEADS] __attribute__((aligned(64)));
static float ffn_gate_buf[QWEN_FFN] __attribute__((aligned(64)));
static float ffn_up_buf[QWEN_FFN] __attribute__((aligned(64)));
static float rope_inv_freq[QWEN_ROPE_HALF];
static float vocab_logits[QWEN_VOCAB] __attribute__((aligned(64)));

// Dynamic pointers into the high-capacity cache RAM region (>= 64 MiB):
//   [0 .. kv_bytes)                        : 8 full-attn fp16 K/V caches
//   [kv_bytes .. kv_bytes + state_bytes)   : saved DeltaNet checkpoint
//   [kv_bytes + state_bytes .. +2*state)   : live DeltaNet S + conv1d states
//   [.. + attn_scores_bytes)               : attention softmax scores scratch
static uint16_t *kv_keys[QWEN_FULL_LAYERS];
static uint16_t *kv_vals[QWEN_FULL_LAYERS];
static float *dn_state_live;  // [24][32][128][128] = 48 MiB
static float *dn_conv_live;   // [24][3][8192]      = 2.25 MiB
static uint8_t *dn_checkpoint_ptr;
static float *attn_scores_scratch; // [QWEN_HEADS][active_context]
static unsigned qwen_active_context;

#define QWEN_DN_STATE_ELEMS                                                    \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE)
#define QWEN_DN_CONV_ELEMS                                                     \
  ((size_t)QWEN_LIN_LAYERS * (QWEN_SSM_CONV_K - 1) * QWEN_SSM_CONV_DIM)
#define QWEN_DN_STATE_BYTES (QWEN_DN_STATE_ELEMS * sizeof(float))
#define QWEN_DN_CONV_BYTES (QWEN_DN_CONV_ELEMS * sizeof(float))
#define QWEN_CHECKPOINT_BYTES (QWEN_DN_STATE_BYTES + QWEN_DN_CONV_BYTES)

static inline size_t qwen_kv_cache_bytes(unsigned ctx) {
  return (size_t)QWEN_FULL_LAYERS * 2u * (size_t)ctx * QWEN_KV_DIM *
         sizeof(uint16_t);
}

static inline size_t qwen_total_cache_bytes(unsigned ctx) {
  return qwen_kv_cache_bytes(ctx) + QWEN_CHECKPOINT_BYTES * 2u +
         (size_t)QWEN_HEADS * (size_t)ctx * sizeof(float);
}

static inline int qwen_is_full_layer(unsigned l) {
  return ((l + 1u) % QWEN_FULL_INTERVAL) == 0u;
}

static inline int model_end_of_generation(unsigned id) {
  return id == QWEN_EOS_ENDOFTEXT || id == QWEN_EOS_IM_END;
}

static inline unsigned model_vocab_size(void) { return QWEN_VOCAB; }

static void qwen_register_tensor(const char *name, Tensor t) {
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
    name += 4;
    unsigned n = 0;
    while (*name >= '0' && *name <= '9')
      n = n * 10u + (unsigned)(*name++ - '0');
    if (*name++ != '.' || n >= QWEN_LAYERS)
      fail();
    QwenLayer *l = &qwen_layers[n];
    BIND_W("attn_norm", l->attn_norm);
    BIND_W("post_attention_norm", l->post_attention_norm);
    BIND_W("ffn_gate", l->ffn_gate);
    BIND_W("ffn_up", l->ffn_up);
    BIND_W("ffn_down", l->ffn_down);
    BIND_W("attn_q", l->attn_q);
    BIND_W("attn_q_norm", l->attn_q_norm);
    BIND_W("attn_k", l->attn_k);
    BIND_W("attn_k_norm", l->attn_k_norm);
    BIND_W("attn_v", l->attn_v);
    BIND_W("attn_output", l->attn_output);
    BIND_W("attn_qkv", l->attn_qkv);
    BIND_W("attn_gate", l->attn_gate);
    BIND_W("ssm_conv1d", l->ssm_conv1d);
    BIND_EXACT("ssm_dt.bias", l->ssm_dt);
    BIND_EXACT("ssm_a", l->ssm_a);
    BIND_W("ssm_beta", l->ssm_beta);
    BIND_W("ssm_alpha", l->ssm_alpha);
    BIND_W("ssm_norm", l->ssm_norm);
    BIND_W("ssm_out", l->ssm_out);
  } else {
    BIND_W("token_embd", qwen_embeddings);
    BIND_W("output_norm", qwen_output_norm);
  }
#undef BIND_W
#undef BIND_EXACT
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
    (void)gguf_string_pos(&klen);
    uint32_t type = gguf_u32();
    gguf_skip(type);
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
    qwen_register_tensor(name, t);
  }
  weights_base = model_mem + ((gguf_cursor + 31ull) & ~31ull);

  for (unsigned d = 0; d < QWEN_ROPE_HALF; d++) {
    rope_inv_freq[d] =
        power_d(QWEN_ROPE_THETA, -(double)(2u * d) / (double)QWEN_ROPE_DIM);
  }
}

static void qwen_fault_worker(void) {
  for (;;) {
    unsigned i = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (i >= QWEN_LAYERS)
      break;
    const QwenLayer *l = &qwen_layers[i];
    if (qwen_is_full_layer(i)) {
      fault_tensor(l->attn_q);
      fault_tensor(l->attn_k);
      fault_tensor(l->attn_v);
      fault_tensor(l->attn_output);
    } else {
      fault_tensor(l->attn_qkv);
      fault_tensor(l->attn_gate);
      fault_tensor(l->ssm_beta);
      fault_tensor(l->ssm_alpha);
      fault_tensor(l->ssm_out);
    }
    fault_tensor(l->ffn_gate);
    fault_tensor(l->ffn_up);
    fault_tensor(l->ffn_down);
  }
}

static void model_fault_weights(void) {
  fault_tensor(qwen_embeddings);
  run_parallel(qwen_fault_worker);
}

static void model_init_cache(uintptr_t storage_base, size_t storage_capacity,
                             unsigned ctx) {
  size_t need = qwen_total_cache_bytes(ctx);
  if (need > storage_capacity)
    fail();
  qwen_active_context = ctx;
  uintptr_t ptr = storage_base;
  size_t kv_per = (size_t)ctx * QWEN_KV_DIM * sizeof(uint16_t);
  for (unsigned i = 0; i < QWEN_FULL_LAYERS; i++) {
    kv_keys[i] = (uint16_t *)ptr;
    ptr += kv_per;
    kv_vals[i] = (uint16_t *)ptr;
    ptr += kv_per;
  }
  dn_checkpoint_ptr = (uint8_t *)ptr;
  ptr += QWEN_CHECKPOINT_BYTES;
  dn_state_live = (float *)ptr;
  ptr += QWEN_DN_STATE_BYTES;
  dn_conv_live = (float *)ptr;
  ptr += QWEN_DN_CONV_BYTES;
  attn_scores_scratch = (float *)ptr;

  // Zero live DeltaNet recurrent state and conv1d history buffer.
  for (size_t i = 0; i < QWEN_DN_STATE_ELEMS; i++)
    dn_state_live[i] = 0.0f;
  for (size_t i = 0; i < QWEN_DN_CONV_ELEMS; i++)
    dn_conv_live[i] = 0.0f;
}

static void model_checkpoint(int restore) {
  if (restore) {
    copy_checkpoint_bytes(dn_state_live, dn_checkpoint_ptr,
                          QWEN_DN_STATE_BYTES);
    copy_checkpoint_bytes(dn_conv_live, dn_checkpoint_ptr + QWEN_DN_STATE_BYTES,
                          QWEN_DN_CONV_BYTES);
  } else {
    copy_checkpoint_bytes(dn_checkpoint_ptr, dn_state_live,
                          QWEN_DN_STATE_BYTES);
    copy_checkpoint_bytes(dn_checkpoint_ptr + QWEN_DN_STATE_BYTES, dn_conv_live,
                          QWEN_DN_CONV_BYTES);
  }
}

// ---------------------------------------------------------------------------
// Gated DeltaNet parallel head kernel (32 value heads, kh = h % 16)
// ---------------------------------------------------------------------------
static unsigned dn_cur_lin_idx;
static const float *dn_cur_ssm_norm;

static void deltanet_heads_worker(void) {
  unsigned lin = dn_cur_lin_idx;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  const float *q_all = qkv_conv_buf;
  const float *k_all = qkv_conv_buf + QWEN_SSM_KEY_DIM;
  const float *v_all = qkv_conv_buf + QWEN_SSM_KEY_DIM * 2u;
  float *layer_state =
      dn_state_live + (size_t)lin * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;

  for (;;) {
    unsigned h = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (h >= QWEN_SSM_V_HEADS)
      break;
    unsigned kh = h & (QWEN_SSM_K_HEADS - 1u);
    const float *qh = q_all + kh * QWEN_SSM_STATE;
    const float *kh_p = k_all + kh * QWEN_SSM_STATE;
    const float *vh = v_all + h * QWEN_SSM_STATE;
    float *M = layer_state + (size_t)h * QWEN_SSM_STATE * QWEN_SSM_STATE;
    float g_exp = dn_gexp_buf[h];
    float beta = dn_beta_buf[h];
    float out_h[QWEN_SSM_STATE];

    for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
      float *row = M + j * QWEN_SSM_STATE;
      float pred = 0.0f;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
        float s = row[i] * g_exp;
        row[i] = s;
        pred += s * kh_p[i];
      }
      float delta_j = (vh[j] - pred) * beta;
      float out_j = 0.0f;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
        float s = row[i] + delta_j * kh_p[i];
        row[i] = s;
        out_j += s * qh[i];
      }
      out_h[j] = out_j * QWEN_DN_SCALE;
    }

    // Gated RMSNorm: rms_norm(out_h, ssm_norm_w, eps) * silu(z_h)
    rms_norm(out_h, out_h, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
    const float *zh = z_buf + h * QWEN_SSM_STATE;
    float *dst = dn_out_buf + h * QWEN_SSM_STATE;
    for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
      dst[j] = out_h[j] * silu_f(zh[j]);
    }
  }
}

// ---------------------------------------------------------------------------
// Full Gated Grouped-Query Attention parallel head kernel (16 Q / 4 KV heads)
// ---------------------------------------------------------------------------
static unsigned fa_cur_idx;
static unsigned fa_cur_pos;

static void full_attn_heads_worker(void) {
  unsigned fi = fa_cur_idx;
  unsigned len = fa_cur_pos + 1u;
  const uint16_t *k_cache = kv_keys[fi];
  const uint16_t *v_cache = kv_vals[fi];
  for (;;) {
    unsigned h = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (h >= QWEN_HEADS)
      break;
    unsigned kvh = h >> 2; // 16 Q heads / 4 KV heads = 4
    const float *qh = q_buf + h * QWEN_HEAD_DIM;
    float *sc = attn_scores_scratch + (size_t)h * qwen_active_context;
    float max_s = -1e30f;
    for (unsigned t = 0; t < len; t++) {
      const uint16_t *kt = k_cache + (size_t)t * QWEN_KV_DIM + kvh * QWEN_HEAD_DIM;
      float dot = 0.0f;
      for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
        dot += qh[d] * half_value[kt[d]];
      float s = dot * QWEN_ATTN_SCALE;
      sc[t] = s;
      if (s > max_s)
        max_s = s;
    }
    float sum_exp = 0.0f;
    for (unsigned t = 0; t < len; t++) {
      float w = exponential(sc[t] - max_s);
      sc[t] = w;
      sum_exp += w;
    }
    float inv_sum = 1.0f / sum_exp;
    float *out_h = attended_buf + h * QWEN_HEAD_DIM;
    for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
      out_h[d] = 0.0f;
    for (unsigned t = 0; t < len; t++) {
      float w = sc[t] * inv_sum;
      const uint16_t *vt = v_cache + (size_t)t * QWEN_KV_DIM + kvh * QWEN_HEAD_DIM;
      for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
        out_h[d] += w * half_value[vt[d]];
    }
    const float *gh = attn_gate_buf + h * QWEN_HEAD_DIM;
    for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
      out_h[d] *= sigmoid_f(gh[d]);
  }
}

static void apply_partial_rope(float *vec, unsigned n_heads, unsigned pos) {
  float cos_t[QWEN_ROPE_HALF], sin_t[QWEN_ROPE_HALF];
  for (unsigned d = 0; d < QWEN_ROPE_HALF; d++) {
    sincos_f((double)pos * (double)rope_inv_freq[d], &sin_t[d], &cos_t[d]);
  }
  for (unsigned h = 0; h < n_heads; h++) {
    float *vh = vec + h * QWEN_HEAD_DIM;
    for (unsigned d = 0; d < QWEN_ROPE_HALF; d++) {
      float x0 = vh[d];
      float x1 = vh[d + QWEN_ROPE_HALF];
      vh[d] = x0 * cos_t[d] - x1 * sin_t[d];
      vh[d + QWEN_ROPE_HALF] = x0 * sin_t[d] + x1 * cos_t[d];
    }
  }
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  // Token embedding lookup (Q6_K row dequantization).
  dequant_row_q6_k(tensor_row_addr(qwen_embeddings, token), x_buf, QWEN_HIDDEN);

  unsigned lin_idx = 0;
  unsigned full_idx = 0;

  for (unsigned il = 0; il < QWEN_LAYERS; il++) {
    const QwenLayer *l = &qwen_layers[il];
    rms_norm(normed_buf, x_buf, tensor_f32(l->attn_norm), QWEN_HIDDEN,
             QWEN_RMS_EPS);

    if (!qwen_is_full_layer(il)) {
      // --- Linear attention (Gated DeltaNet) ---
      prepare_q8_k(normed_buf, QWEN_HIDDEN);
      matvec_prepared(l->attn_qkv, qkv_buf);
      matvec_prepared(l->attn_gate, z_buf);

      prepare_q8_0(normed_buf, QWEN_HIDDEN);
      matvec_prepared(l->ssm_beta, beta_raw_buf);
      matvec_prepared(l->ssm_alpha, alpha_raw_buf);

      // Causal depthwise conv1d (k = 4) + SiLU.
      const float *cw = tensor_f32(l->ssm_conv1d);
      float *cs = dn_conv_live +
                  (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
      float *cs0 = cs;
      float *cs1 = cs + QWEN_SSM_CONV_DIM;
      float *cs2 = cs + QWEN_SSM_CONV_DIM * 2u;
      for (unsigned ch = 0; ch < QWEN_SSM_CONV_DIM; ch++) {
        float c0 = cw[ch * 4u + 0u];
        float c1 = cw[ch * 4u + 1u];
        float c2 = cw[ch * 4u + 2u];
        float c3 = cw[ch * 4u + 3u];
        float s0 = cs0[ch], s1 = cs1[ch], s2 = cs2[ch], cur = qkv_buf[ch];
        float sum = s0 * c0 + s1 * c1 + s2 * c2 + cur * c3;
        cs0[ch] = s1;
        cs1[ch] = s2;
        cs2[ch] = cur;
        qkv_conv_buf[ch] = silu_f(sum);
      }

      // L2-normalize each 128-dim Q and K head.
      for (unsigned kh = 0; kh < QWEN_SSM_K_HEADS; kh++) {
        l2_norm_inplace(qkv_conv_buf + kh * QWEN_SSM_STATE, QWEN_SSM_STATE,
                        QWEN_RMS_EPS);
        l2_norm_inplace(qkv_conv_buf + QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE,
                        QWEN_SSM_STATE, QWEN_RMS_EPS);
      }

      const float *dt_bias = tensor_f32(l->ssm_dt);
      const float *ssm_a = tensor_f32(l->ssm_a);
      for (unsigned h = 0; h < QWEN_SSM_V_HEADS; h++) {
        dn_beta_buf[h] = sigmoid_f(beta_raw_buf[h]);
        float gate_val = softplus_f(alpha_raw_buf[h] + dt_bias[h]) * ssm_a[h];
        dn_gexp_buf[h] = exponential(gate_val);
      }

      dn_cur_lin_idx = lin_idx;
      dn_cur_ssm_norm = tensor_f32(l->ssm_norm);
      run_parallel(deltanet_heads_worker);

      matvec(l->ssm_out, dn_out_buf, tmp_buf);
      lin_idx++;
    } else {
      // --- Full Gated Grouped-Query Attention ---
      prepare_q8_k(normed_buf, QWEN_HIDDEN);
      matvec_prepared(l->attn_q, q_full_buf);
      matvec_prepared(l->attn_k, k_buf);
      matvec_prepared(l->attn_v, v_buf);

      const float *qn = tensor_f32(l->attn_q_norm);
      for (unsigned h = 0; h < QWEN_HEADS; h++) {
        const float *src_q = q_full_buf + h * (QWEN_HEAD_DIM * 2u);
        const float *src_g = src_q + QWEN_HEAD_DIM;
        rms_norm(q_buf + h * QWEN_HEAD_DIM, src_q, qn, QWEN_HEAD_DIM,
                 QWEN_RMS_EPS);
        float *dst_g = attn_gate_buf + h * QWEN_HEAD_DIM;
        for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
          dst_g[d] = src_g[d];
      }
      const float *kn = tensor_f32(l->attn_k_norm);
      for (unsigned h = 0; h < QWEN_KV_HEADS; h++) {
        float *kh_p = k_buf + h * QWEN_HEAD_DIM;
        rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
      }

      apply_partial_rope(q_buf, QWEN_HEADS, pos);
      apply_partial_rope(k_buf, QWEN_KV_HEADS, pos);

      // Append K, V to fp16 cache.
      uint16_t *k_dst = kv_keys[full_idx] + (size_t)pos * QWEN_KV_DIM;
      uint16_t *v_dst = kv_vals[full_idx] + (size_t)pos * QWEN_KV_DIM;
      for (unsigned i = 0; i < QWEN_KV_DIM; i++) {
        k_dst[i] = float_half(k_buf[i]);
        v_dst[i] = float_half(v_buf[i]);
      }

      fa_cur_idx = full_idx;
      fa_cur_pos = pos;
      run_parallel(full_attn_heads_worker);

      matvec(l->attn_output, attended_buf, tmp_buf);
      full_idx++;
    }

    for (unsigned i = 0; i < QWEN_HIDDEN; i++)
      x_buf[i] += tmp_buf[i];

    // --- SwiGLU Feed-Forward Network ---
    rms_norm(normed_buf, x_buf, tensor_f32(l->post_attention_norm), QWEN_HIDDEN,
             QWEN_RMS_EPS);
    prepare_q8_k(normed_buf, QWEN_HIDDEN);
    matvec_prepared(l->ffn_gate, ffn_gate_buf);
    matvec_prepared(l->ffn_up, ffn_up_buf);
    for (unsigned i = 0; i < QWEN_FFN; i++)
      ffn_gate_buf[i] = silu_f(ffn_gate_buf[i]) * ffn_up_buf[i];
    matvec(l->ffn_down, ffn_gate_buf, tmp_buf);
    for (unsigned i = 0; i < QWEN_HIDDEN; i++)
      x_buf[i] += tmp_buf[i];
  }

  if (compute_logits) {
    rms_norm(normed_buf, x_buf, tensor_f32(qwen_output_norm), QWEN_HIDDEN,
             QWEN_RMS_EPS);
    matvec(qwen_embeddings, normed_buf, vocab_logits);
  }
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#endif
