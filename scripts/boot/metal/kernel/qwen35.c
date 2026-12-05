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

// Compact BSS activation scratch (~6.8 MiB total — well under 56 MiB limit).
// Single-token decode aliases batch slot [0] so zero duplicate memory is used.
static float x_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN]
    __attribute__((aligned(64)));
static float normed_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN]
    __attribute__((aligned(64)));
static float tmp_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN]
    __attribute__((aligned(64)));

static union {
  float qkv[AIAH_PREFILL_BATCH][QWEN_SSM_CONV_DIM];
  float q_full[AIAH_PREFILL_BATCH][QWEN_HEADS * QWEN_HEAD_DIM * 2];
  float ffn_gate[AIAH_PREFILL_BATCH][QWEN_FFN];
} qwen_scratch_a __attribute__((aligned(64)));

static union {
  struct {
    float z[AIAH_PREFILL_BATCH][QWEN_SSM_VAL_DIM];
    float dn_out[AIAH_PREFILL_BATCH][QWEN_SSM_VAL_DIM];
  } lin;
  struct {
    float q[AIAH_PREFILL_BATCH][QWEN_HEADS * QWEN_HEAD_DIM];
    float gate[AIAH_PREFILL_BATCH][QWEN_HEADS * QWEN_HEAD_DIM];
  } full;
} qwen_scratch_b __attribute__((aligned(64)));

static union {
  float qkv_conv[AIAH_PREFILL_BATCH][QWEN_SSM_CONV_DIM];
  struct {
    float k[AIAH_PREFILL_BATCH][QWEN_KV_DIM];
    float v[AIAH_PREFILL_BATCH][QWEN_KV_DIM];
    float attended[AIAH_PREFILL_BATCH][QWEN_HEADS * QWEN_HEAD_DIM];
  } full;
} qwen_scratch_c __attribute__((aligned(64)));

static float beta_raw_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float alpha_raw_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float dn_beta_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float dn_gexp_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float rope_inv_freq[QWEN_ROPE_HALF];
static float vocab_logits[QWEN_VOCAB] __attribute__((aligned(64)));

#define x_buf (x_batch[0])
#define normed_buf (normed_batch[0])
#define tmp_buf (tmp_batch[0])
#define qkv_buf (qwen_scratch_a.qkv[0])
#define q_full_buf (qwen_scratch_a.q_full[0])
#define ffn_gate_buf (qwen_scratch_a.ffn_gate[0])
#define z_buf (qwen_scratch_b.lin.z[0])
#define dn_out_buf (qwen_scratch_b.lin.dn_out[0])
#define q_buf (qwen_scratch_b.full.q[0])
#define attn_gate_buf (qwen_scratch_b.full.gate[0])
#define qkv_conv_buf (qwen_scratch_c.qkv_conv[0])
#define k_buf (qwen_scratch_c.full.k[0])
#define v_buf (qwen_scratch_c.full.v[0])
#define attended_buf (qwen_scratch_c.full.attended[0])
#define beta_raw_buf (beta_raw_batch[0])
#define alpha_raw_buf (alpha_raw_batch[0])
#define dn_beta_buf (dn_beta_batch[0])
#define dn_gexp_buf (dn_gexp_batch[0])

// Dynamic pointers into the high-capacity cache RAM region (>= 64 MiB):
//   [0 .. kv_bytes)                        : 8 full-attn fp16 K/V caches
//   [kv_bytes .. kv_bytes + state_bytes)   : saved DeltaNet checkpoint
//   [kv_bytes + state_bytes .. +2*state)   : live DeltaNet S + conv1d states
//   [.. + attn_scores_bytes)               : attention softmax scores scratch
//   [.. + spec_bytes)                      : speculative verify DeltaNet rollback
enum {
  QWEN_SPEC_MAX_BATCH = 13,
  QWEN_SPEC_ROLLBACK_SLOTS = 12,
  QWEN_RAM_CACHE_SLOTS = 3,
  QWEN_RAM_CACHE_MAX_TOKENS = 1024
};
static uint16_t *kv_keys[QWEN_FULL_LAYERS];
static uint16_t *kv_vals[QWEN_FULL_LAYERS];
static float *dn_state_live;  // [24][32][128][128] = 48 MiB
static float *dn_conv_live;   // [24][3][8192]      = 2.25 MiB
static uint8_t *dn_checkpoint_ptr;
static float *attn_scores_scratch; // [QWEN_HEADS][active_context]
static float *dn_spec_state;       // [24][32][128][128] = 48 MiB
static float *dn_spec_conv;        // [24][3][8192]      = 2.25 MiB
static float *spec_qkv_raw;        // [24][12][8192]     = 9.0 MiB
static float *spec_qkv_conv;       // [24][12][8192]     = 9.0 MiB
static uint8_t *ram_slot_kv[QWEN_RAM_CACHE_SLOTS];
static uint8_t *ram_slot_dn[QWEN_RAM_CACHE_SLOTS];
static int qwen_ram_cache_ready;
static float spec_beta_save[QWEN_LIN_LAYERS][QWEN_SPEC_ROLLBACK_SLOTS]
                           [QWEN_SSM_V_HEADS];
static float spec_gexp_save[QWEN_LIN_LAYERS][QWEN_SPEC_ROLLBACK_SLOTS]
                           [QWEN_SSM_V_HEADS];
static int qwen_spec_record;
static unsigned qwen_active_context;

#define QWEN_DN_STATE_ELEMS                                                    \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE)
#define QWEN_DN_CONV_ELEMS                                                     \
  ((size_t)QWEN_LIN_LAYERS * (QWEN_SSM_CONV_K - 1) * QWEN_SSM_CONV_DIM)
#define QWEN_DN_STATE_BYTES (QWEN_DN_STATE_ELEMS * sizeof(float))
#define QWEN_DN_CONV_BYTES (QWEN_DN_CONV_ELEMS * sizeof(float))
#define QWEN_CHECKPOINT_BYTES (QWEN_DN_STATE_BYTES + QWEN_DN_CONV_BYTES)
#define QWEN_SPEC_QKV_BYTES                                                    \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM *    \
   sizeof(float))
#define QWEN_RAM_SLOT_KV_STRIDE                                                \
  ((size_t)QWEN_RAM_CACHE_MAX_TOKENS * QWEN_KV_DIM * sizeof(uint16_t))
#define QWEN_RAM_SLOT_KV_BYTES                                                 \
  ((size_t)QWEN_FULL_LAYERS * 2u * QWEN_RAM_SLOT_KV_STRIDE)
#define QWEN_RAM_SLOT_BYTES (QWEN_RAM_SLOT_KV_BYTES + QWEN_CHECKPOINT_BYTES)

static inline size_t qwen_kv_cache_bytes(unsigned ctx) {
  return (size_t)QWEN_FULL_LAYERS * 2u * (size_t)ctx * QWEN_KV_DIM *
         sizeof(uint16_t);
}

static inline size_t qwen_total_cache_bytes(unsigned ctx) {
  return qwen_kv_cache_bytes(ctx) + QWEN_CHECKPOINT_BYTES * 3u +
         (size_t)QWEN_HEADS * (size_t)ctx * sizeof(float) +
         QWEN_SPEC_QKV_BYTES * 2u;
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
  ptr += (size_t)QWEN_HEADS * (size_t)ctx * sizeof(float);
  dn_spec_state = (float *)ptr;
  ptr += QWEN_DN_STATE_BYTES;
  dn_spec_conv = (float *)ptr;
  ptr += QWEN_DN_CONV_BYTES;
  spec_qkv_raw = (float *)ptr;
  ptr += QWEN_SPEC_QKV_BYTES;
  spec_qkv_conv = (float *)ptr;
  ptr += QWEN_SPEC_QKV_BYTES;

  // Optional 3 extra in-RAM prefix cache slots (demand-paged: zero memory fault
  // unless actually used by a warm guest). Never cleared across requests.
  if (need + (size_t)QWEN_RAM_CACHE_SLOTS * QWEN_RAM_SLOT_BYTES <=
      storage_capacity) {
    for (unsigned s = 0; s < QWEN_RAM_CACHE_SLOTS; s++) {
      ram_slot_kv[s] = (uint8_t *)ptr;
      ptr += QWEN_RAM_SLOT_KV_BYTES;
      ram_slot_dn[s] = (uint8_t *)ptr;
      ptr += QWEN_CHECKPOINT_BYTES;
    }
    qwen_ram_cache_ready = 1;
  } else {
    qwen_ram_cache_ready = 0;
  }

  // Zero live DeltaNet recurrent state and conv1d history buffer (parallel AVX-512).
  zero_checkpoint_bytes(dn_state_live, QWEN_DN_STATE_BYTES);
  zero_checkpoint_bytes(dn_conv_live, QWEN_DN_CONV_BYTES);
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

static void model_checkpoint_slot(int restore, unsigned slot, unsigned tokens) {
  if (slot == 0u) {
    model_checkpoint(restore);
    return;
  }
  if (!qwen_ram_cache_ready || slot > QWEN_RAM_CACHE_SLOTS || !tokens ||
      tokens > QWEN_RAM_CACHE_MAX_TOKENS || tokens > qwen_active_context) {
    fail();
  }
  unsigned idx = slot - 1u;
  size_t kv_slice = (size_t)tokens * QWEN_KV_DIM * sizeof(uint16_t);
  uint8_t *slot_kv = ram_slot_kv[idx];
  uint8_t *slot_dn = ram_slot_dn[idx];
  for (unsigned i = 0; i < QWEN_FULL_LAYERS; i++) {
    uint8_t *sk = slot_kv + (size_t)(2u * i + 0u) * QWEN_RAM_SLOT_KV_STRIDE;
    uint8_t *sv = slot_kv + (size_t)(2u * i + 1u) * QWEN_RAM_SLOT_KV_STRIDE;
    if (restore) {
      copy_checkpoint_bytes(kv_keys[i], sk, kv_slice);
      copy_checkpoint_bytes(kv_vals[i], sv, kv_slice);
    } else {
      copy_checkpoint_bytes(sk, kv_keys[i], kv_slice);
      copy_checkpoint_bytes(sv, kv_vals[i], kv_slice);
    }
  }
  if (restore) {
    copy_checkpoint_bytes(dn_state_live, slot_dn, QWEN_DN_STATE_BYTES);
    copy_checkpoint_bytes(dn_conv_live, slot_dn + QWEN_DN_STATE_BYTES,
                          QWEN_DN_CONV_BYTES);
  } else {
    copy_checkpoint_bytes(slot_dn, dn_state_live, QWEN_DN_STATE_BYTES);
    copy_checkpoint_bytes(slot_dn + QWEN_DN_STATE_BYTES, dn_conv_live,
                          QWEN_DN_CONV_BYTES);
  }
}

// ---------------------------------------------------------------------------
// Gated DeltaNet single-head recurrence (register-resident 128x128 state step)
// ---------------------------------------------------------------------------
static void deltanet_step_head_scalar(float *M, const float *qh,
                                      const float *kh_p, const float *vh,
                                      float g_exp, float beta, float *out_h) {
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
}

#ifndef AIAH_HOST_TEST
__attribute__((always_inline, target("avx2"))) static inline float
hsum8_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

__attribute__((target("avx2"))) static void
deltanet_step_head_avx2(float *M, const float *qh, const float *kh_p,
                        const float *vh, float g_exp, float beta,
                        float *out_h) {
  const __m256 vg = _mm256_set1_ps(g_exp);
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    float *row = M + j * QWEN_SSM_STATE;
    __m256 pred_v = _mm256_setzero_ps();
    for (unsigned i = 0; i < QWEN_SSM_STATE; i += 8) {
      __m256 s = _mm256_mul_ps(_mm256_loadu_ps(row + i), vg);
      _mm256_storeu_ps(row + i, s);
      pred_v = _mm256_add_ps(
          pred_v, _mm256_mul_ps(s, _mm256_loadu_ps(kh_p + i)));
    }
    float delta_j = (vh[j] - hsum8_ps(pred_v)) * beta;
    __m256 vd = _mm256_set1_ps(delta_j);
    __m256 out_v = _mm256_setzero_ps();
    for (unsigned i = 0; i < QWEN_SSM_STATE; i += 8) {
      __m256 s = _mm256_add_ps(
          _mm256_loadu_ps(row + i),
          _mm256_mul_ps(vd, _mm256_loadu_ps(kh_p + i)));
      _mm256_storeu_ps(row + i, s);
      out_v =
          _mm256_add_ps(out_v, _mm256_mul_ps(s, _mm256_loadu_ps(qh + i)));
    }
    out_h[j] = hsum8_ps(out_v) * QWEN_DN_SCALE;
  }
}

__attribute__((target("avx512f,fma"))) static void
deltanet_step_head_avx512(float *M, const float *qh, const float *kh_p,
                          const float *vh, float g_exp, float beta,
                          float *out_h) {
  // Keep full 128-float K and Q vectors in 16 ZMM registers across all 128
  // rows, and each 128-float state row in 8 ZMM registers (1 load + 1 store).
  const __m512 vg = _mm512_set1_ps(g_exp);
  const __m512 k0 = _mm512_loadu_ps(kh_p + 0);
  const __m512 k1 = _mm512_loadu_ps(kh_p + 16);
  const __m512 k2 = _mm512_loadu_ps(kh_p + 32);
  const __m512 k3 = _mm512_loadu_ps(kh_p + 48);
  const __m512 k4 = _mm512_loadu_ps(kh_p + 64);
  const __m512 k5 = _mm512_loadu_ps(kh_p + 80);
  const __m512 k6 = _mm512_loadu_ps(kh_p + 96);
  const __m512 k7 = _mm512_loadu_ps(kh_p + 112);

  const __m512 q0 = _mm512_loadu_ps(qh + 0);
  const __m512 q1 = _mm512_loadu_ps(qh + 16);
  const __m512 q2 = _mm512_loadu_ps(qh + 32);
  const __m512 q3 = _mm512_loadu_ps(qh + 48);
  const __m512 q4 = _mm512_loadu_ps(qh + 64);
  const __m512 q5 = _mm512_loadu_ps(qh + 80);
  const __m512 q6 = _mm512_loadu_ps(qh + 96);
  const __m512 q7 = _mm512_loadu_ps(qh + 112);

  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    float *row = M + j * QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf = M + (j + 2u) * QWEN_SSM_STATE;
      __builtin_prefetch(pf + 0, 1, 2);
      __builtin_prefetch(pf + 32, 1, 2);
      __builtin_prefetch(pf + 64, 1, 2);
      __builtin_prefetch(pf + 96, 1, 2);
    }
    __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(row + 0), vg);
    __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(row + 16), vg);
    __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(row + 32), vg);
    __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(row + 48), vg);
    __m512 r4 = _mm512_mul_ps(_mm512_loadu_ps(row + 64), vg);
    __m512 r5 = _mm512_mul_ps(_mm512_loadu_ps(row + 80), vg);
    __m512 r6 = _mm512_mul_ps(_mm512_loadu_ps(row + 96), vg);
    __m512 r7 = _mm512_mul_ps(_mm512_loadu_ps(row + 112), vg);

    __m512 p0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
    __m512 p1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
    __m512 p2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
    __m512 p3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
    float pred = _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)));

    __m512 vd = _mm512_set1_ps((vh[j] - pred) * beta);
    r0 = _mm512_fmadd_ps(vd, k0, r0);
    r1 = _mm512_fmadd_ps(vd, k1, r1);
    r2 = _mm512_fmadd_ps(vd, k2, r2);
    r3 = _mm512_fmadd_ps(vd, k3, r3);
    r4 = _mm512_fmadd_ps(vd, k4, r4);
    r5 = _mm512_fmadd_ps(vd, k5, r5);
    r6 = _mm512_fmadd_ps(vd, k6, r6);
    r7 = _mm512_fmadd_ps(vd, k7, r7);

    _mm512_storeu_ps(row + 0, r0);
    _mm512_storeu_ps(row + 16, r1);
    _mm512_storeu_ps(row + 32, r2);
    _mm512_storeu_ps(row + 48, r3);
    _mm512_storeu_ps(row + 64, r4);
    _mm512_storeu_ps(row + 80, r5);
    _mm512_storeu_ps(row + 96, r6);
    _mm512_storeu_ps(row + 112, r7);

    __m512 o0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));
    __m512 o1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));
    __m512 o2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));
    __m512 o3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));
    float out_j = _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(o0, o1), _mm512_add_ps(o2, o3)));
    out_h[j] = out_j * QWEN_DN_SCALE;
  }
}

// Paired single-token DeltaNet step: loads shared Q[kh] and K[kh] ONCE into 16
// ZMMs and steps both value heads h0=kh and h1=kh+16 (2x fewer Q/K loads).
__attribute__((target("avx512f,fma"))) static void
deltanet_step_head_pair_avx512(float *M0, float *M1, const float *qh,
                               const float *kh_p, const float *vh0,
                               const float *vh1, float g0, float b0, float g1,
                               float b1, float *out0, float *out1) {
  const __m512 k0 = _mm512_loadu_ps(kh_p + 0);
  const __m512 k1 = _mm512_loadu_ps(kh_p + 16);
  const __m512 k2 = _mm512_loadu_ps(kh_p + 32);
  const __m512 k3 = _mm512_loadu_ps(kh_p + 48);
  const __m512 k4 = _mm512_loadu_ps(kh_p + 64);
  const __m512 k5 = _mm512_loadu_ps(kh_p + 80);
  const __m512 k6 = _mm512_loadu_ps(kh_p + 96);
  const __m512 k7 = _mm512_loadu_ps(kh_p + 112);

  const __m512 q0 = _mm512_loadu_ps(qh + 0);
  const __m512 q1 = _mm512_loadu_ps(qh + 16);
  const __m512 q2 = _mm512_loadu_ps(qh + 32);
  const __m512 q3 = _mm512_loadu_ps(qh + 48);
  const __m512 q4 = _mm512_loadu_ps(qh + 64);
  const __m512 q5 = _mm512_loadu_ps(qh + 80);
  const __m512 q6 = _mm512_loadu_ps(qh + 96);
  const __m512 q7 = _mm512_loadu_ps(qh + 112);

#define DN_STEP_MATRIX(M_ptr, vh_ptr, g_val, b_val, out_ptr)                   \
  do {                                                                         \
    const __m512 vg_ = _mm512_set1_ps((g_val));                                \
    for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {                            \
      float *row = (M_ptr) + j * QWEN_SSM_STATE;                               \
      if (j + 2u < QWEN_SSM_STATE) {                                           \
        const float *pf = (M_ptr) + (j + 2u) * QWEN_SSM_STATE;                 \
        __builtin_prefetch(pf + 0, 1, 2);                                      \
        __builtin_prefetch(pf + 32, 1, 2);                                     \
        __builtin_prefetch(pf + 64, 1, 2);                                     \
        __builtin_prefetch(pf + 96, 1, 2);                                     \
      }                                                                        \
      __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(row + 0), vg_);                \
      __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(row + 16), vg_);               \
      __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(row + 32), vg_);               \
      __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(row + 48), vg_);               \
      __m512 r4 = _mm512_mul_ps(_mm512_loadu_ps(row + 64), vg_);               \
      __m512 r5 = _mm512_mul_ps(_mm512_loadu_ps(row + 80), vg_);               \
      __m512 r6 = _mm512_mul_ps(_mm512_loadu_ps(row + 96), vg_);               \
      __m512 r7 = _mm512_mul_ps(_mm512_loadu_ps(row + 112), vg_);              \
      __m512 p0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));              \
      __m512 p1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));              \
      __m512 p2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));              \
      __m512 p3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));              \
      float pred = _mm512_reduce_add_ps(                                       \
          _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)));        \
      __m512 vd = _mm512_set1_ps(((vh_ptr)[j] - pred) * (b_val));              \
      r0 = _mm512_fmadd_ps(vd, k0, r0);                                        \
      r1 = _mm512_fmadd_ps(vd, k1, r1);                                        \
      r2 = _mm512_fmadd_ps(vd, k2, r2);                                        \
      r3 = _mm512_fmadd_ps(vd, k3, r3);                                        \
      r4 = _mm512_fmadd_ps(vd, k4, r4);                                        \
      r5 = _mm512_fmadd_ps(vd, k5, r5);                                        \
      r6 = _mm512_fmadd_ps(vd, k6, r6);                                        \
      r7 = _mm512_fmadd_ps(vd, k7, r7);                                        \
      _mm512_storeu_ps(row + 0, r0);                                           \
      _mm512_storeu_ps(row + 16, r1);                                          \
      _mm512_storeu_ps(row + 32, r2);                                          \
      _mm512_storeu_ps(row + 48, r3);                                          \
      _mm512_storeu_ps(row + 64, r4);                                          \
      _mm512_storeu_ps(row + 80, r5);                                          \
      _mm512_storeu_ps(row + 96, r6);                                          \
      _mm512_storeu_ps(row + 112, r7);                                         \
      __m512 o0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));              \
      __m512 o1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));              \
      __m512 o2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));              \
      __m512 o3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));              \
      float out_j = _mm512_reduce_add_ps(                                      \
          _mm512_add_ps(_mm512_add_ps(o0, o1), _mm512_add_ps(o2, o3)));        \
      (out_ptr)[j] = out_j * QWEN_DN_SCALE;                                    \
    }                                                                          \
  } while (0)
  DN_STEP_MATRIX(M0, vh0, g0, b0, out0);
  DN_STEP_MATRIX(M1, vh1, g1, b1, out1);
#undef DN_STEP_MATRIX
}

// Row-outer, token-inner state-only DeltaNet replay for speculative rollback:
// Loads each 128-float state row ONCE, steps all accept_steps tokens in ZMM
// registers without computing q*M (~40% fewer FP ops + accept_steps x less
// DRAM traffic), and stores the row ONCE. Bit-exact with deltanet_step_head.
__attribute__((target("avx512f,fma"))) static void
deltanet_replay_head_batch_avx512(float *M, const float *layer_conv,
                                  unsigned lin, unsigned h, unsigned kh,
                                  unsigned steps) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    float *row = M + j * QWEN_SSM_STATE;
    __m512 r0 = _mm512_loadu_ps(row + 0);
    __m512 r1 = _mm512_loadu_ps(row + 16);
    __m512 r2 = _mm512_loadu_ps(row + 32);
    __m512 r3 = _mm512_loadu_ps(row + 48);
    __m512 r4 = _mm512_loadu_ps(row + 64);
    __m512 r5 = _mm512_loadu_ps(row + 80);
    __m512 r6 = _mm512_loadu_ps(row + 96);
    __m512 r7 = _mm512_loadu_ps(row + 112);

    for (unsigned b = 0; b < steps; b++) {
      const float *q_all = layer_conv + (size_t)b * QWEN_SSM_CONV_DIM;
      const float *kh_p = q_all + QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
      float v_j = q_all[QWEN_SSM_KEY_DIM * 2u + h * QWEN_SSM_STATE + j];
      __m512 vg = _mm512_set1_ps(spec_gexp_save[lin][b][h]);
      __m512 k0 = _mm512_loadu_ps(kh_p + 0);
      __m512 k1 = _mm512_loadu_ps(kh_p + 16);
      __m512 k2 = _mm512_loadu_ps(kh_p + 32);
      __m512 k3 = _mm512_loadu_ps(kh_p + 48);
      __m512 k4 = _mm512_loadu_ps(kh_p + 64);
      __m512 k5 = _mm512_loadu_ps(kh_p + 80);
      __m512 k6 = _mm512_loadu_ps(kh_p + 96);
      __m512 k7 = _mm512_loadu_ps(kh_p + 112);

      r0 = _mm512_mul_ps(r0, vg);
      r1 = _mm512_mul_ps(r1, vg);
      r2 = _mm512_mul_ps(r2, vg);
      r3 = _mm512_mul_ps(r3, vg);
      r4 = _mm512_mul_ps(r4, vg);
      r5 = _mm512_mul_ps(r5, vg);
      r6 = _mm512_mul_ps(r6, vg);
      r7 = _mm512_mul_ps(r7, vg);

      __m512 p0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
      __m512 p1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
      __m512 p2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
      __m512 p3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
      float pred = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)));

      __m512 vd = _mm512_set1_ps((v_j - pred) * spec_beta_save[lin][b][h]);
      r0 = _mm512_fmadd_ps(vd, k0, r0);
      r1 = _mm512_fmadd_ps(vd, k1, r1);
      r2 = _mm512_fmadd_ps(vd, k2, r2);
      r3 = _mm512_fmadd_ps(vd, k3, r3);
      r4 = _mm512_fmadd_ps(vd, k4, r4);
      r5 = _mm512_fmadd_ps(vd, k5, r5);
      r6 = _mm512_fmadd_ps(vd, k6, r6);
      r7 = _mm512_fmadd_ps(vd, k7, r7);
    }
    _mm512_storeu_ps(row + 0, r0);
    _mm512_storeu_ps(row + 16, r1);
    _mm512_storeu_ps(row + 32, r2);
    _mm512_storeu_ps(row + 48, r3);
    _mm512_storeu_ps(row + 64, r4);
    _mm512_storeu_ps(row + 80, r5);
    _mm512_storeu_ps(row + 96, r6);
    _mm512_storeu_ps(row + 112, r7);
  }
}
#endif

static inline void deltanet_step_head(float *M, const float *qh,
                                      const float *kh_p, const float *vh,
                                      float g_exp, float beta, float *out_h) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    deltanet_step_head_avx512(M, qh, kh_p, vh, g_exp, beta, out_h);
    return;
  }
  if (use_avx2) {
    deltanet_step_head_avx2(M, qh, kh_p, vh, g_exp, beta, out_h);
    return;
  }
#endif
  deltanet_step_head_scalar(M, qh, kh_p, vh, g_exp, beta, out_h);
}

#if AIAH_ENABLE_BATCH_PREFILL
// Row-outer, token-inner batched DeltaNet: loads each 128-float state row ONCE,
// steps all batch_n tokens in registers/L1d, and writes the row back ONCE.
// Bit-exact with sequential per-token deltanet_step_head().
static void deltanet_step_head_batch_scalar(const float *M_src, float *M_dst,
                                            unsigned h, unsigned kh,
                                            unsigned batch_n) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    if (drow != srow) {
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
        drow[i] = srow[i];
    }
    for (unsigned b = 0; b < batch_n; b++) {
      const float *q_all = qwen_scratch_c.qkv_conv[b];
      const float *qh = q_all + kh * QWEN_SSM_STATE;
      const float *kh_p = q_all + QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
      float v_j = q_all[QWEN_SSM_KEY_DIM * 2u + h * QWEN_SSM_STATE + j];
      float g_exp = dn_gexp_batch[b][h];
      float beta = dn_beta_batch[b][h];
      float pred = 0.0f;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
        float s = drow[i] * g_exp;
        drow[i] = s;
        pred += s * kh_p[i];
      }
      float delta_j = (v_j - pred) * beta;
      float out_j = 0.0f;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
        float s = drow[i] + delta_j * kh_p[i];
        drow[i] = s;
        out_j += s * qh[i];
      }
      qwen_scratch_b.lin.dn_out[b][h * QWEN_SSM_STATE + j] =
          out_j * QWEN_DN_SCALE;
    }
  }
}

#ifndef AIAH_HOST_TEST
__attribute__((target("avx2"))) static void
deltanet_step_head_batch_avx2(const float *M_src, float *M_dst, unsigned h,
                              unsigned kh, unsigned batch_n) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    if (drow != srow) {
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 8)
        _mm256_storeu_ps(drow + i, _mm256_loadu_ps(srow + i));
    }
    for (unsigned b = 0; b < batch_n; b++) {
      const float *q_all = qwen_scratch_c.qkv_conv[b];
      const float *qh = q_all + kh * QWEN_SSM_STATE;
      const float *kh_p = q_all + QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
      float v_j = q_all[QWEN_SSM_KEY_DIM * 2u + h * QWEN_SSM_STATE + j];
      __m256 vg = _mm256_set1_ps(dn_gexp_batch[b][h]);
      __m256 pred_v = _mm256_setzero_ps();
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 8) {
        __m256 s = _mm256_mul_ps(_mm256_loadu_ps(drow + i), vg);
        _mm256_storeu_ps(drow + i, s);
        pred_v = _mm256_add_ps(
            pred_v, _mm256_mul_ps(s, _mm256_loadu_ps(kh_p + i)));
      }
      float delta_j = (v_j - hsum8_ps(pred_v)) * dn_beta_batch[b][h];
      __m256 vd = _mm256_set1_ps(delta_j);
      __m256 out_v = _mm256_setzero_ps();
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 8) {
        __m256 s = _mm256_add_ps(
            _mm256_loadu_ps(drow + i),
            _mm256_mul_ps(vd, _mm256_loadu_ps(kh_p + i)));
        _mm256_storeu_ps(drow + i, s);
        out_v =
            _mm256_add_ps(out_v, _mm256_mul_ps(s, _mm256_loadu_ps(qh + i)));
      }
      qwen_scratch_b.lin.dn_out[b][h * QWEN_SSM_STATE + j] =
          hsum8_ps(out_v) * QWEN_DN_SCALE;
    }
  }
}

__attribute__((target("avx512f,fma"))) static void
deltanet_step_head_batch_avx512(const float *M_src, float *M_dst, unsigned h,
                                unsigned kh, unsigned batch_n) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    __m512 r0 = _mm512_loadu_ps(srow + 0);
    __m512 r1 = _mm512_loadu_ps(srow + 16);
    __m512 r2 = _mm512_loadu_ps(srow + 32);
    __m512 r3 = _mm512_loadu_ps(srow + 48);
    __m512 r4 = _mm512_loadu_ps(srow + 64);
    __m512 r5 = _mm512_loadu_ps(srow + 80);
    __m512 r6 = _mm512_loadu_ps(srow + 96);
    __m512 r7 = _mm512_loadu_ps(srow + 112);

    for (unsigned b = 0; b < batch_n; b++) {
      const float *q_all = qwen_scratch_c.qkv_conv[b];
      const float *qh = q_all + kh * QWEN_SSM_STATE;
      const float *kh_p = q_all + QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
      float v_j = q_all[QWEN_SSM_KEY_DIM * 2u + h * QWEN_SSM_STATE + j];
      __m512 vg = _mm512_set1_ps(dn_gexp_batch[b][h]);

      r0 = _mm512_mul_ps(r0, vg);
      r1 = _mm512_mul_ps(r1, vg);
      r2 = _mm512_mul_ps(r2, vg);
      r3 = _mm512_mul_ps(r3, vg);
      r4 = _mm512_mul_ps(r4, vg);
      r5 = _mm512_mul_ps(r5, vg);
      r6 = _mm512_mul_ps(r6, vg);
      r7 = _mm512_mul_ps(r7, vg);

      __m512 k0 = _mm512_loadu_ps(kh_p + 0);
      __m512 k1 = _mm512_loadu_ps(kh_p + 16);
      __m512 k2 = _mm512_loadu_ps(kh_p + 32);
      __m512 k3 = _mm512_loadu_ps(kh_p + 48);
      __m512 k4 = _mm512_loadu_ps(kh_p + 64);
      __m512 k5 = _mm512_loadu_ps(kh_p + 80);
      __m512 k6 = _mm512_loadu_ps(kh_p + 96);
      __m512 k7 = _mm512_loadu_ps(kh_p + 112);

      __m512 p0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
      __m512 p1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
      __m512 p2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
      __m512 p3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
      float pred = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)));

      __m512 vd = _mm512_set1_ps((v_j - pred) * dn_beta_batch[b][h]);
      r0 = _mm512_fmadd_ps(vd, k0, r0);
      r1 = _mm512_fmadd_ps(vd, k1, r1);
      r2 = _mm512_fmadd_ps(vd, k2, r2);
      r3 = _mm512_fmadd_ps(vd, k3, r3);
      r4 = _mm512_fmadd_ps(vd, k4, r4);
      r5 = _mm512_fmadd_ps(vd, k5, r5);
      r6 = _mm512_fmadd_ps(vd, k6, r6);
      r7 = _mm512_fmadd_ps(vd, k7, r7);

      __m512 o0 = _mm512_fmadd_ps(r1, _mm512_loadu_ps(qh + 16),
                                  _mm512_mul_ps(r0, _mm512_loadu_ps(qh + 0)));
      __m512 o1 = _mm512_fmadd_ps(r3, _mm512_loadu_ps(qh + 48),
                                  _mm512_mul_ps(r2, _mm512_loadu_ps(qh + 32)));
      __m512 o2 = _mm512_fmadd_ps(r5, _mm512_loadu_ps(qh + 80),
                                  _mm512_mul_ps(r4, _mm512_loadu_ps(qh + 64)));
      __m512 o3 = _mm512_fmadd_ps(r7, _mm512_loadu_ps(qh + 112),
                                  _mm512_mul_ps(r6, _mm512_loadu_ps(qh + 96)));
      float out_j = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(o0, o1), _mm512_add_ps(o2, o3)));
      qwen_scratch_b.lin.dn_out[b][h * QWEN_SSM_STATE + j] =
          out_j * QWEN_DN_SCALE;
    }

    _mm512_storeu_ps(drow + 0, r0);
    _mm512_storeu_ps(drow + 16, r1);
    _mm512_storeu_ps(drow + 32, r2);
    _mm512_storeu_ps(drow + 48, r3);
    _mm512_storeu_ps(drow + 64, r4);
    _mm512_storeu_ps(drow + 80, r5);
    _mm512_storeu_ps(drow + 96, r6);
    _mm512_storeu_ps(drow + 112, r7);
  }
}
#endif
#endif

// ---------------------------------------------------------------------------
// Gated DeltaNet parallel head state (32 value heads, kh = h % 16)
// ---------------------------------------------------------------------------
static unsigned dn_cur_lin_idx;
static unsigned dn_cur_batch_n;
static const float *dn_cur_ssm_norm;
static int dn_cur_prep_q8_0;

// ---------------------------------------------------------------------------
// Full Gated Grouped-Query Attention parallel head workers (16 Q / 4 KV heads)
// ---------------------------------------------------------------------------
static unsigned fa_cur_idx;
static unsigned fa_cur_pos;
static unsigned fa_cur_batch_n;
static const float *fa_cur_qn;
static const float *fa_cur_kn;
static int fa_cur_prep_q8k;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx2,f16c"))) static float
dot_f32_f16_avx2(const float *q, const uint16_t *k) {
  __m256 acc = _mm256_setzero_ps();
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 8) {
    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(q + d), kv));
  }
  return hsum8_ps(acc);
}

__attribute__((target("avx2,f16c"))) static void
axpy_f16_avx2(float *out, const uint16_t *v, float w) {
  __m256 vw = _mm256_set1_ps(w);
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 8) {
    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
    __m256 cur = _mm256_loadu_ps(out + d);
    _mm256_storeu_ps(out + d, _mm256_add_ps(cur, _mm256_mul_ps(vw, vv)));
  }
}

// 4-query-head grouped Q*K dot product: loads & F16C-converts K[t] ONCE for
// all 4 Q heads sharing the same KV head (4x less KV-cache bandwidth).
__attribute__((target("avx512f,fma,f16c"))) static void
dot4_f32_f16_avx512(const float *q0, const float *q1, const float *q2,
                    const float *q3, const uint16_t *k, float *d0, float *d1,
                    float *d2, float *d3) {
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps();
  __m512 a3 = _mm512_setzero_ps();
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 16) {
    __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d)));
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), kv, a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), kv, a1);
    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), kv, a2);
    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), kv, a3);
  }
  *d0 = _mm512_reduce_add_ps(a0);
  *d1 = _mm512_reduce_add_ps(a1);
  *d2 = _mm512_reduce_add_ps(a2);
  *d3 = _mm512_reduce_add_ps(a3);
}

// ZMM-resident V accumulator + fused inv_sum * sigmoid(gate): keeps all 256
// output floats in 16 ZMM registers across t=0..len-1 (zero out_h memory
// round-trips inside the attention loop!).
__attribute__((target("avx512f,fma,f16c"))) static void
accum_v_gated_f16_avx512(float *out_h, const uint16_t *v_cache, unsigned kvh,
                         const float *sc, float inv_sum, const float *gh,
                         unsigned len) {
  __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
  __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
  __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
  __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
  __m512 o8 = _mm512_setzero_ps(), o9 = _mm512_setzero_ps();
  __m512 o10 = _mm512_setzero_ps(), o11 = _mm512_setzero_ps();
  __m512 o12 = _mm512_setzero_ps(), o13 = _mm512_setzero_ps();
  __m512 o14 = _mm512_setzero_ps(), o15 = _mm512_setzero_ps();
  const uint16_t *vp = v_cache + kvh * QWEN_HEAD_DIM;
  for (unsigned t = 0; t < len; t++) {
    __m512 vw = _mm512_set1_ps(sc[t]);
    const uint16_t *vt = vp + (size_t)t * QWEN_KV_DIM;
    o0 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 0))), o0);
    o1 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 16))), o1);
    o2 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 32))), o2);
    o3 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 48))), o3);
    o4 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 64))), o4);
    o5 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 80))), o5);
    o6 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 96))), o6);
    o7 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 112))), o7);
    o8 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 128))), o8);
    o9 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 144))), o9);
    o10 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 160))), o10);
    o11 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 176))), o11);
    o12 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 192))), o12);
    o13 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 208))), o13);
    o14 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 224))), o14);
    o15 = _mm512_fmadd_ps(vw, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 240))), o15);
  }
  __m512 vinv = _mm512_set1_ps(inv_sum);
#define STORE_GATED(reg, off)                                                  \
  _mm512_storeu_ps(out_h + (off),                                              \
                   _mm512_mul_ps(_mm512_mul_ps((reg), vinv),                   \
                                 sigmoid_avx512(_mm512_loadu_ps(gh + (off)))))
  STORE_GATED(o0, 0);
  STORE_GATED(o1, 16);
  STORE_GATED(o2, 32);
  STORE_GATED(o3, 48);
  STORE_GATED(o4, 64);
  STORE_GATED(o5, 80);
  STORE_GATED(o6, 96);
  STORE_GATED(o7, 112);
  STORE_GATED(o8, 128);
  STORE_GATED(o9, 144);
  STORE_GATED(o10, 160);
  STORE_GATED(o11, 176);
  STORE_GATED(o12, 192);
  STORE_GATED(o13, 208);
  STORE_GATED(o14, 224);
  STORE_GATED(o15, 240);
#undef STORE_GATED
}

__attribute__((target("avx512f,fma"))) static float
exp_sub_sum_avx512(float *sc, unsigned len, float max_s) {
  __m512 vmax = _mm512_set1_ps(max_s);
  __m512 vacc = _mm512_setzero_ps();
  unsigned t = 0;
  for (; t + 16u <= len; t += 16u) {
    __m512 w = exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(sc + t), vmax));
    _mm512_storeu_ps(sc + t, w);
    vacc = _mm512_add_ps(vacc, w);
  }
  float sum = _mm512_reduce_add_ps(vacc);
  for (; t < len; t++) {
    float w = exponential(sc[t] - max_s);
    sc[t] = w;
    sum += w;
  }
  return sum;
}

__attribute__((target("avx512f,f16c"))) static void
f32_to_f16_avx512(uint16_t *dst, const float *src, unsigned n) {
  unsigned i = 0;
  for (; i + 16u <= n; i += 16u) {
    __m256i h =
        _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_si256((__m256i *)(dst + i), h);
  }
  for (; i < n; i++)
    dst[i] = float_half(src[i]);
}

__attribute__((target("avx512f,fma"))) static void
apply_rope_heads_avx512(float *vec, unsigned n_heads, const float *cos_t,
                        const float *sin_t) {
  __m512 c0 = _mm512_loadu_ps(cos_t + 0);
  __m512 c1 = _mm512_loadu_ps(cos_t + 16);
  __m512 s0 = _mm512_loadu_ps(sin_t + 0);
  __m512 s1 = _mm512_loadu_ps(sin_t + 16);
  for (unsigned h = 0; h < n_heads; h++) {
    float *vh = vec + h * QWEN_HEAD_DIM;
    __m512 x0a = _mm512_loadu_ps(vh + 0);
    __m512 x1a = _mm512_loadu_ps(vh + 32);
    __m512 x0b = _mm512_loadu_ps(vh + 16);
    __m512 x1b = _mm512_loadu_ps(vh + 48);
    _mm512_storeu_ps(vh + 0, _mm512_fnmadd_ps(x1a, s0, _mm512_mul_ps(x0a, c0)));
    _mm512_storeu_ps(vh + 32, _mm512_fmadd_ps(x0a, s0, _mm512_mul_ps(x1a, c0)));
    _mm512_storeu_ps(vh + 16, _mm512_fnmadd_ps(x1b, s1, _mm512_mul_ps(x0b, c1)));
    _mm512_storeu_ps(vh + 48, _mm512_fmadd_ps(x0b, s1, _mm512_mul_ps(x1b, c1)));
  }
}

__attribute__((target("avx2,fma,f16c"))) static void
dot4_f32_f16_avx2(const float *q0, const float *q1, const float *q2,
                  const float *q3, const uint16_t *k, float *d0, float *d1,
                  float *d2, float *d3) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 8u) {
    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, a2);
    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, a3);
  }
  *d0 = hsum8_ps_core(a0);
  *d1 = hsum8_ps_core(a1);
  *d2 = hsum8_ps_core(a2);
  *d3 = hsum8_ps_core(a3);
}

__attribute__((target("avx2,fma"))) static float
exp_sub_sum_avx2(float *sc, unsigned len, float max_s) {
  __m256 vmax = _mm256_set1_ps(max_s);
  __m256 vsum = _mm256_setzero_ps();
  unsigned t = 0;
  for (; t + 8u <= len; t += 8u) {
    __m256 w = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc + t), vmax));
    _mm256_storeu_ps(sc + t, w);
    vsum = _mm256_add_ps(vsum, w);
  }
  float sum = hsum8_ps_core(vsum);
  for (; t < len; t++) {
    float w = exponential(sc[t] - max_s);
    sc[t] = w;
    sum += w;
  }
  return sum;
}

__attribute__((target("avx2,fma,f16c"))) static void
accum_v_gated_f16_avx2(float *out_h, const uint16_t *v_cache, unsigned kvh,
                       const float *sc, float inv_sum, const float *gh,
                       unsigned len) {
  for (unsigned blk = 0; blk < QWEN_HEAD_DIM; blk += 64u) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    const uint16_t *vp = v_cache + kvh * QWEN_HEAD_DIM + blk;
    for (unsigned t = 0; t < len; t++) {
      __m256 w = _mm256_set1_ps(sc[t]);
      const uint16_t *vt = vp + (size_t)t * QWEN_KV_DIM;
      a0 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 0))), a0);
      a1 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 8))), a1);
      a2 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 16))), a2);
      a3 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 24))), a3);
      a4 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 32))), a4);
      a5 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 40))), a5);
      a6 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 48))), a6);
      a7 = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 56))), a7);
    }
    __m256 vinv = _mm256_set1_ps(inv_sum);
    float *o = out_h + blk;
    const float *g = gh + blk;
    _mm256_storeu_ps(o + 0, _mm256_mul_ps(_mm256_mul_ps(a0, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 0))));
    _mm256_storeu_ps(o + 8, _mm256_mul_ps(_mm256_mul_ps(a1, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 8))));
    _mm256_storeu_ps(o + 16, _mm256_mul_ps(_mm256_mul_ps(a2, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 16))));
    _mm256_storeu_ps(o + 24, _mm256_mul_ps(_mm256_mul_ps(a3, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 24))));
    _mm256_storeu_ps(o + 32, _mm256_mul_ps(_mm256_mul_ps(a4, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 32))));
    _mm256_storeu_ps(o + 40, _mm256_mul_ps(_mm256_mul_ps(a5, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 40))));
    _mm256_storeu_ps(o + 48, _mm256_mul_ps(_mm256_mul_ps(a6, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 48))));
    _mm256_storeu_ps(o + 56, _mm256_mul_ps(_mm256_mul_ps(a7, vinv), sigmoid_avx2(_mm256_loadu_ps(g + 56))));
  }
}

__attribute__((target("avx2,f16c"))) static void
f32_to_f16_avx2(uint16_t *dst, const float *src, unsigned n) {
  unsigned i = 0;
  for (; i + 8u <= n; i += 8u) {
    _mm_storeu_si128((__m128i *)(dst + i),
                     _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                     _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < n; i++)
    dst[i] = float_half(src[i]);
}

__attribute__((target("avx2,fma"))) static void
apply_rope_heads_avx2(float *vec, unsigned n_heads, const float *cos_t,
                      const float *sin_t) {
  for (unsigned h = 0; h < n_heads; h++) {
    float *vh = vec + h * QWEN_HEAD_DIM;
    for (unsigned d = 0; d < QWEN_ROPE_HALF; d += 8u) {
      __m256 c = _mm256_loadu_ps(cos_t + d);
      __m256 s = _mm256_loadu_ps(sin_t + d);
      __m256 x0 = _mm256_loadu_ps(vh + d);
      __m256 x1 = _mm256_loadu_ps(vh + d + QWEN_ROPE_HALF);
      _mm256_storeu_ps(vh + d, _mm256_fnmadd_ps(x1, s, _mm256_mul_ps(x0, c)));
      _mm256_storeu_ps(vh + d + QWEN_ROPE_HALF,
                       _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
    }
  }
}
#endif

static inline void store_kv_f16(uint16_t *dst, const float *src, unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    f32_to_f16_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && use_f16c) {
    f32_to_f16_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0; i < n; i++)
    dst[i] = float_half(src[i]);
}

static inline void apply_partial_rope_heads(float *vec, unsigned n_heads,
                                            const float *cos_t,
                                            const float *sin_t) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    apply_rope_heads_avx512(vec, n_heads, cos_t, sin_t);
    return;
  }
  if (use_avx2 && use_fma) {
    apply_rope_heads_avx2(vec, n_heads, cos_t, sin_t);
    return;
  }
#endif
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

// Fused static 4-KV-head-group GQA attention worker (1 KV group = 4 Q heads per
// vCPU): fuses Q/K RMSNorm + partial RoPE + FP16 KV append + 4-group GQA +
// L1d-hot Q8_K quantization into a single zero-atomic barrier for BOTH single-
// token decode and batched prefill/spec-verify.
static void full_attn_heads_worker(unsigned tid) {
  unsigned fi = fa_cur_idx;
  unsigned start_pos = fa_cur_pos;
  unsigned batch_n = fa_cur_batch_n;
  const float *qn = fa_cur_qn;
  const float *kn = fa_cur_kn;
  int prep_q8k = fa_cur_prep_q8k;
  unsigned nw = ap_workers + 1u;
  uint16_t *k_cache = kv_keys[fi];
  uint16_t *v_cache = kv_vals[fi];
  float cos_t[QWEN_ROPE_HALF] __attribute__((aligned(64)));
  float sin_t[QWEN_ROPE_HALF] __attribute__((aligned(64)));
  for (unsigned kvh = tid; kvh < QWEN_KV_HEADS; kvh += nw) {
    unsigned h0 = kvh * 4u;
    float *sc0 = attn_scores_scratch + (size_t)(h0 + 0u) * qwen_active_context;
    float *sc1 = attn_scores_scratch + (size_t)(h0 + 1u) * qwen_active_context;
    float *sc2 = attn_scores_scratch + (size_t)(h0 + 2u) * qwen_active_context;
    float *sc3 = attn_scores_scratch + (size_t)(h0 + 3u) * qwen_active_context;
    for (unsigned b = 0; b < batch_n; b++) {
      unsigned pos_b = start_pos + b;
      for (unsigned d = 0; d < QWEN_ROPE_HALF; d++) {
        sincos_f((double)pos_b * (double)rope_inv_freq[d], &sin_t[d],
                 &cos_t[d]);
      }
      for (unsigned g = 0; g < 4u; g++) {
        unsigned h = h0 + g;
        const float *src_q =
            qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u);
        const float *src_g = src_q + QWEN_HEAD_DIM;
        float *dst_q = qwen_scratch_b.full.q[b] + h * QWEN_HEAD_DIM;
        rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
        float *dst_g = qwen_scratch_b.full.gate[b] + h * QWEN_HEAD_DIM;
        for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
          dst_g[d] = src_g[d];
      }
      apply_partial_rope_heads(qwen_scratch_b.full.q[b] + h0 * QWEN_HEAD_DIM,
                               4u, cos_t, sin_t);
      float *kh_p = qwen_scratch_c.full.k[b] + kvh * QWEN_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
      store_kv_f16(k_cache + (size_t)pos_b * QWEN_KV_DIM + kvh * QWEN_HEAD_DIM,
                   kh_p, QWEN_HEAD_DIM);
      store_kv_f16(v_cache + (size_t)pos_b * QWEN_KV_DIM + kvh * QWEN_HEAD_DIM,
                   qwen_scratch_c.full.v[b] + kvh * QWEN_HEAD_DIM,
                   QWEN_HEAD_DIM);

      unsigned len = pos_b + 1u;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * QWEN_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * QWEN_HEAD_DIM;
        const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * QWEN_HEAD_DIM;
        const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * QWEN_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        const uint16_t *kp = k_cache + kvh * QWEN_HEAD_DIM;
        for (unsigned t = 0; t < len; t++) {
          float d0, d1, d2, d3;
          dot4_f32_f16_avx512(q0, q1, q2, q3, kp + (size_t)t * QWEN_KV_DIM, &d0,
                              &d1, &d2, &d3);
          float s0 = d0 * QWEN_ATTN_SCALE;
          float s1 = d1 * QWEN_ATTN_SCALE;
          float s2 = d2 * QWEN_ATTN_SCALE;
          float s3 = d3 * QWEN_ATTN_SCALE;
          sc0[t] = s0;
          sc1[t] = s1;
          sc2[t] = s2;
          sc3[t] = s3;
          if (s0 > m0)
            m0 = s0;
          if (s1 > m1)
            m1 = s1;
          if (s2 > m2)
            m2 = s2;
          if (s3 > m3)
            m3 = s3;
        }
        float *scs[4] = {sc0, sc1, sc2, sc3};
        float maxs[4] = {m0, m1, m2, m3};
        for (unsigned g = 0; g < 4u; g++) {
          unsigned h = h0 + g;
          float *out_h = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
          float sum_exp = exp_sub_sum_avx512(scs[g], len, maxs[g]);
          accum_v_gated_f16_avx512(
              out_h, v_cache, kvh, scs[g], 1.0f / sum_exp,
              qwen_scratch_b.full.gate[b] + h * QWEN_HEAD_DIM, len);
          if (prep_q8k) {
            if (batch_n == 1u) {
              prepare_q8_k_block(out_h, &act_q8_k[h]);
            }
#if AIAH_ENABLE_BATCH_PREFILL
            else {
              BlockQ8K *dst = &act_q8_k_batch[h][b];
              prepare_q8_k_block(out_h, dst);
              act_q8_k_batch_d[h][b] = dst->d;
            }
#endif
          }
        }
        continue;
      }
      if (use_avx2 && use_fma && use_f16c) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * QWEN_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * QWEN_HEAD_DIM;
        const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * QWEN_HEAD_DIM;
        const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * QWEN_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        const uint16_t *kp = k_cache + kvh * QWEN_HEAD_DIM;
        for (unsigned t = 0; t < len; t++) {
          float d0, d1, d2, d3;
          dot4_f32_f16_avx2(q0, q1, q2, q3, kp + (size_t)t * QWEN_KV_DIM, &d0,
                            &d1, &d2, &d3);
          float s0 = d0 * QWEN_ATTN_SCALE;
          float s1 = d1 * QWEN_ATTN_SCALE;
          float s2 = d2 * QWEN_ATTN_SCALE;
          float s3 = d3 * QWEN_ATTN_SCALE;
          sc0[t] = s0;
          sc1[t] = s1;
          sc2[t] = s2;
          sc3[t] = s3;
          if (s0 > m0)
            m0 = s0;
          if (s1 > m1)
            m1 = s1;
          if (s2 > m2)
            m2 = s2;
          if (s3 > m3)
            m3 = s3;
        }
        float *scs[4] = {sc0, sc1, sc2, sc3};
        float maxs[4] = {m0, m1, m2, m3};
        for (unsigned g = 0; g < 4u; g++) {
          unsigned h = h0 + g;
          float *out_h = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
          float sum_exp = exp_sub_sum_avx2(scs[g], len, maxs[g]);
          accum_v_gated_f16_avx2(
              out_h, v_cache, kvh, scs[g], 1.0f / sum_exp,
              qwen_scratch_b.full.gate[b] + h * QWEN_HEAD_DIM, len);
          if (prep_q8k) {
            if (batch_n == 1u) {
              prepare_q8_k_block(out_h, &act_q8_k[h]);
            }
#if AIAH_ENABLE_BATCH_PREFILL
            else {
              BlockQ8K *dst = &act_q8_k_batch[h][b];
              prepare_q8_k_block(out_h, dst);
              act_q8_k_batch_d[h][b] = dst->d;
            }
#endif
          }
        }
        continue;
      }
#endif
      for (unsigned g = 0; g < 4u; g++) {
        unsigned h = h0 + g;
        float *sc = attn_scores_scratch + (size_t)h * qwen_active_context;
        const float *qh = qwen_scratch_b.full.q[b] + h * QWEN_HEAD_DIM;
        float max_s = -1e30f;
        for (unsigned t = 0; t < len; t++) {
          const uint16_t *kt =
              k_cache + (size_t)t * QWEN_KV_DIM + kvh * QWEN_HEAD_DIM;
          float dot;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_f16c) {
            dot = dot_f32_f16_avx2(qh, kt);
          } else
#endif
          {
            dot = 0.0f;
            for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
              dot += qh[d] * half_value[kt[d]];
          }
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
        float *out_h = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
        for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
          out_h[d] = 0.0f;
        for (unsigned t = 0; t < len; t++) {
          float w = sc[t] * inv_sum;
          const uint16_t *vt =
              v_cache + (size_t)t * QWEN_KV_DIM + kvh * QWEN_HEAD_DIM;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_f16c) {
            axpy_f16_avx2(out_h, vt, w);
          } else
#endif
          {
            for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
              out_h[d] += w * half_value[vt[d]];
          }
        }
        const float *gh = qwen_scratch_b.full.gate[b] + h * QWEN_HEAD_DIM;
        for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
          out_h[d] *= sigmoid_f(gh[d]);
        if (prep_q8k) {
          if (batch_n == 1u) {
            prepare_q8_k_block(out_h, &act_q8_k[h]);
          }
#if AIAH_ENABLE_BATCH_PREFILL
          else {
            BlockQ8K *dst = &act_q8_k_batch[h][b];
            prepare_q8_k_block(out_h, dst);
            act_q8_k_batch_d[h][b] = dst->d;
          }
#endif
        }
      }
    }
  }
}

static inline void dequant_qwen_embedding(unsigned token, float *out) {
  const uint8_t *row = tensor_row_addr(qwen_embeddings, token);
  if (qwen_embeddings.type == GGML_TYPE_Q6_K) {
    dequant_row_q6_k(row, out, QWEN_HIDDEN);
    return;
  }
#if AIAH_ENABLE_Q4_K
  if (qwen_embeddings.type == GGML_TYPE_Q4_K) {
    dequant_row_q4_k(row, out, QWEN_HIDDEN);
    return;
  }
#endif
  fail();
}

static const float *conv1_cw;
static float *conv1_cs;
static const float *dn1_dt_bias;
static const float *dn1_ssm_a;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
conv1d_silu_128_avx512(const float *cw, float *cs0, float *cs1, float *cs2,
                       const float *qkv, unsigned ch_start, float *dst_local) {
  float sums[16] __attribute__((aligned(64)));
  for (unsigned off = 0; off < QWEN_SSM_STATE; off += 16u) {
    unsigned ch = ch_start + off;
    for (unsigned k = 0; k < 16u; k++) {
      unsigned c = ch + k;
      float s0 = cs0[c], s1 = cs1[c], s2 = cs2[c], cur = qkv[c];
      sums[k] = s0 * cw[c * 4u + 0u] + s1 * cw[c * 4u + 1u] +
                s2 * cw[c * 4u + 2u] + cur * cw[c * 4u + 3u];
      cs0[c] = s1;
      cs1[c] = s2;
      cs2[c] = cur;
    }
    _mm512_store_ps(dst_local + off, silu_avx512(_mm512_load_ps(sums)));
  }
}

__attribute__((target("avx2,fma"))) static void
conv1d_silu_128_avx2(const float *cw, float *cs0, float *cs1, float *cs2,
                     const float *qkv, unsigned ch_start, float *dst_local) {
  float sums[8] __attribute__((aligned(32)));
  for (unsigned off = 0; off < QWEN_SSM_STATE; off += 8u) {
    unsigned ch = ch_start + off;
    for (unsigned k = 0; k < 8u; k++) {
      unsigned c = ch + k;
      float s0 = cs0[c], s1 = cs1[c], s2 = cs2[c], cur = qkv[c];
      sums[k] = s0 * cw[c * 4u + 0u] + s1 * cw[c * 4u + 1u] +
                s2 * cw[c * 4u + 2u] + cur * cw[c * 4u + 3u];
      cs0[c] = s1;
      cs1[c] = s2;
      cs2[c] = cur;
    }
    _mm256_store_ps(dst_local + off, silu_avx2(_mm256_load_ps(sums)));
  }
}
#endif

static inline void conv1d_silu_128_local(const float *cw, float *cs0,
                                         float *cs1, float *cs2,
                                         const float *qkv, unsigned ch_start,
                                         float *dst_local) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    conv1d_silu_128_avx512(cw, cs0, cs1, cs2, qkv, ch_start, dst_local);
    return;
  }
  if (use_avx2 && use_fma) {
    conv1d_silu_128_avx2(cw, cs0, cs1, cs2, qkv, ch_start, dst_local);
    return;
  }
#endif
  for (unsigned off = 0; off < QWEN_SSM_STATE; off++) {
    unsigned c = ch_start + off;
    float s0 = cs0[c], s1 = cs1[c], s2 = cs2[c], cur = qkv[c];
    float sum = s0 * cw[c * 4u + 0u] + s1 * cw[c * 4u + 1u] +
                s2 * cw[c * 4u + 2u] + cur * cw[c * 4u + 3u];
    cs0[c] = s1;
    cs1[c] = s2;
    cs2[c] = cur;
    dst_local[off] = silu_f(sum);
  }
}

// Fused 16-K-head-pair single-token DeltaNet worker:
// Eliminates 24 SMP barriers/tok, 1.5 MiB/tok qkv_conv_buf traffic, all BSP
// serial l2_norm/beta/gexp stalls, and 50% of Q/K ZMM loads by statically
// assigning K-head pairs (kh, kh+16) across vCPUs in L1d.
static void deltanet_1tok_fused_worker(unsigned tid) {
  unsigned lin = dn_cur_lin_idx;
  unsigned nw = ap_workers + 1u;
  const float *cw = conv1_cw;
  float *cs0 = conv1_cs;
  float *cs1 = conv1_cs + QWEN_SSM_CONV_DIM;
  float *cs2 = conv1_cs + QWEN_SSM_CONV_DIM * 2u;
  const float *dt_bias = dn1_dt_bias;
  const float *ssm_a = dn1_ssm_a;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  int prep_q8_0 = dn_cur_prep_q8_0;
  float *layer_state = dn_state_live + (size_t)lin * QWEN_SSM_V_HEADS *
                                           QWEN_SSM_STATE * QWEN_SSM_STATE;

  float qh[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float kh_v[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float v0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float v1[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float out0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float out1[QWEN_SSM_STATE] __attribute__((aligned(64)));

  for (unsigned kh = tid; kh < QWEN_SSM_K_HEADS; kh += nw) {
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    conv1d_silu_128_local(cw, cs0, cs1, cs2, qkv_buf, kh * QWEN_SSM_STATE, qh);
    conv1d_silu_128_local(cw, cs0, cs1, cs2, qkv_buf,
                          QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE, kh_v);
    l2_norm_inplace(qh, QWEN_SSM_STATE, QWEN_RMS_EPS);
    l2_norm_inplace(kh_v, QWEN_SSM_STATE, QWEN_RMS_EPS);

    conv1d_silu_128_local(cw, cs0, cs1, cs2, qkv_buf,
                          QWEN_SSM_KEY_DIM * 2u + h0 * QWEN_SSM_STATE, v0);
    conv1d_silu_128_local(cw, cs0, cs1, cs2, qkv_buf,
                          QWEN_SSM_KEY_DIM * 2u + h1 * QWEN_SSM_STATE, v1);

    float b0 = sigmoid_f(beta_raw_buf[h0]);
    float g0 = exponential(softplus_f(alpha_raw_buf[h0] + dt_bias[h0]) * ssm_a[h0]);
    float b1 = sigmoid_f(beta_raw_buf[h1]);
    float g1 = exponential(softplus_f(alpha_raw_buf[h1] + dt_bias[h1]) * ssm_a[h1]);

    float *M0 = layer_state + (size_t)h0 * QWEN_SSM_STATE * QWEN_SSM_STATE;
    float *M1 = layer_state + (size_t)h1 * QWEN_SSM_STATE * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      deltanet_step_head_pair_avx512(M0, M1, qh, kh_v, v0, v1, g0, b0, g1, b1,
                                     out0, out1);
    } else
#endif
    {
      deltanet_step_head(M0, qh, kh_v, v0, g0, b0, out0);
      deltanet_step_head(M1, qh, kh_v, v1, g1, b1, out1);
    }

    unsigned hs[2] = {h0, h1};
    float *outs[2] = {out0, out1};
    for (unsigned p = 0; p < 2u; p++) {
      unsigned h = hs[p];
      float *oh = outs[p];
      rms_norm(oh, oh, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
      const float *zh = qwen_scratch_b.lin.z[0] + h * QWEN_SSM_STATE;
      float *dst = qwen_scratch_b.lin.dn_out[0] + h * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        silu_mul_avx512(dst, zh, oh, QWEN_SSM_STATE);
      } else if (use_avx2 && use_fma) {
        silu_mul_avx2(dst, zh, oh, QWEN_SSM_STATE);
      } else
#endif
      {
        for (unsigned j = 0; j < QWEN_SSM_STATE; j++)
          dst[j] = oh[j] * silu_f(zh[j]);
      }
      if (prep_q8_0) {
        prepare_q8_0_into(dst, act_q8_0 + h * QWEN_SSM_STATE,
                          act_q8_0_scale + h * (QWEN_SSM_STATE / 32u),
                          QWEN_SSM_STATE);
      }
    }
  }
}

static unsigned mf1_token;
static unsigned mf1_pos;
static int mf1_compute_logits;

// Persistent single-epoch 1-token forward worker: executes all 32 layers and
// the LM head inside ONE run_parallel_tid() call using lightweight cache-line
// sense-reversing barriers (161 -> 1 wake/join dispatches per token).
static void model_forward_1tok_worker(unsigned tid) {
  unsigned token = mf1_token;
  unsigned pos = mf1_pos;
  int compute_logits = mf1_compute_logits;
  unsigned sense = 0u;
  unsigned lin_idx = 0u;
  unsigned full_idx = 0u;

  for (unsigned il = 0u; il < QWEN_LAYERS; il++) {
    const QwenLayer *l = &qwen_layers[il];
    int is_full = qwen_is_full_layer(il);
    if (tid == 0u) {
      if (il == 0u) {
        dequant_qwen_embedding(token, x_buf);
        rms_norm(normed_buf, x_buf, tensor_f32(l->attn_norm), QWEN_HIDDEN,
                 QWEN_RMS_EPS);
      } else {
        add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(l->attn_norm),
                     QWEN_HIDDEN, QWEN_RMS_EPS);
      }
      prepare_q8_k(normed_buf, QWEN_HIDDEN);
      if (!is_full) {
        prepare_q8_0(normed_buf, QWEN_HIDDEN);
        mv_multi_t[0] = l->attn_qkv;
        mv_multi_t[1] = l->attn_gate;
        mv_multi_t[2] = l->ssm_beta;
        mv_multi_t[3] = l->ssm_alpha;
        mv_multi_out[0] = qkv_buf;
        mv_multi_out[1] = z_buf;
        mv_multi_out[2] = beta_raw_buf;
        mv_multi_out[3] = alpha_raw_buf;
        unsigned off = 0u;
        for (unsigned i = 0u; i < 4u; i++) {
          mv_multi_offsets[i] = off;
          off += mv_multi_t[i].rows;
        }
        mv_multi_offsets[4] = off;
        mv_multi_count = 4u;

        conv1_cw = tensor_f32(l->ssm_conv1d);
        conv1_cs = dn_conv_live + (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) *
                                      QWEN_SSM_CONV_DIM;
        dn1_dt_bias = tensor_f32(l->ssm_dt);
        dn1_ssm_a = tensor_f32(l->ssm_a);
        dn_cur_lin_idx = lin_idx;
        dn_cur_batch_n = 1u;
        dn_cur_ssm_norm = tensor_f32(l->ssm_norm);
        dn_cur_prep_q8_0 = (l->ssm_out.type == GGML_TYPE_Q8_0);
      } else {
        mv_multi_t[0] = l->attn_q;
        mv_multi_t[1] = l->attn_k;
        mv_multi_t[2] = l->attn_v;
        mv_multi_out[0] = q_full_buf;
        mv_multi_out[1] = k_buf;
        mv_multi_out[2] = v_buf;
        unsigned off = 0u;
        for (unsigned i = 0u; i < 3u; i++) {
          mv_multi_offsets[i] = off;
          off += mv_multi_t[i].rows;
        }
        mv_multi_offsets[3] = off;
        mv_multi_count = 3u;

        fa_cur_idx = full_idx;
        fa_cur_pos = pos;
        fa_cur_batch_n = 1u;
        fa_cur_qn = tensor_f32(l->attn_q_norm);
        fa_cur_kn = tensor_f32(l->attn_k_norm);
        fa_cur_prep_q8k = (l->attn_output.type == GGML_TYPE_Q6_K ||
                           l->attn_output.type == GGML_TYPE_Q4_K);
      }
    }
    smp_barrier_reset(&sense);

    matvec_multi_worker(tid);
    smp_barrier_reset(&sense);

    if (!is_full) {
      deltanet_1tok_fused_worker(tid);
      smp_barrier_reset(&sense);
      if (l->ssm_out.type != GGML_TYPE_Q8_0) {
        if (tid == 0u)
          prepare_input_for_type(l->ssm_out.type, dn_out_buf, l->ssm_out.width);
        smp_barrier_reset(&sense);
      }
      matvec_worker_direct(tid, l->ssm_out, tmp_buf, 0);
      lin_idx++;
    } else {
      full_attn_heads_worker(tid);
      smp_barrier_reset(&sense);
      if (l->attn_output.type != GGML_TYPE_Q6_K &&
          l->attn_output.type != GGML_TYPE_Q4_K) {
        if (tid == 0u)
          prepare_input_for_type(l->attn_output.type, attended_buf,
                                 l->attn_output.width);
        smp_barrier_reset(&sense);
      }
      matvec_worker_direct(tid, l->attn_output, tmp_buf, 0);
      full_idx++;
    }
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      add_rms_norm(x_buf, tmp_buf, normed_buf,
                   tensor_f32(l->post_attention_norm), QWEN_HIDDEN,
                   QWEN_RMS_EPS);
      prepare_q8_k(normed_buf, QWEN_HIDDEN);
    }
    smp_barrier_reset(&sense);

    int prep_ffn = (l->ffn_down.type == GGML_TYPE_Q6_K ||
                    l->ffn_down.type == GGML_TYPE_Q4_K) &&
                   ((l->ffn_gate.rows & 255u) == 0u);
    matvec_swiglu_worker_direct(tid, l->ffn_gate, l->ffn_up, ffn_gate_buf,
                                prep_ffn);
    if (prep_ffn) {
      smp_barrier_reset_swap_q8k(&sense);
    } else {
      smp_barrier_reset(&sense);
      if (tid == 0u)
        prepare_input_for_type(l->ffn_down.type, ffn_gate_buf,
                               l->ffn_down.width);
      smp_barrier_reset(&sense);
    }
    matvec_worker_direct(tid, l->ffn_down, tmp_buf, 0);
    smp_barrier_reset(&sense);
  }

  if (compute_logits) {
    if (tid == 0u) {
      add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(qwen_output_norm),
                   QWEN_HIDDEN, QWEN_RMS_EPS);
      prepare_input_for_type(qwen_embeddings.type, normed_buf,
                             qwen_embeddings.width);
      model_argmax_valid = 0;
      model_argmax_id = 0;
      model_argmax_val = -1e30f;
      model_argmax_has_nan = 0;
      mv_argmax_lock = 0;
    }
    smp_barrier_reset(&sense);
    float *logits_out = model_logits_dst ? model_logits_dst : vocab_logits;
    matvec_worker_direct(tid, qwen_embeddings, logits_out, 1);
  }
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  mf1_token = token;
  mf1_pos = pos;
  mf1_compute_logits = compute_logits;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(model_forward_1tok_worker);
}

#if AIAH_ENABLE_BATCH_PREFILL
static const float *rp_norm_w;
static unsigned rp_batch_n;
static int rp_also_q8_0;
static int rp_add_tmp;

static void qwen_rms_prep_worker(void) {
  const float *nw = rp_norm_w;
  unsigned batch_n = rp_batch_n;
  int also_q8_0 = rp_also_q8_0;
  int add_tmp = rp_add_tmp;
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= batch_n)
      break;
    if (add_tmp) {
      add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], nw, QWEN_HIDDEN,
                   QWEN_RMS_EPS);
    } else {
      rms_norm(normed_batch[b], x_batch[b], nw, QWEN_HIDDEN, QWEN_RMS_EPS);
    }
    prepare_q8_k_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
    if (also_q8_0) {
      prepare_q8_0_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
    }
  }
}

static void qwen_rms_prep_batch(const float *nw, unsigned batch_n,
                                int also_q8_0, int add_tmp) {
  if (batch_n < 4u || !ap_workers) {
    for (unsigned b = 0; b < batch_n; b++) {
      if (add_tmp) {
        add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], nw, QWEN_HIDDEN,
                     QWEN_RMS_EPS);
      } else {
        rms_norm(normed_batch[b], x_batch[b], nw, QWEN_HIDDEN, QWEN_RMS_EPS);
      }
      prepare_q8_k_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
      if (also_q8_0) {
        prepare_q8_0_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
      }
    }
    return;
  }
  rp_norm_w = nw;
  rp_batch_n = batch_n;
  rp_also_q8_0 = also_q8_0;
  rp_add_tmp = add_tmp;
  run_parallel(qwen_rms_prep_worker);
}

// Parallel channel-vectorized conv1d + SiLU across 8192 channels:
// Vectorizes 16 channels per AVX-512 silu_avx512 call for ALL batch_n >= 1
// (eliminates scalar exponential fallback during speculative verify batch_n <= 13).
static const float *conv_cw;
static const float *conv_cs_src;
static float *conv_cs_dst;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
conv1d_silu_batch_chunk_avx512(const float *cw, const float *s0_in,
                               const float *s1_in, const float *s2_in,
                               float *s0_out, float *s1_out, float *s2_out,
                               unsigned start, unsigned end, unsigned batch_n) {
  float c0a[16] __attribute__((aligned(64)));
  float c1a[16] __attribute__((aligned(64)));
  float c2a[16] __attribute__((aligned(64)));
  float c3a[16] __attribute__((aligned(64)));
  for (unsigned ch = start; ch + 16u <= end; ch += 16u) {
    for (unsigned k = 0; k < 16u; k++) {
      unsigned c = ch + k;
      c0a[k] = cw[c * 4u + 0u];
      c1a[k] = cw[c * 4u + 1u];
      c2a[k] = cw[c * 4u + 2u];
      c3a[k] = cw[c * 4u + 3u];
    }
    __m512 vc0 = _mm512_load_ps(c0a);
    __m512 vc1 = _mm512_load_ps(c1a);
    __m512 vc2 = _mm512_load_ps(c2a);
    __m512 vc3 = _mm512_load_ps(c3a);
    __m512 vs0 = _mm512_loadu_ps(s0_in + ch);
    __m512 vs1 = _mm512_loadu_ps(s1_in + ch);
    __m512 vs2 = _mm512_loadu_ps(s2_in + ch);
    for (unsigned b = 0; b < batch_n; b++) {
      __m512 vcur = _mm512_loadu_ps(qwen_scratch_a.qkv[b] + ch);
      __m512 vsum = _mm512_fmadd_ps(
          vcur, vc3,
          _mm512_fmadd_ps(vs2, vc2,
                          _mm512_fmadd_ps(vs1, vc1, _mm512_mul_ps(vs0, vc0))));
      _mm512_storeu_ps(qwen_scratch_c.qkv_conv[b] + ch, silu_avx512(vsum));
      vs0 = vs1;
      vs1 = vs2;
      vs2 = vcur;
    }
    _mm512_storeu_ps(s0_out + ch, vs0);
    _mm512_storeu_ps(s1_out + ch, vs1);
    _mm512_storeu_ps(s2_out + ch, vs2);
  }
}

__attribute__((target("avx2,fma"))) static void
conv1d_silu_batch_chunk_avx2(const float *cw, const float *s0_in,
                             const float *s1_in, const float *s2_in,
                             float *s0_out, float *s1_out, float *s2_out,
                             unsigned start, unsigned end, unsigned batch_n) {
  float c0a[8] __attribute__((aligned(32)));
  float c1a[8] __attribute__((aligned(32)));
  float c2a[8] __attribute__((aligned(32)));
  float c3a[8] __attribute__((aligned(32)));
  for (unsigned ch = start; ch + 8u <= end; ch += 8u) {
    for (unsigned k = 0; k < 8u; k++) {
      unsigned c = ch + k;
      c0a[k] = cw[c * 4u + 0u];
      c1a[k] = cw[c * 4u + 1u];
      c2a[k] = cw[c * 4u + 2u];
      c3a[k] = cw[c * 4u + 3u];
    }
    __m256 vc0 = _mm256_load_ps(c0a);
    __m256 vc1 = _mm256_load_ps(c1a);
    __m256 vc2 = _mm256_load_ps(c2a);
    __m256 vc3 = _mm256_load_ps(c3a);
    __m256 vs0 = _mm256_loadu_ps(s0_in + ch);
    __m256 vs1 = _mm256_loadu_ps(s1_in + ch);
    __m256 vs2 = _mm256_loadu_ps(s2_in + ch);
    for (unsigned b = 0; b < batch_n; b++) {
      __m256 vcur = _mm256_loadu_ps(qwen_scratch_a.qkv[b] + ch);
      __m256 vsum = _mm256_fmadd_ps(
          vcur, vc3,
          _mm256_fmadd_ps(vs2, vc2,
                          _mm256_fmadd_ps(vs1, vc1, _mm256_mul_ps(vs0, vc0))));
      _mm256_storeu_ps(qwen_scratch_c.qkv_conv[b] + ch, silu_avx2(vsum));
      vs0 = vs1;
      vs1 = vs2;
      vs2 = vcur;
    }
    _mm256_storeu_ps(s0_out + ch, vs0);
    _mm256_storeu_ps(s1_out + ch, vs1);
    _mm256_storeu_ps(s2_out + ch, vs2);
  }
}
#endif

static inline void conv1d_silu_batch_slice(const float *cw, const float *s0_in,
                                           const float *s1_in,
                                           const float *s2_in, float *s0_out,
                                           float *s1_out, float *s2_out,
                                           unsigned start, unsigned end,
                                           unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    conv1d_silu_batch_chunk_avx512(cw, s0_in, s1_in, s2_in, s0_out, s1_out,
                                   s2_out, start, end, batch_n);
    return;
  }
  if (use_avx2 && use_fma) {
    conv1d_silu_batch_chunk_avx2(cw, s0_in, s1_in, s2_in, s0_out, s1_out,
                                 s2_out, start, end, batch_n);
    return;
  }
#endif
  for (unsigned ch = start; ch < end; ch++) {
    float c0 = cw[ch * 4u + 0u];
    float c1 = cw[ch * 4u + 1u];
    float c2 = cw[ch * 4u + 2u];
    float c3 = cw[ch * 4u + 3u];
    float s0 = s0_in[ch], s1 = s1_in[ch], s2 = s2_in[ch];
    for (unsigned b = 0; b < batch_n; b++) {
      float cur = qwen_scratch_a.qkv[b][ch];
      float sum = s0 * c0 + s1 * c1 + s2 * c2 + cur * c3;
      s0 = s1;
      s1 = s2;
      s2 = cur;
      qwen_scratch_c.qkv_conv[b][ch] = silu_f(sum);
    }
    s0_out[ch] = s0;
    s1_out[ch] = s1;
    s2_out[ch] = s2;
  }
}

// Fused 16-K-head-pair batched DeltaNet worker:
// Replaces qwen_conv_silu_worker + qwen_lin_prep_worker + serial spec copies +
// deltanet_heads_worker + prepare_q8_0_batch with ONE static zero-atomic
// barrier (-72 barriers + -48 MiB DRAM round-trips per prefill/spec batch).
static const float *lp_dt_bias;
static const float *lp_ssm_a;

static void deltanet_batch_fused_worker(unsigned tid) {
  unsigned lin = dn_cur_lin_idx;
  unsigned batch_n = dn_cur_batch_n;
  const float *cw = conv_cw;
  const float *s0_in = conv_cs_src;
  const float *s1_in = conv_cs_src + QWEN_SSM_CONV_DIM;
  const float *s2_in = conv_cs_src + QWEN_SSM_CONV_DIM * 2u;
  float *s0_out = conv_cs_dst;
  float *s1_out = conv_cs_dst + QWEN_SSM_CONV_DIM;
  float *s2_out = conv_cs_dst + QWEN_SSM_CONV_DIM * 2u;
  const float *dt_bias = lp_dt_bias;
  const float *ssm_a = lp_ssm_a;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  int prep_q8_0 = dn_cur_prep_q8_0;
  int spec_rec = qwen_spec_record && batch_n > 1u;
  unsigned save_n = 0;
  size_t spec_layer_off = 0;
  if (spec_rec) {
    save_n = batch_n - 1u;
    if (save_n > QWEN_SPEC_ROLLBACK_SLOTS)
      save_n = QWEN_SPEC_ROLLBACK_SLOTS;
    spec_layer_off =
        (size_t)lin * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM;
  }
  size_t layer_off =
      (size_t)lin * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;
  float *layer_src = dn_state_live + layer_off;
  float *layer_dst =
      (qwen_spec_record ? dn_spec_state : dn_state_live) + layer_off;
  unsigned nw = ap_workers + 1u;

  for (unsigned kh = tid; kh < QWEN_SSM_K_HEADS; kh += nw) {
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    unsigned q_off = kh * QWEN_SSM_STATE;
    unsigned k_off = QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
    unsigned v0_off = QWEN_SSM_KEY_DIM * 2u + h0 * QWEN_SSM_STATE;
    unsigned v1_off = QWEN_SSM_KEY_DIM * 2u + h1 * QWEN_SSM_STATE;

    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            q_off, q_off + QWEN_SSM_STATE, batch_n);
    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            k_off, k_off + QWEN_SSM_STATE, batch_n);
    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            v0_off, v0_off + QWEN_SSM_STATE, batch_n);
    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            v1_off, v1_off + QWEN_SSM_STATE, batch_n);

    for (unsigned b = 0; b < batch_n; b++) {
      float *conv_b = qwen_scratch_c.qkv_conv[b];
      l2_norm_inplace(conv_b + q_off, QWEN_SSM_STATE, QWEN_RMS_EPS);
      l2_norm_inplace(conv_b + k_off, QWEN_SSM_STATE, QWEN_RMS_EPS);
      dn_beta_batch[b][h0] = sigmoid_f(beta_raw_batch[b][h0]);
      dn_gexp_batch[b][h0] = exponential(
          softplus_f(alpha_raw_batch[b][h0] + dt_bias[h0]) * ssm_a[h0]);
      dn_beta_batch[b][h1] = sigmoid_f(beta_raw_batch[b][h1]);
      dn_gexp_batch[b][h1] = exponential(
          softplus_f(alpha_raw_batch[b][h1] + dt_bias[h1]) * ssm_a[h1]);
      if (spec_rec && b < save_n) {
        size_t boff = spec_layer_off + (size_t)b * QWEN_SSM_CONV_DIM;
        const size_t sbytes = QWEN_SSM_STATE * sizeof(float);
        copy_bytes_single(spec_qkv_raw + boff + q_off,
                          qwen_scratch_a.qkv[b] + q_off, sbytes);
        copy_bytes_single(spec_qkv_raw + boff + k_off,
                          qwen_scratch_a.qkv[b] + k_off, sbytes);
        copy_bytes_single(spec_qkv_raw + boff + v0_off,
                          qwen_scratch_a.qkv[b] + v0_off, sbytes);
        copy_bytes_single(spec_qkv_raw + boff + v1_off,
                          qwen_scratch_a.qkv[b] + v1_off, sbytes);
        copy_bytes_single(spec_qkv_conv + boff + q_off, conv_b + q_off, sbytes);
        copy_bytes_single(spec_qkv_conv + boff + k_off, conv_b + k_off, sbytes);
        copy_bytes_single(spec_qkv_conv + boff + v0_off, conv_b + v0_off,
                          sbytes);
        copy_bytes_single(spec_qkv_conv + boff + v1_off, conv_b + v1_off,
                          sbytes);
        spec_beta_save[lin][b][h0] = dn_beta_batch[b][h0];
        spec_gexp_save[lin][b][h0] = dn_gexp_batch[b][h0];
        spec_beta_save[lin][b][h1] = dn_beta_batch[b][h1];
        spec_gexp_save[lin][b][h1] = dn_gexp_batch[b][h1];
      }
    }

    unsigned hs[2] = {h0, h1};
    for (unsigned p = 0; p < 2u; p++) {
      unsigned h = hs[p];
      size_t head_off = (size_t)h * QWEN_SSM_STATE * QWEN_SSM_STATE;
      float *M_src = layer_src + head_off;
      float *M_dst = layer_dst + head_off;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni)
        deltanet_step_head_batch_avx512(M_src, M_dst, h, kh, batch_n);
      else if (use_avx2)
        deltanet_step_head_batch_avx2(M_src, M_dst, h, kh, batch_n);
      else
#endif
        deltanet_step_head_batch_scalar(M_src, M_dst, h, kh, batch_n);
      for (unsigned b = 0; b < batch_n; b++) {
        float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
        rms_norm(dst, dst, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
        const float *zh = qwen_scratch_b.lin.z[b] + h * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          silu_mul_avx512(dst, zh, dst, QWEN_SSM_STATE);
        } else if (use_avx2 && use_fma) {
          silu_mul_avx2(dst, zh, dst, QWEN_SSM_STATE);
        } else
#endif
        {
          for (unsigned j = 0; j < QWEN_SSM_STATE; j++)
            dst[j] *= silu_f(zh[j]);
        }
        if (prep_q8_0) {
          prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE, QWEN_SSM_STATE);
        }
      }
    }
  }
}

static void model_forward_batch(const unsigned *tokens, unsigned batch_n,
                                unsigned start_pos) {
  for (unsigned b = 0; b < batch_n; b++) {
    dequant_qwen_embedding(tokens[b], x_batch[b]);
  }

  unsigned lin_idx = 0;
  unsigned full_idx = 0;

  for (unsigned il = 0; il < QWEN_LAYERS; il++) {
    const QwenLayer *l = &qwen_layers[il];
    int is_full = qwen_is_full_layer(il);
    qwen_rms_prep_batch(tensor_f32(l->attn_norm), batch_n, !is_full, il > 0u);

    if (!is_full) {
      // --- Batched Linear Attention (Gated DeltaNet) ---
      {
        const Tensor ts[4] = {l->attn_qkv, l->attn_gate, l->ssm_beta,
                              l->ssm_alpha};
        float *const outs[4] = {&qwen_scratch_a.qkv[0][0],
                                &qwen_scratch_b.lin.z[0][0],
                                &beta_raw_batch[0][0],
                                &alpha_raw_batch[0][0]};
        const unsigned strides[4] = {QWEN_SSM_CONV_DIM, QWEN_SSM_VAL_DIM,
                                     QWEN_SSM_V_HEADS, QWEN_SSM_V_HEADS};
        matvec_batch_multi_prepared(4u, ts, outs, strides, batch_n);
      }

      int prep_ssm = (l->ssm_out.type == GGML_TYPE_Q8_0);
      conv_cw = tensor_f32(l->ssm_conv1d);
      {
        size_t coff =
            (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
        conv_cs_src = dn_conv_live + coff;
        conv_cs_dst = (qwen_spec_record ? dn_spec_conv : dn_conv_live) + coff;
      }
      lp_dt_bias = tensor_f32(l->ssm_dt);
      lp_ssm_a = tensor_f32(l->ssm_a);
      dn_cur_lin_idx = lin_idx;
      dn_cur_batch_n = batch_n;
      dn_cur_ssm_norm = tensor_f32(l->ssm_norm);
      dn_cur_prep_q8_0 = prep_ssm;
      run_parallel_tid(deltanet_batch_fused_worker);

      if (prep_ssm)
        matvec_batch_prepared(l->ssm_out, &tmp_batch[0][0], QWEN_HIDDEN,
                              batch_n);
      else
        matvec_batch(l->ssm_out, &qwen_scratch_b.lin.dn_out[0][0],
                     QWEN_SSM_VAL_DIM, &tmp_batch[0][0], QWEN_HIDDEN, batch_n);
      lin_idx++;
    } else {
      // --- Batched Full Gated Grouped-Query Attention ---
      {
        const Tensor ts[3] = {l->attn_q, l->attn_k, l->attn_v};
        float *const outs[3] = {&qwen_scratch_a.q_full[0][0],
                                &qwen_scratch_c.full.k[0][0],
                                &qwen_scratch_c.full.v[0][0]};
        const unsigned strides[3] = {QWEN_HEADS * QWEN_HEAD_DIM * 2u,
                                     QWEN_KV_DIM, QWEN_KV_DIM};
        matvec_batch_multi_prepared(3u, ts, outs, strides, batch_n);
      }

      int prep_o = (l->attn_output.type == GGML_TYPE_Q6_K ||
                    l->attn_output.type == GGML_TYPE_Q4_K);
      fa_cur_idx = full_idx;
      fa_cur_pos = start_pos;
      fa_cur_batch_n = batch_n;
      fa_cur_qn = tensor_f32(l->attn_q_norm);
      fa_cur_kn = tensor_f32(l->attn_k_norm);
      fa_cur_prep_q8k = prep_o;
      run_parallel_tid(full_attn_heads_worker);

      if (prep_o)
        matvec_batch_prepared(l->attn_output, &tmp_batch[0][0], QWEN_HIDDEN,
                              batch_n);
      else
        matvec_batch(l->attn_output, &qwen_scratch_c.full.attended[0][0],
                     QWEN_HEADS * QWEN_HEAD_DIM, &tmp_batch[0][0], QWEN_HIDDEN,
                     batch_n);
      full_idx++;
    }

    // --- Batched SwiGLU Feed-Forward Network (fused residual+norm + gate+up+SiLU+Q8K) ---
    qwen_rms_prep_batch(tensor_f32(l->post_attention_norm), batch_n, 0, 1);
    int prep_ffn = (l->ffn_down.type == GGML_TYPE_Q6_K ||
                    l->ffn_down.type == GGML_TYPE_Q4_K);
    matvec_batch_swiglu_prepared(l->ffn_gate, l->ffn_up,
                                 &qwen_scratch_a.ffn_gate[0][0], QWEN_FFN,
                                 batch_n, prep_ffn);
    if (prep_ffn)
      matvec_batch_prepared(l->ffn_down, &tmp_batch[0][0], QWEN_HIDDEN,
                            batch_n);
    else
      matvec_batch(l->ffn_down, &qwen_scratch_a.ffn_gate[0][0], QWEN_FFN,
                   &tmp_batch[0][0], QWEN_HIDDEN, batch_n);
  }
}

// ---------------------------------------------------------------------------
// Lossless speculative verify + zero-copy pointer-swap DeltaNet commit/rollback
// ---------------------------------------------------------------------------
static unsigned dn_replay_lin_idx;
static unsigned dn_replay_steps;

static void deltanet_replay_worker(void) {
  unsigned lin = dn_replay_lin_idx;
  unsigned steps = dn_replay_steps;
  float *layer_state = dn_state_live + (size_t)lin * QWEN_SSM_V_HEADS *
                                           QWEN_SSM_STATE * QWEN_SSM_STATE;
  const float *layer_conv =
      spec_qkv_conv +
      (size_t)lin * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM;
  float dummy_out[QWEN_SSM_STATE] __attribute__((aligned(64)));
  for (;;) {
    unsigned h = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (h >= QWEN_SSM_V_HEADS)
      break;
    unsigned kh = h & (QWEN_SSM_K_HEADS - 1u);
    float *M = layer_state + (size_t)h * QWEN_SSM_STATE * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      deltanet_replay_head_batch_avx512(M, layer_conv, lin, h, kh, steps);
      continue;
    }
#endif
    for (unsigned b = 0; b < steps; b++) {
      const float *q_all = layer_conv + (size_t)b * QWEN_SSM_CONV_DIM;
      const float *k_all = q_all + QWEN_SSM_KEY_DIM;
      const float *v_all = q_all + QWEN_SSM_KEY_DIM * 2u;
      deltanet_step_head(M, q_all + kh * QWEN_SSM_STATE,
                         k_all + kh * QWEN_SSM_STATE,
                         v_all + h * QWEN_SSM_STATE, spec_gexp_save[lin][b][h],
                         spec_beta_save[lin][b][h], dummy_out);
    }
  }
}

// Zero-copy commit when all batch_n speculative tokens are accepted:
// dn_spec_state / dn_spec_conv already hold the exact post-batch state.
static void model_spec_commit_full(void) {
  float *tmp_s = dn_state_live;
  dn_state_live = dn_spec_state;
  dn_spec_state = tmp_s;
  float *tmp_c = dn_conv_live;
  dn_conv_live = dn_spec_conv;
  dn_spec_conv = tmp_c;
}

// Zero-copy rollback when accept_steps < batch_n:
// Because model_forward_batch_spec wrote into dn_spec_state/dn_spec_conv while
// leaving dn_state_live/dn_conv_live untouched at pos, we advance dn_conv_live
// in O(1) (3 row copies) and replay only the accepted DeltaNet recurrence steps
// directly into dn_state_live (zero 50 MiB state copies!).
static void model_spec_rollback(unsigned accept_steps) {
  if (!accept_steps || accept_steps > QWEN_SPEC_ROLLBACK_SLOTS)
    fail();
  for (unsigned lin = 0; lin < QWEN_LIN_LAYERS; lin++) {
    // Advance 3-slot depthwise conv1d ring buffer by accept_steps tokens in O(1).
    float *cs =
        dn_conv_live + (size_t)lin * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
    float *cs0 = cs;
    float *cs1 = cs + QWEN_SSM_CONV_DIM;
    float *cs2 = cs + QWEN_SSM_CONV_DIM * 2u;
    const float *raw_base =
        spec_qkv_raw +
        (size_t)lin * QWEN_SPEC_ROLLBACK_SLOTS * QWEN_SSM_CONV_DIM;
    const size_t row_bytes = QWEN_SSM_CONV_DIM * sizeof(float);
    if (accept_steps == 1u) {
      copy_bytes_single(cs0, cs1, row_bytes);
      copy_bytes_single(cs1, cs2, row_bytes);
      copy_bytes_single(cs2, raw_base, row_bytes);
    } else if (accept_steps == 2u) {
      copy_bytes_single(cs0, cs2, row_bytes);
      copy_bytes_single(cs1, raw_base, row_bytes);
      copy_bytes_single(cs2, raw_base + QWEN_SSM_CONV_DIM, row_bytes);
    } else {
      copy_bytes_single(
          cs0, raw_base + (size_t)(accept_steps - 3u) * QWEN_SSM_CONV_DIM,
          row_bytes);
      copy_bytes_single(
          cs1, raw_base + (size_t)(accept_steps - 2u) * QWEN_SSM_CONV_DIM,
          row_bytes);
      copy_bytes_single(
          cs2, raw_base + (size_t)(accept_steps - 1u) * QWEN_SSM_CONV_DIM,
          row_bytes);
    }
    // Replay DeltaNet recurrence only (zero matmuls, zero q*M) for accept_steps.
    dn_replay_lin_idx = lin;
    dn_replay_steps = accept_steps;
    run_parallel(deltanet_replay_worker);
  }
}

static void model_forward_batch_spec(const unsigned *tokens, unsigned batch_n,
                                     unsigned start_pos, unsigned *argmax_out,
                                     int *nan_out, float *slot0_logits,
                                     int ignore_eos) {
  if (batch_n < 2u || batch_n > QWEN_SPEC_MAX_BATCH)
    fail();
  qwen_spec_record = 1;
  model_forward_batch(tokens, batch_n, start_pos);
  qwen_spec_record = 0;
  qwen_rms_prep_batch(tensor_f32(qwen_output_norm), batch_n, 0, 1);
  matvec_batch_lm_head_prepared(qwen_embeddings, batch_n, argmax_out, nan_out,
                                slot0_logits, ignore_eos);
}
#endif // AIAH_ENABLE_BATCH_PREFILL

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#endif
