#ifndef AIAH_METAL_KERNEL_QWEN35_C
#define AIAH_METAL_KERNEL_QWEN35_C

#include "quant.h"
#include "batch_slots.h"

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
  QWEN_EOS_ENDOFTEXT = AIAH_EOS_ID_0,
  QWEN_EOS_IM_END = AIAH_EOS_ID_1,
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

enum {
  QWEN_SSM_CONV_STRIDE = QWEN_SSM_CONV_DIM + 16,              // 8208 (+64 B vs 32 KiB L1d alias)
  QWEN_Q_FULL_STRIDE = QWEN_HEADS * QWEN_HEAD_DIM * 2 + 16,   // 8208 (+64 B vs 32 KiB L1d alias)
  QWEN_SSM_VAL_STRIDE = QWEN_SSM_VAL_DIM + 16,                // 4112 (+64 B vs 16 KiB L1d alias)
  QWEN_DN_STRIP = 128,
};

typedef union {
  float qkv[AIAH_PREFILL_BATCH][QWEN_SSM_CONV_STRIDE];
  float q_full[AIAH_PREFILL_BATCH][QWEN_Q_FULL_STRIDE];
  float ffn_gate[AIAH_PREFILL_BATCH][QWEN_FFN];
  float dn_raw_tid[MAX_WORKERS + 1u][4][AIAH_PREFILL_BATCH][QWEN_SSM_STATE];
} QwenScratchA;

typedef union {
  struct {
    float z[AIAH_PREFILL_BATCH][QWEN_SSM_VAL_STRIDE];
    float dn_out[AIAH_PREFILL_BATCH][QWEN_SSM_VAL_STRIDE];
  } lin;
  struct {
    float q[AIAH_PREFILL_BATCH][QWEN_HEADS * QWEN_HEAD_DIM];
  } full;
} QwenScratchB;

typedef union {
  float qkv_conv[AIAH_PREFILL_BATCH][QWEN_SSM_CONV_STRIDE];
  struct {
    float k[AIAH_PREFILL_BATCH][QWEN_KV_DIM];
    float v[AIAH_PREFILL_BATCH][QWEN_KV_DIM];
    float attended[AIAH_PREFILL_BATCH][QWEN_HEADS * QWEN_HEAD_DIM];
  } full;
  struct {
    float z[MAX_WORKERS + 1u][2][AIAH_PREFILL_BATCH][QWEN_SSM_STATE];
    float v1[MAX_WORKERS + 1u][AIAH_PREFILL_BATCH][QWEN_SSM_STATE];
  } dn_tid;
} QwenScratchC;

#if AIAH_DEF_QWEN35
static QwenLayer qwen_layers[QWEN_LAYERS];
AIAH_API Tensor qwen_embeddings;
static Tensor qwen_output_norm;
static uint64_t qwen_embd_end_off;
static uint64_t qwen_layer_end_off[QWEN_LAYERS];
static uint64_t qwen_lm_head_end_off;

static inline uint64_t qwen_tensor_end_rel_off(Tensor t) {
  if (!t.width || !t.rows)
    return 0ull;
  uint64_t bytes = (uint64_t)t.rows * (uint64_t)tensor_row_bytes(t.width, t.type);
  return t.offset + bytes;
}

static inline void qwen_update_max_off(uint64_t *dst, Tensor t) {
  uint64_t e = qwen_tensor_end_rel_off(t);
  if (e > *dst)
    *dst = e;
}

// Compact BSS activation scratch (~6.8 MiB total — well under 56 MiB limit).
// Single-token decode aliases batch slot [0] so zero duplicate memory is used.
AIAH_API float x_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN]
    __attribute__((aligned(64)));
AIAH_API float normed_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN]
    __attribute__((aligned(64)));
AIAH_API float tmp_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN]
    __attribute__((aligned(64)));

AIAH_API QwenScratchA qwen_scratch_a __attribute__((aligned(64)));
AIAH_API QwenScratchB qwen_scratch_b __attribute__((aligned(64)));
AIAH_API QwenScratchC qwen_scratch_c __attribute__((aligned(64)));

static float beta_raw_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float alpha_raw_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float dn_beta_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
static float dn_gexp_batch[AIAH_PREFILL_BATCH][QWEN_SSM_V_HEADS]
    __attribute__((aligned(64)));
AIAH_API float rope_inv_freq[QWEN_ROPE_HALF];
AIAH_API float rope_cos_batch[AIAH_PREFILL_BATCH][QWEN_ROPE_HALF]
    __attribute__((aligned(64)));
AIAH_API float rope_sin_batch[AIAH_PREFILL_BATCH][QWEN_ROPE_HALF]
    __attribute__((aligned(64)));
// Per-vCPU contiguous 128-token DeltaNet packing buffers (q, k, v + out):
// eliminates exact 32 KiB power-of-2 L1d conflict misses on qkv_conv[b],
// keeps Call 4 (68 uncached prefill tokens) to a single 48 MiB state pass,
// keeps deltanet_step_head_batch_strip_avx512 stack frame < 1 KiB, and reuses
// packed (q, k) across both V-heads (h0, h1) sharing each K-head kh.
static float dn_qkv_pack[MAX_WORKERS + 1u][3][QWEN_DN_STRIP][QWEN_SSM_STATE]
    __attribute__((aligned(64)));
static float dn_out_pack[MAX_WORKERS + 1u][QWEN_DN_STRIP][QWEN_SSM_STATE]
    __attribute__((aligned(64)));
AIAH_API float vocab_logits[QWEN_VOCAB] __attribute__((aligned(64)));
#else
extern Tensor qwen_embeddings;
extern float x_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN];
extern float normed_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN];
extern float tmp_batch[AIAH_PREFILL_BATCH][QWEN_HIDDEN];
extern QwenScratchA qwen_scratch_a;
extern QwenScratchB qwen_scratch_b;
extern QwenScratchC qwen_scratch_c;
extern float rope_inv_freq[QWEN_ROPE_HALF];
extern float rope_cos_batch[AIAH_PREFILL_BATCH][QWEN_ROPE_HALF];
extern float rope_sin_batch[AIAH_PREFILL_BATCH][QWEN_ROPE_HALF];
extern float vocab_logits[QWEN_VOCAB];
#endif

#define x_buf (x_batch[0])
#define normed_buf (normed_batch[0])
#define tmp_buf (tmp_batch[0])
#define qkv_buf (qwen_scratch_a.qkv[0])
#define q_full_buf (qwen_scratch_a.q_full[0])
#define ffn_gate_buf (qwen_scratch_a.ffn_gate[0])
#define z_buf (qwen_scratch_b.lin.z[0])
#define dn_out_buf (qwen_scratch_b.lin.dn_out[0])
#define q_buf (qwen_scratch_b.full.q[0])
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
  QWEN_SPEC_MAX_BATCH = 64,
  QWEN_SPEC_ROLLBACK_SLOTS = 63,
  QWEN_SPEC_SAVE_SLOTS = QWEN_SPEC_MAX_BATCH,
  QWEN_SPEC_WINDOW_SLOTS = 12, // Pinned to metal-prefix-v6 ABI (68.25 MiB spec window)
  QWEN_SPEC_CONV_DIM = QWEN_SSM_KEY_DIM + QWEN_SSM_VAL_DIM, // 6144 (k + v only)
  QWEN_RAM_CACHE_SLOTS = 8,
  QWEN_RAM_CACHE_MAX_TOKENS = 1024
};
#if AIAH_DEF_QWEN35
static uint16_t *kv_keys[QWEN_FULL_LAYERS];
static uint16_t *kv_vals[QWEN_FULL_LAYERS];
static float *dn_state_live;  // [24][32][128][128] = 48 MiB
static float *dn_conv_live;   // [24][3][8192]      = 2.25 MiB
// A7 zero-copy DeltaNet restore: when non-NULL, the first DeltaNet forward pass
// reads directly from the checkpoint slot and writes to dn_state_live/dn_conv_live.
static const float *dn_restore_state_src;
static const float *dn_restore_conv_src;
static uint8_t *dn_checkpoint_ptr;
static float *attn_scores_scratch;    // [QWEN_HEADS][active_context]
static float *spec_qkv_raw_bank[2];   // [24][64][8192] = 48.0 MiB each
static float *spec_qkv_conv_bank[2];  // [24][64][6144] = 36.0 MiB each (k + v)
static uint8_t *ram_slot_kv[QWEN_RAM_CACHE_SLOTS];
static uint8_t *ram_slot_dn[QWEN_RAM_CACHE_SLOTS];
static int qwen_ram_cache_ready;
static float spec_beta_save[2][QWEN_LIN_LAYERS][QWEN_SPEC_SAVE_SLOTS]
                           [QWEN_SSM_V_HEADS] __attribute__((aligned(64)));
static float spec_gexp_save[2][QWEN_LIN_LAYERS][QWEN_SPEC_SAVE_SLOTS]
                           [QWEN_SSM_V_HEADS] __attribute__((aligned(64)));
static unsigned dn_spec_cur_bank;
static unsigned dn_pending_replay_steps;
static unsigned dn_pending_replay_bank;
static unsigned dn_spec_last_batch_n;
static int qwen_spec_record;
static unsigned qwen_active_context;
// Optional MTP post-output_norm hidden-state capture buffer (FP16 [pos][2560]).
// NULL when MTP is disabled -> single untaken branch, zero overhead.
AIAH_API uint16_t *qwen_capture_h_f16;
AIAH_API unsigned qwen_capture_h_max;
AIAH_API uint16_t *qwen_multireq_capture_h_f16[AIAH_MAX_CONCURRENT_REQS];
#if AIAH_ENABLE_BATCH_PREFILL && !defined(AIAH_HOST_TEST)
// +64 B (+16 floats) stagger per head eliminates 16-way L1d set conflicts
// across the 16 score streams (4112 * 4 = 16,448 B vs exact 16 KiB alias).
enum { QWEN_FA4_MAX_LEN = 4096, QWEN_FA4_STRIDE = 4112 };
static float fa4_scores[MAX_WORKERS][4][4][QWEN_FA4_STRIDE]
    __attribute__((aligned(64)));
#endif
#else
extern uint16_t *qwen_capture_h_f16;
extern unsigned qwen_capture_h_max;
extern uint16_t *qwen_multireq_capture_h_f16[AIAH_MAX_CONCURRENT_REQS];
#endif

#define QWEN_DN_STATE_ELEMS                                                    \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE)
#define QWEN_DN_CONV_ELEMS                                                     \
  ((size_t)QWEN_LIN_LAYERS * (QWEN_SSM_CONV_K - 1) * QWEN_SSM_CONV_DIM)
#define QWEN_DN_STATE_BYTES (QWEN_DN_STATE_ELEMS * sizeof(float))
#define QWEN_DN_CONV_BYTES (QWEN_DN_CONV_ELEMS * sizeof(float))
#define QWEN_CHECKPOINT_BYTES (QWEN_DN_STATE_BYTES + QWEN_DN_CONV_BYTES)
#define QWEN_SPEC_QKV_BYTES                                                    \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SPEC_WINDOW_SLOTS * QWEN_SSM_CONV_DIM *      \
   sizeof(float))
#define QWEN_SPEC_RAW_BANK_BYTES                                               \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SPEC_SAVE_SLOTS * QWEN_SSM_CONV_DIM *        \
   sizeof(float))
#define QWEN_SPEC_CONV_BANK_BYTES                                              \
  ((size_t)QWEN_LIN_LAYERS * QWEN_SPEC_SAVE_SLOTS * QWEN_SPEC_CONV_DIM *       \
   sizeof(float))
#define QWEN_SPEC_BANK_BYTES                                                   \
  (QWEN_SPEC_RAW_BANK_BYTES + QWEN_SPEC_CONV_BANK_BYTES)
#define QWEN_SPEC_TAIL_BYTES                                                   \
  (QWEN_SPEC_CONV_BANK_BYTES + QWEN_SPEC_BANK_BYTES)
#define QWEN_SPEC_WINDOW_BYTES                                                 \
  (QWEN_CHECKPOINT_BYTES + QWEN_SPEC_QKV_BYTES * 2u)
_Static_assert(QWEN_SPEC_RAW_BANK_BYTES <= QWEN_SPEC_WINDOW_BYTES,
               "Spec replay raw bank 0 must fit inside 68.25 MiB spec window");
_Static_assert(2u * QWEN_SPEC_MAX_BATCH <= QWEN_DN_STRIP,
               "dn_qkv_pack must hold current + pending spec replay slots");
_Static_assert(QWEN_SPEC_MAX_BATCH <= QUANT_SPEC_MAX_BATCH,
               "QWEN_SPEC_MAX_BATCH must fit in QUANT_SPEC_MAX_BATCH");
_Static_assert(QWEN_SPEC_MAX_BATCH <= AIAH_PREFILL_BATCH,
               "QWEN_SPEC_MAX_BATCH must fit in AIAH_PREFILL_BATCH");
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

static inline int qwen_is_q6k_type(uint32_t type) {
  return type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4;
}

static inline int qwen_is_q8k_act_type(uint32_t type) {
  return type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4 ||
         type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K;
}

static inline int model_end_of_generation(unsigned id) {
  return aiah_is_eos_id(id);
}

static inline unsigned model_vocab_size(void) { return QWEN_VOCAB; }

#if AIAH_DEF_QWEN35
#if AIAH_ENABLE_BATCH_PREFILL
AIAH_API void model_dn_flush_pending(void);
#endif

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
    qwen_update_max_off(&qwen_layer_end_off[n], t);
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
    if (str_equals(name, "token_embd.weight")) {
      qwen_embeddings = t;
      qwen_embd_end_off = qwen_tensor_end_rel_off(t);
      qwen_update_max_off(&qwen_lm_head_end_off, t);
      return;
    }
    if (str_equals(name, "output_norm.weight")) {
      qwen_output_norm = t;
      qwen_update_max_off(&qwen_lm_head_end_off, t);
      return;
    }
  }
#undef BIND_W
#undef BIND_EXACT
  fail();
}

AIAH_API void model_index(void) {
  gguf_cursor = 0;
  qwen_embd_end_off = 0ull;
  qwen_lm_head_end_off = 0ull;
  for (unsigned il = 0u; il < QWEN_LAYERS; il++)
    qwen_layer_end_off[il] = 0ull;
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
    if (tensor_row_bytes_safe(t.width, t.type) == 0u)
      fail();
    if (t.type == GGML_TYPE_Q6_K_TILE4 &&
        ((t.rows & 3u) != 0u || (t.width & 255u) != 0u))
      fail();
    qwen_register_tensor(name, t);
  }
  uint64_t data_off = (gguf_cursor + 31ull) & ~31ull;
  weights_base = model_mem + data_off;
  if (qwen_embd_end_off)
    qwen_embd_end_off += data_off;
  if (qwen_lm_head_end_off)
    qwen_lm_head_end_off += data_off;
  for (unsigned il = 0u; il < QWEN_LAYERS; il++) {
    if (qwen_layer_end_off[il])
      qwen_layer_end_off[il] += data_off;
  }

  for (unsigned d = 0; d < QWEN_ROPE_HALF; d++) {
    rope_inv_freq[d] =
        power_d(QWEN_ROPE_THETA, -(double)(2u * d) / (double)QWEN_ROPE_DIM);
  }
}

static size_t qwen_fault_embd_bytes;
static unsigned qwen_fault_embd_chunks;

static void qwen_fault_worker(void) {
  const size_t chunk_bytes = 16u * 1024u * 1024u;
  unsigned embd_chunks = qwen_fault_embd_chunks;
  unsigned total = embd_chunks + QWEN_LAYERS;
  const volatile uint8_t *embd_p = weights_base + qwen_embeddings.offset;
  size_t embd_total = qwen_fault_embd_bytes;
  for (;;) {
    unsigned i = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (i >= total)
      break;
    if (i < embd_chunks) {
      size_t s = (size_t)i * chunk_bytes;
      size_t e = s + chunk_bytes;
      if (e > embd_total)
        e = embd_total;
      for (size_t off = s; off < e; off += 2097152u)
        (void)embd_p[off];
      if (e > s)
        (void)embd_p[e - 1u];
      continue;
    }
    unsigned li = i - embd_chunks;
    const QwenLayer *l = &qwen_layers[li];
    if (qwen_is_full_layer(li)) {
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

AIAH_API void model_fault_weights(void) {
  if (__builtin_expect(stream_weights_is_active(), 0))
    return;
  const size_t chunk_bytes = 16u * 1024u * 1024u;
  if (qwen_embeddings.width && qwen_embeddings.rows) {
    qwen_fault_embd_bytes =
        (size_t)qwen_embeddings.rows *
        tensor_row_bytes(qwen_embeddings.width, qwen_embeddings.type);
    qwen_fault_embd_chunks =
        (unsigned)((qwen_fault_embd_bytes + chunk_bytes - 1u) / chunk_bytes);
  } else {
    qwen_fault_embd_bytes = 0u;
    qwen_fault_embd_chunks = 0u;
  }
  run_parallel(qwen_fault_worker);
}

static int qwen_default_u8_act;
static int qwen_lm_head_u8_toggle;

AIAH_API void model_init_cache(uintptr_t storage_base, size_t storage_capacity,
                               unsigned ctx) {
  int all_k_q6k = qwen_is_q6k_type(qwen_embeddings.type);
  for (unsigned il = 0u; il < QWEN_LAYERS && all_k_q6k; il++) {
    const QwenLayer *l = &qwen_layers[il];
    if (l->ffn_gate.type == GGML_TYPE_Q4_K ||
        l->ffn_gate.type == GGML_TYPE_Q5_K ||
        l->ffn_up.type == GGML_TYPE_Q4_K ||
        l->ffn_up.type == GGML_TYPE_Q5_K ||
        l->ffn_down.type == GGML_TYPE_Q4_K ||
        l->ffn_down.type == GGML_TYPE_Q5_K) {
      all_k_q6k = 0;
    } else if (qwen_is_full_layer(il)) {
      if (l->attn_q.type == GGML_TYPE_Q4_K ||
          l->attn_q.type == GGML_TYPE_Q5_K ||
          l->attn_k.type == GGML_TYPE_Q4_K ||
          l->attn_k.type == GGML_TYPE_Q5_K ||
          l->attn_v.type == GGML_TYPE_Q4_K ||
          l->attn_v.type == GGML_TYPE_Q5_K ||
          l->attn_output.type == GGML_TYPE_Q4_K ||
          l->attn_output.type == GGML_TYPE_Q5_K) {
        all_k_q6k = 0;
      }
    } else {
      if (l->attn_qkv.type == GGML_TYPE_Q4_K ||
          l->attn_qkv.type == GGML_TYPE_Q5_K ||
          l->attn_gate.type == GGML_TYPE_Q4_K ||
          l->attn_gate.type == GGML_TYPE_Q5_K ||
          l->ssm_beta.type == GGML_TYPE_Q4_K ||
          l->ssm_beta.type == GGML_TYPE_Q5_K ||
          l->ssm_alpha.type == GGML_TYPE_Q4_K ||
          l->ssm_alpha.type == GGML_TYPE_Q5_K ||
          l->ssm_out.type == GGML_TYPE_Q4_K ||
          l->ssm_out.type == GGML_TYPE_Q5_K) {
        all_k_q6k = 0;
      }
    }
  }
  int u8_hw = (use_avx512_vnni || (use_avx2 && use_fma && use_f16c)) ? 1 : 0;
  qwen_default_u8_act = (u8_hw && all_k_q6k) ? 1 : 0;
  qwen_lm_head_u8_toggle =
      (u8_hw && !all_k_q6k && qwen_is_q6k_type(qwen_embeddings.type)) ? 1 : 0;
  quant_batch_u8_act = qwen_default_u8_act;
  dn_restore_state_src = (const float *)0;
  dn_restore_conv_src = (const float *)0;
  dn_spec_cur_bank = 0u;
  dn_pending_replay_steps = 0u;
  dn_pending_replay_bank = 0u;
  dn_spec_last_batch_n = 0u;
  size_t need = qwen_total_cache_bytes(ctx);
  size_t spec_tail_bytes = QWEN_SPEC_TAIL_BYTES;
  if (need + spec_tail_bytes > storage_capacity)
    fail();
  qwen_active_context = ctx;
  uintptr_t ptr = storage_base;
  uintptr_t end_limit = storage_base + storage_capacity;
#ifndef AIAH_HOST_TEST
  if (storage_base >= (uintptr_t)CACHE_STORAGE_BASE &&
      end_limit > (uintptr_t)CACHE_ALIAS_END)
    fail();
#endif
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
  // Split-bank K64 layout: carve spec_qkv_raw_bank[0] (48.0 MiB for 64 slots)
  // inside the pinned 68.25 MiB spec window (20.25 MiB spare), keeping ptr at
  // the exact same metal-prefix-v6 byte offset for ram_slot_kv[] / ram_slot_dn[].
  size_t spec_window_bytes = QWEN_SPEC_WINDOW_BYTES;
  spec_qkv_raw_bank[0] = (float *)ptr;
  if (QWEN_SPEC_RAW_BANK_BYTES > spec_window_bytes)
    fail();
  ptr += spec_window_bytes;

  // Optional 8 extra in-RAM prefix cache slots (demand-paged: zero memory fault
  // unless actually used by a warm guest). Never cleared across requests.
  size_t ram_cache_bytes = (size_t)QWEN_RAM_CACHE_SLOTS * QWEN_RAM_SLOT_BYTES;
  if (need + ram_cache_bytes + spec_tail_bytes <= storage_capacity) {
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

  // Place spec_qkv_conv_bank[0] (36.0 MiB) + spec_qkv_raw_bank[1] (48.0 MiB) +
  // spec_qkv_conv_bank[1] (36.0 MiB) = 120.0 MiB immediately after
  // ram_slot_dn[7] in the free tail (1,852.75 + 120.0 = 1,972.75 MiB <=
  // 1,983.996 MiB even at max ctx = 32768), preserving bit-exact
  // metal-prefix-v6 offsets.
  if (ptr > end_limit || spec_tail_bytes > (size_t)(end_limit - ptr))
    fail();
  spec_qkv_conv_bank[0] = (float *)ptr;
  ptr += QWEN_SPEC_CONV_BANK_BYTES;
  spec_qkv_raw_bank[1] = (float *)ptr;
  ptr += QWEN_SPEC_RAW_BANK_BYTES;
  spec_qkv_conv_bank[1] = (float *)ptr;
  ptr += QWEN_SPEC_CONV_BANK_BYTES;

  // Zero live DeltaNet recurrent state and conv1d history buffer (parallel AVX-512).
  zero_checkpoint_bytes(dn_state_live, QWEN_DN_STATE_BYTES);
  zero_checkpoint_bytes(dn_conv_live, QWEN_DN_CONV_BYTES);
}

AIAH_API void model_checkpoint(int restore) {
  if (restore) {
    // Discard any un-flushed speculative replay and defer read of 50.25 MiB
    // DeltaNet checkpoint until first DeltaNet forward pass.
    dn_pending_replay_steps = 0u;
    dn_restore_state_src = (const float *)dn_checkpoint_ptr;
    dn_restore_conv_src =
        (const float *)(dn_checkpoint_ptr + QWEN_DN_STATE_BYTES);
  } else {
#if AIAH_ENABLE_BATCH_PREFILL
    if (dn_pending_replay_steps)
      model_dn_flush_pending();
#endif
    const void *cur_s = dn_restore_state_src
                            ? (const void *)dn_restore_state_src
                            : (const void *)dn_state_live;
    const void *cur_c = dn_restore_conv_src
                            ? (const void *)dn_restore_conv_src
                            : (const void *)dn_conv_live;
    if (cur_s != (const void *)dn_checkpoint_ptr) {
      copy_checkpoint_bytes(dn_checkpoint_ptr, cur_s, QWEN_DN_STATE_BYTES);
      copy_checkpoint_bytes(dn_checkpoint_ptr + QWEN_DN_STATE_BYTES, cur_c,
                            QWEN_DN_CONV_BYTES);
    }
  }
}

static uint8_t *kv_slot_copy_base;
static size_t kv_slot_copy_slice;
static int kv_slot_copy_restore;

static void qwen_kv_slot_copy_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  uint8_t *slot_kv = kv_slot_copy_base;
  size_t head_slice = kv_slot_copy_slice;
  int restore = kv_slot_copy_restore;
  size_t head_live_stride = (size_t)qwen_active_context * QWEN_HEAD_DIM;
  size_t head_ram_stride =
      (size_t)QWEN_RAM_CACHE_MAX_TOKENS * QWEN_HEAD_DIM * sizeof(uint16_t);
  const unsigned total = QWEN_FULL_LAYERS * QWEN_KV_HEADS * 2u; // 64 slices
  for (unsigned idx = tid; idx < total; idx += nw) {
    unsigned i = idx >> 3;
    unsigned kvh = (idx >> 1) & 3u;
    unsigned is_v = idx & 1u;
    uint16_t *live_p =
        (is_v ? kv_vals[i] : kv_keys[i]) + (size_t)kvh * head_live_stride;
    uint8_t *ram_p = slot_kv +
                     (size_t)(2u * i + is_v) * QWEN_RAM_SLOT_KV_STRIDE +
                     (size_t)kvh * head_ram_stride;
    if (restore)
      copy_bytes_single(live_p, ram_p, head_slice);
    else
      copy_bytes_single(ram_p, live_p, head_slice);
  }
}

AIAH_API void model_checkpoint_slot(int restore, unsigned slot,
                                    unsigned tokens) {
  if (slot == 0u) {
    model_checkpoint(restore);
    return;
  }
  if (!qwen_ram_cache_ready || slot > QWEN_RAM_CACHE_SLOTS || !tokens ||
      tokens > QWEN_RAM_CACHE_MAX_TOKENS || tokens > qwen_active_context) {
    fail();
  }
  unsigned idx = slot - 1u;
  uint8_t *slot_kv = ram_slot_kv[idx];
  uint8_t *slot_dn = ram_slot_dn[idx];
  // Single parallel dispatch across all 64 KV head slices (4x speedup).
  kv_slot_copy_base = slot_kv;
  kv_slot_copy_slice = (size_t)tokens * QWEN_HEAD_DIM * sizeof(uint16_t);
  kv_slot_copy_restore = restore;
  run_parallel_tid(qwen_kv_slot_copy_worker);
  if (restore) {
    dn_pending_replay_steps = 0u;
    dn_restore_state_src = (const float *)slot_dn;
    dn_restore_conv_src = (const float *)(slot_dn + QWEN_DN_STATE_BYTES);
  } else {
#if AIAH_ENABLE_BATCH_PREFILL
    if (dn_pending_replay_steps)
      model_dn_flush_pending();
#endif
    const void *cur_s = dn_restore_state_src
                            ? (const void *)dn_restore_state_src
                            : (const void *)dn_state_live;
    const void *cur_c = dn_restore_conv_src
                            ? (const void *)dn_restore_conv_src
                            : (const void *)dn_conv_live;
    if (cur_s != (const void *)slot_dn) {
      copy_checkpoint_bytes(slot_dn, cur_s, QWEN_DN_STATE_BYTES);
      copy_checkpoint_bytes(slot_dn + QWEN_DN_STATE_BYTES, cur_c,
                            QWEN_DN_CONV_BYTES);
    }
  }
}

AIAH_API void model_checkpoint_slot_kv_only(unsigned slot, unsigned tokens) {
  if (!qwen_ram_cache_ready || !slot || slot > QWEN_RAM_CACHE_SLOTS ||
      !tokens || tokens > QWEN_RAM_CACHE_MAX_TOKENS ||
      tokens > qwen_active_context) {
    fail();
  }
  unsigned idx = slot - 1u;
  kv_slot_copy_base = ram_slot_kv[idx];
  kv_slot_copy_slice = (size_t)tokens * QWEN_HEAD_DIM * sizeof(uint16_t);
  kv_slot_copy_restore = 0;
  run_parallel_tid(qwen_kv_slot_copy_worker);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet single-head recurrence (register-resident 128x128 state step)
// ---------------------------------------------------------------------------
static void deltanet_step_head_scalar(const float *M_src, float *M_dst,
                                      const float *qh, const float *kh_p,
                                      const float *vh, float g_exp, float beta,
                                      float *out_h) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    float pred = 0.0f;
    for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
      float s = srow[i] * g_exp;
      drow[i] = s;
      pred += s * kh_p[i];
    }
    float delta_j = (vh[j] - pred) * beta;
    float out_j = 0.0f;
    for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
      float s = drow[i] + delta_j * kh_p[i];
      drow[i] = s;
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

// 0-ULP exact 2-row 128-float decay + K-dot matching AVX-512 ((p0+p1)+(p2+p3))
// pairwise 16-lane reduction tree with <= 14 YMMs (0 spills).
__attribute__((always_inline, target("avx2,fma"))) static inline void
dn_decay_pred_2rows_avx2(float *__restrict__ rbuf0, float *__restrict__ rbuf1,
                         const float *__restrict__ kh_p, __m256 vg,
                         float *pred0_out, float *pred1_out) {
  __m256 h0_lo = _mm256_setzero_ps(), h0_hi = _mm256_setzero_ps();
  __m256 h1_lo = _mm256_setzero_ps(), h1_hi = _mm256_setzero_ps();
  __m256 acc0_lo = _mm256_setzero_ps(), acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps(), acc1_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
  for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 64u) {
    __m256 kv = _mm256_loadu_ps(kh_p + off + 0u);
    __m256 s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 0u), vg);
    __m256 s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 0u), vg);
    _mm256_store_ps(rbuf0 + off + 0u, s0);
    _mm256_store_ps(rbuf1 + off + 0u, s1);
    __m256 p0_lo = _mm256_mul_ps(s0, kv);
    __m256 q0_lo = _mm256_mul_ps(s1, kv);

    kv = _mm256_loadu_ps(kh_p + off + 16u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 16u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 16u), vg);
    _mm256_store_ps(rbuf0 + off + 16u, s0);
    _mm256_store_ps(rbuf1 + off + 16u, s1);
    p0_lo = _mm256_fmadd_ps(s0, kv, p0_lo);
    q0_lo = _mm256_fmadd_ps(s1, kv, q0_lo);

    kv = _mm256_loadu_ps(kh_p + off + 8u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 8u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 8u), vg);
    _mm256_store_ps(rbuf0 + off + 8u, s0);
    _mm256_store_ps(rbuf1 + off + 8u, s1);
    __m256 p0_hi = _mm256_mul_ps(s0, kv);
    __m256 q0_hi = _mm256_mul_ps(s1, kv);

    kv = _mm256_loadu_ps(kh_p + off + 24u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 24u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 24u), vg);
    _mm256_store_ps(rbuf0 + off + 24u, s0);
    _mm256_store_ps(rbuf1 + off + 24u, s1);
    p0_hi = _mm256_fmadd_ps(s0, kv, p0_hi);
    q0_hi = _mm256_fmadd_ps(s1, kv, q0_hi);

    kv = _mm256_loadu_ps(kh_p + off + 32u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 32u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 32u), vg);
    _mm256_store_ps(rbuf0 + off + 32u, s0);
    _mm256_store_ps(rbuf1 + off + 32u, s1);
    __m256 p1_lo = _mm256_mul_ps(s0, kv);
    __m256 q1_lo = _mm256_mul_ps(s1, kv);

    kv = _mm256_loadu_ps(kh_p + off + 48u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 48u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 48u), vg);
    _mm256_store_ps(rbuf0 + off + 48u, s0);
    _mm256_store_ps(rbuf1 + off + 48u, s1);
    p1_lo = _mm256_fmadd_ps(s0, kv, p1_lo);
    q1_lo = _mm256_fmadd_ps(s1, kv, q1_lo);
    p0_lo = _mm256_add_ps(p0_lo, p1_lo);
    q0_lo = _mm256_add_ps(q0_lo, q1_lo);

    kv = _mm256_loadu_ps(kh_p + off + 40u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 40u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 40u), vg);
    _mm256_store_ps(rbuf0 + off + 40u, s0);
    _mm256_store_ps(rbuf1 + off + 40u, s1);
    __m256 p1_hi = _mm256_mul_ps(s0, kv);
    __m256 q1_hi = _mm256_mul_ps(s1, kv);

    kv = _mm256_loadu_ps(kh_p + off + 56u);
    s0 = _mm256_mul_ps(_mm256_load_ps(rbuf0 + off + 56u), vg);
    s1 = _mm256_mul_ps(_mm256_load_ps(rbuf1 + off + 56u), vg);
    _mm256_store_ps(rbuf0 + off + 56u, s0);
    _mm256_store_ps(rbuf1 + off + 56u, s1);
    p1_hi = _mm256_fmadd_ps(s0, kv, p1_hi);
    q1_hi = _mm256_fmadd_ps(s1, kv, q1_hi);
    p0_hi = _mm256_add_ps(p0_hi, p1_hi);
    q0_hi = _mm256_add_ps(q0_hi, q1_hi);

    if (off == 0u) {
      h0_lo = p0_lo;
      h0_hi = p0_hi;
      h1_lo = q0_lo;
      h1_hi = q0_hi;
    } else {
      acc0_lo = _mm256_add_ps(h0_lo, p0_lo);
      acc0_hi = _mm256_add_ps(h0_hi, p0_hi);
      acc1_lo = _mm256_add_ps(h1_lo, q0_lo);
      acc1_hi = _mm256_add_ps(h1_hi, q0_hi);
    }
  }
  *pred0_out = hsum8_ps(_mm256_add_ps(acc0_lo, acc0_hi));
  *pred1_out = hsum8_ps(_mm256_add_ps(acc1_lo, acc1_hi));
}

// 0-ULP exact 2-row 128-float state update + Q-dot matching AVX-512
// ((or0+or1)+(or2+or3)) pairwise 16-lane reduction tree with <= 15 YMMs.
__attribute__((always_inline, target("avx2,fma"))) static inline void
dn_update_out_2rows_avx2(float *__restrict__ rbuf0, float *__restrict__ rbuf1,
                         const float *__restrict__ kh_p,
                         const float *__restrict__ qh, __m256 vd0, __m256 vd1,
                         float *out0_p, float *out1_p) {
  __m256 h0_lo = _mm256_setzero_ps(), h0_hi = _mm256_setzero_ps();
  __m256 h1_lo = _mm256_setzero_ps(), h1_hi = _mm256_setzero_ps();
  __m256 acc0_lo = _mm256_setzero_ps(), acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps(), acc1_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
  for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 64u) {
    __m256 kv = _mm256_load_ps(kh_p + off + 0u);
    __m256 s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 0u));
    __m256 s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 0u));
    _mm256_store_ps(rbuf0 + off + 0u, s0);
    _mm256_store_ps(rbuf1 + off + 0u, s1);
    kv = _mm256_load_ps(qh + off + 0u);
    __m256 p0_lo = _mm256_mul_ps(s0, kv);
    __m256 q0_lo = _mm256_mul_ps(s1, kv);

    kv = _mm256_load_ps(kh_p + off + 16u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 16u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 16u));
    _mm256_store_ps(rbuf0 + off + 16u, s0);
    _mm256_store_ps(rbuf1 + off + 16u, s1);
    kv = _mm256_load_ps(qh + off + 16u);
    p0_lo = _mm256_fmadd_ps(s0, kv, p0_lo);
    q0_lo = _mm256_fmadd_ps(s1, kv, q0_lo);

    kv = _mm256_load_ps(kh_p + off + 8u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 8u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 8u));
    _mm256_store_ps(rbuf0 + off + 8u, s0);
    _mm256_store_ps(rbuf1 + off + 8u, s1);
    kv = _mm256_load_ps(qh + off + 8u);
    __m256 p0_hi = _mm256_mul_ps(s0, kv);
    __m256 q0_hi = _mm256_mul_ps(s1, kv);

    kv = _mm256_load_ps(kh_p + off + 24u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 24u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 24u));
    _mm256_store_ps(rbuf0 + off + 24u, s0);
    _mm256_store_ps(rbuf1 + off + 24u, s1);
    kv = _mm256_load_ps(qh + off + 24u);
    p0_hi = _mm256_fmadd_ps(s0, kv, p0_hi);
    q0_hi = _mm256_fmadd_ps(s1, kv, q0_hi);

    kv = _mm256_load_ps(kh_p + off + 32u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 32u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 32u));
    _mm256_store_ps(rbuf0 + off + 32u, s0);
    _mm256_store_ps(rbuf1 + off + 32u, s1);
    kv = _mm256_load_ps(qh + off + 32u);
    __m256 p1_lo = _mm256_mul_ps(s0, kv);
    __m256 q1_lo = _mm256_mul_ps(s1, kv);

    kv = _mm256_load_ps(kh_p + off + 48u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 48u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 48u));
    _mm256_store_ps(rbuf0 + off + 48u, s0);
    _mm256_store_ps(rbuf1 + off + 48u, s1);
    kv = _mm256_load_ps(qh + off + 48u);
    p1_lo = _mm256_fmadd_ps(s0, kv, p1_lo);
    q1_lo = _mm256_fmadd_ps(s1, kv, q1_lo);
    p0_lo = _mm256_add_ps(p0_lo, p1_lo);
    q0_lo = _mm256_add_ps(q0_lo, q1_lo);

    kv = _mm256_load_ps(kh_p + off + 40u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 40u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 40u));
    _mm256_store_ps(rbuf0 + off + 40u, s0);
    _mm256_store_ps(rbuf1 + off + 40u, s1);
    kv = _mm256_load_ps(qh + off + 40u);
    __m256 p1_hi = _mm256_mul_ps(s0, kv);
    __m256 q1_hi = _mm256_mul_ps(s1, kv);

    kv = _mm256_load_ps(kh_p + off + 56u);
    s0 = _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + off + 56u));
    s1 = _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + off + 56u));
    _mm256_store_ps(rbuf0 + off + 56u, s0);
    _mm256_store_ps(rbuf1 + off + 56u, s1);
    kv = _mm256_load_ps(qh + off + 56u);
    p1_hi = _mm256_fmadd_ps(s0, kv, p1_hi);
    q1_hi = _mm256_fmadd_ps(s1, kv, q1_hi);
    p0_hi = _mm256_add_ps(p0_hi, p1_hi);
    q0_hi = _mm256_add_ps(q0_hi, q1_hi);

    if (off == 0u) {
      h0_lo = p0_lo;
      h0_hi = p0_hi;
      h1_lo = q0_lo;
      h1_hi = q0_hi;
    } else {
      acc0_lo = _mm256_add_ps(h0_lo, p0_lo);
      acc0_hi = _mm256_add_ps(h0_hi, p0_hi);
      acc1_lo = _mm256_add_ps(h1_lo, q0_lo);
      acc1_hi = _mm256_add_ps(h1_hi, q0_hi);
    }
  }
  *out0_p = hsum8_ps(_mm256_add_ps(acc0_lo, acc0_hi));
  *out1_p = hsum8_ps(_mm256_add_ps(acc1_lo, acc1_hi));
}

__attribute__((noinline, target("avx2,fma"))) static void
deltanet_step_head_avx2(const float *M_src, float *M_dst, const float *qh,
                        const float *kh_p, const float *vh, float g_exp,
                        float beta, float *out_h) {
  const __m256 vg = _mm256_set1_ps(g_exp);
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf = M_src + (j + 2u) * QWEN_SSM_STATE;
      __builtin_prefetch(pf + 0, 0, 2);
      __builtin_prefetch(pf + 32, 0, 2);
      __builtin_prefetch(pf + 64, 0, 2);
      __builtin_prefetch(pf + 96, 0, 2);
    }
    float rbuf[QWEN_SSM_STATE] __attribute__((aligned(32)));
    // Exact 0-ULP pairwise tree matching deltanet_step_head_avx512:
    // p0=r0*k0+r1*k1, p1=r2*k2+r3*k3, p2=r4*k4+r5*k5, p3=r6*k6+r7*k7.
    __m256 h_lo = _mm256_setzero_ps(), h_hi = _mm256_setzero_ps();
    __m256 acc_lo = _mm256_setzero_ps(), acc_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
    for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 64u) {
      __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 0u), vg);
      __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 8u), vg);
      __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 16u), vg);
      __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 24u), vg);
      _mm256_store_ps(rbuf + off + 0u, s0);
      _mm256_store_ps(rbuf + off + 8u, s1);
      _mm256_store_ps(rbuf + off + 16u, s2);
      _mm256_store_ps(rbuf + off + 24u, s3);
      __m256 p0_lo = _mm256_fmadd_ps(s2, _mm256_loadu_ps(kh_p + off + 16u),
                                     _mm256_mul_ps(s0, _mm256_loadu_ps(kh_p + off + 0u)));
      __m256 p0_hi = _mm256_fmadd_ps(s3, _mm256_loadu_ps(kh_p + off + 24u),
                                     _mm256_mul_ps(s1, _mm256_loadu_ps(kh_p + off + 8u)));

      s0 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 32u), vg);
      s1 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 40u), vg);
      s2 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 48u), vg);
      s3 = _mm256_mul_ps(_mm256_loadu_ps(srow + off + 56u), vg);
      _mm256_store_ps(rbuf + off + 32u, s0);
      _mm256_store_ps(rbuf + off + 40u, s1);
      _mm256_store_ps(rbuf + off + 48u, s2);
      _mm256_store_ps(rbuf + off + 56u, s3);
      __m256 p1_lo = _mm256_fmadd_ps(s2, _mm256_loadu_ps(kh_p + off + 48u),
                                     _mm256_mul_ps(s0, _mm256_loadu_ps(kh_p + off + 32u)));
      __m256 p1_hi = _mm256_fmadd_ps(s3, _mm256_loadu_ps(kh_p + off + 56u),
                                     _mm256_mul_ps(s1, _mm256_loadu_ps(kh_p + off + 40u)));
      p0_lo = _mm256_add_ps(p0_lo, p1_lo);
      p0_hi = _mm256_add_ps(p0_hi, p1_hi);
      if (off == 0u) {
        h_lo = p0_lo;
        h_hi = p0_hi;
      } else {
        acc_lo = _mm256_add_ps(h_lo, p0_lo);
        acc_hi = _mm256_add_ps(h_hi, p0_hi);
      }
    }
    float pred = hsum8_ps(_mm256_add_ps(acc_lo, acc_hi));
    __m256 vd = _mm256_set1_ps((vh[j] - pred) * beta);
#pragma clang loop unroll(disable)
    for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 64u) {
      __m256 s0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 0u),
                                  _mm256_load_ps(rbuf + off + 0u));
      __m256 s1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 8u),
                                  _mm256_load_ps(rbuf + off + 8u));
      __m256 s2 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 16u),
                                  _mm256_load_ps(rbuf + off + 16u));
      __m256 s3 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 24u),
                                  _mm256_load_ps(rbuf + off + 24u));
      _mm256_storeu_ps(drow + off + 0u, s0);
      _mm256_storeu_ps(drow + off + 8u, s1);
      _mm256_storeu_ps(drow + off + 16u, s2);
      _mm256_storeu_ps(drow + off + 24u, s3);
      __m256 o0_lo = _mm256_fmadd_ps(s2, _mm256_loadu_ps(qh + off + 16u),
                                     _mm256_mul_ps(s0, _mm256_loadu_ps(qh + off + 0u)));
      __m256 o0_hi = _mm256_fmadd_ps(s3, _mm256_loadu_ps(qh + off + 24u),
                                     _mm256_mul_ps(s1, _mm256_loadu_ps(qh + off + 8u)));

      s0 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 32u),
                           _mm256_load_ps(rbuf + off + 32u));
      s1 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 40u),
                           _mm256_load_ps(rbuf + off + 40u));
      s2 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 48u),
                           _mm256_load_ps(rbuf + off + 48u));
      s3 = _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + off + 56u),
                           _mm256_load_ps(rbuf + off + 56u));
      _mm256_storeu_ps(drow + off + 32u, s0);
      _mm256_storeu_ps(drow + off + 40u, s1);
      _mm256_storeu_ps(drow + off + 48u, s2);
      _mm256_storeu_ps(drow + off + 56u, s3);
      __m256 o1_lo = _mm256_fmadd_ps(s2, _mm256_loadu_ps(qh + off + 48u),
                                     _mm256_mul_ps(s0, _mm256_loadu_ps(qh + off + 32u)));
      __m256 o1_hi = _mm256_fmadd_ps(s3, _mm256_loadu_ps(qh + off + 56u),
                                     _mm256_mul_ps(s1, _mm256_loadu_ps(qh + off + 40u)));
      o0_lo = _mm256_add_ps(o0_lo, o1_lo);
      o0_hi = _mm256_add_ps(o0_hi, o1_hi);
      if (off == 0u) {
        h_lo = o0_lo;
        h_hi = o0_hi;
      } else {
        acc_lo = _mm256_add_ps(h_lo, o0_lo);
        acc_hi = _mm256_add_ps(h_hi, o0_hi);
      }
    }
    out_h[j] = hsum8_ps(_mm256_add_ps(acc_lo, acc_hi)) * QWEN_DN_SCALE;
  }
}

__attribute__((noinline, target("avx512f,fma"))) static void
deltanet_step_head_avx512(const float *M_src, float *M_dst, const float *qh,
                          const float *kh_p, const float *vh, float g_exp,
                          float beta, float *out_h) {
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
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf = M_src + (j + 2u) * QWEN_SSM_STATE;
      __builtin_prefetch(pf + 0, 1, 2);
      __builtin_prefetch(pf + 16, 1, 2);
      __builtin_prefetch(pf + 32, 1, 2);
      __builtin_prefetch(pf + 48, 1, 2);
      __builtin_prefetch(pf + 64, 1, 2);
      __builtin_prefetch(pf + 80, 1, 2);
      __builtin_prefetch(pf + 96, 1, 2);
      __builtin_prefetch(pf + 112, 1, 2);
    }
    __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(srow + 0), vg);
    __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(srow + 16), vg);
    __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(srow + 32), vg);
    __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(srow + 48), vg);
    __m512 r4 = _mm512_mul_ps(_mm512_loadu_ps(srow + 64), vg);
    __m512 r5 = _mm512_mul_ps(_mm512_loadu_ps(srow + 80), vg);
    __m512 r6 = _mm512_mul_ps(_mm512_loadu_ps(srow + 96), vg);
    __m512 r7 = _mm512_mul_ps(_mm512_loadu_ps(srow + 112), vg);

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

    _mm512_storeu_ps(drow + 0, r0);
    _mm512_storeu_ps(drow + 16, r1);
    _mm512_storeu_ps(drow + 32, r2);
    _mm512_storeu_ps(drow + 48, r3);
    _mm512_storeu_ps(drow + 64, r4);
    _mm512_storeu_ps(drow + 80, r5);
    _mm512_storeu_ps(drow + 96, r6);
    _mm512_storeu_ps(drow + 112, r7);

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
// ZMMs and steps both value heads h0=kh and h1=kh+16 (2x fewer Q/K loads),
// supporting separate src/dst pointers for A7 zero-copy checkpoint restore.
__attribute__((noinline, target("avx512f,fma"))) static void
deltanet_step_head_pair_avx512(const float *M0_src, float *M0_dst,
                               const float *M1_src, float *M1_dst,
                               const float *qh, const float *kh_p,
                               const float *vh0, const float *vh1, float g0,
                               float b0, float g1, float b1, float *out0,
                               float *out1) {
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

#define DN_STEP_MATRIX(Ms_ptr, Md_ptr, vh_ptr, g_val, b_val, out_ptr)          \
  do {                                                                         \
    const __m512 vg_ = _mm512_set1_ps((g_val));                                \
    for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {                            \
      const float *srow = (Ms_ptr) + j * QWEN_SSM_STATE;                       \
      float *drow = (Md_ptr) + j * QWEN_SSM_STATE;                             \
      if (j + 2u < QWEN_SSM_STATE) {                                           \
        const float *pf = (Ms_ptr) + (j + 2u) * QWEN_SSM_STATE;                \
        __builtin_prefetch(pf + 0, 1, 2);                                      \
        __builtin_prefetch(pf + 16, 1, 2);                                     \
        __builtin_prefetch(pf + 32, 1, 2);                                     \
        __builtin_prefetch(pf + 48, 1, 2);                                     \
        __builtin_prefetch(pf + 64, 1, 2);                                     \
        __builtin_prefetch(pf + 80, 1, 2);                                     \
        __builtin_prefetch(pf + 96, 1, 2);                                     \
        __builtin_prefetch(pf + 112, 1, 2);                                    \
      }                                                                        \
      __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(srow + 0), vg_);               \
      __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(srow + 16), vg_);              \
      __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(srow + 32), vg_);              \
      __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(srow + 48), vg_);              \
      __m512 r4 = _mm512_mul_ps(_mm512_loadu_ps(srow + 64), vg_);              \
      __m512 r5 = _mm512_mul_ps(_mm512_loadu_ps(srow + 80), vg_);              \
      __m512 r6 = _mm512_mul_ps(_mm512_loadu_ps(srow + 96), vg_);              \
      __m512 r7 = _mm512_mul_ps(_mm512_loadu_ps(srow + 112), vg_);             \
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
      _mm512_storeu_ps(drow + 0, r0);                                          \
      _mm512_storeu_ps(drow + 16, r1);                                         \
      _mm512_storeu_ps(drow + 32, r2);                                         \
      _mm512_storeu_ps(drow + 48, r3);                                         \
      _mm512_storeu_ps(drow + 64, r4);                                         \
      _mm512_storeu_ps(drow + 80, r5);                                         \
      _mm512_storeu_ps(drow + 96, r6);                                         \
      _mm512_storeu_ps(drow + 112, r7);                                        \
      __m512 o0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));              \
      __m512 o1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));              \
      __m512 o2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));              \
      __m512 o3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));              \
      float out_j = _mm512_reduce_add_ps(                                      \
          _mm512_add_ps(_mm512_add_ps(o0, o1), _mm512_add_ps(o2, o3)));        \
      (out_ptr)[j] = out_j * QWEN_DN_SCALE;                                    \
    }                                                                          \
  } while (0)
  DN_STEP_MATRIX(M0_src, M0_dst, vh0, g0, b0, out0);
  DN_STEP_MATRIX(M1_src, M1_dst, vh1, g1, b1, out1);
#undef DN_STEP_MATRIX
}

// A4 2-Row Paired V-Head Prefetched DeltaNet replay for speculative rollback:
// Replays b = 0..steps-1 onto live M0 (h0=kh) and M1 (h1=kh+16) simultaneously,
// sharing k_h loads across both V-heads, prefetching M0/M1 rows j+2 ahead, and
// keeping both 128-float rows (16 ZMMs) + shared k (8 ZMMs) in registers (0 spills).
// 100% bit-exact with deltanet_step_head_batch_strip_avx512.
__attribute__((noinline, target("avx512f,fma"))) static void
deltanet_replay_head_pair_avx512(float *__restrict__ M0, float *__restrict__ M1,
                                 const float *__restrict__ layer_conv,
                                 unsigned bank, unsigned lin, unsigned h0,
                                 unsigned h1, unsigned kh, unsigned steps) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    float *row0 = M0 + (size_t)j * QWEN_SSM_STATE;
    float *row1 = M1 + (size_t)j * QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf0 = M0 + (size_t)(j + 2u) * QWEN_SSM_STATE;
      const float *pf1 = M1 + (size_t)(j + 2u) * QWEN_SSM_STATE;
      for (unsigned off = 0; off < QWEN_SSM_STATE; off += 16u) {
        __builtin_prefetch(pf0 + off, 1, 2);
        __builtin_prefetch(pf1 + off, 1, 2);
      }
    }
    __m512 r0 = _mm512_loadu_ps(row0 + 0);
    __m512 r1 = _mm512_loadu_ps(row0 + 16);
    __m512 r2 = _mm512_loadu_ps(row0 + 32);
    __m512 r3 = _mm512_loadu_ps(row0 + 48);
    __m512 r4 = _mm512_loadu_ps(row0 + 64);
    __m512 r5 = _mm512_loadu_ps(row0 + 80);
    __m512 r6 = _mm512_loadu_ps(row0 + 96);
    __m512 r7 = _mm512_loadu_ps(row0 + 112);

    __m512 s0 = _mm512_loadu_ps(row1 + 0);
    __m512 s1 = _mm512_loadu_ps(row1 + 16);
    __m512 s2 = _mm512_loadu_ps(row1 + 32);
    __m512 s3 = _mm512_loadu_ps(row1 + 48);
    __m512 s4 = _mm512_loadu_ps(row1 + 64);
    __m512 s5 = _mm512_loadu_ps(row1 + 80);
    __m512 s6 = _mm512_loadu_ps(row1 + 96);
    __m512 s7 = _mm512_loadu_ps(row1 + 112);

    for (unsigned b = 0u; b < steps; b++) {
      const float *kv_all = layer_conv + (size_t)b * QWEN_SPEC_CONV_DIM;
      const float *kh_p = kv_all + kh * QWEN_SSM_STATE;
      float v0_j = kv_all[QWEN_SSM_KEY_DIM + h0 * QWEN_SSM_STATE + j];
      float v1_j = kv_all[QWEN_SSM_KEY_DIM + h1 * QWEN_SSM_STATE + j];
      __m512 vg0 = _mm512_set1_ps(spec_gexp_save[bank][lin][b][h0]);
      __m512 vg1 = _mm512_set1_ps(spec_gexp_save[bank][lin][b][h1]);

      __m512 k0 = _mm512_loadu_ps(kh_p + 0);
      __m512 k1 = _mm512_loadu_ps(kh_p + 16);
      r0 = _mm512_mul_ps(r0, vg0);
      s0 = _mm512_mul_ps(s0, vg1);
      r1 = _mm512_mul_ps(r1, vg0);
      s1 = _mm512_mul_ps(s1, vg1);
      __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
      __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));

      __m512 k2 = _mm512_loadu_ps(kh_p + 32);
      __m512 k3 = _mm512_loadu_ps(kh_p + 48);
      r2 = _mm512_mul_ps(r2, vg0);
      s2 = _mm512_mul_ps(s2, vg1);
      r3 = _mm512_mul_ps(r3, vg0);
      s3 = _mm512_mul_ps(s3, vg1);
      __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
      __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));

      __m512 k4 = _mm512_loadu_ps(kh_p + 64);
      __m512 k5 = _mm512_loadu_ps(kh_p + 80);
      r4 = _mm512_mul_ps(r4, vg0);
      s4 = _mm512_mul_ps(s4, vg1);
      r5 = _mm512_mul_ps(r5, vg0);
      s5 = _mm512_mul_ps(s5, vg1);
      __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
      __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));

      __m512 k6 = _mm512_loadu_ps(kh_p + 96);
      __m512 k7 = _mm512_loadu_ps(kh_p + 112);
      r6 = _mm512_mul_ps(r6, vg0);
      s6 = _mm512_mul_ps(s6, vg1);
      r7 = _mm512_mul_ps(r7, vg0);
      s7 = _mm512_mul_ps(s7, vg1);
      __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
      __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));

      float pred0 = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(pr0, pr1), _mm512_add_ps(pr2, pr3)));
      float pred1 = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(ps0, ps1), _mm512_add_ps(ps2, ps3)));

      __m512 vd0 =
          _mm512_set1_ps((v0_j - pred0) * spec_beta_save[bank][lin][b][h0]);
      __m512 vd1 =
          _mm512_set1_ps((v1_j - pred1) * spec_beta_save[bank][lin][b][h1]);

      r0 = _mm512_fmadd_ps(vd0, k0, r0);
      s0 = _mm512_fmadd_ps(vd1, k0, s0);
      r1 = _mm512_fmadd_ps(vd0, k1, r1);
      s1 = _mm512_fmadd_ps(vd1, k1, s1);
      r2 = _mm512_fmadd_ps(vd0, k2, r2);
      s2 = _mm512_fmadd_ps(vd1, k2, s2);
      r3 = _mm512_fmadd_ps(vd0, k3, r3);
      s3 = _mm512_fmadd_ps(vd1, k3, s3);
      r4 = _mm512_fmadd_ps(vd0, k4, r4);
      s4 = _mm512_fmadd_ps(vd1, k4, s4);
      r5 = _mm512_fmadd_ps(vd0, k5, r5);
      s5 = _mm512_fmadd_ps(vd1, k5, s5);
      r6 = _mm512_fmadd_ps(vd0, k6, r6);
      s6 = _mm512_fmadd_ps(vd1, k6, s6);
      r7 = _mm512_fmadd_ps(vd0, k7, r7);
      s7 = _mm512_fmadd_ps(vd1, k7, s7);
    }

    _mm512_storeu_ps(row0 + 0, r0);
    _mm512_storeu_ps(row0 + 16, r1);
    _mm512_storeu_ps(row0 + 32, r2);
    _mm512_storeu_ps(row0 + 48, r3);
    _mm512_storeu_ps(row0 + 64, r4);
    _mm512_storeu_ps(row0 + 80, r5);
    _mm512_storeu_ps(row0 + 96, r6);
    _mm512_storeu_ps(row0 + 112, r7);

    _mm512_storeu_ps(row1 + 0, s0);
    _mm512_storeu_ps(row1 + 16, s1);
    _mm512_storeu_ps(row1 + 32, s2);
    _mm512_storeu_ps(row1 + 48, s3);
    _mm512_storeu_ps(row1 + 64, s4);
    _mm512_storeu_ps(row1 + 80, s5);
    _mm512_storeu_ps(row1 + 96, s6);
    _mm512_storeu_ps(row1 + 112, s7);
  }
}

__attribute__((noinline, target("avx512f"))) static void
save_spec_qkv_4slices_nt_avx512(float *__restrict__ raw_dst,
                                const float *__restrict__ raw_q,
                                const float *__restrict__ raw_k,
                                const float *__restrict__ raw_v0,
                                const float *__restrict__ raw_v1,
                                float *__restrict__ conv_dst,
                                const float *__restrict__ conv_k,
                                const float *__restrict__ conv_v0,
                                const float *__restrict__ conv_v1,
                                unsigned q_off, unsigned k_off,
                                unsigned v0_off, unsigned v1_off) {
#define COPY_512B_NT(d_, s_)                                                   \
  do {                                                                         \
    _mm512_stream_ps((d_) + 0, _mm512_loadu_ps((s_) + 0));                     \
    _mm512_stream_ps((d_) + 16, _mm512_loadu_ps((s_) + 16));                   \
    _mm512_stream_ps((d_) + 32, _mm512_loadu_ps((s_) + 32));                   \
    _mm512_stream_ps((d_) + 48, _mm512_loadu_ps((s_) + 48));                   \
    _mm512_stream_ps((d_) + 64, _mm512_loadu_ps((s_) + 64));                   \
    _mm512_stream_ps((d_) + 80, _mm512_loadu_ps((s_) + 80));                   \
    _mm512_stream_ps((d_) + 96, _mm512_loadu_ps((s_) + 96));                   \
    _mm512_stream_ps((d_) + 112, _mm512_loadu_ps((s_) + 112));                 \
  } while (0)
  COPY_512B_NT(raw_dst + q_off, raw_q);
  COPY_512B_NT(raw_dst + k_off, raw_k);
  COPY_512B_NT(raw_dst + v0_off, raw_v0);
  COPY_512B_NT(raw_dst + v1_off, raw_v1);
  /* Compact conv_dst stores only k, v0, v1 (skipping dead q). */
  COPY_512B_NT(conv_dst + (k_off - QWEN_SSM_KEY_DIM), conv_k);
  COPY_512B_NT(conv_dst + (v0_off - QWEN_SSM_KEY_DIM), conv_v0);
  COPY_512B_NT(conv_dst + (v1_off - QWEN_SSM_KEY_DIM), conv_v1);
#undef COPY_512B_NT
}

__attribute__((noinline, target("avx512f"))) static void
save_conv_row_4slices_nt_avx512(float *__restrict__ dst,
                                const float *__restrict__ s_q,
                                const float *__restrict__ s_k,
                                const float *__restrict__ s_v0,
                                const float *__restrict__ s_v1, unsigned q_off,
                                unsigned k_off, unsigned v0_off,
                                unsigned v1_off) {
#define COPY_512B_NT(d_, s_)                                                   \
  do {                                                                         \
    _mm512_stream_ps((d_) + 0, _mm512_loadu_ps((s_) + 0));                     \
    _mm512_stream_ps((d_) + 16, _mm512_loadu_ps((s_) + 16));                   \
    _mm512_stream_ps((d_) + 32, _mm512_loadu_ps((s_) + 32));                   \
    _mm512_stream_ps((d_) + 48, _mm512_loadu_ps((s_) + 48));                   \
    _mm512_stream_ps((d_) + 64, _mm512_loadu_ps((s_) + 64));                   \
    _mm512_stream_ps((d_) + 80, _mm512_loadu_ps((s_) + 80));                   \
    _mm512_stream_ps((d_) + 96, _mm512_loadu_ps((s_) + 96));                   \
    _mm512_stream_ps((d_) + 112, _mm512_loadu_ps((s_) + 112));                 \
  } while (0)
  COPY_512B_NT(dst + q_off, s_q);
  COPY_512B_NT(dst + k_off, s_k);
  COPY_512B_NT(dst + v0_off, s_v0);
  COPY_512B_NT(dst + v1_off, s_v1);
#undef COPY_512B_NT
}

__attribute__((noinline, target("avx2"))) static void
save_spec_qkv_4slices_nt_avx2(float *__restrict__ raw_dst,
                              const float *__restrict__ raw_q,
                              const float *__restrict__ raw_k,
                              const float *__restrict__ raw_v0,
                              const float *__restrict__ raw_v1,
                              float *__restrict__ conv_dst,
                              const float *__restrict__ conv_k,
                              const float *__restrict__ conv_v0,
                              const float *__restrict__ conv_v1,
                              unsigned q_off, unsigned k_off,
                              unsigned v0_off, unsigned v1_off) {
#define COPY_512B_NT_AVX2(d_, s_)                                              \
  do {                                                                         \
    for (unsigned off_ = 0u; off_ < QWEN_SSM_STATE; off_ += 32u) {             \
      _mm256_stream_ps((d_) + off_ + 0u, _mm256_loadu_ps((s_) + off_ + 0u));   \
      _mm256_stream_ps((d_) + off_ + 8u, _mm256_loadu_ps((s_) + off_ + 8u));   \
      _mm256_stream_ps((d_) + off_ + 16u, _mm256_loadu_ps((s_) + off_ + 16u)); \
      _mm256_stream_ps((d_) + off_ + 24u, _mm256_loadu_ps((s_) + off_ + 24u)); \
    }                                                                          \
  } while (0)
  COPY_512B_NT_AVX2(raw_dst + q_off, raw_q);
  COPY_512B_NT_AVX2(raw_dst + k_off, raw_k);
  COPY_512B_NT_AVX2(raw_dst + v0_off, raw_v0);
  COPY_512B_NT_AVX2(raw_dst + v1_off, raw_v1);
  /* Compact conv_dst stores only k, v0, v1 (skipping dead q). */
  COPY_512B_NT_AVX2(conv_dst + (k_off - QWEN_SSM_KEY_DIM), conv_k);
  COPY_512B_NT_AVX2(conv_dst + (v0_off - QWEN_SSM_KEY_DIM), conv_v0);
  COPY_512B_NT_AVX2(conv_dst + (v1_off - QWEN_SSM_KEY_DIM), conv_v1);
#undef COPY_512B_NT_AVX2
}

__attribute__((noinline, target("avx2"))) static void
save_conv_row_4slices_nt_avx2(float *__restrict__ dst,
                              const float *__restrict__ s_q,
                              const float *__restrict__ s_k,
                              const float *__restrict__ s_v0,
                              const float *__restrict__ s_v1, unsigned q_off,
                              unsigned k_off, unsigned v0_off,
                              unsigned v1_off) {
#define COPY_512B_NT_AVX2(d_, s_)                                              \
  do {                                                                         \
    for (unsigned off_ = 0u; off_ < QWEN_SSM_STATE; off_ += 32u) {             \
      _mm256_stream_ps((d_) + off_ + 0u, _mm256_loadu_ps((s_) + off_ + 0u));   \
      _mm256_stream_ps((d_) + off_ + 8u, _mm256_loadu_ps((s_) + off_ + 8u));   \
      _mm256_stream_ps((d_) + off_ + 16u, _mm256_loadu_ps((s_) + off_ + 16u)); \
      _mm256_stream_ps((d_) + off_ + 24u, _mm256_loadu_ps((s_) + off_ + 24u)); \
    }                                                                          \
  } while (0)
  COPY_512B_NT_AVX2(dst + q_off, s_q);
  COPY_512B_NT_AVX2(dst + k_off, s_k);
  COPY_512B_NT_AVX2(dst + v0_off, s_v0);
  COPY_512B_NT_AVX2(dst + v1_off, s_v1);
#undef COPY_512B_NT_AVX2
}
// A6 fused 128-float DeltaNet epilogue (rms_norm + silu_mul) in-register:
// Keeps all 128 floats hot in 8 ZMMs (0 spills, 0 intermediate memory writes)
// and matches rms_norm_avx512 + silu_mul_avx512 bit-for-bit (0 ULP).
__attribute__((noinline, target("avx512f,fma"))) static void
rms_norm_silu_mul_128_avx512(const float *in, const float *z, const float *w,
                             float eps, float *out) {
  const __m512 v0 = _mm512_loadu_ps(in + 0u);
  const __m512 v1 = _mm512_loadu_ps(in + 16u);
  __m512 acc0 = _mm512_mul_ps(v0, v0);
  __m512 acc1 = _mm512_mul_ps(v1, v1);

  const __m512 v2 = _mm512_loadu_ps(in + 32u);
  const __m512 v3 = _mm512_loadu_ps(in + 48u);
  acc0 = _mm512_fmadd_ps(v2, v2, acc0);
  acc1 = _mm512_fmadd_ps(v3, v3, acc1);

  const __m512 v4 = _mm512_loadu_ps(in + 64u);
  const __m512 v5 = _mm512_loadu_ps(in + 80u);
  acc0 = _mm512_fmadd_ps(v4, v4, acc0);
  acc1 = _mm512_fmadd_ps(v5, v5, acc1);

  const __m512 v6 = _mm512_loadu_ps(in + 96u);
  const __m512 v7 = _mm512_loadu_ps(in + 112u);
  acc0 = _mm512_fmadd_ps(v6, v6, acc0);
  acc1 = _mm512_fmadd_ps(v7, v7, acc1);

  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  float inv = 1.0f / root(sum / (float)QWEN_SSM_STATE + eps);
  const __m512 vinv = _mm512_set1_ps(inv);

#define DN_NORM_SILU_16_AVX512(vv_, off_)                                      \
  do {                                                                         \
    __m512 nv_ = _mm512_mul_ps(_mm512_mul_ps((vv_), vinv),                     \
                               _mm512_loadu_ps(w + (off_)));                   \
    __m512 sv_ = silu_avx512(_mm512_loadu_ps(z + (off_)));                     \
    _mm512_storeu_ps(out + (off_), _mm512_mul_ps(sv_, nv_));                   \
  } while (0)
  DN_NORM_SILU_16_AVX512(v0, 0u);
  DN_NORM_SILU_16_AVX512(v1, 16u);
  DN_NORM_SILU_16_AVX512(v2, 32u);
  DN_NORM_SILU_16_AVX512(v3, 48u);
  DN_NORM_SILU_16_AVX512(v4, 64u);
  DN_NORM_SILU_16_AVX512(v5, 80u);
  DN_NORM_SILU_16_AVX512(v6, 96u);
  DN_NORM_SILU_16_AVX512(v7, 112u);
#undef DN_NORM_SILU_16_AVX512
}

__attribute__((noinline, target("avx2,fma"))) static void
rms_norm_silu_mul_128_avx2(const float *in, const float *z, const float *w,
                           float eps, float *out) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with rms_norm_silu_mul_128_avx512).
  __m256 acc0_lo = _mm256_setzero_ps();
  __m256 acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps();
  __m256 acc1_hi = _mm256_setzero_ps();
  for (unsigned i = 0u; i < QWEN_SSM_STATE; i += 32u) {
    __m256 v0l = _mm256_loadu_ps(in + i + 0u);
    __m256 v0h = _mm256_loadu_ps(in + i + 8u);
    __m256 v1l = _mm256_loadu_ps(in + i + 16u);
    __m256 v1h = _mm256_loadu_ps(in + i + 24u);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
    acc1_lo = _mm256_fmadd_ps(v1l, v1l, acc1_lo);
    acc1_hi = _mm256_fmadd_ps(v1h, v1h, acc1_hi);
  }
  float sum = hsum8_ps_core(_mm256_add_ps(_mm256_add_ps(acc0_lo, acc1_lo),
                                          _mm256_add_ps(acc0_hi, acc1_hi)));
  float inv = 1.0f / root(sum / (float)QWEN_SSM_STATE + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  for (unsigned i = 0u; i < QWEN_SSM_STATE; i += 8u) {
    __m256 nv = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(in + i), vinv),
                              _mm256_loadu_ps(w + i));
    __m256 sv = silu_avx2(_mm256_loadu_ps(z + i));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(sv, nv));
  }
}
#endif

__attribute__((noinline)) AIAH_API void
deltanet_step_head(const float *M_src, float *M_dst, const float *qh,
                   const float *kh_p, const float *vh, float g_exp, float beta,
                   float *out_h) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    deltanet_step_head_avx512(M_src, M_dst, qh, kh_p, vh, g_exp, beta, out_h);
    return;
  }
  if (use_avx2 && use_fma) {
    deltanet_step_head_avx2(M_src, M_dst, qh, kh_p, vh, g_exp, beta, out_h);
    return;
  }
#endif
  deltanet_step_head_scalar(M_src, M_dst, qh, kh_p, vh, g_exp, beta, out_h);
}

#if AIAH_ENABLE_BATCH_PREFILL
// Contiguous packed 64-token strip batched DeltaNet (A3/A4):
// Leaves dn_state_live read-only during spec verify (zero M_live writes, zero
// inner branch) and writes dn_spec_state via non-temporal _mm512_stream_ps.
AIAH_API void deltanet_step_head_batch_strip_scalar(
    const float *M_src, float *M_dst, float *M_cp0, float *M_cp1,
    const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE], const float (*v_pack)[QWEN_SSM_STATE],
    unsigned h, unsigned b0, unsigned n_tok) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + j * QWEN_SSM_STATE;
    float *drow = M_dst + j * QWEN_SSM_STATE;
    if (drow != srow) {
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
        drow[i] = srow[i];
    }
    for (unsigned k = 0; k < n_tok; k++) {
      unsigned b = b0 + k;
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      float v_j = v_pack[k][j];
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
    if (M_cp0) {
      float *cp0_row = M_cp0 + j * QWEN_SSM_STATE;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
        cp0_row[i] = drow[i];
    }
    if (M_cp1) {
      float *cp1_row = M_cp1 + j * QWEN_SSM_STATE;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
        cp1_row[i] = drow[i];
    }
  }
}

#ifndef AIAH_HOST_TEST
// 2-row simultaneous (j, j+1) zero-spill AVX2 DeltaNet strip recurrence:
// Keeps rbuf0/rbuf1 hot in L1d (1 KiB) with #pragma clang loop unroll(disable),
// pairs rows (j, j+1) sharing k_pack & q_pack loads (<= 13/16 YMMs -> 0 spills),
// writes scaled s back in Loop 1, prefetches M_src j+2 ahead, optionally writes
// M_dst / M_cp0 / M_cp1 via _mm256_stream_ps, and writes contiguous out_pack
// before vectorized QWEN_DN_SCALE copy-out (bit-exact 4-acc reduction tree).
__attribute__((noinline, target("avx2,fma"))) static void
deltanet_step_head_batch_strip_core_avx2(const float *M_src, float *M_dst,
                                         float *M_cp0, float *M_cp1,
                                         int nt_store,
                                         const float (*q_pack)[QWEN_SSM_STATE],
                                         const float (*k_pack)[QWEN_SSM_STATE],
                                         const float (*v_pack)[QWEN_SSM_STATE],
                                         float (*out_pack)[QWEN_SSM_STATE],
                                         unsigned h, unsigned b0,
                                         unsigned n_tok) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j += 2u) {
    const float *srow0 = M_src + (size_t)j * QWEN_SSM_STATE;
    const float *srow1 = srow0 + QWEN_SSM_STATE;
    float *drow0 = M_dst + (size_t)j * QWEN_SSM_STATE;
    float *drow1 = drow0 + QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf0 = M_src + (size_t)(j + 2u) * QWEN_SSM_STATE;
      const float *pf1 = pf0 + QWEN_SSM_STATE;
      __builtin_prefetch(pf0 + 0, 0, 2);
      __builtin_prefetch(pf0 + 32, 0, 2);
      __builtin_prefetch(pf0 + 64, 0, 2);
      __builtin_prefetch(pf0 + 96, 0, 2);
      __builtin_prefetch(pf1 + 0, 0, 2);
      __builtin_prefetch(pf1 + 32, 0, 2);
      __builtin_prefetch(pf1 + 64, 0, 2);
      __builtin_prefetch(pf1 + 96, 0, 2);
    }
    float rbuf0[QWEN_SSM_STATE] __attribute__((aligned(32)));
    float rbuf1[QWEN_SSM_STATE] __attribute__((aligned(32)));
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
      _mm256_store_ps(rbuf0 + i + 0u, _mm256_loadu_ps(srow0 + i + 0u));
      _mm256_store_ps(rbuf0 + i + 8u, _mm256_loadu_ps(srow0 + i + 8u));
      _mm256_store_ps(rbuf0 + i + 16u, _mm256_loadu_ps(srow0 + i + 16u));
      _mm256_store_ps(rbuf0 + i + 24u, _mm256_loadu_ps(srow0 + i + 24u));
      _mm256_store_ps(rbuf1 + i + 0u, _mm256_loadu_ps(srow1 + i + 0u));
      _mm256_store_ps(rbuf1 + i + 8u, _mm256_loadu_ps(srow1 + i + 8u));
      _mm256_store_ps(rbuf1 + i + 16u, _mm256_loadu_ps(srow1 + i + 16u));
      _mm256_store_ps(rbuf1 + i + 24u, _mm256_loadu_ps(srow1 + i + 24u));
    }
    for (unsigned k = 0; k < n_tok; k++) {
      unsigned b = b0 + k;
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      __m256 vg = _mm256_set1_ps(dn_gexp_batch[b][h]);
      float pred0, pred1;
      dn_decay_pred_2rows_avx2(rbuf0, rbuf1, kh_p, vg, &pred0, &pred1);
      float beta = dn_beta_batch[b][h];
      __m256 vd0 = _mm256_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
      __m256 vd1 = _mm256_set1_ps((v_pack[k][j + 1u] - pred1) * beta);
      dn_update_out_2rows_avx2(rbuf0, rbuf1, kh_p, qh, vd0, vd1,
                               &out_pack[k][j + 0u], &out_pack[k][j + 1u]);
    }
    if (nt_store) {
#pragma clang loop unroll(disable)
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
        _mm256_stream_ps(drow0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
        _mm256_stream_ps(drow0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
        _mm256_stream_ps(drow0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
        _mm256_stream_ps(drow0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
        _mm256_stream_ps(drow1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
        _mm256_stream_ps(drow1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
        _mm256_stream_ps(drow1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
        _mm256_stream_ps(drow1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
      }
    } else {
#pragma clang loop unroll(disable)
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
        _mm256_storeu_ps(drow0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
        _mm256_storeu_ps(drow0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
        _mm256_storeu_ps(drow0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
        _mm256_storeu_ps(drow0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
        _mm256_storeu_ps(drow1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
        _mm256_storeu_ps(drow1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
        _mm256_storeu_ps(drow1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
        _mm256_storeu_ps(drow1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
      }
    }
    if (M_cp0) {
      float *cp0_0 = M_cp0 + (size_t)j * QWEN_SSM_STATE;
      float *cp0_1 = cp0_0 + QWEN_SSM_STATE;
#pragma clang loop unroll(disable)
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
        _mm256_stream_ps(cp0_0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
        _mm256_stream_ps(cp0_0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
        _mm256_stream_ps(cp0_0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
        _mm256_stream_ps(cp0_0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
        _mm256_stream_ps(cp0_1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
        _mm256_stream_ps(cp0_1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
        _mm256_stream_ps(cp0_1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
        _mm256_stream_ps(cp0_1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
      }
    }
    if (M_cp1) {
      float *cp1_0 = M_cp1 + (size_t)j * QWEN_SSM_STATE;
      float *cp1_1 = cp1_0 + QWEN_SSM_STATE;
#pragma clang loop unroll(disable)
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
        _mm256_stream_ps(cp1_0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
        _mm256_stream_ps(cp1_0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
        _mm256_stream_ps(cp1_0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
        _mm256_stream_ps(cp1_0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
        _mm256_stream_ps(cp1_1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
        _mm256_stream_ps(cp1_1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
        _mm256_stream_ps(cp1_1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
        _mm256_stream_ps(cp1_1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
      }
    }
  }
}

__attribute__((noinline, target("avx2,fma"))) AIAH_API void
deltanet_step_head_batch_strip_avx2(const float *M_src, float *M_dst,
                                    float *M_cp0, float *M_cp1, int nt_store,
                                    const float (*q_pack)[QWEN_SSM_STATE],
                                    const float (*k_pack)[QWEN_SSM_STATE],
                                    const float (*v_pack)[QWEN_SSM_STATE],
                                    float (*out_pack)[QWEN_SSM_STATE],
                                    unsigned h, unsigned b0, unsigned n_tok) {
  deltanet_step_head_batch_strip_core_avx2(M_src, M_dst, M_cp0, M_cp1, nt_store,
                                           q_pack, k_pack, v_pack, out_pack, h,
                                           b0, n_tok);
  const __m256 vscale = _mm256_set1_ps(QWEN_DN_SCALE);
  for (unsigned k = 0; k < n_tok; k++) {
    float *dst_b = qwen_scratch_b.lin.dn_out[b0 + k] + h * QWEN_SSM_STATE;
    const float *src_k = out_pack[k];
    for (unsigned j = 0; j < QWEN_SSM_STATE; j += 8u)
      _mm256_storeu_ps(dst_b + j,
                       _mm256_mul_ps(_mm256_load_ps(src_k + j), vscale));
  }
}

// Parallel 2-row 0-ULP binary-tree reduction matching clang's exact IEEE-754
// _mm512_reduce_add_ps addition pairing: (lo256+hi256)->(lo128+hi128)->(lo64+hi64)->(lo32+hi32).
// Uses 256/128-bit vaddps (Port 0+1) instead of 512-bit vaddps (Port 0+5) and
// runs both rows concurrently in 24 cycles latency.
__attribute__((always_inline, target("avx512f"))) static inline void
reduce_add_2x16_avx512(__m512 a, __m512 b, float *out_a, float *out_b) {
  __m256 a8 = _mm256_add_ps(
      _mm512_castps512_ps256(a),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
  __m256 b8 = _mm256_add_ps(
      _mm512_castps512_ps256(b),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b), 1)));
  __m128 a4 =
      _mm_add_ps(_mm256_castps256_ps128(a8), _mm256_extractf128_ps(a8, 1));
  __m128 b4 =
      _mm_add_ps(_mm256_castps256_ps128(b8), _mm256_extractf128_ps(b8, 1));
  __m128 a2 = _mm_add_ps(a4, _mm_movehl_ps(a4, a4));
  __m128 b2 = _mm_add_ps(b4, _mm_movehl_ps(b4, b4));
  *out_a = _mm_cvtss_f32(_mm_add_ss(a2, _mm_movehdup_ps(a2)));
  *out_b = _mm_cvtss_f32(_mm_add_ss(b2, _mm_movehdup_ps(b2)));
}

// Throughput-optimized 0-ULP 2-row reduction for non-critical-path outputs
// (or/os): packs both 8-lane sums into one YMM to cut Port-5 shuffles in half
// while preserving the exact same IEEE-754 pairing tree as _mm512_reduce_add_ps.
__attribute__((always_inline, target("avx512f"))) static inline void
reduce_add_2x16_packed_avx512(__m512 a, __m512 b, float *out_a, float *out_b) {
  __m256 a8 = _mm256_add_ps(
      _mm512_castps512_ps256(a),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
  __m256 b8 = _mm256_add_ps(
      _mm512_castps512_ps256(b),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b), 1)));
  __m256 lo4 = _mm256_permute2f128_ps(a8, b8, 0x20);
  __m256 hi4 = _mm256_permute2f128_ps(a8, b8, 0x31);
  __m256 s4 = _mm256_add_ps(lo4, hi4);
  __m256 s2 = _mm256_add_ps(s4, _mm256_permute_ps(s4, 0x4e));
  __m256 s1 = _mm256_add_ps(s2, _mm256_movehdup_ps(s2));
  *out_a = _mm256_cvtss_f32(s1);
  *out_b = _mm_cvtss_f32(_mm256_extractf128_ps(s1, 1));
}

// 2-row simultaneous (j, j+1) AVX-512 DeltaNet strip recurrence:
// Keeps both 128-float rows (16 ZMMs) + shared k_pack (8 ZMMs) in registers
// (28/32 ZMMs, 0 spills, 0 vmovaps copies), pipelines next-token vg decay into
// the q-dot pairs, uses 0-ULP parallel 2-row reduction trees, optionally writes
// M_dst via non-temporal _mm512_stream_ps (A4, -48 MiB RFO) and/or streams
// mid-batch checkpoint snapshots directly into M_cp0/M_cp1, and writes into
// BSS-backed out_pack[128][128] before vectorized copy-out (bit-exact).
// Caller issues one _mm_sfence() after all heads complete when NT stores run.
__attribute__((noinline, target("avx512f,fma"))) static void
deltanet_step_head_batch_strip_core_avx512(
    const float *M_src, float *M_dst, float *M_cp0, float *M_cp1, int nt_store,
    const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE],
    const float (*v_pack)[QWEN_SSM_STATE], float (*out_pack)[QWEN_SSM_STATE],
    unsigned h, unsigned b0, unsigned n_tok) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j += 2u) {
    const float *srow0 = M_src + (size_t)j * QWEN_SSM_STATE;
    const float *srow1 = srow0 + QWEN_SSM_STATE;
    float *drow0 = M_dst + (size_t)j * QWEN_SSM_STATE;
    float *drow1 = drow0 + QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf = M_src + (size_t)(j + 2u) * QWEN_SSM_STATE;
      for (unsigned off = 0u; off < 2u * QWEN_SSM_STATE; off += 16u)
        __builtin_prefetch(pf + off, 0, 2);
    }

    __m512 r0 = _mm512_loadu_ps(srow0 + 0);
    __m512 r1 = _mm512_loadu_ps(srow0 + 16);
    __m512 r2 = _mm512_loadu_ps(srow0 + 32);
    __m512 r3 = _mm512_loadu_ps(srow0 + 48);
    __m512 r4 = _mm512_loadu_ps(srow0 + 64);
    __m512 r5 = _mm512_loadu_ps(srow0 + 80);
    __m512 r6 = _mm512_loadu_ps(srow0 + 96);
    __m512 r7 = _mm512_loadu_ps(srow0 + 112);

    __m512 s0 = _mm512_loadu_ps(srow1 + 0);
    __m512 s1 = _mm512_loadu_ps(srow1 + 16);
    __m512 s2 = _mm512_loadu_ps(srow1 + 32);
    __m512 s3 = _mm512_loadu_ps(srow1 + 48);
    __m512 s4 = _mm512_loadu_ps(srow1 + 64);
    __m512 s5 = _mm512_loadu_ps(srow1 + 80);
    __m512 s6 = _mm512_loadu_ps(srow1 + 96);
    __m512 s7 = _mm512_loadu_ps(srow1 + 112);

    if (n_tok > 0u) {
      __m512 vg0 = _mm512_set1_ps(dn_gexp_batch[b0][h]);
      r0 = _mm512_mul_ps(r0, vg0);
      s0 = _mm512_mul_ps(s0, vg0);
      r1 = _mm512_mul_ps(r1, vg0);
      s1 = _mm512_mul_ps(s1, vg0);
      r2 = _mm512_mul_ps(r2, vg0);
      s2 = _mm512_mul_ps(s2, vg0);
      r3 = _mm512_mul_ps(r3, vg0);
      s3 = _mm512_mul_ps(s3, vg0);
      r4 = _mm512_mul_ps(r4, vg0);
      s4 = _mm512_mul_ps(s4, vg0);
      r5 = _mm512_mul_ps(r5, vg0);
      s5 = _mm512_mul_ps(s5, vg0);
      r6 = _mm512_mul_ps(r6, vg0);
      s6 = _mm512_mul_ps(s6, vg0);
      r7 = _mm512_mul_ps(r7, vg0);
      s7 = _mm512_mul_ps(s7, vg0);

      for (unsigned k = 0; k + 1u < n_tok; k++) {
        unsigned b = b0 + k;
        const float *qh = q_pack[k];
        const float *kh_p = k_pack[k];

        __m512 k0 = _mm512_load_ps(kh_p + 0);
        __m512 k1 = _mm512_load_ps(kh_p + 16);
        __m512 k2 = _mm512_load_ps(kh_p + 32);
        __m512 k3 = _mm512_load_ps(kh_p + 48);
        __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
        __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
        __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
        __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));
        pr0 = _mm512_add_ps(pr0, pr1);
        ps0 = _mm512_add_ps(ps0, ps1);

        __m512 k4 = _mm512_load_ps(kh_p + 64);
        __m512 k5 = _mm512_load_ps(kh_p + 80);
        __m512 k6 = _mm512_load_ps(kh_p + 96);
        __m512 k7 = _mm512_load_ps(kh_p + 112);
        __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
        __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
        __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));
        __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));
        pr0 = _mm512_add_ps(pr0, _mm512_add_ps(pr2, pr3));
        ps0 = _mm512_add_ps(ps0, _mm512_add_ps(ps2, ps3));

        float pred0, pred1;
        reduce_add_2x16_avx512(pr0, ps0, &pred0, &pred1);

        float beta = dn_beta_batch[b][h];
        __m512 vd0 = _mm512_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
        __m512 vd1 = _mm512_set1_ps((v_pack[k][j + 1u] - pred1) * beta);
        __m512 vg_n = _mm512_set1_ps(dn_gexp_batch[b + 1u][h]);

        r0 = _mm512_fmadd_ps(k0, vd0, r0);
        s0 = _mm512_fmadd_ps(k0, vd1, s0);
        r1 = _mm512_fmadd_ps(k1, vd0, r1);
        s1 = _mm512_fmadd_ps(k1, vd1, s1);
        __m512 q0 = _mm512_load_ps(qh + 0);
        __m512 q1 = _mm512_load_ps(qh + 16);
        __m512 or0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));
        __m512 os0 = _mm512_fmadd_ps(s1, q1, _mm512_mul_ps(s0, q0));
        r0 = _mm512_mul_ps(r0, vg_n);
        s0 = _mm512_mul_ps(s0, vg_n);
        r1 = _mm512_mul_ps(r1, vg_n);
        s1 = _mm512_mul_ps(s1, vg_n);

        r2 = _mm512_fmadd_ps(k2, vd0, r2);
        s2 = _mm512_fmadd_ps(k2, vd1, s2);
        r3 = _mm512_fmadd_ps(k3, vd0, r3);
        s3 = _mm512_fmadd_ps(k3, vd1, s3);
        __m512 q2 = _mm512_load_ps(qh + 32);
        __m512 q3 = _mm512_load_ps(qh + 48);
        __m512 or1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));
        __m512 os1 = _mm512_fmadd_ps(s3, q3, _mm512_mul_ps(s2, q2));
        r2 = _mm512_mul_ps(r2, vg_n);
        s2 = _mm512_mul_ps(s2, vg_n);
        r3 = _mm512_mul_ps(r3, vg_n);
        s3 = _mm512_mul_ps(s3, vg_n);
        or0 = _mm512_add_ps(or0, or1);
        os0 = _mm512_add_ps(os0, os1);

        r4 = _mm512_fmadd_ps(k4, vd0, r4);
        s4 = _mm512_fmadd_ps(k4, vd1, s4);
        r5 = _mm512_fmadd_ps(k5, vd0, r5);
        s5 = _mm512_fmadd_ps(k5, vd1, s5);
        __m512 q4 = _mm512_load_ps(qh + 64);
        __m512 q5 = _mm512_load_ps(qh + 80);
        __m512 or2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));
        __m512 os2 = _mm512_fmadd_ps(s5, q5, _mm512_mul_ps(s4, q4));
        r4 = _mm512_mul_ps(r4, vg_n);
        s4 = _mm512_mul_ps(s4, vg_n);
        r5 = _mm512_mul_ps(r5, vg_n);
        s5 = _mm512_mul_ps(s5, vg_n);

        r6 = _mm512_fmadd_ps(k6, vd0, r6);
        s6 = _mm512_fmadd_ps(k6, vd1, s6);
        r7 = _mm512_fmadd_ps(k7, vd0, r7);
        s7 = _mm512_fmadd_ps(k7, vd1, s7);
        __m512 q6 = _mm512_load_ps(qh + 96);
        __m512 q7 = _mm512_load_ps(qh + 112);
        __m512 or3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));
        __m512 os3 = _mm512_fmadd_ps(s7, q7, _mm512_mul_ps(s6, q6));
        r6 = _mm512_mul_ps(r6, vg_n);
        s6 = _mm512_mul_ps(s6, vg_n);
        r7 = _mm512_mul_ps(r7, vg_n);
        s7 = _mm512_mul_ps(s7, vg_n);

        float out0, out1;
        reduce_add_2x16_packed_avx512(
            _mm512_add_ps(or0, _mm512_add_ps(or2, or3)),
            _mm512_add_ps(os0, _mm512_add_ps(os2, os3)), &out0, &out1);
        out_pack[k][j + 0u] = out0;
        out_pack[k][j + 1u] = out1;
      }

      {
        unsigned k = n_tok - 1u;
        unsigned b = b0 + k;
        const float *qh = q_pack[k];
        const float *kh_p = k_pack[k];

        __m512 k0 = _mm512_load_ps(kh_p + 0);
        __m512 k1 = _mm512_load_ps(kh_p + 16);
        __m512 k2 = _mm512_load_ps(kh_p + 32);
        __m512 k3 = _mm512_load_ps(kh_p + 48);
        __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
        __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
        __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
        __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));
        pr0 = _mm512_add_ps(pr0, pr1);
        ps0 = _mm512_add_ps(ps0, ps1);

        __m512 k4 = _mm512_load_ps(kh_p + 64);
        __m512 k5 = _mm512_load_ps(kh_p + 80);
        __m512 k6 = _mm512_load_ps(kh_p + 96);
        __m512 k7 = _mm512_load_ps(kh_p + 112);
        __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
        __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
        __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));
        __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));
        pr0 = _mm512_add_ps(pr0, _mm512_add_ps(pr2, pr3));
        ps0 = _mm512_add_ps(ps0, _mm512_add_ps(ps2, ps3));

        float pred0, pred1;
        reduce_add_2x16_avx512(pr0, ps0, &pred0, &pred1);

        float beta = dn_beta_batch[b][h];
        __m512 vd0 = _mm512_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
        __m512 vd1 = _mm512_set1_ps((v_pack[k][j + 1u] - pred1) * beta);

        r0 = _mm512_fmadd_ps(k0, vd0, r0);
        s0 = _mm512_fmadd_ps(k0, vd1, s0);
        r1 = _mm512_fmadd_ps(k1, vd0, r1);
        s1 = _mm512_fmadd_ps(k1, vd1, s1);
        r2 = _mm512_fmadd_ps(k2, vd0, r2);
        s2 = _mm512_fmadd_ps(k2, vd1, s2);
        r3 = _mm512_fmadd_ps(k3, vd0, r3);
        s3 = _mm512_fmadd_ps(k3, vd1, s3);
        r4 = _mm512_fmadd_ps(k4, vd0, r4);
        s4 = _mm512_fmadd_ps(k4, vd1, s4);
        r5 = _mm512_fmadd_ps(k5, vd0, r5);
        s5 = _mm512_fmadd_ps(k5, vd1, s5);
        r6 = _mm512_fmadd_ps(k6, vd0, r6);
        s6 = _mm512_fmadd_ps(k6, vd1, s6);
        r7 = _mm512_fmadd_ps(k7, vd0, r7);
        s7 = _mm512_fmadd_ps(k7, vd1, s7);

        __m512 q0 = _mm512_load_ps(qh + 0);
        __m512 q1 = _mm512_load_ps(qh + 16);
        __m512 or0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));
        __m512 os0 = _mm512_fmadd_ps(s1, q1, _mm512_mul_ps(s0, q0));
        __m512 q2 = _mm512_load_ps(qh + 32);
        __m512 q3 = _mm512_load_ps(qh + 48);
        __m512 or1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));
        __m512 os1 = _mm512_fmadd_ps(s3, q3, _mm512_mul_ps(s2, q2));
        __m512 q4 = _mm512_load_ps(qh + 64);
        __m512 q5 = _mm512_load_ps(qh + 80);
        __m512 or2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));
        __m512 os2 = _mm512_fmadd_ps(s5, q5, _mm512_mul_ps(s4, q4));
        __m512 q6 = _mm512_load_ps(qh + 96);
        __m512 q7 = _mm512_load_ps(qh + 112);
        __m512 or3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));
        __m512 os3 = _mm512_fmadd_ps(s7, q7, _mm512_mul_ps(s6, q6));

        float out0, out1;
        reduce_add_2x16_packed_avx512(
            _mm512_add_ps(_mm512_add_ps(or0, or1), _mm512_add_ps(or2, or3)),
            _mm512_add_ps(_mm512_add_ps(os0, os1), _mm512_add_ps(os2, os3)),
            &out0, &out1);
        out_pack[k][j + 0u] = out0;
        out_pack[k][j + 1u] = out1;
      }
    }

    if (nt_store) {
      _mm512_stream_ps(drow0 + 0, r0);
      _mm512_stream_ps(drow0 + 16, r1);
      _mm512_stream_ps(drow0 + 32, r2);
      _mm512_stream_ps(drow0 + 48, r3);
      _mm512_stream_ps(drow0 + 64, r4);
      _mm512_stream_ps(drow0 + 80, r5);
      _mm512_stream_ps(drow0 + 96, r6);
      _mm512_stream_ps(drow0 + 112, r7);

      _mm512_stream_ps(drow1 + 0, s0);
      _mm512_stream_ps(drow1 + 16, s1);
      _mm512_stream_ps(drow1 + 32, s2);
      _mm512_stream_ps(drow1 + 48, s3);
      _mm512_stream_ps(drow1 + 64, s4);
      _mm512_stream_ps(drow1 + 80, s5);
      _mm512_stream_ps(drow1 + 96, s6);
      _mm512_stream_ps(drow1 + 112, s7);
    } else {
      _mm512_storeu_ps(drow0 + 0, r0);
      _mm512_storeu_ps(drow0 + 16, r1);
      _mm512_storeu_ps(drow0 + 32, r2);
      _mm512_storeu_ps(drow0 + 48, r3);
      _mm512_storeu_ps(drow0 + 64, r4);
      _mm512_storeu_ps(drow0 + 80, r5);
      _mm512_storeu_ps(drow0 + 96, r6);
      _mm512_storeu_ps(drow0 + 112, r7);

      _mm512_storeu_ps(drow1 + 0, s0);
      _mm512_storeu_ps(drow1 + 16, s1);
      _mm512_storeu_ps(drow1 + 32, s2);
      _mm512_storeu_ps(drow1 + 48, s3);
      _mm512_storeu_ps(drow1 + 64, s4);
      _mm512_storeu_ps(drow1 + 80, s5);
      _mm512_storeu_ps(drow1 + 96, s6);
      _mm512_storeu_ps(drow1 + 112, s7);
    }
    if (M_cp0) {
      float *cp0_0 = M_cp0 + (size_t)j * QWEN_SSM_STATE;
      float *cp0_1 = cp0_0 + QWEN_SSM_STATE;
      _mm512_stream_ps(cp0_0 + 0, r0);
      _mm512_stream_ps(cp0_0 + 16, r1);
      _mm512_stream_ps(cp0_0 + 32, r2);
      _mm512_stream_ps(cp0_0 + 48, r3);
      _mm512_stream_ps(cp0_0 + 64, r4);
      _mm512_stream_ps(cp0_0 + 80, r5);
      _mm512_stream_ps(cp0_0 + 96, r6);
      _mm512_stream_ps(cp0_0 + 112, r7);
      _mm512_stream_ps(cp0_1 + 0, s0);
      _mm512_stream_ps(cp0_1 + 16, s1);
      _mm512_stream_ps(cp0_1 + 32, s2);
      _mm512_stream_ps(cp0_1 + 48, s3);
      _mm512_stream_ps(cp0_1 + 64, s4);
      _mm512_stream_ps(cp0_1 + 80, s5);
      _mm512_stream_ps(cp0_1 + 96, s6);
      _mm512_stream_ps(cp0_1 + 112, s7);
    }
    if (M_cp1) {
      float *cp1_0 = M_cp1 + (size_t)j * QWEN_SSM_STATE;
      float *cp1_1 = cp1_0 + QWEN_SSM_STATE;
      _mm512_stream_ps(cp1_0 + 0, r0);
      _mm512_stream_ps(cp1_0 + 16, r1);
      _mm512_stream_ps(cp1_0 + 32, r2);
      _mm512_stream_ps(cp1_0 + 48, r3);
      _mm512_stream_ps(cp1_0 + 64, r4);
      _mm512_stream_ps(cp1_0 + 80, r5);
      _mm512_stream_ps(cp1_0 + 96, r6);
      _mm512_stream_ps(cp1_0 + 112, r7);
      _mm512_stream_ps(cp1_1 + 0, s0);
      _mm512_stream_ps(cp1_1 + 16, s1);
      _mm512_stream_ps(cp1_1 + 32, s2);
      _mm512_stream_ps(cp1_1 + 48, s3);
      _mm512_stream_ps(cp1_1 + 64, s4);
      _mm512_stream_ps(cp1_1 + 80, s5);
      _mm512_stream_ps(cp1_1 + 96, s6);
      _mm512_stream_ps(cp1_1 + 112, s7);
    }
  }
}

__attribute__((noinline, target("avx512f,fma"))) AIAH_API void
deltanet_step_head_batch_strip_avx512(const float *M_src, float *M_dst,
                                      float *M_cp0, float *M_cp1, int nt_store,
                                      const float (*q_pack)[QWEN_SSM_STATE],
                                      const float (*k_pack)[QWEN_SSM_STATE],
                                      const float (*v_pack)[QWEN_SSM_STATE],
                                      float (*out_pack)[QWEN_SSM_STATE],
                                      unsigned h, unsigned b0, unsigned n_tok) {
  deltanet_step_head_batch_strip_core_avx512(M_src, M_dst, M_cp0, M_cp1,
                                             nt_store, q_pack, k_pack, v_pack,
                                             out_pack, h, b0, n_tok);
  const __m512 vscale = _mm512_set1_ps(QWEN_DN_SCALE);
  for (unsigned k = 0; k < n_tok; k++) {
    float *dst_b = qwen_scratch_b.lin.dn_out[b0 + k] + h * QWEN_SSM_STATE;
    const float *src_k = out_pack[k];
    for (unsigned j = 0; j < QWEN_SSM_STATE; j += 16u)
      _mm512_storeu_ps(dst_b + j, _mm512_mul_ps(_mm512_load_ps(src_k + j), vscale));
  }
}
#endif

// Zero-Spec-State Fused In-Register DeltaNet Replay + Speculative Verify:
// Loads M_live once per row pair, replays any pending pend_k accepted tokens
// in-register and commits M_live via temporal stores (0 RFO — lines already
// in L1d), then evaluates n_tok speculative steps in-register with 0 state
// stores (eliminates 48 MiB dn_spec_state NT write + 48 MiB rollback pass).
static void deltanet_step_head_batch_spec_fused_scalar(
    float *__restrict__ M_live,
    const float (*__restrict__ prev_k_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ prev_v_pack)[QWEN_SSM_STATE],
    const float *__restrict__ prev_g, const float *__restrict__ prev_b,
    unsigned pend_k, const float (*__restrict__ q_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ k_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ v_pack)[QWEN_SSM_STATE], unsigned h,
    unsigned n_tok) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    float *row = M_live + (size_t)j * QWEN_SSM_STATE;
    float rbuf[QWEN_SSM_STATE];
    for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
      rbuf[i] = row[i];
    if (pend_k > 0u) {
      for (unsigned p = 0u; p < pend_k; p++) {
        const float *kh_p = prev_k_pack[p];
        float v_j = prev_v_pack[p][j];
        float g_exp = prev_g[p];
        float beta = prev_b[p];
        float pred = 0.0f;
        for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
          float s = rbuf[i] * g_exp;
          rbuf[i] = s;
          pred += s * kh_p[i];
        }
        float delta_j = (v_j - pred) * beta;
        for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
          rbuf[i] = rbuf[i] + delta_j * kh_p[i];
      }
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
        row[i] = rbuf[i];
    }
    for (unsigned k = 0u; k < n_tok; k++) {
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      float v_j = v_pack[k][j];
      float g_exp = dn_gexp_batch[k][h];
      float beta = dn_beta_batch[k][h];
      float pred = 0.0f;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
        float s = rbuf[i] * g_exp;
        rbuf[i] = s;
        pred += s * kh_p[i];
      }
      float delta_j = (v_j - pred) * beta;
      float out_j = 0.0f;
      for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
        float s = rbuf[i] + delta_j * kh_p[i];
        rbuf[i] = s;
        out_j += s * qh[i];
      }
      qwen_scratch_b.lin.dn_out[k][h * QWEN_SSM_STATE + j] =
          out_j * QWEN_DN_SCALE;
    }
  }
}

#ifndef AIAH_HOST_TEST
__attribute__((noinline, target("avx2,fma"))) static void
deltanet_step_head_batch_spec_fused_avx2(
    float *__restrict__ M_live,
    const float (*__restrict__ prev_k_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ prev_v_pack)[QWEN_SSM_STATE],
    const float *__restrict__ prev_g, const float *__restrict__ prev_b,
    unsigned pend_k, const float (*__restrict__ q_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ k_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ v_pack)[QWEN_SSM_STATE],
    float (*__restrict__ out_pack)[QWEN_SSM_STATE], unsigned h,
    unsigned n_tok) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j += 2u) {
    float *row0 = M_live + (size_t)j * QWEN_SSM_STATE;
    float *row1 = row0 + QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf0 = M_live + (size_t)(j + 2u) * QWEN_SSM_STATE;
      const float *pf1 = pf0 + QWEN_SSM_STATE;
      if (pend_k > 0u) {
        for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 16u) {
          __builtin_prefetch(pf0 + off, 1, 2);
          __builtin_prefetch(pf1 + off, 1, 2);
        }
      } else {
        for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 16u) {
          __builtin_prefetch(pf0 + off, 0, 2);
          __builtin_prefetch(pf1 + off, 0, 2);
        }
      }
    }
    float rbuf0[QWEN_SSM_STATE] __attribute__((aligned(32)));
    float rbuf1[QWEN_SSM_STATE] __attribute__((aligned(32)));
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
      _mm256_store_ps(rbuf0 + i + 0u, _mm256_loadu_ps(row0 + i + 0u));
      _mm256_store_ps(rbuf0 + i + 8u, _mm256_loadu_ps(row0 + i + 8u));
      _mm256_store_ps(rbuf0 + i + 16u, _mm256_loadu_ps(row0 + i + 16u));
      _mm256_store_ps(rbuf0 + i + 24u, _mm256_loadu_ps(row0 + i + 24u));
      _mm256_store_ps(rbuf1 + i + 0u, _mm256_loadu_ps(row1 + i + 0u));
      _mm256_store_ps(rbuf1 + i + 8u, _mm256_loadu_ps(row1 + i + 8u));
      _mm256_store_ps(rbuf1 + i + 16u, _mm256_loadu_ps(row1 + i + 16u));
      _mm256_store_ps(rbuf1 + i + 24u, _mm256_loadu_ps(row1 + i + 24u));
    }
    if (pend_k > 0u) {
      for (unsigned p = 0u; p < pend_k; p++) {
        const float *kh_p = prev_k_pack[p];
        __m256 vg = _mm256_set1_ps(prev_g[p]);
        float pred0, pred1;
        dn_decay_pred_2rows_avx2(rbuf0, rbuf1, kh_p, vg, &pred0, &pred1);
        float beta = prev_b[p];
        __m256 vd0 = _mm256_set1_ps((prev_v_pack[p][j + 0u] - pred0) * beta);
        __m256 vd1 = _mm256_set1_ps((prev_v_pack[p][j + 1u] - pred1) * beta);
#pragma clang loop unroll(disable)
        for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
          __m256 kv = _mm256_load_ps(kh_p + i + 0u);
          _mm256_store_ps(
              rbuf0 + i + 0u,
              _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 0u)));
          _mm256_store_ps(
              rbuf1 + i + 0u,
              _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 0u)));

          kv = _mm256_load_ps(kh_p + i + 8u);
          _mm256_store_ps(
              rbuf0 + i + 8u,
              _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 8u)));
          _mm256_store_ps(
              rbuf1 + i + 8u,
              _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 8u)));

          kv = _mm256_load_ps(kh_p + i + 16u);
          _mm256_store_ps(
              rbuf0 + i + 16u,
              _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 16u)));
          _mm256_store_ps(
              rbuf1 + i + 16u,
              _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 16u)));

          kv = _mm256_load_ps(kh_p + i + 24u);
          _mm256_store_ps(
              rbuf0 + i + 24u,
              _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 24u)));
          _mm256_store_ps(
              rbuf1 + i + 24u,
              _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 24u)));
        }
      }
#pragma clang loop unroll(disable)
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
        _mm256_store_ps(row0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
        _mm256_store_ps(row0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
        _mm256_store_ps(row0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
        _mm256_store_ps(row0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
        _mm256_store_ps(row1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
        _mm256_store_ps(row1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
        _mm256_store_ps(row1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
        _mm256_store_ps(row1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
      }
    }
    for (unsigned k = 0u; k < n_tok; k++) {
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      __m256 vg = _mm256_set1_ps(dn_gexp_batch[k][h]);
      float pred0, pred1;
      dn_decay_pred_2rows_avx2(rbuf0, rbuf1, kh_p, vg, &pred0, &pred1);
      float beta = dn_beta_batch[k][h];
      __m256 vd0 = _mm256_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
      __m256 vd1 = _mm256_set1_ps((v_pack[k][j + 1u] - pred1) * beta);
      dn_update_out_2rows_avx2(rbuf0, rbuf1, kh_p, qh, vd0, vd1,
                               &out_pack[k][j + 0u], &out_pack[k][j + 1u]);
    }
  }
}

__attribute__((noinline, target("avx512f,fma"))) static void
deltanet_step_head_batch_spec_fused_avx512(
    float *__restrict__ M_live,
    const float (*__restrict__ prev_k_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ prev_v_pack)[QWEN_SSM_STATE],
    const float *__restrict__ prev_g, const float *__restrict__ prev_b,
    unsigned pend_k, const float (*__restrict__ q_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ k_pack)[QWEN_SSM_STATE],
    const float (*__restrict__ v_pack)[QWEN_SSM_STATE],
    float (*__restrict__ out_pack)[QWEN_SSM_STATE], unsigned h,
    unsigned n_tok) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j += 2u) {
    float *row0 = M_live + (size_t)j * QWEN_SSM_STATE;
    float *row1 = row0 + QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf0 = M_live + (size_t)(j + 2u) * QWEN_SSM_STATE;
      const float *pf1 = pf0 + QWEN_SSM_STATE;
      if (pend_k > 0u) {
        for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 16u) {
          __builtin_prefetch(pf0 + off, 1, 2);
          __builtin_prefetch(pf1 + off, 1, 2);
        }
      } else {
        for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 16u) {
          __builtin_prefetch(pf0 + off, 0, 2);
          __builtin_prefetch(pf1 + off, 0, 2);
        }
      }
    }

    __m512 r0 = _mm512_loadu_ps(row0 + 0);
    __m512 r1 = _mm512_loadu_ps(row0 + 16);
    __m512 r2 = _mm512_loadu_ps(row0 + 32);
    __m512 r3 = _mm512_loadu_ps(row0 + 48);
    __m512 r4 = _mm512_loadu_ps(row0 + 64);
    __m512 r5 = _mm512_loadu_ps(row0 + 80);
    __m512 r6 = _mm512_loadu_ps(row0 + 96);
    __m512 r7 = _mm512_loadu_ps(row0 + 112);

    __m512 s0 = _mm512_loadu_ps(row1 + 0);
    __m512 s1 = _mm512_loadu_ps(row1 + 16);
    __m512 s2 = _mm512_loadu_ps(row1 + 32);
    __m512 s3 = _mm512_loadu_ps(row1 + 48);
    __m512 s4 = _mm512_loadu_ps(row1 + 64);
    __m512 s5 = _mm512_loadu_ps(row1 + 80);
    __m512 s6 = _mm512_loadu_ps(row1 + 96);
    __m512 s7 = _mm512_loadu_ps(row1 + 112);

    if (pend_k > 0u) {
      for (unsigned p = 0u; p < pend_k; p++) {
        const float *kh_p = prev_k_pack[p];
        __m512 vg = _mm512_set1_ps(prev_g[p]);

        r0 = _mm512_mul_ps(r0, vg);
        s0 = _mm512_mul_ps(s0, vg);
        r1 = _mm512_mul_ps(r1, vg);
        s1 = _mm512_mul_ps(s1, vg);
        r2 = _mm512_mul_ps(r2, vg);
        s2 = _mm512_mul_ps(s2, vg);
        r3 = _mm512_mul_ps(r3, vg);
        s3 = _mm512_mul_ps(s3, vg);
        r4 = _mm512_mul_ps(r4, vg);
        s4 = _mm512_mul_ps(s4, vg);
        r5 = _mm512_mul_ps(r5, vg);
        s5 = _mm512_mul_ps(s5, vg);
        r6 = _mm512_mul_ps(r6, vg);
        s6 = _mm512_mul_ps(s6, vg);
        r7 = _mm512_mul_ps(r7, vg);
        s7 = _mm512_mul_ps(s7, vg);

        __m512 k0 = _mm512_load_ps(kh_p + 0);
        __m512 k1 = _mm512_load_ps(kh_p + 16);
        __m512 k2 = _mm512_load_ps(kh_p + 32);
        __m512 k3 = _mm512_load_ps(kh_p + 48);
        __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
        __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
        __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
        __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));
        pr0 = _mm512_add_ps(pr0, pr1);
        ps0 = _mm512_add_ps(ps0, ps1);

        __m512 k4 = _mm512_load_ps(kh_p + 64);
        __m512 k5 = _mm512_load_ps(kh_p + 80);
        __m512 k6 = _mm512_load_ps(kh_p + 96);
        __m512 k7 = _mm512_load_ps(kh_p + 112);
        __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
        __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
        __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));
        __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));
        pr0 = _mm512_add_ps(pr0, _mm512_add_ps(pr2, pr3));
        ps0 = _mm512_add_ps(ps0, _mm512_add_ps(ps2, ps3));

        float pred0, pred1;
        reduce_add_2x16_avx512(pr0, ps0, &pred0, &pred1);

        float beta = prev_b[p];
        __m512 vd0 = _mm512_set1_ps((prev_v_pack[p][j + 0u] - pred0) * beta);
        __m512 vd1 = _mm512_set1_ps((prev_v_pack[p][j + 1u] - pred1) * beta);

        r0 = _mm512_fmadd_ps(k0, vd0, r0);
        s0 = _mm512_fmadd_ps(k0, vd1, s0);
        r1 = _mm512_fmadd_ps(k1, vd0, r1);
        s1 = _mm512_fmadd_ps(k1, vd1, s1);
        r2 = _mm512_fmadd_ps(k2, vd0, r2);
        s2 = _mm512_fmadd_ps(k2, vd1, s2);
        r3 = _mm512_fmadd_ps(k3, vd0, r3);
        s3 = _mm512_fmadd_ps(k3, vd1, s3);
        r4 = _mm512_fmadd_ps(k4, vd0, r4);
        s4 = _mm512_fmadd_ps(k4, vd1, s4);
        r5 = _mm512_fmadd_ps(k5, vd0, r5);
        s5 = _mm512_fmadd_ps(k5, vd1, s5);
        r6 = _mm512_fmadd_ps(k6, vd0, r6);
        s6 = _mm512_fmadd_ps(k6, vd1, s6);
        r7 = _mm512_fmadd_ps(k7, vd0, r7);
        s7 = _mm512_fmadd_ps(k7, vd1, s7);
      }

      _mm512_store_ps(row0 + 0, r0);
      _mm512_store_ps(row0 + 16, r1);
      _mm512_store_ps(row0 + 32, r2);
      _mm512_store_ps(row0 + 48, r3);
      _mm512_store_ps(row0 + 64, r4);
      _mm512_store_ps(row0 + 80, r5);
      _mm512_store_ps(row0 + 96, r6);
      _mm512_store_ps(row0 + 112, r7);

      _mm512_store_ps(row1 + 0, s0);
      _mm512_store_ps(row1 + 16, s1);
      _mm512_store_ps(row1 + 32, s2);
      _mm512_store_ps(row1 + 48, s3);
      _mm512_store_ps(row1 + 64, s4);
      _mm512_store_ps(row1 + 80, s5);
      _mm512_store_ps(row1 + 96, s6);
      _mm512_store_ps(row1 + 112, s7);
    }

    if (n_tok > 0u) {
      __m512 vg0 = _mm512_set1_ps(dn_gexp_batch[0][h]);
      r0 = _mm512_mul_ps(r0, vg0);
      s0 = _mm512_mul_ps(s0, vg0);
      r1 = _mm512_mul_ps(r1, vg0);
      s1 = _mm512_mul_ps(s1, vg0);
      r2 = _mm512_mul_ps(r2, vg0);
      s2 = _mm512_mul_ps(s2, vg0);
      r3 = _mm512_mul_ps(r3, vg0);
      s3 = _mm512_mul_ps(s3, vg0);
      r4 = _mm512_mul_ps(r4, vg0);
      s4 = _mm512_mul_ps(s4, vg0);
      r5 = _mm512_mul_ps(r5, vg0);
      s5 = _mm512_mul_ps(s5, vg0);
      r6 = _mm512_mul_ps(r6, vg0);
      s6 = _mm512_mul_ps(s6, vg0);
      r7 = _mm512_mul_ps(r7, vg0);
      s7 = _mm512_mul_ps(s7, vg0);

      for (unsigned k = 0u; k + 1u < n_tok; k++) {
        const float *qh = q_pack[k];
        const float *kh_p = k_pack[k];

        __m512 k0 = _mm512_load_ps(kh_p + 0);
        __m512 k1 = _mm512_load_ps(kh_p + 16);
        __m512 k2 = _mm512_load_ps(kh_p + 32);
        __m512 k3 = _mm512_load_ps(kh_p + 48);
        __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
        __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
        __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
        __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));
        pr0 = _mm512_add_ps(pr0, pr1);
        ps0 = _mm512_add_ps(ps0, ps1);

        __m512 k4 = _mm512_load_ps(kh_p + 64);
        __m512 k5 = _mm512_load_ps(kh_p + 80);
        __m512 k6 = _mm512_load_ps(kh_p + 96);
        __m512 k7 = _mm512_load_ps(kh_p + 112);
        __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
        __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
        __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));
        __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));
        pr0 = _mm512_add_ps(pr0, _mm512_add_ps(pr2, pr3));
        ps0 = _mm512_add_ps(ps0, _mm512_add_ps(ps2, ps3));

        float pred0, pred1;
        reduce_add_2x16_avx512(pr0, ps0, &pred0, &pred1);

        float beta = dn_beta_batch[k][h];
        __m512 vd0 = _mm512_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
        __m512 vd1 = _mm512_set1_ps((v_pack[k][j + 1u] - pred1) * beta);
        __m512 vg_n = _mm512_set1_ps(dn_gexp_batch[k + 1u][h]);

        r0 = _mm512_fmadd_ps(k0, vd0, r0);
        s0 = _mm512_fmadd_ps(k0, vd1, s0);
        r1 = _mm512_fmadd_ps(k1, vd0, r1);
        s1 = _mm512_fmadd_ps(k1, vd1, s1);
        __m512 q0 = _mm512_load_ps(qh + 0);
        __m512 q1 = _mm512_load_ps(qh + 16);
        __m512 or0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));
        __m512 os0 = _mm512_fmadd_ps(s1, q1, _mm512_mul_ps(s0, q0));
        r0 = _mm512_mul_ps(r0, vg_n);
        s0 = _mm512_mul_ps(s0, vg_n);
        r1 = _mm512_mul_ps(r1, vg_n);
        s1 = _mm512_mul_ps(s1, vg_n);

        r2 = _mm512_fmadd_ps(k2, vd0, r2);
        s2 = _mm512_fmadd_ps(k2, vd1, s2);
        r3 = _mm512_fmadd_ps(k3, vd0, r3);
        s3 = _mm512_fmadd_ps(k3, vd1, s3);
        __m512 q2 = _mm512_load_ps(qh + 32);
        __m512 q3 = _mm512_load_ps(qh + 48);
        __m512 or1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));
        __m512 os1 = _mm512_fmadd_ps(s3, q3, _mm512_mul_ps(s2, q2));
        r2 = _mm512_mul_ps(r2, vg_n);
        s2 = _mm512_mul_ps(s2, vg_n);
        r3 = _mm512_mul_ps(r3, vg_n);
        s3 = _mm512_mul_ps(s3, vg_n);
        or0 = _mm512_add_ps(or0, or1);
        os0 = _mm512_add_ps(os0, os1);

        r4 = _mm512_fmadd_ps(k4, vd0, r4);
        s4 = _mm512_fmadd_ps(k4, vd1, s4);
        r5 = _mm512_fmadd_ps(k5, vd0, r5);
        s5 = _mm512_fmadd_ps(k5, vd1, s5);
        __m512 q4 = _mm512_load_ps(qh + 64);
        __m512 q5 = _mm512_load_ps(qh + 80);
        __m512 or2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));
        __m512 os2 = _mm512_fmadd_ps(s5, q5, _mm512_mul_ps(s4, q4));
        r4 = _mm512_mul_ps(r4, vg_n);
        s4 = _mm512_mul_ps(s4, vg_n);
        r5 = _mm512_mul_ps(r5, vg_n);
        s5 = _mm512_mul_ps(s5, vg_n);

        r6 = _mm512_fmadd_ps(k6, vd0, r6);
        s6 = _mm512_fmadd_ps(k6, vd1, s6);
        r7 = _mm512_fmadd_ps(k7, vd0, r7);
        s7 = _mm512_fmadd_ps(k7, vd1, s7);
        __m512 q6 = _mm512_load_ps(qh + 96);
        __m512 q7 = _mm512_load_ps(qh + 112);
        __m512 or3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));
        __m512 os3 = _mm512_fmadd_ps(s7, q7, _mm512_mul_ps(s6, q6));
        r6 = _mm512_mul_ps(r6, vg_n);
        s6 = _mm512_mul_ps(s6, vg_n);
        r7 = _mm512_mul_ps(r7, vg_n);
        s7 = _mm512_mul_ps(s7, vg_n);

        float out0, out1;
        reduce_add_2x16_packed_avx512(
            _mm512_add_ps(or0, _mm512_add_ps(or2, or3)),
            _mm512_add_ps(os0, _mm512_add_ps(os2, os3)), &out0, &out1);
        out_pack[k][j + 0u] = out0;
        out_pack[k][j + 1u] = out1;
      }

      {
        unsigned k = n_tok - 1u;
        const float *qh = q_pack[k];
        const float *kh_p = k_pack[k];

        __m512 k0 = _mm512_load_ps(kh_p + 0);
        __m512 k1 = _mm512_load_ps(kh_p + 16);
        __m512 k2 = _mm512_load_ps(kh_p + 32);
        __m512 k3 = _mm512_load_ps(kh_p + 48);
        __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
        __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
        __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
        __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));
        pr0 = _mm512_add_ps(pr0, pr1);
        ps0 = _mm512_add_ps(ps0, ps1);

        __m512 k4 = _mm512_load_ps(kh_p + 64);
        __m512 k5 = _mm512_load_ps(kh_p + 80);
        __m512 k6 = _mm512_load_ps(kh_p + 96);
        __m512 k7 = _mm512_load_ps(kh_p + 112);
        __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
        __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
        __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));
        __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));
        pr0 = _mm512_add_ps(pr0, _mm512_add_ps(pr2, pr3));
        ps0 = _mm512_add_ps(ps0, _mm512_add_ps(ps2, ps3));

        float pred0, pred1;
        reduce_add_2x16_avx512(pr0, ps0, &pred0, &pred1);

        float beta = dn_beta_batch[k][h];
        __m512 vd0 = _mm512_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
        __m512 vd1 = _mm512_set1_ps((v_pack[k][j + 1u] - pred1) * beta);

        r0 = _mm512_fmadd_ps(k0, vd0, r0);
        s0 = _mm512_fmadd_ps(k0, vd1, s0);
        r1 = _mm512_fmadd_ps(k1, vd0, r1);
        s1 = _mm512_fmadd_ps(k1, vd1, s1);
        r2 = _mm512_fmadd_ps(k2, vd0, r2);
        s2 = _mm512_fmadd_ps(k2, vd1, s2);
        r3 = _mm512_fmadd_ps(k3, vd0, r3);
        s3 = _mm512_fmadd_ps(k3, vd1, s3);
        r4 = _mm512_fmadd_ps(k4, vd0, r4);
        s4 = _mm512_fmadd_ps(k4, vd1, s4);
        r5 = _mm512_fmadd_ps(k5, vd0, r5);
        s5 = _mm512_fmadd_ps(k5, vd1, s5);
        r6 = _mm512_fmadd_ps(k6, vd0, r6);
        s6 = _mm512_fmadd_ps(k6, vd1, s6);
        r7 = _mm512_fmadd_ps(k7, vd0, r7);
        s7 = _mm512_fmadd_ps(k7, vd1, s7);

        __m512 q0 = _mm512_load_ps(qh + 0);
        __m512 q1 = _mm512_load_ps(qh + 16);
        __m512 or0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));
        __m512 os0 = _mm512_fmadd_ps(s1, q1, _mm512_mul_ps(s0, q0));
        __m512 q2 = _mm512_load_ps(qh + 32);
        __m512 q3 = _mm512_load_ps(qh + 48);
        __m512 or1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));
        __m512 os1 = _mm512_fmadd_ps(s3, q3, _mm512_mul_ps(s2, q2));
        __m512 q4 = _mm512_load_ps(qh + 64);
        __m512 q5 = _mm512_load_ps(qh + 80);
        __m512 or2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));
        __m512 os2 = _mm512_fmadd_ps(s5, q5, _mm512_mul_ps(s4, q4));
        __m512 q6 = _mm512_load_ps(qh + 96);
        __m512 q7 = _mm512_load_ps(qh + 112);
        __m512 or3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));
        __m512 os3 = _mm512_fmadd_ps(s7, q7, _mm512_mul_ps(s6, q6));

        float out0, out1;
        reduce_add_2x16_packed_avx512(
            _mm512_add_ps(_mm512_add_ps(or0, or1), _mm512_add_ps(or2, or3)),
            _mm512_add_ps(_mm512_add_ps(os0, os1), _mm512_add_ps(os2, os3)),
            &out0, &out1);
        out_pack[k][j + 0u] = out0;
        out_pack[k][j + 1u] = out1;
      }
    }
  }
}

// A6 fused 128-float batched DeltaNet epilogue (scale + rms_norm + silu_mul):
// Reads L1d-hot out_pack[k], scales by QWEN_DN_SCALE into 8 ZMMs (0 spills),
// computes exact rms_norm_avx512 + silu_mul_avx512 in registers, and stores
// directly into stack tmp_head[128] (or dn_out when !prep_q8_0). 0-ULP exact.
__attribute__((noinline, target("avx512f,fma"))) static void
dn_scale_rms_norm_silu_mul_128_avx512(const float *__restrict__ raw,
                                      const float *__restrict__ z,
                                      const float *__restrict__ w, float scale,
                                      float eps, float *__restrict__ out) {
  const __m512 vscale = _mm512_set1_ps(scale);
  const __m512 v0 = _mm512_mul_ps(_mm512_load_ps(raw + 0u), vscale);
  const __m512 v1 = _mm512_mul_ps(_mm512_load_ps(raw + 16u), vscale);
  __m512 acc0 = _mm512_mul_ps(v0, v0);
  __m512 acc1 = _mm512_mul_ps(v1, v1);

  const __m512 v2 = _mm512_mul_ps(_mm512_load_ps(raw + 32u), vscale);
  const __m512 v3 = _mm512_mul_ps(_mm512_load_ps(raw + 48u), vscale);
  acc0 = _mm512_fmadd_ps(v2, v2, acc0);
  acc1 = _mm512_fmadd_ps(v3, v3, acc1);

  const __m512 v4 = _mm512_mul_ps(_mm512_load_ps(raw + 64u), vscale);
  const __m512 v5 = _mm512_mul_ps(_mm512_load_ps(raw + 80u), vscale);
  acc0 = _mm512_fmadd_ps(v4, v4, acc0);
  acc1 = _mm512_fmadd_ps(v5, v5, acc1);

  const __m512 v6 = _mm512_mul_ps(_mm512_load_ps(raw + 96u), vscale);
  const __m512 v7 = _mm512_mul_ps(_mm512_load_ps(raw + 112u), vscale);
  acc0 = _mm512_fmadd_ps(v6, v6, acc0);
  acc1 = _mm512_fmadd_ps(v7, v7, acc1);

  float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
  float inv = 1.0f / root(sum / (float)QWEN_SSM_STATE + eps);
  const __m512 vinv = _mm512_set1_ps(inv);

#define DN_NORM_SILU_16_AVX512(vv_, off_)                                      \
  do {                                                                         \
    __m512 nv_ = _mm512_mul_ps(_mm512_mul_ps((vv_), vinv),                     \
                               _mm512_loadu_ps(w + (off_)));                   \
    __m512 sv_ = silu_avx512(_mm512_loadu_ps(z + (off_)));                     \
    _mm512_storeu_ps(out + (off_), _mm512_mul_ps(sv_, nv_));                   \
  } while (0)
  DN_NORM_SILU_16_AVX512(v0, 0u);
  DN_NORM_SILU_16_AVX512(v1, 16u);
  DN_NORM_SILU_16_AVX512(v2, 32u);
  DN_NORM_SILU_16_AVX512(v3, 48u);
  DN_NORM_SILU_16_AVX512(v4, 64u);
  DN_NORM_SILU_16_AVX512(v5, 80u);
  DN_NORM_SILU_16_AVX512(v6, 96u);
  DN_NORM_SILU_16_AVX512(v7, 112u);
#undef DN_NORM_SILU_16_AVX512
}

__attribute__((noinline, target("avx2,fma"))) static void
dn_scale_rms_norm_silu_mul_128_avx2(const float *__restrict__ raw,
                                    const float *__restrict__ z,
                                    const float *__restrict__ w, float scale,
                                    float eps, float *__restrict__ out) {
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with dn_scale_rms_norm_silu_mul_128_avx512).
  const __m256 vscale = _mm256_set1_ps(scale);
  __m256 acc0_lo = _mm256_setzero_ps();
  __m256 acc0_hi = _mm256_setzero_ps();
  __m256 acc1_lo = _mm256_setzero_ps();
  __m256 acc1_hi = _mm256_setzero_ps();
  for (unsigned i = 0u; i < QWEN_SSM_STATE; i += 32u) {
    __m256 v0l = _mm256_mul_ps(_mm256_load_ps(raw + i + 0u), vscale);
    __m256 v0h = _mm256_mul_ps(_mm256_load_ps(raw + i + 8u), vscale);
    __m256 v1l = _mm256_mul_ps(_mm256_load_ps(raw + i + 16u), vscale);
    __m256 v1h = _mm256_mul_ps(_mm256_load_ps(raw + i + 24u), vscale);
    acc0_lo = _mm256_fmadd_ps(v0l, v0l, acc0_lo);
    acc0_hi = _mm256_fmadd_ps(v0h, v0h, acc0_hi);
    acc1_lo = _mm256_fmadd_ps(v1l, v1l, acc1_lo);
    acc1_hi = _mm256_fmadd_ps(v1h, v1h, acc1_hi);
  }
  float sum = hsum8_ps_core(_mm256_add_ps(_mm256_add_ps(acc0_lo, acc1_lo),
                                          _mm256_add_ps(acc0_hi, acc1_hi)));
  float inv = 1.0f / root(sum / (float)QWEN_SSM_STATE + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  for (unsigned i = 0u; i < QWEN_SSM_STATE; i += 8u) {
    __m256 v = _mm256_mul_ps(_mm256_load_ps(raw + i), vscale);
    __m256 nv = _mm256_mul_ps(_mm256_mul_ps(v, vinv), _mm256_loadu_ps(w + i));
    __m256 sv = silu_avx2(_mm256_loadu_ps(z + i));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(sv, nv));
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
static int dn_cur_ba_flat_q8_0;
static const QwenLayer *dn_cur_layer;

// ---------------------------------------------------------------------------
// Full Gated Grouped-Query Attention parallel head workers (16 Q / 4 KV heads)
// ---------------------------------------------------------------------------
static unsigned fa_cur_idx;
static unsigned fa_cur_pos;
static unsigned fa_cur_batch_n;
static const float *fa_cur_qn;
static const float *fa_cur_kn;
static int fa_cur_prep_q8k;
static const QwenLayer *fa_cur_layer;
static int fa_cur_fuse_qkv;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx2,fma,f16c"))) AIAH_API float
dot_f32_f16_avx2(const float *q, const uint16_t *k) {
  __m256 acc_lo = _mm256_setzero_ps();
  __m256 acc_hi = _mm256_setzero_ps();
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 16u) {
    __m256 kvl = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0u)));
    __m256 kvh = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8u)));
    acc_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 0u), kvl, acc_lo);
    acc_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8u), kvh, acc_hi);
  }
  return hsum8_ps(_mm256_add_ps(acc_lo, acc_hi));
}

__attribute__((target("avx2,fma,f16c"))) AIAH_API void
axpy_f16_avx2(float *out, const uint16_t *v, float w) {
  __m256 vw = _mm256_set1_ps(w);
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 8) {
    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
    __m256 cur = _mm256_loadu_ps(out + d);
    _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vw, vv, cur));
  }
}

// 4-query-head grouped Q*K dot product: loads & F16C-converts K[t] ONCE for
// all 4 Q heads sharing the same KV head (4x less KV-cache bandwidth).
__attribute__((target("avx512f,avx512vl,fma,f16c"))) AIAH_API void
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
  float ds[4];
  _mm_storeu_ps(ds, hsum4x16_512_ps(a0, a1, a2, a3));
  *d0 = ds[0];
  *d1 = ds[1];
  *d2 = ds[2];
  *d3 = ds[3];
}

#if AIAH_ENABLE_BATCH_PREFILL
// 4-token x 4-Q-head (16 Q vectors) fused Q*K dot product: passes 4 contiguous
// token-group base pointers (q_k + {0,256,512,768}) so all 6 args fit in GPRs
// (0 pointer spills, 17/32 ZMMs, 4x less K bandwidth & 4x hsum4x16_512_ps).
__attribute__((noinline, target("avx512f,avx512vl,fma,f16c"))) static void
dot16_f32_f16_avx512(const float *q0, const float *q1, const float *q2,
                     const float *q3, const uint16_t *k, float out_d[16]) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
  __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
  __m512 a8 = _mm512_setzero_ps(), a9 = _mm512_setzero_ps();
  __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
  __m512 a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
  __m512 a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
#pragma clang loop unroll_count(2)
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 16u) {
    __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d)));
    a0 = _mm512_fmadd_ps(_mm512_load_ps(q0 + d + 0u * QWEN_HEAD_DIM), kv, a0);
    a1 = _mm512_fmadd_ps(_mm512_load_ps(q0 + d + 1u * QWEN_HEAD_DIM), kv, a1);
    a2 = _mm512_fmadd_ps(_mm512_load_ps(q0 + d + 2u * QWEN_HEAD_DIM), kv, a2);
    a3 = _mm512_fmadd_ps(_mm512_load_ps(q0 + d + 3u * QWEN_HEAD_DIM), kv, a3);
    a4 = _mm512_fmadd_ps(_mm512_load_ps(q1 + d + 0u * QWEN_HEAD_DIM), kv, a4);
    a5 = _mm512_fmadd_ps(_mm512_load_ps(q1 + d + 1u * QWEN_HEAD_DIM), kv, a5);
    a6 = _mm512_fmadd_ps(_mm512_load_ps(q1 + d + 2u * QWEN_HEAD_DIM), kv, a6);
    a7 = _mm512_fmadd_ps(_mm512_load_ps(q1 + d + 3u * QWEN_HEAD_DIM), kv, a7);
    a8 = _mm512_fmadd_ps(_mm512_load_ps(q2 + d + 0u * QWEN_HEAD_DIM), kv, a8);
    a9 = _mm512_fmadd_ps(_mm512_load_ps(q2 + d + 1u * QWEN_HEAD_DIM), kv, a9);
    a10 = _mm512_fmadd_ps(_mm512_load_ps(q2 + d + 2u * QWEN_HEAD_DIM), kv, a10);
    a11 = _mm512_fmadd_ps(_mm512_load_ps(q2 + d + 3u * QWEN_HEAD_DIM), kv, a11);
    a12 = _mm512_fmadd_ps(_mm512_load_ps(q3 + d + 0u * QWEN_HEAD_DIM), kv, a12);
    a13 = _mm512_fmadd_ps(_mm512_load_ps(q3 + d + 1u * QWEN_HEAD_DIM), kv, a13);
    a14 = _mm512_fmadd_ps(_mm512_load_ps(q3 + d + 2u * QWEN_HEAD_DIM), kv, a14);
    a15 = _mm512_fmadd_ps(_mm512_load_ps(q3 + d + 3u * QWEN_HEAD_DIM), kv, a15);
  }
  _mm_storeu_ps(out_d + 0, hsum4x16_512_ps(a0, a1, a2, a3));
  _mm_storeu_ps(out_d + 4, hsum4x16_512_ps(a4, a5, a6, a7));
  _mm_storeu_ps(out_d + 8, hsum4x16_512_ps(a8, a9, a10, a11));
  _mm_storeu_ps(out_d + 12, hsum4x16_512_ps(a12, a13, a14, a15));
}

// 2-token x 4-Q-head (8 Q vectors) fused AVX-512 Q*K dot product:
// 8 acc + 1 kv = 9/32 ZMMs (0 spills), 2x less K bandwidth & 2x hsum4x16_512_ps;
// 0-ULP bit-exact with dot4_f32_f16_avx512 and dot16_f32_f16_avx512.
__attribute__((always_inline, target("avx512f,avx512vl,fma,f16c"))) static inline void
dot8_f32_f16_avx512(const float *q0, const float *q1, const uint16_t *k,
                    __m128 *out0, __m128 *out1) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
  __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
#pragma clang loop unroll_count(2)
  for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 16u) {
    __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d)));
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d + 0u * QWEN_HEAD_DIM), kv, a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d + 1u * QWEN_HEAD_DIM), kv, a1);
    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d + 2u * QWEN_HEAD_DIM), kv, a2);
    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d + 3u * QWEN_HEAD_DIM), kv, a3);
    a4 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d + 0u * QWEN_HEAD_DIM), kv, a4);
    a5 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d + 1u * QWEN_HEAD_DIM), kv, a5);
    a6 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d + 2u * QWEN_HEAD_DIM), kv, a6);
    a7 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d + 3u * QWEN_HEAD_DIM), kv, a7);
  }
  *out0 = hsum4x16_512_ps(a0, a1, a2, a3);
  *out1 = hsum4x16_512_ps(a4, a5, a6, a7);
}

// 2-token x 4-Q-head (8 outputs) single-pass T_c=64 tiled V-cache accumulation:
// Each 64-token tile of V (32 KiB) stays 100% L1d-resident across all 8 d-strips
// (8x less V-cache DRAM/L2 traffic vs untiled, 0-ULP bit-exact FMA order).
__attribute__((noinline, target("avx512f,fma,f16c"))) static void
accum8_v_gated_f16_avx512(float *const o[8], const uint16_t *v_head,
                          const float *const sc[8], const float inv[8],
                          const float *const g[8], unsigned len0,
                          unsigned len1) {
  float acc_buf[8][QWEN_HEAD_DIM] __attribute__((aligned(64)));
  const unsigned tile_c = 64u;
  for (unsigned t0 = 0; t0 < len1; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len1)
      t_end = len1;
    unsigned t_mid = t_end < len0 ? t_end : len0;
    int is_first = (t0 == 0u);
#pragma clang loop unroll(disable)
    for (unsigned blk = 0; blk < QWEN_HEAD_DIM; blk += 32u) {
      __m512 a00, a01, a10, a11, a20, a21, a30, a31;
      __m512 a40, a41, a50, a51, a60, a61, a70, a71;
      if (is_first) {
        a00 = _mm512_setzero_ps(); a01 = _mm512_setzero_ps();
        a10 = _mm512_setzero_ps(); a11 = _mm512_setzero_ps();
        a20 = _mm512_setzero_ps(); a21 = _mm512_setzero_ps();
        a30 = _mm512_setzero_ps(); a31 = _mm512_setzero_ps();
        a40 = _mm512_setzero_ps(); a41 = _mm512_setzero_ps();
        a50 = _mm512_setzero_ps(); a51 = _mm512_setzero_ps();
        a60 = _mm512_setzero_ps(); a61 = _mm512_setzero_ps();
        a70 = _mm512_setzero_ps(); a71 = _mm512_setzero_ps();
      } else {
        a00 = _mm512_load_ps(acc_buf[0] + blk + 0u);
        a01 = _mm512_load_ps(acc_buf[0] + blk + 16u);
        a10 = _mm512_load_ps(acc_buf[1] + blk + 0u);
        a11 = _mm512_load_ps(acc_buf[1] + blk + 16u);
        a20 = _mm512_load_ps(acc_buf[2] + blk + 0u);
        a21 = _mm512_load_ps(acc_buf[2] + blk + 16u);
        a30 = _mm512_load_ps(acc_buf[3] + blk + 0u);
        a31 = _mm512_load_ps(acc_buf[3] + blk + 16u);
        a40 = _mm512_load_ps(acc_buf[4] + blk + 0u);
        a41 = _mm512_load_ps(acc_buf[4] + blk + 16u);
        a50 = _mm512_load_ps(acc_buf[5] + blk + 0u);
        a51 = _mm512_load_ps(acc_buf[5] + blk + 16u);
        a60 = _mm512_load_ps(acc_buf[6] + blk + 0u);
        a61 = _mm512_load_ps(acc_buf[6] + blk + 16u);
        a70 = _mm512_load_ps(acc_buf[7] + blk + 0u);
        a71 = _mm512_load_ps(acc_buf[7] + blk + 16u);
      }
      const uint16_t *vp = v_head + blk;
      for (unsigned t = t0; t < t_mid; t++) {
        const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
        __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 0)));
        __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 16)));
        __m512 w0 = _mm512_set1_ps(sc[0][t]);
        a00 = _mm512_fmadd_ps(w0, v0, a00);
        a01 = _mm512_fmadd_ps(w0, v1, a01);
        __m512 w1 = _mm512_set1_ps(sc[1][t]);
        a10 = _mm512_fmadd_ps(w1, v0, a10);
        a11 = _mm512_fmadd_ps(w1, v1, a11);
        __m512 w2 = _mm512_set1_ps(sc[2][t]);
        a20 = _mm512_fmadd_ps(w2, v0, a20);
        a21 = _mm512_fmadd_ps(w2, v1, a21);
        __m512 w3 = _mm512_set1_ps(sc[3][t]);
        a30 = _mm512_fmadd_ps(w3, v0, a30);
        a31 = _mm512_fmadd_ps(w3, v1, a31);
        __m512 w4 = _mm512_set1_ps(sc[4][t]);
        a40 = _mm512_fmadd_ps(w4, v0, a40);
        a41 = _mm512_fmadd_ps(w4, v1, a41);
        __m512 w5 = _mm512_set1_ps(sc[5][t]);
        a50 = _mm512_fmadd_ps(w5, v0, a50);
        a51 = _mm512_fmadd_ps(w5, v1, a51);
        __m512 w6 = _mm512_set1_ps(sc[6][t]);
        a60 = _mm512_fmadd_ps(w6, v0, a60);
        a61 = _mm512_fmadd_ps(w6, v1, a61);
        __m512 w7 = _mm512_set1_ps(sc[7][t]);
        a70 = _mm512_fmadd_ps(w7, v0, a70);
        a71 = _mm512_fmadd_ps(w7, v1, a71);
      }
      unsigned t_rem = t0 > len0 ? t0 : len0;
      for (unsigned t = t_rem; t < t_end; t++) {
        const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
        __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 0)));
        __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 16)));
        __m512 w4 = _mm512_set1_ps(sc[4][t]);
        a40 = _mm512_fmadd_ps(w4, v0, a40);
        a41 = _mm512_fmadd_ps(w4, v1, a41);
        __m512 w5 = _mm512_set1_ps(sc[5][t]);
        a50 = _mm512_fmadd_ps(w5, v0, a50);
        a51 = _mm512_fmadd_ps(w5, v1, a51);
        __m512 w6 = _mm512_set1_ps(sc[6][t]);
        a60 = _mm512_fmadd_ps(w6, v0, a60);
        a61 = _mm512_fmadd_ps(w6, v1, a61);
        __m512 w7 = _mm512_set1_ps(sc[7][t]);
        a70 = _mm512_fmadd_ps(w7, v0, a70);
        a71 = _mm512_fmadd_ps(w7, v1, a71);
      }
      _mm512_store_ps(acc_buf[0] + blk + 0u, a00);
      _mm512_store_ps(acc_buf[0] + blk + 16u, a01);
      _mm512_store_ps(acc_buf[1] + blk + 0u, a10);
      _mm512_store_ps(acc_buf[1] + blk + 16u, a11);
      _mm512_store_ps(acc_buf[2] + blk + 0u, a20);
      _mm512_store_ps(acc_buf[2] + blk + 16u, a21);
      _mm512_store_ps(acc_buf[3] + blk + 0u, a30);
      _mm512_store_ps(acc_buf[3] + blk + 16u, a31);
      _mm512_store_ps(acc_buf[4] + blk + 0u, a40);
      _mm512_store_ps(acc_buf[4] + blk + 16u, a41);
      _mm512_store_ps(acc_buf[5] + blk + 0u, a50);
      _mm512_store_ps(acc_buf[5] + blk + 16u, a51);
      _mm512_store_ps(acc_buf[6] + blk + 0u, a60);
      _mm512_store_ps(acc_buf[6] + blk + 16u, a61);
      _mm512_store_ps(acc_buf[7] + blk + 0u, a70);
      _mm512_store_ps(acc_buf[7] + blk + 16u, a71);
    }
  }
  for (unsigned idx = 0; idx < 8u; idx++) {
    __m512 vi = _mm512_set1_ps(inv[idx]);
    float *op = o[idx];
    const float *gp = g[idx];
    const float *ap = acc_buf[idx];
    for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 16u) {
      _mm512_storeu_ps(
          op + d,
          _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(ap + d), vi),
                        sigmoid_avx512(_mm512_loadu_ps(gp + d))));
    }
  }
}
#endif

// 4-query-head single-pass T_c=64 tiled V-cache accumulation over contiguous
// head-major FP16 V ([t][256], 512 B stride): 4x less V-cache bandwidth vs
// untiled, 0-ULP bit-exact FMA order, fused in-register gating.
__attribute__((target("avx512f,fma,f16c"))) AIAH_API void
accum4_v_gated_f16_avx512(float *o0, float *o1, float *o2, float *o3,
                          const uint16_t *v_head, const float *sc0,
                          const float *sc1, const float *sc2, const float *sc3,
                          float inv0, float inv1, float inv2, float inv3,
                          const float *g0, const float *g1, const float *g2,
                          const float *g3, unsigned len) {
  float acc_buf[4][QWEN_HEAD_DIM] __attribute__((aligned(64)));
  const unsigned tile_c = 64u;
  for (unsigned t0 = 0; t0 < len; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len)
      t_end = len;
    int is_first = (t0 == 0u);
#pragma clang loop unroll(disable)
    for (unsigned blk = 0; blk < QWEN_HEAD_DIM; blk += 64u) {
      __m512 a00, a01, a02, a03;
      __m512 a10, a11, a12, a13;
      __m512 a20, a21, a22, a23;
      __m512 a30, a31, a32, a33;
      if (is_first) {
        a00 = _mm512_setzero_ps(); a01 = _mm512_setzero_ps();
        a02 = _mm512_setzero_ps(); a03 = _mm512_setzero_ps();
        a10 = _mm512_setzero_ps(); a11 = _mm512_setzero_ps();
        a12 = _mm512_setzero_ps(); a13 = _mm512_setzero_ps();
        a20 = _mm512_setzero_ps(); a21 = _mm512_setzero_ps();
        a22 = _mm512_setzero_ps(); a23 = _mm512_setzero_ps();
        a30 = _mm512_setzero_ps(); a31 = _mm512_setzero_ps();
        a32 = _mm512_setzero_ps(); a33 = _mm512_setzero_ps();
      } else {
        a00 = _mm512_load_ps(acc_buf[0] + blk + 0u);
        a01 = _mm512_load_ps(acc_buf[0] + blk + 16u);
        a02 = _mm512_load_ps(acc_buf[0] + blk + 32u);
        a03 = _mm512_load_ps(acc_buf[0] + blk + 48u);
        a10 = _mm512_load_ps(acc_buf[1] + blk + 0u);
        a11 = _mm512_load_ps(acc_buf[1] + blk + 16u);
        a12 = _mm512_load_ps(acc_buf[1] + blk + 32u);
        a13 = _mm512_load_ps(acc_buf[1] + blk + 48u);
        a20 = _mm512_load_ps(acc_buf[2] + blk + 0u);
        a21 = _mm512_load_ps(acc_buf[2] + blk + 16u);
        a22 = _mm512_load_ps(acc_buf[2] + blk + 32u);
        a23 = _mm512_load_ps(acc_buf[2] + blk + 48u);
        a30 = _mm512_load_ps(acc_buf[3] + blk + 0u);
        a31 = _mm512_load_ps(acc_buf[3] + blk + 16u);
        a32 = _mm512_load_ps(acc_buf[3] + blk + 32u);
        a33 = _mm512_load_ps(acc_buf[3] + blk + 48u);
      }
      const uint16_t *vp = v_head + blk;
      for (unsigned t = t0; t < t_end; t++) {
        const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
        __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 0)));
        __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 16)));
        __m512 v2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 32)));
        __m512 v3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vt + 48)));
        __m512 w0 = _mm512_set1_ps(sc0[t]);
        a00 = _mm512_fmadd_ps(w0, v0, a00);
        a01 = _mm512_fmadd_ps(w0, v1, a01);
        a02 = _mm512_fmadd_ps(w0, v2, a02);
        a03 = _mm512_fmadd_ps(w0, v3, a03);
        __m512 w1 = _mm512_set1_ps(sc1[t]);
        a10 = _mm512_fmadd_ps(w1, v0, a10);
        a11 = _mm512_fmadd_ps(w1, v1, a11);
        a12 = _mm512_fmadd_ps(w1, v2, a12);
        a13 = _mm512_fmadd_ps(w1, v3, a13);
        __m512 w2 = _mm512_set1_ps(sc2[t]);
        a20 = _mm512_fmadd_ps(w2, v0, a20);
        a21 = _mm512_fmadd_ps(w2, v1, a21);
        a22 = _mm512_fmadd_ps(w2, v2, a22);
        a23 = _mm512_fmadd_ps(w2, v3, a23);
        __m512 w3 = _mm512_set1_ps(sc3[t]);
        a30 = _mm512_fmadd_ps(w3, v0, a30);
        a31 = _mm512_fmadd_ps(w3, v1, a31);
        a32 = _mm512_fmadd_ps(w3, v2, a32);
        a33 = _mm512_fmadd_ps(w3, v3, a33);
      }
      _mm512_store_ps(acc_buf[0] + blk + 0u, a00);
      _mm512_store_ps(acc_buf[0] + blk + 16u, a01);
      _mm512_store_ps(acc_buf[0] + blk + 32u, a02);
      _mm512_store_ps(acc_buf[0] + blk + 48u, a03);
      _mm512_store_ps(acc_buf[1] + blk + 0u, a10);
      _mm512_store_ps(acc_buf[1] + blk + 16u, a11);
      _mm512_store_ps(acc_buf[1] + blk + 32u, a12);
      _mm512_store_ps(acc_buf[1] + blk + 48u, a13);
      _mm512_store_ps(acc_buf[2] + blk + 0u, a20);
      _mm512_store_ps(acc_buf[2] + blk + 16u, a21);
      _mm512_store_ps(acc_buf[2] + blk + 32u, a22);
      _mm512_store_ps(acc_buf[2] + blk + 48u, a23);
      _mm512_store_ps(acc_buf[3] + blk + 0u, a30);
      _mm512_store_ps(acc_buf[3] + blk + 16u, a31);
      _mm512_store_ps(acc_buf[3] + blk + 32u, a32);
      _mm512_store_ps(acc_buf[3] + blk + 48u, a33);
    }
  }
  float *os[4] = {o0, o1, o2, o3};
  const float *gs[4] = {g0, g1, g2, g3};
  float invs[4] = {inv0, inv1, inv2, inv3};
  for (unsigned idx = 0; idx < 4u; idx++) {
    __m512 vi = _mm512_set1_ps(invs[idx]);
    float *op = os[idx];
    const float *gp = gs[idx];
    const float *ap = acc_buf[idx];
    for (unsigned d = 0; d < QWEN_HEAD_DIM; d += 16u) {
      _mm512_storeu_ps(
          op + d,
          _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(ap + d), vi),
                        sigmoid_avx512(_mm512_loadu_ps(gp + d))));
    }
  }
}

__attribute__((target("avx512f,fma"))) AIAH_API float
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

__attribute__((target("avx512f,f16c"))) AIAH_API void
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

__attribute__((target("avx512f,fma"))) AIAH_API void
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

// 0-ULP bit-exact AVX2 emulation of quant.h hsum4x16_512_ps:
// Reduces 4 16-float accumulators (each split into lo=0..7, hi=8..15) with
// the exact same IEEE-754 addition pairing as hsum4x16_512_ps.
__attribute__((always_inline, target("avx2"))) static inline __m256
hsum4x8_lanes_avx2(__m256 y0, __m256 y1, __m256 y2, __m256 y3) {
  __m256 t0 = _mm256_unpacklo_ps(y0, y1);
  __m256 t1 = _mm256_unpackhi_ps(y0, y1);
  __m256 t2 = _mm256_unpacklo_ps(y2, y3);
  __m256 t3 = _mm256_unpackhi_ps(y2, y3);
  __m256 s01 = _mm256_add_ps(t0, t1);
  __m256 s23 = _mm256_add_ps(t2, t3);
  __m256 lo = _mm256_shuffle_ps(s01, s23, 0x44);
  __m256 hi = _mm256_shuffle_ps(s01, s23, 0xee);
  return _mm256_add_ps(lo, hi);
}

__attribute__((always_inline, target("avx2"))) static inline __m128
hsum4x16_avx2(__m256 a0_lo, __m256 a0_hi, __m256 a1_lo, __m256 a1_hi,
              __m256 a2_lo, __m256 a2_hi, __m256 a3_lo, __m256 a3_hi) {
  __m256 m_lo = hsum4x8_lanes_avx2(a0_lo, a1_lo, a2_lo, a3_lo);
  __m256 m_hi = hsum4x8_lanes_avx2(a0_hi, a1_hi, a2_hi, a3_hi);
  __m256 y = _mm256_add_ps(m_lo, m_hi);
  return _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1));
}

__attribute__((target("avx2,fma,f16c"))) AIAH_API void
dot4_f32_f16_avx2(const float *q0, const float *q1, const float *q2,
                  const float *q3, const uint16_t *k, float *d0, float *d1,
                  float *d2, float *d3) {
  // 8 acc (4 x lo/hi) + 1 kv = 9/16 YMMs (0 spills), 0-ULP bit-exact with
  // dot4_f32_f16_avx512.
  __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
  __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
  __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
  __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
  for (unsigned d = 0u; d < QWEN_HEAD_DIM; d += 16u) {
    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0u)));
    a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u), kv, a0_lo);
    a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 0u), kv, a1_lo);
    a2_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d + 0u), kv, a2_lo);
    a3_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d + 0u), kv, a3_lo);
    kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8u)));
    a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u), kv, a0_hi);
    a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8u), kv, a1_hi);
    a2_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d + 8u), kv, a2_hi);
    a3_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d + 8u), kv, a3_hi);
  }
  float ds[4];
  _mm_storeu_ps(ds, hsum4x16_avx2(a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi,
                                  a3_lo, a3_hi));
  *d0 = ds[0];
  *d1 = ds[1];
  *d2 = ds[2];
  *d3 = ds[3];
}

__attribute__((target("avx2,fma"))) AIAH_API float
exp_sub_sum_avx2(float *sc, unsigned len, float max_s) {
  // 2x8-wide stride-16 loop emulates the exact 16-wide AVX-512 reduction tree
  // and tail boundary (0-ULP bit-exact with exp_sub_sum_avx512).
  __m256 vmax = _mm256_set1_ps(max_s);
  __m256 vsum_lo = _mm256_setzero_ps();
  __m256 vsum_hi = _mm256_setzero_ps();
  unsigned t = 0;
  for (; t + 16u <= len; t += 16u) {
    __m256 wl = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc + t + 0u), vmax));
    __m256 wh = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc + t + 8u), vmax));
    _mm256_storeu_ps(sc + t + 0u, wl);
    _mm256_storeu_ps(sc + t + 8u, wh);
    vsum_lo = _mm256_add_ps(vsum_lo, wl);
    vsum_hi = _mm256_add_ps(vsum_hi, wh);
  }
  float sum = hsum8_ps_core(_mm256_add_ps(vsum_lo, vsum_hi));
  for (; t < len; t++) {
    float w = exponential(sc[t] - max_s);
    sc[t] = w;
    sum += w;
  }
  return sum;
}

// Separate noinline gating epilogue so inner V-accumulation loops never hoist
// exp_avx2 constants into YMM registers (0 vec spills in accum2/4/8_v_gated).
__attribute__((noinline, target("avx2,fma"))) static void
gate_scale_f32_avx2(float *o, const float *g, float inv, unsigned n) {
  __m256 vi = _mm256_set1_ps(inv);
  for (unsigned d = 0; d < n; d += 8u) {
    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(o + d), vi);
    _mm256_storeu_ps(o + d,
                     _mm256_mul_ps(v, sigmoid_avx2(_mm256_loadu_ps(g + d))));
  }
}

// 2-query-head fused V-cache accumulation over contiguous head-major FP16 V
// ([t][256], 512 B stride): fits in 12/16 YMMs (0 spills, 2x less V bandwidth).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
accum2_v_gated_f16_avx2(float *o0, float *o1, const uint16_t *v_head,
                        const float *sc0, const float *sc1, float inv0,
                        float inv1, const float *g0, const float *g1,
                        unsigned len) {
#pragma clang loop unroll(disable)
  for (unsigned blk = 0; blk < QWEN_HEAD_DIM; blk += 32u) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    const uint16_t *vp = v_head + blk;
    for (unsigned t = 0; t < len; t++) {
      const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 0)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 8)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 16)));
      __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 24)));
      __m256 w0 = _mm256_set1_ps(sc0[t]);
      a00 = _mm256_fmadd_ps(w0, v0, a00);
      a01 = _mm256_fmadd_ps(w0, v1, a01);
      a02 = _mm256_fmadd_ps(w0, v2, a02);
      a03 = _mm256_fmadd_ps(w0, v3, a03);
      __m256 w1 = _mm256_set1_ps(sc1[t]);
      a10 = _mm256_fmadd_ps(w1, v0, a10);
      a11 = _mm256_fmadd_ps(w1, v1, a11);
      a12 = _mm256_fmadd_ps(w1, v2, a12);
      a13 = _mm256_fmadd_ps(w1, v3, a13);
    }
    _mm256_storeu_ps(o0 + blk + 0u, a00);
    _mm256_storeu_ps(o0 + blk + 8u, a01);
    _mm256_storeu_ps(o0 + blk + 16u, a02);
    _mm256_storeu_ps(o0 + blk + 24u, a03);
    _mm256_storeu_ps(o1 + blk + 0u, a10);
    _mm256_storeu_ps(o1 + blk + 8u, a11);
    _mm256_storeu_ps(o1 + blk + 16u, a12);
    _mm256_storeu_ps(o1 + blk + 24u, a13);
  }
  gate_scale_f32_avx2(o0, g0, inv0, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o1, g1, inv1, QWEN_HEAD_DIM);
}

// 4-query-head single-pass T_c=32 tiled AVX2 V-cache accumulation:
// 2 YMMs x 4 Q-heads = 8 acc + 2 v + 1 w = 11/16 YMMs -> 0 spills, 16 KiB V
// tile stays 100% L1d-hot across all 16 blk strips (0-ULP bit-exact FMA order).
__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
accum4_v_gated_f16_avx2(float *o0, float *o1, float *o2, float *o3,
                        const uint16_t *v_head, const float *sc0,
                        const float *sc1, const float *sc2, const float *sc3,
                        float inv0, float inv1, float inv2, float inv3,
                        const float *g0, const float *g1, const float *g2,
                        const float *g3, unsigned len) {
  const unsigned tile_c = 32u;
  for (unsigned t0 = 0; t0 < len; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len)
      t_end = len;
    int is_first = (t0 == 0u);
#pragma clang loop unroll(disable)
    for (unsigned blk = 0; blk < QWEN_HEAD_DIM; blk += 16u) {
      __m256 a00, a01, a10, a11, a20, a21, a30, a31;
      if (is_first) {
        a00 = _mm256_setzero_ps();
        a01 = _mm256_setzero_ps();
        a10 = _mm256_setzero_ps();
        a11 = _mm256_setzero_ps();
        a20 = _mm256_setzero_ps();
        a21 = _mm256_setzero_ps();
        a30 = _mm256_setzero_ps();
        a31 = _mm256_setzero_ps();
      } else {
        a00 = _mm256_loadu_ps(o0 + blk + 0u);
        a01 = _mm256_loadu_ps(o0 + blk + 8u);
        a10 = _mm256_loadu_ps(o1 + blk + 0u);
        a11 = _mm256_loadu_ps(o1 + blk + 8u);
        a20 = _mm256_loadu_ps(o2 + blk + 0u);
        a21 = _mm256_loadu_ps(o2 + blk + 8u);
        a30 = _mm256_loadu_ps(o3 + blk + 0u);
        a31 = _mm256_loadu_ps(o3 + blk + 8u);
      }
      const uint16_t *vp = v_head + blk;
      for (unsigned t = t0; t < t_end; t++) {
        const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
        __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 0)));
        __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 8)));
        __m256 w0 = _mm256_set1_ps(sc0[t]);
        a00 = _mm256_fmadd_ps(w0, v0, a00);
        a01 = _mm256_fmadd_ps(w0, v1, a01);
        __m256 w1 = _mm256_set1_ps(sc1[t]);
        a10 = _mm256_fmadd_ps(w1, v0, a10);
        a11 = _mm256_fmadd_ps(w1, v1, a11);
        __m256 w2 = _mm256_set1_ps(sc2[t]);
        a20 = _mm256_fmadd_ps(w2, v0, a20);
        a21 = _mm256_fmadd_ps(w2, v1, a21);
        __m256 w3 = _mm256_set1_ps(sc3[t]);
        a30 = _mm256_fmadd_ps(w3, v0, a30);
        a31 = _mm256_fmadd_ps(w3, v1, a31);
      }
      _mm256_storeu_ps(o0 + blk + 0u, a00);
      _mm256_storeu_ps(o0 + blk + 8u, a01);
      _mm256_storeu_ps(o1 + blk + 0u, a10);
      _mm256_storeu_ps(o1 + blk + 8u, a11);
      _mm256_storeu_ps(o2 + blk + 0u, a20);
      _mm256_storeu_ps(o2 + blk + 8u, a21);
      _mm256_storeu_ps(o3 + blk + 0u, a30);
      _mm256_storeu_ps(o3 + blk + 8u, a31);
    }
  }
  gate_scale_f32_avx2(o0, g0, inv0, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o1, g1, inv1, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o2, g2, inv2, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o3, g3, inv3, QWEN_HEAD_DIM);
}

#if AIAH_ENABLE_BATCH_PREFILL
// 2-token x 4-Q-head (8 Q vectors) fused AVX2 Q*K dot product:
// Converts k[0..255] ONCE into L1d-hot kf[256] while accumulating q0[0..3]
// (8 acc + 1 kv = 9/16 YMMs -> 0 spills), then reuses kf for q1[0..3]
// (0-ULP bit-exact with dot4_f32_f16_avx512 and dot8_f32_f16_avx512).
__attribute__((noinline, target("avx2,fma,f16c"))) static void
dot8_f32_f16_avx2(const float *q0, const float *q1, const uint16_t *k,
                  float out_d[8]) {
  float kf[QWEN_HEAD_DIM] __attribute__((aligned(32)));
  __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
  __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
  __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
  __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
  for (unsigned d = 0u; d < QWEN_HEAD_DIM; d += 16u) {
    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0u)));
    _mm256_store_ps(kf + d + 0u, kv);
    a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 0u * QWEN_HEAD_DIM), kv, a0_lo);
    a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 1u * QWEN_HEAD_DIM), kv, a1_lo);
    a2_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 2u * QWEN_HEAD_DIM), kv, a2_lo);
    a3_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 3u * QWEN_HEAD_DIM), kv, a3_lo);
    kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8u)));
    _mm256_store_ps(kf + d + 8u, kv);
    a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 0u * QWEN_HEAD_DIM), kv, a0_hi);
    a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 1u * QWEN_HEAD_DIM), kv, a1_hi);
    a2_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 2u * QWEN_HEAD_DIM), kv, a2_hi);
    a3_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 3u * QWEN_HEAD_DIM), kv, a3_hi);
  }
  _mm_storeu_ps(out_d + 0, hsum4x16_avx2(a0_lo, a0_hi, a1_lo, a1_hi, a2_lo,
                                         a2_hi, a3_lo, a3_hi));

  a0_lo = _mm256_setzero_ps(); a0_hi = _mm256_setzero_ps();
  a1_lo = _mm256_setzero_ps(); a1_hi = _mm256_setzero_ps();
  a2_lo = _mm256_setzero_ps(); a2_hi = _mm256_setzero_ps();
  a3_lo = _mm256_setzero_ps(); a3_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
  for (unsigned d = 0u; d < QWEN_HEAD_DIM; d += 16u) {
    __m256 kv = _mm256_load_ps(kf + d + 0u);
    a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 0u + 0u * QWEN_HEAD_DIM), kv, a0_lo);
    a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 0u + 1u * QWEN_HEAD_DIM), kv, a1_lo);
    a2_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 0u + 2u * QWEN_HEAD_DIM), kv, a2_lo);
    a3_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 0u + 3u * QWEN_HEAD_DIM), kv, a3_lo);
    kv = _mm256_load_ps(kf + d + 8u);
    a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8u + 0u * QWEN_HEAD_DIM), kv, a0_hi);
    a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8u + 1u * QWEN_HEAD_DIM), kv, a1_hi);
    a2_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8u + 2u * QWEN_HEAD_DIM), kv, a2_hi);
    a3_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d + 8u + 3u * QWEN_HEAD_DIM), kv, a3_hi);
  }
  _mm_storeu_ps(out_d + 4, hsum4x16_avx2(a0_lo, a0_hi, a1_lo, a1_hi, a2_lo,
                                         a2_hi, a3_lo, a3_hi));
}

// 2-token x 4-Q-head (8 outputs) single-pass T_c=32 tiled AVX2 V-cache accum:
// Widened 16-float inner strip (2 YMMs/slot x 4 outputs per sub-pass = 11/16
// YMMs -> 0 spills) reuses L1d-hot converted fp32 V across both tokens so each
// fp16 V strip is vcvtph2ps-converted ONCE while halving score broadcasts and
// blk loop iterations at strictly 0-ULP identical FMA order.
__attribute__((noinline, target("avx2,fma,f16c"))) static void
accum8_v_gated_f16_avx2(float *const o[8], const uint16_t *v_head,
                        const float *const sc[8], const float inv[8],
                        const float *const g[8], unsigned len0,
                        unsigned len1) {
  const float *s0 = sc[0], *s1 = sc[1], *s2 = sc[2], *s3 = sc[3];
  const float *s4 = sc[4], *s5 = sc[5], *s6 = sc[6], *s7 = sc[7];
  const unsigned tile_c = 32u;
  float vf[32][16] __attribute__((aligned(32)));
  for (unsigned t0 = 0; t0 < len1; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len1)
      t_end = len1;
    unsigned t_mid = t_end < len0 ? t_end : len0;
    unsigned t_rem = t0 > len0 ? t0 : len0;
    int is_first = (t0 == 0u);
#pragma clang loop unroll(disable)
    for (unsigned blk = 0; blk < QWEN_HEAD_DIM; blk += 16u) {
      const uint16_t *vp = v_head + blk;
      if (t0 < t_mid) {
        __m256 a00, a01, a10, a11, a20, a21, a30, a31;
        if (is_first) {
          a00 = _mm256_setzero_ps();
          a01 = _mm256_setzero_ps();
          a10 = _mm256_setzero_ps();
          a11 = _mm256_setzero_ps();
          a20 = _mm256_setzero_ps();
          a21 = _mm256_setzero_ps();
          a30 = _mm256_setzero_ps();
          a31 = _mm256_setzero_ps();
        } else {
          a00 = _mm256_loadu_ps(o[0] + blk + 0u);
          a01 = _mm256_loadu_ps(o[0] + blk + 8u);
          a10 = _mm256_loadu_ps(o[1] + blk + 0u);
          a11 = _mm256_loadu_ps(o[1] + blk + 8u);
          a20 = _mm256_loadu_ps(o[2] + blk + 0u);
          a21 = _mm256_loadu_ps(o[2] + blk + 8u);
          a30 = _mm256_loadu_ps(o[3] + blk + 0u);
          a31 = _mm256_loadu_ps(o[3] + blk + 8u);
        }
        for (unsigned t = t0; t < t_mid; t++) {
          const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
          __m256 v0 =
              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 0u)));
          __m256 v1 =
              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 8u)));
          _mm256_store_ps(vf[t - t0] + 0u, v0);
          _mm256_store_ps(vf[t - t0] + 8u, v1);
          __m256 w0 = _mm256_set1_ps(s0[t]);
          a00 = _mm256_fmadd_ps(w0, v0, a00);
          a01 = _mm256_fmadd_ps(w0, v1, a01);
          __m256 w1 = _mm256_set1_ps(s1[t]);
          a10 = _mm256_fmadd_ps(w1, v0, a10);
          a11 = _mm256_fmadd_ps(w1, v1, a11);
          __m256 w2 = _mm256_set1_ps(s2[t]);
          a20 = _mm256_fmadd_ps(w2, v0, a20);
          a21 = _mm256_fmadd_ps(w2, v1, a21);
          __m256 w3 = _mm256_set1_ps(s3[t]);
          a30 = _mm256_fmadd_ps(w3, v0, a30);
          a31 = _mm256_fmadd_ps(w3, v1, a31);
        }
        _mm256_storeu_ps(o[0] + blk + 0u, a00);
        _mm256_storeu_ps(o[0] + blk + 8u, a01);
        _mm256_storeu_ps(o[1] + blk + 0u, a10);
        _mm256_storeu_ps(o[1] + blk + 8u, a11);
        _mm256_storeu_ps(o[2] + blk + 0u, a20);
        _mm256_storeu_ps(o[2] + blk + 8u, a21);
        _mm256_storeu_ps(o[3] + blk + 0u, a30);
        _mm256_storeu_ps(o[3] + blk + 8u, a31);
      }
      {
        __m256 a40, a41, a50, a51, a60, a61, a70, a71;
        if (is_first) {
          a40 = _mm256_setzero_ps();
          a41 = _mm256_setzero_ps();
          a50 = _mm256_setzero_ps();
          a51 = _mm256_setzero_ps();
          a60 = _mm256_setzero_ps();
          a61 = _mm256_setzero_ps();
          a70 = _mm256_setzero_ps();
          a71 = _mm256_setzero_ps();
        } else {
          a40 = _mm256_loadu_ps(o[4] + blk + 0u);
          a41 = _mm256_loadu_ps(o[4] + blk + 8u);
          a50 = _mm256_loadu_ps(o[5] + blk + 0u);
          a51 = _mm256_loadu_ps(o[5] + blk + 8u);
          a60 = _mm256_loadu_ps(o[6] + blk + 0u);
          a61 = _mm256_loadu_ps(o[6] + blk + 8u);
          a70 = _mm256_loadu_ps(o[7] + blk + 0u);
          a71 = _mm256_loadu_ps(o[7] + blk + 8u);
        }
        for (unsigned t = t0; t < t_mid; t++) {
          __m256 v0 = _mm256_load_ps(vf[t - t0] + 0u);
          __m256 v1 = _mm256_load_ps(vf[t - t0] + 8u);
          __m256 w4 = _mm256_set1_ps(s4[t]);
          a40 = _mm256_fmadd_ps(w4, v0, a40);
          a41 = _mm256_fmadd_ps(w4, v1, a41);
          __m256 w5 = _mm256_set1_ps(s5[t]);
          a50 = _mm256_fmadd_ps(w5, v0, a50);
          a51 = _mm256_fmadd_ps(w5, v1, a51);
          __m256 w6 = _mm256_set1_ps(s6[t]);
          a60 = _mm256_fmadd_ps(w6, v0, a60);
          a61 = _mm256_fmadd_ps(w6, v1, a61);
          __m256 w7 = _mm256_set1_ps(s7[t]);
          a70 = _mm256_fmadd_ps(w7, v0, a70);
          a71 = _mm256_fmadd_ps(w7, v1, a71);
        }
        for (unsigned t = t_rem; t < t_end; t++) {
          const uint16_t *vt = vp + (size_t)t * QWEN_HEAD_DIM;
          __m256 v0 =
              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 0u)));
          __m256 v1 =
              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + 8u)));
          __m256 w4 = _mm256_set1_ps(s4[t]);
          a40 = _mm256_fmadd_ps(w4, v0, a40);
          a41 = _mm256_fmadd_ps(w4, v1, a41);
          __m256 w5 = _mm256_set1_ps(s5[t]);
          a50 = _mm256_fmadd_ps(w5, v0, a50);
          a51 = _mm256_fmadd_ps(w5, v1, a51);
          __m256 w6 = _mm256_set1_ps(s6[t]);
          a60 = _mm256_fmadd_ps(w6, v0, a60);
          a61 = _mm256_fmadd_ps(w6, v1, a61);
          __m256 w7 = _mm256_set1_ps(s7[t]);
          a70 = _mm256_fmadd_ps(w7, v0, a70);
          a71 = _mm256_fmadd_ps(w7, v1, a71);
        }
        _mm256_storeu_ps(o[4] + blk + 0u, a40);
        _mm256_storeu_ps(o[4] + blk + 8u, a41);
        _mm256_storeu_ps(o[5] + blk + 0u, a50);
        _mm256_storeu_ps(o[5] + blk + 8u, a51);
        _mm256_storeu_ps(o[6] + blk + 0u, a60);
        _mm256_storeu_ps(o[6] + blk + 8u, a61);
        _mm256_storeu_ps(o[7] + blk + 0u, a70);
        _mm256_storeu_ps(o[7] + blk + 8u, a71);
      }
    }
  }
  for (unsigned idx = 0; idx < 8u; idx++) {
    gate_scale_f32_avx2(o[idx], g[idx], inv[idx], QWEN_HEAD_DIM);
  }
}
#endif

__attribute__((target("avx2,f16c"))) AIAH_API void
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

__attribute__((target("avx2,fma"))) AIAH_API void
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
// vCPU): uses head-major FP16 KV caches ([kvh][t][256], 512 B stride, zero
// 2 KiB set aliasing), hoisted RoPE tables, zero-copy gate reads, 4-head fused
// K & V streaming, and L1d-hot Q8_K quantization.
#if AIAH_ENABLE_BATCH_PREFILL && !defined(AIAH_HOST_TEST)
__attribute__((noinline, target("avx512f,fma,f16c"))) static void
fa_qk_scores16_avx512(const float *q0, const float *q1, const float *q2,
                      const float *q3, const uint16_t *k_head, unsigned len,
                      float scale, float scores[4][4][4112],
                      float maxv[4][4]) {
  for (unsigned t = 0; t < len; t++) {
    if (t + 2u < len)
      __builtin_prefetch(k_head + (size_t)(t + 2u) * QWEN_HEAD_DIM, 0, 1);
    float ds[16];
    dot16_f32_f16_avx512(q0, q1, q2, q3, k_head + (size_t)t * QWEN_HEAD_DIM, ds);
    for (unsigned k = 0; k < 4u; k++) {
      for (unsigned g = 0; g < 4u; g++) {
        float s = ds[k * 4u + g] * scale;
        scores[k][g][t] = s;
        if (s > maxv[k][g])
          maxv[k][g] = s;
      }
    }
  }
}

__attribute__((noinline, target("avx512f,avx512vl,fma,f16c"))) static void
fa_qk_scores8_avx512(const float *q0, const float *q1, const uint16_t *k_head,
                     unsigned len, float scale, float scores[4][4][4112],
                     float maxv[2][4]) {
  const __m128 vscale = _mm_set1_ps(scale);
  __m128 mv0 = _mm_loadu_ps(maxv[0]);
  __m128 mv1 = _mm_loadu_ps(maxv[1]);
  for (unsigned t = 0; t < len; t++) {
    if (t + 2u < len)
      __builtin_prefetch(k_head + (size_t)(t + 2u) * QWEN_HEAD_DIM, 0, 1);
    __m128 d0, d1;
    dot8_f32_f16_avx512(q0, q1, k_head + (size_t)t * QWEN_HEAD_DIM, &d0, &d1);
    __m128 s0 = _mm_mul_ps(d0, vscale);
    __m128 s1 = _mm_mul_ps(d1, vscale);
    mv0 = _mm_max_ps(s0, mv0);
    mv1 = _mm_max_ps(s1, mv1);
    float f0[4], f1[4];
    _mm_storeu_ps(f0, s0);
    _mm_storeu_ps(f1, s1);
    scores[0][0][t] = f0[0];
    scores[0][1][t] = f0[1];
    scores[0][2][t] = f0[2];
    scores[0][3][t] = f0[3];
    scores[1][0][t] = f1[0];
    scores[1][1][t] = f1[1];
    scores[1][2][t] = f1[2];
    scores[1][3][t] = f1[3];
  }
  _mm_storeu_ps(maxv[0], mv0);
  _mm_storeu_ps(maxv[1], mv1);
}

// Fused 16-query AVX2 Q*K score pass: loads & vcvtph2ps-converts k_head[t]
// ONCE per t into L1d-hot kf[256] (1 KiB) while accumulating q0[0..3] (9/16
// YMMs -> 0 spills), then reuses kf[256] for q1/q2/q3 (each 9/16 YMMs -> 0
// spills) with 0-ULP bit-exact hsum4x16_avx2 matching fa_qk_scores16_avx512.
__attribute__((noinline, target("avx2,fma,f16c"))) static void
fa_qk_scores16_avx2(const float *q0, const float *q1, const float *q2,
                    const float *q3, const uint16_t *k_head, unsigned len,
                    float scale, float scores[4][4][4112], float maxv[4][4]) {
  float kf[QWEN_HEAD_DIM] __attribute__((aligned(32)));
  const __m128 vscale = _mm_set1_ps(scale);
  __m128 mv0 = _mm_loadu_ps(maxv[0]);
  __m128 mv1 = _mm_loadu_ps(maxv[1]);
  __m128 mv2 = _mm_loadu_ps(maxv[2]);
  __m128 mv3 = _mm_loadu_ps(maxv[3]);
  const float *qs[4] = {q0, q1, q2, q3};
  for (unsigned t = 0; t < len; t++) {
    if (t + 2u < len)
      __builtin_prefetch(k_head + (size_t)(t + 2u) * QWEN_HEAD_DIM, 0, 1);
    const uint16_t *kt = k_head + (size_t)t * QWEN_HEAD_DIM;
    __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
    __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
    __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
    __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
    for (unsigned d = 0u; d < QWEN_HEAD_DIM; d += 16u) {
      __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 0u)));
      _mm256_store_ps(kf + d + 0u, kv);
      a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 0u * QWEN_HEAD_DIM), kv, a0_lo);
      a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 1u * QWEN_HEAD_DIM), kv, a1_lo);
      a2_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 2u * QWEN_HEAD_DIM), kv, a2_lo);
      a3_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 0u + 3u * QWEN_HEAD_DIM), kv, a3_lo);
      kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8u)));
      _mm256_store_ps(kf + d + 8u, kv);
      a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 0u * QWEN_HEAD_DIM), kv, a0_hi);
      a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 1u * QWEN_HEAD_DIM), kv, a1_hi);
      a2_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 2u * QWEN_HEAD_DIM), kv, a2_hi);
      a3_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d + 8u + 3u * QWEN_HEAD_DIM), kv, a3_hi);
    }
    __m128 s0 = _mm_mul_ps(
        hsum4x16_avx2(a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi),
        vscale);
    mv0 = _mm_max_ps(s0, mv0);
    float f0[4];
    _mm_storeu_ps(f0, s0);
    scores[0][0][t] = f0[0];
    scores[0][1][t] = f0[1];
    scores[0][2][t] = f0[2];
    scores[0][3][t] = f0[3];

    for (unsigned qi = 1u; qi < 4u; qi++) {
      const float *qp = qs[qi];
      a0_lo = _mm256_setzero_ps(); a0_hi = _mm256_setzero_ps();
      a1_lo = _mm256_setzero_ps(); a1_hi = _mm256_setzero_ps();
      a2_lo = _mm256_setzero_ps(); a2_hi = _mm256_setzero_ps();
      a3_lo = _mm256_setzero_ps(); a3_hi = _mm256_setzero_ps();
#pragma clang loop unroll(disable)
      for (unsigned d = 0u; d < QWEN_HEAD_DIM; d += 16u) {
        __m256 kv = _mm256_load_ps(kf + d + 0u);
        a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 0u + 0u * QWEN_HEAD_DIM), kv, a0_lo);
        a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 0u + 1u * QWEN_HEAD_DIM), kv, a1_lo);
        a2_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 0u + 2u * QWEN_HEAD_DIM), kv, a2_lo);
        a3_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 0u + 3u * QWEN_HEAD_DIM), kv, a3_lo);
        kv = _mm256_load_ps(kf + d + 8u);
        a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 8u + 0u * QWEN_HEAD_DIM), kv, a0_hi);
        a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 8u + 1u * QWEN_HEAD_DIM), kv, a1_hi);
        a2_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 8u + 2u * QWEN_HEAD_DIM), kv, a2_hi);
        a3_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qp + d + 8u + 3u * QWEN_HEAD_DIM), kv, a3_hi);
      }
      __m128 sv = _mm_mul_ps(
          hsum4x16_avx2(a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi),
          vscale);
      if (qi == 1u)
        mv1 = _mm_max_ps(sv, mv1);
      else if (qi == 2u)
        mv2 = _mm_max_ps(sv, mv2);
      else
        mv3 = _mm_max_ps(sv, mv3);
      float fv[4];
      _mm_storeu_ps(fv, sv);
      scores[qi][0][t] = fv[0];
      scores[qi][1][t] = fv[1];
      scores[qi][2][t] = fv[2];
      scores[qi][3][t] = fv[3];
    }
  }
  _mm_storeu_ps(maxv[0], mv0);
  _mm_storeu_ps(maxv[1], mv1);
  _mm_storeu_ps(maxv[2], mv2);
  _mm_storeu_ps(maxv[3], mv3);
}

__attribute__((noinline, target("avx2,fma,f16c"))) static void
fa_qk_scores8_avx2(const float *q0, const float *q1, const uint16_t *k_head,
                   unsigned len, float scale, float scores[4][4][4112],
                   float maxv[2][4]) {
  for (unsigned t = 0; t < len; t++) {
    if (t + 2u < len)
      __builtin_prefetch(k_head + (size_t)(t + 2u) * QWEN_HEAD_DIM, 0, 1);
    float ds[8];
    dot8_f32_f16_avx2(q0, q1, k_head + (size_t)t * QWEN_HEAD_DIM, ds);
    for (unsigned k = 0; k < 2u; k++) {
      for (unsigned g = 0; g < 4u; g++) {
        float s = ds[k * 4u + g] * scale;
        scores[k][g][t] = s;
        if (s > maxv[k][g])
          maxv[k][g] = s;
      }
    }
  }
}
#endif

__attribute__((noinline)) static void full_attn_heads_worker(unsigned tid) {
  unsigned fi = fa_cur_idx;
  unsigned start_pos = fa_cur_pos;
  unsigned batch_n = fa_cur_batch_n;
  const float *qn = fa_cur_qn;
  const float *kn = fa_cur_kn;
  int prep_q8k = fa_cur_prep_q8k;
  const QwenLayer *fa_layer = fa_cur_layer;
  int fuse_qkv = fa_cur_fuse_qkv;
  unsigned nw = ap_workers + 1u;
  uint16_t *k_cache = kv_keys[fi];
  uint16_t *v_cache = kv_vals[fi];
  size_t head_stride = (size_t)qwen_active_context * QWEN_HEAD_DIM;
  for (unsigned kvh = tid; kvh < QWEN_KV_HEADS; kvh += nw) {
    unsigned h0 = kvh * 4u;
#if AIAH_ENABLE_BATCH_PREFILL
    if (fuse_qkv) {
      unsigned q_r0 = h0 * (QWEN_HEAD_DIM * 2u);
      unsigned q_r1 = q_r0 + 4u * (QWEN_HEAD_DIM * 2u);
      unsigned kv_r0 = kvh * QWEN_HEAD_DIM;
      unsigned kv_r1 = kv_r0 + QWEN_HEAD_DIM;
      matvec_batch_range_direct(fa_layer->attn_q, q_r0, q_r1,
                                &qwen_scratch_a.q_full[0][0], 0u,
                                QWEN_Q_FULL_STRIDE, batch_n);
      matvec_batch_range_direct(fa_layer->attn_k, kv_r0, kv_r1,
                                &qwen_scratch_c.full.k[0][0], 0u, QWEN_KV_DIM,
                                batch_n);
      matvec_batch_range_direct(fa_layer->attn_v, kv_r0, kv_r1,
                                &qwen_scratch_c.full.v[0][0], 0u, QWEN_KV_DIM,
                                batch_n);
    }
#else
    (void)fa_layer;
    (void)fuse_qkv;
#endif
    uint16_t *k_head = k_cache + (size_t)kvh * head_stride;
    uint16_t *v_head = v_cache + (size_t)kvh * head_stride;
    float *sc0 = attn_scores_scratch + (size_t)(h0 + 0u) * qwen_active_context;
    float *sc1 = attn_scores_scratch + (size_t)(h0 + 1u) * qwen_active_context;
    float *sc2 = attn_scores_scratch + (size_t)(h0 + 2u) * qwen_active_context;
    float *sc3 = attn_scores_scratch + (size_t)(h0 + 3u) * qwen_active_context;
    unsigned b = 0;
#if AIAH_ENABLE_BATCH_PREFILL && !defined(AIAH_HOST_TEST)
    if (use_avx512_vnni && batch_n >= 2u &&
        start_pos + batch_n <= QWEN_FA4_MAX_LEN) {
      for (; b + 3u < batch_n; b += 4u) {
        const float *q4base[4];
        for (unsigned k = 0; k < 4u; k++) {
          unsigned bk = b + k;
          unsigned pos_k = start_pos + bk;
          const float *cos_t = rope_cos_batch[bk];
          const float *sin_t = rope_sin_batch[bk];
          q4base[k] = qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM;
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            const float *src_q =
                qwen_scratch_a.q_full[bk] + h * (QWEN_HEAD_DIM * 2u);
            float *dst_q = qwen_scratch_b.full.q[bk] + h * QWEN_HEAD_DIM;
            rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          }
          apply_partial_rope_heads(
              qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM, 4u, cos_t, sin_t);
          float *kh_p = qwen_scratch_c.full.k[bk] + kvh * QWEN_HEAD_DIM;
          rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
          store_kv_f16(k_head + (size_t)pos_k * QWEN_HEAD_DIM, kh_p,
                       QWEN_HEAD_DIM);
          store_kv_f16(v_head + (size_t)pos_k * QWEN_HEAD_DIM,
                       qwen_scratch_c.full.v[bk] + kvh * QWEN_HEAD_DIM,
                       QWEN_HEAD_DIM);
        }
        unsigned len0 = start_pos + b + 1u;
        float maxv[4][4];
        for (unsigned k = 0; k < 4u; k++)
          for (unsigned g = 0; g < 4u; g++)
            maxv[k][g] = -1e30f;
        fa_qk_scores16_avx512(q4base[0], q4base[1], q4base[2], q4base[3], k_head,
                              len0, QWEN_ATTN_SCALE, fa4_scores[tid], maxv);
        for (unsigned k = 1u; k < 4u; k++) {
          unsigned lenk = start_pos + b + k + 1u;
          const float *qk = q4base[k];
          for (unsigned t = len0; t < lenk; t++) {
            float d0, d1, d2, d3;
            dot4_f32_f16_avx512(qk + 0u * QWEN_HEAD_DIM, qk + 1u * QWEN_HEAD_DIM,
                                qk + 2u * QWEN_HEAD_DIM, qk + 3u * QWEN_HEAD_DIM,
                                k_head + (size_t)t * QWEN_HEAD_DIM, &d0, &d1,
                                &d2, &d3);
            float ss[4] = {d0 * QWEN_ATTN_SCALE, d1 * QWEN_ATTN_SCALE,
                           d2 * QWEN_ATTN_SCALE, d3 * QWEN_ATTN_SCALE};
            for (unsigned g = 0; g < 4u; g++) {
              fa4_scores[tid][k][g][t] = ss[g];
              if (ss[g] > maxv[k][g])
                maxv[k][g] = ss[g];
            }
          }
        }
        float invs[4][4];
        for (unsigned k = 0; k < 4u; k++) {
          unsigned lenk = start_pos + b + k + 1u;
          for (unsigned g = 0; g < 4u; g++) {
            invs[k][g] = 1.0f / exp_sub_sum_avx512(fa4_scores[tid][k][g], lenk,
                                                   maxv[k][g]);
          }
        }
        for (unsigned pair = 0; pair < 4u; pair += 2u) {
          unsigned ba = b + pair;
          unsigned bb = ba + 1u;
          float *o8[8];
          const float *sc8[8];
          const float *g8[8];
          float inv8[8];
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            o8[g] = qwen_scratch_c.full.attended[ba] + h * QWEN_HEAD_DIM;
            o8[4u + g] = qwen_scratch_c.full.attended[bb] + h * QWEN_HEAD_DIM;
            sc8[g] = fa4_scores[tid][pair][g];
            sc8[4u + g] = fa4_scores[tid][pair + 1u][g];
            g8[g] = qwen_scratch_a.q_full[ba] + h * (QWEN_HEAD_DIM * 2u) +
                    QWEN_HEAD_DIM;
            g8[4u + g] = qwen_scratch_a.q_full[bb] + h * (QWEN_HEAD_DIM * 2u) +
                         QWEN_HEAD_DIM;
            inv8[g] = invs[pair][g];
            inv8[4u + g] = invs[pair + 1u][g];
          }
          accum8_v_gated_f16_avx512(o8, v_head, sc8, inv8, g8,
                                    start_pos + ba + 1u, start_pos + bb + 1u);
        }
        if (prep_q8k) {
          for (unsigned k = 0; k < 4u; k++) {
            unsigned bk = b + k;
            for (unsigned g = 0; g < 4u; g++) {
              unsigned h = h0 + g;
              float *out_h =
                  qwen_scratch_c.full.attended[bk] + h * QWEN_HEAD_DIM;
              prepare_q8_k_batch_block_alt(out_h, h, bk);
            }
          }
        }
      }
      for (; b + 1u < batch_n; b += 2u) {
        const float *q2base[2];
        for (unsigned k = 0; k < 2u; k++) {
          unsigned bk = b + k;
          unsigned pos_k = start_pos + bk;
          const float *cos_t = rope_cos_batch[bk];
          const float *sin_t = rope_sin_batch[bk];
          q2base[k] = qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM;
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            const float *src_q =
                qwen_scratch_a.q_full[bk] + h * (QWEN_HEAD_DIM * 2u);
            float *dst_q = qwen_scratch_b.full.q[bk] + h * QWEN_HEAD_DIM;
            rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          }
          apply_partial_rope_heads(
              qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM, 4u, cos_t, sin_t);
          float *kh_p = qwen_scratch_c.full.k[bk] + kvh * QWEN_HEAD_DIM;
          rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
          store_kv_f16(k_head + (size_t)pos_k * QWEN_HEAD_DIM, kh_p,
                       QWEN_HEAD_DIM);
          store_kv_f16(v_head + (size_t)pos_k * QWEN_HEAD_DIM,
                       qwen_scratch_c.full.v[bk] + kvh * QWEN_HEAD_DIM,
                       QWEN_HEAD_DIM);
        }
        unsigned len0 = start_pos + b + 1u;
        unsigned len1 = len0 + 1u;
        float maxv[2][4];
        for (unsigned k = 0; k < 2u; k++)
          for (unsigned g = 0; g < 4u; g++)
            maxv[k][g] = -1e30f;
        fa_qk_scores8_avx512(q2base[0], q2base[1], k_head, len0,
                             QWEN_ATTN_SCALE, fa4_scores[tid], maxv);
        {
          const float *qk = q2base[1];
          float d0, d1, d2, d3;
          dot4_f32_f16_avx512(qk + 0u * QWEN_HEAD_DIM, qk + 1u * QWEN_HEAD_DIM,
                              qk + 2u * QWEN_HEAD_DIM, qk + 3u * QWEN_HEAD_DIM,
                              k_head + (size_t)len0 * QWEN_HEAD_DIM, &d0, &d1,
                              &d2, &d3);
          float ss[4] = {d0 * QWEN_ATTN_SCALE, d1 * QWEN_ATTN_SCALE,
                         d2 * QWEN_ATTN_SCALE, d3 * QWEN_ATTN_SCALE};
          for (unsigned g = 0; g < 4u; g++) {
            fa4_scores[tid][1][g][len0] = ss[g];
            if (ss[g] > maxv[1][g])
              maxv[1][g] = ss[g];
          }
        }
        float invs[2][4];
        for (unsigned g = 0; g < 4u; g++) {
          invs[0][g] = 1.0f / exp_sub_sum_avx512(fa4_scores[tid][0][g], len0,
                                                 maxv[0][g]);
          invs[1][g] = 1.0f / exp_sub_sum_avx512(fa4_scores[tid][1][g], len1,
                                                 maxv[1][g]);
        }
        float *o8[8];
        const float *sc8[8];
        const float *g8[8];
        float inv8[8];
        for (unsigned g = 0; g < 4u; g++) {
          unsigned h = h0 + g;
          o8[g] = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
          o8[4u + g] = qwen_scratch_c.full.attended[b + 1u] + h * QWEN_HEAD_DIM;
          sc8[g] = fa4_scores[tid][0][g];
          sc8[4u + g] = fa4_scores[tid][1][g];
          g8[g] = qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u) +
                  QWEN_HEAD_DIM;
          g8[4u + g] = qwen_scratch_a.q_full[b + 1u] +
                       h * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
          inv8[g] = invs[0][g];
          inv8[4u + g] = invs[1][g];
        }
        accum8_v_gated_f16_avx512(o8, v_head, sc8, inv8, g8, len0, len1);
        if (prep_q8k) {
          for (unsigned k = 0; k < 2u; k++) {
            unsigned bk = b + k;
            for (unsigned g = 0; g < 4u; g++) {
              unsigned h = h0 + g;
              float *out_h =
                  qwen_scratch_c.full.attended[bk] + h * QWEN_HEAD_DIM;
              prepare_q8_k_batch_block_alt(out_h, h, bk);
            }
          }
        }
      }
    } else if (!use_avx512_vnni && use_avx2 && use_fma && use_f16c &&
               batch_n >= 2u && start_pos + batch_n <= QWEN_FA4_MAX_LEN) {
      for (; b + 3u < batch_n; b += 4u) {
        const float *q4base[4];
        for (unsigned k = 0; k < 4u; k++) {
          unsigned bk = b + k;
          unsigned pos_k = start_pos + bk;
          const float *cos_t = rope_cos_batch[bk];
          const float *sin_t = rope_sin_batch[bk];
          q4base[k] = qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM;
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            const float *src_q =
                qwen_scratch_a.q_full[bk] + h * (QWEN_HEAD_DIM * 2u);
            float *dst_q = qwen_scratch_b.full.q[bk] + h * QWEN_HEAD_DIM;
            rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          }
          apply_partial_rope_heads(
              qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM, 4u, cos_t, sin_t);
          float *kh_p = qwen_scratch_c.full.k[bk] + kvh * QWEN_HEAD_DIM;
          rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
          store_kv_f16(k_head + (size_t)pos_k * QWEN_HEAD_DIM, kh_p,
                       QWEN_HEAD_DIM);
          store_kv_f16(v_head + (size_t)pos_k * QWEN_HEAD_DIM,
                       qwen_scratch_c.full.v[bk] + kvh * QWEN_HEAD_DIM,
                       QWEN_HEAD_DIM);
        }
        unsigned len0 = start_pos + b + 1u;
        float maxv[4][4];
        for (unsigned k = 0; k < 4u; k++)
          for (unsigned g = 0; g < 4u; g++)
            maxv[k][g] = -1e30f;
        fa_qk_scores16_avx2(q4base[0], q4base[1], q4base[2], q4base[3], k_head,
                            len0, QWEN_ATTN_SCALE, fa4_scores[tid], maxv);
        for (unsigned k = 1u; k < 4u; k++) {
          unsigned lenk = start_pos + b + k + 1u;
          const float *qk = q4base[k];
          for (unsigned t = len0; t < lenk; t++) {
            float d0, d1, d2, d3;
            dot4_f32_f16_avx2(qk + 0u * QWEN_HEAD_DIM, qk + 1u * QWEN_HEAD_DIM,
                              qk + 2u * QWEN_HEAD_DIM, qk + 3u * QWEN_HEAD_DIM,
                              k_head + (size_t)t * QWEN_HEAD_DIM, &d0, &d1, &d2,
                              &d3);
            float ss[4] = {d0 * QWEN_ATTN_SCALE, d1 * QWEN_ATTN_SCALE,
                           d2 * QWEN_ATTN_SCALE, d3 * QWEN_ATTN_SCALE};
            for (unsigned g = 0; g < 4u; g++) {
              fa4_scores[tid][k][g][t] = ss[g];
              if (ss[g] > maxv[k][g])
                maxv[k][g] = ss[g];
            }
          }
        }
        float invs[4][4];
        for (unsigned k = 0; k < 4u; k++) {
          unsigned lenk = start_pos + b + k + 1u;
          for (unsigned g = 0; g < 4u; g++) {
            invs[k][g] = 1.0f / exp_sub_sum_avx2(fa4_scores[tid][k][g], lenk,
                                                 maxv[k][g]);
          }
        }
        for (unsigned pair = 0; pair < 4u; pair += 2u) {
          unsigned ba = b + pair;
          unsigned bb = ba + 1u;
          float *o8[8];
          const float *sc8[8];
          const float *g8[8];
          float inv8[8];
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            o8[g] = qwen_scratch_c.full.attended[ba] + h * QWEN_HEAD_DIM;
            o8[4u + g] = qwen_scratch_c.full.attended[bb] + h * QWEN_HEAD_DIM;
            sc8[g] = fa4_scores[tid][pair][g];
            sc8[4u + g] = fa4_scores[tid][pair + 1u][g];
            g8[g] = qwen_scratch_a.q_full[ba] + h * (QWEN_HEAD_DIM * 2u) +
                    QWEN_HEAD_DIM;
            g8[4u + g] = qwen_scratch_a.q_full[bb] + h * (QWEN_HEAD_DIM * 2u) +
                         QWEN_HEAD_DIM;
            inv8[g] = invs[pair][g];
            inv8[4u + g] = invs[pair + 1u][g];
          }
          accum8_v_gated_f16_avx2(o8, v_head, sc8, inv8, g8,
                                  start_pos + ba + 1u, start_pos + bb + 1u);
        }
        if (prep_q8k) {
          for (unsigned k = 0; k < 4u; k++) {
            unsigned bk = b + k;
            for (unsigned g = 0; g < 4u; g++) {
              unsigned h = h0 + g;
              float *out_h =
                  qwen_scratch_c.full.attended[bk] + h * QWEN_HEAD_DIM;
              prepare_q8_k_batch_block_alt(out_h, h, bk);
            }
          }
        }
      }
      for (; b + 1u < batch_n; b += 2u) {
        const float *q2base[2];
        for (unsigned k = 0; k < 2u; k++) {
          unsigned bk = b + k;
          unsigned pos_k = start_pos + bk;
          const float *cos_t = rope_cos_batch[bk];
          const float *sin_t = rope_sin_batch[bk];
          q2base[k] = qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM;
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            const float *src_q =
                qwen_scratch_a.q_full[bk] + h * (QWEN_HEAD_DIM * 2u);
            float *dst_q = qwen_scratch_b.full.q[bk] + h * QWEN_HEAD_DIM;
            rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          }
          apply_partial_rope_heads(
              qwen_scratch_b.full.q[bk] + h0 * QWEN_HEAD_DIM, 4u, cos_t, sin_t);
          float *kh_p = qwen_scratch_c.full.k[bk] + kvh * QWEN_HEAD_DIM;
          rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
          apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
          store_kv_f16(k_head + (size_t)pos_k * QWEN_HEAD_DIM, kh_p,
                       QWEN_HEAD_DIM);
          store_kv_f16(v_head + (size_t)pos_k * QWEN_HEAD_DIM,
                       qwen_scratch_c.full.v[bk] + kvh * QWEN_HEAD_DIM,
                       QWEN_HEAD_DIM);
        }
        unsigned len0 = start_pos + b + 1u;
        unsigned len1 = len0 + 1u;
        float maxv[2][4];
        for (unsigned k = 0; k < 2u; k++)
          for (unsigned g = 0; g < 4u; g++)
            maxv[k][g] = -1e30f;
        fa_qk_scores8_avx2(q2base[0], q2base[1], k_head, len0, QWEN_ATTN_SCALE,
                           fa4_scores[tid], maxv);
        {
          const float *qk = q2base[1];
          float d0, d1, d2, d3;
          dot4_f32_f16_avx2(qk + 0u * QWEN_HEAD_DIM, qk + 1u * QWEN_HEAD_DIM,
                            qk + 2u * QWEN_HEAD_DIM, qk + 3u * QWEN_HEAD_DIM,
                            k_head + (size_t)len0 * QWEN_HEAD_DIM, &d0, &d1,
                            &d2, &d3);
          float ss[4] = {d0 * QWEN_ATTN_SCALE, d1 * QWEN_ATTN_SCALE,
                         d2 * QWEN_ATTN_SCALE, d3 * QWEN_ATTN_SCALE};
          for (unsigned g = 0; g < 4u; g++) {
            fa4_scores[tid][1][g][len0] = ss[g];
            if (ss[g] > maxv[1][g])
              maxv[1][g] = ss[g];
          }
        }
        float invs[2][4];
        for (unsigned g = 0; g < 4u; g++) {
          invs[0][g] =
              1.0f / exp_sub_sum_avx2(fa4_scores[tid][0][g], len0, maxv[0][g]);
          invs[1][g] =
              1.0f / exp_sub_sum_avx2(fa4_scores[tid][1][g], len1, maxv[1][g]);
        }
        float *o8[8];
        const float *sc8[8];
        const float *g8[8];
        float inv8[8];
        for (unsigned g = 0; g < 4u; g++) {
          unsigned h = h0 + g;
          o8[g] = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
          o8[4u + g] = qwen_scratch_c.full.attended[b + 1u] + h * QWEN_HEAD_DIM;
          sc8[g] = fa4_scores[tid][0][g];
          sc8[4u + g] = fa4_scores[tid][1][g];
          g8[g] = qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u) +
                  QWEN_HEAD_DIM;
          g8[4u + g] = qwen_scratch_a.q_full[b + 1u] +
                       h * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
          inv8[g] = invs[0][g];
          inv8[4u + g] = invs[1][g];
        }
        accum8_v_gated_f16_avx2(o8, v_head, sc8, inv8, g8, len0, len1);
        if (prep_q8k) {
          for (unsigned k = 0; k < 2u; k++) {
            unsigned bk = b + k;
            for (unsigned g = 0; g < 4u; g++) {
              unsigned h = h0 + g;
              float *out_h =
                  qwen_scratch_c.full.attended[bk] + h * QWEN_HEAD_DIM;
              prepare_q8_k_batch_block_alt(out_h, h, bk);
            }
          }
        }
      }
    }
#endif
    for (; b < batch_n; b++) {
      unsigned pos_b = start_pos + b;
      const float *cos_t = rope_cos_batch[b];
      const float *sin_t = rope_sin_batch[b];
      for (unsigned g = 0; g < 4u; g++) {
        unsigned h = h0 + g;
        const float *src_q =
            qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u);
        float *dst_q = qwen_scratch_b.full.q[b] + h * QWEN_HEAD_DIM;
        rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
      }
      apply_partial_rope_heads(qwen_scratch_b.full.q[b] + h0 * QWEN_HEAD_DIM,
                               4u, cos_t, sin_t);
      float *kh_p = qwen_scratch_c.full.k[b] + kvh * QWEN_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
      store_kv_f16(k_head + (size_t)pos_b * QWEN_HEAD_DIM, kh_p, QWEN_HEAD_DIM);
      store_kv_f16(v_head + (size_t)pos_b * QWEN_HEAD_DIM,
                   qwen_scratch_c.full.v[b] + kvh * QWEN_HEAD_DIM,
                   QWEN_HEAD_DIM);

      unsigned len = pos_b + 1u;
      const float *g0 = qwen_scratch_a.q_full[b] + (h0 + 0u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
      const float *g1 = qwen_scratch_a.q_full[b] + (h0 + 1u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
      const float *g2 = qwen_scratch_a.q_full[b] + (h0 + 2u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
      const float *g3 = qwen_scratch_a.q_full[b] + (h0 + 3u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
      float *o0 = qwen_scratch_c.full.attended[b] + (h0 + 0u) * QWEN_HEAD_DIM;
      float *o1 = qwen_scratch_c.full.attended[b] + (h0 + 1u) * QWEN_HEAD_DIM;
      float *o2 = qwen_scratch_c.full.attended[b] + (h0 + 2u) * QWEN_HEAD_DIM;
      float *o3 = qwen_scratch_c.full.attended[b] + (h0 + 3u) * QWEN_HEAD_DIM;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * QWEN_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * QWEN_HEAD_DIM;
        const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * QWEN_HEAD_DIM;
        const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * QWEN_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        for (unsigned t = 0; t < len; t++) {
          float d0, d1, d2, d3;
          dot4_f32_f16_avx512(q0, q1, q2, q3, k_head + (size_t)t * QWEN_HEAD_DIM,
                              &d0, &d1, &d2, &d3);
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
        float inv0 = 1.0f / exp_sub_sum_avx512(sc0, len, m0);
        float inv1 = 1.0f / exp_sub_sum_avx512(sc1, len, m1);
        float inv2 = 1.0f / exp_sub_sum_avx512(sc2, len, m2);
        float inv3 = 1.0f / exp_sub_sum_avx512(sc3, len, m3);
        accum4_v_gated_f16_avx512(o0, o1, o2, o3, v_head, sc0, sc1, sc2, sc3,
                                  inv0, inv1, inv2, inv3, g0, g1, g2, g3, len);
        if (prep_q8k) {
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            float *out_h = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
            if (!fuse_qkv) {
              prepare_q8_k_block(out_h, &act_q8_k[h]);
            }
#if AIAH_ENABLE_BATCH_PREFILL
            else {
              prepare_q8_k_batch_block_alt(out_h, h, b);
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
        for (unsigned t = 0; t < len; t++) {
          float d0, d1, d2, d3;
          dot4_f32_f16_avx2(q0, q1, q2, q3, k_head + (size_t)t * QWEN_HEAD_DIM,
                            &d0, &d1, &d2, &d3);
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
        float inv0 = 1.0f / exp_sub_sum_avx2(sc0, len, m0);
        float inv1 = 1.0f / exp_sub_sum_avx2(sc1, len, m1);
        float inv2 = 1.0f / exp_sub_sum_avx2(sc2, len, m2);
        float inv3 = 1.0f / exp_sub_sum_avx2(sc3, len, m3);
        accum4_v_gated_f16_avx2(o0, o1, o2, o3, v_head, sc0, sc1, sc2, sc3,
                                inv0, inv1, inv2, inv3, g0, g1, g2, g3, len);
        if (prep_q8k) {
          for (unsigned g = 0; g < 4u; g++) {
            unsigned h = h0 + g;
            float *out_h = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
            if (!fuse_qkv) {
              prepare_q8_k_block(out_h, &act_q8_k[h]);
            }
#if AIAH_ENABLE_BATCH_PREFILL
            else {
              prepare_q8_k_batch_block_alt(out_h, h, b);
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
          const uint16_t *kt = k_head + (size_t)t * QWEN_HEAD_DIM;
          float dot;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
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
          const uint16_t *vt = v_head + (size_t)t * QWEN_HEAD_DIM;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
            axpy_f16_avx2(out_h, vt, w);
          } else
#endif
          {
            for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
              out_h[d] += w * half_value[vt[d]];
          }
        }
        const float *gh =
            qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
        for (unsigned d = 0; d < QWEN_HEAD_DIM; d++)
          out_h[d] *= sigmoid_f(gh[d]);
        if (prep_q8k) {
          if (!fuse_qkv) {
            prepare_q8_k_block(out_h, &act_q8_k[h]);
          }
#if AIAH_ENABLE_BATCH_PREFILL
          else {
            prepare_q8_k_batch_block_alt(out_h, h, b);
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
#if AIAH_ENABLE_Q5_K
  if (qwen_embeddings.type == GGML_TYPE_Q5_K) {
    dequant_row_q5_k(row, out, QWEN_HIDDEN);
    return;
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (qwen_embeddings.type == GGML_TYPE_Q4_K) {
    dequant_row_q4_k(row, out, QWEN_HIDDEN);
    return;
  }
#endif
#if AIAH_ENABLE_Q8_0
  if (qwen_embeddings.type == GGML_TYPE_Q8_0) {
    dequant_row_q8_0(row, out, QWEN_HIDDEN);
    return;
  }
#endif
  fail();
}

static const float *conv1_cw;
static const float *conv1_cs_src;
static float *conv1_cs_dst;
static const float *dn1_dt_bias;
static const float *dn1_ssm_a;

#ifndef AIAH_HOST_TEST
__attribute__((always_inline, target("avx512f"))) static inline void
conv1d_load_weights_16x4_avx512(const float *cw, unsigned ch, __m512 *vc0,
                                __m512 *vc1, __m512 *vc2, __m512 *vc3) {
  const __m512i p0 = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13,
                                       17, 21, 25, 29);
  const __m512i p2 = _mm512_setr_epi32(2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11,
                                       15, 19, 23, 27, 31);
  const float *wp = cw + (size_t)ch * 4u;
  __m512 w0 = _mm512_loadu_ps(wp + 0u);
  __m512 w1 = _mm512_loadu_ps(wp + 16u);
  __m512 w2 = _mm512_loadu_ps(wp + 32u);
  __m512 w3 = _mm512_loadu_ps(wp + 48u);
  __m512 a01 = _mm512_permutex2var_ps(w0, p0, w1);
  __m512 b01 = _mm512_permutex2var_ps(w2, p0, w3);
  __m512 a23 = _mm512_permutex2var_ps(w0, p2, w1);
  __m512 b23 = _mm512_permutex2var_ps(w2, p2, w3);
  *vc0 = _mm512_shuffle_f32x4(a01, b01, 0x44);
  *vc1 = _mm512_shuffle_f32x4(a01, b01, 0xee);
  *vc2 = _mm512_shuffle_f32x4(a23, b23, 0x44);
  *vc3 = _mm512_shuffle_f32x4(a23, b23, 0xee);
}

__attribute__((always_inline, target("avx2"))) static inline void
conv1d_load_weights_8x4_avx2(const float *cw, unsigned ch, __m256 *vc0,
                             __m256 *vc1, __m256 *vc2, __m256 *vc3) {
  const float *wp = cw + (size_t)ch * 4u;
  __m256 r0 = _mm256_insertf128_ps(
      _mm256_zextps128_ps256(_mm_loadu_ps(wp + 0u)), _mm_loadu_ps(wp + 16u), 1);
  __m256 r1 = _mm256_insertf128_ps(
      _mm256_zextps128_ps256(_mm_loadu_ps(wp + 4u)), _mm_loadu_ps(wp + 20u), 1);
  __m256 r2 = _mm256_insertf128_ps(
      _mm256_zextps128_ps256(_mm_loadu_ps(wp + 8u)), _mm_loadu_ps(wp + 24u), 1);
  __m256 r3 = _mm256_insertf128_ps(
      _mm256_zextps128_ps256(_mm_loadu_ps(wp + 12u)), _mm_loadu_ps(wp + 28u),
      1);
  __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  __m256 t1 = _mm256_unpacklo_ps(r2, r3);
  __m256 t2 = _mm256_unpackhi_ps(r0, r1);
  __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  *vc0 = _mm256_shuffle_ps(t0, t1, 0x44);
  *vc1 = _mm256_shuffle_ps(t0, t1, 0xee);
  *vc2 = _mm256_shuffle_ps(t2, t3, 0x44);
  *vc3 = _mm256_shuffle_ps(t2, t3, 0xee);
}

__attribute__((target("avx512f,fma"))) static void
conv1d_silu_128_avx512(const float *cw, const float *s0_in, const float *s1_in,
                       const float *s2_in, float *s0_out, float *s1_out,
                       float *s2_out, const float *qkv, unsigned ch_start,
                       float *dst_local) {
  for (unsigned off = 0; off < QWEN_SSM_STATE; off += 16u) {
    unsigned ch = ch_start + off;
    __m512 vc0, vc1, vc2, vc3;
    conv1d_load_weights_16x4_avx512(cw, ch, &vc0, &vc1, &vc2, &vc3);
    __m512 vs0 = _mm512_loadu_ps(s0_in + ch);
    __m512 vs1 = _mm512_loadu_ps(s1_in + ch);
    __m512 vs2 = _mm512_loadu_ps(s2_in + ch);
    __m512 vcur = _mm512_loadu_ps(qkv + ch);
    __m512 vsum = _mm512_fmadd_ps(
        vcur, vc3,
        _mm512_fmadd_ps(vs2, vc2,
                        _mm512_fmadd_ps(vs1, vc1, _mm512_mul_ps(vs0, vc0))));
    _mm512_storeu_ps(s0_out + ch, vs1);
    _mm512_storeu_ps(s1_out + ch, vs2);
    _mm512_storeu_ps(s2_out + ch, vcur);
    _mm512_store_ps(dst_local + off, silu_avx512(vsum));
  }
}

__attribute__((target("avx2,fma"))) static void
conv1d_silu_128_avx2(const float *cw, const float *s0_in, const float *s1_in,
                     const float *s2_in, float *s0_out, float *s1_out,
                     float *s2_out, const float *qkv, unsigned ch_start,
                     float *dst_local) {
  for (unsigned off = 0; off < QWEN_SSM_STATE; off += 8u) {
    unsigned ch = ch_start + off;
    __m256 vc0, vc1, vc2, vc3;
    conv1d_load_weights_8x4_avx2(cw, ch, &vc0, &vc1, &vc2, &vc3);
    __m256 vs0 = _mm256_loadu_ps(s0_in + ch);
    __m256 vs1 = _mm256_loadu_ps(s1_in + ch);
    __m256 vs2 = _mm256_loadu_ps(s2_in + ch);
    __m256 vcur = _mm256_loadu_ps(qkv + ch);
    __m256 vsum = _mm256_fmadd_ps(
        vcur, vc3,
        _mm256_fmadd_ps(vs2, vc2,
                        _mm256_fmadd_ps(vs1, vc1, _mm256_mul_ps(vs0, vc0))));
    _mm256_storeu_ps(s0_out + ch, vs1);
    _mm256_storeu_ps(s1_out + ch, vs2);
    _mm256_storeu_ps(s2_out + ch, vcur);
    _mm256_store_ps(dst_local + off, silu_avx2(vsum));
  }
}
#endif

__attribute__((noinline)) AIAH_API void
conv1d_silu_128_local(const float *cw, const float *s0_in, const float *s1_in,
                      const float *s2_in, float *s0_out, float *s1_out,
                      float *s2_out, const float *qkv, unsigned ch_start,
                      float *dst_local) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    conv1d_silu_128_avx512(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out, qkv,
                           ch_start, dst_local);
    return;
  }
  if (use_avx2 && use_fma) {
    conv1d_silu_128_avx2(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out, qkv,
                         ch_start, dst_local);
    return;
  }
#endif
  for (unsigned off = 0; off < QWEN_SSM_STATE; off++) {
    unsigned c = ch_start + off;
    float s0 = s0_in[c], s1 = s1_in[c], s2 = s2_in[c], cur = qkv[c];
    float sum = s0 * cw[c * 4u + 0u] + s1 * cw[c * 4u + 1u] +
                s2 * cw[c * 4u + 2u] + cur * cw[c * 4u + 3u];
    s0_out[c] = s1;
    s1_out[c] = s2;
    s2_out[c] = cur;
    dst_local[off] = silu_f(sum);
  }
}

// Fused 16-K-head-pair single-token DeltaNet worker:
// Eliminates 24 SMP barriers/tok, 1.5 MiB/tok qkv_conv_buf traffic, all BSP
// serial l2_norm/beta/gexp stalls, and 50% of Q/K ZMM loads by statically
// assigning K-head pairs (kh, kh+16) across vCPUs in L1d.
__attribute__((noinline)) static void deltanet_1tok_fused_worker(unsigned tid) {
  unsigned lin = dn_cur_lin_idx;
  unsigned nw = ap_workers + 1u;
  const float *cw = conv1_cw;
  const float *s0_in = conv1_cs_src;
  const float *s1_in = conv1_cs_src + QWEN_SSM_CONV_DIM;
  const float *s2_in = conv1_cs_src + QWEN_SSM_CONV_DIM * 2u;
  float *s0_out = conv1_cs_dst;
  float *s1_out = conv1_cs_dst + QWEN_SSM_CONV_DIM;
  float *s2_out = conv1_cs_dst + QWEN_SSM_CONV_DIM * 2u;
  const float *dt_bias = dn1_dt_bias;
  const float *ssm_a = dn1_ssm_a;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  int prep_q8_0 = dn_cur_prep_q8_0;
  size_t layer_off =
      (size_t)lin * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;
  const float *layer_src =
      (dn_restore_state_src ? dn_restore_state_src : dn_state_live) + layer_off;
  float *layer_dst = dn_state_live + layer_off;

  float qh[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float kh_v[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float v0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float v1[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float out0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float out1[QWEN_SSM_STATE] __attribute__((aligned(64)));

  unsigned kh_per = (QWEN_SSM_K_HEADS + nw - 1u) / nw;
  unsigned kh_s = tid * kh_per;
  unsigned kh_e = kh_s + kh_per;
  if (kh_e > QWEN_SSM_K_HEADS) kh_e = QWEN_SSM_K_HEADS;
  for (unsigned kh = kh_s; kh < kh_e; kh++) {
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, kh * QWEN_SSM_STATE, qh);
    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE, kh_v);
    l2_norm_inplace(qh, QWEN_SSM_STATE, QWEN_RMS_EPS);
    l2_norm_inplace(kh_v, QWEN_SSM_STATE, QWEN_RMS_EPS);

    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, QWEN_SSM_KEY_DIM * 2u + h0 * QWEN_SSM_STATE,
                          v0);
    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, QWEN_SSM_KEY_DIM * 2u + h1 * QWEN_SSM_STATE,
                          v1);

    float b0 = sigmoid_f(beta_raw_buf[h0]);
    float g0 = exponential(softplus_f(alpha_raw_buf[h0] + dt_bias[h0]) * ssm_a[h0]);
    float b1 = sigmoid_f(beta_raw_buf[h1]);
    float g1 = exponential(softplus_f(alpha_raw_buf[h1] + dt_bias[h1]) * ssm_a[h1]);

    const float *M0_src = layer_src + (size_t)h0 * QWEN_SSM_STATE * QWEN_SSM_STATE;
    const float *M1_src = layer_src + (size_t)h1 * QWEN_SSM_STATE * QWEN_SSM_STATE;
    float *M0_dst = layer_dst + (size_t)h0 * QWEN_SSM_STATE * QWEN_SSM_STATE;
    float *M1_dst = layer_dst + (size_t)h1 * QWEN_SSM_STATE * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      deltanet_step_head_pair_avx512(M0_src, M0_dst, M1_src, M1_dst, qh, kh_v,
                                     v0, v1, g0, b0, g1, b1, out0, out1);
    } else
#endif
    {
      deltanet_step_head(M0_src, M0_dst, qh, kh_v, v0, g0, b0, out0);
      deltanet_step_head(M1_src, M1_dst, qh, kh_v, v1, g1, b1, out1);
    }

    unsigned hs[2] = {h0, h1};
    float *outs[2] = {out0, out1};
    for (unsigned p = 0; p < 2u; p++) {
      unsigned h = hs[p];
      float *oh = outs[p];
      const float *zh = qwen_scratch_b.lin.z[0] + h * QWEN_SSM_STATE;
      float *dst = prep_q8_0
                       ? oh
                       : (qwen_scratch_b.lin.dn_out[0] + h * QWEN_SSM_STATE);
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        rms_norm_silu_mul_128_avx512(oh, zh, ssm_norm_w, QWEN_RMS_EPS, dst);
      } else if (use_avx2 && use_fma) {
        rms_norm_silu_mul_128_avx2(oh, zh, ssm_norm_w, QWEN_RMS_EPS, dst);
      } else
#endif
      {
        rms_norm(oh, oh, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
        for (unsigned j = 0; j < QWEN_SSM_STATE; j++)
          dst[j] = oh[j] * silu_f(zh[j]);
      }
      if (prep_q8_0) {
        prepare_q8_0_into(dst, act_q8_0 + h * QWEN_SSM_STATE,
                          act_q8_0_scale + h * (QWEN_SSM_STATE / 32u),
                          act_q8_0_xsum + h * (QWEN_SSM_STATE / 32u),
                          QWEN_SSM_STATE);
      }
    }
  }
}

static unsigned mf1_token;
static unsigned mf1_pos;
static int mf1_compute_logits;
static float qwen_argmax_second_val;
static int qwen_argmax_count;

static inline void qwen_top2_update(unsigned *best_id, float *best_val,
                                    float *second_val, int *count, unsigned id,
                                    float v) {
  if (*count == 0) {
    *best_val = v;
    *best_id = id;
    *count = 1;
  } else if (v > *best_val || (v == *best_val && id < *best_id)) {
    *second_val = *best_val;
    *best_val = v;
    *best_id = id;
    *count = 2;
  } else if (*count == 1 || v > *second_val) {
    *second_val = v;
    *count = 2;
  }
}

#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
__attribute__((noinline,
               target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma"))) static void
qwen_lm_head_q6k_16rows_track2_avx512(const uint8_t *base, size_t row_bytes,
                                      unsigned width, unsigned start,
                                      unsigned end, float *out, int ignore_eos,
                                      unsigned *best_id_io, float *best_val_io,
                                      float *second_val_io, int *count_io,
                                      int *nan_io) {
  unsigned r = start;
  unsigned local_best_id = *best_id_io;
  float local_best_val = *best_val_io;
  float local_second_val = *second_val_io;
  int local_count = *count_io;
  int local_nan = *nan_io;
  int used_stream = 0;
  for (; r + 15u < end; r += 16u) {
    float buf[16] __attribute__((aligned(64)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 = p0 + row_bytes * 8u;
    const uint8_t *p12 = p0 + row_bytes * 12u;
    const uint8_t *p16 =
        (r + 19u < end) ? (p0 + row_bytes * 16u) : (const uint8_t *)0;
    dot_q6_k_4rows_strided_avx512_vnni(p0, row_bytes, width, p4, row_bytes,
                                       &buf[0]);
    dot_q6_k_4rows_strided_avx512_vnni(p4, row_bytes, width, p8, row_bytes,
                                       &buf[4]);
    dot_q6_k_4rows_strided_avx512_vnni(p8, row_bytes, width, p12, row_bytes,
                                       &buf[8]);
    dot_q6_k_4rows_strided_avx512_vnni(p12, row_bytes, width, p16, row_bytes,
                                       &buf[12]);
    __m512 vb = _mm512_load_ps(buf);
    if (out) {
      if ((((uintptr_t)(out + r)) & 63u) == 0u) {
        _mm512_stream_ps(out + r, vb);
        used_stream = 1;
      } else {
        _mm512_storeu_ps(out + r, vb);
      }
    }
    __mmask16 nan_m = _mm512_cmp_ps_mask(vb, vb, _CMP_UNORD_Q);
    if (nan_m)
      local_nan = 1;
    __mmask16 cand_m =
        (local_count >= 2)
            ? _mm512_cmp_ps_mask(vb, _mm512_set1_ps(local_second_val),
                                 _CMP_GE_OQ)
            : (nan_m ^ (uint16_t)0xffffu);
    if (__builtin_expect(cand_m != 0u, 0)) {
      for (unsigned k = 0u; k < 16u; k++) {
        if (!((cand_m >> k) & 1u))
          continue;
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                         &local_count, id, buf[k]);
      }
    }
  }
  if (used_stream)
    _mm_sfence();
  for (; r < end; r++) {
    float v =
        dot_q6_k_avx512_vnni_bx(base + (size_t)r * row_bytes, act_q8_k, width);
    if (out)
      out[r] = v;
    if (v != v) {
      local_nan = 1;
      continue;
    }
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                     &local_count, r, v);
  }
  *best_id_io = local_best_id;
  *best_val_io = local_best_val;
  *second_val_io = local_second_val;
  *count_io = local_count;
  *nan_io = local_nan;
}

__attribute__((noinline, target("avx2,fma,f16c"))) static void
qwen_lm_head_q6k_8rows_track2_avx2(const uint8_t *base, size_t row_bytes,
                                   unsigned width, unsigned start, unsigned end,
                                   float *out, int ignore_eos,
                                   unsigned *best_id_io, float *best_val_io,
                                   float *second_val_io, int *count_io,
                                   int *nan_io) {
  unsigned r = start;
  unsigned local_best_id = *best_id_io;
  float local_best_val = *best_val_io;
  float local_second_val = *second_val_io;
  int local_count = *count_io;
  int local_nan = *nan_io;
  int used_stream = 0;
  for (; r + 7u < end; r += 8u) {
    float buf[8] __attribute__((aligned(32)));
    const uint8_t *p0 = base + (size_t)r * row_bytes;
    const uint8_t *p4 = p0 + row_bytes * 4u;
    const uint8_t *p8 =
        (r + 11u < end) ? (p0 + row_bytes * 8u) : (const uint8_t *)0;
    dot_q6_k_4rows_avx2(p0, row_bytes, width, p4, row_bytes, &buf[0]);
    dot_q6_k_4rows_avx2(p4, row_bytes, width, p8, row_bytes, &buf[4]);
    __m256 vb = _mm256_load_ps(buf);
    if (out) {
      if ((((uintptr_t)(out + r)) & 31u) == 0u) {
        _mm256_stream_ps(out + r, vb);
        used_stream = 1;
      } else {
        _mm256_storeu_ps(out + r, vb);
      }
    }
    int nan_m = _mm256_movemask_ps(_mm256_cmp_ps(vb, vb, _CMP_UNORD_Q));
    if (nan_m)
      local_nan = 1;
    int cand_m =
        (local_count >= 2)
            ? _mm256_movemask_ps(_mm256_cmp_ps(
                  vb, _mm256_set1_ps(local_second_val), _CMP_GE_OQ))
            : (nan_m ^ 0xff);
    if (__builtin_expect(cand_m != 0, 0)) {
      for (unsigned k = 0u; k < 8u; k++) {
        if (!((cand_m >> k) & 1))
          continue;
        unsigned id = r + k;
        if (ignore_eos && aiah_is_eos_id(id))
          continue;
        qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                         &local_count, id, buf[k]);
      }
    }
  }
  if (used_stream)
    _mm_sfence();
  for (; r < end; r++) {
    float v = dot_q6_k_avx2_bx(base + (size_t)r * row_bytes, act_q8_k, width);
    if (out)
      out[r] = v;
    if (v != v) {
      local_nan = 1;
      continue;
    }
    if (ignore_eos && aiah_is_eos_id(r))
      continue;
    qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                     &local_count, r, v);
  }
  *best_id_io = local_best_id;
  *best_val_io = local_best_val;
  *second_val_io = local_second_val;
  *count_io = local_count;
  *nan_io = local_nan;
}
#endif

// Zero-extra-DRAM-read LM head worker tracking exact top-1 argmax AND top-2
// logit margin (`model_argmax_margin = best_v - second_best_v`) across vCPUs.
__attribute__((noinline)) static void
qwen_lm_head_argmax_margin_worker(unsigned tid, Tensor t, float *out) {
  int ignore_eos = model_argmax_ignore_eos;
  unsigned rows = t.rows;
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned chunk = rows > 8192u ? 512u : (rows <= 64u ? 8u : 32u);
  unsigned local_best_id = 0u;
  float local_best_val = -1e30f;
  float local_second_val = -1e30f;
  int local_count = 0;
  int local_nan = 0;
  int did_static = 0;
  unsigned start, end;
  unsigned row_align = (t.type == GGML_TYPE_Q6_K) ? 16u : 4u;
  while (smp_next_range(tid, rows, row_align, chunk, &did_static, &start,
                        &end)) {
    unsigned r = start;
#if AIAH_ENABLE_Q6_K
    if (t.type == GGML_TYPE_Q6_K) {
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        qwen_lm_head_q6k_16rows_track2_avx512(
            base, row_bytes, t.width, start, end, out, ignore_eos,
            &local_best_id, &local_best_val, &local_second_val, &local_count,
            &local_nan);
        continue;
      }
      if (use_avx2 && use_fma && use_f16c) {
        qwen_lm_head_q6k_8rows_track2_avx2(
            base, row_bytes, t.width, start, end, out, ignore_eos,
            &local_best_id, &local_best_val, &local_second_val, &local_count,
            &local_nan);
        continue;
      }
#endif
      for (; r + 3u < end; r += 4u) {
        float b4[4];
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        const uint8_t *np0 =
            (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
        dot_q6_k_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                          p0 + row_bytes * 3u, t.width, np0, row_bytes, &b4[0],
                          &b4[1], &b4[2], &b4[3]);
        for (unsigned k = 0u; k < 4u; k++) {
          float v = b4[k];
          unsigned id = r + k;
          if (out)
            out[id] = v;
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(id))
            continue;
          qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                           &local_count, id, v);
        }
      }
      for (; r < end; r++) {
        float v = matvec_row_dot(t, r);
        if (out)
          out[r] = v;
        if (v != v) {
          local_nan = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(r))
          continue;
        qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                         &local_count, r, v);
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q4_K
    if (t.type == GGML_TYPE_Q4_K) {
      for (; r + 3u < end; r += 4u) {
        float b4[4];
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q4_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                       p0 + row_bytes * 3u, t.width, &b4[0], &b4[1], &b4[2],
                       &b4[3]);
        for (unsigned k = 0u; k < 4u; k++) {
          float v = b4[k];
          unsigned id = r + k;
          if (out)
            out[id] = v;
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(id))
            continue;
          qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                           &local_count, id, v);
        }
      }
      for (; r < end; r++) {
        float v = dot_q4_k(base + (size_t)r * row_bytes, t.width);
        if (out)
          out[r] = v;
        if (v != v) {
          local_nan = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(r))
          continue;
        qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                         &local_count, r, v);
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q5_K
    if (t.type == GGML_TYPE_Q5_K) {
      for (; r + 3u < end; r += 4u) {
        float b4[4];
        const uint8_t *p0 = base + (size_t)r * row_bytes;
        dot_q5_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                       p0 + row_bytes * 3u, t.width, &b4[0], &b4[1], &b4[2],
                       &b4[3]);
        for (unsigned k = 0u; k < 4u; k++) {
          float v = b4[k];
          unsigned id = r + k;
          if (out)
            out[id] = v;
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && aiah_is_eos_id(id))
            continue;
          qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                           &local_count, id, v);
        }
      }
      for (; r < end; r++) {
        float v = dot_q5_k(base + (size_t)r * row_bytes, t.width);
        if (out)
          out[r] = v;
        if (v != v) {
          local_nan = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(r))
          continue;
        qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                         &local_count, r, v);
      }
      continue;
    }
#endif
    for (; r < end; r++) {
      float v = matvec_row_dot(t, r);
      if (out)
        out[r] = v;
      if (v != v) {
        local_nan = 1;
        continue;
      }
      if (ignore_eos && aiah_is_eos_id(r))
        continue;
      qwen_top2_update(&local_best_id, &local_best_val, &local_second_val,
                       &local_count, r, v);
    }
  }

  while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  if (local_nan)
    model_argmax_has_nan = 1;
  if (local_count >= 1) {
    qwen_top2_update(&model_argmax_id, &model_argmax_val,
                     &qwen_argmax_second_val, &qwen_argmax_count, local_best_id,
                     local_best_val);
  }
  if (local_count >= 2) {
    qwen_top2_update(&model_argmax_id, &model_argmax_val,
                     &qwen_argmax_second_val, &qwen_argmax_count, 0xffffffffu,
                     local_second_val);
  }
  if (qwen_argmax_count >= 1)
    model_argmax_valid = 1;
  model_argmax_margin =
      (qwen_argmax_count >= 2 && model_argmax_val > qwen_argmax_second_val)
          ? (model_argmax_val - qwen_argmax_second_val)
          : 0.0f;
  __atomic_store_n(&mv_argmax_lock, 0u, __ATOMIC_RELEASE);
}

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
        stream_weights_wait(qwen_embd_end_off);
        for (unsigned d = 0u; d < QWEN_ROPE_HALF; d++) {
          sincos_f((double)pos * (double)rope_inv_freq[d],
                   &rope_sin_batch[0][d], &rope_cos_batch[0][d]);
        }
        dequant_qwen_embedding(token, x_buf);
        stream_weights_wait(qwen_layer_end_off[0]);
        rms_norm(normed_buf, x_buf, tensor_f32(l->attn_norm), QWEN_HIDDEN,
                 QWEN_RMS_EPS);
      } else {
        stream_weights_wait(qwen_layer_end_off[il]);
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
        size_t coff =
            (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
        conv1_cs_src =
            (dn_restore_conv_src ? dn_restore_conv_src : dn_conv_live) + coff;
        conv1_cs_dst = dn_conv_live + coff;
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
        fa_cur_prep_q8k = qwen_is_q8k_act_type(l->attn_output.type);
        fa_cur_layer = l;
        fa_cur_fuse_qkv = 0;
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
      if (!qwen_is_q8k_act_type(l->attn_output.type)) {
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

    int prep_ffn = qwen_is_q8k_act_type(l->ffn_down.type) &&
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
      stream_weights_wait(qwen_lm_head_end_off);
      add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(qwen_output_norm),
                   QWEN_HIDDEN, QWEN_RMS_EPS);
      if (qwen_capture_h_f16 && pos < qwen_capture_h_max) {
        store_kv_f16(qwen_capture_h_f16 + (size_t)pos * QWEN_HIDDEN,
                     normed_buf, QWEN_HIDDEN);
      }
      prepare_input_for_type(qwen_embeddings.type, normed_buf,
                             qwen_embeddings.width);
      model_argmax_valid = 0;
      model_argmax_id = 0;
      model_argmax_val = -1e30f;
      model_argmax_has_nan = 0;
      model_argmax_margin = 0.0f;
      qwen_argmax_second_val = -1e30f;
      qwen_argmax_count = 0;
      mv_argmax_lock = 0;
    }
    smp_barrier_reset(&sense);
    float *logits_out = model_logits_dst;
    qwen_lm_head_argmax_margin_worker(tid, qwen_embeddings, logits_out);
  } else if (qwen_capture_h_f16 && pos < qwen_capture_h_max) {
    if (tid == 0u) {
      stream_weights_wait(qwen_lm_head_end_off);
      add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(qwen_output_norm),
                   QWEN_HIDDEN, QWEN_RMS_EPS);
      store_kv_f16(qwen_capture_h_f16 + (size_t)pos * QWEN_HIDDEN,
                   normed_buf, QWEN_HIDDEN);
    }
  }
}

AIAH_API void model_forward(unsigned token, unsigned pos, int compute_logits) {
#if AIAH_ENABLE_BATCH_PREFILL
  if (dn_pending_replay_steps)
    model_dn_flush_pending();
#endif
  mf1_token = token;
  mf1_pos = pos;
  mf1_compute_logits = compute_logits;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(model_forward_1tok_worker);
  dn_restore_state_src = (const float *)0;
  dn_restore_conv_src = (const float *)0;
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
static float *conv_cs_commit;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
conv1d_silu_batch_chunk_avx512(const float *cw, const float *s0_in,
                               const float *s1_in, const float *s2_in,
                               float *s0_out, float *s1_out, float *s2_out,
                               float *s0_cm, float *s1_cm, float *s2_cm,
                               unsigned start, unsigned end, unsigned batch_n) {
  for (unsigned ch = start; ch + 16u <= end; ch += 16u) {
    __m512 vc0, vc1, vc2, vc3;
    conv1d_load_weights_16x4_avx512(cw, ch, &vc0, &vc1, &vc2, &vc3);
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
      if (__builtin_expect(s0_cm != (float *)0 && b == 0u, 0)) {
        _mm512_storeu_ps(s0_cm + ch, vs0);
        _mm512_storeu_ps(s1_cm + ch, vs1);
        _mm512_storeu_ps(s2_cm + ch, vs2);
      }
    }
    if (s0_out) {
      _mm512_storeu_ps(s0_out + ch, vs0);
      _mm512_storeu_ps(s1_out + ch, vs1);
      _mm512_storeu_ps(s2_out + ch, vs2);
    }
  }
}

__attribute__((target("avx2,fma"))) static void
conv1d_silu_batch_chunk_avx2(const float *cw, const float *s0_in,
                             const float *s1_in, const float *s2_in,
                             float *s0_out, float *s1_out, float *s2_out,
                             float *s0_cm, float *s1_cm, float *s2_cm,
                             unsigned start, unsigned end, unsigned batch_n) {
  for (unsigned ch = start; ch + 8u <= end; ch += 8u) {
    __m256 vc0, vc1, vc2, vc3;
    conv1d_load_weights_8x4_avx2(cw, ch, &vc0, &vc1, &vc2, &vc3);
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
      if (__builtin_expect(s0_cm != (float *)0 && b == 0u, 0)) {
        _mm256_storeu_ps(s0_cm + ch, vs0);
        _mm256_storeu_ps(s1_cm + ch, vs1);
        _mm256_storeu_ps(s2_cm + ch, vs2);
      }
    }
    if (s0_out) {
      _mm256_storeu_ps(s0_out + ch, vs0);
      _mm256_storeu_ps(s1_out + ch, vs1);
      _mm256_storeu_ps(s2_out + ch, vs2);
    }
  }
}
#endif

AIAH_API void conv1d_silu_batch_slice(const float *cw, const float *s0_in,
                                           const float *s1_in,
                                           const float *s2_in, float *s0_out,
                                           float *s1_out, float *s2_out,
                                           float *s0_cm, float *s1_cm,
                                           float *s2_cm, unsigned start,
                                           unsigned end, unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    conv1d_silu_batch_chunk_avx512(cw, s0_in, s1_in, s2_in, s0_out, s1_out,
                                   s2_out, s0_cm, s1_cm, s2_cm, start, end,
                                   batch_n);
    return;
  }
  if (use_avx2 && use_fma) {
    conv1d_silu_batch_chunk_avx2(cw, s0_in, s1_in, s2_in, s0_out, s1_out,
                                 s2_out, s0_cm, s1_cm, s2_cm, start, end,
                                 batch_n);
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
      if (s0_cm && b == 0u) {
        s0_cm[ch] = s0;
        s1_cm[ch] = s1;
        s2_cm[ch] = s2;
      }
    }
    if (s0_out) {
      s0_out[ch] = s0;
      s1_out[ch] = s1;
      s2_out[ch] = s2;
    }
  }
}

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
conv1d_silu_batch_128_local_avx512(const float *cw, const float *s0_in,
                                   const float *s1_in, const float *s2_in,
                                   float *s0_out, float *s1_out, float *s2_out,
                                   float *s0_cm, float *s1_cm, float *s2_cm,
                                   unsigned ch_start,
                                   const float (*src_raw)[QWEN_SSM_STATE],
                                   float (*dst_conv)[QWEN_SSM_STATE],
                                   unsigned batch_n) {
  for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 16u) {
    unsigned ch = ch_start + off;
    __m512 vc0, vc1, vc2, vc3;
    conv1d_load_weights_16x4_avx512(cw, ch, &vc0, &vc1, &vc2, &vc3);
    __m512 vs0 = _mm512_loadu_ps(s0_in + ch);
    __m512 vs1 = _mm512_loadu_ps(s1_in + ch);
    __m512 vs2 = _mm512_loadu_ps(s2_in + ch);
    for (unsigned b = 0u; b < batch_n; b++) {
      __m512 vcur = _mm512_load_ps(src_raw[b] + off);
      __m512 vsum = _mm512_fmadd_ps(
          vcur, vc3,
          _mm512_fmadd_ps(vs2, vc2,
                          _mm512_fmadd_ps(vs1, vc1, _mm512_mul_ps(vs0, vc0))));
      _mm512_store_ps(dst_conv[b] + off, silu_avx512(vsum));
      vs0 = vs1;
      vs1 = vs2;
      vs2 = vcur;
      if (__builtin_expect(s0_cm != (float *)0 && b == 0u, 0)) {
        _mm512_storeu_ps(s0_cm + ch, vs0);
        _mm512_storeu_ps(s1_cm + ch, vs1);
        _mm512_storeu_ps(s2_cm + ch, vs2);
      }
    }
    if (s0_out) {
      _mm512_storeu_ps(s0_out + ch, vs0);
      _mm512_storeu_ps(s1_out + ch, vs1);
      _mm512_storeu_ps(s2_out + ch, vs2);
    }
  }
}

__attribute__((target("avx2,fma"))) static void
conv1d_silu_batch_128_local_avx2(const float *cw, const float *s0_in,
                                 const float *s1_in, const float *s2_in,
                                 float *s0_out, float *s1_out, float *s2_out,
                                 float *s0_cm, float *s1_cm, float *s2_cm,
                                 unsigned ch_start,
                                 const float (*src_raw)[QWEN_SSM_STATE],
                                 float (*dst_conv)[QWEN_SSM_STATE],
                                 unsigned batch_n) {
  for (unsigned off = 0u; off < QWEN_SSM_STATE; off += 8u) {
    unsigned ch = ch_start + off;
    __m256 vc0, vc1, vc2, vc3;
    conv1d_load_weights_8x4_avx2(cw, ch, &vc0, &vc1, &vc2, &vc3);
    __m256 vs0 = _mm256_loadu_ps(s0_in + ch);
    __m256 vs1 = _mm256_loadu_ps(s1_in + ch);
    __m256 vs2 = _mm256_loadu_ps(s2_in + ch);
    for (unsigned b = 0u; b < batch_n; b++) {
      __m256 vcur = _mm256_load_ps(src_raw[b] + off);
      __m256 vsum = _mm256_fmadd_ps(
          vcur, vc3,
          _mm256_fmadd_ps(vs2, vc2,
                          _mm256_fmadd_ps(vs1, vc1, _mm256_mul_ps(vs0, vc0))));
      _mm256_store_ps(dst_conv[b] + off, silu_avx2(vsum));
      vs0 = vs1;
      vs1 = vs2;
      vs2 = vcur;
      if (__builtin_expect(s0_cm != (float *)0 && b == 0u, 0)) {
        _mm256_storeu_ps(s0_cm + ch, vs0);
        _mm256_storeu_ps(s1_cm + ch, vs1);
        _mm256_storeu_ps(s2_cm + ch, vs2);
      }
    }
    if (s0_out) {
      _mm256_storeu_ps(s0_out + ch, vs0);
      _mm256_storeu_ps(s1_out + ch, vs1);
      _mm256_storeu_ps(s2_out + ch, vs2);
    }
  }
}

// Strictly 0-ULP bit-exact AVX-512 & AVX2 exponential/natural_log matching
// core.h scalar exponential()/natural_log() (-ffp-contract=off, zero FMA,
// vcvttps2dq round-half-away-from-zero).
__attribute__((always_inline, target("avx512f"))) static inline __m512
dn_exp_exact_avx512(__m512 x) {
  const __m512 lo = _mm512_set1_ps(-87.0f);
  const __m512 hi = _mm512_set1_ps(88.0f);
  const __m512 zero = _mm512_setzero_ps();
  const __m512 half = _mm512_set1_ps(0.5f);
  __mmask16 is_zero = _mm512_cmp_ps_mask(x, lo, _CMP_LT_OQ);
  __mmask16 is_max = _mm512_cmp_ps_mask(x, hi, _CMP_GT_OQ);
  __m512 xc = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
  __m512 scaled = _mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634f));
  __mmask16 pos = _mm512_cmp_ps_mask(scaled, zero, _CMP_GE_OQ);
  __m512 adj =
      _mm512_mask_add_ps(_mm512_sub_ps(scaled, half), pos, scaled, half);
  __m512i ni = _mm512_cvttps_epi32(adj);
  __m512 nf = _mm512_cvtepi32_ps(ni);
  __m512 r =
      _mm512_sub_ps(xc, _mm512_mul_ps(nf, _mm512_set1_ps(0.6931471805599453f)));
  __m512 poly = _mm512_set1_ps(0.0013888889f);
  poly = _mm512_add_ps(_mm512_set1_ps(0.008333334f), _mm512_mul_ps(r, poly));
  poly = _mm512_add_ps(_mm512_set1_ps(0.041666668f), _mm512_mul_ps(r, poly));
  poly = _mm512_add_ps(_mm512_set1_ps(0.16666667f), _mm512_mul_ps(r, poly));
  poly = _mm512_add_ps(_mm512_set1_ps(0.5f), _mm512_mul_ps(r, poly));
  poly = _mm512_add_ps(_mm512_set1_ps(1.0f), _mm512_mul_ps(r, poly));
  poly = _mm512_add_ps(_mm512_set1_ps(1.0f), _mm512_mul_ps(r, poly));
  __m512i exp_bits = _mm512_add_epi32(ni, _mm512_set1_epi32(127));
  __mmask16 sub =
      _mm512_cmp_epi32_mask(exp_bits, _mm512_setzero_si512(), _MM_CMPINT_LE);
  __m512i clamped_exp = _mm512_max_epi32(exp_bits, _mm512_set1_epi32(1));
  __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(clamped_exp, 23));
  __m512 res = _mm512_mul_ps(pow2, poly);
  if (__builtin_expect(sub != 0, 0)) {
    __m512i n_half = _mm512_srai_epi32(
        _mm512_add_epi32(ni, _mm512_srli_epi32(ni, 31)), 1);
    __m512i n_rem = _mm512_sub_epi32(ni, n_half);
    __m512 h1 = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(n_half, _mm512_set1_epi32(127)), 23));
    __m512 h2 = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(n_rem, _mm512_set1_epi32(127)), 23));
    res = _mm512_mask_mov_ps(res, sub,
                             _mm512_mul_ps(_mm512_mul_ps(h1, h2), poly));
  }
  res = _mm512_mask_mov_ps(res, is_zero, zero);
  res = _mm512_mask_mov_ps(res, is_max, _mm512_set1_ps(3.4028234e38f));
  return res;
}

__attribute__((always_inline, target("avx512f"))) static inline __m512
dn_log_exact_avx512(__m512 x) {
  const __m512 zero = _mm512_setzero_ps();
  const __m512 one = _mm512_set1_ps(1.0f);
  __mmask16 le0 = _mm512_cmp_ps_mask(x, zero, _CMP_LE_OQ);
  __m512i u = _mm512_castps_si512(x);
  __m512i e = _mm512_sub_epi32(
      _mm512_and_si512(_mm512_srli_epi32(u, 23), _mm512_set1_epi32(0xff)),
      _mm512_set1_epi32(127));
  __m512 m = _mm512_castsi512_ps(_mm512_or_si512(
      _mm512_and_si512(u, _mm512_set1_epi32(0x007fffff)),
      _mm512_set1_epi32(0x3f800000)));
  __mmask16 gt =
      _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.41421356237f), _CMP_GT_OQ);
  m = _mm512_mask_mul_ps(m, gt, m, _mm512_set1_ps(0.5f));
  e = _mm512_mask_add_epi32(e, gt, e, _mm512_set1_epi32(1));
  __m512 t = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
  __m512 t2 = _mm512_mul_ps(t, t);
  __m512 p = _mm512_add_ps(_mm512_set1_ps(0.14285715f),
                           _mm512_mul_ps(t2, _mm512_set1_ps(0.11111111f)));
  p = _mm512_add_ps(_mm512_set1_ps(0.2f), _mm512_mul_ps(t2, p));
  p = _mm512_add_ps(_mm512_set1_ps(0.33333334f), _mm512_mul_ps(t2, p));
  p = _mm512_add_ps(one, _mm512_mul_ps(t2, p));
  __m512 poly = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(2.0f), t), p);
  __m512 res = _mm512_add_ps(
      poly, _mm512_mul_ps(_mm512_cvtepi32_ps(e),
                          _mm512_set1_ps(0.6931471805599453f)));
  return _mm512_mask_mov_ps(res, le0, _mm512_set1_ps(-87.0f));
}

__attribute__((noinline, target("avx512f"))) static void
dn_beta_gexp_batch_avx512(const float *beta_raw, const float *alpha_raw,
                          float dt_bias_h, float ssm_a_h, unsigned h,
                          unsigned batch_n) {
  const __m512 zero = _mm512_setzero_ps();
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512i sign_bit = _mm512_set1_epi32((int)0x80000000u);
  const __m512 vdt = _mm512_set1_ps(dt_bias_h);
  const __m512 vsa = _mm512_set1_ps(ssm_a_h);
  const __m512 c20 = _mm512_set1_ps(20.0f);
  const __m512 cm20 = _mm512_set1_ps(-20.0f);
  float bt[16] __attribute__((aligned(64)));
  float gt[16] __attribute__((aligned(64)));
  for (unsigned b = 0u; b < batch_n; b += 16u) {
    unsigned n = batch_n - b;
    if (n > 16u)
      n = 16u;
    __mmask16 km = (n == 16u) ? (__mmask16)0xffffu : (__mmask16)((1u << n) - 1u);
    __m512 vb = _mm512_maskz_loadu_ps(km, beta_raw + b);
    __m512 va = _mm512_maskz_loadu_ps(km, alpha_raw + b);
    __mmask16 pos = _mm512_cmp_ps_mask(vb, zero, _CMP_GE_OQ);
    __m512 neg_b = _mm512_castsi512_ps(
        _mm512_xor_epi32(_mm512_castps_si512(vb), sign_bit));
    __m512 eb = dn_exp_exact_avx512(_mm512_mask_mov_ps(vb, pos, neg_b));
    __m512 sig =
        _mm512_div_ps(_mm512_mask_mov_ps(eb, pos, one), _mm512_add_ps(one, eb));
    __m512 vx = _mm512_add_ps(va, vdt);
    __mmask16 gt20 = _mm512_cmp_ps_mask(vx, c20, _CMP_GT_OQ);
    __mmask16 ltm20 = _mm512_cmp_ps_mask(vx, cm20, _CMP_LT_OQ);
    __m512 ex = dn_exp_exact_avx512(vx);
    __m512 sp = dn_log_exact_avx512(_mm512_add_ps(one, ex));
    sp = _mm512_mask_mov_ps(sp, ltm20, ex);
    sp = _mm512_mask_mov_ps(sp, gt20, vx);
    __m512 gexp = dn_exp_exact_avx512(_mm512_mul_ps(sp, vsa));
    _mm512_store_ps(bt, sig);
    _mm512_store_ps(gt, gexp);
    for (unsigned i = 0u; i < n; i++) {
      dn_beta_batch[b + i][h] = bt[i];
      dn_gexp_batch[b + i][h] = gt[i];
    }
  }
}

__attribute__((always_inline, target("avx2"))) static inline __m256
dn_exp_exact_avx2(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-87.0f);
  const __m256 hi = _mm256_set1_ps(88.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 half = _mm256_set1_ps(0.5f);
  __m256 is_zero = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
  __m256 is_max = _mm256_cmp_ps(x, hi, _CMP_GT_OQ);
  __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
  __m256 scaled = _mm256_mul_ps(xc, _mm256_set1_ps(1.4426950408889634f));
  __m256 pos = _mm256_cmp_ps(scaled, zero, _CMP_GE_OQ);
  __m256 adj = _mm256_blendv_ps(_mm256_sub_ps(scaled, half),
                                _mm256_add_ps(scaled, half), pos);
  __m256i ni = _mm256_cvttps_epi32(adj);
  __m256 nf = _mm256_cvtepi32_ps(ni);
  __m256 r =
      _mm256_sub_ps(xc, _mm256_mul_ps(nf, _mm256_set1_ps(0.6931471805599453f)));
  __m256 poly = _mm256_set1_ps(0.0013888889f);
  poly = _mm256_add_ps(_mm256_set1_ps(0.008333334f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(0.041666668f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(0.16666667f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(r, poly));
  __m256i exp_bits = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
  __m256i sub_mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(1), exp_bits);
  __m256i clamped_exp = _mm256_max_epi32(exp_bits, _mm256_set1_epi32(1));
  __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(clamped_exp, 23));
  __m256 res = _mm256_mul_ps(pow2, poly);
  if (__builtin_expect(_mm256_movemask_epi8(sub_mask) != 0, 0)) {
    __m256i n_half = _mm256_srai_epi32(
        _mm256_add_epi32(ni, _mm256_srli_epi32(ni, 31)), 1);
    __m256i n_rem = _mm256_sub_epi32(ni, n_half);
    __m256 h1 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(n_half, _mm256_set1_epi32(127)), 23));
    __m256 h2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(n_rem, _mm256_set1_epi32(127)), 23));
    res = _mm256_blendv_ps(res, _mm256_mul_ps(_mm256_mul_ps(h1, h2), poly),
                           _mm256_castsi256_ps(sub_mask));
  }
  res = _mm256_blendv_ps(res, zero, is_zero);
  res = _mm256_blendv_ps(res, _mm256_set1_ps(3.4028234e38f), is_max);
  return res;
}

__attribute__((always_inline, target("avx2"))) static inline __m256
dn_log_exact_avx2(__m256 x) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 le0 = _mm256_cmp_ps(x, zero, _CMP_LE_OQ);
  __m256i u = _mm256_castps_si256(x);
  __m256i e = _mm256_sub_epi32(
      _mm256_and_si256(_mm256_srli_epi32(u, 23), _mm256_set1_epi32(0xff)),
      _mm256_set1_epi32(127));
  __m256 m = _mm256_castsi256_ps(_mm256_or_si256(
      _mm256_and_si256(u, _mm256_set1_epi32(0x007fffff)),
      _mm256_set1_epi32(0x3f800000)));
  __m256 gt = _mm256_cmp_ps(m, _mm256_set1_ps(1.41421356237f), _CMP_GT_OQ);
  m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), gt);
  e = _mm256_sub_epi32(e, _mm256_castps_si256(gt));
  __m256 t = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
  __m256 t2 = _mm256_mul_ps(t, t);
  __m256 p = _mm256_add_ps(_mm256_set1_ps(0.14285715f),
                           _mm256_mul_ps(t2, _mm256_set1_ps(0.11111111f)));
  p = _mm256_add_ps(_mm256_set1_ps(0.2f), _mm256_mul_ps(t2, p));
  p = _mm256_add_ps(_mm256_set1_ps(0.33333334f), _mm256_mul_ps(t2, p));
  p = _mm256_add_ps(one, _mm256_mul_ps(t2, p));
  __m256 poly = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.0f), t), p);
  __m256 res = _mm256_add_ps(
      poly, _mm256_mul_ps(_mm256_cvtepi32_ps(e),
                          _mm256_set1_ps(0.6931471805599453f)));
  return _mm256_blendv_ps(res, _mm256_set1_ps(-87.0f), le0);
}

__attribute__((noinline, target("avx2"))) static void
dn_beta_gexp_batch_avx2(const float *beta_raw, const float *alpha_raw,
                        float dt_bias_h, float ssm_a_h, unsigned h,
                        unsigned batch_n) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 sign_bit = _mm256_set1_ps(-0.0f);
  const __m256 vdt = _mm256_set1_ps(dt_bias_h);
  const __m256 vsa = _mm256_set1_ps(ssm_a_h);
  const __m256 c20 = _mm256_set1_ps(20.0f);
  const __m256 cm20 = _mm256_set1_ps(-20.0f);
  float bt[8] __attribute__((aligned(32)));
  float gt[8] __attribute__((aligned(32)));
  unsigned b = 0u;
  for (; b + 8u <= batch_n; b += 8u) {
    __m256 vb = _mm256_loadu_ps(beta_raw + b);
    __m256 va = _mm256_loadu_ps(alpha_raw + b);
    __m256 pos = _mm256_cmp_ps(vb, zero, _CMP_GE_OQ);
    __m256 neg_b = _mm256_xor_ps(vb, sign_bit);
    __m256 eb = dn_exp_exact_avx2(_mm256_blendv_ps(vb, neg_b, pos));
    __m256 sig = _mm256_div_ps(_mm256_blendv_ps(eb, one, pos),
                               _mm256_add_ps(one, eb));
    __m256 vx = _mm256_add_ps(va, vdt);
    __m256 gt20 = _mm256_cmp_ps(vx, c20, _CMP_GT_OQ);
    __m256 ltm20 = _mm256_cmp_ps(vx, cm20, _CMP_LT_OQ);
    __m256 ex = dn_exp_exact_avx2(vx);
    __m256 sp = dn_log_exact_avx2(_mm256_add_ps(one, ex));
    sp = _mm256_blendv_ps(sp, ex, ltm20);
    sp = _mm256_blendv_ps(sp, vx, gt20);
    __m256 gexp = dn_exp_exact_avx2(_mm256_mul_ps(sp, vsa));
    _mm256_store_ps(bt, sig);
    _mm256_store_ps(gt, gexp);
    for (unsigned i = 0u; i < 8u; i++) {
      dn_beta_batch[b + i][h] = bt[i];
      dn_gexp_batch[b + i][h] = gt[i];
    }
  }
  unsigned rem = batch_n - b;
  if (rem >= 4u) {
    float bp[8] __attribute__((aligned(32))) = {0};
    float ap[8] __attribute__((aligned(32))) = {0};
    for (unsigned i = 0u; i < rem; i++) {
      bp[i] = beta_raw[b + i];
      ap[i] = alpha_raw[b + i];
    }
    __m256 vb = _mm256_load_ps(bp);
    __m256 va = _mm256_load_ps(ap);
    __m256 pos = _mm256_cmp_ps(vb, zero, _CMP_GE_OQ);
    __m256 neg_b = _mm256_xor_ps(vb, sign_bit);
    __m256 eb = dn_exp_exact_avx2(_mm256_blendv_ps(vb, neg_b, pos));
    __m256 sig = _mm256_div_ps(_mm256_blendv_ps(eb, one, pos),
                               _mm256_add_ps(one, eb));
    __m256 vx = _mm256_add_ps(va, vdt);
    __m256 gt20 = _mm256_cmp_ps(vx, c20, _CMP_GT_OQ);
    __m256 ltm20 = _mm256_cmp_ps(vx, cm20, _CMP_LT_OQ);
    __m256 ex = dn_exp_exact_avx2(vx);
    __m256 sp = dn_log_exact_avx2(_mm256_add_ps(one, ex));
    sp = _mm256_blendv_ps(sp, ex, ltm20);
    sp = _mm256_blendv_ps(sp, vx, gt20);
    __m256 gexp = dn_exp_exact_avx2(_mm256_mul_ps(sp, vsa));
    _mm256_store_ps(bt, sig);
    _mm256_store_ps(gt, gexp);
    for (unsigned i = 0u; i < rem; i++) {
      dn_beta_batch[b + i][h] = bt[i];
      dn_gexp_batch[b + i][h] = gt[i];
    }
    return;
  }
  for (; b < batch_n; b++) {
    dn_beta_batch[b][h] = sigmoid_f(beta_raw[b]);
    dn_gexp_batch[b][h] =
        exponential(softplus_f(alpha_raw[b] + dt_bias_h) * ssm_a_h);
  }
}
#endif

static inline void conv1d_silu_batch_128_local(
    const float *cw, const float *s0_in, const float *s1_in, const float *s2_in,
    float *s0_out, float *s1_out, float *s2_out, float *s0_cm, float *s1_cm,
    float *s2_cm, unsigned ch_start, const float (*src_raw)[QWEN_SSM_STATE],
    float (*dst_conv)[QWEN_SSM_STATE], unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    conv1d_silu_batch_128_local_avx512(cw, s0_in, s1_in, s2_in, s0_out, s1_out,
                                       s2_out, s0_cm, s1_cm, s2_cm, ch_start,
                                       src_raw, dst_conv, batch_n);
    return;
  }
  if (use_avx2 && use_fma) {
    conv1d_silu_batch_128_local_avx2(cw, s0_in, s1_in, s2_in, s0_out, s1_out,
                                     s2_out, s0_cm, s1_cm, s2_cm, ch_start,
                                     src_raw, dst_conv, batch_n);
    return;
  }
#endif
  for (unsigned off = 0u; off < QWEN_SSM_STATE; off++) {
    unsigned ch = ch_start + off;
    float c0 = cw[ch * 4u + 0u];
    float c1 = cw[ch * 4u + 1u];
    float c2 = cw[ch * 4u + 2u];
    float c3 = cw[ch * 4u + 3u];
    float s0 = s0_in[ch], s1 = s1_in[ch], s2 = s2_in[ch];
    for (unsigned b = 0u; b < batch_n; b++) {
      float cur = src_raw[b][off];
      float sum = s0 * c0 + s1 * c1 + s2 * c2 + cur * c3;
      s0 = s1;
      s1 = s2;
      s2 = cur;
      dst_conv[b][off] = silu_f(sum);
      if (s0_cm && b == 0u) {
        s0_cm[ch] = s0;
        s1_cm[ch] = s1;
        s2_cm[ch] = s2;
      }
    }
    if (s0_out) {
      s0_out[ch] = s0;
      s1_out[ch] = s1;
      s2_out[ch] = s2;
    }
  }
}

static inline void dn_beta_gexp_batch(const float *beta_raw,
                                      const float *alpha_raw, float dt_bias_h,
                                      float ssm_a_h, unsigned h,
                                      unsigned batch_n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && batch_n >= 4u) {
    dn_beta_gexp_batch_avx512(beta_raw, alpha_raw, dt_bias_h, ssm_a_h, h,
                              batch_n);
    return;
  }
  if (use_avx2 && batch_n >= 4u) {
    dn_beta_gexp_batch_avx2(beta_raw, alpha_raw, dt_bias_h, ssm_a_h, h,
                            batch_n);
    return;
  }
#endif
  for (unsigned b = 0u; b < batch_n; b++) {
    dn_beta_batch[b][h] = sigmoid_f(beta_raw[b]);
    dn_gexp_batch[b][h] =
        exponential(softplus_f(alpha_raw[b] + dt_bias_h) * ssm_a_h);
  }
}

// Fused 16-K-head-pair batched DeltaNet worker with atomic work-stealing over
// the 16 K-heads, kh-fused QKV/Z/beta/alpha projections (eliminating 24 SMP
// barriers/verify and cross-core L3 traffic), zero-qkv_conv-roundtrip conv1d,
// and A7 zero-copy checkpoint restore support.
static const float *lp_dt_bias;
static const float *lp_ssm_a;
static unsigned mfb_cp_rel;
static int mfb_cp_save_slot0;
static unsigned mfb_cp_save_ram_slot;

static void save_conv_row_4slices(float *dst, const float *s_q,
                                  const float *s_k, const float *s_v0,
                                  const float *s_v1, unsigned q_off,
                                  unsigned k_off, unsigned v0_off,
                                  unsigned v1_off) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    save_conv_row_4slices_nt_avx512(dst, s_q, s_k, s_v0, s_v1, q_off, k_off,
                                    v0_off, v1_off);
    return;
  }
  if (use_avx2) {
    save_conv_row_4slices_nt_avx2(dst, s_q, s_k, s_v0, s_v1, q_off, k_off,
                                  v0_off, v1_off);
    return;
  }
#endif
  const size_t sbytes = QWEN_SSM_STATE * sizeof(float);
  copy_bytes_single(dst + q_off, s_q, sbytes);
  copy_bytes_single(dst + k_off, s_k, sbytes);
  copy_bytes_single(dst + v0_off, s_v0, sbytes);
  copy_bytes_single(dst + v1_off, s_v1, sbytes);
}

// Single-row ssm_beta/ssm_alpha batched projection: reads flat act_q8_0_batch
// when use_flat_q8_0 is set so fused prepare_q8_0_batch_slice writes to
// act_q8_0_t_* never alias or race with concurrent kh work-stealing.
static inline void qwen_ba_1row_batch(Tensor t, unsigned row, float *out,
                                      unsigned batch_n, int use_flat_q8_0) {
#if AIAH_ENABLE_Q8_0
  if (use_flat_q8_0 && t.type == GGML_TYPE_Q8_0) {
    size_t row_bytes = tensor_row_bytes(t.width, t.type);
    const uint8_t *p = weights_base + t.offset + (size_t)row * row_bytes;
    unsigned b = 0u;
    for (; b + 3u < batch_n; b += 4u) {
      float o0, o1, o2, o3;
      dot_q8_0_4tok(p, t.width, b, &o0, &o1, &o2, &o3);
      out[b + 0u] = o0;
      out[b + 1u] = o1;
      out[b + 2u] = o2;
      out[b + 3u] = o3;
    }
    for (; b < batch_n; b++)
      out[b] = dot_q8_0_at(p, t.width, b);
    return;
  }
#else
  (void)use_flat_q8_0;
#endif
  matvec_batch_range_direct(t, row, row + 1u, out, row, 1u, batch_n);
}

__attribute__((noinline)) static void deltanet_batch_fused_worker(unsigned tid) {
  const QwenLayer *l = dn_cur_layer;
  unsigned lin = dn_cur_lin_idx;
  unsigned batch_n = dn_cur_batch_n;
  const float *cw = conv_cw;
  const float *s0_in = conv_cs_src;
  const float *s1_in = conv_cs_src + QWEN_SSM_CONV_DIM;
  const float *s2_in = conv_cs_src + QWEN_SSM_CONV_DIM * 2u;
  float *s0_out = conv_cs_dst;
  float *s1_out = s0_out ? (s0_out + QWEN_SSM_CONV_DIM) : (float *)0;
  float *s2_out = s0_out ? (s0_out + QWEN_SSM_CONV_DIM * 2u) : (float *)0;
  float *s0_cm = conv_cs_commit;
  float *s1_cm = s0_cm ? (s0_cm + QWEN_SSM_CONV_DIM) : (float *)0;
  float *s2_cm = s0_cm ? (s0_cm + QWEN_SSM_CONV_DIM * 2u) : (float *)0;
  const float *dt_bias = lp_dt_bias;
  const float *ssm_a = lp_ssm_a;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  int prep_q8_0 = dn_cur_prep_q8_0;
  int ba_flat_q8_0 = dn_cur_ba_flat_q8_0;
  int spec_rec = qwen_spec_record && batch_n > 1u;
  unsigned cp_rel = (!spec_rec && mfb_cp_rel > 0u && mfb_cp_rel < batch_n)
                        ? mfb_cp_rel
                        : 0u;
  // Zero-spec-state lazy/fused replay:
  // When spec_rec == 1, replay any pending pend_k steps from prev_bank into
  // dn_conv_live / dn_state_live in-register, save ALL 0..batch_n-1 tokens to
  // cur_bank via NT stores (k+v compact), and emit zero dn_spec_state stores.
  unsigned pend_k = spec_rec ? dn_pending_replay_steps : 0u;
  unsigned prev_bank = dn_pending_replay_bank;
  unsigned cur_bank = dn_spec_cur_bank;
  unsigned save_n = 0u;
  float *cur_raw_layer = (float *)0;
  float *cur_conv_layer = (float *)0;
  const float *prev_raw_layer = (const float *)0;
  const float *prev_conv_layer = (const float *)0;
  if (spec_rec) {
    save_n = batch_n;
    if (save_n > QWEN_SPEC_SAVE_SLOTS)
      save_n = QWEN_SPEC_SAVE_SLOTS;
    cur_raw_layer =
        spec_qkv_raw_bank[cur_bank] +
        (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SSM_CONV_DIM;
    cur_conv_layer =
        spec_qkv_conv_bank[cur_bank] +
        (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SPEC_CONV_DIM;
    if (pend_k > 0u) {
      prev_raw_layer =
          spec_qkv_raw_bank[prev_bank] +
          (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SSM_CONV_DIM;
      prev_conv_layer =
          spec_qkv_conv_bank[prev_bank] +
          (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SPEC_CONV_DIM;
    }
  }
  size_t layer_off =
      (size_t)lin * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;
  size_t conv_layer_off =
      (size_t)lin * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
  const float *layer_src =
      (dn_restore_state_src ? dn_restore_state_src : dn_state_live) + layer_off;
  float *layer_dst = dn_state_live + layer_off;
  float *cp0_state_layer =
      (cp_rel && mfb_cp_save_slot0)
          ? ((float *)dn_checkpoint_ptr + layer_off)
          : (float *)0;
  float *cp0_conv_layer =
      (cp_rel && mfb_cp_save_slot0)
          ? ((float *)(dn_checkpoint_ptr + QWEN_DN_STATE_BYTES) + conv_layer_off)
          : (float *)0;
  float *cp1_state_layer =
      (cp_rel && mfb_cp_save_ram_slot > 0u && qwen_ram_cache_ready)
          ? ((float *)ram_slot_dn[mfb_cp_save_ram_slot - 1u] + layer_off)
          : (float *)0;
  float *cp1_conv_layer =
      (cp_rel && mfb_cp_save_ram_slot > 0u && qwen_ram_cache_ready)
          ? ((float *)(ram_slot_dn[mfb_cp_save_ram_slot - 1u] +
                       QWEN_DN_STATE_BYTES) +
             conv_layer_off)
          : (float *)0;

  float (*raw_q)[QWEN_SSM_STATE] = qwen_scratch_a.dn_raw_tid[tid][0];
  float (*raw_k)[QWEN_SSM_STATE] = qwen_scratch_a.dn_raw_tid[tid][1];
  float (*raw_v0)[QWEN_SSM_STATE] = qwen_scratch_a.dn_raw_tid[tid][2];
  float (*raw_v1)[QWEN_SSM_STATE] = qwen_scratch_a.dn_raw_tid[tid][3];
  float (*z_loc)[AIAH_PREFILL_BATCH][QWEN_SSM_STATE] =
      qwen_scratch_c.dn_tid.z[tid];
  float (*q_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][0];
  float (*k_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][1];
  float (*v0_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][2];
  float (*v1_pack)[QWEN_SSM_STATE] = qwen_scratch_c.dn_tid.v1[tid];
#ifndef AIAH_HOST_TEST
  float (*out_pack)[QWEN_SSM_STATE] = dn_out_pack[tid];
#endif

  for (;;) {
    unsigned kh = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (kh >= QWEN_SSM_K_HEADS)
      break;
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    unsigned q_off = kh * QWEN_SSM_STATE;
    unsigned k_off = QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
    unsigned v0_off = QWEN_SSM_KEY_DIM * 2u + h0 * QWEN_SSM_STATE;
    unsigned v1_off = QWEN_SSM_KEY_DIM * 2u + h1 * QWEN_SSM_STATE;

    // F4 kh-fused projections: compute q/k/v0/v1/z0/z1/beta/alpha for this
    // K-head directly into tid-local contiguous L1d/L2 buffers (zero barrier
    // between matvec & DeltaNet, zero cross-core L3 bounce).
    float beta_raw_loc[2][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
    float alpha_raw_loc[2][AIAH_PREFILL_BATCH] __attribute__((aligned(64)));
    matvec_batch_range_direct(l->attn_qkv, q_off, q_off + QWEN_SSM_STATE,
                              &raw_q[0][0], q_off, QWEN_SSM_STATE, batch_n);
    matvec_batch_range_direct(l->attn_qkv, k_off, k_off + QWEN_SSM_STATE,
                              &raw_k[0][0], k_off, QWEN_SSM_STATE, batch_n);
    matvec_batch_range_direct(l->attn_qkv, v0_off, v0_off + QWEN_SSM_STATE,
                              &raw_v0[0][0], v0_off, QWEN_SSM_STATE, batch_n);
    matvec_batch_range_direct(l->attn_qkv, v1_off, v1_off + QWEN_SSM_STATE,
                              &raw_v1[0][0], v1_off, QWEN_SSM_STATE, batch_n);
    matvec_batch_range_direct(l->attn_gate, h0 * QWEN_SSM_STATE,
                              (h0 + 1u) * QWEN_SSM_STATE, &z_loc[0][0][0],
                              h0 * QWEN_SSM_STATE, QWEN_SSM_STATE, batch_n);
    matvec_batch_range_direct(l->attn_gate, h1 * QWEN_SSM_STATE,
                              (h1 + 1u) * QWEN_SSM_STATE, &z_loc[1][0][0],
                              h1 * QWEN_SSM_STATE, QWEN_SSM_STATE, batch_n);
    qwen_ba_1row_batch(l->ssm_beta, h0, beta_raw_loc[0], batch_n, ba_flat_q8_0);
    qwen_ba_1row_batch(l->ssm_beta, h1, beta_raw_loc[1], batch_n, ba_flat_q8_0);
    qwen_ba_1row_batch(l->ssm_alpha, h0, alpha_raw_loc[0], batch_n,
                       ba_flat_q8_0);
    qwen_ba_1row_batch(l->ssm_alpha, h1, alpha_raw_loc[1], batch_n,
                       ba_flat_q8_0);

    // Step A (spec verify with pending replay): advance dn_conv_live in-place
    // for this K-head's 4 disjoint slices from prev_bank before conv1d reads it.
    if (spec_rec && pend_k > 0u) {
      float *cs0 = dn_conv_live + conv_layer_off;
      float *cs1 = cs0 + QWEN_SSM_CONV_DIM;
      float *cs2 = cs0 + QWEN_SSM_CONV_DIM * 2u;
      const size_t sb = QWEN_SSM_STATE * sizeof(float);
      const unsigned offs[4] = {q_off, k_off, v0_off, v1_off};
      if (pend_k == 1u) {
        for (unsigned si = 0u; si < 4u; si++) {
          unsigned o = offs[si];
          copy_bytes_single(cs0 + o, cs1 + o, sb);
          copy_bytes_single(cs1 + o, cs2 + o, sb);
          copy_bytes_single(cs2 + o, prev_raw_layer + o, sb);
        }
      } else if (pend_k == 2u) {
        for (unsigned si = 0u; si < 4u; si++) {
          unsigned o = offs[si];
          copy_bytes_single(cs0 + o, cs2 + o, sb);
          copy_bytes_single(cs1 + o, prev_raw_layer + o, sb);
          copy_bytes_single(cs2 + o, prev_raw_layer + QWEN_SSM_CONV_DIM + o,
                            sb);
        }
      } else {
        const float *r0 =
            prev_raw_layer + (size_t)(pend_k - 3u) * QWEN_SSM_CONV_DIM;
        const float *r1 =
            prev_raw_layer + (size_t)(pend_k - 2u) * QWEN_SSM_CONV_DIM;
        const float *r2 =
            prev_raw_layer + (size_t)(pend_k - 1u) * QWEN_SSM_CONV_DIM;
        for (unsigned si = 0u; si < 4u; si++) {
          unsigned o = offs[si];
          copy_bytes_single(cs0 + o, r0 + o, sb);
          copy_bytes_single(cs1 + o, r1 + o, sb);
          copy_bytes_single(cs2 + o, r2 + o, sb);
        }
      }
    }

    // For cp_rel < 3, capture pre-batch s1_in/s2_in slices before conv1d
    // updates conv_cs_dst (avoids any aliasing when s0_in == s0_out or cp0).
    float pre_s1[4][QWEN_SSM_STATE] __attribute__((aligned(64)));
    float pre_s2[4][QWEN_SSM_STATE] __attribute__((aligned(64)));
    if (__builtin_expect(cp_rel > 0u && cp_rel < 3u, 0)) {
      const size_t sb = QWEN_SSM_STATE * sizeof(float);
      if (cp_rel == 1u) {
        __builtin_memcpy(pre_s1[0], s1_in + q_off, sb);
        __builtin_memcpy(pre_s1[1], s1_in + k_off, sb);
        __builtin_memcpy(pre_s1[2], s1_in + v0_off, sb);
        __builtin_memcpy(pre_s1[3], s1_in + v1_off, sb);
      }
      __builtin_memcpy(pre_s2[0], s2_in + q_off, sb);
      __builtin_memcpy(pre_s2[1], s2_in + k_off, sb);
      __builtin_memcpy(pre_s2[2], s2_in + v0_off, sb);
      __builtin_memcpy(pre_s2[3], s2_in + v1_off, sb);
    }

    // Write conv1d+SiLU directly into contiguous q_pack/k_pack/v0_pack/v1_pack
    // (eliminates qkv_conv roundtrip and all q/k/v pack memcpys).
    conv1d_silu_batch_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                                s0_cm, s1_cm, s2_cm, q_off, raw_q, q_pack,
                                batch_n);
    conv1d_silu_batch_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                                s0_cm, s1_cm, s2_cm, k_off, raw_k, k_pack,
                                batch_n);
    conv1d_silu_batch_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                                s0_cm, s1_cm, s2_cm, v0_off, raw_v0, v0_pack,
                                batch_n);
    conv1d_silu_batch_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                                s0_cm, s1_cm, s2_cm, v1_off, raw_v1, v1_pack,
                                batch_n);

    if (cp_rel > 0u) {
      float *conv_dsts[2] = {cp0_conv_layer, cp1_conv_layer};
      for (unsigned ci = 0u; ci < 2u; ci++) {
        float *cd = conv_dsts[ci];
        if (!cd)
          continue;
        if (cp_rel >= 3u) {
          save_conv_row_4slices(cd, raw_q[cp_rel - 3u], raw_k[cp_rel - 3u],
                                raw_v0[cp_rel - 3u], raw_v1[cp_rel - 3u], q_off,
                                k_off, v0_off, v1_off);
          save_conv_row_4slices(cd + QWEN_SSM_CONV_DIM, raw_q[cp_rel - 2u],
                                raw_k[cp_rel - 2u], raw_v0[cp_rel - 2u],
                                raw_v1[cp_rel - 2u], q_off, k_off, v0_off,
                                v1_off);
          save_conv_row_4slices(cd + QWEN_SSM_CONV_DIM * 2u, raw_q[cp_rel - 1u],
                                raw_k[cp_rel - 1u], raw_v0[cp_rel - 1u],
                                raw_v1[cp_rel - 1u], q_off, k_off, v0_off,
                                v1_off);
        } else {
          const size_t sb = QWEN_SSM_STATE * sizeof(float);
          const unsigned offs[4] = {q_off, k_off, v0_off, v1_off};
          if (cp_rel == 1u) {
            for (unsigned si = 0u; si < 4u; si++) {
              copy_bytes_single(cd + offs[si], pre_s1[si], sb);
              copy_bytes_single(cd + QWEN_SSM_CONV_DIM + offs[si], pre_s2[si],
                                sb);
            }
            save_conv_row_4slices(cd + QWEN_SSM_CONV_DIM * 2u, raw_q[0],
                                  raw_k[0], raw_v0[0], raw_v1[0], q_off, k_off,
                                  v0_off, v1_off);
          } else {
            for (unsigned si = 0u; si < 4u; si++) {
              copy_bytes_single(cd + offs[si], pre_s2[si], sb);
            }
            save_conv_row_4slices(cd + QWEN_SSM_CONV_DIM, raw_q[0], raw_k[0],
                                  raw_v0[0], raw_v1[0], q_off, k_off, v0_off,
                                  v1_off);
            save_conv_row_4slices(cd + QWEN_SSM_CONV_DIM * 2u, raw_q[1],
                                  raw_k[1], raw_v0[1], raw_v1[1], q_off, k_off,
                                  v0_off, v1_off);
          }
        }
      }
    }

    dn_beta_gexp_batch(beta_raw_loc[0], alpha_raw_loc[0], dt_bias[h0],
                       ssm_a[h0], h0, batch_n);
    dn_beta_gexp_batch(beta_raw_loc[1], alpha_raw_loc[1], dt_bias[h1],
                       ssm_a[h1], h1, batch_n);

    for (unsigned b = 0; b < batch_n; b++) {
      l2_norm_inplace(q_pack[b], QWEN_SSM_STATE, QWEN_RMS_EPS);
      l2_norm_inplace(k_pack[b], QWEN_SSM_STATE, QWEN_RMS_EPS);
      if (spec_rec && b < save_n) {
        float *raw_dst = cur_raw_layer + (size_t)b * QWEN_SSM_CONV_DIM;
        float *conv_dst = cur_conv_layer + (size_t)b * QWEN_SPEC_CONV_DIM;
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          save_spec_qkv_4slices_nt_avx512(raw_dst, raw_q[b], raw_k[b],
                                          raw_v0[b], raw_v1[b], conv_dst,
                                          k_pack[b], v0_pack[b], v1_pack[b],
                                          q_off, k_off, v0_off, v1_off);
        } else if (use_avx2 && use_fma) {
          save_spec_qkv_4slices_nt_avx2(raw_dst, raw_q[b], raw_k[b], raw_v0[b],
                                        raw_v1[b], conv_dst, k_pack[b],
                                        v0_pack[b], v1_pack[b], q_off, k_off,
                                        v0_off, v1_off);
        } else
#endif
        {
          const size_t sbytes = QWEN_SSM_STATE * sizeof(float);
          copy_bytes_single(raw_dst + q_off, raw_q[b], sbytes);
          copy_bytes_single(raw_dst + k_off, raw_k[b], sbytes);
          copy_bytes_single(raw_dst + v0_off, raw_v0[b], sbytes);
          copy_bytes_single(raw_dst + v1_off, raw_v1[b], sbytes);
          copy_bytes_single(conv_dst + (k_off - QWEN_SSM_KEY_DIM), k_pack[b],
                            sbytes);
          copy_bytes_single(conv_dst + (v0_off - QWEN_SSM_KEY_DIM), v0_pack[b],
                            sbytes);
          copy_bytes_single(conv_dst + (v1_off - QWEN_SSM_KEY_DIM), v1_pack[b],
                            sbytes);
        }
        spec_beta_save[cur_bank][lin][b][h0] = dn_beta_batch[b][h0];
        spec_gexp_save[cur_bank][lin][b][h0] = dn_gexp_batch[b][h0];
        spec_beta_save[cur_bank][lin][b][h1] = dn_beta_batch[b][h1];
        spec_gexp_save[cur_bank][lin][b][h1] = dn_gexp_batch[b][h1];
      }
    }

    unsigned hs[2] = {h0, h1};
    if (spec_rec) {
      float (*prev_k_pack)[QWEN_SSM_STATE] =
          dn_qkv_pack[tid][0] + QWEN_SPEC_MAX_BATCH;
      float (*prev_v_pack)[QWEN_SSM_STATE] =
          dn_qkv_pack[tid][1] + QWEN_SPEC_MAX_BATCH;
      if (pend_k > 0u) {
        unsigned k_compact_off = kh * QWEN_SSM_STATE;
        for (unsigned pi = 0u; pi < pend_k; pi++) {
          __builtin_memcpy(prev_k_pack[pi],
                           prev_conv_layer + (size_t)pi * QWEN_SPEC_CONV_DIM +
                               k_compact_off,
                           QWEN_SSM_STATE * sizeof(float));
        }
      }
      for (unsigned p = 0u; p < 2u; p++) {
        unsigned h = hs[p];
        float (*v_pack)[QWEN_SSM_STATE] = (p == 0u) ? v0_pack : v1_pack;
        float prev_g[QWEN_SPEC_SAVE_SLOTS];
        float prev_b[QWEN_SPEC_SAVE_SLOTS];
        if (pend_k > 0u) {
          unsigned v_compact_off = QWEN_SSM_KEY_DIM + h * QWEN_SSM_STATE;
          for (unsigned pi = 0u; pi < pend_k; pi++) {
            __builtin_memcpy(prev_v_pack[pi],
                             prev_conv_layer + (size_t)pi * QWEN_SPEC_CONV_DIM +
                                 v_compact_off,
                             QWEN_SSM_STATE * sizeof(float));
            prev_g[pi] = spec_gexp_save[prev_bank][lin][pi][h];
            prev_b[pi] = spec_beta_save[prev_bank][lin][pi][h];
          }
        }
        float *M_live =
            dn_state_live + layer_off + (size_t)h * QWEN_SSM_STATE * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
        if (use_avx512_vnni) {
          deltanet_step_head_batch_spec_fused_avx512(
              M_live, prev_k_pack, prev_v_pack, prev_g, prev_b, pend_k, q_pack,
              k_pack, v_pack, out_pack, h, batch_n);
          float tmp_head[QWEN_SSM_STATE] __attribute__((aligned(64)));
          for (unsigned b = 0u; b < batch_n; b++) {
            const float *zh = z_loc[p][b];
            float *dst = prep_q8_0
                             ? tmp_head
                             : (qwen_scratch_b.lin.dn_out[b] +
                                h * QWEN_SSM_STATE);
            dn_scale_rms_norm_silu_mul_128_avx512(
                out_pack[b], zh, ssm_norm_w, QWEN_DN_SCALE, QWEN_RMS_EPS, dst);
            if (prep_q8_0) {
              prepare_q8_0_batch_slice(tmp_head, b, h * QWEN_SSM_STATE,
                                       QWEN_SSM_STATE);
            }
          }
        } else if (use_avx2 && use_fma) {
          deltanet_step_head_batch_spec_fused_avx2(
              M_live, prev_k_pack, prev_v_pack, prev_g, prev_b, pend_k, q_pack,
              k_pack, v_pack, out_pack, h, batch_n);
          float tmp_head[QWEN_SSM_STATE] __attribute__((aligned(64)));
          for (unsigned b = 0u; b < batch_n; b++) {
            const float *zh = z_loc[p][b];
            float *dst = prep_q8_0
                             ? tmp_head
                             : (qwen_scratch_b.lin.dn_out[b] +
                                h * QWEN_SSM_STATE);
            dn_scale_rms_norm_silu_mul_128_avx2(
                out_pack[b], zh, ssm_norm_w, QWEN_DN_SCALE, QWEN_RMS_EPS, dst);
            if (prep_q8_0) {
              prepare_q8_0_batch_slice(tmp_head, b, h * QWEN_SSM_STATE,
                                       QWEN_SSM_STATE);
            }
          }
        } else
#endif
        {
          deltanet_step_head_batch_spec_fused_scalar(
              M_live, prev_k_pack, prev_v_pack, prev_g, prev_b, pend_k, q_pack,
              k_pack, v_pack, h, batch_n);
          for (unsigned b = 0u; b < batch_n; b++) {
            float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
            rms_norm(dst, dst, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
            const float *zh = z_loc[p][b];
            for (unsigned j = 0u; j < QWEN_SSM_STATE; j++)
              dst[j] *= silu_f(zh[j]);
            if (prep_q8_0) {
              prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE,
                                       QWEN_SSM_STATE);
            }
          }
        }
      }
    } else {
      for (unsigned b0 = 0u; b0 < batch_n;) {
        unsigned n_tok = batch_n - b0;
        if (n_tok > QWEN_DN_STRIP)
          n_tok = QWEN_DN_STRIP;
        if (cp_rel > 0u && b0 < cp_rel && b0 + n_tok > cp_rel)
          n_tok = cp_rel - b0;
        int snap_cp = (cp_rel > 0u && b0 + n_tok == cp_rel);
        for (unsigned p = 0u; p < 2u; p++) {
          unsigned h = hs[p];
          float (*v_pack)[QWEN_SSM_STATE] = (p == 0u) ? v0_pack : v1_pack;
          size_t head_off = (size_t)h * QWEN_SSM_STATE * QWEN_SSM_STATE;
          const float *M_src = (b0 == 0u ? layer_src : layer_dst) + head_off;
          float *M_dst = layer_dst + head_off;
          float *M_cp0 = (snap_cp && cp0_state_layer)
                             ? (cp0_state_layer + head_off)
                             : (float *)0;
          float *M_cp1 = (snap_cp && cp1_state_layer)
                             ? (cp1_state_layer + head_off)
                             : (float *)0;
#ifndef AIAH_HOST_TEST
          if (use_avx512_vnni) {
            deltanet_step_head_batch_strip_core_avx512(
                M_src, M_dst, M_cp0, M_cp1, 0, q_pack + b0, k_pack + b0,
                v_pack + b0, out_pack, h, b0, n_tok);
            float tmp_head[QWEN_SSM_STATE] __attribute__((aligned(64)));
            for (unsigned k = 0u; k < n_tok; k++) {
              unsigned b = b0 + k;
              const float *zh = z_loc[p][b];
              float *dst = prep_q8_0
                               ? tmp_head
                               : (qwen_scratch_b.lin.dn_out[b] +
                                  h * QWEN_SSM_STATE);
              dn_scale_rms_norm_silu_mul_128_avx512(out_pack[k], zh, ssm_norm_w,
                                                    QWEN_DN_SCALE, QWEN_RMS_EPS,
                                                    dst);
              if (prep_q8_0) {
                prepare_q8_0_batch_slice(tmp_head, b, h * QWEN_SSM_STATE,
                                         QWEN_SSM_STATE);
              }
            }
          } else if (use_avx2 && use_fma) {
            deltanet_step_head_batch_strip_core_avx2(
                M_src, M_dst, M_cp0, M_cp1, 0, q_pack + b0, k_pack + b0,
                v_pack + b0, out_pack, h, b0, n_tok);
            float tmp_head[QWEN_SSM_STATE] __attribute__((aligned(64)));
            for (unsigned k = 0u; k < n_tok; k++) {
              unsigned b = b0 + k;
              const float *zh = z_loc[p][b];
              float *dst = prep_q8_0
                               ? tmp_head
                               : (qwen_scratch_b.lin.dn_out[b] +
                                  h * QWEN_SSM_STATE);
              dn_scale_rms_norm_silu_mul_128_avx2(out_pack[k], zh, ssm_norm_w,
                                                  QWEN_DN_SCALE, QWEN_RMS_EPS,
                                                  dst);
              if (prep_q8_0) {
                prepare_q8_0_batch_slice(tmp_head, b, h * QWEN_SSM_STATE,
                                         QWEN_SSM_STATE);
              }
            }
          } else
#endif
          {
            deltanet_step_head_batch_strip_scalar(M_src, M_dst, M_cp0, M_cp1,
                                                  q_pack + b0, k_pack + b0,
                                                  v_pack + b0, h, b0, n_tok);
            for (unsigned k = 0u; k < n_tok; k++) {
              unsigned b = b0 + k;
              float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
              rms_norm(dst, dst, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
              const float *zh = z_loc[p][b];
              for (unsigned j = 0u; j < QWEN_SSM_STATE; j++)
                dst[j] *= silu_f(zh[j]);
              if (prep_q8_0) {
                prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE,
                                         QWEN_SSM_STATE);
              }
            }
          }
        }
        b0 += n_tok;
      }
    }
  }
#ifndef AIAH_HOST_TEST
  if ((use_avx512_vnni || use_avx2) && (spec_rec || cp_rel > 0u))
    _mm_sfence();
#endif
}

static const unsigned *mfb_tokens;
static unsigned mfb_batch_n;
static unsigned mfb_start_pos;
static int mfb_compute_lm_head;
static int mfb_skip_slot0_lm;
static unsigned mfb_single_lm_slot;

// Persistent single-epoch batched forward worker: executes parallel embedding
// dequant + RoPE sincos precompute + all 32 layers + optional speculative LM
// head inside ONE run_parallel_tid() call (kh/kvh-fused projections eliminate
// 32 SMP barriers/verify; matvec_batch_add_worker_direct eliminates 64
// tmp_batch residual roundtrips/verify).
static int mfb_stream_active;

static void model_forward_batch_worker(unsigned tid) {
  const unsigned *tokens = mfb_tokens;
  unsigned batch_n = mfb_batch_n;
  unsigned start_pos = mfb_start_pos;
  int compute_lm = mfb_compute_lm_head;
  int stream_active = mfb_stream_active;
  unsigned nw = ap_workers + 1u;
  unsigned sense = 0u;
  unsigned lin_idx = 0u;
  unsigned full_idx = 0u;

  if (__builtin_expect(stream_active, 0)) {
    if (tid == 0u)
      stream_weights_wait(qwen_embd_end_off);
    smp_barrier_reset(&sense);
  }
  for (unsigned b = tid; b < batch_n; b += nw) {
    dequant_qwen_embedding(tokens[b], x_batch[b]);
    unsigned pos_b = start_pos + b;
    for (unsigned d = 0u; d < QWEN_ROPE_HALF; d++) {
      sincos_f((double)pos_b * (double)rope_inv_freq[d], &rope_sin_batch[b][d],
               &rope_cos_batch[b][d]);
    }
  }

  for (unsigned il = 0u; il < QWEN_LAYERS; il++) {
    if (__builtin_expect(stream_active, 0)) {
      if (tid == 0u)
        stream_weights_wait(qwen_layer_end_off[il]);
      smp_barrier_reset(&sense);
    }
    const QwenLayer *l = &qwen_layers[il];
    int is_full = qwen_is_full_layer(il);
    const float *an = tensor_f32(l->attn_norm);
    float norm_tmp[QWEN_HIDDEN] __attribute__((aligned(64)));
    int lin_qkv_q8_0 = !is_full && (l->attn_qkv.type == GGML_TYPE_Q8_0 ||
                                    l->attn_gate.type == GGML_TYPE_Q8_0);
    int full_qkv_q8_0 = is_full && (l->attn_q.type == GGML_TYPE_Q8_0 ||
                                    l->attn_k.type == GGML_TYPE_Q8_0 ||
                                    l->attn_v.type == GGML_TYPE_Q8_0);
    int lin_ba_q8_0 = !is_full && (l->ssm_beta.type == GGML_TYPE_Q8_0 ||
                                   l->ssm_alpha.type == GGML_TYPE_Q8_0);
    for (unsigned b = tid; b < batch_n; b += nw) {
      rms_norm(norm_tmp, x_batch[b], an, QWEN_HIDDEN, QWEN_RMS_EPS);
      prepare_q8_k_batch_slot(norm_tmp, b, QWEN_HIDDEN);
      if (lin_qkv_q8_0 || full_qkv_q8_0) {
        prepare_q8_0_batch_slot(norm_tmp, b, QWEN_HIDDEN);
      } else if (lin_ba_q8_0) {
        prepare_q8_0_into(norm_tmp, act_q8_0_batch[b], act_q8_0_scale_batch[b],
                          act_q8_0_xsum_batch[b], QWEN_HIDDEN);
      }
    }
    if (tid == 0u) {
      if (!is_full) {
        dn_cur_layer = l;
        conv_cw = tensor_f32(l->ssm_conv1d);
        size_t coff =
            (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
        conv_cs_src =
            (dn_restore_conv_src ? dn_restore_conv_src : dn_conv_live) + coff;
        conv_cs_dst = qwen_spec_record ? (float *)0 : (dn_conv_live + coff);
        conv_cs_commit = (float *)0;
        lp_dt_bias = tensor_f32(l->ssm_dt);
        lp_ssm_a = tensor_f32(l->ssm_a);
        dn_cur_lin_idx = lin_idx;
        dn_cur_batch_n = batch_n;
        dn_cur_ssm_norm = tensor_f32(l->ssm_norm);
        dn_cur_prep_q8_0 = (l->ssm_out.type == GGML_TYPE_Q8_0) && !lin_qkv_q8_0;
        dn_cur_ba_flat_q8_0 = lin_ba_q8_0 && !lin_qkv_q8_0;
      } else {
        fa_cur_layer = l;
        fa_cur_fuse_qkv = 1;
        fa_cur_idx = full_idx;
        fa_cur_pos = start_pos;
        fa_cur_batch_n = batch_n;
        fa_cur_qn = tensor_f32(l->attn_q_norm);
        fa_cur_kn = tensor_f32(l->attn_k_norm);
        fa_cur_prep_q8k = qwen_is_q8k_act_type(l->attn_output.type);
      }
    }
    smp_barrier_reset(&sense);

    if (!is_full) {
      deltanet_batch_fused_worker(tid);
      smp_barrier_reset(&sense);
      if (!dn_cur_prep_q8_0) {
        for (unsigned b = tid; b < batch_n; b += nw) {
          if (l->ssm_out.type == GGML_TYPE_Q8_0) {
            prepare_q8_0_batch_slot(qwen_scratch_b.lin.dn_out[b], b,
                                    l->ssm_out.width);
          } else {
            prepare_q8_k_batch_slot(qwen_scratch_b.lin.dn_out[b], b,
                                    l->ssm_out.width);
          }
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_add_worker_direct(tid, l->ssm_out, &x_batch[0][0],
                                     QWEN_HIDDEN, batch_n);
      lin_idx++;
    } else {
      full_attn_heads_worker(tid);
      if (fa_cur_prep_q8k) {
        smp_barrier_reset_swap_q8k_batch(&sense);
      } else {
        smp_barrier_reset(&sense);
        for (unsigned b = tid; b < batch_n; b += nw) {
          prepare_q8_0_batch_slot(qwen_scratch_c.full.attended[b], b,
                                  l->attn_output.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_add_worker_direct(tid, l->attn_output, &x_batch[0][0],
                                     QWEN_HIDDEN, batch_n);
      full_idx++;
    }
    smp_barrier_reset(&sense);

    const float *pn = tensor_f32(l->post_attention_norm);
    for (unsigned b = tid; b < batch_n; b += nw) {
      rms_norm(norm_tmp, x_batch[b], pn, QWEN_HIDDEN, QWEN_RMS_EPS);
      prepare_q8_k_batch_slot(norm_tmp, b, QWEN_HIDDEN);
    }
    smp_barrier_reset(&sense);

    int prep_ffn = qwen_is_q8k_act_type(l->ffn_down.type) &&
                   ((l->ffn_gate.rows & 255u) == 0u);
    matvec_batch_swiglu_worker_direct(tid, l->ffn_gate, l->ffn_up,
                                      &qwen_scratch_a.ffn_gate[0][0], QWEN_FFN,
                                      batch_n, prep_ffn);
    if (prep_ffn) {
      smp_barrier_reset_swap_q8k_batch(&sense);
    } else {
      smp_barrier_reset(&sense);
      for (unsigned b = tid; b < batch_n; b += nw) {
        if (l->ffn_down.type == GGML_TYPE_Q8_0)
          prepare_q8_0_batch_slot(qwen_scratch_a.ffn_gate[b], b, QWEN_FFN);
        else
          prepare_q8_k_batch_slot(qwen_scratch_a.ffn_gate[b], b, QWEN_FFN);
      }
      smp_barrier_reset(&sense);
    }
    matvec_batch_add_worker_direct(tid, l->ffn_down, &x_batch[0][0],
                                   QWEN_HIDDEN, batch_n);
    smp_barrier_reset(&sense);
  }

  if (__builtin_expect(stream_active, 0) &&
      (compute_lm != 0 || qwen_capture_h_f16 != (uint16_t *)0)) {
    if (tid == 0u)
      stream_weights_wait(qwen_lm_head_end_off);
    smp_barrier_reset(&sense);
  }
  if (compute_lm == 2) {
    // A6 fused trailing prompt token LM head: identical to model_forward(..., 1).
    // Uses i8 act_q8_k via track=1 (dot_q6_k_4rows_strided_avx512_vnni / avx2:
    // -16% Ice Lake / -30% Zen 3 vs slot0_u8 with 0-ULP identical arithmetic).
    unsigned target_slot = mfb_single_lm_slot;
    if (target_slot >= batch_n)
      target_slot = batch_n - 1u;
    if (qwen_capture_h_f16) {
      const float *on = tensor_f32(qwen_output_norm);
      float norm_tmp[QWEN_HIDDEN] __attribute__((aligned(64)));
      for (unsigned b = tid; b < batch_n; b += nw) {
        if (b == target_slot)
          continue;
        unsigned pb = start_pos + b;
        if (pb < qwen_capture_h_max) {
          rms_norm(norm_tmp, x_batch[b], on, QWEN_HIDDEN, QWEN_RMS_EPS);
          store_kv_f16(qwen_capture_h_f16 + (size_t)pb * QWEN_HIDDEN, norm_tmp,
                       QWEN_HIDDEN);
        }
      }
    }
    if (tid == 0u) {
      rms_norm(normed_buf, x_batch[target_slot], tensor_f32(qwen_output_norm),
               QWEN_HIDDEN, QWEN_RMS_EPS);
      if (qwen_capture_h_f16 && start_pos + target_slot < qwen_capture_h_max) {
        store_kv_f16(
            qwen_capture_h_f16 + (size_t)(start_pos + target_slot) * QWEN_HIDDEN,
            normed_buf, QWEN_HIDDEN);
      }
      prepare_input_for_type(qwen_embeddings.type, normed_buf,
                             qwen_embeddings.width);
      model_argmax_valid = 0;
      model_argmax_id = 0;
      model_argmax_val = -1e30f;
      model_argmax_has_nan = 0;
      model_argmax_margin = 0.0f;
      qwen_argmax_second_val = -1e30f;
      qwen_argmax_count = 0;
      mv_argmax_lock = 0;
    }
    smp_barrier_reset(&sense);
    float *logits_out = model_logits_dst;
    qwen_lm_head_argmax_margin_worker(tid, qwen_embeddings, logits_out);
  } else if (compute_lm == 1) {
    // Piggyback quant_batch_u8_act = 1 on the existing post-norm barrier below:
    // workers quantize directly with lm_u8 (read-only) while tid == 0 sets
    // quant_batch_u8_act = 1 before the barrier; BSP restores qwen_default_u8_act
    // after run_parallel_tid() joins (removes 2 full-SMP barriers per step).
    int lm_u8 = qwen_default_u8_act || qwen_lm_head_u8_toggle;
    if (qwen_lm_head_u8_toggle && tid == 0u)
      quant_batch_u8_act = 1;
    const float *on = tensor_f32(qwen_output_norm);
    int skip0 = mfb_skip_slot0_lm;
    uint64_t forced_skip = mv_lm_forced_skip_mask;
    float norm_tmp[QWEN_HIDDEN] __attribute__((aligned(64)));
    for (unsigned b = tid; b < batch_n; b += nw) {
      int need_cap =
          (qwen_capture_h_f16 != (uint16_t *)0 && start_pos + b < qwen_capture_h_max);
      int need_lm = (!skip0 || b > 0u) &&
                    (((forced_skip >> (skip0 ? (b - 1u) : b)) & 1ull) == 0ull);
      if (!need_lm && !need_cap)
        continue;
      rms_norm(norm_tmp, x_batch[b], on, QWEN_HIDDEN, QWEN_RMS_EPS);
      if (need_cap) {
        store_kv_f16(
            qwen_capture_h_f16 + (size_t)(start_pos + b) * QWEN_HIDDEN,
            norm_tmp, QWEN_HIDDEN);
      }
      if (!need_lm)
        continue;
      unsigned lm_b = skip0 ? (b - 1u) : b;
      if (qwen_embeddings.type == GGML_TYPE_Q8_0) {
        prepare_q8_0_batch_slot(norm_tmp, lm_b, QWEN_HIDDEN);
        if (lm_b == 0u) {
          prepare_q8_0(norm_tmp, QWEN_HIDDEN);
          mv_lm_slot0_has_i8 = 0;
        }
      } else {
        prepare_q8_k_batch_slot_mode(norm_tmp, lm_b, QWEN_HIDDEN, lm_u8);
        if (lm_b == 0u) {
          prepare_q8_k(norm_tmp, QWEN_HIDDEN);
          mv_lm_slot0_has_i8 = 1;
        }
      }
    }
    smp_barrier_reset(&sense);
    matvec_batch_lm_head_prep_draft(tid);
    smp_barrier_reset(&sense);
    matvec_batch_lm_head_worker(tid);
  } else if (qwen_capture_h_f16) {
    const float *on = tensor_f32(qwen_output_norm);
    float norm_tmp[QWEN_HIDDEN] __attribute__((aligned(64)));
    for (unsigned b = tid; b < batch_n; b += nw) {
      unsigned pb = start_pos + b;
      if (pb < qwen_capture_h_max) {
        rms_norm(norm_tmp, x_batch[b], on, QWEN_HIDDEN, QWEN_RMS_EPS);
        store_kv_f16(qwen_capture_h_f16 + (size_t)pb * QWEN_HIDDEN, norm_tmp,
                     QWEN_HIDDEN);
      }
    }
  }
}

static inline void mfb_run_parallel(void) {
  mfb_stream_active = stream_weights_is_active();
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(model_forward_batch_worker);
}

AIAH_API void model_forward_batch(const unsigned *tokens, unsigned batch_n,
                                  unsigned start_pos) {
  if (dn_pending_replay_steps)
    model_dn_flush_pending();
  mfb_cp_rel = 0u;
  mfb_cp_save_slot0 = 0;
  mfb_cp_save_ram_slot = 0u;
  mfb_tokens = tokens;
  mfb_batch_n = batch_n;
  mfb_start_pos = start_pos;
  mfb_compute_lm_head = 0;
  mfb_run_parallel();
  dn_restore_state_src = (const float *)0;
  dn_restore_conv_src = (const float *)0;
}

AIAH_API void model_forward_batch_last_logits_cp(const unsigned *tokens,
                                                 unsigned batch_n,
                                                 unsigned start_pos,
                                                 unsigned cp_rel,
                                                 int save_slot0,
                                                 unsigned save_ram_slot) {
  if (dn_pending_replay_steps)
    model_dn_flush_pending();
  mfb_cp_rel = cp_rel;
  mfb_cp_save_slot0 = save_slot0;
  mfb_cp_save_ram_slot = save_ram_slot;
  mfb_tokens = tokens;
  mfb_batch_n = batch_n;
  mfb_start_pos = start_pos;
  mfb_single_lm_slot = batch_n - 1u;
  mfb_compute_lm_head = 2;
  mfb_run_parallel();
  if (model_argmax_valid)
    mv_lm_record_recent(model_argmax_id);
  mfb_cp_rel = 0u;
  mfb_cp_save_slot0 = 0;
  mfb_cp_save_ram_slot = 0u;
  dn_restore_state_src = (const float *)0;
  dn_restore_conv_src = (const float *)0;
}

AIAH_API void model_forward_batch_last_logits(const unsigned *tokens,
                                              unsigned batch_n,
                                              unsigned start_pos) {
  model_forward_batch_last_logits_cp(tokens, batch_n, start_pos, 0u, 0, 0u);
}

// ---------------------------------------------------------------------------
// Lossless speculative verify + zero-spec-state lazy/fused DeltaNet replay
// ---------------------------------------------------------------------------
static unsigned dn_replay_steps;
static unsigned dn_replay_bank;

static void deltanet_replay_head_scalar(float *M, const float *kh_p,
                                        const float *vh, float g_exp,
                                        float beta) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j++) {
    float *row = M + (size_t)j * QWEN_SSM_STATE;
    float pred = 0.0f;
    for (unsigned i = 0; i < QWEN_SSM_STATE; i++) {
      float s = row[i] * g_exp;
      row[i] = s;
      pred += s * kh_p[i];
    }
    float delta_j = (vh[j] - pred) * beta;
    for (unsigned i = 0; i < QWEN_SSM_STATE; i++)
      row[i] = row[i] + delta_j * kh_p[i];
  }
}

#ifndef AIAH_HOST_TEST
// 2-row simultaneous (j, j+1) zero-spill AVX2 DeltaNet replay:
// Pairs rows (j, j+1) sharing kh_p and vg loads (<= 12/16 YMMs -> 0 spills),
// prefetches rows j+2/j+3 ahead with write intent, and matches the exact
// 4-accumulator (p0+p1)+(p2+p3) reduction order of strip_avx2 (0-ULP exact).
__attribute__((noinline, target("avx2,fma"))) static void
deltanet_replay_head_batch_avx2(float *M, const float *layer_conv,
                                unsigned bank, unsigned lin, unsigned h,
                                unsigned kh, unsigned steps) {
  for (unsigned j = 0; j < QWEN_SSM_STATE; j += 2u) {
    float *row0 = M + (size_t)j * QWEN_SSM_STATE;
    float *row1 = row0 + QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf0 = M + (size_t)(j + 2u) * QWEN_SSM_STATE;
      const float *pf1 = pf0 + QWEN_SSM_STATE;
      __builtin_prefetch(pf0 + 0, 1, 2);
      __builtin_prefetch(pf0 + 32, 1, 2);
      __builtin_prefetch(pf0 + 64, 1, 2);
      __builtin_prefetch(pf0 + 96, 1, 2);
      __builtin_prefetch(pf1 + 0, 1, 2);
      __builtin_prefetch(pf1 + 32, 1, 2);
      __builtin_prefetch(pf1 + 64, 1, 2);
      __builtin_prefetch(pf1 + 96, 1, 2);
    }
    float rbuf0[QWEN_SSM_STATE] __attribute__((aligned(32)));
    float rbuf1[QWEN_SSM_STATE] __attribute__((aligned(32)));
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
      _mm256_store_ps(rbuf0 + i + 0u, _mm256_loadu_ps(row0 + i + 0u));
      _mm256_store_ps(rbuf0 + i + 8u, _mm256_loadu_ps(row0 + i + 8u));
      _mm256_store_ps(rbuf0 + i + 16u, _mm256_loadu_ps(row0 + i + 16u));
      _mm256_store_ps(rbuf0 + i + 24u, _mm256_loadu_ps(row0 + i + 24u));
      _mm256_store_ps(rbuf1 + i + 0u, _mm256_loadu_ps(row1 + i + 0u));
      _mm256_store_ps(rbuf1 + i + 8u, _mm256_loadu_ps(row1 + i + 8u));
      _mm256_store_ps(rbuf1 + i + 16u, _mm256_loadu_ps(row1 + i + 16u));
      _mm256_store_ps(rbuf1 + i + 24u, _mm256_loadu_ps(row1 + i + 24u));
    }
    for (unsigned b = 0u; b < steps; b++) {
      const float *kv_all = layer_conv + (size_t)b * QWEN_SPEC_CONV_DIM;
      const float *kh_p = kv_all + kh * QWEN_SSM_STATE;
      const float *vh = kv_all + QWEN_SSM_KEY_DIM + h * QWEN_SSM_STATE;
      __m256 vg = _mm256_set1_ps(spec_gexp_save[bank][lin][b][h]);
      float pred0, pred1;
      dn_decay_pred_2rows_avx2(rbuf0, rbuf1, kh_p, vg, &pred0, &pred1);
      float beta = spec_beta_save[bank][lin][b][h];
      __m256 vd0 = _mm256_set1_ps((vh[j + 0u] - pred0) * beta);
      __m256 vd1 = _mm256_set1_ps((vh[j + 1u] - pred1) * beta);
#pragma clang loop unroll(disable)
      for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
        __m256 kv = _mm256_loadu_ps(kh_p + i + 0u);
        _mm256_store_ps(
            rbuf0 + i + 0u,
            _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 0u)));
        _mm256_store_ps(
            rbuf1 + i + 0u,
            _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 0u)));

        kv = _mm256_loadu_ps(kh_p + i + 8u);
        _mm256_store_ps(
            rbuf0 + i + 8u,
            _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 8u)));
        _mm256_store_ps(
            rbuf1 + i + 8u,
            _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 8u)));

        kv = _mm256_loadu_ps(kh_p + i + 16u);
        _mm256_store_ps(
            rbuf0 + i + 16u,
            _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 16u)));
        _mm256_store_ps(
            rbuf1 + i + 16u,
            _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 16u)));

        kv = _mm256_loadu_ps(kh_p + i + 24u);
        _mm256_store_ps(
            rbuf0 + i + 24u,
            _mm256_fmadd_ps(vd0, kv, _mm256_load_ps(rbuf0 + i + 24u)));
        _mm256_store_ps(
            rbuf1 + i + 24u,
            _mm256_fmadd_ps(vd1, kv, _mm256_load_ps(rbuf1 + i + 24u)));
      }
    }
#pragma clang loop unroll(disable)
    for (unsigned i = 0; i < QWEN_SSM_STATE; i += 32u) {
      _mm256_storeu_ps(row0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
      _mm256_storeu_ps(row0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
      _mm256_storeu_ps(row0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
      _mm256_storeu_ps(row0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
      _mm256_storeu_ps(row1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
      _mm256_storeu_ps(row1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
      _mm256_storeu_ps(row1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
      _mm256_storeu_ps(row1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
    }
  }
}
#endif

static void deltanet_replay_all_worker(unsigned tid) {
  unsigned steps = dn_replay_steps;
  unsigned bank = dn_replay_bank;
  unsigned nw = ap_workers + 1u;
  // Advance dn_conv_live ring buffer by `steps` (1..batch_n) from bank's raw QKV.
  for (unsigned lin = tid; lin < QWEN_LIN_LAYERS; lin += nw) {
    float *cs =
        dn_conv_live + (size_t)lin * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
    float *cs0 = cs;
    float *cs1 = cs + QWEN_SSM_CONV_DIM;
    float *cs2 = cs + QWEN_SSM_CONV_DIM * 2u;
    const float *raw_base =
        spec_qkv_raw_bank[bank] +
        (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SSM_CONV_DIM;
    const size_t row_bytes = QWEN_SSM_CONV_DIM * sizeof(float);
    if (steps == 1u) {
      copy_bytes_single(cs0, cs1, row_bytes);
      copy_bytes_single(cs1, cs2, row_bytes);
      copy_bytes_single(cs2, raw_base, row_bytes);
    } else if (steps == 2u) {
      copy_bytes_single(cs0, cs2, row_bytes);
      copy_bytes_single(cs1, raw_base, row_bytes);
      copy_bytes_single(cs2, raw_base + QWEN_SSM_CONV_DIM, row_bytes);
    } else {
      copy_bytes_single(
          cs0, raw_base + (size_t)(steps - 3u) * QWEN_SSM_CONV_DIM, row_bytes);
      copy_bytes_single(
          cs1, raw_base + (size_t)(steps - 2u) * QWEN_SSM_CONV_DIM, row_bytes);
      copy_bytes_single(
          cs2, raw_base + (size_t)(steps - 1u) * QWEN_SSM_CONV_DIM, row_bytes);
    }
  }
  // Replay paired V-heads (h0 = kh, h1 = kh + 16) sharing k_h across all
  // 24 * 16 = 384 K-head pairs from bank's compact (k + v) buffer.
  unsigned total_pairs = QWEN_LIN_LAYERS * QWEN_SSM_K_HEADS;
  for (unsigned idx = tid; idx < total_pairs; idx += nw) {
    unsigned lin = idx >> 4;
    unsigned kh = idx & (QWEN_SSM_K_HEADS - 1u);
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    float *layer_state = dn_state_live + (size_t)lin * QWEN_SSM_V_HEADS *
                                             QWEN_SSM_STATE * QWEN_SSM_STATE;
    const float *layer_conv =
        spec_qkv_conv_bank[bank] +
        (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SPEC_CONV_DIM;
    float *M0 = layer_state + (size_t)h0 * QWEN_SSM_STATE * QWEN_SSM_STATE;
    float *M1 = layer_state + (size_t)h1 * QWEN_SSM_STATE * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      deltanet_replay_head_pair_avx512(M0, M1, layer_conv, bank, lin, h0, h1,
                                       kh, steps);
      continue;
    }
    if (use_avx2 && use_fma) {
      deltanet_replay_head_batch_avx2(M0, layer_conv, bank, lin, h0, kh, steps);
      deltanet_replay_head_batch_avx2(M1, layer_conv, bank, lin, h1, kh, steps);
      continue;
    }
#endif
    for (unsigned b = 0u; b < steps; b++) {
      const float *kv_all = layer_conv + (size_t)b * QWEN_SPEC_CONV_DIM;
      const float *k_all = kv_all;
      const float *v_all = kv_all + QWEN_SSM_KEY_DIM;
      deltanet_replay_head_scalar(M0, k_all + kh * QWEN_SSM_STATE,
                                  v_all + h0 * QWEN_SSM_STATE,
                                  spec_gexp_save[bank][lin][b][h0],
                                  spec_beta_save[bank][lin][b][h0]);
      deltanet_replay_head_scalar(M1, k_all + kh * QWEN_SSM_STATE,
                                  v_all + h1 * QWEN_SSM_STATE,
                                  spec_gexp_save[bank][lin][b][h1],
                                  spec_beta_save[bank][lin][b][h1]);
    }
  }
}

AIAH_API void model_dn_flush_pending(void) {
  if (!dn_pending_replay_steps)
    return;
  if (dn_pending_replay_steps > QWEN_SPEC_SAVE_SLOTS)
    fail();
  dn_replay_steps = dn_pending_replay_steps;
  dn_replay_bank = dn_pending_replay_bank;
  run_parallel_tid(deltanet_replay_all_worker);
  dn_pending_replay_steps = 0u;
}

// Lazy O(1) rollback/commit: records pending replay of accept_steps (1..batch_n)
// from dn_spec_cur_bank and flips to the opposite bank (0.000 ms, 0 B DRAM,
// 0 SMP epochs). Replayed in-register on the next spec verify, flushed on
// 1-tok/prefill/checkpoint-save, or discarded on checkpoint-restore/reset.
AIAH_API void model_spec_rollback(unsigned accept_steps) {
  if (!accept_steps)
    return;
  if (accept_steps > QWEN_SPEC_SAVE_SLOTS)
    fail();
  dn_pending_replay_bank = dn_spec_cur_bank;
  dn_pending_replay_steps = accept_steps;
  dn_spec_cur_bank ^= 1u;
}

AIAH_API void model_spec_commit_full(void) {
  model_spec_rollback(dn_spec_last_batch_n);
}

AIAH_API void model_forward_batch_spec(const unsigned *tokens, unsigned batch_n,
                                       unsigned start_pos, unsigned *argmax_out,
                                       int *nan_out, float *slot0_logits,
                                       int ignore_eos,
                                       const unsigned *draft_tokens,
                                       unsigned prune_start, unsigned prune_end,
                                       int skip_slot0_lm,
                                       float *slot0_best_val_out) {
  if (batch_n < 2u || batch_n > QWEN_SPEC_MAX_BATCH)
    fail();
  model_argmax_margin = 0.0f;
  // Safety guard: ensure dn_state_live/dn_conv_live are materialized if a
  // checkpoint restore was never followed by a non-spec forward call.
  if (__builtin_expect(dn_restore_state_src != (const float *)0, 0)) {
    copy_checkpoint_bytes(dn_state_live, dn_restore_state_src,
                          QWEN_DN_STATE_BYTES);
    copy_checkpoint_bytes(dn_conv_live, dn_restore_conv_src,
                          QWEN_DN_CONV_BYTES);
    dn_restore_state_src = (const float *)0;
    dn_restore_conv_src = (const float *)0;
  }
  mfb_cp_rel = 0u;
  mfb_cp_save_slot0 = 0;
  mfb_cp_save_ram_slot = 0u;
  qwen_spec_record = 1;
  mfb_tokens = tokens;
  mfb_batch_n = batch_n;
  dn_spec_last_batch_n = batch_n;
  mfb_start_pos = start_pos;
  int skip0 = (skip_slot0_lm && draft_tokens != (const unsigned *)0);
  uint64_t batch_mask = (batch_n >= 64u) ? ~0ull : ((1ull << batch_n) - 1ull);
  uint64_t orig_forced_mask = mv_lm_forced_skip_mask & batch_mask;
  uint64_t effective_forced = orig_forced_mask | (skip0 ? 1ull : 0ull);
  uint64_t unforced_mask = batch_mask & ~effective_forced;
  if (unforced_mask == 0ull) {
    mv_lm_forced_skip_mask = 0ull;
    mv_lm_subset_ids = (const uint32_t *)0;
    mv_lm_subset_count = 0u;
    mfb_skip_slot0_lm = 0;
    mfb_compute_lm_head = 0;
    mfb_run_parallel();
    dn_pending_replay_steps = 0u;
    dn_restore_state_src = (const float *)0;
    dn_restore_conv_src = (const float *)0;
    qwen_spec_record = 0;
    for (unsigned b = 0u; b < batch_n; b++) {
      argmax_out[b] =
          (draft_tokens && b + 1u < batch_n) ? draft_tokens[b] : 0u;
      nan_out[b] = 0;
      mv_lm_slot_margin[b] = 0.0f;
    }
    if (slot0_best_val_out)
      *slot0_best_val_out = 0.0f;
    return;
  }
  if ((unforced_mask & (unforced_mask - 1ull)) == 0ull &&
      mv_lm_subset_count == 0u) {
    unsigned only_slot = (unsigned)__builtin_ctzll(unforced_mask);
    float *saved_logits_dst = model_logits_dst;
    int saved_ignore_eos = model_argmax_ignore_eos;
    model_logits_dst = (only_slot == 0u) ? slot0_logits : (float *)0;
    model_argmax_ignore_eos = ignore_eos;
    mv_lm_forced_skip_mask = 0ull;
    mv_lm_subset_ids = (const uint32_t *)0;
    mv_lm_subset_count = 0u;
    mfb_skip_slot0_lm = 0;
    mfb_single_lm_slot = only_slot;
    mfb_compute_lm_head = 2;
    mfb_run_parallel();
    model_logits_dst = saved_logits_dst;
    model_argmax_ignore_eos = saved_ignore_eos;
    dn_pending_replay_steps = 0u;
    dn_restore_state_src = (const float *)0;
    dn_restore_conv_src = (const float *)0;
    qwen_spec_record = 0;
    for (unsigned b = 0u; b < batch_n; b++) {
      if (b == only_slot)
        continue;
      argmax_out[b] =
          (draft_tokens && b + 1u < batch_n) ? draft_tokens[b] : 0u;
      nan_out[b] = 0;
      mv_lm_slot_margin[b] = 0.0f;
    }
    argmax_out[only_slot] = model_argmax_valid ? model_argmax_id : 0u;
    nan_out[only_slot] = model_argmax_has_nan;
    mv_lm_slot_margin[only_slot] =
        (model_argmax_valid && !model_argmax_has_nan) ? model_argmax_margin
                                                      : 0.0f;
    if (model_argmax_valid)
      mv_lm_record_recent(model_argmax_id);
    if (slot0_best_val_out) {
      *slot0_best_val_out =
          (only_slot == 0u && model_argmax_valid) ? model_argmax_val : 0.0f;
    }
    return;
  }
  unsigned lm_n = skip0 ? (batch_n - 1u) : batch_n;
  mv_tensor = qwen_embeddings;
  mv_lm_batch_n = lm_n;
  mv_lm_ignore_eos = ignore_eos;
  mv_lm_slot0_logits = skip0 ? (float *)0 : slot0_logits;
  mv_lm_slot0_has_i8 = 0;
  mv_lm_active_limit = lm_n;
  mv_lm_multireq_prune_mode = 0;
  mv_lm_slot_prune = 0ull;
  mv_lm_forced_skip_mask = skip0 ? (orig_forced_mask >> 1) : orig_forced_mask;
  if (mv_lm_subset_count > 0u || unforced_mask == 1ull) {
    mv_lm_prune_start = 0u;
    mv_lm_prune_end = 0u;
  } else if (skip0) {
    mv_lm_clear_runner_ups(QWEN_SPEC_MAX_BATCH);
    unsigned ps = prune_start > 0u ? prune_start - 1u : 0u;
    unsigned pe = prune_end > 0u ? prune_end - 1u : 0u;
    if (pe > lm_n - 1u)
      pe = lm_n - 1u;
    if (ps < pe) {
      mv_lm_prune_start = ps;
      mv_lm_prune_end = pe;
      for (unsigned s = 0u; s + 1u < lm_n; s++) {
        mv_lm_draft_tok[s] = draft_tokens[s + 1u];
        mv_lm_draft_valid[s] = 0;
      }
    } else {
      mv_lm_prune_start = 0u;
      mv_lm_prune_end = 0u;
    }
  } else if (draft_tokens && prune_start < prune_end) {
    unsigned pe = prune_end;
    if (pe > batch_n - 1u)
      pe = batch_n - 1u;
    mv_lm_prune_start = prune_start;
    mv_lm_prune_end = pe;
    for (unsigned b = 0; b + 1u < batch_n; b++) {
      mv_lm_draft_tok[b] = draft_tokens[b];
      mv_lm_draft_valid[b] = 0;
    }
  } else {
    mv_lm_prune_start = 0u;
    mv_lm_prune_end = 0u;
  }
  for (unsigned b = 0; b < lm_n; b++) {
    mv_lm_best_id[b] = 0u;
    mv_lm_best_val[b] = -1e30f;
    mv_lm_second_val[b] = -1e30f;
    mv_lm_found[b] = 0;
    mv_lm_nan[b] = 0;
  }
  mv_argmax_lock = 0u;
  mfb_skip_slot0_lm = skip0;
  mfb_compute_lm_head = 1;
  mfb_run_parallel();
  if (qwen_lm_head_u8_toggle)
    quant_batch_u8_act = qwen_default_u8_act;
  mv_lm_forced_skip_mask = 0ull;
  mv_lm_subset_ids = (const uint32_t *)0;
  mv_lm_subset_count = 0u;
  mv_lm_slot0_has_i8 = 0;
  mfb_skip_slot0_lm = 0;
  dn_pending_replay_steps = 0u;
  dn_restore_state_src = (const float *)0;
  dn_restore_conv_src = (const float *)0;
  qwen_spec_record = 0;
  unsigned active_lim =
      __atomic_load_n(&mv_lm_active_limit, __ATOMIC_RELAXED);
  if (active_lim > lm_n)
    active_lim = lm_n;
  if (skip0) {
    argmax_out[0] = draft_tokens[0];
    nan_out[0] = 0;
    mv_lm_slot_margin[0] = 0.0f;
    for (unsigned s = 0u; s < lm_n; s++) {
      if ((orig_forced_mask & (1ull << (s + 1u))) != 0ull) {
        argmax_out[s + 1u] =
            (s + 1u < batch_n - 1u) ? draft_tokens[s + 1u] : 0u;
        nan_out[s + 1u] = 0;
        mv_lm_slot_margin[s + 1u] = 0.0f;
      } else {
        argmax_out[s + 1u] = mv_lm_found[s] ? mv_lm_best_id[s] : 0u;
        nan_out[s + 1u] = mv_lm_nan[s];
        mv_lm_slot_margin[s + 1u] =
            (s < active_lim && mv_lm_found[s] >= 2 && !mv_lm_nan[s] &&
             mv_lm_second_val[s] > -1e29f &&
             mv_lm_best_val[s] > mv_lm_second_val[s])
                ? (mv_lm_best_val[s] - mv_lm_second_val[s])
                : 0.0f;
      }
    }
  } else {
    for (unsigned b = 0; b < batch_n; b++) {
      if ((orig_forced_mask & (1ull << b)) != 0ull) {
        argmax_out[b] =
            (draft_tokens && b + 1u < batch_n) ? draft_tokens[b] : 0u;
        nan_out[b] = 0;
        mv_lm_slot_margin[b] = 0.0f;
      } else {
        argmax_out[b] = mv_lm_found[b] ? mv_lm_best_id[b] : 0u;
        nan_out[b] = mv_lm_nan[b];
        mv_lm_slot_margin[b] =
            (b < active_lim && mv_lm_found[b] >= 2 && !mv_lm_nan[b] &&
             mv_lm_second_val[b] > -1e29f &&
             mv_lm_best_val[b] > mv_lm_second_val[b])
                ? (mv_lm_best_val[b] - mv_lm_second_val[b])
                : 0.0f;
      }
    }
  }
  for (unsigned b = 0; b < active_lim; b++) {
    if (mv_lm_found[b])
      mv_lm_record_recent(mv_lm_best_id[b]);
  }
  if (slot0_best_val_out)
    *slot0_best_val_out =
        (!skip0 && mv_lm_found[0]) ? mv_lm_best_val[0] : 0.0f;
}

// ---------------------------------------------------------------------------
// Round 34B + Wave 2B: Lockstep Multi-Request Continuous & Speculative Batching
// with Shared-Prefix Radix KV (1..4 reqs, up to 32 packed tokens in ONE weight
// pass). Shares ONE model-weight read per layer + LM head while keeping
// per-request DeltaNet recurrent state (with clean speculative rollback) and
// Full-Attn KV (shared Radix prefix 0..shared_prefix_len-1 from active KV bank
// + private suffix shared_prefix_len..pos in RAM slots 1..4) 0-ULP bit-exact.
// ---------------------------------------------------------------------------
static const MultiReqBatchPlan *mr_cur_plan;
static float *mr_cur_logits_out;
static uint32_t *mr_cur_argmax_out;
static uint32_t *mr_cur_nan_mask;
static uint32_t mr_local_argmax[AIAH_MAX_CONCURRENT_REQS];
static uint32_t mr_local_nan[AIAH_MAX_CONCURRENT_REQS];

static const MultiReqSpecPlan *mrs_cur_plan;
static float *mrs_cur_logits_out;
static uint32_t *mrs_cur_argmax_out;
static uint32_t *mrs_cur_nan_mask;
static uint32_t mrs_local_argmax[AIAH_MULTIREQ_MAX_DIRECT_TOTAL];
static uint32_t mrs_local_nan[AIAH_MULTIREQ_MAX_DIRECT_TOTAL];
static MultiReqSpecPlan mrs_last_plan;
static const uint32_t *mrs_commit_counts;
static const MultiReqAutoCommitExt *mrs_auto_commit_cfg;
static uint32_t mrs_auto_accept_counts[AIAH_MAX_CONCURRENT_REQS];
static int mrs_auto_did_commit;
static void deltanet_multireq_spec_commit_worker(unsigned tid);

AIAH_API void model_multireq_reset_slot(unsigned slot_id) {
  if (!qwen_ram_cache_ready || slot_id == 0u ||
      slot_id > QWEN_RAM_CACHE_SLOTS) {
    fail();
  }
  uint8_t *slot_dn = ram_slot_dn[slot_id - 1u];
  zero_checkpoint_bytes(slot_dn, QWEN_DN_STATE_BYTES);
  zero_checkpoint_bytes(slot_dn + QWEN_DN_STATE_BYTES, QWEN_DN_CONV_BYTES);
}

// Copies ONLY the live DeltaNet recurrent + conv1d state into RAM slot
// `slot_id` (1..8) for Shared-Prefix Radix KV fan-out (prefix KV stays shared
// in active kv_keys/kv_vals without duplicating prefix KV bytes).
AIAH_API void model_multireq_snapshot_dn_slot(unsigned slot_id) {
  if (!qwen_ram_cache_ready || slot_id == 0u ||
      slot_id > QWEN_RAM_CACHE_SLOTS) {
    fail();
  }
  if (dn_pending_replay_steps)
    model_dn_flush_pending();
  const void *cur_s = dn_restore_state_src ? (const void *)dn_restore_state_src
                                           : (const void *)dn_state_live;
  const void *cur_c = dn_restore_conv_src ? (const void *)dn_restore_conv_src
                                          : (const void *)dn_conv_live;
  uint8_t *slot_dn = ram_slot_dn[slot_id - 1u];
  if (cur_s != (const void *)slot_dn) {
    copy_checkpoint_bytes(slot_dn, cur_s, QWEN_DN_STATE_BYTES);
    copy_checkpoint_bytes(slot_dn + QWEN_DN_STATE_BYTES, cur_c,
                          QWEN_DN_CONV_BYTES);
  }
}

#ifndef AIAH_HOST_TEST
// 0-ULP bit-exact split Radix KV V-accumulation (AVX-512): reads
// t in [0..prefix_len-1] from v_shared_head and t in [prefix_len..len-1] from
// v_priv_head + (t - prefix_len) * QWEN_HEAD_DIM in identical sequential FMA
// order to accum4_v_gated_f16_avx512.
__attribute__((noinline, target("avx512f,fma,f16c"))) AIAH_API void
accum4_v_gated_split_f16_avx512(
    float *o0, float *o1, float *o2, float *o3, const uint16_t *v_shared_head,
    const uint16_t *v_priv_head, unsigned prefix_len, const float *sc0,
    const float *sc1, const float *sc2, const float *sc3, float inv0,
    float inv1, float inv2, float inv3, const float *g0, const float *g1,
    const float *g2, const float *g3, unsigned len) {
  float acc_buf[4][QWEN_HEAD_DIM] __attribute__((aligned(64)));
  const unsigned tile_c = 64u;
  for (unsigned t0 = 0u; t0 < len; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len)
      t_end = len;
    int is_first = (t0 == 0u);
    unsigned split = t_end < prefix_len ? t_end : prefix_len;
#pragma clang loop unroll(disable)
    for (unsigned blk = 0u; blk < QWEN_HEAD_DIM; blk += 64u) {
      __m512 a00, a01, a02, a03;
      __m512 a10, a11, a12, a13;
      __m512 a20, a21, a22, a23;
      __m512 a30, a31, a32, a33;
      if (is_first) {
        a00 = _mm512_setzero_ps(); a01 = _mm512_setzero_ps();
        a02 = _mm512_setzero_ps(); a03 = _mm512_setzero_ps();
        a10 = _mm512_setzero_ps(); a11 = _mm512_setzero_ps();
        a12 = _mm512_setzero_ps(); a13 = _mm512_setzero_ps();
        a20 = _mm512_setzero_ps(); a21 = _mm512_setzero_ps();
        a22 = _mm512_setzero_ps(); a23 = _mm512_setzero_ps();
        a30 = _mm512_setzero_ps(); a31 = _mm512_setzero_ps();
        a32 = _mm512_setzero_ps(); a33 = _mm512_setzero_ps();
      } else {
        a00 = _mm512_load_ps(acc_buf[0] + blk + 0u);
        a01 = _mm512_load_ps(acc_buf[0] + blk + 16u);
        a02 = _mm512_load_ps(acc_buf[0] + blk + 32u);
        a03 = _mm512_load_ps(acc_buf[0] + blk + 48u);
        a10 = _mm512_load_ps(acc_buf[1] + blk + 0u);
        a11 = _mm512_load_ps(acc_buf[1] + blk + 16u);
        a12 = _mm512_load_ps(acc_buf[1] + blk + 32u);
        a13 = _mm512_load_ps(acc_buf[1] + blk + 48u);
        a20 = _mm512_load_ps(acc_buf[2] + blk + 0u);
        a21 = _mm512_load_ps(acc_buf[2] + blk + 16u);
        a22 = _mm512_load_ps(acc_buf[2] + blk + 32u);
        a23 = _mm512_load_ps(acc_buf[2] + blk + 48u);
        a30 = _mm512_load_ps(acc_buf[3] + blk + 0u);
        a31 = _mm512_load_ps(acc_buf[3] + blk + 16u);
        a32 = _mm512_load_ps(acc_buf[3] + blk + 32u);
        a33 = _mm512_load_ps(acc_buf[3] + blk + 48u);
      }
#define RADIX_V_ACC_STEP_AVX512(vt_, t_)                                       \
  do {                                                                         \
    __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((vt_) + 0)));  \
    __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((vt_) + 16))); \
    __m512 v2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((vt_) + 32))); \
    __m512 v3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((vt_) + 48))); \
    __m512 w0 = _mm512_set1_ps(sc0[(t_)]);                                     \
    a00 = _mm512_fmadd_ps(w0, v0, a00); a01 = _mm512_fmadd_ps(w0, v1, a01);    \
    a02 = _mm512_fmadd_ps(w0, v2, a02); a03 = _mm512_fmadd_ps(w0, v3, a03);    \
    __m512 w1 = _mm512_set1_ps(sc1[(t_)]);                                     \
    a10 = _mm512_fmadd_ps(w1, v0, a10); a11 = _mm512_fmadd_ps(w1, v1, a11);    \
    a12 = _mm512_fmadd_ps(w1, v2, a12); a13 = _mm512_fmadd_ps(w1, v3, a13);    \
    __m512 w2 = _mm512_set1_ps(sc2[(t_)]);                                     \
    a20 = _mm512_fmadd_ps(w2, v0, a20); a21 = _mm512_fmadd_ps(w2, v1, a21);    \
    a22 = _mm512_fmadd_ps(w2, v2, a22); a23 = _mm512_fmadd_ps(w2, v3, a23);    \
    __m512 w3 = _mm512_set1_ps(sc3[(t_)]);                                     \
    a30 = _mm512_fmadd_ps(w3, v0, a30); a31 = _mm512_fmadd_ps(w3, v1, a31);    \
    a32 = _mm512_fmadd_ps(w3, v2, a32); a33 = _mm512_fmadd_ps(w3, v3, a33);    \
  } while (0)
      const uint16_t *vp_s = v_shared_head + blk;
      for (unsigned t = t0; t < split; t++) {
        const uint16_t *vt = vp_s + (size_t)t * QWEN_HEAD_DIM;
        RADIX_V_ACC_STEP_AVX512(vt, t);
      }
      const uint16_t *vp_p = v_priv_head + blk;
      for (unsigned t = (t0 > prefix_len ? t0 : prefix_len); t < t_end; t++) {
        const uint16_t *vt = vp_p + (size_t)(t - prefix_len) * QWEN_HEAD_DIM;
        RADIX_V_ACC_STEP_AVX512(vt, t);
      }
#undef RADIX_V_ACC_STEP_AVX512
      _mm512_store_ps(acc_buf[0] + blk + 0u, a00);
      _mm512_store_ps(acc_buf[0] + blk + 16u, a01);
      _mm512_store_ps(acc_buf[0] + blk + 32u, a02);
      _mm512_store_ps(acc_buf[0] + blk + 48u, a03);
      _mm512_store_ps(acc_buf[1] + blk + 0u, a10);
      _mm512_store_ps(acc_buf[1] + blk + 16u, a11);
      _mm512_store_ps(acc_buf[1] + blk + 32u, a12);
      _mm512_store_ps(acc_buf[1] + blk + 48u, a13);
      _mm512_store_ps(acc_buf[2] + blk + 0u, a20);
      _mm512_store_ps(acc_buf[2] + blk + 16u, a21);
      _mm512_store_ps(acc_buf[2] + blk + 32u, a22);
      _mm512_store_ps(acc_buf[2] + blk + 48u, a23);
      _mm512_store_ps(acc_buf[3] + blk + 0u, a30);
      _mm512_store_ps(acc_buf[3] + blk + 16u, a31);
      _mm512_store_ps(acc_buf[3] + blk + 32u, a32);
      _mm512_store_ps(acc_buf[3] + blk + 48u, a33);
    }
  }
  float *os[4] = {o0, o1, o2, o3};
  const float *gs[4] = {g0, g1, g2, g3};
  float invs[4] = {inv0, inv1, inv2, inv3};
  for (unsigned idx = 0u; idx < 4u; idx++) {
    __m512 vi = _mm512_set1_ps(invs[idx]);
    float *op = os[idx];
    const float *gp = gs[idx];
    const float *ap = acc_buf[idx];
    for (unsigned d = 0u; d < QWEN_HEAD_DIM; d += 16u) {
      _mm512_storeu_ps(
          op + d,
          _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(ap + d), vi),
                        sigmoid_avx512(_mm512_loadu_ps(gp + d))));
    }
  }
}

__attribute__((noinline, target("avx2,fma,f16c"))) AIAH_API void
accum4_v_gated_split_f16_avx2(
    float *o0, float *o1, float *o2, float *o3, const uint16_t *v_shared_head,
    const uint16_t *v_priv_head, unsigned prefix_len, const float *sc0,
    const float *sc1, const float *sc2, const float *sc3, float inv0,
    float inv1, float inv2, float inv3, const float *g0, const float *g1,
    const float *g2, const float *g3, unsigned len) {
  const unsigned tile_c = 32u;
  for (unsigned t0 = 0u; t0 < len; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len)
      t_end = len;
    int is_first = (t0 == 0u);
    unsigned split = t_end < prefix_len ? t_end : prefix_len;
#pragma clang loop unroll(disable)
    for (unsigned blk = 0u; blk < QWEN_HEAD_DIM; blk += 16u) {
      __m256 a00, a01, a10, a11, a20, a21, a30, a31;
      if (is_first) {
        a00 = _mm256_setzero_ps(); a01 = _mm256_setzero_ps();
        a10 = _mm256_setzero_ps(); a11 = _mm256_setzero_ps();
        a20 = _mm256_setzero_ps(); a21 = _mm256_setzero_ps();
        a30 = _mm256_setzero_ps(); a31 = _mm256_setzero_ps();
      } else {
        a00 = _mm256_loadu_ps(o0 + blk + 0u); a01 = _mm256_loadu_ps(o0 + blk + 8u);
        a10 = _mm256_loadu_ps(o1 + blk + 0u); a11 = _mm256_loadu_ps(o1 + blk + 8u);
        a20 = _mm256_loadu_ps(o2 + blk + 0u); a21 = _mm256_loadu_ps(o2 + blk + 8u);
        a30 = _mm256_loadu_ps(o3 + blk + 0u); a31 = _mm256_loadu_ps(o3 + blk + 8u);
      }
#define RADIX_V_ACC_STEP_AVX2(vt_, t_)                                         \
  do {                                                                         \
    __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((vt_) + 0)));\
    __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((vt_) + 8)));\
    __m256 w0 = _mm256_set1_ps(sc0[(t_)]);                                     \
    a00 = _mm256_fmadd_ps(w0, v0, a00); a01 = _mm256_fmadd_ps(w0, v1, a01);    \
    __m256 w1 = _mm256_set1_ps(sc1[(t_)]);                                     \
    a10 = _mm256_fmadd_ps(w1, v0, a10); a11 = _mm256_fmadd_ps(w1, v1, a11);    \
    __m256 w2 = _mm256_set1_ps(sc2[(t_)]);                                     \
    a20 = _mm256_fmadd_ps(w2, v0, a20); a21 = _mm256_fmadd_ps(w2, v1, a21);    \
    __m256 w3 = _mm256_set1_ps(sc3[(t_)]);                                     \
    a30 = _mm256_fmadd_ps(w3, v0, a30); a31 = _mm256_fmadd_ps(w3, v1, a31);    \
  } while (0)
      const uint16_t *vp_s = v_shared_head + blk;
      for (unsigned t = t0; t < split; t++) {
        const uint16_t *vt = vp_s + (size_t)t * QWEN_HEAD_DIM;
        RADIX_V_ACC_STEP_AVX2(vt, t);
      }
      const uint16_t *vp_p = v_priv_head + blk;
      for (unsigned t = (t0 > prefix_len ? t0 : prefix_len); t < t_end; t++) {
        const uint16_t *vt = vp_p + (size_t)(t - prefix_len) * QWEN_HEAD_DIM;
        RADIX_V_ACC_STEP_AVX2(vt, t);
      }
#undef RADIX_V_ACC_STEP_AVX2
      _mm256_storeu_ps(o0 + blk + 0u, a00); _mm256_storeu_ps(o0 + blk + 8u, a01);
      _mm256_storeu_ps(o1 + blk + 0u, a10); _mm256_storeu_ps(o1 + blk + 8u, a11);
      _mm256_storeu_ps(o2 + blk + 0u, a20); _mm256_storeu_ps(o2 + blk + 8u, a21);
      _mm256_storeu_ps(o3 + blk + 0u, a30); _mm256_storeu_ps(o3 + blk + 8u, a31);
    }
  }
  gate_scale_f32_avx2(o0, g0, inv0, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o1, g1, inv1, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o2, g2, inv2, QWEN_HEAD_DIM);
  gate_scale_f32_avx2(o3, g3, inv3, QWEN_HEAD_DIM);
}
#endif

// Shared-Prefix Radix KV causal attention for one token `b` and one KV-head
// `kvh` (4 GQA query heads h0..h0+3). Reads 0..shared_prefix_len-1 from
// k_shared_head/v_shared_head and reads/writes shared_prefix_len..pos_b in
// k_priv_head/v_priv_head at offset (t - shared_prefix_len).
static void full_attn_radix_token_4heads(
    unsigned b, unsigned kvh, unsigned pos_b, unsigned shared_prefix_len,
    const uint16_t *k_shared_head, const uint16_t *v_shared_head,
    uint16_t *k_priv_head, uint16_t *v_priv_head, const float *qn,
    const float *kn, float *const sc_ptrs[4], int prep_q8k) {
  unsigned h0 = kvh * 4u;
  const float *cos_t = rope_cos_batch[b];
  const float *sin_t = rope_sin_batch[b];
  for (unsigned g = 0u; g < 4u; g++) {
    unsigned h = h0 + g;
    const float *src_q = qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u);
    float *dst_q = qwen_scratch_b.full.q[b] + h * QWEN_HEAD_DIM;
    rms_norm(dst_q, src_q, qn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
  }
  apply_partial_rope_heads(qwen_scratch_b.full.q[b] + h0 * QWEN_HEAD_DIM, 4u,
                           cos_t, sin_t);

  float *kh_p = qwen_scratch_c.full.k[b] + kvh * QWEN_HEAD_DIM;
  rms_norm(kh_p, kh_p, kn, QWEN_HEAD_DIM, QWEN_RMS_EPS);
  apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);

  unsigned priv_idx = pos_b - shared_prefix_len;
  store_kv_f16(k_priv_head + (size_t)priv_idx * QWEN_HEAD_DIM, kh_p,
               QWEN_HEAD_DIM);
  store_kv_f16(v_priv_head + (size_t)priv_idx * QWEN_HEAD_DIM,
               qwen_scratch_c.full.v[b] + kvh * QWEN_HEAD_DIM, QWEN_HEAD_DIM);

  unsigned len = pos_b + 1u;
  unsigned prefix_len = shared_prefix_len < len ? shared_prefix_len : len;
  unsigned suffix_len = len - prefix_len;
  float *sc0 = sc_ptrs[0];
  float *sc1 = sc_ptrs[1];
  float *sc2 = sc_ptrs[2];
  float *sc3 = sc_ptrs[3];
  const float *g0 =
      qwen_scratch_a.q_full[b] + (h0 + 0u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
  const float *g1 =
      qwen_scratch_a.q_full[b] + (h0 + 1u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
  const float *g2 =
      qwen_scratch_a.q_full[b] + (h0 + 2u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
  const float *g3 =
      qwen_scratch_a.q_full[b] + (h0 + 3u) * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
  float *o0 = qwen_scratch_c.full.attended[b] + (h0 + 0u) * QWEN_HEAD_DIM;
  float *o1 = qwen_scratch_c.full.attended[b] + (h0 + 1u) * QWEN_HEAD_DIM;
  float *o2 = qwen_scratch_c.full.attended[b] + (h0 + 2u) * QWEN_HEAD_DIM;
  float *o3 = qwen_scratch_c.full.attended[b] + (h0 + 3u) * QWEN_HEAD_DIM;

#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * QWEN_HEAD_DIM;
    const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * QWEN_HEAD_DIM;
    const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * QWEN_HEAD_DIM;
    const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * QWEN_HEAD_DIM;
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    for (unsigned t = 0u; t < prefix_len; t++) {
      float d0, d1, d2, d3;
      dot4_f32_f16_avx512(q0, q1, q2, q3,
                          k_shared_head + (size_t)t * QWEN_HEAD_DIM, &d0, &d1,
                          &d2, &d3);
      float s0 = d0 * QWEN_ATTN_SCALE, s1 = d1 * QWEN_ATTN_SCALE;
      float s2 = d2 * QWEN_ATTN_SCALE, s3 = d3 * QWEN_ATTN_SCALE;
      sc0[t] = s0; sc1[t] = s1; sc2[t] = s2; sc3[t] = s3;
      if (s0 > m0) m0 = s0;
      if (s1 > m1) m1 = s1;
      if (s2 > m2) m2 = s2;
      if (s3 > m3) m3 = s3;
    }
    for (unsigned u = 0u; u < suffix_len; u++) {
      unsigned t = prefix_len + u;
      float d0, d1, d2, d3;
      dot4_f32_f16_avx512(q0, q1, q2, q3,
                          k_priv_head + (size_t)u * QWEN_HEAD_DIM, &d0, &d1,
                          &d2, &d3);
      float s0 = d0 * QWEN_ATTN_SCALE, s1 = d1 * QWEN_ATTN_SCALE;
      float s2 = d2 * QWEN_ATTN_SCALE, s3 = d3 * QWEN_ATTN_SCALE;
      sc0[t] = s0; sc1[t] = s1; sc2[t] = s2; sc3[t] = s3;
      if (s0 > m0) m0 = s0;
      if (s1 > m1) m1 = s1;
      if (s2 > m2) m2 = s2;
      if (s3 > m3) m3 = s3;
    }
    float inv0 = 1.0f / exp_sub_sum_avx512(sc0, len, m0);
    float inv1 = 1.0f / exp_sub_sum_avx512(sc1, len, m1);
    float inv2 = 1.0f / exp_sub_sum_avx512(sc2, len, m2);
    float inv3 = 1.0f / exp_sub_sum_avx512(sc3, len, m3);
    if (prefix_len == 0u) {
      accum4_v_gated_f16_avx512(o0, o1, o2, o3, v_priv_head, sc0, sc1, sc2, sc3,
                                inv0, inv1, inv2, inv3, g0, g1, g2, g3, len);
    } else {
      accum4_v_gated_split_f16_avx512(o0, o1, o2, o3, v_shared_head,
                                      v_priv_head, prefix_len, sc0, sc1, sc2,
                                      sc3, inv0, inv1, inv2, inv3, g0, g1, g2,
                                      g3, len);
    }
    if (prep_q8k) {
      for (unsigned g = 0u; g < 4u; g++) {
        unsigned h = h0 + g;
        prepare_q8_k_batch_block_alt(
            qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM, h, b);
      }
    }
    return;
  }
  if (use_avx2 && use_fma && use_f16c) {
    const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * QWEN_HEAD_DIM;
    const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * QWEN_HEAD_DIM;
    const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * QWEN_HEAD_DIM;
    const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * QWEN_HEAD_DIM;
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    for (unsigned t = 0u; t < prefix_len; t++) {
      float d0, d1, d2, d3;
      dot4_f32_f16_avx2(q0, q1, q2, q3,
                        k_shared_head + (size_t)t * QWEN_HEAD_DIM, &d0, &d1,
                        &d2, &d3);
      float s0 = d0 * QWEN_ATTN_SCALE, s1 = d1 * QWEN_ATTN_SCALE;
      float s2 = d2 * QWEN_ATTN_SCALE, s3 = d3 * QWEN_ATTN_SCALE;
      sc0[t] = s0; sc1[t] = s1; sc2[t] = s2; sc3[t] = s3;
      if (s0 > m0) m0 = s0;
      if (s1 > m1) m1 = s1;
      if (s2 > m2) m2 = s2;
      if (s3 > m3) m3 = s3;
    }
    for (unsigned u = 0u; u < suffix_len; u++) {
      unsigned t = prefix_len + u;
      float d0, d1, d2, d3;
      dot4_f32_f16_avx2(q0, q1, q2, q3,
                        k_priv_head + (size_t)u * QWEN_HEAD_DIM, &d0, &d1, &d2,
                        &d3);
      float s0 = d0 * QWEN_ATTN_SCALE, s1 = d1 * QWEN_ATTN_SCALE;
      float s2 = d2 * QWEN_ATTN_SCALE, s3 = d3 * QWEN_ATTN_SCALE;
      sc0[t] = s0; sc1[t] = s1; sc2[t] = s2; sc3[t] = s3;
      if (s0 > m0) m0 = s0;
      if (s1 > m1) m1 = s1;
      if (s2 > m2) m2 = s2;
      if (s3 > m3) m3 = s3;
    }
    float inv0 = 1.0f / exp_sub_sum_avx2(sc0, len, m0);
    float inv1 = 1.0f / exp_sub_sum_avx2(sc1, len, m1);
    float inv2 = 1.0f / exp_sub_sum_avx2(sc2, len, m2);
    float inv3 = 1.0f / exp_sub_sum_avx2(sc3, len, m3);
    if (prefix_len == 0u) {
      accum4_v_gated_f16_avx2(o0, o1, o2, o3, v_priv_head, sc0, sc1, sc2, sc3,
                              inv0, inv1, inv2, inv3, g0, g1, g2, g3, len);
    } else {
      accum4_v_gated_split_f16_avx2(o0, o1, o2, o3, v_shared_head, v_priv_head,
                                    prefix_len, sc0, sc1, sc2, sc3, inv0, inv1,
                                    inv2, inv3, g0, g1, g2, g3, len);
    }
    if (prep_q8k) {
      for (unsigned g = 0u; g < 4u; g++) {
        unsigned h = h0 + g;
        prepare_q8_k_batch_block_alt(
            qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM, h, b);
      }
    }
    return;
  }
#endif
  (void)o0; (void)o1; (void)o2; (void)o3;
  (void)g0; (void)g1; (void)g2; (void)g3;
  for (unsigned g = 0u; g < 4u; g++) {
    unsigned h = h0 + g;
    float *sc = sc_ptrs[g];
    const float *qh = qwen_scratch_b.full.q[b] + h * QWEN_HEAD_DIM;
    float max_s = -1e30f;
    for (unsigned t = 0u; t < prefix_len; t++) {
      const uint16_t *kt = k_shared_head + (size_t)t * QWEN_HEAD_DIM;
      float dot = 0.0f;
      for (unsigned d = 0u; d < QWEN_HEAD_DIM; d++)
        dot += qh[d] * half_value[kt[d]];
      float s = dot * QWEN_ATTN_SCALE;
      sc[t] = s;
      if (s > max_s)
        max_s = s;
    }
    for (unsigned u = 0u; u < suffix_len; u++) {
      unsigned t = prefix_len + u;
      const uint16_t *kt = k_priv_head + (size_t)u * QWEN_HEAD_DIM;
      float dot = 0.0f;
      for (unsigned d = 0u; d < QWEN_HEAD_DIM; d++)
        dot += qh[d] * half_value[kt[d]];
      float s = dot * QWEN_ATTN_SCALE;
      sc[t] = s;
      if (s > max_s)
        max_s = s;
    }
    float sum_exp = 0.0f;
    for (unsigned t = 0u; t < len; t++) {
      float w = exponential(sc[t] - max_s);
      sc[t] = w;
      sum_exp += w;
    }
    float inv_sum = 1.0f / sum_exp;
    float *out_h = qwen_scratch_c.full.attended[b] + h * QWEN_HEAD_DIM;
    for (unsigned d = 0u; d < QWEN_HEAD_DIM; d++)
      out_h[d] = 0.0f;
    for (unsigned t = 0u; t < prefix_len; t++) {
      float w = sc[t] * inv_sum;
      const uint16_t *vt = v_shared_head + (size_t)t * QWEN_HEAD_DIM;
      for (unsigned d = 0u; d < QWEN_HEAD_DIM; d++)
        out_h[d] += w * half_value[vt[d]];
    }
    for (unsigned u = 0u; u < suffix_len; u++) {
      float w = sc[prefix_len + u] * inv_sum;
      const uint16_t *vt = v_priv_head + (size_t)u * QWEN_HEAD_DIM;
      for (unsigned d = 0u; d < QWEN_HEAD_DIM; d++)
        out_h[d] += w * half_value[vt[d]];
    }
    const float *gh =
        qwen_scratch_a.q_full[b] + h * (QWEN_HEAD_DIM * 2u) + QWEN_HEAD_DIM;
    for (unsigned d = 0u; d < QWEN_HEAD_DIM; d++)
      out_h[d] *= sigmoid_f(gh[d]);
    if (prep_q8k) {
      prepare_q8_k_batch_block_alt(out_h, h, b);
    }
  }
}

__attribute__((noinline)) static void
deltanet_multi_req_worker(unsigned tid, const QwenLayer *l, unsigned lin_idx,
                          const MultiReqBatchPlan *plan) {
  unsigned n = plan->n_active;
  unsigned nw = ap_workers + 1u;
  const float *cw = tensor_f32(l->ssm_conv1d);
  const float *dt_bias = tensor_f32(l->ssm_dt);
  const float *ssm_a = tensor_f32(l->ssm_a);
  const float *ssm_norm_w = tensor_f32(l->ssm_norm);
  int prep_q8_0 = (l->ssm_out.type == GGML_TYPE_Q8_0);
  size_t coff =
      (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
  size_t layer_off =
      (size_t)lin_idx * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;

  float qh[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float kh_v[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float v0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float v1[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float out0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float out1[QWEN_SSM_STATE] __attribute__((aligned(64)));

  unsigned total_tasks = n * QWEN_SSM_K_HEADS;
  for (unsigned task = tid; task < total_tasks; task += nw) {
    unsigned b = task >> 4;
    unsigned kh = task & (QWEN_SSM_K_HEADS - 1u);
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    unsigned slot_idx = plan->slot_ids[b] - 1u;
    uint8_t *slot_dn = ram_slot_dn[slot_idx];
    float *layer_state = (float *)slot_dn + layer_off;
    float *cs = (float *)(slot_dn + QWEN_DN_STATE_BYTES) + coff;
    float *s0 = cs;
    float *s1 = cs + QWEN_SSM_CONV_DIM;
    float *s2 = cs + QWEN_SSM_CONV_DIM * 2u;
    const float *qkv_b = qwen_scratch_a.qkv[b];

    conv1d_silu_128_local(cw, s0, s1, s2, s0, s1, s2, qkv_b,
                          kh * QWEN_SSM_STATE, qh);
    conv1d_silu_128_local(cw, s0, s1, s2, s0, s1, s2, qkv_b,
                          QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE, kh_v);
    l2_norm_inplace(qh, QWEN_SSM_STATE, QWEN_RMS_EPS);
    l2_norm_inplace(kh_v, QWEN_SSM_STATE, QWEN_RMS_EPS);

    conv1d_silu_128_local(cw, s0, s1, s2, s0, s1, s2, qkv_b,
                          QWEN_SSM_KEY_DIM * 2u + h0 * QWEN_SSM_STATE, v0);
    conv1d_silu_128_local(cw, s0, s1, s2, s0, s1, s2, qkv_b,
                          QWEN_SSM_KEY_DIM * 2u + h1 * QWEN_SSM_STATE, v1);

    float b0 = sigmoid_f(beta_raw_batch[b][h0]);
    float g0 =
        exponential(softplus_f(alpha_raw_batch[b][h0] + dt_bias[h0]) * ssm_a[h0]);
    float b1 = sigmoid_f(beta_raw_batch[b][h1]);
    float g1 =
        exponential(softplus_f(alpha_raw_batch[b][h1] + dt_bias[h1]) * ssm_a[h1]);

    float *M0 = layer_state + (size_t)h0 * QWEN_SSM_STATE * QWEN_SSM_STATE;
    float *M1 = layer_state + (size_t)h1 * QWEN_SSM_STATE * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      deltanet_step_head_pair_avx512(M0, M0, M1, M1, qh, kh_v, v0, v1, g0, b0,
                                     g1, b1, out0, out1);
    } else
#endif
    {
      deltanet_step_head(M0, M0, qh, kh_v, v0, g0, b0, out0);
      deltanet_step_head(M1, M1, qh, kh_v, v1, g1, b1, out1);
    }

    unsigned hs[2] = {h0, h1};
    float *outs[2] = {out0, out1};
    for (unsigned p = 0u; p < 2u; p++) {
      unsigned h = hs[p];
      float *oh = outs[p];
      const float *zh = qwen_scratch_b.lin.z[b] + h * QWEN_SSM_STATE;
      float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        rms_norm_silu_mul_128_avx512(oh, zh, ssm_norm_w, QWEN_RMS_EPS, dst);
      } else if (use_avx2 && use_fma) {
        rms_norm_silu_mul_128_avx2(oh, zh, ssm_norm_w, QWEN_RMS_EPS, dst);
      } else
#endif
      {
        rms_norm(oh, oh, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
        for (unsigned j = 0u; j < QWEN_SSM_STATE; j++)
          dst[j] = oh[j] * silu_f(zh[j]);
      }
      if (prep_q8_0) {
        prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE, QWEN_SSM_STATE);
      }
    }
  }
}

__attribute__((noinline)) static void
full_attn_multi_req_worker(unsigned tid, const QwenLayer *l, unsigned full_idx,
                           const MultiReqBatchPlan *plan, int prep_q8k) {
  unsigned n = plan->n_active;
  unsigned shared_prefix_len = plan->shared_prefix_len;
  unsigned nw = ap_workers + 1u;
  const float *qn = tensor_f32(l->attn_q_norm);
  const float *kn = tensor_f32(l->attn_k_norm);
  const size_t head_live_elems = (size_t)qwen_active_context * QWEN_HEAD_DIM;
  const size_t head_ram_elems =
      (size_t)QWEN_RAM_CACHE_MAX_TOKENS * QWEN_HEAD_DIM;
#ifdef AIAH_HOST_TEST
  float *sc0 = attn_scores_scratch + (size_t)(tid * 4u + 0u) * qwen_active_context;
  float *sc1 = attn_scores_scratch + (size_t)(tid * 4u + 1u) * qwen_active_context;
  float *sc2 = attn_scores_scratch + (size_t)(tid * 4u + 2u) * qwen_active_context;
  float *sc3 = attn_scores_scratch + (size_t)(tid * 4u + 3u) * qwen_active_context;
#else
  float *sc0 = fa4_scores[tid][0][0];
  float *sc1 = fa4_scores[tid][0][1];
  float *sc2 = fa4_scores[tid][0][2];
  float *sc3 = fa4_scores[tid][0][3];
#endif
  float *sc_ptrs[4] = {sc0, sc1, sc2, sc3};

  unsigned total_tasks = n * QWEN_KV_HEADS;
  for (unsigned task = tid; task < total_tasks; task += nw) {
    unsigned b = task >> 2;
    unsigned kvh = task & (QWEN_KV_HEADS - 1u);
    unsigned slot_idx = plan->slot_ids[b] - 1u;
    unsigned pos_b = plan->positions[b];
    const uint16_t *k_shared_head =
        kv_keys[full_idx] + (size_t)kvh * head_live_elems;
    const uint16_t *v_shared_head =
        kv_vals[full_idx] + (size_t)kvh * head_live_elems;
    uint8_t *slot_kv = ram_slot_kv[slot_idx];
    uint16_t *k_priv_head =
        (uint16_t *)(slot_kv + (size_t)(2u * full_idx + 0u) *
                                   QWEN_RAM_SLOT_KV_STRIDE) +
        (size_t)kvh * head_ram_elems;
    uint16_t *v_priv_head =
        (uint16_t *)(slot_kv + (size_t)(2u * full_idx + 1u) *
                                   QWEN_RAM_SLOT_KV_STRIDE) +
        (size_t)kvh * head_ram_elems;

    full_attn_radix_token_4heads(b, kvh, pos_b, shared_prefix_len,
                                 k_shared_head, v_shared_head, k_priv_head,
                                 v_priv_head, qn, kn, sc_ptrs, prep_q8k);
  }
}

static void model_forward_multi_req_worker(unsigned tid) {
  const MultiReqBatchPlan *plan = mr_cur_plan;
  float *logits_out = mr_cur_logits_out;
  uint32_t *argmax_out = mr_cur_argmax_out;
  uint32_t *nan_mask = mr_cur_nan_mask;
  unsigned n = plan->n_active;
  unsigned nw = ap_workers + 1u;
  int stream_active = mfb_stream_active;
  unsigned sense = 0u;
  unsigned lin_idx = 0u;
  unsigned full_idx = 0u;

  if (__builtin_expect(stream_active, 0)) {
    if (tid == 0u)
      stream_weights_wait(qwen_embd_end_off);
    smp_barrier_reset(&sense);
  }
  for (unsigned b = tid; b < n; b += nw) {
    dequant_qwen_embedding(plan->tokens[b], x_batch[b]);
    unsigned pos_b = plan->positions[b];
    for (unsigned d = 0u; d < QWEN_ROPE_HALF; d++) {
      sincos_f((double)pos_b * (double)rope_inv_freq[d], &rope_sin_batch[b][d],
               &rope_cos_batch[b][d]);
    }
  }

  for (unsigned il = 0u; il < QWEN_LAYERS; il++) {
    if (__builtin_expect(stream_active, 0)) {
      if (tid == 0u)
        stream_weights_wait(qwen_layer_end_off[il]);
      smp_barrier_reset(&sense);
    }
    const QwenLayer *l = &qwen_layers[il];
    int is_full = qwen_is_full_layer(il);
    const float *an = tensor_f32(l->attn_norm);
    int need_q8_0 =
        !is_full
            ? (l->attn_qkv.type == GGML_TYPE_Q8_0 ||
               l->attn_gate.type == GGML_TYPE_Q8_0 ||
               l->ssm_beta.type == GGML_TYPE_Q8_0 ||
               l->ssm_alpha.type == GGML_TYPE_Q8_0)
            : (l->attn_q.type == GGML_TYPE_Q8_0 ||
               l->attn_k.type == GGML_TYPE_Q8_0 ||
               l->attn_v.type == GGML_TYPE_Q8_0);

    for (unsigned b = tid; b < n; b += nw) {
      if (il == 0u) {
        rms_norm(normed_batch[b], x_batch[b], an, QWEN_HIDDEN, QWEN_RMS_EPS);
      } else {
        add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], an, QWEN_HIDDEN,
                     QWEN_RMS_EPS);
      }
      prepare_q8_k_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
      if (need_q8_0) {
        prepare_q8_0_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
        prepare_q8_0_into(normed_batch[b], act_q8_0_batch[b],
                          act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                          QWEN_HIDDEN);
      }
    }

    if (tid == 0u) {
      mv_batch_n = n;
      if (!is_full) {
        mv_multi_t[0] = l->attn_qkv;
        mv_multi_t[1] = l->attn_gate;
        mv_multi_t[2] = l->ssm_beta;
        mv_multi_t[3] = l->ssm_alpha;
        mv_multi_out[0] = &qwen_scratch_a.qkv[0][0];
        mv_multi_out[1] = &qwen_scratch_b.lin.z[0][0];
        mv_multi_out[2] = &beta_raw_batch[0][0];
        mv_multi_out[3] = &alpha_raw_batch[0][0];
        mv_multi_strides[0] = QWEN_SSM_CONV_STRIDE;
        mv_multi_strides[1] = QWEN_SSM_VAL_STRIDE;
        mv_multi_strides[2] = QWEN_SSM_V_HEADS;
        mv_multi_strides[3] = QWEN_SSM_V_HEADS;
        unsigned off = 0u;
        for (unsigned i = 0u; i < 4u; i++) {
          mv_multi_offsets[i] = off;
          off += mv_multi_t[i].rows;
        }
        mv_multi_offsets[4] = off;
        mv_multi_count = 4u;
      } else {
        mv_multi_t[0] = l->attn_q;
        mv_multi_t[1] = l->attn_k;
        mv_multi_t[2] = l->attn_v;
        mv_multi_out[0] = &qwen_scratch_a.q_full[0][0];
        mv_multi_out[1] = &qwen_scratch_c.full.k[0][0];
        mv_multi_out[2] = &qwen_scratch_c.full.v[0][0];
        mv_multi_strides[0] = QWEN_Q_FULL_STRIDE;
        mv_multi_strides[1] = QWEN_KV_DIM;
        mv_multi_strides[2] = QWEN_KV_DIM;
        unsigned off = 0u;
        for (unsigned i = 0u; i < 3u; i++) {
          mv_multi_offsets[i] = off;
          off += mv_multi_t[i].rows;
        }
        mv_multi_offsets[3] = off;
        mv_multi_count = 3u;
      }
    }
    smp_barrier_reset(&sense);

    // ONE shared weight read across all active requests for QKV/Gate/Beta/Alpha
    matvec_batch_multi_worker(tid);
    smp_barrier_reset(&sense);

    if (!is_full) {
      deltanet_multi_req_worker(tid, l, lin_idx, plan);
      smp_barrier_reset(&sense);
      if (l->ssm_out.type != GGML_TYPE_Q8_0) {
        for (unsigned b = tid; b < n; b += nw) {
          prepare_q8_k_batch_slot(qwen_scratch_b.lin.dn_out[b], b,
                                  l->ssm_out.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_worker_direct(tid, l->ssm_out, &tmp_batch[0][0], QWEN_HIDDEN,
                                 n);
      lin_idx++;
    } else {
      int prep_q8k = qwen_is_q8k_act_type(l->attn_output.type);
      full_attn_multi_req_worker(tid, l, full_idx, plan, prep_q8k);
      if (prep_q8k) {
        smp_barrier_reset_swap_q8k_batch(&sense);
      } else {
        smp_barrier_reset(&sense);
        for (unsigned b = tid; b < n; b += nw) {
          prepare_q8_0_batch_slot(qwen_scratch_c.full.attended[b], b,
                                  l->attn_output.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_worker_direct(tid, l->attn_output, &tmp_batch[0][0],
                                 QWEN_HIDDEN, n);
      full_idx++;
    }
    smp_barrier_reset(&sense);

    const float *pn = tensor_f32(l->post_attention_norm);
    for (unsigned b = tid; b < n; b += nw) {
      add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], pn, QWEN_HIDDEN,
                   QWEN_RMS_EPS);
      prepare_q8_k_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
    }
    smp_barrier_reset(&sense);

    int prep_ffn = qwen_is_q8k_act_type(l->ffn_down.type) &&
                   ((l->ffn_gate.rows & 255u) == 0u);
    matvec_batch_swiglu_worker_direct(tid, l->ffn_gate, l->ffn_up,
                                      &qwen_scratch_a.ffn_gate[0][0], QWEN_FFN,
                                      n, prep_ffn);
    if (prep_ffn) {
      smp_barrier_reset_swap_q8k_batch(&sense);
    } else {
      smp_barrier_reset(&sense);
      for (unsigned b = tid; b < n; b += nw) {
        if (l->ffn_down.type == GGML_TYPE_Q8_0) {
          prepare_q8_0_batch_slot(qwen_scratch_a.ffn_gate[b], b, QWEN_FFN);
        } else {
          prepare_q8_k_batch_slot(qwen_scratch_a.ffn_gate[b], b, QWEN_FFN);
        }
      }
      smp_barrier_reset(&sense);
    }
    matvec_batch_worker_direct(tid, l->ffn_down, &tmp_batch[0][0], QWEN_HIDDEN,
                               n);
    smp_barrier_reset(&sense);
  }

  // Final residual + output RMSNorm + batched LM head (1 shared weight read).
  if (__builtin_expect(stream_active, 0)) {
    if (tid == 0u)
      stream_weights_wait(qwen_lm_head_end_off);
    smp_barrier_reset(&sense);
  }
  // Piggyback quant_batch_u8_act = 1 on the existing post-norm barrier below.
  int lm_u8 = qwen_default_u8_act || qwen_lm_head_u8_toggle;
  if (qwen_lm_head_u8_toggle && tid == 0u)
    quant_batch_u8_act = 1;
  const float *on = tensor_f32(qwen_output_norm);
  for (unsigned b = tid; b < n; b += nw) {
    add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], on, QWEN_HIDDEN,
                 QWEN_RMS_EPS);
    unsigned slot_id = plan->slot_ids[b];
    unsigned pos_b = plan->positions[b];
    if (slot_id >= 1u && slot_id <= AIAH_MAX_CONCURRENT_REQS &&
        pos_b >= plan->shared_prefix_len) {
      unsigned rel_pos = pos_b - plan->shared_prefix_len;
      uint16_t *cap_dst = qwen_multireq_capture_h_f16[slot_id - 1u];
      if (cap_dst && rel_pos < QWEN_RAM_CACHE_MAX_TOKENS) {
        store_kv_f16(cap_dst + (size_t)rel_pos * QWEN_HIDDEN, normed_batch[b],
                     QWEN_HIDDEN);
      }
    }
    if (qwen_embeddings.type == GGML_TYPE_Q8_0) {
      prepare_q8_0_batch_slot(normed_batch[b], b, qwen_embeddings.width);
    } else {
      prepare_q8_k_batch_slot_mode(normed_batch[b], b, qwen_embeddings.width,
                                   lm_u8);
    }
  }

  if (logits_out != (float *)0) {
    smp_barrier_reset(&sense);
    unsigned vocab = qwen_embeddings.rows;
    matvec_batch_worker_direct(tid, qwen_embeddings, logits_out, vocab, n);
    smp_barrier_reset(&sense);
    if (qwen_lm_head_u8_toggle && tid == 0u)
      quant_batch_u8_act = qwen_default_u8_act;
    int ignore_eos = model_argmax_ignore_eos;
    for (unsigned b = tid; b < n; b += nw) {
      const float *row = logits_out + (size_t)b * vocab;
      uint32_t best_id = 0u;
      float best_val = -1e30f;
      int found = 0;
      int has_nan = 0;
      for (unsigned r = 0u; r < vocab; r++) {
        float v = row[r];
        if (v != v) {
          has_nan = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(r))
          continue;
        if (!found || v > best_val || (v == best_val && r < best_id)) {
          best_val = v;
          best_id = r;
          found = 1;
        }
      }
      mr_local_argmax[b] = found ? best_id : 0u;
      mr_local_nan[b] = has_nan ? 1u : 0u;
    }
    smp_barrier_reset(&sense);
    if (tid == 0u) {
      uint32_t mask = 0u;
      for (unsigned b = 0u; b < n; b++) {
        if (argmax_out)
          argmax_out[b] = mr_local_argmax[b];
        if (mr_local_nan[b])
          mask |= (1u << b);
      }
      if (nan_mask)
        *nan_mask = mask;
    }
  } else {
    if (tid == 0u) {
      mv_tensor = qwen_embeddings;
      mv_lm_batch_n = n;
      mv_lm_ignore_eos = model_argmax_ignore_eos;
      mv_lm_slot0_logits = (float *)0;
      mv_lm_slot0_has_i8 = 0;
      mv_lm_active_limit = n;
      mv_lm_multireq_prune_mode = 0;
      mv_lm_slot_prune = 0ull;
      mv_lm_prune_start = 0u;
      mv_lm_prune_end = 0u;
      mv_lm_forced_skip_mask = 0ull;
      mv_lm_subset_ids = (const uint32_t *)0;
      mv_lm_subset_count = 0u;
      mv_argmax_lock = 0u;
      for (unsigned b = 0u; b < n; b++) {
        mv_lm_best_id[b] = 0u;
        mv_lm_best_val[b] = -1e30f;
        mv_lm_second_val[b] = -1e30f;
        mv_lm_found[b] = 0;
        mv_lm_nan[b] = 0;
      }
    }
    smp_barrier_reset(&sense);
    matvec_batch_lm_head_worker(tid);
    smp_barrier_reset(&sense);
    if (tid == 0u) {
      if (qwen_lm_head_u8_toggle)
        quant_batch_u8_act = qwen_default_u8_act;
      uint32_t mask = 0u;
      for (unsigned b = 0u; b < n; b++) {
        if (argmax_out)
          argmax_out[b] = mv_lm_found[b] ? mv_lm_best_id[b] : 0u;
        if (mv_lm_nan[b])
          mask |= (1u << (b & 31u));
      }
      if (nan_mask)
        *nan_mask = mask;
    }
  }
}

AIAH_API void model_forward_batch_multi_req(const MultiReqBatchPlan *plan,
                                            float *logits_out,
                                            uint32_t *argmax_out,
                                            uint32_t *nan_mask) {
  if (!plan || plan->n_active == 0u ||
      plan->n_active > AIAH_MAX_CONCURRENT_REQS) {
    fail();
  }
  if (dn_pending_replay_steps)
    model_dn_flush_pending();

  // Fast-path for single active request without Shared-Prefix Radix KV:
  // delegate directly to model_forward().
  if (plan->n_active == 1u && plan->shared_prefix_len == 0u) {
    uint32_t slot_id = plan->slot_ids[0];
    uint32_t tok = plan->tokens[0];
    uint32_t pos = plan->positions[0];
    if (slot_id > QWEN_RAM_CACHE_SLOTS)
      fail();
    if (slot_id > 0u) {
      if (!qwen_ram_cache_ready || pos >= QWEN_RAM_CACHE_MAX_TOKENS ||
          pos >= qwen_active_context) {
        fail();
      }
      if (pos == 0u) {
        zero_checkpoint_bytes(dn_state_live, QWEN_DN_STATE_BYTES);
        zero_checkpoint_bytes(dn_conv_live, QWEN_DN_CONV_BYTES);
        dn_restore_state_src = (const float *)0;
        dn_restore_conv_src = (const float *)0;
      } else {
        model_checkpoint_slot(1, slot_id, pos);
      }
    }
    float *saved_dst = model_logits_dst;
    model_logits_dst = logits_out;
    model_forward(tok, pos, 1);
    model_logits_dst = saved_dst;
    if (slot_id > 0u) {
      model_checkpoint_slot(0, slot_id, pos + 1u);
      if (slot_id <= AIAH_MAX_CONCURRENT_REQS &&
          qwen_multireq_capture_h_f16[slot_id - 1u] && qwen_capture_h_f16 &&
          pos < QWEN_RAM_CACHE_MAX_TOKENS && pos < qwen_capture_h_max) {
        copy_bytes_single(qwen_multireq_capture_h_f16[slot_id - 1u] +
                              (size_t)pos * QWEN_HIDDEN,
                          qwen_capture_h_f16 + (size_t)pos * QWEN_HIDDEN,
                          (size_t)QWEN_HIDDEN * sizeof(uint16_t));
      }
    }
    if (argmax_out)
      argmax_out[0] = model_argmax_valid ? model_argmax_id : 0u;
    if (nan_mask)
      *nan_mask = model_argmax_has_nan ? 1u : 0u;
    return;
  }

  // Multi-request lockstep path (n_active in 1..4, optional shared_prefix_len).
  if (!qwen_ram_cache_ready)
    fail();
  uint32_t shared_p = plan->shared_prefix_len;
  for (uint32_t b = 0u; b < plan->n_active; b++) {
    uint32_t slot_id = plan->slot_ids[b];
    uint32_t pos = plan->positions[b];
    if (slot_id == 0u || slot_id > QWEN_RAM_CACHE_SLOTS || pos < shared_p ||
        (pos - shared_p) >= QWEN_RAM_CACHE_MAX_TOKENS ||
        pos >= qwen_active_context) {
      fail();
    }
#ifndef AIAH_HOST_TEST
    if (pos >= QWEN_FA4_MAX_LEN)
      fail();
#endif
    if (shared_p == 0u && pos == 0u) {
      model_multireq_reset_slot(slot_id);
    }
  }
  mr_cur_plan = plan;
  mr_cur_logits_out = logits_out;
  mr_cur_argmax_out = argmax_out;
  mr_cur_nan_mask = nan_mask;
  mfb_stream_active = stream_weights_is_active();
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(model_forward_multi_req_worker);
}

// ---------------------------------------------------------------------------
// Wave 2B: Lockstep Multi-Request Speculative Batching + Shared-Prefix Radix KV
// Runs all plan->total_tokens (up to 32 across 1..4 requests) in ONE shared
// weight read per layer + LM head. DeltaNet evaluates each request's tokens
// sequentially in-register against RAM slot `slot_ids[r]` without clobbering
// pre-step state (clean rollback/commit via model_multireq_spec_commit).
// ---------------------------------------------------------------------------
static void deltanet_step_head_batch_ro_scalar(
    const float *M_src, float *M_dst, const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE],
    const float (*v_pack)[QWEN_SSM_STATE], unsigned h, unsigned b0,
    unsigned n_tok) {
  for (unsigned j = 0u; j < QWEN_SSM_STATE; j++) {
    const float *srow = M_src + (size_t)j * QWEN_SSM_STATE;
    float rbuf[QWEN_SSM_STATE];
    for (unsigned i = 0u; i < QWEN_SSM_STATE; i++)
      rbuf[i] = srow[i];
    for (unsigned k = 0u; k < n_tok; k++) {
      unsigned b = b0 + k;
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      float v_j = v_pack[k][j];
      float g_exp = dn_gexp_batch[b][h];
      float beta = dn_beta_batch[b][h];
      float pred = 0.0f;
      for (unsigned i = 0u; i < QWEN_SSM_STATE; i++) {
        float s = rbuf[i] * g_exp;
        rbuf[i] = s;
        pred += s * kh_p[i];
      }
      float delta_j = (v_j - pred) * beta;
      float out_j = 0.0f;
      for (unsigned i = 0u; i < QWEN_SSM_STATE; i++) {
        float s = rbuf[i] + delta_j * kh_p[i];
        rbuf[i] = s;
        out_j += s * qh[i];
      }
      qwen_scratch_b.lin.dn_out[b][h * QWEN_SSM_STATE + j] =
          out_j * QWEN_DN_SCALE;
    }
    if (M_dst) {
      float *drow = M_dst + (size_t)j * QWEN_SSM_STATE;
      for (unsigned i = 0u; i < QWEN_SSM_STATE; i++)
        drow[i] = rbuf[i];
    }
  }
}

#ifndef AIAH_HOST_TEST
__attribute__((noinline, target("avx512f,fma"))) static void
deltanet_step_head_batch_ro_avx512(
    const float *M_src, float *M_dst, const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE],
    const float (*v_pack)[QWEN_SSM_STATE],
    float (*out_pack)[QWEN_SSM_STATE], unsigned h, unsigned b0,
    unsigned n_tok) {
  for (unsigned j = 0u; j < QWEN_SSM_STATE; j += 2u) {
    const float *srow0 = M_src + (size_t)j * QWEN_SSM_STATE;
    const float *srow1 = srow0 + QWEN_SSM_STATE;
    if (j + 2u < QWEN_SSM_STATE) {
      const float *pf = M_src + (size_t)(j + 2u) * QWEN_SSM_STATE;
      for (unsigned off = 0u; off < 2u * QWEN_SSM_STATE; off += 16u)
        __builtin_prefetch(pf + off, 0, 2);
    }
    __m512 r0 = _mm512_loadu_ps(srow0 + 0);
    __m512 r1 = _mm512_loadu_ps(srow0 + 16);
    __m512 r2 = _mm512_loadu_ps(srow0 + 32);
    __m512 r3 = _mm512_loadu_ps(srow0 + 48);
    __m512 r4 = _mm512_loadu_ps(srow0 + 64);
    __m512 r5 = _mm512_loadu_ps(srow0 + 80);
    __m512 r6 = _mm512_loadu_ps(srow0 + 96);
    __m512 r7 = _mm512_loadu_ps(srow0 + 112);

    __m512 s0 = _mm512_loadu_ps(srow1 + 0);
    __m512 s1 = _mm512_loadu_ps(srow1 + 16);
    __m512 s2 = _mm512_loadu_ps(srow1 + 32);
    __m512 s3 = _mm512_loadu_ps(srow1 + 48);
    __m512 s4 = _mm512_loadu_ps(srow1 + 64);
    __m512 s5 = _mm512_loadu_ps(srow1 + 80);
    __m512 s6 = _mm512_loadu_ps(srow1 + 96);
    __m512 s7 = _mm512_loadu_ps(srow1 + 112);

    for (unsigned k = 0u; k < n_tok; k++) {
      unsigned b = b0 + k;
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      __m512 vg = _mm512_set1_ps(dn_gexp_batch[b][h]);
      r0 = _mm512_mul_ps(r0, vg); s0 = _mm512_mul_ps(s0, vg);
      r1 = _mm512_mul_ps(r1, vg); s1 = _mm512_mul_ps(s1, vg);
      r2 = _mm512_mul_ps(r2, vg); s2 = _mm512_mul_ps(s2, vg);
      r3 = _mm512_mul_ps(r3, vg); s3 = _mm512_mul_ps(s3, vg);
      r4 = _mm512_mul_ps(r4, vg); s4 = _mm512_mul_ps(s4, vg);
      r5 = _mm512_mul_ps(r5, vg); s5 = _mm512_mul_ps(s5, vg);
      r6 = _mm512_mul_ps(r6, vg); s6 = _mm512_mul_ps(s6, vg);
      r7 = _mm512_mul_ps(r7, vg); s7 = _mm512_mul_ps(s7, vg);

      __m512 k0 = _mm512_load_ps(kh_p + 0);
      __m512 k1 = _mm512_load_ps(kh_p + 16);
      __m512 k2 = _mm512_load_ps(kh_p + 32);
      __m512 k3 = _mm512_load_ps(kh_p + 48);
      __m512 pr0 = _mm512_fmadd_ps(r1, k1, _mm512_mul_ps(r0, k0));
      __m512 pr1 = _mm512_fmadd_ps(r3, k3, _mm512_mul_ps(r2, k2));
      __m512 ps0 = _mm512_fmadd_ps(s1, k1, _mm512_mul_ps(s0, k0));
      __m512 ps1 = _mm512_fmadd_ps(s3, k3, _mm512_mul_ps(s2, k2));
      pr0 = _mm512_add_ps(pr0, pr1);
      ps0 = _mm512_add_ps(ps0, ps1);

      __m512 k4 = _mm512_load_ps(kh_p + 64);
      __m512 k5 = _mm512_load_ps(kh_p + 80);
      __m512 k6 = _mm512_load_ps(kh_p + 96);
      __m512 k7 = _mm512_load_ps(kh_p + 112);
      __m512 pr2 = _mm512_fmadd_ps(r5, k5, _mm512_mul_ps(r4, k4));
      __m512 pr3 = _mm512_fmadd_ps(r7, k7, _mm512_mul_ps(r6, k6));
      __m512 ps2 = _mm512_fmadd_ps(s5, k5, _mm512_mul_ps(s4, k4));
      __m512 ps3 = _mm512_fmadd_ps(s7, k7, _mm512_mul_ps(s6, k6));
      pr0 = _mm512_add_ps(pr0, _mm512_add_ps(pr2, pr3));
      ps0 = _mm512_add_ps(ps0, _mm512_add_ps(ps2, ps3));

      float pred0, pred1;
      reduce_add_2x16_avx512(pr0, ps0, &pred0, &pred1);

      float beta = dn_beta_batch[b][h];
      __m512 vd0 = _mm512_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
      __m512 vd1 = _mm512_set1_ps((v_pack[k][j + 1u] - pred1) * beta);
      r0 = _mm512_fmadd_ps(k0, vd0, r0); s0 = _mm512_fmadd_ps(k0, vd1, s0);
      r1 = _mm512_fmadd_ps(k1, vd0, r1); s1 = _mm512_fmadd_ps(k1, vd1, s1);
      r2 = _mm512_fmadd_ps(k2, vd0, r2); s2 = _mm512_fmadd_ps(k2, vd1, s2);
      r3 = _mm512_fmadd_ps(k3, vd0, r3); s3 = _mm512_fmadd_ps(k3, vd1, s3);
      r4 = _mm512_fmadd_ps(k4, vd0, r4); s4 = _mm512_fmadd_ps(k4, vd1, s4);
      r5 = _mm512_fmadd_ps(k5, vd0, r5); s5 = _mm512_fmadd_ps(k5, vd1, s5);
      r6 = _mm512_fmadd_ps(k6, vd0, r6); s6 = _mm512_fmadd_ps(k6, vd1, s6);
      r7 = _mm512_fmadd_ps(k7, vd0, r7); s7 = _mm512_fmadd_ps(k7, vd1, s7);

      __m512 q0 = _mm512_load_ps(qh + 0);
      __m512 q1 = _mm512_load_ps(qh + 16);
      __m512 or0 = _mm512_fmadd_ps(r1, q1, _mm512_mul_ps(r0, q0));
      __m512 os0 = _mm512_fmadd_ps(s1, q1, _mm512_mul_ps(s0, q0));
      __m512 q2 = _mm512_load_ps(qh + 32);
      __m512 q3 = _mm512_load_ps(qh + 48);
      __m512 or1 = _mm512_fmadd_ps(r3, q3, _mm512_mul_ps(r2, q2));
      __m512 os1 = _mm512_fmadd_ps(s3, q3, _mm512_mul_ps(s2, q2));
      __m512 q4 = _mm512_load_ps(qh + 64);
      __m512 q5 = _mm512_load_ps(qh + 80);
      __m512 or2 = _mm512_fmadd_ps(r5, q5, _mm512_mul_ps(r4, q4));
      __m512 os2 = _mm512_fmadd_ps(s5, q5, _mm512_mul_ps(s4, q4));
      __m512 q6 = _mm512_load_ps(qh + 96);
      __m512 q7 = _mm512_load_ps(qh + 112);
      __m512 or3 = _mm512_fmadd_ps(r7, q7, _mm512_mul_ps(r6, q6));
      __m512 os3 = _mm512_fmadd_ps(s7, q7, _mm512_mul_ps(s6, q6));

      float out0, out1;
      reduce_add_2x16_packed_avx512(
          _mm512_add_ps(_mm512_add_ps(or0, or1), _mm512_add_ps(or2, or3)),
          _mm512_add_ps(_mm512_add_ps(os0, os1), _mm512_add_ps(os2, os3)),
          &out0, &out1);
      out_pack[k][j + 0u] = out0 * QWEN_DN_SCALE;
      out_pack[k][j + 1u] = out1 * QWEN_DN_SCALE;
    }
    if (M_dst) {
      float *drow0 = M_dst + (size_t)j * QWEN_SSM_STATE;
      float *drow1 = drow0 + QWEN_SSM_STATE;
      _mm512_storeu_ps(drow0 + 0, r0);
      _mm512_storeu_ps(drow0 + 16, r1);
      _mm512_storeu_ps(drow0 + 32, r2);
      _mm512_storeu_ps(drow0 + 48, r3);
      _mm512_storeu_ps(drow0 + 64, r4);
      _mm512_storeu_ps(drow0 + 80, r5);
      _mm512_storeu_ps(drow0 + 96, r6);
      _mm512_storeu_ps(drow0 + 112, r7);
      _mm512_storeu_ps(drow1 + 0, s0);
      _mm512_storeu_ps(drow1 + 16, s1);
      _mm512_storeu_ps(drow1 + 32, s2);
      _mm512_storeu_ps(drow1 + 48, s3);
      _mm512_storeu_ps(drow1 + 64, s4);
      _mm512_storeu_ps(drow1 + 80, s5);
      _mm512_storeu_ps(drow1 + 96, s6);
      _mm512_storeu_ps(drow1 + 112, s7);
    }
  }
}

__attribute__((noinline, target("avx2,fma"))) static void
deltanet_step_head_batch_ro_avx2(
    const float *M_src, float *M_dst, const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE],
    const float (*v_pack)[QWEN_SSM_STATE],
    float (*out_pack)[QWEN_SSM_STATE], unsigned h, unsigned b0,
    unsigned n_tok) {
  for (unsigned j = 0u; j < QWEN_SSM_STATE; j += 2u) {
    const float *srow0 = M_src + (size_t)j * QWEN_SSM_STATE;
    const float *srow1 = srow0 + QWEN_SSM_STATE;
    float rbuf0[QWEN_SSM_STATE] __attribute__((aligned(32)));
    float rbuf1[QWEN_SSM_STATE] __attribute__((aligned(32)));
#pragma clang loop unroll(disable)
    for (unsigned i = 0u; i < QWEN_SSM_STATE; i += 32u) {
      _mm256_store_ps(rbuf0 + i + 0u, _mm256_loadu_ps(srow0 + i + 0u));
      _mm256_store_ps(rbuf0 + i + 8u, _mm256_loadu_ps(srow0 + i + 8u));
      _mm256_store_ps(rbuf0 + i + 16u, _mm256_loadu_ps(srow0 + i + 16u));
      _mm256_store_ps(rbuf0 + i + 24u, _mm256_loadu_ps(srow0 + i + 24u));
      _mm256_store_ps(rbuf1 + i + 0u, _mm256_loadu_ps(srow1 + i + 0u));
      _mm256_store_ps(rbuf1 + i + 8u, _mm256_loadu_ps(srow1 + i + 8u));
      _mm256_store_ps(rbuf1 + i + 16u, _mm256_loadu_ps(srow1 + i + 16u));
      _mm256_store_ps(rbuf1 + i + 24u, _mm256_loadu_ps(srow1 + i + 24u));
    }
    for (unsigned k = 0u; k < n_tok; k++) {
      unsigned b = b0 + k;
      const float *qh = q_pack[k];
      const float *kh_p = k_pack[k];
      __m256 vg = _mm256_set1_ps(dn_gexp_batch[b][h]);
      float pred0, pred1;
      dn_decay_pred_2rows_avx2(rbuf0, rbuf1, kh_p, vg, &pred0, &pred1);
      float beta = dn_beta_batch[b][h];
      __m256 vd0 = _mm256_set1_ps((v_pack[k][j + 0u] - pred0) * beta);
      __m256 vd1 = _mm256_set1_ps((v_pack[k][j + 1u] - pred1) * beta);
      float o0, o1;
      dn_update_out_2rows_avx2(rbuf0, rbuf1, kh_p, qh, vd0, vd1, &o0, &o1);
      out_pack[k][j + 0u] = o0 * QWEN_DN_SCALE;
      out_pack[k][j + 1u] = o1 * QWEN_DN_SCALE;
    }
    if (M_dst) {
      float *drow0 = M_dst + (size_t)j * QWEN_SSM_STATE;
      float *drow1 = drow0 + QWEN_SSM_STATE;
#pragma clang loop unroll(disable)
      for (unsigned i = 0u; i < QWEN_SSM_STATE; i += 32u) {
        _mm256_storeu_ps(drow0 + i + 0u, _mm256_load_ps(rbuf0 + i + 0u));
        _mm256_storeu_ps(drow0 + i + 8u, _mm256_load_ps(rbuf0 + i + 8u));
        _mm256_storeu_ps(drow0 + i + 16u, _mm256_load_ps(rbuf0 + i + 16u));
        _mm256_storeu_ps(drow0 + i + 24u, _mm256_load_ps(rbuf0 + i + 24u));
        _mm256_storeu_ps(drow1 + i + 0u, _mm256_load_ps(rbuf1 + i + 0u));
        _mm256_storeu_ps(drow1 + i + 8u, _mm256_load_ps(rbuf1 + i + 8u));
        _mm256_storeu_ps(drow1 + i + 16u, _mm256_load_ps(rbuf1 + i + 16u));
        _mm256_storeu_ps(drow1 + i + 24u, _mm256_load_ps(rbuf1 + i + 24u));
      }
    }
  }
}
#endif

__attribute__((noinline)) static void
deltanet_multi_req_spec_worker(unsigned tid, const QwenLayer *l,
                               unsigned lin_idx, const MultiReqSpecPlan *plan) {
  unsigned n_reqs = plan->n_reqs;
  unsigned nw = ap_workers + 1u;
  const float *cw = tensor_f32(l->ssm_conv1d);
  const float *dt_bias = tensor_f32(l->ssm_dt);
  const float *ssm_a = tensor_f32(l->ssm_a);
  const float *ssm_norm_w = tensor_f32(l->ssm_norm);
  int prep_q8_0 = (l->ssm_out.type == GGML_TYPE_Q8_0);
  size_t coff = (size_t)lin_idx * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
  size_t layer_off =
      (size_t)lin_idx * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;
  float *raw_layer_base =
      spec_qkv_raw_bank[0] +
      (size_t)lin_idx * QWEN_SPEC_SAVE_SLOTS * QWEN_SSM_CONV_DIM;
  float *conv_layer_base =
      spec_qkv_conv_bank[0] +
      (size_t)lin_idx * QWEN_SPEC_SAVE_SLOTS * QWEN_SPEC_CONV_DIM;

  float (*q_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][0];
  float (*k_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][1];
  float (*v0_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][2];
  float (*v1_pack)[QWEN_SSM_STATE] =
      dn_qkv_pack[tid][2] + AIAH_MULTIREQ_MAX_DIRECT_PER_REQ;
  float (*out_pack)[QWEN_SSM_STATE] = dn_out_pack[tid];

  float lc0[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float lc1[QWEN_SSM_STATE] __attribute__((aligned(64)));
  float lc2[QWEN_SSM_STATE] __attribute__((aligned(64)));

  unsigned total_tasks = n_reqs * QWEN_SSM_K_HEADS;
  for (unsigned task = tid; task < total_tasks; task += nw) {
    unsigned r = task >> 4;
    unsigned kh = task & (QWEN_SSM_K_HEADS - 1u);
    unsigned h0 = kh;
    unsigned h1 = kh + QWEN_SSM_K_HEADS;
    unsigned b0 = plan->token_offsets[r];
    unsigned cnt = plan->token_counts[r];
    unsigned slot_idx = plan->slot_ids[r] - 1u;
    int direct_commit =
        (plan->reserved & AIAH_MULTIREQ_SPEC_FLAG_DIRECT_COMMIT) != 0u;
    uint8_t *slot_dn = ram_slot_dn[slot_idx];
    float *layer_state = (float *)slot_dn + layer_off;
    float *cs = (float *)(slot_dn + QWEN_DN_STATE_BYTES) + coff;
    float *s0 = cs;
    float *s1 = cs + QWEN_SSM_CONV_DIM;
    float *s2 = cs + QWEN_SSM_CONV_DIM * 2u;

    unsigned q_off = kh * QWEN_SSM_STATE;
    unsigned k_off = QWEN_SSM_KEY_DIM + kh * QWEN_SSM_STATE;
    unsigned v0_off = QWEN_SSM_KEY_DIM * 2u + h0 * QWEN_SSM_STATE;
    unsigned v1_off = QWEN_SSM_KEY_DIM * 2u + h1 * QWEN_SSM_STATE;

    // Run local conv1d+SiLU sequentially over cnt tokens. Under direct_commit
    // (non-speculative lockstep / suffix prefill), write updated lc0/lc1/lc2
    // back in-place for this task's disjoint channels (zero commit replay).
    unsigned slice_offs[4] = {q_off, k_off, v0_off, v1_off};
    float (*slice_dsts[4])[QWEN_SSM_STATE] = {q_pack, k_pack, v0_pack, v1_pack};
    for (unsigned si = 0u; si < 4u; si++) {
      unsigned ch = slice_offs[si];
      copy_bytes_single(lc0, s0 + ch, QWEN_SSM_STATE * sizeof(float));
      copy_bytes_single(lc1, s1 + ch, QWEN_SSM_STATE * sizeof(float));
      copy_bytes_single(lc2, s2 + ch, QWEN_SSM_STATE * sizeof(float));
      const float *cw_s = cw + (size_t)ch * 4u;
      for (unsigned k = 0u; k < cnt; k++) {
        unsigned b = b0 + k;
        const float *qkv_b = qwen_scratch_a.qkv[b];
        conv1d_silu_128_local(cw_s, lc0, lc1, lc2, lc0, lc1, lc2, qkv_b + ch,
                              0u, slice_dsts[si][k]);
      }
      if (direct_commit) {
        copy_bytes_single(s0 + ch, lc0, QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(s1 + ch, lc1, QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(s2 + ch, lc2, QWEN_SSM_STATE * sizeof(float));
      }
    }

    for (unsigned k = 0u; k < cnt; k++) {
      unsigned b = b0 + k;
      l2_norm_inplace(q_pack[k], QWEN_SSM_STATE, QWEN_RMS_EPS);
      l2_norm_inplace(k_pack[k], QWEN_SSM_STATE, QWEN_RMS_EPS);
      float beta0 = sigmoid_f(beta_raw_batch[b][h0]);
      float gexp0 = exponential(
          softplus_f(alpha_raw_batch[b][h0] + dt_bias[h0]) * ssm_a[h0]);
      float beta1 = sigmoid_f(beta_raw_batch[b][h1]);
      float gexp1 = exponential(
          softplus_f(alpha_raw_batch[b][h1] + dt_bias[h1]) * ssm_a[h1]);
      dn_beta_batch[b][h0] = beta0;
      dn_gexp_batch[b][h0] = gexp0;
      dn_beta_batch[b][h1] = beta1;
      dn_gexp_batch[b][h1] = gexp1;

      if (!direct_commit) {
        // Record rollback/commit replay payloads into spec bank 0 at slot b.
        spec_beta_save[0][lin_idx][b][h0] = beta0;
        spec_gexp_save[0][lin_idx][b][h0] = gexp0;
        spec_beta_save[0][lin_idx][b][h1] = beta1;
        spec_gexp_save[0][lin_idx][b][h1] = gexp1;
        float *raw_dst = raw_layer_base + (size_t)b * QWEN_SSM_CONV_DIM;
        float *conv_dst = conv_layer_base + (size_t)b * QWEN_SPEC_CONV_DIM;
        const float *qkv_b = qwen_scratch_a.qkv[b];
        copy_bytes_single(raw_dst + q_off, qkv_b + q_off,
                          QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(raw_dst + k_off, qkv_b + k_off,
                          QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(raw_dst + v0_off, qkv_b + v0_off,
                          QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(raw_dst + v1_off, qkv_b + v1_off,
                          QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(conv_dst + (k_off - QWEN_SSM_KEY_DIM), k_pack[k],
                          QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(conv_dst + (v0_off - QWEN_SSM_KEY_DIM), v0_pack[k],
                          QWEN_SSM_STATE * sizeof(float));
        copy_bytes_single(conv_dst + (v1_off - QWEN_SSM_KEY_DIM), v1_pack[k],
                          QWEN_SSM_STATE * sizeof(float));
      }
    }

    // Step both V-heads against M0/M1 (read-only for speculative rollback, or
    // in-place direct-commit when AIAH_MULTIREQ_SPEC_FLAG_DIRECT_COMMIT is set).
    unsigned hs[2] = {h0, h1};
    float (*v_packs[2])[QWEN_SSM_STATE] = {v0_pack, v1_pack};
    for (unsigned p = 0u; p < 2u; p++) {
      unsigned h = hs[p];
      float *Mh = layer_state + (size_t)h * QWEN_SSM_STATE * QWEN_SSM_STATE;
      float *M_dst = direct_commit ? Mh : (float *)0;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        deltanet_step_head_batch_ro_avx512(Mh, M_dst, q_pack, k_pack,
                                           v_packs[p], out_pack, h, b0, cnt);
        for (unsigned k = 0u; k < cnt; k++) {
          unsigned b = b0 + k;
          const float *zh = qwen_scratch_b.lin.z[b] + h * QWEN_SSM_STATE;
          float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
          rms_norm_silu_mul_128_avx512(out_pack[k], zh, ssm_norm_w,
                                       QWEN_RMS_EPS, dst);
          if (prep_q8_0) {
            prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE,
                                     QWEN_SSM_STATE);
          }
        }
        continue;
      }
      if (use_avx2 && use_fma) {
        deltanet_step_head_batch_ro_avx2(Mh, M_dst, q_pack, k_pack, v_packs[p],
                                         out_pack, h, b0, cnt);
        for (unsigned k = 0u; k < cnt; k++) {
          unsigned b = b0 + k;
          const float *zh = qwen_scratch_b.lin.z[b] + h * QWEN_SSM_STATE;
          float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
          rms_norm_silu_mul_128_avx2(out_pack[k], zh, ssm_norm_w, QWEN_RMS_EPS,
                                     dst);
          if (prep_q8_0) {
            prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE,
                                     QWEN_SSM_STATE);
          }
        }
        continue;
      }
#endif
      deltanet_step_head_batch_ro_scalar(Mh, M_dst, q_pack, k_pack, v_packs[p],
                                         h, b0, cnt);
      for (unsigned k = 0u; k < cnt; k++) {
        unsigned b = b0 + k;
        float *dst = qwen_scratch_b.lin.dn_out[b] + h * QWEN_SSM_STATE;
        const float *zh = qwen_scratch_b.lin.z[b] + h * QWEN_SSM_STATE;
        rms_norm(dst, dst, ssm_norm_w, QWEN_SSM_STATE, QWEN_RMS_EPS);
        for (unsigned j = 0u; j < QWEN_SSM_STATE; j++)
          dst[j] *= silu_f(zh[j]);
        if (prep_q8_0) {
          prepare_q8_0_batch_slice(dst, b, h * QWEN_SSM_STATE, QWEN_SSM_STATE);
        }
      }
    }
  }
}

__attribute__((noinline)) static void
full_attn_multi_req_spec_worker(unsigned tid, const QwenLayer *l,
                                unsigned full_idx,
                                const MultiReqSpecPlan *plan, int prep_q8k) {
  unsigned n_reqs = plan->n_reqs;
  unsigned shared_prefix_len = plan->shared_prefix_len;
  unsigned nw = ap_workers + 1u;
  const float *qn = tensor_f32(l->attn_q_norm);
  const float *kn = tensor_f32(l->attn_k_norm);
  const size_t head_live_elems = (size_t)qwen_active_context * QWEN_HEAD_DIM;
  const size_t head_ram_elems =
      (size_t)QWEN_RAM_CACHE_MAX_TOKENS * QWEN_HEAD_DIM;
#ifdef AIAH_HOST_TEST
  float *sc0 = attn_scores_scratch + (size_t)(tid * 4u + 0u) * qwen_active_context;
  float *sc1 = attn_scores_scratch + (size_t)(tid * 4u + 1u) * qwen_active_context;
  float *sc2 = attn_scores_scratch + (size_t)(tid * 4u + 2u) * qwen_active_context;
  float *sc3 = attn_scores_scratch + (size_t)(tid * 4u + 3u) * qwen_active_context;
#else
  float *sc0 = fa4_scores[tid][0][0];
  float *sc1 = fa4_scores[tid][0][1];
  float *sc2 = fa4_scores[tid][0][2];
  float *sc3 = fa4_scores[tid][0][3];
#endif
  float *sc_ptrs[4] = {sc0, sc1, sc2, sc3};

  // One task per (request r, kv_head kvh): advances k = 0..cnt-1 sequentially
  // so causal self-attention over earlier draft tokens in the same wave sees
  // freshly written private KV with zero data races across vCPUs.
  unsigned total_tasks = n_reqs * QWEN_KV_HEADS;
  for (unsigned task = tid; task < total_tasks; task += nw) {
    unsigned r = task >> 2;
    unsigned kvh = task & (QWEN_KV_HEADS - 1u);
    unsigned b0 = plan->token_offsets[r];
    unsigned cnt = plan->token_counts[r];
    unsigned slot_idx = plan->slot_ids[r] - 1u;
    const uint16_t *k_shared_head =
        kv_keys[full_idx] + (size_t)kvh * head_live_elems;
    const uint16_t *v_shared_head =
        kv_vals[full_idx] + (size_t)kvh * head_live_elems;
    uint8_t *slot_kv = ram_slot_kv[slot_idx];
    uint16_t *k_priv_head =
        (uint16_t *)(slot_kv + (size_t)(2u * full_idx + 0u) *
                                   QWEN_RAM_SLOT_KV_STRIDE) +
        (size_t)kvh * head_ram_elems;
    uint16_t *v_priv_head =
        (uint16_t *)(slot_kv + (size_t)(2u * full_idx + 1u) *
                                   QWEN_RAM_SLOT_KV_STRIDE) +
        (size_t)kvh * head_ram_elems;

    for (unsigned k = 0u; k < cnt; k++) {
      unsigned b = b0 + k;
      unsigned pos_b = plan->positions[b];
      full_attn_radix_token_4heads(b, kvh, pos_b, shared_prefix_len,
                                   k_shared_head, v_shared_head, k_priv_head,
                                   v_priv_head, qn, kn, sc_ptrs, prep_q8k);
    }
  }
}

static void model_forward_multi_req_spec_worker(unsigned tid) {
  const MultiReqSpecPlan *plan = mrs_cur_plan;
  float *logits_out = mrs_cur_logits_out;
  uint32_t *argmax_out = mrs_cur_argmax_out;
  uint32_t *nan_mask = mrs_cur_nan_mask;
  unsigned total = plan->total_tokens;
  unsigned nw = ap_workers + 1u;
  int stream_active = mfb_stream_active;
  unsigned sense = 0u;
  unsigned lin_idx = 0u;
  unsigned full_idx = 0u;

  if (__builtin_expect(stream_active, 0)) {
    if (tid == 0u)
      stream_weights_wait(qwen_embd_end_off);
    smp_barrier_reset(&sense);
  }
  for (unsigned b = tid; b < total; b += nw) {
    dequant_qwen_embedding(plan->tokens[b], x_batch[b]);
    unsigned pos_b = plan->positions[b];
    for (unsigned d = 0u; d < QWEN_ROPE_HALF; d++) {
      sincos_f((double)pos_b * (double)rope_inv_freq[d], &rope_sin_batch[b][d],
               &rope_cos_batch[b][d]);
    }
  }

  for (unsigned il = 0u; il < QWEN_LAYERS; il++) {
    if (__builtin_expect(stream_active, 0)) {
      if (tid == 0u)
        stream_weights_wait(qwen_layer_end_off[il]);
      smp_barrier_reset(&sense);
    }
    const QwenLayer *l = &qwen_layers[il];
    int is_full = qwen_is_full_layer(il);
    const float *an = tensor_f32(l->attn_norm);
    int need_q8_0 =
        !is_full
            ? (l->attn_qkv.type == GGML_TYPE_Q8_0 ||
               l->attn_gate.type == GGML_TYPE_Q8_0 ||
               l->ssm_beta.type == GGML_TYPE_Q8_0 ||
               l->ssm_alpha.type == GGML_TYPE_Q8_0)
            : (l->attn_q.type == GGML_TYPE_Q8_0 ||
               l->attn_k.type == GGML_TYPE_Q8_0 ||
               l->attn_v.type == GGML_TYPE_Q8_0);

    for (unsigned b = tid; b < total; b += nw) {
      if (il == 0u) {
        rms_norm(normed_batch[b], x_batch[b], an, QWEN_HIDDEN, QWEN_RMS_EPS);
      } else {
        add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], an, QWEN_HIDDEN,
                     QWEN_RMS_EPS);
      }
      prepare_q8_k_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
      if (need_q8_0) {
        prepare_q8_0_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
        prepare_q8_0_into(normed_batch[b], act_q8_0_batch[b],
                          act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                          QWEN_HIDDEN);
      }
    }

    if (tid == 0u) {
      mv_batch_n = total;
      if (!is_full) {
        mv_multi_t[0] = l->attn_qkv;
        mv_multi_t[1] = l->attn_gate;
        mv_multi_t[2] = l->ssm_beta;
        mv_multi_t[3] = l->ssm_alpha;
        mv_multi_out[0] = &qwen_scratch_a.qkv[0][0];
        mv_multi_out[1] = &qwen_scratch_b.lin.z[0][0];
        mv_multi_out[2] = &beta_raw_batch[0][0];
        mv_multi_out[3] = &alpha_raw_batch[0][0];
        mv_multi_strides[0] = QWEN_SSM_CONV_STRIDE;
        mv_multi_strides[1] = QWEN_SSM_VAL_STRIDE;
        mv_multi_strides[2] = QWEN_SSM_V_HEADS;
        mv_multi_strides[3] = QWEN_SSM_V_HEADS;
        unsigned off = 0u;
        for (unsigned i = 0u; i < 4u; i++) {
          mv_multi_offsets[i] = off;
          off += mv_multi_t[i].rows;
        }
        mv_multi_offsets[4] = off;
        mv_multi_count = 4u;
      } else {
        mv_multi_t[0] = l->attn_q;
        mv_multi_t[1] = l->attn_k;
        mv_multi_t[2] = l->attn_v;
        mv_multi_out[0] = &qwen_scratch_a.q_full[0][0];
        mv_multi_out[1] = &qwen_scratch_c.full.k[0][0];
        mv_multi_out[2] = &qwen_scratch_c.full.v[0][0];
        mv_multi_strides[0] = QWEN_Q_FULL_STRIDE;
        mv_multi_strides[1] = QWEN_KV_DIM;
        mv_multi_strides[2] = QWEN_KV_DIM;
        unsigned off = 0u;
        for (unsigned i = 0u; i < 3u; i++) {
          mv_multi_offsets[i] = off;
          off += mv_multi_t[i].rows;
        }
        mv_multi_offsets[3] = off;
        mv_multi_count = 3u;
      }
    }
    smp_barrier_reset(&sense);

    // ONE shared weight read across all packed tokens for QKV/Gate/Beta/Alpha.
    matvec_batch_multi_worker(tid);
    smp_barrier_reset(&sense);

    if (!is_full) {
      deltanet_multi_req_spec_worker(tid, l, lin_idx, plan);
      smp_barrier_reset(&sense);
      if (l->ssm_out.type != GGML_TYPE_Q8_0) {
        for (unsigned b = tid; b < total; b += nw) {
          prepare_q8_k_batch_slot(qwen_scratch_b.lin.dn_out[b], b,
                                  l->ssm_out.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_worker_direct(tid, l->ssm_out, &tmp_batch[0][0], QWEN_HIDDEN,
                                 total);
      lin_idx++;
    } else {
      int prep_q8k = qwen_is_q8k_act_type(l->attn_output.type);
      full_attn_multi_req_spec_worker(tid, l, full_idx, plan, prep_q8k);
      if (prep_q8k) {
        smp_barrier_reset_swap_q8k_batch(&sense);
      } else {
        smp_barrier_reset(&sense);
        for (unsigned b = tid; b < total; b += nw) {
          prepare_q8_0_batch_slot(qwen_scratch_c.full.attended[b], b,
                                  l->attn_output.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_worker_direct(tid, l->attn_output, &tmp_batch[0][0],
                                 QWEN_HIDDEN, total);
      full_idx++;
    }
    smp_barrier_reset(&sense);

    const float *pn = tensor_f32(l->post_attention_norm);
    for (unsigned b = tid; b < total; b += nw) {
      add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], pn, QWEN_HIDDEN,
                   QWEN_RMS_EPS);
      prepare_q8_k_batch_slot(normed_batch[b], b, QWEN_HIDDEN);
    }
    smp_barrier_reset(&sense);

    int prep_ffn = qwen_is_q8k_act_type(l->ffn_down.type) &&
                   ((l->ffn_gate.rows & 255u) == 0u);
    matvec_batch_swiglu_worker_direct(tid, l->ffn_gate, l->ffn_up,
                                      &qwen_scratch_a.ffn_gate[0][0], QWEN_FFN,
                                      total, prep_ffn);
    if (prep_ffn) {
      smp_barrier_reset_swap_q8k_batch(&sense);
    } else {
      smp_barrier_reset(&sense);
      for (unsigned b = tid; b < total; b += nw) {
        if (l->ffn_down.type == GGML_TYPE_Q8_0) {
          prepare_q8_0_batch_slot(qwen_scratch_a.ffn_gate[b], b, QWEN_FFN);
        } else {
          prepare_q8_k_batch_slot(qwen_scratch_a.ffn_gate[b], b, QWEN_FFN);
        }
      }
      smp_barrier_reset(&sense);
    }
    matvec_batch_worker_direct(tid, l->ffn_down, &tmp_batch[0][0], QWEN_HIDDEN,
                               total);
    smp_barrier_reset(&sense);
  }

  // Final residual + output RMSNorm + ONE shared batched LM head read.
  if (__builtin_expect(stream_active, 0)) {
    if (tid == 0u)
      stream_weights_wait(qwen_lm_head_end_off);
    smp_barrier_reset(&sense);
  }
  uint64_t lm_skip =
      (logits_out == (float *)0) ? batch_slots_spec_lm_skip_mask(plan) : 0ull;
  uint64_t lm_active_mask =
      (total >= 64u) ? ~0ull : ((1ull << total) - 1ull);
  int skip_all_lm = (logits_out == (float *)0) &&
                    ((lm_active_mask & ~lm_skip) == 0ull);
  // Piggyback quant_batch_u8_act = 1 on the existing post-norm barrier below.
  int lm_u8 = qwen_default_u8_act || qwen_lm_head_u8_toggle;
  if (qwen_lm_head_u8_toggle && !skip_all_lm && tid == 0u)
    quant_batch_u8_act = 1;
  const float *on = tensor_f32(qwen_output_norm);
  for (unsigned b = tid; b < total; b += nw) {
    add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], on, QWEN_HIDDEN,
                 QWEN_RMS_EPS);
    unsigned r_tok = plan->req_of_tok[b];
    unsigned slot_id = plan->slot_ids[r_tok];
    unsigned pos_b = plan->positions[b];
    if (slot_id >= 1u && slot_id <= AIAH_MAX_CONCURRENT_REQS &&
        pos_b >= plan->shared_prefix_len) {
      unsigned rel_pos = pos_b - plan->shared_prefix_len;
      uint16_t *cap_dst = qwen_multireq_capture_h_f16[slot_id - 1u];
      if (cap_dst && rel_pos < QWEN_RAM_CACHE_MAX_TOKENS) {
        store_kv_f16(cap_dst + (size_t)rel_pos * QWEN_HIDDEN, normed_batch[b],
                     QWEN_HIDDEN);
      }
    }
    if (!skip_all_lm && !((lm_skip >> b) & 1ull)) {
      if (qwen_embeddings.type == GGML_TYPE_Q8_0) {
        prepare_q8_0_batch_slot(normed_batch[b], b, qwen_embeddings.width);
      } else {
        prepare_q8_k_batch_slot_mode(normed_batch[b], b, qwen_embeddings.width,
                                     lm_u8);
      }
    }
  }

  if (skip_all_lm) {
    if (tid == 0u) {
      for (unsigned b = 0u; b < total; b++) {
        mrs_local_argmax[b] = 0u;
        if (argmax_out)
          argmax_out[b] = 0u;
      }
      if (nan_mask)
        *nan_mask = 0u;
      mrs_auto_did_commit = 0;
    }
    return;
  }

  if (logits_out != (float *)0) {
    smp_barrier_reset(&sense);
    unsigned vocab = qwen_embeddings.rows;
    matvec_batch_worker_direct(tid, qwen_embeddings, logits_out, vocab, total);
    smp_barrier_reset(&sense);
    if (qwen_lm_head_u8_toggle && tid == 0u)
      quant_batch_u8_act = qwen_default_u8_act;
    int ignore_eos = model_argmax_ignore_eos;
    for (unsigned b = tid; b < total; b += nw) {
      const float *row = logits_out + (size_t)b * vocab;
      uint32_t best_id = 0u;
      float best_val = -1e30f;
      int found = 0;
      int has_nan = 0;
      for (unsigned r = 0u; r < vocab; r++) {
        float v = row[r];
        if (v != v) {
          has_nan = 1;
          continue;
        }
        if (ignore_eos && aiah_is_eos_id(r))
          continue;
        if (!found || v > best_val || (v == best_val && r < best_id)) {
          best_val = v;
          best_id = r;
          found = 1;
        }
      }
      mrs_local_argmax[b] = found ? best_id : 0u;
      mrs_local_nan[b] = has_nan ? 1u : 0u;
    }
    smp_barrier_reset(&sense);
    if (tid == 0u) {
      uint32_t mask = 0u;
      for (unsigned b = 0u; b < total; b++) {
        if (argmax_out)
          argmax_out[b] = mrs_local_argmax[b];
        if (mrs_local_nan[b])
          mask |= (1u << (b & 31u));
      }
      if (nan_mask)
        *nan_mask = mask;
    }
  } else {
    if (tid == 0u) {
      mv_tensor = qwen_embeddings;
      mv_lm_batch_n = total;
      mv_lm_ignore_eos = model_argmax_ignore_eos;
      mv_lm_slot0_logits = (float *)0;
      mv_lm_slot0_has_i8 = 0;
      mv_lm_active_limit = total;
      mv_lm_multireq_prune_mode = 0;
      mv_lm_slot_prune = 0ull;
      mv_lm_prune_start = 0u;
      mv_lm_prune_end = 0u;
      mv_lm_forced_skip_mask = lm_skip;
      mv_lm_subset_ids = (const uint32_t *)0;
      mv_lm_subset_count = 0u;
      mv_argmax_lock = 0u;
      for (unsigned b = 0u; b < total; b++) {
        mv_lm_best_id[b] = 0u;
        mv_lm_best_val[b] = -1e30f;
        mv_lm_second_val[b] = -1e30f;
        mv_lm_found[b] = 0;
        mv_lm_nan[b] = 0;
        mv_lm_draft_tok[b] = 0u;
        mv_lm_draft_valid[b] = 0;
        mv_lm_prune_suffix_mask[b] = 0ull;
      }
      if ((plan->reserved & AIAH_MULTIREQ_SPEC_FLAG_B3_PRUNE) != 0u) {
        int any_spec = 0;
        const MultiReqAutoCommitExt *ac = mrs_auto_commit_cfg;
        for (unsigned r = 0u; r < plan->n_reqs; r++) {
          unsigned off = plan->token_offsets[r];
          unsigned cnt = plan->token_counts[r];
          if (cnt <= 1u)
            continue;
          unsigned reason_limit = cnt;
          if (ac && ac->end_think_tok != 0u &&
              ac->reasoning_rem[r] != AIAH_MULTIREQ_REASONING_INACTIVE &&
              ac->reasoning_rem[r] < reason_limit) {
            reason_limit = ac->reasoning_rem[r];
          }
          for (unsigned j = 0u; j + 1u < cnt; j++) {
            unsigned b = off + j;
            if (j >= reason_limit) {
              mv_lm_prune_suffix_mask[b] = 0ull;
              continue;
            }
            mv_lm_draft_tok[b] = plan->tokens[off + j + 1u];
            mv_lm_draft_valid[b] = 0;
            mv_lm_prune_suffix_mask[b] =
                (((1ull << (cnt - 1u - j)) - 1ull) << (off + j + 1u));
            any_spec = 1;
          }
        }
        if (any_spec) {
          mv_lm_clear_runner_ups(total);
          mv_lm_multireq_prune_mode = 1;
          mv_lm_prune_start = 0u;
          mv_lm_prune_end = total;
        }
      }
    }
    smp_barrier_reset(&sense);
    if (mv_lm_prune_start < mv_lm_prune_end) {
      matvec_batch_lm_head_prep_draft(tid);
      smp_barrier_reset(&sense);
    }
    matvec_batch_lm_head_worker(tid);
    smp_barrier_reset(&sense);
    if (tid == 0u) {
      if (qwen_lm_head_u8_toggle)
        quant_batch_u8_act = qwen_default_u8_act;
      uint32_t mask = 0u;
      for (unsigned b = 0u; b < total; b++) {
        uint32_t bid = mv_lm_found[b] ? mv_lm_best_id[b] : 0u;
        mrs_local_argmax[b] = bid;
        if (argmax_out)
          argmax_out[b] = bid;
        if (mv_lm_nan[b])
          mask |= (1u << (b & 31u));
      }
      if (nan_mask)
        *nan_mask = mask;
      mv_lm_multireq_prune_mode = 0;
      mv_lm_slot_prune = 0ull;
      mv_lm_prune_start = 0u;
      mv_lm_prune_end = 0u;
      mrs_auto_did_commit = 0;
      if (mrs_auto_commit_cfg != (const MultiReqAutoCommitExt *)0 &&
          mask == 0u) {
        batch_slots_compute_accept_counts(plan, mrs_local_argmax,
                                          mrs_auto_commit_cfg,
                                          mrs_auto_accept_counts);
        mrs_commit_counts = mrs_auto_accept_counts;
        mrs_auto_did_commit = 1;
      }
    }
    if (mrs_auto_commit_cfg != (const MultiReqAutoCommitExt *)0) {
      smp_barrier_reset(&sense);
      if (mrs_auto_did_commit) {
        deltanet_multireq_spec_commit_worker(tid);
      }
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
  if (!plan || !qwen_ram_cache_ready || plan->n_reqs == 0u ||
      plan->n_reqs > AIAH_MAX_CONCURRENT_REQS || plan->total_tokens == 0u ||
      plan->total_tokens > max_total) {
    fail();
  }
  if (dn_pending_replay_steps)
    model_dn_flush_pending();

  uint32_t shared_p = plan->shared_prefix_len;
  uint32_t seen_slots = 0u;
  for (uint32_t r = 0u; r < plan->n_reqs; r++) {
    uint32_t slot_id = plan->slot_ids[r];
    uint32_t base_pos = plan->base_positions[r];
    uint32_t cnt = plan->token_counts[r];
    uint32_t off = plan->token_offsets[r];
    if (slot_id == 0u || slot_id > QWEN_RAM_CACHE_SLOTS || cnt == 0u ||
        cnt > max_per_req || off + cnt > plan->total_tokens ||
        base_pos < shared_p) {
      fail();
    }
    uint32_t slot_bit = 1u << (slot_id - 1u);
    if ((seen_slots & slot_bit) != 0u)
      fail();
    seen_slots |= slot_bit;
    uint32_t last_pos = base_pos + cnt - 1u;
    if ((last_pos - shared_p) >= QWEN_RAM_CACHE_MAX_TOKENS ||
        last_pos >= qwen_active_context) {
      fail();
    }
#ifndef AIAH_HOST_TEST
    if (last_pos >= QWEN_FA4_MAX_LEN)
      fail();
#endif
    if (shared_p == 0u && base_pos == 0u) {
      model_multireq_reset_slot(slot_id);
    }
  }

  mrs_last_plan = *plan;
  mrs_cur_plan = plan;
  mrs_cur_logits_out = logits_out;
  mrs_cur_argmax_out = argmax_out;
  mrs_cur_nan_mask = nan_mask;
  mrs_auto_commit_cfg = (logits_out == (float *)0) ? ac_cfg : (const MultiReqAutoCommitExt *)0;
  mrs_auto_did_commit = 0;
  mfb_stream_active = stream_weights_is_active();
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(model_forward_multi_req_spec_worker);
  if (did_commit_out)
    *did_commit_out = mrs_auto_did_commit;
  if (accept_counts_out && mrs_auto_did_commit) {
    for (uint32_t r = 0u; r < plan->n_reqs; r++)
      accept_counts_out[r] = mrs_auto_accept_counts[r];
  }
  mrs_auto_commit_cfg = (const MultiReqAutoCommitExt *)0;
}

AIAH_API void model_forward_batch_multi_req_spec(const MultiReqSpecPlan *plan,
                                                 float *logits_out,
                                                 uint32_t *argmax_out,
                                                 uint32_t *nan_mask) {
  model_forward_batch_multi_req_spec_impl(
      plan, logits_out, argmax_out, nan_mask,
      (const MultiReqAutoCommitExt *)0, (uint32_t *)0, (int *)0);
}

AIAH_API void model_forward_batch_multi_req_spec_autocommit(
    const MultiReqSpecPlan *plan, uint32_t *argmax_out, uint32_t *nan_mask,
    const MultiReqAutoCommitExt *ac_cfg, uint32_t *accept_counts_out,
    int *did_commit_out) {
  model_forward_batch_multi_req_spec_impl(plan, (float *)0, argmax_out,
                                          nan_mask, ac_cfg, accept_counts_out,
                                          did_commit_out);
}

static void deltanet_multireq_spec_commit_worker(unsigned tid) {
  const MultiReqSpecPlan *plan = &mrs_last_plan;
  const uint32_t *accept_counts = mrs_commit_counts;
  unsigned nw = ap_workers + 1u;
  const size_t row_bytes = QWEN_SSM_CONV_DIM * sizeof(float);

  for (unsigned r = 0u; r < plan->n_reqs; r++) {
    unsigned steps = accept_counts[r];
    if (steps == 0u)
      continue;
    unsigned off = plan->token_offsets[r];
    unsigned slot_idx = plan->slot_ids[r] - 1u;
    uint8_t *slot_dn = ram_slot_dn[slot_idx];

    for (unsigned lin = tid; lin < QWEN_LIN_LAYERS; lin += nw) {
      float *cs = (float *)(slot_dn + QWEN_DN_STATE_BYTES) +
                  (size_t)lin * (QWEN_SSM_CONV_K - 1u) * QWEN_SSM_CONV_DIM;
      float *cs0 = cs;
      float *cs1 = cs + QWEN_SSM_CONV_DIM;
      float *cs2 = cs + QWEN_SSM_CONV_DIM * 2u;
      const float *raw_base =
          spec_qkv_raw_bank[0] +
          ((size_t)lin * QWEN_SPEC_SAVE_SLOTS + (size_t)off) * QWEN_SSM_CONV_DIM;
      if (steps == 1u) {
        copy_bytes_single(cs0, cs1, row_bytes);
        copy_bytes_single(cs1, cs2, row_bytes);
        copy_bytes_single(cs2, raw_base, row_bytes);
      } else if (steps == 2u) {
        copy_bytes_single(cs0, cs2, row_bytes);
        copy_bytes_single(cs1, raw_base, row_bytes);
        copy_bytes_single(cs2, raw_base + QWEN_SSM_CONV_DIM, row_bytes);
      } else {
        copy_bytes_single(cs0,
                          raw_base + (size_t)(steps - 3u) * QWEN_SSM_CONV_DIM,
                          row_bytes);
        copy_bytes_single(cs1,
                          raw_base + (size_t)(steps - 2u) * QWEN_SSM_CONV_DIM,
                          row_bytes);
        copy_bytes_single(cs2,
                          raw_base + (size_t)(steps - 1u) * QWEN_SSM_CONV_DIM,
                          row_bytes);
      }
    }

    unsigned total_pairs = QWEN_LIN_LAYERS * QWEN_SSM_K_HEADS;
    for (unsigned idx = tid; idx < total_pairs; idx += nw) {
      unsigned lin = idx >> 4;
      unsigned kh = idx & (QWEN_SSM_K_HEADS - 1u);
      unsigned h0 = kh;
      unsigned h1 = kh + QWEN_SSM_K_HEADS;
      float *layer_state =
          (float *)slot_dn +
          (size_t)lin * QWEN_SSM_V_HEADS * QWEN_SSM_STATE * QWEN_SSM_STATE;
      const float *layer_conv =
          spec_qkv_conv_bank[0] +
          (size_t)lin * QWEN_SPEC_SAVE_SLOTS * QWEN_SPEC_CONV_DIM;
      float *M0 = layer_state + (size_t)h0 * QWEN_SSM_STATE * QWEN_SSM_STATE;
      float *M1 = layer_state + (size_t)h1 * QWEN_SSM_STATE * QWEN_SSM_STATE;
      float dummy_out[QWEN_SSM_STATE] __attribute__((aligned(64)));
      for (unsigned k = 0u; k < steps; k++) {
        unsigned b = off + k;
        const float *kv_all = layer_conv + (size_t)b * QWEN_SPEC_CONV_DIM;
        const float *k_all = kv_all;
        const float *v_all = kv_all + QWEN_SSM_KEY_DIM;
        const float *kh_p = k_all + kh * QWEN_SSM_STATE;
        deltanet_step_head(M0, M0, kh_p, kh_p, v_all + h0 * QWEN_SSM_STATE,
                           spec_gexp_save[0][lin][b][h0],
                           spec_beta_save[0][lin][b][h0], dummy_out);
        deltanet_step_head(M1, M1, kh_p, kh_p, v_all + h1 * QWEN_SSM_STATE,
                           spec_gexp_save[0][lin][b][h1],
                           spec_beta_save[0][lin][b][h1], dummy_out);
      }
    }
  }
}

// Commits `accept_counts[r]` (0..token_counts[r]) accepted tokens per request
// from the preceding `model_forward_batch_multi_req_spec()` wave into each
// request's RAM slot DeltaNet state (clean rollback when accept_counts[r] <
// token_counts[r], full commit when accept_counts[r] == token_counts[r]).
AIAH_API void model_multireq_spec_commit(const uint32_t *accept_counts) {
  if (!accept_counts || mrs_last_plan.n_reqs == 0u)
    fail();
  for (uint32_t r = 0u; r < mrs_last_plan.n_reqs; r++) {
    if (accept_counts[r] > mrs_last_plan.token_counts[r])
      fail();
  }
  mrs_commit_counts = accept_counts;
  run_parallel_tid(deltanet_multireq_spec_commit_worker);
}
#endif // AIAH_ENABLE_BATCH_PREFILL

#else // !AIAH_DEF_QWEN35
extern void model_index(void);
extern void model_fault_weights(void);
extern void model_init_cache(uintptr_t storage_base, size_t storage_capacity,
                             unsigned ctx);
extern void model_checkpoint(int restore);
extern void model_checkpoint_slot(int restore, unsigned slot, unsigned tokens);
extern void model_checkpoint_slot_kv_only(unsigned slot, unsigned tokens);
extern void deltanet_step_head(const float *M_src, float *M_dst,
                               const float *qh, const float *kh_p,
                               const float *vh, float g_exp, float beta,
                               float *out_h);
#if AIAH_ENABLE_BATCH_PREFILL
extern void deltanet_step_head_batch_strip_scalar(
    const float *M_src, float *M_dst, float *M_cp0, float *M_cp1,
    const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE], const float (*v_pack)[QWEN_SSM_STATE],
    unsigned h, unsigned b0, unsigned n_tok);
#ifndef AIAH_HOST_TEST
extern void deltanet_step_head_batch_strip_avx2(
    const float *M_src, float *M_dst, float *M_cp0, float *M_cp1, int nt_store,
    const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE], const float (*v_pack)[QWEN_SSM_STATE],
    float (*out_pack)[QWEN_SSM_STATE], unsigned h, unsigned b0, unsigned n_tok);
extern void deltanet_step_head_batch_strip_avx512(
    const float *M_src, float *M_dst, float *M_cp0, float *M_cp1, int nt_store,
    const float (*q_pack)[QWEN_SSM_STATE],
    const float (*k_pack)[QWEN_SSM_STATE], const float (*v_pack)[QWEN_SSM_STATE],
    float (*out_pack)[QWEN_SSM_STATE], unsigned h, unsigned b0, unsigned n_tok);
#endif
#endif
#ifndef AIAH_HOST_TEST
extern float dot_f32_f16_avx2(const float *q, const uint16_t *k);
extern void axpy_f16_avx2(float *out, const uint16_t *v, float w);
extern void dot4_f32_f16_avx512(const float *q0, const float *q1,
                                const float *q2, const float *q3,
                                const uint16_t *k, float *d0, float *d1,
                                float *d2, float *d3);
extern void accum4_v_gated_f16_avx512(float *o0, float *o1, float *o2,
                                      float *o3, const uint16_t *v_head,
                                      const float *sc0, const float *sc1,
                                      const float *sc2, const float *sc3,
                                      float inv0, float inv1, float inv2,
                                      float inv3, const float *g0,
                                      const float *g1, const float *g2,
                                      const float *g3, unsigned len);
extern void accum4_v_gated_split_f16_avx512(
    float *o0, float *o1, float *o2, float *o3, const uint16_t *v_shared_head,
    const uint16_t *v_priv_head, unsigned prefix_len, const float *sc0,
    const float *sc1, const float *sc2, const float *sc3, float inv0,
    float inv1, float inv2, float inv3, const float *g0, const float *g1,
    const float *g2, const float *g3, unsigned len);
extern float exp_sub_sum_avx512(float *sc, unsigned len, float max_s);
extern void f32_to_f16_avx512(uint16_t *dst, const float *src, unsigned n);
extern void apply_rope_heads_avx512(float *vec, unsigned n_heads,
                                    const float *cos_t, const float *sin_t);
extern void dot4_f32_f16_avx2(const float *q0, const float *q1, const float *q2,
                              const float *q3, const uint16_t *k, float *d0,
                              float *d1, float *d2, float *d3);
extern float exp_sub_sum_avx2(float *sc, unsigned len, float max_s);
extern void accum2_v_gated_f16_avx2(float *o0, float *o1,
                                    const uint16_t *v_head, const float *sc0,
                                    const float *sc1, float inv0, float inv1,
                                    const float *g0, const float *g1,
                                    unsigned len);
extern void accum4_v_gated_f16_avx2(float *o0, float *o1, float *o2, float *o3,
                                    const uint16_t *v_head, const float *sc0,
                                    const float *sc1, const float *sc2,
                                    const float *sc3, float inv0, float inv1,
                                    float inv2, float inv3, const float *g0,
                                    const float *g1, const float *g2,
                                    const float *g3, unsigned len);
extern void accum4_v_gated_split_f16_avx2(
    float *o0, float *o1, float *o2, float *o3, const uint16_t *v_shared_head,
    const uint16_t *v_priv_head, unsigned prefix_len, const float *sc0,
    const float *sc1, const float *sc2, const float *sc3, float inv0,
    float inv1, float inv2, float inv3, const float *g0, const float *g1,
    const float *g2, const float *g3, unsigned len);
extern void f32_to_f16_avx2(uint16_t *dst, const float *src, unsigned n);
extern void apply_rope_heads_avx2(float *vec, unsigned n_heads,
                                  const float *cos_t, const float *sin_t);
#endif
extern void conv1d_silu_128_local(const float *cw, const float *s0_in,
                                  const float *s1_in, const float *s2_in,
                                  float *s0_out, float *s1_out, float *s2_out,
                                  const float *qkv, unsigned ch_start,
                                  float *dst_local);
extern void model_forward(unsigned token, unsigned pos, int compute_logits);
#if AIAH_ENABLE_BATCH_PREFILL
extern void conv1d_silu_batch_slice(const float *cw, const float *s0_in,
                                    const float *s1_in, const float *s2_in,
                                    float *s0_out, float *s1_out, float *s2_out,
                                    float *s0_cm, float *s1_cm, float *s2_cm,
                                    unsigned start, unsigned end,
                                    unsigned batch_n);
extern void model_forward_batch(const unsigned *tokens, unsigned batch_n,
                                unsigned start_pos);
extern void model_forward_batch_last_logits_cp(const unsigned *tokens,
                                               unsigned batch_n,
                                               unsigned start_pos,
                                               unsigned cp_rel, int save_slot0,
                                               unsigned save_ram_slot);
extern void model_forward_batch_last_logits(const unsigned *tokens,
                                            unsigned batch_n,
                                            unsigned start_pos);
extern void model_dn_flush_pending(void);
extern void model_spec_commit_full(void);
extern void model_spec_rollback(unsigned accept_steps);
extern void model_forward_batch_spec(const unsigned *tokens, unsigned batch_n,
                                     unsigned start_pos, unsigned *argmax_out,
                                     int *nan_out, float *slot0_logits,
                                     int ignore_eos,
                                     const unsigned *draft_tokens,
                                     unsigned prune_start, unsigned prune_end,
                                     int skip_slot0_lm,
                                     float *slot0_best_val_out);
extern void model_multireq_reset_slot(unsigned slot_id);
extern void model_multireq_snapshot_dn_slot(unsigned slot_id);
extern void model_forward_batch_multi_req(const MultiReqBatchPlan *plan,
                                          float *logits_out,
                                          uint32_t *argmax_out,
                                          uint32_t *nan_mask);
extern void model_forward_batch_multi_req_spec(const MultiReqSpecPlan *plan,
                                               float *logits_out,
                                               uint32_t *argmax_out,
                                               uint32_t *nan_mask);
extern void model_forward_batch_multi_req_spec_autocommit(
    const MultiReqSpecPlan *plan, uint32_t *argmax_out, uint32_t *nan_mask,
    const MultiReqAutoCommitExt *ac_cfg, uint32_t *accept_counts_out,
    int *did_commit_out);
extern void model_multireq_spec_commit(const uint32_t *accept_counts);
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
#endif // AIAH_DEF_QWEN35

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#endif
