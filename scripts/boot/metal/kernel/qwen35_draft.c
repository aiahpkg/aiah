#ifndef AIAH_METAL_KERNEL_QWEN35_DRAFT_C
#define AIAH_METAL_KERNEL_QWEN35_DRAFT_C

#include "qwen35.c"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL

// Companion small draft model: Qwen3.5-0.8B-Q6_K (639,029,504 B)
//   - 24 layers: 18 Gated DeltaNet (1:1 V:K, 16 heads) + 6 Full GQA (8 Q / 2 KV)
//   - hidden=1024, ffn=3584, vocab=248320 (shared tokenizer with Qwen3.5-4B)
//   - Contiguous Top-15,344 in-place + 9 special + up to 1,024 dynamic prompt/
//     output shortlist LM head (zero 13 MB boot copy)
//   - Reuses 4B's BSS scratch buffers (< 16 KiB BSS overhead) and allocates
//     KV/DeltaNet/replay/shortlist/8x-RAM-slot state inside DRAFT_CACHE_BASE.
enum {
  DRAFT_HIDDEN = 1024,
  DRAFT_LAYERS = 24,
  DRAFT_FFN = 3584,
  DRAFT_VOCAB = 248320,
  DRAFT_FULL_INTERVAL = 4,
  DRAFT_FULL_LAYERS = 6,
  DRAFT_LIN_LAYERS = 18,
  DRAFT_HEADS = 8,
  DRAFT_KV_HEADS = 2,
  DRAFT_HEAD_DIM = 256,
  DRAFT_KV_DIM = DRAFT_KV_HEADS * DRAFT_HEAD_DIM, // 512
  DRAFT_ROPE_DIM = 64,
  DRAFT_ROPE_HALF = DRAFT_ROPE_DIM / 2,           // 32
  DRAFT_SSM_CONV_K = 4,
  DRAFT_SSM_STATE = 128,
  DRAFT_SSM_K_HEADS = 16,
  DRAFT_SSM_V_HEADS = 16,                         // 1:1 V:K ratio
  DRAFT_SSM_KEY_DIM = DRAFT_SSM_K_HEADS * DRAFT_SSM_STATE, // 2048
  DRAFT_SSM_VAL_DIM = DRAFT_SSM_V_HEADS * DRAFT_SSM_STATE, // 2048
  DRAFT_SSM_CONV_DIM = DRAFT_SSM_KEY_DIM * 2 + DRAFT_SSM_VAL_DIM, // 6144
  DRAFT_SHORTLIST_BASE = 15344,
  DRAFT_SPECIAL_COUNT = 9,
  DRAFT_DYN_CAP = 1024,
  DRAFT_DYN_TOTAL_MAX = DRAFT_SPECIAL_COUNT + DRAFT_DYN_CAP, // 1033
  DRAFT_DYN_SLOTS = 1040,
  DRAFT_EMBD_ROW_BYTES = (DRAFT_HIDDEN / 256) * 210,         // 840 B
  DRAFT_BITMAP_BYTES = (DRAFT_VOCAB + 7) / 8,                // 31040 B
  DRAFT_SPEC_MAX_K = 12,
  DRAFT_RAM_CACHE_SLOTS = QWEN_RAM_CACHE_SLOTS,              // 8
  DRAFT_RAM_CACHE_MAX_TOKENS = QWEN_RAM_CACHE_MAX_TOKENS,    // 1024
};

#define DRAFT_DN_STATE_ELEMS                                                   \
  ((size_t)DRAFT_LIN_LAYERS * DRAFT_SSM_V_HEADS * DRAFT_SSM_STATE *            \
   DRAFT_SSM_STATE)
#define DRAFT_DN_CONV_ELEMS                                                    \
  ((size_t)DRAFT_LIN_LAYERS * (DRAFT_SSM_CONV_K - 1) * DRAFT_SSM_CONV_DIM)
#define DRAFT_DN_STATE_BYTES (DRAFT_DN_STATE_ELEMS * sizeof(float))
#define DRAFT_DN_CONV_BYTES (DRAFT_DN_CONV_ELEMS * sizeof(float))
#define DRAFT_CHECKPOINT_BYTES (DRAFT_DN_STATE_BYTES + DRAFT_DN_CONV_BYTES)
#define DRAFT_SPEC_QKV_BYTES                                                   \
  ((size_t)DRAFT_LIN_LAYERS * DRAFT_SPEC_MAX_K * DRAFT_SSM_CONV_DIM *          \
   sizeof(float))
#define DRAFT_SPEC_SCALAR_BYTES                                                \
  ((size_t)DRAFT_LIN_LAYERS * DRAFT_SPEC_MAX_K * DRAFT_SSM_V_HEADS *           \
   sizeof(float))
#define DRAFT_RAM_SLOT_KV_STRIDE                                               \
  ((size_t)DRAFT_RAM_CACHE_MAX_TOKENS * DRAFT_KV_DIM * sizeof(uint16_t))
#define DRAFT_RAM_SLOT_KV_BYTES                                                \
  ((size_t)DRAFT_FULL_LAYERS * 2u * DRAFT_RAM_SLOT_KV_STRIDE)
#define DRAFT_RAM_SLOT_BYTES (DRAFT_RAM_SLOT_KV_BYTES + DRAFT_CHECKPOINT_BYTES)

static const uint32_t draft_special_tokens[DRAFT_SPECIAL_COUNT] = {
    248044u, 248045u, 248046u, 248058u, 248059u,
    248066u, 248067u, 248068u, 248069u,
};

static int draft_enabled;
static QwenLayer draft_layers[DRAFT_LAYERS];
static Tensor draft_embeddings;
static Tensor draft_output_norm;
static const uint8_t *draft_weights_base;

// Runtime buffers allocated inside DRAFT_CACHE_BASE (9..10 GiB).
static uint16_t *draft_kv_keys[DRAFT_FULL_LAYERS];
static uint16_t *draft_kv_vals[DRAFT_FULL_LAYERS];
static uint8_t *draft_dn_ckpt_ptr;
static float *draft_dn_state_live;
static float *draft_dn_conv_live;
static float *draft_dn_state_spec;
static float *draft_dn_conv_spec;
static const float *draft_dn_restore_state_src;
static const float *draft_dn_restore_conv_src;
static float *draft_attn_scores;
static float *draft_spec_qkv_raw;
static float *draft_spec_qkv_conv;
static float *draft_spec_beta_save;
static float *draft_spec_gexp_save;
static uint8_t *draft_dyn_rows;
static uint32_t *draft_dyn_ids;
static uint8_t *draft_dyn_bitmap;
static uint8_t *draft_ram_slot_kv[DRAFT_RAM_CACHE_SLOTS];
static uint8_t *draft_ram_slot_dn[DRAFT_RAM_CACHE_SLOTS];
static unsigned draft_ram_slot_tokens[DRAFT_RAM_CACHE_SLOTS];
static int draft_ram_cache_ready;

static unsigned draft_active_context;
static unsigned draft_dyn_count;
static unsigned draft_pos;
static unsigned draft_last_k_drafted;
static unsigned draft_last_base_pos;
static int draft_state_dirty;

static inline uintptr_t draft_align64(uintptr_t ptr) {
  return (ptr + 63u) & ~(uintptr_t)63u;
}

static inline float *draft_spec_beta_ptr(unsigned lin, unsigned slot) {
  return draft_spec_beta_save +
         ((size_t)lin * DRAFT_SPEC_MAX_K + slot) * DRAFT_SSM_V_HEADS;
}

static inline float *draft_spec_gexp_ptr(unsigned lin, unsigned slot) {
  return draft_spec_gexp_save +
         ((size_t)lin * DRAFT_SPEC_MAX_K + slot) * DRAFT_SSM_V_HEADS;
}

// ---------------------------------------------------------------------------
// Adaptive K and reasoning-budget clamping helpers
// ---------------------------------------------------------------------------
static inline unsigned draft_clamp_k(unsigned k_want, unsigned max_k_cap,
                                     unsigned in_thinking_flag,
                                     unsigned end_think_tok,
                                     unsigned r_budget, unsigned r_tokens) {
  unsigned cap = max_k_cap;
  if (cap > DRAFT_SPEC_MAX_K)
    cap = DRAFT_SPEC_MAX_K;
  if (in_thinking_flag && end_think_tok > 0u) {
    if (r_tokens >= r_budget || r_budget - r_tokens <= 1u)
      return 0u;
    unsigned r_cap = r_budget - r_tokens - 1u;
    if (r_cap < cap)
      cap = r_cap;
  }
  return k_want > cap ? cap : k_want;
}

static inline unsigned draft_update_adaptive_k(unsigned cur_k,
                                               unsigned drafted_k,
                                               unsigned accepted_k) {
  if (accepted_k >= drafted_k && drafted_k >= cur_k) {
    if (cur_k < 10u)
      return cur_k + 1u;
  } else if (accepted_k <= 1u) {
    return 3u;
  }
  return cur_k;
}

static inline void draft_invalidate_slot(unsigned slot) {
  if (draft_ram_cache_ready && slot >= 1u && slot <= DRAFT_RAM_CACHE_SLOTS)
    draft_ram_slot_tokens[slot - 1u] = 0u;
}

// ---------------------------------------------------------------------------
// Non-fatal GGUF indexing & validation for Qwen3.5-0.8B
// ---------------------------------------------------------------------------
static int draft_register_tensor(const char *name, Tensor t) {
#define D_BIND_W(key, dest)                                                    \
  if (str_equals(name, key ".weight")) {                                       \
    dest = t;                                                                  \
    return 1;                                                                  \
  }
#define D_BIND_EXACT(key, dest)                                                \
  if (str_equals(name, key)) {                                                 \
    dest = t;                                                                  \
    return 1;                                                                  \
  }
  if (name[0] == 'b' && name[1] == 'l' && name[2] == 'k' && name[3] == '.') {
    name += 4;
    unsigned n = 0;
    if (*name < '0' || *name > '9')
      return 0;
    while (*name >= '0' && *name <= '9')
      n = n * 10u + (unsigned)(*name++ - '0');
    if (*name++ != '.' || n >= DRAFT_LAYERS)
      return 0;
    QwenLayer *l = &draft_layers[n];
    D_BIND_W("attn_norm", l->attn_norm);
    D_BIND_W("post_attention_norm", l->post_attention_norm);
    D_BIND_W("ffn_gate", l->ffn_gate);
    D_BIND_W("ffn_up", l->ffn_up);
    D_BIND_W("ffn_down", l->ffn_down);
    D_BIND_W("attn_q", l->attn_q);
    D_BIND_W("attn_q_norm", l->attn_q_norm);
    D_BIND_W("attn_k", l->attn_k);
    D_BIND_W("attn_k_norm", l->attn_k_norm);
    D_BIND_W("attn_v", l->attn_v);
    D_BIND_W("attn_output", l->attn_output);
    D_BIND_W("attn_qkv", l->attn_qkv);
    D_BIND_W("attn_gate", l->attn_gate);
    D_BIND_W("ssm_conv1d", l->ssm_conv1d);
    D_BIND_EXACT("ssm_dt.bias", l->ssm_dt);
    D_BIND_EXACT("ssm_a", l->ssm_a);
    D_BIND_W("ssm_beta", l->ssm_beta);
    D_BIND_W("ssm_alpha", l->ssm_alpha);
    D_BIND_W("ssm_norm", l->ssm_norm);
    D_BIND_W("ssm_out", l->ssm_out);
  } else {
    D_BIND_W("token_embd", draft_embeddings);
    D_BIND_W("output_norm", draft_output_norm);
  }
#undef D_BIND_W
#undef D_BIND_EXACT
  return 0;
}

static int draft_check_tensor(Tensor t, uint32_t width, uint32_t rows,
                              int allow_f32, int allow_q8_0, int allow_q6_k,
                              uint64_t data_bytes) {
  if (t.width != width || t.rows != rows)
    return 0;
  int ok_type = (allow_f32 && t.type == GGML_TYPE_F32) ||
                (allow_q8_0 && t.type == GGML_TYPE_Q8_0) ||
                (allow_q6_k && t.type == GGML_TYPE_Q6_K);
  if (!ok_type)
    return 0;
  size_t rb = tensor_row_bytes_safe(t.width, t.type);
  if (!rb)
    return 0;
  uint64_t need = (uint64_t)t.rows * (uint64_t)rb;
  if (t.offset > data_bytes || need > data_bytes - t.offset)
    return 0;
  return 1;
}

static int draft_index(const uint8_t *base, uint64_t bytes) {
  draft_enabled = 0;
  draft_weights_base = (const uint8_t *)0;
  if (!base || bytes < 64ull || bytes > 0x40000000ull)
    return 0;

  memset(draft_layers, 0, sizeof(draft_layers));
  memset(&draft_embeddings, 0, sizeof(draft_embeddings));
  memset(&draft_output_norm, 0, sizeof(draft_output_norm));

  GgufReader r = {.mem = base, .total_bytes = bytes, .cursor = 0, .err = 0};
  if (gguf_r_u32(&r) != 0x46554747u || gguf_r_u32(&r) != 3u)
    return 0;
  uint64_t nt = gguf_r_u64(&r);
  uint64_t nk = gguf_r_u64(&r);
  if (r.err || !nt || nt > 4096ull || nk > 4096ull)
    return 0;

  for (uint64_t i = 0; i < nk && !r.err; i++) {
    uint32_t klen;
    (void)gguf_r_string_pos(&r, &klen);
    uint32_t type = gguf_r_u32(&r);
    gguf_r_skip(&r, type);
  }
  if (r.err)
    return 0;

  for (uint64_t i = 0; i < nt && !r.err; i++) {
    uint32_t len;
    uint64_t at = gguf_r_string_pos(&r, &len);
    char name[96];
    if (r.err || !len || len >= sizeof(name))
      return 0;
    for (uint32_t j = 0; j < len; j++)
      name[j] = (char)base[at + j];
    name[len] = 0;
    uint32_t dims = gguf_r_u32(&r);
    if (r.err || (dims != 1u && dims != 2u))
      return 0;
    Tensor t = {0};
    t.width = (uint32_t)gguf_r_u64(&r);
    t.rows = dims == 2u ? (uint32_t)gguf_r_u64(&r) : 1u;
    t.type = gguf_r_u32(&r);
    t.offset = gguf_r_u64(&r);
    if (r.err || !draft_register_tensor(name, t))
      return 0;
  }
  if (r.err)
    return 0;

  uint64_t data_off = (r.cursor + 31ull) & ~31ull;
  if (data_off > bytes)
    return 0;
  uint64_t data_bytes = bytes - data_off;

  if (!draft_check_tensor(draft_embeddings, DRAFT_HIDDEN, DRAFT_VOCAB, 0, 0, 1,
                          data_bytes) ||
      !draft_check_tensor(draft_output_norm, DRAFT_HIDDEN, 1u, 1, 0, 0,
                          data_bytes))
    return 0;

  for (unsigned il = 0u; il < DRAFT_LAYERS; il++) {
    const QwenLayer *l = &draft_layers[il];
    if (!draft_check_tensor(l->attn_norm, DRAFT_HIDDEN, 1u, 1, 0, 0,
                            data_bytes) ||
        !draft_check_tensor(l->post_attention_norm, DRAFT_HIDDEN, 1u, 1, 0, 0,
                            data_bytes) ||
        !draft_check_tensor(l->ffn_gate, DRAFT_HIDDEN, DRAFT_FFN, 0, 0, 1,
                            data_bytes) ||
        !draft_check_tensor(l->ffn_up, DRAFT_HIDDEN, DRAFT_FFN, 0, 0, 1,
                            data_bytes) ||
        !draft_check_tensor(l->ffn_down, DRAFT_FFN, DRAFT_HIDDEN, 0, 0, 1,
                            data_bytes))
      return 0;

    if (qwen_is_full_layer(il)) {
      if (!draft_check_tensor(l->attn_q, DRAFT_HIDDEN,
                              DRAFT_HEADS * DRAFT_HEAD_DIM * 2u, 0, 0, 1,
                              data_bytes) ||
          !draft_check_tensor(l->attn_k, DRAFT_HIDDEN, DRAFT_KV_DIM, 0, 0, 1,
                              data_bytes) ||
          !draft_check_tensor(l->attn_v, DRAFT_HIDDEN, DRAFT_KV_DIM, 0, 0, 1,
                              data_bytes) ||
          !draft_check_tensor(l->attn_q_norm, DRAFT_HEAD_DIM, 1u, 1, 0, 0,
                              data_bytes) ||
          !draft_check_tensor(l->attn_k_norm, DRAFT_HEAD_DIM, 1u, 1, 0, 0,
                              data_bytes) ||
          !draft_check_tensor(l->attn_output, DRAFT_HEADS * DRAFT_HEAD_DIM,
                              DRAFT_HIDDEN, 0, 0, 1, data_bytes))
        return 0;
    } else {
      if (!draft_check_tensor(l->attn_qkv, DRAFT_HIDDEN, DRAFT_SSM_CONV_DIM, 0,
                              0, 1, data_bytes) ||
          !draft_check_tensor(l->attn_gate, DRAFT_HIDDEN, DRAFT_SSM_VAL_DIM, 0,
                              0, 1, data_bytes) ||
          !draft_check_tensor(l->ssm_alpha, DRAFT_HIDDEN, DRAFT_SSM_V_HEADS, 0,
                              1, 0, data_bytes) ||
          !draft_check_tensor(l->ssm_beta, DRAFT_HIDDEN, DRAFT_SSM_V_HEADS, 0,
                              1, 0, data_bytes) ||
          !draft_check_tensor(l->ssm_conv1d, DRAFT_SSM_CONV_K,
                              DRAFT_SSM_CONV_DIM, 1, 0, 0, data_bytes) ||
          !draft_check_tensor(l->ssm_dt, DRAFT_SSM_V_HEADS, 1u, 1, 0, 0,
                              data_bytes) ||
          !draft_check_tensor(l->ssm_a, DRAFT_SSM_V_HEADS, 1u, 1, 0, 0,
                              data_bytes) ||
          !draft_check_tensor(l->ssm_norm, DRAFT_SSM_STATE, 1u, 1, 0, 0,
                              data_bytes) ||
          !draft_check_tensor(l->ssm_out, DRAFT_SSM_VAL_DIM, DRAFT_HIDDEN, 0, 1,
                              1, data_bytes))
        return 0;
    }
  }

  draft_weights_base = base + data_off;
  draft_enabled = 1;
  return 1;
}

// ---------------------------------------------------------------------------
// Dynamic prompt + output shortlist management (O(1) bitmap dedup)
// ---------------------------------------------------------------------------
static void draft_dyn_reset(void) {
  if (!draft_enabled || !draft_dyn_bitmap)
    return;
  zero_bytes_single(draft_dyn_bitmap, DRAFT_BITMAP_BYTES);
  for (unsigned i = 0u; i < DRAFT_SPECIAL_COUNT; i++) {
    uint32_t tok = draft_special_tokens[i];
    draft_dyn_bitmap[tok >> 3] |= (uint8_t)(1u << (tok & 7u));
  }
  draft_dyn_count = DRAFT_SPECIAL_COUNT;
}

static inline void draft_dyn_add_token(uint32_t tok) {
  if (!draft_enabled || tok < DRAFT_SHORTLIST_BASE || tok >= DRAFT_VOCAB)
    return;
  if (draft_dyn_count >= DRAFT_DYN_TOTAL_MAX)
    return;
  uint32_t byte_i = tok >> 3;
  uint8_t bit = (uint8_t)(1u << (tok & 7u));
  if (draft_dyn_bitmap[byte_i] & bit)
    return;
  draft_dyn_bitmap[byte_i] |= bit;
  const uint8_t *src = draft_weights_base + draft_embeddings.offset +
                       (size_t)tok * DRAFT_EMBD_ROW_BYTES;
  uint8_t *dst = draft_dyn_rows + (size_t)draft_dyn_count * DRAFT_EMBD_ROW_BYTES;
  copy_bytes_single(dst, src, DRAFT_EMBD_ROW_BYTES);
  draft_dyn_ids[draft_dyn_count] = tok;
  draft_dyn_count++;
}

static int draft_init_cache(uintptr_t storage_base, size_t storage_capacity,
                            unsigned ctx) {
  if (!draft_enabled)
    return 0;
  uintptr_t end_limit = storage_base + storage_capacity;
  uintptr_t ptr = draft_align64(storage_base);
  size_t kv_per = (size_t)ctx * DRAFT_KV_DIM * sizeof(uint16_t);

  for (unsigned i = 0u; i < DRAFT_FULL_LAYERS; i++) {
    draft_kv_keys[i] = (uint16_t *)ptr;
    ptr = draft_align64(ptr + kv_per);
    draft_kv_vals[i] = (uint16_t *)ptr;
    ptr = draft_align64(ptr + kv_per);
  }
  draft_dn_ckpt_ptr = (uint8_t *)ptr;
  ptr = draft_align64(ptr + DRAFT_CHECKPOINT_BYTES);
  draft_dn_state_live = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_DN_STATE_BYTES);
  draft_dn_conv_live = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_DN_CONV_BYTES);
  draft_dn_state_spec = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_DN_STATE_BYTES);
  draft_dn_conv_spec = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_DN_CONV_BYTES);
  draft_attn_scores = (float *)ptr;
  ptr = draft_align64(ptr + (size_t)DRAFT_HEADS * (size_t)ctx * sizeof(float));
  draft_spec_qkv_raw = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_SPEC_QKV_BYTES);
  draft_spec_qkv_conv = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_SPEC_QKV_BYTES);
  draft_spec_beta_save = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_SPEC_SCALAR_BYTES);
  draft_spec_gexp_save = (float *)ptr;
  ptr = draft_align64(ptr + DRAFT_SPEC_SCALAR_BYTES);
  draft_dyn_rows = (uint8_t *)ptr;
  ptr = draft_align64(ptr + (size_t)DRAFT_DYN_SLOTS * DRAFT_EMBD_ROW_BYTES);
  draft_dyn_ids = (uint32_t *)ptr;
  ptr = draft_align64(ptr + (size_t)DRAFT_DYN_SLOTS * sizeof(uint32_t));
  draft_dyn_bitmap = (uint8_t *)ptr;
  ptr = draft_align64(ptr + DRAFT_BITMAP_BYTES);

  if (ptr > end_limit) {
    draft_enabled = 0;
    return 0;
  }

  draft_active_context = ctx;
  draft_dn_restore_state_src = (const float *)0;
  draft_dn_restore_conv_src = (const float *)0;
  draft_pos = 0u;
  draft_last_k_drafted = 0u;
  draft_last_base_pos = 0u;
  draft_state_dirty = 0;

  // Optional 8 in-RAM prefix cache slots (demand-paged; zero cost if unused).
  size_t slots_need = (size_t)DRAFT_RAM_CACHE_SLOTS *
                      (draft_align64(DRAFT_RAM_SLOT_KV_BYTES) +
                       draft_align64(DRAFT_CHECKPOINT_BYTES));
  if (ptr + slots_need <= end_limit) {
    for (unsigned s = 0u; s < DRAFT_RAM_CACHE_SLOTS; s++) {
      draft_ram_slot_kv[s] = (uint8_t *)ptr;
      ptr = draft_align64(ptr + DRAFT_RAM_SLOT_KV_BYTES);
      draft_ram_slot_dn[s] = (uint8_t *)ptr;
      ptr = draft_align64(ptr + DRAFT_CHECKPOINT_BYTES);
      draft_ram_slot_tokens[s] = 0u;
    }
    draft_ram_cache_ready = 1;
  } else {
    draft_ram_cache_ready = 0;
  }

  // Pre-pack the 9 fixed special token rows once at boot into slots 0..8.
  for (unsigned i = 0u; i < DRAFT_SPECIAL_COUNT; i++) {
    uint32_t tok = draft_special_tokens[i];
    const uint8_t *src = draft_weights_base + draft_embeddings.offset +
                         (size_t)tok * DRAFT_EMBD_ROW_BYTES;
    copy_bytes_single(draft_dyn_rows + (size_t)i * DRAFT_EMBD_ROW_BYTES, src,
                      DRAFT_EMBD_ROW_BYTES);
    draft_dyn_ids[i] = tok;
  }
  draft_dyn_reset();

  zero_checkpoint_bytes(draft_dn_state_live, DRAFT_DN_STATE_BYTES);
  zero_checkpoint_bytes(draft_dn_conv_live, DRAFT_DN_CONV_BYTES);
  return 1;
}

static void draft_reset_state(void) {
  if (!draft_enabled)
    return;
  draft_dn_restore_state_src = (const float *)0;
  draft_dn_restore_conv_src = (const float *)0;
  if (draft_state_dirty || draft_pos > 0u) {
    zero_checkpoint_bytes(draft_dn_state_live, DRAFT_DN_STATE_BYTES);
    zero_checkpoint_bytes(draft_dn_conv_live, DRAFT_DN_CONV_BYTES);
    draft_state_dirty = 0;
  }
  draft_pos = 0u;
  draft_last_k_drafted = 0u;
  draft_last_base_pos = 0u;
}

// ---------------------------------------------------------------------------
// Parallel weight faulting (layers + Pass-1 shortlist rows 0..15343 only)
// ---------------------------------------------------------------------------
static void draft_fault_worker(void) {
  unsigned total = 1u + DRAFT_LAYERS;
  for (;;) {
    unsigned i = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (i >= total)
      break;
    if (i == 0u) {
      size_t shortlist_bytes =
          (size_t)DRAFT_SHORTLIST_BASE * DRAFT_EMBD_ROW_BYTES;
      const volatile uint8_t *p = draft_weights_base + draft_embeddings.offset;
      for (size_t off = 0; off < shortlist_bytes; off += 2097152u)
        (void)p[off];
      (void)p[shortlist_bytes - 1u];
      fault_tensor(draft_output_norm);
      continue;
    }
    unsigned li = i - 1u;
    const QwenLayer *l = &draft_layers[li];
    fault_tensor(l->attn_norm);
    fault_tensor(l->post_attention_norm);
    if (qwen_is_full_layer(li)) {
      fault_tensor(l->attn_q);
      fault_tensor(l->attn_k);
      fault_tensor(l->attn_v);
      fault_tensor(l->attn_q_norm);
      fault_tensor(l->attn_k_norm);
      fault_tensor(l->attn_output);
    } else {
      fault_tensor(l->attn_qkv);
      fault_tensor(l->attn_gate);
      fault_tensor(l->ssm_beta);
      fault_tensor(l->ssm_alpha);
      fault_tensor(l->ssm_conv1d);
      fault_tensor(l->ssm_dt);
      fault_tensor(l->ssm_a);
      fault_tensor(l->ssm_norm);
      fault_tensor(l->ssm_out);
    }
    fault_tensor(l->ffn_gate);
    fault_tensor(l->ffn_up);
    fault_tensor(l->ffn_down);
  }
}

static void draft_fault_weights(void) {
  if (!draft_enabled)
    return;
  const uint8_t *saved_wb = weights_base;
  weights_base = draft_weights_base;
  run_parallel(draft_fault_worker);
  weights_base = saved_wb;
}

// ---------------------------------------------------------------------------
// Parallel Contiguous Top-15,344 + Special + Dynamic Shortlist LM Head
// ---------------------------------------------------------------------------
static unsigned draft_lm_tid_best_id[MAX_WORKERS + 1u];
static float draft_lm_tid_best_val[MAX_WORKERS + 1u];
static int draft_lm_tid_found[MAX_WORKERS + 1u];
static float draft_lm_tid_second_val[MAX_WORKERS + 1u];
static int draft_lm_tid_second_found[MAX_WORKERS + 1u];
static int draft_lm_ignore_eos;

__attribute__((noinline)) static void
draft_lm_head_shortlist_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  int ignore_eos = draft_lm_ignore_eos;
  const uint8_t *base = draft_weights_base + draft_embeddings.offset;
  const size_t row_bytes = DRAFT_EMBD_ROW_BYTES;
  unsigned local_best_id = 0u;
  float local_best_val = -1e30f;
  int local_found = 0;
  unsigned local_second_id = 0u;
  float local_second_val = -1e30f;
  int local_second_found = 0;

  // Pass 1: contiguous base shortlist 0..15343 directly in-place (zero copy).
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, DRAFT_SHORTLIST_BASE, 16u, 256u, &did_static,
                        &start, &end)) {
#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
    if (use_avx512_vnni) {
      matvec_q6k_16rows_track_top2_avx512(
          base, row_bytes, DRAFT_HIDDEN, start, end, 0, &local_best_id,
          &local_best_val, &local_found, &local_second_id, &local_second_val,
          &local_second_found);
      continue;
    }
    if (use_avx2 && use_fma && use_f16c) {
      matvec_q6k_8rows_track_top2_avx2(base, row_bytes, DRAFT_HIDDEN, start,
                                       end, 0, &local_best_id, &local_best_val,
                                       &local_found, &local_second_id,
                                       &local_second_val, &local_second_found);
      continue;
    }
#endif
    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      float b4[4];
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      const uint8_t *np0 =
          (r + 7u < end) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
      dot_q6_k_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                        p0 + row_bytes * 3u, DRAFT_HIDDEN, np0, row_bytes,
                        &b4[0], &b4[1], &b4[2], &b4[3]);
      for (unsigned k = 0u; k < 4u; k++) {
        float v = b4[k];
        unsigned id = r + k;
        if (v != v)
          continue;
        if (!local_found || v > local_best_val ||
            (v == local_best_val && id < local_best_id)) {
          if (local_found) {
            local_second_val = local_best_val;
            local_second_found = 1;
          }
          local_best_val = v;
          local_best_id = id;
          local_found = 1;
        } else if (!local_second_found || v > local_second_val) {
          local_second_val = v;
          local_second_found = 1;
        }
      }
    }
    for (; r < end; r++) {
      float v = dot_q6_k(base + (size_t)r * row_bytes, DRAFT_HIDDEN);
      if (v != v)
        continue;
      if (!local_found || v > local_best_val ||
          (v == local_best_val && r < local_best_id)) {
        if (local_found) {
          local_second_val = local_best_val;
          local_second_found = 1;
        }
        local_best_val = v;
        local_best_id = r;
        local_found = 1;
      } else if (!local_second_found || v > local_second_val) {
        local_second_val = v;
        local_second_found = 1;
      }
    }
  }

  // Pass 2: special + dynamic prompt/output tokens packed in draft_dyn_rows.
  unsigned dyn_n = draft_dyn_count;
  unsigned per = (dyn_n + nw - 1u) / nw;
  unsigned ds = tid * per;
  unsigned de = ds + per;
  if (de > dyn_n)
    de = dyn_n;
  unsigned r = ds;
  for (; r + 3u < de; r += 4u) {
    float b4[4];
    const uint8_t *p0 = draft_dyn_rows + (size_t)r * row_bytes;
    const uint8_t *np0 =
        (r + 7u < de) ? (p0 + row_bytes * 4u) : (const uint8_t *)0;
    dot_q6_k_4rows_pf(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                      p0 + row_bytes * 3u, DRAFT_HIDDEN, np0, row_bytes,
                      &b4[0], &b4[1], &b4[2], &b4[3]);
    for (unsigned k = 0u; k < 4u; k++) {
      float v = b4[k];
      unsigned tok_id = draft_dyn_ids[r + k];
      if (v != v)
        continue;
      if (ignore_eos && model_end_of_generation(tok_id))
        continue;
      if (!local_found || v > local_best_val ||
          (v == local_best_val && tok_id < local_best_id)) {
        if (local_found) {
          local_second_val = local_best_val;
          local_second_found = 1;
        }
        local_best_val = v;
        local_best_id = tok_id;
        local_found = 1;
      } else if (!local_second_found || v > local_second_val) {
        local_second_val = v;
        local_second_found = 1;
      }
    }
  }
  for (; r < de; r++) {
    float v = dot_q6_k(draft_dyn_rows + (size_t)r * row_bytes, DRAFT_HIDDEN);
    unsigned tok_id = draft_dyn_ids[r];
    if (v != v)
      continue;
    if (ignore_eos && model_end_of_generation(tok_id))
      continue;
    if (!local_found || v > local_best_val ||
        (v == local_best_val && tok_id < local_best_id)) {
      if (local_found) {
        local_second_val = local_best_val;
        local_second_found = 1;
      }
      local_best_val = v;
      local_best_id = tok_id;
      local_found = 1;
    } else if (!local_second_found || v > local_second_val) {
      local_second_val = v;
      local_second_found = 1;
    }
  }

  draft_lm_tid_best_id[tid] = local_best_id;
  draft_lm_tid_best_val[tid] = local_best_val;
  draft_lm_tid_found[tid] = local_found;
  draft_lm_tid_second_val[tid] = local_second_val;
  draft_lm_tid_second_found[tid] = local_second_found;
}

static unsigned draft_lm_reduce_argmax(float *margin_out) {
  unsigned nw = ap_workers + 1u;
  unsigned best_id = 0u;
  float best_val = -1e30f;
  int found = 0;
  float second_val = -1e30f;
  int second_found = 0;
  for (unsigned t = 0u; t < nw; t++) {
    if (!draft_lm_tid_found[t])
      continue;
    float v = draft_lm_tid_best_val[t];
    unsigned id = draft_lm_tid_best_id[t];
    if (!found || v > best_val || (v == best_val && id < best_id)) {
      if (found) {
        second_val = best_val;
        second_found = 1;
      }
      best_val = v;
      best_id = id;
      found = 1;
    } else if (!second_found || v > second_val) {
      second_val = v;
      second_found = 1;
    }
    if (draft_lm_tid_second_found[t]) {
      float v2 = draft_lm_tid_second_val[t];
      if (!second_found || v2 > second_val) {
        second_val = v2;
        second_found = 1;
      }
    }
  }
  if (margin_out)
    *margin_out = (found && second_found) ? (best_val - second_val) : 10.0f;
  return best_id;
}

// ---------------------------------------------------------------------------
// Exact 1:1 DeltaNet (16 K heads = 16 V heads) workers (1-tok + batch)
// ---------------------------------------------------------------------------
typedef enum {
  DRAFT_MODE_LIVE = 0,
  DRAFT_MODE_LIVE_TO_SPEC = 1,
  DRAFT_MODE_SPEC = 2,
} DraftStateMode;

static DraftStateMode draft_dn_mode;
static unsigned draft_dn_save_slot;

__attribute__((noinline)) static void draft_dn_1tok_worker(unsigned tid) {
  unsigned lin = dn_cur_lin_idx;
  unsigned nw = ap_workers + 1u;
  const float *cw = conv1_cw;
  const float *s0_in = conv1_cs_src;
  const float *s1_in = conv1_cs_src + DRAFT_SSM_CONV_DIM;
  const float *s2_in = conv1_cs_src + DRAFT_SSM_CONV_DIM * 2u;
  float *s0_out = conv1_cs_dst;
  float *s1_out = conv1_cs_dst + DRAFT_SSM_CONV_DIM;
  float *s2_out = conv1_cs_dst + DRAFT_SSM_CONV_DIM * 2u;
  const float *dt_bias = dn1_dt_bias;
  const float *ssm_a = dn1_ssm_a;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  int prep_q8_0 = dn_cur_prep_q8_0;
  unsigned save_slot = draft_dn_save_slot;

  size_t layer_off =
      (size_t)lin * DRAFT_SSM_V_HEADS * DRAFT_SSM_STATE * DRAFT_SSM_STATE;
  const float *layer_src;
  float *layer_dst;
  if (draft_dn_mode == DRAFT_MODE_LIVE) {
    layer_src = (draft_dn_restore_state_src ? draft_dn_restore_state_src
                                            : draft_dn_state_live) +
                layer_off;
    layer_dst = draft_dn_state_live + layer_off;
  } else if (draft_dn_mode == DRAFT_MODE_LIVE_TO_SPEC) {
    layer_src = draft_dn_state_live + layer_off;
    layer_dst = draft_dn_state_spec + layer_off;
  } else {
    layer_src = draft_dn_state_spec + layer_off;
    layer_dst = draft_dn_state_spec + layer_off;
  }

  size_t save_boff = 0;
  float *beta_dst = (float *)0;
  float *gexp_dst = (float *)0;
  if (save_slot > 0u) {
    save_boff =
        ((size_t)lin * DRAFT_SPEC_MAX_K + save_slot) * DRAFT_SSM_CONV_DIM;
    beta_dst = draft_spec_beta_ptr(lin, save_slot);
    gexp_dst = draft_spec_gexp_ptr(lin, save_slot);
  }

  float qh[DRAFT_SSM_STATE] __attribute__((aligned(64)));
  float kh_v[DRAFT_SSM_STATE] __attribute__((aligned(64)));
  float vh[DRAFT_SSM_STATE] __attribute__((aligned(64)));
  float out_h[DRAFT_SSM_STATE] __attribute__((aligned(64)));

  unsigned kh_per = (DRAFT_SSM_K_HEADS + nw - 1u) / nw;
  unsigned kh_s = tid * kh_per;
  unsigned kh_e = kh_s + kh_per;
  if (kh_e > DRAFT_SSM_K_HEADS)
    kh_e = DRAFT_SSM_K_HEADS;
  for (unsigned kh = kh_s; kh < kh_e; kh++) {
    unsigned q_off = kh * DRAFT_SSM_STATE;
    unsigned k_off = DRAFT_SSM_KEY_DIM + kh * DRAFT_SSM_STATE;
    unsigned v_off = DRAFT_SSM_KEY_DIM * 2u + kh * DRAFT_SSM_STATE;

    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, q_off, qh);
    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, k_off, kh_v);
    l2_norm_inplace(qh, DRAFT_SSM_STATE, QWEN_RMS_EPS);
    l2_norm_inplace(kh_v, DRAFT_SSM_STATE, QWEN_RMS_EPS);
    conv1d_silu_128_local(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                          qkv_buf, v_off, vh);

    float beta = sigmoid_f(beta_raw_buf[kh]);
    float g_exp =
        exponential(softplus_f(alpha_raw_buf[kh] + dt_bias[kh]) * ssm_a[kh]);

    if (save_slot > 0u) {
      const size_t sbytes = DRAFT_SSM_STATE * sizeof(float);
      copy_bytes_single(draft_spec_qkv_raw + save_boff + q_off, qkv_buf + q_off,
                        sbytes);
      copy_bytes_single(draft_spec_qkv_raw + save_boff + k_off, qkv_buf + k_off,
                        sbytes);
      copy_bytes_single(draft_spec_qkv_raw + save_boff + v_off, qkv_buf + v_off,
                        sbytes);
      copy_bytes_single(draft_spec_qkv_conv + save_boff + q_off, qh, sbytes);
      copy_bytes_single(draft_spec_qkv_conv + save_boff + k_off, kh_v, sbytes);
      copy_bytes_single(draft_spec_qkv_conv + save_boff + v_off, vh, sbytes);
      beta_dst[kh] = beta;
      gexp_dst[kh] = g_exp;
    }

    size_t h_off = (size_t)kh * DRAFT_SSM_STATE * DRAFT_SSM_STATE;
    deltanet_step_head(layer_src + h_off, layer_dst + h_off, qh, kh_v, vh,
                       g_exp, beta, out_h);

    rms_norm(out_h, out_h, ssm_norm_w, DRAFT_SSM_STATE, QWEN_RMS_EPS);
    const float *zh = qwen_scratch_b.lin.z[0] + kh * DRAFT_SSM_STATE;
    float *dst = qwen_scratch_b.lin.dn_out[0] + kh * DRAFT_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      silu_mul_avx512(dst, zh, out_h, DRAFT_SSM_STATE);
    } else if (use_avx2 && use_fma) {
      silu_mul_avx2(dst, zh, out_h, DRAFT_SSM_STATE);
    } else
#endif
    {
      for (unsigned j = 0u; j < DRAFT_SSM_STATE; j++)
        dst[j] = out_h[j] * silu_f(zh[j]);
    }
    if (prep_q8_0) {
      prepare_q8_0_into(dst, act_q8_0 + kh * DRAFT_SSM_STATE,
                        act_q8_0_scale + kh * (DRAFT_SSM_STATE / 32u),
                        act_q8_0_xsum + kh * (DRAFT_SSM_STATE / 32u),
                        DRAFT_SSM_STATE);
    }
  }
}

__attribute__((noinline)) static void draft_dn_batch_worker(unsigned tid) {
  unsigned lin = dn_cur_lin_idx;
  unsigned batch_n = dn_cur_batch_n;
  const float *cw = conv_cw;
  const float *s0_in = conv_cs_src;
  const float *s1_in = conv_cs_src + DRAFT_SSM_CONV_DIM;
  const float *s2_in = conv_cs_src + DRAFT_SSM_CONV_DIM * 2u;
  float *s0_out = conv_cs_dst;
  float *s1_out = conv_cs_dst + DRAFT_SSM_CONV_DIM;
  float *s2_out = conv_cs_dst + DRAFT_SSM_CONV_DIM * 2u;
  const float *dt_bias = lp_dt_bias;
  const float *ssm_a = lp_ssm_a;
  const float *ssm_norm_w = dn_cur_ssm_norm;
  int prep_q8_0 = dn_cur_prep_q8_0;
  size_t layer_off =
      (size_t)lin * DRAFT_SSM_V_HEADS * DRAFT_SSM_STATE * DRAFT_SSM_STATE;
  const float *layer_src =
      (draft_dn_restore_state_src ? draft_dn_restore_state_src
                                  : draft_dn_state_live) +
      layer_off;
  float *layer_dst = draft_dn_state_live + layer_off;

  for (;;) {
    unsigned kh = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (kh >= DRAFT_SSM_K_HEADS)
      break;
    unsigned q_off = kh * DRAFT_SSM_STATE;
    unsigned k_off = DRAFT_SSM_KEY_DIM + kh * DRAFT_SSM_STATE;
    unsigned v_off = DRAFT_SSM_KEY_DIM * 2u + kh * DRAFT_SSM_STATE;

    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            (float *)0, (float *)0, (float *)0, q_off,
                            q_off + DRAFT_SSM_STATE, batch_n);
    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            (float *)0, (float *)0, (float *)0, k_off,
                            k_off + DRAFT_SSM_STATE, batch_n);
    conv1d_silu_batch_slice(cw, s0_in, s1_in, s2_in, s0_out, s1_out, s2_out,
                            (float *)0, (float *)0, (float *)0, v_off,
                            v_off + DRAFT_SSM_STATE, batch_n);

    for (unsigned b = 0u; b < batch_n; b++) {
      float *conv_b = qwen_scratch_c.qkv_conv[b];
      l2_norm_inplace(conv_b + q_off, DRAFT_SSM_STATE, QWEN_RMS_EPS);
      l2_norm_inplace(conv_b + k_off, DRAFT_SSM_STATE, QWEN_RMS_EPS);
      dn_beta_batch[b][kh] = sigmoid_f(beta_raw_batch[b][kh]);
      dn_gexp_batch[b][kh] = exponential(
          softplus_f(alpha_raw_batch[b][kh] + dt_bias[kh]) * ssm_a[kh]);
    }

    float (*q_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][0];
    float (*k_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][1];
    float (*v_pack)[QWEN_SSM_STATE] = dn_qkv_pack[tid][2];
    size_t head_off = (size_t)kh * DRAFT_SSM_STATE * DRAFT_SSM_STATE;
    for (unsigned b0 = 0u; b0 < batch_n; b0 += QWEN_DN_STRIP) {
      unsigned n_tok = batch_n - b0;
      if (n_tok > QWEN_DN_STRIP)
        n_tok = QWEN_DN_STRIP;
      for (unsigned k = 0u; k < n_tok; k++) {
        const float *conv_b = qwen_scratch_c.qkv_conv[b0 + k];
        __builtin_memcpy(q_pack[k], conv_b + q_off,
                         DRAFT_SSM_STATE * sizeof(float));
        __builtin_memcpy(k_pack[k], conv_b + k_off,
                         DRAFT_SSM_STATE * sizeof(float));
        __builtin_memcpy(v_pack[k], conv_b + v_off,
                         DRAFT_SSM_STATE * sizeof(float));
      }
      const float *M_src = (b0 == 0u ? layer_src : layer_dst) + head_off;
      float *M_dst = layer_dst + head_off;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni)
        deltanet_step_head_batch_strip_avx512(M_src, M_dst, (float *)0,
                                              (float *)0, 0, q_pack, k_pack,
                                              v_pack, kh, b0, n_tok);
      else if (use_avx2 && use_fma)
        deltanet_step_head_batch_strip_avx2(M_src, M_dst, (float *)0,
                                            (float *)0, q_pack, k_pack,
                                            v_pack, kh, b0, n_tok);
      else
#endif
        deltanet_step_head_batch_strip_scalar(M_src, M_dst, (float *)0,
                                              (float *)0, q_pack, k_pack,
                                              v_pack, kh, b0, n_tok);
    }

    for (unsigned b = 0u; b < batch_n; b++) {
      float *dst = qwen_scratch_b.lin.dn_out[b] + kh * DRAFT_SSM_STATE;
      rms_norm(dst, dst, ssm_norm_w, DRAFT_SSM_STATE, QWEN_RMS_EPS);
      const float *zh = qwen_scratch_b.lin.z[b] + kh * DRAFT_SSM_STATE;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        silu_mul_avx512(dst, zh, dst, DRAFT_SSM_STATE);
      } else if (use_avx2 && use_fma) {
        silu_mul_avx2(dst, zh, dst, DRAFT_SSM_STATE);
      } else
#endif
      {
        for (unsigned j = 0u; j < DRAFT_SSM_STATE; j++)
          dst[j] *= silu_f(zh[j]);
      }
      if (prep_q8_0) {
        prepare_q8_0_batch_slice(dst, b, kh * DRAFT_SSM_STATE, DRAFT_SSM_STATE);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Exact 4:1 GQA Full Attention worker (8 Q heads / 2 KV heads, head_dim=256)
// A7: Splits each KV head into 2 Q-head pairs (4 total pairs) so all 4 vCPUs
// execute attention in parallel instead of leaving 2 vCPUs idle.
// ---------------------------------------------------------------------------
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,avx512vl,fma,f16c"))) static void
draft_dot2_f32_f16_avx512(const float *q0, const float *q1, const uint16_t *k,
                          float *d0, float *d1) {
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  for (unsigned d = 0; d < DRAFT_HEAD_DIM; d += 16u) {
    __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + d)));
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), kv, a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), kv, a1);
  }
  *d0 = hsum16_ps(a0);
  *d1 = hsum16_ps(a1);
}

__attribute__((target("avx512f,fma,f16c"))) static void
draft_accum2_v_gated_f16_avx512(float *o0, float *o1, const uint16_t *v_head,
                                const float *sc0, const float *sc1, float inv0,
                                float inv1, const float *g0, const float *g1,
                                unsigned len) {
  float acc_buf[2][DRAFT_HEAD_DIM] __attribute__((aligned(64)));
  const unsigned tile_c = 64u;
  for (unsigned t0 = 0; t0 < len; t0 += tile_c) {
    unsigned t_end = t0 + tile_c;
    if (t_end > len)
      t_end = len;
    int is_first = (t0 == 0u);
#pragma clang loop unroll(disable)
    for (unsigned blk = 0; blk < DRAFT_HEAD_DIM; blk += 64u) {
      __m512 a00, a01, a02, a03;
      __m512 a10, a11, a12, a13;
      if (is_first) {
        a00 = _mm512_setzero_ps(); a01 = _mm512_setzero_ps();
        a02 = _mm512_setzero_ps(); a03 = _mm512_setzero_ps();
        a10 = _mm512_setzero_ps(); a11 = _mm512_setzero_ps();
        a12 = _mm512_setzero_ps(); a13 = _mm512_setzero_ps();
      } else {
        a00 = _mm512_load_ps(acc_buf[0] + blk + 0u);
        a01 = _mm512_load_ps(acc_buf[0] + blk + 16u);
        a02 = _mm512_load_ps(acc_buf[0] + blk + 32u);
        a03 = _mm512_load_ps(acc_buf[0] + blk + 48u);
        a10 = _mm512_load_ps(acc_buf[1] + blk + 0u);
        a11 = _mm512_load_ps(acc_buf[1] + blk + 16u);
        a12 = _mm512_load_ps(acc_buf[1] + blk + 32u);
        a13 = _mm512_load_ps(acc_buf[1] + blk + 48u);
      }
      const uint16_t *vp = v_head + blk;
      for (unsigned t = t0; t < t_end; t++) {
        const uint16_t *vt = vp + (size_t)t * DRAFT_HEAD_DIM;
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
      }
      _mm512_store_ps(acc_buf[0] + blk + 0u, a00);
      _mm512_store_ps(acc_buf[0] + blk + 16u, a01);
      _mm512_store_ps(acc_buf[0] + blk + 32u, a02);
      _mm512_store_ps(acc_buf[0] + blk + 48u, a03);
      _mm512_store_ps(acc_buf[1] + blk + 0u, a10);
      _mm512_store_ps(acc_buf[1] + blk + 16u, a11);
      _mm512_store_ps(acc_buf[1] + blk + 32u, a12);
      _mm512_store_ps(acc_buf[1] + blk + 48u, a13);
    }
  }
  __m512 vi0 = _mm512_set1_ps(inv0);
  __m512 vi1 = _mm512_set1_ps(inv1);
  for (unsigned d = 0; d < DRAFT_HEAD_DIM; d += 16u) {
    _mm512_storeu_ps(
        o0 + d,
        _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(acc_buf[0] + d), vi0),
                      sigmoid_avx512(_mm512_loadu_ps(g0 + d))));
    _mm512_storeu_ps(
        o1 + d,
        _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(acc_buf[1] + d), vi1),
                      sigmoid_avx512(_mm512_loadu_ps(g1 + d))));
  }
}

__attribute__((target("avx2,fma,f16c"))) static void
draft_dot2_f32_f16_avx2(const float *q0, const float *q1, const uint16_t *k,
                        float *d0, float *d1) {
  __m256 a0 = _mm256_setzero_ps();
  __m256 a1 = _mm256_setzero_ps();
  for (unsigned d = 0; d < DRAFT_HEAD_DIM; d += 8u) {
    __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
  }
  *d0 = hsum8_ps(a0);
  *d1 = hsum8_ps(a1);
}
#endif

__attribute__((noinline)) static void draft_full_attn_worker(unsigned tid,
                                                             unsigned *sense) {
  unsigned fi = fa_cur_idx;
  unsigned start_pos = fa_cur_pos;
  unsigned batch_n = fa_cur_batch_n;
  const float *qn = fa_cur_qn;
  const float *kn = fa_cur_kn;
  int prep_q8k = fa_cur_prep_q8k;
  unsigned nw = ap_workers + 1u;
  uint16_t *k_cache = draft_kv_keys[fi];
  uint16_t *v_cache = draft_kv_vals[fi];
  size_t head_stride = (size_t)draft_active_context * DRAFT_HEAD_DIM;

  // Phase 1: Normalize, RoPE, and store K/V for the 2 KV heads.
  for (unsigned kvh = tid; kvh < DRAFT_KV_HEADS; kvh += nw) {
    uint16_t *k_head = k_cache + (size_t)kvh * head_stride;
    uint16_t *v_head = v_cache + (size_t)kvh * head_stride;
    for (unsigned b = 0u; b < batch_n; b++) {
      unsigned pos_b = start_pos + b;
      const float *cos_t = rope_cos_batch[b];
      const float *sin_t = rope_sin_batch[b];
      float *kh_p = qwen_scratch_c.full.k[b] + kvh * DRAFT_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, DRAFT_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
      store_kv_f16(k_head + (size_t)pos_b * DRAFT_HEAD_DIM, kh_p,
                   DRAFT_HEAD_DIM);
      store_kv_f16(v_head + (size_t)pos_b * DRAFT_HEAD_DIM,
                   qwen_scratch_c.full.v[b] + kvh * DRAFT_HEAD_DIM,
                   DRAFT_HEAD_DIM);
    }
  }
  smp_barrier_reset(sense);

  // Phase 2: All 4 vCPUs process 4 Q-head pairs (2 Q heads/pair) in parallel.
  for (unsigned pair = tid; pair < 4u; pair += nw) {
    unsigned kvh = pair >> 1;
    unsigned h0 = pair * 2u;
    const uint16_t *k_head = k_cache + (size_t)kvh * head_stride;
    const uint16_t *v_head = v_cache + (size_t)kvh * head_stride;
    float *sc0 = draft_attn_scores + (size_t)(h0 + 0u) * draft_active_context;
    float *sc1 = draft_attn_scores + (size_t)(h0 + 1u) * draft_active_context;

    for (unsigned b = 0u; b < batch_n; b++) {
      unsigned pos_b = start_pos + b;
      const float *cos_t = rope_cos_batch[b];
      const float *sin_t = rope_sin_batch[b];
      for (unsigned g = 0u; g < 2u; g++) {
        unsigned h = h0 + g;
        const float *src_q =
            qwen_scratch_a.q_full[b] + h * (DRAFT_HEAD_DIM * 2u);
        float *dst_q = qwen_scratch_b.full.q[b] + h * DRAFT_HEAD_DIM;
        rms_norm(dst_q, src_q, qn, DRAFT_HEAD_DIM, QWEN_RMS_EPS);
      }
      apply_partial_rope_heads(qwen_scratch_b.full.q[b] + h0 * DRAFT_HEAD_DIM,
                               2u, cos_t, sin_t);

      unsigned len = pos_b + 1u;
      const float *g0 = qwen_scratch_a.q_full[b] +
                        (h0 + 0u) * (DRAFT_HEAD_DIM * 2u) + DRAFT_HEAD_DIM;
      const float *g1 = qwen_scratch_a.q_full[b] +
                        (h0 + 1u) * (DRAFT_HEAD_DIM * 2u) + DRAFT_HEAD_DIM;
      float *o0 = qwen_scratch_c.full.attended[b] + (h0 + 0u) * DRAFT_HEAD_DIM;
      float *o1 = qwen_scratch_c.full.attended[b] + (h0 + 1u) * DRAFT_HEAD_DIM;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * DRAFT_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * DRAFT_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f;
        for (unsigned t = 0u; t < len; t++) {
          float d0, d1;
          draft_dot2_f32_f16_avx512(q0, q1,
                                    k_head + (size_t)t * DRAFT_HEAD_DIM, &d0,
                                    &d1);
          float s0 = d0 * QWEN_ATTN_SCALE;
          float s1 = d1 * QWEN_ATTN_SCALE;
          sc0[t] = s0;
          sc1[t] = s1;
          if (s0 > m0) m0 = s0;
          if (s1 > m1) m1 = s1;
        }
        float inv0 = 1.0f / exp_sub_sum_avx512(sc0, len, m0);
        float inv1 = 1.0f / exp_sub_sum_avx512(sc1, len, m1);
        draft_accum2_v_gated_f16_avx512(o0, o1, v_head, sc0, sc1, inv0, inv1,
                                        g0, g1, len);
        if (prep_q8k) {
          for (unsigned g = 0u; g < 2u; g++) {
            unsigned h = h0 + g;
            float *out_h =
                qwen_scratch_c.full.attended[b] + h * DRAFT_HEAD_DIM;
            if (batch_n == 1u)
              prepare_q8_k_block(out_h, &act_q8_k[h]);
            else
              prepare_q8_k_batch_block(out_h, h, b);
          }
        }
        continue;
      }
      if (use_avx2 && use_fma && use_f16c) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * DRAFT_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * DRAFT_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f;
        for (unsigned t = 0u; t < len; t++) {
          float d0, d1;
          draft_dot2_f32_f16_avx2(q0, q1, k_head + (size_t)t * DRAFT_HEAD_DIM,
                                  &d0, &d1);
          float s0 = d0 * QWEN_ATTN_SCALE;
          float s1 = d1 * QWEN_ATTN_SCALE;
          sc0[t] = s0;
          sc1[t] = s1;
          if (s0 > m0) m0 = s0;
          if (s1 > m1) m1 = s1;
        }
        float inv0 = 1.0f / exp_sub_sum_avx2(sc0, len, m0);
        float inv1 = 1.0f / exp_sub_sum_avx2(sc1, len, m1);
        accum2_v_gated_f16_avx2(o0, o1, v_head, sc0, sc1, inv0, inv1, g0, g1,
                                len);
        if (prep_q8k) {
          for (unsigned g = 0u; g < 2u; g++) {
            unsigned h = h0 + g;
            float *out_h =
                qwen_scratch_c.full.attended[b] + h * DRAFT_HEAD_DIM;
            if (batch_n == 1u)
              prepare_q8_k_block(out_h, &act_q8_k[h]);
            else
              prepare_q8_k_batch_block(out_h, h, b);
          }
        }
        continue;
      }
#endif
      for (unsigned g = 0u; g < 2u; g++) {
        unsigned h = h0 + g;
        float *sc = draft_attn_scores + (size_t)h * draft_active_context;
        const float *qh = qwen_scratch_b.full.q[b] + h * DRAFT_HEAD_DIM;
        float max_s = -1e30f;
        for (unsigned t = 0u; t < len; t++) {
          const uint16_t *kt = k_head + (size_t)t * DRAFT_HEAD_DIM;
          float dot;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
            dot = dot_f32_f16_avx2(qh, kt);
          } else
#endif
          {
            dot = 0.0f;
            for (unsigned d = 0u; d < DRAFT_HEAD_DIM; d++)
              dot += qh[d] * half_value[kt[d]];
          }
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
        float *out_h = qwen_scratch_c.full.attended[b] + h * DRAFT_HEAD_DIM;
        for (unsigned d = 0u; d < DRAFT_HEAD_DIM; d++)
          out_h[d] = 0.0f;
        for (unsigned t = 0u; t < len; t++) {
          float w = sc[t] * inv_sum;
          const uint16_t *vt = v_head + (size_t)t * DRAFT_HEAD_DIM;
#ifndef AIAH_HOST_TEST
          if (use_avx2 && use_fma && use_f16c) {
            axpy_f16_avx2(out_h, vt, w);
          } else
#endif
          {
            for (unsigned d = 0u; d < DRAFT_HEAD_DIM; d++)
              out_h[d] += w * half_value[vt[d]];
          }
        }
        const float *gh = qwen_scratch_a.q_full[b] +
                          h * (DRAFT_HEAD_DIM * 2u) + DRAFT_HEAD_DIM;
        for (unsigned d = 0u; d < DRAFT_HEAD_DIM; d++)
          out_h[d] *= sigmoid_f(gh[d]);
        if (prep_q8k) {
          if (batch_n == 1u)
            prepare_q8_k_block(out_h, &act_q8_k[h]);
          else
            prepare_q8_k_batch_block(out_h, h, b);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Single-epoch persistent 1-token & batched draft forward workers
// ---------------------------------------------------------------------------
static unsigned df1_token;
static unsigned df1_pos;
static int df1_compute_shortlist;

static void draft_forward_1tok_worker(unsigned tid) {
  unsigned token = df1_token;
  unsigned pos = df1_pos;
  int compute_shortlist = df1_compute_shortlist;
  unsigned sense = 0u;
  unsigned lin_idx = 0u;
  unsigned full_idx = 0u;

  for (unsigned il = 0u; il < DRAFT_LAYERS; il++) {
    const QwenLayer *l = &draft_layers[il];
    int is_full = qwen_is_full_layer(il);
    if (tid == 0u) {
      if (il == 0u) {
        for (unsigned d = 0u; d < DRAFT_ROPE_HALF; d++) {
          sincos_f((double)pos * (double)rope_inv_freq[d],
                   &rope_sin_batch[0][d], &rope_cos_batch[0][d]);
        }
        dequant_row_q6_k(draft_weights_base + draft_embeddings.offset +
                             (size_t)token * DRAFT_EMBD_ROW_BYTES,
                         x_buf, DRAFT_HIDDEN);
        rms_norm(normed_buf, x_buf, tensor_f32(l->attn_norm), DRAFT_HIDDEN,
                 QWEN_RMS_EPS);
      } else {
        add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(l->attn_norm),
                     DRAFT_HIDDEN, QWEN_RMS_EPS);
      }
      prepare_q8_k(normed_buf, DRAFT_HIDDEN);
      if (!is_full) {
        prepare_q8_0(normed_buf, DRAFT_HIDDEN);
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
            (size_t)lin_idx * (DRAFT_SSM_CONV_K - 1u) * DRAFT_SSM_CONV_DIM;
        if (draft_dn_mode == DRAFT_MODE_LIVE) {
          conv1_cs_src =
              (draft_dn_restore_conv_src ? draft_dn_restore_conv_src
                                         : draft_dn_conv_live) +
              coff;
          conv1_cs_dst = draft_dn_conv_live + coff;
        } else if (draft_dn_mode == DRAFT_MODE_LIVE_TO_SPEC) {
          conv1_cs_src = draft_dn_conv_live + coff;
          conv1_cs_dst = draft_dn_conv_spec + coff;
        } else {
          conv1_cs_src = draft_dn_conv_spec + coff;
          conv1_cs_dst = draft_dn_conv_spec + coff;
        }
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
        fa_cur_prep_q8k = (l->attn_output.type == GGML_TYPE_Q6_K);
      }
    }
    smp_barrier_reset(&sense);

    matvec_multi_worker(tid);
    smp_barrier_reset(&sense);

    if (!is_full) {
      draft_dn_1tok_worker(tid);
      smp_barrier_reset(&sense);
      if (l->ssm_out.type != GGML_TYPE_Q8_0) {
        if (tid == 0u)
          prepare_input_for_type(l->ssm_out.type, dn_out_buf, l->ssm_out.width);
        smp_barrier_reset(&sense);
      }
      matvec_worker_direct(tid, l->ssm_out, tmp_buf, 0);
      lin_idx++;
    } else {
      draft_full_attn_worker(tid, &sense);
      smp_barrier_reset(&sense);
      if (l->attn_output.type != GGML_TYPE_Q6_K) {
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
                   tensor_f32(l->post_attention_norm), DRAFT_HIDDEN,
                   QWEN_RMS_EPS);
      prepare_q8_k(normed_buf, DRAFT_HIDDEN);
    }
    smp_barrier_reset(&sense);

    // A7: Balance 3584-row FFN SwiGLU across all 4 vCPUs (896 rows/vCPU instead
    // of 4+4+3+3 chunks of 256) and quantize the 14 Q8_K blocks in parallel.
    unsigned nw = ap_workers + 1u;
    int prep_ffn = (l->ffn_down.type == GGML_TYPE_Q6_K) &&
                   ((l->ffn_gate.rows % (256u * nw)) == 0u);
    matvec_swiglu_worker_direct(tid, l->ffn_gate, l->ffn_up, ffn_gate_buf,
                                prep_ffn);
    if (prep_ffn) {
      smp_barrier_reset_swap_q8k(&sense);
    } else {
      smp_barrier_reset(&sense);
      unsigned nb_ffn = DRAFT_FFN / 256u;
      for (unsigned bi = tid; bi < nb_ffn; bi += nw)
        prepare_q8_k_block(ffn_gate_buf + bi * 256u, &act_q8_k[bi]);
      smp_barrier_reset(&sense);
    }
    matvec_worker_direct(tid, l->ffn_down, tmp_buf, 0);
    smp_barrier_reset(&sense);
  }

  if (compute_shortlist) {
    if (tid == 0u) {
      add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(draft_output_norm),
                   DRAFT_HIDDEN, QWEN_RMS_EPS);
      prepare_q8_k(normed_buf, DRAFT_HIDDEN);
    }
    smp_barrier_reset(&sense);
    draft_lm_head_shortlist_worker(tid);
  }
}

static unsigned draft_forward_1tok(unsigned token, unsigned pos,
                                   DraftStateMode mode, unsigned save_slot,
                                   int compute_shortlist, int ignore_eos,
                                   float *margin_out) {
  const uint8_t *saved_wb = weights_base;
  weights_base = draft_weights_base;
  df1_token = token;
  df1_pos = pos;
  df1_compute_shortlist = compute_shortlist;
  draft_dn_mode = mode;
  draft_dn_save_slot = save_slot;
  draft_lm_ignore_eos = ignore_eos;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(draft_forward_1tok_worker);
  if (mode == DRAFT_MODE_LIVE) {
    draft_dn_restore_state_src = (const float *)0;
    draft_dn_restore_conv_src = (const float *)0;
  }
  draft_state_dirty = 1;
  weights_base = saved_wb;
  return compute_shortlist ? draft_lm_reduce_argmax(margin_out) : 0u;
}

static const unsigned *dfb_tokens;
static unsigned dfb_batch_n;
static unsigned dfb_start_pos;
static int dfb_compute_last_shortlist;

static void draft_forward_batch_worker(unsigned tid) {
  const unsigned *tokens = dfb_tokens;
  unsigned batch_n = dfb_batch_n;
  unsigned start_pos = dfb_start_pos;
  int compute_last = dfb_compute_last_shortlist;
  unsigned nw = ap_workers + 1u;
  unsigned sense = 0u;
  unsigned lin_idx = 0u;
  unsigned full_idx = 0u;

  for (unsigned b = tid; b < batch_n; b += nw) {
    dequant_row_q6_k(draft_weights_base + draft_embeddings.offset +
                         (size_t)tokens[b] * DRAFT_EMBD_ROW_BYTES,
                     x_batch[b], DRAFT_HIDDEN);
    unsigned pos_b = start_pos + b;
    for (unsigned d = 0u; d < DRAFT_ROPE_HALF; d++) {
      sincos_f((double)pos_b * (double)rope_inv_freq[d], &rope_sin_batch[b][d],
               &rope_cos_batch[b][d]);
    }
  }

  for (unsigned il = 0u; il < DRAFT_LAYERS; il++) {
    const QwenLayer *l = &draft_layers[il];
    int is_full = qwen_is_full_layer(il);
    const float *an = tensor_f32(l->attn_norm);
    float norm_tmp[DRAFT_HIDDEN] __attribute__((aligned(64)));
    for (unsigned b = tid; b < batch_n; b += nw) {
      if (il > 0u) {
        add_rms_norm(x_batch[b], tmp_batch[b], norm_tmp, an, DRAFT_HIDDEN,
                     QWEN_RMS_EPS);
      } else {
        rms_norm(norm_tmp, x_batch[b], an, DRAFT_HIDDEN, QWEN_RMS_EPS);
      }
      prepare_q8_k_batch_slot(norm_tmp, b, DRAFT_HIDDEN);
      if (!is_full) {
        prepare_q8_0_batch_slot(norm_tmp, b, DRAFT_HIDDEN);
      }
    }
    if (tid == 0u) {
      mv_batch_n = batch_n;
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

        conv_cw = tensor_f32(l->ssm_conv1d);
        size_t coff =
            (size_t)lin_idx * (DRAFT_SSM_CONV_K - 1u) * DRAFT_SSM_CONV_DIM;
        conv_cs_src =
            (draft_dn_restore_conv_src ? draft_dn_restore_conv_src
                                       : draft_dn_conv_live) +
            coff;
        conv_cs_dst = draft_dn_conv_live + coff;
        lp_dt_bias = tensor_f32(l->ssm_dt);
        lp_ssm_a = tensor_f32(l->ssm_a);
        dn_cur_lin_idx = lin_idx;
        dn_cur_batch_n = batch_n;
        dn_cur_ssm_norm = tensor_f32(l->ssm_norm);
        dn_cur_prep_q8_0 = (l->ssm_out.type == GGML_TYPE_Q8_0);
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

        fa_cur_idx = full_idx;
        fa_cur_pos = start_pos;
        fa_cur_batch_n = batch_n;
        fa_cur_qn = tensor_f32(l->attn_q_norm);
        fa_cur_kn = tensor_f32(l->attn_k_norm);
        fa_cur_prep_q8k = (l->attn_output.type == GGML_TYPE_Q6_K);
      }
    }
    smp_barrier_reset(&sense);

    matvec_batch_multi_worker(tid);
    smp_barrier_reset(&sense);

    if (!is_full) {
      draft_dn_batch_worker(tid);
      smp_barrier_reset(&sense);
      if (l->ssm_out.type != GGML_TYPE_Q8_0) {
        for (unsigned b = tid; b < batch_n; b += nw) {
          prepare_q8_k_batch_slot(qwen_scratch_b.lin.dn_out[b], b,
                                  l->ssm_out.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_worker_direct(tid, l->ssm_out, &tmp_batch[0][0], QWEN_HIDDEN,
                                 batch_n);
      lin_idx++;
    } else {
      draft_full_attn_worker(tid, &sense);
      smp_barrier_reset(&sense);
      if (l->attn_output.type != GGML_TYPE_Q6_K) {
        for (unsigned b = tid; b < batch_n; b += nw) {
          prepare_q8_0_batch_slot(qwen_scratch_c.full.attended[b], b,
                                  l->attn_output.width);
        }
        smp_barrier_reset(&sense);
      }
      matvec_batch_worker_direct(tid, l->attn_output, &tmp_batch[0][0],
                                 QWEN_HIDDEN, batch_n);
      full_idx++;
    }
    smp_barrier_reset(&sense);

    const float *pn = tensor_f32(l->post_attention_norm);
    for (unsigned b = tid; b < batch_n; b += nw) {
      add_rms_norm(x_batch[b], tmp_batch[b], norm_tmp, pn, DRAFT_HIDDEN,
                   QWEN_RMS_EPS);
      prepare_q8_k_batch_slot(norm_tmp, b, DRAFT_HIDDEN);
    }
    smp_barrier_reset(&sense);

    // A7: Balance 3584-row FFN SwiGLU across all 4 vCPUs (896 rows/vCPU).
    int prep_ffn = (l->ffn_down.type == GGML_TYPE_Q6_K) &&
                   ((l->ffn_gate.rows % (256u * nw)) == 0u);
    matvec_batch_swiglu_worker_direct(tid, l->ffn_gate, l->ffn_up,
                                      &qwen_scratch_a.ffn_gate[0][0], QWEN_FFN,
                                      batch_n, prep_ffn);
    if (prep_ffn) {
      smp_barrier_reset_swap_q8k_batch(&sense);
    } else {
      smp_barrier_reset(&sense);
      for (unsigned b = tid; b < batch_n; b += nw) {
        prepare_q8_k_batch_slot(qwen_scratch_a.ffn_gate[b], b, DRAFT_FFN);
      }
      smp_barrier_reset(&sense);
    }
    matvec_batch_worker_direct(tid, l->ffn_down, &tmp_batch[0][0], QWEN_HIDDEN,
                               batch_n);
    smp_barrier_reset(&sense);
  }

  if (compute_last) {
    if (tid == 0u) {
      unsigned last = batch_n - 1u;
      add_rms_norm(x_batch[last], tmp_batch[last], normed_buf,
                   tensor_f32(draft_output_norm), DRAFT_HIDDEN, QWEN_RMS_EPS);
      prepare_q8_k(normed_buf, DRAFT_HIDDEN);
    }
    smp_barrier_reset(&sense);
    draft_lm_head_shortlist_worker(tid);
  }
}

static unsigned draft_forward_batch_ex(const unsigned *tokens, unsigned batch_n,
                                       unsigned start_pos,
                                       int compute_last_shortlist,
                                       int ignore_eos, float *margin_out) {
  if (batch_n == 1u) {
    return draft_forward_1tok(tokens[0], start_pos, DRAFT_MODE_LIVE, 0u,
                              compute_last_shortlist, ignore_eos, margin_out);
  }
  const uint8_t *saved_wb = weights_base;
  int saved_u8 = quant_batch_u8_act;
  weights_base = draft_weights_base;
  quant_batch_u8_act =
      (use_avx512_vnni && draft_embeddings.type == GGML_TYPE_Q6_K &&
       draft_layers[0].ffn_gate.type == GGML_TYPE_Q6_K)
          ? 1
          : 0;
  dfb_tokens = tokens;
  dfb_batch_n = batch_n;
  dfb_start_pos = start_pos;
  dfb_compute_last_shortlist = compute_last_shortlist;
  draft_lm_ignore_eos = ignore_eos;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(draft_forward_batch_worker);
  draft_dn_restore_state_src = (const float *)0;
  draft_dn_restore_conv_src = (const float *)0;
  draft_state_dirty = 1;
  quant_batch_u8_act = saved_u8;
  weights_base = saved_wb;
  return compute_last_shortlist ? draft_lm_reduce_argmax(margin_out) : 0u;
}

static void draft_catch_up_only(const uint32_t *hist, unsigned target_pos) {
  if (!draft_enabled)
    return;
  if (draft_pos > target_pos)
    draft_reset_state();
  while (draft_pos < target_pos) {
    unsigned chunk = target_pos - draft_pos;
    if (chunk > AIAH_PREFILL_BATCH)
      chunk = AIAH_PREFILL_BATCH;
    unsigned toks[AIAH_PREFILL_BATCH];
    for (unsigned i = 0u; i < chunk; i++)
      toks[i] = hist[draft_pos + i];
    (void)draft_forward_batch_ex(toks, chunk, draft_pos, 0, 0, (float *)0);
    draft_pos += chunk;
  }
}

// ---------------------------------------------------------------------------
// Zero-copy 1:1 DeltaNet replay rollback for draft_sync_after_verify
// ---------------------------------------------------------------------------
static unsigned draft_replay_steps;

#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,fma"))) static void
draft_dn_replay_head_avx512(float *M, const float *layer_conv, unsigned lin,
                            unsigned h, unsigned steps) {
  for (unsigned j = 0u; j < DRAFT_SSM_STATE; j++) {
    float *row = M + j * DRAFT_SSM_STATE;
    __m512 r0 = _mm512_loadu_ps(row + 0);
    __m512 r1 = _mm512_loadu_ps(row + 16);
    __m512 r2 = _mm512_loadu_ps(row + 32);
    __m512 r3 = _mm512_loadu_ps(row + 48);
    __m512 r4 = _mm512_loadu_ps(row + 64);
    __m512 r5 = _mm512_loadu_ps(row + 80);
    __m512 r6 = _mm512_loadu_ps(row + 96);
    __m512 r7 = _mm512_loadu_ps(row + 112);

    for (unsigned b = 1u; b < steps; b++) {
      const float *q_all = layer_conv + (size_t)b * DRAFT_SSM_CONV_DIM;
      const float *kh_p = q_all + DRAFT_SSM_KEY_DIM + h * DRAFT_SSM_STATE;
      float v_j = q_all[DRAFT_SSM_KEY_DIM * 2u + h * DRAFT_SSM_STATE + j];
      __m512 vg = _mm512_set1_ps(draft_spec_gexp_ptr(lin, b)[h]);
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

      __m512 vd = _mm512_set1_ps((v_j - pred) * draft_spec_beta_ptr(lin, b)[h]);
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

__attribute__((target("avx2,fma"))) static void
draft_dn_replay_head_avx2(float *M, const float *layer_conv, unsigned lin,
                          unsigned h, unsigned steps) {
  for (unsigned j = 0u; j < DRAFT_SSM_STATE; j++) {
    float *row = M + j * DRAFT_SSM_STATE;
    float rbuf[DRAFT_SSM_STATE] __attribute__((aligned(32)));
    for (unsigned i = 0u; i < DRAFT_SSM_STATE; i += 8u)
      _mm256_store_ps(rbuf + i, _mm256_loadu_ps(row + i));
    for (unsigned b = 1u; b < steps; b++) {
      const float *q_all = layer_conv + (size_t)b * DRAFT_SSM_CONV_DIM;
      const float *kh_p = q_all + DRAFT_SSM_KEY_DIM + h * DRAFT_SSM_STATE;
      float v_j = q_all[DRAFT_SSM_KEY_DIM * 2u + h * DRAFT_SSM_STATE + j];
      __m256 vg = _mm256_set1_ps(draft_spec_gexp_ptr(lin, b)[h]);
      __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
      for (unsigned i = 0u; i < DRAFT_SSM_STATE; i += 16u) {
        __m256 s0 = _mm256_mul_ps(_mm256_load_ps(rbuf + i + 0u), vg);
        __m256 s1 = _mm256_mul_ps(_mm256_load_ps(rbuf + i + 8u), vg);
        _mm256_store_ps(rbuf + i + 0u, s0);
        _mm256_store_ps(rbuf + i + 8u, s1);
        p0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(kh_p + i + 0u), p0);
        p1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(kh_p + i + 8u), p1);
      }
      float delta_j = (v_j - hsum8_ps(_mm256_add_ps(p0, p1))) *
                      draft_spec_beta_ptr(lin, b)[h];
      __m256 vd = _mm256_set1_ps(delta_j);
      for (unsigned i = 0u; i < DRAFT_SSM_STATE; i += 16u) {
        _mm256_store_ps(rbuf + i + 0u,
                        _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + i + 0u),
                                        _mm256_load_ps(rbuf + i + 0u)));
        _mm256_store_ps(rbuf + i + 8u,
                        _mm256_fmadd_ps(vd, _mm256_loadu_ps(kh_p + i + 8u),
                                        _mm256_load_ps(rbuf + i + 8u)));
      }
    }
    for (unsigned i = 0u; i < DRAFT_SSM_STATE; i += 8u)
      _mm256_storeu_ps(row + i, _mm256_load_ps(rbuf + i));
  }
}
#endif

static void draft_dn_replay_all_worker(unsigned tid) {
  unsigned steps = draft_replay_steps;
  unsigned nw = ap_workers + 1u;
  for (unsigned lin = tid; lin < DRAFT_LIN_LAYERS; lin += nw) {
    float *cs = draft_dn_conv_live +
                (size_t)lin * (DRAFT_SSM_CONV_K - 1u) * DRAFT_SSM_CONV_DIM;
    float *cs0 = cs;
    float *cs1 = cs + DRAFT_SSM_CONV_DIM;
    float *cs2 = cs + DRAFT_SSM_CONV_DIM * 2u;
    const float *raw_base =
        draft_spec_qkv_raw +
        (size_t)lin * DRAFT_SPEC_MAX_K * DRAFT_SSM_CONV_DIM;
    const size_t row_bytes = DRAFT_SSM_CONV_DIM * sizeof(float);
    if (steps == 2u) {
      copy_bytes_single(cs0, cs1, row_bytes);
      copy_bytes_single(cs1, cs2, row_bytes);
      copy_bytes_single(cs2, raw_base + DRAFT_SSM_CONV_DIM, row_bytes);
    } else if (steps == 3u) {
      copy_bytes_single(cs0, cs2, row_bytes);
      copy_bytes_single(cs1, raw_base + DRAFT_SSM_CONV_DIM, row_bytes);
      copy_bytes_single(cs2, raw_base + 2u * DRAFT_SSM_CONV_DIM, row_bytes);
    } else {
      copy_bytes_single(
          cs0, raw_base + (size_t)(steps - 3u) * DRAFT_SSM_CONV_DIM, row_bytes);
      copy_bytes_single(
          cs1, raw_base + (size_t)(steps - 2u) * DRAFT_SSM_CONV_DIM, row_bytes);
      copy_bytes_single(
          cs2, raw_base + (size_t)(steps - 1u) * DRAFT_SSM_CONV_DIM, row_bytes);
    }
  }

  unsigned total = DRAFT_LIN_LAYERS * DRAFT_SSM_V_HEADS; // 288 heads
  float dummy_out[DRAFT_SSM_STATE] __attribute__((aligned(64)));
  for (unsigned idx = tid; idx < total; idx += nw) {
    unsigned lin = idx >> 4;
    unsigned h = idx & (DRAFT_SSM_V_HEADS - 1u);
    float *layer_state = draft_dn_state_live +
                         (size_t)lin * DRAFT_SSM_V_HEADS * DRAFT_SSM_STATE *
                             DRAFT_SSM_STATE;
    const float *layer_conv =
        draft_spec_qkv_conv +
        (size_t)lin * DRAFT_SPEC_MAX_K * DRAFT_SSM_CONV_DIM;
    float *M = layer_state + (size_t)h * DRAFT_SSM_STATE * DRAFT_SSM_STATE;
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni) {
      draft_dn_replay_head_avx512(M, layer_conv, lin, h, steps);
      continue;
    }
    if (use_avx2 && use_fma) {
      draft_dn_replay_head_avx2(M, layer_conv, lin, h, steps);
      continue;
    }
#endif
    for (unsigned b = 1u; b < steps; b++) {
      const float *q_all = layer_conv + (size_t)b * DRAFT_SSM_CONV_DIM;
      const float *k_all = q_all + DRAFT_SSM_KEY_DIM;
      const float *v_all = q_all + DRAFT_SSM_KEY_DIM * 2u;
      deltanet_step_head(M, M, q_all + h * DRAFT_SSM_STATE,
                         k_all + h * DRAFT_SSM_STATE,
                         v_all + h * DRAFT_SSM_STATE,
                         draft_spec_gexp_ptr(lin, b)[h],
                         draft_spec_beta_ptr(lin, b)[h], dummy_out);
    }
  }
}

// ---------------------------------------------------------------------------
// Public draft generation + verify sync + RAM prefix cache slot sync
// ---------------------------------------------------------------------------
static unsigned draft_generate(const uint32_t *hist, unsigned pos,
                               unsigned cur_token, unsigned k_want,
                               int ignore_eos, unsigned *draft_out) {
  if (!draft_enabled || !k_want)
    return 0u;
  if (k_want > DRAFT_SPEC_MAX_K)
    k_want = DRAFT_SPEC_MAX_K;

  // Catch up draft_pos -> pos and fuse cur_token at pos into the final batch
  // so draft_out[0] is produced in a single weight pass.
  if (draft_pos > pos)
    draft_reset_state();
  while ((pos + 1u) - draft_pos > AIAH_PREFILL_BATCH) {
    unsigned chunk = pos - draft_pos;
    if (chunk > AIAH_PREFILL_BATCH)
      chunk = AIAH_PREFILL_BATCH;
    unsigned toks[AIAH_PREFILL_BATCH];
    for (unsigned i = 0u; i < chunk; i++)
      toks[i] = hist[draft_pos + i];
    (void)draft_forward_batch_ex(toks, chunk, draft_pos, 0, 0, (float *)0);
    draft_pos += chunk;
  }

  float margin = 10.0f;
  unsigned rem = (pos + 1u) - draft_pos;
  if (rem == 1u) {
    draft_out[0] = draft_forward_1tok(cur_token, pos, DRAFT_MODE_LIVE, 0u, 1,
                                      ignore_eos, &margin);
  } else {
    unsigned tail[AIAH_PREFILL_BATCH];
    for (unsigned i = 0u; i + 1u < rem; i++)
      tail[i] = hist[draft_pos + i];
    tail[rem - 1u] = cur_token;
    draft_out[0] =
        draft_forward_batch_ex(tail, rem, draft_pos, 1, ignore_eos, &margin);
  }
  draft_pos = pos + 1u;

  // A6 Confidence-gated dynamic draft length: stop after emitting draft[d]
  // when logit margin < 1.1 or cumulative confidence < 0.33; extend up to
  // k_want (up to K = 10) when confident.
  float cum_conf = sigmoid_f(margin);
  unsigned k_done = 1u;
  if (!model_end_of_generation(draft_out[0]) && margin >= 1.1f &&
      cum_conf >= 0.33f) {
    for (unsigned d = 1u; d < k_want; d++) {
      DraftStateMode mode =
          (d == 1u) ? DRAFT_MODE_LIVE_TO_SPEC : DRAFT_MODE_SPEC;
      unsigned save_slot =
          (d + 1u < k_want && d < DRAFT_SPEC_MAX_K) ? d : 0u;
      float margin_d = 10.0f;
      draft_out[d] = draft_forward_1tok(draft_out[d - 1u], pos + d, mode,
                                        save_slot, 1, ignore_eos, &margin_d);
      k_done = d + 1u;
      if (model_end_of_generation(draft_out[d]))
        break;
      cum_conf *= sigmoid_f(margin_d);
      if (margin_d < 1.1f || cum_conf < 0.33f)
        break;
    }
  }
  draft_last_k_drafted = k_done;
  draft_last_base_pos = pos;
  return k_done;
}

static void draft_sync_after_verify(unsigned accepted_k) {
  unsigned K = draft_last_k_drafted;
  unsigned old_pos = draft_last_base_pos;
  draft_last_k_drafted = 0u;
  if (!draft_enabled || !K)
    return;

  if (K == 1u || accepted_k <= 1u) {
    // draft_dn_state_live already holds exact [0..old_pos] (0 ms no-op).
    draft_pos = old_pos + 1u;
    return;
  }
  if (accepted_k >= K) {
    // k == K (exact) or k == K + 1 (pos - 1, fused into next turn's 2-tok pass):
    // 0 ms pointer swap with draft_dn_state_spec.
    float *tmp_s = draft_dn_state_live;
    draft_dn_state_live = draft_dn_state_spec;
    draft_dn_state_spec = tmp_s;
    float *tmp_c = draft_dn_conv_live;
    draft_dn_conv_live = draft_dn_conv_spec;
    draft_dn_conv_spec = tmp_c;
    draft_pos = old_pos + K;
    return;
  }
  // 2 <= accepted_k <= K - 1: replay slots 1 .. accepted_k - 1 onto live.
  draft_replay_steps = accepted_k;
  run_parallel_tid(draft_dn_replay_all_worker);
  draft_pos = old_pos + accepted_k;
}

static uint8_t *draft_kv_slot_base;
static size_t draft_kv_slot_slice;
static int draft_kv_slot_restore;

static void draft_kv_slot_copy_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  uint8_t *slot_kv = draft_kv_slot_base;
  size_t head_slice = draft_kv_slot_slice;
  int restore = draft_kv_slot_restore;
  size_t head_live_stride = (size_t)draft_active_context * DRAFT_HEAD_DIM;
  size_t head_ram_stride =
      (size_t)DRAFT_RAM_CACHE_MAX_TOKENS * DRAFT_HEAD_DIM * sizeof(uint16_t);
  const unsigned total = DRAFT_FULL_LAYERS * DRAFT_KV_HEADS * 2u; // 24 slices
  for (unsigned idx = tid; idx < total; idx += nw) {
    unsigned i = idx >> 2;
    unsigned kvh = (idx >> 1) & 1u;
    unsigned is_v = idx & 1u;
    uint16_t *live_p =
        (is_v ? draft_kv_vals[i] : draft_kv_keys[i]) +
        (size_t)kvh * head_live_stride;
    uint8_t *ram_p = slot_kv +
                     (size_t)(2u * i + is_v) * DRAFT_RAM_SLOT_KV_STRIDE +
                     (size_t)kvh * head_ram_stride;
    if (restore)
      copy_bytes_single(live_p, ram_p, head_slice);
    else
      copy_bytes_single(ram_p, live_p, head_slice);
  }
}

static void draft_checkpoint_slot(int restore, unsigned slot, unsigned tokens,
                                  const uint32_t *hist) {
  if (!draft_enabled)
    return;
  if (!draft_ram_cache_ready || !slot || slot > DRAFT_RAM_CACHE_SLOTS ||
      !tokens || tokens > DRAFT_RAM_CACHE_MAX_TOKENS ||
      tokens > draft_active_context) {
    if (restore)
      draft_reset_state();
    return;
  }
  unsigned idx = slot - 1u;
  uint8_t *slot_kv = draft_ram_slot_kv[idx];
  uint8_t *slot_dn = draft_ram_slot_dn[idx];
  if (restore) {
    if (draft_ram_slot_tokens[idx] != tokens) {
      draft_reset_state();
      return;
    }
    draft_kv_slot_base = slot_kv;
    draft_kv_slot_slice = (size_t)tokens * DRAFT_HEAD_DIM * sizeof(uint16_t);
    draft_kv_slot_restore = 1;
    run_parallel_tid(draft_kv_slot_copy_worker);
    draft_dn_restore_state_src = (const float *)slot_dn;
    draft_dn_restore_conv_src = (const float *)(slot_dn + DRAFT_DN_STATE_BYTES);
    draft_pos = tokens;
    draft_state_dirty = 1;
    draft_last_k_drafted = 0u;
    return;
  }
  if (hist)
    draft_catch_up_only(hist, tokens);
  if (draft_pos != tokens) {
    draft_ram_slot_tokens[idx] = 0u;
    return;
  }
  draft_kv_slot_base = slot_kv;
  draft_kv_slot_slice = (size_t)tokens * DRAFT_HEAD_DIM * sizeof(uint16_t);
  draft_kv_slot_restore = 0;
  run_parallel_tid(draft_kv_slot_copy_worker);
  const void *cur_s = draft_dn_restore_state_src
                          ? (const void *)draft_dn_restore_state_src
                          : (const void *)draft_dn_state_live;
  const void *cur_c = draft_dn_restore_conv_src
                          ? (const void *)draft_dn_restore_conv_src
                          : (const void *)draft_dn_conv_live;
  if (cur_s != (const void *)slot_dn) {
    copy_checkpoint_bytes(slot_dn, cur_s, DRAFT_DN_STATE_BYTES);
    copy_checkpoint_bytes(slot_dn + DRAFT_DN_STATE_BYTES, cur_c,
                          DRAFT_DN_CONV_BYTES);
  }
  draft_ram_slot_tokens[idx] = tokens;
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
#endif
