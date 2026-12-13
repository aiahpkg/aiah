#ifndef AIAH_METAL_KERNEL_QWEN35_MTP_C
#define AIAH_METAL_KERNEL_QWEN35_MTP_C

#include "qwen35.c"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL

// Native Qwen3.5-4B 1-layer full-attention Multi-Token Prediction (MTP) draft
// engine (hidden=2560, ffn=9216, 16 Q heads / 4 KV heads, head_dim=256,
// Q4_K or Q6_K).
//
// Shared binary header contract ("MTP1") mapped at DRAFT_MODEL_BASE (8..9 GiB):
//   - 4096-byte little-endian header (AiahMtpHeader)
//   - 7 F32 norm weights (already +1.0f folded from GemmaRMSNorm), 64B aligned
//   - 8 Q4_K (144 B / 256 elems) or Q6_K (210 B / 256 elems) matrices, 64B aligned
//
// Reuses 4B's own qwen_embeddings (at MODEL_BASE) for both token embeddings and
// the Top-15,344 + 9 special + up to 1,024 dynamic shortlist LM head, and
// allocates target hidden-state capture + 1-layer FP16 KV + 8 RAM prefix slots
// inside DRAFT_CACHE_BASE (9..10 GiB).
#define AIAH_MTP_MAGIC 0x3150544Du /* "MTP1" */
#define AIAH_MTP_VERSION 1u

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t hidden;      /* 2560 */
  uint32_t ffn;         /* 9216 */
  uint32_t q_dim;       /* 8192 */
  uint32_t kv_dim;      /* 1024 */
  uint32_t o_in;        /* 4096 */
  uint32_t head_dim;    /* 256 */
  uint32_t weight_type; /* 12 = GGML_TYPE_Q4_K, 14 = GGML_TYPE_Q6_K */
  uint32_t q6k_mask;    /* bit i = 1 -> matrix i is Q6_K instead of weight_type */
  uint64_t total_bytes;
  /* 7 F32 norm offsets (already +1.0f folded from GemmaRMSNorm), 64B aligned: */
  uint64_t off_pre_fc_norm_emb; /* [2560] F32 */
  uint64_t off_pre_fc_norm_hid; /* [2560] F32 */
  uint64_t off_input_ln;        /* [2560] F32 */
  uint64_t off_post_attn_ln;    /* [2560] F32 */
  uint64_t off_q_norm;          /* [256]  F32 */
  uint64_t off_k_norm;          /* [256]  F32 */
  uint64_t off_final_norm;      /* [2560] F32 */
  /* 8 Q4_K/Q6_K matrix offsets (row-major, 144 B or 210 B per 256 elems), 64B aligned: */
  uint64_t off_fc;        /* [2560, 5120] Q4_K/Q6_K */
  uint64_t off_q_proj;    /* [8192, 2560] Q4_K/Q6_K */
  uint64_t off_k_proj;    /* [1024, 2560] Q4_K/Q6_K */
  uint64_t off_v_proj;    /* [1024, 2560] Q4_K/Q6_K */
  uint64_t off_o_proj;    /* [2560, 4096] Q4_K/Q6_K */
  uint64_t off_gate_proj; /* [9216, 2560] Q4_K/Q6_K */
  uint64_t off_up_proj;   /* [9216, 2560] Q4_K/Q6_K */
  uint64_t off_down_proj; /* [2560, 9216] Q4_K/Q6_K */
} AiahMtpHeader;

#ifndef AIAH_MTP_Q4K_SHORTLIST
#define AIAH_MTP_Q4K_SHORTLIST 0
#endif

// Two-stage MTP shortlist defaults (zero weight-pin changes; keeps Q6_K +
// quant_batch_u8_act = 1):
// Stage 1 scores the top-4,096 most common BPE shortlist rows (~8.2 MiB Q6_K,
// L3-resident) plus 9 special & up to 1,024 dynamic prompt/output tokens.
// Stage 2 (rows 4,096..15,343; ~22.5 MiB) is skipped whenever Stage 1's top-1
// beats top-2 by >= MTP_SL_STAGE1_MARGIN logit units (~245:1 probability ratio).
#ifndef MTP_SL_STAGE1_ROWS
#define MTP_SL_STAGE1_ROWS 4096u
#endif
#ifndef MTP_SL_STAGE1_MARGIN
#define MTP_SL_STAGE1_MARGIN 5.5f
#endif

enum {
  MTP_HIDDEN = QWEN_HIDDEN,                                 // 2560
  MTP_FC_IN = QWEN_HIDDEN * 2,                              // 5120
  MTP_FFN = QWEN_FFN,                                       // 9216
  MTP_HEADS = QWEN_HEADS,                                   // 16
  MTP_KV_HEADS = QWEN_KV_HEADS,                             // 4
  MTP_HEAD_DIM = QWEN_HEAD_DIM,                             // 256
  MTP_Q_DIM = MTP_HEADS * MTP_HEAD_DIM * 2,                 // 8192
  MTP_KV_DIM = MTP_KV_HEADS * MTP_HEAD_DIM,                 // 1024
  MTP_O_IN = MTP_HEADS * MTP_HEAD_DIM,                      // 4096
  MTP_ROPE_HALF = QWEN_ROPE_HALF,                           // 32
  MTP_VOCAB = QWEN_VOCAB,                                   // 248320
  MTP_SHORTLIST_BASE = 15344,
  MTP_PACKED_SL_MAX = 15344,
  MTP_SPECIAL_COUNT = 9,
  MTP_DYN_CAP = 1024,
  MTP_DYN_TOTAL_MAX = MTP_SPECIAL_COUNT + MTP_DYN_CAP,      // 1033
  MTP_DYN_SLOTS = 1040,
  MTP_EMBD_ROW_BYTES = (MTP_HIDDEN / 256) * 210,            // 2100 B (Q6_K max)
  MTP_SL_Q4K_ROW_BYTES = (MTP_HIDDEN / 256) * 144,          // 1440 B (Q4_K opt-in)
  MTP_BITMAP_BYTES = (MTP_VOCAB + 7) / 8,                   // 31040 B
  MTP_SPEC_MAX_K = 15,
  MTP_RAM_CACHE_SLOTS = QWEN_RAM_CACHE_SLOTS,               // 8
  MTP_RAM_CACHE_MAX_TOKENS = QWEN_RAM_CACHE_MAX_TOKENS,     // 1024
};

#define MTP_RAM_SLOT_KV_STRIDE                                                 \
  ((size_t)MTP_RAM_CACHE_MAX_TOKENS * MTP_KV_DIM * sizeof(uint16_t))
#define MTP_RAM_SLOT_KV_BYTES (2u * MTP_RAM_SLOT_KV_STRIDE)
#define MTP_RAM_SLOT_LAST_H_BYTES ((size_t)MTP_HIDDEN * sizeof(uint16_t))

// Guest-visible persistence header at offset 0 of DRAFT_CACHE_BASE (128 B).
// Mirrored identically in scripts/boot/metal/serve/constants.mts (metal-prefix-v4):
//   [0..7]   : magic ("MTPP"), version (1)
//   [8..15]  : slot0 { tokens, kv_start }
//   [16..79] : ram_slots[0..7] { tokens, kv_start } (8 B each, non-clobbering)
//   [80..127]: reserved
#define MTP_PERSIST_MAGIC 0x5050544Du /* "MTPP" */
#define MTP_PERSIST_VERSION 1u

typedef struct {
  uint32_t tokens;
  uint32_t kv_start;
} MtpSlotMeta;

typedef struct {
  uint32_t magic;
  uint32_t version;
  MtpSlotMeta slot0;
  MtpSlotMeta ram_slots[MTP_RAM_CACHE_SLOTS];
  uint32_t reserved[12];
} MtpPersistHeader;

_Static_assert(sizeof(MtpPersistHeader) == 128u,
               "MtpPersistHeader must be exactly 128 bytes");

static const uint32_t mtp_special_tokens[MTP_SPECIAL_COUNT] = {
    248044u, 248045u, 248046u, 248058u, 248059u,
    248066u, 248067u, 248068u, 248069u,
};

static int mtp_enabled;
static const uint8_t *mtp_weights_base;
static const uint8_t *mtp_qwen_emb_base;
static uint32_t mtp_embd_type;
static size_t mtp_embd_row_bytes;

// Indexed MTP tensors (offsets relative to mtp_weights_base).
static Tensor mtp_pre_fc_norm_emb;
static Tensor mtp_pre_fc_norm_hid;
static Tensor mtp_input_ln;
static Tensor mtp_post_attn_ln;
static Tensor mtp_q_norm;
static Tensor mtp_k_norm;
static Tensor mtp_final_norm;
static Tensor mtp_fc;
static Tensor mtp_q_proj;
static Tensor mtp_k_proj;
static Tensor mtp_v_proj;
static Tensor mtp_o_proj;
static Tensor mtp_gate_proj;
static Tensor mtp_up_proj;
static Tensor mtp_down_proj;

// Runtime buffers allocated inside DRAFT_CACHE_BASE (9..10 GiB).
static MtpPersistHeader *mtp_persist_meta; // offset 0 (128 B)
static uint16_t *mtp_target_h_f16; // [active_context][2560] FP16
static uint16_t *mtp_kv_k;         // [4][active_context][256] FP16
static uint16_t *mtp_kv_v;         // [4][active_context][256] FP16
static float *mtp_attn_scores;     // [16][active_context] F32
static uint8_t *mtp_dyn_rows;      // [1040][row_bytes] copied from 4B embd (Q6_K default; opt-in Q4_K)
static uint32_t *mtp_dyn_ids;      // [1040]
static uint8_t *mtp_dyn_bitmap;    // [31040 B]
static uint8_t *mtp_packed_sl_rows; // [15344][row_bytes] packed shortlist (30.73 MiB Q6_K default)
static uint32_t mtp_packed_sl_ids[MTP_PACKED_SL_MAX];
static uint8_t mtp_packed_sl_bitmap[MTP_BITMAP_BYTES];
static unsigned mtp_packed_sl_count;
static unsigned mtp_special_dyn_count = MTP_SPECIAL_COUNT;
static uint8_t *mtp_ram_slot_kv[MTP_RAM_CACHE_SLOTS];
static uint16_t *mtp_ram_slot_last_h[MTP_RAM_CACHE_SLOTS];
static unsigned mtp_ram_slot_tokens[MTP_RAM_CACHE_SLOTS];
static unsigned mtp_ram_slot_kv_start[MTP_RAM_CACHE_SLOTS];
static int mtp_ram_cache_ready;

static unsigned mtp_active_context;
static unsigned mtp_dyn_count;
static unsigned mtp_dyn_evict_idx;
// MTP KV window [mtp_kv_start .. mtp_pos - 1] holds exact target-backed K/V.
static unsigned mtp_kv_start;
static unsigned mtp_pos;
static unsigned mtp_last_base_pos;

// Autoregressive FP32 hidden state passed between consecutive draft steps d->d+1.
static float mtp_h_state[MTP_HIDDEN] __attribute__((aligned(64)));

// Multi-request batched MTP state (4 concurrent slots in SAMPLER_MULTIREQ).
// Buffers allocated in DRAFT_CACHE_BASE strictly AFTER mtp_packed_sl_rows so
// zero persistent MtpPersistHeader / mtpCacheLayout offsets change.
enum {
  MTP_MR_PRIV_KV_SLOTS = MTP_RAM_CACHE_MAX_TOKENS + MTP_SPEC_MAX_K + 16u,
};
static uint16_t *mtp_mr_target_h_f16[AIAH_MAX_CONCURRENT_REQS];
static uint16_t *mtp_mr_kv_k[AIAH_MAX_CONCURRENT_REQS];
static uint16_t *mtp_mr_kv_v[AIAH_MAX_CONCURRENT_REQS];
static int mtp_mr_ready;
static uint32_t mtp_mr_shared_tok[MTP_RAM_CACHE_MAX_TOKENS];
static unsigned mtp_mr_shared_tok_len;
static unsigned mtp_mr_shared_kv_filled;
static uint32_t mtp_mr_slot_tok[AIAH_MAX_CONCURRENT_REQS]
                               [MTP_RAM_CACHE_MAX_TOKENS];
static unsigned mtp_mr_slot_tok_len[AIAH_MAX_CONCURRENT_REQS];
static unsigned mtp_mr_slot_shared_len[AIAH_MAX_CONCURRENT_REQS];
static unsigned mtp_mr_slot_kv_start[AIAH_MAX_CONCURRENT_REQS];
static unsigned mtp_mr_slot_priv_base[AIAH_MAX_CONCURRENT_REQS];
static unsigned mtp_mr_slot_pos[AIAH_MAX_CONCURRENT_REQS];
static float mtp_mr_h_state[AIAH_MAX_CONCURRENT_REQS][MTP_HIDDEN]
    __attribute__((aligned(64)));

static inline uintptr_t mtp_align64(uintptr_t ptr) {
  return (ptr + 63u) & ~(uintptr_t)63u;
}

static inline void mtp_clear_slot0_meta(void) {
  if (mtp_persist_meta) {
    mtp_persist_meta->slot0.tokens = 0u;
    mtp_persist_meta->slot0.kv_start = 0u;
  }
}

static inline void mtp_invalidate_slot(unsigned slot) {
  if (mtp_ram_cache_ready && slot >= 1u && slot <= MTP_RAM_CACHE_SLOTS) {
    unsigned idx = slot - 1u;
    mtp_ram_slot_tokens[idx] = 0u;
    mtp_ram_slot_kv_start[idx] = 0u;
    if (mtp_persist_meta) {
      mtp_persist_meta->ram_slots[idx].tokens = 0u;
      mtp_persist_meta->ram_slots[idx].kv_start = 0u;
    }
  }
}

// ---------------------------------------------------------------------------
// Fast SIMD FP16 -> FP32 hidden-state loader
// ---------------------------------------------------------------------------
#ifndef AIAH_HOST_TEST
__attribute__((target("avx512f,f16c"))) static void
mtp_f16_to_f32_avx512(float *dst, const uint16_t *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 16u <= n; i += 16u) {
    __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src + i)));
    _mm512_storeu_ps(dst + i, v);
  }
  for (; i < n; i++)
    dst[i] = half_value[src[i]];
}

__attribute__((target("avx2,f16c"))) static void
mtp_f16_to_f32_avx2(float *dst, const uint16_t *src, unsigned n) {
  unsigned i = 0u;
  for (; i + 8u <= n; i += 8u) {
    __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < n; i++)
    dst[i] = half_value[src[i]];
}
#endif

static inline void mtp_load_f16_to_f32(float *dst, const uint16_t *src,
                                       unsigned n) {
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni) {
    mtp_f16_to_f32_avx512(dst, src, n);
    return;
  }
  if (use_avx2 && use_f16c) {
    mtp_f16_to_f32_avx2(dst, src, n);
    return;
  }
#endif
  for (unsigned i = 0u; i < n; i++)
    dst[i] = half_value[src[i]];
}

// ---------------------------------------------------------------------------
// Non-fatal MTP1 binary header indexing & validation
// ---------------------------------------------------------------------------
static int mtp_bind_tensor(uint64_t off, uint32_t width, uint32_t rows,
                           uint32_t type, uint64_t total_bytes, Tensor *out) {
  if (off < sizeof(AiahMtpHeader) || (off & 63ull) != 0ull)
    return 0;
  size_t rb = tensor_row_bytes_safe(width, type);
  if (!rb)
    return 0;
  uint64_t need = (uint64_t)rows * (uint64_t)rb;
  if (off > total_bytes || need > total_bytes - off)
    return 0;
  out->offset = off;
  out->width = width;
  out->rows = rows;
  out->type = type;
  return 1;
}

static int mtp_index(const uint8_t *base, uint64_t bytes) {
  mtp_enabled = 0;
  mtp_packed_sl_count = 0u;
  mtp_weights_base = (const uint8_t *)0;
  mtp_qwen_emb_base = (const uint8_t *)0;
  mtp_embd_type = GGML_TYPE_Q6_K;
  mtp_embd_row_bytes = MTP_EMBD_ROW_BYTES;
  if (!base || bytes < sizeof(AiahMtpHeader) || bytes > 0x40000000ull)
    return 0;
  int valid_emb_type = (qwen_embeddings.type == GGML_TYPE_Q6_K
#if AIAH_ENABLE_Q5_K
                        || qwen_embeddings.type == GGML_TYPE_Q5_K
#endif
#if AIAH_ENABLE_Q4_K
                        || qwen_embeddings.type == GGML_TYPE_Q4_K
#endif
  );
  if (!valid_emb_type || qwen_embeddings.width != MTP_HIDDEN ||
      qwen_embeddings.rows != MTP_VOCAB)
    return 0;

  AiahMtpHeader hdr;
  __builtin_memcpy(&hdr, base, sizeof(hdr));
  if (hdr.magic != AIAH_MTP_MAGIC || hdr.version != AIAH_MTP_VERSION)
    return 0;
  if (hdr.hidden != MTP_HIDDEN || hdr.ffn != MTP_FFN ||
      hdr.q_dim != MTP_Q_DIM || hdr.kv_dim != MTP_KV_DIM ||
      hdr.o_in != MTP_O_IN || hdr.head_dim != MTP_HEAD_DIM ||
      (hdr.weight_type != GGML_TYPE_Q4_K && hdr.weight_type != GGML_TYPE_Q6_K) ||
      (hdr.q6k_mask & ~0xffu) != 0u)
    return 0;
  if (hdr.total_bytes < sizeof(AiahMtpHeader) || hdr.total_bytes > bytes)
    return 0;

  uint64_t tb = hdr.total_bytes;
  uint32_t wt = hdr.weight_type;
  uint32_t qm = hdr.q6k_mask;
  uint32_t wt0 = (qm & (1u << 0)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt1 = (qm & (1u << 1)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt2 = (qm & (1u << 2)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt3 = (qm & (1u << 3)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt4 = (qm & (1u << 4)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt5 = (qm & (1u << 5)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt6 = (qm & (1u << 6)) ? GGML_TYPE_Q6_K : wt;
  uint32_t wt7 = (qm & (1u << 7)) ? GGML_TYPE_Q6_K : wt;
  if (!mtp_bind_tensor(hdr.off_pre_fc_norm_emb, MTP_HIDDEN, 1u, GGML_TYPE_F32,
                       tb, &mtp_pre_fc_norm_emb) ||
      !mtp_bind_tensor(hdr.off_pre_fc_norm_hid, MTP_HIDDEN, 1u, GGML_TYPE_F32,
                       tb, &mtp_pre_fc_norm_hid) ||
      !mtp_bind_tensor(hdr.off_input_ln, MTP_HIDDEN, 1u, GGML_TYPE_F32, tb,
                       &mtp_input_ln) ||
      !mtp_bind_tensor(hdr.off_post_attn_ln, MTP_HIDDEN, 1u, GGML_TYPE_F32, tb,
                       &mtp_post_attn_ln) ||
      !mtp_bind_tensor(hdr.off_q_norm, MTP_HEAD_DIM, 1u, GGML_TYPE_F32, tb,
                       &mtp_q_norm) ||
      !mtp_bind_tensor(hdr.off_k_norm, MTP_HEAD_DIM, 1u, GGML_TYPE_F32, tb,
                       &mtp_k_norm) ||
      !mtp_bind_tensor(hdr.off_final_norm, MTP_HIDDEN, 1u, GGML_TYPE_F32, tb,
                       &mtp_final_norm) ||
      !mtp_bind_tensor(hdr.off_fc, MTP_FC_IN, MTP_HIDDEN, wt0, tb, &mtp_fc) ||
      !mtp_bind_tensor(hdr.off_q_proj, MTP_HIDDEN, MTP_Q_DIM, wt1, tb,
                       &mtp_q_proj) ||
      !mtp_bind_tensor(hdr.off_k_proj, MTP_HIDDEN, MTP_KV_DIM, wt2, tb,
                       &mtp_k_proj) ||
      !mtp_bind_tensor(hdr.off_v_proj, MTP_HIDDEN, MTP_KV_DIM, wt3, tb,
                       &mtp_v_proj) ||
      !mtp_bind_tensor(hdr.off_o_proj, MTP_O_IN, MTP_HIDDEN, wt4, tb,
                       &mtp_o_proj) ||
      !mtp_bind_tensor(hdr.off_gate_proj, MTP_HIDDEN, MTP_FFN, wt5, tb,
                       &mtp_gate_proj) ||
      !mtp_bind_tensor(hdr.off_up_proj, MTP_HIDDEN, MTP_FFN, wt6, tb,
                       &mtp_up_proj) ||
      !mtp_bind_tensor(hdr.off_down_proj, MTP_FFN, MTP_HIDDEN, wt7, tb,
                       &mtp_down_proj))
    return 0;

  mtp_weights_base = base;
  mtp_qwen_emb_base = weights_base + qwen_embeddings.offset;
  mtp_embd_type = qwen_embeddings.type;
  mtp_embd_row_bytes = tensor_row_bytes(qwen_embeddings.width, mtp_embd_type);
  mtp_enabled = 1;
  return 1;
}

static inline void mtp_dequant_emb_row(uint32_t tok, float *out) {
  const uint8_t *src = mtp_qwen_emb_base + (size_t)tok * mtp_embd_row_bytes;
#if AIAH_ENABLE_Q6_K
  if (mtp_embd_type == GGML_TYPE_Q6_K) {
    dequant_row_q6_k(src, out, MTP_HIDDEN);
    return;
  }
#endif
#if AIAH_ENABLE_Q5_K
  if (mtp_embd_type == GGML_TYPE_Q5_K) {
    dequant_row_q5_k(src, out, MTP_HIDDEN);
    return;
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (mtp_embd_type == GGML_TYPE_Q4_K) {
    dequant_row_q4_k(src, out, MTP_HIDDEN);
    return;
  }
#endif
  fail();
}

static inline uint32_t mtp_sl_type(void) {
#if defined(AIAH_MTP_Q4K_SHORTLIST) && AIAH_MTP_Q4K_SHORTLIST && AIAH_ENABLE_Q4_K
  return GGML_TYPE_Q4_K;
#else
  return mtp_embd_type;
#endif
}

static inline size_t mtp_sl_row_bytes(void) {
#if defined(AIAH_MTP_Q4K_SHORTLIST) && AIAH_MTP_Q4K_SHORTLIST && AIAH_ENABLE_Q4_K
  return (size_t)MTP_SL_Q4K_ROW_BYTES;
#else
  return mtp_embd_row_bytes;
#endif
}

#if defined(AIAH_MTP_Q4K_SHORTLIST) && AIAH_MTP_Q4K_SHORTLIST && AIAH_ENABLE_Q4_K
// Opt-in asymmetric per-32-weight GGML Q4_K quantizer (256-weight super-blocks,
// 144 B/block). Disabled by default (AIAH_MTP_Q4K_SHORTLIST=0) so MTP shortlist
// stays exact Q6_K memcpy (preserving draft hit rate and u8 batch activations).
static void mtp_quantize_row_q4_k(const float *x, uint8_t *dst,
                                  unsigned width) {
  unsigned nb = width / 256u;
  for (unsigned bi = 0u; bi < nb; bi++) {
    const float *xb = x + (size_t)bi * 256u;
    float sub_scale[8];
    float sub_min[8];
    float max_sc = 0.0f;
    float max_min = 0.0f;
    for (unsigned j = 0u; j < 8u; j++) {
      const float *s = xb + (size_t)j * 32u;
      float mn = 0.0f;
      float mx = 0.0f;
      for (unsigned l = 0u; l < 32u; l++) {
        float v = s[l];
        if (!(v == v))
          v = 0.0f;
        if (v < mn)
          mn = v;
        if (v > mx)
          mx = v;
      }
      float sm = -mn;
      float sc = (mx - mn) * (1.0f / 15.0f);
      sub_min[j] = sm;
      sub_scale[j] = sc;
      if (sc > max_sc)
        max_sc = sc;
      if (sm > max_min)
        max_min = sm;
    }
    uint16_t d_bits = float_half(max_sc * (1.0f / 63.0f));
    uint16_t dm_bits = float_half(max_min * (1.0f / 63.0f));
    float d_eff = half_value[d_bits];
    float dm_eff = half_value[dm_bits];
    float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
    float inv_dm = (dm_eff > 0.0f) ? (1.0f / dm_eff) : 0.0f;
    uint8_t sc[8];
    uint8_t m[8];
    for (unsigned j = 0u; j < 8u; j++) {
      float fsc = sub_scale[j] * inv_d;
      int qsc = !(fsc > 0.0f) ? 0 : (fsc >= 63.0f ? 63 : (int)(fsc + 0.5f));
      float fm = sub_min[j] * inv_dm;
      int qm = !(fm > 0.0f) ? 0 : (fm >= 63.0f ? 63 : (int)(fm + 0.5f));
      sc[j] = (uint8_t)qsc;
      m[j] = (uint8_t)qm;
    }
    uint8_t *blk = dst + (size_t)bi * 144u;
    __builtin_memcpy(blk + 0, &d_bits, sizeof(d_bits));
    __builtin_memcpy(blk + 2, &dm_bits, sizeof(dm_bits));
    uint8_t *scales = blk + 4;
    for (unsigned j = 0u; j < 4u; j++) {
      scales[j] = (uint8_t)((sc[j] & 63u) | ((sc[j + 4u] >> 4) << 6));
      scales[j + 4u] = (uint8_t)((m[j] & 63u) | ((m[j + 4u] >> 4) << 6));
      scales[j + 8u] =
          (uint8_t)((sc[j + 4u] & 0x0fu) | ((m[j + 4u] & 0x0fu) << 4));
    }
    uint8_t *qs = blk + 16;
    for (unsigned g = 0u; g < 4u; g++) {
      const float *s0 = xb + (size_t)(g * 2u + 0u) * 32u;
      const float *s1 = xb + (size_t)(g * 2u + 1u) * 32u;
      float d0 = d_eff * (float)sc[g * 2u + 0u];
      float m0 = dm_eff * (float)m[g * 2u + 0u];
      float id0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
      float d1 = d_eff * (float)sc[g * 2u + 1u];
      float m1 = dm_eff * (float)m[g * 2u + 1u];
      float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
      for (unsigned l = 0u; l < 32u; l++) {
        float v0 = s0[l];
        if (!(v0 == v0))
          v0 = 0.0f;
        int q0 = 0;
        if (id0 > 0.0f) {
          float s = (v0 + m0) * id0;
          if (!(s > 0.0f))
            q0 = 0;
          else if (s >= 15.0f)
            q0 = 15;
          else
            q0 = (int)(s + 0.5f);
        }
        float v1 = s1[l];
        if (!(v1 == v1))
          v1 = 0.0f;
        int q1 = 0;
        if (id1 > 0.0f) {
          float s = (v1 + m1) * id1;
          if (!(s > 0.0f))
            q1 = 0;
          else if (s >= 15.0f)
            q1 = 15;
          else
            q1 = (int)(s + 0.5f);
        }
        qs[l] = (uint8_t)((unsigned)q0 | ((unsigned)q1 << 4));
      }
      qs += 32;
    }
  }
}
#endif

static inline void mtp_pack_sl_row(uint32_t tok, uint8_t *dst) {
#if defined(AIAH_MTP_Q4K_SHORTLIST) && AIAH_MTP_Q4K_SHORTLIST && AIAH_ENABLE_Q4_K
  if (mtp_embd_type == GGML_TYPE_Q4_K) {
    copy_bytes_single(dst, mtp_qwen_emb_base + (size_t)tok * MTP_SL_Q4K_ROW_BYTES,
                      MTP_SL_Q4K_ROW_BYTES);
    return;
  }
  float tmp[MTP_HIDDEN] __attribute__((aligned(64)));
  mtp_dequant_emb_row(tok, tmp);
  mtp_quantize_row_q4_k(tmp, dst, MTP_HIDDEN);
#else
  copy_bytes_single(dst, mtp_qwen_emb_base + (size_t)tok * mtp_embd_row_bytes,
                    mtp_embd_row_bytes);
#endif
}

// ---------------------------------------------------------------------------
// Dynamic prompt + output shortlist management (uses 4B's own qwen_embeddings)
// ---------------------------------------------------------------------------
static void mtp_dyn_reset(void) {
  if (!mtp_enabled || !mtp_dyn_bitmap)
    return;
  if (mtp_packed_sl_count > 0u)
    copy_bytes_single(mtp_dyn_bitmap, mtp_packed_sl_bitmap, MTP_BITMAP_BYTES);
  else
    zero_bytes_single(mtp_dyn_bitmap, MTP_BITMAP_BYTES);
  for (unsigned i = 0u; i < mtp_special_dyn_count; i++) {
    uint32_t tok = mtp_dyn_ids[i];
    mtp_dyn_bitmap[tok >> 3] |= (uint8_t)(1u << (tok & 7u));
  }
  mtp_dyn_count = mtp_special_dyn_count;
  mtp_dyn_evict_idx = mtp_special_dyn_count;
}

static inline void mtp_dyn_add_token(uint32_t tok) {
  if (!mtp_enabled || !mtp_dyn_bitmap || tok >= MTP_VOCAB)
    return;
  if (!mtp_packed_sl_count && tok < MTP_SHORTLIST_BASE)
    return;
  uint32_t byte_i = tok >> 3;
  uint8_t bit = (uint8_t)(1u << (tok & 7u));
  if (mtp_dyn_bitmap[byte_i] & bit)
    return;
  unsigned slot;
  if (mtp_dyn_count < MTP_DYN_TOTAL_MAX) {
    slot = mtp_dyn_count++;
  } else {
    if (mtp_special_dyn_count >= MTP_DYN_TOTAL_MAX)
      return;
    if (mtp_dyn_evict_idx < mtp_special_dyn_count ||
        mtp_dyn_evict_idx >= MTP_DYN_TOTAL_MAX)
      mtp_dyn_evict_idx = mtp_special_dyn_count;
    slot = mtp_dyn_evict_idx++;
    if (mtp_dyn_evict_idx >= MTP_DYN_TOTAL_MAX)
      mtp_dyn_evict_idx = mtp_special_dyn_count;
    uint32_t old_tok = mtp_dyn_ids[slot];
    if (old_tok < MTP_VOCAB)
      mtp_dyn_bitmap[old_tok >> 3] &= (uint8_t)~(1u << (old_tok & 7u));
  }
  mtp_dyn_bitmap[byte_i] |= bit;
  uint8_t *dst = mtp_dyn_rows + (size_t)slot * mtp_sl_row_bytes();
  mtp_pack_sl_row(tok, dst);
  mtp_dyn_ids[slot] = tok;
}

static unsigned mtp_pack_count;

static void mtp_pack_shortlist_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  unsigned n = mtp_pack_count;
  unsigned per = (n + nw - 1u) / nw;
  unsigned start = tid * per;
  unsigned end = start + per;
  if (end > n)
    end = n;
  uint8_t *dst_base = mtp_packed_sl_rows;
  size_t sl_row_bytes = mtp_sl_row_bytes();
  for (unsigned i = start; i < end; i++) {
    uint32_t tok = mtp_packed_sl_ids[i];
    mtp_pack_sl_row(tok, dst_base + (size_t)i * sl_row_bytes);
  }
}

static void mtp_load_shortlist(const uint32_t *ids, unsigned count) {
  if (!mtp_enabled || !mtp_packed_sl_rows || !ids)
    return;
  if (count < 16u || count > MTP_PACKED_SL_MAX || (count & 15u) != 0u)
    return;
  if (mtp_packed_sl_count == count && mtp_packed_sl_ids[0] == ids[0] &&
      mtp_packed_sl_ids[count >> 1] == ids[count >> 1] &&
      mtp_packed_sl_ids[count - 1u] == ids[count - 1u])
    return;
  unsigned n_vocab = qwen_embeddings.rows;
  uint32_t prev = 0u;
  for (unsigned i = 0u; i < count; i++) {
    uint32_t tok = ids[i];
    if (tok >= n_vocab || model_end_of_generation(tok))
      return;
    if (i > 0u && tok <= prev)
      return;
    prev = tok;
  }
  zero_bytes_single(mtp_packed_sl_bitmap, MTP_BITMAP_BYTES);
  for (unsigned i = 0u; i < count; i++) {
    uint32_t tok = ids[i];
    mtp_packed_sl_ids[i] = tok;
    mtp_packed_sl_bitmap[tok >> 3] |= (uint8_t)(1u << (tok & 7u));
  }
  mtp_pack_count = count;
  run_parallel_tid(mtp_pack_shortlist_worker);
  size_t sl_row_bytes = mtp_sl_row_bytes();
  unsigned sp_n = 0u;
  for (unsigned i = 0u; i < MTP_SPECIAL_COUNT; i++) {
    uint32_t tok = mtp_special_tokens[i];
    if (mtp_packed_sl_bitmap[tok >> 3] & (uint8_t)(1u << (tok & 7u)))
      continue;
    mtp_pack_sl_row(tok, mtp_dyn_rows + (size_t)sp_n * sl_row_bytes);
    mtp_dyn_ids[sp_n] = tok;
    sp_n++;
  }
  mtp_special_dyn_count = sp_n;
  mtp_packed_sl_count = count;
  mtp_dyn_reset();
}

static int mtp_init_cache(uintptr_t storage_base, size_t storage_capacity,
                          unsigned ctx) {
  if (!mtp_enabled || !ctx)
    return 0;
  uintptr_t end_limit = storage_base + storage_capacity;
  uintptr_t ptr = mtp_align64(storage_base);

  size_t target_h_bytes = (size_t)ctx * MTP_HIDDEN * sizeof(uint16_t);
  size_t kv_bytes = (size_t)MTP_KV_HEADS * (size_t)ctx * MTP_HEAD_DIM *
                    sizeof(uint16_t);
  size_t scores_bytes = (size_t)MTP_HEADS * (size_t)ctx * sizeof(float);

  mtp_persist_meta = (MtpPersistHeader *)ptr;
  ptr = mtp_align64(ptr + sizeof(MtpPersistHeader));
  mtp_target_h_f16 = (uint16_t *)ptr;
  ptr = mtp_align64(ptr + target_h_bytes);
  mtp_kv_k = (uint16_t *)ptr;
  ptr = mtp_align64(ptr + kv_bytes);
  mtp_kv_v = (uint16_t *)ptr;
  ptr = mtp_align64(ptr + kv_bytes);
  mtp_attn_scores = (float *)ptr;
  ptr = mtp_align64(ptr + scores_bytes);
  mtp_dyn_rows = (uint8_t *)ptr;
  ptr = mtp_align64(ptr + (size_t)MTP_DYN_SLOTS * MTP_EMBD_ROW_BYTES);
  mtp_dyn_ids = (uint32_t *)ptr;
  ptr = mtp_align64(ptr + (size_t)MTP_DYN_SLOTS * sizeof(uint32_t));
  mtp_dyn_bitmap = (uint8_t *)ptr;
  ptr = mtp_align64(ptr + MTP_BITMAP_BYTES);

  if (ptr > end_limit) {
    mtp_persist_meta = (MtpPersistHeader *)0;
    mtp_enabled = 0;
    return 0;
  }

  zero_bytes_single(mtp_persist_meta, sizeof(MtpPersistHeader));
  mtp_persist_meta->magic = MTP_PERSIST_MAGIC;
  mtp_persist_meta->version = MTP_PERSIST_VERSION;

  mtp_active_context = ctx;
  mtp_kv_start = 0u;
  mtp_pos = 0u;
  mtp_last_base_pos = 0u;

  // Optional 8 in-RAM prefix cache slots (~32 MiB total; demand-paged).
  size_t slot_stride = mtp_align64(MTP_RAM_SLOT_KV_BYTES) +
                       mtp_align64(MTP_RAM_SLOT_LAST_H_BYTES);
  size_t slots_need = (size_t)MTP_RAM_CACHE_SLOTS * slot_stride;
  if (ptr + slots_need <= end_limit) {
    for (unsigned s = 0u; s < MTP_RAM_CACHE_SLOTS; s++) {
      mtp_ram_slot_kv[s] = (uint8_t *)ptr;
      ptr = mtp_align64(ptr + MTP_RAM_SLOT_KV_BYTES);
      mtp_ram_slot_last_h[s] = (uint16_t *)ptr;
      ptr = mtp_align64(ptr + MTP_RAM_SLOT_LAST_H_BYTES);
      mtp_ram_slot_tokens[s] = 0u;
      mtp_ram_slot_kv_start[s] = 0u;
    }
    mtp_ram_cache_ready = 1;
  } else {
    mtp_ram_cache_ready = 0;
  }

  // Optional packed ASCII/English shortlist rows (15,344 * 2,100 B = 30.73 MiB
  // Q6_K default; 21.07 MiB when opt-in AIAH_MTP_Q4K_SHORTLIST=1), placed
  // strictly AFTER all persistent/RAM-slot buffers so zero mtpCacheLayout
  // offsets change.
  size_t sl_row_bytes = mtp_sl_row_bytes();
  size_t packed_sl_bytes = (size_t)MTP_PACKED_SL_MAX * sl_row_bytes;
  if (ptr + packed_sl_bytes <= end_limit) {
    mtp_packed_sl_rows = (uint8_t *)ptr;
    ptr = mtp_align64(ptr + packed_sl_bytes);
  } else {
    mtp_packed_sl_rows = (uint8_t *)0;
  }
  mtp_packed_sl_count = 0u;
  mtp_special_dyn_count = MTP_SPECIAL_COUNT;

  // Optional 4-slot batched multi-request MTP buffers (~36.5 MiB inside the
  // 1 GiB DRAFT_CACHE_BASE window), placed strictly AFTER mtp_packed_sl_rows.
  size_t mr_h_bytes =
      (size_t)MTP_RAM_CACHE_MAX_TOKENS * MTP_HIDDEN * sizeof(uint16_t);
  size_t mr_kv_bytes = (size_t)MTP_KV_HEADS * (size_t)MTP_MR_PRIV_KV_SLOTS *
                       MTP_HEAD_DIM * sizeof(uint16_t);
  size_t mr_slot_bytes =
      mtp_align64(mr_h_bytes) + 2u * mtp_align64(mr_kv_bytes);
  if (ptr + (size_t)AIAH_MAX_CONCURRENT_REQS * mr_slot_bytes <= end_limit) {
    for (unsigned s = 0u; s < AIAH_MAX_CONCURRENT_REQS; s++) {
      mtp_mr_target_h_f16[s] = (uint16_t *)ptr;
      ptr = mtp_align64(ptr + mr_h_bytes);
      mtp_mr_kv_k[s] = (uint16_t *)ptr;
      ptr = mtp_align64(ptr + mr_kv_bytes);
      mtp_mr_kv_v[s] = (uint16_t *)ptr;
      ptr = mtp_align64(ptr + mr_kv_bytes);
      mtp_mr_slot_tok_len[s] = 0u;
      mtp_mr_slot_shared_len[s] = 0u;
      mtp_mr_slot_kv_start[s] = 0u;
      mtp_mr_slot_priv_base[s] = 0u;
      mtp_mr_slot_pos[s] = 0u;
    }
    mtp_mr_shared_tok_len = 0u;
    mtp_mr_shared_kv_filled = 0u;
    mtp_mr_ready = 1;
  } else {
    for (unsigned s = 0u; s < AIAH_MAX_CONCURRENT_REQS; s++) {
      mtp_mr_target_h_f16[s] = (uint16_t *)0;
      mtp_mr_kv_k[s] = (uint16_t *)0;
      mtp_mr_kv_v[s] = (uint16_t *)0;
    }
    mtp_mr_ready = 0;
  }

  // Pre-pack the 9 fixed special token rows from 4B's embeddings into
  // slots 0..8.
  for (unsigned i = 0u; i < MTP_SPECIAL_COUNT; i++) {
    uint32_t tok = mtp_special_tokens[i];
    mtp_pack_sl_row(tok, mtp_dyn_rows + (size_t)i * sl_row_bytes);
    mtp_dyn_ids[i] = tok;
  }
  mtp_dyn_reset();
  return 1;
}

static inline void mtp_reset_state(void) {
  if (!mtp_enabled)
    return;
  mtp_kv_start = 0u;
  mtp_pos = 0u;
  mtp_last_base_pos = 0u;
  mtp_mr_shared_kv_filled = 0u;
  mtp_clear_slot0_meta();
}

static inline void mtp_set_kv_window_start(unsigned start_pos) {
  if (!mtp_enabled)
    return;
  mtp_kv_start = start_pos;
  mtp_pos = start_pos;
  mtp_last_base_pos = start_pos;
  mtp_mr_shared_kv_filled = 0u;
  mtp_clear_slot0_meta();
}

static inline void mtp_restore_disk_slot0(unsigned tokens) {
  if (!mtp_enabled)
    return;
  mtp_mr_shared_kv_filled = 0u;
  if (mtp_persist_meta && mtp_persist_meta->magic == MTP_PERSIST_MAGIC &&
      mtp_persist_meta->version == MTP_PERSIST_VERSION &&
      mtp_persist_meta->slot0.tokens == tokens &&
      mtp_persist_meta->slot0.kv_start == 0u && tokens > 0u &&
      tokens <= mtp_active_context) {
    // Host sync-draft-in-slices (or prior Slot 0 save) already populated
    // mtp_kv_k/v[0..tokens-2] and mtp_target_h_f16[tokens-1].
    mtp_kv_start = 0u;
    mtp_pos = tokens - 1u;
    mtp_last_base_pos = tokens - 1u;
    return;
  }
  mtp_set_kv_window_start(tokens);
}

// ---------------------------------------------------------------------------
// Parallel weight faulting across all 15 MTP tensors
// ---------------------------------------------------------------------------
static void mtp_fault_worker(void) {
  Tensor ts[15] = {
      mtp_pre_fc_norm_emb, mtp_pre_fc_norm_hid, mtp_input_ln,
      mtp_post_attn_ln,    mtp_q_norm,          mtp_k_norm,
      mtp_final_norm,      mtp_fc,              mtp_q_proj,
      mtp_k_proj,          mtp_v_proj,          mtp_o_proj,
      mtp_gate_proj,       mtp_up_proj,         mtp_down_proj,
  };
  for (;;) {
    unsigned i = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (i >= 15u)
      break;
    fault_tensor(ts[i]);
  }
}

static void mtp_fault_weights(void) {
  if (!mtp_enabled)
    return;
  const uint8_t *saved_wb = weights_base;
  weights_base = mtp_weights_base;
  run_parallel(mtp_fault_worker);
  weights_base = saved_wb;
}

// ---------------------------------------------------------------------------
// Parallel Contiguous Top-15,344 + Special + Dynamic Shortlist LM Head
// (reads 4B's own qwen_embeddings directly in-place, zero boot copy)
// ---------------------------------------------------------------------------
static unsigned mtp_lm_tid_top_id[MAX_WORKERS + 1u][4];
static float mtp_lm_tid_top_val[MAX_WORKERS + 1u][4];
static unsigned mtp_lm_tid_top_n[MAX_WORKERS + 1u];
static int mtp_lm_ignore_eos;
static int mtp_lm_need_stage2;
static uint32_t mtp_mr_lm_stage2_mask;
static uint32_t mtp_sl_stage1_exits;
static uint32_t mtp_sl_stage2_runs;

static inline void mtp_pass2_filter4(const float b4[4],
                                     const uint32_t *dyn_ids_4, int ignore_eos,
                                     unsigned local_top_id[4],
                                     float local_top_val[4],
                                     unsigned *local_top_n) {
  if (__builtin_expect(*local_top_n == 4u, 1)) {
    float cut = local_top_val[3];
    // Branchless 4-way ordered >= check: NaN yields 0, < cut yields 0,
    // == cut yields 1 (preserving exact lowest-ID tie-breaking).
    unsigned any = (unsigned)(b4[0] >= cut) | (unsigned)(b4[1] >= cut) |
                   (unsigned)(b4[2] >= cut) | (unsigned)(b4[3] >= cut);
    if (__builtin_expect(!any, 1))
      return;
    for (unsigned k = 0u; k < 4u; k++) {
      float v = b4[k];
      if (!(v >= local_top_val[3]))
        continue;
      unsigned tok_id = dyn_ids_4[k];
      if (ignore_eos && model_end_of_generation(tok_id))
        continue;
      quant_top4_insert(local_top_id, local_top_val, local_top_n, tok_id, v);
    }
    return;
  }
  for (unsigned k = 0u; k < 4u; k++) {
    float v = b4[k];
    if (v != v)
      continue;
    unsigned tok_id = dyn_ids_4[k];
    if (ignore_eos && model_end_of_generation(tok_id))
      continue;
    quant_top4_insert(local_top_id, local_top_val, local_top_n, tok_id, v);
  }
}

static void mtp_lm_scan_p1_range(unsigned tid, const uint8_t *base,
                                 uint32_t p1_type, size_t p1_row_bytes,
                                 unsigned row_count, unsigned local_top_id[4],
                                 float local_top_val[4],
                                 unsigned *local_top_n) {
  (void)p1_type;
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, row_count, 16u, 256u, &did_static, &start, &end)) {
#if AIAH_ENABLE_Q4_K
    if (p1_type == GGML_TYPE_Q4_K) {
      unsigned r = start;
      for (; r + 3u < end; r += 4u) {
        float b4[4];
        const uint8_t *p0 = base + (size_t)r * p1_row_bytes;
        dot_q4_k_4rows(p0, p0 + p1_row_bytes, p0 + p1_row_bytes * 2u,
                       p0 + p1_row_bytes * 3u, MTP_HIDDEN, &b4[0], &b4[1],
                       &b4[2], &b4[3]);
        if (__builtin_expect(*local_top_n == 4u, 1)) {
          float cut = local_top_val[3];
          unsigned any = (unsigned)(b4[0] >= cut) | (unsigned)(b4[1] >= cut) |
                         (unsigned)(b4[2] >= cut) | (unsigned)(b4[3] >= cut);
          if (__builtin_expect(!any, 1))
            continue;
        }
        for (unsigned k = 0u; k < 4u; k++) {
          float v = b4[k];
          if (v != v)
            continue;
          quant_top4_insert(local_top_id, local_top_val, local_top_n, r + k, v);
        }
      }
      for (; r < end; r++) {
        float v = dot_q4_k(base + (size_t)r * p1_row_bytes, MTP_HIDDEN);
        if (v != v)
          continue;
        quant_top4_insert(local_top_id, local_top_val, local_top_n, r, v);
      }
      continue;
    }
#endif
#if AIAH_ENABLE_Q5_K
    if (p1_type == GGML_TYPE_Q5_K) {
      unsigned r = start;
      for (; r + 3u < end; r += 4u) {
        float b4[4];
        const uint8_t *p0 = base + (size_t)r * p1_row_bytes;
        dot_q5_k_4rows(p0, p0 + p1_row_bytes, p0 + p1_row_bytes * 2u,
                       p0 + p1_row_bytes * 3u, MTP_HIDDEN, &b4[0], &b4[1],
                       &b4[2], &b4[3]);
        if (__builtin_expect(*local_top_n == 4u, 1)) {
          float cut = local_top_val[3];
          unsigned any = (unsigned)(b4[0] >= cut) | (unsigned)(b4[1] >= cut) |
                         (unsigned)(b4[2] >= cut) | (unsigned)(b4[3] >= cut);
          if (__builtin_expect(!any, 1))
            continue;
        }
        for (unsigned k = 0u; k < 4u; k++) {
          float v = b4[k];
          if (v != v)
            continue;
          quant_top4_insert(local_top_id, local_top_val, local_top_n, r + k, v);
        }
      }
      for (; r < end; r++) {
        float v = dot_q5_k(base + (size_t)r * p1_row_bytes, MTP_HIDDEN);
        if (v != v)
          continue;
        quant_top4_insert(local_top_id, local_top_val, local_top_n, r, v);
      }
      continue;
    }
#endif
#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
    if (use_avx512_vnni) {
      matvec_q6k_16rows_track_top4_avx512(
          base, p1_row_bytes, MTP_HIDDEN, start, end, 0, local_top_id,
          local_top_val, local_top_n);
      continue;
    }
    if (use_avx2 && use_fma && use_f16c) {
      matvec_q6k_8rows_track_top4_avx2(base, p1_row_bytes, MTP_HIDDEN, start,
                                       end, 0, local_top_id, local_top_val,
                                       local_top_n);
      continue;
    }
#endif
    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      float b4[4];
      const uint8_t *p0 = base + (size_t)r * p1_row_bytes;
      const uint8_t *np0 =
          (r + 7u < end) ? (p0 + p1_row_bytes * 4u) : (const uint8_t *)0;
      dot_q6_k_4rows_pf(p0, p0 + p1_row_bytes, p0 + p1_row_bytes * 2u,
                        p0 + p1_row_bytes * 3u, MTP_HIDDEN, np0, p1_row_bytes,
                        &b4[0], &b4[1], &b4[2], &b4[3]);
      for (unsigned k = 0u; k < 4u; k++) {
        float v = b4[k];
        unsigned id = r + k;
        if (v != v)
          continue;
        quant_top4_insert(local_top_id, local_top_val, local_top_n, id, v);
      }
    }
    for (; r < end; r++) {
      float v = dot_q6_k(base + (size_t)r * p1_row_bytes, MTP_HIDDEN);
      if (v != v)
        continue;
      quant_top4_insert(local_top_id, local_top_val, local_top_n, r, v);
    }
  }
}

__attribute__((noinline)) static void
mtp_lm_head_shortlist_worker(unsigned tid, unsigned *sense) {
  unsigned nw = ap_workers + 1u;
  int ignore_eos = mtp_lm_ignore_eos;
  unsigned packed_n = mtp_packed_sl_count;
  const uint8_t *base = packed_n ? mtp_packed_sl_rows : mtp_qwen_emb_base;
  unsigned p1_rows = packed_n ? packed_n : MTP_SHORTLIST_BASE;
  uint32_t p1_type = packed_n ? mtp_sl_type() : mtp_embd_type;
  size_t p1_row_bytes = packed_n ? mtp_sl_row_bytes() : mtp_embd_row_bytes;
  unsigned stage1_n =
      (p1_rows > MTP_SL_STAGE1_ROWS) ? MTP_SL_STAGE1_ROWS : p1_rows;
  unsigned local_top_id[4] = {0u, 0u, 0u, 0u};
  float local_top_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  unsigned local_top_n = 0u;

  // Stage 1 Pass 1: top-4,096 most common BPE shortlist rows (L3-resident Q6_K).
  mtp_lm_scan_p1_range(tid, base, p1_type, p1_row_bytes, stage1_n, local_top_id,
                       local_top_val, &local_top_n);

  // Remap packed Stage-1 row indices back to real vocab token IDs before Pass 2.
  // Because mtp_packed_sl_ids[] is strictly ascending, row-index tie-breaking
  // inside Stage 1 is 100% identical to lowest-ID tie-breaking.
  if (packed_n > 0u) {
    for (unsigned k = 0u; k < local_top_n; k++)
      local_top_id[k] = mtp_packed_sl_ids[local_top_id[k]];
  }

  // Pass 2: 9 special + up to 1,024 dynamic prompt/output/hint tokens.
  uint32_t dyn_type = mtp_sl_type();
  (void)dyn_type;
  size_t dyn_row_bytes = mtp_sl_row_bytes();
  unsigned dyn_n = mtp_dyn_count;
  unsigned per = (dyn_n + nw - 1u) / nw;
  unsigned ds = tid * per;
  unsigned de = ds + per;
  if (de > dyn_n)
    de = dyn_n;
  unsigned r = ds;
#if AIAH_ENABLE_Q4_K
  if (dyn_type == GGML_TYPE_Q4_K) {
    for (; r + 3u < de; r += 4u) {
      float b4[4];
      const uint8_t *p0 = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
      dot_q4_k_4rows(p0, p0 + dyn_row_bytes, p0 + dyn_row_bytes * 2u,
                     p0 + dyn_row_bytes * 3u, MTP_HIDDEN, &b4[0], &b4[1],
                     &b4[2], &b4[3]);
      mtp_pass2_filter4(b4, &mtp_dyn_ids[r], ignore_eos, local_top_id,
                        local_top_val, &local_top_n);
    }
    for (; r < de; r++) {
      float v = dot_q4_k(mtp_dyn_rows + (size_t)r * dyn_row_bytes, MTP_HIDDEN);
      if (__builtin_expect(local_top_n == 4u, 1)) {
        if (__builtin_expect(!(v >= local_top_val[3]), 1))
          continue;
      } else if (v != v) {
        continue;
      }
      unsigned tok_id = mtp_dyn_ids[r];
      if (ignore_eos && model_end_of_generation(tok_id))
        continue;
      quant_top4_insert(local_top_id, local_top_val, &local_top_n, tok_id, v);
    }
  } else
#endif
#if AIAH_ENABLE_Q5_K
  if (dyn_type == GGML_TYPE_Q5_K) {
    for (; r + 3u < de; r += 4u) {
      float b4[4];
      const uint8_t *p0 = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
      dot_q5_k_4rows(p0, p0 + dyn_row_bytes, p0 + dyn_row_bytes * 2u,
                     p0 + dyn_row_bytes * 3u, MTP_HIDDEN, &b4[0], &b4[1],
                     &b4[2], &b4[3]);
      mtp_pass2_filter4(b4, &mtp_dyn_ids[r], ignore_eos, local_top_id,
                        local_top_val, &local_top_n);
    }
    for (; r < de; r++) {
      float v = dot_q5_k(mtp_dyn_rows + (size_t)r * dyn_row_bytes, MTP_HIDDEN);
      if (__builtin_expect(local_top_n == 4u, 1)) {
        if (__builtin_expect(!(v >= local_top_val[3]), 1))
          continue;
      } else if (v != v) {
        continue;
      }
      unsigned tok_id = mtp_dyn_ids[r];
      if (ignore_eos && model_end_of_generation(tok_id))
        continue;
      quant_top4_insert(local_top_id, local_top_val, &local_top_n, tok_id, v);
    }
  } else
#endif
  {
#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
    if (use_avx512_vnni) {
      for (; r + 3u < de; r += 4u) {
        float b4[4];
        const uint8_t *p0 = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
        const uint8_t *np0 =
            (r + 7u < de) ? (p0 + dyn_row_bytes * 4u) : (const uint8_t *)0;
        dot_q6_k_4rows_avx512_vnni(p0, p0 + dyn_row_bytes,
                                   p0 + dyn_row_bytes * 2u,
                                   p0 + dyn_row_bytes * 3u, MTP_HIDDEN, np0,
                                   dyn_row_bytes, &b4[0], &b4[1], &b4[2],
                                   &b4[3]);
        mtp_pass2_filter4(b4, &mtp_dyn_ids[r], ignore_eos, local_top_id,
                          local_top_val, &local_top_n);
      }
    } else if (use_avx2 && use_fma && use_f16c) {
      for (; r + 3u < de; r += 4u) {
        float b4[4];
        const uint8_t *p0 = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
        const uint8_t *np0 =
            (r + 7u < de) ? (p0 + dyn_row_bytes * 4u) : (const uint8_t *)0;
        dot_q6_k_4rows_avx2(p0, dyn_row_bytes, MTP_HIDDEN, np0, dyn_row_bytes,
                            b4);
        mtp_pass2_filter4(b4, &mtp_dyn_ids[r], ignore_eos, local_top_id,
                          local_top_val, &local_top_n);
      }
    } else
#endif
    {
      for (; r + 3u < de; r += 4u) {
        float b4[4];
        const uint8_t *p0 = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
        const uint8_t *np0 =
            (r + 7u < de) ? (p0 + dyn_row_bytes * 4u) : (const uint8_t *)0;
        dot_q6_k_4rows_pf(p0, p0 + dyn_row_bytes, p0 + dyn_row_bytes * 2u,
                          p0 + dyn_row_bytes * 3u, MTP_HIDDEN, np0,
                          dyn_row_bytes, &b4[0], &b4[1], &b4[2], &b4[3]);
        mtp_pass2_filter4(b4, &mtp_dyn_ids[r], ignore_eos, local_top_id,
                          local_top_val, &local_top_n);
      }
    }
    for (; r < de; r++) {
      float v = dot_q6_k(mtp_dyn_rows + (size_t)r * dyn_row_bytes, MTP_HIDDEN);
      if (__builtin_expect(local_top_n == 4u, 1)) {
        if (__builtin_expect(!(v >= local_top_val[3]), 1))
          continue;
      } else if (v != v) {
        continue;
      }
      unsigned tok_id = mtp_dyn_ids[r];
      if (ignore_eos && model_end_of_generation(tok_id))
        continue;
      quant_top4_insert(local_top_id, local_top_val, &local_top_n, tok_id, v);
    }
  }

  for (unsigned k = 0u; k < 4u; k++) {
    mtp_lm_tid_top_id[tid][k] = local_top_id[k];
    mtp_lm_tid_top_val[tid][k] = local_top_val[k];
  }
  mtp_lm_tid_top_n[tid] = local_top_n;

  // Stage 2: only scan rows [stage1_n .. p1_rows) when Stage 1's top-1 margin
  // over top-2 is below MTP_SL_STAGE1_MARGIN (saves ~73% shortlist DRAM on
  // confident tokens while remaining exact to single-stage whenever uncertain).
  if (p1_rows > stage1_n) {
    smp_barrier_reset(sense);
    if (tid == 0u) {
      unsigned top_id[4] = {0u, 0u, 0u, 0u};
      float top_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
      unsigned top_n = 0u;
      for (unsigned t = 0u; t < nw; t++) {
        unsigned tn = mtp_lm_tid_top_n[t];
        if (tn > 4u)
          tn = 4u;
        for (unsigned k = 0u; k < tn; k++) {
          quant_top4_insert(top_id, top_val, &top_n, mtp_lm_tid_top_id[t][k],
                            mtp_lm_tid_top_val[t][k]);
        }
      }
      int confident =
          (top_n >= 2u && (top_val[0] - top_val[1]) >= MTP_SL_STAGE1_MARGIN);
      mtp_lm_need_stage2 = confident ? 0 : 1;
      if (confident)
        mtp_sl_stage1_exits++;
      else
        mtp_sl_stage2_runs++;
    }
    smp_barrier_reset(sense);
    if (mtp_lm_need_stage2) {
      unsigned s2_top_id[4] = {0u, 0u, 0u, 0u};
      float s2_top_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
      unsigned s2_top_n = 0u;
      mtp_lm_scan_p1_range(tid, base + (size_t)stage1_n * p1_row_bytes, p1_type,
                           p1_row_bytes, p1_rows - stage1_n, s2_top_id,
                           s2_top_val, &s2_top_n);
      for (unsigned k = 0u; k < s2_top_n; k++) {
        unsigned row_idx = stage1_n + s2_top_id[k];
        unsigned tok_id = packed_n ? mtp_packed_sl_ids[row_idx] : row_idx;
        quant_top4_insert(local_top_id, local_top_val, &local_top_n, tok_id,
                          s2_top_val[k]);
      }
      for (unsigned k = 0u; k < 4u; k++) {
        mtp_lm_tid_top_id[tid][k] = local_top_id[k];
        mtp_lm_tid_top_val[tid][k] = local_top_val[k];
      }
      mtp_lm_tid_top_n[tid] = local_top_n;
    }
  }
}

static unsigned mtp_lm_reduce_argmax(float *margin_out,
                                     unsigned *runner_ups_out,
                                     uint8_t *runner_up_count_out) {
  unsigned nw = ap_workers + 1u;
  unsigned top_id[4] = {0u, 0u, 0u, 0u};
  float top_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  unsigned top_n = 0u;
  for (unsigned t = 0u; t < nw; t++) {
    unsigned tn = mtp_lm_tid_top_n[t];
    if (tn > 4u)
      tn = 4u;
    for (unsigned k = 0u; k < tn; k++) {
      quant_top4_insert(top_id, top_val, &top_n, mtp_lm_tid_top_id[t][k],
                        mtp_lm_tid_top_val[t][k]);
    }
  }
  if (margin_out)
    *margin_out = (top_n >= 2u) ? (top_val[0] - top_val[1]) : 10.0f;
  if (runner_ups_out && runner_up_count_out) {
    unsigned n_ru = (top_n > 1u) ? (top_n - 1u) : 0u;
    if (n_ru > MV_LM_MAX_RUNNER_UPS)
      n_ru = MV_LM_MAX_RUNNER_UPS;
    for (unsigned i = 0u; i < n_ru; i++)
      runner_ups_out[i] = top_id[i + 1u];
    *runner_up_count_out = (uint8_t)n_ru;
  } else if (runner_up_count_out) {
    *runner_up_count_out = 0u;
  }
  return top_id[0];
}

// ---------------------------------------------------------------------------
// 1-token 4:1 GQA Full Attention worker (16 Q / 4 KV heads, head_dim=256)
// 100% balanced across 4 vCPUs (1 KV group = 4 Q heads per vCPU); attends
// causally over [mtp_kv_start .. pos] reusing 4B's exact SIMD kernels.
// ---------------------------------------------------------------------------
__attribute__((noinline)) static void
mtp_full_attn_1tok_worker(unsigned tid, unsigned pos, unsigned rope_slot,
                          int write_kv) {
  unsigned nw = ap_workers + 1u;
  size_t head_stride = (size_t)mtp_active_context * MTP_HEAD_DIM;
  const float *qn = tensor_f32(mtp_q_norm);
  const float *kn = tensor_f32(mtp_k_norm);
  const float *cos_t = rope_cos_batch[rope_slot];
  const float *sin_t = rope_sin_batch[rope_slot];

  unsigned t_start = mtp_kv_start;
  if (t_start > pos)
    t_start = pos;
  unsigned len = pos + 1u - t_start;

  for (unsigned kvh = tid; kvh < MTP_KV_HEADS; kvh += nw) {
    unsigned h0 = kvh * 4u;
    uint16_t *k_head = mtp_kv_k + (size_t)kvh * head_stride;
    uint16_t *v_head = mtp_kv_v + (size_t)kvh * head_stride;
    if (write_kv) {
      float *kh_p = k_buf + kvh * MTP_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, MTP_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
      store_kv_f16(k_head + (size_t)pos * MTP_HEAD_DIM, kh_p, MTP_HEAD_DIM);
      store_kv_f16(v_head + (size_t)pos * MTP_HEAD_DIM,
                   v_buf + kvh * MTP_HEAD_DIM, MTP_HEAD_DIM);
    }

    for (unsigned g = 0u; g < 4u; g++) {
      unsigned h = h0 + g;
      const float *src_q = q_full_buf + h * (MTP_HEAD_DIM * 2u);
      float *dst_q = q_buf + h * MTP_HEAD_DIM;
      rms_norm(dst_q, src_q, qn, MTP_HEAD_DIM, QWEN_RMS_EPS);
    }
    apply_partial_rope_heads(q_buf + h0 * MTP_HEAD_DIM, 4u, cos_t, sin_t);

    const uint16_t *k_win = k_head + (size_t)t_start * MTP_HEAD_DIM;
    const uint16_t *v_win = v_head + (size_t)t_start * MTP_HEAD_DIM;

#ifndef AIAH_HOST_TEST
    float *sc0 = mtp_attn_scores + (size_t)(h0 + 0u) * mtp_active_context;
    float *sc1 = mtp_attn_scores + (size_t)(h0 + 1u) * mtp_active_context;
    float *sc2 = mtp_attn_scores + (size_t)(h0 + 2u) * mtp_active_context;
    float *sc3 = mtp_attn_scores + (size_t)(h0 + 3u) * mtp_active_context;
    const float *g0 = q_full_buf + (h0 + 0u) * (MTP_HEAD_DIM * 2u) + MTP_HEAD_DIM;
    const float *g1 = q_full_buf + (h0 + 1u) * (MTP_HEAD_DIM * 2u) + MTP_HEAD_DIM;
    const float *g2 = q_full_buf + (h0 + 2u) * (MTP_HEAD_DIM * 2u) + MTP_HEAD_DIM;
    const float *g3 = q_full_buf + (h0 + 3u) * (MTP_HEAD_DIM * 2u) + MTP_HEAD_DIM;
    float *o0 = attended_buf + (h0 + 0u) * MTP_HEAD_DIM;
    float *o1 = attended_buf + (h0 + 1u) * MTP_HEAD_DIM;
    float *o2 = attended_buf + (h0 + 2u) * MTP_HEAD_DIM;
    float *o3 = attended_buf + (h0 + 3u) * MTP_HEAD_DIM;

    if (use_avx512_vnni) {
      const float *q0 = q_buf + (h0 + 0u) * MTP_HEAD_DIM;
      const float *q1 = q_buf + (h0 + 1u) * MTP_HEAD_DIM;
      const float *q2 = q_buf + (h0 + 2u) * MTP_HEAD_DIM;
      const float *q3 = q_buf + (h0 + 3u) * MTP_HEAD_DIM;
      float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
      for (unsigned t = 0u; t < len; t++) {
        float d0, d1, d2, d3;
        dot4_f32_f16_avx512(q0, q1, q2, q3,
                            k_win + (size_t)t * MTP_HEAD_DIM, &d0, &d1, &d2,
                            &d3);
        float s0 = d0 * QWEN_ATTN_SCALE;
        float s1 = d1 * QWEN_ATTN_SCALE;
        float s2 = d2 * QWEN_ATTN_SCALE;
        float s3 = d3 * QWEN_ATTN_SCALE;
        sc0[t] = s0;
        sc1[t] = s1;
        sc2[t] = s2;
        sc3[t] = s3;
        if (s0 > m0) m0 = s0;
        if (s1 > m1) m1 = s1;
        if (s2 > m2) m2 = s2;
        if (s3 > m3) m3 = s3;
      }
      float inv0 = 1.0f / exp_sub_sum_avx512(sc0, len, m0);
      float inv1 = 1.0f / exp_sub_sum_avx512(sc1, len, m1);
      float inv2 = 1.0f / exp_sub_sum_avx512(sc2, len, m2);
      float inv3 = 1.0f / exp_sub_sum_avx512(sc3, len, m3);
      accum4_v_gated_f16_avx512(o0, o1, o2, o3, v_win, sc0, sc1, sc2, sc3, inv0,
                                inv1, inv2, inv3, g0, g1, g2, g3, len);
      for (unsigned g = 0u; g < 4u; g++) {
        unsigned h = h0 + g;
        prepare_q8_k_block(attended_buf + h * MTP_HEAD_DIM, &act_q8_k[h]);
      }
      continue;
    }
    if (use_avx2 && use_fma && use_f16c) {
      const float *q0 = q_buf + (h0 + 0u) * MTP_HEAD_DIM;
      const float *q1 = q_buf + (h0 + 1u) * MTP_HEAD_DIM;
      const float *q2 = q_buf + (h0 + 2u) * MTP_HEAD_DIM;
      const float *q3 = q_buf + (h0 + 3u) * MTP_HEAD_DIM;
      float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
      for (unsigned t = 0u; t < len; t++) {
        float d0, d1, d2, d3;
        dot4_f32_f16_avx2(q0, q1, q2, q3, k_win + (size_t)t * MTP_HEAD_DIM, &d0,
                          &d1, &d2, &d3);
        float s0 = d0 * QWEN_ATTN_SCALE;
        float s1 = d1 * QWEN_ATTN_SCALE;
        float s2 = d2 * QWEN_ATTN_SCALE;
        float s3 = d3 * QWEN_ATTN_SCALE;
        sc0[t] = s0;
        sc1[t] = s1;
        sc2[t] = s2;
        sc3[t] = s3;
        if (s0 > m0) m0 = s0;
        if (s1 > m1) m1 = s1;
        if (s2 > m2) m2 = s2;
        if (s3 > m3) m3 = s3;
      }
      float inv0 = 1.0f / exp_sub_sum_avx2(sc0, len, m0);
      float inv1 = 1.0f / exp_sub_sum_avx2(sc1, len, m1);
      float inv2 = 1.0f / exp_sub_sum_avx2(sc2, len, m2);
      float inv3 = 1.0f / exp_sub_sum_avx2(sc3, len, m3);
      accum4_v_gated_f16_avx2(o0, o1, o2, o3, v_win, sc0, sc1, sc2, sc3, inv0,
                              inv1, inv2, inv3, g0, g1, g2, g3, len);
      for (unsigned g = 0u; g < 4u; g++) {
        unsigned h = h0 + g;
        prepare_q8_k_block(attended_buf + h * MTP_HEAD_DIM, &act_q8_k[h]);
      }
      continue;
    }
#endif
    for (unsigned g = 0u; g < 4u; g++) {
      unsigned h = h0 + g;
      float *sc = mtp_attn_scores + (size_t)h * mtp_active_context;
      const float *qh = q_buf + h * MTP_HEAD_DIM;
      float max_s = -1e30f;
      for (unsigned t = 0u; t < len; t++) {
        const uint16_t *kt = k_win + (size_t)t * MTP_HEAD_DIM;
        float dot = 0.0f;
        for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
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
      float *out_h = attended_buf + h * MTP_HEAD_DIM;
      for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
        out_h[d] = 0.0f;
      for (unsigned t = 0u; t < len; t++) {
        float w = sc[t] * inv_sum;
        const uint16_t *vt = v_win + (size_t)t * MTP_HEAD_DIM;
        for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
          out_h[d] += w * half_value[vt[d]];
      }
      const float *gh = q_full_buf + h * (MTP_HEAD_DIM * 2u) + MTP_HEAD_DIM;
      for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
        out_h[d] *= sigmoid_f(gh[d]);
      prepare_q8_k_block(out_h, &act_q8_k[h]);
    }
  }
}

// ---------------------------------------------------------------------------
// Parallel pre-fc preparation + 1-token MTP step helpers
// - compute_shortlist == 0 && h_out == NULL: KV-only (fc + input_ln +
//   k/v + store), bit-exact for filling MTP's 1-layer KV cache at 6.6x less work.
// - compute_shortlist == 0 && h_out != NULL: full layer + final_norm into
//   h_out while skipping the 32.22 MB shortlist LM head (used to propagate
//   MTP hidden state across a short grammar/N-gram prefix before tail extension).
// ---------------------------------------------------------------------------
static inline void mtp_setup_mv_multi_1tok(int need_layer) {
  if (need_layer) {
    mv_multi_t[0] = mtp_q_proj;
    mv_multi_t[1] = mtp_k_proj;
    mv_multi_t[2] = mtp_v_proj;
    mv_multi_out[0] = q_full_buf;
    mv_multi_out[1] = k_buf;
    mv_multi_out[2] = v_buf;
    mv_multi_offsets[0] = 0u;
    mv_multi_offsets[1] = mtp_q_proj.rows;
    mv_multi_offsets[2] = mtp_q_proj.rows + mtp_k_proj.rows;
    mv_multi_offsets[3] = mtp_q_proj.rows + mtp_k_proj.rows + mtp_v_proj.rows;
    mv_multi_count = 3u;
  } else {
    mv_multi_t[0] = mtp_k_proj;
    mv_multi_t[1] = mtp_v_proj;
    mv_multi_out[0] = k_buf;
    mv_multi_out[1] = v_buf;
    mv_multi_offsets[0] = 0u;
    mv_multi_offsets[1] = mtp_k_proj.rows;
    mv_multi_offsets[2] = mtp_k_proj.rows + mtp_v_proj.rows;
    mv_multi_count = 2u;
  }
}

static inline void mtp_prep_emb_half(unsigned token, float *tmp) {
  // First half of fc input [0..2559]: rms_norm(emb(token), pre_fc_norm_emb)
  mtp_dequant_emb_row(token, tmp);
  rms_norm(tmp, tmp, tensor_f32(mtp_pre_fc_norm_emb), MTP_HIDDEN, QWEN_RMS_EPS);
  for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
    prepare_q8_k_block(tmp + bi * 256u, &act_q8_k[bi]);
}

static inline void mtp_prep_hid_half(const float *h_in_f32,
                                     const uint16_t *h_in_f16, float *tmp) {
  // Second half of fc input [2560..5119]: rms_norm(h_in, pre_fc_norm_hid)
  if (h_in_f32) {
    rms_norm(tmp, h_in_f32, tensor_f32(mtp_pre_fc_norm_hid), MTP_HIDDEN,
             QWEN_RMS_EPS);
  } else {
    mtp_load_f16_to_f32(tmp, h_in_f16, MTP_HIDDEN);
    rms_norm(tmp, tmp, tensor_f32(mtp_pre_fc_norm_hid), MTP_HIDDEN,
             QWEN_RMS_EPS);
  }
  for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
    prepare_q8_k_block(tmp + bi * 256u, &act_q8_k[(MTP_HIDDEN / 256u) + bi]);
}

static inline void mtp_prep_rope_slot0(unsigned pos) {
  for (unsigned d = 0u; d < MTP_ROPE_HALF; d++) {
    sincos_f((double)pos * (double)rope_inv_freq[d], &rope_sin_batch[0][d],
             &rope_cos_batch[0][d]);
  }
}

static inline void mtp_prep_1tok_parallel(unsigned tid, unsigned nw,
                                          unsigned token, const float *h_in_f32,
                                          const uint16_t *h_in_f16,
                                          unsigned pos, int need_layer,
                                          float *tmp) {
  if (nw == 1u) {
    mtp_prep_rope_slot0(pos);
    mtp_prep_emb_half(token, tmp);
    mtp_prep_hid_half(h_in_f32, h_in_f16, tmp);
    mtp_setup_mv_multi_1tok(need_layer);
  } else if (tid == 0u) {
    mtp_prep_emb_half(token, tmp);
  } else if (tid == 1u) {
    mtp_prep_hid_half(h_in_f32, h_in_f16, tmp);
    if (nw == 2u) {
      mtp_prep_rope_slot0(pos);
      mtp_setup_mv_multi_1tok(need_layer);
    }
  } else if (tid == 2u) {
    mtp_prep_rope_slot0(pos);
    if (nw == 3u)
      mtp_setup_mv_multi_1tok(need_layer);
  } else if (tid == 3u) {
    mtp_setup_mv_multi_1tok(need_layer);
  }
}

static void mtp_step_1tok_after_prefc(unsigned tid, unsigned nw,
                                      unsigned *sense, unsigned pos,
                                      int compute_shortlist, float *h_out) {
  int need_layer = compute_shortlist || (h_out != (float *)0);

  // x = fc([e_norm, h_norm]) -> x_buf[2560]
  matvec_worker_direct(tid, mtp_fc, x_buf, 0);
  smp_barrier_reset(sense);

  if (tid == 0u) {
    rms_norm(normed_buf, x_buf, tensor_f32(mtp_input_ln), MTP_HIDDEN,
             QWEN_RMS_EPS);
    prepare_q8_k(normed_buf, MTP_HIDDEN);
  }
  smp_barrier_reset(sense);

  matvec_multi_worker(tid);
  smp_barrier_reset(sense);

  if (!need_layer) {
    size_t head_stride = (size_t)mtp_active_context * MTP_HEAD_DIM;
    const float *kn = tensor_f32(mtp_k_norm);
    const float *cos_t = rope_cos_batch[0];
    const float *sin_t = rope_sin_batch[0];
    for (unsigned kvh = tid; kvh < MTP_KV_HEADS; kvh += nw) {
      uint16_t *k_head = mtp_kv_k + (size_t)kvh * head_stride;
      uint16_t *v_head = mtp_kv_v + (size_t)kvh * head_stride;
      float *kh_p = k_buf + kvh * MTP_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, MTP_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, cos_t, sin_t);
      store_kv_f16(k_head + (size_t)pos * MTP_HEAD_DIM, kh_p, MTP_HEAD_DIM);
      store_kv_f16(v_head + (size_t)pos * MTP_HEAD_DIM,
                   v_buf + kvh * MTP_HEAD_DIM, MTP_HEAD_DIM);
    }
    return;
  }

  mtp_full_attn_1tok_worker(tid, pos, 0u, 1);
  smp_barrier_reset(sense);

  matvec_worker_direct(tid, mtp_o_proj, tmp_buf, 0);
  smp_barrier_reset(sense);

  if (tid == 0u) {
    add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(mtp_post_attn_ln),
                 MTP_HIDDEN, QWEN_RMS_EPS);
    prepare_q8_k(normed_buf, MTP_HIDDEN);
  }
  smp_barrier_reset(sense);

  matvec_swiglu_worker_direct(tid, mtp_gate_proj, mtp_up_proj, ffn_gate_buf, 1);
  smp_barrier_reset_swap_q8k(sense);

  matvec_worker_direct(tid, mtp_down_proj, tmp_buf, 0);
  smp_barrier_reset(sense);

  if (tid == 0u) {
    add_rms_norm(x_buf, tmp_buf, normed_buf, tensor_f32(mtp_final_norm),
                 MTP_HIDDEN, QWEN_RMS_EPS);
    if (h_out)
      copy_bytes_single(h_out, normed_buf, MTP_HIDDEN * sizeof(float));
    if (compute_shortlist)
      prepare_q8_k(normed_buf, MTP_HIDDEN);
  }
  if (!compute_shortlist)
    return;
  smp_barrier_reset(sense);

  mtp_lm_head_shortlist_worker(tid, sense);
}

static inline void mtp_step_1tok_body(unsigned tid, unsigned nw,
                                      unsigned *sense, unsigned token,
                                      const float *h_in_f32,
                                      const uint16_t *h_in_f16, unsigned pos,
                                      int compute_shortlist, float *h_out,
                                      float *tmp) {
  int need_layer = compute_shortlist || (h_out != (float *)0);
  mtp_prep_1tok_parallel(tid, nw, token, h_in_f32, h_in_f16, pos, need_layer,
                         tmp);
  smp_barrier_reset(sense);
  mtp_step_1tok_after_prefc(tid, nw, sense, pos, compute_shortlist, h_out);
}

static unsigned mt1_token;
static const float *mt1_h_in_f32;
static const uint16_t *mt1_h_in_f16;
static unsigned mt1_pos;
static int mt1_compute_shortlist;
static float *mt1_h_out;

static void mtp_forward_1tok_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  unsigned sense = 0u;
  float tmp[MTP_HIDDEN] __attribute__((aligned(64)));
  mtp_step_1tok_body(tid, nw, &sense, mt1_token, mt1_h_in_f32, mt1_h_in_f16,
                     mt1_pos, mt1_compute_shortlist, mt1_h_out, tmp);
}

static unsigned mtp_forward_1tok(unsigned input_tok, const float *h_in_f32,
                                 const uint16_t *h_in_f16, unsigned pos,
                                 int compute_shortlist, int ignore_eos,
                                 float *margin_out, float *h_out,
                                 unsigned *runner_ups_out,
                                 uint8_t *runner_up_count_out) {
  const uint8_t *saved_wb = weights_base;
  mtp_qwen_emb_base = saved_wb + qwen_embeddings.offset;
  weights_base = mtp_weights_base;
  mt1_token = input_tok;
  mt1_h_in_f32 = h_in_f32;
  mt1_h_in_f16 = h_in_f16;
  mt1_pos = pos;
  mt1_compute_shortlist = compute_shortlist;
  mt1_h_out = h_out;
  mtp_lm_ignore_eos = ignore_eos;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(mtp_forward_1tok_worker);
  weights_base = saved_wb;
  return compute_shortlist
             ? mtp_lm_reduce_argmax(margin_out, runner_ups_out,
                                    runner_up_count_out)
             : 0u;
}

// ---------------------------------------------------------------------------
// Single-epoch batched KV fill + optional fused 1-tok tail prediction
// For positions [start_pos .. start_pos + batch_n - 1], target 4B already
// provides exact ground-truth (hist[q+1], mtp_target_h_f16[q]), so only
// fc -> input_ln -> k/v -> KV store is needed for b = 0..batch_n-2 (bit-exact
// to running the full layer at 6.6x less compute!). When with_last == 1,
// b = batch_n - 1 immediately runs q_proj -> 1-tok GQA -> o_proj -> FFN ->
// final_norm -> shortlist in the SAME parallel epoch.
// ---------------------------------------------------------------------------
static void mtp_kv_fill_batch_body(unsigned tid, unsigned nw, unsigned *sense,
                                   const uint32_t *hist, unsigned start_pos,
                                   unsigned batch_n, int with_last,
                                   unsigned last_tok, float *h_out,
                                   float *tmp) {
  const float *emb_norm_w = tensor_f32(mtp_pre_fc_norm_emb);
  const float *hid_norm_w = tensor_f32(mtp_pre_fc_norm_hid);

  for (unsigned b = tid; b < batch_n; b += nw) {
    unsigned pos_b = start_pos + b;
    unsigned tok_b =
        (with_last && b + 1u == batch_n) ? last_tok : hist[pos_b + 1u];

    mtp_dequant_emb_row(tok_b, tmp);
    rms_norm(tmp, tmp, emb_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
      prepare_q8_k_batch_block(tmp + bi * 256u, bi, b);

    mtp_load_f16_to_f32(
        tmp, mtp_target_h_f16 + (size_t)pos_b * MTP_HIDDEN, MTP_HIDDEN);
    rms_norm(tmp, tmp, hid_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
      prepare_q8_k_batch_block(tmp + bi * 256u, (MTP_HIDDEN / 256u) + bi, b);

    for (unsigned d = 0u; d < MTP_ROPE_HALF; d++) {
      sincos_f((double)pos_b * (double)rope_inv_freq[d], &rope_sin_batch[b][d],
               &rope_cos_batch[b][d]);
    }
  }
  smp_barrier_reset(sense);

  matvec_batch_worker_direct(tid, mtp_fc, &x_batch[0][0], MTP_HIDDEN, batch_n);
  smp_barrier_reset(sense);

  const float *in_ln = tensor_f32(mtp_input_ln);
  unsigned last = batch_n - 1u;
  for (unsigned b = tid; b < batch_n; b += nw) {
    rms_norm(tmp, x_batch[b], in_ln, MTP_HIDDEN, QWEN_RMS_EPS);
    prepare_q8_k_batch_slot(tmp, b, MTP_HIDDEN);
    if (with_last && b == last) {
      prepare_q8_k(tmp, MTP_HIDDEN);
    }
  }
  if (tid == 0u) {
    mv_batch_n = batch_n;
    mv_multi_t[0] = mtp_k_proj;
    mv_multi_t[1] = mtp_v_proj;
    mv_multi_out[0] = &qwen_scratch_c.full.k[0][0];
    mv_multi_out[1] = &qwen_scratch_c.full.v[0][0];
    mv_multi_strides[0] = MTP_KV_DIM;
    mv_multi_strides[1] = MTP_KV_DIM;
    mv_multi_offsets[0] = 0u;
    mv_multi_offsets[1] = mtp_k_proj.rows;
    mv_multi_offsets[2] = mtp_k_proj.rows + mtp_v_proj.rows;
    mv_multi_count = 2u;
  }
  smp_barrier_reset(sense);

  matvec_batch_multi_worker(tid);
  smp_barrier_reset(sense);

  // Store normalized + RoPE'd K and V for all batch_n positions into MTP KV.
  size_t head_stride = (size_t)mtp_active_context * MTP_HEAD_DIM;
  const float *kn = tensor_f32(mtp_k_norm);
  for (unsigned kvh = tid; kvh < MTP_KV_HEADS; kvh += nw) {
    uint16_t *k_head = mtp_kv_k + (size_t)kvh * head_stride;
    uint16_t *v_head = mtp_kv_v + (size_t)kvh * head_stride;
    for (unsigned b = 0u; b < batch_n; b++) {
      unsigned pos_b = start_pos + b;
      float *kh_p = qwen_scratch_c.full.k[b] + kvh * MTP_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, MTP_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, rope_cos_batch[b], rope_sin_batch[b]);
      store_kv_f16(k_head + (size_t)pos_b * MTP_HEAD_DIM, kh_p, MTP_HEAD_DIM);
      store_kv_f16(v_head + (size_t)pos_b * MTP_HEAD_DIM,
                   qwen_scratch_c.full.v[b] + kvh * MTP_HEAD_DIM, MTP_HEAD_DIM);
    }
  }
  if (!with_last)
    return;
  smp_barrier_reset(sense);

  // Tail 1-token path for b = last (pos = start_pos + last):
  // act_q8_k already holds Q8_K(input_ln(x_batch[last])) from above.
  matvec_worker_direct(tid, mtp_q_proj, q_full_buf, 0);
  smp_barrier_reset(sense);

  mtp_full_attn_1tok_worker(tid, start_pos + last, last, 0);
  smp_barrier_reset(sense);

  matvec_worker_direct(tid, mtp_o_proj, tmp_buf, 0);
  smp_barrier_reset(sense);

  if (tid == 0u) {
    add_rms_norm(x_batch[last], tmp_buf, normed_buf,
                 tensor_f32(mtp_post_attn_ln), MTP_HIDDEN, QWEN_RMS_EPS);
    prepare_q8_k(normed_buf, MTP_HIDDEN);
  }
  smp_barrier_reset(sense);

  matvec_swiglu_worker_direct(tid, mtp_gate_proj, mtp_up_proj, ffn_gate_buf, 1);
  smp_barrier_reset_swap_q8k(sense);

  matvec_worker_direct(tid, mtp_down_proj, tmp_buf, 0);
  smp_barrier_reset(sense);

  if (tid == 0u) {
    add_rms_norm(x_batch[last], tmp_buf, normed_buf, tensor_f32(mtp_final_norm),
                 MTP_HIDDEN, QWEN_RMS_EPS);
    if (h_out)
      copy_bytes_single(h_out, normed_buf, MTP_HIDDEN * sizeof(float));
    if (with_last == 1)
      prepare_q8_k(normed_buf, MTP_HIDDEN);
  }
  if (with_last == 1) {
    smp_barrier_reset(sense);
    mtp_lm_head_shortlist_worker(tid, sense);
  }
}

static const uint32_t *mtb_hist;
static unsigned mtb_start_pos;
static unsigned mtb_batch_n;
static int mtb_with_last_1tok;
static unsigned mtb_last_tok;
static float *mtb_h_out;

static void mtp_kv_fill_batch_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  unsigned sense = 0u;
  float tmp[MTP_HIDDEN] __attribute__((aligned(64)));
  mtp_kv_fill_batch_body(tid, nw, &sense, mtb_hist, mtb_start_pos, mtb_batch_n,
                         mtb_with_last_1tok, mtb_last_tok, mtb_h_out, tmp);
}

static unsigned mtp_kv_fill_batch(const uint32_t *hist, unsigned start_pos,
                                  unsigned batch_n, int with_last_1tok,
                                  unsigned last_tok, int ignore_eos,
                                  float *margin_out, float *h_out,
                                  unsigned *runner_ups_out,
                                  uint8_t *runner_up_count_out) {
  if (batch_n == 1u) {
    unsigned tok = with_last_1tok ? last_tok : hist[start_pos + 1u];
    return mtp_forward_1tok(
        tok, (const float *)0,
        mtp_target_h_f16 + (size_t)start_pos * MTP_HIDDEN, start_pos,
        with_last_1tok, ignore_eos, margin_out, h_out, runner_ups_out,
        runner_up_count_out);
  }
  const uint8_t *saved_wb = weights_base;
  int saved_u8 = quant_batch_u8_act;
  mtp_qwen_emb_base = saved_wb + qwen_embeddings.offset;
  weights_base = mtp_weights_base;
  quant_batch_u8_act =
      ((use_avx512_vnni || (use_avx2 && use_fma && use_f16c)) &&
       mtp_fc.type == GGML_TYPE_Q6_K && mtp_k_proj.type == GGML_TYPE_Q6_K &&
       mtp_v_proj.type == GGML_TYPE_Q6_K)
          ? 1
          : 0;
  mtb_hist = hist;
  mtb_start_pos = start_pos;
  mtb_batch_n = batch_n;
  mtb_with_last_1tok = with_last_1tok;
  mtb_last_tok = last_tok;
  mtb_h_out = h_out;
  mtp_lm_ignore_eos = ignore_eos;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(mtp_kv_fill_batch_worker);
  quant_batch_u8_act = saved_u8;
  weights_base = saved_wb;
  return with_last_1tok
             ? mtp_lm_reduce_argmax(margin_out, runner_ups_out,
                                    runner_up_count_out)
             : 0u;
}

static void mtp_kv_fill_only(const uint32_t *hist, unsigned target_pos) {
  if (!mtp_enabled)
    return;
  if (mtp_pos > target_pos) {
    if (target_pos < mtp_kv_start)
      mtp_kv_start = target_pos;
    mtp_pos = target_pos;
    return;
  }
  while (mtp_pos < target_pos) {
    unsigned chunk = target_pos - mtp_pos;
    if (chunk > AIAH_PREFILL_BATCH)
      chunk = AIAH_PREFILL_BATCH;
    (void)mtp_kv_fill_batch(hist, mtp_pos, chunk, 0, 0u, 0, (float *)0,
                            (float *)0, (unsigned *)0, (uint8_t *)0);
    mtp_pos += chunk;
  }
}

// ---------------------------------------------------------------------------
// Persistent single-epoch draft chain worker (serves both mtp_generate and
// mtp_extend_draft): executes any KV-fill catch-up chunks, prefix propagation,
// step d = 0, and confidence-gated autoregressive steps d = 1..k_want-1 inside
// ONE run_parallel_tid() epoch with fused argmax reduction + parallel pre-fc.
// ---------------------------------------------------------------------------
static const uint32_t *mtc_hist;
static unsigned mtc_start_pos;
static unsigned mtc_pos;
static unsigned mtc_cur_token;
static unsigned mtc_prefix_k;
static unsigned mtc_k_want;
static uint32_t *mtc_draft_out;
static unsigned mtc_k_done;
static int mtc_chain_stop;
static unsigned mtp_end_think_token = 0u;

static inline void mtp_set_end_think_token(unsigned tok) {
  mtp_end_think_token = tok;
}

static void mtp_draft_epoch_worker(unsigned tid) {
  const uint32_t *hist = mtc_hist;
  unsigned cur_mtp_pos = mtc_start_pos;
  unsigned pos = mtc_pos;
  unsigned cur_token = mtc_cur_token;
  unsigned prefix_k = mtc_prefix_k;
  unsigned k_want = mtc_k_want;
  uint32_t *draft_out = mtc_draft_out;
  unsigned nw = ap_workers + 1u;
  unsigned sense = 0u;
  unsigned base_kv_pos = pos - 1u;
  float tmp[MTP_HIDDEN] __attribute__((aligned(64)));

  float cum_conf = 1.0f;
  unsigned k_done = prefix_k;
  unsigned d_start = prefix_k;

  if (prefix_k == 0u) {
    // Catch up earlier target-backed positions if more than AIAH_PREFILL_BATCH
    // positions remain before pos.
    while (pos - cur_mtp_pos > AIAH_PREFILL_BATCH) {
      unsigned chunk = base_kv_pos - cur_mtp_pos;
      if (chunk > AIAH_PREFILL_BATCH)
        chunk = AIAH_PREFILL_BATCH;
      if (chunk == 1u) {
        mtp_step_1tok_body(tid, nw, &sense, hist[cur_mtp_pos + 1u],
                           (const float *)0,
                           mtp_target_h_f16 + (size_t)cur_mtp_pos * MTP_HIDDEN,
                           cur_mtp_pos, 0, (float *)0, tmp);
      } else {
        mtp_kv_fill_batch_body(tid, nw, &sense, hist, cur_mtp_pos, chunk, 0, 0u,
                               (float *)0, tmp);
      }
      smp_barrier_reset(&sense);
      cur_mtp_pos += chunk;
    }

    // Step d = 0: advance committed KV through slot (pos - 1) and predict
    // draft_out[0] + mtp_h_state.
    unsigned rem = pos - cur_mtp_pos;
    if (rem <= 1u) {
      mtp_step_1tok_body(tid, nw, &sense, cur_token, (const float *)0,
                         mtp_target_h_f16 + (size_t)base_kv_pos * MTP_HIDDEN,
                         base_kv_pos, 1, mtp_h_state, tmp);
    } else {
      mtp_kv_fill_batch_body(tid, nw, &sense, hist, cur_mtp_pos, rem, 1,
                             cur_token, mtp_h_state, tmp);
    }
  } else {
    // Catch up earlier target-backed positions if more than AIAH_PREFILL_BATCH
    // positions remain before pos.
    while (pos - cur_mtp_pos > AIAH_PREFILL_BATCH) {
      unsigned chunk = base_kv_pos - cur_mtp_pos;
      if (chunk > AIAH_PREFILL_BATCH)
        chunk = AIAH_PREFILL_BATCH;
      if (chunk == 1u) {
        mtp_step_1tok_body(tid, nw, &sense, hist[cur_mtp_pos + 1u],
                           (const float *)0,
                           mtp_target_h_f16 + (size_t)cur_mtp_pos * MTP_HIDDEN,
                           cur_mtp_pos, 0, (float *)0, tmp);
      } else {
        mtp_kv_fill_batch_body(tid, nw, &sense, hist, cur_mtp_pos, chunk, 0, 0u,
                               (float *)0, tmp);
      }
      smp_barrier_reset(&sense);
      cur_mtp_pos += chunk;
    }

    // Step d = 0: fuse any remaining target-backed KV catch-up with slot
    // (pos - 1) and produce post-final_norm hidden state mtp_h_state without
    // running the shortlist.
    unsigned rem = pos - cur_mtp_pos;
    if (rem <= 1u) {
      mtp_step_1tok_body(tid, nw, &sense, cur_token, (const float *)0,
                         mtp_target_h_f16 + (size_t)base_kv_pos * MTP_HIDDEN,
                         base_kv_pos, 0, mtp_h_state, tmp);
    } else {
      mtp_kv_fill_batch_body(tid, nw, &sense, hist, cur_mtp_pos, rem, 2,
                             cur_token, mtp_h_state, tmp);
    }
    if (tid == 0u)
      mv_lm_runner_up_count[0] = 0u;
    smp_barrier_reset(&sense);

    // Steps d = 1 .. prefix_k - 1: self-chain across prefix tokens without the
    // shortlist LM head; temporary KV slots [pos .. base_kv_pos + prefix_k - 1]
    // do not advance mtp_pos.
    for (unsigned d = 1u; d < prefix_k; d++) {
      mtp_step_1tok_body(tid, nw, &sense, draft_out[d - 1u], mtp_h_state,
                         (const uint16_t *)0, base_kv_pos + d, 0, mtp_h_state,
                         tmp);
      if (tid == 0u)
        mv_lm_runner_up_count[d] = 0u;
      smp_barrier_reset(&sense);
    }

    if (tid == 0u) {
      for (unsigned i = 0u; i < prefix_k; i++)
        cum_conf *= 0.94f;
    }

    // First shortlist-bearing tail step d = prefix_k.
    mtp_step_1tok_body(tid, nw, &sense, draft_out[prefix_k - 1u], mtp_h_state,
                       (const uint16_t *)0, base_kv_pos + prefix_k, 1,
                       mtp_h_state, tmp);
  }

  // Confidence-gated dynamic draft length K in [1, k_want] (up to 15).
  // Verified U-curve optimum on real CI workloads:
  //   - Tightening to 0.85/0.28 regressed +5.2% (+13 verifies on avx2-f16c).
  //   - Relaxing to 0.35/0.14 regressed +4.5% (+121 drafts for only +2 accepted,
  //     1.65% marginal acceptance due to self-chain drift).
  // Keep margin >= 0.65f, cum_conf >= 0.24f with a 0.94f per-step factor.
  //
  // Fused reduction + speculative pre-fc: at Barrier A, mtp_h_state is already
  // visible from before the shortlist barrier, so tid 1..3 prepare hid_norm,
  // RoPE, and mv_multi for step d+1 in parallel while tid 0 reduces argmax,
  // evaluates the stopping gate, and prepares emb_norm for step d+1.
  for (unsigned d = d_start; d < k_want; d++) {
    smp_barrier_reset(&sense);

    if (d + 1u == k_want) {
      if (tid == 0u) {
        float margin_d = 10.0f;
        draft_out[d] = mtp_lm_reduce_argmax(&margin_d, mv_lm_runner_up[d],
                                            &mv_lm_runner_up_count[d]);
        k_done = d + 1u;
      }
      break;
    }

    unsigned next_pos = base_kv_pos + d + 1u;
    if (tid == 0u) {
      float margin_d = 10.0f;
      unsigned tok = mtp_lm_reduce_argmax(&margin_d, mv_lm_runner_up[d],
                                          &mv_lm_runner_up_count[d]);
      draft_out[d] = tok;
      k_done = d + 1u;
      int stop = 0;
      if (model_end_of_generation(tok) ||
          (mtp_end_think_token > 0u && tok == mtp_end_think_token)) {
        stop = 1;
      } else if (d == 0u) {
        cum_conf = sigmoid_f(margin_d);
        if (!(margin_d >= 0.65f && cum_conf >= 0.24f))
          stop = 1;
      } else if (d == d_start) {
        cum_conf *= sigmoid_f(margin_d);
        if (margin_d < 0.65f || cum_conf < 0.24f)
          stop = 1;
      } else {
        cum_conf *= 0.94f * sigmoid_f(margin_d);
        if (margin_d < 0.65f || cum_conf < 0.24f)
          stop = 1;
      }
      __atomic_store_n(&mtc_chain_stop, stop, __ATOMIC_RELAXED);
      if (!stop) {
        mtp_prep_emb_half(tok, tmp);
        if (nw == 1u) {
          mtp_prep_hid_half(mtp_h_state, (const uint16_t *)0, tmp);
          mtp_prep_rope_slot0(next_pos);
          mtp_setup_mv_multi_1tok(1);
        }
      }
    } else if (tid == 1u) {
      mtp_prep_hid_half(mtp_h_state, (const uint16_t *)0, tmp);
      if (nw == 2u) {
        mtp_prep_rope_slot0(next_pos);
        mtp_setup_mv_multi_1tok(1);
      }
    } else if (tid == 2u) {
      mtp_prep_rope_slot0(next_pos);
      if (nw == 3u)
        mtp_setup_mv_multi_1tok(1);
    } else if (tid == 3u) {
      mtp_setup_mv_multi_1tok(1);
    }

    smp_barrier_reset(&sense);
    if (__atomic_load_n(&mtc_chain_stop, __ATOMIC_RELAXED))
      break;

    mtp_step_1tok_after_prefc(tid, nw, &sense, next_pos, 1, mtp_h_state);
  }

  if (tid == 0u)
    mtc_k_done = k_done;
}

static unsigned mtp_run_draft_epoch(const uint32_t *hist, unsigned pos,
                                    unsigned cur_token, unsigned prefix_k,
                                    unsigned k_want, int ignore_eos,
                                    uint32_t *draft_out) {
  const uint8_t *saved_wb = weights_base;
  int saved_u8 = quant_batch_u8_act;
  mtp_qwen_emb_base = saved_wb + qwen_embeddings.offset;
  weights_base = mtp_weights_base;
  quant_batch_u8_act =
      ((use_avx512_vnni || (use_avx2 && use_fma && use_f16c)) &&
       mtp_fc.type == GGML_TYPE_Q6_K && mtp_k_proj.type == GGML_TYPE_Q6_K &&
       mtp_v_proj.type == GGML_TYPE_Q6_K)
          ? 1
          : 0;
  mtc_hist = hist;
  mtc_start_pos = mtp_pos;
  mtc_pos = pos;
  mtc_cur_token = cur_token;
  mtc_prefix_k = prefix_k;
  mtc_k_want = k_want;
  mtc_draft_out = draft_out;
  mtc_k_done = prefix_k;
  mtc_chain_stop = 0;
  mtp_lm_ignore_eos = ignore_eos;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(mtp_draft_epoch_worker);
  quant_batch_u8_act = saved_u8;
  weights_base = saved_wb;
  mtp_pos = pos;
  mtp_last_base_pos = pos;
  unsigned k_done = mtc_k_done;
  for (unsigned d = k_done; d < QUANT_SPEC_MAX_BATCH; d++)
    mv_lm_runner_up_count[d] = 0u;
  return k_done;
}

// ---------------------------------------------------------------------------
// Public MTP draft generation + 0.000 ms rollback + RAM prefix cache slots
// ---------------------------------------------------------------------------
// Invariant on entry:
//   - Target 4B has processed hist[0 .. pos - 1], populating
//     mtp_target_h_f16[mtp_kv_start .. pos - 1], and emitted cur_token (hist[pos]).
//   - MTP KV slots [mtp_kv_start .. mtp_pos - 1] hold exact target-backed K/V.
// Output:
//   - Advances exact committed KV through slot (pos - 1) using (cur_token, h[pos-1]),
//     sets mtp_pos = pos, and predicts draft_out[0 .. k_done - 1].
//   - Autoregressive draft steps d = 1..k_done-1 write temporary KV slots
//     [pos .. pos - 1 + k_done - 1] without advancing mtp_pos, so rollback after
//     target verification is a 0.000 ms integer assignment (mtp_pos = old_pos).
static unsigned mtp_generate(const uint32_t *hist, unsigned pos,
                             unsigned cur_token, unsigned k_want,
                             int ignore_eos, unsigned *draft_out) {
  if (!mtp_enabled || !k_want || !pos || pos >= mtp_active_context)
    return 0u;
  mtp_mr_shared_kv_filled = 0u;
  if (k_want > MTP_SPEC_MAX_K)
    k_want = MTP_SPEC_MAX_K;
  unsigned max_fit = mtp_active_context - pos;
  if (k_want > max_fit)
    k_want = max_fit;
  if (!k_want)
    return 0u;

  if (mtp_pos > pos) {
    mtp_pos = pos;
    if (mtp_kv_start > mtp_pos)
      mtp_kv_start = mtp_pos;
  }
  if (mtp_pos < mtp_kv_start)
    mtp_pos = mtp_kv_start;

  return mtp_run_draft_epoch(hist, pos, cur_token, 0u, k_want, ignore_eos,
                             (uint32_t *)draft_out);
}

// Hybrid short grammar / N-gram prefix -> MTP tail extension.
// Preserves exact mtp_pos == pos invariant (never advances mtp_pos past pos
// during speculative self-chaining), skips the 32.22 MB shortlist LM head on
// the already-known prefix slots d = 0 .. prefix_k - 1, and continues with
// confidence-gated MTP predictions for d = prefix_k .. max_k - 1 using a
// 0.94^prefix_k initial cum_conf decay.
static unsigned mtp_extend_draft(const uint32_t *hist, unsigned pos,
                                 unsigned cur_token, uint32_t *draft_buf,
                                 unsigned prefix_k, unsigned max_k,
                                 int ignore_eos) {
  if (!mtp_enabled || !prefix_k || prefix_k >= max_k || !pos ||
      pos <= mtp_kv_start || pos >= mtp_active_context)
    return prefix_k;
  if (max_k > QWEN_SPEC_ROLLBACK_SLOTS)
    max_k = QWEN_SPEC_ROLLBACK_SLOTS;
  if (max_k > prefix_k + MTP_SPEC_MAX_K)
    max_k = prefix_k + MTP_SPEC_MAX_K;
  unsigned max_fit = mtp_active_context - pos;
  if (max_k > max_fit)
    max_k = max_fit;
  if (prefix_k >= max_k)
    return prefix_k;

  if (mtp_pos > pos) {
    mtp_pos = pos;
    if (mtp_kv_start > mtp_pos)
      mtp_kv_start = mtp_pos;
  }
  if (mtp_pos < mtp_kv_start)
    mtp_pos = mtp_kv_start;

  return mtp_run_draft_epoch(hist, pos, cur_token, prefix_k, max_k, ignore_eos,
                             draft_buf);
}

static inline void mtp_sync_after_verify(unsigned accepted_k) {
  (void)accepted_k;
  if (!mtp_enabled)
    return;
  // KV[mtp_kv_start .. old_pos - 1] is already exact target-backed; slots
  // [old_pos .. new_pos - 1] will be filled with exact target hidden states
  // mtp_target_h_f16[old_pos .. new_pos - 1] on the next draft call.
  mtp_pos = mtp_last_base_pos;
}

// ---------------------------------------------------------------------------
// Parallel 1-layer MTP KV RAM prefix cache slot save/restore
// At checkpoint `tokens` (e.g. 256):
//   - KV[kv_start .. tokens - 2] depends ONLY on prefix hist[0 .. tokens - 1]
//     and target hidden states h[0 .. tokens - 2] (100% prefix-invariant!).
//   - Slot (tokens - 1) needs hist[tokens] (first suffix token of the future
//     request) paired with saved_last_h = h[tokens - 1] (5 KiB FP16).
//   - On restore, we restore KV[kv_start .. tokens - 2] and h[tokens - 1], and
//     set mtp_pos = tokens - 1 so the restoring request computes exact KV[tokens-1]
//     with its own hist[tokens]!
// ---------------------------------------------------------------------------
static uint8_t *mtp_kv_slot_base;
static unsigned mtp_kv_slot_start;
static unsigned mtp_kv_slot_count;
static int mtp_kv_slot_restore;

static void mtp_kv_slot_copy_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  uint8_t *slot_kv = mtp_kv_slot_base;
  unsigned kv_start = mtp_kv_slot_start;
  unsigned kv_count = mtp_kv_slot_count;
  int restore = mtp_kv_slot_restore;
  size_t slice_bytes = (size_t)kv_count * MTP_HEAD_DIM * sizeof(uint16_t);
  size_t live_head_stride = (size_t)mtp_active_context * MTP_HEAD_DIM;
  size_t ram_head_stride =
      (size_t)MTP_RAM_CACHE_MAX_TOKENS * MTP_HEAD_DIM * sizeof(uint16_t);
  const unsigned total = MTP_KV_HEADS * 2u; // 8 slices (4 K + 4 V)
  for (unsigned idx = tid; idx < total; idx += nw) {
    unsigned kvh = idx >> 1;
    unsigned is_v = idx & 1u;
    uint16_t *live_p = (is_v ? mtp_kv_v : mtp_kv_k) +
                       (size_t)kvh * live_head_stride +
                       (size_t)kv_start * MTP_HEAD_DIM;
    uint8_t *ram_p = slot_kv + (size_t)is_v * MTP_RAM_SLOT_KV_STRIDE +
                     (size_t)kvh * ram_head_stride +
                     (size_t)kv_start * MTP_HEAD_DIM * sizeof(uint16_t);
    if (restore)
      copy_bytes_single(live_p, ram_p, slice_bytes);
    else
      copy_bytes_single(ram_p, live_p, slice_bytes);
  }
}

static void mtp_finalize_slot0(unsigned tokens, const uint32_t *hist) {
  if (!mtp_enabled || !mtp_persist_meta || !tokens ||
      tokens > mtp_active_context)
    return;
  if (tokens <= mtp_kv_start) {
    mtp_clear_slot0_meta();
    return;
  }
  unsigned kv_end = tokens - 1u;
  if (hist && mtp_pos < kv_end)
    mtp_kv_fill_only(hist, kv_end);
  if (mtp_pos < kv_end) {
    mtp_clear_slot0_meta();
    return;
  }
  mtp_persist_meta->magic = MTP_PERSIST_MAGIC;
  mtp_persist_meta->version = MTP_PERSIST_VERSION;
  mtp_persist_meta->slot0.tokens = tokens;
  mtp_persist_meta->slot0.kv_start = mtp_kv_start;
}

static void mtp_checkpoint_slot(int restore, unsigned slot, unsigned tokens,
                                const uint32_t *hist) {
  if (!mtp_enabled)
    return;
  if (!mtp_ram_cache_ready || !slot || slot > MTP_RAM_CACHE_SLOTS || !tokens ||
      tokens > MTP_RAM_CACHE_MAX_TOKENS || tokens > mtp_active_context) {
    if (restore)
      mtp_set_kv_window_start(tokens);
    return;
  }
  unsigned idx = slot - 1u;
  if (restore) {
    mtp_mr_shared_kv_filled = 0u;
    mtp_clear_slot0_meta();
    if (mtp_ram_slot_tokens[idx] != tokens) {
      // Check host-hydrated MtpPersistHeader for disk-loaded RAM slot hit.
      if (mtp_persist_meta && mtp_persist_meta->magic == MTP_PERSIST_MAGIC &&
          mtp_persist_meta->version == MTP_PERSIST_VERSION &&
          mtp_persist_meta->ram_slots[idx].tokens == tokens &&
          mtp_persist_meta->ram_slots[idx].kv_start < tokens) {
        mtp_ram_slot_tokens[idx] = mtp_persist_meta->ram_slots[idx].tokens;
        mtp_ram_slot_kv_start[idx] = mtp_persist_meta->ram_slots[idx].kv_start;
      } else {
        // Cache miss -> 0.0 ms disk-style window start at `tokens`.
        mtp_set_kv_window_start(tokens);
        return;
      }
    }
    unsigned saved_start = mtp_ram_slot_kv_start[idx];
    unsigned kv_end = tokens - 1u;
    if (kv_end > saved_start) {
      mtp_kv_slot_base = mtp_ram_slot_kv[idx];
      mtp_kv_slot_start = saved_start;
      mtp_kv_slot_count = kv_end - saved_start;
      mtp_kv_slot_restore = 1;
      run_parallel_tid(mtp_kv_slot_copy_worker);
    }
    copy_bytes_single(mtp_target_h_f16 + (size_t)(tokens - 1u) * MTP_HIDDEN,
                      mtp_ram_slot_last_h[idx], MTP_RAM_SLOT_LAST_H_BYTES);
    mtp_kv_start = saved_start;
    mtp_pos = tokens - 1u;
    mtp_last_base_pos = mtp_pos;
    return;
  }

  // Save: requires target hidden state at (tokens - 1) to be valid (i.e.
  // tokens > mtp_kv_start). If not available (e.g. disk restore right at
  // `tokens`), invalidate the slot so future restores fall back cleanly.
  if (tokens <= mtp_kv_start) {
    mtp_invalidate_slot(slot);
    return;
  }
  unsigned kv_end = tokens - 1u;
  if (hist && mtp_pos < kv_end)
    mtp_kv_fill_only(hist, kv_end);
  if (mtp_pos < kv_end) {
    mtp_invalidate_slot(slot);
    return;
  }
  if (kv_end > mtp_kv_start) {
    mtp_kv_slot_base = mtp_ram_slot_kv[idx];
    mtp_kv_slot_start = mtp_kv_start;
    mtp_kv_slot_count = kv_end - mtp_kv_start;
    mtp_kv_slot_restore = 0;
    run_parallel_tid(mtp_kv_slot_copy_worker);
  }
  copy_bytes_single(mtp_ram_slot_last_h[idx],
                    mtp_target_h_f16 + (size_t)(tokens - 1u) * MTP_HIDDEN,
                    MTP_RAM_SLOT_LAST_H_BYTES);
  mtp_ram_slot_kv_start[idx] = mtp_kv_start;
  mtp_ram_slot_tokens[idx] = tokens;
  if (mtp_persist_meta) {
    mtp_persist_meta->magic = MTP_PERSIST_MAGIC;
    mtp_persist_meta->version = MTP_PERSIST_VERSION;
    mtp_persist_meta->ram_slots[idx].tokens = tokens;
    mtp_persist_meta->ram_slots[idx].kv_start = mtp_kv_start;
  }
}

// ---------------------------------------------------------------------------
// Batched 4-Slot Multi-Request MTP Drafting (SAMPLER_MULTIREQ)
// Reads the 99 MiB MTP weights + 32 MiB shortlist ONCE across all active slots
// (1..4) per draft step d = 0..k-1 while preserving strict per-slot KV
// isolation (shared prefix KV in mtp_kv_k/v + private suffix KV in
// mtp_mr_kv_k/v[slot]) and 0.000 ms rollback (d >= 1 temporary slots never
// advance mtp_mr_slot_pos).
// ---------------------------------------------------------------------------
static inline void mtp_multireq_record_shared(unsigned base_pos,
                                              const unsigned *toks,
                                              unsigned n) {
  if (!mtp_enabled || !mtp_mr_ready || !toks)
    return;
  if (base_pos == 0u) {
    mtp_mr_shared_tok_len = 0u;
    mtp_mr_shared_kv_filled = 0u;
    mtp_clear_slot0_meta();
  }
  // Only extend contiguous shared token history when base_pos is adjacent to
  // already-recorded or Slot-0-restored prefix state.
  if (base_pos <= mtp_mr_shared_tok_len) {
    for (unsigned k = 0u; k < n; k++) {
      unsigned p = base_pos + k;
      if (p < MTP_RAM_CACHE_MAX_TOKENS)
        mtp_mr_shared_tok[p] = toks[k];
    }
    if (base_pos + n > mtp_mr_shared_tok_len)
      mtp_mr_shared_tok_len = base_pos + n;
  }
  for (unsigned k = 0u; k < n; k++)
    mtp_dyn_add_token(toks[k]);
}

static inline void
mtp_multireq_restore_shared_slot0(unsigned shared_prefix_len) {
  if (!mtp_enabled || !mtp_mr_ready)
    return;
  mtp_mr_shared_tok_len = 0u;
  mtp_mr_shared_kv_filled = 0u;
  if (mtp_persist_meta && mtp_persist_meta->magic == MTP_PERSIST_MAGIC &&
      mtp_persist_meta->version == MTP_PERSIST_VERSION &&
      mtp_persist_meta->slot0.tokens == shared_prefix_len &&
      mtp_persist_meta->slot0.kv_start == 0u && shared_prefix_len > 0u &&
      shared_prefix_len <= mtp_active_context) {
    mtp_kv_start = 0u;
    mtp_pos = shared_prefix_len - 1u;
    mtp_last_base_pos = shared_prefix_len - 1u;
    mtp_mr_shared_tok_len = shared_prefix_len;
    mtp_mr_shared_kv_filled = shared_prefix_len - 1u;
  }
}

static inline void mtp_multireq_reset_slot(unsigned slot_id) {
  if (!mtp_enabled || !mtp_mr_ready || slot_id == 0u ||
      slot_id > AIAH_MAX_CONCURRENT_REQS)
    return;
  unsigned s = slot_id - 1u;
  mtp_mr_slot_tok_len[s] = 0u;
  mtp_mr_slot_shared_len[s] = 0u;
  mtp_mr_slot_kv_start[s] = 0u;
  mtp_mr_slot_priv_base[s] = 0u;
  mtp_mr_slot_pos[s] = 0u;
}

static inline void mtp_multireq_snapshot_slot(unsigned slot_id,
                                              unsigned shared_prefix_len) {
  if (!mtp_enabled || !mtp_mr_ready || slot_id == 0u ||
      slot_id > AIAH_MAX_CONCURRENT_REQS)
    return;
  unsigned s = slot_id - 1u;
  mtp_mr_slot_tok_len[s] = 0u;
  mtp_mr_slot_shared_len[s] = shared_prefix_len;
  int shared_kv_ready =
      (shared_prefix_len > 0u && shared_prefix_len <= mtp_active_context &&
       ((shared_prefix_len <= mtp_mr_shared_kv_filled + 1u) ||
        (shared_prefix_len <= mtp_mr_shared_tok_len &&
         shared_prefix_len <= MTP_RAM_CACHE_MAX_TOKENS)));
  if (shared_kv_ready) {
    mtp_mr_slot_kv_start[s] = 0u;
    mtp_mr_slot_priv_base[s] = shared_prefix_len - 1u;
    mtp_mr_slot_pos[s] = shared_prefix_len - 1u;
  } else {
    mtp_mr_slot_kv_start[s] = shared_prefix_len;
    mtp_mr_slot_priv_base[s] = shared_prefix_len;
    mtp_mr_slot_pos[s] = shared_prefix_len;
  }
}

static inline void mtp_multireq_record_slot_token(unsigned slot_id,
                                                  unsigned shared_prefix_len,
                                                  unsigned pos, uint32_t tok) {
  if (!mtp_enabled || !mtp_mr_ready || slot_id == 0u ||
      slot_id > AIAH_MAX_CONCURRENT_REQS)
    return;
  unsigned s = slot_id - 1u;
  if (pos >= shared_prefix_len) {
    unsigned rel = pos - shared_prefix_len;
    if (rel < MTP_RAM_CACHE_MAX_TOKENS) {
      while (mtp_mr_slot_tok_len[s] < rel)
        mtp_mr_slot_tok[s][mtp_mr_slot_tok_len[s]++] = MTP_VOCAB;
      mtp_mr_slot_tok[s][rel] = tok;
      if (rel + 1u > mtp_mr_slot_tok_len[s])
        mtp_mr_slot_tok_len[s] = rel + 1u;
    }
  }
  mtp_dyn_add_token(tok);
}

static inline const uint16_t *mtp_mr_target_h_ptr(unsigned slot_idx,
                                                  unsigned pos) {
  unsigned shared_len = mtp_mr_slot_shared_len[slot_idx];
  if (pos < shared_len)
    return mtp_target_h_f16 + (size_t)pos * MTP_HIDDEN;
  return mtp_mr_target_h_f16[slot_idx] + (size_t)(pos - shared_len) * MTP_HIDDEN;
}

typedef struct {
  uint8_t slot_idx;
  uint32_t pos;
  uint32_t next_tok;
} MtpMrKvFillItem;

static MtpMrKvFillItem mtp_mr_kv_items[AIAH_PREFILL_BATCH];
static unsigned mtp_mr_kv_count;

static void mtp_mr_kv_fill_body(unsigned tid, unsigned nw, unsigned *sense,
                                unsigned batch_n, float *tmp) {
  const float *emb_norm_w = tensor_f32(mtp_pre_fc_norm_emb);
  const float *hid_norm_w = tensor_f32(mtp_pre_fc_norm_hid);

  for (unsigned b = tid; b < batch_n; b += nw) {
    const MtpMrKvFillItem *it = &mtp_mr_kv_items[b];
    mtp_dequant_emb_row(it->next_tok, tmp);
    rms_norm(tmp, tmp, emb_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
      prepare_q8_k_batch_block(tmp + bi * 256u, bi, b);

    mtp_load_f16_to_f32(tmp, mtp_mr_target_h_ptr(it->slot_idx, it->pos),
                        MTP_HIDDEN);
    rms_norm(tmp, tmp, hid_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
      prepare_q8_k_batch_block(tmp + bi * 256u, (MTP_HIDDEN / 256u) + bi, b);

    for (unsigned d = 0u; d < MTP_ROPE_HALF; d++) {
      sincos_f((double)it->pos * (double)rope_inv_freq[d],
               &rope_sin_batch[b][d], &rope_cos_batch[b][d]);
    }
  }
  smp_barrier_reset(sense);

  matvec_batch_worker_direct(tid, mtp_fc, &x_batch[0][0], MTP_HIDDEN, batch_n);
  smp_barrier_reset(sense);

  const float *in_ln = tensor_f32(mtp_input_ln);
  for (unsigned b = tid; b < batch_n; b += nw) {
    rms_norm(tmp, x_batch[b], in_ln, MTP_HIDDEN, QWEN_RMS_EPS);
    prepare_q8_k_batch_slot(tmp, b, MTP_HIDDEN);
  }
  if (tid == 0u) {
    mv_batch_n = batch_n;
    mv_multi_t[0] = mtp_k_proj;
    mv_multi_t[1] = mtp_v_proj;
    mv_multi_out[0] = &qwen_scratch_c.full.k[0][0];
    mv_multi_out[1] = &qwen_scratch_c.full.v[0][0];
    mv_multi_strides[0] = MTP_KV_DIM;
    mv_multi_strides[1] = MTP_KV_DIM;
    mv_multi_offsets[0] = 0u;
    mv_multi_offsets[1] = mtp_k_proj.rows;
    mv_multi_offsets[2] = mtp_k_proj.rows + mtp_v_proj.rows;
    mv_multi_count = 2u;
  }
  smp_barrier_reset(sense);

  matvec_batch_multi_worker(tid);
  smp_barrier_reset(sense);

  size_t priv_head_stride = (size_t)MTP_MR_PRIV_KV_SLOTS * MTP_HEAD_DIM;
  const float *kn = tensor_f32(mtp_k_norm);
  for (unsigned kvh = tid; kvh < MTP_KV_HEADS; kvh += nw) {
    for (unsigned b = 0u; b < batch_n; b++) {
      const MtpMrKvFillItem *it = &mtp_mr_kv_items[b];
      unsigned s = it->slot_idx;
      unsigned priv_idx = it->pos - mtp_mr_slot_priv_base[s];
      float *kh_p = qwen_scratch_c.full.k[b] + kvh * MTP_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, MTP_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, rope_cos_batch[b], rope_sin_batch[b]);
      uint16_t *k_dst = mtp_mr_kv_k[s] + (size_t)kvh * priv_head_stride +
                        (size_t)priv_idx * MTP_HEAD_DIM;
      uint16_t *v_dst = mtp_mr_kv_v[s] + (size_t)kvh * priv_head_stride +
                        (size_t)priv_idx * MTP_HEAD_DIM;
      store_kv_f16(k_dst, kh_p, MTP_HEAD_DIM);
      store_kv_f16(v_dst, qwen_scratch_c.full.v[b] + kvh * MTP_HEAD_DIM,
                   MTP_HEAD_DIM);
    }
  }
}

// Batched multi-request shortlist LM head (reads Q6_K rows ONCE across all
// active slots b = 0..batch_n-1, tracking exact top-2 per slot for margin).
static unsigned mtp_mr_lm_best_id[MAX_WORKERS + 1u][AIAH_MAX_CONCURRENT_REQS];
static float mtp_mr_lm_best_val[MAX_WORKERS + 1u][AIAH_MAX_CONCURRENT_REQS];
static float mtp_mr_lm_second_val[MAX_WORKERS + 1u][AIAH_MAX_CONCURRENT_REQS];
static unsigned mtp_mr_lm_found[MAX_WORKERS + 1u][AIAH_MAX_CONCURRENT_REQS];

static inline void mtp_mr_top2_update(unsigned *best_id, float *best_val,
                                      float *second_val, unsigned *found,
                                      unsigned id, float v) {
  if (*found == 0u) {
    *best_id = id;
    *best_val = v;
    *found = 1u;
  } else if (v > *best_val || (v == *best_val && id < *best_id)) {
    *second_val = *best_val;
    *best_val = v;
    *best_id = id;
    *found = 2u;
  } else if (*found == 1u || v > *second_val) {
    *second_val = v;
    *found = 2u;
  }
}

static void mtp_mr_scan_p1_range(unsigned tid, const uint8_t *base,
                                 uint32_t p1_type, size_t p1_row_bytes,
                                 unsigned packed_n, unsigned row_off,
                                 unsigned row_count, unsigned batch_n,
                                 uint32_t slot_mask, int ignore_eos,
                                 unsigned *local_best_id,
                                 float *local_best_val, float *local_second_val,
                                 unsigned *local_found) {
  (void)p1_type;
  float out4[AIAH_MAX_CONCURRENT_REQS][4] __attribute__((aligned(16)));
  float out1[AIAH_MAX_CONCURRENT_REQS] __attribute__((aligned(16)));
  uint8_t active_idx[16] __attribute__((aligned(16)));
  unsigned active_n = 0u;
  for (unsigned b = 0u; b < batch_n; b++) {
    if ((slot_mask >> b) & 1u)
      active_idx[active_n++] = (uint8_t)b;
  }
  if (active_n == 0u)
    return;
  for (unsigned k = active_n; k < 16u; k++)
    active_idx[k] = active_idx[0];
  int use_indexed = (active_n < batch_n);
  (void)use_indexed;

  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, row_count, 4u, 256u, &did_static, &start, &end)) {
    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      unsigned abs_r = row_off + r;
      const uint8_t *p0 = base + (size_t)abs_r * p1_row_bytes;
      const uint8_t *np0 =
          (r + 7u < end) ? (p0 + p1_row_bytes * 4u) : (const uint8_t *)0;
      int packed_out = 0;
#if AIAH_ENABLE_Q4_K
      if (p1_type == GGML_TYPE_Q4_K) {
        dot_q4_k_4rows_batch(p0, p1_row_bytes, MTP_HIDDEN, batch_n, np0,
                             p1_row_bytes, &out4[0][0], 4u);
      } else
#endif
#if AIAH_ENABLE_Q5_K
      if (p1_type == GGML_TYPE_Q5_K) {
        dot_q5_k_4rows_batch(p0, p1_row_bytes, MTP_HIDDEN, batch_n, np0,
                             p1_row_bytes, &out4[0][0], 4u);
      } else
#endif
      {
#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
        if (use_avx512_vnni) {
          if (use_indexed) {
            if (quant_batch_u8_act) {
              dot_q6_k_4rows_spec_u8_indexed_strided_avx512_vnni(
                  p0, p1_row_bytes, MTP_HIDDEN, active_idx, active_n, np0,
                  p1_row_bytes, &out4[0][0], 4u);
            } else {
              dot_q6_k_4rows_spec_i8_indexed_avx512_vnni(
                  p0, p1_row_bytes, MTP_HIDDEN, active_idx, active_n, np0,
                  p1_row_bytes, out4);
            }
            packed_out = 1;
          } else if (quant_batch_u8_act) {
            dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
                p0, p1_row_bytes, MTP_HIDDEN, batch_n, np0, p1_row_bytes,
                &out4[0][0], 4u);
          } else {
            dot_q6_k_4rows_spec_i8_avx512_vnni(p0, p1_row_bytes, MTP_HIDDEN,
                                               batch_n, np0, p1_row_bytes, out4);
          }
        } else if (use_avx2 && use_fma && use_f16c) {
          if (use_indexed) {
            dot_q6_k_4rows_spec_indexed_strided_avx2(
                p0, p1_row_bytes, MTP_HIDDEN, active_idx, active_n, np0,
                p1_row_bytes, &out4[0][0], 4u);
            packed_out = 1;
          } else {
            dot_q6_k_4rows_spec_strided_avx2(p0, p1_row_bytes, MTP_HIDDEN,
                                             batch_n, np0, p1_row_bytes,
                                             &out4[0][0], 4u);
          }
        } else
#endif
        {
          (void)np0;
          for (unsigned k = 0u; k < 4u; k++) {
            dot_q6_k_batch_scalar(p0 + (size_t)k * p1_row_bytes, MTP_HIDDEN,
                                  batch_n, out1);
            for (unsigned b = 0u; b < batch_n; b++)
              out4[b][k] = out1[b];
          }
        }
      }
      if (packed_out) {
        for (unsigned ai = 0u; ai < active_n; ai++) {
          unsigned b = active_idx[ai];
          for (unsigned k = 0u; k < 4u; k++) {
            float v = out4[ai][k];
            if (v != v)
              continue;
            unsigned id = packed_n ? mtp_packed_sl_ids[abs_r + k] : (abs_r + k);
            if (ignore_eos && model_end_of_generation(id))
              continue;
            mtp_mr_top2_update(&local_best_id[b], &local_best_val[b],
                               &local_second_val[b], &local_found[b], id, v);
          }
        }
      } else {
        for (unsigned ai = 0u; ai < active_n; ai++) {
          unsigned b = active_idx[ai];
          for (unsigned k = 0u; k < 4u; k++) {
            float v = out4[b][k];
            if (v != v)
              continue;
            unsigned id = packed_n ? mtp_packed_sl_ids[abs_r + k] : (abs_r + k);
            if (ignore_eos && model_end_of_generation(id))
              continue;
            mtp_mr_top2_update(&local_best_id[b], &local_best_val[b],
                               &local_second_val[b], &local_found[b], id, v);
          }
        }
      }
    }
    for (; r < end; r++) {
      unsigned abs_r = row_off + r;
      const uint8_t *pr = base + (size_t)abs_r * p1_row_bytes;
#if AIAH_ENABLE_Q4_K
      if (p1_type == GGML_TYPE_Q4_K)
        dot_q4_k_batch_row(pr, MTP_HIDDEN, batch_n, out1);
      else
#endif
#if AIAH_ENABLE_Q5_K
      if (p1_type == GGML_TYPE_Q5_K)
        dot_q5_k_batch_row(pr, MTP_HIDDEN, batch_n, out1);
      else
#endif
        dot_q6_k_batch_row(pr, MTP_HIDDEN, batch_n, out1);
      unsigned id = packed_n ? mtp_packed_sl_ids[abs_r] : abs_r;
      if (ignore_eos && model_end_of_generation(id))
        continue;
      for (unsigned ai = 0u; ai < active_n; ai++) {
        unsigned b = active_idx[ai];
        float v = out1[b];
        if (v != v)
          continue;
        mtp_mr_top2_update(&local_best_id[b], &local_best_val[b],
                           &local_second_val[b], &local_found[b], id, v);
      }
    }
  }
}

__attribute__((noinline)) static void
mtp_lm_head_shortlist_batch_worker(unsigned tid, unsigned batch_n,
                                   unsigned *sense) {
  unsigned nw = ap_workers + 1u;
  int ignore_eos = mtp_lm_ignore_eos;
  unsigned packed_n = mtp_packed_sl_count;
  const uint8_t *base = packed_n ? mtp_packed_sl_rows : mtp_qwen_emb_base;
  unsigned p1_rows = packed_n ? packed_n : MTP_SHORTLIST_BASE;
  uint32_t p1_type = packed_n ? mtp_sl_type() : mtp_embd_type;
  size_t p1_row_bytes = packed_n ? mtp_sl_row_bytes() : mtp_embd_row_bytes;
  unsigned stage1_n =
      (p1_rows > MTP_SL_STAGE1_ROWS) ? MTP_SL_STAGE1_ROWS : p1_rows;

  unsigned local_best_id[AIAH_MAX_CONCURRENT_REQS];
  float local_best_val[AIAH_MAX_CONCURRENT_REQS];
  float local_second_val[AIAH_MAX_CONCURRENT_REQS];
  unsigned local_found[AIAH_MAX_CONCURRENT_REQS];
  for (unsigned b = 0u; b < batch_n; b++) {
    local_best_id[b] = 0u;
    local_best_val[b] = -1e30f;
    local_second_val[b] = -1e30f;
    local_found[b] = 0u;
  }

  float out4[AIAH_MAX_CONCURRENT_REQS][4] __attribute__((aligned(16)));
  float out1[AIAH_MAX_CONCURRENT_REQS] __attribute__((aligned(16)));
  uint32_t full_mask = (1u << batch_n) - 1u;

  // Stage 1 Pass 1: top-4,096 most common BPE shortlist rows across batch_n.
  mtp_mr_scan_p1_range(tid, base, p1_type, p1_row_bytes, packed_n, 0u, stage1_n,
                       batch_n, full_mask, ignore_eos, local_best_id,
                       local_best_val, local_second_val, local_found);

  // Pass 2: 9 special + up to 1,024 dynamic prompt/output tokens.
  uint32_t dyn_type = mtp_sl_type();
  (void)dyn_type;
  size_t dyn_row_bytes = mtp_sl_row_bytes();
  unsigned dyn_n = mtp_dyn_count;
  unsigned per = (dyn_n + nw - 1u) / nw;
  unsigned ds = tid * per;
  unsigned de = ds + per;
  if (de > dyn_n)
    de = dyn_n;
  unsigned r = ds;
  for (; r + 3u < de; r += 4u) {
    const uint8_t *p0 = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
    const uint8_t *np0 =
        (r + 7u < de) ? (p0 + dyn_row_bytes * 4u) : (const uint8_t *)0;
#if AIAH_ENABLE_Q4_K
    if (dyn_type == GGML_TYPE_Q4_K) {
      dot_q4_k_4rows_batch(p0, dyn_row_bytes, MTP_HIDDEN, batch_n, np0,
                           dyn_row_bytes, &out4[0][0], 4u);
    } else
#endif
#if AIAH_ENABLE_Q5_K
    if (dyn_type == GGML_TYPE_Q5_K) {
      dot_q5_k_4rows_batch(p0, dyn_row_bytes, MTP_HIDDEN, batch_n, np0,
                           dyn_row_bytes, &out4[0][0], 4u);
    } else
#endif
    {
#if !defined(AIAH_HOST_TEST) && AIAH_ENABLE_Q6_K
      if (use_avx512_vnni) {
        if (quant_batch_u8_act) {
          dot_q6_k_4rows_spec_u8_strided_avx512_vnni(
              p0, dyn_row_bytes, MTP_HIDDEN, batch_n, np0, dyn_row_bytes,
              &out4[0][0], 4u);
        } else {
          dot_q6_k_4rows_spec_i8_avx512_vnni(p0, dyn_row_bytes, MTP_HIDDEN,
                                             batch_n, np0, dyn_row_bytes, out4);
        }
      } else if (use_avx2 && use_fma && use_f16c) {
        dot_q6_k_4rows_spec_strided_avx2(p0, dyn_row_bytes, MTP_HIDDEN, batch_n,
                                         np0, dyn_row_bytes, &out4[0][0], 4u);
      } else
#endif
      {
        (void)np0;
        for (unsigned k = 0u; k < 4u; k++) {
          dot_q6_k_batch_scalar(p0 + (size_t)k * dyn_row_bytes, MTP_HIDDEN,
                                batch_n, out1);
          for (unsigned b = 0u; b < batch_n; b++)
            out4[b][k] = out1[b];
        }
      }
    }
    for (unsigned b = 0u; b < batch_n; b++) {
      for (unsigned k = 0u; k < 4u; k++) {
        float v = out4[b][k];
        if (v != v)
          continue;
        unsigned id = mtp_dyn_ids[r + k];
        if (ignore_eos && model_end_of_generation(id))
          continue;
        mtp_mr_top2_update(&local_best_id[b], &local_best_val[b],
                           &local_second_val[b], &local_found[b], id, v);
      }
    }
  }
  for (; r < de; r++) {
    const uint8_t *pr = mtp_dyn_rows + (size_t)r * dyn_row_bytes;
#if AIAH_ENABLE_Q4_K
    if (dyn_type == GGML_TYPE_Q4_K)
      dot_q4_k_batch_row(pr, MTP_HIDDEN, batch_n, out1);
    else
#endif
#if AIAH_ENABLE_Q5_K
    if (dyn_type == GGML_TYPE_Q5_K)
      dot_q5_k_batch_row(pr, MTP_HIDDEN, batch_n, out1);
    else
#endif
      dot_q6_k_batch_row(pr, MTP_HIDDEN, batch_n, out1);
    unsigned id = mtp_dyn_ids[r];
    if (ignore_eos && model_end_of_generation(id))
      continue;
    for (unsigned b = 0u; b < batch_n; b++) {
      float v = out1[b];
      if (v != v)
        continue;
      mtp_mr_top2_update(&local_best_id[b], &local_best_val[b],
                         &local_second_val[b], &local_found[b], id, v);
    }
  }

  for (unsigned b = 0u; b < batch_n; b++) {
    mtp_mr_lm_best_id[tid][b] = local_best_id[b];
    mtp_mr_lm_best_val[tid][b] = local_best_val[b];
    mtp_mr_lm_second_val[tid][b] = local_second_val[b];
    mtp_mr_lm_found[tid][b] = local_found[b];
  }

  // Stage 2: only scan rows [stage1_n .. p1_rows) for slots whose Stage-1
  // top-1 margin is below MTP_SL_STAGE1_MARGIN (compacting down to only the
  // uncertain slots via active_idx when a subset needs Stage 2).
  if (p1_rows > stage1_n) {
    smp_barrier_reset(sense);
    if (tid == 0u) {
      uint32_t s2_mask = 0u;
      for (unsigned b = 0u; b < batch_n; b++) {
        unsigned best_id = 0u;
        float best_val = -1e30f;
        float second_val = -1e30f;
        unsigned found = 0u;
        for (unsigned t = 0u; t < nw; t++) {
          unsigned tf = mtp_mr_lm_found[t][b];
          if (!tf)
            continue;
          mtp_mr_top2_update(&best_id, &best_val, &second_val, &found,
                             mtp_mr_lm_best_id[t][b], mtp_mr_lm_best_val[t][b]);
          if (tf >= 2u) {
            float sv = mtp_mr_lm_second_val[t][b];
            if (found == 1u || sv > second_val) {
              second_val = sv;
              found = 2u;
            }
          }
        }
        int confident =
            (found >= 2u && (best_val - second_val) >= MTP_SL_STAGE1_MARGIN);
        if (!confident)
          s2_mask |= (1u << b);
      }
      mtp_mr_lm_stage2_mask = s2_mask;
      if (s2_mask == 0u)
        mtp_sl_stage1_exits++;
      else
        mtp_sl_stage2_runs++;
    }
    smp_barrier_reset(sense);
    uint32_t s2_mask = mtp_mr_lm_stage2_mask;
    if (s2_mask != 0u) {
      mtp_mr_scan_p1_range(tid, base, p1_type, p1_row_bytes, packed_n, stage1_n,
                           p1_rows - stage1_n, batch_n, s2_mask, ignore_eos,
                           local_best_id, local_best_val, local_second_val,
                           local_found);
      for (unsigned b = 0u; b < batch_n; b++) {
        if (!((s2_mask >> b) & 1u))
          continue;
        mtp_mr_lm_best_id[tid][b] = local_best_id[b];
        mtp_mr_lm_best_val[tid][b] = local_best_val[b];
        mtp_mr_lm_second_val[tid][b] = local_second_val[b];
        mtp_mr_lm_found[tid][b] = local_found[b];
      }
    }
  }
}

typedef struct {
  unsigned batch_n;
  int use_f32_h;
  unsigned req_idx[AIAH_MAX_CONCURRENT_REQS];
  unsigned slot_idx[AIAH_MAX_CONCURRENT_REQS];
  unsigned pos[AIAH_MAX_CONCURRENT_REQS];
  unsigned tok[AIAH_MAX_CONCURRENT_REQS];
} MtpMrStepCtx;

static MtpMrStepCtx mtp_mr_step_ctx;

__attribute__((noinline)) static void
mtp_full_attn_batch_multireq_worker(unsigned tid, unsigned batch_n) {
  unsigned nw = ap_workers + 1u;
  size_t live_head_stride = (size_t)mtp_active_context * MTP_HEAD_DIM;
  size_t priv_head_stride = (size_t)MTP_MR_PRIV_KV_SLOTS * MTP_HEAD_DIM;
  const float *qn = tensor_f32(mtp_q_norm);
  const float *kn = tensor_f32(mtp_k_norm);

  for (unsigned kvh = tid; kvh < MTP_KV_HEADS; kvh += nw) {
    unsigned h0 = kvh * 4u;
    const uint16_t *k_shared_base = mtp_kv_k + (size_t)kvh * live_head_stride;
    const uint16_t *v_shared_base = mtp_kv_v + (size_t)kvh * live_head_stride;

    for (unsigned b = 0u; b < batch_n; b++) {
      unsigned s = mtp_mr_step_ctx.slot_idx[b];
      unsigned pos = mtp_mr_step_ctx.pos[b];
      unsigned kv_start = mtp_mr_slot_kv_start[s];
      unsigned priv_base = mtp_mr_slot_priv_base[s];
      if (kv_start > pos)
        kv_start = pos;
      unsigned priv_idx = pos - priv_base;
      uint16_t *k_priv_head = mtp_mr_kv_k[s] + (size_t)kvh * priv_head_stride;
      uint16_t *v_priv_head = mtp_mr_kv_v[s] + (size_t)kvh * priv_head_stride;

      float *kh_p = qwen_scratch_c.full.k[b] + kvh * MTP_HEAD_DIM;
      rms_norm(kh_p, kh_p, kn, MTP_HEAD_DIM, QWEN_RMS_EPS);
      apply_partial_rope_heads(kh_p, 1u, rope_cos_batch[b], rope_sin_batch[b]);
      store_kv_f16(k_priv_head + (size_t)priv_idx * MTP_HEAD_DIM, kh_p,
                   MTP_HEAD_DIM);
      store_kv_f16(v_priv_head + (size_t)priv_idx * MTP_HEAD_DIM,
                   qwen_scratch_c.full.v[b] + kvh * MTP_HEAD_DIM, MTP_HEAD_DIM);

      for (unsigned g = 0u; g < 4u; g++) {
        unsigned h = h0 + g;
        const float *src_q =
            qwen_scratch_a.q_full[b] + h * (MTP_HEAD_DIM * 2u);
        float *dst_q = qwen_scratch_b.full.q[b] + h * MTP_HEAD_DIM;
        rms_norm(dst_q, src_q, qn, MTP_HEAD_DIM, QWEN_RMS_EPS);
      }
      apply_partial_rope_heads(qwen_scratch_b.full.q[b] + h0 * MTP_HEAD_DIM, 4u,
                               rope_cos_batch[b], rope_sin_batch[b]);

      unsigned prefix_len =
          (priv_base > kv_start) ? (priv_base - kv_start) : 0u;
      unsigned suffix_len = (pos + 1u) - (kv_start + prefix_len);
      unsigned len = prefix_len + suffix_len;
      const uint16_t *k_sh = k_shared_base + (size_t)kv_start * MTP_HEAD_DIM;
      const uint16_t *v_sh = v_shared_base + (size_t)kv_start * MTP_HEAD_DIM;

      float *sc0 = mtp_attn_scores + (size_t)(h0 + 0u) * mtp_active_context;
      float *sc1 = mtp_attn_scores + (size_t)(h0 + 1u) * mtp_active_context;
      float *sc2 = mtp_attn_scores + (size_t)(h0 + 2u) * mtp_active_context;
      float *sc3 = mtp_attn_scores + (size_t)(h0 + 3u) * mtp_active_context;
      const float *g0 =
          qwen_scratch_a.q_full[b] + (h0 + 0u) * (MTP_HEAD_DIM * 2u) +
          MTP_HEAD_DIM;
      const float *g1 =
          qwen_scratch_a.q_full[b] + (h0 + 1u) * (MTP_HEAD_DIM * 2u) +
          MTP_HEAD_DIM;
      const float *g2 =
          qwen_scratch_a.q_full[b] + (h0 + 2u) * (MTP_HEAD_DIM * 2u) +
          MTP_HEAD_DIM;
      const float *g3 =
          qwen_scratch_a.q_full[b] + (h0 + 3u) * (MTP_HEAD_DIM * 2u) +
          MTP_HEAD_DIM;
      float *o0 = qwen_scratch_c.full.attended[b] + (h0 + 0u) * MTP_HEAD_DIM;
      float *o1 = qwen_scratch_c.full.attended[b] + (h0 + 1u) * MTP_HEAD_DIM;
      float *o2 = qwen_scratch_c.full.attended[b] + (h0 + 2u) * MTP_HEAD_DIM;
      float *o3 = qwen_scratch_c.full.attended[b] + (h0 + 3u) * MTP_HEAD_DIM;

#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * MTP_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * MTP_HEAD_DIM;
        const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * MTP_HEAD_DIM;
        const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * MTP_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        for (unsigned t = 0u; t < prefix_len; t++) {
          float d0, d1, d2, d3;
          dot4_f32_f16_avx512(q0, q1, q2, q3, k_sh + (size_t)t * MTP_HEAD_DIM,
                              &d0, &d1, &d2, &d3);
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
                              k_priv_head + (size_t)u * MTP_HEAD_DIM, &d0, &d1,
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
          accum4_v_gated_f16_avx512(o0, o1, o2, o3, v_priv_head, sc0, sc1, sc2,
                                    sc3, inv0, inv1, inv2, inv3, g0, g1, g2, g3,
                                    len);
        } else {
          accum4_v_gated_split_f16_avx512(o0, o1, o2, o3, v_sh, v_priv_head,
                                          prefix_len, sc0, sc1, sc2, sc3, inv0,
                                          inv1, inv2, inv3, g0, g1, g2, g3,
                                          len);
        }
        for (unsigned g = 0u; g < 4u; g++) {
          unsigned h = h0 + g;
          prepare_q8_k_batch_block_alt(
              qwen_scratch_c.full.attended[b] + h * MTP_HEAD_DIM, h, b);
        }
        continue;
      }
      if (use_avx2 && use_fma && use_f16c) {
        const float *q0 = qwen_scratch_b.full.q[b] + (h0 + 0u) * MTP_HEAD_DIM;
        const float *q1 = qwen_scratch_b.full.q[b] + (h0 + 1u) * MTP_HEAD_DIM;
        const float *q2 = qwen_scratch_b.full.q[b] + (h0 + 2u) * MTP_HEAD_DIM;
        const float *q3 = qwen_scratch_b.full.q[b] + (h0 + 3u) * MTP_HEAD_DIM;
        float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        for (unsigned t = 0u; t < prefix_len; t++) {
          float d0, d1, d2, d3;
          dot4_f32_f16_avx2(q0, q1, q2, q3, k_sh + (size_t)t * MTP_HEAD_DIM,
                            &d0, &d1, &d2, &d3);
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
                            k_priv_head + (size_t)u * MTP_HEAD_DIM, &d0, &d1,
                            &d2, &d3);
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
          accum4_v_gated_f16_avx2(o0, o1, o2, o3, v_priv_head, sc0, sc1, sc2,
                                  sc3, inv0, inv1, inv2, inv3, g0, g1, g2, g3,
                                  len);
        } else {
          accum4_v_gated_split_f16_avx2(o0, o1, o2, o3, v_sh, v_priv_head,
                                        prefix_len, sc0, sc1, sc2, sc3, inv0,
                                        inv1, inv2, inv3, g0, g1, g2, g3, len);
        }
        for (unsigned g = 0u; g < 4u; g++) {
          unsigned h = h0 + g;
          prepare_q8_k_batch_block_alt(
              qwen_scratch_c.full.attended[b] + h * MTP_HEAD_DIM, h, b);
        }
        continue;
      }
#endif
      (void)sc0; (void)sc1; (void)sc2; (void)sc3;
      (void)g0; (void)g1; (void)g2; (void)g3;
      (void)o0; (void)o1; (void)o2; (void)o3;
      for (unsigned g = 0u; g < 4u; g++) {
        unsigned h = h0 + g;
        float *sc = mtp_attn_scores + (size_t)h * mtp_active_context;
        const float *qh = qwen_scratch_b.full.q[b] + h * MTP_HEAD_DIM;
        float max_s = -1e30f;
        for (unsigned t = 0u; t < len; t++) {
          const uint16_t *kt =
              t < prefix_len
                  ? (k_sh + (size_t)t * MTP_HEAD_DIM)
                  : (k_priv_head + (size_t)(t - prefix_len) * MTP_HEAD_DIM);
          float dot = 0.0f;
          for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
            dot += qh[d] * half_value[kt[d]];
          float s_val = dot * QWEN_ATTN_SCALE;
          sc[t] = s_val;
          if (s_val > max_s)
            max_s = s_val;
        }
        float sum_exp = 0.0f;
        for (unsigned t = 0u; t < len; t++) {
          float w = exponential(sc[t] - max_s);
          sc[t] = w;
          sum_exp += w;
        }
        float inv_sum = 1.0f / sum_exp;
        float *out_h = qwen_scratch_c.full.attended[b] + h * MTP_HEAD_DIM;
        for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
          out_h[d] = 0.0f;
        for (unsigned t = 0u; t < len; t++) {
          float w = sc[t] * inv_sum;
          const uint16_t *vt =
              t < prefix_len
                  ? (v_sh + (size_t)t * MTP_HEAD_DIM)
                  : (v_priv_head + (size_t)(t - prefix_len) * MTP_HEAD_DIM);
          for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
            out_h[d] += w * half_value[vt[d]];
        }
        const float *gh =
            qwen_scratch_a.q_full[b] + h * (MTP_HEAD_DIM * 2u) + MTP_HEAD_DIM;
        for (unsigned d = 0u; d < MTP_HEAD_DIM; d++)
          out_h[d] *= sigmoid_f(gh[d]);
        prepare_q8_k_batch_block_alt(out_h, h, b);
      }
    }
  }
}

static int mtp_mr_u8_attn;
static int mtp_mr_u8_ffn;
static int mtp_mr_u8_sl;

static void mtp_mr_step_batch_body(unsigned tid, unsigned nw, unsigned *sense,
                                   unsigned batch_n, int use_f32_h,
                                   float *tmp) {
  const float *emb_norm_w = tensor_f32(mtp_pre_fc_norm_emb);
  const float *hid_norm_w = tensor_f32(mtp_pre_fc_norm_hid);

  for (unsigned b = tid; b < batch_n; b += nw) {
    unsigned tok = mtp_mr_step_ctx.tok[b];
    unsigned pos = mtp_mr_step_ctx.pos[b];
    unsigned r = mtp_mr_step_ctx.req_idx[b];
    unsigned s = mtp_mr_step_ctx.slot_idx[b];

    mtp_dequant_emb_row(tok, tmp);
    rms_norm(tmp, tmp, emb_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
      prepare_q8_k_batch_block(tmp + bi * 256u, bi, b);

    if (use_f32_h) {
      rms_norm(tmp, mtp_mr_h_state[r], hid_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    } else {
      mtp_load_f16_to_f32(tmp, mtp_mr_target_h_ptr(s, pos), MTP_HIDDEN);
      rms_norm(tmp, tmp, hid_norm_w, MTP_HIDDEN, QWEN_RMS_EPS);
    }
    for (unsigned bi = 0u; bi < MTP_HIDDEN / 256u; bi++)
      prepare_q8_k_batch_block(tmp + bi * 256u, (MTP_HIDDEN / 256u) + bi, b);

    for (unsigned d = 0u; d < MTP_ROPE_HALF; d++) {
      sincos_f((double)pos * (double)rope_inv_freq[d], &rope_sin_batch[b][d],
               &rope_cos_batch[b][d]);
    }
  }
  smp_barrier_reset(sense);

  // 1. Batched fc across all active slots (1 weight read).
  matvec_batch_worker_direct(tid, mtp_fc, &x_batch[0][0], MTP_HIDDEN, batch_n);
  smp_barrier_reset(sense);

  // 2. input_ln + fused Q/K/V projection (1 weight read).
  const float *in_ln = tensor_f32(mtp_input_ln);
  for (unsigned b = tid; b < batch_n; b += nw) {
    rms_norm(normed_batch[b], x_batch[b], in_ln, MTP_HIDDEN, QWEN_RMS_EPS);
    prepare_q8_k_batch_slot(normed_batch[b], b, MTP_HIDDEN);
  }
  if (tid == 0u) {
    mv_batch_n = batch_n;
    mv_multi_t[0] = mtp_q_proj;
    mv_multi_t[1] = mtp_k_proj;
    mv_multi_t[2] = mtp_v_proj;
    mv_multi_out[0] = &qwen_scratch_a.q_full[0][0];
    mv_multi_out[1] = &qwen_scratch_c.full.k[0][0];
    mv_multi_out[2] = &qwen_scratch_c.full.v[0][0];
    mv_multi_strides[0] = QWEN_Q_FULL_STRIDE;
    mv_multi_strides[1] = MTP_KV_DIM;
    mv_multi_strides[2] = MTP_KV_DIM;
    mv_multi_offsets[0] = 0u;
    mv_multi_offsets[1] = mtp_q_proj.rows;
    mv_multi_offsets[2] = mtp_q_proj.rows + mtp_k_proj.rows;
    mv_multi_offsets[3] = mtp_q_proj.rows + mtp_k_proj.rows + mtp_v_proj.rows;
    mv_multi_count = 3u;
  }
  smp_barrier_reset(sense);

  matvec_batch_multi_worker(tid);
  smp_barrier_reset(sense);

  // 3. Per-slot split shared/private KV full attention + alt Q8_K prep.
  mtp_full_attn_batch_multireq_worker(tid, batch_n);
  smp_barrier_reset_swap_q8k_batch(sense);

  // 4. o_proj (1 weight read).
  matvec_batch_worker_direct(tid, mtp_o_proj, &tmp_batch[0][0], MTP_HIDDEN,
                             batch_n);
  smp_barrier_reset(sense);

  // Per-phase u8 activation toggle for mixed-quant MTP (e.g. --q4k-ffn):
  // keeps quant_batch_u8_act=1 on Q6_K fc/attn AND Q6_K shortlist (Graveyard #185)
  // while switching to signed i8 activations only across Q4_K FFN (zero barriers on uniform Q6_K).
  if (mtp_mr_u8_ffn != mtp_mr_u8_attn) {
    if (tid == 0u)
      quant_batch_u8_act = mtp_mr_u8_ffn;
    smp_barrier_reset(sense);
  }

  // 5. post_attn_ln + SwiGLU gate/up (1 weight read).
  const float *pn = tensor_f32(mtp_post_attn_ln);
  for (unsigned b = tid; b < batch_n; b += nw) {
    add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], pn, MTP_HIDDEN,
                 QWEN_RMS_EPS);
    prepare_q8_k_batch_slot(normed_batch[b], b, MTP_HIDDEN);
  }
  smp_barrier_reset(sense);

  matvec_batch_swiglu_worker_direct(tid, mtp_gate_proj, mtp_up_proj,
                                    &qwen_scratch_a.ffn_gate[0][0], MTP_FFN,
                                    batch_n, 1);
  smp_barrier_reset_swap_q8k_batch(sense);

  // 6. down_proj (1 weight read).
  matvec_batch_worker_direct(tid, mtp_down_proj, &tmp_batch[0][0], MTP_HIDDEN,
                             batch_n);
  smp_barrier_reset(sense);

  if (mtp_mr_u8_sl != mtp_mr_u8_ffn) {
    if (tid == 0u)
      quant_batch_u8_act = mtp_mr_u8_sl;
    smp_barrier_reset(sense);
  }

  // 7. final_norm + save per-slot autoregressive h_state + batched shortlist.
  const float *fn = tensor_f32(mtp_final_norm);
  for (unsigned b = tid; b < batch_n; b += nw) {
    unsigned r = mtp_mr_step_ctx.req_idx[b];
    add_rms_norm(x_batch[b], tmp_batch[b], normed_batch[b], fn, MTP_HIDDEN,
                 QWEN_RMS_EPS);
    copy_bytes_single(mtp_mr_h_state[r], normed_batch[b],
                      MTP_HIDDEN * sizeof(float));
    prepare_q8_k_batch_slot(normed_batch[b], b, MTP_HIDDEN);
  }
  smp_barrier_reset(sense);

  mtp_lm_head_shortlist_batch_worker(tid, batch_n, sense);
}

typedef struct {
  uint32_t n_reqs;
  uint32_t max_steps;
  uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
  uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS];
  uint32_t cur_tokens[AIAH_MAX_CONCURRENT_REQS];
  unsigned max_k_req[AIAH_MAX_CONCURRENT_REQS];
  uint32_t per_slot_drafts[AIAH_MAX_CONCURRENT_REQS]
                          [AIAH_MULTIREQ_MAX_SPEC_PER_REQ];
  uint32_t per_slot_k[AIAH_MAX_CONCURRENT_REQS];
} MtpMrEpochCtx;

static MtpMrEpochCtx mtp_mr_epoch_ctx;

// Single-epoch 4-vCPU SMP worker collapsing Phase B (batched target-backed KV
// catch-up) + Phase C (all k = 1..7 batched autoregressive MTP steps) into ONE
// run_parallel_tid dispatch (mirroring mtp_draft_epoch_worker).
static void mtp_mr_draft_epoch_worker(unsigned tid) {
  unsigned nw = ap_workers + 1u;
  unsigned sense = 0u;
  float tmp[MTP_HIDDEN] __attribute__((aligned(64)));
  uint32_t n_reqs = mtp_mr_epoch_ctx.n_reqs;
  unsigned max_steps = mtp_mr_epoch_ctx.max_steps;

  // Phase B: batched target-backed KV catch-up across all active slots up to
  // base_positions[r] - 2 inside this same SMP epoch.
  for (;;) {
    if (tid == 0u) {
      unsigned n_items = 0u;
      for (uint32_t r = 0u; r < n_reqs && n_items < AIAH_PREFILL_BATCH; r++) {
        if (mtp_mr_epoch_ctx.max_k_req[r] == 0u)
          continue;
        unsigned s = mtp_mr_epoch_ctx.slot_ids[r] - 1u;
        unsigned target_kv_pos = mtp_mr_epoch_ctx.base_positions[r] - 1u;
        unsigned shared_len = mtp_mr_slot_shared_len[s];
        while (mtp_mr_slot_pos[s] < target_kv_pos &&
               n_items < AIAH_PREFILL_BATCH) {
          unsigned p = mtp_mr_slot_pos[s];
          unsigned next_p = p + 1u;
          int h_ok = (p < shared_len)
                         ? (p < mtp_active_context)
                         : ((p - shared_len) < MTP_RAM_CACHE_MAX_TOKENS);
          uint32_t ntok = MTP_VOCAB;
          if (h_ok) {
            if (next_p < shared_len && next_p < mtp_mr_shared_tok_len &&
                next_p < MTP_RAM_CACHE_MAX_TOKENS) {
              ntok = mtp_mr_shared_tok[next_p];
            } else if (next_p >= shared_len &&
                       (next_p - shared_len) < mtp_mr_slot_tok_len[s] &&
                       (next_p - shared_len) < MTP_RAM_CACHE_MAX_TOKENS) {
              ntok = mtp_mr_slot_tok[s][next_p - shared_len];
            }
          }
          if (ntok >= MTP_VOCAB) {
            unsigned dst_i = 0u;
            for (unsigned src_i = 0u; src_i < n_items; src_i++) {
              if (mtp_mr_kv_items[src_i].slot_idx != (uint8_t)s)
                mtp_mr_kv_items[dst_i++] = mtp_mr_kv_items[src_i];
            }
            n_items = dst_i;
            mtp_mr_slot_kv_start[s] = target_kv_pos;
            mtp_mr_slot_priv_base[s] = target_kv_pos;
            mtp_mr_slot_pos[s] = target_kv_pos;
            break;
          }
          mtp_mr_kv_items[n_items].slot_idx = (uint8_t)s;
          mtp_mr_kv_items[n_items].pos = p;
          mtp_mr_kv_items[n_items].next_tok = ntok;
          n_items++;
          mtp_mr_slot_pos[s] = p + 1u;
        }
      }
      mtp_mr_kv_count = n_items;
    }
    smp_barrier_reset(&sense);
    unsigned kv_n = mtp_mr_kv_count;
    if (kv_n == 0u)
      break;
    mtp_mr_kv_fill_body(tid, nw, &sense, kv_n, tmp);
    smp_barrier_reset(&sense);
  }

  // Phase C: batched autoregressive MTP steps d = 0 .. max_steps - 1 inside
  // the same SMP epoch (zero extra run_parallel_tid dispatches).
  float per_slot_conf[AIAH_MAX_CONCURRENT_REQS];
  int per_slot_active[AIAH_MAX_CONCURRENT_REQS];
  uint32_t per_slot_tok[AIAH_MAX_CONCURRENT_REQS];
  if (tid == 0u) {
    unsigned batch_n = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      per_slot_conf[r] = 1.0f;
      per_slot_active[r] = (mtp_mr_epoch_ctx.max_k_req[r] > 0u) ? 1 : 0;
      per_slot_tok[r] = mtp_mr_epoch_ctx.cur_tokens[r];
      mtp_mr_epoch_ctx.per_slot_k[r] = 0u;
      if (per_slot_active[r]) {
        mtp_mr_step_ctx.req_idx[batch_n] = r;
        mtp_mr_step_ctx.slot_idx[batch_n] = mtp_mr_epoch_ctx.slot_ids[r] - 1u;
        mtp_mr_step_ctx.pos[batch_n] = mtp_mr_epoch_ctx.base_positions[r] - 1u;
        mtp_mr_step_ctx.tok[batch_n] = per_slot_tok[r];
        batch_n++;
      }
    }
    mtp_mr_step_ctx.batch_n = batch_n;
    mtp_mr_step_ctx.use_f32_h = 0;
  }
  smp_barrier_reset(&sense);

  for (unsigned d = 0u; d < max_steps; d++) {
    unsigned batch_n = mtp_mr_step_ctx.batch_n;
    if (batch_n == 0u)
      break;
    mtp_mr_step_batch_body(tid, nw, &sense, batch_n, (d > 0u) ? 1 : 0, tmp);
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      // Step d == 0 wrote exact target-backed KV at base_positions[r] - 1;
      // advance committed mtp_mr_slot_pos[s] to base_positions[r]. Temporary
      // steps d >= 1 never advance mtp_mr_slot_pos[s] (0.000 ms rollback!).
      if (d == 0u) {
        for (unsigned b = 0u; b < batch_n; b++) {
          unsigned r = mtp_mr_step_ctx.req_idx[b];
          unsigned s = mtp_mr_step_ctx.slot_idx[b];
          mtp_mr_slot_pos[s] = mtp_mr_epoch_ctx.base_positions[r];
        }
      }
      for (unsigned b = 0u; b < batch_n; b++) {
        unsigned r = mtp_mr_step_ctx.req_idx[b];
        unsigned best_id = 0u;
        float best_val = -1e30f;
        float second_val = -1e30f;
        unsigned found = 0u;
        for (unsigned t = 0u; t < nw; t++) {
          unsigned tf = mtp_mr_lm_found[t][b];
          if (!tf)
            continue;
          mtp_mr_top2_update(&best_id, &best_val, &second_val, &found,
                             mtp_mr_lm_best_id[t][b], mtp_mr_lm_best_val[t][b]);
          if (tf >= 2u) {
            float sv = mtp_mr_lm_second_val[t][b];
            if (found == 1u || sv > second_val) {
              second_val = sv;
              found = 2u;
            }
          }
        }
        if (!found || best_id >= MTP_VOCAB) {
          per_slot_active[r] = 0;
          continue;
        }
        float margin_d =
            (found >= 2u)
                ? (best_val > second_val ? (best_val - second_val) : 0.0f)
                : 10.0f;
        mtp_mr_epoch_ctx.per_slot_drafts[r][mtp_mr_epoch_ctx.per_slot_k[r]++] =
            best_id;
        per_slot_tok[r] = best_id;

        if (model_end_of_generation(best_id) ||
            (mtp_end_think_token > 0u && best_id == mtp_end_think_token) ||
            mtp_mr_epoch_ctx.per_slot_k[r] >= mtp_mr_epoch_ctx.max_k_req[r]) {
          per_slot_active[r] = 0;
        } else {
          if (d == 0u)
            per_slot_conf[r] = sigmoid_f(margin_d);
          else
            per_slot_conf[r] *= 0.94f * sigmoid_f(margin_d);
          if (!(margin_d >= 0.65f && per_slot_conf[r] >= 0.24f))
            per_slot_active[r] = 0;
        }
      }

      if (d + 1u < max_steps) {
        unsigned next_batch_n = 0u;
        for (uint32_t r = 0u; r < n_reqs; r++) {
          if (!per_slot_active[r] || (d + 1u) >= mtp_mr_epoch_ctx.max_k_req[r])
            continue;
          mtp_mr_step_ctx.req_idx[next_batch_n] = r;
          mtp_mr_step_ctx.slot_idx[next_batch_n] =
              mtp_mr_epoch_ctx.slot_ids[r] - 1u;
          mtp_mr_step_ctx.pos[next_batch_n] =
              (mtp_mr_epoch_ctx.base_positions[r] - 1u) + (d + 1u);
          mtp_mr_step_ctx.tok[next_batch_n] = per_slot_tok[r];
          next_batch_n++;
        }
        mtp_mr_step_ctx.batch_n = next_batch_n;
        mtp_mr_step_ctx.use_f32_h = 1;
        if (mtp_mr_u8_sl != mtp_mr_u8_attn)
          quant_batch_u8_act = mtp_mr_u8_attn;
      }
    }
    if (d + 1u < max_steps)
      smp_barrier_reset(&sense);
  }
}

static unsigned mtp_draft_batch_multireq(
    uint32_t n_reqs, uint32_t shared_prefix_len, const uint32_t *slot_ids,
    const uint32_t *base_positions, const uint32_t *cur_tokens,
    const uint32_t *max_draft_counts, int ignore_eos,
    uint32_t *draft_counts_out, uint32_t *drafts_out) {
  if (!draft_counts_out || !drafts_out || n_reqs == 0u ||
      n_reqs > AIAH_MAX_CONCURRENT_REQS)
    return 0u;
  for (uint32_t r = 0u; r < n_reqs; r++)
    draft_counts_out[r] = 0u;
  if (!mtp_enabled || !mtp_mr_ready || !slot_ids || !base_positions ||
      !cur_tokens || !max_draft_counts)
    return 0u;

  unsigned max_k_req[AIAH_MAX_CONCURRENT_REQS];
  unsigned max_steps = 0u;
  for (uint32_t r = 0u; r < n_reqs; r++) {
    uint32_t sid = slot_ids[r];
    uint32_t bp = base_positions[r];
    unsigned mk = max_draft_counts[r];
    if (sid == 0u || sid > AIAH_MAX_CONCURRENT_REQS || bp == 0u ||
        bp < shared_prefix_len || bp + 1u >= mtp_active_context ||
        cur_tokens[r] >= MTP_VOCAB) {
      max_k_req[r] = 0u;
      continue;
    }
    unsigned s = sid - 1u;
    if (mtp_mr_slot_shared_len[s] != shared_prefix_len) {
      max_k_req[r] = 0u;
      continue;
    }
    // Verify target hidden state at bp - 1 is within captured FP16 buffer bounds
    // and cap draft horizon so target verification stays within RAM cache slots.
    unsigned h_pos = bp - 1u;
    if (h_pos < shared_prefix_len) {
      if (h_pos >= mtp_active_context) {
        max_k_req[r] = 0u;
        continue;
      }
    } else if (h_pos - shared_prefix_len >= MTP_RAM_CACHE_MAX_TOKENS) {
      max_k_req[r] = 0u;
      continue;
    }
    unsigned rel_bp = bp - shared_prefix_len;
    if (rel_bp + 1u >= MTP_RAM_CACHE_MAX_TOKENS) {
      max_k_req[r] = 0u;
      continue;
    }
    if (mk > AIAH_MULTIREQ_MAX_SPEC_PER_REQ - 1u)
      mk = AIAH_MULTIREQ_MAX_SPEC_PER_REQ - 1u;
    unsigned fit_ctx = mtp_active_context - 1u - bp;
    if (mk > fit_ctx)
      mk = fit_ctx;
    unsigned fit_ram = MTP_RAM_CACHE_MAX_TOKENS - 1u - rel_bp;
    if (mk > fit_ram)
      mk = fit_ram;
    unsigned priv_base = mtp_mr_slot_priv_base[s];
    if (h_pos < priv_base || (h_pos - priv_base) >= MTP_MR_PRIV_KV_SLOTS) {
      max_k_req[r] = 0u;
      continue;
    }
    unsigned fit_priv = MTP_MR_PRIV_KV_SLOTS - (h_pos - priv_base);
    if (mk > fit_priv)
      mk = fit_priv;
    max_k_req[r] = mk;
    if (mk > max_steps)
      max_steps = mk;
    if (mk > 0u)
      mtp_dyn_add_token(cur_tokens[r]);
  }
  if (max_steps == 0u)
    return 0u;

  // Phase A: lazily fill shared prefix MTP KV [0 .. shared_prefix_len - 2] ONCE.
  if (shared_prefix_len > 1u && shared_prefix_len <= mtp_mr_shared_tok_len &&
      shared_prefix_len <= MTP_RAM_CACHE_MAX_TOKENS &&
      shared_prefix_len <= mtp_active_context &&
      mtp_mr_shared_kv_filled < shared_prefix_len - 1u) {
    mtp_kv_start = 0u;
    mtp_pos = mtp_mr_shared_kv_filled;
    mtp_kv_fill_only(mtp_mr_shared_tok, shared_prefix_len - 1u);
    mtp_mr_shared_kv_filled = shared_prefix_len - 1u;
  }

  const uint8_t *saved_wb = weights_base;
  int saved_u8 = quant_batch_u8_act;
  mtp_qwen_emb_base = saved_wb + qwen_embeddings.offset;
  weights_base = mtp_weights_base;
  int u8_hw = (use_avx512_vnni || (use_avx2 && use_fma && use_f16c)) ? 1 : 0;
  mtp_mr_u8_attn =
      (u8_hw && mtp_fc.type == GGML_TYPE_Q6_K &&
       mtp_q_proj.type == GGML_TYPE_Q6_K && mtp_k_proj.type == GGML_TYPE_Q6_K &&
       mtp_v_proj.type == GGML_TYPE_Q6_K && mtp_o_proj.type == GGML_TYPE_Q6_K)
          ? 1
          : 0;
  mtp_mr_u8_ffn =
      (u8_hw && mtp_gate_proj.type == GGML_TYPE_Q6_K &&
       mtp_up_proj.type == GGML_TYPE_Q6_K &&
       mtp_down_proj.type == GGML_TYPE_Q6_K)
          ? 1
          : 0;
  mtp_mr_u8_sl =
      (u8_hw && mtp_sl_type() == GGML_TYPE_Q6_K &&
       mtp_embd_type == GGML_TYPE_Q6_K)
          ? 1
          : 0;
  quant_batch_u8_act = mtp_mr_u8_attn;
  mtp_lm_ignore_eos = ignore_eos;

  mtp_mr_epoch_ctx.n_reqs = n_reqs;
  mtp_mr_epoch_ctx.max_steps = max_steps;
  for (uint32_t r = 0u; r < n_reqs; r++) {
    mtp_mr_epoch_ctx.slot_ids[r] = slot_ids[r];
    mtp_mr_epoch_ctx.base_positions[r] = base_positions[r];
    mtp_mr_epoch_ctx.cur_tokens[r] = cur_tokens[r];
    mtp_mr_epoch_ctx.max_k_req[r] = max_k_req[r];
    mtp_mr_epoch_ctx.per_slot_k[r] = 0u;
    if (max_k_req[r] == 0u)
      continue;
    unsigned s = slot_ids[r] - 1u;
    unsigned target_kv_pos = base_positions[r] - 1u;
    if (mtp_mr_slot_pos[s] > target_kv_pos)
      mtp_mr_slot_pos[s] = target_kv_pos;
    if (mtp_mr_slot_pos[s] < mtp_mr_slot_priv_base[s])
      mtp_mr_slot_pos[s] = mtp_mr_slot_priv_base[s];
  }

  // Single-epoch 4-vCPU SMP dispatch covering Phase B catch-up + all Phase C
  // autoregressive draft steps (d = 0..max_steps-1).
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(mtp_mr_draft_epoch_worker);

  quant_batch_u8_act = saved_u8;
  weights_base = saved_wb;

  unsigned total_drafted = 0u;
  for (uint32_t r = 0u; r < n_reqs; r++) {
    uint32_t k = mtp_mr_epoch_ctx.per_slot_k[r];
    if (total_drafted + k > AIAH_MULTIREQ_MAX_SPEC_TOTAL)
      k = AIAH_MULTIREQ_MAX_SPEC_TOTAL - total_drafted;
    draft_counts_out[r] = k;
    for (uint32_t j = 0u; j < k; j++)
      drafts_out[total_drafted + j] = mtp_mr_epoch_ctx.per_slot_drafts[r][j];
    total_drafted += k;
  }
  return total_drafted;
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
#endif
