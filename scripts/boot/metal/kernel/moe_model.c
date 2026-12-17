#ifndef AIAH_METAL_KERNEL_MOE_MODEL_C
#define AIAH_METAL_KERNEL_MOE_MODEL_C

#include "quant.h"
#include "batch_slots.h"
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

// Per-vCPU L1d/L2-private expert FFN scratch buffers (zero large stack arrays
// on AP stacks; 64-byte aligned, zero false sharing).
//   - m == 1: uses slot [tid][0] via 32-row L1d strips (0 full g/u buffers).
//   - 2 <= m <= 8: uses slots [tid][0..m-1] in expert-parallel work-stealing.
static int8_t moe_exp_q8_tid[MAX_WORKERS][8][MOE_MAX_FFN]
    __attribute__((aligned(64)));
static Q8_0_4x8Blk moe_exp_q8_4x8_tid[MAX_WORKERS][8][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));
static float moe_exp_q8_scale_tid[MAX_WORKERS][8][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));
static int32_t moe_exp_q8_xsum_tid[MAX_WORKERS][8][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));

// Cooperative m > 8 expert down-projection quantized activation buffers
// (disjoint from act_q8_0_* so Gate+Up+SwiGLU+Q8_0_4x8 fuse into 1 barrier!).
static int8_t moe_down_q8[MOE_MAX_BATCH_MODEL][MOE_MAX_FFN]
    __attribute__((aligned(64)));
static Q8_0_4x8Blk moe_down_q8_4x8[MOE_MAX_BATCH_MODEL][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));
static float moe_down_q8_scale[MOE_MAX_BATCH_MODEL][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));
static int32_t moe_down_q8_xsum[MOE_MAX_BATCH_MODEL][MOE_MAX_FFN / 32u]
    __attribute__((aligned(64)));

static float vocab_logits[MOE_MAX_VOCAB] __attribute__((aligned(64)));

// FP16 KV cache pointers inside CACHE_STORAGE_BASE (64 MiB .. 2 GiB low RAM).
static uint16_t *moe_kv_k[MOE_MAX_LAYERS];
static uint16_t *moe_kv_v[MOE_MAX_LAYERS];
static float *moe_scores;
static unsigned moe_active_context;

// 4-way continuous batching private RAM slots (1..AIAH_MAX_CONCURRENT_REQS)
// sharing Slot 0's prefix KV [0 .. shared_prefix_len - 1] with zero copy.
#define MOE_RAM_CACHE_MAX_TOKENS 1024u
static uint16_t *moe_slot_kv_k[AIAH_MAX_CONCURRENT_REQS][MOE_MAX_LAYERS];
static uint16_t *moe_slot_kv_v[AIAH_MAX_CONCURRENT_REQS][MOE_MAX_LAYERS];
static unsigned moe_slot_max_tokens;
static int moe_ram_cache_ready;
static MultiReqSpecPlan moe_mrs_last_plan;

// Zero-weight Top-2 Self-Speculative Decoding shortlist state (~21 KiB .bss).
// Scores contiguous ASCII/common base rows [0 .. MOE_DRAFT_SHORTLIST_BASE - 1]
// plus up to MOE_DRAFT_DYN_CAP prompt/emitted/EOS token IDs directly in-place
// on moe_output / moe_embeddings with zero extra model weights (0 MB download).
enum {
  MOE_DRAFT_TOP_K = 2u,
  MOE_DRAFT_SHORTLIST_BASE = 8192u,
  MOE_DRAFT_DYN_CAP = 512u,
  MOE_DRAFT_BITMAP_BYTES = (MOE_MAX_VOCAB + 7u) / 8u,
  MOE_SELF_SPEC_MAX_K = 4u,
};

static uint32_t moe_draft_dyn_ids[MOE_DRAFT_DYN_CAP];
static uint8_t moe_draft_dyn_bitmap[MOE_DRAFT_BITMAP_BYTES];
static unsigned moe_draft_dyn_count;
static unsigned moe_draft_dyn_evict_idx;
static unsigned moe_draft_tid_best_id[MAX_WORKERS + 1u];
static float moe_draft_tid_best_val[MAX_WORKERS + 1u];
static float moe_draft_tid_second_val[MAX_WORKERS + 1u];
static unsigned moe_draft_tid_found[MAX_WORKERS + 1u];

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

static inline __attribute__((unused)) void
moe_draft_dyn_add_token(uint32_t tok) {
  if (tok < MOE_DRAFT_SHORTLIST_BASE || tok >= moe_n_vocab ||
      tok >= MOE_MAX_VOCAB)
    return;
  uint32_t byte_i = tok >> 3;
  uint8_t bit = (uint8_t)(1u << (tok & 7u));
  if (moe_draft_dyn_bitmap[byte_i] & bit)
    return;
  unsigned slot;
  if (moe_draft_dyn_count < MOE_DRAFT_DYN_CAP) {
    slot = moe_draft_dyn_count++;
  } else {
    if (moe_draft_dyn_evict_idx >= MOE_DRAFT_DYN_CAP)
      moe_draft_dyn_evict_idx = 0u;
    slot = moe_draft_dyn_evict_idx++;
    if (moe_draft_dyn_evict_idx >= MOE_DRAFT_DYN_CAP)
      moe_draft_dyn_evict_idx = 0u;
    uint32_t old_tok = moe_draft_dyn_ids[slot];
    if (old_tok < MOE_MAX_VOCAB)
      moe_draft_dyn_bitmap[old_tok >> 3] &= (uint8_t)~(1u << (old_tok & 7u));
  }
  moe_draft_dyn_bitmap[byte_i] |= bit;
  moe_draft_dyn_ids[slot] = tok;
}

static inline __attribute__((unused)) void moe_draft_dyn_reset(void) {
  zero_bytes_single(moe_draft_dyn_bitmap, sizeof(moe_draft_dyn_bitmap));
  moe_draft_dyn_count = 0u;
  moe_draft_dyn_evict_idx = 0u;
  if (moe_has_gguf_eos)
    moe_draft_dyn_add_token(moe_gguf_eos_id);
  if (moe_has_gguf_eot)
    moe_draft_dyn_add_token(moe_gguf_eot_id);
  moe_draft_dyn_add_token(AIAH_EOS_ID_0);
  moe_draft_dyn_add_token(AIAH_EOS_ID_1);
#ifdef AIAH_EOS_ID_2
  moe_draft_dyn_add_token(AIAH_EOS_ID_2);
#endif
}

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

// F32 / F16 batched matvec range helper (0-ULP bit-exact with single-token
// evaluation while streaming each weight row ONCE across batch_n).
// Writes rows [start, end) to out_base[b * out_stride + (r - out_row_base)].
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
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with moe_dot_f32_avx512).
  __m256 a0_lo = _mm256_setzero_ps();
  __m256 a0_hi = _mm256_setzero_ps();
  __m256 a1_lo = _mm256_setzero_ps();
  __m256 a1_hi = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 32u <= width; i += 32u) {
    a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 0u),
                            _mm256_loadu_ps(x + i + 0u), a0_lo);
    a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8u),
                            _mm256_loadu_ps(x + i + 8u), a0_hi);
    a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 16u),
                            _mm256_loadu_ps(x + i + 16u), a1_lo);
    a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 24u),
                            _mm256_loadu_ps(x + i + 24u), a1_hi);
  }
  for (; i + 16u <= width; i += 16u) {
    a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 0u),
                            _mm256_loadu_ps(x + i + 0u), a0_lo);
    a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8u),
                            _mm256_loadu_ps(x + i + 8u), a0_hi);
  }
  __m256 s_lo = _mm256_add_ps(a0_lo, a1_lo);
  __m256 s_hi = _mm256_add_ps(a0_hi, a1_hi);
  float sum = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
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
  // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
  // (0-ULP bit-exact with moe_dot_f16_avx512).
  __m256 a0_lo = _mm256_setzero_ps();
  __m256 a0_hi = _mm256_setzero_ps();
  __m256 a1_lo = _mm256_setzero_ps();
  __m256 a1_hi = _mm256_setzero_ps();
  unsigned i = 0u;
  for (; i + 32u <= width; i += 32u) {
    __m256 w0l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 0u)));
    __m256 w0h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8u)));
    __m256 w1l =
        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 16u)));
    __m256 w1h =
        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 24u)));
    a0_lo = _mm256_fmadd_ps(w0l, _mm256_loadu_ps(x + i + 0u), a0_lo);
    a0_hi = _mm256_fmadd_ps(w0h, _mm256_loadu_ps(x + i + 8u), a0_hi);
    a1_lo = _mm256_fmadd_ps(w1l, _mm256_loadu_ps(x + i + 16u), a1_lo);
    a1_hi = _mm256_fmadd_ps(w1h, _mm256_loadu_ps(x + i + 24u), a1_hi);
  }
  for (; i + 16u <= width; i += 16u) {
    __m256 w0l = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 0u)));
    __m256 w0h = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8u)));
    a0_lo = _mm256_fmadd_ps(w0l, _mm256_loadu_ps(x + i + 0u), a0_lo);
    a0_hi = _mm256_fmadd_ps(w0h, _mm256_loadu_ps(x + i + 8u), a0_hi);
  }
  __m256 s_lo = _mm256_add_ps(a0_lo, a1_lo);
  __m256 s_hi = _mm256_add_ps(a0_hi, a1_hi);
  float sum = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
  for (; i < width; i++)
    sum += half_value[w[i]] * x[i];
  return sum;
}
#endif

static void moe_matvec_fp_range(Tensor t, const float *in_base,
                                unsigned in_stride, float *out_base,
                                unsigned out_row_base, unsigned out_stride,
                                unsigned batch_n, unsigned start,
                                unsigned end) {
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  if (t.type == GGML_TYPE_F32) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni && width >= 32u) {
      for (unsigned r = start; r < end; r++) {
        const float *w = (const float *)(base + (size_t)r * row_bytes);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + col] =
              moe_dot_f32_avx512(w, x, width);
        }
      }
      return;
    }
    if (use_avx2 && use_fma && width >= 32u) {
      for (unsigned r = start; r < end; r++) {
        const float *w = (const float *)(base + (size_t)r * row_bytes);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + col] =
              moe_dot_f32_avx2(w, x, width);
        }
      }
      return;
    }
#endif
    for (unsigned r = start; r < end; r++) {
      const float *w = (const float *)(base + (size_t)r * row_bytes);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++) {
        const float *x = in_base + (size_t)b * in_stride;
        float sum = 0.0f;
        for (unsigned i = 0u; i < width; i++)
          sum += w[i] * x[i];
        out_base[(size_t)b * out_stride + col] = sum;
      }
    }
  } else if (t.type == GGML_TYPE_F16) {
#ifndef AIAH_HOST_TEST
    if (use_avx512_vnni && width >= 32u) {
      for (unsigned r = start; r < end; r++) {
        const uint16_t *w = (const uint16_t *)(base + (size_t)r * row_bytes);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + col] =
              moe_dot_f16_avx512(w, x, width);
        }
      }
      return;
    }
    if (use_avx2 && use_fma && use_f16c && width >= 32u) {
      for (unsigned r = start; r < end; r++) {
        const uint16_t *w = (const uint16_t *)(base + (size_t)r * row_bytes);
        unsigned col = r - out_row_base;
        for (unsigned b = 0u; b < batch_n; b++) {
          const float *x = in_base + (size_t)b * in_stride;
          out_base[(size_t)b * out_stride + col] =
              moe_dot_f16_avx2(w, x, width);
        }
      }
      return;
    }
#endif
    for (unsigned r = start; r < end; r++) {
      const uint16_t *w = (const uint16_t *)(base + (size_t)r * row_bytes);
      unsigned col = r - out_row_base;
      for (unsigned b = 0u; b < batch_n; b++) {
        const float *x = in_base + (size_t)b * in_stride;
        float sum = 0.0f;
        for (unsigned i = 0u; i < width; i++)
          sum += half_value[w[i]] * x[i];
        out_base[(size_t)b * out_stride + col] = sum;
      }
    }
  } else {
    fail();
  }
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
  ptr += scores_bytes;

  // Carve up to AIAH_MAX_CONCURRENT_REQS private suffix KV slots from the
  // remaining CACHE_STORAGE_BASE budget for 4-way Shared-Prefix Radix KV.
  moe_ram_cache_ready = 0;
  moe_slot_max_tokens = 0u;
  moe_mrs_last_plan.n_reqs = 0u;
  for (unsigned s = 0u; s < AIAH_MAX_CONCURRENT_REQS; s++) {
    for (unsigned il = 0u; il < moe_n_layers; il++) {
      moe_slot_kv_k[s][il] = (uint16_t *)0;
      moe_slot_kv_v[s][il] = (uint16_t *)0;
    }
  }
  size_t used = (size_t)(ptr - storage_base);
  size_t rem = (used < storage_capacity) ? (storage_capacity - used) : 0u;
  size_t bytes_per_tok_all_slots = (size_t)AIAH_MAX_CONCURRENT_REQS * 2u *
                                   moe_n_layers * moe_kv_dim * sizeof(uint16_t);
  if (bytes_per_tok_all_slots > 0u && rem >= bytes_per_tok_all_slots) {
    size_t fit_toks = rem / bytes_per_tok_all_slots;
    unsigned max_tok =
        ctx < MOE_RAM_CACHE_MAX_TOKENS ? ctx : MOE_RAM_CACHE_MAX_TOKENS;
    if (fit_toks < max_tok)
      max_tok = (unsigned)fit_toks;
    if (max_tok > 0u) {
      size_t slot_kv_per = (size_t)max_tok * moe_kv_dim * sizeof(uint16_t);
      for (unsigned s = 0u; s < AIAH_MAX_CONCURRENT_REQS; s++) {
        for (unsigned il = 0u; il < moe_n_layers; il++) {
          moe_slot_kv_k[s][il] = (uint16_t *)ptr;
          ptr += slot_kv_per;
          moe_slot_kv_v[s][il] = (uint16_t *)ptr;
          ptr += slot_kv_per;
        }
      }
      moe_slot_max_tokens = max_tok;
      moe_ram_cache_ready = 1;
    }
  }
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
  // 2x8-wide stride-16 loop emulates the exact 16-wide AVX-512 reduction tree
  // and tail boundary (0-ULP bit-exact with AVX-512 softmax loop).
  __m256 vmax = _mm256_set1_ps(max_s);
  __m256 vsum_lo = _mm256_setzero_ps();
  __m256 vsum_hi = _mm256_setzero_ps();
  unsigned t = 0u;
  for (; t + 16u <= len; t += 16u) {
    __m256 wl = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + t + 0u), vmax));
    __m256 wh = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + t + 8u), vmax));
    _mm256_storeu_ps(scores + t + 0u, wl);
    _mm256_storeu_ps(scores + t + 8u, wh);
    vsum_lo = _mm256_add_ps(vsum_lo, wl);
    vsum_hi = _mm256_add_ps(vsum_hi, wh);
  }
  float sum_exp = hsum8_ps_core(_mm256_add_ps(vsum_lo, vsum_hi));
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
    // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
    // (0-ULP bit-exact with moe_attn_head_compute_avx512).
    __m256 a0_lo = _mm256_setzero_ps();
    __m256 a0_hi = _mm256_setzero_ps();
    __m256 a1_lo = _mm256_setzero_ps();
    __m256 a1_hi = _mm256_setzero_ps();
    unsigned d = 0u;
    for (; d + 32u <= head_dim; d += 32u) {
      __m256 k0l =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 0u)));
      __m256 k0h =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8u)));
      __m256 k1l =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 16u)));
      __m256 k1h =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 24u)));
      a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 0u), k0l, a0_lo);
      a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8u), k0h, a0_hi);
      a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 16u), k1l, a1_lo);
      a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 24u), k1h, a1_hi);
    }
    for (; d + 16u <= head_dim; d += 16u) {
      __m256 k0l =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 0u)));
      __m256 k0h =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8u)));
      a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 0u), k0l, a0_lo);
      a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8u), k0h, a0_hi);
    }
    __m256 s_lo = _mm256_add_ps(a0_lo, a1_lo);
    __m256 s_hi = _mm256_add_ps(a0_hi, a1_hi);
    float dot = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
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
__attribute__((noinline, target("avx512f,avx512vl,fma,f16c"))) static void
moe_attn_head_compute_split_avx512(const float *__restrict__ qh,
                                   const uint16_t *__restrict__ k_shared,
                                   const uint16_t *__restrict__ v_shared,
                                   const uint16_t *__restrict__ k_priv,
                                   const uint16_t *__restrict__ v_priv,
                                   unsigned shared_len, unsigned pos,
                                   unsigned head_dim, float scale,
                                   float *__restrict__ scores,
                                   float *__restrict__ oh) {
  unsigned len = pos + 1u;
  unsigned sp = shared_len < len ? shared_len : len;
  float max_s = -1e30f;
  for (unsigned t = 0u; t < len; t++) {
    const uint16_t *kt = (t < sp)
                             ? (k_shared + (size_t)t * head_dim)
                             : (k_priv + (size_t)(t - sp) * head_dim);
    if (t + 2u < len) {
      unsigned tn = t + 2u;
      const uint16_t *kn = (tn < sp)
                               ? (k_shared + (size_t)tn * head_dim)
                               : (k_priv + (size_t)(tn - sp) * head_dim);
      __builtin_prefetch(kn, 0, 1);
    }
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim + blk)
                               : (v_priv + (size_t)(ti - sp) * head_dim + blk);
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim + blk)
                               : (v_priv + (size_t)(ti - sp) * head_dim + blk);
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim + blk)
                               : (v_priv + (size_t)(ti - sp) * head_dim + blk);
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim)
                               : (v_priv + (size_t)(ti - sp) * head_dim);
      for (unsigned d = blk; d < head_dim; d++)
        oh[d] += w * half_value[vt[d]];
    }
  }
}

__attribute__((noinline, target("avx2,fma,f16c"))) static void
moe_attn_head_compute_split_avx2(const float *__restrict__ qh,
                                 const uint16_t *__restrict__ k_shared,
                                 const uint16_t *__restrict__ v_shared,
                                 const uint16_t *__restrict__ k_priv,
                                 const uint16_t *__restrict__ v_priv,
                                 unsigned shared_len, unsigned pos,
                                 unsigned head_dim, float scale,
                                 float *__restrict__ scores,
                                 float *__restrict__ oh) {
  unsigned len = pos + 1u;
  unsigned sp = shared_len < len ? shared_len : len;
  float max_s = -1e30f;
  for (unsigned t = 0u; t < len; t++) {
    const uint16_t *kt = (t < sp)
                             ? (k_shared + (size_t)t * head_dim)
                             : (k_priv + (size_t)(t - sp) * head_dim);
    // 4x8-wide accumulators emulate the exact 2x16-wide AVX-512 reduction tree
    // (0-ULP bit-exact with moe_attn_head_compute_split_avx512).
    __m256 a0_lo = _mm256_setzero_ps();
    __m256 a0_hi = _mm256_setzero_ps();
    __m256 a1_lo = _mm256_setzero_ps();
    __m256 a1_hi = _mm256_setzero_ps();
    unsigned d = 0u;
    for (; d + 32u <= head_dim; d += 32u) {
      __m256 k0l =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 0u)));
      __m256 k0h =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8u)));
      __m256 k1l =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 16u)));
      __m256 k1h =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 24u)));
      a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 0u), k0l, a0_lo);
      a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8u), k0h, a0_hi);
      a1_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 16u), k1l, a1_lo);
      a1_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 24u), k1h, a1_hi);
    }
    for (; d + 16u <= head_dim; d += 16u) {
      __m256 k0l =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 0u)));
      __m256 k0h =
          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8u)));
      a0_lo = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 0u), k0l, a0_lo);
      a0_hi = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8u), k0h, a0_hi);
    }
    __m256 s_lo = _mm256_add_ps(a0_lo, a1_lo);
    __m256 s_hi = _mm256_add_ps(a0_hi, a1_hi);
    float dot = hsum8_ps_core(_mm256_add_ps(s_lo, s_hi));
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim + blk)
                               : (v_priv + (size_t)(ti - sp) * head_dim + blk);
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim + blk)
                               : (v_priv + (size_t)(ti - sp) * head_dim + blk);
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
      const uint16_t *vt = (ti < sp)
                               ? (v_shared + (size_t)ti * head_dim)
                               : (v_priv + (size_t)(ti - sp) * head_dim);
      for (unsigned d = blk; d < head_dim; d++)
        oh[d] += w * half_value[vt[d]];
    }
  }
}
#endif

static void moe_attn_head_compute(const float *qh, const uint16_t *k_head_base,
                                  const uint16_t *v_head_base, unsigned pos,
                                  unsigned head_dim, float scale, float *scores,
                                  float *oh);

static void moe_attn_head_compute_split(const float *qh,
                                        const uint16_t *k_shared,
                                        const uint16_t *v_shared,
                                        const uint16_t *k_priv,
                                        const uint16_t *v_priv,
                                        unsigned shared_len, unsigned pos,
                                        unsigned head_dim, float scale,
                                        float *scores, float *oh) {
  if (shared_len == 0u) {
    moe_attn_head_compute(qh, k_priv, v_priv, pos, head_dim, scale, scores, oh);
    return;
  }
#ifndef AIAH_HOST_TEST
  if (use_avx512_vnni && head_dim >= 16u) {
    moe_attn_head_compute_split_avx512(qh, k_shared, v_shared, k_priv, v_priv,
                                       shared_len, pos, head_dim, scale, scores,
                                       oh);
    return;
  }
  if (use_avx2 && use_fma && use_f16c && head_dim >= 16u) {
    moe_attn_head_compute_split_avx2(qh, k_shared, v_shared, k_priv, v_priv,
                                     shared_len, pos, head_dim, scale, scores,
                                     oh);
    return;
  }
#endif
  unsigned len = pos + 1u;
  unsigned sp = shared_len < len ? shared_len : len;
  float max_s = -1e30f;
  for (unsigned t = 0u; t < len; t++) {
    const uint16_t *kt = (t < sp)
                             ? (k_shared + (size_t)t * head_dim)
                             : (k_priv + (size_t)(t - sp) * head_dim);
    float dot = 0.0f;
    for (unsigned d = 0u; d < head_dim; d++)
      dot += qh[d] * half_value[kt[d]];
    dot *= scale;
    scores[t] = dot;
    if (dot > max_s)
      max_s = dot;
  }
  float sum_exp = 0.0f;
  for (unsigned t = 0u; t < len; t++) {
    float e = exponential(scores[t] - max_s);
    scores[t] = e;
    sum_exp += e;
  }
  for (unsigned d = 0u; d < head_dim; d++)
    oh[d] = 0.0f;
  float inv = 1.0f / sum_exp;
  for (unsigned t = 0u; t < len; t++) {
    float w = scores[t] * inv;
    const uint16_t *vt = (t < sp)
                             ? (v_shared + (size_t)t * head_dim)
                             : (v_priv + (size_t)(t - sp) * head_dim);
    for (unsigned d = 0u; d < head_dim; d++)
      oh[d] += w * half_value[vt[d]];
  }
}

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
  if (use_avx2 && use_fma && use_f16c && head_dim >= 16u) {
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

// ---------------------------------------------------------------------------
// Single-epoch SMP helpers: per-slot input prep, 1-tok/batch matvec ranges,
// fused 32-row L1d expert strips, and inline 1-tok / spec LM heads
// ---------------------------------------------------------------------------
static inline int moe_type_supports_local_q8_0(uint32_t type) {
  return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_0_4X8 ||
         type == GGML_TYPE_Q8_0;
}

static inline void moe_prepare_batch_slot_for_type(uint32_t type,
                                                   const float *in,
                                                   unsigned slot,
                                                   unsigned width) {
  if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16)
    return;
  if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_0_4X8) {
    prepare_q8_0_4x8_into(in, act_q8_0_batch[slot], act_q8_0_4x8_batch[slot],
                          act_q8_0_scale_batch[slot], act_q8_0_xsum_batch[slot],
                          width);
    return;
  }
  if (type == GGML_TYPE_Q8_0) {
    prepare_q8_0_batch_slot(in, slot, width);
    return;
  }
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K
  if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q6_K_TILE4 ||
      type == GGML_TYPE_Q4_K) {
    prepare_q8_k_batch_slot(in, slot, width);
    return;
  }
#endif
  fail();
}

static inline void moe_prepare_slot_for_type(uint32_t type, const float *in,
                                             unsigned slot, unsigned width,
                                             unsigned batch_n) {
  if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16)
    return;
  if (batch_n == 1u) {
    prepare_input_for_type(type, in, width);
    return;
  }
  moe_prepare_batch_slot_for_type(type, in, slot, width);
}

static inline void moe_prepare_multi_slot(const Tensor *ts, unsigned count,
                                          const float *in, unsigned slot,
                                          unsigned batch_n) {
  int did_q4 = 0;
  int did_q8 = 0;
  int did_q8k = 0;
  for (unsigned i = 0u; i < count; i++) {
    uint32_t ty = ts[i].type;
    if (ty == GGML_TYPE_F32 || ty == GGML_TYPE_F16)
      continue;
    if (batch_n == 1u) {
      if (ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_Q4_0_4X8 ||
          ty == GGML_TYPE_Q8_0) {
        if (!did_q4) {
          prepare_q8_0(in, ts[i].width);
          did_q4 = 1;
        }
      } else if (ty == GGML_TYPE_Q6_K || ty == GGML_TYPE_Q6_K_TILE4 ||
                 ty == GGML_TYPE_Q4_K) {
        if (!did_q8k) {
          prepare_input_for_type(ty, in, ts[i].width);
          did_q8k = 1;
        }
      } else {
        fail();
      }
      continue;
    }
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
    }
#if AIAH_ENABLE_Q6_K || AIAH_ENABLE_Q4_K
    else if (ty == GGML_TYPE_Q6_K || ty == GGML_TYPE_Q6_K_TILE4 ||
             ty == GGML_TYPE_Q4_K) {
      if (!did_q8k) {
        prepare_q8_k_batch_slot(in, slot, ts[i].width);
        did_q8k = 1;
      }
    }
#endif
    else {
      fail();
    }
  }
}

static inline void moe_matvec_rows_1tok_dst(Tensor t, unsigned r_start,
                                            unsigned r_end,
                                            const float *in_fp, float *dst) {
  if (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16) {
    moe_matvec_fp_range(t, in_fp, t.width, dst, r_start, r_end - r_start, 1u,
                        r_start, r_end);
    return;
  }
  size_t row_bytes = tensor_row_bytes(t.width, t.type);
  const uint8_t *base = weights_base + t.offset;
  unsigned r = r_start;
  unsigned o = 0u;
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    matvec_q4_0_4x8_range_packed_dst(base, row_bytes, r_start, r_end, t.width,
                                     act_q8_0, act_q8_0_4x8, act_q8_0_scale,
                                     act_q8_0_xsum, dst);
    return;
  }
  if (t.type == GGML_TYPE_Q4_0) {
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q4_0_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                     p0 + row_bytes * 3u, t.width, &dst[o], &dst[o + 1u],
                     &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] = dot_q4_0(base + (size_t)r * row_bytes, t.width);
    return;
  }
  if (t.type == GGML_TYPE_Q8_0) {
    matvec_q8_0_range_packed_dst(base, row_bytes, r_start, r_end, t.width,
                                 act_q8_0, act_q8_0_scale, act_q8_0_xsum, dst);
    return;
  }
#if AIAH_ENABLE_Q6_K
  if (t.type == GGML_TYPE_Q6_K) {
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q6_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                     p0 + row_bytes * 3u, t.width, &dst[o], &dst[o + 1u],
                     &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] = dot_q6_k(base + (size_t)r * row_bytes, t.width);
    return;
  }
  if (t.type == GGML_TYPE_Q6_K_TILE4) {
    while (r < r_end && (r & 3u) != 0u) {
      dst[o++] = matvec_row_dot(t, r++);
    }
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const Q6kTile4Blk *blk =
          (const Q6kTile4Blk *)(base + (size_t)r * row_bytes);
      const Q6kTile4Blk *nblk =
          (r + 7u < r_end)
              ? (const Q6kTile4Blk *)(base + (size_t)(r + 4u) * row_bytes)
              : (const Q6kTile4Blk *)0;
      dot_q6_k_tile4_1tok_4rows(blk, t.width, nblk, &dst[o]);
    }
    for (; r < r_end; r++, o++)
      dst[o] = matvec_row_dot(t, r);
    return;
  }
#endif
#if AIAH_ENABLE_Q4_K
  if (t.type == GGML_TYPE_Q4_K) {
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q4_k_4rows(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                     p0 + row_bytes * 3u, t.width, &dst[o], &dst[o + 1u],
                     &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] = dot_q4_k(base + (size_t)r * row_bytes, t.width);
    return;
  }
#endif
  for (; r < r_end; r++, o++)
    dst[o] = matvec_row_dot(t, r);
}

static inline void moe_matvec_range_direct(Tensor t, unsigned r_start,
                                           unsigned r_end, const float *in_base,
                                           unsigned in_stride, float *out_base,
                                           unsigned out_row_base,
                                           unsigned out_stride,
                                           unsigned batch_n) {
  if (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16) {
    moe_matvec_fp_range(t, in_base, in_stride, out_base, out_row_base,
                        out_stride, batch_n, r_start, r_end);
    return;
  }
  if (batch_n == 1u) {
    moe_matvec_rows_1tok_dst(t, r_start, r_end, in_base,
                             out_base + (r_start - out_row_base));
    return;
  }
  matvec_batch_range_direct(t, r_start, r_end, out_base, out_row_base,
                            out_stride, batch_n);
}

static void moe_matvec_direct(unsigned tid, Tensor t, const float *in_base,
                              unsigned in_stride, float *out_base,
                              unsigned out_stride, unsigned batch_n) {
  unsigned rows = t.rows;
  unsigned align = (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16) ? 1u
                                                                        : 4u;
  unsigned chunk = rows > 4096u ? 64u : (rows <= 64u ? 16u : 32u);
  int did_static = 0;
  unsigned start, end;
  while (smp_next_range(tid, rows, align, chunk, &did_static, &start, &end)) {
    moe_matvec_range_direct(t, start, end, in_base, in_stride, out_base, 0u,
                            out_stride, batch_n);
  }
}

static void moe_matvec_multi_direct(unsigned tid, unsigned count,
                                    const Tensor *ts, const float *in_base,
                                    unsigned in_stride, float *const *outs,
                                    const unsigned *strides,
                                    unsigned batch_n) {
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
      moe_matvec_range_direct(ts[ti], r, r_end, in_base, in_stride, outs[ti],
                              0u, strides[ti], batch_n);
      idx = sub_end;
    }
  }
}

// Local-activation 1-token matvec strip [r_start, r_end) -> dst[0..cnt-1].
static void moe_matvec_local_q8_0_range_dst(Tensor t, unsigned r_start,
                                            unsigned r_end, const int8_t *x_arr,
                                            const Q8_0_4x8Blk *x4x8,
                                            const float *s_arr,
                                            const int32_t *xs_arr, float *dst) {
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    matvec_q4_0_4x8_range_packed_dst(base, row_bytes, r_start, r_end, width,
                                     x_arr, x4x8, s_arr, xs_arr, dst);
    return;
  }
  if (t.type == GGML_TYPE_Q4_0) {
    unsigned r = r_start;
    unsigned o = 0u;
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q4_0_4rows_at(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                        p0 + row_bytes * 3u, x_arr, s_arr, xs_arr, width,
                        &dst[o], &dst[o + 1u], &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] =
          dot_q4_0_at(base + (size_t)r * row_bytes, x_arr, s_arr, xs_arr, width);
    return;
  }
  if (t.type == GGML_TYPE_Q8_0) {
    unsigned r = r_start;
    unsigned o = 0u;
    for (; r + 3u < r_end; r += 4u, o += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
      dot_q8_0_4rows_at(p0, p0 + row_bytes, p0 + row_bytes * 2u,
                        p0 + row_bytes * 3u, x_arr, s_arr, xs_arr, width,
                        &dst[o], &dst[o + 1u], &dst[o + 2u], &dst[o + 3u]);
    }
    for (; r < r_end; r++, o++)
      dst[o] =
          dot_q8_0_vec_at(base + (size_t)r * row_bytes, x_arr, s_arr, width);
    return;
  }
  fail();
}

// Local-activation multi-token matvec strip [r_start, r_end) reading per-token
// pointers (zero gather copy, zero redundant input quantization) into
// out[j * stride + (r - r_start)].
static void moe_matvec_local_q8_0_batch_ptrs_range_dst(
    Tensor t, unsigned r_start, unsigned r_end, unsigned m,
    const int8_t *const *x_ptrs, const Q8_0_4x8Blk *const *x4x8_ptrs,
    const float *const *s_ptrs, const int32_t *const *xs_ptrs, float *out,
    unsigned stride) {
  unsigned width = t.width;
  size_t row_bytes = tensor_row_bytes(width, t.type);
  const uint8_t *base = weights_base + t.offset;
  if (t.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = row_bytes * 4u;
    unsigned r = r_start;
    while (r < r_end && (r & 3u) != 0u) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      unsigned col = r - r_start;
      for (unsigned j = 0u; j < m; j++) {
        out[(size_t)j * stride + col] = dot_q4_0_4x8_1row_scalar_at(
            blks, r & 3u, x_ptrs[j], s_ptrs[j], width);
      }
      r++;
    }
    for (; r + 3u < r_end; r += 4u) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      dot_q4_0_4x8_4rows_batch_ptrs(blks, width, m, x_ptrs, x4x8_ptrs, s_ptrs,
                                    xs_ptrs, out + (r - r_start), stride);
    }
    for (; r < r_end; r++) {
      const Q4_0_4x8Blk *blks =
          (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
      unsigned col = r - r_start;
      for (unsigned j = 0u; j < m; j++) {
        out[(size_t)j * stride + col] = dot_q4_0_4x8_1row_scalar_at(
            blks, r & 3u, x_ptrs[j], s_ptrs[j], width);
      }
    }
    return;
  }
  for (unsigned j = 0u; j < m; j++) {
    moe_matvec_local_q8_0_range_dst(t, r_start, r_end, x_ptrs[j], x4x8_ptrs[j],
                                    s_ptrs[j], xs_ptrs[j],
                                    out + (size_t)j * stride);
  }
}

// Per-token deterministic 0-ULP weighted reduction helper for parallel token loop.
static inline void moe_weighted_reduce_tok_b(unsigned b,
                                             const float *shared_row,
                                             unsigned top_k, unsigned hidden,
                                             size_t rank_stride, float *dst) {
  const float *rank_tok = moe_rank_out + (size_t)b * top_k * rank_stride;
  const float *wts = moe_route_res.expert_weights[b];
#if !defined(AIAH_HOST_TEST) || defined(__x86_64__)
  if (use_avx512_vnni && hidden >= 16u) {
    moe_weighted_reduce_row_avx512(rank_tok, wts, shared_row, top_k, hidden,
                                   rank_stride, dst);
    return;
  }
  if (use_avx2 && hidden >= 8u) {
    moe_weighted_reduce_row_avx2(rank_tok, wts, shared_row, top_k, hidden,
                                 rank_stride, dst);
    return;
  }
#endif
  moe_weighted_reduce_row_scalar(rank_tok, wts, shared_row, top_k, hidden,
                                 rank_stride, dst);
}

// Runs ALL expert-parallel experts (m == 1 AND 2 <= m <= 8) in ONE work-stealing
// pass with 32-row L1d-fused Gate+Up+SwiGLU+Q8_0_4x8 strips (0 per-expert
// barriers, 0 gather copies, 0 redundant input quantization).
static void moe_experts_local_direct(unsigned tid, const MoeLayer *l,
                                     uint32_t start, uint32_t end,
                                     unsigned eff_top_k) {
  unsigned hidden = moe_hidden;
  unsigned top_k = eff_top_k;
  unsigned ffn_dim = l->ffn_gate_exps.rows;
  size_t rank_stride = (size_t)hidden + 16u;
  uint32_t nw = ap_workers + 1u;

  for (;;) {
    uint32_t rel = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    uint32_t ai = start + rel;
    if (ai >= end)
      break;
    uint32_t e = moe_expert_grp.active_experts[ai];
    uint16_t off = moe_expert_grp.group_offset[e];
    uint16_t m = moe_expert_grp.group_count[e];

    Tensor t_gate = tensor3d_slice(&l->ffn_gate_exps, e);
    Tensor t_up = tensor3d_slice(&l->ffn_up_exps, e);
    Tensor t_down = tensor3d_slice(&l->ffn_down_exps, e);

    // Prefetch up weights into L2 before gate/up strips.
    const uint8_t *pu = weights_base + t_up.offset;
    for (size_t cl = 0u; cl < 256u; cl += 64u) {
      if (cl < (size_t)l->ffn_up_exps.expert_stride)
        __builtin_prefetch(pu + cl, 0, 2);
    }

    if (m == 1u) {
      uint32_t b = moe_expert_grp.tok_idx[off];
      uint32_t r = moe_expert_grp.tok_rank[off];
      const int8_t *x_in = act_q8_0_batch[b];
      const Q8_0_4x8Blk *x4x8_in = act_q8_0_4x8_batch[b];
      const float *s_in = act_q8_0_scale_batch[b];
      const int32_t *xs_in = act_q8_0_xsum_batch[b];
      int8_t *q8_loc = moe_exp_q8_tid[tid][0];
      Q8_0_4x8Blk *q8_4x8_loc = moe_exp_q8_4x8_tid[tid][0];
      float *sc_loc = moe_exp_q8_scale_tid[tid][0];
      int32_t *xs_loc = moe_exp_q8_xsum_tid[tid][0];

      float g32[32] __attribute__((aligned(64)));
      float u32[32] __attribute__((aligned(64)));
      int dual_q4x8 = (t_gate.type == GGML_TYPE_Q4_0_4X8 &&
                       t_up.type == GGML_TYPE_Q4_0_4X8 &&
                       t_gate.width == t_up.width);
      const uint8_t *gate_base = weights_base + t_gate.offset;
      const uint8_t *up_base = weights_base + t_up.offset;
      size_t gu_row_bytes =
          dual_q4x8 ? tensor_row_bytes(t_gate.width, t_gate.type) : 0u;
      for (unsigned s = 0u; s < ffn_dim; s += 32u) {
        unsigned er = s + 32u;
        if (er > ffn_dim)
          er = ffn_dim;
        unsigned cnt = er - s;
        if (dual_q4x8) {
          matvec_q4_0_4x8_dual_range_packed_dst(
              gate_base, up_base, gu_row_bytes, s, er, ffn_dim, t_gate.width,
              x_in, x4x8_in, s_in, xs_in, g32, u32);
        } else {
          moe_matvec_local_q8_0_range_dst(t_gate, s, er, x_in, x4x8_in, s_in,
                                          xs_in, g32);
          moe_matvec_local_q8_0_range_dst(t_up, s, er, x_in, x4x8_in, s_in,
                                          xs_in, u32);
        }
        moe_silu_mul(g32, g32, u32, cnt);
        if (cnt == 32u) {
          prepare_q8_0_4x8_into(g32, q8_loc + s, q8_4x8_loc + (s >> 5),
                                sc_loc + (s >> 5), xs_loc + (s >> 5), 32u);
        }
      }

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
      moe_matvec_local_q8_0_range_dst(t_down, 0u, hidden, q8_loc, q8_4x8_loc,
                                      sc_loc, xs_loc, dst);
    } else {
      // 2 <= m <= 8: stream Gate, Up, Down weights ONCE across all m tokens
      // using L1d-fused 32-row strips and zero-gather pointer indirection.
      const int8_t *xin_p[8];
      const Q8_0_4x8Blk *x4x8_p[8];
      const float *sin_p[8];
      const int32_t *xsin_p[8];
      const int8_t *dn_x_p[8];
      const Q8_0_4x8Blk *dn_x4x8_p[8];
      const float *dn_s_p[8];
      const int32_t *dn_xs_p[8];
      for (unsigned j = 0u; j < m; j++) {
        uint32_t b = moe_expert_grp.tok_idx[off + j];
        xin_p[j] = act_q8_0_batch[b];
        x4x8_p[j] = act_q8_0_4x8_batch[b];
        sin_p[j] = act_q8_0_scale_batch[b];
        xsin_p[j] = act_q8_0_xsum_batch[b];
        dn_x_p[j] = moe_exp_q8_tid[tid][j];
        dn_x4x8_p[j] = moe_exp_q8_4x8_tid[tid][j];
        dn_s_p[j] = moe_exp_q8_scale_tid[tid][j];
        dn_xs_p[j] = moe_exp_q8_xsum_tid[tid][j];
      }

      float g32[8][32] __attribute__((aligned(64)));
      float u32[8][32] __attribute__((aligned(64)));
      for (unsigned s = 0u; s < ffn_dim; s += 32u) {
        unsigned er = s + 32u;
        if (er > ffn_dim)
          er = ffn_dim;
        unsigned cnt = er - s;
        moe_matvec_local_q8_0_batch_ptrs_range_dst(
            t_gate, s, er, m, xin_p, x4x8_p, sin_p, xsin_p, &g32[0][0], 32u);
        moe_matvec_local_q8_0_batch_ptrs_range_dst(
            t_up, s, er, m, xin_p, x4x8_p, sin_p, xsin_p, &u32[0][0], 32u);
        for (unsigned j = 0u; j < m; j++) {
          moe_silu_mul(g32[j], g32[j], u32[j], cnt);
          if (cnt == 32u) {
            prepare_q8_0_4x8_into(
                g32[j], moe_exp_q8_tid[tid][j] + s,
                moe_exp_q8_4x8_tid[tid][j] + (s >> 5),
                moe_exp_q8_scale_tid[tid][j] + (s >> 5),
                moe_exp_q8_xsum_tid[tid][j] + (s >> 5), 32u);
          }
        }
      }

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

      float d32[8][32] __attribute__((aligned(64)));
      for (unsigned s = 0u; s < hidden; s += 32u) {
        unsigned er = s + 32u;
        if (er > hidden)
          er = hidden;
        unsigned cnt = er - s;
        moe_matvec_local_q8_0_batch_ptrs_range_dst(
            t_down, s, er, m, dn_x_p, dn_x4x8_p, dn_s_p, dn_xs_p, &d32[0][0],
            32u);
        for (unsigned j = 0u; j < m; j++) {
          uint32_t b = moe_expert_grp.tok_idx[off + j];
          uint32_t r = moe_expert_grp.tok_rank[off + j];
          float *dst = moe_rank_out + ((size_t)b * top_k + r) * rank_stride + s;
          memcpy(dst, d32[j], (size_t)cnt * sizeof(float));
        }
      }
    }
  }
}

static inline Tensor moe_lm_head_tensor(void) {
  return moe_output.width ? moe_output : moe_embeddings;
}

// Inline single-token LM head inside moe_forward_batch_worker (0 extra epochs).
static void moe_lm_head_1tok_direct(unsigned tid, Tensor lm,
                                    float *logits_out) {
  unsigned n_vocab = lm.rows;
  int ignore_eos = model_argmax_ignore_eos;
  unsigned local_best_id = 0u;
  float local_best_val = -1e30f;
  int local_found = 0;
  int local_nan = 0;
  int did_static = 0;
  unsigned start, end;
  unsigned align =
      (lm.type == GGML_TYPE_F32 || lm.type == GGML_TYPE_F16) ? 1u : 4u;
  while (smp_next_range(tid, n_vocab, align, 512u, &did_static, &start, &end)) {
    if (logits_out != (float *)0) {
      moe_matvec_rows_1tok_dst(lm, start, end, moe_normed[0],
                               logits_out + start);
      for (unsigned i = start; i < end; i++) {
        float v = logits_out[i];
        if (v != v) {
          local_nan = 1;
          continue;
        }
        if (ignore_eos && model_end_of_generation(i))
          continue;
        if (!local_found || v > local_best_val ||
            (v == local_best_val && i < local_best_id)) {
          local_best_val = v;
          local_best_id = i;
          local_found = 1;
        }
      }
    } else {
      for (unsigned s = start; s < end; s += 64u) {
        unsigned e = s + 64u;
        if (e > end)
          e = end;
        float lbuf[64] __attribute__((aligned(64)));
        moe_matvec_rows_1tok_dst(lm, s, e, moe_normed[0], lbuf);
        unsigned cnt = e - s;
        for (unsigned k = 0u; k < cnt; k++) {
          float v = lbuf[k];
          unsigned id = s + k;
          if (v != v) {
            local_nan = 1;
            continue;
          }
          if (ignore_eos && model_end_of_generation(id))
            continue;
          if (!local_found || v > local_best_val ||
              (v == local_best_val && id < local_best_id)) {
            local_best_val = v;
            local_best_id = id;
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

// 1-barrier parallel quantized/FP speculative LM-head worker (inline inside
// moe_forward_batch_worker: supports Q4_0_4X8, Q4_0, Q6_K, Q8_0, Q4_K, F16/F32)
// with B3 exact single-slot and per-slot multi-req suffix pruning (0-ULP exact).
static Tensor moe_spec_lm_t;
static unsigned moe_spec_lm_batch_n;
static float *moe_spec_lm_slot0;
static int moe_spec_lm_ignore_eos;
static unsigned moe_spec_lm_prune_start;
static unsigned moe_spec_lm_prune_end;
static int moe_spec_lm_multireq_prune_mode;
static unsigned moe_spec_lm_active_limit __attribute__((aligned(64)));
static uint64_t moe_spec_lm_slot_prune __attribute__((aligned(64)));
static uint64_t moe_spec_prune_suffix_mask[MOE_MAX_BATCH_MODEL];
static unsigned moe_spec_draft_tok[MOE_MAX_BATCH_MODEL];
static float moe_spec_draft_logit[MOE_MAX_BATCH_MODEL];
static int moe_spec_draft_valid[MOE_MAX_BATCH_MODEL];
static unsigned moe_spec_prune_cap = 0xffffffffu;
static unsigned moe_spec_best_id[MOE_MAX_BATCH_MODEL];
static float moe_spec_best_v[MOE_MAX_BATCH_MODEL];
static int moe_spec_found[MOE_MAX_BATCH_MODEL];
static int moe_spec_has_nan[MOE_MAX_BATCH_MODEL];

static inline __attribute__((unused)) void
moe_spec_set_prune_cap(unsigned max_prune_end) {
  moe_spec_prune_cap = max_prune_end;
}

static inline void moe_lm_shrink_active_limit(unsigned new_lim) {
  unsigned cur = __atomic_load_n(&moe_spec_lm_active_limit, __ATOMIC_RELAXED);
  while (new_lim < cur) {
    if (__atomic_compare_exchange_n(&moe_spec_lm_active_limit, &cur, new_lim, 1,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      return;
    }
  }
}

static inline uint64_t moe_lm_cur_skip_mask(void) {
  if (__builtin_expect(moe_spec_lm_multireq_prune_mode == 0, 1))
    return 0ull;
  return __atomic_load_n(&moe_spec_lm_slot_prune, __ATOMIC_RELAXED);
}

static inline unsigned moe_lm_effective_cur_n(unsigned cur_n,
                                              uint64_t skip_mask) {
  if (__builtin_expect(skip_mask == 0ull, 1) || cur_n == 0u)
    return cur_n;
  uint64_t mask = (cur_n >= 64u) ? ~0ull : ((1ull << cur_n) - 1ull);
  uint64_t rem = mask & ~skip_mask;
  if (!rem)
    return 0u;
  return 64u - (unsigned)__builtin_clzll(rem);
}

static inline unsigned moe_lm_check_prune(unsigned cur_n,
                                          const unsigned *local_id,
                                          const float *local_val,
                                          const int *local_found) {
  unsigned p_start = moe_spec_lm_prune_start;
  unsigned p_end = moe_spec_lm_prune_end;
  if (cur_n <= 1u || p_start >= p_end)
    return cur_n;
  if (__builtin_expect(moe_spec_lm_multireq_prune_mode != 0, 0)) {
    uint64_t slot_prune =
        __atomic_load_n(&moe_spec_lm_slot_prune, __ATOMIC_RELAXED);
    unsigned lim = (p_end < cur_n) ? p_end : cur_n;
    for (unsigned b = p_start; b < lim; b++) {
      uint64_t smask = moe_spec_prune_suffix_mask[b];
      if (!smask || ((slot_prune >> b) & 1ull) ||
          ((slot_prune & smask) == smask) || !moe_spec_draft_valid[b] ||
          !local_found[b]) {
        continue;
      }
      unsigned dtok = moe_spec_draft_tok[b];
      if (local_id[b] == dtok)
        continue;
      float dval = moe_spec_draft_logit[b];
      if (local_val[b] > dval ||
          (local_val[b] == dval && local_id[b] < dtok)) {
        slot_prune =
            __atomic_fetch_or(&moe_spec_lm_slot_prune, smask,
                              __ATOMIC_RELAXED) |
            smask;
      }
    }
    return moe_lm_effective_cur_n(cur_n, slot_prune);
  }
  if (p_end > cur_n - 1u)
    p_end = cur_n - 1u;
  for (unsigned b = p_start; b < p_end; b++) {
    if (!moe_spec_draft_valid[b] || !local_found[b])
      continue;
    unsigned dtok = moe_spec_draft_tok[b];
    if (local_id[b] == dtok)
      continue;
    float dval = moe_spec_draft_logit[b];
    if (local_val[b] > dval || (local_val[b] == dval && local_id[b] < dtok)) {
      unsigned new_lim = b + 1u;
      moe_lm_shrink_active_limit(new_lim);
      return new_lim;
    }
  }
  return cur_n;
}

static float moe_spec_eval_draft_row(Tensor lm, unsigned row, unsigned b) {
  size_t row_bytes = tensor_row_bytes(lm.width, lm.type);
  const uint8_t *base = weights_base + lm.offset;
  if (lm.type == GGML_TYPE_Q4_0_4X8) {
    size_t tile_bytes = row_bytes * 4u;
    const Q4_0_4x8Blk *blks =
        (const Q4_0_4x8Blk *)(base + (size_t)(row >> 2) * tile_bytes);
    float v4[4];
    dot_q4_0_4x8_4rows_at(blks, act_q8_0_batch[b], act_q8_0_4x8_batch[b],
                          act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                          lm.width, &v4[0], &v4[1], &v4[2], &v4[3]);
    return v4[row & 3u];
  }
  if (lm.type == GGML_TYPE_Q4_0) {
    return dot_q4_0_at(base + (size_t)row * row_bytes, act_q8_0_batch[b],
                       act_q8_0_scale_batch[b], act_q8_0_xsum_batch[b],
                       lm.width);
  }
  if (lm.type == GGML_TYPE_Q8_0) {
    const uint8_t *p = base + (size_t)row * row_bytes;
    if (lm.width <= QUANT_Q8_0_T_MAX_WIDTH && (lm.width & 63u) == 0u)
      return dot_q8_0_t_slot(p, b, lm.width);
    return dot_q8_0_at(p, lm.width, b);
  }
  float tmp_vals[MOE_MAX_BATCH_MODEL];
  if (lm.type == GGML_TYPE_F32 || lm.type == GGML_TYPE_F16) {
    moe_matvec_fp_range(lm, moe_normed[0], MOE_MAX_HIDDEN, tmp_vals, row, 1u,
                        b + 1u, row, row + 1u);
    return tmp_vals[b];
  }
  matvec_batch_range_direct(lm, row, row + 1u, tmp_vals, row, 1u, b + 1u);
  return tmp_vals[b];
}

static inline void moe_lm_spec_scan_range(
    Tensor lm, const uint8_t *base, size_t row_bytes, unsigned start,
    unsigned end, int ignore_eos, float *slot0, uint64_t skip_now,
    unsigned *cur_n_io, unsigned *local_best_id, float *local_best_v,
    int *local_found, int *local_nan) {
  unsigned width = lm.width;
  unsigned cur_n = *cur_n_io;
  if (cur_n == 0u)
    return;
  if (lm.type == GGML_TYPE_Q4_0_4X8) {
    uint64_t eff_skip = slot0 ? (skip_now & ~1ull) : skip_now;
    unsigned active_idx[MOE_MAX_BATCH_MODEL];
    const int8_t *x_ptrs[MOE_MAX_BATCH_MODEL];
    const Q8_0_4x8Blk *x4x8_ptrs[MOE_MAX_BATCH_MODEL];
    const float *s_ptrs[MOE_MAX_BATCH_MODEL];
    const int32_t *xs_ptrs[MOE_MAX_BATCH_MODEL];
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
      float lbuf[64] __attribute__((aligned(64)));
      for (unsigned s = start; s < end; s += 64u) {
        unsigned e = s + 64u;
        if (e > end)
          e = end;
        matvec_q4_0_4x8_range_packed_dst(
            base, row_bytes, s, e, width, act_q8_0_batch[b0],
            act_q8_0_4x8_batch[b0], act_q8_0_scale_batch[b0],
            act_q8_0_xsum_batch[b0], lbuf);
        unsigned cnt = e - s;
        if (slot0 && b0 == 0u)
          memcpy(slot0 + s, lbuf, (size_t)cnt * sizeof(float));
        if ((skip_now >> b0) & 1ull)
          continue;
        for (unsigned k = 0u; k < cnt; k++) {
          unsigned v = s + k;
          float val = lbuf[k];
          if (val != val) {
            local_nan[b0] = 1;
            continue;
          }
          if (ignore_eos && model_end_of_generation(v))
            continue;
          if (!local_found[b0] || val > local_best_v[b0] ||
              (val == local_best_v[b0] && v < local_best_id[b0])) {
            local_best_v[b0] = val;
            local_best_id[b0] = v;
            local_found[b0] = 1;
          }
        }
      }
    } else if (compacted) {
      float tmp4[MOE_MAX_BATCH_MODEL][4] __attribute__((aligned(16)));
      size_t tile_bytes = row_bytes * 4u;
      unsigned r = start;
      for (; r + 3u < end; r += 4u) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
        dot_q4_0_4x8_4rows_batch_ptrs(blks, width, active_n, x_ptrs, x4x8_ptrs,
                                      s_ptrs, xs_ptrs, &tmp4[0][0], 4u);
        if (slot0) {
          slot0[r + 0u] = tmp4[0][0];
          slot0[r + 1u] = tmp4[0][1];
          slot0[r + 2u] = tmp4[0][2];
          slot0[r + 3u] = tmp4[0][3];
        }
        for (unsigned ai = 0u; ai < active_n; ai++) {
          unsigned b = active_idx[ai];
          if ((skip_now >> b) & 1ull)
            continue;
          for (unsigned k = 0u; k < 4u; k++) {
            unsigned v = r + k;
            float val = tmp4[ai][k];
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
        for (unsigned ai = 0u; ai < active_n; ai++) {
          unsigned b = active_idx[ai];
          float val = dot_q4_0_4x8_1row_scalar_at(blks, r & 3u, x_ptrs[ai],
                                                  s_ptrs[ai], width);
          if (slot0 && b == 0u)
            slot0[r] = val;
          if ((skip_now >> b) & 1ull)
            continue;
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
    } else {
      float tmp4[MOE_MAX_BATCH_MODEL][4] __attribute__((aligned(16)));
      float tmp1[MOE_MAX_BATCH_MODEL] __attribute__((aligned(16)));
      size_t tile_bytes = row_bytes * 4u;
      unsigned r = start;
      for (; r + 3u < end; r += 4u) {
        const Q4_0_4x8Blk *blks =
            (const Q4_0_4x8Blk *)(base + (size_t)(r >> 2) * tile_bytes);
        dot_q4_0_4x8_4rows_batch(blks, width, cur_n, &tmp4[0][0], 4u);
        if (slot0) {
          slot0[r + 0u] = tmp4[0][0];
          slot0[r + 1u] = tmp4[0][1];
          slot0[r + 2u] = tmp4[0][2];
          slot0[r + 3u] = tmp4[0][3];
        }
        for (unsigned b = 0u; b < cur_n; b++) {
          if ((skip_now >> b) & 1ull)
            continue;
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
        dot_q4_0_4x8_1row_batch_scalar(blks, r & 3u, width, cur_n, tmp1);
        if (slot0)
          slot0[r] = tmp1[0];
        for (unsigned b = 0u; b < cur_n; b++) {
          if ((skip_now >> b) & 1ull)
            continue;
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
    unsigned r = start;
    for (; r + 3u < end; r += 4u) {
      const uint8_t *p0 = base + (size_t)r * row_bytes;
#ifndef AIAH_HOST_TEST
      if (use_avx512_vnni) {
        dot_q4_0_4rows_batch_avx512_vnni(p0, row_bytes, width, cur_n,
                                         &tmp4[0][0], 4u);
      } else if (use_avx2 && use_f16c) {
        if (cur_n >= 5u && cur_n <= 8u) {
          dot_q4_0_2rows_batch_avx2(p0, row_bytes, width, cur_n, &tmp4[0][0],
                                    4u);
          dot_q4_0_2rows_batch_avx2(p0 + row_bytes * 2u, row_bytes, width,
                                    cur_n, &tmp4[0][2], 4u);
        } else {
          dot_q4_0_4rows_batch_avx2(p0, row_bytes, width, cur_n, &tmp4[0][0],
                                    4u);
        }
      } else
#endif
      {
        for (unsigned k = 0u; k < 4u; k++) {
          dot_q4_0_batch_scalar(p0 + (size_t)k * row_bytes, width, cur_n, tmp1);
          for (unsigned b = 0u; b < cur_n; b++)
            tmp4[b][k] = tmp1[b];
        }
      }
      if (slot0) {
        slot0[r + 0u] = tmp4[0][0];
        slot0[r + 1u] = tmp4[0][1];
        slot0[r + 2u] = tmp4[0][2];
        slot0[r + 3u] = tmp4[0][3];
      }
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((skip_now >> b) & 1ull)
          continue;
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
        dot_q4_0_2rows_batch_avx512_vnni(p0, row_bytes, width, cur_n,
                                         &tmp4[0][0], 4u);
      } else if (use_avx2 && use_f16c) {
        dot_q4_0_2rows_batch_avx2(p0, row_bytes, width, cur_n, &tmp4[0][0], 4u);
      } else
#endif
      {
        for (unsigned k = 0u; k < 2u; k++) {
          dot_q4_0_batch_scalar(p0 + (size_t)k * row_bytes, width, cur_n, tmp1);
          for (unsigned b = 0u; b < cur_n; b++)
            tmp4[b][k] = tmp1[b];
        }
      }
      if (slot0) {
        slot0[r + 0u] = tmp4[0][0];
        slot0[r + 1u] = tmp4[0][1];
      }
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((skip_now >> b) & 1ull)
          continue;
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
        dot_q4_0_batch_avx512_vnni(p, width, cur_n, tmp1);
      else if (use_avx2 && use_f16c)
        dot_q4_0_batch_avx2(p, width, cur_n, tmp1);
      else
#endif
        dot_q4_0_batch_scalar(p, width, cur_n, tmp1);
      if (slot0)
        slot0[r] = tmp1[0];
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((skip_now >> b) & 1ull)
          continue;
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
  } else {
    enum { SPEC_LM_SUB = 64u };
    float sub_tile[MOE_MAX_BATCH_MODEL][SPEC_LM_SUB]
        __attribute__((aligned(64)));
    for (unsigned r0 = start; r0 < end; r0 += SPEC_LM_SUB) {
      unsigned r1 = r0 + SPEC_LM_SUB;
      if (r1 > end)
        r1 = end;
      unsigned cnt = r1 - r0;
      if (lm.type == GGML_TYPE_F32 || lm.type == GGML_TYPE_F16) {
        moe_matvec_fp_range(lm, moe_normed[0], MOE_MAX_HIDDEN, &sub_tile[0][0],
                            r0, SPEC_LM_SUB, cur_n, r0, r1);
      } else {
        matvec_batch_range_direct(lm, r0, r1, &sub_tile[0][0], r0, SPEC_LM_SUB,
                                  cur_n);
      }
      if (slot0)
        memcpy(slot0 + r0, sub_tile[0], (size_t)cnt * sizeof(float));
      for (unsigned b = 0u; b < cur_n; b++) {
        if ((skip_now >> b) & 1ull)
          continue;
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
  if (cur_n > 1u) {
    unsigned pruned =
        moe_lm_check_prune(cur_n, local_best_id, local_best_v, local_found);
    unsigned shared_lim = moe_lm_effective_cur_n(
        __atomic_load_n(&moe_spec_lm_active_limit, __ATOMIC_RELAXED),
        moe_lm_cur_skip_mask());
    *cur_n_io = pruned < shared_lim ? pruned : shared_lim;
  }
}

static void moe_lm_spec_worker(unsigned tid, unsigned *sense) {
  Tensor lm = moe_spec_lm_t;
  unsigned n_vocab = lm.rows;
  unsigned width = lm.width;
  unsigned batch_n = moe_spec_lm_batch_n;
  float *slot0 = moe_spec_lm_slot0;
  int ignore_eos = moe_spec_lm_ignore_eos;
  unsigned nw = ap_workers + 1u;
  size_t row_bytes = tensor_row_bytes(width, lm.type);
  const uint8_t *base = weights_base + lm.offset;

  // Stage 0 (B3 Draft-First Pre-Pass): evaluate exact 1-row draft logits in
  // parallel before scanning vocab so rejected suffix slots prune early.
  unsigned p_start = moe_spec_lm_prune_start;
  unsigned p_end = moe_spec_lm_prune_end;
  int mr_prune = moe_spec_lm_multireq_prune_mode;
  if (p_start < p_end) {
    for (unsigned b = p_start + tid; b < p_end; b += nw) {
      if (mr_prune && moe_spec_prune_suffix_mask[b] == 0ull)
        continue;
      unsigned dtok = moe_spec_draft_tok[b];
      if (dtok < n_vocab && !(ignore_eos && model_end_of_generation(dtok))) {
        float dv = moe_spec_eval_draft_row(lm, dtok, b);
        if (dv == dv) {
          moe_spec_draft_logit[b] = dv;
          moe_spec_draft_valid[b] = 1;
        }
      }
    }
    smp_barrier_reset(sense);
  }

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

  unsigned cur_n = batch_n;
  unsigned p1_lim = (n_vocab > 65536u) ? 16384u : 8192u;
  int two_phase = (n_vocab > p1_lim && p_start < p_end);
  unsigned p2_off = two_phase ? p1_lim : 0u;
  unsigned p2_rows = n_vocab - p2_off;

  if (two_phase) {
    unsigned p1_per = (p1_lim / nw) & ~15u;
    unsigned p1_s = tid * p1_per;
    unsigned p1_e = (tid + 1u == nw) ? p1_lim : (p1_s + p1_per);
    for (unsigned s = p1_s; s < p1_e; s += 128u) {
      unsigned e = s + 128u;
      if (e > p1_e)
        e = p1_e;
      uint64_t skip_now = moe_lm_cur_skip_mask();
      unsigned shared_lim = moe_lm_effective_cur_n(
          __atomic_load_n(&moe_spec_lm_active_limit, __ATOMIC_RELAXED),
          skip_now);
      if (shared_lim < cur_n)
        cur_n = shared_lim;
      if (cur_n == 0u)
        break;
      moe_lm_spec_scan_range(lm, base, row_bytes, s, e, ignore_eos, slot0,
                             skip_now, &cur_n, local_best_id, local_best_v,
                             local_found, local_nan);
    }
  }

  int did_static = 0;
  unsigned start, end;
  unsigned align =
      (lm.type == GGML_TYPE_F32 || lm.type == GGML_TYPE_F16) ? 1u : 4u;
  unsigned p2_chunk = two_phase ? 256u : 512u;
  while (smp_next_range(tid, p2_rows, align, p2_chunk, &did_static, &start,
                        &end)) {
    unsigned rs = p2_off + start;
    unsigned re = p2_off + end;
    unsigned step = (p_start < p_end && cur_n > 1u) ? 128u : (re - rs);
    for (unsigned s = rs; s < re; s += step) {
      unsigned e = s + step;
      if (e > re)
        e = re;
      uint64_t skip_now = moe_lm_cur_skip_mask();
      unsigned shared_lim = moe_lm_effective_cur_n(
          __atomic_load_n(&moe_spec_lm_active_limit, __ATOMIC_RELAXED),
          skip_now);
      if (shared_lim < cur_n)
        cur_n = shared_lim;
      if (cur_n == 0u)
        break;
      moe_lm_spec_scan_range(lm, base, row_bytes, s, e, ignore_eos, slot0,
                             skip_now, &cur_n, local_best_id, local_best_v,
                             local_found, local_nan);
    }
    if (cur_n == 0u)
      break;
  }

  uint64_t final_skip = moe_lm_cur_skip_mask();
  while (__atomic_exchange_n(&mv_argmax_lock, 1u, __ATOMIC_ACQUIRE)) {
#ifndef AIAH_HOST_TEST
    __asm__ volatile("pause");
#endif
  }
  unsigned merge_n = moe_lm_effective_cur_n(
      __atomic_load_n(&moe_spec_lm_active_limit, __ATOMIC_RELAXED),
      final_skip);
  if (merge_n > cur_n)
    merge_n = cur_n;
  for (unsigned b = 0u; b < merge_n; b++) {
    if ((final_skip >> b) & 1ull)
      continue;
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

// Compact ASCII/shortlist 1-token LM head for Top-2 self-speculative drafting
// (zero extra weights: scans base rows [0 .. min(8192, n_vocab)) + up to 512
// dynamic prompt/output/EOS token IDs, tracking exact top-2 logit margin).
static inline void moe_top2_update(unsigned *best_id, float *best_val,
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

__attribute__((noinline)) static void
moe_lm_head_shortlist_1tok_direct(unsigned tid, Tensor lm, int ignore_eos) {
  unsigned nw = ap_workers + 1u;
  unsigned n_vocab = lm.rows;
  unsigned p1_rows =
      n_vocab < MOE_DRAFT_SHORTLIST_BASE ? n_vocab : MOE_DRAFT_SHORTLIST_BASE;
  unsigned local_best_id = 0u;
  float local_best_val = -1e30f;
  float local_second_val = -1e30f;
  unsigned local_found = 0u;
  int did_static = 0;
  unsigned start, end;
  unsigned align =
      (lm.type == GGML_TYPE_F32 || lm.type == GGML_TYPE_F16) ? 1u : 4u;

  while (smp_next_range(tid, p1_rows, align, 256u, &did_static, &start, &end)) {
    for (unsigned s = start; s < end; s += 64u) {
      unsigned e = s + 64u;
      if (e > end)
        e = end;
      float lbuf[64] __attribute__((aligned(64)));
      moe_matvec_rows_1tok_dst(lm, s, e, moe_normed[0], lbuf);
      unsigned cnt = e - s;
      for (unsigned k = 0u; k < cnt; k++) {
        float v = lbuf[k];
        if (v != v)
          continue;
        unsigned id = s + k;
        if (ignore_eos && model_end_of_generation(id))
          continue;
        moe_top2_update(&local_best_id, &local_best_val, &local_second_val,
                        &local_found, id, v);
      }
    }
  }

  unsigned dyn_n = moe_draft_dyn_count;
  unsigned per = (dyn_n + nw - 1u) / nw;
  unsigned ds = tid * per;
  unsigned de = ds + per;
  if (de > dyn_n)
    de = dyn_n;
  for (unsigned i = ds; i < de; i++) {
    unsigned id = moe_draft_dyn_ids[i];
    if (id >= n_vocab || (ignore_eos && model_end_of_generation(id)))
      continue;
    float v = 0.0f;
    moe_matvec_rows_1tok_dst(lm, id, id + 1u, moe_normed[0], &v);
    if (v != v)
      continue;
    moe_top2_update(&local_best_id, &local_best_val, &local_second_val,
                    &local_found, id, v);
  }

  moe_draft_tid_best_id[tid] = local_best_id;
  moe_draft_tid_best_val[tid] = local_best_val;
  moe_draft_tid_second_val[tid] = local_second_val;
  moe_draft_tid_found[tid] = local_found;
}

static unsigned moe_draft_lm_reduce_top2(float *margin_out) {
  unsigned nw = ap_workers + 1u;
  unsigned best_id = 0u;
  float best_val = -1e30f;
  float second_val = -1e30f;
  unsigned found = 0u;
  for (unsigned t = 0u; t < nw; t++) {
    unsigned tf = moe_draft_tid_found[t];
    if (!tf)
      continue;
    moe_top2_update(&best_id, &best_val, &second_val, &found,
                    moe_draft_tid_best_id[t], moe_draft_tid_best_val[t]);
    if (tf >= 2u) {
      float sv = moe_draft_tid_second_val[t];
      if (found == 1u || sv > second_val) {
        second_val = sv;
        found = 2u;
      }
    }
  }
  if (margin_out) {
    *margin_out =
        (found >= 2u)
            ? (best_val > second_val ? (best_val - second_val) : 0.0f)
            : 10.0f;
  }
  return found ? best_id : moe_n_vocab;
}

// ---------------------------------------------------------------------------
// Persistent single-epoch MoE forward worker (1 run_parallel_tid across all
// layers + router + fused experts + shared expert + 1-tok/spec/draft LM head).
// ---------------------------------------------------------------------------
typedef struct {
  const unsigned *tokens;
  unsigned batch_n;
  unsigned start_pos;
  int mode; // 0 = layers only, 1 = 1-tok LM, 2 = spec LM, 3 = top-2 draft LM
  unsigned single_lm_slot;
  unsigned draft_top_k;
  int draft_ignore_eos;
  const MultiReqSpecPlan *multireq_plan;
} MoeBatchCtx;

static MoeBatchCtx moe_batch_ctx;
static uint32_t moe_layer_coop_end;
static float moe_sh_gates[MOE_MAX_BATCH_MODEL];

static void moe_forward_batch_worker(unsigned tid) {
  unsigned sense = 0u;
  const MultiReqSpecPlan *mr_plan = moe_batch_ctx.multireq_plan;
  const unsigned *tokens = moe_batch_ctx.tokens;
  unsigned batch_n = moe_batch_ctx.batch_n;
  unsigned start_pos = moe_batch_ctx.start_pos;
  unsigned mr_shared_p = mr_plan ? mr_plan->shared_prefix_len : 0u;
  size_t slot_kv_head_stride =
      mr_plan ? ((size_t)moe_slot_max_tokens * moe_head_dim) : 0u;
  int mode = moe_batch_ctx.mode;
  unsigned hidden = moe_hidden;
  unsigned head_dim = moe_head_dim;
  unsigned n_heads = moe_n_heads;
  unsigned n_kv = moe_n_kv_heads;
  unsigned q_dim = moe_q_dim;
  unsigned kv_dim = moe_kv_dim;
  unsigned n_experts = moe_n_experts;
  unsigned top_k = moe_top_k;
  unsigned eff_top_k =
      (mode == 3 && moe_batch_ctx.draft_top_k > 0u &&
       moe_batch_ctx.draft_top_k < top_k)
          ? moe_batch_ctx.draft_top_k
          : top_k;
  unsigned half = moe_rope_dim / 2u;
  unsigned group_sz = n_heads / n_kv;
  size_t kv_head_stride = (size_t)moe_active_context * head_dim;
  size_t rank_stride = (size_t)hidden + 16u;
  float attn_scale = 1.0f / root((float)head_dim);
  float *scores = moe_scores + (size_t)tid * moe_active_context;

  if (tid == 0u && mode != 3) {
    moe_last_batch_max_unique = 0u;
    moe_last_batch_sum_unique = 0u;
  }
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
    if (b >= batch_n)
      break;
    if (tokens[b] >= moe_n_vocab)
      fail();
    moe_dequant_row(moe_embeddings, tokens[b], moe_x[b]);
    unsigned pos = mr_plan ? mr_plan->positions[b] : (start_pos + b);
    for (unsigned d = 0u; d < half; d++) {
      sincos_f((double)pos * (double)moe_rope_inv_freq[d], &moe_rope_sin[b][d],
               &moe_rope_cos[b][d]);
    }
  }
  smp_barrier_reset(&sense);

  for (unsigned il = 0u; il < moe_n_layers; il++) {
    const MoeLayer *l = &moe_layers[il];
    unsigned ffn_dim = l->ffn_gate_exps.rows;

    // 1. Parallel pre-attention RMSNorm + fused QKV input preparation.
    const float *an_w = tensor_f32(l->attn_norm);
    const Tensor qkv_ts[3] = {l->attn_q, l->attn_k, l->attn_v};
    float *const qkv_outs[3] = {moe_scratch.attn.q[0], moe_scratch.attn.k[0],
                                moe_scratch.attn.v[0]};
    const unsigned qkv_strides[3] = {MOE_MAX_HIDDEN, MOE_MAX_HIDDEN,
                                     MOE_MAX_HIDDEN};
    for (;;) {
      unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (b >= batch_n)
        break;
      rms_norm(moe_normed[b], moe_x[b], an_w, hidden, moe_rms_eps);
      moe_prepare_multi_slot(qkv_ts, 3u, moe_normed[b], b, batch_n);
    }
    smp_barrier_reset(&sense);

    // 2. Fused Q, K, V projection (1 barrier for all 3 matrices).
    moe_matvec_multi_direct(tid, 3u, qkv_ts, moe_normed[0], MOE_MAX_HIDDEN,
                            qkv_outs, qkv_strides, batch_n);
    smp_barrier_reset(&sense);

    // 3. Parallel QKV biases + QK-norm + RoPE + FP16 KV-store.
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
    if (!mr_plan && batch_n == 1u && ap_workers >= 1u) {
      // Split Q-path (tid == 0) and KV-path (tid == 1) concurrently for 1-tok.
      if (tid == 0u) {
        float *q_tok = moe_scratch.attn.q[0];
        if (qb)
          moe_add_inplace(q_tok, qb, q_dim);
        if (qn) {
          if (l->attn_q_norm.width == q_dim) {
            rms_norm(q_tok, q_tok, qn, q_dim, moe_rms_eps);
          } else if (l->attn_q_norm.width == head_dim) {
            for (unsigned h = 0u; h < n_heads; h++)
              rms_norm(q_tok + (size_t)h * head_dim,
                       q_tok + (size_t)h * head_dim, qn, head_dim, moe_rms_eps);
          } else {
            fail();
          }
        }
        const float *cos_t = moe_rope_cos[0];
        const float *sin_t = moe_rope_sin[0];
        for (unsigned h = 0u; h < n_heads; h++)
          moe_apply_rope_vec(q_tok + (size_t)h * head_dim, cos_t, sin_t);
      } else if (tid == 1u) {
        float *k_tok = moe_scratch.attn.k[0];
        float *v_tok = moe_scratch.attn.v[0];
        if (kb)
          moe_add_inplace(k_tok, kb, kv_dim);
        if (vb)
          moe_add_inplace(v_tok, vb, kv_dim);
        if (kn) {
          if (l->attn_k_norm.width == kv_dim) {
            rms_norm(k_tok, k_tok, kn, kv_dim, moe_rms_eps);
          } else if (l->attn_k_norm.width == head_dim) {
            for (unsigned kvh = 0u; kvh < n_kv; kvh++)
              rms_norm(k_tok + (size_t)kvh * head_dim,
                       k_tok + (size_t)kvh * head_dim, kn, head_dim,
                       moe_rms_eps);
          } else {
            fail();
          }
        }
        const float *cos_t = moe_rope_cos[0];
        const float *sin_t = moe_rope_sin[0];
        for (unsigned kvh = 0u; kvh < n_kv; kvh++) {
          float *kh = k_tok + (size_t)kvh * head_dim;
          const float *vh = v_tok + (size_t)kvh * head_dim;
          moe_apply_rope_vec(kh, cos_t, sin_t);
          uint16_t *kd = moe_kv_k[il] + (size_t)kvh * kv_head_stride +
                         (size_t)start_pos * head_dim;
          uint16_t *vd = moe_kv_v[il] + (size_t)kvh * kv_head_stride +
                         (size_t)start_pos * head_dim;
          moe_f32_to_f16(kd, kh, head_dim);
          moe_f32_to_f16(vd, vh, head_dim);
        }
      }
    } else {
      for (;;) {
        unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (b >= batch_n)
          break;
        unsigned pos = mr_plan ? mr_plan->positions[b] : (start_pos + b);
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
              rms_norm(q_tok + (size_t)h * head_dim,
                       q_tok + (size_t)h * head_dim, qn, head_dim, moe_rms_eps);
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
                       k_tok + (size_t)kvh * head_dim, kn, head_dim,
                       moe_rms_eps);
          } else {
            fail();
          }
        }
        const float *cos_t = moe_rope_cos[b];
        const float *sin_t = moe_rope_sin[b];
        for (unsigned h = 0u; h < n_heads; h++)
          moe_apply_rope_vec(q_tok + (size_t)h * head_dim, cos_t, sin_t);
        if (mr_plan) {
          unsigned r_tok = mr_plan->req_of_tok[b];
          unsigned sidx = mr_plan->slot_ids[r_tok] - 1u;
          unsigned rel_pos = pos - mr_shared_p;
          for (unsigned kvh = 0u; kvh < n_kv; kvh++) {
            float *kh = k_tok + (size_t)kvh * head_dim;
            const float *vh = v_tok + (size_t)kvh * head_dim;
            moe_apply_rope_vec(kh, cos_t, sin_t);
            uint16_t *kd = moe_slot_kv_k[sidx][il] +
                           (size_t)kvh * slot_kv_head_stride +
                           (size_t)rel_pos * head_dim;
            uint16_t *vd = moe_slot_kv_v[sidx][il] +
                           (size_t)kvh * slot_kv_head_stride +
                           (size_t)rel_pos * head_dim;
            moe_f32_to_f16(kd, kh, head_dim);
            moe_f32_to_f16(vd, vh, head_dim);
          }
        } else {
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
      }
    }
    smp_barrier_reset(&sense);

    // 4. Parallel causal attention across all (token, head) pairs.
    {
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
        const uint16_t *kb_p = moe_kv_k[il] + (size_t)kvh * kv_head_stride;
        const uint16_t *vb_p = moe_kv_v[il] + (size_t)kvh * kv_head_stride;
        if (mr_plan) {
          unsigned r_tok = mr_plan->req_of_tok[b];
          unsigned sidx = mr_plan->slot_ids[r_tok] - 1u;
          const uint16_t *k_priv =
              moe_slot_kv_k[sidx][il] + (size_t)kvh * slot_kv_head_stride;
          const uint16_t *v_priv =
              moe_slot_kv_v[sidx][il] + (size_t)kvh * slot_kv_head_stride;
          moe_attn_head_compute_split(qh, kb_p, vb_p, k_priv, v_priv,
                                      mr_shared_p, mr_plan->positions[b],
                                      head_dim, attn_scale, scores, oh);
        } else {
          moe_attn_head_compute(qh, kb_p, vb_p, start_pos + b, head_dim,
                                attn_scale, scores, oh);
        }
      }
    }
    smp_barrier_reset(&sense);

    // 5. Parallel prep + attn_output projection.
    for (;;) {
      unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (b >= batch_n)
        break;
      moe_prepare_slot_for_type(l->attn_output.type,
                                moe_scratch.attn.attended[b], b,
                                l->attn_output.width, batch_n);
    }
    smp_barrier_reset(&sense);

    moe_matvec_direct(tid, l->attn_output, moe_scratch.attn.attended[0],
                      MOE_MAX_HIDDEN, moe_tmp[0], MOE_MAX_HIDDEN, batch_n);
    smp_barrier_reset(&sense);

    // 6. Parallel residual add + pre-FFN RMSNorm + ONCE-per-layer Q8_0_4x8
    //    input prep for ALL routed experts + optional router quantization.
    int can_local = moe_type_supports_local_q8_0(l->ffn_gate_exps.type) &&
                    moe_type_supports_local_q8_0(l->ffn_up_exps.type) &&
                    moe_type_supports_local_q8_0(l->ffn_down_exps.type);
    const float *fn_w = tensor_f32(l->ffn_norm);
    for (;;) {
      unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (b >= batch_n)
        break;
      moe_add_inplace(moe_x[b], moe_tmp[b], hidden);
      rms_norm(moe_normed[b], moe_x[b], fn_w, hidden, moe_rms_eps);
      if (can_local) {
        prepare_q8_0_4x8_into(moe_normed[b], act_q8_0_batch[b],
                              act_q8_0_4x8_batch[b], act_q8_0_scale_batch[b],
                              act_q8_0_xsum_batch[b], hidden);
      }
      if (l->ffn_gate_inp.type != GGML_TYPE_F32 &&
          l->ffn_gate_inp.type != GGML_TYPE_F16 &&
          !(can_local && (l->ffn_gate_inp.type == GGML_TYPE_Q4_0 ||
                          l->ffn_gate_inp.type == GGML_TYPE_Q4_0_4X8))) {
        moe_prepare_slot_for_type(l->ffn_gate_inp.type, moe_normed[b], b,
                                  hidden, batch_n);
      }
    }
    smp_barrier_reset(&sense);

    // 7. Inline 64-row F32 (or F16/quantized) router without an epoch exit.
    moe_matvec_direct(tid, l->ffn_gate_inp, moe_normed[0], MOE_MAX_HIDDEN,
                      moe_router_logits[0], MOE_MAX_EXPERTS, batch_n);
    smp_barrier_reset(&sense);

    if (tid == 0u) {
      const float *rbias = l->ffn_gate_inp_b.width
                               ? tensor_f32(l->ffn_gate_inp_b)
                               : (const float *)0;
      moe_route_batch(moe_router_logits[0], MOE_MAX_EXPERTS, rbias,
                      &moe_router_cfg, batch_n, &moe_route_res);
      if (eff_top_k < top_k) {
        // Rescale kept top-2 expert weights to match full top-K residual mass
        // (works identically for both OLMoE unnormalized softmax and Qwen-MoE
        // normalized top-K weights).
        for (unsigned b = 0u; b < batch_n; b++) {
          float w_full = 0.0f;
          for (unsigned r = 0u; r < top_k; r++)
            w_full += moe_route_res.expert_weights[b][r];
          float w_sub = 0.0f;
          for (unsigned r = 0u; r < eff_top_k; r++)
            w_sub += moe_route_res.expert_weights[b][r];
          if (w_sub > 0.0f) {
            float scale = w_full / w_sub;
            for (unsigned r = 0u; r < eff_top_k; r++)
              moe_route_res.expert_weights[b][r] *= scale;
          }
        }
      }
      moe_group_tokens_sorted(&moe_route_res, batch_n, n_experts, eff_top_k,
                              &moe_expert_grp);
      if (mode != 3) {
        if (moe_expert_grp.n_active > moe_last_batch_max_unique)
          moe_last_batch_max_unique = moe_expert_grp.n_active;
        moe_last_batch_sum_unique += moe_expert_grp.n_active;
      }
      moe_total_expert_loads += (uint64_t)moe_expert_grp.n_active;
      moe_total_routed_evals += (uint64_t)batch_n * (uint64_t)eff_top_k;

      uint32_t n_active = moe_expert_grp.n_active;
      uint32_t coop_end = n_active;
      if (can_local) {
        uint32_t first_le8 = 0u;
        while (first_le8 < n_active &&
               moe_expert_grp.group_count
                       [moe_expert_grp.active_experts[first_le8]] > 8u) {
          first_le8++;
        }
        uint32_t n_le8 = n_active - first_le8;
        if (n_le8 > 0u && (n_le8 >= ap_workers + 1u || !ap_workers))
          coop_end = first_le8;
      }
      moe_layer_coop_end = coop_end;
    }
    smp_barrier_reset(&sense);

    // 8. Execute routed experts:
    //    - [0 .. coop_end): cooperative multi-vCPU (m > 8 or non-Q8_0 types)
    //      with fused Gate+Up+SwiGLU+Q8_0_4x8 (zero gather copy on can_local).
    //    - [coop_end .. n_active): 1-barrier expert-parallel pool for ALL
    //      1 <= m <= 8 experts with 32-row L1d strips.
    uint32_t n_active = moe_expert_grp.n_active;
    uint32_t coop_end = moe_layer_coop_end;

    if (can_local) {
      if (coop_end < n_active) {
        moe_experts_local_direct(tid, l, coop_end, n_active, eff_top_k);
        smp_barrier_reset(&sense);
      }
      for (uint32_t ai = 0u; ai < coop_end; ai++) {
        uint32_t e = moe_expert_grp.active_experts[ai];
        uint16_t off = moe_expert_grp.group_offset[e];
        uint16_t m = moe_expert_grp.group_count[e];
        Tensor t_gate = tensor3d_slice(&l->ffn_gate_exps, e);
        Tensor t_up = tensor3d_slice(&l->ffn_up_exps, e);
        Tensor t_down = tensor3d_slice(&l->ffn_down_exps, e);

        const int8_t *xin_p[MOE_MAX_BATCH_MODEL];
        const Q8_0_4x8Blk *x4x8_p[MOE_MAX_BATCH_MODEL];
        const float *sin_p[MOE_MAX_BATCH_MODEL];
        const int32_t *xsin_p[MOE_MAX_BATCH_MODEL];
        const int8_t *dn_x_p[MOE_MAX_BATCH_MODEL];
        const Q8_0_4x8Blk *dn_x4x8_p[MOE_MAX_BATCH_MODEL];
        const float *dn_s_p[MOE_MAX_BATCH_MODEL];
        const int32_t *dn_xs_p[MOE_MAX_BATCH_MODEL];
        for (unsigned j = 0u; j < m; j++) {
          uint32_t b = moe_expert_grp.tok_idx[off + j];
          xin_p[j] = act_q8_0_batch[b];
          x4x8_p[j] = act_q8_0_4x8_batch[b];
          sin_p[j] = act_q8_0_scale_batch[b];
          xsin_p[j] = act_q8_0_xsum_batch[b];
          dn_x_p[j] = moe_down_q8[j];
          dn_x4x8_p[j] = moe_down_q8_4x8[j];
          dn_s_p[j] = moe_down_q8_scale[j];
          dn_xs_p[j] = moe_down_q8_xsum[j];
        }

        // Fused Gate + Up + SwiGLU + Q8_0_4x8 into moe_down_q8* (1 barrier!).
        {
          int did_static = 0;
          unsigned r0, r1;
          while (smp_next_range(tid, ffn_dim, 32u, 64u, &did_static, &r0, &r1)) {
            for (unsigned s = r0; s < r1; s += 32u) {
              unsigned er = s + 32u;
              if (er > r1)
                er = r1;
              unsigned cnt = er - s;
              moe_matvec_local_q8_0_batch_ptrs_range_dst(
                  t_gate, s, er, m, xin_p, x4x8_p, sin_p, xsin_p,
                  moe_scratch.ffn.exp_gate[0] + s, MOE_MAX_FFN);
              moe_matvec_local_q8_0_batch_ptrs_range_dst(
                  t_up, s, er, m, xin_p, x4x8_p, sin_p, xsin_p,
                  moe_scratch.ffn.exp_up[0] + s, MOE_MAX_FFN);
              for (unsigned j = 0u; j < m; j++) {
                float *gp = moe_scratch.ffn.exp_gate[j] + s;
                const float *up = moe_scratch.ffn.exp_up[j] + s;
                moe_silu_mul(gp, gp, up, cnt);
                if (cnt == 32u) {
                  prepare_q8_0_4x8_into(gp, moe_down_q8[j] + s,
                                        moe_down_q8_4x8[j] + (s >> 5),
                                        moe_down_q8_scale[j] + (s >> 5),
                                        moe_down_q8_xsum[j] + (s >> 5), 32u);
                }
              }
            }
          }
        }
        smp_barrier_reset(&sense);

        // Down projection + direct scatter to moe_rank_out (1 barrier!).
        {
          int did_static = 0;
          unsigned r0, r1;
          while (smp_next_range(tid, hidden, 32u, 64u, &did_static, &r0, &r1)) {
            moe_matvec_local_q8_0_batch_ptrs_range_dst(
                t_down, r0, r1, m, dn_x_p, dn_x4x8_p, dn_s_p, dn_xs_p,
                moe_scratch.ffn.exp_down[0] + r0, MOE_MAX_HIDDEN);
            unsigned cnt = r1 - r0;
            for (unsigned j = 0u; j < m; j++) {
              uint32_t b = moe_expert_grp.tok_idx[off + j];
              uint32_t r = moe_expert_grp.tok_rank[off + j];
              float *dst =
                  moe_rank_out + ((size_t)b * eff_top_k + r) * rank_stride + r0;
              memcpy(dst, moe_scratch.ffn.exp_down[j] + r0,
                     (size_t)cnt * sizeof(float));
            }
          }
        }
        smp_barrier_reset(&sense);
      }
    } else {
      // Non-Q8_0 experts (Q6_K / Q4_K / F16 / F32): cooperative inside single
      // epoch with fused Gate+Up+SwiGLU and direct scatter.
      for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t e = moe_expert_grp.active_experts[ai];
        uint16_t off = moe_expert_grp.group_offset[e];
        uint16_t m = moe_expert_grp.group_count[e];
        Tensor t_gate = tensor3d_slice(&l->ffn_gate_exps, e);
        Tensor t_up = tensor3d_slice(&l->ffn_up_exps, e);
        Tensor t_down = tensor3d_slice(&l->ffn_down_exps, e);
        const Tensor gu_ts[2] = {t_gate, t_up};

        for (;;) {
          unsigned j = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
          if (j >= m)
            break;
          uint32_t b = moe_expert_grp.tok_idx[off + j];
          memcpy(moe_scratch.ffn.gather_in[j], moe_normed[b],
                 (size_t)hidden * sizeof(float));
          moe_prepare_multi_slot(gu_ts, 2u, moe_scratch.ffn.gather_in[j], j, m);
        }
        smp_barrier_reset(&sense);

        {
          int did_static = 0;
          unsigned r0, r1;
          while (smp_next_range(tid, ffn_dim, 64u, 64u, &did_static, &r0, &r1)) {
            moe_matvec_range_direct(t_gate, r0, r1,
                                    moe_scratch.ffn.gather_in[0],
                                    MOE_MAX_HIDDEN, moe_scratch.ffn.exp_gate[0],
                                    0u, MOE_MAX_FFN, m);
            moe_matvec_range_direct(t_up, r0, r1, moe_scratch.ffn.gather_in[0],
                                    MOE_MAX_HIDDEN, moe_scratch.ffn.exp_up[0],
                                    0u, MOE_MAX_FFN, m);
            unsigned cnt = r1 - r0;
            for (unsigned j = 0u; j < m; j++) {
              moe_silu_mul(moe_scratch.ffn.exp_gate[j] + r0,
                           moe_scratch.ffn.exp_gate[j] + r0,
                           moe_scratch.ffn.exp_up[j] + r0, cnt);
            }
          }
        }
        smp_barrier_reset(&sense);

        for (;;) {
          unsigned j = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
          if (j >= m)
            break;
          moe_prepare_slot_for_type(t_down.type, moe_scratch.ffn.exp_gate[j], j,
                                    ffn_dim, m);
        }
        smp_barrier_reset(&sense);

        {
          int did_static = 0;
          unsigned r0, r1;
          unsigned align =
              (t_down.type == GGML_TYPE_F32 || t_down.type == GGML_TYPE_F16)
                  ? 1u
                  : 4u;
          while (
              smp_next_range(tid, hidden, align, 64u, &did_static, &r0, &r1)) {
            moe_matvec_range_direct(t_down, r0, r1, moe_scratch.ffn.exp_gate[0],
                                    MOE_MAX_FFN, moe_scratch.ffn.exp_down[0],
                                    0u, MOE_MAX_HIDDEN, m);
            unsigned cnt = r1 - r0;
            for (unsigned j = 0u; j < m; j++) {
              uint32_t b = moe_expert_grp.tok_idx[off + j];
              uint32_t r = moe_expert_grp.tok_rank[off + j];
              float *dst =
                  moe_rank_out + ((size_t)b * eff_top_k + r) * rank_stride + r0;
              memcpy(dst, moe_scratch.ffn.exp_down[j] + r0,
                     (size_t)cnt * sizeof(float));
            }
          }
        }
        smp_barrier_reset(&sense);
      }
    }

    // 9. Optional shared expert (with optional sigmoid gate) inside epoch.
    const float *shared_ptr = (const float *)0;
    if (l->ffn_gate_shexp.width != 0u) {
      unsigned sh_dim = l->ffn_gate_shexp.rows;
      const Tensor sh_ts[2] = {l->ffn_gate_shexp, l->ffn_up_shexp};
      for (;;) {
        unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (b >= batch_n)
          break;
        moe_prepare_multi_slot(sh_ts, 2u, moe_normed[b], b, batch_n);
      }
      smp_barrier_reset(&sense);

      {
        int did_static = 0;
        unsigned r0, r1;
        while (smp_next_range(tid, sh_dim, 64u, 64u, &did_static, &r0, &r1)) {
          moe_matvec_range_direct(l->ffn_gate_shexp, r0, r1, moe_normed[0],
                                  MOE_MAX_HIDDEN, moe_scratch.ffn.exp_gate[0],
                                  0u, MOE_MAX_FFN, batch_n);
          moe_matvec_range_direct(l->ffn_up_shexp, r0, r1, moe_normed[0],
                                  MOE_MAX_HIDDEN, moe_scratch.ffn.exp_up[0], 0u,
                                  MOE_MAX_FFN, batch_n);
          unsigned cnt = r1 - r0;
          for (unsigned b = 0u; b < batch_n; b++) {
            moe_silu_mul(moe_scratch.ffn.exp_gate[b] + r0,
                         moe_scratch.ffn.exp_gate[b] + r0,
                         moe_scratch.ffn.exp_up[b] + r0, cnt);
          }
        }
      }
      smp_barrier_reset(&sense);

      for (;;) {
        unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
        if (b >= batch_n)
          break;
        moe_prepare_slot_for_type(l->ffn_down_shexp.type,
                                  moe_scratch.ffn.exp_gate[b], b, sh_dim,
                                  batch_n);
      }
      smp_barrier_reset(&sense);

      moe_matvec_direct(tid, l->ffn_down_shexp, moe_scratch.ffn.exp_gate[0],
                        MOE_MAX_FFN, moe_scratch.ffn.shared_out[0],
                        MOE_MAX_HIDDEN, batch_n);
      smp_barrier_reset(&sense);

      if (l->ffn_gate_inp_shexp.width != 0u) {
        if (l->ffn_gate_inp_shexp.type != GGML_TYPE_F32 &&
            l->ffn_gate_inp_shexp.type != GGML_TYPE_F16) {
          for (;;) {
            unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
            if (b >= batch_n)
              break;
            moe_prepare_slot_for_type(l->ffn_gate_inp_shexp.type, moe_normed[b],
                                      b, hidden, batch_n);
          }
          smp_barrier_reset(&sense);
        }
        if (tid == 0u) {
          moe_matvec_range_direct(l->ffn_gate_inp_shexp, 0u,
                                  l->ffn_gate_inp_shexp.rows, moe_normed[0],
                                  MOE_MAX_HIDDEN, moe_sh_gates, 0u, 1u,
                                  batch_n);
        }
        smp_barrier_reset(&sense);
        for (;;) {
          unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
          if (b >= batch_n)
            break;
          float sg = sigmoid_f(moe_sh_gates[b]);
          float *so = moe_scratch.ffn.shared_out[b];
          for (unsigned i = 0u; i < hidden; i++)
            so[i] *= sg;
        }
        smp_barrier_reset(&sense);
      }
      shared_ptr = moe_scratch.ffn.shared_out[0];
    }

    // 10. Parallel deterministic 0-ULP rank-ordered reduction + residual add.
    for (;;) {
      unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (b >= batch_n)
        break;
      const float *srow = shared_ptr ? moe_scratch.ffn.shared_out[b]
                                     : (const float *)0;
      moe_weighted_reduce_tok_b(b, srow, eff_top_k, hidden, rank_stride,
                                moe_tmp[b]);
      moe_add_inplace(moe_x[b], moe_tmp[b], hidden);
    }
    smp_barrier_reset(&sense);
  }

  // 11. Inline LM head inside the SAME epoch (0 extra epoch dispatches).
  if (mode == 1) {
    Tensor lm = moe_lm_head_tensor();
    unsigned single_slot = moe_batch_ctx.single_lm_slot;
    if (single_slot >= batch_n)
      single_slot = batch_n - 1u;
    if (tid == 0u) {
      rms_norm(moe_normed[0], moe_x[single_slot], tensor_f32(moe_output_norm),
               hidden, moe_rms_eps);
      moe_prepare_slot_for_type(lm.type, moe_normed[0], 0u, lm.width, 1u);
      model_argmax_valid = 0;
      model_argmax_id = 0u;
      model_argmax_val = -1e30f;
      model_argmax_has_nan = 0;
      mv_argmax_lock = 0u;
    }
    smp_barrier_reset(&sense);
#ifndef AIAH_HOST_TEST
    float *lm_out = model_logits_dst
                        ? model_logits_dst
                        : ((lm.type == GGML_TYPE_F32 ||
                            lm.type == GGML_TYPE_F16 ||
                            lm.type == GGML_TYPE_Q8_0)
                               ? vocab_logits
                               : (float *)0);
#else
    float *lm_out = model_logits_dst ? model_logits_dst : vocab_logits;
#endif
    moe_lm_head_1tok_direct(tid, lm, lm_out);
  } else if (mode == 2) {
    Tensor lm = moe_spec_lm_t;
    const float *on_w = tensor_f32(moe_output_norm);
    uint64_t pre_skip =
        moe_spec_lm_multireq_prune_mode ? moe_spec_lm_slot_prune : 0ull;
    for (;;) {
      unsigned b = __atomic_fetch_add(&ap_next, 1u, __ATOMIC_RELAXED);
      if (b >= batch_n)
        break;
      if ((pre_skip >> b) & 1ull)
        continue;
      rms_norm(moe_normed[b], moe_x[b], on_w, hidden, moe_rms_eps);
      moe_prepare_batch_slot_for_type(lm.type, moe_normed[b], b, lm.width);
    }
    if (tid == 0u)
      mv_argmax_lock = 0u;
    smp_barrier_reset(&sense);
    moe_lm_spec_worker(tid, &sense);
  } else if (mode == 3) {
    Tensor lm = moe_lm_head_tensor();
    if (tid == 0u) {
      rms_norm(moe_normed[0], moe_x[0], tensor_f32(moe_output_norm), hidden,
               moe_rms_eps);
      moe_prepare_slot_for_type(lm.type, moe_normed[0], 0u, lm.width, 1u);
    }
    smp_barrier_reset(&sense);
    moe_lm_head_shortlist_1tok_direct(tid, lm, moe_batch_ctx.draft_ignore_eos);
  }
}

static void model_forward(unsigned token, unsigned pos, int compute_logits) {
  if (pos >= moe_active_context)
    fail();
  moe_batch_ctx.tokens = &token;
  moe_batch_ctx.batch_n = 1u;
  moe_batch_ctx.start_pos = pos;
  moe_batch_ctx.mode = compute_logits ? 1 : 0;
  moe_batch_ctx.single_lm_slot = 0u;
  moe_batch_ctx.draft_top_k = 0u;
  moe_batch_ctx.draft_ignore_eos = 0;
  moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
  model_argmax_valid = 0;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(moe_forward_batch_worker);
}

static void model_forward_batch_ex(const unsigned *tokens, unsigned batch_n,
                                   unsigned start_pos,
                                   int compute_last_logits) {
  if (batch_n == 0u || batch_n > MOE_MAX_BATCH_MODEL ||
      start_pos + batch_n > moe_active_context)
    fail();
  moe_batch_ctx.tokens = tokens;
  moe_batch_ctx.batch_n = batch_n;
  moe_batch_ctx.start_pos = start_pos;
  moe_batch_ctx.mode = compute_last_logits ? 1 : 0;
  moe_batch_ctx.single_lm_slot = batch_n - 1u;
  moe_batch_ctx.draft_top_k = 0u;
  moe_batch_ctx.draft_ignore_eos = 0;
  moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
  model_argmax_valid = 0;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(moe_forward_batch_worker);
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
                         unsigned start_pos, unsigned *argmax_out,
                         int *nan_out, float *slot0_logits, int ignore_eos,
                         float *slot0_best_val_out) {
  if (batch_n == 0u || batch_n > MOE_MAX_BATCH_MODEL ||
      start_pos + batch_n > moe_active_context)
    fail();
  uint64_t batch_mask = (batch_n >= 64u) ? ~0ull : ((1ull << batch_n) - 1ull);
  uint64_t lm_skip = mv_lm_forced_skip_mask & batch_mask;
  mv_lm_forced_skip_mask = 0ull;
  if ((lm_skip & 1ull) != 0ull)
    slot0_logits = (float *)0;
  uint64_t unforced_mask = batch_mask & ~lm_skip;
  if (unforced_mask == 0ull) {
    moe_spec_prune_cap = 0xffffffffu;
    moe_batch_ctx.tokens = tokens;
    moe_batch_ctx.batch_n = batch_n;
    moe_batch_ctx.start_pos = start_pos;
    moe_batch_ctx.mode = 0;
    moe_batch_ctx.single_lm_slot = batch_n - 1u;
    moe_batch_ctx.draft_top_k = 0u;
    moe_batch_ctx.draft_ignore_eos = 0;
    moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
    model_argmax_valid = 0;
    mv_argmax_lock = 0u;
    ap_bar_count = 0u;
    ap_bar_sense = 0u;
    run_parallel_tid(moe_forward_batch_worker);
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
    moe_spec_prune_cap = 0xffffffffu;
    model_logits_dst = (only_slot == 0u) ? slot0_logits : (float *)0;
    model_argmax_ignore_eos = ignore_eos;
    moe_batch_ctx.tokens = tokens;
    moe_batch_ctx.batch_n = batch_n;
    moe_batch_ctx.start_pos = start_pos;
    moe_batch_ctx.mode = 1;
    moe_batch_ctx.single_lm_slot = only_slot;
    moe_batch_ctx.draft_top_k = 0u;
    moe_batch_ctx.draft_ignore_eos = 0;
    moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
    model_argmax_valid = 0;
    mv_argmax_lock = 0u;
    ap_bar_count = 0u;
    ap_bar_sense = 0u;
    run_parallel_tid(moe_forward_batch_worker);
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
          (only_slot == 0u && model_argmax_valid) ? model_argmax_val : 0.0f;
    }
    return;
  }
  Tensor lm = moe_lm_head_tensor();
  moe_batch_ctx.tokens = tokens;
  moe_batch_ctx.batch_n = batch_n;
  moe_batch_ctx.start_pos = start_pos;
  moe_batch_ctx.mode = 2;
  moe_batch_ctx.single_lm_slot = batch_n - 1u;
  moe_batch_ctx.draft_top_k = 0u;
  moe_batch_ctx.draft_ignore_eos = 0;
  moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
  moe_spec_lm_t = lm;
  moe_spec_lm_batch_n = batch_n;
  moe_spec_lm_slot0 = slot0_logits;
  moe_spec_lm_ignore_eos = ignore_eos;
  unsigned p_start = (slot0_logits == (float *)0) ? 0u : 1u;
  unsigned p_end = (batch_n > 1u) ? (batch_n - 1u) : 0u;
  if (moe_spec_prune_cap < p_end)
    p_end = moe_spec_prune_cap;
  moe_spec_prune_cap = 0xffffffffu;
  moe_spec_lm_prune_start = p_start;
  moe_spec_lm_prune_end = p_end;
  moe_spec_lm_multireq_prune_mode = (lm_skip != 0ull) ? 1 : 0;
  moe_spec_lm_active_limit = batch_n;
  moe_spec_lm_slot_prune = lm_skip;
  for (unsigned b = 0u; b < batch_n; b++) {
    moe_spec_prune_suffix_mask[b] = 0ull;
    moe_spec_draft_tok[b] = (b + 1u < batch_n) ? tokens[b + 1u] : 0u;
    moe_spec_draft_logit[b] = 0.0f;
    moe_spec_draft_valid[b] = 0;
    moe_spec_best_id[b] = 0u;
    moe_spec_best_v[b] = -1e30f;
    moe_spec_found[b] = 0;
    moe_spec_has_nan[b] = 0;
  }
  if (lm_skip != 0ull && p_start < p_end) {
    for (unsigned b = p_start; b < p_end; b++) {
      if ((lm_skip >> b) & 1ull)
        continue;
      uint64_t smask =
          (((1ull << (batch_n - 1u - b)) - 1ull) << (b + 1u)) & ~lm_skip;
      moe_spec_prune_suffix_mask[b] = smask;
    }
  }
  model_argmax_valid = 0;
  mv_argmax_lock = 0u;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(moe_forward_batch_worker);

  for (unsigned b = 0u; b < batch_n; b++) {
    if ((lm_skip >> b) & 1ull) {
      if (argmax_out)
        argmax_out[b] = (b + 1u < batch_n) ? tokens[b + 1u] : 0u;
      if (nan_out)
        nan_out[b] = 0;
    } else {
      if (argmax_out)
        argmax_out[b] = moe_spec_best_id[b];
      if (nan_out)
        nan_out[b] = moe_spec_has_nan[b];
    }
  }
  if (slot0_best_val_out) {
    *slot0_best_val_out =
        (!(lm_skip & 1ull) && moe_spec_found[0]) ? moe_spec_best_v[0] : 0.0f;
  }
}

static __attribute__((unused)) unsigned model_multireq_max_slot_tokens(void) {
  return moe_ram_cache_ready ? moe_slot_max_tokens : 0u;
}

static __attribute__((unused)) void
model_multireq_reset_slot(unsigned slot_id) {
  if (!moe_ram_cache_ready || slot_id == 0u ||
      slot_id > AIAH_MAX_CONCURRENT_REQS)
    fail();
  unsigned s = slot_id - 1u;
  size_t slot_kv_per = (size_t)moe_slot_max_tokens * moe_kv_dim * sizeof(uint16_t);
  for (unsigned il = 0u; il < moe_n_layers; il++) {
    memset(moe_slot_kv_k[s][il], 0, slot_kv_per);
    memset(moe_slot_kv_v[s][il], 0, slot_kv_per);
  }
}

static __attribute__((unused)) void
model_multireq_snapshot_dn_slot(unsigned slot_id) {
  if (!moe_ram_cache_ready || slot_id == 0u ||
      slot_id > AIAH_MAX_CONCURRENT_REQS)
    fail();
  // Pure full-attention MoE shares Slot 0's prefix KV [0 .. shared_prefix_len - 1]
  // zero-copy without recurrent state snapshots.
}

static __attribute__((unused)) void
model_multireq_spec_commit(const uint32_t *accept_counts) {
  if (!accept_counts || !moe_ram_cache_ready || moe_mrs_last_plan.n_reqs == 0u)
    fail();
  size_t slot_head_stride = (size_t)moe_slot_max_tokens * moe_head_dim;
  unsigned sp = moe_mrs_last_plan.shared_prefix_len;
  for (uint32_t r = 0u; r < moe_mrs_last_plan.n_reqs; r++) {
    uint32_t cnt = moe_mrs_last_plan.token_counts[r];
    uint32_t acc = accept_counts[r];
    if (acc > cnt)
      fail();
    if (acc == cnt)
      continue;
    unsigned s = moe_mrs_last_plan.slot_ids[r] - 1u;
    unsigned wipe_rel = (moe_mrs_last_plan.base_positions[r] - sp) + acc;
    unsigned wipe_n = cnt - acc;
    size_t row_bytes = (size_t)wipe_n * moe_head_dim * sizeof(uint16_t);
    for (unsigned il = 0u; il < moe_n_layers; il++) {
      for (unsigned kvh = 0u; kvh < moe_n_kv_heads; kvh++) {
        size_t off =
            (size_t)kvh * slot_head_stride + (size_t)wipe_rel * moe_head_dim;
        memset(moe_slot_kv_k[s][il] + off, 0, row_bytes);
        memset(moe_slot_kv_v[s][il] + off, 0, row_bytes);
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
  if (!plan || !moe_ram_cache_ready || plan->n_reqs == 0u ||
      plan->n_reqs > AIAH_MAX_CONCURRENT_REQS || plan->total_tokens == 0u ||
      plan->total_tokens > max_total ||
      plan->total_tokens > MOE_MAX_BATCH_MODEL || logits_out != (float *)0) {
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
    if ((last_pos - shared_p) >= moe_slot_max_tokens ||
        last_pos >= moe_active_context) {
      fail();
    }
  }

  unsigned total = plan->total_tokens;
  Tensor lm = moe_lm_head_tensor();
  moe_mrs_last_plan = *plan;
  for (uint32_t r = 0u; r < plan->n_reqs; r++) {
    uint32_t off = plan->token_offsets[r];
    uint32_t cnt = plan->token_counts[r];
    uint32_t base_pos = plan->base_positions[r];
    for (uint32_t j = 0u; j < cnt; j++) {
      moe_mrs_last_plan.positions[off + j] = base_pos + j;
      moe_mrs_last_plan.req_of_tok[off + j] = r;
    }
  }
  uint64_t lm_skip =
      (logits_out == (float *)0) ? batch_slots_spec_lm_skip_mask(plan) : 0ull;
  uint64_t lm_active_mask =
      (total >= 64u) ? ~0ull : ((1ull << total) - 1ull);
  int skip_all_lm = (logits_out == (float *)0) &&
                    ((lm_active_mask & ~lm_skip) == 0ull);
  moe_batch_ctx.tokens = moe_mrs_last_plan.tokens;
  moe_batch_ctx.batch_n = total;
  moe_batch_ctx.start_pos = 0u;
  moe_batch_ctx.mode = skip_all_lm ? 0 : 2;
  moe_batch_ctx.draft_top_k = 0u;
  moe_batch_ctx.draft_ignore_eos = 0;
  moe_batch_ctx.multireq_plan = &moe_mrs_last_plan;
  moe_spec_lm_t = lm;
  moe_spec_lm_batch_n = total;
  moe_spec_lm_slot0 = (float *)0;
  moe_spec_lm_ignore_eos = model_argmax_ignore_eos;
  moe_spec_lm_prune_start = 0u;
  moe_spec_lm_prune_end = 0u;
  moe_spec_lm_multireq_prune_mode = (!skip_all_lm && lm_skip != 0ull) ? 1 : 0;
  moe_spec_lm_active_limit = total;
  moe_spec_lm_slot_prune = skip_all_lm ? 0ull : lm_skip;
  for (unsigned b = 0u; b < total; b++) {
    moe_spec_prune_suffix_mask[b] = 0ull;
    moe_spec_draft_tok[b] = 0u;
    moe_spec_draft_logit[b] = 0.0f;
    moe_spec_draft_valid[b] = 0;
    moe_spec_best_id[b] = 0u;
    moe_spec_best_v[b] = -1e30f;
    moe_spec_found[b] = 0;
    moe_spec_has_nan[b] = 0;
  }
  if ((plan->reserved & AIAH_MULTIREQ_SPEC_FLAG_B3_PRUNE) != 0u) {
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
          moe_spec_prune_suffix_mask[b] = 0ull;
          continue;
        }
        moe_spec_draft_tok[b] = plan->tokens[off + j + 1u];
        moe_spec_draft_valid[b] = 0;
        moe_spec_prune_suffix_mask[b] =
            (((1ull << (cnt - 1u - j)) - 1ull) << (off + j + 1u));
        any_spec = 1;
      }
    }
    if (any_spec) {
      moe_spec_lm_multireq_prune_mode = 1;
      moe_spec_lm_prune_start = 0u;
      moe_spec_lm_prune_end = total;
    }
  }
  model_argmax_valid = 0;
  mv_argmax_lock = 0u;
  ap_bar_count = 0u;
  ap_bar_sense = 0u;
  run_parallel_tid(moe_forward_batch_worker);
  moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;

  uint32_t mask = 0u;
  uint32_t local_argmax[AIAH_MULTIREQ_MAX_DIRECT_TOTAL] = {0u};
  for (unsigned b = 0u; b < total; b++) {
    uint32_t bid = moe_spec_found[b] ? moe_spec_best_id[b] : 0u;
    local_argmax[b] = bid;
    if (argmax_out)
      argmax_out[b] = bid;
    if (moe_spec_has_nan[b])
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

// Zero-weight Top-2 Self-Speculative Drafting for Top-8 (top_k >= 4) Sparse MoE:
// runs up to `k_want` (3..4) fast draft steps routing only top-2 experts (25% of
// top-8 expert DRAM) + compact ASCII/dynamic shortlist LM head. Only writes
// temporary KV slots [start_pos .. start_pos + k_done - 1] which are completely
// overwritten by the subsequent exact top-8 target verification pass
// (`model_forward_batch_spec`), guaranteeing 100% 0-ULP bit-exact parity.
static __attribute__((unused)) unsigned
moe_self_spec_draft(unsigned cur_token, unsigned start_pos, unsigned k_want,
                    int ignore_eos, unsigned *draft_out) {
  if (moe_top_k < 4u || !k_want || !draft_out ||
      start_pos + 1u >= moe_active_context)
    return 0u;
  if (k_want > MOE_SELF_SPEC_MAX_K)
    k_want = MOE_SELF_SPEC_MAX_K;
  unsigned max_fit = moe_active_context - start_pos - 1u;
  if (k_want > max_fit)
    k_want = max_fit;
  if (!k_want)
    return 0u;

  unsigned tok = cur_token;
  unsigned k_done = 0u;
  for (unsigned d = 0u; d < k_want; d++) {
    moe_batch_ctx.tokens = &tok;
    moe_batch_ctx.batch_n = 1u;
    moe_batch_ctx.start_pos = start_pos + d;
    moe_batch_ctx.mode = 3;
    moe_batch_ctx.draft_top_k = MOE_DRAFT_TOP_K;
    moe_batch_ctx.draft_ignore_eos = ignore_eos;
    moe_batch_ctx.multireq_plan = (const MultiReqSpecPlan *)0;
    model_argmax_valid = 0;
    ap_bar_count = 0u;
    ap_bar_sense = 0u;
    run_parallel_tid(moe_forward_batch_worker);

    float margin = 0.0f;
    unsigned next_tok = moe_draft_lm_reduce_top2(&margin);
    if (next_tok >= moe_n_vocab) {
      if (k_done == 0u)
        model_spec_rollback(start_pos, 0u, 1u);
      break;
    }
    draft_out[k_done++] = next_tok;
    tok = next_tok;
    if (model_end_of_generation(next_tok))
      break;
    if (d + 1u < k_want && margin < 0.50f)
      break;
  }
  return k_done;
}

#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
#endif // AIAH_METAL_KERNEL_MOE_MODEL_C
