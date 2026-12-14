// Shared bare-metal guest runtime for Aiah.
// Selects exactly one model family at compile time (AIAH_MODEL_FAMILY) so the
// compiled ELF contains zero dead code from unused architectures or quants.
#include "config.h"
#include "core.h"
#include "quant.h"
#include "diff_trie.h"

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#include "qwen35.c"
#if AIAH_ENABLE_BATCH_PREFILL
#if AIAH_ENABLE_LEGACY_DRAFT
#include "qwen35_draft.c"
#endif
#include "qwen35_mtp.c"
#endif
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#include "gemma4.c"
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
#include "moe_model.c"
#else
#error "Unsupported AIAH_MODEL_FAMILY"
#endif

#define AIAH_ENABLE_NGRAM_SPEC                                                 \
  ((AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 ||                                  \
    AIAH_MODEL_FAMILY == AIAH_MODEL_MOE ||                                     \
    AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4) &&                                 \
   AIAH_ENABLE_BATCH_PREFILL)

#define AIAH_ENABLE_MULTIREQ                                                   \
  ((AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 ||                                  \
    AIAH_MODEL_FAMILY == AIAH_MODEL_MOE ||                                     \
    AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4) &&                                 \
   AIAH_ENABLE_BATCH_PREFILL)

#define SAMPLER_LOGITS ((float *)(uintptr_t)SAMPLER_LOGITS_BASE)
#define SAMPLER_SYNC ((volatile uint32_t *)(uintptr_t)SAMPLER_SYNC_BASE)
#define SAMPLER_ARGMAX_ID ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 4u))
#define SAMPLER_ARGMAX_MAGIC ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 8u))
#define SAMPLER_SPEC_CAP ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 12u))
#define SAMPLER_SPEC_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 16u))
#define SAMPLER_SPEC_NAN_MASK_LO ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 20u))
#define SAMPLER_DIRECT_IPC ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 24u))
#define SAMPLER_REASONING_TOKENS ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 28u))
#define SAMPLER_THINK_BYPASS ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 32u))
#define SAMPLER_BYPASS_SAMPLE_EVENTS ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 36u))
#define SAMPLER_BYPASS_SPEC_EVENTS ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 40u))
#define SAMPLER_BYPASS_SPEC_ACCEPTED ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 44u))
#define SAMPLER_SPEC_NAN_MASK_HI ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 48u))
#define SAMPLER_GRAMMAR_FORCED_MASK_LO ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 52u))
#define SAMPLER_GRAMMAR_FORCED_MASK_HI ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 56u))
#define SAMPLER_THINK_BITMAP ((const uint8_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 65536u))
#define SAMPLER_THINK_BITMAP_BITS (32768u * 8u)
#define SAMPLER_HINT_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 508u))
#define SAMPLER_HINT_TOKENS ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 512u))
#define SAMPLER_HINT_MAX 512u
#define SAMPLER_HINT_CLEAR_SENTINEL 0xffffffffu
#define SAMPLER_SPEC_ARGMAX ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 2560u))
#define SAMPLER_SPEC_DRAFT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 2816u))
#define SAMPLER_GRAMMAR_DRAFT_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 3072u))
#define SAMPLER_GRAMMAR_DRAFT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 3076u))
#define SAMPLER_GRAMMAR_DRAFT_MAX 63u
#define SAMPLER_GRAMMAR_SUBSET_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 3328u))
#define SAMPLER_GRAMMAR_SUBSET_IDS ((const uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 3332u))
#define SAMPLER_GRAMMAR_SUBSET_MAX 128u
#define SAMPLER_SHORTLIST_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 4092u))
#define SAMPLER_SHORTLIST_IDS ((const uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 4096u))
#define SAMPLER_SHORTLIST_MAX 15344u
#define SAMPLER_ARGMAX_SENTINEL 0x4152474du
#define PERSISTENT_REQ ((volatile PersistentRequest *)(uintptr_t)(SAMPLER_SYNC_BASE + 64u))
#define SAMPLER_PHASE_CYCLES_OFFSET 128u
#define SAMPLER_PHASE_CYCLES                                                   \
  ((volatile uint64_t *)(uintptr_t)(SAMPLER_SYNC_BASE +                        \
                                    SAMPLER_PHASE_CYCLES_OFFSET))

// Phase profiler slot indices at SAMPLER_PHASE_CYCLES[0..7] (+128..+191 B):
//   [0] prefill_cycles, [1] spec_verify_cycles, [2] mtp_draft_cycles,
//   [3] lm_head_cycles, [4] sampler_wait_cycles, [5] diff_trie_hits,
//   [6] diff_trie_drafted, [7] reserved.
enum {
  PHASE_IDX_PREFILL = 0u,
  PHASE_IDX_SPEC_VERIFY = 1u,
  PHASE_IDX_MTP_DRAFT = 2u,
  PHASE_IDX_LM_HEAD = 3u,
  PHASE_IDX_SAMPLER_WAIT = 4u,
  PHASE_IDX_DIFF_TRIE_HITS = 5u,
  PHASE_IDX_DIFF_TRIE_DRAFTED = 6u,
  PHASE_IDX_RESERVED = 7u,
};

_Static_assert(SAMPLER_PHASE_CYCLES_OFFSET == 128u &&
                   SAMPLER_PHASE_CYCLES_OFFSET + 64u <= 508u,
               "SAMPLER_PHASE_CYCLES must sit at +128..+191 B between PERSISTENT_REQ and SAMPLER_HINT_COUNT");
_Static_assert(SAMPLER_STREAM_PROGRESS_OFFSET == 192u &&
                   SAMPLER_STREAM_PROGRESS_OFFSET + sizeof(StreamProgressState) <= 508u,
               "StreamProgressState must sit at +192..+223 B before SAMPLER_HINT_COUNT");

static inline void phase_cycles_reset(void) {
#ifndef AIAH_HOST_TEST
  for (unsigned i = 0u; i < 8u; i++)
    __atomic_store_n(&SAMPLER_PHASE_CYCLES[i], 0ull, __ATOMIC_RELAXED);
  __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline void phase_cycles_add(unsigned idx, uint64_t delta) {
#ifndef AIAH_HOST_TEST
  uint64_t cur = __atomic_load_n(&SAMPLER_PHASE_CYCLES[idx], __ATOMIC_RELAXED);
  __atomic_store_n(&SAMPLER_PHASE_CYCLES[idx], cur + delta, __ATOMIC_RELAXED);
#else
  (void)idx;
  (void)delta;
#endif
}

typedef struct {
  uint32_t count;
  uint32_t ignore_eos;
  uint32_t sampler_enabled;
  uint32_t reuse_checkpoint;
  uint32_t save_checkpoint;
  uint32_t stop_early;
  uint32_t reuse_slot;
  uint32_t save_ram_slot;
  uint32_t save_checkpoint_2;
  uint32_t save_ram_slot_2;
  uint32_t reasoning_budget;
  uint32_t end_think_token;
  uint32_t write_logits;
  uint32_t skip_slot0;
} PersistentRequest;

_Static_assert(__builtin_offsetof(PersistentRequest, skip_slot0) == 52u,
               "PersistentRequest.skip_slot0 must sit at +52 B (+116 B from sync base)");
_Static_assert(sizeof(PersistentRequest) <= 64u,
               "PersistentRequest must fit in the 64 B slot at +64..+127 B");
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
_Static_assert(SAMPLER_GRAMMAR_DRAFT_MAX == QWEN_SPEC_ROLLBACK_SLOTS,
               "SAMPLER_GRAMMAR_DRAFT_MAX must match QWEN_SPEC_ROLLBACK_SLOTS");
#endif

static unsigned active_context;
static unsigned sampler_enabled;
static unsigned sampler_write_logits = 1u;
static unsigned reasoning_budget, end_think_token, reasoning_tokens, in_thinking;
static unsigned reuse_checkpoint, save_checkpoint;
static unsigned reuse_slot, save_ram_slot;
static unsigned save_checkpoint_2, save_ram_slot_2;
static unsigned skip_slot0;
static unsigned persistent_mode;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
static unsigned moe_self_spec_enabled;
#endif

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
static inline int token_in_safe_think_bitmap(uint32_t tok) {
  return tok < SAMPLER_THINK_BITMAP_BITS &&
         (SAMPLER_THINK_BITMAP[tok >> 3] & (uint8_t)(1u << (tok & 7u))) != 0u;
}
#endif

static unsigned select_token(unsigned ignore_eos, unsigned use_sampler) {
  unsigned n_vocab = model_vocab_size();
  if (!use_sampler && in_thinking && end_think_token > 0u &&
      end_think_token < n_vocab && reasoning_tokens >= reasoning_budget) {
    in_thinking = 0u;
    return end_think_token;
  }
  unsigned best = 0;
  int has_nan = 0;
  if (model_argmax_valid) {
    // LM head wrote logits directly into SAMPLER_LOGITS (when model_logits_dst)
    // and computed argmax + NaN detection in parallel across all vCPUs.
    best = model_argmax_id;
    has_nan = model_argmax_has_nan;
    if (use_sampler && !model_logits_dst && !has_nan) {
      SAMPLER_LOGITS[best] = model_argmax_val;
    }
  } else {
    float best_v = -1e30f;
    float second_best_v = -1e30f;
    int found_cnt = 0;
    if (use_sampler) {
      for (unsigned i = 0; i < n_vocab; i++) {
        float v = vocab_logits[i];
        SAMPLER_LOGITS[i] = v;
        if (v != v) {
          has_nan = 1;
          continue;
        }
        if (ignore_eos && model_end_of_generation(i))
          continue;
        if (found_cnt == 0 || v > best_v) {
          if (found_cnt >= 1)
            second_best_v = best_v;
          best_v = v;
          best = i;
          found_cnt = (found_cnt == 0) ? 1 : 2;
        } else if (found_cnt == 1 || v > second_best_v) {
          second_best_v = v;
          found_cnt = 2;
        }
      }
    } else {
      for (unsigned i = 0; i < n_vocab; i++) {
        float v = vocab_logits[i];
        if (v != v) {
          has_nan = 1;
          continue;
        }
        if (ignore_eos && model_end_of_generation(i))
          continue;
        if (found_cnt == 0 || v > best_v) {
          if (found_cnt >= 1)
            second_best_v = best_v;
          best_v = v;
          best = i;
          found_cnt = (found_cnt == 0) ? 1 : 2;
        } else if (found_cnt == 1 || v > second_best_v) {
          second_best_v = v;
          found_cnt = 2;
        }
      }
    }
    model_argmax_margin =
        (found_cnt >= 2 && best_v > second_best_v) ? (best_v - second_best_v)
                                                   : 0.0f;
  }
  if (!use_sampler) {
    if (in_thinking && end_think_token > 0u) {
      if (reasoning_tokens >= reasoning_budget) {
        in_thinking = 0u;
        return end_think_token;
      }
      if (best == end_think_token) {
        in_thinking = 0u;
      } else {
        reasoning_tokens++;
      }
    }
    return best;
  }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
  // Safe-think guest-local bypass for single-token sampling (including Token 0):
  // resolve pure-greedy safe <think> tokens locally with 0 VM-exits while
  // strictly preserving r_rem == 1 (reasoning_tokens + 1u < reasoning_budget - 1u).
  if (!ignore_eos && !has_nan && in_thinking && end_think_token > 0u &&
      reasoning_budget > 2u && reasoning_tokens < reasoning_budget - 2u &&
      __atomic_load_n(SAMPLER_THINK_BYPASS, __ATOMIC_ACQUIRE) == 1u &&
      __atomic_load_n(SAMPLER_DIRECT_IPC, __ATOMIC_ACQUIRE) == 1u &&
      best < n_vocab && best != end_think_token &&
      !model_end_of_generation(best) && token_in_safe_think_bitmap(best)) {
    // Caller increments guest reasoning_tokens by 1; publish post-token count
    // in shared memory without double-incrementing here.
    __atomic_store_n(SAMPLER_REASONING_TOKENS, reasoning_tokens + 1u,
                     __ATOMIC_RELEASE);
    __atomic_store_n(
        SAMPLER_BYPASS_SAMPLE_EVENTS,
        __atomic_load_n(SAMPLER_BYPASS_SAMPLE_EVENTS, __ATOMIC_RELAXED) + 1u,
        __ATOMIC_RELEASE);
    return best;
  }
#endif
  *SAMPLER_ARGMAX_ID = best;
  *SAMPLER_ARGMAX_MAGIC =
      (!has_nan && !ignore_eos) ? SAMPLER_ARGMAX_SENTINEL : 0u;
  if (in_thinking) {
    __atomic_store_n(SAMPLER_REASONING_TOKENS, reasoning_tokens,
                     __ATOMIC_RELEASE);
  }
  uint64_t t_wait0 = aiah_rdtsc();
  *SAMPLER_SYNC = 0xffffffffu;
#ifndef AIAH_HOST_TEST
  __asm__ volatile("mfence" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
  unsigned id = 0xffffffffu;
#ifndef AIAH_HOST_TEST
  if (__atomic_load_n(SAMPLER_DIRECT_IPC, __ATOMIC_ACQUIRE) == 1u) {
    __asm__ volatile("outl %0, %1" :: "a"((uint32_t)4u), "Nd"((uint16_t)0xf5u)
                     : "memory");
    id = __atomic_load_n(SAMPLER_SYNC, __ATOMIC_ACQUIRE);
    while (id == 0xffffffffu) {
      __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u),
                       "Nd"((uint16_t)0xf5u)
                       : "memory");
      id = __atomic_load_n(SAMPLER_SYNC, __ATOMIC_ACQUIRE);
    }
  } else
#endif
  {
    print("sample\n");
    for (;;) {
      for (unsigned spin = 0; spin < 64u; spin++) {
        id = __atomic_load_n(SAMPLER_SYNC, __ATOMIC_ACQUIRE);
        if (id != 0xffffffffu)
          break;
#ifndef AIAH_HOST_TEST
        __asm__ volatile("pause" ::: "memory");
#endif
      }
      if (id != 0xffffffffu)
        break;
#ifndef AIAH_HOST_TEST
      __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u),
                       "Nd"((uint16_t)0xf5u)
                       : "memory");
#endif
    }
  }
  phase_cycles_add(PHASE_IDX_SAMPLER_WAIT, aiah_rdtsc() - t_wait0);
  if (id >= n_vocab || (ignore_eos && model_end_of_generation(id))) {
    print(id >= n_vocab ? "guest invalid sampler token id\n"
                        : "guest sampler returned forbidden end token\n");
    fail();
  }
  return id;
}

#if AIAH_ENABLE_NGRAM_SPEC
enum {
  PERSIST_HIST_CAP = 16384,
  PERSIST_HIST_TRIM = 4096,
  NGRAM_HASH_BITS = 12,
  NGRAM_HASH_SIZE = 1u << NGRAM_HASH_BITS,
  NGRAM_HASH_MASK = NGRAM_HASH_SIZE - 1u
};
static uint32_t token_hist[MODEL_CONTEXT];
static uint32_t persist_hist[PERSIST_HIST_CAP];
static unsigned persist_len;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
static uint32_t draft_hint_toks[SAMPLER_HINT_MAX];
static unsigned draft_hint_count;
#endif
// O(1) linked hash-chains keyed on trailing 2-gram (a, b): stores start = idx + 1
// (fits in uint16_t since MODEL_CONTEXT == 32768 and PERSIST_HIST_CAP == 16384).
static uint32_t ngram_hist_head[NGRAM_HASH_SIZE];
static uint16_t ngram_hist_prev[MODEL_CONTEXT];
static uint32_t ngram_hist_gen[NGRAM_HASH_SIZE];
static uint32_t ngram_persist_head[NGRAM_HASH_SIZE];
static uint16_t ngram_persist_prev[PERSIST_HIST_CAP];
static uint32_t ngram_cur_gen = 1u;

static inline uint32_t ngram_hash2(uint32_t a, uint32_t b) {
  uint64_t x = ((uint64_t)a << 32) | (uint64_t)b;
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  return (uint32_t)x & NGRAM_HASH_MASK;
}

static inline void token_hist_reset(unsigned *hist_len_ptr) {
  *hist_len_ptr = 0u;
  ngram_cur_gen++;
  if (ngram_cur_gen == 0u) {
    memset(ngram_hist_gen, 0, sizeof(ngram_hist_gen));
    ngram_cur_gen = 1u;
  }
}

static inline void token_hist_push(unsigned *hist_len_ptr, uint32_t tok) {
  unsigned len = *hist_len_ptr;
  if (len >= MODEL_CONTEXT)
    return;
  token_hist[len] = tok;
  if (len >= 1u) {
    uint32_t h = ngram_hash2(token_hist[len - 1u], tok);
    uint32_t prev =
        (ngram_hist_gen[h] == ngram_cur_gen) ? ngram_hist_head[h] : 0u;
    ngram_hist_prev[len] = (uint16_t)prev;
    ngram_hist_head[h] = len + 1u;
    ngram_hist_gen[h] = ngram_cur_gen;
  }
  *hist_len_ptr = len + 1u;
}

static inline void persist_hist_push(uint32_t tok) {
  if (persist_len >= PERSIST_HIST_CAP) {
    unsigned keep = PERSIST_HIST_CAP - PERSIST_HIST_TRIM;
    for (unsigned i = 0; i < keep; i++)
      persist_hist[i] = persist_hist[i + PERSIST_HIST_TRIM];
    persist_len = keep;
    memset(ngram_persist_head, 0, sizeof(ngram_persist_head));
    for (unsigned i = 1u; i < persist_len; i++) {
      if (persist_hist[i - 1u] != 0xffffffffu &&
          persist_hist[i] != 0xffffffffu) {
        uint32_t h = ngram_hash2(persist_hist[i - 1u], persist_hist[i]);
        ngram_persist_prev[i] = (uint16_t)ngram_persist_head[h];
        ngram_persist_head[h] = i + 1u;
      }
    }
  }
  persist_hist[persist_len] = tok;
  if (persist_len >= 1u && persist_hist[persist_len - 1u] != 0xffffffffu &&
      tok != 0xffffffffu) {
    uint32_t h = ngram_hash2(persist_hist[persist_len - 1u], tok);
    ngram_persist_prev[persist_len] = (uint16_t)ngram_persist_head[h];
    ngram_persist_head[h] = persist_len + 1u;
  }
  persist_len++;
}

static inline void persist_hist_push_prompt_tail(const uint32_t *hist,
                                                 unsigned len) {
  persist_hist_push(0xffffffffu);
  unsigned p_tail = len > 12u ? 12u : len;
  for (unsigned p = len - p_tail; p < len; p++)
    persist_hist_push(hist[p]);
}

static unsigned search_ngram_chain(const uint32_t *pool, unsigned pool_len,
                                   uint32_t head_start,
                                   const uint16_t *prev_links,
                                   const uint32_t *query, unsigned query_len,
                                   unsigned n, unsigned window, unsigned max_k,
                                   unsigned min_k, unsigned *draft_out) {
  if (!head_start || query_len < n || pool_len < n + min_k || max_k < min_k)
    return 0;
  unsigned min_j = pool_len > window ? pool_len - window : 0u;
  unsigned n_vocab = model_vocab_size();
  const uint32_t *pat = query + (query_len - n);
  unsigned best_start = 0;
  unsigned best_k = 0;
  unsigned checked = 0;
  unsigned hops = 0;
  uint32_t start = head_start;
  while (start >= n && hops < 32u) {
    if (start + min_k > pool_len) {
      start = (uint32_t)prev_links[start - 1u];
      continue;
    }
    hops++;
    unsigned j = start - n;
    if (j < min_j)
      break;
    int match = 1;
    for (unsigned i = 0; i < n; i++) {
      if (pool[j + i] != pat[i]) {
        match = 0;
        break;
      }
    }
    if (match) {
      unsigned k = 0;
      while (k < max_k && start + k < pool_len) {
        uint32_t tok = pool[start + k];
        if (tok >= n_vocab)
          break;
        if (k >= 1u && model_end_of_generation(tok))
          break;
        k++;
        if (model_end_of_generation(tok))
          break;
      }
      if (k > best_k) {
        best_k = k;
        best_start = start;
        if (best_k >= max_k)
          break;
      }
      if (++checked >= 6u)
        break;
    }
    start = (uint32_t)prev_links[start - 1u];
  }
  if (best_k < min_k)
    return 0;
  for (unsigned i = 0; i < best_k; i++)
    draft_out[i] = pool[best_start + i];
  return best_k;
}

// Lossless O(1) hash-chain n-gram drafter calibrated by (source, match_len):
// - 10..12-gram persist_hist prompt-boundary / exact-repeat matches: checked
//   first for immediate max_k_long (up to 12 tokens) at emitted == 1
// - 5-gram matches: immediately allow max_k_long (up to 12 tokens)
// - 4-gram / active 3-gram matches: allow max_k
// - persist_hist 3-gram matches: cap to cap_weak (2..3 tokens)
// - 2-gram fallback: cap to 4 if repeated else cap_weak (2..3 tokens)
static unsigned lookup_ngram_draft(const uint32_t *hist, unsigned len,
                                   unsigned prompt_count, int neural_draft,
                                   int strict_mtp_think, unsigned max_k,
                                   unsigned max_k_long, unsigned cap_weak,
                                   unsigned *draft_out,
                                   unsigned *match_len_out,
                                   int *from_persist_out) {
  *match_len_out = 0u;
  *from_persist_out = 0;
  if (len < 2u || max_k < 1u)
    return 0;
  uint32_t a = hist[len - 2u];
  uint32_t b = hist[len - 1u];
  uint32_t h = ngram_hash2(a, b);
  uint32_t hist_head =
      (ngram_hist_gen[h] == ngram_cur_gen) ? ngram_hist_head[h] : 0u;
  uint32_t persist_head = ngram_persist_head[h];
  unsigned p_len = persist_len > 2u ? persist_len - 2u : 0u;
  unsigned k;
  if (persist_head && len >= 10u && max_k_long >= 1u) {
    unsigned n_hi = len < 12u ? len : 12u;
    for (unsigned n = n_hi; n >= 10u; n--) {
      k = search_ngram_chain(persist_hist, p_len, persist_head,
                             ngram_persist_prev, hist, len, n,
                             PERSIST_HIST_CAP, max_k_long, 1u, draft_out);
      if (k >= 1u) {
        *match_len_out = n;
        *from_persist_out = 1;
        return k;
      }
    }
  }
  unsigned min_active_k = neural_draft ? 2u : 1u;
  for (unsigned n = 5u; n >= 3u; n--) {
    if (len >= n) {
      unsigned lim_active = (n >= 5u) ? max_k_long : max_k;
      if (n == 3u && neural_draft) {
        unsigned min_3g = strict_mtp_think ? 3u : 2u;
        unsigned p_cap = prompt_count < len ? prompt_count : len;
        k = search_ngram_chain(hist, p_cap, hist_head, ngram_hist_prev, hist,
                               len, 3u, MODEL_CONTEXT, lim_active, min_3g,
                               draft_out);
        if (k >= min_3g) {
          *match_len_out = 3u;
          *from_persist_out = 0;
          return k;
        }
        return 0;
      }
      unsigned lim_persist = lim_active;
      if (n == 3u && lim_persist > cap_weak)
        lim_persist = cap_weak;
      k = search_ngram_chain(hist, len, hist_head, ngram_hist_prev, hist, len,
                             n, MODEL_CONTEXT, lim_active, min_active_k,
                             draft_out);
      if (k >= min_active_k) {
        *match_len_out = n;
        *from_persist_out = 0;
        return k;
      }
      if (lim_persist >= 1u && !(strict_mtp_think && n < 5u)) {
        unsigned min_persist_k =
            strict_mtp_think ? 4u : (neural_draft ? 2u : 1u);
        k = search_ngram_chain(persist_hist, p_len, persist_head,
                               ngram_persist_prev, hist, len, n,
                               PERSIST_HIST_CAP, lim_persist, min_persist_k,
                               draft_out);
        if (k >= min_persist_k) {
          *match_len_out = n;
          *from_persist_out = 1;
          return k;
        }
      }
    }
  }
  if (neural_draft || max_k < 2u)
    return 0;
  // O(1) 2-gram hash-chain fallback (active history first, then persistent).
  unsigned n_vocab = model_vocab_size();
  if (hist_head) {
    uint32_t first_start = 0u;
    uint32_t first_tok = 0xffffffffu;
    int repeated = 0;
    uint32_t start = hist_head;
    unsigned hops = 0;
    while (start >= 2u && hops < 8u) {
      hops++;
      if (start + 1u < len && hist[start - 2u] == a && hist[start - 1u] == b &&
          hist[start] < n_vocab) {
        if (!first_start) {
          first_start = start;
          first_tok = hist[start];
        } else if (hist[start] == first_tok) {
          repeated = 1;
          break;
        }
      }
      start = (uint32_t)ngram_hist_prev[start - 1u];
    }
    if (first_start) {
      unsigned cap_2g = repeated ? 4u : cap_weak;
      unsigned cap = max_k > cap_2g ? cap_2g : max_k;
      unsigned dk = 0u;
      while (dk < cap && first_start + dk < len) {
        uint32_t tok = hist[first_start + dk];
        if (tok >= n_vocab)
          break;
        draft_out[dk++] = tok;
        if (model_end_of_generation(tok))
          break;
      }
      if (dk >= 2u) {
        *match_len_out = 2u;
        *from_persist_out = 0;
        return dk;
      }
    }
  }
  if (persist_head) {
    uint32_t first_start = 0u;
    uint32_t first_tok = 0xffffffffu;
    int repeated = 0;
    uint32_t pstart = persist_head;
    unsigned hops = 0;
    while (pstart >= 2u && hops < 8u) {
      hops++;
      if (pstart + 1u < p_len && persist_hist[pstart - 2u] == a &&
          persist_hist[pstart - 1u] == b && persist_hist[pstart] < n_vocab) {
        if (!first_start) {
          first_start = pstart;
          first_tok = persist_hist[pstart];
        } else if (persist_hist[pstart] == first_tok) {
          repeated = 1;
          break;
        }
      }
      pstart = (uint32_t)ngram_persist_prev[pstart - 1u];
    }
    if (first_start) {
      unsigned cap_2g = repeated ? 4u : cap_weak;
      unsigned cap = max_k > cap_2g ? cap_2g : max_k;
      unsigned dk = 0u;
      while (dk < cap && first_start + dk < p_len) {
        uint32_t tok = persist_hist[first_start + dk];
        if (tok >= n_vocab)
          break;
        draft_out[dk++] = tok;
        if (model_end_of_generation(tok))
          break;
      }
      if (dk >= 2u) {
        *match_len_out = 2u;
        *from_persist_out = 1;
        return dk;
      }
    }
  }
  return 0;
}

// Last-resort diff-aware unique prompt anchor drafter (0 ms, zero allocation):
// When neural draft (MTP) and regular n-gram both return 0, check whether the
// trailing 2-gram (prev, last) ends on a rare token (>= 1000) and occurs
// uniquely in the prompt with at least 2 continuation tokens.
static unsigned lookup_unique_prompt_anchor_draft(const uint32_t *hist,
                                                  unsigned len,
                                                  unsigned prompt_count,
                                                  unsigned max_k,
                                                  unsigned *draft_out) {
  if (len < 2u || prompt_count < 3u || max_k < 2u)
    return 0u;
  uint32_t last = hist[len - 1u];
  uint32_t prev = hist[len - 2u];
  if (last < 1000u)
    return 0u;
  unsigned p_cap = prompt_count < len ? prompt_count : len;
  if (p_cap < 3u)
    return 0u;
  unsigned matches = 0u;
  unsigned match_idx = 0u;
  for (unsigned i = 1u; i + 1u < p_cap; i++) {
    if (hist[i] == last && hist[i - 1u] == prev) {
      matches++;
      if (matches > 1u)
        return 0u;
      match_idx = i;
    }
  }
  if (matches != 1u)
    return 0u;
  unsigned avail = p_cap - (match_idx + 1u);
  if (avail < 2u)
    return 0u;
  unsigned cap = max_k < 4u ? max_k : 4u;
  if (avail < cap)
    cap = avail;
  unsigned n_vocab = model_vocab_size();
  unsigned k = 0u;
  while (k < cap) {
    uint32_t tok = hist[match_idx + 1u + k];
    if (tok >= n_vocab)
      break;
    draft_out[k++] = tok;
    if (model_end_of_generation(tok))
      break;
  }
  return k >= 2u ? k : 0u;
}

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
static unsigned lookup_hint_after_end_think(uint32_t *out, unsigned max_k) {
  if (!end_think_token || !draft_hint_count || !max_k)
    return 0u;
  unsigned n_vocab = model_vocab_size();
  unsigned best_k = 0u;
  unsigned best_seq_len = 0xffffffffu;
  unsigned best_start = 0u;
  unsigned i = 0u;
  while (i < draft_hint_count) {
    while (i < draft_hint_count && draft_hint_toks[i] == 0xffffffffu)
      i++;
    unsigned seg_start = i;
    while (i < draft_hint_count && draft_hint_toks[i] != 0xffffffffu)
      i++;
    unsigned seq_len = i - seg_start;
    if (seq_len < 2u || draft_hint_toks[seg_start] != end_think_token)
      continue;
    if (best_k > 0u && seq_len != best_seq_len &&
        seq_len + 2u >= best_seq_len)
      continue;
    unsigned k = 0u;
    unsigned cont_start = seg_start + 1u;
    while (k < max_k && cont_start + k < i) {
      uint32_t tok = draft_hint_toks[cont_start + k];
      if (tok >= n_vocab)
        break;
      k++;
      if (model_end_of_generation(tok))
        break;
    }
    if (k >= 1u &&
        (best_k == 0u || seq_len + 2u < best_seq_len ||
         (seq_len == best_seq_len && k > best_k))) {
      best_k = k;
      best_seq_len = seq_len;
      best_start = cont_start;
    }
  }
  for (unsigned j = 0u; j < best_k; j++)
    out[j] = draft_hint_toks[best_start + j];
  return best_k;
}
#endif

static unsigned verify_spec_nosampler(unsigned batch_n,
                                      const unsigned *argmax_out,
                                      const unsigned *draft,
                                      const int *nan_out,
                                      unsigned cur_in_thinking,
                                      unsigned cur_end_think,
                                      unsigned cur_r_budget,
                                      unsigned cur_r_tokens,
                                      unsigned *accepted_out) {
  unsigned n_vocab = model_vocab_size();
  unsigned sim_in_thinking = cur_in_thinking;
  unsigned sim_r_tokens = cur_r_tokens;
  unsigned tok0;
  if (sim_in_thinking && cur_end_think > 0u && cur_end_think < n_vocab &&
      sim_r_tokens >= cur_r_budget) {
    sim_in_thinking = 0u;
    tok0 = cur_end_think;
  } else {
    tok0 = argmax_out[0];
    if (sim_in_thinking && cur_end_think > 0u) {
      if (tok0 == cur_end_think)
        sim_in_thinking = 0u;
      else
        sim_r_tokens++;
    }
  }
  accepted_out[0] = tok0;
  unsigned k = 1u;
  if (tok0 == draft[0] && !model_end_of_generation(tok0)) {
    for (unsigned m = 1u; m < batch_n; m++) {
      if (sim_in_thinking && cur_end_think > 0u && cur_end_think < n_vocab &&
          sim_r_tokens >= cur_r_budget) {
        sim_in_thinking = 0u;
        unsigned ftok = cur_end_think;
        accepted_out[k++] = ftok;
        if (model_end_of_generation(ftok) || m + 1u >= batch_n ||
            ftok != draft[m])
          break;
        continue;
      }
      if (nan_out[m])
        break;
      unsigned cand = argmax_out[m];
      if (sim_in_thinking && cur_end_think > 0u) {
        if (cand == cur_end_think)
          sim_in_thinking = 0u;
        else
          sim_r_tokens++;
      }
      accepted_out[k++] = cand;
      if (model_end_of_generation(cand) || m + 1u >= batch_n ||
          cand != draft[m])
        break;
    }
  }
  return k;
}

static unsigned verify_spec_sampler(unsigned batch_n,
                                    const unsigned *argmax_out,
                                    const unsigned *draft, const int *nan_out,
                                    unsigned ignore_eos,
                                    unsigned *accepted_out) {
  unsigned n_vocab = model_vocab_size();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
  // Safe-think guest-local bypass: resolve pure-greedy all-safe-ASCII <think>
  // batches locally with 0 VM-exits / 0 socket roundtrips while strictly
  // preserving r_rem == 1 (reasoning_tokens + cand_k < reasoning_budget - 1u)
  // for tokenizer proactive </think> skeleton publication and state sync.
  if (!ignore_eos && in_thinking && end_think_token > 0u &&
      reasoning_budget > 1u &&
      __atomic_load_n(SAMPLER_THINK_BYPASS, __ATOMIC_ACQUIRE) == 1u &&
      __atomic_load_n(SAMPLER_DIRECT_IPC, __ATOMIC_ACQUIRE) == 1u) {
    unsigned cand_k = 0u;
    int bypass_ok = 1;
    for (unsigned m = 0u; m < batch_n; m++) {
      if (nan_out[m] != 0) {
        bypass_ok = 0;
        break;
      }
      unsigned tok = argmax_out[m];
      if (tok >= n_vocab || tok == end_think_token ||
          model_end_of_generation(tok) || !token_in_safe_think_bitmap(tok)) {
        bypass_ok = 0;
        break;
      }
      cand_k = m + 1u;
      if (m + 1u == batch_n || tok != draft[m])
        break;
    }
    if (bypass_ok && cand_k >= 1u &&
        reasoning_tokens < reasoning_budget - 1u &&
        cand_k < (reasoning_budget - 1u) - reasoning_tokens) {
      for (unsigned m = 0u; m < cand_k; m++)
        accepted_out[m] = argmax_out[m];
      // Caller emit loop increments guest reasoning_tokens by cand_k; publish
      // post-batch count in shared memory without double-incrementing here.
      __atomic_store_n(SAMPLER_REASONING_TOKENS, reasoning_tokens + cand_k,
                       __ATOMIC_RELEASE);
      __atomic_store_n(
          SAMPLER_BYPASS_SAMPLE_EVENTS,
          __atomic_load_n(SAMPLER_BYPASS_SAMPLE_EVENTS, __ATOMIC_RELAXED) +
              cand_k,
          __ATOMIC_RELEASE);
      __atomic_store_n(
          SAMPLER_BYPASS_SPEC_EVENTS,
          __atomic_load_n(SAMPLER_BYPASS_SPEC_EVENTS, __ATOMIC_RELAXED) + 1u,
          __ATOMIC_RELEASE);
      __atomic_store_n(
          SAMPLER_BYPASS_SPEC_ACCEPTED,
          __atomic_load_n(SAMPLER_BYPASS_SPEC_ACCEPTED, __ATOMIC_RELAXED) +
              (cand_k - 1u),
          __ATOMIC_RELEASE);
      return cand_k;
    }
  }
#endif
  *SAMPLER_ARGMAX_ID = argmax_out[0];
  *SAMPLER_ARGMAX_MAGIC =
      (!nan_out[0] && !ignore_eos) ? SAMPLER_ARGMAX_SENTINEL : 0u;
  *SAMPLER_SPEC_COUNT = batch_n;
  uint64_t nan_mask = 0ull;
  for (unsigned m = 0; m < batch_n; m++) {
    SAMPLER_SPEC_ARGMAX[m] = argmax_out[m];
    if (nan_out[m])
      nan_mask |= (1ull << m);
  }
  for (unsigned m = 0; m + 1u < batch_n; m++)
    SAMPLER_SPEC_DRAFT[m] = draft[m];
  *SAMPLER_SPEC_NAN_MASK_LO = (uint32_t)(nan_mask & 0xffffffffull);
  *SAMPLER_SPEC_NAN_MASK_HI = (uint32_t)(nan_mask >> 32);
  __atomic_store_n(SAMPLER_REASONING_TOKENS, reasoning_tokens,
                   __ATOMIC_RELEASE);
  uint64_t t_wait0 = aiah_rdtsc();
  *SAMPLER_SYNC = 0xffffffffu;
#ifndef AIAH_HOST_TEST
  __asm__ volatile("mfence" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
  unsigned k = 0xffffffffu;
#ifndef AIAH_HOST_TEST
  if (__atomic_load_n(SAMPLER_DIRECT_IPC, __ATOMIC_ACQUIRE) == 1u) {
    __asm__ volatile("outl %0, %1" :: "a"((uint32_t)5u), "Nd"((uint16_t)0xf5u)
                     : "memory");
    k = __atomic_load_n(SAMPLER_SYNC, __ATOMIC_ACQUIRE);
    while (k == 0xffffffffu) {
      __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u),
                       "Nd"((uint16_t)0xf5u)
                       : "memory");
      k = __atomic_load_n(SAMPLER_SYNC, __ATOMIC_ACQUIRE);
    }
  } else
#endif
  {
    print("sample-spec\n");
    for (;;) {
      for (unsigned spin = 0; spin < 64u; spin++) {
        k = __atomic_load_n(SAMPLER_SYNC, __ATOMIC_ACQUIRE);
        if (k != 0xffffffffu)
          break;
#ifndef AIAH_HOST_TEST
        __asm__ volatile("pause" ::: "memory");
#endif
      }
      if (k != 0xffffffffu)
        break;
#ifndef AIAH_HOST_TEST
      __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u),
                       "Nd"((uint16_t)0xf5u)
                       : "memory");
#endif
    }
  }
  phase_cycles_add(PHASE_IDX_SAMPLER_WAIT, aiah_rdtsc() - t_wait0);
  if (!k || k > batch_n) {
    print("guest invalid sampler token id\n");
    fail();
  }
  for (unsigned m = 0; m < k; m++) {
    unsigned id = SAMPLER_SPEC_ARGMAX[m];
    if (id >= n_vocab || (ignore_eos && model_end_of_generation(id))) {
      print(id >= n_vocab ? "guest invalid sampler token id\n"
                          : "guest sampler returned forbidden end token\n");
      fail();
    }
    accepted_out[m] = id;
  }
  return k;
}

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
static inline int neural_draft_enabled(void) {
#if AIAH_ENABLE_LEGACY_DRAFT
  return mtp_enabled || draft_enabled;
#else
  return mtp_enabled;
#endif
}

static inline unsigned neural_clamp_k(unsigned k_want, unsigned max_k_cap,
                                      unsigned in_thinking_flag,
                                      unsigned end_think_tok,
                                      unsigned r_budget, unsigned r_tokens) {
  unsigned cap = max_k_cap;
  if (cap > MTP_SPEC_MAX_K)
    cap = MTP_SPEC_MAX_K;
  if (in_thinking_flag && end_think_tok > 0u) {
    if (r_tokens >= r_budget || r_budget - r_tokens <= 1u)
      return 0u;
    unsigned r_cap = r_budget - r_tokens - 1u;
    if (r_cap < cap)
      cap = r_cap;
  }
  return k_want > cap ? cap : k_want;
}

// Margin-adaptive MTP horizon helper: uses real top-2 logit margin from both
// 1-token LM head and spec-verify tip slot to conservatively clamp razor-thin
// pivots (< 0.15 -> <= 2, < 0.35 -> <= 3) while leaving confident steps
// (margin >= 0.35) and forced/unavailable steps (margin == 0.0f) unchanged.
static inline unsigned adaptive_mtp_horizon(float margin, unsigned base_cap) {
  if (margin > 0.0f && margin < 0.15f)
    return base_cap < 2u ? base_cap : 2u;
  if (margin > 0.0f && margin < 0.35f)
    return base_cap < 3u ? base_cap : 3u;
  return base_cap;
}

static inline unsigned neural_update_adaptive_k(unsigned cur_k,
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

static inline void mtp_try_load_shortlist(void) {
  if (!mtp_enabled)
    return;
  uint32_t raw = __atomic_load_n(SAMPLER_SHORTLIST_COUNT, __ATOMIC_ACQUIRE);
  if ((raw & 0x80000000u) != 0u)
    return;
  if (raw >= 16u && raw <= SAMPLER_SHORTLIST_MAX && (raw & 15u) == 0u) {
    mtp_load_shortlist(SAMPLER_SHORTLIST_IDS, raw);
    __atomic_store_n(SAMPLER_SHORTLIST_COUNT, 0x80000000u | raw,
                     __ATOMIC_RELEASE);
  }
}

static inline void neural_dyn_reset(void) {
  if (mtp_enabled)
    mtp_dyn_reset();
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_dyn_reset();
#endif
}

static inline void neural_dyn_add_token(uint32_t tok) {
  if (mtp_enabled)
    mtp_dyn_add_token(tok);
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_dyn_add_token(tok);
#endif
}

static inline void neural_reset_state(void) {
  if (mtp_enabled)
    mtp_reset_state();
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_reset_state();
#endif
}

static inline void neural_disk_restore(unsigned cp) {
  if (mtp_enabled)
    mtp_restore_disk_slot0(cp);
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_reset_state();
#endif
}

static inline void neural_invalidate_slot(unsigned slot) {
  if (mtp_enabled)
    mtp_invalidate_slot(slot);
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_invalidate_slot(slot);
#endif
}

static inline void neural_checkpoint_slot(int restore, unsigned slot,
                                          unsigned tokens,
                                          const uint32_t *hist) {
  if (mtp_enabled)
    mtp_checkpoint_slot(restore, slot, tokens, hist);
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_checkpoint_slot(restore, slot, tokens, hist);
#endif
}

static inline unsigned neural_generate(const uint32_t *hist, unsigned pos,
                                       unsigned cur_token, unsigned k_want,
                                       int ignore_eos, unsigned *draft_out) {
  if (mtp_enabled)
    return mtp_generate(hist, pos, cur_token, k_want, ignore_eos, draft_out);
#if AIAH_ENABLE_LEGACY_DRAFT
  return draft_generate(hist, pos, cur_token, k_want, ignore_eos, draft_out);
#else
  (void)hist;
  (void)pos;
  (void)cur_token;
  (void)k_want;
  (void)ignore_eos;
  (void)draft_out;
  return 0u;
#endif
}

static inline void neural_sync_after_verify(unsigned accepted_k) {
  if (mtp_enabled)
    mtp_sync_after_verify(accepted_k);
#if AIAH_ENABLE_LEGACY_DRAFT
  else if (draft_enabled)
    draft_sync_after_verify(accepted_k);
#endif
}
#endif // AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#endif // AIAH_ENABLE_NGRAM_SPEC

static unsigned decimal(const char **str) {
  const char *s = *str;
  unsigned n = 0;
  unsigned limit = model_vocab_size();
  if (*s < '0' || *s > '9')
    fail();
  while (*s >= '0' && *s <= '9') {
    if (n > limit)
      fail();
    n = n * 10u + (unsigned)(*s++ - '0');
  }
  *str = s;
  return n;
}

static uint64_t decimal_u64(const char **str) {
  const char *s = *str;
  uint64_t n = 0;
  if (*s < '0' || *s > '9')
    fail();
  while (*s >= '0' && *s <= '9') {
    if (n > (UINT64_MAX - 9ull) / 10ull)
      fail();
    n = n * 10ull + (uint64_t)(*s++ - '0');
  }
  *str = s;
  return n;
}

static int str_key_equals(const char *s, size_t len, const char *lit) {
  size_t i = 0;
  while (i < len && lit[i] && s[i] == lit[i])
    i++;
  return i == len && !lit[i];
}

#if AIAH_ENABLE_MULTIREQ
static int multireq_has_last_spec = 0;
static MultiReqSpecPlan multireq_last_splan;
#ifdef AIAH_HOST_TEST
static uint32_t multireq_host_test_slot0_marker = 0u;
#endif
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
static inline unsigned model_multireq_max_slot_tokens(void) {
  return QWEN_RAM_CACHE_MAX_TOKENS;
}
#endif

static void handle_multireq_wave_full(
    volatile MultiReqShmPacket *pkt, const volatile uint32_t *prefill_ext,
    volatile MultiReqAutoCommitExt *ac_ext, volatile uint32_t *argmax_ext,
    unsigned n_vocab, unsigned active_ctx, int *cache_clean_ptr) {
#if !defined(AIAH_HOST_TEST) && AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
  enum { AIAH_MULTIREQ_FA4_MAX_LEN = 4096u };
#endif
  unsigned max_slot_tok = model_multireq_max_slot_tokens();
  if (!pkt)
    return;
  uint32_t magic = __atomic_load_n(&pkt->magic, __ATOMIC_ACQUIRE);
  uint32_t version = __atomic_load_n(&pkt->version, __ATOMIC_ACQUIRE);
  uint32_t op = __atomic_load_n(&pkt->op, __ATOMIC_ACQUIRE);
  if (magic != AIAH_MULTIREQ_PERSISTENT_SENTINEL ||
      version != AIAH_MULTIREQ_SHM_VERSION) {
    pkt->nan_mask = 0u;
    pkt->wave_cycles = 0ull;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                     __ATOMIC_RELEASE);
    return;
  }

  switch (op) {
  case AIAH_MULTIREQ_OP_RESET_SLOT: {
    uint32_t slot_id = pkt->slot_ids[0];
    if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS ||
        max_slot_tok == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint64_t t0 = aiah_rdtsc();
    model_multireq_reset_slot(slot_id);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    mtp_multireq_reset_slot(slot_id);
#endif
    pkt->nan_mask = 0u;
    pkt->wave_cycles = aiah_rdtsc() - t0;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_RUN_LOCKSTEP: {
    uint32_t n_reqs = pkt->n_reqs;
    uint32_t shared_prefix_len = pkt->shared_prefix_len;
    if (n_reqs == 0u || n_reqs > AIAH_MAX_CONCURRENT_REQS ||
        shared_prefix_len > active_ctx || max_slot_tok == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    const uint32_t allowed_flags = AIAH_MULTIREQ_TOK_FLAG_SKIP_LM |
                                   AIAH_MULTIREQ_TOK_FLAG_LM_LAST_ONLY |
                                   AIAH_MULTIREQ_TOK_FLAG_DIRECT_COMMIT;
    int use_multi_tok = (pkt->total_tokens > n_reqs);
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t raw_cnt = pkt->token_counts[r];
      uint32_t flags = raw_cnt & ~AIAH_MULTIREQ_TOK_COUNT_MASK;
      uint32_t cnt = raw_cnt & AIAH_MULTIREQ_TOK_COUNT_MASK;
      if ((flags & ~allowed_flags) != 0u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      if (cnt > 1u || (flags & AIAH_MULTIREQ_TOK_FLAG_SKIP_LM) != 0u)
        use_multi_tok = 1;
    }
    if (!use_multi_tok) {
      MultiReqBatchPlan plan;
      memset(&plan, 0, sizeof(plan));
      plan.n_active = n_reqs;
      plan.shared_prefix_len = shared_prefix_len;
      uint32_t seen_slots = 0u;
      for (uint32_t r = 0u; r < n_reqs; r++) {
        uint32_t slot_id = pkt->slot_ids[r];
        uint32_t pos = pkt->base_positions[r];
        uint32_t tok = pkt->tokens[r];
        if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS ||
            tok >= n_vocab || pos < shared_prefix_len ||
            (pos - shared_prefix_len) >= max_slot_tok || pos >= active_ctx) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
#if !defined(AIAH_HOST_TEST) && AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        if (pos >= AIAH_MULTIREQ_FA4_MAX_LEN) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
#endif
        uint32_t slot_bit = 1u << (slot_id - 1u);
        if ((seen_slots & slot_bit) != 0u) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
        seen_slots |= slot_bit;
        plan.req_indices[r] = r;
        plan.slot_ids[r] = slot_id;
        plan.tokens[r] = tok;
        plan.positions[r] = pos;
      }
      model_argmax_ignore_eos = 0;
      model_argmax_valid = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      mv_lm_forced_skip_mask = 0ull;
      mv_lm_subset_ids = (const uint32_t *)0;
      mv_lm_subset_count = 0u;
#endif
      uint32_t argmax_tmp[AIAH_MAX_CONCURRENT_REQS] = {0u};
      uint32_t nan_mask = 0u;
      if (cache_clean_ptr)
        *cache_clean_ptr = 0;
      uint64_t t0 = aiah_rdtsc();
      model_forward_batch_multi_req(&plan, (float *)0, argmax_tmp, &nan_mask);
      uint64_t elapsed = aiah_rdtsc() - t0;
      multireq_has_last_spec = 0;
      for (uint32_t r = 0u; r < n_reqs; r++) {
        pkt->argmax_out[r] = argmax_tmp[r];
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        if (shared_prefix_len == 0u && plan.positions[r] == 0u)
          mtp_multireq_reset_slot(plan.slot_ids[r]);
        mtp_multireq_record_slot_token(plan.slot_ids[r], shared_prefix_len,
                                       plan.positions[r], plan.tokens[r]);
#endif
      }
      pkt->nan_mask = nan_mask;
      pkt->wave_cycles = elapsed;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE,
                       __ATOMIC_RELEASE);
      return;
    }

    // Multi-token non-speculative lockstep wave (1..8 tokens per request,
    // total <= 32): commits DeltaNet + conv1d directly in-place and honors
    // optional SKIP_LM / LM_LAST_ONLY prefill flags.
    uint32_t pkt_total = pkt->total_tokens;
    if (pkt_total == 0u || pkt_total > AIAH_MULTIREQ_MAX_SPEC_TOTAL) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
    uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS];
    uint32_t token_counts[AIAH_MAX_CONCURRENT_REQS];
    uint32_t tokens_buf[AIAH_MULTIREQ_MAX_SPEC_TOTAL];
    const uint32_t *req_ptrs[AIAH_MAX_CONCURRENT_REQS];
    uint32_t plan_flags = AIAH_MULTIREQ_SPEC_FLAG_DIRECT_COMMIT;
    uint32_t total = 0u;
    uint32_t seen_slots = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t slot_id = pkt->slot_ids[r];
      uint32_t base_pos = pkt->base_positions[r];
      uint32_t raw_cnt = pkt->token_counts[r];
      uint32_t r_flags = raw_cnt & ~AIAH_MULTIREQ_TOK_COUNT_MASK;
      uint32_t cnt = raw_cnt & AIAH_MULTIREQ_TOK_COUNT_MASK;
      if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS || cnt == 0u ||
          cnt > AIAH_MULTIREQ_MAX_SPEC_PER_REQ ||
          total + cnt > AIAH_MULTIREQ_MAX_SPEC_TOTAL ||
          base_pos < shared_prefix_len) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      uint32_t slot_bit = 1u << (slot_id - 1u);
      if ((seen_slots & slot_bit) != 0u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      seen_slots |= slot_bit;
      uint32_t last_pos = base_pos + cnt - 1u;
      if (last_pos < base_pos ||
          (last_pos - shared_prefix_len) >= max_slot_tok ||
          last_pos >= active_ctx) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
#if !defined(AIAH_HOST_TEST) && AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      if (last_pos >= AIAH_MULTIREQ_FA4_MAX_LEN) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
#endif
      if ((r_flags & AIAH_MULTIREQ_TOK_FLAG_SKIP_LM) != 0u)
        plan_flags |= (1u << (AIAH_MULTIREQ_SPEC_SKIP_REQ_SHIFT + r));
      else if ((r_flags & AIAH_MULTIREQ_TOK_FLAG_LM_LAST_ONLY) != 0u)
        plan_flags |= (1u << (AIAH_MULTIREQ_SPEC_LAST_ONLY_REQ_SHIFT + r));
      slot_ids[r] = slot_id;
      base_positions[r] = base_pos;
      token_counts[r] = cnt;
      req_ptrs[r] = &tokens_buf[total];
      for (uint32_t k = 0u; k < cnt; k++) {
        uint32_t tok = pkt->tokens[total + k];
        if (tok >= n_vocab) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
        tokens_buf[total + k] = tok;
      }
      total += cnt;
    }
    if (total != pkt_total) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    MultiReqSpecPlan splan;
    uint32_t built = batch_slots_build_spec_plan(
        n_reqs, shared_prefix_len, slot_ids, base_positions, req_ptrs,
        token_counts, &splan);
    if (built != total || built == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    splan.reserved = plan_flags;
    model_argmax_ignore_eos = 0;
    model_argmax_valid = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    mv_lm_forced_skip_mask = 0ull;
    mv_lm_subset_ids = (const uint32_t *)0;
    mv_lm_subset_count = 0u;
#endif
    uint32_t argmax_tmp[AIAH_MULTIREQ_MAX_SPEC_TOTAL] = {0u};
    uint32_t nan_mask = 0u;
    if (cache_clean_ptr)
      *cache_clean_ptr = 0;
    uint64_t t0 = aiah_rdtsc();
    model_forward_batch_multi_req_spec(&splan, (float *)0, argmax_tmp,
                                       &nan_mask);
    uint64_t elapsed = aiah_rdtsc() - t0;
    multireq_has_last_spec = 0;
    for (uint32_t t = 0u; t < total; t++)
      pkt->argmax_out[t] = argmax_tmp[t];
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t sid = splan.slot_ids[r];
      uint32_t off = splan.token_offsets[r];
      uint32_t cnt = splan.token_counts[r];
      if (shared_prefix_len == 0u && splan.base_positions[r] == 0u)
        mtp_multireq_reset_slot(sid);
      for (uint32_t k = 0u; k < cnt; k++) {
        mtp_multireq_record_slot_token(sid, shared_prefix_len,
                                       splan.positions[off + k],
                                       splan.tokens[off + k]);
      }
    }
#endif
    pkt->nan_mask = nan_mask;
    pkt->wave_cycles = elapsed;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_RUN_LOCKSTEP_SPEC: {
    uint32_t n_reqs = pkt->n_reqs;
    uint32_t shared_prefix_len = pkt->shared_prefix_len;
    uint32_t pkt_total = pkt->total_tokens;
    uint32_t max_direct_total = AIAH_MULTIREQ_MAX_DIRECT_TOTAL;
    if (max_direct_total > (uint32_t)AIAH_PREFILL_BATCH)
      max_direct_total = (uint32_t)AIAH_PREFILL_BATCH;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
    if (max_direct_total > (uint32_t)MOE_MAX_BATCH_MODEL)
      max_direct_total = (uint32_t)MOE_MAX_BATCH_MODEL;
#endif
    if (n_reqs == 0u || n_reqs > AIAH_MAX_CONCURRENT_REQS ||
        shared_prefix_len > active_ctx || pkt_total == 0u ||
        pkt_total > max_direct_total || max_slot_tok == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    const uint32_t allowed_flags = AIAH_MULTIREQ_TOK_FLAG_SKIP_LM |
                                   AIAH_MULTIREQ_TOK_FLAG_LM_LAST_ONLY |
                                   AIAH_MULTIREQ_TOK_FLAG_DIRECT_COMMIT;
    uint32_t direct_commit_reqs = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      if ((pkt->token_counts[r] & AIAH_MULTIREQ_TOK_FLAG_DIRECT_COMMIT) != 0u)
        direct_commit_reqs++;
    }
    if (direct_commit_reqs != 0u && direct_commit_reqs != n_reqs) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    int all_direct_commit = (direct_commit_reqs == n_reqs);
    uint32_t max_total =
        all_direct_commit ? max_direct_total : AIAH_MULTIREQ_MAX_SPEC_TOTAL;
    uint32_t max_per_req = all_direct_commit
                               ? AIAH_MULTIREQ_MAX_DIRECT_PER_REQ
                               : AIAH_MULTIREQ_MAX_SPEC_PER_REQ;
    if (pkt_total > max_total ||
        (pkt_total > AIAH_MULTIREQ_MAX_SPEC_TOTAL &&
         (!prefill_ext || !argmax_ext))) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
    uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS];
    uint32_t token_counts[AIAH_MAX_CONCURRENT_REQS];
    uint32_t tokens_buf[AIAH_MULTIREQ_MAX_DIRECT_TOTAL];
    const uint32_t *req_ptrs[AIAH_MAX_CONCURRENT_REQS];
    uint32_t plan_flags = 0u;
    uint32_t total = 0u;
    uint32_t seen_slots = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t slot_id = pkt->slot_ids[r];
      uint32_t base_pos = pkt->base_positions[r];
      uint32_t raw_cnt = pkt->token_counts[r];
      uint32_t r_flags = raw_cnt & ~AIAH_MULTIREQ_TOK_COUNT_MASK;
      uint32_t cnt = raw_cnt & AIAH_MULTIREQ_TOK_COUNT_MASK;
      if ((r_flags & ~allowed_flags) != 0u || slot_id == 0u ||
          slot_id > AIAH_MAX_CONCURRENT_REQS || cnt == 0u ||
          cnt > max_per_req || total + cnt > max_total ||
          base_pos < shared_prefix_len) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      uint32_t slot_bit = 1u << (slot_id - 1u);
      if ((seen_slots & slot_bit) != 0u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      seen_slots |= slot_bit;
      uint32_t last_pos = base_pos + cnt - 1u;
      if (last_pos < base_pos ||
          (last_pos - shared_prefix_len) >= max_slot_tok ||
          last_pos >= active_ctx) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
#if !defined(AIAH_HOST_TEST) && AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      if (last_pos >= AIAH_MULTIREQ_FA4_MAX_LEN) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
#endif
      if ((r_flags & AIAH_MULTIREQ_TOK_FLAG_SKIP_LM) != 0u)
        plan_flags |= (1u << (AIAH_MULTIREQ_SPEC_SKIP_REQ_SHIFT + r));
      else if ((r_flags & AIAH_MULTIREQ_TOK_FLAG_LM_LAST_ONLY) != 0u)
        plan_flags |= (1u << (AIAH_MULTIREQ_SPEC_LAST_ONLY_REQ_SHIFT + r));
      slot_ids[r] = slot_id;
      base_positions[r] = base_pos;
      token_counts[r] = cnt;
      req_ptrs[r] = &tokens_buf[total];
      for (uint32_t k = 0u; k < cnt; k++) {
        uint32_t idx = total + k;
        uint32_t tok = (idx < AIAH_MULTIREQ_MAX_SPEC_TOTAL)
                           ? pkt->tokens[idx]
                           : prefill_ext[idx - AIAH_MULTIREQ_MAX_SPEC_TOTAL];
        if (tok >= n_vocab) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
        tokens_buf[idx] = tok;
      }
      total += cnt;
    }
    if (total != pkt_total) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    if (all_direct_commit && total == n_reqs &&
        (plan_flags & AIAH_MULTIREQ_SPEC_SKIP_REQ_MASK) == 0u &&
        (n_reqs > 1u || shared_prefix_len > 0u)) {
      MultiReqBatchPlan bplan;
      memset(&bplan, 0, sizeof(bplan));
      bplan.n_active = n_reqs;
      bplan.shared_prefix_len = shared_prefix_len;
      for (uint32_t r = 0u; r < n_reqs; r++) {
        bplan.req_indices[r] = r;
        bplan.slot_ids[r] = slot_ids[r];
        bplan.tokens[r] = tokens_buf[r];
        bplan.positions[r] = base_positions[r];
      }
      model_argmax_ignore_eos = 0;
      model_argmax_valid = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      mv_lm_forced_skip_mask = 0ull;
      mv_lm_subset_ids = (const uint32_t *)0;
      mv_lm_subset_count = 0u;
#endif
      uint32_t argmax_tmp[AIAH_MAX_CONCURRENT_REQS] = {0u};
      uint32_t nan_mask = 0u;
      if (cache_clean_ptr)
        *cache_clean_ptr = 0;
      uint64_t t0 = aiah_rdtsc();
      model_forward_batch_multi_req(&bplan, (float *)0, argmax_tmp, &nan_mask);
      uint64_t elapsed = aiah_rdtsc() - t0;
      multireq_has_last_spec = 0;
      for (uint32_t r = 0u; r < n_reqs; r++) {
        pkt->argmax_out[r] = argmax_tmp[r];
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        if (shared_prefix_len == 0u && bplan.positions[r] == 0u)
          mtp_multireq_reset_slot(bplan.slot_ids[r]);
        mtp_multireq_record_slot_token(bplan.slot_ids[r], shared_prefix_len,
                                       bplan.positions[r], bplan.tokens[r]);
#endif
      }
      pkt->nan_mask = nan_mask;
      pkt->wave_cycles = elapsed;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE,
                       __ATOMIC_RELEASE);
      return;
    }
    if (all_direct_commit)
      plan_flags |= AIAH_MULTIREQ_SPEC_FLAG_DIRECT_COMMIT;
    MultiReqSpecPlan splan;
    uint32_t built = batch_slots_build_spec_plan_ex(
        n_reqs, shared_prefix_len, slot_ids, base_positions, req_ptrs,
        token_counts, max_per_req, max_total, &splan);
    if (built != total || built == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    splan.reserved = plan_flags;
    model_argmax_ignore_eos = 0;
    model_argmax_valid = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    mv_lm_forced_skip_mask = 0ull;
    mv_lm_subset_ids = (const uint32_t *)0;
    mv_lm_subset_count = 0u;
#endif
    uint32_t argmax_tmp[AIAH_MULTIREQ_MAX_DIRECT_TOTAL] = {0u};
    uint32_t nan_mask = 0u;
    if (cache_clean_ptr)
      *cache_clean_ptr = 0;
    uint64_t t0 = aiah_rdtsc();
    model_forward_batch_multi_req_spec(&splan, (float *)0, argmax_tmp,
                                       &nan_mask);
    uint64_t elapsed = aiah_rdtsc() - t0;
    if (all_direct_commit) {
      multireq_has_last_spec = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      for (uint32_t r = 0u; r < n_reqs; r++) {
        uint32_t sid = splan.slot_ids[r];
        uint32_t off = splan.token_offsets[r];
        uint32_t cnt = splan.token_counts[r];
        if (shared_prefix_len == 0u && splan.base_positions[r] == 0u)
          mtp_multireq_reset_slot(sid);
        for (uint32_t k = 0u; k < cnt; k++) {
          mtp_multireq_record_slot_token(sid, shared_prefix_len,
                                         splan.positions[off + k],
                                         splan.tokens[off + k]);
        }
      }
#endif
    } else {
      multireq_last_splan = splan;
      multireq_has_last_spec = 1;
    }
    for (uint32_t t = 0u; t < total; t++) {
      if (t < AIAH_MULTIREQ_MAX_SPEC_TOTAL)
        pkt->argmax_out[t] = argmax_tmp[t];
      else
        argmax_ext[t - AIAH_MULTIREQ_MAX_SPEC_TOTAL] = argmax_tmp[t];
    }
    pkt->nan_mask = nan_mask;
    pkt->wave_cycles = elapsed;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_COMMIT_SPEC: {
    if (!multireq_has_last_spec || multireq_last_splan.n_reqs == 0u ||
        multireq_last_splan.n_reqs > AIAH_MAX_CONCURRENT_REQS) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t pkt_n_reqs = pkt->n_reqs;
    if (pkt_n_reqs != 0u && pkt_n_reqs != multireq_last_splan.n_reqs) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t accept_counts[AIAH_MAX_CONCURRENT_REQS] = {0u};
    for (uint32_t r = 0u; r < multireq_last_splan.n_reqs; r++) {
      uint32_t acc = pkt->token_counts[r];
      if (acc > multireq_last_splan.token_counts[r]) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      accept_counts[r] = acc;
    }
    uint64_t t0 = aiah_rdtsc();
    model_multireq_spec_commit(accept_counts);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    for (uint32_t r = 0u; r < multireq_last_splan.n_reqs; r++) {
      uint32_t acc = accept_counts[r];
      uint32_t sid = multireq_last_splan.slot_ids[r];
      uint32_t off = multireq_last_splan.token_offsets[r];
      uint32_t sp = multireq_last_splan.shared_prefix_len;
      if (sp == 0u && multireq_last_splan.base_positions[r] == 0u)
        mtp_multireq_reset_slot(sid);
      for (uint32_t k = 0u; k < acc; k++) {
        mtp_multireq_record_slot_token(
            sid, sp, multireq_last_splan.positions[off + k],
            multireq_last_splan.tokens[off + k]);
      }
    }
#endif
    pkt->nan_mask = 0u;
    pkt->wave_cycles = aiah_rdtsc() - t0;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_SNAPSHOT_DN_SLOT: {
    uint32_t n_reqs = pkt->n_reqs;
    uint32_t shared_prefix_len = pkt->shared_prefix_len;
    (void)shared_prefix_len;
    if (n_reqs == 0u || n_reqs > AIAH_MAX_CONCURRENT_REQS ||
        max_slot_tok == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t slot_id = pkt->slot_ids[r];
      if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      slot_ids[r] = slot_id;
    }
    uint64_t t0 = aiah_rdtsc();
    for (uint32_t r = 0u; r < n_reqs; r++) {
      model_multireq_snapshot_dn_slot(slot_ids[r]);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      mtp_multireq_snapshot_slot(slot_ids[r], shared_prefix_len);
#endif
    }
    multireq_has_last_spec = 0;
    pkt->nan_mask = 0u;
    pkt->wave_cycles = aiah_rdtsc() - t0;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_PREFILL_SHARED: {
    uint32_t total_tokens = pkt->total_tokens;
    uint32_t base_pos = pkt->base_positions[0];
    if (total_tokens == 0u ||
        total_tokens > AIAH_MULTIREQ_MAX_PREFILL_SHARED ||
        base_pos > active_ctx || total_tokens > active_ctx - base_pos ||
        (total_tokens > AIAH_MULTIREQ_MAX_SPEC_TOTAL && !prefill_ext)) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    unsigned toks[AIAH_MULTIREQ_MAX_PREFILL_SHARED];
    for (uint32_t k = 0u; k < total_tokens; k++) {
      uint32_t tok = (k < AIAH_MULTIREQ_MAX_SPEC_TOTAL)
                         ? pkt->tokens[k]
                         : prefill_ext[k - AIAH_MULTIREQ_MAX_SPEC_TOTAL];
      if (tok >= n_vocab) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      toks[k] = tok;
    }
    uint64_t t0 = aiah_rdtsc();
    if (base_pos == 0u) {
#ifndef AIAH_HOST_TEST
      __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_RELEASE);
#else
      multireq_host_test_slot0_marker = 0u;
#endif
      size_t cap = (size_t)(CACHE_ALIAS_END - CACHE_STORAGE_BASE);
      model_init_cache((uintptr_t)CACHE_STORAGE_BASE, cap, active_ctx);
    }
    model_argmax_valid = 0;
    uint32_t max_chunk = (uint32_t)AIAH_PREFILL_BATCH;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
    if (max_chunk > MOE_MAX_BATCH_MODEL)
      max_chunk = MOE_MAX_BATCH_MODEL;
#endif
    for (uint32_t off = 0u; off < total_tokens; off += max_chunk) {
      uint32_t chunk = total_tokens - off;
      if (chunk > max_chunk)
        chunk = max_chunk;
      if (chunk == 1u) {
        model_forward(toks[off], base_pos + off, 0);
      } else {
        model_forward_batch(toks + off, chunk, base_pos + off);
      }
    }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    mtp_multireq_record_shared(base_pos, toks, total_tokens);
#endif
    if (cache_clean_ptr)
      *cache_clean_ptr = 0;
    multireq_has_last_spec = 0;
    pkt->nan_mask = 0u;
    pkt->wave_cycles = aiah_rdtsc() - t0;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_DRAFT_MTP_BATCH: {
#if AIAH_MODEL_FAMILY != AIAH_MODEL_QWEN35
    pkt->nan_mask = 0u;
    pkt->wave_cycles = 0ull;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                     __ATOMIC_RELEASE);
    return;
#else
    uint32_t n_reqs = pkt->n_reqs;
    uint32_t shared_prefix_len = pkt->shared_prefix_len;
    if (n_reqs == 0u || n_reqs > AIAH_MAX_CONCURRENT_REQS ||
        shared_prefix_len > active_ctx) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
    uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS];
    uint32_t cur_tokens[AIAH_MAX_CONCURRENT_REQS];
    uint32_t max_drafts[AIAH_MAX_CONCURRENT_REQS];
    uint32_t seen_slots = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t slot_id = pkt->slot_ids[r];
      uint32_t bp = pkt->base_positions[r];
      uint32_t tok = pkt->tokens[r];
      uint32_t mk = pkt->token_counts[r];
      if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS ||
          tok >= n_vocab || bp == 0u || bp < shared_prefix_len ||
          bp >= active_ctx || mk > AIAH_MULTIREQ_MAX_SPEC_PER_REQ - 1u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      uint32_t slot_bit = 1u << (slot_id - 1u);
      if ((seen_slots & slot_bit) != 0u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      seen_slots |= slot_bit;
      slot_ids[r] = slot_id;
      base_positions[r] = bp;
      cur_tokens[r] = tok;
      max_drafts[r] = mk;
    }
    uint32_t draft_counts_out[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t drafts_out[AIAH_MULTIREQ_MAX_SPEC_TOTAL] = {0u};
    uint64_t t0 = aiah_rdtsc();
    mtp_try_load_shortlist();
    unsigned total_drafted = mtp_draft_batch_multireq(
        n_reqs, shared_prefix_len, slot_ids, base_positions, cur_tokens,
        max_drafts, 0, draft_counts_out, drafts_out);
    uint64_t elapsed = aiah_rdtsc() - t0;
    for (uint32_t r = 0u; r < n_reqs; r++)
      pkt->token_counts[r] = draft_counts_out[r];
    for (uint32_t t = 0u; t < total_drafted; t++)
      pkt->argmax_out[t] = drafts_out[t];
    pkt->total_tokens = total_drafted;
    pkt->nan_mask = 0u;
    pkt->wave_cycles = elapsed;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
#endif
  }
  case AIAH_MULTIREQ_OP_RESTORE_SHARED_SLOT0: {
    uint32_t cp = pkt->shared_prefix_len;
#ifndef AIAH_HOST_TEST
    uint32_t marker = __atomic_load_n(CACHE_MARKER, __ATOMIC_ACQUIRE);
#else
    uint32_t marker = multireq_host_test_slot0_marker;
#endif
    if (cp == 0u || (cp % 16u) != 0u || cp >= active_ctx || marker != cp) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint64_t t0 = aiah_rdtsc();
    model_checkpoint(1);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    mtp_multireq_restore_shared_slot0(cp);
#endif
    if (cache_clean_ptr)
      *cache_clean_ptr = 0;
    multireq_has_last_spec = 0;
    pkt->nan_mask = 0u;
    pkt->wave_cycles = aiah_rdtsc() - t0;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  case AIAH_MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP: {
    uint32_t n_reqs = pkt->n_reqs;
    uint32_t shared_prefix_len = pkt->shared_prefix_len;
    uint32_t pkt_total = pkt->total_tokens;
    if (n_reqs == 0u || n_reqs > AIAH_MAX_CONCURRENT_REQS ||
        shared_prefix_len > active_ctx || pkt_total == 0u ||
        pkt_total > AIAH_MULTIREQ_MAX_SPEC_TOTAL || max_slot_tok == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
    uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS];
    uint32_t host_counts[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t host_tokens[AIAH_MAX_CONCURRENT_REQS]
                        [AIAH_MULTIREQ_MAX_SPEC_PER_REQ];
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    uint32_t mtp_req_map[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t mtp_slot_ids[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t mtp_base_pos[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t mtp_cur_tok[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t mtp_max_k[AIAH_MAX_CONCURRENT_REQS] = {0u};
    uint32_t mtp_n = 0u;
#endif
    uint32_t in_total = 0u;
    uint32_t seen_slots = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t slot_id = pkt->slot_ids[r];
      uint32_t bp = pkt->base_positions[r];
      uint32_t raw_cnt = pkt->token_counts[r];
      if (slot_id == 0u || slot_id > AIAH_MAX_CONCURRENT_REQS ||
          bp < shared_prefix_len || bp >= active_ctx ||
          (bp - shared_prefix_len) >= max_slot_tok) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      uint32_t slot_bit = 1u << (slot_id - 1u);
      if ((seen_slots & slot_bit) != 0u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      seen_slots |= slot_bit;
      slot_ids[r] = slot_id;
      base_positions[r] = bp;

      if ((raw_cnt & AIAH_MULTIREQ_DRAFT_FLAG_MTP) != 0u) {
#if AIAH_MODEL_FAMILY != AIAH_MODEL_QWEN35
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
#else
        uint32_t mk = raw_cnt & 0xffffu;
        if (mk > AIAH_MULTIREQ_MAX_SPEC_PER_REQ - 1u ||
            in_total + 1u > pkt_total) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
        uint32_t root = pkt->tokens[in_total++];
        if (root >= n_vocab) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
        host_tokens[r][0] = root;
        host_counts[r] = 1u;
        if (mk > 0u && bp >= 1u) {
          mtp_req_map[mtp_n] = r;
          mtp_slot_ids[mtp_n] = slot_id;
          mtp_base_pos[mtp_n] = bp;
          mtp_cur_tok[mtp_n] = root;
          mtp_max_k[mtp_n] = mk;
          mtp_n++;
        }
#endif
      } else {
        uint32_t cnt = raw_cnt;
        if (cnt == 0u || cnt > AIAH_MULTIREQ_MAX_SPEC_PER_REQ ||
            in_total + cnt > pkt_total) {
          pkt->nan_mask = 0u;
          pkt->wave_cycles = 0ull;
          __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                           __ATOMIC_RELEASE);
          return;
        }
        for (uint32_t k = 0u; k < cnt; k++) {
          uint32_t tok = pkt->tokens[in_total + k];
          if (tok >= n_vocab) {
            pkt->nan_mask = 0u;
            pkt->wave_cycles = 0ull;
            __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                             __ATOMIC_RELEASE);
            return;
          }
          host_tokens[r][k] = tok;
        }
        host_counts[r] = cnt;
        in_total += cnt;
      }
    }
    if (in_total != pkt_total) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }

    uint64_t t0 = aiah_rdtsc();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    if (mtp_n > 0u) {
      uint32_t draft_counts_out[AIAH_MAX_CONCURRENT_REQS] = {0u};
      uint32_t drafts_out[AIAH_MULTIREQ_MAX_SPEC_TOTAL] = {0u};
      mtp_try_load_shortlist();
      unsigned total_drafted = mtp_draft_batch_multireq(
          mtp_n, shared_prefix_len, mtp_slot_ids, mtp_base_pos, mtp_cur_tok,
          mtp_max_k, 0, draft_counts_out, drafts_out);
      unsigned off = 0u;
      for (uint32_t m = 0u; m < mtp_n; m++) {
        uint32_t r = mtp_req_map[m];
        uint32_t dk = draft_counts_out[m];
        if (dk > mtp_max_k[m])
          dk = mtp_max_k[m];
        if (off + dk > total_drafted)
          dk = (off < total_drafted) ? (total_drafted - off) : 0u;
        for (uint32_t j = 0u; j < dk; j++)
          host_tokens[r][1u + j] = drafts_out[off + j];
        host_counts[r] = 1u + dk;
        off += draft_counts_out[m];
      }
    }
#endif

    // Clamp final per-request counts against total <= 32, active_ctx,
    // max_slot_tok, and FA4 max len, then pack & verify in-place.
    uint32_t token_counts[AIAH_MAX_CONCURRENT_REQS];
    uint32_t tokens_buf[AIAH_MULTIREQ_MAX_SPEC_TOTAL];
    const uint32_t *req_ptrs[AIAH_MAX_CONCURRENT_REQS];
    uint32_t remaining_total = AIAH_MULTIREQ_MAX_SPEC_TOTAL;
    uint32_t total = 0u;
    for (uint32_t r = 0u; r < n_reqs; r++) {
      uint32_t slots_after = n_reqs - r - 1u;
      uint32_t max_cnt = remaining_total - slots_after;
      if (max_cnt > AIAH_MULTIREQ_MAX_SPEC_PER_REQ)
        max_cnt = AIAH_MULTIREQ_MAX_SPEC_PER_REQ;
      uint32_t bp = base_positions[r];
      uint32_t fit_ctx = active_ctx - bp;
      if (max_cnt > fit_ctx)
        max_cnt = fit_ctx;
      uint32_t fit_ram = max_slot_tok - (bp - shared_prefix_len);
      if (max_cnt > fit_ram)
        max_cnt = fit_ram;
#if !defined(AIAH_HOST_TEST) && AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      if (bp >= AIAH_MULTIREQ_FA4_MAX_LEN) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      uint32_t fit_fa4 = AIAH_MULTIREQ_FA4_MAX_LEN - bp;
      if (max_cnt > fit_fa4)
        max_cnt = fit_fa4;
#endif
      uint32_t cnt = host_counts[r];
      if (cnt > max_cnt)
        cnt = max_cnt;
      if (cnt == 0u) {
        pkt->nan_mask = 0u;
        pkt->wave_cycles = 0ull;
        __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                         __ATOMIC_RELEASE);
        return;
      }
      token_counts[r] = cnt;
      req_ptrs[r] = &tokens_buf[total];
      for (uint32_t k = 0u; k < cnt; k++)
        tokens_buf[total + k] = host_tokens[r][k];
      total += cnt;
      remaining_total -= cnt;
    }

    MultiReqSpecPlan splan;
    uint32_t built = batch_slots_build_spec_plan(
        n_reqs, shared_prefix_len, slot_ids, base_positions, req_ptrs,
        token_counts, &splan);
    if (built != total || built == 0u) {
      pkt->nan_mask = 0u;
      pkt->wave_cycles = 0ull;
      __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                       __ATOMIC_RELEASE);
      return;
    }
    int want_autocommit =
        (ac_ext != (volatile MultiReqAutoCommitExt *)0 &&
         __atomic_load_n(&ac_ext->magic, __ATOMIC_ACQUIRE) ==
             AIAH_MULTIREQ_AUTOCOMMIT_MAGIC);
    // Only enable B3 per-slot suffix pruning when ac_ext supplies exact
    // end_think_tok + reasoning_rem[4] boundaries; without ac_ext, host-side
    // forced </think> overrides could accept a token whose raw argmax differed
    // from the draft and then read a pruned successor slot.
    if (want_autocommit)
      splan.reserved |= AIAH_MULTIREQ_SPEC_FLAG_B3_PRUNE;
    model_argmax_ignore_eos = 0;
    model_argmax_valid = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
    mv_lm_forced_skip_mask = 0ull;
    mv_lm_subset_ids = (const uint32_t *)0;
    mv_lm_subset_count = 0u;
#endif
    uint32_t argmax_tmp[AIAH_MULTIREQ_MAX_SPEC_TOTAL] = {0u};
    uint32_t nan_mask = 0u;
    if (cache_clean_ptr)
      *cache_clean_ptr = 0;
    int did_commit = 0;
    uint32_t accept_counts[AIAH_MAX_CONCURRENT_REQS] = {0u};
    if (want_autocommit) {
      MultiReqAutoCommitExt ac_cfg;
      ac_cfg.magic = AIAH_MULTIREQ_AUTOCOMMIT_MAGIC;
      ac_cfg.flags = ac_ext->flags;
      ac_cfg.end_think_tok = ac_ext->end_think_tok;
      ac_cfg.n_stop_tokens = ac_ext->n_stop_tokens;
      for (uint32_t r = 0u; r < AIAH_MAX_CONCURRENT_REQS; r++) {
        ac_cfg.reasoning_rem[r] = ac_ext->reasoning_rem[r];
        ac_cfg.remaining_budget[r] = ac_ext->remaining_budget[r];
        ac_cfg.accept_counts_out[r] = 0u;
      }
      for (uint32_t si = 0u; si < AIAH_MULTIREQ_MAX_STOP_TOKENS; si++)
        ac_cfg.stop_tokens[si] = ac_ext->stop_tokens[si];
      model_forward_batch_multi_req_spec_autocommit(
          &splan, argmax_tmp, &nan_mask, &ac_cfg, accept_counts, &did_commit);
      if (did_commit) {
        for (uint32_t r = 0u; r < n_reqs; r++) {
          uint32_t acc = accept_counts[r];
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
          uint32_t sid = splan.slot_ids[r];
          uint32_t off = splan.token_offsets[r];
          uint32_t sp = splan.shared_prefix_len;
          if (sp == 0u && splan.base_positions[r] == 0u)
            mtp_multireq_reset_slot(sid);
          for (uint32_t k = 0u; k < acc; k++) {
            mtp_multireq_record_slot_token(sid, sp, splan.positions[off + k],
                                           splan.tokens[off + k]);
          }
#endif
          ac_ext->accept_counts_out[r] = acc;
        }
        __atomic_store_n(&ac_ext->magic, AIAH_MULTIREQ_AUTOCOMMIT_DONE_MAGIC,
                         __ATOMIC_RELEASE);
      } else {
        // Consume stale "ACM1" so a later wave without ac_ext cannot auto-commit
        // using leftover parameters from this uncommitted (e.g. NaN) wave.
        __atomic_store_n(&ac_ext->magic, 0u, __ATOMIC_RELEASE);
      }
    } else {
      model_forward_batch_multi_req_spec(&splan, (float *)0, argmax_tmp,
                                         &nan_mask);
    }
    uint64_t elapsed = aiah_rdtsc() - t0;
    if (did_commit) {
      multireq_has_last_spec = 0;
    } else {
      multireq_last_splan = splan;
      multireq_has_last_spec = 1;
    }
    for (uint32_t r = 0u; r < n_reqs; r++)
      pkt->token_counts[r] = splan.token_counts[r];
    for (uint32_t t = 0u; t < total; t++) {
      pkt->tokens[t] = splan.tokens[t];
      pkt->argmax_out[t] = argmax_tmp[t];
    }
    pkt->total_tokens = total;
    pkt->nan_mask = nan_mask;
    pkt->wave_cycles = elapsed;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_DONE, __ATOMIC_RELEASE);
    return;
  }
  default:
    pkt->nan_mask = 0u;
    pkt->wave_cycles = 0ull;
    __atomic_store_n(&pkt->status, AIAH_MULTIREQ_STATUS_ERROR,
                     __ATOMIC_RELEASE);
    return;
  }
}

static void __attribute__((unused))
handle_multireq_wave_ex(volatile MultiReqShmPacket *pkt,
                        const volatile uint32_t *prefill_ext, unsigned n_vocab,
                        unsigned active_ctx, int *cache_clean_ptr) {
  handle_multireq_wave_full(pkt, prefill_ext,
                            (volatile MultiReqAutoCommitExt *)0,
                            (volatile uint32_t *)0, n_vocab, active_ctx,
                            cache_clean_ptr);
}

static void handle_multireq_wave(volatile MultiReqShmPacket *pkt,
                                 unsigned n_vocab, unsigned active_ctx,
                                 int *cache_clean_ptr) {
#ifndef AIAH_HOST_TEST
  const volatile uint32_t *prefill_ext = SAMPLER_MULTIREQ_PREFILL_EXT;
  volatile MultiReqAutoCommitExt *ac_ext = SAMPLER_MULTIREQ_AUTOCOMMIT_EXT;
  volatile uint32_t *argmax_ext = SAMPLER_MULTIREQ_ARGMAX_EXT;
#else
  const volatile uint32_t *prefill_ext = (const volatile uint32_t *)0;
  volatile MultiReqAutoCommitExt *ac_ext = (volatile MultiReqAutoCommitExt *)0;
  volatile uint32_t *argmax_ext = (volatile uint32_t *)0;
#endif
  handle_multireq_wave_full(pkt, prefill_ext, ac_ext, argmax_ext, n_vocab,
                            active_ctx, cache_clean_ptr);
}
#endif

typedef enum {
  GUEST_PHASE_BOOT = 0,
  GUEST_PHASE_PARSE_CMDLINE,
  GUEST_PHASE_INIT_CACHE_AND_SMP,
  GUEST_PHASE_WAIT_REQUEST,
#if AIAH_ENABLE_MULTIREQ
  GUEST_PHASE_MULTIREQ_WAVE,
#endif
  GUEST_PHASE_PREPARE_REQUEST,
  GUEST_PHASE_RESTORE_CHECKPOINT,
  GUEST_PHASE_PREFILL_PREFIX,
  GUEST_PHASE_DECODE,
  GUEST_PHASE_DONE,
} GuestPhase;

void aiah_main(unsigned magic, const unsigned *info) {
  GuestPhase phase = GUEST_PHASE_BOOT;
  const char *s = 0;
  unsigned count = 0;
  unsigned ignore_eos = 0;
  unsigned requested_vcpus = 0;
  unsigned prompt_count = 0;
  int checkpoint_saved = 0;
  int checkpoint2_saved = 1;
  int cache_clean = 0;
  int final_token_fused = 0;
  unsigned pos = 0;
  unsigned checkpoint_stride = 1024u;
  unsigned next_checkpoint = 0;
  unsigned n_vocab = model_vocab_size();
  uint64_t draft_model_bytes = 0;
#if AIAH_ENABLE_NGRAM_SPEC
  unsigned hist_len = 0;
#endif
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
  unsigned pending_draft_save_slot1 = 0u, pending_draft_save_cp1 = 0u;
  unsigned pending_draft_save_slot2 = 0u, pending_draft_save_cp2 = 0u;
  unsigned pending_kv_save_slot = 0u, pending_kv_save_cp = 0u;
#endif

  while (phase != GUEST_PHASE_DONE) {
    switch (phase) {
    case GUEST_PHASE_BOOT: {
      if (magic != 0x2badb002u || !(info[0] & 4u))
        fail();
#ifndef AIAH_HOST_TEST
      unsigned leaf = 1, features;
      __asm__("cpuid" : "+a"(leaf), "=c"(features) : : "ebx", "edx");
      if (!(features & (1u << 9))) {
        print("Aiah metal kernel needs SSSE3\n");
        stop(1);
      }
#endif
      s = (const char *)(uintptr_t)info[4];
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      model_index();
      n_vocab = model_vocab_size();
      use_avx2 = enable_simd();
      init_half();
      print("Aiah weights ready (" AIAH_MODEL_NAME ")\n");
      phase = GUEST_PHASE_PARSE_CMDLINE;
      break;
    }
    case GUEST_PHASE_PARSE_CMDLINE: {
      if (!s || *s++ != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      count = decimal(&s);
      if (*s++ != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      ignore_eos = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      active_context = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      sampler_enabled = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      requested_vcpus = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      reuse_checkpoint = decimal(&s);
      if (*s != ' ')
        fail();
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      save_checkpoint = decimal(&s);
      persistent_mode = 0;
      draft_model_bytes = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
      moe_self_spec_enabled = 0u;
#endif
      while (*s == ' ') {
        s++;
        const char *kstart = s;
        while (*s && *s != '=' && *s != ' ')
          s++;
        size_t klen = (size_t)(s - kstart);
        if (*s++ != '=')
          fail();
        if (str_key_equals(kstart, klen, "persistent")) {
          persistent_mode = decimal(&s);
        } else if (str_key_equals(kstart, klen, "draft_bytes")) {
          draft_model_bytes = decimal_u64(&s);
        } else if (str_key_equals(kstart, klen, "stride")) {
          checkpoint_stride = decimal(&s);
        } else if (str_key_equals(kstart, klen, "moe_self_spec")) {
          unsigned flag = decimal(&s);
          if (flag > 1u)
            fail();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
          moe_self_spec_enabled = flag;
#endif
        } else {
          fail();
        }
      }
      if (*s || sampler_enabled > 1u || ignore_eos > 1u ||
          persistent_mode > 1u || !active_context ||
          active_context > MODEL_CONTEXT || checkpoint_stride < 64u ||
          (checkpoint_stride % 64u) != 0u ||
          (!persistent_mode && (!count || count > MODEL_CONTEXT)))
        fail();
      phase = GUEST_PHASE_INIT_CACHE_AND_SMP;
      break;
    }
    case GUEST_PHASE_INIT_CACHE_AND_SMP: {
      start_aps(requested_vcpus);
      size_t cap = (size_t)(CACHE_ALIAS_END - CACHE_STORAGE_BASE);
      model_init_cache((uintptr_t)CACHE_STORAGE_BASE, cap, active_context);
      cache_clean = 1;
      model_fault_weights();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
      if (draft_model_bytes >= 4ull) {
        const uint8_t *draft_base = (const uint8_t *)(uintptr_t)DRAFT_MODEL_BASE;
        uint32_t dmagic;
        __builtin_memcpy(&dmagic, draft_base, sizeof(dmagic));
        if (dmagic == AIAH_MTP_MAGIC) {
          if (mtp_index(draft_base, draft_model_bytes)) {
            if (mtp_init_cache((uintptr_t)DRAFT_CACHE_BASE,
                               (size_t)DRAFT_CACHE_BYTES, active_context)) {
              mtp_fault_weights();
              mtp_try_load_shortlist();
              qwen_capture_h_f16 = mtp_target_h_f16;
              qwen_capture_h_max = active_context;
              for (unsigned ms = 0u; ms < AIAH_MAX_CONCURRENT_REQS; ms++)
                qwen_multireq_capture_h_f16[ms] = mtp_mr_target_h_f16[ms];
              print("Draft model ready (Qwen3.5-4B-MTP)\n");
            }
          }
        }
#if AIAH_ENABLE_LEGACY_DRAFT
        else if (draft_index(draft_base, draft_model_bytes)) {
          if (draft_init_cache((uintptr_t)DRAFT_CACHE_BASE,
                               (size_t)DRAFT_CACHE_BYTES, active_context)) {
            draft_fault_weights();
            print("Draft model ready (Qwen3.5-0.8B)\n");
          }
        }
#endif
      }
#else
      (void)draft_model_bytes;
#endif
      if (persistent_mode) {
        print("guest-ready\n");
        phase = GUEST_PHASE_WAIT_REQUEST;
      } else {
        phase = GUEST_PHASE_PREPARE_REQUEST;
      }
      break;
    }
    case GUEST_PHASE_WAIT_REQUEST: {
#ifndef AIAH_HOST_TEST
      if (ap_workers) {
        __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_IDLE, __ATOMIC_RELEASE);
        __asm__ volatile("outl %0,%w1" ::"a"(2u), "d"(0xf5) : "memory");
      }
      __asm__ volatile("outl %0,%w1" ::"a"(0u), "d"(0xf5) : "memory");
      if (ap_workers)
        __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_RUNNING, __ATOMIC_RELEASE);
#endif
      count = __atomic_load_n(&PERSISTENT_REQ->count, __ATOMIC_ACQUIRE);
#if AIAH_ENABLE_MULTIREQ
      if (count == AIAH_MULTIREQ_PERSISTENT_SENTINEL) {
        phase = GUEST_PHASE_MULTIREQ_WAVE;
        break;
      }
#endif
      ignore_eos = __atomic_load_n(&PERSISTENT_REQ->ignore_eos, __ATOMIC_ACQUIRE);
      sampler_enabled =
          __atomic_load_n(&PERSISTENT_REQ->sampler_enabled, __ATOMIC_ACQUIRE);
      reuse_checkpoint =
          __atomic_load_n(&PERSISTENT_REQ->reuse_checkpoint, __ATOMIC_ACQUIRE);
      save_checkpoint =
          __atomic_load_n(&PERSISTENT_REQ->save_checkpoint, __ATOMIC_ACQUIRE);
      reuse_slot =
          __atomic_load_n(&PERSISTENT_REQ->reuse_slot, __ATOMIC_ACQUIRE);
      save_ram_slot =
          __atomic_load_n(&PERSISTENT_REQ->save_ram_slot, __ATOMIC_ACQUIRE);
      save_checkpoint_2 =
          __atomic_load_n(&PERSISTENT_REQ->save_checkpoint_2, __ATOMIC_ACQUIRE);
      save_ram_slot_2 =
          __atomic_load_n(&PERSISTENT_REQ->save_ram_slot_2, __ATOMIC_ACQUIRE);
      reasoning_budget =
          __atomic_load_n(&PERSISTENT_REQ->reasoning_budget, __ATOMIC_ACQUIRE);
      end_think_token =
          __atomic_load_n(&PERSISTENT_REQ->end_think_token, __ATOMIC_ACQUIRE);
      sampler_write_logits =
          __atomic_load_n(&PERSISTENT_REQ->write_logits, __ATOMIC_ACQUIRE);
      skip_slot0 =
          __atomic_load_n(&PERSISTENT_REQ->skip_slot0, __ATOMIC_ACQUIRE);
      reasoning_tokens = 0u;
      in_thinking = (end_think_token > 0u) ? 1u : 0u;
      if (sampler_enabled > 1u || ignore_eos > 1u || !count ||
          count > active_context)
        fail();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      if (reuse_slot > QWEN_RAM_CACHE_SLOTS ||
          save_ram_slot > QWEN_RAM_CACHE_SLOTS ||
          save_ram_slot_2 > QWEN_RAM_CACHE_SLOTS)
        fail();
      if (save_checkpoint_2 && !save_ram_slot_2)
        fail();
#if AIAH_ENABLE_BATCH_PREFILL
      {
        unsigned hint_n = __atomic_load_n(SAMPLER_HINT_COUNT, __ATOMIC_ACQUIRE);
        if (hint_n == SAMPLER_HINT_CLEAR_SENTINEL) {
          draft_hint_count = 0u;
          __atomic_store_n(SAMPLER_HINT_COUNT, 0u, __ATOMIC_RELEASE);
        } else if (hint_n > 0u) {
          if (hint_n > SAMPLER_HINT_MAX)
            hint_n = SAMPLER_HINT_MAX;
          unsigned dh_n = 0u;
          persist_hist_push(0xffffffffu);
          for (unsigned hi = 0; hi < hint_n; hi++) {
            uint32_t htok = SAMPLER_HINT_TOKENS[hi];
            if (htok < n_vocab || htok == 0xffffffffu) {
              persist_hist_push(htok);
              draft_hint_toks[dh_n++] = htok;
            }
          }
          draft_hint_count = dh_n;
          persist_hist_push(0xffffffffu);
          __atomic_store_n(SAMPLER_HINT_COUNT, 0u, __ATOMIC_RELEASE);
        }
      }
#endif
#else
      if (reuse_slot || save_ram_slot || save_checkpoint_2 || save_ram_slot_2)
        fail();
#endif
      if (reuse_checkpoint == 0 && !cache_clean) {
        size_t cap = (size_t)(CACHE_ALIAS_END - CACHE_STORAGE_BASE);
        model_init_cache((uintptr_t)CACHE_STORAGE_BASE, cap, active_context);
        cache_clean = 1;
#if AIAH_ENABLE_MULTIREQ
        multireq_has_last_spec = 0;
#endif
      }
      phase = GUEST_PHASE_PREPARE_REQUEST;
      break;
    }
#if AIAH_ENABLE_MULTIREQ
    case GUEST_PHASE_MULTIREQ_WAVE: {
      handle_multireq_wave(SAMPLER_MULTIREQ, n_vocab, active_context,
                           &cache_clean);
      print("request-done\n");
      phase = GUEST_PHASE_WAIT_REQUEST;
      break;
    }
#endif
    case GUEST_PHASE_PREPARE_REQUEST: {
      cache_clean = 0;
      final_token_fused = 0;
      phase_cycles_reset();
      __atomic_store_n(SAMPLER_REASONING_TOKENS, reasoning_tokens,
                       __ATOMIC_RELEASE);
      __atomic_store_n(SAMPLER_BYPASS_SAMPLE_EVENTS, 0u, __ATOMIC_RELEASE);
      __atomic_store_n(SAMPLER_BYPASS_SPEC_EVENTS, 0u, __ATOMIC_RELEASE);
      __atomic_store_n(SAMPLER_BYPASS_SPEC_ACCEPTED, 0u, __ATOMIC_RELEASE);
      s = (const char *)(uintptr_t)TOKEN_BASE;
      prompt_count = 0;
      const char *scan = s;
      for (;;) {
        unsigned token = decimal(&scan);
        if (token >= n_vocab)
          fail();
        prompt_count++;
        if (*scan != ',')
          break;
        scan++;
      }
      if (*scan || prompt_count > active_context ||
          count > active_context - prompt_count + 1u)
        fail();
      if ((reuse_checkpoint % 16u) || (save_checkpoint % 16u) ||
          reuse_checkpoint > prompt_count - 1u ||
          save_checkpoint > prompt_count - 1u ||
          (save_checkpoint > 0u && reuse_checkpoint > save_checkpoint))
        fail();
      if (save_checkpoint_2 &&
          ((save_checkpoint_2 % 16u) || save_checkpoint_2 <= reuse_checkpoint ||
           save_checkpoint_2 >= save_checkpoint || !save_ram_slot_2))
        fail();
      checkpoint_saved =
          (save_checkpoint == 0u) ||
          (reuse_checkpoint && reuse_checkpoint == save_checkpoint);
      checkpoint2_saved = save_checkpoint_2 == 0u;
      pos = 0;
#if AIAH_ENABLE_NGRAM_SPEC
      token_hist_reset(&hist_len);
#endif
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
      if (moe_self_spec_enabled) {
        moe_draft_dyn_reset();
        if (end_think_token > 0u)
          moe_draft_dyn_add_token(end_think_token);
      }
#endif
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
      pending_draft_save_slot1 = 0u;
      pending_draft_save_cp1 = 0u;
      pending_draft_save_slot2 = 0u;
      pending_draft_save_cp2 = 0u;
      pending_kv_save_slot = 0u;
      pending_kv_save_cp = 0u;
      if (neural_draft_enabled()) {
        mtp_try_load_shortlist();
        if (mtp_enabled)
          mtp_set_end_think_token(end_think_token);
        neural_dyn_reset();
        if (end_think_token > 0u)
          neural_dyn_add_token(end_think_token);
        for (unsigned hi = 0u; hi < draft_hint_count; hi++) {
          if (draft_hint_toks[hi] < n_vocab)
            neural_dyn_add_token(draft_hint_toks[hi]);
        }
        if (reuse_checkpoint == 0u)
          neural_reset_state();
      }
#endif
      next_checkpoint = reuse_checkpoint + checkpoint_stride;
      if (next_checkpoint > save_checkpoint)
        next_checkpoint = save_checkpoint;
      if (reuse_checkpoint > 0) {
        phase = GUEST_PHASE_RESTORE_CHECKPOINT;
      } else {
        if (!skip_slot0)
          __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_RELEASE);
        phase = GUEST_PHASE_PREFILL_PREFIX;
      }
      break;
    }
    case GUEST_PHASE_RESTORE_CHECKPOINT: {
      if (!reuse_checkpoint || reuse_checkpoint >= prompt_count ||
          (reuse_checkpoint % 16u) || !s)
        fail();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      if (reuse_slot > 0u) {
        model_checkpoint_slot(1, reuse_slot, reuse_checkpoint);
#if AIAH_ENABLE_BATCH_PREFILL
        if (neural_draft_enabled())
          neural_checkpoint_slot(1, reuse_slot, reuse_checkpoint,
                                 (const uint32_t *)0);
#endif
        if (save_checkpoint > 0u && reuse_checkpoint == save_checkpoint &&
            !skip_slot0) {
          __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_SEQ_CST);
          model_checkpoint(0);
          __atomic_store_n(CACHE_MARKER, save_checkpoint, __ATOMIC_RELEASE);
        }
      } else
#endif
      {
        if (__atomic_load_n(CACHE_MARKER, __ATOMIC_ACQUIRE) != reuse_checkpoint)
          fail();
        model_checkpoint(1);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
        if (neural_draft_enabled())
          neural_disk_restore(reuse_checkpoint);
#endif
      }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
      if (save_checkpoint > 0u && reuse_checkpoint == save_checkpoint &&
          save_ram_slot > 0u && save_ram_slot != reuse_slot) {
        model_checkpoint_slot(0, save_ram_slot, save_checkpoint);
      }
#endif
      print("cache restored: ");
      number(reuse_checkpoint);
      put('\n');
      if (save_checkpoint > 0u && reuse_checkpoint == save_checkpoint) {
        print("cache saved: ");
        number(save_checkpoint);
        put('\n');
      }
      while (pos < reuse_checkpoint) {
        unsigned rtok = decimal(&s);
#if AIAH_ENABLE_NGRAM_SPEC
        token_hist_push(&hist_len, rtok);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        neural_dyn_add_token(rtok);
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
        if (moe_self_spec_enabled)
          moe_draft_dyn_add_token(rtok);
#endif
#else
        (void)rtok;
#endif
        if (*s != ',')
          fail();
        s++;
        pos++;
      }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
      if (neural_draft_enabled() && save_checkpoint > 0u &&
          reuse_checkpoint == save_checkpoint && save_ram_slot > 0u &&
          save_ram_slot != reuse_slot) {
        // A5: Defer neural draft checkpoint save until after Token 0 is emitted.
        neural_invalidate_slot(save_ram_slot);
        pending_draft_save_slot1 = save_ram_slot;
        pending_draft_save_cp1 = save_checkpoint;
      }
#endif
      phase = GUEST_PHASE_PREFILL_PREFIX;
      break;
    }
    case GUEST_PHASE_PREFILL_PREFIX: {
      while (pos + 1u < prompt_count) {
#if AIAH_ENABLE_BATCH_PREFILL
        int need_cp1 = (save_checkpoint > 0u && !checkpoint_saved);
        int need_cp2 = (save_checkpoint_2 > 0u && !checkpoint2_saved);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        // A5/A6: Fuse the trailing prompt suffix + final prompt token logits
        // into a single weight pass, including single-pass mid-batch DeltaNet
        // checkpoint capture when exactly one checkpoint falls inside the batch.
        if (!need_cp2) {
          unsigned total_remain = prompt_count - pos;
          int fuse_plain = !need_cp1;
          int fuse_mid_cp =
              need_cp1 && pos == reuse_checkpoint &&
              next_checkpoint == save_checkpoint &&
              save_checkpoint > pos && save_checkpoint < prompt_count &&
              (!save_ram_slot || save_checkpoint <= QWEN_RAM_CACHE_MAX_TOKENS);
          if ((fuse_plain || fuse_mid_cp) && total_remain >= 2u &&
              total_remain <= AIAH_PREFILL_BATCH) {
            unsigned batch_tokens[AIAH_PREFILL_BATCH];
            for (unsigned bi = 0; bi < total_remain; bi++) {
              unsigned tok = decimal(&s);
              if (tok >= n_vocab)
                fail();
              if (bi + 1u < total_remain) {
                if (*s != ',')
                  fail();
                s++;
              } else if (*s) {
                fail();
              }
              batch_tokens[bi] = tok;
              token_hist_push(&hist_len, tok);
              neural_dyn_add_token(tok);
            }
            persist_hist_push_prompt_tail(token_hist, hist_len);
            model_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : 0;
            model_argmax_ignore_eos = (int)ignore_eos;
            model_argmax_valid = 0;
            mv_lm_forced_skip_mask = 0ull;
            if (!in_thinking && sampler_enabled) {
              unsigned subset_count = __atomic_load_n(
                  SAMPLER_GRAMMAR_SUBSET_COUNT, __ATOMIC_ACQUIRE);
              __atomic_store_n(SAMPLER_GRAMMAR_SUBSET_COUNT, 0u,
                               __ATOMIC_RELEASE);
              if (subset_count > 0u &&
                  subset_count <= SAMPLER_GRAMMAR_SUBSET_MAX) {
                mv_lm_subset_ids = SAMPLER_GRAMMAR_SUBSET_IDS;
                mv_lm_subset_count = subset_count;
              } else {
                mv_lm_subset_ids = (const uint32_t *)0;
                mv_lm_subset_count = 0u;
              }
            } else {
              mv_lm_subset_ids = (const uint32_t *)0;
              mv_lm_subset_count = 0u;
            }
            if (fuse_mid_cp) {
              unsigned cp_rel = save_checkpoint - pos;
              if (!skip_slot0)
                __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_SEQ_CST);
              uint64_t t_pf0 = aiah_rdtsc();
              model_forward_batch_last_logits_cp(batch_tokens, total_remain,
                                                 pos, cp_rel, skip_slot0 ? 0 : 1,
                                                 save_ram_slot);
              phase_cycles_add(PHASE_IDX_PREFILL, aiah_rdtsc() - t_pf0);
              if (!skip_slot0)
                __atomic_store_n(CACHE_MARKER, save_checkpoint,
                                 __ATOMIC_RELEASE);
              checkpoint_saved = 1;
              if (save_ram_slot > 0u) {
                // Defer RAM slot KV slice copy until after Token 0 is printed.
                pending_kv_save_slot = save_ram_slot;
                pending_kv_save_cp = save_checkpoint;
                if (neural_draft_enabled()) {
                  neural_invalidate_slot(save_ram_slot);
                  pending_draft_save_slot1 = save_ram_slot;
                  pending_draft_save_cp1 = save_checkpoint;
                }
              }
              print("cache saved: ");
              number(save_checkpoint);
              put('\n');
            } else {
              uint64_t t_pf0 = aiah_rdtsc();
              model_forward_batch_last_logits(batch_tokens, total_remain, pos);
              phase_cycles_add(PHASE_IDX_PREFILL, aiah_rdtsc() - t_pf0);
            }
            mv_lm_forced_skip_mask = 0ull;
            mv_lm_subset_ids = (const uint32_t *)0;
            mv_lm_subset_count = 0u;
            pos += total_remain;
            final_token_fused = 1;
            break;
          }
        }
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE ||                                   \
    AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
        if (!need_cp1 && !need_cp2) {
          unsigned total_remain = prompt_count - pos;
          if (total_remain >= 2u && total_remain <= AIAH_PREFILL_BATCH) {
            unsigned batch_tokens[AIAH_PREFILL_BATCH];
            for (unsigned bi = 0u; bi < total_remain; bi++) {
              unsigned tok = decimal(&s);
              if (tok >= n_vocab)
                fail();
              if (bi + 1u < total_remain) {
                if (*s != ',')
                  fail();
                s++;
              } else if (*s) {
                fail();
              }
              batch_tokens[bi] = tok;
              token_hist_push(&hist_len, tok);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
              if (moe_self_spec_enabled)
                moe_draft_dyn_add_token(tok);
#endif
            }
            persist_hist_push_prompt_tail(token_hist, hist_len);
            model_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : 0;
            model_argmax_ignore_eos = (int)ignore_eos;
            model_argmax_valid = 0;
            {
              uint64_t t_pf0 = aiah_rdtsc();
              model_forward_batch_last_logits(batch_tokens, total_remain, pos);
              phase_cycles_add(PHASE_IDX_PREFILL, aiah_rdtsc() - t_pf0);
            }
            pos += total_remain;
            final_token_fused = 1;
            break;
          }
        }
#endif
        unsigned remain = (prompt_count - 1u) - pos;
        if (need_cp1 && next_checkpoint > pos) {
          unsigned to_cp = next_checkpoint - pos;
          if (to_cp < remain)
            remain = to_cp;
        }
        if (need_cp2 && save_checkpoint_2 > pos) {
          unsigned to_cp2 = save_checkpoint_2 - pos;
          if (to_cp2 < remain)
            remain = to_cp2;
        }
        if (remain > AIAH_PREFILL_BATCH)
          remain = AIAH_PREFILL_BATCH;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        if (!need_cp1 && !need_cp2 &&
            prompt_count - pos == AIAH_PREFILL_BATCH + 1u &&
            remain == AIAH_PREFILL_BATCH) {
          remain = AIAH_PREFILL_BATCH - 3u;
        }
#endif
        unsigned batch_tokens[AIAH_PREFILL_BATCH];
        for (unsigned bi = 0; bi < remain; bi++) {
          unsigned tok = decimal(&s);
          if (tok >= n_vocab || *s != ',')
            fail();
          s++;
          batch_tokens[bi] = tok;
#if AIAH_ENABLE_NGRAM_SPEC
          token_hist_push(&hist_len, tok);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
          neural_dyn_add_token(tok);
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
          if (moe_self_spec_enabled)
            moe_draft_dyn_add_token(tok);
#endif
#endif
        }
        {
          uint64_t t_pf0 = aiah_rdtsc();
          if (remain == 1u) {
            model_forward(batch_tokens[0], pos++, 0);
          } else {
            model_forward_batch(batch_tokens, remain, pos);
            pos += remain;
          }
          phase_cycles_add(PHASE_IDX_PREFILL, aiah_rdtsc() - t_pf0);
        }
#else
        unsigned tok = decimal(&s);
        if (tok >= n_vocab || *s != ',')
          fail();
        s++;
        {
          uint64_t t_pf0 = aiah_rdtsc();
          model_forward(tok, pos++, 0);
          phase_cycles_add(PHASE_IDX_PREFILL, aiah_rdtsc() - t_pf0);
        }
#endif
        if (!checkpoint2_saved && pos == save_checkpoint_2) {
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
          model_checkpoint_slot(0, save_ram_slot_2, pos);
#if AIAH_ENABLE_BATCH_PREFILL
          if (neural_draft_enabled()) {
            // A5: Defer neural draft checkpoint save until after Token 0.
            neural_invalidate_slot(save_ram_slot_2);
            pending_draft_save_slot2 = save_ram_slot_2;
            pending_draft_save_cp2 = pos;
          }
#endif
#endif
          checkpoint2_saved = 1;
        }
        if (pos == next_checkpoint && !checkpoint_saved) {
          if (!skip_slot0) {
            __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_SEQ_CST);
            model_checkpoint(0);
            __atomic_store_n(CACHE_MARKER, pos, __ATOMIC_RELEASE);
          }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
          if (pos == save_checkpoint && save_ram_slot > 0u) {
            model_checkpoint_slot(0, save_ram_slot, pos);
#if AIAH_ENABLE_BATCH_PREFILL
            if (neural_draft_enabled()) {
              // A5: Defer neural draft checkpoint save until after Token 0.
              neural_invalidate_slot(save_ram_slot);
              pending_draft_save_slot1 = save_ram_slot;
              pending_draft_save_cp1 = pos;
            }
#endif
          }
#endif
          checkpoint_saved = pos == save_checkpoint;
          next_checkpoint = save_checkpoint - pos > checkpoint_stride
                                ? pos + checkpoint_stride
                                : save_checkpoint;
          print("cache saved: ");
          number(pos);
          put('\n');
        }
      }
      if (!final_token_fused && pos != prompt_count - 1u)
        fail();
      phase = GUEST_PHASE_DECODE;
      break;
    }
    case GUEST_PHASE_DECODE: {
      if (save_checkpoint && !checkpoint_saved)
        fail();
      if (save_checkpoint_2 && !checkpoint2_saved)
        fail();
      if (!final_token_fused) {
        if (!s || pos != prompt_count - 1u || pos >= MODEL_CONTEXT)
          fail();
        unsigned final_token = decimal(&s);
        if (final_token >= n_vocab || *s)
          fail();
#if AIAH_ENABLE_NGRAM_SPEC
        token_hist_push(&hist_len, final_token);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
        neural_dyn_add_token(final_token);
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
        if (moe_self_spec_enabled)
          moe_draft_dyn_add_token(final_token);
#endif
        persist_hist_push_prompt_tail(token_hist, hist_len);
#endif
        model_logits_dst =
            (sampler_enabled && (sampler_write_logits || !in_thinking))
                ? SAMPLER_LOGITS
                : 0;
        model_argmax_ignore_eos = (int)ignore_eos;
        model_argmax_valid = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
        mv_lm_forced_skip_mask = 0ull;
        if (!in_thinking && sampler_enabled) {
          unsigned subset_count =
              __atomic_load_n(SAMPLER_GRAMMAR_SUBSET_COUNT, __ATOMIC_ACQUIRE);
          __atomic_store_n(SAMPLER_GRAMMAR_SUBSET_COUNT, 0u, __ATOMIC_RELEASE);
          if (subset_count > 0u &&
              subset_count <= SAMPLER_GRAMMAR_SUBSET_MAX) {
            mv_lm_subset_ids = SAMPLER_GRAMMAR_SUBSET_IDS;
            mv_lm_subset_count = subset_count;
          } else {
            mv_lm_subset_ids = (const uint32_t *)0;
            mv_lm_subset_count = 0u;
          }
        } else {
          mv_lm_subset_ids = (const uint32_t *)0;
          mv_lm_subset_count = 0u;
        }
#endif
        {
          uint64_t t_pf0 = aiah_rdtsc();
          model_forward(final_token, pos++, 1);
          phase_cycles_add(PHASE_IDX_PREFILL, aiah_rdtsc() - t_pf0);
        }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
        mv_lm_forced_skip_mask = 0ull;
        mv_lm_subset_ids = (const uint32_t *)0;
        mv_lm_subset_count = 0u;
#endif
      } else {
        if (pos != prompt_count || pos > MODEL_CONTEXT)
          fail();
      }
      if (count > MODEL_CONTEXT - pos + 1u)
        fail();
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
      {
        unsigned cur_token = select_token(ignore_eos, sampler_enabled);
        if (sampler_enabled && in_thinking && end_think_token > 0u) {
          if (cur_token == end_think_token)
            in_thinking = 0u;
          else
            reasoning_tokens++;
        }
        print_token_line(cur_token);
        if (pending_kv_save_slot) {
          model_checkpoint_slot_kv_only(pending_kv_save_slot,
                                        pending_kv_save_cp);
          pending_kv_save_slot = 0u;
        }
        unsigned emitted = 1u;
        token_hist_push(&hist_len, cur_token);
        neural_dyn_add_token(cur_token);
        persist_hist_push(cur_token);
        unsigned spec_cooldown = 0;
        int last_grammar_miss = 0;
        unsigned spec_max_k = 7u;
        unsigned guest_spec_events = 0u;
        unsigned guest_spec_accepted = 0u;
        unsigned draft_adaptive_k = 4u;
        unsigned draft_events = 0u;
        unsigned draft_accepted = 0u;
        unsigned draft_drafted = 0u;
        while (emitted < count && !model_end_of_generation(cur_token)) {
          if (persistent_mode &&
              __atomic_load_n(&PERSISTENT_REQ->stop_early, __ATOMIC_ACQUIRE))
            break;
          unsigned remain = count - emitted;
          unsigned draft[QWEN_SPEC_ROLLBACK_SLOTS];
          unsigned draft_k = 0;
          int from_grammar_draft = 0;
          uint64_t grammar_forced_mask = 0ull;
          int has_grammar_bonus = 0;
          unsigned grammar_bonus_tok = 0u;
          int from_neural_draft = 0;
          unsigned mtp_ext_prefix = 0u;
          int fused_r_rem1 = 0;
          int b3_spliced = 0;
          unsigned match_len = 0u;
          int from_persist = 0;
          int thinking_capped =
              (in_thinking && end_think_token > 0u && end_think_token < n_vocab);
          unsigned r_rem = 0u;
          if (thinking_capped) {
            r_rem = reasoning_budget > reasoning_tokens
                        ? reasoning_budget - reasoning_tokens
                        : 0u;
          }
          int at_r_rem0 = (thinking_capped && r_rem == 0u);
          int at_r_rem1 = (thinking_capped && r_rem == 1u);
          int can_spec = remain >= 2u && pos + 2u <= active_context &&
                         (!sampler_enabled ||
                          (!ignore_eos &&
                           __atomic_load_n(SAMPLER_SPEC_CAP, __ATOMIC_ACQUIRE) ==
                               1u));
          if (can_spec) {
            unsigned max_k_cap = QWEN_SPEC_ROLLBACK_SLOTS;
            if (remain - 1u < max_k_cap)
              max_k_cap = remain - 1u;
            if (active_context - pos - 1u < max_k_cap)
              max_k_cap = active_context - pos - 1u;
            unsigned b3_max_k_cap = max_k_cap;
            if (!sampler_enabled && thinking_capped && r_rem >= 2u) {
              if (r_rem - 1u < max_k_cap)
                max_k_cap = r_rem - 1u;
            }
            unsigned max_k = spec_max_k < max_k_cap ? spec_max_k : max_k_cap;
            if (at_r_rem1) {
              // At r_rem == 1 (thinking token #r_budget): DO NOT let Priority 1
              // consume SAMPLER_GRAMMAR_DRAFT as draft[0] (tokenizer proactively
              // publishes [</think>, ...] for slot 1, not slot 0).
              // Fuse 1-step MTP for draft[0] + forced </think> at draft[1] +
              // post-</think> continuation at draft[2..].
              if (neural_draft_enabled()) {
                if (pending_draft_save_slot2) {
                  neural_checkpoint_slot(0, pending_draft_save_slot2,
                                         pending_draft_save_cp2, token_hist);
                  pending_draft_save_slot2 = 0u;
                }
                if (pending_draft_save_slot1) {
                  neural_checkpoint_slot(0, pending_draft_save_slot1,
                                         pending_draft_save_cp1, token_hist);
                  pending_draft_save_slot1 = 0u;
                }
                {
                  uint64_t t_mtp0 = aiah_rdtsc();
                  draft_k = neural_generate(token_hist, pos, cur_token, 1u,
                                            (int)ignore_eos, draft);
                  phase_cycles_add(PHASE_IDX_MTP_DRAFT, aiah_rdtsc() - t_mtp0);
                }
                if (draft_k >= 1u)
                  from_neural_draft = 1;
                if (draft_k == 1u && !model_end_of_generation(draft[0]) &&
                    draft[0] != end_think_token && remain >= 3u &&
                    pos + 3u <= active_context) {
                  fused_r_rem1 = 1;
                  draft[1] = end_think_token;
                  mv_lm_runner_up_count[1] = 0u;
                  draft_k = 2u;
                  if (sampler_enabled) {
                    unsigned gk = __atomic_load_n(SAMPLER_GRAMMAR_DRAFT_COUNT,
                                                  __ATOMIC_ACQUIRE);
                    if (gk >= 2u && gk <= SAMPLER_GRAMMAR_DRAFT_MAX &&
                        SAMPLER_GRAMMAR_DRAFT[0] == end_think_token) {
                      unsigned copy_n = gk - 1u;
                      if (copy_n > max_k_cap - 2u)
                        copy_n = max_k_cap - 2u;
                      for (unsigned di = 0u; di < copy_n; di++) {
                        draft[2u + di] = SAMPLER_GRAMMAR_DRAFT[1u + di];
                        mv_lm_runner_up_count[2u + di] = 0u;
                      }
                      draft_k = 2u + copy_n;
                    }
                    __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                                     __ATOMIC_RELEASE);
                    __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                                     __ATOMIC_RELEASE);
                    __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                                     __ATOMIC_RELEASE);
                  } else if (max_k_cap > 2u) {
                    unsigned cont_k = lookup_hint_after_end_think(
                        draft + 2u, max_k_cap - 2u);
                    for (unsigned di = 0u; di < cont_k; di++)
                      mv_lm_runner_up_count[2u + di] = 0u;
                    draft_k = 2u + cont_k;
                  }
                } else if (sampler_enabled) {
                  __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                                   __ATOMIC_RELEASE);
                  __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                                   __ATOMIC_RELEASE);
                  __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                                   __ATOMIC_RELEASE);
                }
              } else if (sampler_enabled) {
                __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                                 __ATOMIC_RELEASE);
                __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                                 __ATOMIC_RELEASE);
                __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                                 __ATOMIC_RELEASE);
              }
            } else {
              // Priority 1: Grammar-constrained draft (0 ms), or non-sampler
              // post-</think> hint draft (at forced r_rem == 0 or right after
              // emitting end_think_token).
              if (sampler_enabled && !last_grammar_miss) {
                unsigned orig_gk = __atomic_load_n(SAMPLER_GRAMMAR_DRAFT_COUNT,
                                                   __ATOMIC_ACQUIRE);
                if (orig_gk >= 1u) {
                  unsigned gk = orig_gk;
                  unsigned g_cap = max_k_cap;
                  if (gk > g_cap)
                    gk = g_cap;
                  if (gk > SAMPLER_GRAMMAR_DRAFT_MAX)
                    gk = SAMPLER_GRAMMAR_DRAFT_MAX;
                  for (unsigned di = 0; di < gk; di++)
                    draft[di] = SAMPLER_GRAMMAR_DRAFT[di];
                  if (orig_gk > gk && gk < SAMPLER_GRAMMAR_DRAFT_MAX) {
                    grammar_bonus_tok = SAMPLER_GRAMMAR_DRAFT[gk];
                    has_grammar_bonus = 1;
                  }
                  draft_k = gk;
                  from_grammar_draft = 1;
                  if (!in_thinking) {
                    uint32_t flo = __atomic_load_n(
                        SAMPLER_GRAMMAR_FORCED_MASK_LO, __ATOMIC_ACQUIRE);
                    uint32_t fhi = __atomic_load_n(
                        SAMPLER_GRAMMAR_FORCED_MASK_HI, __ATOMIC_ACQUIRE);
                    grammar_forced_mask =
                        (uint64_t)flo | ((uint64_t)fhi << 32);
                  }
                }
                __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                                 __ATOMIC_RELEASE);
                __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                                 __ATOMIC_RELEASE);
                __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                                 __ATOMIC_RELEASE);
              } else if (sampler_enabled) {
                __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                                 __ATOMIC_RELEASE);
                __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                                 __ATOMIC_RELEASE);
                __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                                 __ATOMIC_RELEASE);
              } else if (!sampler_enabled && at_r_rem0) {
                draft[0] = end_think_token;
                draft_k = 1u;
                if (max_k_cap > 1u) {
                  draft_k += lookup_hint_after_end_think(draft + 1u,
                                                         max_k_cap - 1u);
                }
              } else if (!sampler_enabled && !in_thinking &&
                         end_think_token > 0u &&
                         cur_token == end_think_token) {
                draft_k = lookup_hint_after_end_think(draft, max_k_cap);
              }
              // Priority 1.5: PR-Diff AST/Symbol Prefix Trie drafter (< 500 ns
              // O(log N) binary search, zero allocation). Runs right after
              // Grammar and ahead of O(hist_len) n-gram / neural MTP whenever
              // SAMPLER_DIFF_TRIE holds DIFF_TRIE_MAGIC and yields a strong
              // multi-token (valid_tk >= 2) unambiguous diff symbol/hunk
              // continuation; strictly NEVER appends after MTP (Graveyard #171).
              if (draft_k == 0u && hist_len >= 2u && max_k_cap >= 2u) {
#ifndef AIAH_HOST_TEST
                uint32_t trie_magic = 0u;
                __builtin_memcpy(&trie_magic, SAMPLER_DIFF_TRIE,
                                 sizeof(trie_magic));
                if (trie_magic == DIFF_TRIE_MAGIC) {
                  unsigned trie_cap = max_k_cap < 12u ? max_k_cap : 12u;
                  uint32_t prev2 = token_hist[hist_len - 2u];
                  uint32_t prev1 = token_hist[hist_len - 1u];
                  unsigned tk = diff_trie_lookup(SAMPLER_DIFF_TRIE,
                                                 DIFF_TRIE_MAX_BYTES, prev2,
                                                 prev1, draft, trie_cap);
                  unsigned valid_tk = 0u;
                  while (valid_tk < tk) {
                    uint32_t tok = draft[valid_tk];
                    if (tok >= n_vocab)
                      break;
                    valid_tk++;
                    if (model_end_of_generation(tok))
                      break;
                  }
                  if (valid_tk >= 2u) {
                    draft_k = valid_tk;
                    match_len = 0u;
                    from_persist = 0;
                    phase_cycles_add(PHASE_IDX_DIFF_TRIE_HITS, 1ull);
                    phase_cycles_add(PHASE_IDX_DIFF_TRIE_DRAFTED,
                                     (uint64_t)valid_tk);
                  }
                }
#endif
              }
              // Priority 2: N-gram match (0 ms). When neural draft (MTP or 0.8B)
              // is active, accept strong 4+-gram matches (draft_k >= 2) and
              // prompt-copy-only 3-gram matches (draft_k >= 2, or >= 3 when
              // MTP is thinking); when MTP is thinking, also require
              // match_len >= 5 (and draft_k >= 4 for match_len < 10) on
              // cross-request persist_hist matches so weak hijacks yield to MTP.
              if (draft_k == 0u && max_k >= 1u) {
                unsigned cap_weak = spec_cooldown > 0u ? 2u : 3u;
                int use_neural = neural_draft_enabled();
                int strict_mtp_think = (use_neural && mtp_enabled && in_thinking);
                draft_k = lookup_ngram_draft(token_hist, hist_len, prompt_count,
                                             use_neural, strict_mtp_think,
                                             max_k, max_k_cap, cap_weak, draft,
                                             &match_len, &from_persist);
                if (use_neural) {
                  int reject_weak = (match_len < 3u || draft_k < 2u);
                  if (strict_mtp_think) {
                    if (match_len == 3u && draft_k < 3u)
                      reject_weak = 1;
                    if (from_persist &&
                        (match_len < 5u || (match_len < 10u && draft_k < 4u)))
                      reject_weak = 1;
                  }
                  if (reject_weak) {
                    draft_k = 0u;
                    match_len = 0u;
                    from_persist = 0;
                  }
                } else if (match_len == 2u && spec_cooldown > 1u) {
                  draft_k = 0u;
                }
              }
              // Hybrid short Grammar (1..3) or N-gram (2..3) -> MTP tail
              // extension: skip shortlist on the known prefix and extend with
              // confidence-gated MTP up to neural_clamp_k (<= MTP_SPEC_MAX_K).
              if (draft_k >= 1u && draft_k <= 3u && neural_draft_enabled() &&
                  mtp_enabled) {
                int from_forced_end_think =
                    (at_r_rem0 && draft[0] == end_think_token);
                int ext_from_grammar =
                    (from_grammar_draft && !from_forced_end_think);
                int ext_from_ngram =
                    (!from_grammar_draft && !from_forced_end_think &&
                     match_len >= 3u && draft_k >= 2u);
                if ((ext_from_grammar || ext_from_ngram) &&
                    !model_end_of_generation(draft[draft_k - 1u]) &&
                    (end_think_token == 0u ||
                     draft[draft_k - 1u] != end_think_token)) {
                  unsigned ext_k = neural_clamp_k(
                      MTP_SPEC_MAX_K, max_k_cap, in_thinking, end_think_token,
                      reasoning_budget, reasoning_tokens);
                  if (ext_k > draft_k) {
                    if (pending_draft_save_slot2) {
                      neural_checkpoint_slot(0, pending_draft_save_slot2,
                                             pending_draft_save_cp2,
                                             token_hist);
                      pending_draft_save_slot2 = 0u;
                    }
                    if (pending_draft_save_slot1) {
                      neural_checkpoint_slot(0, pending_draft_save_slot1,
                                             pending_draft_save_cp1,
                                             token_hist);
                      pending_draft_save_slot1 = 0u;
                    }
                    unsigned orig_k = draft_k;
                    {
                      uint64_t t_mtp0 = aiah_rdtsc();
                      draft_k = mtp_extend_draft(token_hist, pos, cur_token,
                                                 draft, orig_k, ext_k,
                                                 (int)ignore_eos);
                      phase_cycles_add(PHASE_IDX_MTP_DRAFT,
                                       aiah_rdtsc() - t_mtp0);
                    }
                    if (draft_k > orig_k)
                      mtp_ext_prefix = orig_k;
                  }
                }
              }
              // Priority 3: Neural draft (native 4B MTP head or companion 0.8B,
              // confidence-gated dynamic K up to MTP_SPEC_MAX_K; flush deferred
              // A5 slots).
              if (neural_draft_enabled() && draft_k == 0u) {
                if (pending_draft_save_slot2) {
                  neural_checkpoint_slot(0, pending_draft_save_slot2,
                                         pending_draft_save_cp2, token_hist);
                  pending_draft_save_slot2 = 0u;
                }
                if (pending_draft_save_slot1) {
                  neural_checkpoint_slot(0, pending_draft_save_slot1,
                                         pending_draft_save_cp1, token_hist);
                  pending_draft_save_slot1 = 0u;
                }
                unsigned k_cap =
                    mtp_enabled
                        ? adaptive_mtp_horizon(model_argmax_margin,
                                               MTP_SPEC_MAX_K)
                        : (draft_adaptive_k < 10u ? 10u : draft_adaptive_k);
                unsigned k_want = neural_clamp_k(k_cap, max_k_cap, in_thinking,
                                                 end_think_token,
                                                 reasoning_budget,
                                                 reasoning_tokens);
                if (k_want >= 1u) {
                  {
                    uint64_t t_mtp0 = aiah_rdtsc();
                    draft_k = neural_generate(token_hist, pos, cur_token,
                                              k_want, (int)ignore_eos, draft);
                    phase_cycles_add(PHASE_IDX_MTP_DRAFT,
                                     aiah_rdtsc() - t_mtp0);
                  }
                  if (draft_k >= 1u) {
                    from_neural_draft = 1;
                    // B3: Natural </think> -> Hint Splice. When MTP drafts
                    // end_think_token as its stopping token, splice the
                    // opening post-</think> hint skeleton into draft[draft_k..].
                    if (mtp_enabled && end_think_token > 0u &&
                        draft[draft_k - 1u] == end_think_token &&
                        draft_k < b3_max_k_cap) {
                      unsigned splice_k = lookup_hint_after_end_think(
                          draft + draft_k, b3_max_k_cap - draft_k);
                      for (unsigned di = 0u; di < splice_k; di++)
                        mv_lm_runner_up_count[draft_k + di] = 0u;
                      draft_k += splice_k;
                      b3_spliced = (splice_k > 0u);
                    }
                  }
                }
              }
              // Priority 4 (last resort): Diff-aware unique prompt anchor
              // drafter (0 ms). Only runs when neural draft (MTP) and regular
              // n-gram both returned 0 (never appends after MTP).
              if (draft_k == 0u && max_k >= 2u) {
                draft_k = lookup_unique_prompt_anchor_draft(
                    token_hist, hist_len, prompt_count, max_k, draft);
                if (draft_k >= 2u) {
                  match_len = 2u;
                  from_persist = 0;
                }
              }
            }
          }
          int from_2gram = (match_len == 2u);
          if (draft_k >= 2u || (!from_2gram && draft_k >= 1u)) {
            unsigned batch_n = 1u + draft_k;
            unsigned verify_toks[QWEN_SPEC_MAX_BATCH];
            verify_toks[0] = cur_token;
            for (unsigned d = 0; d < draft_k; d++)
              verify_toks[1u + d] = draft[d];
            unsigned argmax_out[QWEN_SPEC_MAX_BATCH];
            int nan_out[QWEN_SPEC_MAX_BATCH];
            float spec_best_val0 = 0.0f;
            float *spec_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : (float *)0;
            unsigned spec_prune_start =
                (!sampler_enabled || in_thinking) ? 0u : 1u;
            unsigned spec_prune_end = batch_n - 1u;
            int skip_slot0_lm = 0;
            if (fused_r_rem1) {
              spec_prune_start = 2u;
              spec_prune_end = batch_n - 1u;
            } else if (thinking_capped && !b3_spliced) {
              if (r_rem == 0u && draft_k >= 1u &&
                  draft[0] == end_think_token) {
                spec_prune_start = 1u;
                spec_prune_end = batch_n - 1u;
                if (!sampler_enabled || from_grammar_draft) {
                  skip_slot0_lm = 1;
                  spec_logits_dst = (float *)0;
                }
              } else if (r_rem < spec_prune_end) {
                spec_prune_end = r_rem;
              }
            }
            int applied_grammar_bonus = 0;
            if (!in_thinking && sampler_enabled) {
              uint64_t batch_mask =
                  (batch_n >= 64u) ? ~0ull : ((1ull << batch_n) - 1ull);
              uint64_t draft_mask =
                  (draft_k >= 64u) ? ~0ull : ((1ull << draft_k) - 1ull);
              uint64_t forced_mask = 0ull;
              if (from_grammar_draft) {
                forced_mask = grammar_forced_mask & draft_mask;
                if (mtp_ext_prefix > 0u && mtp_ext_prefix < 64u) {
                  forced_mask &= ((1ull << mtp_ext_prefix) - 1ull);
                } else if (has_grammar_bonus && draft_k < 64u &&
                           ((grammar_forced_mask >> draft_k) & 1ull) != 0ull) {
                  forced_mask |= (1ull << draft_k);
                  applied_grammar_bonus = 1;
                }
              }
              if (!applied_grammar_bonus && !ignore_eos && draft_k >= 1u &&
                  draft_k < 64u &&
                  model_end_of_generation(draft[draft_k - 1u])) {
                // sample_spec_once stops at or before draft[draft_k-1] when
                // it is EOG (either an earlier slot mismatches or slot
                // draft_k-1 matches EOG and breaks), so bonus slot draft_k is
                // mathematically unreachable (strict 0-ULP parity).
                forced_mask |= (1ull << draft_k);
              }
              if ((forced_mask & 1ull) != 0ull) {
                skip_slot0_lm = 1;
                spec_logits_dst = (float *)0;
              }
              mv_lm_forced_skip_mask = forced_mask;
              uint64_t unforced_mask = batch_mask & ~forced_mask;
              unsigned subset_count = __atomic_load_n(
                  SAMPLER_GRAMMAR_SUBSET_COUNT, __ATOMIC_ACQUIRE);
              __atomic_store_n(SAMPLER_GRAMMAR_SUBSET_COUNT, 0u,
                               __ATOMIC_RELEASE);
              if (subset_count > 0u &&
                  subset_count <= SAMPLER_GRAMMAR_SUBSET_MAX &&
                  unforced_mask == 1ull) {
                mv_lm_subset_ids = SAMPLER_GRAMMAR_SUBSET_IDS;
                mv_lm_subset_count = subset_count;
              } else {
                mv_lm_subset_ids = (const uint32_t *)0;
                mv_lm_subset_count = 0u;
              }
            } else {
              mv_lm_forced_skip_mask = 0ull;
              mv_lm_subset_ids = (const uint32_t *)0;
              mv_lm_subset_count = 0u;
            }
            {
              uint64_t t_sv0 = aiah_rdtsc();
              model_forward_batch_spec(verify_toks, batch_n, pos, argmax_out,
                                       nan_out, spec_logits_dst,
                                       (int)ignore_eos, draft, spec_prune_start,
                                       spec_prune_end, skip_slot0_lm,
                                       &spec_best_val0);
              phase_cycles_add(PHASE_IDX_SPEC_VERIFY, aiah_rdtsc() - t_sv0);
            }
            if (applied_grammar_bonus) {
              argmax_out[draft_k] = grammar_bonus_tok;
              nan_out[draft_k] = 0;
            }
            mv_lm_forced_skip_mask = 0ull;
            mv_lm_subset_ids = (const uint32_t *)0;
            mv_lm_subset_count = 0u;
            unsigned accepted[QWEN_SPEC_MAX_BATCH];
            unsigned k = 0;
            if (!sampler_enabled) {
              k = verify_spec_nosampler(batch_n, argmax_out, draft, nan_out,
                                        in_thinking, end_think_token,
                                        reasoning_budget, reasoning_tokens,
                                        accepted);
              guest_spec_events++;
              guest_spec_accepted += k - 1u;
            } else {
              if (!spec_logits_dst && !nan_out[0] && argmax_out[0] < n_vocab) {
                SAMPLER_LOGITS[argmax_out[0]] =
                    skip_slot0_lm ? 0.0f : spec_best_val0;
              }
              k = verify_spec_sampler(batch_n, argmax_out, draft, nan_out,
                                      ignore_eos, accepted);
            }
            model_argmax_margin =
                (k >= 1u && k <= batch_n) ? mv_lm_slot_margin[k - 1u] : 0.0f;
            if (from_neural_draft) {
              draft_events++;
              draft_accepted += k - 1u;
              draft_drafted += draft_k;
              draft_adaptive_k =
                  neural_update_adaptive_k(draft_adaptive_k, draft_k, k - 1u);
            } else {
              if (mtp_ext_prefix > 0u) {
                draft_events++;
                draft_drafted += draft_k - mtp_ext_prefix;
                if (k - 1u > mtp_ext_prefix)
                  draft_accepted += (k - 1u) - mtp_ext_prefix;
              }
              int weak_draft =
                  (from_2gram || (from_persist && match_len == 3u));
              if (weak_draft && k == 1u)
                spec_cooldown = spec_cooldown > 0u ? 2u : 1u;
              else if (k > 1u)
                spec_cooldown = 0u;
              else if (spec_cooldown > 0u)
                spec_cooldown--;
              last_grammar_miss =
                  (from_grammar_draft && k == 1u && accepted[0] != draft[0])
                      ? 1
                      : 0;
              if (k >= 6u)
                spec_max_k = QWEN_SPEC_ROLLBACK_SLOTS;
              else if (k < 4u)
                spec_max_k = 7u;
            }
            int hit_stop = 0;
            for (unsigned m = 0; m < k; m++) {
              cur_token = accepted[m];
              if (in_thinking && end_think_token > 0u) {
                if (cur_token == end_think_token)
                  in_thinking = 0u;
                else
                  reasoning_tokens++;
              }
              print_token_line(cur_token);
              emitted++;
              token_hist_push(&hist_len, cur_token);
              neural_dyn_add_token(cur_token);
              persist_hist_push(cur_token);
              if (model_end_of_generation(cur_token) || emitted >= count) {
                hit_stop = 1;
                break;
              }
            }
            pos += k;
            if (!hit_stop) {
              int stopped =
                  persistent_mode &&
                  __atomic_load_n(&PERSISTENT_REQ->stop_early, __ATOMIC_ACQUIRE);
              if (k == batch_n) {
                uint64_t t_sv0 = aiah_rdtsc();
                model_spec_commit_full();
                phase_cycles_add(PHASE_IDX_SPEC_VERIFY, aiah_rdtsc() - t_sv0);
              } else if (!stopped) {
                uint64_t t_sv0 = aiah_rdtsc();
                model_spec_rollback(k);
                phase_cycles_add(PHASE_IDX_SPEC_VERIFY, aiah_rdtsc() - t_sv0);
              }
              if ((from_neural_draft || mtp_ext_prefix > 0u) && !stopped) {
                uint64_t t_mtp0 = aiah_rdtsc();
                neural_sync_after_verify(k);
                phase_cycles_add(PHASE_IDX_MTP_DRAFT, aiah_rdtsc() - t_mtp0);
              }
            }
          } else {
            if (spec_cooldown > 0u)
              spec_cooldown--;
            last_grammar_miss = 0;
            int force_end_think =
                (!sampler_enabled && in_thinking && end_think_token > 0u &&
                 end_think_token < n_vocab &&
                 reasoning_tokens >= reasoning_budget);
            model_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : 0;
            model_argmax_valid = 0;
            mv_lm_forced_skip_mask = 0ull;
            if (!in_thinking && sampler_enabled && !force_end_think) {
              unsigned subset_count = __atomic_load_n(
                  SAMPLER_GRAMMAR_SUBSET_COUNT, __ATOMIC_ACQUIRE);
              __atomic_store_n(SAMPLER_GRAMMAR_SUBSET_COUNT, 0u,
                               __ATOMIC_RELEASE);
              if (subset_count > 0u &&
                  subset_count <= SAMPLER_GRAMMAR_SUBSET_MAX) {
                mv_lm_subset_ids = SAMPLER_GRAMMAR_SUBSET_IDS;
                mv_lm_subset_count = subset_count;
              } else {
                mv_lm_subset_ids = (const uint32_t *)0;
                mv_lm_subset_count = 0u;
              }
            } else {
              mv_lm_subset_ids = (const uint32_t *)0;
              mv_lm_subset_count = 0u;
            }
            {
              uint64_t t_lm0 = aiah_rdtsc();
              model_forward(cur_token, pos++, force_end_think ? 0 : 1);
              phase_cycles_add(PHASE_IDX_LM_HEAD, aiah_rdtsc() - t_lm0);
            }
            mv_lm_forced_skip_mask = 0ull;
            mv_lm_subset_ids = (const uint32_t *)0;
            mv_lm_subset_count = 0u;
            cur_token = select_token(ignore_eos, sampler_enabled);
            if (sampler_enabled && in_thinking && end_think_token > 0u) {
              if (cur_token == end_think_token)
                in_thinking = 0u;
              else
                reasoning_tokens++;
            }
            print_token_line(cur_token);
            emitted++;
            token_hist_push(&hist_len, cur_token);
            neural_dyn_add_token(cur_token);
            persist_hist_push(cur_token);
          }
        }
        if (!sampler_enabled && guest_spec_events > 0u) {
          print("spec-stats ");
          number(guest_spec_events);
          put(' ');
          number(guest_spec_accepted);
          put('\n');
        }
        if (draft_events > 0u) {
          print("draft-stats ");
          number(draft_events);
          put(' ');
          number(draft_accepted);
          put(' ');
          number(draft_drafted);
          put('\n');
        }
        // Flush any deferred neural draft RAM slot saves + finalize Slot 0 MTP
        // KV/metadata before signaling request-done so host persistence sees a
        // complete, self-consistent DRAFT_CACHE_BASE snapshot.
        if (neural_draft_enabled()) {
          if (pending_draft_save_slot2) {
            neural_checkpoint_slot(0, pending_draft_save_slot2,
                                   pending_draft_save_cp2, token_hist);
            pending_draft_save_slot2 = 0u;
          }
          if (pending_draft_save_slot1) {
            neural_checkpoint_slot(0, pending_draft_save_slot1,
                                   pending_draft_save_cp1, token_hist);
            pending_draft_save_slot1 = 0u;
          }
          if (mtp_enabled && save_checkpoint > 0u && !skip_slot0) {
            mtp_finalize_slot0(save_checkpoint, token_hist);
          }
        }
      }
#elif (AIAH_MODEL_FAMILY == AIAH_MODEL_MOE ||                                  \
       AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4) &&                              \
    AIAH_ENABLE_BATCH_PREFILL
      {
        unsigned cur_token = select_token(ignore_eos, sampler_enabled);
        if (sampler_enabled && in_thinking && end_think_token > 0u) {
          if (cur_token == end_think_token)
            in_thinking = 0u;
          else
            reasoning_tokens++;
        }
        print_token_line(cur_token);
        unsigned emitted = 1u;
        token_hist_push(&hist_len, cur_token);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
        if (moe_self_spec_enabled)
          moe_draft_dyn_add_token(cur_token);
#endif
        persist_hist_push(cur_token);
        unsigned spec_cooldown = 0u;
        unsigned spec_max_k = 7u;
        int last_grammar_miss = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
        unsigned last_spec_unique = 0u;
        unsigned self_spec_k = 3u;
        unsigned self_spec_cooldown = 0u;
        unsigned self_spec_miss_streak = 0u;
        unsigned self_spec_events = 0u;
        unsigned self_spec_accepted = 0u;
        unsigned self_spec_drafted = 0u;
#endif
        unsigned guest_spec_events = 0u;
        unsigned guest_spec_accepted = 0u;
        while (emitted < count && !model_end_of_generation(cur_token)) {
          if (persistent_mode &&
              __atomic_load_n(&PERSISTENT_REQ->stop_early, __ATOMIC_ACQUIRE))
            break;
          unsigned remain = count - emitted;
          enum {
            NGRAM_SPEC_MAX_DRAFT = 12u,
            NGRAM_SPEC_MAX_BATCH = NGRAM_SPEC_MAX_DRAFT + 1u
          };
          unsigned draft[NGRAM_SPEC_MAX_DRAFT];
          unsigned draft_k = 0u;
          int from_grammar_draft = 0;
          uint64_t grammar_forced_mask = 0ull;
          int has_grammar_bonus = 0;
          unsigned grammar_bonus_tok = 0u;
          unsigned match_len = 0u;
          int from_persist = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
          int from_self_spec = 0;
#endif
          int at_r_rem1 =
              (in_thinking && end_think_token > 0u && end_think_token < n_vocab &&
               reasoning_tokens + 1u == reasoning_budget);
          int can_spec =
              remain >= 2u && pos + 2u <= active_context &&
              (!sampler_enabled ||
               (!ignore_eos &&
                __atomic_load_n(SAMPLER_SPEC_CAP, __ATOMIC_ACQUIRE) == 1u));
          if (can_spec) {
            unsigned max_k_cap = NGRAM_SPEC_MAX_DRAFT;
            if (remain - 1u < max_k_cap)
              max_k_cap = remain - 1u;
            if (active_context - pos - 1u < max_k_cap)
              max_k_cap = active_context - pos - 1u;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
            if (last_spec_unique > 0u) {
              unsigned exp_cap = moe_adaptive_draft_limit(
                  last_spec_unique, moe_top_k, moe_n_experts, max_k_cap);
              if (exp_cap < max_k_cap)
                max_k_cap = exp_cap;
            }
#endif
            unsigned max_k = spec_max_k < max_k_cap ? spec_max_k : max_k_cap;
            if (sampler_enabled && !at_r_rem1 && !last_grammar_miss &&
                max_k_cap >= 1u) {
              unsigned orig_gk = __atomic_load_n(SAMPLER_GRAMMAR_DRAFT_COUNT,
                                                 __ATOMIC_ACQUIRE);
              if (orig_gk >= 1u) {
                unsigned gk = orig_gk;
                if (gk > max_k_cap)
                  gk = max_k_cap;
                if (gk > SAMPLER_GRAMMAR_DRAFT_MAX)
                  gk = SAMPLER_GRAMMAR_DRAFT_MAX;
                for (unsigned di = 0u; di < gk; di++)
                  draft[di] = SAMPLER_GRAMMAR_DRAFT[di];
                if (orig_gk > gk && gk < SAMPLER_GRAMMAR_DRAFT_MAX) {
                  grammar_bonus_tok = SAMPLER_GRAMMAR_DRAFT[gk];
                  has_grammar_bonus = 1;
                }
                draft_k = gk;
                from_grammar_draft = 1;
                if (!in_thinking) {
                  uint32_t flo = __atomic_load_n(SAMPLER_GRAMMAR_FORCED_MASK_LO,
                                                 __ATOMIC_ACQUIRE);
                  uint32_t fhi = __atomic_load_n(SAMPLER_GRAMMAR_FORCED_MASK_HI,
                                                 __ATOMIC_ACQUIRE);
                  grammar_forced_mask = (uint64_t)flo | ((uint64_t)fhi << 32);
                }
              }
              __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                               __ATOMIC_RELEASE);
              __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                               __ATOMIC_RELEASE);
              __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                               __ATOMIC_RELEASE);
            } else if (sampler_enabled) {
              __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                               __ATOMIC_RELEASE);
              __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_LO, 0u,
                               __ATOMIC_RELEASE);
              __atomic_store_n(SAMPLER_GRAMMAR_FORCED_MASK_HI, 0u,
                               __ATOMIC_RELEASE);
            }
            if (draft_k == 0u && max_k >= 1u) {
              unsigned cap_weak = spec_cooldown > 0u ? 2u : 3u;
              draft_k = lookup_ngram_draft(token_hist, hist_len, prompt_count,
                                           0, 0, max_k, max_k_cap, cap_weak,
                                           draft, &match_len, &from_persist);
              if (match_len == 2u && spec_cooldown > 1u) {
                draft_k = 0u;
                match_len = 0u;
                from_persist = 0;
              }
            }
            if (draft_k == 0u && max_k >= 2u) {
              draft_k = lookup_unique_prompt_anchor_draft(
                  token_hist, hist_len, prompt_count, max_k, draft);
              if (draft_k >= 2u) {
                match_len = 2u;
                from_persist = 0;
              }
            }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
            // Priority 3: Opt-in zero-weight MoE Top-2 Self-Speculative
            // Drafting (25% of top-8 expert DRAM + compact shortlist LM head),
            // verified by 1 expert-coalesced top-8 target pass for strict
            // 0-ULP parity. Gated off by default (enable via moe_self_spec=1)
            // because verifying k+1 tokens on 64-expert MoE reads ~1.7-2.2x
            // unique experts on top of draft passes and regresses throughput.
            if (moe_self_spec_enabled && draft_k == 0u && moe_top_k >= 4u &&
                max_k_cap >= 1u) {
              if (self_spec_cooldown > 0u) {
                self_spec_cooldown--;
              } else {
                unsigned ss_want =
                    self_spec_k < max_k_cap ? self_spec_k : max_k_cap;
                uint64_t t_ss0 = aiah_rdtsc();
                draft_k = moe_self_spec_draft(cur_token, pos, ss_want,
                                              (int)ignore_eos, draft);
                phase_cycles_add(PHASE_IDX_MTP_DRAFT, aiah_rdtsc() - t_ss0);
                if (draft_k >= 1u) {
                  from_self_spec = 1;
                  match_len = 0u;
                  from_persist = 0;
                }
              }
            }
#endif
          }
          int from_2gram = (match_len == 2u);
          if (draft_k >= 2u || (!from_2gram && draft_k >= 1u)) {
            unsigned batch_n = 1u + draft_k;
            unsigned verify_toks[NGRAM_SPEC_MAX_BATCH];
            verify_toks[0] = cur_token;
            for (unsigned d = 0u; d < draft_k; d++)
              verify_toks[1u + d] = draft[d];
            unsigned argmax_out[NGRAM_SPEC_MAX_BATCH];
            int nan_out[NGRAM_SPEC_MAX_BATCH];
            float spec_best_val0 = 0.0f;
            float *spec_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : (float *)0;
            int skip_slot0_lm = 0;
            int applied_grammar_bonus = 0;
            if (!in_thinking && sampler_enabled) {
              uint64_t draft_mask =
                  (draft_k >= 64u) ? ~0ull : ((1ull << draft_k) - 1ull);
              uint64_t forced_mask = 0ull;
              if (from_grammar_draft) {
                forced_mask = grammar_forced_mask & draft_mask;
                if (has_grammar_bonus && draft_k < 64u &&
                    ((grammar_forced_mask >> draft_k) & 1ull) != 0ull) {
                  forced_mask |= (1ull << draft_k);
                  applied_grammar_bonus = 1;
                }
              }
              if (!applied_grammar_bonus && !ignore_eos && draft_k >= 1u &&
                  draft_k < 64u &&
                  model_end_of_generation(draft[draft_k - 1u])) {
                forced_mask |= (1ull << draft_k);
              }
              if ((forced_mask & 1ull) != 0ull) {
                skip_slot0_lm = 1;
                spec_logits_dst = (float *)0;
              }
              mv_lm_forced_skip_mask = forced_mask;
            } else {
              mv_lm_forced_skip_mask = 0ull;
            }
            {
#if AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
              if (in_thinking && end_think_token > 0u &&
                  end_think_token < n_vocab) {
                unsigned r_rem = (reasoning_tokens < reasoning_budget)
                                     ? (reasoning_budget - reasoning_tokens)
                                     : 0u;
                gemma_spec_set_prune_cap(r_rem);
              }
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
              if (in_thinking && end_think_token > 0u &&
                  end_think_token < n_vocab) {
                unsigned r_rem = (reasoning_tokens < reasoning_budget)
                                     ? (reasoning_budget - reasoning_tokens)
                                     : 0u;
                moe_spec_set_prune_cap(r_rem);
              }
#endif
              uint64_t t_sv0 = aiah_rdtsc();
              model_forward_batch_spec(verify_toks, batch_n, pos, argmax_out,
                                       nan_out, spec_logits_dst,
                                       (int)ignore_eos, &spec_best_val0);
              phase_cycles_add(PHASE_IDX_SPEC_VERIFY, aiah_rdtsc() - t_sv0);
            }
            if (applied_grammar_bonus) {
              argmax_out[draft_k] = grammar_bonus_tok;
              nan_out[draft_k] = 0;
            }
            mv_lm_forced_skip_mask = 0ull;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
            last_spec_unique = moe_last_batch_max_unique;
#endif
            unsigned accepted[NGRAM_SPEC_MAX_BATCH];
            unsigned k = 0u;
            if (!sampler_enabled) {
              k = verify_spec_nosampler(batch_n, argmax_out, draft, nan_out,
                                        in_thinking, end_think_token,
                                        reasoning_budget, reasoning_tokens,
                                        accepted);
              guest_spec_events++;
              guest_spec_accepted += k - 1u;
            } else {
              if (!spec_logits_dst && !nan_out[0] && argmax_out[0] < n_vocab) {
                SAMPLER_LOGITS[argmax_out[0]] =
                    skip_slot0_lm ? 0.0f : spec_best_val0;
              }
              k = verify_spec_sampler(batch_n, argmax_out, draft, nan_out,
                                      ignore_eos, accepted);
            }
            last_grammar_miss =
                (from_grammar_draft && k == 1u && accepted[0] != draft[0]) ? 1
                                                                           : 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
            if (from_self_spec) {
              self_spec_events++;
              self_spec_accepted += k - 1u;
              self_spec_drafted += draft_k;
              if (k - 1u >= draft_k && draft_k >= self_spec_k &&
                  self_spec_k < MOE_SELF_SPEC_MAX_K) {
                self_spec_k = MOE_SELF_SPEC_MAX_K;
                self_spec_miss_streak = 0u;
              } else if (k == 1u) {
                self_spec_k = 3u;
                self_spec_miss_streak++;
                if (self_spec_miss_streak >= 2u) {
                  self_spec_cooldown = 2u;
                  self_spec_miss_streak = 0u;
                }
              } else {
                self_spec_miss_streak = 0u;
              }
            } else
#endif
            {
              int weak_draft =
                  (from_2gram || (from_persist && match_len == 3u));
              if (weak_draft && k == 1u)
                spec_cooldown = spec_cooldown > 0u ? 2u : 1u;
              else if (k > 1u)
                spec_cooldown = 0u;
              else if (spec_cooldown > 0u)
                spec_cooldown--;
              if (k >= 6u)
                spec_max_k = NGRAM_SPEC_MAX_DRAFT;
              else if (k < 4u)
                spec_max_k = 7u;
            }
            for (unsigned m = 0u; m < k; m++) {
              cur_token = accepted[m];
              if (in_thinking && end_think_token > 0u) {
                if (cur_token == end_think_token)
                  in_thinking = 0u;
                else
                  reasoning_tokens++;
              }
              print_token_line(cur_token);
              emitted++;
              token_hist_push(&hist_len, cur_token);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
              if (moe_self_spec_enabled)
                moe_draft_dyn_add_token(cur_token);
#endif
              persist_hist_push(cur_token);
              if (model_end_of_generation(cur_token) || emitted >= count)
                break;
            }
            if (k < batch_n) {
              uint64_t t_rb0 = aiah_rdtsc();
              model_spec_rollback(pos, k, batch_n);
              phase_cycles_add(PHASE_IDX_SPEC_VERIFY, aiah_rdtsc() - t_rb0);
            }
            // Advance pos by k accepted tokens (rollback above wiped rejected
            // KV slots for MoE and restored overwritten SWA ring slots for
            // Gemma 4, guaranteeing 0-ULP exact state).
            pos += k;
          } else {
            if (spec_cooldown > 0u)
              spec_cooldown--;
            last_grammar_miss = 0;
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
            last_spec_unique = 0u;
#endif
            model_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : (float *)0;
            model_argmax_valid = 0;
            mv_lm_forced_skip_mask = 0ull;
            {
              uint64_t t_lm0 = aiah_rdtsc();
              model_forward(cur_token, pos++, 1);
              phase_cycles_add(PHASE_IDX_LM_HEAD, aiah_rdtsc() - t_lm0);
            }
            mv_lm_forced_skip_mask = 0ull;
            cur_token = select_token(ignore_eos, sampler_enabled);
            if (sampler_enabled && in_thinking && end_think_token > 0u) {
              if (cur_token == end_think_token)
                in_thinking = 0u;
              else
                reasoning_tokens++;
            }
            print_token_line(cur_token);
            emitted++;
            token_hist_push(&hist_len, cur_token);
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
            if (moe_self_spec_enabled)
              moe_draft_dyn_add_token(cur_token);
#endif
            persist_hist_push(cur_token);
          }
        }
        if (!sampler_enabled && guest_spec_events > 0u) {
          print("spec-stats ");
          number(guest_spec_events);
          put(' ');
          number(guest_spec_accepted);
          put('\n');
        }
#if AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
        if (self_spec_events > 0u) {
          print("draft-stats ");
          number(self_spec_events);
          put(' ');
          number(self_spec_accepted);
          put(' ');
          number(self_spec_drafted);
          put('\n');
        }
#endif
      }
#else
      for (unsigned i = 0; i < count; i++) {
        unsigned id = select_token(ignore_eos, sampler_enabled);
        print_token_line(id);
        if (model_end_of_generation(id))
          break;
        if (persistent_mode &&
            __atomic_load_n(&PERSISTENT_REQ->stop_early, __ATOMIC_ACQUIRE))
          break;
        if (i + 1u < count) {
          model_argmax_valid = 0;
          uint64_t t_lm0 = aiah_rdtsc();
          model_forward(id, pos++, 1);
          phase_cycles_add(PHASE_IDX_LM_HEAD, aiah_rdtsc() - t_lm0);
        }
      }
#endif
#ifndef AIAH_HOST_TEST
      __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
      if (persistent_mode) {
#ifndef AIAH_HOST_TEST
        if (sampler_enabled &&
            __atomic_load_n(SAMPLER_DIRECT_IPC, __ATOMIC_ACQUIRE) == 1u) {
          __asm__ volatile("outl %0, %1" :: "a"((uint32_t)6u),
                           "Nd"((uint16_t)0xf5u)
                           : "memory");
        }
#endif
        print("request-done\n");
        phase = GUEST_PHASE_WAIT_REQUEST;
      } else {
        phase = GUEST_PHASE_DONE;
      }
      break;
    }
    case GUEST_PHASE_DONE:
    default:
      fail();
    }
  }
  stop_aps();
  // QEMU / aiah-kvm returns (value << 1) | 1. Reserve 33 for completed run.
  stop(16);
}
