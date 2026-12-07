// Shared bare-metal guest runtime for Aiah.
// Selects exactly one model family at compile time (AIAH_MODEL_FAMILY) so the
// compiled ELF contains zero dead code from unused architectures or quants.
#include "config.h"
#include "core.h"
#include "quant.h"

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
#else
#error "Unsupported AIAH_MODEL_FAMILY"
#endif

#define SAMPLER_LOGITS ((float *)(uintptr_t)SAMPLER_LOGITS_BASE)
#define SAMPLER_SYNC ((volatile uint32_t *)(uintptr_t)SAMPLER_SYNC_BASE)
#define SAMPLER_ARGMAX_ID ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 4u))
#define SAMPLER_ARGMAX_MAGIC ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 8u))
#define SAMPLER_SPEC_CAP ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 12u))
#define SAMPLER_SPEC_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 16u))
#define SAMPLER_SPEC_NAN_MASK ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 20u))
#define SAMPLER_SPEC_ARGMAX ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 128u))
#define SAMPLER_SPEC_DRAFT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 192u))
#define SAMPLER_GRAMMAR_DRAFT_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 256u))
#define SAMPLER_GRAMMAR_DRAFT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 260u))
#define SAMPLER_GRAMMAR_DRAFT_MAX 12u
#define SAMPLER_HINT_COUNT ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 508u))
#define SAMPLER_HINT_TOKENS ((volatile uint32_t *)(uintptr_t)(SAMPLER_SYNC_BASE + 512u))
#define SAMPLER_HINT_MAX 512u
#define SAMPLER_ARGMAX_SENTINEL 0x4152474du
#define PERSISTENT_REQ ((volatile PersistentRequest *)(uintptr_t)(SAMPLER_SYNC_BASE + 64u))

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
} PersistentRequest;

static unsigned active_context;
static unsigned sampler_enabled;
static unsigned sampler_write_logits = 1u;
static unsigned reasoning_budget, end_think_token, reasoning_tokens, in_thinking;
static unsigned reuse_checkpoint, save_checkpoint;
static unsigned reuse_slot, save_ram_slot;
static unsigned save_checkpoint_2, save_ram_slot_2;
static unsigned persistent_mode;

static unsigned select_token(unsigned ignore_eos, unsigned use_sampler) {
  unsigned n_vocab = model_vocab_size();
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
        if (v > best_v) {
          best_v = v;
          best = i;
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
        if (v > best_v) {
          best_v = v;
          best = i;
        }
      }
    }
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
  *SAMPLER_ARGMAX_ID = best;
  *SAMPLER_ARGMAX_MAGIC =
      (!has_nan && !ignore_eos) ? SAMPLER_ARGMAX_SENTINEL : 0u;
  *SAMPLER_SYNC = 0xffffffffu;
  __asm__ volatile("mfence" ::: "memory");
  print("sample\n");
  unsigned id;
  for (;;) {
    for (unsigned spin = 0; spin < 64u; spin++) {
      id = *SAMPLER_SYNC;
      if (id != 0xffffffffu)
        break;
      __asm__ volatile("pause" ::: "memory");
    }
    if (id != 0xffffffffu)
      break;
    __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u), "Nd"((uint16_t)0xf5u));
  }
  if (id >= n_vocab || (ignore_eos && model_end_of_generation(id))) {
    print(id >= n_vocab ? "guest invalid sampler token id\n"
                        : "guest sampler returned forbidden end token\n");
    fail();
  }
  return id;
}

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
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
static uint32_t draft_hint_toks[SAMPLER_HINT_MAX];
static unsigned draft_hint_count;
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
    hops++;
    if (start + min_k <= pool_len) {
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
// - 5-gram matches: immediately allow max_k_long (up to 12 tokens)
// - 4-gram / active 3-gram matches: allow max_k
// - persist_hist 3-gram matches: cap to cap_weak (2..3 tokens)
// - 2-gram fallback: cap to 4 if repeated else cap_weak (2..3 tokens)
static unsigned lookup_ngram_draft(const uint32_t *hist, unsigned len,
                                   unsigned max_k, unsigned max_k_long,
                                   unsigned cap_weak, unsigned *draft_out,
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
  for (unsigned n = 5u; n >= 3u; n--) {
    if (len >= n) {
      unsigned lim_active = (n >= 5u) ? max_k_long : max_k;
      unsigned lim_persist = lim_active;
      if (n == 3u && lim_persist > cap_weak)
        lim_persist = cap_weak;
      k = search_ngram_chain(hist, len, hist_head, ngram_hist_prev, hist, len,
                             n, 2052u, lim_active, 1u, draft_out);
      if (k >= 1u) {
        *match_len_out = n;
        *from_persist_out = 0;
        return k;
      }
      if (lim_persist >= 1u) {
        k = search_ngram_chain(persist_hist, p_len, persist_head,
                               ngram_persist_prev, hist, len, n,
                               PERSIST_HIST_CAP, lim_persist, 1u, draft_out);
        if (k >= 1u) {
          *match_len_out = n;
          *from_persist_out = 1;
          return k;
        }
      }
    }
  }
  if (max_k < 2u)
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

static unsigned verify_spec_sampler(unsigned batch_n,
                                    const unsigned *argmax_out,
                                    const unsigned *draft, const int *nan_out,
                                    unsigned ignore_eos,
                                    unsigned *accepted_out) {
  unsigned n_vocab = model_vocab_size();
  *SAMPLER_ARGMAX_ID = argmax_out[0];
  *SAMPLER_ARGMAX_MAGIC =
      (!nan_out[0] && !ignore_eos) ? SAMPLER_ARGMAX_SENTINEL : 0u;
  *SAMPLER_SPEC_COUNT = batch_n;
  unsigned nan_mask = 0;
  for (unsigned m = 0; m < batch_n; m++) {
    SAMPLER_SPEC_ARGMAX[m] = argmax_out[m];
    if (nan_out[m])
      nan_mask |= (1u << m);
  }
  for (unsigned m = 0; m + 1u < batch_n; m++)
    SAMPLER_SPEC_DRAFT[m] = draft[m];
  *SAMPLER_SPEC_NAN_MASK = nan_mask;
  *SAMPLER_SYNC = 0xffffffffu;
  __asm__ volatile("mfence" ::: "memory");
  print("sample-spec\n");
  unsigned k;
  for (;;) {
    for (unsigned spin = 0; spin < 64u; spin++) {
      k = *SAMPLER_SYNC;
      if (k != 0xffffffffu)
        break;
      __asm__ volatile("pause" ::: "memory");
    }
    if (k != 0xffffffffu)
      break;
    __asm__ volatile("outl %0, %1" :: "a"((uint32_t)3u), "Nd"((uint16_t)0xf5u));
  }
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
#endif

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

typedef enum {
  GUEST_PHASE_BOOT = 0,
  GUEST_PHASE_PARSE_CMDLINE,
  GUEST_PHASE_INIT_CACHE_AND_SMP,
  GUEST_PHASE_WAIT_REQUEST,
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
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
  unsigned hist_len = 0;
  unsigned pending_draft_save_slot1 = 0u, pending_draft_save_cp1 = 0u;
  unsigned pending_draft_save_slot2 = 0u, pending_draft_save_cp2 = 0u;
  unsigned pending_kv_save_slot = 0u, pending_kv_save_cp = 0u;
#endif

  while (phase != GUEST_PHASE_DONE) {
    switch (phase) {
    case GUEST_PHASE_BOOT: {
      if (magic != 0x2badb002u || !(info[0] & 4u))
        fail();
      unsigned leaf = 1, features;
      __asm__("cpuid" : "+a"(leaf), "=c"(features) : : "ebx", "edx");
      if (!(features & (1u << 9))) {
        print("Aiah metal kernel needs SSSE3\n");
        stop(1);
      }
      s = (const char *)(uintptr_t)info[4];
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      model_index();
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
              qwen_capture_h_f16 = mtp_target_h_f16;
              qwen_capture_h_max = active_context;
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
        if (hint_n > 0u) {
          if (hint_n > SAMPLER_HINT_MAX)
            hint_n = SAMPLER_HINT_MAX;
          unsigned dh_n = 0u;
          persist_hist_push(0xffffffffu);
          for (unsigned hi = 0; hi < hint_n; hi++) {
            uint32_t htok = SAMPLER_HINT_TOKENS[hi];
            if (htok < n_vocab || htok == 0xffffffffu) {
              persist_hist_push(htok);
              if (htok < n_vocab)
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
      }
      phase = GUEST_PHASE_PREPARE_REQUEST;
      break;
    }
    case GUEST_PHASE_PREPARE_REQUEST: {
      cache_clean = 0;
      final_token_fused = 0;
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
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
      token_hist_reset(&hist_len);
      pending_draft_save_slot1 = 0u;
      pending_draft_save_cp1 = 0u;
      pending_draft_save_slot2 = 0u;
      pending_draft_save_cp2 = 0u;
      pending_kv_save_slot = 0u;
      pending_kv_save_cp = 0u;
      if (neural_draft_enabled()) {
        neural_dyn_reset();
        if (end_think_token > 0u)
          neural_dyn_add_token(end_think_token);
        for (unsigned hi = 0u; hi < draft_hint_count; hi++)
          neural_dyn_add_token(draft_hint_toks[hi]);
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
        if (save_checkpoint > 0u && reuse_checkpoint == save_checkpoint) {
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
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
        token_hist_push(&hist_len, rtok);
        neural_dyn_add_token(rtok);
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
            persist_hist_push(0xffffffffu);
            model_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : 0;
            model_argmax_ignore_eos = (int)ignore_eos;
            model_argmax_valid = 0;
            if (fuse_mid_cp) {
              unsigned cp_rel = save_checkpoint - pos;
              __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_SEQ_CST);
              model_forward_batch_last_logits_cp(batch_tokens, total_remain,
                                                 pos, cp_rel, 1, save_ram_slot);
              __atomic_store_n(CACHE_MARKER, save_checkpoint, __ATOMIC_RELEASE);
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
              model_forward_batch_last_logits(batch_tokens, total_remain, pos);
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
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
          token_hist_push(&hist_len, tok);
          neural_dyn_add_token(tok);
#endif
        }
        if (remain == 1u) {
          model_forward(batch_tokens[0], pos++, 0);
        } else {
          model_forward_batch(batch_tokens, remain, pos);
          pos += remain;
        }
#else
        unsigned tok = decimal(&s);
        if (tok >= n_vocab || *s != ',')
          fail();
        s++;
        model_forward(tok, pos++, 0);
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
          __atomic_store_n(CACHE_MARKER, 0u, __ATOMIC_SEQ_CST);
          model_checkpoint(0);
          __atomic_store_n(CACHE_MARKER, pos, __ATOMIC_RELEASE);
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
#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35 && AIAH_ENABLE_BATCH_PREFILL
        token_hist_push(&hist_len, final_token);
        neural_dyn_add_token(final_token);
        persist_hist_push(0xffffffffu);
#endif
        model_logits_dst =
            (sampler_enabled && (sampler_write_logits || !in_thinking))
                ? SAMPLER_LOGITS
                : 0;
        model_argmax_ignore_eos = (int)ignore_eos;
        model_argmax_valid = 0;
        model_forward(final_token, pos++, 1);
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
          MtpTreeDraft td;
          int use_tree = 0;
          int from_grammar_draft = 0;
          int from_neural_draft = 0;
          unsigned match_len = 0u;
          int from_persist = 0;
          int can_spec = remain >= 2u && pos + 2u <= active_context &&
                         (!sampler_enabled ||
                          (!ignore_eos &&
                           __atomic_load_n(SAMPLER_SPEC_CAP, __ATOMIC_ACQUIRE) ==
                               1u));
          if (!sampler_enabled && in_thinking && end_think_token > 0u &&
              (reasoning_tokens >= reasoning_budget ||
               reasoning_budget - reasoning_tokens <= 1u))
            can_spec = 0;
          if (can_spec) {
            unsigned max_k_cap = QWEN_SPEC_ROLLBACK_SLOTS;
            if (remain - 1u < max_k_cap)
              max_k_cap = remain - 1u;
            if (active_context - pos - 1u < max_k_cap)
              max_k_cap = active_context - pos - 1u;
            if (!sampler_enabled && in_thinking && end_think_token > 0u) {
              unsigned r_rem = reasoning_budget - reasoning_tokens;
              if (r_rem - 1u < max_k_cap)
                max_k_cap = r_rem - 1u;
            }
            unsigned max_k = spec_max_k < max_k_cap ? spec_max_k : max_k_cap;
            // Priority 1: Grammar-constrained draft (0 ms).
            if (sampler_enabled && !last_grammar_miss) {
              unsigned gk = __atomic_load_n(SAMPLER_GRAMMAR_DRAFT_COUNT,
                                            __ATOMIC_ACQUIRE);
              if (gk >= 1u) {
                unsigned g_cap = max_k_cap;
                if (gk > g_cap)
                  gk = g_cap;
                if (gk > SAMPLER_GRAMMAR_DRAFT_MAX)
                  gk = SAMPLER_GRAMMAR_DRAFT_MAX;
                for (unsigned di = 0; di < gk; di++)
                  draft[di] = SAMPLER_GRAMMAR_DRAFT[di];
                draft_k = gk;
                from_grammar_draft = 1;
              }
              __atomic_store_n(SAMPLER_GRAMMAR_DRAFT_COUNT, 0u,
                               __ATOMIC_RELEASE);
            }
            // Priority 2: N-gram match (0 ms). When neural draft (MTP or 0.8B)
            // is active, only accept strong 3..5-gram matches (draft_k >= 2)
            // and delegate weak/miss turns to the neural draft head.
            if (draft_k == 0u && max_k >= 1u) {
              unsigned cap_weak = spec_cooldown > 0u ? 2u : 3u;
              draft_k = lookup_ngram_draft(token_hist, hist_len, max_k,
                                           max_k_cap, cap_weak, draft,
                                           &match_len, &from_persist);
              if (neural_draft_enabled()) {
                if (match_len < 3u || draft_k < 2u) {
                  draft_k = 0u;
                  match_len = 0u;
                  from_persist = 0;
                }
              } else if (match_len == 2u && spec_cooldown > 1u) {
                draft_k = 0u;
              }
            }
            // Priority 3: Neural draft (native 4B MTP Tree-2 head or companion
            // 0.8B, confidence-gated dynamic K; flush deferred A5 slots).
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
                      ? MTP_SPEC_MAX_K
                      : (draft_adaptive_k < 10u ? 10u : draft_adaptive_k);
              unsigned k_want = neural_clamp_k(k_cap, max_k_cap, in_thinking,
                                               end_think_token, reasoning_budget,
                                               reasoning_tokens);
              if (k_want >= 1u) {
                if (mtp_enabled) {
                  td.p_len = 0u;
                  td.fork_p = 0u;
                  td.alt_len = 0u;
                  mtp_generate_tree(token_hist, pos, k_want, (int)ignore_eos,
                                    &td);
                  if (td.p_len > k_want)
                    td.p_len = k_want;
                  if (td.p_len >= 1u) {
                    from_neural_draft = 1;
                    if (td.alt_len > 0u && td.fork_p < td.p_len) {
                      if (td.alt_len > MTP_TREE_MAX_ALT)
                        td.alt_len = MTP_TREE_MAX_ALT;
                      if (td.fork_p + td.alt_len > k_want)
                        td.alt_len = k_want - td.fork_p;
                      if (td.p_len + td.alt_len > QWEN_SPEC_ROLLBACK_SLOTS)
                        td.alt_len = QWEN_SPEC_ROLLBACK_SLOTS - td.p_len;
                    } else {
                      td.alt_len = 0u;
                    }
                    if (td.alt_len > 0u) {
                      use_tree = 1;
                      draft_k = td.p_len;
                    } else {
                      for (unsigned d = 0u; d < td.p_len; d++)
                        draft[d] = td.prim[d];
                      draft_k = td.p_len;
                    }
                  }
                } else {
                  draft_k = neural_generate(token_hist, pos, cur_token, k_want,
                                            (int)ignore_eos, draft);
                  if (draft_k >= 1u)
                    from_neural_draft = 1;
                }
              }
            }
          }
          int from_2gram = (match_len == 2u);
          if (draft_k >= 2u || (!from_2gram && draft_k >= 1u)) {
            unsigned verify_pos = pos;
            unsigned lin_batch_n = 0u;
            unsigned lin_argmax[QWEN_SPEC_MAX_BATCH];
            unsigned lin_draft[QWEN_SPEC_ROLLBACK_SLOTS];
            int lin_nan[QWEN_SPEC_MAX_BATCH];
            uint8_t lin_slots[QWEN_SPEC_MAX_BATCH];
            int projected_alt = 0;
            unsigned drafted_count = draft_k;
            float spec_best_val0 = 0.0f;
            float *spec_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : (float *)0;
            unsigned spec_prune_start =
                (!sampler_enabled || in_thinking) ? 0u : 1u;
            if (use_tree) {
              unsigned alt_start = td.fork_p + 1u;
              unsigned alt_end = alt_start + td.alt_len;
              unsigned batch_n = 1u + td.p_len + td.alt_len;
              unsigned verify_toks[QWEN_SPEC_MAX_BATCH];
              verify_toks[0] = cur_token;
              for (unsigned m = 0u; m < td.fork_p; m++)
                verify_toks[1u + m] = td.prim[m];
              for (unsigned j = 0u; j < td.alt_len; j++)
                verify_toks[alt_start + j] = td.alt[j];
              for (unsigned m = td.fork_p; m < td.p_len; m++)
                verify_toks[alt_end + (m - td.fork_p)] = td.prim[m];
              unsigned tree_draft_toks[QWEN_SPEC_MAX_BATCH];
              for (unsigned b = 0u; b + 1u < batch_n; b++) {
                if (b < td.fork_p) {
                  tree_draft_toks[b] = td.prim[b];
                } else if (b == td.fork_p) {
                  tree_draft_toks[b] = td.prim[td.fork_p];
                } else if (b < alt_end - 1u) {
                  tree_draft_toks[b] = td.alt[b - alt_start + 1u];
                } else if (b == alt_end - 1u) {
                  tree_draft_toks[b] = 0xffffffffu;
                } else {
                  tree_draft_toks[b] =
                      td.prim[td.fork_p + 1u + (b - alt_end)];
                }
              }
              unsigned spec_argmax[QWEN_SPEC_MAX_BATCH];
              int spec_nan[QWEN_SPEC_MAX_BATCH];
              model_forward_batch_spec_tree(
                  verify_toks, td.p_len, td.fork_p, td.alt_len, verify_pos,
                  (int)ignore_eos, tree_draft_toks, spec_prune_start,
                  spec_argmax, spec_nan, spec_logits_dst, &spec_best_val0);
              projected_alt = 1;
              for (unsigned m = 0u; m < td.fork_p; m++) {
                if (spec_nan[m] || spec_argmax[m] != td.prim[m] ||
                    model_end_of_generation(spec_argmax[m])) {
                  projected_alt = 0;
                  break;
                }
              }
              if (projected_alt &&
                  (spec_nan[td.fork_p] ||
                   spec_argmax[td.fork_p] != td.alt[0] ||
                   model_end_of_generation(spec_argmax[td.fork_p]))) {
                projected_alt = 0;
              }
              if (projected_alt) {
                lin_batch_n = 1u + td.fork_p + td.alt_len;
                for (unsigned m = 0u; m <= td.fork_p; m++) {
                  lin_slots[m] = (uint8_t)m;
                  lin_argmax[m] = spec_argmax[m];
                  lin_nan[m] = spec_nan[m];
                }
                for (unsigned j = 0u; j < td.alt_len; j++) {
                  unsigned slot = alt_start + j;
                  lin_slots[td.fork_p + 1u + j] = (uint8_t)slot;
                  lin_argmax[td.fork_p + 1u + j] = spec_argmax[slot];
                  lin_nan[td.fork_p + 1u + j] = spec_nan[slot];
                }
                for (unsigned m = 0u; m < td.fork_p; m++)
                  lin_draft[m] = td.prim[m];
                for (unsigned j = 0u; j < td.alt_len; j++)
                  lin_draft[td.fork_p + j] = td.alt[j];
              } else {
                lin_batch_n = 1u + td.p_len;
                for (unsigned m = 0u; m <= td.fork_p; m++) {
                  lin_slots[m] = (uint8_t)m;
                  lin_argmax[m] = spec_argmax[m];
                  lin_nan[m] = spec_nan[m];
                }
                for (unsigned m = td.fork_p; m < td.p_len; m++) {
                  unsigned slot = alt_end + (m - td.fork_p);
                  lin_slots[m + 1u] = (uint8_t)slot;
                  lin_argmax[m + 1u] = spec_argmax[slot];
                  lin_nan[m + 1u] = spec_nan[slot];
                }
                for (unsigned m = 0u; m < td.p_len; m++)
                  lin_draft[m] = td.prim[m];
              }
              drafted_count = td.p_len + td.alt_len;
            } else {
              lin_batch_n = 1u + draft_k;
              unsigned verify_toks[QWEN_SPEC_MAX_BATCH];
              verify_toks[0] = cur_token;
              for (unsigned d = 0; d < draft_k; d++) {
                verify_toks[1u + d] = draft[d];
                lin_draft[d] = draft[d];
              }
              unsigned spec_prune_end = lin_batch_n - 1u;
              if (in_thinking && end_think_token > 0u) {
                unsigned r_rem = reasoning_budget > reasoning_tokens
                                     ? reasoning_budget - reasoning_tokens
                                     : 0u;
                if (r_rem < spec_prune_end)
                  spec_prune_end = r_rem;
              }
              model_forward_batch_spec(
                  verify_toks, lin_batch_n, verify_pos, lin_argmax, lin_nan,
                  spec_logits_dst, (int)ignore_eos, draft, spec_prune_start,
                  spec_prune_end, &spec_best_val0);
            }
            unsigned accepted[QWEN_SPEC_MAX_BATCH];
            unsigned k = 0;
            if (!sampler_enabled) {
              accepted[0] = lin_argmax[0];
              k = 1u;
              while (k < lin_batch_n && !lin_nan[k] &&
                     accepted[k - 1u] == lin_draft[k - 1u] &&
                     !model_end_of_generation(accepted[k - 1u])) {
                accepted[k] = lin_argmax[k];
                k++;
              }
              guest_spec_events++;
              guest_spec_accepted += k - 1u;
            } else {
              if (!spec_logits_dst && !lin_nan[0]) {
                SAMPLER_LOGITS[lin_argmax[0]] = spec_best_val0;
              }
              k = verify_spec_sampler(lin_batch_n, lin_argmax, lin_draft,
                                      lin_nan, ignore_eos, accepted);
            }
            if (from_neural_draft) {
              draft_events++;
              draft_accepted += k - 1u;
              draft_drafted += drafted_count;
              draft_adaptive_k = neural_update_adaptive_k(
                  draft_adaptive_k, drafted_count, k - 1u);
            } else {
              int weak_draft =
                  (from_2gram || (from_persist && match_len == 3u));
              if (weak_draft && k == 1u)
                spec_cooldown = spec_cooldown > 0u ? 2u : 1u;
              else if (k > 1u)
                spec_cooldown = 0u;
              else if (spec_cooldown > 0u)
                spec_cooldown--;
              last_grammar_miss = (from_grammar_draft && k == 1u) ? 1 : 0;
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
              if (use_tree) {
                int took_alt = (projected_alt && k > td.fork_p + 1u);
                if (!took_alt && k == 1u + td.p_len) {
                  model_spec_commit_full();
                } else if (!stopped) {
                  if (took_alt) {
                    model_spec_rollback_path(lin_slots, k, 1,
                                             verify_pos + td.fork_p + 1u,
                                             k - (td.fork_p + 1u));
                  } else {
                    model_spec_rollback_path(lin_slots, k, 0, 0u, 0u);
                  }
                }
              } else {
                if (k == lin_batch_n) {
                  model_spec_commit_full();
                } else if (!stopped) {
                  model_spec_rollback(k);
                }
              }
              if (from_neural_draft && !stopped)
                neural_sync_after_verify(k);
            }
          } else {
            if (spec_cooldown > 0u)
              spec_cooldown--;
            last_grammar_miss = 0;
            model_logits_dst =
                (sampler_enabled && (sampler_write_logits || !in_thinking))
                    ? SAMPLER_LOGITS
                    : 0;
            model_argmax_valid = 0;
            model_forward(cur_token, pos++, 1);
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
          if (mtp_enabled && save_checkpoint > 0u) {
            mtp_finalize_slot0(save_checkpoint, token_hist);
          }
        }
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
          model_forward(id, pos++, 1);
        }
      }
#endif
      if (persistent_mode) {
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
