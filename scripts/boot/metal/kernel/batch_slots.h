#ifndef AIAH_METAL_KERNEL_BATCH_SLOTS_H
#define AIAH_METAL_KERNEL_BATCH_SLOTS_H

#include <stddef.h>
#include <stdint.h>

// Maximum concurrent requests running in lockstep across dedicated RAM state
// slots 1..4 (out of the 8 demand-paged RAM cache slots in qwen35.c).
#define AIAH_MAX_CONCURRENT_REQS 4u

// Shared-memory IPC offset for live multi-request wave dispatch.
// Placed strictly after SAMPLER_THINK_BITMAP (65536 + 32768 = 98304) so zero
// existing SAMPLER_SYNC offsets [0 .. 98303] are disturbed (32 KiB window
// 98304..131071, strictly before SAMPLER_DIFF_TRIE at 131072).
#define AIAH_MULTIREQ_SHM_OFFSET 98304u
#define AIAH_MULTIREQ_SHM_MAGIC 0x4d525131u // "MRQ1"
#define AIAH_MULTIREQ_PERSISTENT_SENTINEL 0x4d525131u // "MRQ1"
#define AIAH_MULTIREQ_SHM_VERSION 1u

// Maximum tokens carried by OP_PREFILL_SHARED (first 32 in pkt->tokens[],
// remaining up to 64 in SAMPLER_MULTIREQ_PREFILL_EXT at +352 B inside the
// 32 KiB SAMPLER_MULTIREQ window, keeping MultiReqShmPacket exact 344 B).
#define AIAH_MULTIREQ_MAX_PREFILL_SHARED 96u
#define AIAH_MULTIREQ_PREFILL_EXT_OFFSET 352u
#define AIAH_MULTIREQ_PREFILL_EXT_MAX 64u
// Flag bit in pkt->token_counts[r] for OP_DRAFT_AND_RUN_LOCKSTEP requesting
// guest-side batched MTP drafting (low 16 bits = max_draft_cap in 0..7).
#define AIAH_MULTIREQ_DRAFT_FLAG_MTP 0x00010000u
// Optional per-request flag bits in upper 16 bits of pkt->token_counts[r]
// for OP_RUN_LOCKSTEP (multi-token non-speculative prefill) and
// OP_RUN_LOCKSTEP_SPEC (suffix prefill):
// - SKIP_LM: skip LM head for all tokens of request r (intermediate prefill).
// - LM_LAST_ONLY: compute LM head only for the final token of request r.
// - DIRECT_COMMIT: commit DeltaNet + conv1d + MTP history in-place (no
//   separate OP_COMMIT_SPEC replay pass needed).
#define AIAH_MULTIREQ_TOK_COUNT_MASK 0x0000ffffu
#define AIAH_MULTIREQ_TOK_FLAG_SKIP_LM 0x00020000u
#define AIAH_MULTIREQ_TOK_FLAG_LM_LAST_ONLY 0x00040000u
#define AIAH_MULTIREQ_TOK_FLAG_DIRECT_COMMIT 0x00080000u

// Auto-commit extension placed at +640 B inside the 32 KiB SAMPLER_MULTIREQ
// window (strictly after MultiReqShmPacket [0..343] and PREFILL_EXT [352..607]).
#define AIAH_MULTIREQ_AUTOCOMMIT_EXT_OFFSET 640u
#define AIAH_MULTIREQ_AUTOCOMMIT_MAGIC 0x41434d31u      // "ACM1"
#define AIAH_MULTIREQ_AUTOCOMMIT_DONE_MAGIC 0x41434431u // "ACD1"
#define AIAH_MULTIREQ_REASONING_INACTIVE 0xffffffffu
#define AIAH_MULTIREQ_MAX_STOP_TOKENS 8u
// Extended argmax output area placed at +768 B inside the 32 KiB
// SAMPLER_MULTIREQ window (strictly after AUTOCOMMIT_EXT [640..735]):
// carries argmax_out[32..63] for DIRECT_COMMIT suffix prefill waves > 32
// tokens while keeping MultiReqShmPacket exact 344 B.
#define AIAH_MULTIREQ_ARGMAX_EXT_OFFSET 768u
#define AIAH_MULTIREQ_ARGMAX_EXT_MAX 32u

// Bit flags in MultiReqSpecPlan.reserved.
#define AIAH_MULTIREQ_SPEC_FLAG_B3_PRUNE (1u << 0)
#define AIAH_MULTIREQ_SPEC_FLAG_DIRECT_COMMIT (1u << 1)
#define AIAH_MULTIREQ_SPEC_FLAG_SKIP_ALL_LM (1u << 2)
#define AIAH_MULTIREQ_SPEC_FLAG_LM_LAST_ONLY (1u << 3)
#define AIAH_MULTIREQ_SPEC_SKIP_REQ_SHIFT 4u
#define AIAH_MULTIREQ_SPEC_SKIP_REQ_MASK (0xfu << 4)
#define AIAH_MULTIREQ_SPEC_LAST_ONLY_REQ_SHIFT 8u
#define AIAH_MULTIREQ_SPEC_LAST_ONLY_REQ_MASK (0xfu << 8)

#ifdef SAMPLER_SYNC_BASE
#define SAMPLER_MULTIREQ_BASE (SAMPLER_SYNC_BASE + AIAH_MULTIREQ_SHM_OFFSET)
#define SAMPLER_MULTIREQ                                                       \
  ((volatile MultiReqShmPacket *)(uintptr_t)SAMPLER_MULTIREQ_BASE)
#define SAMPLER_MULTIREQ_PREFILL_EXT                                           \
  ((volatile uint32_t *)(uintptr_t)(SAMPLER_MULTIREQ_BASE +                    \
                                    AIAH_MULTIREQ_PREFILL_EXT_OFFSET))
#define SAMPLER_MULTIREQ_AUTOCOMMIT_EXT                                        \
  ((volatile MultiReqAutoCommitExt *)(uintptr_t)(                              \
      SAMPLER_MULTIREQ_BASE + AIAH_MULTIREQ_AUTOCOMMIT_EXT_OFFSET))
#define SAMPLER_MULTIREQ_ARGMAX_EXT                                            \
  ((volatile uint32_t *)(uintptr_t)(SAMPLER_MULTIREQ_BASE +                    \
                                    AIAH_MULTIREQ_ARGMAX_EXT_OFFSET))
#endif

// Multi-request shared-memory operations.
enum {
  AIAH_MULTIREQ_OP_RESET_SLOT = 1u,
  AIAH_MULTIREQ_OP_RUN_LOCKSTEP = 2u,
  AIAH_MULTIREQ_OP_RUN_LOCKSTEP_SPEC = 3u,
  AIAH_MULTIREQ_OP_COMMIT_SPEC = 4u,
  AIAH_MULTIREQ_OP_SNAPSHOT_DN_SLOT = 5u,
  AIAH_MULTIREQ_OP_PREFILL_SHARED = 6u,
  AIAH_MULTIREQ_OP_DRAFT_MTP_BATCH = 7u,
  AIAH_MULTIREQ_OP_RESTORE_SHARED_SLOT0 = 8u,
  AIAH_MULTIREQ_OP_DRAFT_AND_RUN_LOCKSTEP = 9u,
};

// Multi-request shared-memory status values.
enum {
  AIAH_MULTIREQ_STATUS_IDLE = 0u,
  AIAH_MULTIREQ_STATUS_PENDING = 1u,
  AIAH_MULTIREQ_STATUS_HOST_READY = 1u,
  AIAH_MULTIREQ_STATUS_DONE = 2u,
  AIAH_MULTIREQ_STATUS_GUEST_DONE = 2u,
  AIAH_MULTIREQ_STATUS_ERROR = 3u,
};

// Multi-request shared-memory flag bits.
enum {
  AIAH_MULTIREQ_FLAG_WRITE_LOGITS = 1u << 0,
  AIAH_MULTIREQ_FLAG_IGNORE_EOS = 1u << 1,
};

// Fixed-size per-request slot descriptor (32 bytes).
typedef struct {
  uint32_t active;
  uint32_t slot_id;          // 1..AIAH_MAX_CONCURRENT_REQS
  uint32_t pos;              // Next token position for this request
  uint32_t tokens_generated; // Tokens produced so far
  uint32_t max_tokens;       // Completion budget (0 = unlimited)
  uint32_t eos_hit;          // 1 once EOS or max_tokens reached
  uint32_t last_token;       // Token fed to the next forward wave
  uint32_t reserved;
} MultiReqSlotState;

_Static_assert(sizeof(MultiReqSlotState) == 32u,
               "MultiReqSlotState must be 32 bytes");
_Static_assert(offsetof(MultiReqSlotState, active) == 0u,
               "MultiReqSlotState.active offset");
_Static_assert(offsetof(MultiReqSlotState, slot_id) == 4u,
               "MultiReqSlotState.slot_id offset");
_Static_assert(offsetof(MultiReqSlotState, pos) == 8u,
               "MultiReqSlotState.pos offset");
_Static_assert(offsetof(MultiReqSlotState, tokens_generated) == 12u,
               "MultiReqSlotState.tokens_generated offset");
_Static_assert(offsetof(MultiReqSlotState, max_tokens) == 16u,
               "MultiReqSlotState.max_tokens offset");
_Static_assert(offsetof(MultiReqSlotState, eos_hit) == 20u,
               "MultiReqSlotState.eos_hit offset");
_Static_assert(offsetof(MultiReqSlotState, last_token) == 24u,
               "MultiReqSlotState.last_token offset");

// Zero-allocation table managing up to AIAH_MAX_CONCURRENT_REQS slots.
typedef struct {
  uint32_t active_count;
  uint32_t total_admitted;
  uint32_t total_completed;
  uint32_t reserved;
  MultiReqSlotState slots[AIAH_MAX_CONCURRENT_REQS];
} MultiReqTable;

_Static_assert(sizeof(MultiReqTable) ==
                   16u + 32u * AIAH_MAX_CONCURRENT_REQS,
               "MultiReqTable layout");

// Contiguous lockstep execution plan built from active non-EOS slots.
// When shared_prefix_len > 0, tokens 0..shared_prefix_len - 1 are read from
// shared slot 0 / active KV cache while suffix tokens shared_prefix_len..pos
// live in each request's private RAM slot 1..4 (Shared-Prefix Radix KV).
typedef struct {
  uint32_t n_active;
  uint32_t req_indices[AIAH_MAX_CONCURRENT_REQS];
  uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
  uint32_t tokens[AIAH_MAX_CONCURRENT_REQS];
  uint32_t positions[AIAH_MAX_CONCURRENT_REQS];
  uint32_t shared_prefix_len;
} MultiReqBatchPlan;

_Static_assert(sizeof(MultiReqBatchPlan) ==
                   8u + 16u * AIAH_MAX_CONCURRENT_REQS,
               "MultiReqBatchPlan layout");
_Static_assert(offsetof(MultiReqBatchPlan, req_indices) == 4u,
               "MultiReqBatchPlan.req_indices offset");
_Static_assert(offsetof(MultiReqBatchPlan, slot_ids) == 20u,
               "MultiReqBatchPlan.slot_ids offset");
_Static_assert(offsetof(MultiReqBatchPlan, tokens) == 36u,
               "MultiReqBatchPlan.tokens offset");
_Static_assert(offsetof(MultiReqBatchPlan, positions) == 52u,
               "MultiReqBatchPlan.positions offset");
_Static_assert(offsetof(MultiReqBatchPlan, shared_prefix_len) == 68u,
               "MultiReqBatchPlan.shared_prefix_len offset");

// Maximum packed tokens across all concurrent requests in a speculative wave
// (inline MultiReqShmPacket arrays stay fixed at 32 -> exact 344 B wire ABI).
#define AIAH_MULTIREQ_MAX_SPEC_TOTAL 32u
#define AIAH_MULTIREQ_MAX_SPEC_PER_REQ 8u
// Maximum packed tokens in DIRECT_COMMIT suffix prefill waves via
// OP_RUN_LOCKSTEP_SPEC (tokens 32..63 in PREFILL_EXT, argmax 32..63 in
// ARGMAX_EXT).
#define AIAH_MULTIREQ_MAX_DIRECT_TOTAL 64u
#define AIAH_MULTIREQ_MAX_DIRECT_PER_REQ 16u

// Flat lockstep speculative / direct-commit batching plan packing 1..4
// concurrent requests (1..8 tokens/req total <= 32 for speculative verify;
// 1..16 tokens/req total <= 64 for DIRECT_COMMIT suffix prefill) into a single
// shared weight pass with optional Shared-Prefix Radix KV.
typedef struct {
  uint32_t n_reqs;
  uint32_t shared_prefix_len;
  uint32_t total_tokens;
  uint32_t reserved;
  uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
  uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS];
  uint32_t token_counts[AIAH_MAX_CONCURRENT_REQS];
  uint32_t token_offsets[AIAH_MAX_CONCURRENT_REQS];
  uint32_t tokens[AIAH_MULTIREQ_MAX_DIRECT_TOTAL];
  uint32_t positions[AIAH_MULTIREQ_MAX_DIRECT_TOTAL];
  uint32_t req_of_tok[AIAH_MULTIREQ_MAX_DIRECT_TOTAL];
} MultiReqSpecPlan;

_Static_assert(sizeof(MultiReqSpecPlan) ==
                   16u + 16u * AIAH_MAX_CONCURRENT_REQS +
                       12u * AIAH_MULTIREQ_MAX_DIRECT_TOTAL,
               "MultiReqSpecPlan layout");
_Static_assert(offsetof(MultiReqSpecPlan, slot_ids) == 16u,
               "MultiReqSpecPlan.slot_ids offset");
_Static_assert(offsetof(MultiReqSpecPlan, tokens) ==
                   16u + 16u * AIAH_MAX_CONCURRENT_REQS,
               "MultiReqSpecPlan.tokens offset");

// Optional shared-memory IPC header at SAMPLER_MULTIREQ_BASE (96 bytes).
typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t seq;
  uint32_t status;
  uint32_t n_active;
  uint32_t nan_mask;
  uint32_t flags;
  uint32_t reserved;
  uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
  uint32_t tokens_in[AIAH_MAX_CONCURRENT_REQS];
  uint32_t positions[AIAH_MAX_CONCURRENT_REQS];
  uint32_t argmax_out[AIAH_MAX_CONCURRENT_REQS];
} MultiReqShmHeader;

_Static_assert(sizeof(MultiReqShmHeader) == 96u,
               "MultiReqShmHeader must be 96 bytes");
_Static_assert(offsetof(MultiReqShmHeader, slot_ids) == 32u,
               "MultiReqShmHeader.slot_ids offset");
_Static_assert(offsetof(MultiReqShmHeader, tokens_in) == 48u,
               "MultiReqShmHeader.tokens_in offset");
_Static_assert(offsetof(MultiReqShmHeader, positions) == 64u,
               "MultiReqShmHeader.positions offset");
_Static_assert(offsetof(MultiReqShmHeader, argmax_out) == 80u,
               "MultiReqShmHeader.argmax_out offset");

// Fixed-layout shared-memory IPC packet at SAMPLER_MULTIREQ_BASE (344 bytes).
// Matches Track B TypeScript SAMPLER_MULTIREQ wire protocol byte-for-byte.
typedef struct {
  uint32_t magic;                                    // 0: 0x4D525131 ("MRQ1")
  uint32_t version;                                  // 4: 1
  uint32_t op;                                       // 8: 1..6
  uint32_t status;                                   // 12: 0..3
  uint32_t n_reqs;                                   // 16: 1..4
  uint32_t shared_prefix_len;                        // 20: 0..active_context
  uint32_t total_tokens;                             // 24: 1..32
  uint32_t nan_mask;                                 // 28: output bitmask
  uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];       // 32: 1..4
  uint32_t base_positions[AIAH_MAX_CONCURRENT_REQS]; // 48: per-req position
  uint32_t token_counts[AIAH_MAX_CONCURRENT_REQS];   // 64: spec counts / commits
  uint32_t tokens[AIAH_MULTIREQ_MAX_SPEC_TOTAL];     // 80: input token IDs
  uint32_t argmax_out[AIAH_MULTIREQ_MAX_SPEC_TOTAL]; // 208: output argmax IDs
  uint64_t wave_cycles;                              // 336: rdtsc cycles
} MultiReqShmPacket;

_Static_assert(offsetof(MultiReqShmPacket, magic) == 0u,
               "MultiReqShmPacket.magic offset");
_Static_assert(offsetof(MultiReqShmPacket, version) == 4u,
               "MultiReqShmPacket.version offset");
_Static_assert(offsetof(MultiReqShmPacket, op) == 8u,
               "MultiReqShmPacket.op offset");
_Static_assert(offsetof(MultiReqShmPacket, status) == 12u,
               "MultiReqShmPacket.status offset");
_Static_assert(offsetof(MultiReqShmPacket, n_reqs) == 16u,
               "MultiReqShmPacket.n_reqs offset");
_Static_assert(offsetof(MultiReqShmPacket, shared_prefix_len) == 20u,
               "MultiReqShmPacket.shared_prefix_len offset");
_Static_assert(offsetof(MultiReqShmPacket, total_tokens) == 24u,
               "MultiReqShmPacket.total_tokens offset");
_Static_assert(offsetof(MultiReqShmPacket, nan_mask) == 28u,
               "MultiReqShmPacket.nan_mask offset");
_Static_assert(offsetof(MultiReqShmPacket, slot_ids) == 32u,
               "MultiReqShmPacket.slot_ids offset");
_Static_assert(offsetof(MultiReqShmPacket, base_positions) == 48u,
               "MultiReqShmPacket.base_positions offset");
_Static_assert(offsetof(MultiReqShmPacket, token_counts) == 64u,
               "MultiReqShmPacket.token_counts offset");
_Static_assert(offsetof(MultiReqShmPacket, tokens) == 80u,
               "MultiReqShmPacket.tokens offset");
_Static_assert(offsetof(MultiReqShmPacket, argmax_out) == 208u,
               "MultiReqShmPacket.argmax_out offset");
_Static_assert(offsetof(MultiReqShmPacket, wave_cycles) == 336u,
               "MultiReqShmPacket.wave_cycles offset");
_Static_assert(sizeof(MultiReqShmPacket) == 344u,
               "MultiReqShmPacket must be 344 bytes");

// Optional auto-commit extension at SAMPLER_MULTIREQ_BASE + 640 (96 bytes).
// When magic == AIAH_MULTIREQ_AUTOCOMMIT_MAGIC ("ACM1") on entry to
// OP_DRAFT_AND_RUN_LOCKSTEP, the guest computes accept_counts[0..n_reqs-1]
// right after the LM head, runs speculative commit in the same SMP epoch,
// commits MTP KV, writes accept_counts_out[], and sets magic to
// AIAH_MULTIREQ_AUTOCOMMIT_DONE_MAGIC ("ACD1").
typedef struct {
  uint32_t magic;                                       // 0: "ACM1" -> "ACD1"
  uint32_t flags;                                       // 4: reserved (0)
  uint32_t end_think_tok;                               // 8: 0 = disabled
  uint32_t n_stop_tokens;                               // 12: 0..8
  uint32_t reasoning_rem[AIAH_MAX_CONCURRENT_REQS];     // 16: 0xffffffff = off
  uint32_t remaining_budget[AIAH_MAX_CONCURRENT_REQS];  // 32: 0 = unlimited
  uint32_t stop_tokens[AIAH_MULTIREQ_MAX_STOP_TOKENS];  // 48: stop token IDs
  uint32_t accept_counts_out[AIAH_MAX_CONCURRENT_REQS]; // 80: committed counts
} MultiReqAutoCommitExt;

_Static_assert(offsetof(MultiReqAutoCommitExt, magic) == 0u,
               "MultiReqAutoCommitExt.magic offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, flags) == 4u,
               "MultiReqAutoCommitExt.flags offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, end_think_tok) == 8u,
               "MultiReqAutoCommitExt.end_think_tok offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, n_stop_tokens) == 12u,
               "MultiReqAutoCommitExt.n_stop_tokens offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, reasoning_rem) == 16u,
               "MultiReqAutoCommitExt.reasoning_rem offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, remaining_budget) == 32u,
               "MultiReqAutoCommitExt.remaining_budget offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, stop_tokens) == 48u,
               "MultiReqAutoCommitExt.stop_tokens offset");
_Static_assert(offsetof(MultiReqAutoCommitExt, accept_counts_out) == 80u,
               "MultiReqAutoCommitExt.accept_counts_out offset");
_Static_assert(sizeof(MultiReqAutoCommitExt) == 96u,
               "MultiReqAutoCommitExt must be 96 bytes");

static inline void batch_slots_init(MultiReqTable *tbl) {
  if (!tbl)
    return;
  tbl->active_count = 0u;
  tbl->total_admitted = 0u;
  tbl->total_completed = 0u;
  tbl->reserved = 0u;
  for (uint32_t i = 0u; i < AIAH_MAX_CONCURRENT_REQS; i++) {
    tbl->slots[i].active = 0u;
    tbl->slots[i].slot_id = i + 1u;
    tbl->slots[i].pos = 0u;
    tbl->slots[i].tokens_generated = 0u;
    tbl->slots[i].max_tokens = 0u;
    tbl->slots[i].eos_hit = 0u;
    tbl->slots[i].last_token = 0u;
    tbl->slots[i].reserved = 0u;
  }
}

// Acquires the lowest free slot (1..4). Returns 1 on success, 0 if all full.
static inline int batch_slots_acquire(MultiReqTable *tbl, uint32_t first_token,
                                      uint32_t start_pos, uint32_t max_tokens,
                                      uint32_t *out_idx) {
  if (!tbl)
    return 0;
  for (uint32_t i = 0u; i < AIAH_MAX_CONCURRENT_REQS; i++) {
    if (!tbl->slots[i].active) {
      MultiReqSlotState *s = &tbl->slots[i];
      s->active = 1u;
      s->slot_id = i + 1u;
      s->pos = start_pos;
      s->tokens_generated = 0u;
      s->max_tokens = max_tokens;
      s->eos_hit = 0u;
      s->last_token = first_token;
      s->reserved = 0u;
      tbl->active_count += 1u;
      tbl->total_admitted += 1u;
      if (out_idx)
        *out_idx = i;
      return 1;
    }
  }
  return 0;
}

static inline void batch_slots_release(MultiReqTable *tbl, uint32_t idx) {
  if (!tbl || idx >= AIAH_MAX_CONCURRENT_REQS)
    return;
  MultiReqSlotState *s = &tbl->slots[idx];
  if (!s->active)
    return;
  s->active = 0u;
  s->slot_id = idx + 1u;
  s->pos = 0u;
  s->tokens_generated = 0u;
  s->max_tokens = 0u;
  s->eos_hit = 0u;
  s->last_token = 0u;
  s->reserved = 0u;
  if (tbl->active_count > 0u)
    tbl->active_count -= 1u;
  tbl->total_completed += 1u;
}

// Packs all active non-EOS slots into a contiguous lockstep plan in ascending
// slot order. Returns plan->n_active (0..AIAH_MAX_CONCURRENT_REQS).
static inline uint32_t batch_slots_build_plan(const MultiReqTable *tbl,
                                              MultiReqBatchPlan *plan) {
  if (!plan)
    return 0u;
  plan->n_active = 0u;
  plan->shared_prefix_len = 0u;
  for (uint32_t i = 0u; i < AIAH_MAX_CONCURRENT_REQS; i++) {
    plan->req_indices[i] = 0u;
    plan->slot_ids[i] = 0u;
    plan->tokens[i] = 0u;
    plan->positions[i] = 0u;
  }
  if (!tbl)
    return 0u;
  uint32_t k = 0u;
  for (uint32_t i = 0u; i < AIAH_MAX_CONCURRENT_REQS; i++) {
    const MultiReqSlotState *s = &tbl->slots[i];
    if (s->active && !s->eos_hit) {
      plan->req_indices[k] = i;
      plan->slot_ids[k] = s->slot_id;
      plan->tokens[k] = s->last_token;
      plan->positions[k] = s->pos;
      k += 1u;
    }
  }
  plan->n_active = k;
  return k;
}

// Advances each slot in `plan` by one decode step and marks `eos_hit` when
// either `eos_flags[k]` is non-zero or `max_tokens` has been reached.
static inline void batch_slots_commit_step(MultiReqTable *tbl,
                                           const MultiReqBatchPlan *plan,
                                           const uint32_t *next_tokens,
                                           const uint8_t *eos_flags) {
  if (!tbl || !plan)
    return;
  uint32_t n = plan->n_active;
  if (n > AIAH_MAX_CONCURRENT_REQS)
    n = AIAH_MAX_CONCURRENT_REQS;
  for (uint32_t k = 0u; k < n; k++) {
    uint32_t idx = plan->req_indices[k];
    if (idx >= AIAH_MAX_CONCURRENT_REQS)
      continue;
    MultiReqSlotState *s = &tbl->slots[idx];
    if (!s->active)
      continue;
    s->pos += 1u;
    s->tokens_generated += 1u;
    if (next_tokens)
      s->last_token = next_tokens[k];
    int is_eos = (eos_flags && eos_flags[k] != 0u) ? 1 : 0;
    int hit_max = (s->max_tokens > 0u && s->tokens_generated >= s->max_tokens)
                      ? 1
                      : 0;
    if (is_eos || hit_max)
      s->eos_hit = 1u;
  }
}

// Zero-allocation packer combining 1..AIAH_MAX_CONCURRENT_REQS concurrent
// requests and their per-request token sequences into a flat MultiReqSpecPlan
// with configurable per-request and total bounds (clamped to
// AIAH_MULTIREQ_MAX_DIRECT_PER_REQ / AIAH_MULTIREQ_MAX_DIRECT_TOTAL).
// Returns plan->total_tokens (0 if any argument or bound is invalid).
static inline uint32_t batch_slots_build_spec_plan_ex(
    uint32_t n_reqs, uint32_t shared_prefix_len, const uint32_t *slot_ids,
    const uint32_t *base_positions, const uint32_t *const *req_tokens,
    const uint32_t *req_token_counts, uint32_t max_per_req, uint32_t max_total,
    MultiReqSpecPlan *plan) {
  if (!plan)
    return 0u;
  plan->n_reqs = 0u;
  plan->shared_prefix_len = 0u;
  plan->total_tokens = 0u;
  plan->reserved = 0u;
  for (uint32_t r = 0u; r < AIAH_MAX_CONCURRENT_REQS; r++) {
    plan->slot_ids[r] = 0u;
    plan->base_positions[r] = 0u;
    plan->token_counts[r] = 0u;
    plan->token_offsets[r] = 0u;
  }
  for (uint32_t t = 0u; t < AIAH_MULTIREQ_MAX_DIRECT_TOTAL; t++) {
    plan->tokens[t] = 0u;
    plan->positions[t] = 0u;
    plan->req_of_tok[t] = 0u;
  }
  if (max_per_req == 0u || max_per_req > AIAH_MULTIREQ_MAX_DIRECT_PER_REQ ||
      max_total == 0u || max_total > AIAH_MULTIREQ_MAX_DIRECT_TOTAL ||
      n_reqs == 0u || n_reqs > AIAH_MAX_CONCURRENT_REQS || !slot_ids ||
      !base_positions || !req_tokens || !req_token_counts) {
    return 0u;
  }
  uint32_t total = 0u;
  for (uint32_t r = 0u; r < n_reqs; r++) {
    uint32_t cnt = req_token_counts[r];
    const uint32_t *toks = req_tokens[r];
    if (cnt == 0u || cnt > max_per_req || !toks || total + cnt > max_total) {
      plan->n_reqs = 0u;
      plan->shared_prefix_len = 0u;
      plan->total_tokens = 0u;
      return 0u;
    }
    uint32_t base_pos = base_positions[r];
    if (shared_prefix_len > 0u && base_pos < shared_prefix_len) {
      plan->n_reqs = 0u;
      plan->shared_prefix_len = 0u;
      plan->total_tokens = 0u;
      return 0u;
    }
    plan->slot_ids[r] = slot_ids[r];
    plan->base_positions[r] = base_pos;
    plan->token_counts[r] = cnt;
    plan->token_offsets[r] = total;
    for (uint32_t k = 0u; k < cnt; k++) {
      plan->tokens[total + k] = toks[k];
      plan->positions[total + k] = base_pos + k;
      plan->req_of_tok[total + k] = r;
    }
    total += cnt;
  }
  plan->n_reqs = n_reqs;
  plan->shared_prefix_len = shared_prefix_len;
  plan->total_tokens = total;
  return total;
}

// Default speculative wave packer (1..8 tokens/req, total <= 32).
static inline uint32_t batch_slots_build_spec_plan(
    uint32_t n_reqs, uint32_t shared_prefix_len, const uint32_t *slot_ids,
    const uint32_t *base_positions, const uint32_t *const *req_tokens,
    const uint32_t *req_token_counts, MultiReqSpecPlan *plan) {
  return batch_slots_build_spec_plan_ex(
      n_reqs, shared_prefix_len, slot_ids, base_positions, req_tokens,
      req_token_counts, AIAH_MULTIREQ_MAX_SPEC_PER_REQ,
      AIAH_MULTIREQ_MAX_SPEC_TOTAL, plan);
}

// Computes the 64-bit LM-head forced-skip mask for `plan->reserved` prefill
// optimization flags (0 = score every packed token; bit b = skip LM head for
// packed token b while still capturing output_norm hidden states for MTP).
static inline uint64_t
batch_slots_spec_lm_skip_mask(const MultiReqSpecPlan *plan) {
  if (!plan)
    return 0ull;
  uint32_t flags = plan->reserved;
  if ((flags & (AIAH_MULTIREQ_SPEC_FLAG_SKIP_ALL_LM |
                AIAH_MULTIREQ_SPEC_FLAG_LM_LAST_ONLY |
                AIAH_MULTIREQ_SPEC_SKIP_REQ_MASK |
                AIAH_MULTIREQ_SPEC_LAST_ONLY_REQ_MASK)) == 0u) {
    return 0ull;
  }
  uint32_t total = plan->total_tokens;
  if ((flags & AIAH_MULTIREQ_SPEC_FLAG_SKIP_ALL_LM) != 0u) {
    return (total >= 64u) ? ~0ull : ((1ull << total) - 1ull);
  }
  uint64_t skip = 0ull;
  for (uint32_t r = 0u; r < plan->n_reqs && r < AIAH_MAX_CONCURRENT_REQS; r++) {
    uint32_t off = plan->token_offsets[r];
    uint32_t cnt = plan->token_counts[r];
    if (cnt == 0u || off >= 64u)
      continue;
    if ((flags & (1u << (AIAH_MULTIREQ_SPEC_SKIP_REQ_SHIFT + r))) != 0u) {
      uint64_t m = (cnt >= 64u) ? ~0ull : ((1ull << cnt) - 1ull);
      skip |= (m << off);
    } else if (((flags & AIAH_MULTIREQ_SPEC_FLAG_LM_LAST_ONLY) != 0u ||
                (flags &
                 (1u << (AIAH_MULTIREQ_SPEC_LAST_ONLY_REQ_SHIFT + r))) != 0u) &&
               cnt > 1u) {
      uint64_t m = (cnt - 1u >= 64u) ? ~0ull : ((1ull << (cnt - 1u)) - 1ull);
      skip |= (m << off);
    }
  }
  return skip;
}

// Computes exact per-request accepted token counts (1..cnt) matching
// MetalAdapter._verifySpecSlotOutput + _applyBatchReasoningBudget bit-for-bit.
static inline void batch_slots_compute_accept_counts(
    const MultiReqSpecPlan *plan, const uint32_t *argmax_out,
    const MultiReqAutoCommitExt *cfg, uint32_t *accept_counts_out) {
  if (!plan || !argmax_out || !cfg || !accept_counts_out)
    return;
  uint32_t n_stops = cfg->n_stop_tokens;
  if (n_stops > AIAH_MULTIREQ_MAX_STOP_TOKENS)
    n_stops = AIAH_MULTIREQ_MAX_STOP_TOKENS;
  uint32_t end_think = cfg->end_think_tok;
  for (uint32_t r = 0u; r < plan->n_reqs && r < AIAH_MAX_CONCURRENT_REQS; r++) {
    uint32_t off = plan->token_offsets[r];
    uint32_t cnt = plan->token_counts[r];
    uint32_t rem_budget = cfg->remaining_budget[r];
    uint32_t rem_reason = cfg->reasoning_rem[r];
    uint32_t acc = 0u;
    for (uint32_t k = 0u; k < cnt; k++) {
      uint32_t raw = argmax_out[off + k];
      uint32_t pred = raw;
      if (end_think != 0u && rem_reason != AIAH_MULTIREQ_REASONING_INACTIVE) {
        if (rem_reason == 0u) {
          pred = end_think;
          rem_reason = AIAH_MULTIREQ_REASONING_INACTIVE;
        } else if (raw == end_think) {
          rem_reason = AIAH_MULTIREQ_REASONING_INACTIVE;
        } else {
          rem_reason -= 1u;
        }
      }
      acc += 1u;
      int is_stop = 0;
      for (uint32_t si = 0u; si < n_stops; si++) {
        if (pred == cfg->stop_tokens[si]) {
          is_stop = 1;
          break;
        }
      }
      if (is_stop)
        break;
      if (rem_budget != 0u && acc >= rem_budget)
        break;
      if (k + 1u < cnt && pred == plan->tokens[off + 1u + k])
        continue;
      break;
    }
    accept_counts_out[r] = acc;
  }
}

#endif
