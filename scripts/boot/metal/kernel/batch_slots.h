#ifndef AIAH_METAL_KERNEL_BATCH_SLOTS_H
#define AIAH_METAL_KERNEL_BATCH_SLOTS_H

#include <stddef.h>
#include <stdint.h>

// Maximum concurrent requests running in lockstep across dedicated RAM state
// slots 1..4 (out of the 8 demand-paged RAM cache slots in qwen35.c).
#define AIAH_MAX_CONCURRENT_REQS 4u

// Shared-memory IPC offset for optional future multi-request wave dispatch.
// Placed strictly after SAMPLER_THINK_BITMAP (65536 + 32768 = 98304) so zero
// existing SAMPLER_SYNC offsets [0 .. 98303] are disturbed.
#define AIAH_MULTIREQ_SHM_OFFSET 98304u
#define AIAH_MULTIREQ_SHM_MAGIC 0x4d525131u // "MRQ1"
#define AIAH_MULTIREQ_SHM_VERSION 1u

#ifdef SAMPLER_SYNC_BASE
#define SAMPLER_MULTIREQ_BASE (SAMPLER_SYNC_BASE + AIAH_MULTIREQ_SHM_OFFSET)
#endif

// Multi-request shared-memory status values.
enum {
  AIAH_MULTIREQ_STATUS_IDLE = 0u,
  AIAH_MULTIREQ_STATUS_HOST_READY = 1u,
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
typedef struct {
  uint32_t n_active;
  uint32_t req_indices[AIAH_MAX_CONCURRENT_REQS];
  uint32_t slot_ids[AIAH_MAX_CONCURRENT_REQS];
  uint32_t tokens[AIAH_MAX_CONCURRENT_REQS];
  uint32_t positions[AIAH_MAX_CONCURRENT_REQS];
} MultiReqBatchPlan;

_Static_assert(sizeof(MultiReqBatchPlan) ==
                   4u + 16u * AIAH_MAX_CONCURRENT_REQS,
               "MultiReqBatchPlan layout");
_Static_assert(offsetof(MultiReqBatchPlan, req_indices) == 4u,
               "MultiReqBatchPlan.req_indices offset");
_Static_assert(offsetof(MultiReqBatchPlan, slot_ids) == 20u,
               "MultiReqBatchPlan.slot_ids offset");
_Static_assert(offsetof(MultiReqBatchPlan, tokens) == 36u,
               "MultiReqBatchPlan.tokens offset");
_Static_assert(offsetof(MultiReqBatchPlan, positions) == 52u,
               "MultiReqBatchPlan.positions offset");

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

#endif
