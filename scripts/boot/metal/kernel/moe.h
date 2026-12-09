#ifndef AIAH_METAL_KERNEL_MOE_H
#define AIAH_METAL_KERNEL_MOE_H

#include "config.h"
#include "core.h"

// Zero-allocation, strictly 0-ULP RAM-resident MoE primitives matching
// llama.cpp ggml_soft_max / sigmoid + exp_probs_b / top_k / ggml_mul_mat_id
// semantics. Compiled out completely (0 bytes) for dense model families when
// AIAH_ENABLE_MOE == 0.
#if AIAH_ENABLE_MOE || defined(AIAH_HOST_TEST)

enum {
  MOE_MAX_EXPERTS = 128u,
  MOE_MAX_TOP_K = 16u,
  MOE_MAX_BATCH = 128u,
};

enum {
  MOE_GATE_SOFTMAX = 0,
  MOE_GATE_SIGMOID = 1,
};

typedef struct {
  uint32_t n_experts;
  uint32_t top_k;
  int gating_mode;
  int norm_topk_prob;
  float routed_scaling_factor; // 0.0f or 1.0f = unscaled (matches llama.cpp)
} MoeRouterConfig;

typedef struct {
  uint16_t expert_ids[MOE_MAX_BATCH][MOE_MAX_TOP_K];
  float expert_weights[MOE_MAX_BATCH][MOE_MAX_TOP_K];
} MoeRouteResult;

// Flat L1d-friendly CSR grouping table (~15.1 KiB) so each active expert's
// gate/up/down weights stream from DRAM once across all tokens routed to it.
typedef struct {
  uint16_t active_experts[MOE_MAX_EXPERTS];
  uint32_t n_active;
  uint16_t group_offset[MOE_MAX_EXPERTS + 1u];
  uint16_t group_count[MOE_MAX_EXPERTS];
  uint16_t tok_idx[MOE_MAX_BATCH * MOE_MAX_TOP_K];
  uint8_t tok_rank[MOE_MAX_BATCH * MOE_MAX_TOP_K];
  float tok_wt[MOE_MAX_BATCH * MOE_MAX_TOP_K];
} MoeExpertGroup;

// Route a single token across 0..cfg->n_experts-1 with strict lowest-expert-ID
// tie-breaking (descending score, ascending expert ID on equal score).
//   - MOE_GATE_SOFTMAX: max-shifted exponential() softmax over logits.
//   - MOE_GATE_SIGMOID: 1 / (1 + exponential(-logits[e])), top-k selected by
//     probs[e] + router_bias[e] (when provided) while gathering unbiased
//     probs[id] as weights (DeepSeek / Qwen3.5-MoE llama.cpp semantics).
static inline void moe_route_token(const float *logits,
                                   const float *router_bias,
                                   const MoeRouterConfig *cfg,
                                   uint16_t *ids_out, float *wts_out) {
  if (!logits || !cfg || !ids_out || !wts_out)
    fail();
  uint32_t n_exp = cfg->n_experts;
  uint32_t top_k = cfg->top_k;
  if (n_exp == 0u || n_exp > MOE_MAX_EXPERTS || top_k == 0u ||
      top_k > MOE_MAX_TOP_K || top_k > n_exp)
    fail();

  float probs[MOE_MAX_EXPERTS];
  float scores[MOE_MAX_EXPERTS];

  if (cfg->gating_mode == MOE_GATE_SOFTMAX) {
    float max_l = logits[0];
    for (uint32_t e = 1u; e < n_exp; e++) {
      if (logits[e] > max_l)
        max_l = logits[e];
    }
    float sum = 0.0f;
    for (uint32_t e = 0u; e < n_exp; e++) {
      float p = exponential(logits[e] - max_l);
      probs[e] = p;
      sum += p;
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint32_t e = 0u; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = router_bias ? (p + router_bias[e]) : p;
    }
  } else if (cfg->gating_mode == MOE_GATE_SIGMOID) {
    for (uint32_t e = 0u; e < n_exp; e++) {
      float x = logits[e];
      float p = (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exponential(-x)));
      probs[e] = p;
      scores[e] = router_bias ? (p + router_bias[e]) : p;
    }
  } else {
    fail();
  }

  // Stable descending top-k insertion with strict lowest-expert-ID tie-break:
  // since e increases monotonically, only a strictly greater score (s > prev)
  // can displace an earlier expert.
  uint16_t best_ids[MOE_MAX_TOP_K];
  float best_scores[MOE_MAX_TOP_K];
  uint32_t k_filled = 0u;
  for (uint32_t e = 0u; e < n_exp; e++) {
    float s = scores[e];
    if (k_filled == top_k && !(s > best_scores[top_k - 1u]))
      continue;
    uint32_t pos = k_filled < top_k ? k_filled : (top_k - 1u);
    if (k_filled < top_k)
      k_filled++;
    while (pos > 0u && s > best_scores[pos - 1u]) {
      best_scores[pos] = best_scores[pos - 1u];
      best_ids[pos] = best_ids[pos - 1u];
      pos--;
    }
    best_scores[pos] = s;
    best_ids[pos] = (uint16_t)e;
  }

  float w_sum = 0.0f;
  for (uint32_t r = 0u; r < top_k; r++) {
    uint16_t eid = best_ids[r];
    float w = probs[eid];
    ids_out[r] = eid;
    wts_out[r] = w;
    w_sum += w;
  }

  if (cfg->norm_topk_prob && w_sum > 0.0f) {
    for (uint32_t r = 0u; r < top_k; r++)
      wts_out[r] /= w_sum;
  }

  if (cfg->routed_scaling_factor != 0.0f &&
      cfg->routed_scaling_factor != 1.0f) {
    float scale = cfg->routed_scaling_factor;
    for (uint32_t r = 0u; r < top_k; r++)
      wts_out[r] *= scale;
  }
}

static inline void moe_route_batch(const float *logits_batch,
                                   uint32_t logits_stride,
                                   const float *router_bias,
                                   const MoeRouterConfig *cfg, uint32_t batch_n,
                                   MoeRouteResult *out) {
  if (!cfg || !out || batch_n > MOE_MAX_BATCH)
    fail();
  if (batch_n == 0u)
    return;
  if (!logits_batch)
    fail();
  uint32_t stride = logits_stride ? logits_stride : cfg->n_experts;
  if (stride < cfg->n_experts)
    fail();
  for (uint32_t b = 0u; b < batch_n; b++) {
    moe_route_token(logits_batch + (size_t)b * stride, router_bias, cfg,
                    out->expert_ids[b], out->expert_weights[b]);
  }
}

// Build exact CSR grouping table in O(batch_n * top_k + n_experts) time with
// zero heap allocation. Within each expert's slice, token indices are strictly
// ascending.
static inline void moe_group_tokens(const MoeRouteResult *route,
                                    uint32_t batch_n, uint32_t n_experts,
                                    uint32_t top_k, MoeExpertGroup *grp) {
  if (!route || !grp || batch_n > MOE_MAX_BATCH || n_experts == 0u ||
      n_experts > MOE_MAX_EXPERTS || top_k == 0u || top_k > MOE_MAX_TOP_K ||
      top_k > n_experts)
    fail();

  for (uint32_t e = 0u; e < n_experts; e++)
    grp->group_count[e] = 0u;

  for (uint32_t b = 0u; b < batch_n; b++) {
    for (uint32_t r = 0u; r < top_k; r++) {
      uint32_t e = route->expert_ids[b][r];
      if (e >= n_experts)
        fail();
      grp->group_count[e]++;
    }
  }

  uint16_t cursor[MOE_MAX_EXPERTS];
  uint16_t offset = 0u;
  uint32_t n_active = 0u;
  for (uint32_t e = 0u; e < n_experts; e++) {
    grp->group_offset[e] = offset;
    cursor[e] = offset;
    uint16_t cnt = grp->group_count[e];
    if (cnt > 0u) {
      grp->active_experts[n_active++] = (uint16_t)e;
      offset = (uint16_t)(offset + cnt);
    }
  }
  grp->group_offset[n_experts] = offset;
  grp->n_active = n_active;

  for (uint32_t b = 0u; b < batch_n; b++) {
    for (uint32_t r = 0u; r < top_k; r++) {
      uint32_t e = route->expert_ids[b][r];
      uint16_t dst = cursor[e]++;
      grp->tok_idx[dst] = (uint16_t)b;
      grp->tok_rank[dst] = (uint8_t)r;
      grp->tok_wt[dst] = route->expert_weights[b][r];
    }
  }
}

// Deterministic 0-ULP weighted reduction across routed experts in strict
// ascending rank order r = 0..top_k-1, independent of SMP vCPU execution order.
static inline void moe_weighted_reduce(const float *rank_out,
                                       const MoeRouteResult *route,
                                       uint32_t batch_n, uint32_t top_k,
                                       uint32_t hidden, float *out_batch,
                                       uint32_t out_stride) {
  if (!route || batch_n > MOE_MAX_BATCH || top_k == 0u ||
      top_k > MOE_MAX_TOP_K)
    fail();
  if (batch_n == 0u || hidden == 0u)
    return;
  if (!rank_out || !out_batch)
    fail();
  uint32_t stride = out_stride ? out_stride : hidden;
  if (stride < hidden)
    fail();

  for (uint32_t b = 0u; b < batch_n; b++) {
    float *dst = out_batch + (size_t)b * stride;
    const float *src0 = rank_out + (size_t)(b * top_k) * hidden;
    float w0 = route->expert_weights[b][0];
    for (uint32_t i = 0u; i < hidden; i++)
      dst[i] = w0 * src0[i];
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_out + (size_t)(b * top_k + r) * hidden;
      float w = route->expert_weights[b][r];
      for (uint32_t i = 0u; i < hidden; i++)
        dst[i] += w * src[i];
    }
  }
}

#endif // AIAH_ENABLE_MOE || defined(AIAH_HOST_TEST)

#endif // AIAH_METAL_KERNEL_MOE_H
