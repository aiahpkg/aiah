#ifndef AIAH_METAL_KERNEL_MOE_H
#define AIAH_METAL_KERNEL_MOE_H

#include "config.h"
#include "core.h"

// Zero-allocation, strictly 0-ULP RAM-resident MoE primitives matching
// llama.cpp ggml_soft_max / sigmoid + exp_probs_b / top_k / ggml_mul_mat_id
// semantics. Compiled out completely (0 bytes) for dense model families when
// AIAH_ENABLE_MOE == 0.
#if AIAH_ENABLE_MOE || defined(AIAH_HOST_TEST)

#if defined(AIAH_HOST_TEST) && defined(__x86_64__)
#include <immintrin.h>
#endif

enum {
  MOE_MAX_EXPERTS = 256u,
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

// Flat L1d-friendly CSR grouping table (~15.5 KiB) so each active expert's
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

static inline void moe_softmax_probs_scalar(const float *logits,
                                            const float *router_bias,
                                            uint32_t n_exp, float *probs,
                                            float *scores) {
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
  if (router_bias) {
    for (uint32_t e = 0u; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = p + router_bias[e];
    }
  } else if (scores == probs) {
    for (uint32_t e = 0u; e < n_exp; e++)
      probs[e] = probs[e] * inv_sum;
  } else {
    for (uint32_t e = 0u; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = p;
    }
  }
}

static inline void moe_sigmoid_probs_scalar(const float *logits,
                                            const float *router_bias,
                                            uint32_t n_exp, float *probs,
                                            float *scores) {
  if (router_bias) {
    for (uint32_t e = 0u; e < n_exp; e++) {
      float x = logits[e];
      float p = (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exponential(-x)));
      probs[e] = p;
      scores[e] = p + router_bias[e];
    }
  } else if (scores == probs) {
    for (uint32_t e = 0u; e < n_exp; e++) {
      float x = logits[e];
      probs[e] = (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exponential(-x)));
    }
  } else {
    for (uint32_t e = 0u; e < n_exp; e++) {
      float x = logits[e];
      float p = (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exponential(-x)));
      probs[e] = p;
      scores[e] = p;
    }
  }
}

#if !defined(AIAH_HOST_TEST) || defined(__x86_64__)
// Strictly 0-ULP bit-exact 16-wide AVX-512 exponential matching core.h
// scalar exponential() (-ffp-contract=off): uses round-half-away-from-zero
// truncation (vcvttps2dq) and separate mul/add/sub without FMA contraction.
__attribute__((always_inline, target("avx512f"))) static inline __m512
moe_exp_avx512(__m512 x) {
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
    __m512i n_half = _mm512_srai_epi32(ni, 1);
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

__attribute__((always_inline, target("avx2"))) static inline __m256
moe_exp_avx2(__m256 x) {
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
    __m256i n_half = _mm256_srai_epi32(ni, 1);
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

__attribute__((noinline, unused, target("avx512f"))) static void
moe_softmax_probs_avx512(const float *logits, const float *router_bias,
                         uint32_t n_exp, float *probs, float *scores) {
  __m512 vmax = _mm512_loadu_ps(logits);
  uint32_t e = 16u;
  for (; e + 16u <= n_exp; e += 16u)
    vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(logits + e));
  float max_l = _mm512_reduce_max_ps(vmax);
  for (; e < n_exp; e++) {
    if (logits[e] > max_l)
      max_l = logits[e];
  }
  const __m512 vml = _mm512_set1_ps(max_l);
  e = 0u;
  for (; e + 16u <= n_exp; e += 16u) {
    __m512 vp = moe_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(logits + e), vml));
    _mm512_storeu_ps(probs + e, vp);
  }
  for (; e < n_exp; e++)
    probs[e] = exponential(logits[e] - max_l);
  // Strict ascending sequential accumulation preserves 0-ULP parity with scalar.
  float sum = 0.0f;
  for (uint32_t i = 0u; i < n_exp; i++)
    sum += probs[i];
  float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
  const __m512 vinv = _mm512_set1_ps(inv_sum);
  e = 0u;
  if (router_bias) {
    for (; e + 16u <= n_exp; e += 16u) {
      __m512 vp = _mm512_mul_ps(_mm512_loadu_ps(probs + e), vinv);
      _mm512_storeu_ps(probs + e, vp);
      _mm512_storeu_ps(scores + e,
                       _mm512_add_ps(vp, _mm512_loadu_ps(router_bias + e)));
    }
    for (; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = p + router_bias[e];
    }
  } else if (scores == probs) {
    for (; e + 16u <= n_exp; e += 16u) {
      __m512 vp = _mm512_mul_ps(_mm512_loadu_ps(probs + e), vinv);
      _mm512_storeu_ps(probs + e, vp);
    }
    for (; e < n_exp; e++)
      probs[e] = probs[e] * inv_sum;
  } else {
    for (; e + 16u <= n_exp; e += 16u) {
      __m512 vp = _mm512_mul_ps(_mm512_loadu_ps(probs + e), vinv);
      _mm512_storeu_ps(probs + e, vp);
      _mm512_storeu_ps(scores + e, vp);
    }
    for (; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = p;
    }
  }
}

__attribute__((noinline, unused, target("avx2"))) static void
moe_softmax_probs_avx2(const float *logits, const float *router_bias,
                       uint32_t n_exp, float *probs, float *scores) {
  __m256 vmax = _mm256_loadu_ps(logits);
  uint32_t e = 8u;
  for (; e + 8u <= n_exp; e += 8u)
    vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(logits + e));
  __m128 m128 =
      _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
  m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
  float max_l = _mm_cvtss_f32(m128);
  for (; e < n_exp; e++) {
    if (logits[e] > max_l)
      max_l = logits[e];
  }
  const __m256 vml = _mm256_set1_ps(max_l);
  e = 0u;
  for (; e + 8u <= n_exp; e += 8u) {
    __m256 vp = moe_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(logits + e), vml));
    _mm256_storeu_ps(probs + e, vp);
  }
  for (; e < n_exp; e++)
    probs[e] = exponential(logits[e] - max_l);
  float sum = 0.0f;
  for (uint32_t i = 0u; i < n_exp; i++)
    sum += probs[i];
  float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
  const __m256 vinv = _mm256_set1_ps(inv_sum);
  e = 0u;
  if (router_bias) {
    for (; e + 8u <= n_exp; e += 8u) {
      __m256 vp = _mm256_mul_ps(_mm256_loadu_ps(probs + e), vinv);
      _mm256_storeu_ps(probs + e, vp);
      _mm256_storeu_ps(scores + e,
                       _mm256_add_ps(vp, _mm256_loadu_ps(router_bias + e)));
    }
    for (; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = p + router_bias[e];
    }
  } else if (scores == probs) {
    for (; e + 8u <= n_exp; e += 8u) {
      __m256 vp = _mm256_mul_ps(_mm256_loadu_ps(probs + e), vinv);
      _mm256_storeu_ps(probs + e, vp);
    }
    for (; e < n_exp; e++)
      probs[e] = probs[e] * inv_sum;
  } else {
    for (; e + 8u <= n_exp; e += 8u) {
      __m256 vp = _mm256_mul_ps(_mm256_loadu_ps(probs + e), vinv);
      _mm256_storeu_ps(probs + e, vp);
      _mm256_storeu_ps(scores + e, vp);
    }
    for (; e < n_exp; e++) {
      float p = probs[e] * inv_sum;
      probs[e] = p;
      scores[e] = p;
    }
  }
}

__attribute__((noinline, unused, target("avx512f"))) static void
moe_sigmoid_probs_avx512(const float *logits, const float *router_bias,
                         uint32_t n_exp, float *probs, float *scores) {
  const __m512i sign_bit = _mm512_set1_epi32((int)0x80000000u);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  const __m512 cutoff = _mm512_set1_ps(-88.0f);
  int skip_scores = (!router_bias && scores == probs);
  uint32_t e = 0u;
  for (; e + 16u <= n_exp; e += 16u) {
    __m512 vx = _mm512_loadu_ps(logits + e);
    __mmask16 lt = _mm512_cmp_ps_mask(vx, cutoff, _CMP_LT_OQ);
    __m512 neg_x =
        _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(vx), sign_bit));
    __m512 vp = _mm512_div_ps(one, _mm512_add_ps(one, moe_exp_avx512(neg_x)));
    vp = _mm512_mask_mov_ps(vp, lt, zero);
    _mm512_storeu_ps(probs + e, vp);
    if (!skip_scores) {
      __m512 vs = router_bias
                      ? _mm512_add_ps(vp, _mm512_loadu_ps(router_bias + e))
                      : vp;
      _mm512_storeu_ps(scores + e, vs);
    }
  }
  for (; e < n_exp; e++) {
    float x = logits[e];
    float p = (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exponential(-x)));
    probs[e] = p;
    if (!skip_scores)
      scores[e] = router_bias ? (p + router_bias[e]) : p;
  }
}

__attribute__((noinline, unused, target("avx2"))) static void
moe_sigmoid_probs_avx2(const float *logits, const float *router_bias,
                       uint32_t n_exp, float *probs, float *scores) {
  const __m256 sign_bit = _mm256_set1_ps(-0.0f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 cutoff = _mm256_set1_ps(-88.0f);
  int skip_scores = (!router_bias && scores == probs);
  uint32_t e = 0u;
  for (; e + 8u <= n_exp; e += 8u) {
    __m256 vx = _mm256_loadu_ps(logits + e);
    __m256 lt = _mm256_cmp_ps(vx, cutoff, _CMP_LT_OQ);
    __m256 neg_x = _mm256_xor_ps(vx, sign_bit);
    __m256 vp = _mm256_div_ps(one, _mm256_add_ps(one, moe_exp_avx2(neg_x)));
    vp = _mm256_blendv_ps(vp, zero, lt);
    _mm256_storeu_ps(probs + e, vp);
    if (!skip_scores) {
      __m256 vs = router_bias
                      ? _mm256_add_ps(vp, _mm256_loadu_ps(router_bias + e))
                      : vp;
      _mm256_storeu_ps(scores + e, vs);
    }
  }
  for (; e < n_exp; e++) {
    float x = logits[e];
    float p = (x < -88.0f) ? 0.0f : (1.0f / (1.0f + exponential(-x)));
    probs[e] = p;
    if (!skip_scores)
      scores[e] = router_bias ? (p + router_bias[e]) : p;
  }
}
#endif // !defined(AIAH_HOST_TEST) || defined(__x86_64__)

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
  float scores_buf[MOE_MAX_EXPERTS];
  float *scores = router_bias ? scores_buf : probs;

  if (cfg->gating_mode == MOE_GATE_SOFTMAX) {
#if !defined(AIAH_HOST_TEST) || defined(__x86_64__)
    if (use_avx512_vnni && n_exp >= 16u) {
      moe_softmax_probs_avx512(logits, router_bias, n_exp, probs, scores);
    } else if (use_avx2 && n_exp >= 8u) {
      moe_softmax_probs_avx2(logits, router_bias, n_exp, probs, scores);
    } else {
      moe_softmax_probs_scalar(logits, router_bias, n_exp, probs, scores);
    }
#else
    moe_softmax_probs_scalar(logits, router_bias, n_exp, probs, scores);
#endif
  } else if (cfg->gating_mode == MOE_GATE_SIGMOID) {
#if !defined(AIAH_HOST_TEST) || defined(__x86_64__)
    if (use_avx512_vnni && n_exp >= 16u) {
      moe_sigmoid_probs_avx512(logits, router_bias, n_exp, probs, scores);
    } else if (use_avx2 && n_exp >= 8u) {
      moe_sigmoid_probs_avx2(logits, router_bias, n_exp, probs, scores);
    } else {
      moe_sigmoid_probs_scalar(logits, router_bias, n_exp, probs, scores);
    }
#else
    moe_sigmoid_probs_scalar(logits, router_bias, n_exp, probs, scores);
#endif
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

// Build the exact CSR grouping table and sort grp->active_experts[0..n_active-1]
// by group_count[e] descending with strict ascending expert_id tie-breaking
// (in-place insertion sort over n_active <= 256: zero heap, deterministic,
// < 500 ns). Because moe_weighted_reduce_add_shared_strided reduces by
// ascending rank r = 0..top_k-1 from moe_rank_out, executing hot experts first
// is 100% 0-ULP bit-exact while improving L2/L3 cache locality.
static inline void moe_group_tokens_sorted(const MoeRouteResult *route,
                                           uint32_t batch_n,
                                           uint32_t n_experts, uint32_t top_k,
                                           MoeExpertGroup *grp) {
  moe_group_tokens(route, batch_n, n_experts, top_k, grp);
  uint32_t n_active = grp->n_active;
  for (uint32_t i = 1u; i < n_active; i++) {
    uint16_t key_e = grp->active_experts[i];
    uint16_t key_cnt = grp->group_count[key_e];
    uint32_t j = i;
    while (j > 0u) {
      uint16_t prev_e = grp->active_experts[j - 1u];
      uint16_t prev_cnt = grp->group_count[prev_e];
      if (prev_cnt > key_cnt || (prev_cnt == key_cnt && prev_e < key_e))
        break;
      grp->active_experts[j] = prev_e;
      j--;
    }
    grp->active_experts[j] = key_e;
  }
}

// i-outer / r-inner deterministic 0-ULP weighted reduction helpers:
// Keep strict ascending r = 0..top_k-1 separate mul+add order (-ffp-contract=off)
// while writing dst once per output tile (-87.5% dst RMW traffic at top_k=8).
// `rank_stride` (>= hidden) supports +16-float (+64 B) stagger per rank row
// to break power-of-2 L1d set-aliasing (e.g. hidden = 2048 -> rank_stride = 2064).
static inline void moe_weighted_reduce_row_scalar(const float *rank_tok,
                                                  const float *wts,
                                                  const float *shared_row,
                                                  uint32_t top_k,
                                                  uint32_t hidden,
                                                  size_t rank_stride,
                                                  float *dst) {
  float w0 = wts[0];
  for (uint32_t i = 0u; i < hidden; i++) {
    float acc = w0 * rank_tok[i];
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride;
      acc += wts[r] * src[i];
    }
    if (shared_row)
      acc += shared_row[i];
    dst[i] = acc;
  }
}

#if !defined(AIAH_HOST_TEST) || defined(__x86_64__)
__attribute__((noinline, unused, target("avx512f"))) static void
moe_weighted_reduce_row_avx512(const float *__restrict__ rank_tok,
                               const float *__restrict__ wts,
                               const float *__restrict__ shared_row,
                               uint32_t top_k, uint32_t hidden,
                               size_t rank_stride, float *__restrict__ dst) {
  const __m512 vw0 = _mm512_set1_ps(wts[0]);
  uint32_t i = 0u;
  for (; i + 64u <= hidden; i += 64u) {
    if (i + 128u <= hidden) {
      __builtin_prefetch(rank_tok + i + 64u, 0, 1);
      __builtin_prefetch(rank_tok + i + 96u, 0, 1);
    }
    __m512 a0 = _mm512_mul_ps(vw0, _mm512_loadu_ps(rank_tok + i + 0u));
    __m512 a1 = _mm512_mul_ps(vw0, _mm512_loadu_ps(rank_tok + i + 16u));
    __m512 a2 = _mm512_mul_ps(vw0, _mm512_loadu_ps(rank_tok + i + 32u));
    __m512 a3 = _mm512_mul_ps(vw0, _mm512_loadu_ps(rank_tok + i + 48u));
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride + i;
      if (i + 128u <= hidden) {
        __builtin_prefetch(src + 64u, 0, 1);
        __builtin_prefetch(src + 96u, 0, 1);
      }
      __m512 vw = _mm512_set1_ps(wts[r]);
      a0 = _mm512_add_ps(a0, _mm512_mul_ps(vw, _mm512_loadu_ps(src + 0u)));
      a1 = _mm512_add_ps(a1, _mm512_mul_ps(vw, _mm512_loadu_ps(src + 16u)));
      a2 = _mm512_add_ps(a2, _mm512_mul_ps(vw, _mm512_loadu_ps(src + 32u)));
      a3 = _mm512_add_ps(a3, _mm512_mul_ps(vw, _mm512_loadu_ps(src + 48u)));
    }
    if (shared_row) {
      a0 = _mm512_add_ps(a0, _mm512_loadu_ps(shared_row + i + 0u));
      a1 = _mm512_add_ps(a1, _mm512_loadu_ps(shared_row + i + 16u));
      a2 = _mm512_add_ps(a2, _mm512_loadu_ps(shared_row + i + 32u));
      a3 = _mm512_add_ps(a3, _mm512_loadu_ps(shared_row + i + 48u));
    }
    _mm512_storeu_ps(dst + i + 0u, a0);
    _mm512_storeu_ps(dst + i + 16u, a1);
    _mm512_storeu_ps(dst + i + 32u, a2);
    _mm512_storeu_ps(dst + i + 48u, a3);
  }
  for (; i + 16u <= hidden; i += 16u) {
    __m512 a0 = _mm512_mul_ps(vw0, _mm512_loadu_ps(rank_tok + i));
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride + i;
      __m512 vw = _mm512_set1_ps(wts[r]);
      a0 = _mm512_add_ps(a0, _mm512_mul_ps(vw, _mm512_loadu_ps(src)));
    }
    if (shared_row)
      a0 = _mm512_add_ps(a0, _mm512_loadu_ps(shared_row + i));
    _mm512_storeu_ps(dst + i, a0);
  }
  for (; i < hidden; i++) {
    float acc = wts[0] * rank_tok[i];
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride;
      acc += wts[r] * src[i];
    }
    if (shared_row)
      acc += shared_row[i];
    dst[i] = acc;
  }
}

__attribute__((noinline, unused, target("avx2"))) static void
moe_weighted_reduce_row_avx2(const float *__restrict__ rank_tok,
                             const float *__restrict__ wts,
                             const float *__restrict__ shared_row,
                             uint32_t top_k, uint32_t hidden,
                             size_t rank_stride, float *__restrict__ dst) {
  const __m256 vw0 = _mm256_set1_ps(wts[0]);
  uint32_t i = 0u;
  for (; i + 32u <= hidden; i += 32u) {
    if (i + 96u <= hidden)
      __builtin_prefetch(rank_tok + i + 64u, 0, 1);
    __m256 a0 = _mm256_mul_ps(vw0, _mm256_loadu_ps(rank_tok + i + 0u));
    __m256 a1 = _mm256_mul_ps(vw0, _mm256_loadu_ps(rank_tok + i + 8u));
    __m256 a2 = _mm256_mul_ps(vw0, _mm256_loadu_ps(rank_tok + i + 16u));
    __m256 a3 = _mm256_mul_ps(vw0, _mm256_loadu_ps(rank_tok + i + 24u));
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride + i;
      if (i + 96u <= hidden)
        __builtin_prefetch(src + 64u, 0, 1);
      __m256 vw = _mm256_set1_ps(wts[r]);
      a0 = _mm256_add_ps(a0, _mm256_mul_ps(vw, _mm256_loadu_ps(src + 0u)));
      a1 = _mm256_add_ps(a1, _mm256_mul_ps(vw, _mm256_loadu_ps(src + 8u)));
      a2 = _mm256_add_ps(a2, _mm256_mul_ps(vw, _mm256_loadu_ps(src + 16u)));
      a3 = _mm256_add_ps(a3, _mm256_mul_ps(vw, _mm256_loadu_ps(src + 24u)));
    }
    if (shared_row) {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(shared_row + i + 0u));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(shared_row + i + 8u));
      a2 = _mm256_add_ps(a2, _mm256_loadu_ps(shared_row + i + 16u));
      a3 = _mm256_add_ps(a3, _mm256_loadu_ps(shared_row + i + 24u));
    }
    _mm256_storeu_ps(dst + i + 0u, a0);
    _mm256_storeu_ps(dst + i + 8u, a1);
    _mm256_storeu_ps(dst + i + 16u, a2);
    _mm256_storeu_ps(dst + i + 24u, a3);
  }
  for (; i + 8u <= hidden; i += 8u) {
    __m256 a0 = _mm256_mul_ps(vw0, _mm256_loadu_ps(rank_tok + i));
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride + i;
      __m256 vw = _mm256_set1_ps(wts[r]);
      a0 = _mm256_add_ps(a0, _mm256_mul_ps(vw, _mm256_loadu_ps(src)));
    }
    if (shared_row)
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(shared_row + i));
    _mm256_storeu_ps(dst + i, a0);
  }
  for (; i < hidden; i++) {
    float acc = wts[0] * rank_tok[i];
    for (uint32_t r = 1u; r < top_k; r++) {
      const float *src = rank_tok + (size_t)r * rank_stride;
      acc += wts[r] * src[i];
    }
    if (shared_row)
      acc += shared_row[i];
    dst[i] = acc;
  }
}
#endif // !defined(AIAH_HOST_TEST) || defined(__x86_64__)

// Strided deterministic 0-ULP weighted reduction across routed experts in
// strict ascending rank order r = 0..top_k-1, optionally fusing an additive
// shared-expert output (shared_out != NULL) into the single final store pass.
// Setting `rank_stride = hidden + 16u` breaks power-of-2 L1d set-aliasing.
static inline void moe_weighted_reduce_add_shared_strided(
    const float *rank_out, size_t rank_stride, const MoeRouteResult *route,
    const float *shared_out, uint32_t shared_stride, uint32_t batch_n,
    uint32_t top_k, uint32_t hidden, float *out_batch, uint32_t out_stride) {
  if (!route || batch_n > MOE_MAX_BATCH || top_k == 0u ||
      top_k > MOE_MAX_TOP_K)
    fail();
  if (batch_n == 0u || hidden == 0u)
    return;
  if (!rank_out || !out_batch)
    fail();
  size_t r_stride = rank_stride ? rank_stride : (size_t)hidden;
  if (r_stride < (size_t)hidden)
    fail();
  uint32_t stride = out_stride ? out_stride : hidden;
  if (stride < hidden)
    fail();
  uint32_t s_stride = 0u;
  if (shared_out) {
    s_stride = shared_stride ? shared_stride : hidden;
    if (s_stride < hidden)
      fail();
  }

#if !defined(AIAH_HOST_TEST) || defined(__x86_64__)
  if (use_avx512_vnni && hidden >= 16u) {
    for (uint32_t b = 0u; b < batch_n; b++) {
      moe_weighted_reduce_row_avx512(
          rank_out + (size_t)b * top_k * r_stride, route->expert_weights[b],
          shared_out ? (shared_out + (size_t)b * s_stride) : (const float *)0,
          top_k, hidden, r_stride, out_batch + (size_t)b * stride);
    }
    return;
  }
  if (use_avx2 && hidden >= 8u) {
    for (uint32_t b = 0u; b < batch_n; b++) {
      moe_weighted_reduce_row_avx2(
          rank_out + (size_t)b * top_k * r_stride, route->expert_weights[b],
          shared_out ? (shared_out + (size_t)b * s_stride) : (const float *)0,
          top_k, hidden, r_stride, out_batch + (size_t)b * stride);
    }
    return;
  }
#endif
  for (uint32_t b = 0u; b < batch_n; b++) {
    moe_weighted_reduce_row_scalar(
        rank_out + (size_t)b * top_k * r_stride, route->expert_weights[b],
        shared_out ? (shared_out + (size_t)b * s_stride) : (const float *)0,
        top_k, hidden, r_stride, out_batch + (size_t)b * stride);
  }
}

// Backwards-compatible wrapper with contiguous rank_stride == hidden.
static inline void moe_weighted_reduce_add_shared(
    const float *rank_out, const MoeRouteResult *route, const float *shared_out,
    uint32_t shared_stride, uint32_t batch_n, uint32_t top_k, uint32_t hidden,
    float *out_batch, uint32_t out_stride) {
  moe_weighted_reduce_add_shared_strided(rank_out, (size_t)hidden, route,
                                         shared_out, shared_stride, batch_n,
                                         top_k, hidden, out_batch, out_stride);
}

// Backwards-compatible wrapper for routed-only reduction (shared_out == NULL).
static inline void moe_weighted_reduce(const float *rank_out,
                                       const MoeRouteResult *route,
                                       uint32_t batch_n, uint32_t top_k,
                                       uint32_t hidden, float *out_batch,
                                       uint32_t out_stride) {
  moe_weighted_reduce_add_shared(rank_out, route, (const float *)0, 0u, batch_n,
                                 top_k, hidden, out_batch, out_stride);
}

#endif // AIAH_ENABLE_MOE || defined(AIAH_HOST_TEST)

#endif // AIAH_METAL_KERNEL_MOE_H
