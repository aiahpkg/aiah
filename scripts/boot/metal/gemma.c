// Greedy text inference for Aiah's pinned Gemma 4 E2B GGUF.
// Graph reference: upstream/llama.cpp/src/models/gemma4.cpp.
// The launcher verifies the complete model before creating the RAM image.
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include "layout.h"

enum {
  prefill_batch = 64,
  act_packed_stride = prefill_batch + 2,
  scale_packed_stride = prefill_batch + 16,
  max_width = 12288,
  batch_width = 6144,
  batch_stride = batch_width + 16,
  hidden = 1536,
  layers = 35,
  local = 256,
  heads = 8,
  max_head = 512,
  kv_layers = 15,
  context = MODEL_CONTEXT,
  vocab = MODEL_VOCAB,
  model_bytes = MODEL_BYTES,
  local_window = 512,
  local_layers = 12,
  global_layers = 3
};
#define SAMPLER_LOGITS ((float *)SAMPLER_LOGITS_BASE)
#define SAMPLER_SYNC ((volatile uint32_t *)SAMPLER_SYNC_BASE)
static float final_softcap = 30.0f;
static const uint8_t *const model = (const uint8_t *)MODEL_BASE;
typedef struct {
  unsigned offset, width, rows, type;
} Tensor;
typedef struct {
  Tensor attn_norm, attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v,
      attn_output, post_attention_norm, ffn_norm, ffn_up, ffn_gate, ffn_down,
      post_ffw_norm, inp_gate, proj, post_norm, layer_output_scale;
} Layer;
static Layer layer[layers];
static Tensor embeddings, per_embeddings, per_projection, per_norm, frequencies,
    output_norm;
static const uint8_t *weights;
static float half_value[65536], x[hidden], normed[hidden], tmp[hidden];
static float per_input[layers * local], per_token[layers * local];
static float q[heads * max_head], attended[heads * max_head], gate[12288],
    up[12288];
static float local_keys[local_layers][local_window][local],
    local_values[local_layers][local_window][local];
static uint16_t *global_keys[global_layers], *global_values[global_layers];
static float scores[context];
// Global layers share one KV head across all query heads. Keep each head's
// normalized position weights so each fp16 key/value row only decodes once.
static float global_weights[heads][context];
static float global_key_row[max_head] __attribute__((aligned(32)));
static float global_value_row[max_head] __attribute__((aligned(32)));
static float vocab_logits[vocab];
static unsigned active_context;
static unsigned sampler_enabled;
static unsigned reuse_checkpoint, save_checkpoint;
static uint64_t prof_matvec, prof_global_attn, prof_local_attn, prof_prep,
    prof_gelu, prof_norm_rope, prof_prefill_total;
static inline uint64_t rdtsc_now(void) {
  unsigned lo, hi;
  __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
}
static float batch_x[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_normed[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_tmp[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_q[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_attended[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_key[prefill_batch][local] __attribute__((aligned(64))),
    batch_value[prefill_batch][local] __attribute__((aligned(64))),
    batch_gate[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_up[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_per_input[prefill_batch][batch_stride] __attribute__((aligned(64))),
    batch_per_token[prefill_batch][layers * local] __attribute__((aligned(64)));
static int8_t batch_activation[prefill_batch][batch_width]
    __attribute__((aligned(64)));
static float batch_block_scale[prefill_batch][batch_width / 32]
    __attribute__((aligned(64)));
static int8_t batch_act_packed[batch_width / 32][act_packed_stride][32]
    __attribute__((aligned(64)));
static float batch_scale_packed[batch_width / 32][scale_packed_stride]
    __attribute__((aligned(64)));
static int32_t batch_q4_sum8[batch_width / 32][scale_packed_stride]
    __attribute__((aligned(64)));

static void put(char c) {
  unsigned char ready;
  do {
    __asm__ volatile("inb %w1,%0" : "=a"(ready) : "d"(0x3fd));
  } while (!(ready & 32));
  __asm__ volatile("outb %0,%w1" ::"a"(c), "d"(0x3f8));
}
static float *key_at(unsigned source, unsigned pos) {
  return local_keys[source - source / 5][pos % local_window];
}
static float *value_at(unsigned source, unsigned pos) {
  return local_values[source - source / 5][pos % local_window];
}
static uint16_t *global_at(uint16_t *cache, unsigned pos) {
  return cache + (size_t)pos * max_head;
}
// Enable YMM/ZMM register state only on processors supporting the complete path.
static int use_avx2, use_fma, use_f16c, use_avx512_vnni;
__attribute__((target("avx512f"))) static void
copy_checkpoint_bytes_avx512(void *dst, const void *src, size_t bytes) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i = 0;
  for (; i + 64 <= bytes; i += 64) {
    __m512i v = _mm512_loadu_si512((const void *)(s + i));
    _mm512_storeu_si512((void *)(d + i), v);
  }
  for (; i + 8 <= bytes; i += 8) {
    uint64_t v;
    __builtin_memcpy(&v, s + i, sizeof(v));
    __builtin_memcpy(d + i, &v, sizeof(v));
  }
  for (; i < bytes; i++)
    d[i] = s[i];
}
__attribute__((target("avx2"))) static void
copy_checkpoint_bytes_avx2(void *dst, const void *src, size_t bytes) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i = 0;
  for (; i + 32 <= bytes; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
    _mm256_storeu_si256((__m256i *)(d + i), v);
  }
  for (; i + 8 <= bytes; i += 8) {
    uint64_t v;
    __builtin_memcpy(&v, s + i, sizeof(v));
    __builtin_memcpy(d + i, &v, sizeof(v));
  }
  for (; i < bytes; i++)
    d[i] = s[i];
}
static void copy_checkpoint_bytes(void *dst, const void *src, size_t bytes) {
  __asm__ volatile("" ::: "memory");
  if (use_avx512_vnni) {
    copy_checkpoint_bytes_avx512(dst, src, bytes);
  } else if (use_avx2) {
    copy_checkpoint_bytes_avx2(dst, src, bytes);
  } else {
    volatile uint64_t *d8 = (volatile uint64_t *)dst;
    const volatile uint64_t *s8 = (const volatile uint64_t *)src;
    size_t n8 = bytes / 8;
    for (size_t i = 0; i < n8; i++)
      d8[i] = s8[i];
    volatile uint8_t *d = (volatile uint8_t *)dst;
    const volatile uint8_t *s = (const volatile uint8_t *)src;
    for (size_t i = n8 * 8; i < bytes; i++)
      d[i] = s[i];
  }
  __asm__ volatile("" ::: "memory");
}
static void local_checkpoint(int restore, size_t offset) {
  uint8_t *mapped = (uint8_t *)(CACHE_STORAGE_BASE + offset);
  if (restore) {
    copy_checkpoint_bytes(local_keys, mapped, sizeof(local_keys));
    copy_checkpoint_bytes(local_values, mapped + sizeof(local_keys),
                          sizeof(local_values));
  } else {
    copy_checkpoint_bytes(mapped, local_keys, sizeof(local_keys));
    copy_checkpoint_bytes(mapped + sizeof(local_keys), local_values,
                          sizeof(local_values));
  }
}
static void print(const char *s) {
  while (*s)
    put(*s++);
}
static void number(unsigned n) {
  if (n >= 10)
    number(n / 10);
  put('0' + n % 10);
}
static void stop(unsigned status) {
  __asm__ volatile("outl %0,%w1" ::"a"(status), "d"(0xf4));
  for (;;)
    __asm__ volatile("hlt");
}
static void fail(void) {
  print("Invalid model or boot input\n");
  stop(1);
}
static int string_is(unsigned at, unsigned length, const char *name) {
  unsigned i = 0;
  while (i < length && name[i] && model[at + i] == (uint8_t)name[i])
    i++;
  return i == length && !name[i];
}

static unsigned cursor;
static unsigned take(unsigned size) {
  if (size > model_bytes - cursor)
    fail();
  unsigned at = cursor;
  cursor += size;
  return at;
}
static unsigned word(void) {
  // GGUF strings can leave the following integer unaligned.
  unsigned value;
  __builtin_memcpy(&value, model + take(sizeof value), sizeof value);
  return value;
}
static unsigned wide(void) {
  unsigned n = word();
  if (word())
    fail();
  return n;
}
static unsigned string_pos(unsigned *len) {
  *len = wide();
  return take(*len);
}
static void skip(unsigned type) {
  static const unsigned sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (type == 8) {
    take(wide());
    return;
  }
  if (type == 9) {
    unsigned sub = word(), count = wide();
    if (sub == 9)
      fail();
    for (unsigned i = 0; i < count; i++)
      skip(sub);
    return;
  }
  if (type >= sizeof sizes / sizeof *sizes)
    fail();
  take(sizes[type]);
}
static int equals(const char *s, const char *name) {
  while (*name && *s == *name) {
    s++;
    name++;
  }
  return !*s && !*name;
}
// Touch dense weights with ordinary loads before SIMD encounters a missing
// KVM page. Token lookup tables only use individual rows during inference.
static void fault_matrix(Tensor t) {
  if (!t.width || !t.rows)
    return;
  unsigned bytes = t.width * t.rows;
  if (t.type == 2)
    bytes = bytes / 32 * 18;
  else if (t.type == 8)
    bytes = bytes / 32 * 34;
  else if (t.type == 30)
    bytes *= 2;
  else
    return;
  const volatile uint8_t *p = weights + t.offset;
  for (unsigned i = 0; i < bytes; i += 4096)
    (void)p[i];
}
static void fault_dense_weights(void);
static void register_tensor(const char *name, Tensor t) {
#define BIND(key, dest)                                                        \
  if (equals(name, key ".weight")) {                                           \
    dest = t;                                                                  \
    return;                                                                    \
  }
  if (name[0] == 'b' && name[1] == 'l' && name[2] == 'k' && name[3] == '.') {
    name += 4;
    unsigned n = 0;
    while (*name >= '0' && *name <= '9')
      n = n * 10 + (*name++ - '0');
    if (*name++ != '.' || n >= layers)
      fail();
    Layer *l = layer + n;
#define FIELD(f) BIND(#f, l->f)
    FIELD(attn_norm);
    FIELD(attn_q);
    FIELD(attn_q_norm);
    FIELD(attn_k);
    FIELD(attn_k_norm);
    FIELD(attn_v);
    FIELD(attn_output);
    FIELD(post_attention_norm);
    FIELD(ffn_norm);
    FIELD(ffn_up);
    FIELD(ffn_gate);
    FIELD(ffn_down);
    FIELD(post_ffw_norm);
    FIELD(inp_gate);
    FIELD(proj);
    FIELD(post_norm);
    FIELD(layer_output_scale);
#undef FIELD
  } else {
    BIND("token_embd", embeddings);
    BIND("per_layer_token_embd", per_embeddings);
    BIND("per_layer_model_proj", per_projection);
    BIND("per_layer_proj_norm", per_norm);
    BIND("rope_freqs", frequencies);
    BIND("output_norm", output_norm);
#undef BIND
  }
  fail();
}
static void index_model(void) {
  if (word() != 0x46554747 || word() != 3)
    fail();
  unsigned nt = wide(), nk = wide();
  for (unsigned i = 0; i < nk; i++) {
    unsigned key_length, key_at = string_pos(&key_length), type = word();
    if (string_is(key_at, key_length, "gemma4.final_logit_softcapping") &&
        type == 6) {
      uint32_t bits;
      __builtin_memcpy(&bits, model + take(sizeof bits), sizeof bits);
      union {
        uint32_t u;
        float f;
      } value = {.u = bits};
      if (value.f < 0 || value.f > 1000)
        fail();
      final_softcap = value.f;
    } else {
      skip(type);
    }
  }
  for (unsigned i = 0; i < nt; i++) {
    unsigned length, at = string_pos(&length);
    char name[96];
    if (!length || length >= sizeof name)
      fail();
    for (unsigned j = 0; j < length; j++)
      name[j] = model[at + j];
    name[length] = 0;
    unsigned dims = word();
    if (dims != 1 && dims != 2)
      fail();
    Tensor t = {0};
    t.width = wide();
    t.rows = dims == 2 ? wide() : 1;
    t.type = word();
    t.offset = wide();
    register_tensor(name, t);
  }
  weights = model + ((cursor + 31) & ~31u);
}
static float as_float(uint32_t bits) {
  union {
    uint32_t u;
    float f;
  } v = {.u = bits};
  return v.f;
}
static void init_half(void) {
  for (unsigned i = 0; i < 65536; i++) {
    unsigned e = (i >> 10) & 31, m = i & 1023;
    float f = e == 0 ? m * 0x1p-24f
                     : as_float((e == 31 ? 255 : e + 112) << 23 | m << 13);
    half_value[i] = i & 0x8000 ? -f : f;
  }
}
// Round to IEEE binary16, including subnormals (ties to even).
static uint16_t float_half(float x) {
  union {
    float f;
    uint32_t u;
  } v = {.f = x};
  unsigned sign = (v.u >> 16) & 0x8000;
  unsigned abs = v.u & 0x7fffffff;
  unsigned h;
  if (abs >= 0x47800000)
    h = 0x7c00;
  else if (abs < 0x38800000) {
    unsigned exp = abs >> 23;
    if (exp < 102)
      h = 0;
    else {
      unsigned bits = (abs & 0x7fffff) | 0x800000;
      unsigned shift = 126 - exp;
      h = (bits + (1u << (shift - 1)) - 1 + ((bits >> shift) & 1)) >> shift;
    }
  } else
    h = (abs - 0x38000000 + 4095 + ((abs >> 13) & 1)) >> 13;
  return (uint16_t)(sign | h);
}
static float half_round(float x) {
  return half_value[float_half(x)];
}
static float root(float v) { return __builtin_sqrtf(v); }
static float exponential(float x) {
  if (x < -80)
    return 0;
  float scaled = x * 1.44269504089f;
  int n = (int)scaled;
  float r = (scaled - n) * 0.69314718056f;
  return as_float((unsigned)(127 + n) << 23) *
         (1 + r * (1 + r * (0.5f +
                            r * (1.f / 6 +
                                 r * (1.f / 24 + r * (1.f / 120 + r / 720))))));
}
__attribute__((always_inline, target("avx512f"))) static inline __m512
exp16_avx512(__m512 x) {
  __mmask16 mask_zero = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-80.0f), _CMP_LT_OQ);
  __m512 scaled = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504089f));
  __m512i n = _mm512_cvttps_epi32(scaled);
  __m512 r = _mm512_mul_ps(_mm512_sub_ps(scaled, _mm512_cvtepi32_ps(n)),
                           _mm512_set1_ps(0.69314718056f));
  __m512 pow2 = _mm512_castsi512_ps(
      _mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23));
  __m512 poly = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0f / 720.0f),
                                _mm512_set1_ps(1.0f / 120.0f));
  poly = _mm512_fmadd_ps(r, poly, _mm512_set1_ps(1.0f / 24.0f));
  poly = _mm512_fmadd_ps(r, poly, _mm512_set1_ps(1.0f / 6.0f));
  poly = _mm512_fmadd_ps(r, poly, _mm512_set1_ps(0.5f));
  poly = _mm512_fmadd_ps(r, poly, _mm512_set1_ps(1.0f));
  poly = _mm512_fmadd_ps(r, poly, _mm512_set1_ps(1.0f));
  __m512 res = _mm512_mul_ps(pow2, poly);
  return _mm512_mask_blend_ps(mask_zero, res, _mm512_setzero_ps());
}
__attribute__((always_inline, target("avx2"))) static inline __m256
exp8_avx2(__m256 x) {
#pragma clang fp contract(off)
  __m256 mask_zero = _mm256_cmp_ps(x, _mm256_set1_ps(-80.0f), _CMP_LT_OQ);
  __m256 scaled = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f));
  __m256i n = _mm256_cvttps_epi32(scaled);
  __m256 r = _mm256_mul_ps(_mm256_sub_ps(scaled, _mm256_cvtepi32_ps(n)),
                           _mm256_set1_ps(0.69314718056f));
  __m256 pow2 = _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23));
  __m256 poly = _mm256_add_ps(_mm256_set1_ps(1.0f / 120.0f),
                              _mm256_mul_ps(r, _mm256_set1_ps(1.0f / 720.0f)));
  poly = _mm256_add_ps(_mm256_set1_ps(1.0f / 24.0f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(1.0f / 6.0f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(r, poly));
  poly = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(r, poly));
  __m256 res = _mm256_mul_ps(pow2, poly);
  return _mm256_blendv_ps(res, _mm256_setzero_ps(), mask_zero);
}
static float gelu(float v) {
  float z = 1.5957691216f * v * (1 + .044715f * v * v);
  if (z < -16)
    return 0;
  if (z > 16)
    return v;
  return v / (1 + exponential(-z));
}
__attribute__((target("avx2"))) static void
gelu_mul_out_avx2(float *out, const float *gate, const float *other, unsigned n) {
  const __m256 c0 = _mm256_set1_ps(1.5957691216f);
  const __m256 c1 = _mm256_set1_ps(0.044715f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg16 = _mm256_set1_ps(-16.0f);
  const __m256 pos16 = _mm256_set1_ps(16.0f);
  const __m256 neg80 = _mm256_set1_ps(-80.0f);
  const __m256 pos80 = _mm256_set1_ps(80.0f);
  const __m256 log2e = _mm256_set1_ps(1.44269504089f);
  const __m256 ln2 = _mm256_set1_ps(0.69314718056f);
  const __m256 zero = _mm256_setzero_ps();
  const __m256i bias127 = _mm256_set1_epi32(127);
  unsigned j = 0;
  for (; j + 8 <= n; j += 8) {
    __m256 v = _mm256_loadu_ps(gate + j);
    __m256 v2 = _mm256_mul_ps(v, v);
    __m256 z = _mm256_mul_ps(_mm256_mul_ps(c0, v),
                             _mm256_add_ps(one, _mm256_mul_ps(c1, v2)));
    __m256 neg_z = _mm256_sub_ps(zero, z);
    neg_z = _mm256_max_ps(neg80, _mm256_min_ps(pos80, neg_z));
    __m256 scaled = _mm256_mul_ps(neg_z, log2e);
    __m256i ni = _mm256_cvttps_epi32(scaled);
    __m256 nf = _mm256_cvtepi32_ps(ni);
    __m256 r = _mm256_mul_ps(_mm256_sub_ps(scaled, nf), ln2);
    __m256 pow2 =
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, bias127), 23));
    __m256 poly = _mm256_add_ps(_mm256_set1_ps(1.0f / 120.0f),
                                _mm256_mul_ps(r, _mm256_set1_ps(1.0f / 720.0f)));
    poly = _mm256_add_ps(_mm256_set1_ps(1.0f / 24.0f), _mm256_mul_ps(r, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(1.0f / 6.0f), _mm256_mul_ps(r, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(r, poly));
    poly = _mm256_add_ps(one, _mm256_mul_ps(r, poly));
    poly = _mm256_add_ps(one, _mm256_mul_ps(r, poly));
    __m256 exp_neg_z = _mm256_mul_ps(pow2, poly);
    __m256 g = _mm256_div_ps(v, _mm256_add_ps(one, exp_neg_z));
    __m256 lt_neg16 = _mm256_cmp_ps(z, neg16, _CMP_LT_OQ);
    __m256 gt_pos16 = _mm256_cmp_ps(z, pos16, _CMP_GT_OQ);
    g = _mm256_blendv_ps(g, zero, lt_neg16);
    g = _mm256_blendv_ps(g, v, gt_pos16);
    __m256 u = _mm256_loadu_ps(other + j);
    _mm256_storeu_ps(out + j, _mm256_mul_ps(u, g));
  }
  for (; j < n; j++)
    out[j] = gelu(gate[j]) * other[j];
}
__attribute__((target("avx512f"))) static void
gelu_mul_out_avx512(float *out, const float *gate, const float *other,
                    unsigned n) {
#pragma clang fp contract(off)
  const __m512 c0 = _mm512_set1_ps(1.5957691216f);
  const __m512 c1 = _mm512_set1_ps(0.044715f);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 neg16 = _mm512_set1_ps(-16.0f);
  const __m512 pos16 = _mm512_set1_ps(16.0f);
  const __m512 neg80 = _mm512_set1_ps(-80.0f);
  const __m512 pos80 = _mm512_set1_ps(80.0f);
  const __m512 log2e = _mm512_set1_ps(1.44269504089f);
  const __m512 ln2 = _mm512_set1_ps(0.69314718056f);
  const __m512 zero = _mm512_setzero_ps();
  const __m512i bias127 = _mm512_set1_epi32(127);
  const __m512i signbit = _mm512_set1_epi32((int)0x80000000u);
  unsigned j = 0;
  for (; j + 16 <= n; j += 16) {
    __m512 v = _mm512_loadu_ps(gate + j);
    __m512 v2 = _mm512_mul_ps(v, v);
    __m512 z = _mm512_mul_ps(_mm512_mul_ps(c0, v),
                             _mm512_add_ps(one, _mm512_mul_ps(c1, v2)));
    __m512 neg_z = _mm512_castsi512_ps(
        _mm512_xor_epi32(_mm512_castps_si512(z), signbit));
    neg_z = _mm512_max_ps(neg80, _mm512_min_ps(pos80, neg_z));
    __m512 scaled = _mm512_mul_ps(neg_z, log2e);
    __m512i ni = _mm512_cvttps_epi32(scaled);
    __m512 nf = _mm512_cvtepi32_ps(ni);
    __m512 r = _mm512_mul_ps(_mm512_sub_ps(scaled, nf), ln2);
    __m512 pow2 = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(ni, bias127), 23));
    __m512 poly = _mm512_add_ps(_mm512_set1_ps(1.0f / 120.0f),
                                _mm512_mul_ps(r, _mm512_set1_ps(1.0f / 720.0f)));
    poly = _mm512_add_ps(_mm512_set1_ps(1.0f / 24.0f), _mm512_mul_ps(r, poly));
    poly = _mm512_add_ps(_mm512_set1_ps(1.0f / 6.0f), _mm512_mul_ps(r, poly));
    poly = _mm512_add_ps(_mm512_set1_ps(0.5f), _mm512_mul_ps(r, poly));
    poly = _mm512_add_ps(one, _mm512_mul_ps(r, poly));
    poly = _mm512_add_ps(one, _mm512_mul_ps(r, poly));
    __m512 exp_neg_z = _mm512_mul_ps(pow2, poly);
    __m512 g = _mm512_div_ps(v, _mm512_add_ps(one, exp_neg_z));
    __mmask16 lt_neg16 = _mm512_cmp_ps_mask(z, neg16, _CMP_LT_OQ);
    __mmask16 gt_pos16 = _mm512_cmp_ps_mask(z, pos16, _CMP_GT_OQ);
    g = _mm512_mask_mov_ps(g, lt_neg16, zero);
    g = _mm512_mask_mov_ps(g, gt_pos16, v);
    __m512 u = _mm512_loadu_ps(other + j);
    _mm512_storeu_ps(out + j, _mm512_mul_ps(u, g));
  }
  for (; j < n; j++)
    out[j] = gelu(gate[j]) * other[j];
}
static const float *vector(Tensor t) {
  return (const float *)(weights + t.offset);
}
static const uint8_t *row_address(Tensor t, unsigned row) {
  unsigned stride = t.type == 2   ? t.width / 32 * 18
                    : t.type == 8 ? t.width / 32 * 34
                                  : t.width * 2;
  return weights + t.offset + row * stride;
}
static void row_values(Tensor t, unsigned row, float *out) {
  const uint8_t *p = row_address(t, row);
  for (unsigned i = 0; i < t.width; i += 32) {
    float d = half_value[*(const uint16_t *)p];
    p += 2;
    if (t.type == 8) {
      for (unsigned j = 0; j < 32; j++)
        out[i + j] = d * (int8_t)p[j];
      p += 32;
    } else {
      for (unsigned j = 0; j < 16; j++) {
        out[i + j] = d * ((int)(p[j] & 15) - 8);
        out[i + 16 + j] = d * ((p[j] >> 4) - 8);
      }
      p += 16;
    }
  }
}
// GGML multiplies Q4_0 and Q8_0 rows by a Q8_0 activation block.
// Quantize the activation once, then reuse it for every output row.
static int8_t activation[12288] __attribute__((aligned(16)));
static float block_scale[12288 / 32], bf_input[hidden];
static int32_t block_q4_sum8[12288 / 32];
enum { apic_base = 0xffe00000u, trampoline_base = 0x7000u, max_workers = 4 };
extern unsigned char ap_trampoline_start[], ap_trampoline_end[];
extern unsigned char ap_trampoline_gdtr[], ap_trampoline_pdpt[];
extern unsigned char ap_trampoline_far[], ap_trampoline_far64[],
    ap_trampoline_worker[];
extern unsigned char ap_trampoline_stack[], ap_trampoline_index[];
extern unsigned char ap_trampoline_pm[], ap_trampoline_lm[];
static unsigned char ap_stacks[max_workers][131072] __attribute__((aligned(16)));
typedef enum {
  AP_WORK_NONE = 0,
  AP_WORK_MATVEC_ROWS,
  AP_WORK_MATVEC_BATCH_ROWS,
  AP_WORK_MATVEC_BATCH_PAIR,
  AP_WORK_GLOBAL_ATTN_HEADS,
  AP_WORK_GLOBAL_ATTN_BATCH_HEADS,
  AP_WORK_LOCAL_ATTN_BATCH_HEADS,
  AP_WORK_PREPARE_BATCH_BLOCKS,
  AP_WORK_GELU_MUL_BATCH,
  AP_WORK_Q_NORM_ROPE_BATCH,
  AP_WORK_FAULT_WEIGHTS,
} ApWorkKind;

typedef enum {
  AP_LIFECYCLE_STOPPED = 0,
  AP_LIFECYCLE_BOOTING,
  AP_LIFECYCLE_RUNNING,
  AP_LIFECYCLE_HALTING,
} ApLifecycle;

typedef struct {
  Tensor tensor;
  float (*output)[batch_stride];
  unsigned base;
  unsigned rows;
} ApBatchJob;

static volatile unsigned ap_ready, ap_epoch, ap_next, ap_done, ap_rows;
static volatile ApWorkKind ap_work = AP_WORK_NONE;
static volatile ApLifecycle ap_lifecycle = AP_LIFECYCLE_STOPPED;
static Tensor ap_tensor;
static float *ap_output;
static float (*ap_batch_output)[batch_stride];
static ApBatchJob ap_batch_jobs[3];
static unsigned ap_batch_job_count, ap_batch_total_rows;
static const float (*ap_batch_input)[batch_stride];
static unsigned ap_batch_count, ap_batch_width;
static int ap_store_unpacked;
static unsigned ap_ga_source, ap_ga_n, ap_ga_pos, ap_ga_count;
static volatile unsigned ap_ga_group;
static volatile int ap_la_staged;
static const float *ap_ga_queries;
static float *ap_ga_results;
static const float *ap_q_norm;
static unsigned ap_workers;
static int enable_avx2(void);
static void ap_worker(void);
static volatile unsigned apic_reg(unsigned offset) {
  return *(volatile unsigned *)(apic_base + offset);
}
static void apic_write(unsigned offset, unsigned value) {
  *(volatile unsigned *)(apic_base + offset) = value;
  (void)apic_reg(0x20);
}
static void wait_icr(void) {
  unsigned n = 10000000;
  while ((apic_reg(0x300) & (1u << 12)) && --n) __asm__ volatile("pause");
}
static void stop_aps(void) {
  if (__atomic_load_n(&ap_lifecycle, __ATOMIC_ACQUIRE) == AP_LIFECYCLE_STOPPED)
    return;
  __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_HALTING, __ATOMIC_RELEASE);
  ap_workers = 0;
}
static void start_aps(unsigned requested) {
  if (requested < 2 || requested > max_workers || !enable_avx2()) return;
  unsigned char *image = (unsigned char *)trampoline_base;
  unsigned size = (unsigned)(ap_trampoline_end - ap_trampoline_start);
  for (unsigned i = 0; i < size; i++) image[i] = ap_trampoline_start[i];
  *(unsigned *)(image + (ap_trampoline_gdtr - ap_trampoline_start) + 2) =
      trampoline_base + (unsigned)(ap_trampoline_gdtr - ap_trampoline_start) - 32;
  /* The CR3 source is the page-aligned PML4 root used by the BSP. */
  extern unsigned char pml4[];
  *(unsigned *)(image + (ap_trampoline_pdpt - ap_trampoline_start)) =
      (unsigned)(uintptr_t)pml4;
  *(unsigned *)(image + (ap_trampoline_far - ap_trampoline_start)) =
      trampoline_base + (unsigned)(ap_trampoline_pm - ap_trampoline_start);
  *(unsigned *)(image + (ap_trampoline_far64 - ap_trampoline_start)) =
      trampoline_base + (unsigned)(ap_trampoline_lm - ap_trampoline_start);
  *(unsigned *)(image + (ap_trampoline_worker - ap_trampoline_start)) =
      (unsigned)(uintptr_t)ap_worker;
  *(unsigned *)(image + (ap_trampoline_index - ap_trampoline_start)) = 0;
  *(unsigned *)(image + (ap_trampoline_stack - ap_trampoline_start)) =
      (unsigned)(uintptr_t)ap_stacks;
  __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_BOOTING, __ATOMIC_RELEASE);
  apic_write(0xf0, apic_reg(0xf0) | 0x100 | 0xff);
  apic_write(0x310, 0);
  apic_write(0x300, 0x000c4500);
  wait_icr();
  apic_write(0x300, 0x000c8500);
  wait_icr();
  for (unsigned attempt = 0; attempt < 2; attempt++) {
    apic_write(0x310, 0);
    apic_write(0x300, 0x000c0607);
    wait_icr();
    for (volatile unsigned d = 0; d < 1000000; d++) __asm__ volatile("pause");
  }
  unsigned spins = 100000000;
  while (ap_ready < requested - 1 && --spins) __asm__ volatile("pause");
  if (ap_ready == requested - 1) {
    ap_workers = ap_ready;
    __atomic_store_n(&ap_lifecycle, AP_LIFECYCLE_RUNNING, __ATOMIC_RELEASE);
  } else {
    stop_aps();
  }
  if (ap_workers) {
    print("SMP workers ready: ");
    number(ap_workers + 1);
    put('\n');
  } else {
    print("SMP unavailable; using one CPU\n");
  }
  if (use_avx512_vnni) print("ISA: avx512-vnni\n");
  else if (use_avx2 && use_f16c) print("ISA: avx2-f16c\n");
  else if (use_avx2) print("ISA: avx2\n");
  else print("ISA: ssse3\n");
}
static int enable_avx2(void) {
  unsigned a = 1, b, c, d;
  __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
  if ((c & ((1u << 26) | (1u << 28))) != ((1u << 26) | (1u << 28)))
    return 0;
  unsigned leaf1_c = c;
  a = 7;
  c = 0;
  __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
  if (!(b & (1u << 5)))
    return 0;
  int avx512f = (b & (1u << 16)) != 0;
  int avx512bw = (b & (1u << 30)) != 0;
  int avx512vl = (b & (1u << 31)) != 0;
  int avx512_vnni = (c & (1u << 11)) != 0;
  int f16c = (leaf1_c & (1u << 29)) != 0;
  uintptr_t cr4;
  __asm__ volatile("mov %%cr4,%0" : "=r"(cr4));
  cr4 |= (uintptr_t)1 << 18;
  __asm__ volatile("mov %0,%%cr4" ::"r"(cr4) : "memory");
  __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
  if (avx512f && avx512bw && avx512vl && avx512_vnni && f16c) {
    __asm__ volatile("xsetbv" ::"a"(a | 0xE7u), "d"(d), "c"(0) : "memory");
    use_avx512_vnni = 1;
  } else {
    __asm__ volatile("xsetbv" ::"a"(a | 7u), "d"(d), "c"(0) : "memory");
    use_avx512_vnni = 0;
  }
  use_fma = 0;
  use_f16c = f16c;
  return 1;
}

// Each native GGUF block holds 32 weights. AVX2 processes all 32 at once.
__attribute__((target("avx2"))) static inline float hsum_avx2(__m256 v) {
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}
__attribute__((target("avx2"))) static inline float
block_abs_max_avx2(const float *p) {
  __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(p)),
                             _mm256_andnot_ps(sign, _mm256_loadu_ps(p + 8)));
  __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(p + 16)),
                             _mm256_andnot_ps(sign, _mm256_loadu_ps(p + 24)));
  __m256 m = _mm256_max_ps(m01, m23);
  __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m),
                           _mm256_extractf128_ps(m, 1));
  m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4e));
  m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xb1));
  return _mm_cvtss_f32(m128);
}
__attribute__((target("avx2"))) static inline __m256
acc_quantized_block_avx2(__m256 total, __m256i w, __m256i x, float scale,
                         __m256i ones) {
  __m256i pairs =
      _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
  __m256 dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
  return _mm256_add_ps(total, _mm256_mul_ps(dots, _mm256_set1_ps(scale)));
}
__attribute__((target("avx2"))) static inline __m256i
decode_q4_u8_avx2(const uint8_t *p, __m256i nibble) {
  __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));
  __m256i halves = _mm256_inserti128_si256(_mm256_castsi128_si256(packed),
                                           _mm_srli_epi16(packed, 4), 1);
  return _mm256_and_si256(halves, nibble);
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
hsum2_lanes_epi32(__m256i d0, __m256i d1) {
  return _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1),
                          _mm256_unpackhi_epi32(d0, d1));
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
hsum4_combine_epi32(__m256i s01, __m256i s23) {
  return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23),
                          _mm256_unpackhi_epi64(s01, s23));
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
hsum4_lanes_epi32(__m256i d0, __m256i d1, __m256i d2, __m256i d3) {
  return hsum4_combine_epi32(hsum2_lanes_epi32(d0, d1),
                             hsum2_lanes_epi32(d2, d3));
}
__attribute__((always_inline, target("avx2"))) static inline __m128i
hsum4_epi32(__m256i d0, __m256i d1, __m256i d2, __m256i d3) {
  __m256i q = hsum4_lanes_epi32(d0, d1, d2, d3);
  return _mm_add_epi32(_mm256_castsi256_si128(q),
                       _mm256_extracti128_si256(q, 1));
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
hsum8_combine_epi32(__m256i q0123, __m256i q4567) {
  __m256i lo = _mm256_permute2x128_si256(q0123, q4567, 0x20);
  __m256i hi = _mm256_permute2x128_si256(q0123, q4567, 0x31);
  return _mm256_add_epi32(lo, hi);
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
hsum8_epi32(__m256i d0, __m256i d1, __m256i d2, __m256i d3, __m256i d4,
            __m256i d5, __m256i d6, __m256i d7) {
  return hsum8_combine_epi32(hsum4_lanes_epi32(d0, d1, d2, d3),
                             hsum4_lanes_epi32(d4, d5, d6, d7));
}
__attribute__((always_inline, target("avx2"))) static inline void
transpose8x8_epi32(__m256i r0, __m256i r1, __m256i r2, __m256i r3, __m256i r4,
                   __m256i r5, __m256i r6, __m256i r7, __m256i out[8]) {
  __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
  __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
  __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
  __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
  __m256i t4 = _mm256_unpacklo_epi32(r4, r5);
  __m256i t5 = _mm256_unpackhi_epi32(r4, r5);
  __m256i t6 = _mm256_unpacklo_epi32(r6, r7);
  __m256i t7 = _mm256_unpackhi_epi32(r6, r7);
  __m256i tt0 = _mm256_unpacklo_epi64(t0, t2);
  __m256i tt1 = _mm256_unpackhi_epi64(t0, t2);
  __m256i tt2 = _mm256_unpacklo_epi64(t1, t3);
  __m256i tt3 = _mm256_unpackhi_epi64(t1, t3);
  __m256i tt4 = _mm256_unpacklo_epi64(t4, t6);
  __m256i tt5 = _mm256_unpackhi_epi64(t4, t6);
  __m256i tt6 = _mm256_unpacklo_epi64(t5, t7);
  __m256i tt7 = _mm256_unpackhi_epi64(t5, t7);
  out[0] = _mm256_permute2x128_si256(tt0, tt4, 0x20);
  out[1] = _mm256_permute2x128_si256(tt1, tt5, 0x20);
  out[2] = _mm256_permute2x128_si256(tt2, tt6, 0x20);
  out[3] = _mm256_permute2x128_si256(tt3, tt7, 0x20);
  out[4] = _mm256_permute2x128_si256(tt0, tt4, 0x31);
  out[5] = _mm256_permute2x128_si256(tt1, tt5, 0x31);
  out[6] = _mm256_permute2x128_si256(tt2, tt6, 0x31);
  out[7] = _mm256_permute2x128_si256(tt3, tt7, 0x31);
}
__attribute__((always_inline, target("avx512f"))) static inline __m512i
load_q4_4rows_avx512(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                     const uint8_t *p3) {
  __m512i v =
      _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)(p0 + 2)));
  v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)(p1 + 2)), 1);
  v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)(p2 + 2)), 2);
  return _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)(p3 + 2)), 3);
}
__attribute__((always_inline, target("avx512f"))) static inline void
transpose4x4_lanes_epi32(__m512i a, __m512i b, __m512i c, __m512i d,
                         __m512i out[4]) {
  __m512i t0 = _mm512_unpacklo_epi32(a, b);
  __m512i t1 = _mm512_unpackhi_epi32(a, b);
  __m512i t2 = _mm512_unpacklo_epi32(c, d);
  __m512i t3 = _mm512_unpackhi_epi32(c, d);
  out[0] = _mm512_unpacklo_epi64(t0, t2);
  out[1] = _mm512_unpackhi_epi64(t0, t2);
  out[2] = _mm512_unpacklo_epi64(t1, t3);
  out[3] = _mm512_unpackhi_epi64(t1, t3);
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
dot4_q4_avx2(const uint8_t *p, __m256i nibble, __m256i x, __m256i ones) {
  return _mm256_madd_epi16(
      _mm256_maddubs_epi16(decode_q4_u8_avx2(p, nibble), x), ones);
}
__attribute__((always_inline, target("avx2"))) static inline __m256i
dot4_q8_avx2(const uint8_t *p, __m256i x, __m256i ones) {
  __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));
  return _mm256_madd_epi16(
      _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), ones);
}
#define LOAD_WD4_AVX2(p0, p1, p2, p3)                                          \
  _mm_set_ps(half_value[*(const uint16_t *)(p3)],                              \
             half_value[*(const uint16_t *)(p2)],                              \
             half_value[*(const uint16_t *)(p1)],                              \
             half_value[*(const uint16_t *)(p0)])
#define LOAD_WD4_F16C(p0, p1, p2, p3)                                          \
  _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, *(const uint16_t *)(p3),              \
                             *(const uint16_t *)(p2), *(const uint16_t *)(p1), \
                             *(const uint16_t *)(p0)))
#define DEFINE_QUANTIZED_ROWS4(NAME, TARGET_ATTR, LOAD_WD4)                    \
  __attribute__((target(TARGET_ATTR))) static void NAME(                       \
      Tensor t, unsigned r, float *out) {                                      \
    const __m256i ones = _mm256_set1_epi16(1);                                 \
    __m128 acc = _mm_setzero_ps();                                             \
    if (t.type == 2) {                                                         \
      const __m256i nibble = _mm256_set1_epi8(15);                             \
      unsigned stride = (t.width / 32) * 18;                                   \
      const uint8_t *p0 = row_address(t, r);                                   \
      const uint8_t *p1 = p0 + stride;                                         \
      const uint8_t *p2 = p1 + stride;                                         \
      const uint8_t *p3 = p2 + stride;                                         \
      for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {               \
        float sc = block_scale[bi];                                            \
        __m128i sum8 = _mm_set1_epi32(block_q4_sum8[bi]);                      \
        __m256i x = _mm256_loadu_si256((const __m256i *)(activation + i));     \
        __m256i d0 = dot4_q4_avx2(p0, nibble, x, ones);                        \
        __m256i d1 = dot4_q4_avx2(p1, nibble, x, ones);                        \
        __m256i d2 = dot4_q4_avx2(p2, nibble, x, ones);                        \
        __m256i d3 = dot4_q4_avx2(p3, nibble, x, ones);                        \
        __m128i dots = _mm_sub_epi32(hsum4_epi32(d0, d1, d2, d3), sum8);       \
        __m128 scale = _mm_mul_ps(LOAD_WD4(p0, p1, p2, p3), _mm_set1_ps(sc));  \
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(dots), scale));       \
        p0 += 18;                                                              \
        p1 += 18;                                                              \
        p2 += 18;                                                              \
        p3 += 18;                                                              \
      }                                                                        \
    } else {                                                                   \
      unsigned stride = (t.width / 32) * 34;                                   \
      const uint8_t *p0 = row_address(t, r);                                   \
      const uint8_t *p1 = p0 + stride;                                         \
      const uint8_t *p2 = p1 + stride;                                         \
      const uint8_t *p3 = p2 + stride;                                         \
      for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {               \
        float sc = block_scale[bi];                                            \
        __m256i x = _mm256_loadu_si256((const __m256i *)(activation + i));     \
        __m256i d0 = dot4_q8_avx2(p0, x, ones);                                \
        __m256i d1 = dot4_q8_avx2(p1, x, ones);                                \
        __m256i d2 = dot4_q8_avx2(p2, x, ones);                                \
        __m256i d3 = dot4_q8_avx2(p3, x, ones);                                \
        __m128i dots = hsum4_epi32(d0, d1, d2, d3);                            \
        __m128 scale = _mm_mul_ps(LOAD_WD4(p0, p1, p2, p3), _mm_set1_ps(sc));  \
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(dots), scale));       \
        p0 += 34;                                                              \
        p1 += 34;                                                              \
        p2 += 34;                                                              \
        p3 += 34;                                                              \
      }                                                                        \
    }                                                                          \
    _mm_storeu_ps(out + r, acc);                                               \
  }
DEFINE_QUANTIZED_ROWS4(quantized_rows4_avx2, "avx2", LOAD_WD4_AVX2)
DEFINE_QUANTIZED_ROWS4(quantized_rows4_avx2_f16c, "avx2,f16c", LOAD_WD4_F16C)
#undef DEFINE_QUANTIZED_ROWS4
#undef LOAD_WD4_F16C
#undef LOAD_WD4_AVX2
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static void
quantized_rows16_avx512_vnni(Tensor t, unsigned r, float *out) {
  const __m512i nibble512 = _mm512_set1_epi8(15);
  size_t st = (size_t)(t.width / 32) * 18;
  size_t st2 = st * 2;
  size_t st3 = st * 3;
  const uint8_t *q0 = row_address(t, r);
  const uint8_t *q1 = q0 + st * 4;
  const uint8_t *q2 = q0 + st * 8;
  const uint8_t *q3 = q2 + st * 4;
  __m512 acc = _mm512_setzero_ps();
  for (unsigned i = 0, bi = 0; i < t.width;
       i += 32, bi++, q0 += 18, q1 += 18, q2 += 18, q3 += 18) {
    __builtin_prefetch(q0 + 18 * 4, 0, 1);
    __builtin_prefetch(q1 + 18 * 4, 0, 1);
    __builtin_prefetch(q2 + 18 * 4, 0, 1);
    __builtin_prefetch(q3 + 18 * 4, 0, 1);
    const uint8_t *r0 = q0;
    const uint8_t *r1 = q0 + st;
    const uint8_t *r2 = q0 + st2;
    const uint8_t *r3 = q0 + st3;
    const uint8_t *r4 = q1;
    const uint8_t *r5 = q1 + st;
    const uint8_t *r6 = q1 + st2;
    const uint8_t *r7 = q1 + st3;
    const uint8_t *r8 = q2;
    const uint8_t *r9 = q2 + st;
    const uint8_t *r10 = q2 + st2;
    const uint8_t *r11 = q2 + st3;
    const uint8_t *r12 = q3;
    const uint8_t *r13 = q3 + st;
    const uint8_t *r14 = q3 + st2;
    const uint8_t *r15 = q3 + st3;
    __m512i raw0 = load_q4_4rows_avx512(r0, r4, r8, r12);
    __m512i raw1 = load_q4_4rows_avx512(r1, r5, r9, r13);
    __m512i raw2 = load_q4_4rows_avx512(r2, r6, r10, r14);
    __m512i raw3 = load_q4_4rows_avx512(r3, r7, r11, r15);
    __m512i Z[8];
    transpose4x4_lanes_epi32(_mm512_and_si512(raw0, nibble512),
                             _mm512_and_si512(raw1, nibble512),
                             _mm512_and_si512(raw2, nibble512),
                             _mm512_and_si512(raw3, nibble512), &Z[0]);
    transpose4x4_lanes_epi32(
        _mm512_and_si512(_mm512_srli_epi16(raw0, 4), nibble512),
        _mm512_and_si512(_mm512_srli_epi16(raw1, 4), nibble512),
        _mm512_and_si512(_mm512_srli_epi16(raw2, 4), nibble512),
        _mm512_and_si512(_mm512_srli_epi16(raw3, 4), nibble512), &Z[4]);
    __m128i hl = _mm_set_epi16(
        *(const uint16_t *)r7, *(const uint16_t *)r6, *(const uint16_t *)r5,
        *(const uint16_t *)r4, *(const uint16_t *)r3, *(const uint16_t *)r2,
        *(const uint16_t *)r1, *(const uint16_t *)r0);
    __m128i hh = _mm_set_epi16(
        *(const uint16_t *)r15, *(const uint16_t *)r14,
        *(const uint16_t *)r13, *(const uint16_t *)r12,
        *(const uint16_t *)r11, *(const uint16_t *)r10,
        *(const uint16_t *)r9, *(const uint16_t *)r8);
    __m256i h16 = _mm256_inserti128_si256(_mm256_castsi128_si256(hl), hh, 1);
    __m512 wd16 = _mm512_cvtph_ps(h16);
    __m512i d0 = _mm512_set1_epi32(-block_q4_sum8[bi]);
    __m512i d1 = _mm512_setzero_si512();
    __m512i d2 = _mm512_setzero_si512();
    __m512i d3 = _mm512_setzero_si512();
    const int32_t *act = (const int32_t *)(activation + i);
    d0 = _mm512_dpbusd_epi32(d0, Z[0], _mm512_set1_epi32(act[0]));
    d1 = _mm512_dpbusd_epi32(d1, Z[1], _mm512_set1_epi32(act[1]));
    d2 = _mm512_dpbusd_epi32(d2, Z[2], _mm512_set1_epi32(act[2]));
    d3 = _mm512_dpbusd_epi32(d3, Z[3], _mm512_set1_epi32(act[3]));
    d0 = _mm512_dpbusd_epi32(d0, Z[4], _mm512_set1_epi32(act[4]));
    d1 = _mm512_dpbusd_epi32(d1, Z[5], _mm512_set1_epi32(act[5]));
    d2 = _mm512_dpbusd_epi32(d2, Z[6], _mm512_set1_epi32(act[6]));
    d3 = _mm512_dpbusd_epi32(d3, Z[7], _mm512_set1_epi32(act[7]));
    __m512i d =
        _mm512_add_epi32(_mm512_add_epi32(d0, d1), _mm512_add_epi32(d2, d3));
    __m512 sc = _mm512_mul_ps(wd16, _mm512_set1_ps(block_scale[bi]));
    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), sc, acc);
  }
  _mm512_storeu_ps(out + r, acc);
}
__attribute__((target("avx2"))) static float quantized_row_avx2(Tensor t,
                                                                unsigned row) {
  const uint8_t *p = row_address(t, row);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256 total = _mm256_setzero_ps();
  for (unsigned i = 0; i < t.width; i += 32) {
    float scale = half_value[*(const uint16_t *)p] * block_scale[i / 32];
    __m256i w;
    if (t.type == 2) {
      __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));
      __m256i halves = _mm256_inserti128_si256(_mm256_castsi128_si256(packed),
                                               _mm_srli_epi16(packed, 4), 1);
      w = _mm256_sub_epi8(_mm256_and_si256(halves, _mm256_set1_epi8(15)),
                          _mm256_set1_epi8(8));
      p += 18;
    } else {
      w = _mm256_loadu_si256((const __m256i *)(p + 2));
      p += 34;
    }
    __m256i x = _mm256_loadu_si256((const __m256i *)(activation + i));
    __m256i pairs =
        _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
    __m256 dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
    total = _mm256_add_ps(total, _mm256_mul_ps(dots, _mm256_set1_ps(scale)));
  }
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total),
                          _mm256_extractf128_ps(total, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}
__attribute__((target("avx2,fma"))) static float
quantized_row_avx2_fma(Tensor t, unsigned row) {
  const uint8_t *p = row_address(t, row);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256 total = _mm256_setzero_ps();
  for (unsigned i = 0; i < t.width; i += 32) {
    float scale = half_value[*(const uint16_t *)p] * block_scale[i / 32];
    __m256i w;
    if (t.type == 2) {
      __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));
      __m256i halves = _mm256_inserti128_si256(_mm256_castsi128_si256(packed),
                                               _mm_srli_epi16(packed, 4), 1);
      w = _mm256_sub_epi8(_mm256_and_si256(halves, _mm256_set1_epi8(15)),
                          _mm256_set1_epi8(8));
      p += 18;
    } else {
      w = _mm256_loadu_si256((const __m256i *)(p + 2));
      p += 34;
    }
    __m256i x = _mm256_loadu_si256((const __m256i *)(activation + i));
    __m256i pairs =
        _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
    __m256 dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
    total = _mm256_fmadd_ps(dots, _mm256_set1_ps(scale), total);
  }
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total),
                          _mm256_extractf128_ps(total, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}
static float row_dot(Tensor t, unsigned row) {
  const uint8_t *p = row_address(t, row);
  float sum = 0;
  if (t.type == 30) {
    for (unsigned i = 0; i < t.width; i++)
      sum += bf_input[i] * as_float((unsigned)((const uint16_t *)p)[i] << 16);
    return sum;
  }
  if (use_fma)
    return quantized_row_avx2_fma(t, row);
  if (use_avx2)
    return quantized_row_avx2(t, row);
  __m128 total = _mm_setzero_ps();
  for (unsigned i = 0; i < t.width; i += 32) {
    float scale = half_value[*(const uint16_t *)p] * block_scale[i / 32];
    p += 2;
    __m128i lo = _mm_loadu_si128((const __m128i *)p), hi;
    if (t.type == 2) {
      const __m128i nibble = _mm_set1_epi8(15), bias = _mm_set1_epi8(8);
      hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(lo, 4), nibble), bias);
      lo = _mm_sub_epi8(_mm_and_si128(lo, nibble), bias);
      p += 16;
    } else {
      hi = _mm_loadu_si128((const __m128i *)(p + 16));
      p += 32;
    }
    // maddubs takes unsigned weights and signed activations. Move the
    // weight sign onto the activation, preserving the exact integer dot.
    __m128i a = _mm_load_si128((const __m128i *)(activation + i));
    __m128i b = _mm_load_si128((const __m128i *)(activation + i + 16));
    a = _mm_maddubs_epi16(_mm_abs_epi8(lo), _mm_sign_epi8(a, lo));
    b = _mm_maddubs_epi16(_mm_abs_epi8(hi), _mm_sign_epi8(b, hi));
    const __m128i ones = _mm_set1_epi16(1);
    __m128i dots =
        _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(b, ones));
    total = _mm_add_ps(total,
                       _mm_mul_ps(_mm_cvtepi32_ps(dots), _mm_set1_ps(scale)));
  }
  total = _mm_hadd_ps(total, total);
  return _mm_cvtss_f32(_mm_hadd_ps(total, total));
}
static void process_rows(void);
static void process_batch_rows(void);
static void process_batch_pair_rows(void);
static void process_global_attention_heads(void);
static void process_global_attention_batch_heads(void);
static void process_local_attention_batch_heads(void);
static void process_prepare_batch_blocks(void);
static void process_gelu_mul_batch(void);
static void process_q_norm_rope_batch(void);
static void process_fault_weights(void) {
  for (;;) {
    unsigned i = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (i >= layers)
      break;
    const Layer *l = layer + i;
    fault_matrix(l->attn_q);
    fault_matrix(l->attn_k);
    fault_matrix(l->attn_v);
    fault_matrix(l->attn_output);
    fault_matrix(l->ffn_up);
    fault_matrix(l->ffn_gate);
    fault_matrix(l->ffn_down);
    fault_matrix(l->inp_gate);
    fault_matrix(l->proj);
  }
}
static void run_ap_work(ApWorkKind kind, void (*fn)(void)) {
  ap_work = kind;
  __atomic_store_n(&ap_next, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&ap_done, 0, __ATOMIC_RELAXED);
  __atomic_add_fetch(&ap_epoch, 1, __ATOMIC_RELEASE);
  fn();
  unsigned done = 0;
  while ((done = __atomic_load_n(&ap_done, __ATOMIC_ACQUIRE)) < ap_workers)
    __asm__ volatile("pause");
  ap_work = AP_WORK_NONE;
}
static void fault_dense_weights(void) {
  fault_matrix(embeddings);
  fault_matrix(per_projection);
  if (ap_workers) {
    run_ap_work(AP_WORK_FAULT_WEIGHTS, process_fault_weights);
  } else {
    ap_next = 0;
    process_fault_weights();
  }
}
static void matvec_rows(Tensor t, float *out, unsigned first, unsigned end) {
  unsigned r = first;
  if (use_avx2 && t.type != 30) {
    if (use_avx512_vnni && t.type == 2) {
      for (; r + 16 <= end; r += 16)
        quantized_rows16_avx512_vnni(t, r, out);
    }
    if (use_f16c) {
      for (; r + 4 <= end; r += 4)
        quantized_rows4_avx2_f16c(t, r, out);
    } else {
      for (; r + 4 <= end; r += 4)
        quantized_rows4_avx2(t, r, out);
    }
  }
  for (; r < end; r++) out[r] = row_dot(t, r);
}
static void process_rows(void) {
  for (;;) {
    unsigned first = __atomic_fetch_add(&ap_next, 32, __ATOMIC_RELAXED);
    if (first >= ap_rows) break;
    unsigned end = first + 32;
    if (end > ap_rows) end = ap_rows;
    matvec_rows(ap_tensor, ap_output, first, end);
  }
}
static void ap_worker(void) {
  if (use_avx2 && !enable_avx2())
    for (;;) __asm__ volatile("cli; hlt");
  unsigned seen = 0;
  __atomic_fetch_add(&ap_ready, 1, __ATOMIC_RELEASE);
  for (;;) {
    unsigned epoch;
    do {
      if (__atomic_load_n(&ap_lifecycle, __ATOMIC_ACQUIRE) ==
          AP_LIFECYCLE_HALTING)
        goto halted;
      epoch = __atomic_load_n(&ap_epoch, __ATOMIC_ACQUIRE);
      __asm__ volatile("pause");
    } while (epoch == seen);
    seen = epoch;
    switch ((ApWorkKind)ap_work) {
    case AP_WORK_MATVEC_ROWS:
      process_rows();
      break;
    case AP_WORK_MATVEC_BATCH_ROWS:
      process_batch_rows();
      break;
    case AP_WORK_MATVEC_BATCH_PAIR:
      process_batch_pair_rows();
      break;
    case AP_WORK_GLOBAL_ATTN_HEADS:
      process_global_attention_heads();
      break;
    case AP_WORK_GLOBAL_ATTN_BATCH_HEADS:
      process_global_attention_batch_heads();
      break;
    case AP_WORK_LOCAL_ATTN_BATCH_HEADS:
      process_local_attention_batch_heads();
      break;
    case AP_WORK_PREPARE_BATCH_BLOCKS:
      process_prepare_batch_blocks();
      break;
    case AP_WORK_GELU_MUL_BATCH:
      process_gelu_mul_batch();
      break;
    case AP_WORK_Q_NORM_ROPE_BATCH:
      process_q_norm_rope_batch();
      break;
    case AP_WORK_FAULT_WEIGHTS:
      process_fault_weights();
      break;
    case AP_WORK_NONE:
    default:
      break;
    }
    __atomic_fetch_add(&ap_done, 1, __ATOMIC_RELEASE);
  }
halted:
  for (;;) __asm__ volatile("cli; hlt");
}
static void parallel_rows(Tensor t, float *out) {
  if (!ap_workers || t.rows < 128) {
    matvec_rows(t, out, 0, t.rows);
    return;
  }
  ap_tensor = t;
  ap_output = out;
  ap_rows = t.rows;
  run_ap_work(AP_WORK_MATVEC_ROWS, process_rows);
}
static void prepare_input(Tensor t, const float *x) {
  if (t.type == 30) {
    for (unsigned j = 0; j < t.width; j++) {
      union {
        float f;
        uint32_t u;
      } v = {.f = x[j]};
      bf_input[j] = as_float((v.u + 0x7fff + ((v.u >> 16) & 1)) & 0xffff0000);
    }
    return;
  }
  for (unsigned i = 0; i < t.width; i += 32) {
    float max = 0;
    if (use_avx2) {
      max = block_abs_max_avx2(x + i);
    } else {
      for (unsigned j = 0; j < 32; j++) {
        float a = __builtin_fabsf(x[i + j]);
        if (a > max)
          max = a;
      }
    }
    unsigned bi = i / 32;
    float sc = half_round(max / 127);
    block_scale[bi] = sc;
    float inv = max ? 127 / max : 0;
    int sum_a = 0;
    for (unsigned j = 0; j < 32; j++) {
      int rounded;
      __asm__("cvtss2si %1,%0" : "=r"(rounded) : "x"(x[i + j] * inv));
      activation[i + j] = (int8_t)rounded;
      sum_a += rounded;
    }
    block_q4_sum8[bi] = 8 * sum_a;
  }
}
static void matvec_prepared(Tensor t, float *out) {
  parallel_rows(t, out);
}
static void matvec(Tensor t, const float *input, float *out) {
  prepare_input(t, input);
  matvec_prepared(t, out);
}
__attribute__((target("avx2"))) static void
prepare_batch_blocks_avx2(unsigned width, const float (*input)[batch_stride],
                          unsigned count, unsigned bi_first, unsigned bi_end,
                          int store_unpacked) {
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  unsigned nblocks = width / 32;
  if (bi_end > nblocks)
    bi_end = nblocks;
  for (unsigned b = 0; b < count; b++) {
    const float *in = input[b];
    for (unsigned bi = bi_first; bi < bi_end; bi++) {
      unsigned i = bi * 32;
      float max = block_abs_max_avx2(in + i);
      float sc = half_round(max / 127);
      if (store_unpacked)
        batch_block_scale[b][bi] = sc;
      batch_scale_packed[bi][b] = sc;
      float inv = max ? 127 / max : 0;
      __m256 vinv = _mm256_set1_ps(inv);
      __m256i q0 =
          _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(in + i), vinv));
      __m256i q1 =
          _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(in + i + 8), vinv));
      __m256i q2 =
          _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(in + i + 16), vinv));
      __m256i q3 =
          _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(in + i + 24), vinv));
      __m256i s = _mm256_add_epi32(_mm256_add_epi32(q0, q1),
                                   _mm256_add_epi32(q2, q3));
      __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s),
                                   _mm256_extracti128_si256(s, 1));
      s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4e));
      s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xb1));
      batch_q4_sum8[bi][b] = -8 * _mm_cvtsi128_si32(s128);
      __m256i p01 = _mm256_packs_epi32(q0, q1);
      __m256i p23 = _mm256_packs_epi32(q2, q3);
      __m256i packed =
          _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
      _mm256_store_si256((__m256i *)batch_act_packed[bi][b], packed);
      if (store_unpacked)
        _mm256_store_si256((__m256i *)(batch_activation[b] + i), packed);
    }
  }
}
__attribute__((target("avx512f,avx512bw,avx512vl"))) static void
prepare_batch_blocks_avx512(unsigned width, const float (*input)[batch_stride],
                            unsigned count, unsigned bi_first, unsigned bi_end,
                            int store_unpacked) {
#pragma clang fp contract(off)
  unsigned nblocks = width / 32;
  if (bi_end > nblocks)
    bi_end = nblocks;
  for (unsigned b = 0; b < count; b++) {
    const float *in = input[b];
    for (unsigned bi = bi_first; bi < bi_end; bi++) {
      unsigned i = bi * 32;
      __m512 v0 = _mm512_loadu_ps(in + i);
      __m512 v1 = _mm512_loadu_ps(in + i + 16);
      float max = _mm512_reduce_max_ps(
          _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
      float sc = half_round(max / 127);
      if (store_unpacked)
        batch_block_scale[b][bi] = sc;
      batch_scale_packed[bi][b] = sc;
      float inv = max ? 127 / max : 0;
      __m512 vinv = _mm512_set1_ps(inv);
      __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv));
      __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv));
      int32_t sum_a = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
      batch_q4_sum8[bi][b] = -8 * sum_a;
      __m128i p0 = _mm512_cvtepi32_epi8(q0);
      __m128i p1 = _mm512_cvtepi32_epi8(q1);
      _mm_store_si128((__m128i *)batch_act_packed[bi][b], p0);
      _mm_store_si128((__m128i *)(batch_act_packed[bi][b] + 16), p1);
      if (store_unpacked) {
        _mm_store_si128((__m128i *)(batch_activation[b] + i), p0);
        _mm_store_si128((__m128i *)(batch_activation[b] + i + 16), p1);
      }
    }
  }
}
static void prepare_batch_blocks(unsigned width,
                                 const float (*input)[batch_stride],
                                 unsigned count, unsigned bi_first,
                                 unsigned bi_end, int store_unpacked) {
  if (use_avx512_vnni)
    prepare_batch_blocks_avx512(width, input, count, bi_first, bi_end,
                                store_unpacked);
  else
    prepare_batch_blocks_avx2(width, input, count, bi_first, bi_end,
                              store_unpacked);
}
static void process_prepare_batch_blocks(void) {
  unsigned nblocks = ap_batch_width / 32;
  for (;;) {
    unsigned bi_first = __atomic_fetch_add(&ap_next, 16, __ATOMIC_RELAXED);
    if (bi_first >= nblocks)
      break;
    unsigned bi_end = bi_first + 16;
    if (bi_end > nblocks)
      bi_end = nblocks;
    prepare_batch_blocks(ap_batch_width, ap_batch_input, ap_batch_count,
                         bi_first, bi_end, ap_store_unpacked);
  }
}
static void prepare_batch_input(Tensor t,
                                const float input[prefill_batch][batch_stride],
                                unsigned count) {
  uint64_t t0 = rdtsc_now();
  if (use_avx2) {
    int store_unpacked =
        (count != 64 && count != 32 && count != 16 && count != 8) || use_fma;
    if (ap_workers && count >= 8 && t.width >= 1024) {
      ap_batch_input = input;
      ap_batch_width = t.width;
      ap_batch_count = count;
      ap_store_unpacked = store_unpacked;
      run_ap_work(AP_WORK_PREPARE_BATCH_BLOCKS, process_prepare_batch_blocks);
    } else {
      prepare_batch_blocks(t.width, input, count, 0, t.width / 32,
                           store_unpacked);
    }
    prof_prep += rdtsc_now() - t0;
    return;
  }
  for (unsigned b = 0; b < count; b++) {
    for (unsigned i = 0; i < t.width; i += 32) {
      float max = 0;
      for (unsigned j = 0; j < 32; j++) {
        float a = __builtin_fabsf(input[b][i + j]);
        if (a > max)
          max = a;
      }
      unsigned bi = i / 32;
      float sc = half_round(max / 127);
      batch_block_scale[b][bi] = sc;
      batch_scale_packed[bi][b] = sc;
      float inv = max ? 127 / max : 0;
      int sum_a = 0;
      for (unsigned j = 0; j < 32; j++) {
        int rounded;
        __asm__("cvtss2si %1,%0" : "=r"(rounded)
                                   : "x"(input[b][i + j] * inv));
        batch_activation[b][i + j] = (int8_t)rounded;
        batch_act_packed[bi][b][j] = (int8_t)rounded;
        sum_a += rounded;
      }
      batch_q4_sum8[bi][b] = -8 * sum_a;
    }
  }
  prof_prep += rdtsc_now() - t0;
}

#define LOAD_WD_SCALAR_AVX2(pk) (half_value[*(const uint16_t *)(pk)])
#define LOAD_WD_VEC_AVX2(pk) (_mm256_set1_ps(LOAD_WD_SCALAR_AVX2(pk)))
#define LOAD_WD8_VEC_AVX2(p0, p1, p2, p3, p4, p5, p6, p7)                      \
  _mm256_set_ps(half_value[*(const uint16_t *)(p7)],                           \
                half_value[*(const uint16_t *)(p6)],                           \
                half_value[*(const uint16_t *)(p5)],                           \
                half_value[*(const uint16_t *)(p4)],                           \
                half_value[*(const uint16_t *)(p3)],                           \
                half_value[*(const uint16_t *)(p2)],                           \
                half_value[*(const uint16_t *)(p1)],                           \
                half_value[*(const uint16_t *)(p0)])
#define LOAD_WD_SCALAR_F16C(pk)                                                \
  (_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*(const uint16_t *)(pk)))))
#define LOAD_WD_VEC_F16C(pk)                                                   \
  (_mm256_broadcastss_ps(                                                      \
      _mm_cvtph_ps(_mm_cvtsi32_si128(*(const uint16_t *)(pk)))))
#define LOAD_WD8_VEC_F16C(p0, p1, p2, p3, p4, p5, p6, p7)                      \
  _mm256_cvtph_ps(_mm_set_epi16(                                               \
      *(const uint16_t *)(p7), *(const uint16_t *)(p6),                        \
      *(const uint16_t *)(p5), *(const uint16_t *)(p4),                        \
      *(const uint16_t *)(p3), *(const uint16_t *)(p2),                        \
      *(const uint16_t *)(p1), *(const uint16_t *)(p0)))
#define DOT_Q4_8_V(u, act)                                                     \
  _mm256_madd_epi16(_mm256_maddubs_epi16((u), (act)), ones)
#define DOT_Q4_8(u, bi, k)                                                     \
  DOT_Q4_8_V((u), _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][k]))
__attribute__((always_inline, target("avx2"))) static inline __m256i
dot8_q4_avx2(__m256i u, unsigned bi, unsigned base, __m256i ones) {
  __m256i s01 = hsum2_lanes_epi32(DOT_Q4_8(u, bi, base + 0),
                                  DOT_Q4_8(u, bi, base + 1));
  __m256i s23 = hsum2_lanes_epi32(DOT_Q4_8(u, bi, base + 2),
                                  DOT_Q4_8(u, bi, base + 3));
  __m256i q0123 = hsum4_combine_epi32(s01, s23);
  __m256i s45 = hsum2_lanes_epi32(DOT_Q4_8(u, bi, base + 4),
                                  DOT_Q4_8(u, bi, base + 5));
  __m256i s67 = hsum2_lanes_epi32(DOT_Q4_8(u, bi, base + 6),
                                  DOT_Q4_8(u, bi, base + 7));
  __m256i q4567 = hsum4_combine_epi32(s45, s67);
  return hsum8_combine_epi32(q0123, q4567);
}
#define ROW2_Q4_8(p0, p1, acc0, acc1, bi, scales, sum8, LOAD_WD_VEC)           \
  do {                                                                         \
    __m256i u0 = decode_q4_u8_avx2((p0), nibble);                              \
    __m256i u1 = decode_q4_u8_avx2((p1), nibble);                              \
    __m256i a0 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][0]);\
    __m256i a1 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][1]);\
    __m256i s0_01 = hsum2_lanes_epi32(DOT_Q4_8_V(u0, a0), DOT_Q4_8_V(u0, a1)); \
    __m256i s1_01 = hsum2_lanes_epi32(DOT_Q4_8_V(u1, a0), DOT_Q4_8_V(u1, a1)); \
    __m256i a2 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][2]);\
    __m256i a3 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][3]);\
    __m256i s0_23 = hsum2_lanes_epi32(DOT_Q4_8_V(u0, a2), DOT_Q4_8_V(u0, a3)); \
    __m256i s1_23 = hsum2_lanes_epi32(DOT_Q4_8_V(u1, a2), DOT_Q4_8_V(u1, a3)); \
    __m256i q0_0123 = hsum4_combine_epi32(s0_01, s0_23);                       \
    __m256i q1_0123 = hsum4_combine_epi32(s1_01, s1_23);                       \
    __m256i a4 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][4]);\
    __m256i a5 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][5]);\
    __m256i s0_45 = hsum2_lanes_epi32(DOT_Q4_8_V(u0, a4), DOT_Q4_8_V(u0, a5)); \
    __m256i s1_45 = hsum2_lanes_epi32(DOT_Q4_8_V(u1, a4), DOT_Q4_8_V(u1, a5)); \
    __m256i a6 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][6]);\
    __m256i a7 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][7]);\
    __m256i s0_67 = hsum2_lanes_epi32(DOT_Q4_8_V(u0, a6), DOT_Q4_8_V(u0, a7)); \
    __m256i s1_67 = hsum2_lanes_epi32(DOT_Q4_8_V(u1, a6), DOT_Q4_8_V(u1, a7)); \
    __m256i q0_4567 = hsum4_combine_epi32(s0_45, s0_67);                       \
    __m256i q1_4567 = hsum4_combine_epi32(s1_45, s1_67);                       \
    __m256i dots0 =                                                            \
        _mm256_add_epi32(hsum8_combine_epi32(q0_0123, q0_4567), (sum8));       \
    __m256i dots1 =                                                            \
        _mm256_add_epi32(hsum8_combine_epi32(q1_0123, q1_4567), (sum8));       \
    (acc0) = _mm256_add_ps(                                                    \
        (acc0), _mm256_mul_ps(_mm256_cvtepi32_ps(dots0),                       \
                              _mm256_mul_ps(LOAD_WD_VEC(p0), (scales))));      \
    (acc1) = _mm256_add_ps(                                                    \
        (acc1), _mm256_mul_ps(_mm256_cvtepi32_ps(dots1),                       \
                              _mm256_mul_ps(LOAD_WD_VEC(p1), (scales))));      \
  } while (0)
#define ROW_Q4_8(pk, acck, bi, scales, sum8, LOAD_WD_VEC)                      \
  do {                                                                         \
    __m256i u = decode_q4_u8_avx2((pk), nibble);                               \
    __m256i dots = _mm256_add_epi32(                                           \
        hsum8_epi32(DOT_Q4_8(u, bi, 0), DOT_Q4_8(u, bi, 1),                    \
                    DOT_Q4_8(u, bi, 2), DOT_Q4_8(u, bi, 3),                    \
                    DOT_Q4_8(u, bi, 4), DOT_Q4_8(u, bi, 5),                    \
                    DOT_Q4_8(u, bi, 6), DOT_Q4_8(u, bi, 7)),                   \
        (sum8));                                                               \
    (acck) = _mm256_add_ps(                                                    \
        (acck), _mm256_mul_ps(_mm256_cvtepi32_ps(dots),                        \
                              _mm256_mul_ps(LOAD_WD_VEC(pk), (scales))));      \
  } while (0)
#define DOT_Q8_8_V(abs_w, w, act)                                              \
  _mm256_madd_epi16(                                                           \
      _mm256_maddubs_epi16((abs_w), _mm256_sign_epi8((act), (w))), ones)
#define DOT_Q8_8(abs_w, w, bi, k)                                              \
  DOT_Q8_8_V((abs_w), (w),                                                     \
             _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][k]))
__attribute__((always_inline, target("avx2"))) static inline __m256i
dot8_q8_avx2(__m256i abs_w, __m256i w, unsigned bi, unsigned base,
             __m256i ones) {
  __m256i s01 = hsum2_lanes_epi32(DOT_Q8_8(abs_w, w, bi, base + 0),
                                  DOT_Q8_8(abs_w, w, bi, base + 1));
  __m256i s23 = hsum2_lanes_epi32(DOT_Q8_8(abs_w, w, bi, base + 2),
                                  DOT_Q8_8(abs_w, w, bi, base + 3));
  __m256i q0123 = hsum4_combine_epi32(s01, s23);
  __m256i s45 = hsum2_lanes_epi32(DOT_Q8_8(abs_w, w, bi, base + 4),
                                  DOT_Q8_8(abs_w, w, bi, base + 5));
  __m256i s67 = hsum2_lanes_epi32(DOT_Q8_8(abs_w, w, bi, base + 6),
                                  DOT_Q8_8(abs_w, w, bi, base + 7));
  __m256i q4567 = hsum4_combine_epi32(s45, s67);
  return hsum8_combine_epi32(q0123, q4567);
}
#define ROW2_Q8_8(p0, p1, acc0, acc1, bi, scales, LOAD_WD_VEC)                 \
  do {                                                                         \
    __m256i w0 = _mm256_loadu_si256((const __m256i *)((p0) + 2));              \
    __m256i aw0 = _mm256_abs_epi8(w0);                                         \
    __m256i w1 = _mm256_loadu_si256((const __m256i *)((p1) + 2));              \
    __m256i aw1 = _mm256_abs_epi8(w1);                                         \
    __m256i a0 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][0]);\
    __m256i a1 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][1]);\
    __m256i s0_01 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw0, w0, a0), DOT_Q8_8_V(aw0, w0, a1));   \
    __m256i s1_01 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw1, w1, a0), DOT_Q8_8_V(aw1, w1, a1));   \
    __m256i a2 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][2]);\
    __m256i a3 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][3]);\
    __m256i s0_23 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw0, w0, a2), DOT_Q8_8_V(aw0, w0, a3));   \
    __m256i s1_23 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw1, w1, a2), DOT_Q8_8_V(aw1, w1, a3));   \
    __m256i q0_0123 = hsum4_combine_epi32(s0_01, s0_23);                       \
    __m256i q1_0123 = hsum4_combine_epi32(s1_01, s1_23);                       \
    __m256i a4 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][4]);\
    __m256i a5 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][5]);\
    __m256i s0_45 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw0, w0, a4), DOT_Q8_8_V(aw0, w0, a5));   \
    __m256i s1_45 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw1, w1, a4), DOT_Q8_8_V(aw1, w1, a5));   \
    __m256i a6 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][6]);\
    __m256i a7 = _mm256_load_si256((const __m256i *)batch_act_packed[(bi)][7]);\
    __m256i s0_67 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw0, w0, a6), DOT_Q8_8_V(aw0, w0, a7));   \
    __m256i s1_67 =                                                            \
        hsum2_lanes_epi32(DOT_Q8_8_V(aw1, w1, a6), DOT_Q8_8_V(aw1, w1, a7));   \
    __m256i q0_4567 = hsum4_combine_epi32(s0_45, s0_67);                       \
    __m256i q1_4567 = hsum4_combine_epi32(s1_45, s1_67);                       \
    __m256i dots0 = hsum8_combine_epi32(q0_0123, q0_4567);                     \
    __m256i dots1 = hsum8_combine_epi32(q1_0123, q1_4567);                     \
    (acc0) = _mm256_add_ps(                                                    \
        (acc0), _mm256_mul_ps(_mm256_cvtepi32_ps(dots0),                       \
                              _mm256_mul_ps(LOAD_WD_VEC(p0), (scales))));      \
    (acc1) = _mm256_add_ps(                                                    \
        (acc1), _mm256_mul_ps(_mm256_cvtepi32_ps(dots1),                       \
                              _mm256_mul_ps(LOAD_WD_VEC(p1), (scales))));      \
  } while (0)
#define ROW_Q8_8(pk, acck, bi, scales, LOAD_WD_VEC)                            \
  do {                                                                         \
    __m256i w = _mm256_loadu_si256((const __m256i *)((pk) + 2));               \
    __m256i abs_w = _mm256_abs_epi8(w);                                        \
    __m256i dots = hsum8_epi32(                                                \
        DOT_Q8_8(abs_w, w, bi, 0), DOT_Q8_8(abs_w, w, bi, 1),                  \
        DOT_Q8_8(abs_w, w, bi, 2), DOT_Q8_8(abs_w, w, bi, 3),                  \
        DOT_Q8_8(abs_w, w, bi, 4), DOT_Q8_8(abs_w, w, bi, 5),                  \
        DOT_Q8_8(abs_w, w, bi, 6), DOT_Q8_8(abs_w, w, bi, 7));                 \
    (acck) = _mm256_add_ps(                                                    \
        (acck), _mm256_mul_ps(_mm256_cvtepi32_ps(dots),                        \
                              _mm256_mul_ps(LOAD_WD_VEC(pk), (scales))));      \
  } while (0)
#define Q4_8X8_PASS4(W, wd8, acc_buf, bi, k_base, ones)                        \
  do {                                                                         \
    __m256i d0 = _mm256_set1_epi32(batch_q4_sum8[(bi)][(k_base) + 0]),         \
            d1 = _mm256_set1_epi32(batch_q4_sum8[(bi)][(k_base) + 1]),         \
            d2 = _mm256_set1_epi32(batch_q4_sum8[(bi)][(k_base) + 2]),         \
            d3 = _mm256_set1_epi32(batch_q4_sum8[(bi)][(k_base) + 3]);         \
    _Pragma("clang loop unroll(disable)") for (unsigned s = 0; s < 8; s++) {   \
      __m256i ws = (W)[s];                                                     \
      d0 = _mm256_add_epi32(                                                   \
          d0, _mm256_madd_epi16(                                               \
                  _mm256_maddubs_epi16(                                        \
                      ws, _mm256_set1_epi32(*(                                 \
                              const int32_t *)(batch_act_packed[(bi)]          \
                                                               [(k_base) + 0] + \
                                               4 * s))),                       \
                  (ones)));                                                    \
      d1 = _mm256_add_epi32(                                                   \
          d1, _mm256_madd_epi16(                                               \
                  _mm256_maddubs_epi16(                                        \
                      ws, _mm256_set1_epi32(*(                                 \
                              const int32_t *)(batch_act_packed[(bi)]          \
                                                               [(k_base) + 1] + \
                                               4 * s))),                       \
                  (ones)));                                                    \
      d2 = _mm256_add_epi32(                                                   \
          d2, _mm256_madd_epi16(                                               \
                  _mm256_maddubs_epi16(                                        \
                      ws, _mm256_set1_epi32(*(                                 \
                              const int32_t *)(batch_act_packed[(bi)]          \
                                                               [(k_base) + 2] + \
                                               4 * s))),                       \
                  (ones)));                                                    \
      d3 = _mm256_add_epi32(                                                   \
          d3, _mm256_madd_epi16(                                               \
                  _mm256_maddubs_epi16(                                        \
                      ws, _mm256_set1_epi32(*(                                 \
                              const int32_t *)(batch_act_packed[(bi)]          \
                                                               [(k_base) + 3] + \
                                               4 * s))),                       \
                  (ones)));                                                    \
    }                                                                          \
    __m256i ds_[4] = {d0, d1, d2, d3};                                         \
    _Pragma("clang loop unroll(full)") for (unsigned m = 0; m < 4; m++) {      \
      unsigned k_ = (k_base) + m;                                              \
      __m256 sc_ =                                                             \
          _mm256_mul_ps((wd8), _mm256_set1_ps(batch_scale_packed[(bi)][k_]));  \
      __m256 prev_ = _mm256_load_ps((acc_buf)[k_]);                            \
      _mm256_store_ps(                                                         \
          (acc_buf)[k_],                                                       \
          _mm256_add_ps(prev_,                                                 \
                        _mm256_mul_ps(_mm256_cvtepi32_ps(ds_[m]), sc_)));      \
    }                                                                          \
    __asm__ volatile("" : "+m"(acc_buf));                                      \
  } while (0)
#define DEFINE_MATVEC_BATCH_ROWS(NAME, TARGET_ATTR, LOAD_WD_SCALAR,            \
                                 LOAD_WD_VEC, LOAD_WD8_VEC)                    \
  __attribute__((target(TARGET_ATTR))) static void NAME(                       \
      Tensor t, float out[prefill_batch][batch_stride], unsigned count,        \
      unsigned first, unsigned end) {                                          \
    const __m256i ones = _mm256_set1_epi16(1);                                 \
    const __m256i nibble = _mm256_set1_epi8(15);                               \
    const __m256i bias = _mm256_set1_epi8(8);                                  \
    const uint8_t *p = row_address(t, first);                                  \
    if ((count == 64 || count == 32 || count == 16) && t.type == 2) {          \
      unsigned stride = (t.width / 32) * 18;                                   \
      unsigned r = first;                                                      \
      for (; r + 8 <= end; r += 8) {                                           \
        const uint8_t *p0 = row_address(t, r);                                 \
        const uint8_t *p1 = p0 + stride;                                       \
        const uint8_t *p2 = p1 + stride;                                       \
        const uint8_t *p3 = p2 + stride;                                       \
        const uint8_t *p4 = p3 + stride;                                       \
        const uint8_t *p5 = p4 + stride;                                       \
        const uint8_t *p6 = p5 + stride;                                       \
        const uint8_t *p7 = p6 + stride;                                       \
        float acc_buf[prefill_batch][8] __attribute__((aligned(32)));          \
        __m256 z = _mm256_setzero_ps();                                        \
        for (unsigned k = 0; k < count; k++)                                   \
          _mm256_store_ps(acc_buf[k], z);                                      \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 wd8 = LOAD_WD8_VEC(p0, p1, p2, p3, p4, p5, p6, p7);           \
          __m256i W[8] __attribute__((aligned(32)));                           \
          transpose8x8_epi32(                                                  \
              decode_q4_u8_avx2(p0, nibble), decode_q4_u8_avx2(p1, nibble),    \
              decode_q4_u8_avx2(p2, nibble), decode_q4_u8_avx2(p3, nibble),    \
              decode_q4_u8_avx2(p4, nibble), decode_q4_u8_avx2(p5, nibble),    \
              decode_q4_u8_avx2(p6, nibble), decode_q4_u8_avx2(p7, nibble),    \
              W);                                                              \
          p0 += 18;                                                            \
          p1 += 18;                                                            \
          p2 += 18;                                                            \
          p3 += 18;                                                            \
          p4 += 18;                                                            \
          p5 += 18;                                                            \
          p6 += 18;                                                            \
          p7 += 18;                                                            \
          __asm__ volatile("" : "+m"(W), "+m"(acc_buf));                       \
          for (unsigned kb = 0; kb < count; kb += 4)                           \
            Q4_8X8_PASS4(W, wd8, acc_buf, bi, kb, ones);                       \
        }                                                                      \
        for (unsigned k = 0; k < count; k++)                                   \
          _mm256_storeu_ps(out[k] + r, _mm256_load_ps(acc_buf[k]));            \
      }                                                                        \
      for (; r < end; r++) {                                                   \
        const uint8_t *pr = row_address(t, r);                                 \
        unsigned chunks = count / 8;                                           \
        __m256 acc[prefill_batch / 8];                                         \
        for (unsigned c = 0; c < chunks; c++)                                  \
          acc[c] = _mm256_setzero_ps();                                        \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 wd_vec = LOAD_WD_VEC(pr);                                     \
          __m256i u = decode_q4_u8_avx2(pr, nibble);                           \
          pr += 18;                                                            \
          for (unsigned c = 0; c < chunks; c++) {                              \
            unsigned k0 = c * 8;                                               \
            __m256i dc = _mm256_add_epi32(                                     \
                dot8_q4_avx2(u, bi, k0, ones),                                 \
                _mm256_load_si256((const __m256i *)(batch_q4_sum8[bi] + k0))); \
            __m256 sc = _mm256_mul_ps(                                         \
                wd_vec, _mm256_load_ps(batch_scale_packed[bi] + k0));          \
            acc[c] = _mm256_add_ps(                                            \
                acc[c], _mm256_mul_ps(_mm256_cvtepi32_ps(dc), sc));            \
          }                                                                    \
        }                                                                      \
        float tmp[8] __attribute__((aligned(32)));                             \
        for (unsigned c = 0; c < chunks; c++) {                                \
          _mm256_store_ps(tmp, acc[c]);                                        \
          for (unsigned k = 0; k < 8; k++)                                     \
            out[c * 8 + k][r] = tmp[k];                                        \
        }                                                                      \
      }                                                                        \
      return;                                                                  \
    }                                                                          \
    if ((count == 64 || count == 32 || count == 16) && t.type == 8) {          \
      unsigned chunks = count / 8;                                             \
      for (unsigned r = first; r < end; r++) {                                 \
        const uint8_t *pr = row_address(t, r);                                 \
        __m256 acc[prefill_batch / 8];                                         \
        for (unsigned c = 0; c < chunks; c++)                                  \
          acc[c] = _mm256_setzero_ps();                                        \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 wd_vec = LOAD_WD_VEC(pr);                                     \
          __m256i w = _mm256_loadu_si256((const __m256i *)(pr + 2));           \
          __m256i abs_w = _mm256_abs_epi8(w);                                  \
          pr += 34;                                                            \
          for (unsigned c = 0; c < chunks; c++) {                              \
            unsigned k0 = c * 8;                                               \
            __m256i dc = dot8_q8_avx2(abs_w, w, bi, k0, ones);                 \
            __m256 sc = _mm256_mul_ps(                                         \
                wd_vec, _mm256_load_ps(batch_scale_packed[bi] + k0));          \
            acc[c] = _mm256_add_ps(                                            \
                acc[c], _mm256_mul_ps(_mm256_cvtepi32_ps(dc), sc));            \
          }                                                                    \
        }                                                                      \
        float tmp[8] __attribute__((aligned(32)));                             \
        for (unsigned c = 0; c < chunks; c++) {                                \
          _mm256_store_ps(tmp, acc[c]);                                        \
          for (unsigned k = 0; k < 8; k++)                                     \
            out[c * 8 + k][r] = tmp[k];                                        \
        }                                                                      \
      }                                                                        \
      return;                                                                  \
    }                                                                          \
    if (count == 8 && t.type == 2) {                                           \
      unsigned stride = (t.width / 32) * 18;                                   \
      unsigned r = first;                                                      \
      for (; r + 2 <= end; r += 2) {                                           \
        const uint8_t *p0 = row_address(t, r);                                 \
        const uint8_t *p1 = p0 + stride;                                       \
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();         \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 scales = _mm256_load_ps(batch_scale_packed[bi]);              \
          __m256i sum8 =                                                       \
              _mm256_load_si256((const __m256i *)batch_q4_sum8[bi]);           \
          ROW2_Q4_8(p0, p1, acc0, acc1, bi, scales, sum8, LOAD_WD_VEC);        \
          p0 += 18;                                                            \
          p1 += 18;                                                            \
        }                                                                      \
        float tmp[8] __attribute__((aligned(32)));                             \
        _mm256_store_ps(tmp, acc0);                                            \
        for (unsigned k = 0; k < 8; k++) out[k][r + 0] = tmp[k];               \
        _mm256_store_ps(tmp, acc1);                                            \
        for (unsigned k = 0; k < 8; k++) out[k][r + 1] = tmp[k];               \
      }                                                                        \
      for (; r < end; r++) {                                                   \
        const uint8_t *pr = row_address(t, r);                                 \
        __m256 acc = _mm256_setzero_ps();                                      \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 scales = _mm256_load_ps(batch_scale_packed[bi]);              \
          __m256i sum8 =                                                       \
              _mm256_load_si256((const __m256i *)batch_q4_sum8[bi]);           \
          ROW_Q4_8(pr, acc, bi, scales, sum8, LOAD_WD_VEC);                    \
          pr += 18;                                                            \
        }                                                                      \
        float tmp[8] __attribute__((aligned(32)));                             \
        _mm256_store_ps(tmp, acc);                                             \
        for (unsigned k = 0; k < 8; k++) out[k][r] = tmp[k];                   \
      }                                                                        \
      return;                                                                  \
    }                                                                          \
    if (count == 8 && t.type == 8) {                                           \
      unsigned stride = (t.width / 32) * 34;                                   \
      unsigned r = first;                                                      \
      for (; r + 2 <= end; r += 2) {                                           \
        const uint8_t *p0 = row_address(t, r);                                 \
        const uint8_t *p1 = p0 + stride;                                       \
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();         \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 scales = _mm256_load_ps(batch_scale_packed[bi]);              \
          ROW2_Q8_8(p0, p1, acc0, acc1, bi, scales, LOAD_WD_VEC);              \
          p0 += 34;                                                            \
          p1 += 34;                                                            \
        }                                                                      \
        float tmp[8] __attribute__((aligned(32)));                             \
        _mm256_store_ps(tmp, acc0);                                            \
        for (unsigned k = 0; k < 8; k++) out[k][r + 0] = tmp[k];               \
        _mm256_store_ps(tmp, acc1);                                            \
        for (unsigned k = 0; k < 8; k++) out[k][r + 1] = tmp[k];               \
      }                                                                        \
      for (; r < end; r++) {                                                   \
        const uint8_t *pr = row_address(t, r);                                 \
        __m256 acc = _mm256_setzero_ps();                                      \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          __m256 scales = _mm256_load_ps(batch_scale_packed[bi]);              \
          ROW_Q8_8(pr, acc, bi, scales, LOAD_WD_VEC);                          \
          pr += 34;                                                            \
        }                                                                      \
        float tmp[8] __attribute__((aligned(32)));                             \
        _mm256_store_ps(tmp, acc);                                             \
        for (unsigned k = 0; k < 8; k++) out[k][r] = tmp[k];                   \
      }                                                                        \
      return;                                                                  \
    }                                                                          \
    if (count == 4 && t.type == 2) {                                           \
      const int8_t *a0 = batch_activation[0];                                  \
      const int8_t *a1 = batch_activation[1];                                  \
      const int8_t *a2 = batch_activation[2];                                  \
      const int8_t *a3 = batch_activation[3];                                  \
      const float *s0 = batch_block_scale[0];                                  \
      const float *s1 = batch_block_scale[1];                                  \
      const float *s2 = batch_block_scale[2];                                  \
      const float *s3 = batch_block_scale[3];                                  \
      for (unsigned r = first; r < end; r++) {                                 \
        __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();             \
        __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();             \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          float wd = LOAD_WD_SCALAR(p);                                        \
          __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));          \
          __m256i halves = _mm256_inserti128_si256(                            \
              _mm256_castsi128_si256(packed), _mm_srli_epi16(packed, 4), 1);   \
          __m256i w = _mm256_sub_epi8(_mm256_and_si256(halves, nibble), bias); \
          __m256i abs_w = _mm256_abs_epi8(w);                                  \
          p += 18;                                                             \
          __m256i p0 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a0 + i)), w));    \
          t0 = _mm256_add_ps(                                                  \
              t0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p0, ones)), \
                                _mm256_set1_ps(wd * s0[bi])));                 \
          __m256i p1 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a1 + i)), w));    \
          t1 = _mm256_add_ps(                                                  \
              t1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p1, ones)), \
                                _mm256_set1_ps(wd * s1[bi])));                 \
          __m256i p2 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a2 + i)), w));    \
          t2 = _mm256_add_ps(                                                  \
              t2, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p2, ones)), \
                                _mm256_set1_ps(wd * s2[bi])));                 \
          __m256i p3 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a3 + i)), w));    \
          t3 = _mm256_add_ps(                                                  \
              t3, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p3, ones)), \
                                _mm256_set1_ps(wd * s3[bi])));                 \
        }                                                                      \
        out[0][r] = hsum_avx2(t0);                                             \
        out[1][r] = hsum_avx2(t1);                                             \
        out[2][r] = hsum_avx2(t2);                                             \
        out[3][r] = hsum_avx2(t3);                                             \
      }                                                                        \
      return;                                                                  \
    }                                                                          \
    if (count == 4 && t.type == 8) {                                           \
      const int8_t *a0 = batch_activation[0];                                  \
      const int8_t *a1 = batch_activation[1];                                  \
      const int8_t *a2 = batch_activation[2];                                  \
      const int8_t *a3 = batch_activation[3];                                  \
      const float *s0 = batch_block_scale[0];                                  \
      const float *s1 = batch_block_scale[1];                                  \
      const float *s2 = batch_block_scale[2];                                  \
      const float *s3 = batch_block_scale[3];                                  \
      for (unsigned r = first; r < end; r++) {                                 \
        __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();             \
        __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();             \
        for (unsigned i = 0, bi = 0; i < t.width; i += 32, bi++) {             \
          float wd = LOAD_WD_SCALAR(p);                                        \
          __m256i w = _mm256_loadu_si256((const __m256i *)(p + 2));            \
          __m256i abs_w = _mm256_abs_epi8(w);                                  \
          p += 34;                                                             \
          __m256i p0 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a0 + i)), w));    \
          t0 = _mm256_add_ps(                                                  \
              t0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p0, ones)), \
                                _mm256_set1_ps(wd * s0[bi])));                 \
          __m256i p1 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a1 + i)), w));    \
          t1 = _mm256_add_ps(                                                  \
              t1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p1, ones)), \
                                _mm256_set1_ps(wd * s1[bi])));                 \
          __m256i p2 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a2 + i)), w));    \
          t2 = _mm256_add_ps(                                                  \
              t2, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p2, ones)), \
                                _mm256_set1_ps(wd * s2[bi])));                 \
          __m256i p3 = _mm256_maddubs_epi16(                                   \
              abs_w, _mm256_sign_epi8(                                         \
                         _mm256_load_si256((const __m256i *)(a3 + i)), w));    \
          t3 = _mm256_add_ps(                                                  \
              t3, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p3, ones)), \
                                _mm256_set1_ps(wd * s3[bi])));                 \
        }                                                                      \
        out[0][r] = hsum_avx2(t0);                                             \
        out[1][r] = hsum_avx2(t1);                                             \
        out[2][r] = hsum_avx2(t2);                                             \
        out[3][r] = hsum_avx2(t3);                                             \
      }                                                                        \
      return;                                                                  \
    }                                                                          \
    for (unsigned r = first; r < end; r++) {                                   \
      __m256 totals[prefill_batch];                                            \
      for (unsigned b = 0; b < count; b++)                                     \
        totals[b] = _mm256_setzero_ps();                                       \
      for (unsigned i = 0; i < t.width; i += 32) {                             \
        float wd = LOAD_WD_SCALAR(p);                                          \
        __m256i w;                                                             \
        if (t.type == 2) {                                                     \
          __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));          \
          __m256i halves = _mm256_inserti128_si256(                            \
              _mm256_castsi128_si256(packed), _mm_srli_epi16(packed, 4), 1);   \
          w = _mm256_sub_epi8(_mm256_and_si256(halves, nibble), bias);         \
          p += 18;                                                             \
        } else {                                                               \
          w = _mm256_loadu_si256((const __m256i *)(p + 2));                    \
          p += 34;                                                             \
        }                                                                      \
        __m256i abs_w = _mm256_abs_epi8(w);                                    \
        unsigned bi = i / 32;                                                  \
        for (unsigned b = 0; b < count; b++) {                                 \
          float scale = wd * batch_block_scale[b][bi];                         \
          __m256i a = _mm256_load_si256(                                       \
              (const __m256i *)(batch_activation[b] + i));                     \
          __m256i pairs =                                                      \
              _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(a, w));             \
          __m256 dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));    \
          totals[b] = _mm256_add_ps(                                           \
              totals[b], _mm256_mul_ps(dots, _mm256_set1_ps(scale)));          \
        }                                                                      \
      }                                                                        \
      for (unsigned b = 0; b < count; b++)                                     \
        out[b][r] = hsum_avx2(totals[b]);                                      \
    }                                                                          \
  }
DEFINE_MATVEC_BATCH_ROWS(matvec_batch_rows_avx2, "avx2", LOAD_WD_SCALAR_AVX2,
                         LOAD_WD_VEC_AVX2, LOAD_WD8_VEC_AVX2)
DEFINE_MATVEC_BATCH_ROWS(matvec_batch_rows_avx2_f16c, "avx2,f16c",
                         LOAD_WD_SCALAR_F16C, LOAD_WD_VEC_F16C,
                         LOAD_WD8_VEC_F16C)
#undef DEFINE_MATVEC_BATCH_ROWS
#undef Q4_8X8_PASS4
#undef ROW_Q8_8
#undef ROW2_Q8_8
#undef DOT_Q8_8
#undef DOT_Q8_8_V
#undef ROW_Q4_8
#undef ROW2_Q4_8
#undef DOT_Q4_8
#undef DOT_Q4_8_V
#undef LOAD_WD8_VEC_F16C
#undef LOAD_WD_VEC_F16C
#undef LOAD_WD_SCALAR_F16C
#undef LOAD_WD8_VEC_AVX2
#undef LOAD_WD_VEC_AVX2
#undef LOAD_WD_SCALAR_AVX2
__attribute__((target("avx2,fma"))) static void
matvec_batch_rows_avx2_fma(Tensor t, float out[prefill_batch][batch_stride],
                           unsigned count, unsigned first, unsigned end) {
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i nibble = _mm256_set1_epi8(15);
  const __m256i bias = _mm256_set1_epi8(8);
  for (unsigned r = first; r < end; r++) {
    const uint8_t *p = row_address(t, r);
    __m256 totals[prefill_batch];
    for (unsigned b = 0; b < count; b++)
      totals[b] = _mm256_setzero_ps();
    for (unsigned i = 0; i < t.width; i += 32) {
      float wd = half_value[*(const uint16_t *)p];
      __m256i w;
      if (t.type == 2) {
        __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));
        __m256i halves =
            _mm256_inserti128_si256(_mm256_castsi128_si256(packed),
                                     _mm_srli_epi16(packed, 4), 1);
        w = _mm256_sub_epi8(_mm256_and_si256(halves, nibble), bias);
        p += 18;
      } else {
        w = _mm256_loadu_si256((const __m256i *)(p + 2));
        p += 34;
      }
      __m256i abs_w = _mm256_abs_epi8(w);
      unsigned bi = i / 32;
      for (unsigned b = 0; b < count; b++) {
        float scale = wd * batch_block_scale[b][bi];
        __m256i a = _mm256_load_si256(
            (const __m256i *)(batch_activation[b] + i));
        __m256i pairs =
            _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(a, w));
        __m256 dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
        totals[b] = _mm256_fmadd_ps(dots, _mm256_set1_ps(scale), totals[b]);
      }
    }
    for (unsigned b = 0; b < count; b++) {
      __m128 sum = _mm_add_ps(_mm256_castps256_ps128(totals[b]),
                              _mm256_extractf128_ps(totals[b], 1));
      sum = _mm_hadd_ps(sum, sum);
      out[b][r] = _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
    }
  }
}
static void matvec_batch_rows_sse(Tensor t,
                                  float out[prefill_batch][batch_stride],
                                  unsigned count, unsigned first,
                                  unsigned end) {
  const __m128i ones = _mm_set1_epi16(1);
  const __m128i nibble = _mm_set1_epi8(15);
  const __m128i bias = _mm_set1_epi8(8);
  for (unsigned r = first; r < end; r++) {
    const uint8_t *p = row_address(t, r);
    __m128 totals[prefill_batch];
    for (unsigned b = 0; b < count; b++)
      totals[b] = _mm_setzero_ps();
    for (unsigned i = 0; i < t.width; i += 32) {
      float wd = half_value[*(const uint16_t *)p];
      p += 2;
      __m128i lo = _mm_loadu_si128((const __m128i *)p), hi;
      if (t.type == 2) {
        hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(lo, 4), nibble), bias);
        lo = _mm_sub_epi8(_mm_and_si128(lo, nibble), bias);
        p += 16;
      } else {
        hi = _mm_loadu_si128((const __m128i *)(p + 16));
        p += 32;
      }
      __m128i abs_lo = _mm_abs_epi8(lo);
      __m128i abs_hi = _mm_abs_epi8(hi);
      unsigned bi = i / 32;
      for (unsigned b = 0; b < count; b++) {
        float scale = wd * batch_block_scale[b][bi];
        __m128i a = _mm_load_si128((const __m128i *)(batch_activation[b] + i));
        __m128i c =
            _mm_load_si128((const __m128i *)(batch_activation[b] + i + 16));
        a = _mm_maddubs_epi16(abs_lo, _mm_sign_epi8(a, lo));
        c = _mm_maddubs_epi16(abs_hi, _mm_sign_epi8(c, hi));
        __m128i dots =
            _mm_add_epi32(_mm_madd_epi16(a, ones), _mm_madd_epi16(c, ones));
        totals[b] = _mm_add_ps(
            totals[b], _mm_mul_ps(_mm_cvtepi32_ps(dots), _mm_set1_ps(scale)));
      }
    }
    for (unsigned b = 0; b < count; b++) {
      __m128 sum = _mm_hadd_ps(totals[b], totals[b]);
      out[b][r] = _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
    }
  }
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"))) static void
matvec_batch_rows_avx512_vnni(Tensor t, float out[prefill_batch][batch_stride],
                              unsigned count, unsigned first, unsigned end) {
  if ((count != 64 && count != 32 && count != 16) || t.type != 2) {
    matvec_batch_rows_avx2_f16c(t, out, count, first, end);
    return;
  }
  const __m512i nibble512 = _mm512_set1_epi8(15);
  unsigned nb = t.width / 32;
  size_t st = (size_t)nb * 18;
  size_t st2 = st * 2;
  size_t st3 = st * 3;
  unsigned r = first;
  for (; r + 16 <= end; r += 16) {
    const uint8_t *q0 = row_address(t, r);
    const uint8_t *q1 = q0 + st * 4;
    const uint8_t *q2 = q0 + st * 8;
    const uint8_t *q3 = q2 + st * 4;
    __m512i W_strip[8][8] __attribute__((aligned(64)));
    __m512 wd_strip[8] __attribute__((aligned(64)));
    float acc_buf[prefill_batch][16] __attribute__((aligned(64)));
    const int8_t *act_bi = &batch_act_packed[0][0][0];
    const float *sc_bi = &batch_scale_packed[0][0];
    const int32_t *sum_bi = &batch_q4_sum8[0][0];
    for (unsigned bi0 = 0; bi0 < nb; bi0 += 8) {
      unsigned strip_len = nb - bi0 < 8 ? nb - bi0 : 8;
      int is_first = (bi0 == 0);
      int is_last = (bi0 + strip_len == nb);
      for (unsigned sb = 0; sb < strip_len;
           sb++, q0 += 18, q1 += 18, q2 += 18, q3 += 18) {
        const uint8_t *r0 = q0;
        const uint8_t *r1 = q0 + st;
        const uint8_t *r2 = q0 + st2;
        const uint8_t *r3 = q0 + st3;
        const uint8_t *r4 = q1;
        const uint8_t *r5 = q1 + st;
        const uint8_t *r6 = q1 + st2;
        const uint8_t *r7 = q1 + st3;
        const uint8_t *r8 = q2;
        const uint8_t *r9 = q2 + st;
        const uint8_t *r10 = q2 + st2;
        const uint8_t *r11 = q2 + st3;
        const uint8_t *r12 = q3;
        const uint8_t *r13 = q3 + st;
        const uint8_t *r14 = q3 + st2;
        const uint8_t *r15 = q3 + st3;
        __m512i raw0 = load_q4_4rows_avx512(r0, r4, r8, r12);
        __m512i raw1 = load_q4_4rows_avx512(r1, r5, r9, r13);
        __m512i raw2 = load_q4_4rows_avx512(r2, r6, r10, r14);
        __m512i raw3 = load_q4_4rows_avx512(r3, r7, r11, r15);
        transpose4x4_lanes_epi32(_mm512_and_si512(raw0, nibble512),
                                 _mm512_and_si512(raw1, nibble512),
                                 _mm512_and_si512(raw2, nibble512),
                                 _mm512_and_si512(raw3, nibble512),
                                 &W_strip[sb][0]);
        transpose4x4_lanes_epi32(
            _mm512_and_si512(_mm512_srli_epi16(raw0, 4), nibble512),
            _mm512_and_si512(_mm512_srli_epi16(raw1, 4), nibble512),
            _mm512_and_si512(_mm512_srli_epi16(raw2, 4), nibble512),
            _mm512_and_si512(_mm512_srli_epi16(raw3, 4), nibble512),
            &W_strip[sb][4]);
        __m128i hl = _mm_set_epi16(
            *(const uint16_t *)r7, *(const uint16_t *)r6, *(const uint16_t *)r5,
            *(const uint16_t *)r4, *(const uint16_t *)r3, *(const uint16_t *)r2,
            *(const uint16_t *)r1, *(const uint16_t *)r0);
        __m128i hh = _mm_set_epi16(
            *(const uint16_t *)r15, *(const uint16_t *)r14,
            *(const uint16_t *)r13, *(const uint16_t *)r12,
            *(const uint16_t *)r11, *(const uint16_t *)r10,
            *(const uint16_t *)r9, *(const uint16_t *)r8);
        __m256i h16 =
            _mm256_inserti128_si256(_mm256_castsi128_si256(hl), hh, 1);
        wd_strip[sb] = _mm512_cvtph_ps(h16);
      }
      for (unsigned kb = 0; kb < count; kb += 8) {
        __m512 acc[8];
        if (is_first) {
          __m512 z = _mm512_setzero_ps();
#pragma clang loop unroll(full)
          for (unsigned m = 0; m < 8; m++)
            acc[m] = z;
        } else {
#pragma clang loop unroll(full)
          for (unsigned m = 0; m < 8; m++)
            acc[m] = _mm512_load_ps(acc_buf[kb + m]);
        }
        const int8_t *act = act_bi + kb * 32;
        const float *sc_p = sc_bi + kb;
        const int32_t *sum_p = sum_bi + kb;
        for (unsigned sb = 0; sb < strip_len; sb++,
                      act += act_packed_stride * 32,
                      sc_p += scale_packed_stride,
                      sum_p += scale_packed_stride) {
          __m512i d[8];
#pragma clang loop unroll(full)
          for (unsigned m = 0; m < 8; m++)
            d[m] = _mm512_set1_epi32(sum_p[m]);
#pragma clang loop unroll(full)
          for (unsigned s = 0; s < 8; s++) {
            __m512i ws = W_strip[sb][s];
#pragma clang loop unroll(full)
            for (unsigned m = 0; m < 8; m++) {
              d[m] = _mm512_dpbusd_epi32(
                  d[m], ws,
                  _mm512_set1_epi32(*(const int32_t *)(act + m * 32 + s * 4)));
            }
          }
          __m512 wd = wd_strip[sb];
#pragma clang loop unroll(full)
          for (unsigned m = 0; m < 8; m++) {
            __m512 sc = _mm512_mul_ps(wd, _mm512_set1_ps(sc_p[m]));
            acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d[m]), sc, acc[m]);
          }
        }
        if (is_last) {
#pragma clang loop unroll(full)
          for (unsigned m = 0; m < 8; m++)
            _mm512_storeu_ps(out[kb + m] + r, acc[m]);
        } else {
#pragma clang loop unroll(full)
          for (unsigned m = 0; m < 8; m++)
            _mm512_store_ps(acc_buf[kb + m], acc[m]);
        }
      }
      act_bi += strip_len * act_packed_stride * 32;
      sc_bi += strip_len * scale_packed_stride;
      sum_bi += strip_len * scale_packed_stride;
    }
  }
  if (r < end)
    matvec_batch_rows_avx2_f16c(t, out, count, r, end);
}
static void matvec_batch_rows(Tensor t, float out[prefill_batch][batch_stride],
                              unsigned count, unsigned first, unsigned end) {
  if (use_avx512_vnni && (count == 64 || count == 32 || count == 16) &&
      t.type == 2)
    matvec_batch_rows_avx512_vnni(t, out, count, first, end);
  else if (use_fma)
    matvec_batch_rows_avx2_fma(t, out, count, first, end);
  else if (use_avx2 && use_f16c)
    matvec_batch_rows_avx2_f16c(t, out, count, first, end);
  else if (use_avx2)
    matvec_batch_rows_avx2(t, out, count, first, end);
  else
    matvec_batch_rows_sse(t, out, count, first, end);
}
static void process_batch_rows(void) {
  for (;;) {
    unsigned first = __atomic_fetch_add(&ap_next, 32, __ATOMIC_RELAXED);
    if (first >= ap_rows) break;
    unsigned end = first + 32;
    if (end > ap_rows) end = ap_rows;
    matvec_batch_rows(ap_tensor, ap_batch_output, ap_batch_count, first, end);
  }
}
static void matvec_batch_prepared(Tensor t,
                                  float out[prefill_batch][batch_stride],
                                  unsigned count) {
  if (t.width > batch_width || t.rows > batch_width)
    fail();
  uint64_t t0 = rdtsc_now();
  if (count == 1) {
    matvec_prepared(t, out[0]);
  } else if (ap_workers && t.rows >= 128) {
    ap_tensor = t;
    ap_batch_output = out;
    ap_batch_count = count;
    ap_rows = t.rows;
    run_ap_work(AP_WORK_MATVEC_BATCH_ROWS, process_batch_rows);
  } else {
    matvec_batch_rows(t, out, count, 0, t.rows);
  }
  prof_matvec += rdtsc_now() - t0;
}
static void process_batch_pair_rows(void) {
  unsigned total = ap_batch_total_rows;
  unsigned njobs = ap_batch_job_count;
  for (;;) {
    unsigned first = __atomic_fetch_add(&ap_next, 32, __ATOMIC_RELAXED);
    if (first >= total)
      break;
    for (unsigned j = 0; j < njobs; j++) {
      if (first < ap_batch_jobs[j].base + ap_batch_jobs[j].rows) {
        unsigned r = first - ap_batch_jobs[j].base;
        unsigned end = r + 32;
        if (end > ap_batch_jobs[j].rows)
          end = ap_batch_jobs[j].rows;
        matvec_batch_rows(ap_batch_jobs[j].tensor, ap_batch_jobs[j].output,
                          ap_batch_count, r, end);
        break;
      }
    }
  }
}
static void matvec_batch_multi_prepared(unsigned njobs, const Tensor *ts,
                                        float (*outs[])[batch_stride],
                                        unsigned count) {
  unsigned total_rows = 0;
  unsigned base = 0;
  for (unsigned j = 0; j < njobs; j++) {
    if (ts[j].width > batch_width || ts[j].rows > batch_width ||
        ts[j].width != ts[0].width)
      fail();
    total_rows += ts[j].rows;
  }
  uint64_t t0 = rdtsc_now();
  if (count == 1) {
    for (unsigned j = 0; j < njobs; j++)
      matvec_prepared(ts[j], outs[j][0]);
  } else if (ap_workers && total_rows >= 128) {
    for (unsigned j = 0; j < njobs; j++) {
      ap_batch_jobs[j].tensor = ts[j];
      ap_batch_jobs[j].output = outs[j];
      ap_batch_jobs[j].base = base;
      ap_batch_jobs[j].rows = ts[j].rows;
      base += (ts[j].rows + 31) & ~31u;
    }
    ap_batch_job_count = njobs;
    ap_batch_total_rows = base;
    ap_batch_count = count;
    run_ap_work(AP_WORK_MATVEC_BATCH_PAIR, process_batch_pair_rows);
  } else {
    for (unsigned j = 0; j < njobs; j++)
      matvec_batch_rows(ts[j], outs[j], count, 0, ts[j].rows);
  }
  prof_matvec += rdtsc_now() - t0;
}
static void matvec_batch_pair_prepared(Tensor t0,
                                       float out0[prefill_batch][batch_stride],
                                       Tensor t1,
                                       float out1[prefill_batch][batch_stride],
                                       unsigned count) {
  Tensor ts[2] = {t0, t1};
  float (*outs[2])[batch_stride] = {out0, out1};
  matvec_batch_multi_prepared(2, ts, outs, count);
}
static void matvec_batch(Tensor t,
                         const float input[prefill_batch][batch_stride],
                         float out[prefill_batch][batch_stride], unsigned count) {
  if (t.width > batch_width || t.rows > batch_width)
    fail();
  if (count == 1) {
    matvec(t, input[0], out[0]);
    return;
  }
  // Preserve the scalar reduction order for BF16 rows. The compiler may
  // reassociate a batch of independent sums under -ffast-math.
  if (t.type == 30) {
    uint64_t t0 = rdtsc_now();
    for (unsigned b = 0; b < count; b++)
      matvec(t, input[b], out[b]);
    prof_matvec += rdtsc_now() - t0;
    return;
  }
  prepare_batch_input(t, input, count);
  matvec_batch_prepared(t, out, count);
}
__attribute__((target("avx2"))) static void
rms_avx2(float *out, const float *in, unsigned n, const float *scale) {
  __m256 acc = _mm256_setzero_ps();
  unsigned j = 0;
  for (; j + 8 <= n; j += 8) {
    __m256 v = _mm256_loadu_ps(in + j);
    acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
  }
  __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(acc),
                             _mm256_extractf128_ps(acc, 1));
  sum128 = _mm_hadd_ps(sum128, sum128);
  float sum = _mm_cvtss_f32(_mm_hadd_ps(sum128, sum128));
  for (; j < n; j++)
    sum += in[j] * in[j];
  float factor = 1 / root(sum / n + 1e-6f);
  __m256 f = _mm256_set1_ps(factor);
  j = 0;
  if (scale) {
    for (; j + 8 <= n; j += 8) {
      __m256 v = _mm256_loadu_ps(in + j);
      __m256 s = _mm256_loadu_ps(scale + j);
      _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(v, f), s));
    }
    for (; j < n; j++)
      out[j] = in[j] * factor * scale[j];
  } else {
    for (; j + 8 <= n; j += 8) {
      __m256 v = _mm256_loadu_ps(in + j);
      _mm256_storeu_ps(out + j, _mm256_mul_ps(v, f));
    }
    for (; j < n; j++)
      out[j] = in[j] * factor;
  }
}
__attribute__((target("avx512f"))) static void
rms_avx512(float *out, const float *in, unsigned n, const float *scale) {
#pragma clang fp contract(off)
  __m512 acc = _mm512_setzero_ps();
  unsigned j = 0;
  for (; j + 16 <= n; j += 16) {
    __m512 v = _mm512_loadu_ps(in + j);
    acc = _mm512_add_ps(acc, _mm512_mul_ps(v, v));
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; j < n; j++)
    sum += in[j] * in[j];
  float factor = 1 / root(sum / n + 1e-6f);
  __m512 f = _mm512_set1_ps(factor);
  j = 0;
  if (scale) {
    for (; j + 16 <= n; j += 16) {
      __m512 v = _mm512_loadu_ps(in + j);
      __m512 s = _mm512_loadu_ps(scale + j);
      _mm512_storeu_ps(out + j, _mm512_mul_ps(_mm512_mul_ps(v, f), s));
    }
    for (; j < n; j++)
      out[j] = in[j] * factor * scale[j];
  } else {
    for (; j + 16 <= n; j += 16) {
      __m512 v = _mm512_loadu_ps(in + j);
      _mm512_storeu_ps(out + j, _mm512_mul_ps(v, f));
    }
    for (; j < n; j++)
      out[j] = in[j] * factor;
  }
}
static void rms(float *out, const float *in, unsigned n, const float *scale) {
  if (use_avx512_vnni && n >= 16) {
    rms_avx512(out, in, n, scale);
    return;
  }
  if (use_avx2 && n >= 8) {
    rms_avx2(out, in, n, scale);
    return;
  }
  __m128 acc = _mm_setzero_ps();
  unsigned j = 0;
  for (; j + 4 <= n; j += 4) {
    __m128 v = _mm_loadu_ps(in + j);
    acc = _mm_add_ps(acc, _mm_mul_ps(v, v));
  }
  acc = _mm_hadd_ps(acc, acc);
  float sum = _mm_cvtss_f32(_mm_hadd_ps(acc, acc));
  for (; j < n; j++)
    sum += in[j] * in[j];
  float factor = 1 / root(sum / n + 1e-6f);
  __m128 f = _mm_set1_ps(factor);
  j = 0;
  if (scale) {
    for (; j + 4 <= n; j += 4) {
      __m128 v = _mm_loadu_ps(in + j);
      __m128 s = _mm_loadu_ps(scale + j);
      _mm_storeu_ps(out + j, _mm_mul_ps(_mm_mul_ps(v, f), s));
    }
    for (; j < n; j++)
      out[j] = in[j] * factor * scale[j];
  } else {
    for (; j + 4 <= n; j += 4) {
      __m128 v = _mm_loadu_ps(in + j);
      _mm_storeu_ps(out + j, _mm_mul_ps(v, f));
    }
    for (; j < n; j++)
      out[j] = in[j] * factor;
  }
}
static void rope_table(float *cos_t, float *sin_t, unsigned n, unsigned pos,
                       int full) {
  float theta = pos,
        step = exponential((full ? -13.815510558f : -9.210340372f) * 2 / n);
  for (unsigned i = 0; i < n / 2; i++) {
    float angle = full ? theta / vector(frequencies)[i] : theta;
    float s, c;
    __asm__("fsincos" : "=t"(c), "=u"(s) : "0"(angle));
    cos_t[i] = c;
    sin_t[i] = s;
    theta *= step;
  }
}
__attribute__((target("avx2"))) static void
rope_apply_avx2(float *v, const float *cos_t, const float *sin_t, unsigned n) {
  unsigned half = n / 2;
  unsigned i = 0;
  for (; i + 8 <= half; i += 8) {
    __m256 a = _mm256_loadu_ps(v + i);
    __m256 b = _mm256_loadu_ps(v + i + half);
    __m256 c = _mm256_loadu_ps(cos_t + i);
    __m256 s = _mm256_loadu_ps(sin_t + i);
    __m256 ac = _mm256_mul_ps(a, c);
    __m256 bs = _mm256_mul_ps(b, s);
    __m256 bc = _mm256_mul_ps(b, c);
    __m256 as = _mm256_mul_ps(a, s);
    _mm256_storeu_ps(v + i, _mm256_sub_ps(ac, bs));
    _mm256_storeu_ps(v + i + half, _mm256_add_ps(bc, as));
  }
  for (; i < half; i++) {
    float a = v[i], b = v[i + half], c = cos_t[i], s = sin_t[i];
    v[i] = a * c - b * s;
    v[i + half] = b * c + a * s;
  }
}
__attribute__((target("avx512f"))) static void
rope_apply_avx512(float *v, const float *cos_t, const float *sin_t,
                  unsigned n) {
#pragma clang fp contract(off)
  unsigned half = n / 2;
  unsigned i = 0;
  for (; i + 16 <= half; i += 16) {
    __m512 a = _mm512_loadu_ps(v + i);
    __m512 b = _mm512_loadu_ps(v + i + half);
    __m512 c = _mm512_loadu_ps(cos_t + i);
    __m512 s = _mm512_loadu_ps(sin_t + i);
    __m512 ac = _mm512_mul_ps(a, c);
    __m512 bs = _mm512_mul_ps(b, s);
    __m512 bc = _mm512_mul_ps(b, c);
    __m512 as = _mm512_mul_ps(a, s);
    _mm512_storeu_ps(v + i, _mm512_sub_ps(ac, bs));
    _mm512_storeu_ps(v + i + half, _mm512_add_ps(bc, as));
  }
  for (; i < half; i++) {
    float a = v[i], b = v[i + half], c = cos_t[i], s = sin_t[i];
    v[i] = a * c - b * s;
    v[i + half] = b * c + a * s;
  }
}
static void rope_apply(float *v, const float *cos_t, const float *sin_t,
                       unsigned n) {
  if (use_avx512_vnni && n >= 32) {
    rope_apply_avx512(v, cos_t, sin_t, n);
    return;
  }
  if (use_avx2 && n >= 16) {
    rope_apply_avx2(v, cos_t, sin_t, n);
    return;
  }
  unsigned half = n / 2;
  for (unsigned i = 0; i < half; i++) {
    float a = v[i], b = v[i + half], c = cos_t[i], s = sin_t[i];
    v[i] = a * c - b * s;
    v[i + half] = b * c + a * s;
  }
}
__attribute__((target("avx2"))) static float
dot_f32_avx2(const float *a, const float *b, unsigned n) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  for (unsigned j = 0; j < n; j += 16) {
    acc0 = _mm256_add_ps(
        acc0, _mm256_mul_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j)));
    acc1 = _mm256_add_ps(
        acc1,
        _mm256_mul_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8)));
  }
  __m256 total = _mm256_add_ps(acc0, acc1);
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total),
                          _mm256_extractf128_ps(total, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}
__attribute__((target("avx2,fma"))) static float
dot_f32_avx2_fma(const float *a, const float *b, unsigned n) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  for (unsigned j = 0; j < n; j += 16) {
    acc0 =
        _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8),
                           _mm256_loadu_ps(b + j + 8), acc1);
  }
  __m256 total = _mm256_add_ps(acc0, acc1);
  __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total),
                          _mm256_extractf128_ps(total, 1));
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}
static float dot_f32(const float *a, const float *b, unsigned n) {
  if (use_fma)
    return dot_f32_avx2_fma(a, b, n);
  if (use_avx2)
    return dot_f32_avx2(a, b, n);
  __m128 acc = _mm_setzero_ps();
  for (unsigned j = 0; j < n; j += 4)
    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a + j), _mm_loadu_ps(b + j)));
  acc = _mm_hadd_ps(acc, acc);
  return _mm_cvtss_f32(_mm_hadd_ps(acc, acc));
}
__attribute__((target("avx2"))) static void dot8_f32_avx2(
    const float *q0, const float *q1, const float *q2, const float *q3,
    const float *q4, const float *q5, const float *q6, const float *q7,
    const float *k, unsigned n, float *out8) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
  __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
  unsigned j = 0;
  for (; j + 8 <= n; j += 8) {
    __m256 kv = _mm256_loadu_ps(k + j);
    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(q0 + j), kv));
    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(q1 + j), kv));
    a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(q2 + j), kv));
    a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(q3 + j), kv));
    a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_loadu_ps(q4 + j), kv));
    a5 = _mm256_add_ps(a5, _mm256_mul_ps(_mm256_loadu_ps(q5 + j), kv));
    a6 = _mm256_add_ps(a6, _mm256_mul_ps(_mm256_loadu_ps(q6 + j), kv));
    a7 = _mm256_add_ps(a7, _mm256_mul_ps(_mm256_loadu_ps(q7 + j), kv));
  }
  out8[0] = hsum_avx2(a0);
  out8[1] = hsum_avx2(a1);
  out8[2] = hsum_avx2(a2);
  out8[3] = hsum_avx2(a3);
  out8[4] = hsum_avx2(a4);
  out8[5] = hsum_avx2(a5);
  out8[6] = hsum_avx2(a6);
  out8[7] = hsum_avx2(a7);
  for (; j < n; j++) {
    float kv = k[j];
    out8[0] += q0[j] * kv;
    out8[1] += q1[j] * kv;
    out8[2] += q2[j] * kv;
    out8[3] += q3[j] * kv;
    out8[4] += q4[j] * kv;
    out8[5] += q5[j] * kv;
    out8[6] += q6[j] * kv;
    out8[7] += q7[j] * kv;
  }
}
__attribute__((always_inline, target("avx512f,avx512vl"))) static inline __m128
hsum4_ps_avx512(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {
  __m256 y0 = _mm256_add_ps(
      _mm512_castps512_ps256(v0),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v0), 1)));
  __m256 y1 = _mm256_add_ps(
      _mm512_castps512_ps256(v1),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v1), 1)));
  __m256 y2 = _mm256_add_ps(
      _mm512_castps512_ps256(v2),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v2), 1)));
  __m256 y3 = _mm256_add_ps(
      _mm512_castps512_ps256(v3),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v3), 1)));
  __m256 s01 = _mm256_add_ps(_mm256_unpacklo_ps(y0, y1),
                             _mm256_unpackhi_ps(y0, y1));
  __m256 s23 = _mm256_add_ps(_mm256_unpacklo_ps(y2, y3),
                             _mm256_unpackhi_ps(y2, y3));
  __m256 q = _mm256_add_ps(
      _mm256_castpd_ps(
          _mm256_unpacklo_pd(_mm256_castps_pd(s01), _mm256_castps_pd(s23))),
      _mm256_castpd_ps(
          _mm256_unpackhi_pd(_mm256_castps_pd(s01), _mm256_castps_pd(s23))));
  return _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
}
__attribute__((target("avx512f,avx512vl"))) static void
dot16_f32_avx512(const float (*qs)[batch_stride], unsigned q_off, unsigned base,
                 const float *k, unsigned n, float *out16) {
  const float *q0 = qs[base] + q_off;
  __m512 a[16];
#pragma clang loop unroll(full)
  for (unsigned m = 0; m < 16; m++)
    a[m] = _mm512_setzero_ps();
  unsigned j = 0;
  for (; j + 16 <= n; j += 16) {
    __m512 kv = _mm512_loadu_ps(k + j);
    const float *qp = q0 + j;
#pragma clang loop unroll(full)
    for (unsigned m = 0; m < 16; m++)
      a[m] = _mm512_fmadd_ps(_mm512_loadu_ps(qp + m * batch_stride), kv, a[m]);
  }
#pragma clang loop unroll(full)
  for (unsigned group = 0; group < 4; group++) {
    unsigned base_m = group * 4;
    _mm_storeu_ps(out16 + base_m,
                  hsum4_ps_avx512(a[base_m], a[base_m + 1], a[base_m + 2],
                                  a[base_m + 3]));
  }
  for (; j < n; j++) {
    float kv = k[j];
    const float *qp = q0 + j;
    for (unsigned m = 0; m < 16; m++)
      out16[m] += qp[m * batch_stride] * kv;
  }
}
__attribute__((target("avx512f,avx512vl"))) static void
dot4x4_tile_avx512(const float (*qs)[batch_stride], unsigned q_off,
                   unsigned base, const float *const *k_ptrs,
                   float (*scores)[prefill_batch], unsigned t0, unsigned n) {
  const float *q0 = qs[base + 0] + q_off;
  const float *q1 = qs[base + 1] + q_off;
  const float *q2 = qs[base + 2] + q_off;
  const float *q3 = qs[base + 3] + q_off;
  const float *k0 = k_ptrs[t0 + 0];
  const float *k1 = k_ptrs[t0 + 1];
  const float *k2 = k_ptrs[t0 + 2];
  const float *k3 = k_ptrs[t0 + 3];
  __m512 a[4][4];
#pragma clang loop unroll(full)
  for (unsigned tk = 0; tk < 4; tk++)
#pragma clang loop unroll(full)
    for (unsigned qm = 0; qm < 4; qm++)
      a[tk][qm] = _mm512_setzero_ps();
  unsigned j = 0;
  for (; j + 16 <= n; j += 16) {
    __m512 kv0 = _mm512_loadu_ps(k0 + j);
    __m512 kv1 = _mm512_loadu_ps(k1 + j);
    __m512 kv2 = _mm512_loadu_ps(k2 + j);
    __m512 kv3 = _mm512_loadu_ps(k3 + j);
    __m512 qv0 = _mm512_loadu_ps(q0 + j);
    a[0][0] = _mm512_fmadd_ps(qv0, kv0, a[0][0]);
    a[1][0] = _mm512_fmadd_ps(qv0, kv1, a[1][0]);
    a[2][0] = _mm512_fmadd_ps(qv0, kv2, a[2][0]);
    a[3][0] = _mm512_fmadd_ps(qv0, kv3, a[3][0]);
    __m512 qv1 = _mm512_loadu_ps(q1 + j);
    a[0][1] = _mm512_fmadd_ps(qv1, kv0, a[0][1]);
    a[1][1] = _mm512_fmadd_ps(qv1, kv1, a[1][1]);
    a[2][1] = _mm512_fmadd_ps(qv1, kv2, a[2][1]);
    a[3][1] = _mm512_fmadd_ps(qv1, kv3, a[3][1]);
    __m512 qv2 = _mm512_loadu_ps(q2 + j);
    a[0][2] = _mm512_fmadd_ps(qv2, kv0, a[0][2]);
    a[1][2] = _mm512_fmadd_ps(qv2, kv1, a[1][2]);
    a[2][2] = _mm512_fmadd_ps(qv2, kv2, a[2][2]);
    a[3][2] = _mm512_fmadd_ps(qv2, kv3, a[3][2]);
    __m512 qv3 = _mm512_loadu_ps(q3 + j);
    a[0][3] = _mm512_fmadd_ps(qv3, kv0, a[0][3]);
    a[1][3] = _mm512_fmadd_ps(qv3, kv1, a[1][3]);
    a[2][3] = _mm512_fmadd_ps(qv3, kv2, a[2][3]);
    a[3][3] = _mm512_fmadd_ps(qv3, kv3, a[3][3]);
  }
#pragma clang loop unroll(full)
  for (unsigned tk = 0; tk < 4; tk++) {
    _mm_storeu_ps(scores[t0 + tk] + base,
                  hsum4_ps_avx512(a[tk][0], a[tk][1], a[tk][2], a[tk][3]));
  }
  for (; j < n; j++) {
    float kv0 = k0[j], kv1 = k1[j], kv2 = k2[j], kv3 = k3[j];
    float qv0 = q0[j], qv1 = q1[j], qv2 = q2[j], qv3 = q3[j];
    float *s0 = scores[t0 + 0] + base;
    float *s1 = scores[t0 + 1] + base;
    float *s2 = scores[t0 + 2] + base;
    float *s3 = scores[t0 + 3] + base;
    s0[0] += qv0 * kv0;
    s0[1] += qv1 * kv0;
    s0[2] += qv2 * kv0;
    s0[3] += qv3 * kv0;
    s1[0] += qv0 * kv1;
    s1[1] += qv1 * kv1;
    s1[2] += qv2 * kv1;
    s1[3] += qv3 * kv1;
    s2[0] += qv0 * kv2;
    s2[1] += qv1 * kv2;
    s2[2] += qv2 * kv2;
    s2[3] += qv3 * kv2;
    s3[0] += qv0 * kv3;
    s3[1] += qv1 * kv3;
    s3[2] += qv2 * kv3;
    s3[3] += qv3 * kv3;
  }
}
__attribute__((target("avx2"))) static void
axpy_f32_avx2(float *dst, const float *src, float w, unsigned n) {
  __m256 weight = _mm256_set1_ps(w);
  for (unsigned j = 0; j < n; j += 8) {
    __m256 acc = _mm256_loadu_ps(dst + j);
    __m256 value = _mm256_loadu_ps(src + j);
    _mm256_storeu_ps(dst + j, _mm256_add_ps(acc, _mm256_mul_ps(weight, value)));
  }
}
__attribute__((target("avx2,fma"))) static void
axpy_f32_avx2_fma(float *dst, const float *src, float w, unsigned n) {
  __m256 weight = _mm256_set1_ps(w);
  for (unsigned j = 0; j < n; j += 8) {
    __m256 acc = _mm256_loadu_ps(dst + j);
    __m256 value = _mm256_loadu_ps(src + j);
    _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(weight, value, acc));
  }
}
static void axpy_f32(float *dst, const float *src, float w, unsigned n) {
  if (use_fma) {
    axpy_f32_avx2_fma(dst, src, w, n);
    return;
  }
  if (use_avx2) {
    axpy_f32_avx2(dst, src, w, n);
    return;
  }
  __m128 weight = _mm_set1_ps(w);
  for (unsigned j = 0; j < n; j += 4) {
    __m128 acc = _mm_loadu_ps(dst + j);
    __m128 value = _mm_loadu_ps(src + j);
    _mm_storeu_ps(dst + j, _mm_add_ps(acc, _mm_mul_ps(weight, value)));
  }
}
__attribute__((target("avx2"))) static void axpy8_f32_avx2(
    float *o0, float *o1, float *o2, float *o3, float *o4, float *o5, float *o6,
    float *o7, const float *v, const float *w8, unsigned n) {
  __m256 b0 = _mm256_set1_ps(w8[0]);
  __m256 b1 = _mm256_set1_ps(w8[1]);
  __m256 b2 = _mm256_set1_ps(w8[2]);
  __m256 b3 = _mm256_set1_ps(w8[3]);
  __m256 b4 = _mm256_set1_ps(w8[4]);
  __m256 b5 = _mm256_set1_ps(w8[5]);
  __m256 b6 = _mm256_set1_ps(w8[6]);
  __m256 b7 = _mm256_set1_ps(w8[7]);
  unsigned j = 0;
  for (; j + 8 <= n; j += 8) {
    __m256 vv = _mm256_loadu_ps(v + j);
    _mm256_storeu_ps(o0 + j, _mm256_add_ps(_mm256_loadu_ps(o0 + j),
                                           _mm256_mul_ps(vv, b0)));
    _mm256_storeu_ps(o1 + j, _mm256_add_ps(_mm256_loadu_ps(o1 + j),
                                           _mm256_mul_ps(vv, b1)));
    _mm256_storeu_ps(o2 + j, _mm256_add_ps(_mm256_loadu_ps(o2 + j),
                                           _mm256_mul_ps(vv, b2)));
    _mm256_storeu_ps(o3 + j, _mm256_add_ps(_mm256_loadu_ps(o3 + j),
                                           _mm256_mul_ps(vv, b3)));
    _mm256_storeu_ps(o4 + j, _mm256_add_ps(_mm256_loadu_ps(o4 + j),
                                           _mm256_mul_ps(vv, b4)));
    _mm256_storeu_ps(o5 + j, _mm256_add_ps(_mm256_loadu_ps(o5 + j),
                                           _mm256_mul_ps(vv, b5)));
    _mm256_storeu_ps(o6 + j, _mm256_add_ps(_mm256_loadu_ps(o6 + j),
                                           _mm256_mul_ps(vv, b6)));
    _mm256_storeu_ps(o7 + j, _mm256_add_ps(_mm256_loadu_ps(o7 + j),
                                           _mm256_mul_ps(vv, b7)));
  }
  for (; j < n; j++) {
    float vv = v[j];
    o0[j] += vv * w8[0];
    o1[j] += vv * w8[1];
    o2[j] += vv * w8[2];
    o3[j] += vv * w8[3];
    o4[j] += vv * w8[4];
    o5[j] += vv * w8[5];
    o6[j] += vv * w8[6];
    o7[j] += vv * w8[7];
  }
}
__attribute__((target("avx512f"))) static void
axpy16_f32_avx512(float (*outs)[batch_stride], unsigned o_off, unsigned base,
                  const float *v, const float *w16, unsigned n) {
  float *o0 = outs[base] + o_off;
  __m512 b[16];
#pragma clang loop unroll(full)
  for (unsigned m = 0; m < 16; m++)
    b[m] = _mm512_set1_ps(w16[m]);
  unsigned j = 0;
  for (; j + 16 <= n; j += 16) {
    __m512 vv = _mm512_loadu_ps(v + j);
    float *op = o0 + j;
#pragma clang loop unroll(full)
    for (unsigned m = 0; m < 16; m++) {
      float *om = op + m * batch_stride;
      _mm512_storeu_ps(om, _mm512_fmadd_ps(vv, b[m], _mm512_loadu_ps(om)));
    }
  }
  for (; j < n; j++) {
    float vv = v[j];
    float *op = o0 + j;
    for (unsigned m = 0; m < 16; m++)
      op[m * batch_stride] += vv * w16[m];
  }
}
__attribute__((target("avx512f,avx512vl"))) static void
axpy16_tile_avx512(float (*outs)[batch_stride], unsigned o_off, unsigned base,
                   const float *const *v_ptrs,
                   const float (*w_tile)[prefill_batch], unsigned tile_len,
                   unsigned n) {
  float *o0 = outs[base] + o_off;
  unsigned j = 0;
  for (; j + 16 <= n; j += 16) {
    float *op = o0 + j;
    __m512 acc[16];
#pragma clang loop unroll(full)
    for (unsigned m = 0; m < 16; m++)
      acc[m] = _mm512_loadu_ps(op + m * batch_stride);
    for (unsigned t = 0; t < tile_len; t++) {
      __m512 vv = _mm512_loadu_ps(v_ptrs[t] + j);
      const float *wt = w_tile[t] + base;
#pragma clang loop unroll(full)
      for (unsigned m = 0; m < 16; m++)
        acc[m] = _mm512_fmadd_ps(vv, _mm512_set1_ps(wt[m]), acc[m]);
    }
#pragma clang loop unroll(full)
    for (unsigned m = 0; m < 16; m++)
      _mm512_storeu_ps(op + m * batch_stride, acc[m]);
  }
  for (; j < n; j++) {
    float *op = o0 + j;
    for (unsigned t = 0; t < tile_len; t++) {
      float vv = v_ptrs[t][j];
      const float *wt = w_tile[t] + base;
      for (unsigned m = 0; m < 16; m++)
        op[m * batch_stride] += vv * wt[m];
    }
  }
}
__attribute__((target("avx512f"))) static void
scale_f32_avx512(float *dst, float s, unsigned n) {
#pragma clang fp contract(off)
  __m512 scale = _mm512_set1_ps(s);
  unsigned j = 0;
  for (; j + 16 <= n; j += 16)
    _mm512_storeu_ps(dst + j, _mm512_mul_ps(_mm512_loadu_ps(dst + j), scale));
  for (; j < n; j++)
    dst[j] *= s;
}
__attribute__((target("avx2"))) static void
scale_f32_avx2(float *dst, float s, unsigned n) {
  __m256 scale = _mm256_set1_ps(s);
  for (unsigned j = 0; j < n; j += 8)
    _mm256_storeu_ps(dst + j, _mm256_mul_ps(_mm256_loadu_ps(dst + j), scale));
}
static void scale_f32(float *dst, float s, unsigned n) {
  if (use_avx512_vnni) {
    scale_f32_avx512(dst, s, n);
    return;
  }
  if (use_avx2) {
    scale_f32_avx2(dst, s, n);
    return;
  }
  __m128 scale = _mm_set1_ps(s);
  for (unsigned j = 0; j < n; j += 4)
    _mm_storeu_ps(dst + j, _mm_mul_ps(_mm_loadu_ps(dst + j), scale));
}
__attribute__((target("avx512f"))) static void
add_scaled_f32_avx512(float *dst, const float *src, float s, unsigned n) {
#pragma clang fp contract(off)
  __m512 scale = _mm512_set1_ps(s);
  unsigned j = 0;
  for (; j + 16 <= n; j += 16)
    _mm512_storeu_ps(dst + j,
                     _mm512_mul_ps(_mm512_add_ps(_mm512_loadu_ps(dst + j),
                                                 _mm512_loadu_ps(src + j)),
                                   scale));
  for (; j < n; j++)
    dst[j] = (dst[j] + src[j]) * s;
}
__attribute__((target("avx2"))) static void
add_scaled_f32_avx2(float *dst, const float *src, float s, unsigned n) {
  __m256 scale = _mm256_set1_ps(s);
  unsigned j = 0;
  for (; j + 8 <= n; j += 8)
    _mm256_storeu_ps(dst + j,
                     _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(dst + j),
                                                 _mm256_loadu_ps(src + j)),
                                   scale));
  for (; j < n; j++)
    dst[j] = (dst[j] + src[j]) * s;
}
static void add_scaled_f32(float *dst, const float *src, float s, unsigned n) {
  if (use_avx512_vnni) {
    add_scaled_f32_avx512(dst, src, s, n);
    return;
  }
  if (use_avx2) {
    add_scaled_f32_avx2(dst, src, s, n);
    return;
  }
  for (unsigned j = 0; j < n; j++)
    dst[j] = (dst[j] + src[j]) * s;
}
__attribute__((target("avx2,f16c"))) static void
decode_fp16_row_f16c(float *dst, const uint16_t *src, unsigned n) {
  for (unsigned j = 0; j < n; j += 8)
    _mm256_storeu_ps(dst + j,
                     _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j))));
}
__attribute__((target("avx512f,f16c"))) static void
decode_fp16_row_avx512(float *dst, const uint16_t *src, unsigned n) {
#pragma clang fp contract(off)
  unsigned j = 0;
  for (; j + 16 <= n; j += 16)
    _mm512_storeu_ps(
        dst + j, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src + j))));
  for (; j < n; j++)
    dst[j] = half_value[src[j]];
}
static void decode_fp16_row(float *dst, const uint16_t *src, unsigned n) {
  if (use_avx512_vnni) {
    decode_fp16_row_avx512(dst, src, n);
    return;
  }
  if (use_f16c) {
    decode_fp16_row_f16c(dst, src, n);
    return;
  }
  for (unsigned j = 0; j < n; j++)
    dst[j] = half_value[src[j]];
}
static void global_attention_head(unsigned source, unsigned h,
                                  const float *qh, float *result, unsigned n,
                                  unsigned pos, float *row_buf) {
  float best = -1e30f;
  uint16_t *k_cache = global_keys[source / 5];
  for (unsigned p = 0; p <= pos; p++) {
    decode_fp16_row(row_buf, global_at(k_cache, p), n);
    float dot = dot_f32(qh, row_buf, n);
    global_weights[h][p] = dot;
    if (dot > best)
      best = dot;
  }
  float total = 0;
  for (unsigned p = 0; p <= pos; p++)
    total += (global_weights[h][p] = exponential(global_weights[h][p] - best));
  float inv_total = 1.0f / total;
  for (unsigned j = 0; j < n; j++)
    result[j] = 0;
  uint16_t *v_cache = global_values[source / 5];
  for (unsigned p = 0; p <= pos; p++) {
    decode_fp16_row(row_buf, global_at(v_cache, p), n);
    axpy_f32(result, row_buf, global_weights[h][p] * inv_total, n);
  }
}
static void process_global_attention_heads(void) {
  float row_buf[max_head] __attribute__((aligned(32)));
  for (;;) {
    unsigned h = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (h >= heads)
      break;
    global_attention_head(ap_ga_source, h, ap_ga_queries + h * ap_ga_n,
                          ap_ga_results + h * ap_ga_n, ap_ga_n, ap_ga_pos,
                          row_buf);
  }
}
static void global_attention(unsigned source, float *queries, float *results,
                             unsigned n, unsigned pos) {
  if (ap_workers && pos >= 64) {
    ap_ga_source = source;
    ap_ga_n = n;
    ap_ga_pos = pos;
    ap_ga_queries = queries;
    ap_ga_results = results;
    run_ap_work(AP_WORK_GLOBAL_ATTN_HEADS, process_global_attention_heads);
    return;
  }
  float best[heads];
  for (unsigned h = 0; h < heads; h++)
    best[h] = -1e30f;
  // Decode each half key row once, then score all heads with SIMD dot products.
  uint16_t *k_cache = global_keys[source / 5];
  for (unsigned p = 0; p <= pos; p++) {
    decode_fp16_row(global_key_row, global_at(k_cache, p), n);
    for (unsigned h = 0; h < heads; h++) {
      float dot = dot_f32(queries + h * n, global_key_row, n);
      global_weights[h][p] = dot;
      if (dot > best[h])
        best[h] = dot;
    }
  }
  for (unsigned h = 0; h < heads; h++) {
    float total = 0;
    for (unsigned p = 0; p <= pos; p++)
      total += (global_weights[h][p] = exponential(global_weights[h][p] - best[h]));
    float inv_total = 1.0f / total;
    for (unsigned p = 0; p <= pos; p++)
      global_weights[h][p] *= inv_total;
    for (unsigned j = 0; j < n; j++)
      results[h * n + j] = 0;
  }
  // Decode each half value row once, then apply it to all heads with SIMD.
  uint16_t *v_cache = global_values[source / 5];
  for (unsigned p = 0; p <= pos; p++) {
    decode_fp16_row(global_value_row, global_at(v_cache, p), n);
    for (unsigned h = 0; h < heads; h++)
      axpy_f32(results + h * n, global_value_row, global_weights[h][p], n);
  }
}
__attribute__((target("avx512f"))) static void
softmax_tile_avx512(float (*tile_scores)[prefill_batch], unsigned tile_len,
                    unsigned count, float *max_s, float *sum_e,
                    float (*attended)[batch_stride], unsigned h_off, unsigned n,
                    int has_prev) {
#pragma clang fp contract(off)
  for (unsigned base = 0; base < count; base += 16) {
    __m512 tmax = _mm512_loadu_ps(max_s + base);
    for (unsigned t = 0; t < tile_len; t++)
      tmax = _mm512_max_ps(tmax, _mm512_load_ps(tile_scores[t] + base));
    if (has_prev) {
      __m512 alpha_v =
          exp16_avx512(_mm512_sub_ps(_mm512_loadu_ps(max_s + base), tmax));
      _mm512_storeu_ps(sum_e + base,
                       _mm512_mul_ps(_mm512_loadu_ps(sum_e + base), alpha_v));
      float alpha[16] __attribute__((aligned(64)));
      _mm512_store_ps(alpha, alpha_v);
      for (unsigned m = 0; m < 16; m++) {
        if (alpha[m] != 1.0f)
          scale_f32(attended[base + m] + h_off, alpha[m], n);
      }
    }
    _mm512_storeu_ps(max_s + base, tmax);
    __m512 se = _mm512_loadu_ps(sum_e + base);
    for (unsigned t = 0; t < tile_len; t++) {
      __m512 w = exp16_avx512(
          _mm512_sub_ps(_mm512_load_ps(tile_scores[t] + base), tmax));
      _mm512_store_ps(tile_scores[t] + base, w);
      se = _mm512_add_ps(se, w);
    }
    _mm512_storeu_ps(sum_e + base, se);
  }
}
__attribute__((target("avx512f"))) static void
softmax_tile_masked_avx512(float (*tile_scores)[prefill_batch],
                           unsigned tile_len, unsigned count, float *max_s,
                           float *sum_e, float (*attended)[batch_stride],
                           unsigned h_off, unsigned n, int has_prev) {
#pragma clang fp contract(off)
  const __m512 neg_thresh = _mm512_set1_ps(-1e29f);
  for (unsigned base = 0; base < count; base += 16) {
    __m512 prev_max = _mm512_loadu_ps(max_s + base);
    __m512 tmax = prev_max;
    for (unsigned t = 0; t < tile_len; t++)
      tmax = _mm512_max_ps(tmax, _mm512_load_ps(tile_scores[t] + base));
    if (has_prev) {
      __mmask16 had_prev =
          _mm512_cmp_ps_mask(prev_max, neg_thresh, _CMP_GT_OQ);
      __mmask16 rescale =
          _mm512_mask_cmp_ps_mask(had_prev, tmax, prev_max, _CMP_GT_OQ);
      __m512 alpha_v = _mm512_mask_mov_ps(
          _mm512_set1_ps(1.0f), rescale,
          exp16_avx512(_mm512_sub_ps(prev_max, tmax)));
      _mm512_storeu_ps(sum_e + base,
                       _mm512_mul_ps(_mm512_loadu_ps(sum_e + base), alpha_v));
      float alpha[16] __attribute__((aligned(64)));
      _mm512_store_ps(alpha, alpha_v);
      for (unsigned m = 0; m < 16; m++) {
        if (alpha[m] != 1.0f)
          scale_f32(attended[base + m] + h_off, alpha[m], n);
      }
    }
    _mm512_storeu_ps(max_s + base, tmax);
    __m512 se = _mm512_loadu_ps(sum_e + base);
    for (unsigned t = 0; t < tile_len; t++) {
      __m512 s = _mm512_load_ps(tile_scores[t] + base);
      __mmask16 valid = _mm512_cmp_ps_mask(s, neg_thresh, _CMP_GT_OQ);
      __m512 w =
          _mm512_maskz_mov_ps(valid, exp16_avx512(_mm512_sub_ps(s, tmax)));
      _mm512_store_ps(tile_scores[t] + base, w);
      se = _mm512_add_ps(se, w);
    }
    _mm512_storeu_ps(sum_e + base, se);
  }
}
__attribute__((target("avx2"))) static void
softmax_tile_avx2(float (*tile_scores)[prefill_batch], unsigned tile_len,
                  unsigned count, float *max_s, float *sum_e,
                  float (*attended)[batch_stride], unsigned h_off, unsigned n,
                  int has_prev) {
#pragma clang fp contract(off)
  for (unsigned base = 0; base < count; base += 8) {
    __m256 tmax = _mm256_loadu_ps(max_s + base);
    for (unsigned t = 0; t < tile_len; t++)
      tmax = _mm256_max_ps(tmax, _mm256_load_ps(tile_scores[t] + base));
    if (has_prev) {
      __m256 alpha_v =
          exp8_avx2(_mm256_sub_ps(_mm256_loadu_ps(max_s + base), tmax));
      _mm256_storeu_ps(sum_e + base,
                       _mm256_mul_ps(_mm256_loadu_ps(sum_e + base), alpha_v));
      float alpha[8] __attribute__((aligned(32)));
      _mm256_store_ps(alpha, alpha_v);
      for (unsigned m = 0; m < 8; m++) {
        if (alpha[m] != 1.0f)
          scale_f32(attended[base + m] + h_off, alpha[m], n);
      }
    }
    _mm256_storeu_ps(max_s + base, tmax);
    __m256 se = _mm256_loadu_ps(sum_e + base);
    for (unsigned t = 0; t < tile_len; t++) {
      __m256 w =
          exp8_avx2(_mm256_sub_ps(_mm256_load_ps(tile_scores[t] + base), tmax));
      _mm256_store_ps(tile_scores[t] + base, w);
      se = _mm256_add_ps(se, w);
    }
    _mm256_storeu_ps(sum_e + base, se);
  }
}
static void batch_score_heads(unsigned h0, unsigned h_count, unsigned b_lo,
                              unsigned b_hi, unsigned count, unsigned n,
                              const float *kp,
                              float tile_scores[4][16][prefill_batch],
                              unsigned t) {
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    if (use_avx512_vnni && b_lo == 0 && b_hi == count &&
        (count == 64 || count == 32 || count == 16)) {
      for (unsigned base = 0; base < count; base += 16) {
        dot16_f32_avx512((const float (*)[batch_stride])batch_q, h_off, base,
                         kp, n, tile_scores[hi][t] + base);
      }
    } else if (use_avx2 && b_lo == 0 && b_hi == count &&
               (count == 64 || count == 32 || count == 16 || count == 8)) {
      for (unsigned base = 0; base < count; base += 8) {
        dot8_f32_avx2(batch_q[base + 0] + h_off, batch_q[base + 1] + h_off,
                      batch_q[base + 2] + h_off, batch_q[base + 3] + h_off,
                      batch_q[base + 4] + h_off, batch_q[base + 5] + h_off,
                      batch_q[base + 6] + h_off, batch_q[base + 7] + h_off,
                      kp, n, tile_scores[hi][t] + base);
      }
    } else {
      for (unsigned b = b_lo; b < b_hi; b++)
        tile_scores[hi][t][b] = dot_f32(batch_q[b] + h_off, kp, n);
    }
  }
}
static void batch_axpy_heads(unsigned h0, unsigned h_count, unsigned b_lo,
                             unsigned b_hi, unsigned count, unsigned n,
                             const float *vp,
                             float tile_scores[4][16][prefill_batch],
                             unsigned t) {
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    if (use_avx512_vnni && b_lo == 0 && b_hi == count &&
        (count == 64 || count == 32 || count == 16)) {
      for (unsigned base = 0; base < count; base += 16) {
        axpy16_f32_avx512(batch_attended, h_off, base, vp,
                          tile_scores[hi][t] + base, n);
      }
    } else if (use_avx2 && b_lo == 0 && b_hi == count &&
               (count == 64 || count == 32 || count == 16 || count == 8)) {
      for (unsigned base = 0; base < count; base += 8) {
        axpy8_f32_avx2(batch_attended[base + 0] + h_off,
                       batch_attended[base + 1] + h_off,
                       batch_attended[base + 2] + h_off,
                       batch_attended[base + 3] + h_off,
                       batch_attended[base + 4] + h_off,
                       batch_attended[base + 5] + h_off,
                       batch_attended[base + 6] + h_off,
                       batch_attended[base + 7] + h_off, vp,
                       tile_scores[hi][t] + base, n);
      }
    } else {
      for (unsigned b = b_lo; b < b_hi; b++)
        axpy_f32(batch_attended[b] + h_off, vp, tile_scores[hi][t][b], n);
    }
  }
}
typedef enum {
  TILE_BOUNDARY_MASKED = 0,
  TILE_INTERIOR_FULL = 1,
} TileMaskKind;
static void global_softmax_tile_scalar(
    float tile_scores[16][prefill_batch], unsigned p0, unsigned tile_len,
    unsigned first_pos, unsigned count, float *max_s, float *sum_e,
    unsigned h_off, unsigned n) {
  for (unsigned b = 0; b < count; b++) {
    unsigned pos = first_pos + b;
    if (p0 > pos)
      continue;
    unsigned lane_len = pos - p0 + 1;
    if (lane_len > tile_len)
      lane_len = tile_len;
    float tmax = max_s[b];
    for (unsigned t = 0; t < lane_len; t++) {
      if (tile_scores[t][b] > tmax)
        tmax = tile_scores[t][b];
    }
    if (p0 > 0) {
      float alpha = exponential(max_s[b] - tmax);
      sum_e[b] *= alpha;
      scale_f32(batch_attended[b] + h_off, alpha, n);
    }
    max_s[b] = tmax;
    for (unsigned t = 0; t < lane_len; t++) {
      float w = exponential(tile_scores[t][b] - tmax);
      tile_scores[t][b] = w;
      sum_e[b] += w;
    }
  }
}
static void score_heads_tile_avx512(unsigned h0, unsigned h_count,
                                    unsigned count, unsigned tile_len,
                                    unsigned n, const float *const *k_ptrs,
                                    float (*tile_scores)[prefill_batch],
                                    unsigned tile_stride) {
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    float (*scores_hi)[prefill_batch] = tile_scores + hi * tile_stride;
    unsigned t = 0;
    for (; t + 4 <= tile_len; t += 4) {
      for (unsigned base = 0; base < count; base += 4)
        dot4x4_tile_avx512((const float (*)[batch_stride])batch_q, h_off, base,
                           k_ptrs, scores_hi, t, n);
    }
    for (; t < tile_len; t++) {
      for (unsigned base = 0; base < count; base += 16)
        dot16_f32_avx512((const float (*)[batch_stride])batch_q, h_off, base,
                         k_ptrs[t], n, scores_hi[t] + base);
    }
  }
}
static void axpy_heads_tile_avx512(unsigned h0, unsigned h_count,
                                   unsigned count, unsigned tile_len,
                                   unsigned n, const float *const *v_ptrs,
                                   const float (*tile_scores)[prefill_batch],
                                   unsigned tile_stride) {
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    const float (*scores_hi)[prefill_batch] = tile_scores + hi * tile_stride;
    for (unsigned base = 0; base < count; base += 16)
      axpy16_tile_avx512(batch_attended, h_off, base, v_ptrs, scores_hi,
                         tile_len, n);
  }
}
static void global_attention_batch_heads(unsigned source, unsigned h0,
                                         unsigned h_count, unsigned first_pos,
                                         unsigned count, unsigned n,
                                         float *row_buf) {
  float max_s[4][prefill_batch], sum_e[4][prefill_batch];
  float tile_kv[16][max_head] __attribute__((aligned(64)));
  const float *kv_ptrs[16];
  for (unsigned t = 0; t < 16; t++)
    kv_ptrs[t] = tile_kv[t];
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    for (unsigned b = 0; b < count; b++) {
      max_s[hi][b] = -1e30f;
      sum_e[hi][b] = 0.0f;
      float *out = batch_attended[b] + h_off;
      for (unsigned j = 0; j < n; j++)
        out[j] = 0.0f;
    }
  }
  uint16_t *k_cache = global_keys[source / 5];
  uint16_t *v_cache = global_values[source / 5];
  unsigned last_pos = first_pos + count - 1;
  for (unsigned p0 = 0; p0 <= last_pos; p0 += 16) {
    unsigned tile_len = last_pos - p0 + 1;
    if (tile_len > 16)
      tile_len = 16;
    TileMaskKind tile_kind = (p0 + tile_len - 1 <= first_pos)
                                 ? TILE_INTERIOR_FULL
                                 : TILE_BOUNDARY_MASKED;
    float tile_scores[4][16][prefill_batch] __attribute__((aligned(64)));
    if (use_avx512_vnni && (count == 64 || count == 32 || count == 16)) {
      for (unsigned t = 0; t < tile_len; t++)
        decode_fp16_row(tile_kv[t], global_at(k_cache, p0 + t), n);
      score_heads_tile_avx512(h0, h_count, count, tile_len, n, kv_ptrs,
                              tile_scores[0], 16);
      if (tile_kind == TILE_BOUNDARY_MASKED) {
        for (unsigned t = 0; t < tile_len; t++) {
          unsigned p = p0 + t;
          unsigned invalid_end = p > first_pos ? p - first_pos : 0;
          if (invalid_end > count)
            invalid_end = count;
          for (unsigned hi = 0; hi < h_count; hi++) {
            for (unsigned b = 0; b < invalid_end; b++)
              tile_scores[hi][t][b] = -1e30f;
          }
        }
        for (unsigned hi = 0; hi < h_count; hi++) {
          unsigned h_off = (h0 + hi) * n;
          softmax_tile_masked_avx512(tile_scores[hi], tile_len, count,
                                     max_s[hi], sum_e[hi], batch_attended,
                                     h_off, n, p0 > 0);
        }
      } else {
        for (unsigned hi = 0; hi < h_count; hi++) {
          unsigned h_off = (h0 + hi) * n;
          softmax_tile_avx512(tile_scores[hi], tile_len, count, max_s[hi],
                              sum_e[hi], batch_attended, h_off, n, p0 > 0);
        }
      }
      for (unsigned t = 0; t < tile_len; t++)
        decode_fp16_row(tile_kv[t], global_at(v_cache, p0 + t), n);
      axpy_heads_tile_avx512(h0, h_count, count, tile_len, n, kv_ptrs,
                             (const float (*)[prefill_batch])tile_scores[0],
                             16);
    } else if (tile_kind == TILE_INTERIOR_FULL) {
      for (unsigned t = 0; t < tile_len; t++) {
        decode_fp16_row(row_buf, global_at(k_cache, p0 + t), n);
        batch_score_heads(h0, h_count, 0, count, count, n, row_buf,
                          tile_scores, t);
      }
      for (unsigned hi = 0; hi < h_count; hi++) {
        unsigned h_off = (h0 + hi) * n;
        if (use_avx2 &&
            (count == 64 || count == 32 || count == 16 || count == 8)) {
          softmax_tile_avx2(tile_scores[hi], tile_len, count, max_s[hi],
                            sum_e[hi], batch_attended, h_off, n, p0 > 0);
        } else {
          global_softmax_tile_scalar(tile_scores[hi], p0, tile_len, first_pos,
                                     count, max_s[hi], sum_e[hi], h_off, n);
        }
      }
      for (unsigned t = 0; t < tile_len; t++) {
        decode_fp16_row(row_buf, global_at(v_cache, p0 + t), n);
        batch_axpy_heads(h0, h_count, 0, count, count, n, row_buf,
                         tile_scores, t);
      }
    } else {
      for (unsigned t = 0; t < tile_len; t++) {
        unsigned p = p0 + t;
        decode_fp16_row(row_buf, global_at(k_cache, p), n);
        unsigned first_lane = p > first_pos ? p - first_pos : 0;
        batch_score_heads(h0, h_count, first_lane, count, count, n, row_buf,
                          tile_scores, t);
      }
      for (unsigned hi = 0; hi < h_count; hi++) {
        unsigned h_off = (h0 + hi) * n;
        global_softmax_tile_scalar(tile_scores[hi], p0, tile_len, first_pos,
                                   count, max_s[hi], sum_e[hi], h_off, n);
      }
      for (unsigned t = 0; t < tile_len; t++) {
        unsigned p = p0 + t;
        decode_fp16_row(row_buf, global_at(v_cache, p), n);
        unsigned first_lane = p > first_pos ? p - first_pos : 0;
        batch_axpy_heads(h0, h_count, first_lane, count, count, n, row_buf,
                         tile_scores, t);
      }
    }
  }
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    for (unsigned b = 0; b < count; b++)
      scale_f32(batch_attended[b] + h_off, 1.0f / sum_e[hi][b], n);
  }
}
static void process_global_attention_batch_heads(void) {
  float row_buf[max_head] __attribute__((aligned(32)));
  unsigned group = ap_ga_group;
  for (;;) {
    unsigned h0 = __atomic_fetch_add(&ap_next, group, __ATOMIC_RELAXED);
    if (h0 >= heads)
      break;
    unsigned h_count = heads - h0;
    if (h_count > group)
      h_count = group;
    global_attention_batch_heads(ap_ga_source, h0, h_count, ap_ga_pos,
                                 ap_ga_count, ap_ga_n, row_buf);
  }
}
static void global_attention_batch(unsigned source, unsigned first_pos,
                                   unsigned count, unsigned n) {
  unsigned group = (ap_workers >= 3) ? 2 : 4;
  if (ap_workers) {
    ap_ga_source = source;
    ap_ga_n = n;
    ap_ga_pos = first_pos;
    ap_ga_count = count;
    ap_ga_group = group;
    run_ap_work(AP_WORK_GLOBAL_ATTN_BATCH_HEADS,
                process_global_attention_batch_heads);
    return;
  }
  for (unsigned h0 = 0; h0 < heads; h0 += group) {
    unsigned h_count = heads - h0;
    if (h_count > group)
      h_count = group;
    global_attention_batch_heads(source, h0, h_count, first_pos, count, n,
                                 global_key_row);
  }
}
static void local_attention_head(unsigned source, const float *qh,
                                 float *result, unsigned n, unsigned pos) {
  unsigned first = pos >= local_window ? pos - local_window + 1 : 0;
  float best = -1e30f;
  for (unsigned p = first; p <= pos; p++) {
    float dot = dot_f32(qh, key_at(source, p), n);
    scores[p] = dot;
    if (dot > best)
      best = dot;
  }
  float total = 0;
  for (unsigned p = first; p <= pos; p++)
    total += (scores[p] = exponential(scores[p] - best));
  float inv_total = 1.0f / total;
  for (unsigned j = 0; j < n; j++)
    result[j] = 0;
  for (unsigned p = first; p <= pos; p++)
    axpy_f32(result, value_at(source, p), scores[p] * inv_total, n);
}
static inline void local_tile_lane_bounds(unsigned p, unsigned first_pos,
                                          unsigned count, unsigned *b_lo,
                                          unsigned *b_hi) {
  *b_lo = p > first_pos ? p - first_pos : 0;
  unsigned hi = p + local_window > first_pos ? p + local_window - first_pos : 0;
  if (hi > count)
    hi = count;
  *b_hi = hi;
}
static void local_softmax_tile_scalar(
    float tile_scores[16][prefill_batch], unsigned p0, unsigned tile_len,
    unsigned first_pos, unsigned count, float *max_s, float *sum_e,
    unsigned char *seen, unsigned h_off, unsigned n) {
  for (unsigned b = 0; b < count; b++) {
    unsigned pos = first_pos + b;
    unsigned win_start = pos >= local_window ? pos - local_window + 1 : 0;
    unsigned lo = p0 > win_start ? p0 : win_start;
    unsigned tile_end = p0 + tile_len - 1;
    unsigned hi_p = tile_end < pos ? tile_end : pos;
    if (lo > hi_p)
      continue;
    unsigned t_lo = lo - p0, t_hi = hi_p - p0;
    float tmax = max_s[b];
    for (unsigned t = t_lo; t <= t_hi; t++) {
      if (tile_scores[t][b] > tmax)
        tmax = tile_scores[t][b];
    }
    if (seen[b]) {
      float alpha = exponential(max_s[b] - tmax);
      sum_e[b] *= alpha;
      scale_f32(batch_attended[b] + h_off, alpha, n);
    }
    max_s[b] = tmax;
    seen[b] = 1;
    for (unsigned t = t_lo; t <= t_hi; t++) {
      float w = exponential(tile_scores[t][b] - tmax);
      tile_scores[t][b] = w;
      sum_e[b] += w;
    }
  }
}
static void local_attention_batch_heads(unsigned source, unsigned h0,
                                        unsigned h_count, unsigned first_pos,
                                        unsigned count, unsigned n,
                                        int has_staged) {
  float max_s[4][prefill_batch], sum_e[4][prefill_batch];
  unsigned char seen[4][prefill_batch];
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    for (unsigned b = 0; b < count; b++) {
      max_s[hi][b] = -1e30f;
      sum_e[hi][b] = 0.0f;
      seen[hi][b] = 0;
      float *out = batch_attended[b] + h_off;
      for (unsigned j = 0; j < n; j++)
        out[j] = 0.0f;
    }
  }
  unsigned min_p =
      first_pos >= local_window ? first_pos - local_window + 1 : 0;
  unsigned last_pos = first_pos + count - 1;
  unsigned max_win_start =
      last_pos >= local_window ? last_pos - local_window + 1 : 0;
  if (use_avx512_vnni && (count == 64 || count == 32 || count == 16)) {
    float tile_scores[4][16][prefill_batch] __attribute__((aligned(64)));
    const float *k_ptrs[16], *v_ptrs[16];
    for (unsigned p0 = min_p; p0 <= last_pos; p0 += 16) {
      unsigned tile_len = last_pos - p0 + 1;
      if (tile_len > 16)
        tile_len = 16;
      TileMaskKind tile_kind =
          (p0 >= max_win_start && p0 + tile_len - 1 <= first_pos)
              ? TILE_INTERIOR_FULL
              : TILE_BOUNDARY_MASKED;
      for (unsigned t = 0; t < tile_len; t++) {
        unsigned p = p0 + t;
        k_ptrs[t] = (has_staged && p >= first_pos) ? batch_key[p - first_pos]
                                                   : key_at(source, p);
        v_ptrs[t] = (has_staged && p >= first_pos)
                        ? batch_value[p - first_pos]
                        : value_at(source, p);
      }
      score_heads_tile_avx512(h0, h_count, count, tile_len, n, k_ptrs,
                              tile_scores[0], 16);
      if (tile_kind == TILE_BOUNDARY_MASKED) {
        for (unsigned t = 0; t < tile_len; t++) {
          unsigned b_lo, b_hi;
          local_tile_lane_bounds(p0 + t, first_pos, count, &b_lo, &b_hi);
          for (unsigned hi = 0; hi < h_count; hi++) {
            for (unsigned b = 0; b < b_lo; b++)
              tile_scores[hi][t][b] = -1e30f;
            for (unsigned b = b_hi; b < count; b++)
              tile_scores[hi][t][b] = -1e30f;
          }
        }
        for (unsigned hi = 0; hi < h_count; hi++) {
          unsigned h_off = (h0 + hi) * n;
          softmax_tile_masked_avx512(tile_scores[hi], tile_len, count,
                                     max_s[hi], sum_e[hi], batch_attended,
                                     h_off, n, 1);
          for (unsigned b = 0; b < count; b++)
            seen[hi][b] = (max_s[hi][b] > -1e29f);
        }
      } else {
        for (unsigned hi = 0; hi < h_count; hi++) {
          unsigned h_off = (h0 + hi) * n;
          softmax_tile_avx512(tile_scores[hi], tile_len, count, max_s[hi],
                              sum_e[hi], batch_attended, h_off, n, seen[hi][0]);
          for (unsigned b = 0; b < count; b++)
            seen[hi][b] = 1;
        }
      }
      axpy_heads_tile_avx512(h0, h_count, count, tile_len, n, v_ptrs,
                             (const float (*)[prefill_batch])tile_scores[0],
                             16);
    }
  } else {
    float tile_scores[4][16][prefill_batch] __attribute__((aligned(64)));
    for (unsigned p0 = min_p; p0 <= last_pos; p0 += 16) {
      unsigned tile_len = last_pos - p0 + 1;
      if (tile_len > 16)
        tile_len = 16;
      TileMaskKind tile_kind =
          (p0 >= max_win_start && p0 + tile_len - 1 <= first_pos)
              ? TILE_INTERIOR_FULL
              : TILE_BOUNDARY_MASKED;
      if (tile_kind == TILE_INTERIOR_FULL) {
        for (unsigned t = 0; t < tile_len; t++) {
          unsigned p = p0 + t;
          const float *kp = (has_staged && p >= first_pos)
                                ? batch_key[p - first_pos]
                                : key_at(source, p);
          batch_score_heads(h0, h_count, 0, count, count, n, kp, tile_scores,
                            t);
        }
        for (unsigned hi = 0; hi < h_count; hi++) {
          unsigned h_off = (h0 + hi) * n;
          if (use_avx2 &&
              (count == 64 || count == 32 || count == 16 || count == 8)) {
            softmax_tile_avx2(tile_scores[hi], tile_len, count, max_s[hi],
                              sum_e[hi], batch_attended, h_off, n, seen[hi][0]);
            for (unsigned b = 0; b < count; b++)
              seen[hi][b] = 1;
          } else {
            local_softmax_tile_scalar(tile_scores[hi], p0, tile_len, first_pos,
                                      count, max_s[hi], sum_e[hi], seen[hi],
                                      h_off, n);
          }
        }
        for (unsigned t = 0; t < tile_len; t++) {
          unsigned p = p0 + t;
          const float *vp = (has_staged && p >= first_pos)
                                ? batch_value[p - first_pos]
                                : value_at(source, p);
          batch_axpy_heads(h0, h_count, 0, count, count, n, vp, tile_scores, t);
        }
      } else {
        for (unsigned t = 0; t < tile_len; t++) {
          unsigned p = p0 + t;
          const float *kp = (has_staged && p >= first_pos)
                                ? batch_key[p - first_pos]
                                : key_at(source, p);
          unsigned b_lo, b_hi;
          local_tile_lane_bounds(p, first_pos, count, &b_lo, &b_hi);
          batch_score_heads(h0, h_count, b_lo, b_hi, count, n, kp, tile_scores,
                            t);
        }
        for (unsigned hi = 0; hi < h_count; hi++) {
          unsigned h_off = (h0 + hi) * n;
          local_softmax_tile_scalar(tile_scores[hi], p0, tile_len, first_pos,
                                    count, max_s[hi], sum_e[hi], seen[hi],
                                    h_off, n);
        }
        for (unsigned t = 0; t < tile_len; t++) {
          unsigned p = p0 + t;
          const float *vp = (has_staged && p >= first_pos)
                                ? batch_value[p - first_pos]
                                : value_at(source, p);
          unsigned b_lo, b_hi;
          local_tile_lane_bounds(p, first_pos, count, &b_lo, &b_hi);
          batch_axpy_heads(h0, h_count, b_lo, b_hi, count, n, vp, tile_scores,
                           t);
        }
      }
    }
  }
  for (unsigned hi = 0; hi < h_count; hi++) {
    unsigned h_off = (h0 + hi) * n;
    for (unsigned b = 0; b < count; b++)
      scale_f32(batch_attended[b] + h_off, 1.0f / sum_e[hi][b], n);
  }
}
static void process_local_attention_batch_heads(void) {
  unsigned group = ap_ga_group;
  for (;;) {
    unsigned h0 = __atomic_fetch_add(&ap_next, group, __ATOMIC_RELAXED);
    if (h0 >= heads)
      break;
    unsigned h_count = heads - h0;
    if (h_count > group)
      h_count = group;
    local_attention_batch_heads(ap_ga_source, h0, h_count, ap_ga_pos,
                                ap_ga_count, ap_ga_n, ap_la_staged);
  }
}
static void local_attention_batch(unsigned source, unsigned first_pos,
                                  unsigned count, unsigned n, int has_staged) {
  unsigned group = (ap_workers >= 3) ? 2 : 4;
  if (ap_workers) {
    ap_ga_source = source;
    ap_ga_n = n;
    ap_ga_pos = first_pos;
    ap_ga_count = count;
    ap_ga_group = group;
    ap_la_staged = has_staged;
    run_ap_work(AP_WORK_LOCAL_ATTN_BATCH_HEADS,
                process_local_attention_batch_heads);
    return;
  }
  for (unsigned h0 = 0; h0 < heads; h0 += group) {
    unsigned h_count = heads - h0;
    if (h_count > group)
      h_count = group;
    local_attention_batch_heads(source, h0, h_count, first_pos, count, n,
                                has_staged);
  }
}
static void attention(unsigned il, unsigned pos, int cache_only) {
  Layer *l = layer + il;
  unsigned n = l->attn_q.rows / heads;
  int full = n == max_head;
  unsigned source = il < kv_layers ? il : (full ? 14 : 13);
  rms(normed, x, hidden, vector(l->attn_norm));

  float cos_t[max_head / 2], sin_t[max_head / 2];
  if (il == source || !cache_only)
    rope_table(cos_t, sin_t, n, pos, full);

  if (il == source) {
    float *k = q, *v = attended;
    matvec(l->attn_k, normed, k);
    if (l->attn_v.width) {
      if (l->attn_v.type == l->attn_k.type && l->attn_v.type != 30)
        matvec_prepared(l->attn_v, v);
      else
        matvec(l->attn_v, normed, v);
    } else {
      for (unsigned j = 0; j < n; j++)
        v[j] = k[j];
    }
    rms(v, v, n, 0);
    rms(k, k, n, vector(l->attn_k_norm));
    rope_apply(k, cos_t, sin_t, n);
    for (unsigned j = 0; j < n; j++) {
      if (source % 5 == 4) {
        global_at(global_keys[source / 5], pos)[j] = float_half(k[j]);
        global_at(global_values[source / 5], pos)[j] = float_half(v[j]);
      } else {
        key_at(source, pos)[j] = half_round(k[j]);
        value_at(source, pos)[j] = half_round(v[j]);
      }
    }
  }
  if (cache_only)
    return;
  if (il == source && l->attn_q.type == l->attn_k.type && l->attn_q.type != 30)
    matvec_prepared(l->attn_q, q);
  else
    matvec(l->attn_q, normed, q);
  if (source % 5 == 4) {
    for (unsigned h = 0; h < heads; h++) {
      float *qh = q + h * n;
      rms(qh, qh, n, vector(l->attn_q_norm));
      rope_apply(qh, cos_t, sin_t, n);
    }
    global_attention(source, q, attended, n, pos);
    matvec(l->attn_output, attended, tmp);
    rms(tmp, tmp, hidden, vector(l->post_attention_norm));
    for (unsigned j = 0; j < hidden; j++)
      x[j] += tmp[j];
    return;
  }
  for (unsigned h = 0; h < heads; h++) {
    float *qh = q + h * n, *result = attended + h * n;
    rms(qh, qh, n, vector(l->attn_q_norm));
    rope_apply(qh, cos_t, sin_t, n);
    local_attention_head(source, qh, result, n, pos);
  }
  matvec(l->attn_output, attended, tmp);
  rms(tmp, tmp, hidden, vector(l->post_attention_norm));
  for (unsigned j = 0; j < hidden; j++)
    x[j] += tmp[j];
}
static void forward(unsigned token, unsigned pos, int need_logits);
static float batch_rope_cos[prefill_batch][max_head / 2],
    batch_rope_sin[prefill_batch][max_head / 2];
static void q_norm_rope_batch_item(unsigned b, unsigned n, const float *q_norm) {
  for (unsigned h = 0; h < heads; h++) {
    float *qh = batch_q[b] + h * n;
    rms(qh, qh, n, q_norm);
    rope_apply(qh, batch_rope_cos[b], batch_rope_sin[b], n);
  }
}
static void process_q_norm_rope_batch(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= ap_batch_count)
      break;
    q_norm_rope_batch_item(b, ap_batch_width, ap_q_norm);
  }
}
static void attention_batch(unsigned il, unsigned first_pos, unsigned count,
                            int cache_only) {
  Layer *l = layer + il;
  unsigned n = l->attn_q.rows / heads;
  int full = n == max_head;
  unsigned source = il < kv_layers ? il : (full ? 14 : 13);
  {
    uint64_t t0 = rdtsc_now();
    for (unsigned b = 0; b < count; b++)
      rms(batch_normed[b], batch_x[b], hidden, vector(l->attn_norm));

    if (il == source || !cache_only)
      for (unsigned b = 0; b < count; b++)
        rope_table(batch_rope_cos[b], batch_rope_sin[b], n, first_pos + b, full);
    prof_norm_rope += rdtsc_now() - t0;
  }

  int q_computed = 0;
  if (il == source) {
    float (*k_buf)[batch_stride] = batch_tmp;
    if (count > 1 && l->attn_k.type != 30) {
      if (l->attn_k.width > batch_width)
        fail();
      Tensor ts[3];
      float (*outs[3])[batch_stride];
      unsigned njobs = 0;
      ts[njobs] = l->attn_k;
      outs[njobs++] = k_buf;
      if (l->attn_v.width && l->attn_v.type == l->attn_k.type) {
        ts[njobs] = l->attn_v;
        outs[njobs++] = batch_attended;
      }
      if (!cache_only && l->attn_q.type == l->attn_k.type) {
        ts[njobs] = l->attn_q;
        outs[njobs++] = batch_q;
        q_computed = 1;
      }
      if (njobs > 1) {
        prepare_batch_input(l->attn_k, batch_normed, count);
        matvec_batch_multi_prepared(njobs, ts, outs, count);
      } else {
        matvec_batch(l->attn_k, batch_normed, k_buf, count);
      }
      if (l->attn_v.width && l->attn_v.type != l->attn_k.type)
        matvec_batch(l->attn_v, batch_normed, batch_attended, count);
    } else {
      matvec_batch(l->attn_k, batch_normed, k_buf, count);
      if (l->attn_v.width)
        matvec_batch(l->attn_v, batch_normed, batch_attended, count);
    }
    if (!l->attn_v.width) {
      for (unsigned b = 0; b < count; b++)
        for (unsigned j = 0; j < n; j++)
          batch_attended[b][j] = k_buf[b][j];
    }
    uint64_t t0 = rdtsc_now();
    for (unsigned b = 0; b < count; b++) {
      unsigned pos = first_pos + b;
      rms(batch_attended[b], batch_attended[b], n, 0);
      rms(k_buf[b], k_buf[b], n, vector(l->attn_k_norm));
      rope_apply(k_buf[b], batch_rope_cos[b], batch_rope_sin[b], n);
      for (unsigned j = 0; j < n; j++) {
        if (source % 5 == 4) {
          global_at(global_keys[source / 5], pos)[j] =
              float_half(k_buf[b][j]);
          global_at(global_values[source / 5], pos)[j] =
              float_half(batch_attended[b][j]);
        } else {
          batch_key[b][j] = half_round(k_buf[b][j]);
          batch_value[b][j] = half_round(batch_attended[b][j]);
        }
      }
    }
    prof_norm_rope += rdtsc_now() - t0;
  }
  if (cache_only) {
    if (il == source && source % 5 != 4)
      for (unsigned b = 0; b < count; b++) {
        unsigned pos = first_pos + b;
        for (unsigned j = 0; j < n; j++) {
          key_at(source, pos)[j] = batch_key[b][j];
          value_at(source, pos)[j] = batch_value[b][j];
        }
      }
    return;
  }
  if (!q_computed) {
    if (il == source && l->attn_q.type == l->attn_k.type && l->attn_q.type != 30)
      matvec_batch_prepared(l->attn_q, batch_q, count);
    else
      matvec_batch(l->attn_q, batch_normed, batch_q, count);
  }
  {
    uint64_t t0 = rdtsc_now();
    if (ap_workers && count >= 8) {
      ap_batch_count = count;
      ap_batch_width = n;
      ap_q_norm = vector(l->attn_q_norm);
      run_ap_work(AP_WORK_Q_NORM_ROPE_BATCH, process_q_norm_rope_batch);
    } else {
      const float *q_norm = vector(l->attn_q_norm);
      for (unsigned b = 0; b < count; b++)
        q_norm_rope_batch_item(b, n, q_norm);
    }
    prof_norm_rope += rdtsc_now() - t0;
  }
  if (source % 5 == 4) {
    uint64_t t0 = rdtsc_now();
    global_attention_batch(source, first_pos, count, n);
    prof_global_attn += rdtsc_now() - t0;
  } else {
    // Keep local_keys/local_values untouched during local_attention_batch so
    // earlier lanes still see pre-wrap rows when the 512-slot ring wraps.
    uint64_t t0 = rdtsc_now();
    local_attention_batch(source, first_pos, count, n, il == source);
    prof_local_attn += rdtsc_now() - t0;
    if (il == source) {
      for (unsigned b = 0; b < count; b++) {
        unsigned pos = first_pos + b;
        for (unsigned j = 0; j < n; j++) {
          key_at(source, pos)[j] = batch_key[b][j];
          value_at(source, pos)[j] = batch_value[b][j];
        }
      }
    }
  }
  matvec_batch(l->attn_output, batch_attended, batch_tmp, count);
  {
    uint64_t t0 = rdtsc_now();
    for (unsigned b = 0; b < count; b++) {
      rms(batch_tmp[b], batch_tmp[b], hidden,
          vector(l->post_attention_norm));
      add_scaled_f32(batch_x[b], batch_tmp[b], 1.0f, hidden);
    }
    prof_norm_rope += rdtsc_now() - t0;
  }
}

static void gelu_mul_out(float *out, const float *gate, const float *other,
                         unsigned n) {
  if (use_avx512_vnni) {
    gelu_mul_out_avx512(out, gate, other, n);
    return;
  }
  if (use_avx2) {
    gelu_mul_out_avx2(out, gate, other, n);
    return;
  }
  for (unsigned j = 0; j < n; j++)
    out[j] = gelu(gate[j]) * other[j];
}
static void gelu_mul(float *up, const float *gate, unsigned n) {
  gelu_mul_out(up, gate, up, n);
}

static void process_gelu_mul_batch(void) {
  for (;;) {
    unsigned b = __atomic_fetch_add(&ap_next, 1, __ATOMIC_RELAXED);
    if (b >= ap_batch_count)
      break;
    gelu_mul(batch_up[b], batch_gate[b], ap_rows);
  }
}

static void forward_prefix_batch(const unsigned *tokens, unsigned first_pos,
                                 unsigned count) {
  if (count == 1) {
    forward(tokens[0], first_pos, 0);
    return;
  }
  for (unsigned b = 0; b < count; b++) {
    row_values(embeddings, tokens[b], batch_x[b]);
    for (unsigned j = 0; j < hidden; j++)
      batch_x[b][j] *= root(hidden);
    row_values(per_embeddings, tokens[b], batch_per_token[b]);
  }
  Tensor projection = per_projection;
  projection.rows = local * (kv_layers - 1);
  matvec_batch(projection, batch_x, batch_per_input, count);
  for (unsigned b = 0; b < count; b++)
    for (unsigned j = 0; j < projection.rows; j++)
      batch_per_input[b][j] /= root(hidden);

  for (unsigned il = 0; il < kv_layers; il++) {
    int cache_only = il + 1 == kv_layers;
    attention_batch(il, first_pos, count, cache_only);
    if (cache_only)
      return;
    Layer *l = layer + il;
    {
      uint64_t t0 = rdtsc_now();
      for (unsigned b = 0; b < count; b++) {
        float *part = batch_per_input[b] + il * local;
        rms(part, part, local, vector(per_norm));
        for (unsigned j = 0; j < local; j++)
          part[j] = (part[j] + root(local) *
                                    batch_per_token[b][il * local + j]) /
                    root(2);
        rms(batch_normed[b], batch_x[b], hidden, vector(l->ffn_norm));
      }
      prof_norm_rope += rdtsc_now() - t0;
    }
    if (l->ffn_up.type == l->ffn_gate.type && l->ffn_up.type != 30) {
      if (l->ffn_gate.width > batch_width)
        fail();
      prepare_batch_input(l->ffn_gate, batch_normed, count);
      matvec_batch_pair_prepared(l->ffn_gate, batch_gate, l->ffn_up, batch_up,
                                 count);
    } else {
      matvec_batch(l->ffn_gate, batch_normed, batch_gate, count);
      matvec_batch(l->ffn_up, batch_normed, batch_up, count);
    }
    {
      uint64_t t0 = rdtsc_now();
      if (use_avx2 && ap_workers && count >= 4 && l->ffn_up.rows >= 1024) {
        ap_batch_count = count;
        ap_rows = l->ffn_up.rows;
        run_ap_work(AP_WORK_GELU_MUL_BATCH, process_gelu_mul_batch);
      } else {
        for (unsigned b = 0; b < count; b++)
          gelu_mul(batch_up[b], batch_gate[b], l->ffn_up.rows);
      }
      prof_gelu += rdtsc_now() - t0;
    }
    matvec_batch(l->ffn_down, batch_up, batch_tmp, count);
    {
      uint64_t t0 = rdtsc_now();
      for (unsigned b = 0; b < count; b++) {
        rms(batch_tmp[b], batch_tmp[b], hidden, vector(l->post_ffw_norm));
        add_scaled_f32(batch_x[b], batch_tmp[b], 1.0f, hidden);
      }
      prof_norm_rope += rdtsc_now() - t0;
    }
    matvec_batch(l->inp_gate, batch_x, batch_gate, count);
    {
      uint64_t t0 = rdtsc_now();
      for (unsigned b = 0; b < count; b++) {
        const float *part = batch_per_input[b] + il * local;
        gelu_mul_out(batch_gate[b], batch_gate[b], part, local);
      }
      prof_gelu += rdtsc_now() - t0;
    }
    matvec_batch(l->proj, batch_gate, batch_tmp, count);
    {
      uint64_t t0 = rdtsc_now();
      float layer_scale = vector(l->layer_output_scale)[0];
      for (unsigned b = 0; b < count; b++) {
        rms(batch_tmp[b], batch_tmp[b], hidden, vector(l->post_norm));
        add_scaled_f32(batch_x[b], batch_tmp[b], layer_scale, hidden);
      }
      prof_norm_rope += rdtsc_now() - t0;
    }
  }
}
static void forward(unsigned token, unsigned pos, int need_logits) {
  row_values(embeddings, token, x);
  for (unsigned j = 0; j < hidden; j++)
    x[j] *= root(hidden);
  row_values(per_embeddings, token, per_token);

  // Later layers reuse earlier keys and values. Only the last prompt token
  // needs their output to predict the next token.
  unsigned depth = need_logits ? layers : kv_layers;
  Tensor projection = per_projection;
  projection.rows = local * (need_logits ? layers : kv_layers - 1);
  matvec(projection, x, per_input);
  for (unsigned j = 0; j < projection.rows; j++)
    per_input[j] /= root(hidden);
  for (unsigned il = 0; il < depth; il++) {
    int cache_only = !need_logits && il + 1 == depth;
    attention(il, pos, cache_only);
    if (cache_only)
      return;
    Layer *l = layer + il;
    float *part = per_input + il * local;
    rms(part, part, local, vector(per_norm));
    for (unsigned j = 0; j < local; j++)
      part[j] = (part[j] + root(local) * per_token[il * local + j]) / root(2);

    rms(normed, x, hidden, vector(l->ffn_norm));
    matvec(l->ffn_gate, normed, gate);
    if (l->ffn_up.type == l->ffn_gate.type && l->ffn_up.type != 30)
      matvec_prepared(l->ffn_up, up);
    else
      matvec(l->ffn_up, normed, up);
    gelu_mul(up, gate, l->ffn_up.rows);
    matvec(l->ffn_down, up, tmp);
    rms(tmp, tmp, hidden, vector(l->post_ffw_norm));
    for (unsigned j = 0; j < hidden; j++)
      x[j] += tmp[j];
    matvec(l->inp_gate, x, gate);
    gelu_mul_out(gate, gate, part, local);
    matvec(l->proj, gate, tmp);
    rms(tmp, tmp, hidden, vector(l->post_norm));
    for (unsigned j = 0; j < hidden; j++)
      x[j] = (x[j] + tmp[j]) * vector(l->layer_output_scale)[0];
  }
}
// Gemma 4 stop tokens from the pinned vocabulary, matching llama-vocab.cpp.
static int end_of_generation(unsigned id) {
  return id == 1 /* <eos> */ || id == 50 /* <|tool_response> */ ||
         id == 106 /* <turn|> */;
}
static float final_logit(float value) {
  if (!final_softcap)
    return value;
  float scaled = value / final_softcap;
  if (scaled > 10)
    return final_softcap;
  if (scaled < -10)
    return -final_softcap;
  float e = exponential(2 * scaled);
  return final_softcap * ((e - 1) / (e + 1));
}
static unsigned greedy(int ignore_eos, int sampler) {
  rms(normed, x, hidden, vector(output_norm));
  float best = -1e30f;
  unsigned id = 0;
  prepare_input(embeddings, normed);
  parallel_rows(embeddings, vocab_logits);
  // The final tanh softcap is monotone and preserves the greedy ordering.
  for (unsigned j = 0; j < vocab; j++) {
    float score = vocab_logits[j];
    if (sampler) {
      score = final_logit(score);
      SAMPLER_LOGITS[j] =
          ignore_eos && end_of_generation(j) ? -1e30f : score;
    }
    if (score > best && !(ignore_eos && end_of_generation(j))) {
      best = score;
      id = j;
    }
  }
  if (sampler) {
    *SAMPLER_SYNC = 0xffffffffu;
    __asm__ volatile("mfence" ::: "memory");
    print("sample\n");
    do {
      id = *SAMPLER_SYNC;
      __asm__ volatile("pause" ::: "memory");
    } while (id == 0xffffffffu);
    if (id >= vocab || (ignore_eos && end_of_generation(id))) {
      print(id >= vocab ? "guest invalid sampler token id\n"
                        : "guest sampler returned forbidden end token\n");
      fail();
    }
  }
  return id;
}
static unsigned decimal(const char **str) {
  const char *s = *str;
  unsigned n = 0;
  if (*s < '0' || *s > '9')
    fail();
  while (*s >= '0' && *s <= '9') {
    if (n > vocab)
      fail();
    n = n * 10 + (*s++ - '0');
  }
  *str = s;
  return n;
}
typedef enum {
  GUEST_PHASE_BOOT = 0,
  GUEST_PHASE_PARSE_CMDLINE,
  GUEST_PHASE_INIT_CACHE_AND_SMP,
  GUEST_PHASE_RESTORE_CHECKPOINT,
  GUEST_PHASE_PREFILL_PREFIX,
  GUEST_PHASE_DECODE,
  GUEST_PHASE_DONE,
} GuestPhase;

void gemma_main(unsigned magic, const unsigned *info) {
  GuestPhase phase = GUEST_PHASE_BOOT;
  const char *s = 0;
  unsigned count = 0;
  unsigned ignore_eos = 0;
  unsigned requested_vcpus = 0;
  unsigned prompt_count = 0;
  size_t cache_bytes = 0;
  size_t checkpoint_offset = 0;
  int checkpoint_saved = 0;
  unsigned pos = 0;
  const unsigned checkpoint_stride = 1024;
  unsigned next_checkpoint = 0;

  while (phase != GUEST_PHASE_DONE) {
    switch (phase) {
    case GUEST_PHASE_BOOT: {
      if (magic != 0x2badb002 || !(info[0] & 4))
        fail();
      unsigned leaf = 1, features;
      __asm__("cpuid" : "+a"(leaf), "=c"(features) : : "ebx", "edx");
      if (!(features & (1u << 9))) {
        print("Gemma needs SSSE3\n");
        stop(1);
      }
      s = (const char *)info[4];
      while (*s && *s != '=')
        s++;
      if (*s++ != '=')
        fail();
      index_model();
      use_avx2 = enable_avx2();
      init_half();
      print("Gemma weights ready\n");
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
      if (*s || sampler_enabled > 1 || ignore_eos > 1 || !count ||
          count > context || !active_context || active_context > context)
        fail();
      phase = GUEST_PHASE_INIT_CACHE_AND_SMP;
      break;
    }
    case GUEST_PHASE_INIT_CACHE_AND_SMP: {
      if (!count || !active_context || active_context > context)
        fail();
      cache_bytes = (size_t)CACHE_GLOBAL_BYTES(active_context);
      size_t checkpoint_bytes = sizeof(local_keys) + sizeof(local_values);
      uint64_t cache_end = CACHE_ALIAS_END;
      if (CACHE_STORAGE_BASE + cache_bytes + checkpoint_bytes > cache_end)
        fail();
      uintptr_t cache_at_address = (uintptr_t)CACHE_STORAGE_BASE;
      size_t cache_per_array =
          (size_t)active_context * max_head * sizeof(uint16_t);
      for (unsigned i = 0; i < global_layers; i++) {
        global_keys[i] = (uint16_t *)cache_at_address;
        cache_at_address += cache_per_array;
        global_values[i] = (uint16_t *)cache_at_address;
        cache_at_address += cache_per_array;
      }
      start_aps(requested_vcpus);
      fault_dense_weights();
      s = (const char *)TOKEN_BASE;
      prompt_count = 0;
      const char *scan = s;
      for (;;) {
        unsigned token = decimal(&scan);
        if (token >= vocab)
          fail();
        prompt_count++;
        if (*scan != ',')
          break;
        scan++;
      }
      if (*scan || prompt_count > active_context ||
          count > active_context - prompt_count + 1)
        fail();
      if ((reuse_checkpoint % 128) || (save_checkpoint % 128) ||
          reuse_checkpoint > prompt_count - 1 ||
          save_checkpoint > prompt_count - 1 ||
          reuse_checkpoint > save_checkpoint)
        fail();
      checkpoint_offset = cache_bytes;
      checkpoint_saved =
          reuse_checkpoint && reuse_checkpoint == save_checkpoint;
      pos = 0;
      next_checkpoint = reuse_checkpoint + checkpoint_stride;
      if (next_checkpoint > save_checkpoint)
        next_checkpoint = save_checkpoint;
      if (reuse_checkpoint > 0) {
        phase = GUEST_PHASE_RESTORE_CHECKPOINT;
      } else {
        __atomic_store_n(CACHE_MARKER, 0, __ATOMIC_RELEASE);
        phase = GUEST_PHASE_PREFILL_PREFIX;
      }
      break;
    }
    case GUEST_PHASE_RESTORE_CHECKPOINT: {
      if (!reuse_checkpoint || reuse_checkpoint >= prompt_count ||
          (reuse_checkpoint % 128) || !s)
        fail();
      if (__atomic_load_n(CACHE_MARKER, __ATOMIC_ACQUIRE) != reuse_checkpoint)
        fail();
      local_checkpoint(1, checkpoint_offset);
      print("cache restored: ");
      number(reuse_checkpoint);
      put('\n');
      if (reuse_checkpoint == save_checkpoint) {
        print("cache saved: ");
        number(save_checkpoint);
        put('\n');
      }
      while (pos < reuse_checkpoint) {
        (void)decimal(&s);
        if (*s != ',')
          fail();
        s++;
        pos++;
      }
      phase = GUEST_PHASE_PREFILL_PREFIX;
      break;
    }
    case GUEST_PHASE_PREFILL_PREFIX: {
      if (!s || pos >= prompt_count || pos > active_context)
        fail();
      prof_matvec = 0;
      prof_global_attn = 0;
      prof_local_attn = 0;
      prof_prep = 0;
      prof_gelu = 0;
      prof_norm_rope = 0;
      uint64_t prefill_t0 = rdtsc_now();
      while (pos + 1 < prompt_count) {
        unsigned batch_tokens[prefill_batch];
        unsigned end = prompt_count - 1;
        if (!checkpoint_saved && next_checkpoint > pos && next_checkpoint < end)
          end = next_checkpoint;
        unsigned rem = end - pos;
        unsigned n =
            rem >= 64 ? 64 : rem >= 32 ? 32 : rem >= 16 ? 16 : rem >= 8 ? 8 : rem;
        for (unsigned i = 0; i < n; i++) {
          batch_tokens[i] = decimal(&s);
          if (batch_tokens[i] >= vocab || *s != ',')
            fail();
          s++;
        }
        forward_prefix_batch(batch_tokens, pos, n);
        pos += n;
        if (pos == next_checkpoint && !checkpoint_saved) {
          // A disconnect can stop the VM during the copy. Zero means incomplete.
          __atomic_store_n(CACHE_MARKER, 0, __ATOMIC_SEQ_CST);
          local_checkpoint(0, checkpoint_offset);
          __atomic_store_n(CACHE_MARKER, pos, __ATOMIC_RELEASE);
          checkpoint_saved = pos == save_checkpoint;
          next_checkpoint = save_checkpoint - pos > checkpoint_stride
                                ? pos + checkpoint_stride
                                : save_checkpoint;
          print("cache saved: ");
          number(pos);
          put('\n');
        }
      }
      if (pos != prompt_count - 1)
        fail();
      prof_prefill_total = rdtsc_now() - prefill_t0;
      if (prof_prefill_total > 0) {
        print("PROFILE: matvec=");
        number((unsigned)((prof_matvec * 1000) / prof_prefill_total));
        print(" global=");
        number((unsigned)((prof_global_attn * 1000) / prof_prefill_total));
        print(" swa=");
        number((unsigned)((prof_local_attn * 1000) / prof_prefill_total));
        print(" prep=");
        number((unsigned)((prof_prep * 1000) / prof_prefill_total));
        print(" gelu=");
        number((unsigned)((prof_gelu * 1000) / prof_prefill_total));
        print(" norm=");
        number((unsigned)((prof_norm_rope * 1000) / prof_prefill_total));
        put('\n');
      }
      phase = GUEST_PHASE_DECODE;
      break;
    }
    case GUEST_PHASE_DECODE: {
      if (!s || pos != prompt_count - 1 || pos >= context)
        fail();
      if (save_checkpoint && !checkpoint_saved)
        fail();
      unsigned final_token = decimal(&s);
      if (final_token >= vocab || *s)
        fail();
      forward(final_token, pos++, 1);
      if (count > context - pos + 1)
        fail();
      for (unsigned i = 0; i < count; i++) {
        unsigned id = greedy(ignore_eos, sampler_enabled);
        print("token ");
        number(id);
        put('\n');
        if (end_of_generation(id))
          break;
        if (i + 1 < count) {
          forward(id, pos++, 1);
        }
      }
      phase = GUEST_PHASE_DONE;
      break;
    }
    case GUEST_PHASE_DONE:
    default:
      fail();
    }
  }
  stop_aps();
  // QEMU returns (value << 1) | 1. Reserve 33 for a completed inference.
  stop(16);
}
