#ifndef AIAH_METAL_KERNEL_CONFIG_H
#define AIAH_METAL_KERNEL_CONFIG_H

// Compile-time model-family selection. Only the active family and its required
// quantization / layer primitives are compiled into the guest ELF (paired with
// -ffunction-sections -fdata-sections -Wl,--gc-sections for zero dead code).
//
// See scripts/boot/metal/kernel/README.md for the Qwen vs. Gemma comparison,
// 64-bit guest memory map, and the 9-symbol contract required to add a new
// model family (MODEL_CONTEXT, vocab_logits, model_vocab_size,
// model_end_of_generation, model_index, model_init_cache, model_fault_weights,
// model_checkpoint, model_forward).
#define AIAH_MODEL_QWEN35 1
#define AIAH_MODEL_GEMMA4 2
#define AIAH_MODEL_MOE 3

#ifndef AIAH_MODEL_FAMILY
#define AIAH_MODEL_FAMILY AIAH_MODEL_QWEN35
#endif

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#define AIAH_MODEL_NAME "Qwen3.5-4B"
#define AIAH_ENABLE_Q6_K 1
#define AIAH_ENABLE_Q5_K 1
#define AIAH_ENABLE_Q4_K 1
#define AIAH_ENABLE_Q8_0 1
#define AIAH_ENABLE_Q4_0 0
#define AIAH_ENABLE_BF16 0
#define AIAH_ENABLE_DELTANET 1
#define AIAH_ENABLE_GQA_GATED 1
#define AIAH_ENABLE_GQA_SWA 0
#define AIAH_ENABLE_PLE 0
#define AIAH_ENABLE_SWIGLU 1
#define AIAH_ENABLE_GEGLU 0
#define AIAH_ENABLE_PARTIAL_ROPE 1
#define AIAH_ENABLE_MOE 0
#define AIAH_ENABLE_BATCH_PREFILL 1
#define AIAH_PREFILL_BATCH 128
#ifndef AIAH_ENABLE_LEGACY_DRAFT
#define AIAH_ENABLE_LEGACY_DRAFT 0
#endif
#define AIAH_EOS_ID_0 248044u
#define AIAH_EOS_ID_1 248046u
#define AIAH_THINK_START_ID 248068u
#define AIAH_THINK_END_ID 248069u
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#define AIAH_MODEL_NAME "Gemma 4 E2B"
#define AIAH_ENABLE_Q6_K 0
#define AIAH_ENABLE_Q5_K 0
#define AIAH_ENABLE_Q4_K 0
#define AIAH_ENABLE_Q8_0 1
#define AIAH_ENABLE_Q4_0 1
#define AIAH_ENABLE_BF16 1
#define AIAH_ENABLE_DELTANET 0
#define AIAH_ENABLE_GQA_GATED 0
#define AIAH_ENABLE_GQA_SWA 1
#define AIAH_ENABLE_PLE 1
#define AIAH_ENABLE_SWIGLU 0
#define AIAH_ENABLE_GEGLU 1
#define AIAH_ENABLE_PARTIAL_ROPE 0
#define AIAH_ENABLE_MOE 0
#define AIAH_ENABLE_BATCH_PREFILL 1
#define AIAH_PREFILL_BATCH 32
#define AIAH_EOS_ID_0 1u
#define AIAH_EOS_ID_1 50u
#define AIAH_EOS_ID_2 106u
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_MOE
#define AIAH_MODEL_NAME "OLMoE-1B-7B / Qwen3-MoE"
#define AIAH_ENABLE_Q6_K 1
#define AIAH_ENABLE_Q5_K 1
#define AIAH_ENABLE_Q4_K 1
#define AIAH_ENABLE_Q8_0 1
#define AIAH_ENABLE_Q4_0 1
#define AIAH_ENABLE_BF16 0
#define AIAH_ENABLE_DELTANET 0
#define AIAH_ENABLE_GQA_GATED 0
#define AIAH_ENABLE_GQA_SWA 0
#define AIAH_ENABLE_PLE 0
#define AIAH_ENABLE_SWIGLU 1
#define AIAH_ENABLE_GEGLU 0
#define AIAH_ENABLE_PARTIAL_ROPE 0
#define AIAH_ENABLE_MOE 1
#define AIAH_ENABLE_BATCH_PREFILL 1
#define AIAH_PREFILL_BATCH 64
#define AIAH_EOS_ID_0 50279u
#define AIAH_EOS_ID_1 151645u
#define AIAH_EOS_ID_2 151643u
#else
#error "Unsupported AIAH_MODEL_FAMILY"
#endif

#ifndef AIAH_ENABLE_MOE
#define AIAH_ENABLE_MOE 0
#endif

static inline __attribute__((always_inline)) int
aiah_is_eos_id(unsigned id) {
#ifdef AIAH_EOS_ID_2
  return id == AIAH_EOS_ID_0 || id == AIAH_EOS_ID_1 || id == AIAH_EOS_ID_2;
#else
  return id == AIAH_EOS_ID_0 || id == AIAH_EOS_ID_1;
#endif
}

static inline __attribute__((always_inline)) unsigned
aiah_eos_tile_mask(unsigned r_base, unsigned width) {
  unsigned mask = 0u;
  if (AIAH_EOS_ID_0 >= r_base && AIAH_EOS_ID_0 < r_base + width)
    mask |= 1u << (AIAH_EOS_ID_0 - r_base);
  if (AIAH_EOS_ID_1 >= r_base && AIAH_EOS_ID_1 < r_base + width)
    mask |= 1u << (AIAH_EOS_ID_1 - r_base);
#ifdef AIAH_EOS_ID_2
  if (AIAH_EOS_ID_2 >= r_base && AIAH_EOS_ID_2 < r_base + width)
    mask |= 1u << (AIAH_EOS_ID_2 - r_base);
#endif
  return mask;
}

// GGML tensor type IDs used across supported model families.
enum {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q5_K = 13,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_BF16 = 30,
  GGML_TYPE_Q6_K_TILE4 = 128,
  GGML_TYPE_Q4_0_4X8 = 129
};

// Optional 5-TU parallel compilation support (A7 + Round 32B AMX):
// When AIAH_MULTI_TU == 0 (gemma4, host C tests, single-TU builds), all symbols
// stay `static` and compile in one TU. When AIAH_MULTI_TU == 1, release.mts
// compiles quant_avx512.c, quant_amx.c, quant_avx2.c, qwen35_tu.c, and main.c
// concurrently.
#ifndef AIAH_MULTI_TU
#define AIAH_MULTI_TU 0
#endif

#if AIAH_MULTI_TU
#ifndef AIAH_TU_MAIN
#define AIAH_TU_MAIN 0
#endif
#ifndef AIAH_TU_QUANT_AVX512
#define AIAH_TU_QUANT_AVX512 0
#endif
#ifndef AIAH_TU_QUANT_AMX
#define AIAH_TU_QUANT_AMX 0
#endif
#ifndef AIAH_TU_QUANT_AVX2
#define AIAH_TU_QUANT_AVX2 0
#endif
#ifndef AIAH_TU_QWEN35
#define AIAH_TU_QWEN35 0
#endif
#define AIAH_API
#define AIAH_DEF_MAIN AIAH_TU_MAIN
#define AIAH_DEF_AVX512 AIAH_TU_QUANT_AVX512
#define AIAH_DEF_AMX AIAH_TU_QUANT_AMX
#define AIAH_DEF_AVX2 AIAH_TU_QUANT_AVX2
#define AIAH_DEF_QWEN35 AIAH_TU_QWEN35
#else
#ifdef AIAH_HOST_TEST
#define AIAH_API static __attribute__((unused))
#else
#define AIAH_API static
#endif
#define AIAH_DEF_MAIN 1
#define AIAH_DEF_AVX512 1
#define AIAH_DEF_AMX 1
#define AIAH_DEF_AVX2 1
#define AIAH_DEF_QWEN35 1
#endif

#endif
