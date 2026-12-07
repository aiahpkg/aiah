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

#ifndef AIAH_MODEL_FAMILY
#define AIAH_MODEL_FAMILY AIAH_MODEL_QWEN35
#endif

#if AIAH_MODEL_FAMILY == AIAH_MODEL_QWEN35
#define AIAH_MODEL_NAME "Qwen3.5-4B"
#define AIAH_ENABLE_Q6_K 1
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
#define AIAH_ENABLE_BATCH_PREFILL 1
#define AIAH_PREFILL_BATCH 128
#ifndef AIAH_ENABLE_LEGACY_DRAFT
#define AIAH_ENABLE_LEGACY_DRAFT 0
#endif
#elif AIAH_MODEL_FAMILY == AIAH_MODEL_GEMMA4
#define AIAH_MODEL_NAME "Gemma 4 E2B"
#define AIAH_ENABLE_Q6_K 0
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
#define AIAH_ENABLE_BATCH_PREFILL 0
#define AIAH_PREFILL_BATCH 1
#else
#error "Unsupported AIAH_MODEL_FAMILY"
#endif

// GGML tensor type IDs used across supported model families.
enum {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_BF16 = 30
};

// Optional 4-TU parallel compilation support (A7):
// When AIAH_MULTI_TU == 0 (gemma4, host C tests, single-TU builds), all symbols
// stay `static` and compile in one TU. When AIAH_MULTI_TU == 1, release.mts
// compiles quant_avx512.c, quant_avx2.c, qwen35_tu.c, and main.c concurrently.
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
#ifndef AIAH_TU_QUANT_AVX2
#define AIAH_TU_QUANT_AVX2 0
#endif
#ifndef AIAH_TU_QWEN35
#define AIAH_TU_QWEN35 0
#endif
#define AIAH_API
#define AIAH_DEF_MAIN AIAH_TU_MAIN
#define AIAH_DEF_AVX512 AIAH_TU_QUANT_AVX512
#define AIAH_DEF_AVX2 AIAH_TU_QUANT_AVX2
#define AIAH_DEF_QWEN35 AIAH_TU_QWEN35
#else
#define AIAH_API static
#define AIAH_DEF_MAIN 1
#define AIAH_DEF_AVX512 1
#define AIAH_DEF_AVX2 1
#define AIAH_DEF_QWEN35 1
#endif

#endif
