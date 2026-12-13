#ifndef AIAH_METAL_LAYOUT_H
#define AIAH_METAL_LAYOUT_H

#include <stdint.h>

#define CACHE_PAGE_BYTES 4096ULL
#define LOW_RAM_BYTES (64ULL * 1024ULL * 1024ULL)
#define LOW_RAM_BELOW_4G (2048ULL * 1024ULL * 1024ULL)
#define HIGH_MODEL_BASE 0x100000000ULL
#define MODEL_MAX_BYTES (12ULL * 1024ULL * 1024ULL * 1024ULL)

#ifndef MODEL_BASE
#define MODEL_BASE HIGH_MODEL_BASE
#endif

// Companion draft/MTP model weights and runtime cache live in identity-mapped
// high memory above the 4..16 GiB (12 GiB) primary model window:
//   16..17 GiB (0x400000000): read-only draft/MTP model weights (up to 1 GiB)
//   17..18 GiB (0x440000000): writable draft/MTP KV cache, DeltaNet state & slots
#define DRAFT_MODEL_BASE 0x400000000ULL
#define DRAFT_CACHE_BASE 0x440000000ULL
#define DRAFT_CACHE_BYTES 0x40000000ULL

// Writable cache/state RAM sits directly after the 64 MiB kernel/sampler region
// in identity-mapped low RAM (64 MiB .. 2 GiB = 1984 MiB), avoiding the 3..4 GiB
// PCI/xAPIC hole completely while read-only model weights live above 4 GiB.
#define CACHE_BASE LOW_RAM_BYTES
#ifndef CACHE_MAP_BYTES
#define CACHE_MAP_BYTES (LOW_RAM_BELOW_4G - LOW_RAM_BYTES)
#endif

_Static_assert(CACHE_BASE + CACHE_MAP_BYTES <= LOW_RAM_BELOW_4G,
               "Cache region must stay within identity-mapped low RAM");
_Static_assert(MODEL_BASE >= HIGH_MODEL_BASE,
               "Model weights must map above the 4 GiB PCI hole");
_Static_assert(MODEL_BASE + MODEL_MAX_BYTES == DRAFT_MODEL_BASE,
               "Draft model must immediately follow the 4..16 GiB primary model window");
_Static_assert(DRAFT_CACHE_BASE == DRAFT_MODEL_BASE + 0x40000000ULL,
               "Draft cache must immediately follow the 1 GiB draft model window");

#define CACHE_MARKER ((volatile uint32_t *)(uintptr_t)CACHE_BASE)
#define CACHE_STORAGE_BASE (CACHE_BASE + CACHE_PAGE_BYTES)
#define CACHE_ALIAS_END (CACHE_BASE + (uint64_t)CACHE_MAP_BYTES)

#ifndef AIAH_MODEL_FAMILY
#define AIAH_MODEL_FAMILY 1
#endif

#if AIAH_MODEL_FAMILY == 1
// Qwen3.5-4B: 8 full-attention layers * 2 (K+V) * 4 kv_heads * 256 head_dim * 2B (fp16)
#define CACHE_GLOBAL_BYTES(context)                                            \
  ((uint64_t)(context) * 1024ULL * 2ULL * 8ULL * 2ULL)
#elif AIAH_MODEL_FAMILY == 3
// OLMoE-1B-7B: 16 full-attention layers * 2 (K+V) * 16 kv_heads * 128 head_dim * 2B (fp16)
#define CACHE_GLOBAL_BYTES(context)                                            \
  ((uint64_t)(context) * 2048ULL * 2ULL * 16ULL * 2ULL)
#else
// Gemma 4 E2B: 3 global layers * 2 (K+V) * 1 kv_head * 512 head_dim * 2B (fp16)
#define CACHE_GLOBAL_BYTES(context)                                            \
  ((uint64_t)(context) * 512ULL * 2ULL * 3ULL * 2ULL)
#endif

#endif
