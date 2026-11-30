#ifndef AIAH_METAL_LAYOUT_H
#define AIAH_METAL_LAYOUT_H

#include <stdint.h>

#define CACHE_PAGE_BYTES 4096ULL
#define CACHE_ALIAS_BASE 0xc0000000ULL
#ifndef CACHE_MAP_BYTES
#define CACHE_MAP_BYTES (400ULL * 2ULL * 1024ULL * 1024ULL)
#endif

// The first 512 MiB maps above 4 GiB. Remaining pages use spare low RAM
// after the model, leaving the final 2 MiB below the PCI hole to firmware.
#define CACHE_BASE CACHE_ALIAS_BASE
_Static_assert(CACHE_LOW_START >= MODEL_BASE + (uint64_t)MODEL_BYTES &&
                   CACHE_LOW_START + CACHE_MAP_BYTES - (RAM_BYTES - CACHE_ALIAS_BASE)
                       <= CACHE_ALIAS_BASE - 2 * 1024 * 1024,
               "Cache pages must avoid weights and firmware-owned memory");
#define CACHE_MARKER ((volatile uint32_t *)(uintptr_t)CACHE_BASE)
#define CACHE_STORAGE_BASE (CACHE_BASE + CACHE_PAGE_BYTES)
#define CACHE_ALIAS_END (CACHE_ALIAS_BASE + (uint64_t)CACHE_MAP_BYTES)
#define CACHE_GLOBAL_BYTES(context)                                           \
  ((uint64_t)(context) * 512ULL * 2ULL * 3ULL * 2ULL)

#endif
