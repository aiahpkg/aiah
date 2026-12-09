#ifndef AIAH_METAL_KERNEL_DIFF_TRIE_H
#define AIAH_METAL_KERNEL_DIFF_TRIE_H

#include <stddef.h>
#include <stdint.h>

// Shared-memory IPC offset for the PR-diff AST/symbol prefix trie
// (32 KiB window at SAMPLER_SYNC_BASE + 131072..163839, strictly after the
// 32 KiB multi-request region at +98304..+131071).
// Matches scripts/boot/metal/serve/diff-trie.mts byte-for-byte.
#define AIAH_DIFF_TRIE_SHM_OFFSET 131072u
#define DIFF_TRIE_MAGIC 0x54524945u // "TRIE"
#define DIFF_TRIE_VERSION 1u
#define DIFF_TRIE_HEADER_BYTES 16u
#define DIFF_TRIE_ENTRY_BYTES 12u
#define DIFF_TRIE_MAX_BYTES 32768u
#define DIFF_TRIE_MAX_ENTRIES 1024u
#define DIFF_TRIE_MAX_SPAN 16u

#ifdef SAMPLER_SYNC_BASE
#define SAMPLER_DIFF_TRIE                                                      \
  ((const uint8_t *)(uintptr_t)(SAMPLER_SYNC_BASE + AIAH_DIFF_TRIE_SHM_OFFSET))
#endif

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t entry_count;
  uint32_t pool_tokens;
} DiffTrieHeader;

typedef struct {
  uint32_t k0;
  uint32_t k1;
  uint16_t pool_offset;
  uint16_t span_len;
} DiffTrieEntry;

_Static_assert(sizeof(DiffTrieHeader) == 16u,
               "DiffTrieHeader must be 16 bytes");
_Static_assert(offsetof(DiffTrieHeader, magic) == 0u,
               "DiffTrieHeader.magic offset");
_Static_assert(offsetof(DiffTrieHeader, version) == 4u,
               "DiffTrieHeader.version offset");
_Static_assert(offsetof(DiffTrieHeader, entry_count) == 8u,
               "DiffTrieHeader.entry_count offset");
_Static_assert(offsetof(DiffTrieHeader, pool_tokens) == 12u,
               "DiffTrieHeader.pool_tokens offset");

_Static_assert(sizeof(DiffTrieEntry) == 12u,
               "DiffTrieEntry must be 12 bytes");
_Static_assert(offsetof(DiffTrieEntry, k0) == 0u,
               "DiffTrieEntry.k0 offset");
_Static_assert(offsetof(DiffTrieEntry, k1) == 4u,
               "DiffTrieEntry.k1 offset");
_Static_assert(offsetof(DiffTrieEntry, pool_offset) == 8u,
               "DiffTrieEntry.pool_offset offset");
_Static_assert(offsetof(DiffTrieEntry, span_len) == 10u,
               "DiffTrieEntry.span_len offset");

// Zero-allocation O(log N) binary-search lookup over a packed little-endian
// diff-trie buffer matching serve/diff-trie.mts. Copies up to
// min(span_len, DIFF_TRIE_MAX_SPAN, max_out) continuation token IDs into
// `out[]` and returns the copied count (0 on miss or invalid/corrupt buffer).
static inline uint32_t diff_trie_lookup(const uint8_t *buf, uint32_t max_bytes,
                                        uint32_t prev2, uint32_t prev1,
                                        uint32_t *out, uint32_t max_out) {
  if (!buf || !out || max_out == 0u || max_bytes < DIFF_TRIE_HEADER_BYTES)
    return 0u;
  if (max_bytes > DIFF_TRIE_MAX_BYTES)
    max_bytes = DIFF_TRIE_MAX_BYTES;

  DiffTrieHeader hdr;
  __builtin_memcpy(&hdr, buf, sizeof(hdr));
  if (hdr.magic != DIFF_TRIE_MAGIC || hdr.version != DIFF_TRIE_VERSION ||
      hdr.entry_count == 0u || hdr.entry_count > DIFF_TRIE_MAX_ENTRIES) {
    return 0u;
  }

  uint64_t pool_byte_off = (uint64_t)DIFF_TRIE_HEADER_BYTES +
                           (uint64_t)hdr.entry_count *
                               (uint64_t)DIFF_TRIE_ENTRY_BYTES;
  uint64_t total_bytes = pool_byte_off + (uint64_t)hdr.pool_tokens * 4ull;
  if (total_bytes > (uint64_t)max_bytes)
    return 0u;

  uint32_t lo = 0u;
  uint32_t hi = hdr.entry_count;
  while (lo < hi) {
    uint32_t mid = lo + ((hi - lo) >> 1);
    DiffTrieEntry e;
    __builtin_memcpy(&e,
                     buf + DIFF_TRIE_HEADER_BYTES +
                         (size_t)mid * DIFF_TRIE_ENTRY_BYTES,
                     sizeof(e));
    if (e.k0 < prev2 || (e.k0 == prev2 && e.k1 < prev1)) {
      lo = mid + 1u;
    } else if (e.k0 > prev2 || (e.k0 == prev2 && e.k1 > prev1)) {
      hi = mid;
    } else {
      uint32_t pool_off = (uint32_t)e.pool_offset;
      uint32_t span = (uint32_t)e.span_len;
      if (span == 0u || span > DIFF_TRIE_MAX_SPAN ||
          pool_off + span > hdr.pool_tokens) {
        return 0u;
      }
      uint32_t n = span < max_out ? span : max_out;
      const uint8_t *pool_ptr =
          buf + (size_t)pool_byte_off + (size_t)pool_off * 4u;
      for (uint32_t i = 0u; i < n; i++) {
        uint32_t tok;
        __builtin_memcpy(&tok, pool_ptr + (size_t)i * 4u, sizeof(tok));
        out[i] = tok;
      }
      return n;
    }
  }
  return 0u;
}

#endif // AIAH_METAL_KERNEL_DIFF_TRIE_H
