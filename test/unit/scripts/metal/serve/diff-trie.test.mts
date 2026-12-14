import { describe, expect, it } from 'vitest'

import {
  DIFF_TRIE_ENTRY_BYTES,
  DIFF_TRIE_HEADER_BYTES,
  DIFF_TRIE_MAGIC,
  DIFF_TRIE_MAX_BYTES,
  DIFF_TRIE_MAX_ENTRIES,
  DIFF_TRIE_MAX_SPAN,
  DIFF_TRIE_VERSION,
  SessionDiffTrieMemory,
  extractDiffTrieCandidates,
  extractSchemaTrieCandidates,
  extractSessionTrieCandidates,
  lookupDiffTrie,
  packDiffTrieBuffer,
} from '../../../../../scripts/boot/metal/serve/diff-trie.mts'

describe('diff-trie constants', () => {
  it('exposes the expected ABI constants', () => {
    expect(DIFF_TRIE_MAGIC).toBe(0x54_52_49_45)
    expect(DIFF_TRIE_VERSION).toBe(1)
    expect(DIFF_TRIE_HEADER_BYTES).toBe(16)
    expect(DIFF_TRIE_ENTRY_BYTES).toBe(12)
    expect(DIFF_TRIE_MAX_BYTES).toBe(32_768)
    expect(DIFF_TRIE_MAX_ENTRIES).toBe(1024)
    expect(DIFF_TRIE_MAX_SPAN).toBe(16)
  })
})

describe('extractDiffTrieCandidates', () => {
  it('returns an empty array for empty text or non-positive limits', () => {
    expect(extractDiffTrieCandidates('')).toEqual([])
    expect(extractDiffTrieCandidates('diff --git a/x.ts b/x.ts', 0)).toEqual([])
    expect(extractDiffTrieCandidates('diff --git a/x.ts b/x.ts', -5)).toEqual(
      [],
    )
  })

  it('extracts diff paths, hunk lines, backtick spans, declarations, and JSON keys', () => {
    const prompt = [
      'Review this pull request and emit JSON with `"findings":` and `"severity":` keys.',
      'Focus on `moe_group_tokens_sorted` in `scripts/boot/metal/kernel/moe.h`.',
      '```json',
      '{"findings": [], "severity": "high", "filePath": "scripts/boot/metal/kernel/moe_model.c"}',
      '```',
      'diff --git a/scripts/boot/metal/kernel/moe.h b/scripts/boot/metal/kernel/moe.h',
      '--- a/scripts/boot/metal/kernel/moe.h',
      '+++ b/scripts/boot/metal/kernel/moe.h',
      '@@ -540,4 +540,12 @@',
      '+static inline void moe_group_tokens_sorted(const MoeRouteResult *route) {',
      '-  moe_group_tokens(route, batch_n, n_experts, top_k, grp);',
      '+  moe_group_tokens_sorted(route, batch_n, n_experts, top_k, grp);',
      'diff --git a/scripts/boot/metal/serve/diff-trie.mts b/scripts/boot/metal/serve/diff-trie.mts',
      '--- /dev/null',
      '+++ b/scripts/boot/metal/serve/diff-trie.mts',
      '+export function packDiffTrieBuffer(tokenSequences: number[][]): Uint8Array {',
    ].join('\n')

    const candidates = extractDiffTrieCandidates(prompt, 64)
    expect(candidates).toContain('scripts/boot/metal/kernel/moe.h')
    expect(candidates).toContain('scripts/boot/metal/kernel/moe_model.c')
    expect(candidates).toContain('scripts/boot/metal/serve/diff-trie.mts')
    expect(candidates).toContain('moe_group_tokens_sorted')
    expect(candidates).toContain('packDiffTrieBuffer')
    expect(candidates).toContain('"findings":')
    expect(candidates).toContain('"severity":')
    expect(candidates).toContain(
      'moe_group_tokens_sorted(route, batch_n, n_experts, top_k, grp);',
    )
    expect(candidates).not.toContain('/dev/null')

    // Deduplicated and deterministic across repeated calls.
    expect(new Set(candidates).size).toBe(candidates.length)
    expect(extractDiffTrieCandidates(prompt, 64)).toEqual(candidates)
  })

  it('prioritizes higher-frequency and higher-specificity spans and enforces maxCandidates', () => {
    const repeatedPath = 'scripts/boot/metal/kernel/moe_model.c'
    const prompt = [
      `diff --git a/${repeatedPath} b/${repeatedPath}`,
      `+++ b/${repeatedPath}`,
      `Check \`${repeatedPath}\` and \`${repeatedPath}\` again.`,
      'Also inspect `alpha_beta` and `foo/bar.ts`.',
    ].join('\n')

    const top2 = extractDiffTrieCandidates(prompt, 2)
    expect(top2).toHaveLength(2)
    expect(top2[0]).toBe(repeatedPath)
  })
})

describe('packDiffTrieBuffer and lookupDiffTrie', () => {
  it('packs an empty valid header when no sequences have >= 3 tokens', () => {
    const buf = packDiffTrieBuffer([[], [1], [2, 3]])
    expect(buf.byteLength).toBe(DIFF_TRIE_HEADER_BYTES)

    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
    expect(view.getUint32(0, true)).toBe(DIFF_TRIE_MAGIC)
    expect(view.getUint32(4, true)).toBe(DIFF_TRIE_VERSION)
    expect(view.getUint32(8, true)).toBe(0)
    expect(view.getUint32(12, true)).toBe(0)
    expect(lookupDiffTrie(buf, 2, 3)).toEqual([])
  })

  it('packs strictly sorted (k0, k1) entries matching the C binary layout and looks them up', () => {
    const sequences = [
      [500, 10, 11, 12, 13],
      [100, 200, 300, 400],
      [100, 50, 60, 70, 80],
    ]
    const buf = packDiffTrieBuffer(sequences)
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)

    expect(view.getUint32(0, true)).toBe(DIFF_TRIE_MAGIC)
    expect(view.getUint32(4, true)).toBe(DIFF_TRIE_VERSION)
    const entryCount = view.getUint32(8, true)
    const poolTokens = view.getUint32(12, true)
    expect(buf.byteLength).toBe(
      DIFF_TRIE_HEADER_BYTES +
        entryCount * DIFF_TRIE_ENTRY_BYTES +
        poolTokens * 4,
    )

    // Verify strict ascending (k0, k1) order for binary search.
    let prevK0 = -1
    let prevK1 = -1
    for (let i = 0; i < entryCount; i++) {
      const off = DIFF_TRIE_HEADER_BYTES + i * DIFF_TRIE_ENTRY_BYTES
      const k0 = view.getUint32(off, true)
      const k1 = view.getUint32(off + 4, true)
      const ordered = k0 > prevK0 || (k0 === prevK0 && k1 > prevK1)
      expect(ordered).toBe(true)
      prevK0 = k0
      prevK1 = k1
    }

    expect(lookupDiffTrie(buf, 500, 10)).toEqual([11, 12, 13])
    expect(lookupDiffTrie(buf, 10, 11)).toEqual([12, 13])
    expect(lookupDiffTrie(buf, 11, 12)).toEqual([13])
    expect(lookupDiffTrie(buf, 100, 200)).toEqual([300, 400])
    expect(lookupDiffTrie(buf, 100, 50)).toEqual([60, 70, 80])
    expect(lookupDiffTrie(buf, 100, 50, 2)).toEqual([60, 70])
    expect(lookupDiffTrie(buf, 999, 999)).toEqual([])
  })

  it('resolves duplicate keys deterministically via LCP and drops ambiguous conflicts', () => {
    // (1, 2) shares [3, 4] before diverging at 5 vs 99 -> keeps [3, 4].
    // (7, 8) diverges immediately at 10 vs 20 -> marked ambiguous and dropped.
    // (30, 40) exact duplicate -> keeps full [50, 60, 70].
    const seqsA = [
      [1, 2, 3, 4, 5, 6],
      [1, 2, 3, 4, 99],
      [7, 8, 10, 11],
      [7, 8, 20, 21],
      [30, 40, 50, 60, 70],
      [30, 40, 50, 60, 70],
    ]
    const seqsB = seqsA.toReversed()

    const bufA = packDiffTrieBuffer(seqsA)
    const bufB = packDiffTrieBuffer(seqsB)

    // Order-independent binary identity!
    expect(bufA).toEqual(bufB)
    expect(lookupDiffTrie(bufA, 1, 2)).toEqual([3, 4])
    expect(lookupDiffTrie(bufA, 7, 8)).toEqual([])
    expect(lookupDiffTrie(bufA, 30, 40)).toEqual([50, 60, 70])
  })

  it('clamps continuation spans to DIFF_TRIE_MAX_SPAN (16)', () => {
    const longSeq = Array.from({ length: 25 }, (_, i) => i + 100)
    const buf = packDiffTrieBuffer([longSeq])
    const hit = lookupDiffTrie(buf, 100, 101)
    expect(hit).toHaveLength(DIFF_TRIE_MAX_SPAN)
    expect(hit).toEqual(longSeq.slice(2, 2 + DIFF_TRIE_MAX_SPAN))
  })

  it('enforces maxBytes and DIFF_TRIE_MAX_ENTRIES while prioritizing hot keys', () => {
    // 1500 unique 3-token entries -> capped by DIFF_TRIE_MAX_ENTRIES (1024) and <= 32 KiB.
    const manySeqs: number[][] = []
    for (let i = 0; i < 1500; i++) {
      manySeqs.push([10_000 + i, 20_000 + i, 30_000 + i])
    }
    // Repeat key (10_042, 20_042) 10 times so it must survive any tight budget.
    for (let r = 0; r < 10; r++) {
      manySeqs.push([10_042, 20_042, 30_042])
    }

    const fullBuf = packDiffTrieBuffer(manySeqs)
    expect(fullBuf.byteLength).toBeLessThanOrEqual(DIFF_TRIE_MAX_BYTES)
    const fullView = new DataView(
      fullBuf.buffer,
      fullBuf.byteOffset,
      fullBuf.byteLength,
    )
    expect(fullView.getUint32(8, true)).toBe(DIFF_TRIE_MAX_ENTRIES)
    expect(lookupDiffTrie(fullBuf, 10_042, 20_042)).toEqual([30_042])

    // Tight budget: 16 header + 3 * (12 entry + 4 token) = 64 bytes -> fits at most 3 entries.
    const tightBuf = packDiffTrieBuffer(manySeqs, 64)
    expect(tightBuf.byteLength).toBeLessThanOrEqual(64)
    expect(lookupDiffTrie(tightBuf, 10_042, 20_042)).toEqual([30_042])
  })

  it('validates invalid inputs and guards lookupDiffTrie against corrupt buffers', () => {
    expect(() => packDiffTrieBuffer([[1, 2, 3]], 8)).toThrow(RangeError)
    expect(() => packDiffTrieBuffer([[-1, 2, 3]])).toThrow(RangeError)
    expect(() => packDiffTrieBuffer([[1, 2.5, 3]])).toThrow(RangeError)
    expect(() => packDiffTrieBuffer([[0x1_00_00_00_00, 2, 3]])).toThrow(
      RangeError,
    )

    const valid = packDiffTrieBuffer([[10, 20, 30, 40]])
    // Corrupt magic
    const badMagic = valid.slice()
    badMagic[0] = (badMagic[0] ?? 0) ^ 0xff
    expect(lookupDiffTrie(badMagic, 10, 20)).toEqual([])
    // Truncated buffer
    expect(lookupDiffTrie(valid.subarray(0, 12), 10, 20)).toEqual([])
    expect(
      lookupDiffTrie(valid.subarray(0, valid.byteLength - 4), 10, 20),
    ).toEqual([])
    // Invalid query args
    expect(lookupDiffTrie(valid, -1, 20)).toEqual([])
    expect(lookupDiffTrie(valid, 10, 20, 0)).toEqual([])
  })
})

describe('schema- and symbol-enriched diff-trie for Pullfrog reviews', () => {
  it('extracts structured JSON schema keys, key-colon-quote patterns, enums, and closed skeletons', () => {
    const pullfrogFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'review',
        strict: true,
        schema: {
          oneOf: [
            {
              type: 'object',
              additionalProperties: false,
              required: [
                'verdict',
                'contract',
                'explanation',
                'input',
                'expected',
              ],
              properties: {
                verdict: { const: 'regression' },
                contract: { type: 'string', maxLength: 300 },
                explanation: { type: 'string', maxLength: 180 },
                input: { type: 'object', additionalProperties: true },
                expected: {},
                assertion: {
                  type: 'object',
                  required: ['test', 'line'],
                  properties: {
                    test: { type: 'string' },
                    line: { type: 'integer' },
                  },
                  additionalProperties: false,
                },
              },
            },
            {
              type: 'object',
              additionalProperties: false,
              required: ['verdict'],
              properties: { verdict: { enum: ['no finding', 'unknown'] } },
            },
          ],
        },
      },
    }

    const schemaCandidates = extractSchemaTrieCandidates(pullfrogFormat, 64)
    expect(schemaCandidates).toContain('{"verdict":"no finding"}')
    expect(schemaCandidates).toContain('{"verdict":"unknown"}')
    expect(schemaCandidates).toContain('{"verdict":"regression","contract":"')
    expect(schemaCandidates).toContain('"verdict":"regression"')
    expect(schemaCandidates).toContain('"contract":"')
    expect(schemaCandidates).toContain(',"explanation":"')
    expect(schemaCandidates).toContain(',"input":{')
    expect(schemaCandidates).toContain(',"expected":')
    expect(schemaCandidates).toContain('"test":"')
    expect(schemaCandidates).toContain(',"line":')

    const findingsFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'findings',
        schema: {
          type: 'object',
          required: ['findings'],
          properties: {
            findings: {
              type: 'array',
              items: {
                type: 'object',
                required: ['file', 'line', 'severity', 'message'],
                properties: {
                  file: { type: 'string' },
                  line: { type: 'integer' },
                  severity: { type: 'string', enum: ['high', 'medium', 'low'] },
                  message: { type: 'string' },
                },
              },
            },
          },
        },
      },
    }

    const findingCandidates = extractSchemaTrieCandidates(findingsFormat, 64)
    expect(findingCandidates).toContain('"findings":[')
    expect(findingCandidates).toContain('{"findings":[{"file":"')
    expect(findingCandidates).toContain('"file":"')
    expect(findingCandidates).toContain(',"line":')
    expect(findingCandidates).toContain('","line":')
    expect(findingCandidates).toContain(',"severity":"')
    expect(findingCandidates).toContain(',"message":"')
    expect(findingCandidates).toContain('","message":"')
    expect(findingCandidates).toContain('"severity":"high"')
    expect(findingCandidates).toContain('"severity":"high","message":"')
    expect(findingCandidates).toContain('"severity":"medium"')
    expect(findingCandidates).toContain('"severity":"low"')

    // $defs and allOf schemas (common in Zod / JSON Schema Draft 2020-12).
    const defsSchema = {
      type: 'json_schema',
      json_schema: {
        name: 'zod_review',
        schema: {
          $defs: {
            Diagnostic: {
              allOf: [
                {
                  type: 'object',
                  required: ['ruleId', 'status'],
                  properties: {
                    ruleId: { type: 'string' },
                    status: { type: 'string', enum: ['pass', 'fail'] },
                  },
                },
              ],
            },
          },
          properties: {
            diagnostics: {
              type: 'array',
              items: { $ref: '#/$defs/Diagnostic' },
            },
          },
        },
      },
    }
    const defsCandidates = extractSchemaTrieCandidates(defsSchema, 64)
    expect(defsCandidates).toContain('"ruleId":"')
    expect(defsCandidates).toContain('","status":"')
    expect(defsCandidates).toContain('"status":"fail"')
  })

  it('unescapes JSON-encoded diffs in a single pass without corrupting literal \\\\n sequences', () => {
    const patch = [
      'diff --git a/src/fmt/escape.mts b/src/fmt/escape.mts',
      '+++ b/src/fmt/escape.mts',
      '@@ -1,2 +1,2 @@ export function escapeLiteral(s: string): string {',
      '+  return s.replaceAll("\\n", "\\\\n")',
      ' }',
    ].join('\n')
    const jsonPrompt = JSON.stringify({ patch })
    const candidates = extractDiffTrieCandidates(jsonPrompt, 96)
    expect(candidates).toContain('src/fmt/escape.mts')
    expect(candidates).toContain('return s.replaceAll("\\n", "\\\\n")')
  })

  it('extracts JSON-escaped Pullfrog diffs, hunk headers with context, and multi-token identifier paths', () => {
    const patch = [
      'diff --git a/src/retry/policy.mts b/src/retry/policy.mts',
      '--- a/src/retry/policy.mts',
      '+++ b/src/retry/policy.mts',
      '@@ -10,4 +10,5 @@ export function computeRetryDelay(cfg: RetryConfig): number {',
      '-  return Math.min(cfg.baseDelayMs * 2, cfg.maxDelayMs)',
      '+  return Math.min(cfg.baseDelayMs * cfg.backoffFactor, std::limits::max_delay)',
    ].join('\n')

    const jsonUserPrompt = JSON.stringify({
      path: 'src/retry/policy.mts',
      contract: 'computeRetryDelay must never exceed cfg.maxDelayMs',
      patch,
    })

    const candidates = extractDiffTrieCandidates(jsonUserPrompt, 96)
    expect(candidates).toContain('src/retry/policy.mts')
    expect(candidates).toContain('@@ -10,4 +10,5 @@')
    expect(candidates).toContain(
      'export function computeRetryDelay(cfg: RetryConfig): number {',
    )
    expect(candidates).toContain('cfg.baseDelayMs')
    expect(candidates).toContain('cfg.backoffFactor')
    expect(candidates).toContain('std::limits::max_delay')
    expect(candidates).toContain('computeRetryDelay')
  })

  it('safely bounds deeply nested or invalid schemas without throwing', () => {
    expect(extractSchemaTrieCandidates(null)).toEqual([])
    expect(extractSchemaTrieCandidates({ type: 'json_object' })).toEqual([])
    const root: Record<string, unknown> = { type: 'object', properties: {} }
    let cur = root
    for (let i = 0; i < 32; i++) {
      const next: Record<string, unknown> = { type: 'object', properties: {} }
      ;(cur['properties'] as Record<string, unknown>)[`level_${String(i)}`] =
        next
      cur = next
    }
    const res = extractSchemaTrieCandidates(root, 32)
    expect(res.length).toBeGreaterThan(0)
    expect(res.length).toBeLessThanOrEqual(32)
  })

  it('extracts session candidates and seeds cross-call diff_trie with LRU eviction', () => {
    const output =
      'Updated `src/retry/policy.mts` and `computeRetryDelay` with {"verdict":"no finding"}.'
    const extracted = extractSessionTrieCandidates(output)
    expect(extracted).toContain('src/retry/policy.mts')
    expect(extracted).toContain('computeRetryDelay')
    expect(extracted).toContain('"verdict":')

    const mem = new SessionDiffTrieMemory(2)
    mem.recordOutput('`alpha_one` `beta_two`')
    expect(mem.size).toBe(2)
    mem.recordOutput('`gamma_three`')
    expect(mem.size).toBe(2)
    const seeds = mem.getSeedCandidates()
    expect(seeds).toContain('gamma_three')

    const merged = extractDiffTrieCandidates(
      'diff --git a/src/main.mts b/src/main.mts',
      16,
      undefined,
      seeds,
    )
    expect(merged[0]).toBe('src/main.mts')
    expect(merged).toContain('gamma_three')

    mem.clear()
    expect(mem.size).toBe(0)
  })
})
