/**
 * PR-diff AST/symbol prefix trie packer for deterministic zero-allocation
 * speculative drafting in the bare-metal guest kernel.
 *
 * Binary layout (little-endian, <= 32 KiB):
 * Header (16 B):
 * u32 magic       = 0x54524945 ("TRIE")
 * u32 version     = 1
 * u32 entry_count <= 1024
 * u32 pool_tokens
 * Sorted entry table (entry_count * 12 B, ascending by (k0, k1)):
 * u32 k0
 * u32 k1
 * u16 pool_offset
 * u16 span_len    (1..16)
 * Token pool (pool_tokens * 4 B):
 * u32[] continuation token IDs.
 */

export const DIFF_TRIE_MAGIC = 0x54_52_49_45
export const DIFF_TRIE_VERSION = 1
export const DIFF_TRIE_HEADER_BYTES = 16
export const DIFF_TRIE_ENTRY_BYTES = 12
export const DIFF_TRIE_MAX_BYTES = 32_768
export const DIFF_TRIE_MAX_ENTRIES = 1024
export const DIFF_TRIE_MAX_SPAN = 16

const DEFAULT_MAX_CANDIDATES = 128
const MIN_CANDIDATE_CHARS = 3
const MAX_CANDIDATE_CHARS = 256
const MAX_UINT32 = 0xff_ff_ff_ff
const MAX_UINT16 = 0xff_ff

interface CandidateStats {
  count: number
  weight: number
}

interface TrieEntryState {
  readonly k0: number
  readonly k1: number
  continuation: number[]
  frequency: number
  ambiguous: boolean
}

type AddCandidate = (raw: string, weight: number) => void

function addNormalizedCandidate(
  candidates: Map<string, CandidateStats>,
  raw: string,
  weight: number,
): void {
  const text = raw.trim()
  if (text.length < MIN_CANDIDATE_CHARS || text.length > MAX_CANDIDATE_CHARS) {
    return
  }
  const existing = candidates.get(text)
  if (existing !== undefined) {
    existing.count += 1
    if (weight > existing.weight) {
      existing.weight = weight
    }
    return
  }
  candidates.set(text, { count: 1, weight })
}

function extractDiffHeaderPaths(
  lines: readonly string[],
  add: AddCandidate,
): void {
  for (const line of lines) {
    if (line.startsWith('diff --git ')) {
      const match = /^diff --git a\/(\S+) b\/(\S+)/.exec(line)
      if (match !== null) {
        if (match[2] !== undefined) {
          add(match[2], 6)
        }
        if (match[1] !== undefined && match[1] !== match[2]) {
          add(match[1], 5)
        }
      }
      continue
    }
    if (line.startsWith('+++ b/') || line.startsWith('--- a/')) {
      const path = line.slice(6).trim()
      if (path !== '' && path !== '/dev/null') {
        add(path, 6)
      }
    }
  }
}

function extractChangedHunkLines(
  lines: readonly string[],
  add: AddCandidate,
): void {
  for (const line of lines) {
    const isAdded = line.startsWith('+') && !line.startsWith('+++')
    const isRemoved = line.startsWith('-') && !line.startsWith('---')
    if (!isAdded && !isRemoved) {
      continue
    }
    const content = line.slice(1).trim()
    if (content.length >= 4 && content.length <= 180) {
      add(content, isAdded ? 4 : 3)
    }
  }
}

function extractBacktickSpans(promptText: string, add: AddCandidate): void {
  const regex = /(?<!`)`([^`\r\n]{3,120})`(?!`)/g
  for (const match of promptText.matchAll(regex)) {
    const span = match[1]
    if (span !== undefined) {
      add(span, 5)
    }
  }
}

function extractFilePaths(promptText: string, add: AddCandidate): void {
  const regex =
    /(?:^|[\s"'`([{:,])((?:[A-Za-z0-9_.-]+\/)+[A-Za-z0-9_.-]+(?:\.[A-Za-z0-9_]+)?)/g
  for (const match of promptText.matchAll(regex)) {
    const path = match[1]
    if (path !== undefined && !path.startsWith('//')) {
      add(path, 5)
    }
  }
}

function extractDeclarations(
  lines: readonly string[],
  add: AddCandidate,
): void {
  const tsDeclRe =
    /\b(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|enum|const)\s+([A-Za-z_$][A-Za-z0-9_$]{2,})/
  const cDeclRe =
    /\b(?:static\s+)?(?:inline\s+)?(?:struct|enum|void|int|uint32_t|uint64_t|size_t|float|double|const\s+char\s*\*)\s+([A-Za-z_][A-Za-z0-9_]{2,})\s*\(/
  const pyDeclRe = /\bdef\s+([A-Za-z_][A-Za-z0-9_]{2,})\s*\(/

  for (const rawLine of lines) {
    const line =
      rawLine.startsWith('+') || rawLine.startsWith('-')
        ? rawLine.slice(1)
        : rawLine
    const tsMatch = tsDeclRe.exec(line)
    if (tsMatch !== null) {
      add(tsMatch[0], 4)
      if (tsMatch[1] !== undefined) {
        add(tsMatch[1], 4)
      }
      continue
    }
    const cMatch = cDeclRe.exec(line)
    if (cMatch !== null && cMatch[1] !== undefined) {
      add(cMatch[1], 4)
      continue
    }
    const pyMatch = pyDeclRe.exec(line)
    if (pyMatch !== null && pyMatch[1] !== undefined) {
      add(pyMatch[1], 4)
    }
  }
}

function extractJsonKeys(promptText: string, add: AddCandidate): void {
  const regex = /"([A-Za-z0-9_./-]{2,64})"\s*:/g
  for (const match of promptText.matchAll(regex)) {
    const key = match[1]
    if (key !== undefined) {
      add(`"${key}":`, 4)
    }
  }
}

function specificityScore(text: string): number {
  let bonus = Math.min(text.length, 48) * 0.25
  if (text.includes('/')) {
    bonus += 6
  }
  if (text.includes('_') || /[a-z][A-Z]/.test(text)) {
    bonus += 4
  }
  if (text.includes('(') || text.includes(':')) {
    bonus += 2
  }
  return bonus
}

function compareCandidates(
  a: readonly [string, CandidateStats],
  b: readonly [string, CandidateStats],
): number {
  const scoreA =
    a[1].weight * 10 + Math.min(a[1].count, 20) * 4 + specificityScore(a[0])
  const scoreB =
    b[1].weight * 10 + Math.min(b[1].count, 20) * 4 + specificityScore(b[0])
  if (scoreB !== scoreA) {
    return scoreB - scoreA
  }
  if (b[1].count !== a[1].count) {
    return b[1].count - a[1].count
  }
  if (b[0].length !== a[0].length) {
    return b[0].length - a[0].length
  }
  if (a[0] < b[0]) {
    return -1
  }
  return a[0] > b[0] ? 1 : 0
}

/**
 * Extracts high-value code and PR-review spans from a prompt or unified diff,
 * deduplicated and prioritized by frequency and specificity.
 */
export function extractDiffTrieCandidates(
  promptText: string,
  maxCandidates = DEFAULT_MAX_CANDIDATES,
): string[] {
  if (promptText.length === 0 || maxCandidates <= 0) {
    return []
  }
  const limit = Math.floor(maxCandidates)
  if (!Number.isFinite(limit) || limit <= 0) {
    return []
  }

  const candidates = new Map<string, CandidateStats>()
  const add: AddCandidate = (raw, weight) => {
    addNormalizedCandidate(candidates, raw, weight)
  }

  const lines = promptText.split(/\r?\n/)
  extractDiffHeaderPaths(lines, add)
  extractChangedHunkLines(lines, add)
  extractBacktickSpans(promptText, add)
  extractFilePaths(promptText, add)
  extractDeclarations(lines, add)
  extractJsonKeys(promptText, add)

  return Array.from(candidates.entries())
    .toSorted(compareCandidates)
    .slice(0, limit)
    .map(([text]) => text)
}

function isUint32(value: number): boolean {
  return Number.isInteger(value) && value >= 0 && value <= MAX_UINT32
}

function commonPrefixLength(
  a: readonly number[],
  b: readonly number[],
): number {
  const limit = Math.min(a.length, b.length)
  let i = 0
  while (i < limit && a[i] === b[i]) {
    i += 1
  }
  return i
}

function recordSequenceWindows(
  entries: Map<string, TrieEntryState>,
  seq: readonly number[],
): void {
  for (let i = 0; i < seq.length; i++) {
    const token = seq[i]!
    if (!isUint32(token)) {
      throw new RangeError(
        `Diff-trie token ID must be a uint32 integer, got ${String(token)}`,
      )
    }
  }
  if (seq.length < 3) {
    return
  }
  for (let i = 0; i <= seq.length - 3; i++) {
    const k0 = seq[i]!
    const k1 = seq[i + 1]!
    const spanEnd = Math.min(seq.length, i + 2 + DIFF_TRIE_MAX_SPAN)
    const continuation = seq.slice(i + 2, spanEnd)
    const mapKey = `${String(k0)}:${String(k1)}`
    const existing = entries.get(mapKey)
    if (existing === undefined) {
      entries.set(mapKey, {
        k0,
        k1,
        continuation,
        frequency: 1,
        ambiguous: false,
      })
      continue
    }
    existing.frequency += 1
    if (existing.ambiguous) {
      continue
    }
    const lcp = commonPrefixLength(existing.continuation, continuation)
    if (lcp === 0) {
      existing.ambiguous = true
      existing.continuation = []
    } else if (lcp < existing.continuation.length) {
      existing.continuation = existing.continuation.slice(0, lcp)
    }
  }
}

function compareEntryPriority(a: TrieEntryState, b: TrieEntryState): number {
  if (b.frequency !== a.frequency) {
    return b.frequency - a.frequency
  }
  if (b.continuation.length !== a.continuation.length) {
    return b.continuation.length - a.continuation.length
  }
  if (a.k0 !== b.k0) {
    return a.k0 - b.k0
  }
  return a.k1 - b.k1
}

function compareEntryKey(a: TrieEntryState, b: TrieEntryState): number {
  if (a.k0 !== b.k0) {
    return a.k0 - b.k0
  }
  return a.k1 - b.k1
}

/**
 * Packs unique 2-token `(k0, k1) -> continuation` entries into a flat
 * little-endian binary table (<= 32 KiB) sorted ascending by `(k0, k1)`.
 * Conflicting duplicate keys keep only their longest common prefix and are
 * dropped entirely if their first continuation token disagrees.
 */
export function packDiffTrieBuffer(
  tokenSequences: ReadonlyArray<readonly number[]>,
  maxBytes = DIFF_TRIE_MAX_BYTES,
): Uint8Array {
  const budget = Math.min(Math.floor(maxBytes), DIFF_TRIE_MAX_BYTES)
  if (!Number.isFinite(budget) || budget < DIFF_TRIE_HEADER_BYTES) {
    throw new RangeError(
      `maxBytes must be at least ${String(DIFF_TRIE_HEADER_BYTES)}`,
    )
  }

  const entries = new Map<string, TrieEntryState>()
  for (const seq of tokenSequences) {
    recordSequenceWindows(entries, seq)
  }

  const prioritized = Array.from(entries.values())
    .filter(entry => !entry.ambiguous && entry.continuation.length > 0)
    .toSorted(compareEntryPriority)

  const selected: TrieEntryState[] = []
  let poolTokens = 0
  for (const entry of prioritized) {
    if (selected.length >= DIFF_TRIE_MAX_ENTRIES) {
      break
    }
    const nextEntries = selected.length + 1
    const nextPoolTokens = poolTokens + entry.continuation.length
    const requiredBytes =
      DIFF_TRIE_HEADER_BYTES +
      nextEntries * DIFF_TRIE_ENTRY_BYTES +
      nextPoolTokens * 4
    if (requiredBytes > budget || poolTokens > MAX_UINT16) {
      continue
    }
    selected.push(entry)
    poolTokens = nextPoolTokens
  }

  const sorted = selected.toSorted(compareEntryKey)
  const totalBytes =
    DIFF_TRIE_HEADER_BYTES +
    sorted.length * DIFF_TRIE_ENTRY_BYTES +
    poolTokens * 4
  const buf = new Uint8Array(totalBytes)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)

  view.setUint32(0, DIFF_TRIE_MAGIC, true)
  view.setUint32(4, DIFF_TRIE_VERSION, true)
  view.setUint32(8, sorted.length, true)
  view.setUint32(12, poolTokens, true)

  const poolByteOffset =
    DIFF_TRIE_HEADER_BYTES + sorted.length * DIFF_TRIE_ENTRY_BYTES
  let poolCursor = 0

  for (let i = 0; i < sorted.length; i++) {
    const entry = sorted[i]!
    const entryOff = DIFF_TRIE_HEADER_BYTES + i * DIFF_TRIE_ENTRY_BYTES
    view.setUint32(entryOff, entry.k0, true)
    view.setUint32(entryOff + 4, entry.k1, true)
    view.setUint16(entryOff + 8, poolCursor, true)
    view.setUint16(entryOff + 10, entry.continuation.length, true)

    for (let j = 0; j < entry.continuation.length; j++) {
      view.setUint32(
        poolByteOffset + (poolCursor + j) * 4,
        entry.continuation[j]!,
        true,
      )
    }
    poolCursor += entry.continuation.length
  }

  return buf
}

interface ParsedTrieHeader {
  readonly entryCount: number
  readonly poolTokens: number
  readonly poolByteOffset: number
}

function parseTrieHeader(
  view: DataView,
  byteLength: number,
): ParsedTrieHeader | null {
  if (byteLength < DIFF_TRIE_HEADER_BYTES) {
    return null
  }
  const magic = view.getUint32(0, true)
  const version = view.getUint32(4, true)
  const entryCount = view.getUint32(8, true)
  const poolTokens = view.getUint32(12, true)
  if (
    magic !== DIFF_TRIE_MAGIC ||
    version !== DIFF_TRIE_VERSION ||
    entryCount === 0 ||
    entryCount > DIFF_TRIE_MAX_ENTRIES
  ) {
    return null
  }
  const poolByteOffset =
    DIFF_TRIE_HEADER_BYTES + entryCount * DIFF_TRIE_ENTRY_BYTES
  if (poolByteOffset + poolTokens * 4 > byteLength) {
    return null
  }
  return { entryCount, poolTokens, poolByteOffset }
}

function compareKeyPair(
  k0: number,
  k1: number,
  target0: number,
  target1: number,
): number {
  if (k0 !== target0) {
    return k0 < target0 ? -1 : 1
  }
  if (k1 !== target1) {
    return k1 < target1 ? -1 : 1
  }
  return 0
}

function readContinuationSpan(
  view: DataView,
  header: ParsedTrieHeader,
  entryOff: number,
  maxLen: number,
): number[] {
  const poolOffset = view.getUint16(entryOff + 8, true)
  const spanLen = view.getUint16(entryOff + 10, true)
  if (poolOffset + spanLen > header.poolTokens) {
    return []
  }
  const count = Math.min(spanLen, Math.floor(maxLen), DIFF_TRIE_MAX_SPAN)
  const out: number[] = []
  for (let i = 0; i < count; i++) {
    out.push(view.getUint32(header.poolByteOffset + (poolOffset + i) * 4, true))
  }
  return out
}

/**
 * Exact O(log N) binary-search lookup mirroring the bare-metal C kernel.
 */
export function lookupDiffTrie(
  buf: Uint8Array,
  prev2: number,
  prev1: number,
  maxLen = DIFF_TRIE_MAX_SPAN,
): number[] {
  if (!isUint32(prev2) || !isUint32(prev1) || maxLen <= 0) {
    return []
  }

  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const header = parseTrieHeader(view, buf.byteLength)
  if (header === null) {
    return []
  }

  let lo = 0
  let hi = header.entryCount
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    const entryOff = DIFF_TRIE_HEADER_BYTES + mid * DIFF_TRIE_ENTRY_BYTES
    const cmp = compareKeyPair(
      view.getUint32(entryOff, true),
      view.getUint32(entryOff + 4, true),
      prev2,
      prev1,
    )
    if (cmp < 0) {
      lo = mid + 1
    } else if (cmp > 0) {
      hi = mid
    } else {
      return readContinuationSpan(view, header, entryOff, maxLen)
    }
  }

  return []
}
