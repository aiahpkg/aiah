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
const MAX_SCHEMA_WALK_DEPTH = 8
const MAX_SCHEMA_WALK_NODES = 128
const MAX_SCHEMA_ENUM_VALUES = 16
const MAX_JSON_UNESCAPE_CHARS = 262_144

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

function extractHunkHeaders(lines: readonly string[], add: AddCandidate): void {
  const hunkRe = /^(@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@)(?:\s+(.*))?$/
  for (const line of lines) {
    if (!line.startsWith('@@ ')) {
      continue
    }
    const match = hunkRe.exec(line)
    if (match === null) {
      continue
    }
    if (match[1] !== undefined) {
      add(match[1], 4)
    }
    const context = match[2]?.trim()
    if (context !== undefined && context.length >= 4 && context.length <= 180) {
      add(context, 5)
    }
  }
}

function extractIdentifierPaths(promptText: string, add: AddCandidate): void {
  const dottedRe =
    /\b([A-Za-z_$][A-Za-z0-9_$]*(?:\??\.[A-Za-z_$][A-Za-z0-9_$]+){1,4})\b/g
  for (const match of promptText.matchAll(dottedRe)) {
    const ident = match[1]
    if (ident !== undefined && ident.length >= 5 && ident.length <= 96) {
      add(ident, 4)
    }
  }

  const scopedRe =
    /\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]+){1,4})\b/g
  for (const match of promptText.matchAll(scopedRe)) {
    const ident = match[1]
    if (ident !== undefined && ident.length >= 5 && ident.length <= 96) {
      add(ident, 4)
    }
  }

  const compoundRe = /\b([A-Za-z_$][A-Za-z0-9_$]{7,63})\b/g
  for (const match of promptText.matchAll(compoundRe)) {
    const ident = match[1]
    if (
      ident !== undefined &&
      (ident.includes('_') || /[a-z][A-Z]/.test(ident))
    ) {
      add(ident, 3)
    }
  }
}

function maybeUnescapeJsonDiff(promptText: string): string | null {
  if (
    promptText.length > MAX_JSON_UNESCAPE_CHARS ||
    !promptText.includes('\\n')
  ) {
    return null
  }
  const hasEscapedDiff =
    promptText.includes('diff --git ') ||
    promptText.includes('+++ b/') ||
    promptText.includes('--- a/') ||
    promptText.includes('@@ ')
  if (!hasEscapedDiff) {
    return null
  }
  return promptText.replace(/\\(r\\n|n|t|"|\\)/g, (_m, seq: string) => {
    if (seq === 'r\\n' || seq === 'n') {
      return '\n'
    }
    if (seq === 't') {
      return '\t'
    }
    if (seq === '"') {
      return '"'
    }
    return '\\'
  })
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function schemaValueOpener(propSchema: unknown): string {
  if (!isPlainRecord(propSchema)) {
    return ''
  }
  if (typeof propSchema['const'] === 'string') {
    return '"'
  }
  const rawEnum = propSchema['enum']
  if (
    Array.isArray(rawEnum) &&
    rawEnum.length > 0 &&
    rawEnum.every(v => typeof v === 'string')
  ) {
    return '"'
  }
  const rawType = propSchema['type']
  const primary = Array.isArray(rawType)
    ? rawType.find(t => t !== 'null')
    : rawType
  if (primary === 'string') {
    return '"'
  }
  if (primary === 'array') {
    return '['
  }
  if (primary === 'object') {
    return '{'
  }
  return ''
}

function unwrapSchemaRoot(
  responseFormat: unknown,
): Record<string, unknown> | null {
  if (!isPlainRecord(responseFormat)) {
    return null
  }
  if (responseFormat['type'] === 'json_schema') {
    const envelope = responseFormat['json_schema']
    if (isPlainRecord(envelope) && isPlainRecord(envelope['schema'])) {
      return envelope['schema']
    }
    return null
  }
  if (
    Object.hasOwn(responseFormat, 'properties') ||
    Object.hasOwn(responseFormat, 'oneOf') ||
    Object.hasOwn(responseFormat, 'anyOf') ||
    Object.hasOwn(responseFormat, 'allOf') ||
    Object.hasOwn(responseFormat, 'items') ||
    Object.hasOwn(responseFormat, '$defs') ||
    Object.hasOwn(responseFormat, 'definitions')
  ) {
    return responseFormat
  }
  return null
}

interface SchemaPropertyCtx {
  readonly key: string
  readonly keyJson: string
  readonly isFirstRequired: boolean
  readonly isSingleClosedObject: boolean
  readonly prevWasString: boolean
  readonly nextKeyJson: string | undefined
  readonly nextOpener: string
}

function firstRequiredObjectProperty(
  schema: unknown,
): { readonly keyJson: string; readonly opener: string } | null {
  if (!isPlainRecord(schema)) {
    return null
  }
  const rawProps = schema['properties']
  if (!isPlainRecord(rawProps)) {
    return null
  }
  const rawRequired = Array.isArray(schema['required'])
    ? (schema['required'].filter(k => typeof k === 'string') as string[])
    : []
  const firstKey = orderedSchemaPropertyKeys(rawProps, rawRequired)[0]
  if (firstKey === undefined || firstKey.length === 0 || firstKey.length > 64) {
    return null
  }
  return {
    keyJson: JSON.stringify(firstKey),
    opener: schemaValueOpener(rawProps[firstKey]),
  }
}

function recordLiteralPropertyValue(
  ctx: SchemaPropertyCtx,
  valJson: string,
  add: AddCandidate,
): void {
  add(`${ctx.keyJson}:${valJson}`, 6)
  if (ctx.isSingleClosedObject) {
    add(`{${ctx.keyJson}:${valJson}}`, 7)
  } else if (ctx.nextKeyJson !== undefined) {
    const tail = `${ctx.keyJson}:${valJson},${ctx.nextKeyJson}:${ctx.nextOpener}`
    add(ctx.isFirstRequired ? `{${tail}` : tail, ctx.isFirstRequired ? 7 : 6)
  }
}

function recordPropertyConstAndEnumCandidates(
  ctx: SchemaPropertyCtx,
  propSchema: Record<string, unknown>,
  add: AddCandidate,
): void {
  const constVal = propSchema['const']
  if (
    typeof constVal === 'string' &&
    constVal.length > 0 &&
    constVal.length <= 64
  ) {
    recordLiteralPropertyValue(ctx, JSON.stringify(constVal), add)
  }
  const enumVals = propSchema['enum']
  if (!Array.isArray(enumVals)) {
    return
  }
  const cap = Math.min(enumVals.length, MAX_SCHEMA_ENUM_VALUES)
  for (let i = 0; i < cap; i++) {
    const item = enumVals[i]
    if (typeof item !== 'string' || item.length === 0 || item.length > 64) {
      continue
    }
    const itemJson = JSON.stringify(item)
    recordLiteralPropertyValue(ctx, itemJson, add)
    if (item.length >= 3) {
      add(itemJson, 5)
    }
  }
}

function recordPropertySchemaCandidates(
  ctx: SchemaPropertyCtx,
  propSchema: unknown,
  add: AddCandidate,
): void {
  const opener = schemaValueOpener(propSchema)
  add(`${ctx.keyJson}:${opener}`, 6)
  if (opener !== '') {
    add(`${ctx.keyJson}:`, 5)
  }
  add(
    ctx.isFirstRequired
      ? `{${ctx.keyJson}:${opener}`
      : `,${ctx.keyJson}:${opener}`,
    6,
  )
  if (!ctx.isFirstRequired && ctx.prevWasString) {
    add(`",${ctx.keyJson}:${opener}`, 6)
  }
  if (!isPlainRecord(propSchema)) {
    return
  }
  if (opener === '[' && Object.hasOwn(propSchema, 'items')) {
    const firstItem = firstRequiredObjectProperty(propSchema['items'])
    if (firstItem !== null) {
      const arrayPrefix = `${ctx.keyJson}:[{${firstItem.keyJson}:${firstItem.opener}`
      add(arrayPrefix, 7)
      if (ctx.isFirstRequired) {
        add(`{${arrayPrefix}`, 7)
      }
    }
  }
  recordPropertyConstAndEnumCandidates(ctx, propSchema, add)
}

function orderedSchemaPropertyKeys(
  rawProps: Record<string, unknown>,
  required: readonly string[],
): string[] {
  const ordered: string[] = []
  const seen = new Set<string>()
  for (const k of required) {
    if (Object.hasOwn(rawProps, k) && !seen.has(k)) {
      seen.add(k)
      ordered.push(k)
    }
  }
  for (const k of Object.keys(rawProps)) {
    if (!seen.has(k)) {
      seen.add(k)
      ordered.push(k)
    }
  }
  return ordered
}

function walkSchemaProperties(
  node: Record<string, unknown>,
  rawProps: Record<string, unknown>,
  depth: number,
  budget: { remaining: number },
  add: AddCandidate,
): void {
  const rawRequired = Array.isArray(node['required'])
    ? (node['required'].filter(k => typeof k === 'string') as string[])
    : []
  const orderedKeys = orderedSchemaPropertyKeys(rawProps, rawRequired)
  const isSingleClosedObject =
    orderedKeys.length === 1 &&
    rawRequired.length === 1 &&
    node['additionalProperties'] === false

  for (let i = 0; i < orderedKeys.length; i++) {
    const key = orderedKeys[i]!
    if (key.length === 0 || key.length > 64) {
      continue
    }
    const propSchema = rawProps[key]
    const prevKey = i > 0 ? orderedKeys[i - 1] : undefined
    const prevWasString =
      prevKey !== undefined && schemaValueOpener(rawProps[prevKey]) === '"'
    const nextKey = orderedKeys[i + 1]
    const nextOpener =
      nextKey !== undefined ? schemaValueOpener(rawProps[nextKey]) : ''
    recordPropertySchemaCandidates(
      {
        key,
        keyJson: JSON.stringify(key),
        isFirstRequired: i === 0 && rawRequired.includes(key),
        isSingleClosedObject,
        prevWasString,
        nextKeyJson:
          nextKey !== undefined ? JSON.stringify(nextKey) : undefined,
        nextOpener,
      },
      propSchema,
      add,
    )
    walkSchemaCandidates(propSchema, depth + 1, budget, add)
  }
}

function walkSchemaCandidates(
  node: unknown,
  depth: number,
  budget: { remaining: number },
  add: AddCandidate,
): void {
  if (
    depth > MAX_SCHEMA_WALK_DEPTH ||
    budget.remaining <= 0 ||
    !isPlainRecord(node)
  ) {
    return
  }
  budget.remaining -= 1

  for (const branchKey of ['oneOf', 'anyOf', 'allOf'] as const) {
    const branches = node[branchKey]
    if (Array.isArray(branches)) {
      for (const branch of branches) {
        walkSchemaCandidates(branch, depth + 1, budget, add)
      }
    }
  }

  for (const defsKey of ['$defs', 'definitions'] as const) {
    const defs = node[defsKey]
    if (isPlainRecord(defs)) {
      for (const defSchema of Object.values(defs)) {
        walkSchemaCandidates(defSchema, depth + 1, budget, add)
      }
    }
  }

  const rawProps = node['properties']
  if (isPlainRecord(rawProps)) {
    walkSchemaProperties(node, rawProps, depth, budget, add)
  }
  if (Object.hasOwn(node, 'items')) {
    walkSchemaCandidates(node['items'], depth + 1, budget, add)
  }
  if (isPlainRecord(node['additionalProperties'])) {
    walkSchemaCandidates(node['additionalProperties'], depth + 1, budget, add)
  }
}

/**
 * Extracts deterministic JSON key-colon-quote patterns, enum/const transitions,
 * and closed-object skeletons from a `response_format.json_schema` envelope or
 * raw JSON schema object.
 */
export function extractSchemaTrieCandidates(
  responseFormat: unknown,
  maxCandidates = DEFAULT_MAX_CANDIDATES,
): string[] {
  const root = unwrapSchemaRoot(responseFormat)
  if (root === null || maxCandidates <= 0) {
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
  walkSchemaCandidates(root, 0, { remaining: MAX_SCHEMA_WALK_NODES }, add)
  return Array.from(candidates.entries())
    .toSorted(compareCandidates)
    .slice(0, limit)
    .map(([text]) => text)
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
 * Extracts high-value identifiers, JSON keys, file paths, and backtick spans
 * from a completed assistant output for cross-call session trie seeding.
 */
export function extractSessionTrieCandidates(
  generatedText: string,
  maxCandidates = 48,
): string[] {
  const limit = Math.floor(maxCandidates)
  if (!Number.isFinite(limit) || limit <= 0 || generatedText.length === 0) {
    return []
  }
  const candidates = new Map<string, CandidateStats>()
  const add: AddCandidate = (raw, weight) => {
    addNormalizedCandidate(candidates, raw, weight)
  }
  extractBacktickSpans(generatedText, add)
  extractFilePaths(generatedText, add)
  extractIdentifierPaths(generatedText, add)
  extractJsonKeys(generatedText, add)
  return Array.from(candidates.entries())
    .toSorted(compareCandidates)
    .slice(0, limit)
    .map(([text]) => text)
}

interface SessionTrieEntry {
  count: number
  lastSeq: number
}

/**
 * Bounded LRU memory of accepted assistant output candidates for seeding
 * subsequent `diff_trie` builds in the same review/coding session.
 */
export class SessionDiffTrieMemory {
  private readonly _maxEntries: number
  private readonly _entries = new Map<string, SessionTrieEntry>()
  private _seq = 0

  constructor(maxEntries = 64) {
    this._maxEntries = Math.max(1, Math.floor(maxEntries))
  }

  get size(): number {
    return this._entries.size
  }

  clear(): void {
    this._entries.clear()
    this._seq = 0
  }

  recordOutput(text: string): number {
    const extracted = extractSessionTrieCandidates(text)
    for (const candidate of extracted) {
      this._seq += 1
      const existing = this._entries.get(candidate)
      if (existing !== undefined) {
        this._entries.delete(candidate)
        existing.count += 1
        existing.lastSeq = this._seq
        this._entries.set(candidate, existing)
      } else {
        if (this._entries.size >= this._maxEntries) {
          const oldest = this._entries.keys().next().value
          if (oldest !== undefined) {
            this._entries.delete(oldest)
          }
        }
        this._entries.set(candidate, { count: 1, lastSeq: this._seq })
      }
    }
    return extracted.length
  }

  getSeedCandidates(limit = 48): string[] {
    const cap = Math.floor(limit)
    if (!Number.isFinite(cap) || cap <= 0 || this._entries.size === 0) {
      return []
    }
    return Array.from(this._entries.entries())
      .toSorted((a, b) => {
        if (b[1].lastSeq !== a[1].lastSeq) {
          return b[1].lastSeq - a[1].lastSeq
        }
        return b[1].count - a[1].count
      })
      .slice(0, cap)
      .map(([text]) => text)
  }
}

/**
 * Extracts high-value code, hunk, symbol, schema, and PR-review spans from a
 * prompt or unified diff (plus optional `response_format.json_schema` and
 * cross-call session seeds), deduplicated and prioritized by frequency and
 * specificity.
 */
export function extractDiffTrieCandidates(
  promptText: string,
  maxCandidates = DEFAULT_MAX_CANDIDATES,
  responseFormat?: unknown,
  extraCandidates?: readonly string[],
): string[] {
  const limit = Math.floor(maxCandidates)
  if (!Number.isFinite(limit) || limit <= 0) {
    return []
  }
  const schemaRoot = unwrapSchemaRoot(responseFormat)
  const hasExtra = extraCandidates !== undefined && extraCandidates.length > 0
  if (promptText.length === 0 && schemaRoot === null && !hasExtra) {
    return []
  }

  const candidates = new Map<string, CandidateStats>()
  const add: AddCandidate = (raw, weight) => {
    addNormalizedCandidate(candidates, raw, weight)
  }

  if (promptText.length > 0) {
    const lines = promptText.split(/\r?\n/)
    extractDiffHeaderPaths(lines, add)
    extractHunkHeaders(lines, add)
    extractChangedHunkLines(lines, add)
    extractBacktickSpans(promptText, add)
    extractFilePaths(promptText, add)
    extractDeclarations(lines, add)
    extractIdentifierPaths(promptText, add)
    extractJsonKeys(promptText, add)

    const unescaped = maybeUnescapeJsonDiff(promptText)
    if (unescaped !== null) {
      const unescapedLines = unescaped.split(/\r?\n/)
      extractDiffHeaderPaths(unescapedLines, add)
      extractHunkHeaders(unescapedLines, add)
      extractChangedHunkLines(unescapedLines, add)
      extractDeclarations(unescapedLines, add)
      extractIdentifierPaths(unescaped, add)
    }
  }

  if (schemaRoot !== null) {
    walkSchemaCandidates(
      schemaRoot,
      0,
      { remaining: MAX_SCHEMA_WALK_NODES },
      add,
    )
  }

  if (extraCandidates !== undefined) {
    for (const cand of extraCandidates) {
      add(cand, 2)
    }
  }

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
