/**
 * @file Exact `/aiah` command grammar parser with CommonMark + HTML masking.
 *   Recognizes `/aiah` (case-insensitive) at line starts (with optional
 *   `[agent]` prefix) or sentence starts after `.`, `?`, or `!`, while
 *   ignoring examples inside block quotes, fenced code/suggestion blocks,
 *   inline code spans, HTML comments, `<code>`, and `<pre>`, as well as
 *   lookalikes and sign-off links alone.
 */

import type { AiahBotConfig, BotStructuredTask } from './config.mts'

export interface ValidatedCheckSpec {
  readonly name: string
  readonly file?: string | undefined
  readonly flags: readonly string[]
}

export type ParsedBotCommand =
  | {
      readonly kind: 'run'
      readonly check: ValidatedCheckSpec
      readonly note: string
      readonly rawRequest: string
      readonly truncated: boolean
      readonly agentPrefixed: boolean
    }
  | {
      readonly kind: 'run-auto'
      readonly question: string
      readonly rawRequest: string
      readonly truncated: boolean
      readonly agentPrefixed: boolean
    }
  | {
      readonly kind: 'task'
      readonly task: BotStructuredTask
      readonly prompt: string
      readonly rawRequest: string
      readonly truncated: boolean
      readonly agentPrefixed: boolean
    }
  | {
      readonly kind: 'review'
      readonly prompt: string
      readonly rawRequest: string
      readonly truncated: boolean
      readonly agentPrefixed: boolean
    }
  | {
      readonly kind: 'question'
      readonly prompt: string
      readonly rawRequest: string
      readonly truncated: boolean
      readonly agentPrefixed: boolean
    }
  | {
      readonly kind: 'invalid'
      readonly reason: string
      readonly help: string
      readonly rawRequest: string
      readonly truncated: boolean
      readonly agentPrefixed: boolean
    }

const SAFE_PATH_SEGMENT_RE = /^[A-Za-z0-9._@+-]+$/
const FENCE_OPEN_RE = /^[ \t]*(`{3,}|~{3,})(.*)$/
const BLOCKQUOTE_RE = /^ {0,3}>/
const BLANK_LINE_RE = /^[ \t]*$/
const INDENTED_CODE_RE = /^(?: {4}|\t)/
const HTML_COMMENT_OPEN = '<!--'
const HTML_COMMENT_CLOSE = '-->'
const MD_LINK_RE =
  /!?\[[^[\]\n]*\]\((?:https?:\/\/|\/)(?:\([^()\s]*\)|[^()\s])+(?:[ \t]+(?:"[^"\n]*"|'[^'\n]*'|\([^()\n]*\)))?\)/gi
const MD_REF_DEF_RE =
  /^[ \t]{0,3}\[([^[\]\n]+)\]:[ \t]*(?:<https?:\/\/[^>\s]+>|https?:\/\/\S+|\/\S+)(?:[ \t]+(?:"[^"\n]*"|'[^'\n]*'|\([^()\n]*\)))?[ \t]*$/gm
const MD_REF_LINK_RE = /!?\[([^[\]\n]*)\](?:\[([^[\]\n]*)\])?/g
const AUTOLINK_RE = /<https?:\/\/[^>\s]+>/gi
const BARE_URL_RE = /https?:\/\/\S+/gi
const HTML_COMMENT_STRIP_RE = /<!--[\s\S]*?-->/g
const SIGNOFF_NOISE_RE = /^[\s\-—–|·•:,.;!?/\\()[\]{}*_~`]+$/
const MASK_SENTINEL = '\0'

export function normalizeNewlines(text: string): string {
  return text.replaceAll('\r\n', '\n').replaceAll('\r', '\n')
}

function maskRange(chars: string[], start: number, end: number): void {
  const limit = Math.min(end, chars.length)
  for (let i = start; i < limit; i++) {
    if (chars[i] !== '\n') {
      chars[i] = MASK_SENTINEL
    }
  }
}

function isBackslashEscaped(text: string, pos: number): boolean {
  let slashes = 0
  for (let i = pos - 1; i >= 0 && text[i] === '\\'; i--) {
    slashes++
  }
  return slashes % 2 === 1
}

function isClosingFence(
  line: string,
  fenceChar: string,
  fenceLen: number,
): boolean {
  let i = 0
  while (i < line.length && (line[i] === ' ' || line[i] === '\t')) {
    i++
  }
  let count = 0
  while (i < line.length && line[i] === fenceChar) {
    count++
    i++
  }
  if (count < fenceLen) {
    return false
  }
  while (i < line.length) {
    if (line[i] !== ' ' && line[i] !== '\t') {
      return false
    }
    i++
  }
  return true
}

function parseOpeningFence(
  line: string,
): { char: string; length: number } | undefined {
  const match = FENCE_OPEN_RE.exec(line)
  if (!match) {
    return undefined
  }
  const fence = match[1]!
  const info = match[2] ?? ''
  // CommonMark: backtick fence info strings cannot contain backticks.
  if (fence[0] === '`' && info.includes('`')) {
    return undefined
  }
  return { char: fence[0]!, length: fence.length }
}

function findTagEnd(text: string, start: number): number {
  let quote: string | undefined
  for (let i = start; i < text.length; i++) {
    const ch = text[i]!
    if (quote !== undefined) {
      if (ch === quote) {
        quote = undefined
      }
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
    } else if (ch === '>') {
      return i
    }
  }
  return -1
}

function matchHtmlBlockTag(
  text: string,
  pos: number,
): { tag: 'code' | 'pre'; end: number; selfClosing: boolean } | undefined {
  if (text[pos] !== '<') {
    return undefined
  }
  const slice = text.slice(pos + 1, pos + 6).toLowerCase()
  let tag: 'code' | 'pre' | undefined
  if (slice.startsWith('code')) {
    tag = 'code'
  } else if (slice.startsWith('pre')) {
    tag = 'pre'
  } else {
    return undefined
  }
  const afterName = text[pos + 1 + tag.length]
  if (
    afterName !== '>' &&
    afterName !== '/' &&
    afterName !== ' ' &&
    afterName !== '\t' &&
    afterName !== '\n'
  ) {
    return undefined
  }
  const gt = findTagEnd(text, pos + 1 + tag.length)
  if (gt === -1) {
    return undefined
  }
  const selfClosing = text[gt - 1] === '/'
  return { tag, end: gt + 1, selfClosing }
}

const OPEN_TAG_HEAD_RE = /^<[A-Za-z][A-Za-z0-9:-]*(?=[>/ \t\n])/

function skipOpenHtmlTag(text: string, pos: number): number {
  const head = OPEN_TAG_HEAD_RE.exec(text.slice(pos, pos + 64))
  if (!head) {
    return -1
  }
  let quote: string | undefined
  for (let i = pos + head[0].length; i < text.length; i++) {
    const ch = text[i]!
    if (quote !== undefined) {
      if (ch === quote) {
        quote = undefined
      }
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
    } else if (ch === '<') {
      return -1
    } else if (ch === '>') {
      return i + 1
    }
  }
  return -1
}

function matchHtmlCloseTag(
  text: string,
  pos: number,
  tag: 'code' | 'pre',
): number {
  const closePrefix = `</${tag}`
  if (
    !text
      .slice(pos, pos + closePrefix.length)
      .toLowerCase()
      .startsWith(closePrefix)
  ) {
    return -1
  }
  const boundary = text[pos + closePrefix.length]
  if (
    boundary !== '>' &&
    boundary !== ' ' &&
    boundary !== '\t' &&
    boundary !== '\n'
  ) {
    return -1
  }
  const gt = text.indexOf('>', pos + closePrefix.length)
  return gt === -1 ? -1 : gt + 1
}

function findHtmlBlockClose(
  text: string,
  start: number,
  tag: 'code' | 'pre',
): number {
  let depth = 1
  let i = start
  while (i < text.length) {
    const nextLt = text.indexOf('<', i)
    if (nextLt === -1) {
      return text.length
    }
    if (text.startsWith(HTML_COMMENT_OPEN, nextLt)) {
      const closeIdx = text.indexOf(
        HTML_COMMENT_CLOSE,
        nextLt + HTML_COMMENT_OPEN.length,
      )
      if (closeIdx === -1) {
        return text.length
      }
      i = closeIdx + HTML_COMMENT_CLOSE.length
      continue
    }
    const closeEnd = matchHtmlCloseTag(text, nextLt, tag)
    if (closeEnd !== -1) {
      depth--
      i = closeEnd
      if (depth === 0) {
        return i
      }
      continue
    }
    const nested = matchHtmlBlockTag(text, nextLt)
    if (nested && nested.tag === tag && !nested.selfClosing) {
      depth++
      i = nested.end
      continue
    }
    const tagEnd = skipOpenHtmlTag(text, nextLt)
    i = tagEnd !== -1 ? tagEnd : nextLt + 1
  }
  return text.length
}

function findInlineCodeEnd(text: string, start: number): number {
  let tickLen = 0
  while (start + tickLen < text.length && text[start + tickLen] === '`') {
    tickLen++
  }
  let i = start + tickLen
  while (i < text.length) {
    if (text[i] === '`') {
      let run = 0
      while (i + run < text.length && text[i + run] === '`') {
        run++
      }
      if (run === tickLen) {
        return i + run
      }
      i += run
    } else {
      i++
    }
  }
  return -1
}

function advancePastFence(
  text: string,
  chars: string[],
  start: number,
  fenceChar: string,
  fenceLen: number,
): number {
  let pos = start
  let first = true
  while (pos <= text.length) {
    const nl = text.indexOf('\n', pos)
    const lineEnd = nl === -1 ? text.length : nl
    const line = text.slice(pos, lineEnd)
    maskRange(chars, pos, lineEnd)
    const nextPos = nl === -1 ? text.length : nl + 1
    if (!first && isClosingFence(line, fenceChar, fenceLen)) {
      return nextPos
    }
    first = false
    if (nl === -1) {
      return text.length
    }
    pos = nextPos
  }
  return text.length
}

interface LineMaskState {
  prevLineBlank: boolean
  inIndentedCode: boolean
}

function tryMaskAtLineStart(
  text: string,
  chars: string[],
  i: number,
  state: LineMaskState,
): number | undefined {
  const nl = text.indexOf('\n', i)
  const lineEnd = nl === -1 ? text.length : nl
  const nextLine = nl === -1 ? text.length : nl + 1
  const line = text.slice(i, lineEnd)
  if (BLANK_LINE_RE.test(line)) {
    state.prevLineBlank = true
    return nextLine
  }
  if (
    (state.prevLineBlank || state.inIndentedCode) &&
    INDENTED_CODE_RE.test(line)
  ) {
    maskRange(chars, i, lineEnd)
    state.prevLineBlank = false
    state.inIndentedCode = true
    return nextLine
  }
  state.prevLineBlank = false
  state.inIndentedCode = false
  const opened = parseOpeningFence(line)
  if (opened !== undefined) {
    return advancePastFence(text, chars, i, opened.char, opened.length)
  }
  if (BLOCKQUOTE_RE.test(line)) {
    maskRange(chars, i, lineEnd)
    return nextLine
  }
  return undefined
}

function tryMaskInlineOrHtml(
  text: string,
  chars: string[],
  i: number,
): number | undefined {
  if (isBackslashEscaped(text, i)) {
    return undefined
  }
  if (text.startsWith(HTML_COMMENT_OPEN, i)) {
    const closeIdx = text.indexOf(
      HTML_COMMENT_CLOSE,
      i + HTML_COMMENT_OPEN.length,
    )
    const end =
      closeIdx === -1 ? text.length : closeIdx + HTML_COMMENT_CLOSE.length
    maskRange(chars, i, end)
    return end
  }
  const htmlTag = matchHtmlBlockTag(text, i)
  if (htmlTag !== undefined) {
    const end = htmlTag.selfClosing
      ? htmlTag.end
      : findHtmlBlockClose(text, htmlTag.end, htmlTag.tag)
    maskRange(chars, i, end)
    return end
  }
  if (text[i] === '`') {
    const end = findInlineCodeEnd(text, i)
    if (end !== -1) {
      maskRange(chars, i, end)
      return end
    }
    let next = i
    while (next < text.length && text[next] === '`') {
      next++
    }
    return next
  }
  return undefined
}

/**
 * Replace all ignored Markdown/HTML regions with NUL sentinel characters while
 * preserving string length and newline offsets so trigger indices map 1:1 to
 * normalized input without creating fake leading/sentence whitespace. Uses a
 * single forward pass so outer blocks (e.g. fenced code or `<pre>`) take
 * precedence over inner delimiters.
 */
export function maskIgnoredRegions(input: string): string {
  const text = normalizeNewlines(input)
  const chars = text.split('')
  const state: LineMaskState = { prevLineBlank: true, inIndentedCode: false }
  let i = 0
  while (i < text.length) {
    const atLineStart = i === 0 || text[i - 1] === '\n'
    if (atLineStart) {
      const next = tryMaskAtLineStart(text, chars, i, state)
      if (next !== undefined) {
        i = next
        continue
      }
    }
    const next = tryMaskInlineOrHtml(text, chars, i)
    if (next !== undefined) {
      i = next
      continue
    }
    i++
  }
  return chars.join('')
}

function escapeRegExp(value: string): string {
  return value.replaceAll(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

interface TriggerMatch {
  readonly matchStartIndex: number
  readonly afterCommandIndex: number
  readonly agentPrefixed: boolean
}

function findTriggerCandidates(
  masked: string,
  command: string,
  allowAgentPrefix: boolean,
): TriggerMatch[] {
  const escapedCmd = escapeRegExp(command)
  const matches: TriggerMatch[] = []
  const agentPart = allowAgentPrefix ? '(?:(\\[agent\\])[ \\t]+)?' : ''
  const lineRe = new RegExp(
    `(?:^|\\n) {0,3}${agentPart}(${escapedCmd})(?=$|[ \\t\\n])`,
    'gi',
  )
  for (const m of masked.matchAll(lineRe)) {
    const start = m.index ?? 0
    const afterCommandIndex = start + m[0].length
    const agentPrefixed = allowAgentPrefix && m[1] !== undefined
    const matchStartIndex = agentPrefixed
      ? start + (m[0].startsWith('\n') ? 1 : 0)
      : afterCommandIndex - command.length
    matches.push({
      matchStartIndex,
      afterCommandIndex,
      agentPrefixed,
    })
  }
  const sentenceRe = new RegExp(
    `[.?!][ \\t]+(${escapedCmd})(?=$|[ \\t\\n])`,
    'gi',
  )
  for (const m of masked.matchAll(sentenceRe)) {
    const start = m.index ?? 0
    const afterCommandIndex = start + m[0].length
    const cmdStart = afterCommandIndex - command.length
    matches.push({
      matchStartIndex: cmdStart,
      afterCommandIndex,
      agentPrefixed: false,
    })
  }
  const sorted = matches.toSorted(
    (a, b) => a.afterCommandIndex - b.afterCommandIndex,
  )
  const deduped: TriggerMatch[] = []
  for (const item of sorted) {
    const prev = deduped.at(-1)
    if (
      prev === undefined ||
      prev.afterCommandIndex !== item.afterCommandIndex
    ) {
      deduped.push(item)
    }
  }
  return deduped
}

function normalizeRefLabel(label: string): string {
  return label.trim().replaceAll(/\s+/g, ' ').toLowerCase()
}

function stripReferenceLinks(text: string): string {
  const labels = new Set<string>()
  const withoutDefs = text.replaceAll(MD_REF_DEF_RE, (_match, rawLabel) => {
    labels.add(normalizeRefLabel(String(rawLabel)))
    return ' '
  })
  if (labels.size === 0) {
    return text
  }
  return withoutDefs.replaceAll(
    MD_REF_LINK_RE,
    (full, textPart: string, refPart?: string) => {
      const key =
        refPart !== undefined && refPart.length > 0
          ? normalizeRefLabel(refPart)
          : normalizeRefLabel(textPart)
      return labels.has(key) ? ' ' : full
    },
  )
}

export function isSignOffOrEmpty(requestBody: string): boolean {
  const withoutComments = requestBody
    .replaceAll(HTML_COMMENT_STRIP_RE, ' ')
    .trim()
  if (withoutComments.length === 0) {
    return true
  }
  let stripped = stripReferenceLinks(withoutComments)
  for (let pass = 0; pass < 4; pass++) {
    const next = stripped.replaceAll(MD_LINK_RE, ' ')
    if (next === stripped) {
      break
    }
    stripped = next
  }
  stripped = stripped
    .replaceAll(AUTOLINK_RE, ' ')
    .replaceAll(BARE_URL_RE, ' ')
    .trim()
  if (stripped.length === 0) {
    return true
  }
  return SIGNOFF_NOISE_RE.test(stripped)
}

export function validateSafeRepoPath(candidate: string): string | undefined {
  if (
    candidate.length === 0 ||
    candidate.length > 260 ||
    candidate.startsWith('/') ||
    candidate.startsWith('~') ||
    candidate.startsWith('-') ||
    candidate.includes('\\') ||
    candidate.includes('\0')
  ) {
    return undefined
  }
  const segments = candidate.split('/')
  for (const segment of segments) {
    if (
      segment.length === 0 ||
      segment === '.' ||
      segment === '..' ||
      !SAFE_PATH_SEGMENT_RE.test(segment)
    ) {
      return undefined
    }
  }
  return segments.join('/')
}

function buildUsageHelp(config: AiahBotConfig): string {
  const checks = Object.keys(config.checks.allowed).toSorted().join(', ')
  const tasks = config.interactive.structuredTasks.join(', ')
  const cmd = config.trigger.command
  return [
    `Supported forms:`,
    `- \`${cmd} <question>\``,
    `- \`${cmd} review [focus]\``,
    `- \`${cmd} run [pnpm] <check> [file] [flags]\` (checks: ${checks})`,
    `- \`${cmd} run auto [question]\``,
    ...(tasks.length > 0
      ? [`- \`${cmd} <task> [note]\` (tasks: ${tasks})`]
      : []),
  ].join('\n')
}

function parseRunArgs(
  checkName: string,
  argTokens: readonly string[],
  config: AiahBotConfig,
): { ok: true; spec: ValidatedCheckSpec } | { ok: false; reason: string } {
  const checkCfg = config.checks.allowed[checkName]
  if (checkCfg === undefined) {
    const names = Object.keys(config.checks.allowed).toSorted().join(', ')
    return {
      ok: false,
      reason: `Unknown check "${checkName}". Allowed checks: ${names}, or "auto".`,
    }
  }
  const allowedFlags = new Set(checkCfg.allowFlags)
  const flags: string[] = []
  const seenFlags = new Set<string>()
  let file: string | undefined

  for (const token of argTokens) {
    if (token.startsWith('-')) {
      if (!allowedFlags.has(token)) {
        const list =
          checkCfg.allowFlags.length > 0
            ? checkCfg.allowFlags.join(', ')
            : 'none'
        return {
          ok: false,
          reason: `Flag "${token}" is not approved for check "${checkName}". Approved flags: ${list}.`,
        }
      }
      if (!seenFlags.has(token)) {
        seenFlags.add(token)
        flags.push(token)
      }
      continue
    }
    if (!checkCfg.allowSingleFile) {
      return {
        ok: false,
        reason: `Check "${checkName}" does not accept a file path argument.`,
      }
    }
    if (file !== undefined) {
      return {
        ok: false,
        reason: `Check "${checkName}" accepts at most one file path on the same line.`,
      }
    }
    const safePath = validateSafeRepoPath(token)
    if (safePath === undefined) {
      return {
        ok: false,
        reason: `Invalid repository file path "${token}". Use a relative path without "..", leading "/", or shell characters.`,
      }
    }
    file = safePath
  }
  return {
    ok: true,
    spec: {
      name: checkName,
      ...(file !== undefined ? { file } : {}),
      flags,
    },
  }
}

function parseRunCommand(
  firstLine: string,
  restLines: string,
  rawRequest: string,
  truncated: boolean,
  agentPrefixed: boolean,
  config: AiahBotConfig,
): ParsedBotCommand {
  const tokens = firstLine
    .trim()
    .split(/[ \t]+/)
    .filter(Boolean)
  const afterRun = tokens.slice(1)
  if (afterRun.length === 0) {
    return {
      kind: 'invalid',
      reason: 'Missing check name after "run".',
      help: buildUsageHelp(config),
      rawRequest,
      truncated,
      agentPrefixed,
    }
  }
  let idx = 0
  let usedPnpm = false
  if (afterRun[idx]?.toLowerCase() === 'pnpm') {
    usedPnpm = true
    idx++
    if (afterRun[idx]?.toLowerCase() === 'run') {
      idx++
    }
  }
  const targetRaw = afterRun[idx]
  if (targetRaw === undefined) {
    return {
      kind: 'invalid',
      reason: 'Missing check name after "pnpm".',
      help: buildUsageHelp(config),
      rawRequest,
      truncated,
      agentPrefixed,
    }
  }
  const target = targetRaw.toLowerCase()
  if (target === 'auto') {
    if (usedPnpm) {
      return {
        kind: 'invalid',
        reason: '"run auto" does not take a "pnpm" prefix.',
        help: buildUsageHelp(config),
        rawRequest,
        truncated,
        agentPrefixed,
      }
    }
    const sameLineRest = afterRun
      .slice(idx + 1)
      .join(' ')
      .trim()
    const question = [sameLineRest, restLines].filter(Boolean).join('\n').trim()
    return {
      kind: 'run-auto',
      question,
      rawRequest,
      truncated,
      agentPrefixed,
    }
  }
  const parsed = parseRunArgs(target, afterRun.slice(idx + 1), config)
  if (!parsed.ok) {
    return {
      kind: 'invalid',
      reason: parsed.reason,
      help: buildUsageHelp(config),
      rawRequest,
      truncated,
      agentPrefixed,
    }
  }
  return {
    kind: 'run',
    check: parsed.spec,
    note: restLines,
    rawRequest,
    truncated,
    agentPrefixed,
  }
}

function classifyRequest(
  rawBody: string,
  agentPrefixed: boolean,
  config: AiahBotConfig,
): ParsedBotCommand {
  const maxChars = config.budgets.maxRequestChars
  const trimmed = rawBody.trim()
  const truncated = trimmed.length > maxChars
  const rawRequest = truncated ? trimmed.slice(0, maxChars).trimEnd() : trimmed

  const nl = rawRequest.indexOf('\n')
  const firstLine = nl === -1 ? rawRequest : rawRequest.slice(0, nl)
  const restLines = nl === -1 ? '' : rawRequest.slice(nl + 1).trim()
  const firstWordMatch = /^(\S+)(.*)$/.exec(firstLine.trim())
  const firstWordRaw = firstWordMatch?.[1] ?? ''
  const firstWord = firstWordRaw.toLowerCase()
  const firstWordClean = firstWord.replace(/[:,.!?]+$/, '')

  if (firstWord === 'run') {
    return parseRunCommand(
      firstLine,
      restLines,
      rawRequest,
      truncated,
      agentPrefixed,
      config,
    )
  }

  const allowedTasks = new Set<string>(config.interactive.structuredTasks)
  if (allowedTasks.has(firstWordClean)) {
    const inlineRest = (firstWordMatch?.[2] ?? '').trim()
    const prompt = [inlineRest, restLines].filter(Boolean).join('\n').trim()
    return {
      kind: 'task',
      task: firstWordClean as BotStructuredTask,
      prompt,
      rawRequest,
      truncated,
      agentPrefixed,
    }
  }

  if (firstWordClean === 'review') {
    return {
      kind: 'review',
      prompt: rawRequest,
      rawRequest,
      truncated,
      agentPrefixed,
    }
  }

  return {
    kind: 'question',
    prompt: rawRequest,
    rawRequest,
    truncated,
    agentPrefixed,
  }
}

export interface ParsedBotCommandMatch {
  readonly command: ParsedBotCommand
  readonly precedingContext: string
}

/**
 * Parse a GitHub comment, review body, or issue body for an actionable `/aiah`
 * command along with any bounded text preceding the matched trigger.
 */
export function parseBotCommandMatch(
  body: string,
  config: AiahBotConfig,
): ParsedBotCommandMatch | undefined {
  const normalized = normalizeNewlines(body)
  const masked = maskIgnoredRegions(normalized)
  const candidates = findTriggerCandidates(
    masked,
    config.trigger.command,
    config.trigger.allowAgentPrefix,
  )
  for (let i = 0; i < candidates.length; i++) {
    const candidate = candidates[i]!
    const nextCandidate = candidates[i + 1]
    const segmentEnd =
      nextCandidate === undefined
        ? normalized.length
        : nextCandidate.matchStartIndex
    const checkSlice = normalized.slice(candidate.afterCommandIndex, segmentEnd)
    if (isSignOffOrEmpty(checkSlice)) {
      continue
    }
    const rawSlice = normalized.slice(candidate.afterCommandIndex)
    const precedingContext = normalized
      .slice(0, candidate.matchStartIndex)
      .trim()
      .slice(0, config.budgets.maxRequestChars)
    return {
      command: classifyRequest(rawSlice, candidate.agentPrefixed, config),
      precedingContext,
    }
  }
  return undefined
}

/**
 * Parse a GitHub comment, review body, or issue body for an actionable `/aiah`
 * command. Returns `undefined` when no actionable command is present.
 */
export function parseBotCommand(
  body: string,
  config: AiahBotConfig,
): ParsedBotCommand | undefined {
  return parseBotCommandMatch(body, config)?.command
}
