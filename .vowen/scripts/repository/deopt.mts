import { spawnSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
} from 'node:fs'
import os from 'node:os'
import { join, resolve } from 'node:path'

export type DeoptLang = 'js' | 'rs' | 'go' | 'cpp'
export type DeoptSeverity = 'low' | 'medium' | 'high'
export type DeoptMode =
  | 'deopt-js'
  | 'deopt-rs'
  | 'deopt-go'
  | 'deopt-cpp'
  | 'v8-bundle-proof'
  | 'command'

export interface DeoptFinding {
  lang: DeoptLang
  issue: string
  severity: DeoptSeverity
  file: string
  line: number
  column: number
  detail: string
}

export interface DeoptTarget {
  name: string
  lang: DeoptLang
  mode: DeoptMode
  command: string[]
  cwd?: string
  include?: string[]
  ignore?: string[]
  failOnSeverities?: DeoptSeverity[]
  maxFindings?: number
}

export interface DeoptConfig {
  include?: string[]
  ignore?: string[]
  failOnSeverities?: DeoptSeverity[]
  targets: DeoptTarget[]
}

export interface DeoptProcessResult {
  status: number
  stdout: string
  stderr: string
}

export interface DeoptRunOptions {
  lang?: DeoptLang
  runProcess?: (
    bin: string,
    binArgs: string[],
    cwd: string,
    env?: NodeJS.ProcessEnv,
  ) => DeoptProcessResult
}

const HEADING_RE = /^##\s+(.+?)\s+\((low|medium|high)\)\s*$/
const BULLET_RE = /^-\s+(.+?):(\d+):(\d+)(?:\s{2,}(.+))?$/
const GO_ESCAPE_RE = /^(.+?):(\d+):(\d+):\s+(.+)$/
const CPP_OPT_RE = /^(.+?):(\d+):(\d+):\s+(error|warning|remark):\s+(.+)$/

export function parseDeoptMarkdown(markdown: string): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  let currentIssue = ''
  let currentSeverity: DeoptSeverity = 'low'

  for (const rawLine of markdown.split(/\r?\n/)) {
    const line = rawLine.trimEnd()
    const headingMatch = HEADING_RE.exec(line)
    if (headingMatch) {
      currentIssue = headingMatch[1]!
      currentSeverity = headingMatch[2] as DeoptSeverity
      continue
    }
    if (!currentIssue) {
      continue
    }
    const bulletMatch = BULLET_RE.exec(line)
    if (!bulletMatch) {
      continue
    }
    findings.push({
      lang: 'js',
      issue: currentIssue,
      severity: currentSeverity,
      file: bulletMatch[1]!.replaceAll('\\', '/'),
      line: Number(bulletMatch[2]!),
      column: Number(bulletMatch[3]!),
      detail: bulletMatch[4] ?? '',
    })
  }

  return findings
}

export function parseGoEscapeOutput(output: string): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  for (const rawLine of output.split(/\r?\n/)) {
    const match = GO_ESCAPE_RE.exec(rawLine.trimEnd())
    if (!match) {
      continue
    }
    const message = match[4]!
    let issue = ''
    let severity: DeoptSeverity = 'low'
    if (
      message.includes('escapes to heap') ||
      message.includes('moved to heap')
    ) {
      issue = 'go: heap escape'
      severity = 'high'
    } else if (message.includes('cannot inline')) {
      issue = 'go: inline missed'
      severity = 'medium'
    } else {
      continue
    }
    findings.push({
      lang: 'go',
      issue,
      severity,
      file: match[1]!.replaceAll('\\', '/'),
      line: Number(match[2]!),
      column: Number(match[3]!),
      detail: message,
    })
  }
  return findings
}

export function parseCppOptOutput(output: string): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  for (const rawLine of output.split(/\r?\n/)) {
    const match = CPP_OPT_RE.exec(rawLine.trimEnd())
    if (!match) {
      continue
    }
    const level = match[4]!
    const severity: DeoptSeverity = level === 'remark' ? 'medium' : 'high'
    findings.push({
      lang: 'cpp',
      issue: `cpp: ${level}`,
      severity,
      file: match[1]!.replaceAll('\\', '/'),
      line: Number(match[2]!),
      column: Number(match[3]!),
      detail: match[5]!,
    })
  }
  return findings
}

const V8_LOCATION_RE =
  /((?:file:\/\/)?[^\s(),'"<>]+\.(?:[cm]?js|[cm]?ts)):(\d+):(\d+)/u
const V8_TRACE_FILE_RE =
  /<((?:file:\/\/)?[^<>(),'"\r\n]+\.(?:[cm]?js|[cm]?ts))>/u
const V8_NODE_BUILTIN_RE = /\bnode:[^\s,"'>)]+/u
const V8_NODE_BUILTIN_LOC_RE = /^(node:[^\s,"'>)]+?)(?::(\d+):(\d+))?$/u
const V8_DEOPT_AT_TARGET_RE =
  /^((?:file:\/\/)?.+\.(?:[cm]?js|[cm]?ts)):(\d+):(\d+)$/u
const V8_CODE_CREATION_RE =
  /^code-creation,[^,]*,[^,]*,\d+,(0x[0-9a-f]+),(\d+),(.*)$/iu
const V8_CODE_MOVE_RE = /^code-move,(0x[0-9a-f]+),(0x[0-9a-f]+)/iu
const V8_MAP_NORM_CSV_RE =
  /^map,(?:Normalize|NormalizeCached),\d+,0x[0-9a-f]+,0x[0-9a-f]+,(0x[0-9a-f]+),(-?\d+),(-?\d+),Normalize_AttributesMismatchProtoMap/iu
const V8_DEOPT_LINE_RE =
  /\[(?:bailout|deoptimizing)\s+\((?:kind:\s*)?(?:DEOPT\s+)?(deopt-\w+|eager|lazy|soft)(?:,\s*reason:\s*([^)]+))?\)/iu
const V8_DEOPT_AT_RE = /;;;\s*deoptimize at\s+<([^>]+)>/u
const V8_IC_MEGA_RE = /\b([A-Za-z]*IC)\b[^[\n]*\(([^)\n]*->MEGAMORPHIC)\)/u
const V8_LOG_IC_CSV_RE =
  /^([A-Za-z]*IC),(0x[0-9a-f]+),\d+,(-?\d+),(-?\d+),([^,]+),N,/iu
const ROLLDOWN_REGION_BANNER_RE = /^\/\/\s*#region\s+(.+\.[cm]?[jt]s)\s*$/u
const ROLLDOWN_PLAIN_BANNER_RE = /^\/\/\s+(\S+\.[cm]?[jt]s)\s*$/u
const ROLLDOWN_ENDREGION_RE = /^\/\/\s*#endregion\b/u
const NODE_MODULES_SEGMENT_RE = /(?:^|\/)node_modules\//u

interface V8CodeRange {
  readonly start: bigint
  readonly end: bigint
  readonly file: string
}

function normalizeV8File(raw: string, rootDir?: string): string {
  let clean = raw.replaceAll('\\', '/')
  if (clean.startsWith('file://')) {
    clean = clean.slice('file://'.length)
    try {
      clean = decodeURIComponent(clean)
    } catch {
      // Keep undecoded path if percent-encoding is malformed.
    }
    if (/^\/[A-Za-z]:\//u.test(clean)) {
      clean = clean.slice(1)
    }
  }
  if (rootDir) {
    const normRoot = rootDir.replaceAll('\\', '/').replace(/\/+$/u, '')
    if (clean.startsWith(`${normRoot}/`)) {
      clean = clean.slice(normRoot.length + 1)
    }
  }
  return clean
}

export function isLineInVendoredBundleSection(
  rootDir: string,
  relFile: string,
  line: number,
  sectionCache: Map<string, readonly string[]>,
): boolean {
  let lines = sectionCache.get(relFile)
  if (!lines) {
    const abs = resolve(rootDir, relFile)
    lines = existsSync(abs) ? readFileSync(abs, 'utf8').split('\n') : []
    sectionCache.set(relFile, lines)
  }
  const start = Math.min(line - 2, lines.length - 1)
  for (let i = start; i >= 0; i -= 1) {
    const raw = lines[i]!
    if (!raw.startsWith('//')) {
      continue
    }
    if (ROLLDOWN_ENDREGION_RE.test(raw)) {
      return false
    }
    const m =
      ROLLDOWN_REGION_BANNER_RE.exec(raw) ?? ROLLDOWN_PLAIN_BANNER_RE.exec(raw)
    if (m) {
      return NODE_MODULES_SEGMENT_RE.test(m[1]!.replaceAll('\\', '/'))
    }
  }
  return false
}

function resolveCodeCreationFile(
  rest: string,
  rootDir?: string,
): string | undefined {
  const builtin = V8_NODE_BUILTIN_RE.exec(rest)
  if (builtin) {
    return builtin[0]
  }
  const loc = V8_LOCATION_RE.exec(rest)
  if (loc) {
    return normalizeV8File(loc[1]!, rootDir)
  }
  const traceFile = V8_TRACE_FILE_RE.exec(rest)
  if (traceFile) {
    return normalizeV8File(traceFile[1]!, rootDir)
  }
  if (rest.includes('node:') || rest.includes('internal/')) {
    return 'node:internal'
  }
  return undefined
}

function buildV8CodeAddressIndex(
  lines: readonly string[],
  rootDir?: string,
): readonly V8CodeRange[] {
  const byStart = new Map<bigint, V8CodeRange>()
  for (let i = 0, { length } = lines; i < length; i += 1) {
    const line = lines[i]!
    if (line.startsWith('code-creation,')) {
      const m = V8_CODE_CREATION_RE.exec(line)
      if (!m) {
        continue
      }
      const file = resolveCodeCreationFile(m[3]!, rootDir)
      if (!file) {
        continue
      }
      const start = BigInt(m[1]!)
      const size = BigInt(m[2]!)
      byStart.set(start, { start, end: start + (size > 0n ? size : 1n), file })
    } else if (line.startsWith('code-move,')) {
      const mv = V8_CODE_MOVE_RE.exec(line)
      if (!mv) {
        continue
      }
      const from = BigInt(mv[1]!)
      const to = BigInt(mv[2]!)
      const existing = byStart.get(from)
      if (existing) {
        byStart.delete(from)
        const span = existing.end - existing.start
        byStart.set(to, { start: to, end: to + span, file: existing.file })
      }
    }
  }
  return [...byStart.values()].toSorted((a, b) =>
    a.start < b.start ? -1 : a.start > b.start ? 1 : 0,
  )
}

function lookupV8CodeAddress(
  ranges: readonly V8CodeRange[] | undefined,
  hexAddr: string,
): string | undefined {
  if (!ranges || ranges.length === 0) {
    return undefined
  }
  const pc = BigInt(hexAddr)
  if (pc === 0n) {
    return undefined
  }
  let lo = 0
  let hi = ranges.length - 1
  let candidate = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (ranges[mid]!.start <= pc) {
      candidate = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  if (candidate === -1) {
    return undefined
  }
  const hit = ranges[candidate]!
  return pc < hit.end ? hit.file : undefined
}

function parsePositiveIntOrOne(raw: string | undefined): number {
  const n = Number(raw)
  return Number.isFinite(n) && n > 0 ? n : 1
}

function extractTraceFileLocation(
  line: string,
  options: { defaultFile?: string; rootDir?: string },
): { file: string; line: number; column: number } {
  const loc = V8_LOCATION_RE.exec(line)
  if (loc) {
    return {
      file: normalizeV8File(loc[1]!, options.rootDir),
      line: parsePositiveIntOrOne(loc[2]),
      column: parsePositiveIntOrOne(loc[3]),
    }
  }
  const builtin = V8_NODE_BUILTIN_RE.exec(line)
  if (builtin) {
    return { file: builtin[0], line: 1, column: 1 }
  }
  const traceFile = V8_TRACE_FILE_RE.exec(line)
  if (traceFile) {
    return {
      file: normalizeV8File(traceFile[1]!, options.rootDir),
      line: 1,
      column: 1,
    }
  }
  return { file: options.defaultFile ?? 'node:internal', line: 1, column: 1 }
}

function parseV8MapLogLine(
  line: string,
  codeRanges: readonly V8CodeRange[] | undefined,
  options: { defaultFile?: string; rootDir?: string },
): DeoptFinding | undefined {
  if (
    line.startsWith('script-source,') ||
    line.startsWith('code-creation,') ||
    !line.includes('Normalize_AttributesMismatchProtoMap')
  ) {
    return undefined
  }
  const csv = V8_MAP_NORM_CSV_RE.exec(line)
  if (csv && codeRanges) {
    return {
      lang: 'js',
      issue: 'v8: Normalize_AttributesMismatchProtoMap',
      severity: 'high',
      file: lookupV8CodeAddress(codeRanges, csv[1]!) ?? 'node:internal',
      line: parsePositiveIntOrOne(csv[2]),
      column: parsePositiveIntOrOne(csv[3]),
      detail: line.trim().slice(0, 240),
    }
  }
  const loc = extractTraceFileLocation(line, options)
  return {
    lang: 'js',
    issue: 'v8: Normalize_AttributesMismatchProtoMap',
    severity: 'high',
    file: loc.file,
    line: loc.line,
    column: loc.column,
    detail: line.trim().slice(0, 240),
  }
}

export function parseV8MapLog(
  logText: string,
  options: { defaultFile?: string; rootDir?: string } = {},
): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  const lines = logText.split(/\r?\n/u)
  const codeRanges = logText.includes('code-creation,')
    ? buildV8CodeAddressIndex(lines, options.rootDir)
    : undefined

  for (let i = 0, { length } = lines; i < length; i += 1) {
    const finding = parseV8MapLogLine(lines[i]!, codeRanges, options)
    if (finding) {
      findings.push(finding)
    }
  }
  return findings
}

function extractVerboseDeoptLocation(
  lines: readonly string[],
  startIndex: number,
  options: { defaultFile?: string; rootDir?: string },
): { file: string; line: number; column: number } | undefined {
  const limit = Math.min(lines.length, startIndex + 21)
  for (let j = startIndex + 1; j < limit; j += 1) {
    const nextLine = lines[j]!
    if (
      nextLine.includes('[bailout end') ||
      nextLine.includes('reading input frame') ||
      nextLine.includes('translating interpreted frame') ||
      V8_DEOPT_LINE_RE.test(nextLine)
    ) {
      break
    }
    const atMatch = V8_DEOPT_AT_RE.exec(nextLine)
    if (!atMatch) {
      continue
    }
    const target = atMatch[1]!
    const exactLoc = V8_DEOPT_AT_TARGET_RE.exec(target)
    if (exactLoc) {
      return {
        file: normalizeV8File(exactLoc[1]!, options.rootDir),
        line: parsePositiveIntOrOne(exactLoc[2]),
        column: parsePositiveIntOrOne(exactLoc[3]),
      }
    }
    const builtin = V8_NODE_BUILTIN_LOC_RE.exec(target)
    if (builtin) {
      return {
        file: builtin[1]!,
        line: parsePositiveIntOrOne(builtin[2]),
        column: parsePositiveIntOrOne(builtin[3]),
      }
    }
    break
  }
  return undefined
}

export function parseV8TraceDeopt(
  traceText: string,
  options: { defaultFile?: string; rootDir?: string } = {},
): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  const lines = traceText.split(/\r?\n/u)
  for (let i = 0, { length } = lines; i < length; i += 1) {
    const line = lines[i]!
    const m = V8_DEOPT_LINE_RE.exec(line)
    if (!m) {
      continue
    }
    const kind = m[1]!.toLowerCase()
    const reason = (m[2] ?? 'unknown').trim()
    const loc =
      extractVerboseDeoptLocation(lines, i, options) ??
      extractTraceFileLocation(line, options)
    const isHigh =
      kind.includes('eager') ||
      reason.includes('wrong map') ||
      reason.includes('not a Smi')
    findings.push({
      lang: 'js',
      issue: `deopt: ${reason}`,
      severity: isHigh ? 'high' : 'medium',
      file: loc.file,
      line: loc.line,
      column: loc.column,
      detail: line.trim().slice(0, 240),
    })
  }
  return findings
}

export function parseV8TraceIc(
  traceText: string,
  options: { defaultFile?: string; rootDir?: string } = {},
): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  const lines = traceText.split(/\r?\n/u)
  const codeRanges = traceText.includes('code-creation,')
    ? buildV8CodeAddressIndex(lines, options.rootDir)
    : undefined

  for (let i = 0, { length } = lines; i < length; i += 1) {
    const line = lines[i]!
    const m = V8_IC_MEGA_RE.exec(line)
    if (m) {
      const loc = extractTraceFileLocation(line, options)
      findings.push({
        lang: 'js',
        issue: 'ic: megamorphic',
        severity: 'high',
        file: loc.file,
        line: loc.line,
        column: loc.column,
        detail: `${m[1]} (${m[2]})`,
      })
      continue
    }
    const csv = V8_LOG_IC_CSV_RE.exec(line)
    if (csv) {
      const loc = V8_LOCATION_RE.exec(line)
      const resolvedFile = loc
        ? normalizeV8File(loc[1]!, options.rootDir)
        : lookupV8CodeAddress(codeRanges, csv[2]!)
      if (!resolvedFile) {
        continue
      }
      findings.push({
        lang: 'js',
        issue: 'ic: megamorphic',
        severity: 'high',
        file: resolvedFile,
        line: parsePositiveIntOrOne(csv[3]),
        column: parsePositiveIntOrOne(csv[4]),
        detail: `${csv[1]} (${csv[5]}->N)`,
      })
    }
  }
  return findings
}

export function filterProjectFindings(
  findings: DeoptFinding[],
  opts: {
    include: string[]
    ignore: string[]
    severities: ReadonlySet<DeoptSeverity>
  },
): DeoptFinding[] {
  const matched: DeoptFinding[] = []
  for (const finding of findings) {
    if (!opts.severities.has(finding.severity)) {
      continue
    }
    if (
      finding.file.startsWith('node:') ||
      finding.file.includes('node_modules/') ||
      finding.file.startsWith('/usr/') ||
      finding.file.startsWith('/opt/')
    ) {
      continue
    }
    if (opts.ignore.some(prefix => finding.file.startsWith(prefix))) {
      continue
    }
    if (
      opts.include.length > 0 &&
      !opts.include.some(prefix => finding.file.startsWith(prefix))
    ) {
      continue
    }
    matched.push(finding)
  }
  return matched
}

function defaultRunProcess(
  bin: string,
  binArgs: string[],
  cwd: string,
  env?: NodeJS.ProcessEnv,
): DeoptProcessResult {
  const result = spawnSync(bin, binArgs, {
    cwd,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    ...(env ? { env } : {}),
  })
  if (result.error) {
    throw result.error
  }
  return {
    status: result.status ?? 1,
    stdout: result.stdout ?? '',
    stderr: result.stderr ?? '',
  }
}

function readDeoptConfig(root: string): DeoptConfig | null {
  const file = resolve(root, '.config/deopt.json')
  if (!existsSync(file)) {
    return null
  }
  return JSON.parse(readFileSync(file, 'utf8')) as DeoptConfig
}

function parseDeoptArgs(args: string[]): {
  strict: boolean
  targetName: string
  adhocCommand: string[]
} {
  let strict = false
  let targetName = ''
  const dashDashIndex = args.indexOf('--')
  const flagArgs = dashDashIndex === -1 ? args : args.slice(0, dashDashIndex)
  const adhocCommand = dashDashIndex === -1 ? [] : args.slice(dashDashIndex + 1)

  for (const arg of flagArgs) {
    if (arg === '--strict') {
      strict = true
      continue
    }
    if (arg.startsWith('--target=')) {
      targetName = arg.slice('--target='.length)
      continue
    }
    throw new Error(`Unknown check:deopt option: ${arg}`)
  }

  return { strict, targetName, adhocCommand }
}

function selectDeoptTargets(
  config: DeoptConfig | null,
  adhocCommand: string[],
  targetName: string,
  lang?: DeoptLang,
): DeoptTarget[] | null {
  if (adhocCommand.length > 0) {
    return [
      {
        name: 'adhoc',
        lang: lang ?? 'js',
        mode: 'deopt-js',
        command: adhocCommand,
      },
    ]
  }
  if (!config) {
    console.log('deopt check: no .config/deopt.json configured; skipping.')
    return null
  }
  let selected = lang
    ? config.targets.filter(t => t.lang === lang)
    : config.targets
  if (targetName) {
    selected = selected.filter(t => t.name === targetName)
    if (selected.length === 0) {
      throw new Error(`Unknown deopt target: ${targetName}`)
    }
    return selected
  }
  if (selected.length === 0) {
    const label = lang ? ` [${lang}]` : ''
    console.log(`deopt check${label}: no targets configured; skipping.`)
    return null
  }
  return selected
}

function executeDeoptTarget(
  root: string,
  target: DeoptTarget,
  runProcess: NonNullable<DeoptRunOptions['runProcess']>,
): { result: DeoptProcessResult; v8MapLogText: string } {
  const cwd = target.cwd ? resolve(root, target.cwd) : root
  if (target.mode === 'deopt-js') {
    const deoptBin = resolve(root, 'node_modules/.bin/deopt')
    if (!existsSync(deoptBin)) {
      throw new Error(
        'Cannot find @e18e/deopt. Install pinned dependencies with pnpm install.',
      )
    }
    return {
      result: runProcess(deoptBin, ['--md', '--', ...target.command], cwd),
      v8MapLogText: '',
    }
  }
  if (target.mode === 'v8-bundle-proof') {
    const tmpDir = mkdtempSync(join(os.tmpdir(), 'vowen-v8-proof-'))
    const logFile = join(tmpDir, 'v8-maps.log')
    try {
      const nodeArgs = [
        '--trace-deopt',
        '--trace-deopt-verbose',
        '--trace-file-names',
        '--log-code',
        '--log-ic',
        '--log-maps',
        '--no-logfile-per-isolate',
        `--logfile=${logFile}`,
        ...target.command,
      ]
      const result = runProcess(process.execPath, nodeArgs, cwd)
      const v8MapLogText = existsSync(logFile)
        ? readFileSync(logFile, 'utf8')
        : ''
      return { result, v8MapLogText }
    } finally {
      rmSync(tmpDir, { recursive: true, force: true })
    }
  }
  if (target.mode === 'deopt-go') {
    const goBuildCache = process.env.GOCACHE || resolve(root, '.cache/go/build')
    const goModCache = process.env.GOMODCACHE || resolve(root, '.cache/go/mod')
    mkdirSync(goBuildCache, { recursive: true })
    mkdirSync(goModCache, { recursive: true })
    return {
      result: runProcess(target.command[0]!, target.command.slice(1), cwd, {
        ...process.env,
        GOCACHE: goBuildCache,
        GOMODCACHE: goModCache,
      }),
      v8MapLogText: '',
    }
  }
  return {
    result: runProcess(target.command[0]!, target.command.slice(1), cwd),
    v8MapLogText: '',
  }
}

function parseTargetDeoptFindings(
  root: string,
  target: DeoptTarget,
  result: DeoptProcessResult,
  v8MapLogText: string,
): DeoptFinding[] {
  const combined = `${result.stdout}\n${result.stderr}`
  if (target.mode === 'deopt-js') {
    return parseDeoptMarkdown(result.stdout)
  }
  if (target.mode === 'v8-bundle-proof') {
    const sectionCache = new Map<string, readonly string[]>()
    const keepAuthored = (f: DeoptFinding): boolean =>
      f.file.startsWith('node:') ||
      f.file.includes('node_modules/') ||
      !isLineInVendoredBundleSection(root, f.file, f.line, sectionCache)
    return [
      ...parseV8MapLog(v8MapLogText, { rootDir: root }),
      ...parseV8TraceDeopt(combined, { rootDir: root }).filter(keepAuthored),
      ...parseV8TraceIc(`${combined}\n${v8MapLogText}`, {
        rootDir: root,
      }).filter(keepAuthored),
    ]
  }
  return target.mode === 'deopt-go'
    ? parseGoEscapeOutput(combined)
    : parseCppOptOutput(combined)
}

function reportGroupedFindings(gated: readonly DeoptFinding[]): void {
  const grouped = new Map<string, DeoptFinding[]>()
  for (let i = 0, { length } = gated; i < length; i += 1) {
    const f = gated[i]!
    const key = `${f.issue} (${f.severity})`
    let list = grouped.get(key)
    if (!list) {
      list = []
      grouped.set(key, list)
    }
    list.push(f)
  }
  for (const [heading, list] of grouped) {
    console.log(`## ${heading}`)
    const shown = list.slice(0, 20)
    for (let i = 0, { length } = shown; i < length; i += 1) {
      const f = shown[i]!
      console.log(`- ${f.file}:${f.line}:${f.column}  ${f.detail}`)
    }
    if (list.length > shown.length) {
      console.log(`- ... and ${list.length - shown.length} more`)
    }
  }
}

function emitPassthroughTargetResult(
  target: DeoptTarget,
  result: DeoptProcessResult,
): boolean {
  if (result.stdout) {
    process.stdout.write(result.stdout)
  }
  if (result.stderr) {
    process.stderr.write(result.stderr)
  }
  console.log(
    `deopt check [${target.lang}:${target.name}]: ${result.status === 0 ? 'passed' : 'failed'}.`,
  )
  return result.status === 0
}

function runSingleDeoptTarget(
  root: string,
  target: DeoptTarget,
  strict: boolean,
  defaults: {
    include: string[]
    ignore: string[]
    severities: DeoptSeverity[]
  },
  runProcess: NonNullable<DeoptRunOptions['runProcess']>,
): boolean {
  const { result, v8MapLogText } = executeDeoptTarget(root, target, runProcess)
  if (target.mode === 'command' || target.mode === 'deopt-rs') {
    return emitPassthroughTargetResult(target, result)
  }
  if (target.mode === 'deopt-js' && result.stdout) {
    process.stdout.write(result.stdout)
    if (!result.stdout.endsWith('\n')) {
      process.stdout.write('\n')
    }
  }
  if (result.status !== 0) {
    if (result.stderr) {
      process.stderr.write(result.stderr)
    }
    return false
  }
  const findings = parseTargetDeoptFindings(root, target, result, v8MapLogText)
  const severities = new Set<DeoptSeverity>(
    target.failOnSeverities ?? defaults.severities,
  )
  const gated = filterProjectFindings(findings, {
    include: target.include ?? defaults.include,
    ignore: target.ignore ?? defaults.ignore,
    severities,
  })
  if (target.mode !== 'deopt-js' && gated.length > 0) {
    reportGroupedFindings(gated)
  }
  const maxFindings = target.maxFindings ?? 0
  console.log(
    `deopt check [${target.lang}:${target.name}]: ${findings.length} finding(s), ${gated.length} matching strict filter (${[...severities].join(', ')}).`,
  )
  return !(strict && gated.length > maxFindings)
}

export function runDeoptCheck(
  root: string,
  args: string[],
  options: DeoptRunOptions = {},
): number {
  const { strict, targetName, adhocCommand } = parseDeoptArgs(args)
  const runProcess = options.runProcess ?? defaultRunProcess
  const config = readDeoptConfig(root)
  const targets = selectDeoptTargets(
    config,
    adhocCommand,
    targetName,
    options.lang,
  )
  if (!targets) {
    return 0
  }
  const defaults = {
    include: config?.include ?? [],
    ignore: config?.ignore ?? ['node_modules/'],
    severities: config?.failOnSeverities ?? (['high'] as DeoptSeverity[]),
  }
  let exitCode = 0
  for (let i = 0, { length } = targets; i < length; i += 1) {
    if (
      !runSingleDeoptTarget(root, targets[i]!, strict, defaults, runProcess)
    ) {
      exitCode = 1
    }
  }
  return exitCode
}
