import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, globSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'

import {
  parse as parseYaml,
  isMap,
  isScalar,
  isSeq,
  LineCounter,
  parseDocument,
} from 'yaml'

import {
  buildScriptCatalog,
  extractNodeScriptTarget,
  extractStaticScriptMeta,
  isMutatingContractEntry,
} from '../catalog.mts'
import { REPO_ROOT } from '../paths/root.mts'
import type { CodifyCheckResult } from './codify/types.mts'

export const MAX_WORKFLOW_RUN_STEP_LINES = 3

export const SIBLING_ISA_KERNEL_FILES = [
  'scripts/boot/metal/kernel/core.h',
  'scripts/boot/metal/kernel/gemma4.c',
  'scripts/boot/metal/kernel/moe.h',
  'scripts/boot/metal/kernel/moe_model.c',
  'scripts/boot/metal/kernel/quant.h',
  'scripts/boot/metal/kernel/qwen35.c',
  'scripts/boot/metal/kernel/qwen35_mtp.c',
] as const

export const SIBLING_ISA_KERNEL_PAIRS: ReadonlyArray<
  readonly [avx2File: string, avx512File: string]
> = [
  [
    'scripts/boot/metal/kernel/quant_avx2.c',
    'scripts/boot/metal/kernel/quant_avx512.c',
  ],
]

/**
 * Documented architectural / register-width-specific micro-helpers that have no
 * identically named sibling in the other ISA. Any newly introduced unmatched
 * _avx2 / _avx512 function fails sibling-isa-parity; any allowlisted item that
 * is later ported or removed is also flagged to ratchet down over time.
 */
export const SIBLING_ISA_ALLOWLIST: Readonly<
  Record<string, ReadonlySet<string>>
> = {
  'scripts/boot/metal/kernel/core.h': new Set(),
  'scripts/boot/metal/kernel/gemma4.c': new Set(),
  'scripts/boot/metal/kernel/moe.h': new Set(),
  'scripts/boot/metal/kernel/moe_model.c': new Set(['avx2:moe_exp_sub_sum']),
  'scripts/boot/metal/kernel/quant.h': new Set([
    'avx2:dot_q4_0_2rows_batch_le8',
    'avx2:dot_q4_0_4rows_batch_le4',
    'avx2:dot_q4_0_4rows_batch_le8',
    'avx2:q4_0_4rows_1blk_s4',
    'avx2:q4_0_4x8_pair_reduce_s32',
    'avx512:dot_bf16_4rows_batch',
    'avx512:dot_q6_k_2rows_batch',
    'avx512:dot_q6_k_4rows_slot0_u8_f5',
    'avx512:dot_q6_k_4rows_spec_i8',
    'avx512:dot_q6_k_4rows_spec_u8_f5',
    'avx512:dot_q6_k_4rows_strided',
    'avx512:dot_q8_0_2rows_batch',
    'avx512:dot_q8_0_4rows_spec_zen4_strided',
    'avx512:store_tile8',
  ]),
  'scripts/boot/metal/kernel/qwen35.c': new Set([
    'avx2:accum2_v_gated_f16',
    'avx2:axpy_f16',
    'avx2:dn_decay_pred_2rows',
    'avx2:dn_update_out_2rows',
    'avx2:gate_scale_f32',
    'avx2:hsum4x16',
    'avx2:hsum4x8_lanes',
    'avx512:deltanet_step_head_pair',
    'avx512:reduce_add_2x16',
    'avx512:reduce_add_2x16_packed',
  ]),
  'scripts/boot/metal/kernel/qwen35_mtp.c': new Set(),
  'scripts/boot/metal/kernel/quant_avx2.c<->scripts/boot/metal/kernel/quant_avx512.c':
    new Set(),
}

function readJson<T>(filePath: string): T {
  return JSON.parse(readFileSync(filePath, 'utf8')) as T
}

export function isRunnableScriptSource(source: string): boolean {
  return (
    /\b(?:isMainModule|isCliMain)\s*\(/.test(source) ||
    /\brunMain(?:Async)?\s*\(/.test(source) ||
    /process\.argv\[1\]/.test(source)
  )
}

function verifyNodeEntrypointDescribeJson(
  root: string,
  scriptFile: string,
  errors: string[],
): void {
  const fullPath = path.resolve(root, scriptFile)
  if (!existsSync(fullPath)) {
    errors.push(
      `package.json references missing node script entrypoint: ${scriptFile}`,
    )
    return
  }
  const res = spawnSync(process.execPath, [fullPath, '--describe', '--json'], {
    cwd: root,
    encoding: 'utf8',
    timeout: 15_000,
  })
  if (res.status !== 0) {
    errors.push(
      `${scriptFile} failed \`--describe --json\` (exit ${res.status ?? 'null'}): ${(res.stderr || res.stdout || '').trim().slice(0, 160)}`,
    )
    return
  }
  try {
    const parsed = JSON.parse((res.stdout || '').trim()) as {
      name?: unknown
      version?: unknown
      description?: unknown
    }
    if (
      typeof parsed.name !== 'string' ||
      typeof parsed.version !== 'string' ||
      typeof parsed.description !== 'string' ||
      parsed.description.trim().length === 0
    ) {
      errors.push(
        `${scriptFile} \`--describe --json\` output is missing non-empty name, version, or description.`,
      )
    }
  } catch {
    errors.push(
      `${scriptFile} \`--describe --json\` did not emit valid JSON on stdout.`,
    )
  }
}

function skipJsString(source: string, start: number, quote: string): number {
  let i = start + 1
  while (i < source.length) {
    const ch = source[i]
    if (ch === '\\') {
      i += 2
      continue
    }
    if (ch === quote) {
      return i
    }
    i += 1
  }
  return source.length - 1
}

const REGEX_PRECEDING_CHARS = new Set([
  '',
  '(',
  '[',
  '{',
  ',',
  ';',
  ':',
  '=',
  '!',
  '&',
  '|',
  '?',
  '+',
  '-',
  '*',
  '%',
  '^',
  '~',
  '<',
  '>',
  '}',
])

const REGEX_PRECEDING_KEYWORDS = new Set([
  'return',
  'case',
  'throw',
  'in',
  'of',
  'typeof',
  'void',
  'delete',
  'new',
  'yield',
  'await',
  'else',
  'do',
])

export function skipJsRegex(source: string, start: number): number | undefined {
  let inClass = false
  let i = start + 1
  while (i < source.length) {
    const ch = source[i]!
    if (ch === '\n' || ch === '\r') {
      return undefined
    }
    if (ch === '\\') {
      if (
        i + 1 >= source.length ||
        source[i + 1] === '\n' ||
        source[i + 1] === '\r'
      ) {
        return undefined
      }
      i += 2
      continue
    }
    if (ch === '[') {
      inClass = true
    } else if (ch === ']') {
      inClass = false
    } else if (ch === '/' && !inClass) {
      let end = i
      while (end + 1 < source.length && /[a-zA-Z]/.test(source[end + 1]!)) {
        end += 1
      }
      return end
    }
    i += 1
  }
  return undefined
}

function readPrevIdentifier(source: string, endIdx: number): string {
  let idx = endIdx
  while (idx >= 0 && /[A-Za-z0-9_$]/.test(source[idx]!)) {
    idx -= 1
  }
  return source.slice(idx + 1, endIdx + 1)
}

export function canStartRegex(
  source: string,
  lastSig: string,
  lastSigIdx: number,
): boolean {
  return (
    REGEX_PRECEDING_CHARS.has(lastSig) ||
    (lastSigIdx >= 0 &&
      REGEX_PRECEDING_KEYWORDS.has(readPrevIdentifier(source, lastSigIdx)))
  )
}

function trySkipComment(
  source: string,
  i: number,
  chars: string[],
): number | undefined {
  const next = source[i + 1]
  if (next === '/') {
    const nl = source.indexOf('\n', i + 2)
    const end = nl < 0 ? source.length : nl
    chars.push(' '.repeat(end - i))
    return end - 1
  }
  if (next === '*') {
    const close = source.indexOf('*/', i + 2)
    const end = close < 0 ? source.length : close + 2
    chars.push(source.slice(i, end).replaceAll(/[^\n]/g, ' '))
    return end - 1
  }
  return undefined
}

function maskCommentsAndStrings(source: string): string {
  const chars: string[] = []
  let lastSig = ''
  let lastSigIdx = -1
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i]!
    if (ch === '/') {
      const commentEnd = trySkipComment(source, i, chars)
      if (commentEnd !== undefined) {
        i = commentEnd
        continue
      }
      if (canStartRegex(source, lastSig, lastSigIdx)) {
        const regexEnd = skipJsRegex(source, i)
        if (regexEnd !== undefined) {
          chars.push(' '.repeat(regexEnd - i + 1))
          lastSig = '/'
          lastSigIdx = regexEnd
          i = regexEnd
          continue
        }
      }
    }
    if (ch === "'" || ch === '"' || ch === '`') {
      const end = skipJsString(source, i, ch)
      chars.push(ch + ' '.repeat(Math.max(0, end - i - 1)) + ch)
      lastSig = ch
      lastSigIdx = end
      i = end
      continue
    }
    chars.push(ch)
    if (!/\s/.test(ch)) {
      lastSig = ch
      lastSigIdx = i
    }
  }
  return chars.join('')
}

function readLiteralAt(source: string, quoteIdx: number): string | undefined {
  const quote = source[quoteIdx]
  if (quote !== "'" && quote !== '"' && quote !== '`') {
    return undefined
  }
  const end = skipJsString(source, quoteIdx, quote)
  const raw = source.slice(quoteIdx + 1, end)
  if (quote === '`' && raw.includes('${')) {
    return undefined
  }
  return raw
}

export function extractRelativeImportTargets(source: string): string[] {
  const masked = maskCommentsAndStrings(source)
  const targets = new Set<string>()

  const addIfRelative = (spec: string | undefined) => {
    if (spec && (spec.startsWith('./') || spec.startsWith('../'))) {
      targets.add(spec)
    }
  }

  for (const match of masked.matchAll(
    /(?:^|[;\n])[ \t]*(?:import|export)(?:[ \t]+type)?[ \t]+[^\n;'"`{}]*(?:\{[^}]*\})?\s+from\s+(['"`])/g,
  )) {
    const quoteIdx = match.index + match[0].length - 1
    addIfRelative(readLiteralAt(source, quoteIdx))
  }

  for (const match of masked.matchAll(/(?:^|[;\n])[ \t]*import\s+(['"`])/g)) {
    const quoteIdx = match.index + match[0].length - 1
    addIfRelative(readLiteralAt(source, quoteIdx))
  }

  for (const match of masked.matchAll(/\bimport\s*\(\s*(['"`])/g)) {
    const quoteIdx = match.index + match[0].length - 1
    addIfRelative(readLiteralAt(source, quoteIdx))
  }

  const varLiterals = new Map<string, string>()
  for (const match of masked.matchAll(
    /\b(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(['"`])/g,
  )) {
    const varName = match[1]!
    const quoteIdx = match.index + match[0].length - 1
    const literal = readLiteralAt(source, quoteIdx)
    if (literal) {
      varLiterals.set(varName, literal)
    }
  }

  for (const match of masked.matchAll(
    /\bimport\s*\(\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\)/g,
  )) {
    addIfRelative(varLiterals.get(match[1]!))
  }

  return [...targets].toSorted()
}

function verifyRelativeImports(
  root: string,
  scriptFile: string,
  source: string,
  errors: string[],
): void {
  const fullPath = path.resolve(root, scriptFile)
  const dir = path.dirname(fullPath)
  for (const spec of extractRelativeImportTargets(source)) {
    const resolved = path.resolve(dir, spec)
    if (!existsSync(resolved)) {
      errors.push(`${scriptFile} imports missing relative module "${spec}".`)
    }
  }
}

/**
 * Scripts whose default CLI mode is strictly read-only, even though they also
 * contain an opt-in write flag or helper exported for another mutating script.
 */
export const READ_DEFAULT_MUTATES_FALSE_ALLOWLIST: ReadonlySet<string> =
  new Set([
    'scripts/boot/metal/guest.mts',
    'scripts/boot/metal/serve.mts',
    'scripts/bot/run-check.mts',
    'scripts/catalog.mts',
    'scripts/check/package-coverage.mts',
    'scripts/pullfrog/adapter.mts',
    'scripts/pullfrog/task-prompt.mts',
  ])

const DIRECT_FILE_WRITE_RE =
  /\b(?:writeFileSync|writeFile|copyFileSync|cpSync|renameSync|unlinkSync)\s*\(/
const TEMP_OR_CI_OUTPUT_RE =
  /\b(?:mkdtempSync|mkdtemp|tmpdir|RUNNER_TEMP|GITHUB_OUTPUT|GITHUB_ENV|GITHUB_STEP_SUMMARY)\b/
const REMOTE_MUTATION_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  [
    /\b(?:execFileSync|spawnSync|spawn)\s*\(\s*['"]git['"]\s*,\s*\[[^\]]*['"](?:push|commit|tag|apply|update-index|submodule)['"]/s,
    'mutating git command',
  ],
  [
    /\b(?:execFileSync|spawnSync|spawn)\s*\(\s*['"]gh['"]\s*,\s*\[[^\]]*['"](?:create|merge|close|delete|comment)['"]/s,
    'mutating gh CLI command',
  ],
  [
    /\b(?:execFileSync|spawnSync|spawn)\s*\(\s*['"]docker['"]\s*,\s*\[[^\]]*['"]push['"]/s,
    'docker push command',
  ],
  [
    /\/blobs\/uploads\/|method\s*:\s*['"]PUT['"]/,
    'remote OCI/HTTP PUT mutation',
  ],
]

export function checkMutatesFalseHonesty(
  relPath: string,
  source: string,
): string | undefined {
  if (READ_DEFAULT_MUTATES_FALSE_ALLOWLIST.has(relPath)) {
    return undefined
  }
  const hasTempIsolation = TEMP_OR_CI_OUTPUT_RE.test(source)
  for (const [pattern, label] of REMOTE_MUTATION_PATTERNS) {
    if (
      pattern.test(source) &&
      !(label === 'mutating git command' && hasTempIsolation)
    ) {
      return `${relPath} declares SCRIPT_META.mutates=false but performs a ${label}; flip mutates to true with --dry-run --json.`
    }
  }
  if (DIRECT_FILE_WRITE_RE.test(source) && !hasTempIsolation) {
    return `${relPath} declares SCRIPT_META.mutates=false but writes files directly without temp/CI-output isolation; flip mutates to true with --dry-run --json.`
  }
  return undefined
}

function verifyMutatingScriptStaticContract(
  root: string,
  scriptId: string,
  scriptFile: string,
  errors: string[],
): void {
  const fullPath = path.resolve(root, scriptFile)
  if (!existsSync(fullPath)) {
    return
  }
  const source = readFileSync(fullPath, 'utf8')
  const meta = extractStaticScriptMeta(source)
  if (!meta?.json) {
    errors.push(
      `Mutating script "${scriptId}" (${scriptFile}) must declare SCRIPT_META.json ("native" or "result").`,
    )
  }
  if (
    !source.includes('dry-run') &&
    !(meta?.help ?? '').includes('--dry-run')
  ) {
    errors.push(
      `Mutating script "${scriptId}" (${scriptFile}) must support --dry-run.`,
    )
  }
}

function verifyMutatingScriptDryRun(
  root: string,
  scriptId: string,
  scriptFile: string,
  rawCommand: string,
  errors: string[],
): void {
  const fullPath = path.resolve(root, scriptFile)
  if (!existsSync(fullPath)) {
    return
  }
  const tokens = rawCommand.trim().split(/\s+/).filter(Boolean)
  const restArgs = tokens.slice(2)
  const res = spawnSync(
    process.execPath,
    [fullPath, ...restArgs, '--dry-run', '--json'],
    { cwd: root, encoding: 'utf8', timeout: 15_000 },
  )
  if (res.status !== 0) {
    errors.push(
      `Mutating script "${scriptId}" failed \`--dry-run --json\` (exit ${res.status ?? 'null'}): ${(res.stderr || res.stdout || '').trim().slice(0, 160)}`,
    )
    return
  }
  try {
    const parsed = JSON.parse((res.stdout || '').trim()) as { ok?: unknown }
    if (parsed.ok !== true) {
      errors.push(
        `Mutating script "${scriptId}" \`--dry-run --json\` did not return ok=true.`,
      )
    }
  } catch {
    errors.push(
      `Mutating script "${scriptId}" \`--dry-run --json\` did not emit valid JSON.`,
    )
  }
}

function runConcurrentCatalogSmoke(
  root: string,
  errors: string[],
): Set<string> | undefined {
  const catalogScript = path.resolve(REPO_ROOT, 'scripts/catalog.mts')
  if (!existsSync(catalogScript)) {
    return undefined
  }
  const res = spawnSync(
    process.execPath,
    [catalogScript, '--check', '--json', '--root', root],
    { cwd: root, encoding: 'utf8', timeout: 30_000 },
  )
  const raw = (res.stdout || '').trim()
  if (!raw) {
    return undefined
  }
  try {
    const report = JSON.parse(raw) as {
      ok?: unknown
      results?: Array<{
        scriptFile: string
        ok: boolean
        error?: string
      }>
    }
    if (!Array.isArray(report.results)) {
      return undefined
    }
    const checked = new Set<string>()
    for (const item of report.results) {
      checked.add(item.scriptFile)
      if (!item.ok) {
        errors.push(
          `${item.scriptFile} smoke check failed: ${item.error ?? 'unknown error'}`,
        )
      }
    }
    return checked
  } catch {
    return undefined
  }
}

function collectPackageScriptTargets(
  root: string,
  runnableFiles: readonly string[],
  errors: string[],
): Set<string> {
  const uniqueTargets = new Set<string>(runnableFiles)
  const pkgPath = path.resolve(root, 'package.json')
  if (!existsSync(pkgPath)) {
    return uniqueTargets
  }
  const pkg = readJson<{ scripts?: Record<string, string> }>(pkgPath)
  for (const cmd of Object.values(pkg.scripts ?? {})) {
    const target = extractNodeScriptTarget(cmd)
    if (!target) {
      continue
    }
    uniqueTargets.add(target)
    const fullPath = path.resolve(root, target)
    if (existsSync(fullPath) && !runnableFiles.includes(target)) {
      verifyRelativeImports(
        root,
        target,
        readFileSync(fullPath, 'utf8'),
        errors,
      )
    }
  }
  return uniqueTargets
}

function checkPackageJsonScriptContracts(
  root: string,
  runnableFiles: readonly string[],
  errors: string[],
): { targetsChecked: number; mutatingChecked: number } {
  const pkgPath = path.resolve(root, 'package.json')
  const hasPkg = existsSync(pkgPath)
  const uniqueTargets = collectPackageScriptTargets(root, runnableFiles, errors)
  const catalog = hasPkg ? buildScriptCatalog(root) : { entries: [] }
  const mutatingEntries = catalog.entries.filter(isMutatingContractEntry)
  for (const entry of mutatingEntries) {
    verifyMutatingScriptStaticContract(
      root,
      entry.id,
      entry.scriptFile!,
      errors,
    )
  }

  const sortedTargets = [...uniqueTargets].toSorted()
  const totalChecks = sortedTargets.length + mutatingEntries.length
  const checkedByBatch =
    totalChecks > 4 && hasPkg
      ? runConcurrentCatalogSmoke(root, errors)
      : undefined

  for (const target of sortedTargets) {
    if (!checkedByBatch?.has(target)) {
      verifyNodeEntrypointDescribeJson(root, target, errors)
    }
  }
  for (const entry of mutatingEntries) {
    if (!checkedByBatch?.has(`${entry.id} (--dry-run --json)`)) {
      verifyMutatingScriptDryRun(
        root,
        entry.id,
        entry.scriptFile!,
        entry.rawCommand,
        errors,
      )
    }
  }

  return {
    targetsChecked: sortedTargets.length,
    mutatingChecked: mutatingEntries.length,
  }
}

export function checkScriptMetaCoverage(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const files = globSync('scripts/**/*.mts', { cwd: root }).toSorted()
  const runnableFiles: string[] = []

  for (const rel of files) {
    const normalized = rel.replaceAll('\\', '/')
    if (normalized === 'scripts/_shared/cli.mts') {
      continue
    }
    const source = readFileSync(path.resolve(root, normalized), 'utf8')
    verifyRelativeImports(root, normalized, source, errors)
    if (!isRunnableScriptSource(source)) {
      continue
    }
    runnableFiles.push(normalized)
    if (!/\brunMain(?:Async)?\s*\(/.test(source)) {
      errors.push(
        `${normalized} is a runnable CLI entrypoint but does not invoke runMain/runMainAsync from scripts/_shared/cli.mts.`,
      )
    }
    const meta = extractStaticScriptMeta(source)
    if (!meta?.describe) {
      errors.push(
        `${normalized} is a runnable CLI entrypoint but is missing static SCRIPT_META.describe.`,
      )
    }
    if (typeof meta?.mutates !== 'boolean') {
      errors.push(
        `${normalized} is a runnable CLI entrypoint but is missing boolean SCRIPT_META.mutates.`,
      )
    } else if (meta.mutates === false) {
      const honestyErr = checkMutatesFalseHonesty(normalized, source)
      if (honestyErr) {
        errors.push(honestyErr)
      }
    }
  }

  const { targetsChecked, mutatingChecked } = checkPackageJsonScriptContracts(
    root,
    runnableFiles,
    errors,
  )

  return {
    id: 'script-meta-coverage',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All ${runnableFiles.length} runnable CLI script(s), ${targetsChecked} --describe --json entrypoint(s), and ${mutatingChecked} mutating CLI contract(s) verified.`
        : `${errors.length} script-meta coverage violation(s).`,
    errors,
  }
}

interface JsonSchemaNode {
  type?: string
  const?: unknown
  enum?: unknown[]
  required?: string[]
  additionalProperties?: boolean | JsonSchemaNode
  properties?: Record<string, JsonSchemaNode>
  propertyNames?: JsonSchemaNode
  items?: JsonSchemaNode
  minimum?: number
  maximum?: number
  minLength?: number
  maxLength?: number
  minItems?: number
  maxItems?: number
  uniqueItems?: boolean
  minProperties?: number
  pattern?: string
  not?: JsonSchemaNode
}

function matchesSchemaType(value: unknown, expected: string): boolean {
  if (expected === 'array') {
    return Array.isArray(value)
  }
  if (expected === 'object') {
    return typeof value === 'object' && value !== null && !Array.isArray(value)
  }
  if (expected === 'integer') {
    return typeof value === 'number' && Number.isInteger(value)
  }
  return typeof value === expected
}

function validateNumberConstraints(
  value: number,
  schema: JsonSchemaNode,
  loc: string,
  errors: string[],
): void {
  if (schema.minimum !== undefined && value < schema.minimum) {
    errors.push(`${loc} (${value}) is below minimum ${schema.minimum}.`)
  }
  if (schema.maximum !== undefined && value > schema.maximum) {
    errors.push(`${loc} (${value}) exceeds maximum ${schema.maximum}.`)
  }
}

function validateStringConstraints(
  value: string,
  schema: JsonSchemaNode,
  loc: string,
  errors: string[],
): void {
  if (schema.minLength !== undefined && value.length < schema.minLength) {
    errors.push(
      `${loc} length (${value.length}) < minLength ${schema.minLength}.`,
    )
  }
  if (schema.maxLength !== undefined && value.length > schema.maxLength) {
    errors.push(
      `${loc} length (${value.length}) > maxLength ${schema.maxLength}.`,
    )
  }
  if (schema.pattern !== undefined && !new RegExp(schema.pattern).test(value)) {
    errors.push(
      `${loc} ("${value}") does not match pattern /${schema.pattern}/.`,
    )
  }
}

function validateArrayConstraints(
  value: unknown[],
  schema: JsonSchemaNode,
  loc: string,
  errors: string[],
): void {
  if (schema.minItems !== undefined && value.length < schema.minItems) {
    errors.push(
      `${loc} has ${value.length} item(s), expected >= ${schema.minItems}.`,
    )
  }
  if (schema.maxItems !== undefined && value.length > schema.maxItems) {
    errors.push(
      `${loc} has ${value.length} item(s), expected <= ${schema.maxItems}.`,
    )
  }
  if (schema.uniqueItems) {
    const seen = new Set(value.map(v => JSON.stringify(v)))
    if (seen.size !== value.length) {
      errors.push(`${loc} contains duplicate items.`)
    }
  }
  if (schema.items) {
    value.forEach((item, idx) =>
      validateSchemaValue(item, schema.items!, `${loc}[${idx}]`, errors),
    )
  }
}

function validateObjectConstraints(
  record: Record<string, unknown>,
  schema: JsonSchemaNode,
  loc: string,
  errors: string[],
): void {
  const keys = Object.keys(record)
  if (
    schema.minProperties !== undefined &&
    keys.length < schema.minProperties
  ) {
    errors.push(
      `${loc} has ${keys.length} properties, expected >= ${schema.minProperties}.`,
    )
  }
  for (const req of schema.required ?? []) {
    if (!Object.hasOwn(record, req)) {
      errors.push(`${loc} is missing required property "${req}".`)
    }
  }
  for (const key of keys) {
    if (schema.propertyNames) {
      validateSchemaValue(
        key,
        schema.propertyNames,
        `${loc} key "${key}"`,
        errors,
      )
    }
    const propSchema = schema.properties?.[key]
    if (propSchema) {
      validateSchemaValue(record[key], propSchema, `${loc}.${key}`, errors)
    } else if (schema.additionalProperties === false) {
      errors.push(`${loc} has disallowed additional property "${key}".`)
    } else if (
      typeof schema.additionalProperties === 'object' &&
      schema.additionalProperties !== null
    ) {
      validateSchemaValue(
        record[key],
        schema.additionalProperties,
        `${loc}.${key}`,
        errors,
      )
    }
  }
}

function validateSchemaValue(
  value: unknown,
  schema: JsonSchemaNode,
  loc: string,
  errors: string[],
): void {
  if (schema.type !== undefined && !matchesSchemaType(value, schema.type)) {
    errors.push(`${loc} expected type ${schema.type}.`)
    return
  }
  if (schema.const !== undefined && value !== schema.const) {
    errors.push(`${loc} expected const ${JSON.stringify(schema.const)}.`)
  }
  if (schema.enum !== undefined && !schema.enum.includes(value)) {
    errors.push(
      `${loc} value ${JSON.stringify(value)} is not in enum [${schema.enum.join(', ')}].`,
    )
  }
  if (schema.not !== undefined) {
    const subErrors: string[] = []
    validateSchemaValue(value, schema.not, loc, subErrors)
    if (subErrors.length === 0) {
      errors.push(`${loc} matches disallowed "not" schema.`)
    }
  }
  if (typeof value === 'number') {
    validateNumberConstraints(value, schema, loc, errors)
  } else if (typeof value === 'string') {
    validateStringConstraints(value, schema, loc, errors)
  } else if (Array.isArray(value)) {
    validateArrayConstraints(value, schema, loc, errors)
  } else if (typeof value === 'object' && value !== null) {
    validateObjectConstraints(
      value as Record<string, unknown>,
      schema,
      loc,
      errors,
    )
  }
}

function validateBotAllowedChecks(
  allowed: Record<string, { command?: string[] }>,
  scripts: Record<string, string>,
  errors: string[],
): void {
  if (!Object.hasOwn(allowed, 'check:codify')) {
    errors.push(
      '.config/aiah-bot.json checks.allowed must include "check:codify".',
    )
  }
  for (const [checkName, entry] of Object.entries(allowed)) {
    const cmd = entry.command ?? []
    if (cmd[0] === 'pnpm' && cmd[1] === 'run' && cmd[2]) {
      const targetScript = cmd[2]
      if (!Object.hasOwn(scripts, targetScript)) {
        errors.push(
          `.config/aiah-bot.json checks.allowed["${checkName}"] invokes "pnpm run ${targetScript}" which is missing from package.json scripts.`,
        )
      }
    }
  }
}

export function checkBotConfigSync(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const configPath = path.resolve(root, '.config/aiah-bot.json')
  const schemaPath = path.resolve(root, '.config/aiah-bot.schema.json')
  const pkgPath = path.resolve(root, 'package.json')

  for (const [label, filePath] of [
    ['.config/aiah-bot.json', configPath],
    ['.config/aiah-bot.schema.json', schemaPath],
    ['package.json', pkgPath],
  ] as const) {
    if (!existsSync(filePath)) {
      errors.push(`Missing required file: ${label}`)
    }
  }
  if (errors.length > 0) {
    return {
      id: 'bot-config-sync',
      ok: false,
      summary: 'Required bot config, schema, or package.json is missing.',
      errors,
    }
  }

  const config = readJson<{
    checks?: { allowed?: Record<string, { command?: string[] }> }
  }>(configPath)
  const schema = readJson<JsonSchemaNode>(schemaPath)
  const pkg = readJson<{ scripts?: Record<string, string> }>(pkgPath)
  const scripts = pkg.scripts ?? {}

  validateSchemaValue(config, schema, '.config/aiah-bot.json', errors)
  const allowed = config.checks?.allowed ?? {}
  validateBotAllowedChecks(allowed, scripts, errors)

  return {
    id: 'bot-config-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `.config/aiah-bot.json matches schema and all ${Object.keys(allowed).length} allowed bot checks exist in package.json.`
        : `${errors.length} bot-config sync violation(s).`,
    errors,
  }
}

function inspectThinWorkflowSteps(
  stepsNode: unknown,
  relPath: string,
  jobId: string,
  maxLines: number,
  lineCounter: LineCounter,
  errors: string[],
): number {
  if (!isSeq(stepsNode)) {
    return 0
  }
  let checkedSteps = 0
  for (const step of stepsNode.items) {
    if (!isMap(step)) {
      continue
    }
    const runNode = step.get('run', true)
    if (!isScalar(runNode) || typeof runNode.value !== 'string') {
      continue
    }
    checkedSteps += 1
    const lineCount = runNode.value.trimEnd().split('\n').length
    if (lineCount > maxLines) {
      const nameNode = step.get('name', true)
      const stepName =
        isScalar(nameNode) && typeof nameNode.value === 'string'
          ? nameNode.value
          : '(unnamed)'
      const offset = runNode.range?.[0] ?? 0
      const line = lineCounter.linePos(offset).line
      errors.push(
        `${relPath}:${line} (${jobId} / "${stepName}") inline run block has ${lineCount} lines (budget <= ${maxLines}); extract into scripts/.`,
      )
    }
  }
  return checkedSteps
}

export function checkThinWorkflows(
  root = REPO_ROOT,
  maxLines = MAX_WORKFLOW_RUN_STEP_LINES,
): CodifyCheckResult {
  const errors: string[] = []
  const workflowFiles = [
    ...globSync('.github/workflows/*.{yml,yaml}', { cwd: root }),
    ...globSync('.github/actions/**/action.{yml,yaml}', { cwd: root }),
  ].toSorted()
  let stepCount = 0

  for (const relPath of workflowFiles) {
    const raw = readFileSync(path.resolve(root, relPath), 'utf8')
    const lineCounter = new LineCounter()
    const doc = parseDocument(raw, { lineCounter })
    if (doc.errors.length > 0) {
      errors.push(`${relPath} has invalid YAML: ${doc.errors[0]!.message}`)
      continue
    }
    const jobs = doc.get('jobs', true)
    if (isMap(jobs)) {
      for (const pair of jobs.items) {
        if (!isMap(pair.value)) {
          continue
        }
        const jobId = isScalar(pair.key) ? String(pair.key.value) : 'job'
        stepCount += inspectThinWorkflowSteps(
          pair.value.get('steps', true),
          relPath,
          jobId,
          maxLines,
          lineCounter,
          errors,
        )
      }
    }
    stepCount += inspectThinWorkflowSteps(
      doc.getIn(['runs', 'steps'], true),
      relPath,
      'composite',
      maxLines,
      lineCounter,
      errors,
    )
  }

  return {
    id: 'thin-workflows',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All ${stepCount} workflow/action run step(s) across ${workflowFiles.length} file(s) stay within <= ${maxLines} lines.`
        : `${errors.length} thin-workflow budget violation(s).`,
    errors,
  }
}

function readLocalGitHooksPath(root: string): string | undefined {
  if (!existsSync(path.resolve(root, '.git'))) {
    return undefined
  }
  try {
    const value = execFileSync(
      'git',
      ['config', '--local', '--get', 'core.hooksPath'],
      { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim()
    return value || undefined
  } catch {
    return undefined
  }
}

function checkLocalGitHooksConfig(
  root: string,
  env: NodeJS.ProcessEnv,
  errors: string[],
): void {
  if (!existsSync(path.resolve(root, '.git'))) {
    return
  }
  const configuredHooksPath = readLocalGitHooksPath(root)
  if (
    configuredHooksPath !== undefined &&
    configuredHooksPath !== '.git-hooks'
  ) {
    errors.push(
      `Local git config core.hooksPath is "${configuredHooksPath}" (expected ".git-hooks"); run \`pnpm run setup:hooks\`.`,
    )
  } else if (configuredHooksPath === undefined && env.CI !== 'true') {
    errors.push(
      'Local git config core.hooksPath is not configured (expected ".git-hooks"); run `pnpm run setup:hooks`.',
    )
  }
}

export function checkHooksIntegrity(
  root = REPO_ROOT,
  env: NodeJS.ProcessEnv = process.env,
): CodifyCheckResult {
  const errors: string[] = []
  for (const hookName of ['pre-commit', 'pre-push'] as const) {
    const rel = `.git-hooks/${hookName}`
    const full = path.resolve(root, rel)
    if (!existsSync(full)) {
      errors.push(`Missing required git hook: ${rel}`)
      continue
    }
    if (process.platform !== 'win32' && (statSync(full).mode & 0o111) === 0) {
      errors.push(`Git hook ${rel} is not executable (chmod +x ${rel}).`)
    }
    const content = readFileSync(full, 'utf8')
    if (
      !content.includes('scripts/check/codify.mts') &&
      !content.includes('check:codify')
    ) {
      errors.push(`Git hook ${rel} does not invoke check:codify.`)
    }
  }

  const pkgPath = path.resolve(root, 'package.json')
  if (existsSync(pkgPath)) {
    const pkg = readJson<{ scripts?: Record<string, string> }>(pkgPath)
    const setupCmd = pkg.scripts?.['setup:hooks']
    if (!setupCmd?.includes('.git-hooks')) {
      errors.push(
        'package.json scripts["setup:hooks"] must configure git core.hooksPath to .git-hooks.',
      )
    }
  }

  checkLocalGitHooksConfig(root, env, errors)

  return {
    id: 'hooks-integrity',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? '.git-hooks/{pre-commit,pre-push}, setup:hooks, and local core.hooksPath are intact.'
        : `${errors.length} git hooks integrity violation(s).`,
    errors,
  }
}

function normalizeRegisterWidthStem(
  stem: string,
  isa: 'avx2' | 'avx512',
): string {
  if (isa === 'avx2') {
    return stem
      .replace(/_8x4$/, '_WIDTHx4')
      .replace(/_8rows_/, '_WIDTHrows_')
      .replace(/_load8$/, '_loadWIDTH')
      .replace(/_tbuf8(?=$|_)/, '_tbufWIDTH')
      .replace(/_tile8(?=$|_)/, '_tileWIDTH')
      .replace(/_unpack_1blk$/, '_unpack_WIDTHblk')
      .replace(/^dot_f32_f16$/, 'dotWIDTH_f32_f16')
      .replace(/^deltanet_replay_head_batch$/, 'deltanet_replay_head_GROUP')
      .replace(
        /^dot_q6_k_4rows_spec_indexed_strided_i8$/,
        'dot_q6_k_4rows_spec_i8_indexed',
      )
  }
  return stem
    .replace(/_16x4$/, '_WIDTHx4')
    .replace(/_16rows_/, '_WIDTHrows_')
    .replace(/_load16$/, '_loadWIDTH')
    .replace(/_tbuf16(?=$|_)/, '_tbufWIDTH')
    .replace(/_tile16(?=$|_)/, '_tileWIDTH')
    .replace(/_unpack_2blk$/, '_unpack_WIDTHblk')
    .replace(/^dot16_f32_f16$/, 'dotWIDTH_f32_f16')
    .replace(/^deltanet_replay_head_pair$/, 'deltanet_replay_head_GROUP')
    .replace(
      /^(dot_q6_k_(?:4rows|tile4)_spec)_u8((?:_indexed)?_strided)?$/,
      '$1$2',
    )
}

function stripCComments(source: string): string {
  return source
    .replaceAll(/\/\*[\s\S]*?\*\//g, ' ')
    .replaceAll(/\/\/[^\n]*/g, '')
}

export function extractIsaFunctionDefs(source: string): {
  avx2: Set<string>
  avx512: Set<string>
} {
  const cleaned = stripCComments(source)
  const avx2 = new Set<string>()
  const avx512 = new Set<string>()
  for (const match of cleaned.matchAll(
    /\b([a-z][a-z0-9_]*?)_(avx2|avx512(?:_vnni)?)\s*\([^;{}]*\)\s*\{/g,
  )) {
    const stem = match[1]!
    const isa = match[2] === 'avx2' ? 'avx2' : 'avx512'
    const normalized = normalizeRegisterWidthStem(stem, isa)
    if (isa === 'avx2') {
      avx2.add(normalized)
    } else {
      avx512.add(normalized)
    }
  }
  return { avx2, avx512 }
}

function auditIsaSetsParity(
  label: string,
  avx2: ReadonlySet<string>,
  avx512: ReadonlySet<string>,
  allowlist: ReadonlySet<string>,
): { pairs: number; errors: string[] } {
  const errors: string[] = []
  const observedUnmatched = new Set<string>()
  let pairs = 0

  for (const stem of [...avx2].toSorted()) {
    if (avx512.has(stem)) {
      pairs += 1
    } else {
      const key = `avx2:${stem}`
      observedUnmatched.add(key)
      if (!allowlist.has(key)) {
        errors.push(
          `${label} defines ${stem}_avx2 without a sibling ${stem}_avx512 (port wins across sibling ISAs per agents/benchmarking.md).`,
        )
      }
    }
  }

  for (const stem of [...avx512].toSorted()) {
    if (!avx2.has(stem)) {
      const key = `avx512:${stem}`
      observedUnmatched.add(key)
      if (!allowlist.has(key)) {
        errors.push(
          `${label} defines ${stem}_avx512 without a sibling ${stem}_avx2 (port wins across sibling ISAs per agents/benchmarking.md).`,
        )
      }
    }
  }

  for (const allowedKey of allowlist) {
    if (!observedUnmatched.has(allowedKey)) {
      errors.push(
        `${label} has stale SIBLING_ISA_ALLOWLIST entry "${allowedKey}" (remove it to tighten the ratchet).`,
      )
    }
  }

  return { pairs, errors }
}

function auditKernelFileParity(
  relPath: string,
  source: string,
  allowlist: ReadonlySet<string>,
): { pairs: number; errors: string[] } {
  const { avx2, avx512 } = extractIsaFunctionDefs(source)
  return auditIsaSetsParity(relPath, avx2, avx512, allowlist)
}

function extractCIncludes(source: string): string[] {
  const cleaned = stripCComments(source)
  const includes: string[] = []
  for (const match of cleaned.matchAll(/^\s*#\s*include\s+"([^"]+)"/gm)) {
    if (match[1]) {
      includes.push(match[1])
    }
  }
  return includes.toSorted()
}

function auditKernelPairParity(
  avx2Rel: string,
  avx512Rel: string,
  avx2Source: string,
  avx512Source: string,
  allowlist: ReadonlySet<string>,
): { pairs: number; errors: string[] } {
  const pairLabel = `${avx2Rel}<->${avx512Rel}`
  const avx2Defs = extractIsaFunctionDefs(avx2Source)
  const avx512Defs = extractIsaFunctionDefs(avx512Source)
  const parity = auditIsaSetsParity(
    pairLabel,
    avx2Defs.avx2,
    avx512Defs.avx512,
    allowlist,
  )
  const errors = [...parity.errors]
  for (const misplaced of [...avx2Defs.avx512].toSorted()) {
    errors.push(
      `${avx2Rel} defines AVX-512 function ${misplaced}_avx512 inside the AVX2 translation unit.`,
    )
  }
  for (const misplaced of [...avx512Defs.avx2].toSorted()) {
    errors.push(
      `${avx512Rel} defines AVX2 function ${misplaced}_avx2 inside the AVX-512 translation unit.`,
    )
  }
  const avx2Includes = extractCIncludes(avx2Source)
  const avx512Includes = extractCIncludes(avx512Source)
  if (avx2Includes.join('\n') !== avx512Includes.join('\n')) {
    errors.push(
      `${pairLabel} header includes diverge (${avx2Rel}: [${avx2Includes.join(', ')}] vs ${avx512Rel}: [${avx512Includes.join(', ')}]).`,
    )
  }
  return { pairs: parity.pairs, errors }
}

export function checkSiblingIsaParity(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  let totalPairs = 0
  let checkedFiles = 0

  for (const relPath of SIBLING_ISA_KERNEL_FILES) {
    const fullPath = path.resolve(root, relPath)
    if (!existsSync(fullPath)) {
      errors.push(
        `Missing kernel file for sibling ISA parity audit: ${relPath}`,
      )
      continue
    }
    checkedFiles += 1
    const source = readFileSync(fullPath, 'utf8')
    const allowlist = SIBLING_ISA_ALLOWLIST[relPath] ?? new Set<string>()
    const result = auditKernelFileParity(relPath, source, allowlist)
    totalPairs += result.pairs
    errors.push(...result.errors)
  }

  for (const [avx2Rel, avx512Rel] of SIBLING_ISA_KERNEL_PAIRS) {
    const avx2Path = path.resolve(root, avx2Rel)
    const avx512Path = path.resolve(root, avx512Rel)
    if (!existsSync(avx2Path)) {
      errors.push(
        `Missing AVX2 kernel file for cross-file sibling ISA parity audit: ${avx2Rel}`,
      )
      continue
    }
    if (!existsSync(avx512Path)) {
      errors.push(
        `Missing AVX-512 kernel file for cross-file sibling ISA parity audit: ${avx512Rel}`,
      )
      continue
    }
    checkedFiles += 2
    const pairKey = `${avx2Rel}<->${avx512Rel}`
    const allowlist = SIBLING_ISA_ALLOWLIST[pairKey] ?? new Set<string>()
    const result = auditKernelPairParity(
      avx2Rel,
      avx512Rel,
      readFileSync(avx2Path, 'utf8'),
      readFileSync(avx512Path, 'utf8'),
      allowlist,
    )
    totalPairs += result.pairs
    errors.push(...result.errors)
  }

  return {
    id: 'sibling-isa-parity',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `Verified ${totalPairs} AVX2 <-> AVX-512 sibling kernel pair(s) across ${checkedFiles} kernel file(s).`
        : `${errors.length} sibling ISA parity violation(s).`,
    errors,
  }
}

const SHELL_STRICT_RE = /^\s*set\s+(?:-[a-z]*e[a-z]*|\+e)\b/m
const SHELL_UNSAFE_PIPE_RE = /\bcurl\b[^|\n]*\|\s*(?:ba)?sh\b/

function auditSingleShellScript(
  root: string,
  relPath: string,
  errors: string[],
): void {
  const fullPath = path.resolve(root, relPath)
  const raw = readFileSync(fullPath, 'utf8')
  if (raw.includes('\r\n')) {
    errors.push(
      `${relPath} contains CRLF line endings (breaks Linux bash shebangs).`,
    )
  }
  const firstLine = raw.split('\n')[0] ?? ''
  const isSourcedLib = /^#\s*Sourced by\b/i.test(firstLine)
  const hasValidShebang =
    firstLine === '#!/usr/bin/env bash' ||
    firstLine === '#!/usr/bin/env sh' ||
    firstLine === '#!/bin/sh' ||
    firstLine === '#!/bin/bash'
  if (!hasValidShebang && !isSourcedLib) {
    errors.push(
      `${relPath} must start with #!/usr/bin/env bash (or "# Sourced by ..." for sourced libraries).`,
    )
  }
  if (!SHELL_STRICT_RE.test(raw)) {
    errors.push(
      `${relPath} must explicitly set shell error policy (e.g. "set -euo pipefail" or intentional "set +e").`,
    )
  }
  if (SHELL_UNSAFE_PIPE_RE.test(raw)) {
    errors.push(`${relPath} contains an unsafe remote curl-pipe-shell pattern.`)
  }
  const syntax = spawnSync('bash', ['-n', fullPath], {
    cwd: root,
    encoding: 'utf8',
    timeout: 10_000,
  })
  if (syntax.status !== 0) {
    errors.push(
      `${relPath} failed \`bash -n\` syntax validation: ${(syntax.stderr || syntax.stdout || '').trim().slice(0, 160)}`,
    )
  }
}

export function checkShellScriptsAudit(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const files = [
    ...globSync('scripts/**/*.sh', { cwd: root }),
    ...globSync('test/scripts/**/*.sh', { cwd: root }),
  ]
    .map(f => f.replaceAll('\\', '/'))
    .toSorted()

  for (const relPath of files) {
    auditSingleShellScript(root, relPath, errors)
  }

  return {
    id: 'shell-scripts-audit',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `Audited ${files.length} shell script(s) for shebangs, strict mode, LF endings, and bash -n syntax.`
        : `${errors.length} shell script audit violation(s).`,
    errors,
  }
}

function hasPrecedingCommentForPatchKey(
  rawWorkspaceYaml: string,
  pkgKey: string,
): boolean {
  const lines = rawWorkspaceYaml.split('\n')
  const escaped = pkgKey.replaceAll(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const keyRe = new RegExp(`^\\s*['"]?${escaped}['"]?\\s*:`)
  const idx = lines.findIndex(line => keyRe.test(line))
  if (idx <= 0) {
    return false
  }
  for (let i = idx - 1; i >= Math.max(0, idx - 6); i -= 1) {
    const trimmed = lines[i]!.trim()
    if (trimmed.startsWith('#')) {
      return true
    }
    if (trimmed.length > 0 && !trimmed.startsWith('#')) {
      return false
    }
  }
  return false
}

export function checkPatchContracts(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const wsPath = path.resolve(root, 'pnpm-workspace.yaml')
  if (!existsSync(wsPath)) {
    return {
      id: 'patch-contracts',
      ok: true,
      summary: 'No pnpm-workspace.yaml present; skipped patch-contracts check.',
      errors,
    }
  }
  const rawWs = readFileSync(wsPath, 'utf8')
  const parsedWs = parseYaml(rawWs) as {
    patchedDependencies?: Record<string, string>
  } | null
  const patched = parsedWs?.patchedDependencies ?? {}
  const referenced = new Set<string>()

  for (const [pkgKey, relPatch] of Object.entries(patched).toSorted(
    ([a], [b]) => a.localeCompare(b),
  )) {
    const normalized = relPatch.replaceAll('\\', '/')
    referenced.add(normalized)
    const fullPatch = path.resolve(root, normalized)
    if (!existsSync(fullPatch)) {
      errors.push(
        `patchedDependencies["${pkgKey}"] references missing patch file "${normalized}".`,
      )
      continue
    }
    const patchBody = readFileSync(fullPatch, 'utf8')
    if (
      patchBody.trim().length === 0 ||
      (!patchBody.includes('diff --git ') && !patchBody.includes('--- '))
    ) {
      errors.push(
        `Patch file "${normalized}" for "${pkgKey}" is empty or lacks unified diff headers.`,
      )
    }
    if (!hasPrecedingCommentForPatchKey(rawWs, pkgKey)) {
      errors.push(
        `pnpm-workspace.yaml patchedDependencies["${pkgKey}"] must include a documenting comment explaining its compatibility contract (agents/dependencies.md).`,
      )
    }
  }

  const diskPatches = globSync('patches/aiah/*.patch', { cwd: root })
    .map(p => p.replaceAll('\\', '/'))
    .toSorted()
  for (const diskPatch of diskPatches) {
    if (!referenced.has(diskPatch)) {
      errors.push(
        `Orphaned patch file "${diskPatch}" is not listed in pnpm-workspace.yaml patchedDependencies.`,
      )
    }
  }

  return {
    id: 'patch-contracts',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `Verified ${Object.keys(patched).length} patched dependency contract(s) and 0 orphaned patches.`
        : `${errors.length} patch contract violation(s).`,
    errors,
  }
}
