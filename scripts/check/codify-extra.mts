import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, globSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'

import { isMap, isScalar, isSeq, LineCounter, parseDocument } from 'yaml'

import {
  buildScriptCatalog,
  extractNodeScriptTarget,
  extractStaticScriptMeta,
  isMutatingContractEntry,
} from '../catalog.mts'
import { REPO_ROOT } from '../paths/root.mts'
import type { CodifyCheckResult } from './codify.mts'

export const MAX_WORKFLOW_RUN_STEP_LINES = 10

export const SIBLING_ISA_KERNEL_FILES = [
  'scripts/boot/metal/kernel/core.h',
  'scripts/boot/metal/kernel/qwen35.c',
  'scripts/boot/metal/kernel/gemma4.c',
  'scripts/boot/metal/kernel/moe_model.c',
] as const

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
  'scripts/boot/metal/kernel/moe_model.c': new Set(['avx2:moe_exp_sub_sum']),
  'scripts/boot/metal/kernel/qwen35.c': new Set([
    'avx2:accum2_v_gated_f16',
    'avx2:axpy_f16',
    'avx2:deltanet_replay_head_batch',
    'avx2:dn_decay_pred_2rows',
    'avx2:dn_update_out_2rows',
    'avx2:dot_f32_f16',
    'avx2:gate_scale_f32',
    'avx2:hsum4x16',
    'avx2:hsum4x8_lanes',
    'avx512:deltanet_replay_head_pair',
    'avx512:deltanet_step_head_pair',
    'avx512:dot16_f32_f16',
    'avx512:reduce_add_2x16',
    'avx512:reduce_add_2x16_packed',
  ]),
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

function verifyMutatingScriptContract(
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
  const source = readFileSync(fullPath, 'utf8')
  const meta = extractStaticScriptMeta(source)
  if (!meta?.json) {
    errors.push(
      `Mutating package.json script "${scriptId}" (${scriptFile}) must declare SCRIPT_META.json ("native" or "result").`,
    )
  }
  if (
    !source.includes('dry-run') &&
    !(meta?.help ?? '').includes('--dry-run')
  ) {
    errors.push(
      `Mutating package.json script "${scriptId}" (${scriptFile}) must support --dry-run.`,
    )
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
      `Mutating package.json script "${scriptId}" failed \`--dry-run --json\` (exit ${res.status ?? 'null'}): ${(res.stderr || res.stdout || '').trim().slice(0, 160)}`,
    )
    return
  }
  try {
    const parsed = JSON.parse((res.stdout || '').trim()) as { ok?: unknown }
    if (parsed.ok !== true) {
      errors.push(
        `Mutating package.json script "${scriptId}" \`--dry-run --json\` did not return ok=true.`,
      )
    }
  } catch {
    errors.push(
      `Mutating package.json script "${scriptId}" \`--dry-run --json\` did not emit valid JSON.`,
    )
  }
}

function checkPackageJsonScriptContracts(
  root: string,
  errors: string[],
): { packageTargetsChecked: number; mutatingChecked: number } {
  const pkgPath = path.resolve(root, 'package.json')
  if (!existsSync(pkgPath)) {
    return { packageTargetsChecked: 0, mutatingChecked: 0 }
  }
  const pkg = readJson<{ scripts?: Record<string, string> }>(pkgPath)
  const scripts = pkg.scripts ?? {}
  const uniqueTargets = new Set<string>()
  for (const cmd of Object.values(scripts)) {
    const target = extractNodeScriptTarget(cmd)
    if (target) {
      uniqueTargets.add(target)
    }
  }
  for (const target of [...uniqueTargets].toSorted()) {
    verifyNodeEntrypointDescribeJson(root, target, errors)
  }

  const catalog = buildScriptCatalog(root)
  const mutatingEntries = catalog.entries.filter(isMutatingContractEntry)
  for (const entry of mutatingEntries) {
    verifyMutatingScriptContract(
      root,
      entry.id,
      entry.scriptFile!,
      entry.rawCommand,
      errors,
    )
  }
  return {
    packageTargetsChecked: uniqueTargets.size,
    mutatingChecked: mutatingEntries.length,
  }
}

export function checkScriptMetaCoverage(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const files = globSync('scripts/**/*.mts', { cwd: root }).toSorted()
  let runnableCount = 0

  for (const rel of files) {
    const normalized = rel.replaceAll('\\', '/')
    if (normalized === 'scripts/_shared/cli.mts') {
      continue
    }
    const source = readFileSync(path.resolve(root, normalized), 'utf8')
    if (!isRunnableScriptSource(source)) {
      continue
    }
    runnableCount += 1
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
  }

  const { packageTargetsChecked, mutatingChecked } =
    checkPackageJsonScriptContracts(root, errors)

  return {
    id: 'script-meta-coverage',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All ${runnableCount} runnable CLI script(s), ${packageTargetsChecked} package.json node entrypoint(s), and ${mutatingChecked} mutating CLI contract(s) verified.`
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
  const workflowFiles = globSync('.github/workflows/*.{yml,yaml}', {
    cwd: root,
  }).toSorted()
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
    if (!isMap(jobs)) {
      continue
    }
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

  return {
    id: 'thin-workflows',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All ${stepCount} workflow run step(s) across ${workflowFiles.length} workflow(s) stay within <= ${maxLines} lines.`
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

export function checkHooksIntegrity(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  for (const hookName of ['pre-commit', 'pre-push'] as const) {
    const rel = `.git-hooks/${hookName}`
    const full = path.resolve(root, rel)
    if (!existsSync(full)) {
      errors.push(`Missing required git hook: ${rel}`)
      continue
    }
    if (process.platform !== 'win32') {
      const mode = statSync(full).mode
      if ((mode & 0o111) === 0) {
        errors.push(`Git hook ${rel} is not executable (chmod +x ${rel}).`)
      }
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
    if (!setupCmd || !setupCmd.includes('.git-hooks')) {
      errors.push(
        'package.json scripts["setup:hooks"] must configure git core.hooksPath to .git-hooks.',
      )
    }
  }

  const configuredHooksPath = readLocalGitHooksPath(root)
  if (
    configuredHooksPath !== undefined &&
    configuredHooksPath !== '.git-hooks'
  ) {
    errors.push(
      `Local git config core.hooksPath is "${configuredHooksPath}" (expected ".git-hooks"); run \`pnpm run setup:hooks\`.`,
    )
  }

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
    return stem.replace(/_8x4$/, '_WIDTHx4').replace(/_8rows_/, '_WIDTHrows_')
  }
  return stem.replace(/_16x4$/, '_WIDTHx4').replace(/_16rows_/, '_WIDTHrows_')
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

function auditKernelFileParity(
  relPath: string,
  source: string,
  allowlist: ReadonlySet<string>,
): { pairs: number; errors: string[] } {
  const errors: string[] = []
  const { avx2, avx512 } = extractIsaFunctionDefs(source)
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
          `${relPath} defines ${stem}_avx2 without a sibling ${stem}_avx512 (port wins across sibling ISAs per agents/benchmarking.md).`,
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
          `${relPath} defines ${stem}_avx512 without a sibling ${stem}_avx2 (port wins across sibling ISAs per agents/benchmarking.md).`,
        )
      }
    }
  }

  for (const allowedKey of allowlist) {
    if (!observedUnmatched.has(allowedKey)) {
      errors.push(
        `${relPath} has stale SIBLING_ISA_ALLOWLIST entry "${allowedKey}" (remove it to tighten the ratchet).`,
      )
    }
  }

  return { pairs, errors }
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
