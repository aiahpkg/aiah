/**
 * @file Configuration schema types and strict runtime validation for the `/aiah`
 *   GitHub Actions bot. Kept dependency-free so lightweight workflow jobs can
 *   validate `.config/aiah-bot.json` without installing `node_modules`.
 */

import { readFileSync } from 'node:fs'
import path from 'node:path'

export type BotRuntime = 'metal' | 'llama-server'
export type BotModelFamily = 'qwen35' | 'gemma4' | 'moe'
export type BotPermission = 'admin' | 'maintain' | 'write'
export type BotInteractiveEvent =
  | 'issue_comment'
  | 'pull_request_review'
  | 'pull_request_review_comment'
  | 'issues'
export type BotStructuredTask = 'summarize' | 'triage' | 'commit-msg'

export interface BotCheckConfig {
  readonly command: readonly string[]
  readonly allowSingleFile: boolean
  readonly allowFlags: readonly string[]
  readonly requiresBuild?: boolean | undefined
  readonly description: string
}

export interface AiahBotConfig {
  readonly $schema?: string | undefined
  readonly version: 1
  readonly trigger: {
    readonly command: string
    readonly allowAgentPrefix: boolean
  }
  readonly runtime: {
    readonly default: BotRuntime
    readonly model: string
    readonly modelFamily: BotModelFamily
    readonly contextTokens: number
    readonly temperature: number
    readonly topK: number
    readonly batchConcurrency: number
    readonly showProofBadge: boolean
  }
  readonly access: {
    readonly allowedPermissions: readonly BotPermission[]
    readonly blockBots: boolean
    readonly blockForkPRs: boolean
    readonly rateLimit: {
      readonly maxRepliesPerHourPerThread: number
      readonly windowMinutes: number
    }
  }
  readonly budgets: {
    readonly maxRequestChars: number
    readonly maxContextChars: number
    readonly maxReplyChars: number
    readonly maxToolSteps: number
    readonly toolLimits: {
      readonly maxGrepQueryChars: number
      readonly maxToolOutputLines: number
      readonly maxToolOutputChars: number
      readonly maxChangedFiles: number
      readonly maxFileReadBytes: number
      readonly maxLogTailLines: number
    }
  }
  readonly interactive: {
    readonly enabled: boolean
    readonly outputTokens: number
    readonly timeoutMs: number
    readonly events: readonly BotInteractiveEvent[]
    readonly structuredTasks: readonly BotStructuredTask[]
  }
  readonly autoReview: {
    readonly enabled: boolean
    readonly outputTokens: number
    readonly timeoutMs: number
    readonly maxFiles: number
    readonly maxPatchChars: number
    readonly skipDrafts: boolean
    readonly excludePaths: readonly string[]
  }
  readonly ciFailure: {
    readonly enabled: boolean
    readonly workflows: readonly string[]
    readonly outputTokens: number
    readonly timeoutMs: number
    readonly skipDrafts: boolean
    readonly maxAnnotations: number
  }
  readonly checks: {
    readonly maxAutoChecks: number
    readonly maxFollowUpChecks: number
    readonly maxAutoChangedFiles: number
    readonly timeoutMinutes: number
    readonly allowed: Readonly<Record<string, BotCheckConfig>>
  }
}

export const DEFAULT_CONFIG_RELATIVE_PATH = '.config/aiah-bot.json'

export const DEFAULT_CI_FAILURE_CONFIG: AiahBotConfig['ciFailure'] = {
  enabled: true,
  workflows: ['CI'],
  outputTokens: 1024,
  timeoutMs: 180_000,
  skipDrafts: true,
  maxAnnotations: 10,
}

const TRIGGER_COMMAND_RE = /^\/[a-z][a-z0-9_-]{0,31}$/
const CHECK_NAME_RE = /^[a-z][a-z0-9:_-]{0,63}$/
const FLAG_RE = /^--[A-Za-z0-9][A-Za-z0-9_-]*(?:=[A-Za-z0-9._-]+)?$/

const RUNTIMES = new Set<BotRuntime>(['metal', 'llama-server'])
const MODEL_FAMILIES = new Set<BotModelFamily>(['qwen35', 'gemma4', 'moe'])
const PERMISSIONS = new Set<BotPermission>(['admin', 'maintain', 'write'])
const INTERACTIVE_EVENTS = new Set<BotInteractiveEvent>([
  'issue_comment',
  'pull_request_review',
  'pull_request_review_comment',
  'issues',
])
const STRUCTURED_TASKS = new Set<BotStructuredTask>([
  'summarize',
  'triage',
  'commit-msg',
])

function fail(pathLabel: string, message: string): never {
  throw new Error(`Invalid aiah-bot config at ${pathLabel}: ${message}`)
}

function asRecord(
  value: unknown,
  pathLabel: string,
  allowedKeys: readonly string[],
  requiredKeys: readonly string[],
): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    fail(pathLabel, 'expected a JSON object')
  }
  const obj = value as Record<string, unknown>
  const allowed = new Set(allowedKeys)
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      fail(`${pathLabel}.${key}`, 'unknown property')
    }
  }
  for (const key of requiredKeys) {
    if (!(key in obj)) {
      fail(`${pathLabel}.${key}`, 'missing required property')
    }
  }
  return obj
}

function asBoolean(value: unknown, pathLabel: string): boolean {
  if (typeof value !== 'boolean') {
    fail(pathLabel, 'expected boolean')
  }
  return value
}

function asInteger(
  value: unknown,
  pathLabel: string,
  min: number,
  max: number,
): number {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    fail(pathLabel, 'expected integer')
  }
  if (value < min || value > max) {
    fail(pathLabel, `expected integer between ${min} and ${max}`)
  }
  return value
}

function asNumber(
  value: unknown,
  pathLabel: string,
  min: number,
  max: number,
): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    fail(pathLabel, 'expected finite number')
  }
  if (value < min || value > max) {
    fail(pathLabel, `expected number between ${min} and ${max}`)
  }
  return value
}

function asString(
  value: unknown,
  pathLabel: string,
  minLength: number,
  maxLength: number,
  pattern?: RegExp,
): string {
  if (typeof value !== 'string') {
    fail(pathLabel, 'expected string')
  }
  if (value.length < minLength || value.length > maxLength) {
    fail(
      pathLabel,
      `expected string length between ${minLength} and ${maxLength}`,
    )
  }
  if (pattern !== undefined && !pattern.test(value)) {
    fail(pathLabel, `does not match pattern ${pattern}`)
  }
  return value
}

function asEnum<T extends string>(
  value: unknown,
  pathLabel: string,
  allowed: ReadonlySet<T>,
): T {
  if (typeof value !== 'string' || !allowed.has(value as T)) {
    fail(pathLabel, `expected one of ${[...allowed].join(', ')}`)
  }
  return value as T
}

function asUniqueEnumArray<T extends string>(
  value: unknown,
  pathLabel: string,
  allowed: ReadonlySet<T>,
  minItems: number,
): readonly T[] {
  if (!Array.isArray(value)) {
    fail(pathLabel, 'expected array')
  }
  if (value.length < minItems) {
    fail(pathLabel, `expected at least ${minItems} item(s)`)
  }
  const seen = new Set<T>()
  const out: T[] = []
  for (let i = 0; i < value.length; i++) {
    const item = asEnum(value[i], `${pathLabel}[${i}]`, allowed)
    if (seen.has(item)) {
      fail(`${pathLabel}[${i}]`, `duplicate value "${item}"`)
    }
    seen.add(item)
    out.push(item)
  }
  return out
}

function asUniqueStringArray(
  value: unknown,
  pathLabel: string,
  minLength: number,
  maxLength: number,
  pattern?: RegExp,
): readonly string[] {
  if (!Array.isArray(value)) {
    fail(pathLabel, 'expected array')
  }
  const seen = new Set<string>()
  const out: string[] = []
  for (let i = 0; i < value.length; i++) {
    const item = asString(
      value[i],
      `${pathLabel}[${i}]`,
      minLength,
      maxLength,
      pattern,
    )
    if (seen.has(item)) {
      fail(`${pathLabel}[${i}]`, `duplicate value "${item}"`)
    }
    seen.add(item)
    out.push(item)
  }
  return out
}

function validateTrigger(raw: unknown): AiahBotConfig['trigger'] {
  const obj = asRecord(
    raw,
    'trigger',
    ['command', 'allowAgentPrefix'],
    ['command', 'allowAgentPrefix'],
  )
  return {
    command: asString(
      obj['command'],
      'trigger.command',
      2,
      33,
      TRIGGER_COMMAND_RE,
    ),
    allowAgentPrefix: asBoolean(
      obj['allowAgentPrefix'],
      'trigger.allowAgentPrefix',
    ),
  }
}

function validateRuntime(raw: unknown): AiahBotConfig['runtime'] {
  const keys = [
    'default',
    'model',
    'modelFamily',
    'contextTokens',
    'temperature',
    'topK',
    'batchConcurrency',
    'showProofBadge',
  ] as const
  const obj = asRecord(raw, 'runtime', keys, keys)
  return {
    default: asEnum(obj['default'], 'runtime.default', RUNTIMES),
    model: asString(obj['model'], 'runtime.model', 1, 128),
    modelFamily: asEnum(
      obj['modelFamily'],
      'runtime.modelFamily',
      MODEL_FAMILIES,
    ),
    contextTokens: asInteger(
      obj['contextTokens'],
      'runtime.contextTokens',
      1024,
      131_072,
    ),
    temperature: asNumber(obj['temperature'], 'runtime.temperature', 0, 1),
    topK: asInteger(obj['topK'], 'runtime.topK', 1, 100),
    batchConcurrency: asInteger(
      obj['batchConcurrency'],
      'runtime.batchConcurrency',
      1,
      4,
    ),
    showProofBadge: asBoolean(obj['showProofBadge'], 'runtime.showProofBadge'),
  }
}

function validateAccess(raw: unknown): AiahBotConfig['access'] {
  const keys = [
    'allowedPermissions',
    'blockBots',
    'blockForkPRs',
    'rateLimit',
  ] as const
  const obj = asRecord(raw, 'access', keys, keys)
  const rl = asRecord(
    obj['rateLimit'],
    'access.rateLimit',
    ['maxRepliesPerHourPerThread', 'windowMinutes'],
    ['maxRepliesPerHourPerThread', 'windowMinutes'],
  )
  return {
    allowedPermissions: asUniqueEnumArray(
      obj['allowedPermissions'],
      'access.allowedPermissions',
      PERMISSIONS,
      1,
    ),
    blockBots: asBoolean(obj['blockBots'], 'access.blockBots'),
    blockForkPRs: asBoolean(obj['blockForkPRs'], 'access.blockForkPRs'),
    rateLimit: {
      maxRepliesPerHourPerThread: asInteger(
        rl['maxRepliesPerHourPerThread'],
        'access.rateLimit.maxRepliesPerHourPerThread',
        1,
        60,
      ),
      windowMinutes: asInteger(
        rl['windowMinutes'],
        'access.rateLimit.windowMinutes',
        1,
        1440,
      ),
    },
  }
}

function validateBudgets(raw: unknown): AiahBotConfig['budgets'] {
  const keys = [
    'maxRequestChars',
    'maxContextChars',
    'maxReplyChars',
    'maxToolSteps',
    'toolLimits',
  ] as const
  const obj = asRecord(raw, 'budgets', keys, keys)
  const toolKeys = [
    'maxGrepQueryChars',
    'maxToolOutputLines',
    'maxToolOutputChars',
    'maxChangedFiles',
    'maxFileReadBytes',
    'maxLogTailLines',
  ] as const
  const tools = asRecord(
    obj['toolLimits'],
    'budgets.toolLimits',
    toolKeys,
    toolKeys,
  )
  return {
    maxRequestChars: asInteger(
      obj['maxRequestChars'],
      'budgets.maxRequestChars',
      128,
      32_000,
    ),
    maxContextChars: asInteger(
      obj['maxContextChars'],
      'budgets.maxContextChars',
      1000,
      128_000,
    ),
    maxReplyChars: asInteger(
      obj['maxReplyChars'],
      'budgets.maxReplyChars',
      500,
      65_000,
    ),
    maxToolSteps: asInteger(obj['maxToolSteps'], 'budgets.maxToolSteps', 0, 16),
    toolLimits: {
      maxGrepQueryChars: asInteger(
        tools['maxGrepQueryChars'],
        'budgets.toolLimits.maxGrepQueryChars',
        16,
        512,
      ),
      maxToolOutputLines: asInteger(
        tools['maxToolOutputLines'],
        'budgets.toolLimits.maxToolOutputLines',
        10,
        200,
      ),
      maxToolOutputChars: asInteger(
        tools['maxToolOutputChars'],
        'budgets.toolLimits.maxToolOutputChars',
        512,
        32_000,
      ),
      maxChangedFiles: asInteger(
        tools['maxChangedFiles'],
        'budgets.toolLimits.maxChangedFiles',
        1,
        300,
      ),
      maxFileReadBytes: asInteger(
        tools['maxFileReadBytes'],
        'budgets.toolLimits.maxFileReadBytes',
        1024,
        262_144,
      ),
      maxLogTailLines: asInteger(
        tools['maxLogTailLines'],
        'budgets.toolLimits.maxLogTailLines',
        10,
        500,
      ),
    },
  }
}

function validateInteractive(raw: unknown): AiahBotConfig['interactive'] {
  const keys = [
    'enabled',
    'outputTokens',
    'timeoutMs',
    'events',
    'structuredTasks',
  ] as const
  const obj = asRecord(raw, 'interactive', keys, keys)
  return {
    enabled: asBoolean(obj['enabled'], 'interactive.enabled'),
    outputTokens: asInteger(
      obj['outputTokens'],
      'interactive.outputTokens',
      64,
      8192,
    ),
    timeoutMs: asInteger(
      obj['timeoutMs'],
      'interactive.timeoutMs',
      5000,
      600_000,
    ),
    events: asUniqueEnumArray(
      obj['events'],
      'interactive.events',
      INTERACTIVE_EVENTS,
      1,
    ),
    structuredTasks: asUniqueEnumArray(
      obj['structuredTasks'],
      'interactive.structuredTasks',
      STRUCTURED_TASKS,
      0,
    ),
  }
}

function validateAutoReview(raw: unknown): AiahBotConfig['autoReview'] {
  const keys = [
    'enabled',
    'outputTokens',
    'timeoutMs',
    'maxFiles',
    'maxPatchChars',
    'skipDrafts',
    'excludePaths',
  ] as const
  const obj = asRecord(raw, 'autoReview', keys, keys)
  return {
    enabled: asBoolean(obj['enabled'], 'autoReview.enabled'),
    outputTokens: asInteger(
      obj['outputTokens'],
      'autoReview.outputTokens',
      64,
      8192,
    ),
    timeoutMs: asInteger(
      obj['timeoutMs'],
      'autoReview.timeoutMs',
      5000,
      600_000,
    ),
    maxFiles: asInteger(obj['maxFiles'], 'autoReview.maxFiles', 1, 100),
    maxPatchChars: asInteger(
      obj['maxPatchChars'],
      'autoReview.maxPatchChars',
      1000,
      64_000,
    ),
    skipDrafts: asBoolean(obj['skipDrafts'], 'autoReview.skipDrafts'),
    excludePaths: asUniqueStringArray(
      obj['excludePaths'],
      'autoReview.excludePaths',
      1,
      256,
    ),
  }
}

function validateCiFailure(raw: unknown): AiahBotConfig['ciFailure'] {
  if (raw === undefined) {
    return DEFAULT_CI_FAILURE_CONFIG
  }
  const keys = [
    'enabled',
    'workflows',
    'outputTokens',
    'timeoutMs',
    'skipDrafts',
    'maxAnnotations',
  ] as const
  const obj = asRecord(raw, 'ciFailure', keys, keys)
  const workflows = asUniqueStringArray(
    obj['workflows'],
    'ciFailure.workflows',
    1,
    128,
  )
  if (workflows.length < 1 || workflows.length > 10) {
    fail('ciFailure.workflows', 'expected between 1 and 10 workflow name(s)')
  }
  return {
    enabled: asBoolean(obj['enabled'], 'ciFailure.enabled'),
    workflows,
    outputTokens: asInteger(
      obj['outputTokens'],
      'ciFailure.outputTokens',
      64,
      8192,
    ),
    timeoutMs: asInteger(
      obj['timeoutMs'],
      'ciFailure.timeoutMs',
      5000,
      600_000,
    ),
    skipDrafts: asBoolean(obj['skipDrafts'], 'ciFailure.skipDrafts'),
    maxAnnotations: asInteger(
      obj['maxAnnotations'],
      'ciFailure.maxAnnotations',
      0,
      50,
    ),
  }
}

function validateCheckEntry(name: string, raw: unknown): BotCheckConfig {
  if (!CHECK_NAME_RE.test(name)) {
    fail(`checks.allowed.${name}`, `invalid check name "${name}"`)
  }
  const obj = asRecord(
    raw,
    `checks.allowed.${name}`,
    [
      'command',
      'allowSingleFile',
      'allowFlags',
      'requiresBuild',
      'description',
    ],
    ['command', 'allowSingleFile', 'allowFlags', 'description'],
  )
  const cmdRaw = obj['command']
  if (!Array.isArray(cmdRaw) || cmdRaw.length < 1 || cmdRaw.length > 16) {
    fail(
      `checks.allowed.${name}.command`,
      'expected non-empty array of 1..16 argv tokens',
    )
  }
  const command = cmdRaw.map((token, idx) =>
    asString(token, `checks.allowed.${name}.command[${idx}]`, 1, 128),
  )
  const allowFlags = asUniqueStringArray(
    obj['allowFlags'],
    `checks.allowed.${name}.allowFlags`,
    3,
    64,
    FLAG_RE,
  )
  const requiresBuild =
    obj['requiresBuild'] === undefined
      ? undefined
      : asBoolean(obj['requiresBuild'], `checks.allowed.${name}.requiresBuild`)
  return {
    command,
    allowSingleFile: asBoolean(
      obj['allowSingleFile'],
      `checks.allowed.${name}.allowSingleFile`,
    ),
    allowFlags,
    ...(requiresBuild !== undefined ? { requiresBuild } : {}),
    description: asString(
      obj['description'],
      `checks.allowed.${name}.description`,
      1,
      240,
    ),
  }
}

function validateChecks(raw: unknown): AiahBotConfig['checks'] {
  const keys = [
    'maxAutoChecks',
    'maxFollowUpChecks',
    'maxAutoChangedFiles',
    'timeoutMinutes',
    'allowed',
  ] as const
  const obj = asRecord(raw, 'checks', keys, keys)
  const allowedRaw = obj['allowed']
  if (
    allowedRaw === null ||
    typeof allowedRaw !== 'object' ||
    Array.isArray(allowedRaw)
  ) {
    fail('checks.allowed', 'expected an object mapping check names to configs')
  }
  const entries = Object.entries(allowedRaw as Record<string, unknown>)
  if (entries.length === 0) {
    fail('checks.allowed', 'expected at least one allowed check')
  }
  const allowed: Record<string, BotCheckConfig> = Object.create(null)
  for (const [name, entry] of entries) {
    if (name === 'auto' || name === 'pnpm' || name === 'run') {
      fail(
        `checks.allowed.${name}`,
        `"${name}" is a reserved keyword in the /aiah run grammar`,
      )
    }
    allowed[name] = validateCheckEntry(name, entry)
  }
  return {
    maxAutoChecks: asInteger(
      obj['maxAutoChecks'],
      'checks.maxAutoChecks',
      1,
      5,
    ),
    maxFollowUpChecks: asInteger(
      obj['maxFollowUpChecks'],
      'checks.maxFollowUpChecks',
      0,
      2,
    ),
    maxAutoChangedFiles: asInteger(
      obj['maxAutoChangedFiles'],
      'checks.maxAutoChangedFiles',
      1,
      200,
    ),
    timeoutMinutes: asInteger(
      obj['timeoutMinutes'],
      'checks.timeoutMinutes',
      1,
      45,
    ),
    allowed,
  }
}

export function validateBotConfig(raw: unknown): AiahBotConfig {
  const root = asRecord(
    raw,
    'root',
    [
      '$schema',
      'version',
      'trigger',
      'runtime',
      'access',
      'budgets',
      'interactive',
      'autoReview',
      'ciFailure',
      'checks',
    ],
    [
      'version',
      'trigger',
      'runtime',
      'access',
      'budgets',
      'interactive',
      'autoReview',
      'checks',
    ],
  )
  if (root['version'] !== 1) {
    fail('version', 'expected literal 1')
  }
  const schema =
    root['$schema'] === undefined
      ? undefined
      : asString(root['$schema'], '$schema', 1, 256)
  return {
    ...(schema !== undefined ? { $schema: schema } : {}),
    version: 1,
    trigger: validateTrigger(root['trigger']),
    runtime: validateRuntime(root['runtime']),
    access: validateAccess(root['access']),
    budgets: validateBudgets(root['budgets']),
    interactive: validateInteractive(root['interactive']),
    autoReview: validateAutoReview(root['autoReview']),
    ciFailure: validateCiFailure(root['ciFailure']),
    checks: validateChecks(root['checks']),
  }
}

export function loadBotConfig(
  cwd = process.cwd(),
  relativePath = DEFAULT_CONFIG_RELATIVE_PATH,
): AiahBotConfig {
  const fullPath = path.resolve(cwd, relativePath)
  const rawText = readFileSync(fullPath, 'utf8')
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText) as unknown
  } catch (error) {
    throw new Error(
      `Failed to parse JSON in ${relativePath}: ${(error as Error).message}`,
    )
  }
  return validateBotConfig(parsed)
}
