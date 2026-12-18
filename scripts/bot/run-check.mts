/**
 * @file Isolated check runner for `/aiah run <check>` and `/aiah run auto`.
 *   Re-validates every check against `.config/aiah-bot.json`, scrubs GitHub and
 *   secret tokens from the child environment, executes argv directly without a
 *   shell, and writes a bounded JSON result artifact.
 */

import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { isMainModule } from '../../src/is-main-module.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { runMain } from '../_shared/cli.mts'
import type { AiahBotConfig, BotCheckConfig } from './config.mts'
import { loadBotConfig } from './config.mts'
import type { ValidatedCheckSpec } from './grammar.mts'
import { validateSafeRepoPath } from './grammar.mts'

const SECRET_ENV_RE =
  /(?:^GH_|^GITHUB_(?:TOKEN|ENV|PATH|OUTPUT|STATE|STEP_SUMMARY)$|^ACTIONS_|TOKEN$|SECRET$|PASSWORD$|PRIVATE_KEY$|API_KEY$|ACCESS_KEY$|_KEY$|CREDENTIAL|AUTH|COOKIE|BEARER)/i
const MAX_CHECK_OUTPUT_CHARS = 16_000
const MAX_CHECK_OUTPUT_LINES = 120

export interface CheckRunResult {
  readonly key: string
  readonly spec: ValidatedCheckSpec
  readonly headSha: string
  readonly ok: boolean
  readonly exitCode: number
  readonly durationMs: number
  readonly output: string
  readonly truncated: boolean
}

export function checkSpecKey(spec: ValidatedCheckSpec): string {
  const parts = [spec.name]
  if (spec.file !== undefined) {
    parts.push(`file=${spec.file}`)
  }
  if (spec.flags.length > 0) {
    parts.push(`flags=${spec.flags.toSorted().join(',')}`)
  }
  return parts.join('|')
}

function revalidateCheckFile(
  rawFile: unknown,
  name: string,
  entry: BotCheckConfig,
): string | undefined {
  if (rawFile === undefined || rawFile === null || rawFile === '') {
    return undefined
  }
  if (!entry.allowSingleFile) {
    throw new Error(`Check "${name}" does not permit a file argument`)
  }
  if (typeof rawFile !== 'string') {
    throw new Error(`Check "${name}" file must be a string`)
  }
  const safe = validateSafeRepoPath(rawFile)
  if (safe === undefined) {
    throw new Error(`Check "${name}" file path "${rawFile}" is unsafe`)
  }
  return safe
}

function revalidateCheckFlags(
  rawFlags: unknown,
  name: string,
  entry: BotCheckConfig,
): string[] {
  const list = rawFlags === undefined ? [] : rawFlags
  if (!Array.isArray(list)) {
    throw new Error(`Check "${name}" flags must be an array`)
  }
  const allowedFlags = new Set(entry.allowFlags)
  const flags: string[] = []
  const seen = new Set<string>()
  for (const flag of list) {
    if (typeof flag !== 'string' || !allowedFlags.has(flag)) {
      throw new Error(`Flag "${String(flag)}" is not allowed for "${name}"`)
    }
    if (!seen.has(flag)) {
      seen.add(flag)
      flags.push(flag)
    }
  }
  return flags
}

export function revalidateCheckSpec(
  raw: unknown,
  config: AiahBotConfig,
): { spec: ValidatedCheckSpec; entry: BotCheckConfig } {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Check spec must be a JSON object')
  }
  const obj = raw as Record<string, unknown>
  const name = typeof obj['name'] === 'string' ? obj['name'].toLowerCase() : ''
  const entry = config.checks.allowed[name]
  if (entry === undefined) {
    throw new Error(`Check "${name}" is not in checks.allowed`)
  }
  const file = revalidateCheckFile(obj['file'], name, entry)
  const flags = revalidateCheckFlags(obj['flags'], name, entry)
  return {
    spec: {
      name,
      ...(file !== undefined ? { file } : {}),
      flags,
    },
    entry,
  }
}

export function buildCheckArgv(
  spec: ValidatedCheckSpec,
  entry: BotCheckConfig,
): string[] {
  const argv = [...entry.command, ...spec.flags]
  if (spec.file !== undefined) {
    argv.push(spec.file)
  }
  return argv
}

export function buildScrubbedCheckEnv(
  sourceEnv: NodeJS.ProcessEnv = process.env,
): NodeJS.ProcessEnv {
  const clean: NodeJS.ProcessEnv = {}
  for (const [key, value] of Object.entries(sourceEnv)) {
    if (value === undefined) {
      continue
    }
    if (SECRET_ENV_RE.test(key)) {
      continue
    }
    clean[key] = value
  }
  clean['CI'] = 'true'
  clean['AIAH_BOT_CHECK_ISOLATED'] = '1'
  return clean
}

function tailOutput(text: string): { text: string; truncated: boolean } {
  const normalized = text.replaceAll('\r\n', '\n').trim()
  const lines = normalized.split('\n')
  let truncated = false
  let out = normalized
  if (lines.length > MAX_CHECK_OUTPUT_LINES) {
    out = lines.slice(-MAX_CHECK_OUTPUT_LINES).join('\n')
    truncated = true
  }
  if (out.length > MAX_CHECK_OUTPUT_CHARS) {
    out = out.slice(-MAX_CHECK_OUTPUT_CHARS)
    truncated = true
  }
  if (truncated) {
    out = `... [earlier output omitted]\n${out}`
  }
  return { text: out, truncated }
}

export interface RunCheckOptions {
  readonly cwd?: string | undefined
  readonly headSha: string
  readonly env?: NodeJS.ProcessEnv | undefined
  readonly spawnImpl?: typeof spawnSync | undefined
}

function spawnCheckStep(
  spawnImpl: typeof spawnSync,
  argv: readonly string[],
  cwd: string,
  env: NodeJS.ProcessEnv,
  timeoutMs: number,
): { exitCode: number; output: string } {
  const res = spawnImpl(argv[0]!, argv.slice(1), {
    cwd,
    env,
    encoding: 'utf8',
    timeout: timeoutMs,
    maxBuffer: 16 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  let output = (res.stdout ?? '') + (res.stderr ?? '')
  if (res.error !== undefined) {
    output += `\n[runner error: ${res.error.message}]`
  } else if (res.signal !== null && res.signal !== undefined) {
    output += `\n[terminated by signal: ${res.signal}]`
  }
  return { exitCode: res.status ?? 1, output }
}

export function runValidatedCheck(
  rawSpec: unknown,
  config: AiahBotConfig,
  options: RunCheckOptions,
): CheckRunResult {
  const cwd = options.cwd ?? process.cwd()
  const { spec, entry } = revalidateCheckSpec(rawSpec, config)
  const spawnImpl = options.spawnImpl ?? spawnSync
  const env = buildScrubbedCheckEnv(options.env ?? process.env)
  const timeoutMs = config.checks.timeoutMinutes * 60_000
  const started = Date.now()
  let combined = ''

  if (entry.requiresBuild === true && !existsSync(path.join(cwd, 'dist'))) {
    const buildArgv = config.checks.allowed['build']?.command ?? [
      'pnpm',
      'run',
      'build',
    ]
    const buildStep = spawnCheckStep(spawnImpl, buildArgv, cwd, env, timeoutMs)
    combined += buildStep.output
    if (buildStep.exitCode !== 0) {
      const bounded = tailOutput(combined)
      return {
        key: checkSpecKey(spec),
        spec,
        headSha: options.headSha,
        ok: false,
        exitCode: buildStep.exitCode,
        durationMs: Date.now() - started,
        output: bounded.text,
        truncated: bounded.truncated,
      }
    }
  }

  const remainingTimeoutMs = Math.max(1000, timeoutMs - (Date.now() - started))
  const step = spawnCheckStep(
    spawnImpl,
    buildCheckArgv(spec, entry),
    cwd,
    env,
    remainingTimeoutMs,
  )
  combined += step.output
  const bounded = tailOutput(combined)
  return {
    key: checkSpecKey(spec),
    spec,
    headSha: options.headSha,
    ok: step.exitCode === 0,
    exitCode: step.exitCode,
    durationMs: Date.now() - started,
    output: bounded.text,
    truncated: bounded.truncated,
  }
}

function parseCliArgs(argv: readonly string[]): {
  specJson: string
  outPath: string
  headSha: string
  configPath?: string | undefined
} {
  let specJson = ''
  let outPath = ''
  let headSha = process.env['AIAH_BOT_HEAD_SHA'] ?? ''
  let configPath: string | undefined
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '--spec' && argv[i + 1] !== undefined) {
      specJson = argv[++i]!
    } else if (arg === '--out' && argv[i + 1] !== undefined) {
      outPath = argv[++i]!
    } else if (arg === '--head-sha' && argv[i + 1] !== undefined) {
      headSha = argv[++i]!
    } else if (arg === '--config' && argv[i + 1] !== undefined) {
      configPath = argv[++i]!
    }
  }
  if (!specJson || !outPath) {
    throw new Error(
      'Usage: run-check.mts --spec <json> --out <path> [--head-sha <sha>]',
    )
  }
  return { specJson, outPath, headSha, configPath }
}

const SCRIPT_META: ScriptMeta = {
  describe:
    'Run one re-validated /aiah check command in an isolated credential-scrubbed environment.',
  help: `Usage: node scripts/bot/run-check.mts --spec <json> --out <path> [--head-sha <sha>] [--config <path>]

Re-validates the check specification against .config/aiah-bot.json, strips
GitHub/Actions/secret environment variables, executes argv without a shell,
and writes a bounded JSON result file.`,
  mutates: false,
}

function main(): void {
  const args = parseCliArgs(process.argv.slice(2))
  const config = loadBotConfig(process.cwd(), args.configPath)
  const parsedSpec = JSON.parse(args.specJson) as unknown
  const result = runValidatedCheck(parsedSpec, config, {
    headSha: args.headSha,
  })
  mkdirSync(path.dirname(path.resolve(args.outPath)), { recursive: true })
  writeFileSync(args.outPath, JSON.stringify(result, null, 2) + '\n', 'utf8')
  console.log(
    `[aiah-bot] check ${result.key}: ${result.ok ? 'PASS' : 'FAIL'} (exit ${result.exitCode}, ${result.durationMs}ms)`,
  )
}

if (isMainModule(import.meta.url)) {
  await runMain(main, SCRIPT_META)
}
