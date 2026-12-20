import { execFileSync } from 'node:child_process'
import {
  appendFileSync,
  existsSync,
  readFileSync,
  writeFileSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'
import { contextTokens } from '../pullfrog/context.mts'
import { prepareCanaryFixture } from '../pullfrog/smoke/canary-fixture.mts'
import { prepareFixture } from '../pullfrog/smoke/fixture.mts'
import { writeTaskPrompt } from '../pullfrog/task-prompt.mts'

const TOOL_SMOKE_PROMPT =
  "Task mode. This is a tiny file lookup. Read .pullfrog-smoke/fixture.json with the read tool. In pullfrog_set_output, copy the UUID from the file's answer property into answer, and copy the source property into source. The answer contains only the UUID. Use the actual tools.\n"

const TOOL_SMOKE_SCHEMA =
  '{"type":"object","properties":{"answer":{"type":"string","pattern":"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$","description":"The UUID from the file\'s answer property, as a single string"},"source":{"type":"string","const":".pullfrog-smoke/fixture.json"}},"required":["answer","source"],"additionalProperties":false}'

const CANARY_PROMPT = [
  'Task mode. Execute one tool call at a time and wait for its result.',
  '1. Use read on .pullfrog-smoke/canary-index.json.',
  '2. Use read on the exact index.missing path. A file error is expected.',
  '3. After the error, use read on the exact index.fallback path.',
  '4. Call pullfrog_set_output once. Copy secret from the text returned',
  "   by the third read and source from the index's source property.",
  'The filename UUID identifies the path. Only the file contents give',
  'the secret. Keep the response to tool calls until all reads finish.',
  '',
].join('\n')

const CANARY_SCHEMA =
  '{"type":"object","properties":{"secret":{"type":"string","pattern":"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"},"source":{"type":"string","pattern":"^\\\\.pullfrog-smoke/fallback-[0-9a-f-]{36}\\\\.txt$"}},"required":["secret","source"],"additionalProperties":false}'

export function preparePullfrogTask(
  env: NodeJS.ProcessEnv = process.env,
): void {
  if (env.CONFLICT === 'true') {
    throw new Error(
      'Choose one mode: focused review, plain-answer smoke, or structured tool smoke.',
    )
  }
  if (env.RUN_TASK_PROMPT === 'true') {
    if (!env.RUNNER_TEMP) {
      throw new Error('RUNNER_TEMP is required.')
    }
    writeTaskPrompt(env.RUNNER_TEMP, env.PULLFROG_TASK_PROMPT ?? '')
  }
  const tokens = contextTokens(env.AIAH_CONTEXT)
  if (env.GITHUB_ENV) {
    appendFileSync(env.GITHUB_ENV, `AIAH_CONTEXT=${tokens}\n`)
  }
}

export function preparePullfrogToolSmoke(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): void {
  if (!env.RUNNER_TEMP || !env.GITHUB_ENV) {
    throw new Error('RUNNER_TEMP and GITHUB_ENV are required.')
  }
  prepareFixture(cwd)
  writeFileSync(
    path.join(env.RUNNER_TEMP, 'aiah-pullfrog-task.txt'),
    TOOL_SMOKE_PROMPT,
    'utf8',
  )
  appendFileSync(
    env.GITHUB_ENV,
    `PULLFROG_OUTPUT_SCHEMA=${TOOL_SMOKE_SCHEMA}\n`,
  )
}

export function preparePullfrogCanary(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): void {
  if (!env.RUNNER_TEMP || !env.GITHUB_ENV) {
    throw new Error('RUNNER_TEMP and GITHUB_ENV are required.')
  }
  prepareCanaryFixture(cwd)
  writeFileSync(
    path.join(env.RUNNER_TEMP, 'aiah-pullfrog-task.txt'),
    CANARY_PROMPT,
    'utf8',
  )
  appendFileSync(env.GITHUB_ENV, `PULLFROG_OUTPUT_SCHEMA=${CANARY_SCHEMA}\n`)
}

export function prepareFocusedContext(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): void {
  if (env.CONFLICT === 'true') {
    throw new Error(
      'Choose one mode: focused review, plain-answer smoke, or structured tool smoke.',
    )
  }
  const out = execFileSync(
    process.execPath,
    ['scripts/pullfrog/context.mts', '--focused'],
    { cwd, env, encoding: 'utf8' },
  )
  if (env.GITHUB_ENV) {
    appendFileSync(env.GITHUB_ENV, out)
  }
}

export function verifyPullfrogReached(
  env: NodeJS.ProcessEnv = process.env,
  flags: readonly string[] = [],
  cwd = REPO_ROOT,
): void {
  const runnerTemp = env.RUNNER_TEMP
  if (runnerTemp) {
    const logPath = path.join(runnerTemp, 'aiah-serve.log')
    if (existsSync(logPath)) {
      const matched = readFileSync(logPath, 'utf8')
        .split('\n')
        .filter(line =>
          /^  -> (?:finish_reason|first_output_ms|stream_duration_ms)=/.test(
            line,
          ),
        )
      if (matched.length > 0) {
        process.stdout.write(`${matched.join('\n')}\n`)
      }
    }
  }
  execFileSync(
    process.execPath,
    ['scripts/pullfrog/check/finish-reason.mts', ...flags],
    { cwd, env, stdio: 'inherit' },
  )
}

export function verifyPullfrogFinishReason(
  env: NodeJS.ProcessEnv = process.env,
  flags: readonly string[] = [],
): void {
  execFileSync(
    process.execPath,
    ['scripts/pullfrog/check/finish-reason.mts', ...flags],
    { env, stdio: 'inherit' },
  )
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for pullfrog.yml: prepare task/focused/tool-smoke/canary modes and verify finish-reason metrics.',
  help: 'Usage: node scripts/ci/pullfrog-task.mts <prepare-task|prepare-focused|prepare-tool-smoke|prepare-canary|verify-reached> [--dry-run] [--json]',
  category: 'pullfrog',
  tags: ['ci', 'pullfrog', 'task', 'canary', 'smoke'],
  json: 'native',
  mutates: true,
}

function main(): number {
  const rawArgs = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = rawArgs.includes('--dry-run')
  const json = rawArgs.includes('--json')
  const rest = rawArgs.filter(arg => arg !== '--dry-run' && arg !== '--json')
  const [sub = 'prepare-task', ...extraFlags] = rest
  if (dryRun) {
    const payload = {
      ok: true,
      dryRun: true,
      subcommand: sub,
      flags: extraFlags,
    }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run pullfrog-task subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'prepare-task') {
    preparePullfrogTask()
    return 0
  }
  if (sub === 'prepare-focused') {
    prepareFocusedContext()
    return 0
  }
  if (sub === 'prepare-tool-smoke') {
    preparePullfrogToolSmoke()
    return 0
  }
  if (sub === 'prepare-canary') {
    preparePullfrogCanary()
    return 0
  }
  if (sub === 'verify-reached') {
    verifyPullfrogReached(process.env, extraFlags)
    return 0
  }
  throw new Error(
    `Unknown subcommand "${sub}". Expected prepare-task, prepare-focused, prepare-tool-smoke, prepare-canary, or verify-reached.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
