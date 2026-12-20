import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export function runBotIsolatedCheck(
  env: NodeJS.ProcessEnv = process.env,
  cwd = process.cwd(),
): void {
  const runnerTemp = env.RUNNER_TEMP
  const workspace = env.GITHUB_WORKSPACE || REPO_ROOT
  const headSha = env.AIAH_BOT_HEAD_SHA ?? ''
  const specJson = env.CHECK_SPEC_JSON ?? ''
  const outName =
    env.CHECK_OUT_NAME || `check-result-${env.CHECK_INDEX || '0'}.json`
  if (!runnerTemp) {
    throw new Error('RUNNER_TEMP is required.')
  }
  execFileSync(
    'tar',
    [
      '-xf',
      path.join(runnerTemp, 'deps/aiah-bot-pnpm-tool.tar'),
      '-C',
      runnerTemp,
    ],
    { cwd, stdio: 'inherit' },
  )
  execFileSync(
    'tar',
    ['-xf', path.join(runnerTemp, 'deps/aiah-bot-node-modules.tar'), '-C', '.'],
    { cwd, stdio: 'inherit' },
  )
  const pnpmBinDir = path.join(runnerTemp, 'pnpm-tool/node_modules/.bin')
  const nextEnv = {
    ...env,
    PATH: `${pnpmBinDir}${path.delimiter}${env.PATH ?? ''}`,
  }
  execFileSync(
    process.execPath,
    [
      path.join(workspace, 'scripts/bot/run-check.mts'),
      '--config',
      path.join(workspace, '.config/aiah-bot.json'),
      '--spec',
      specJson,
      '--head-sha',
      headSha,
      '--out',
      path.join(runnerTemp, outName),
    ],
    { cwd, env: nextEnv, stdio: 'inherit' },
  )
}

export function downloadBotCheckResults(
  includeFollowup: boolean,
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const runnerTemp = env.RUNNER_TEMP
  const runId = env.GITHUB_RUN_ID ?? ''
  if (!runnerTemp) {
    throw new Error('RUNNER_TEMP is required.')
  }
  const resultsRoot = path.join(runnerTemp, 'check-results')
  mkdirSync(resultsRoot, { recursive: true })
  const slots = includeFollowup
    ? ['0', '1', '2', '3', '4', 'followup']
    : ['0', '1', '2', '3', '4']
  const downloader = path.join(root, '.vowen/scripts/artifact/download.mts')
  for (const idx of slots) {
    spawnSync(
      process.execPath,
      [
        downloader,
        '--name',
        `aiah-bot-check-${idx}-${runId}`,
        '--path',
        path.join(resultsRoot, idx),
      ],
      { cwd: root, env, stdio: 'ignore' },
    )
  }
}

export function runBotReplyStep(
  failMode: boolean,
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const runnerTemp = env.RUNNER_TEMP ?? ''
  const resultsDir = runnerTemp ? path.join(runnerTemp, 'check-results') : ''
  const args = [path.join(root, 'scripts/bot/reply.mts')]
  if (failMode) {
    args.push('--fail')
  }
  if (resultsDir && existsSync(resultsDir)) {
    args.push('--results', resultsDir)
  }
  execFileSync(process.execPath, args, { cwd: root, env, stdio: 'inherit' })
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI workflow helper for aiah-bot.yml: execute isolated checks, download check result artifacts, and post bot replies.',
  help: 'Usage: node scripts/ci/bot-workflow.mts <run-check|download-results|download-all-results|reply|reply-fail> [--dry-run] [--json]',
  category: 'bot',
  tags: ['ci', 'bot', 'aiah-bot', 'workflow'],
  json: 'native',
  mutates: true,
}

function main(): number {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = args.includes('--dry-run')
  const json = args.includes('--json')
  const sub = args.find(arg => !arg.startsWith('-')) ?? 'run-check'
  if (dryRun) {
    const payload = { ok: true, dryRun: true, subcommand: sub }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run bot-workflow subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'run-check') {
    runBotIsolatedCheck()
    return 0
  }
  if (sub === 'download-results') {
    downloadBotCheckResults(false)
    return 0
  }
  if (sub === 'download-all-results') {
    downloadBotCheckResults(true)
    return 0
  }
  if (sub === 'reply') {
    runBotReplyStep(false)
    return 0
  }
  if (sub === 'reply-fail') {
    runBotReplyStep(true)
    return 0
  }
  throw new Error(
    `Unknown bot-workflow subcommand "${sub}". Expected run-check, download-results, download-all-results, reply, or reply-fail.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
