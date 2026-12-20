import { execFileSync, spawn } from 'node:child_process'
import {
  closeSync,
  existsSync,
  openSync,
  readFileSync,
  statSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

const SUBMIT_DEADLINE_MS = 180_000

function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

function killProcessGroup(pid: number | undefined): void {
  if (!pid) {
    return
  }
  try {
    process.kill(-pid, 'SIGTERM')
  } catch {
    try {
      process.kill(pid, 'SIGTERM')
    } catch {
      // already exited
    }
  }
}

export async function submitRepairReplacement(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): Promise<void> {
  const runnerTemp = env.RUNNER_TEMP
  const shipFile = env.SHIP_FILE
  if (!runnerTemp || !shipFile) {
    throw new Error('RUNNER_TEMP and SHIP_FILE are required.')
  }
  const opencodeConfig = readFileSync(
    path.join(runnerTemp, 'opencode-config.json'),
    'utf8',
  )
  const prompt = readFileSync(path.join(runnerTemp, 'repair.prompt'), 'utf8')
  const opencodeBin = path.join(
    runnerTemp,
    'agent-clients/node_modules/@opencode/cli-linux-x64/bin/opencode',
  )
  const outFd = openSync(path.join(runnerTemp, 'opencode.jsonl'), 'w')
  const started = Date.now()

  const child = spawn(
    'timeout',
    [
      '180s',
      opencodeBin,
      'run',
      '--standalone',
      '--title',
      'Aiah supervised repair',
      '--agent',
      'build',
      '--model',
      'openai-compatible/llama-server',
      '--format',
      'json',
      prompt,
    ],
    {
      cwd,
      detached: true,
      env: { ...env, OPENCODE_CONFIG_CONTENT: opencodeConfig },
      stdio: ['ignore', outFd, 'inherit'],
    },
  )
  closeSync(outFd)

  let exited = false
  child.once('exit', () => {
    exited = true
  })

  const changeFile = `${shipFile}.change`
  try {
    while (!existsSync(changeFile) || statSync(changeFile).size === 0) {
      if (exited) {
        throw new Error('OpenCode finished without a replacement')
      }
      if (Date.now() - started >= SUBMIT_DEADLINE_MS) {
        throw new Error('No replacement submitted within 180 seconds')
      }
      await sleep(200)
    }
    const elapsed = Date.now() - started
    if (elapsed > SUBMIT_DEADLINE_MS) {
      throw new Error('Replacement arrived after the 180-second deadline')
    }
    process.stdout.write(`repair_time_to_submission_ms=${elapsed}\n`)
    execFileSync(
      process.execPath,
      ['scripts/ship/repair/index.mts', 'materialize'],
      { cwd, env, stdio: 'inherit' },
    )
  } finally {
    killProcessGroup(child.pid)
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for ship-repair.yml: run scoped OpenCode v2 agent with 180s deadline and materialize replacement patch.',
  help: 'Usage: node scripts/ci/ship-repair-submit.mts [--dry-run] [--json]',
  category: 'ship',
  tags: ['ci', 'ship', 'repair', 'opencode'],
  json: 'native',
  mutates: true,
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return submitRepairReplacement()
  }, SCRIPT_META)
}
