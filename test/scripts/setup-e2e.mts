import { existsSync, mkdirSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'

import { getDefaultLogger } from '@socketsecurity/lib/logger/default'
import { spawn } from '@socketsecurity/lib/process/spawn/child'

import { isMainModule, runMain } from '../../scripts/_shared/cli.mts'
import { REPO_ROOT } from '../../scripts/paths/root.mts'
import { SERVER_SUBMODULE } from '../../scripts/paths/llama-cpp.mts'
import type { ScriptMeta } from '../../scripts/_shared/cli.mts'
import {
  pythonRunArgs,
  withIsolatedEnv as pythonEnvironment,
} from './llama-cpp-server/python.mts'

const logger = getDefaultLogger()

const ISOLATED_TOOL_HOME = path.join(
  os.tmpdir(),
  `aiah-setup-e2e-${process.getuid?.() ?? 'user'}`,
)

function withIsolatedEnv(): NodeJS.ProcessEnv {
  mkdirSync(ISOLATED_TOOL_HOME, { recursive: true })
  return { ...process.env, ...pythonEnvironment(ISOLATED_TOOL_HOME) }
}

const SUBMODULE_MARKER = path.join(
  SERVER_SUBMODULE,
  'tools',
  'server',
  'tests',
  'utils.py',
)

export const PARTIAL_SUBMODULE_SCRIPT = path.join(
  REPO_ROOT,
  'scripts',
  'submodule.mts',
)

export type LaneName = 'conformance'

export const LANES: readonly LaneName[] = ['conformance']

export interface LaneOptions {
  /**
   * Report only. Nothing is downloaded, installed, or checked out.
   */
  check: boolean
}

export interface LaneStatus {
  detail: string
  lane: LaneName
  ready: boolean
}

export interface SetupOptions extends LaneOptions {
  lanes: readonly LaneName[]
}

/**
 * Parse argv into lanes plus the check flag. No lane flag means every lane.
 */
export function parseSetupArgs(argv: readonly string[]): SetupOptions {
  const lanes: LaneName[] = []
  let check = false
  for (let i = 0, { length } = argv; i < length; i += 1) {
    const token = argv[i]!
    if (token === '--check') {
      check = true
      continue
    }
    if (!token.startsWith('--')) {
      throw new Error(`unexpected argument ${token}.`)
    }
    const name = token.slice(2) as LaneName
    if (!LANES.includes(name)) {
      throw new Error(
        `unknown option ${token}. Lanes: ` +
          `${LANES.map(lane => `--${lane}`).join(', ')}, plus --check.`,
      )
    }
    lanes.push(name)
  }
  return { check, lanes: lanes.length > 0 ? lanes : LANES }
}

export async function conformanceLane(
  options: LaneOptions,
): Promise<LaneStatus> {
  const opts = { __proto__: null, ...options } as typeof options
  const marker = path.join(REPO_ROOT, SUBMODULE_MARKER)
  const haveUv = await hasUv()
  if (existsSync(marker) && haveUv) {
    if (opts.check) {
      try {
        await warmPythonEnv(true)
        return {
          detail:
            'submodule checked out, Python dependencies available offline',
          lane: 'conformance',
          ready: true,
        }
      } catch {
        return {
          detail:
            'Python cache is incomplete; run pnpm run setup:e2e --conformance',
          lane: 'conformance',
          ready: false,
        }
      }
    }
    await warmPythonEnv()
    return {
      detail: 'submodule checked out, uv present, python packages warmed',
      lane: 'conformance',
      ready: true,
    }
  }
  if (opts.check) {
    const missing = [
      ...(existsSync(marker) ? [] : [`${SERVER_SUBMODULE} is not checked out`]),
      ...(haveUv ? [] : ['uv is not on PATH']),
    ]
    return {
      detail:
        `${missing.join('; ')}; ` +
        '`pnpm run setup:e2e --conformance` fixes what it can',
      lane: 'conformance',
      ready: false,
    }
  }
  if (!haveUv) {
    return {
      detail:
        'uv is not on PATH, and setup does not install it — install uv ' +
        'separately to run conformance checks',
      lane: 'conformance',
      ready: false,
    }
  }
  logger.info(`checking out ${SERVER_SUBMODULE}…`)
  await spawn(
    process.execPath,
    [PARTIAL_SUBMODULE_SCRIPT, 'clone', SERVER_SUBMODULE],
    { cwd: REPO_ROOT, stdio: 'inherit' },
  )
  if (!existsSync(marker)) {
    return {
      detail: 'the submodule clone left no tools/server/tests/utils.py',
      lane: 'conformance',
      ready: false,
    }
  }
  await warmPythonEnv()
  return {
    detail: 'submodule checked out, python packages warmed',
    lane: 'conformance',
    ready: true,
  }
}

export async function hasUv(): Promise<boolean> {
  try {
    const env = withIsolatedEnv()
    await spawn('uv', ['--version'], { env, stdio: 'ignore' })
    return true
  } catch {
    return false
  }
}

/**
 * Resolve the pinned python packages once, so the first conformance run does
 * not pay for the download inside a test timeout.
 */
export async function warmPythonEnv(offline = false): Promise<void> {
  if (!offline) {
    logger.info('warming the pinned python packages…')
  }
  const env = withIsolatedEnv()
  const args = pythonRunArgs()
  if (offline) {
    args.push('--offline')
  }
  args.push('python', '-c', 'import pytest, requests, openai, wget, aiohttp')
  await spawn('uv', args, {
    cwd: REPO_ROOT,
    env,
    stdio: offline ? 'ignore' : 'inherit',
  })
}

/**
 * Report readiness and return failure when any requested lane is unavailable.
 */
export function reportLanes(statuses: readonly LaneStatus[]): number {
  for (let i = 0, { length } = statuses; i < length; i += 1) {
    const status = statuses[i]!
    logger.log(
      `  ${status.lane}: ${status.ready ? 'ready' : 'MISSING'} — ${status.detail}`,
    )
  }
  const ready = statuses.every(status => status.ready)
  if (ready) {
    logger.log(
      '\nRun the gated lanes:\n' +
        '  AIAH_CONFORMANCE=1 pnpm test test/integration\n' +
        '  pnpm run test:conformance',
    )
  }
  return ready ? 0 : 1
}

async function main(): Promise<number> {
  const { check } = parseSetupArgs(process.argv.slice(2))
  logger.log(check ? 'aiah optional test lanes:' : 'provisioning test lanes:')
  return reportLanes([await conformanceLane({ check })])
}

const SCRIPT_META: ScriptMeta = {
  describe: 'provisions the pinned llama.cpp conformance prerequisites',
  help: 'Usage: node test/scripts/setup-e2e.mts [--check] [--conformance]',
  json: 'result',
  mutates: false,
}

if (isMainModule(import.meta.url)) {
  runMain(main, SCRIPT_META)
}
