/**
 * @file Provision the two opt-in test lanes so nothing has to stay skipped.
 *   Lane `chrome` puts real Google Chrome on the machine (Chromium cannot run
 *   the built-in model), lane `model` makes Chrome fetch the on-device model
 *   component once, and lane `conformance` checks out the pinned llama.cpp
 *   submodule and warms the pinned python packages. `--check` reports readiness
 *   and downloads nothing, which is what a fresh clone wants to see before it
 *   spends 4 GB.
 *   Run: `pnpm run setup:e2e` / `pnpm run setup:e2e --check`.
 */

import { existsSync, mkdirSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'

import { getDefaultLogger } from '@socketsecurity/lib/logger/default'
import { spawn } from '@socketsecurity/lib/process/spawn/child'

import { setupChromeBuiltin } from '../../src/backends/chrome/setup.mts'
import { ensureGemmaProvisionSpace } from '../../scripts/repo/cache/space.mts'
import {
  chromePathCandidates,
  findModelSource,
  resolveBridgeConfig,
} from '../../src/backends/chrome-profile.mts'
import { isMainModule, runMain } from '../../scripts/repo/_shared/cli.mts'
import { REPO_ROOT } from '../../scripts/repo/paths.mts'
import type { ScriptMeta } from '../../scripts/repo/_shared/cli.mts'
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

const PLAYWRIGHT_CLI = 'node_modules/playwright-core/cli.js'

const SUBMODULE_MARKER = path.join(
  'upstream',
  'llama.cpp',
  'tools',
  'server',
  'tests',
  'utils.py',
)

export const PARTIAL_SUBMODULE_SCRIPT = path.join(
  REPO_ROOT,
  'scripts',
  'repo',
  'submodule.mts',
)

export type LaneName = 'chrome' | 'conformance' | 'model'

export const LANES: readonly LaneName[] = ['chrome', 'model', 'conformance']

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

/**
 * Is real Chrome on this machine? Reuses aiah's own candidate list, so setup
 * and the backend can never disagree about what counts.
 */
export function findChrome(): string | undefined {
  const candidates = chromePathCandidates(
    process.platform,
    process.env,
    os.homedir(),
  )
  for (let i = 0, { length } = candidates; i < length; i += 1) {
    if (existsSync(candidates[i]!)) {
      return candidates[i]!
    }
  }
  return undefined
}

/**
 * Install real Google Chrome through playwright-core's installer, which pulls
 * the `chrome` channel (Google's own build) rather than Chromium.
 */
export async function installChrome(): Promise<void> {
  logger.info('installing Google Chrome through playwright-core…')
  await spawn(
    process.execPath,
    [path.join(REPO_ROOT, PLAYWRIGHT_CLI), 'install', 'chrome'],
    { cwd: REPO_ROOT, stdio: 'inherit' },
  )
}

export async function chromeLane(options: LaneOptions): Promise<LaneStatus> {
  const opts = { __proto__: null, ...options } as typeof options
  const found = findChrome()
  if (found !== undefined) {
    return { detail: found, lane: 'chrome', ready: true }
  }
  if (opts.check) {
    return {
      detail: 'not installed; `pnpm run setup:e2e --chrome` installs it',
      lane: 'chrome',
      ready: false,
    }
  }
  await installChrome()
  const installed = findChrome()
  return {
    detail:
      installed ??
      'playwright-core reported success, but no Chrome is on the candidate list',
    lane: 'chrome',
    ready: installed !== undefined,
  }
}

export interface ModelLaneDependencies {
  resolveConfig: typeof resolveBridgeConfig
  findSource: typeof findModelSource
  setup: typeof setupChromeBuiltin
}

export async function modelLane(
  options: LaneOptions,
  dependencies: Partial<ModelLaneDependencies> = {},
): Promise<LaneStatus> {
  const opts = { __proto__: null, ...options }
  const deps = {
    resolveConfig: resolveBridgeConfig,
    findSource: findModelSource,
    setup: setupChromeBuiltin,
    ...dependencies,
  }
  const config = await deps.resolveConfig({ env: process.env })
  if (opts.check) {
    const source = await deps.findSource(config)
    return {
      detail:
        source.kind === 'download'
          ? 'no model component yet; run pnpm run setup:e2e --model'
          : `model component present in the ${source.kind} Chrome profile`,
      lane: 'model',
      ready: source.kind !== 'download',
    }
  }
  const receipt = await deps.setup({
    env: process.env,
    model: config.model,
    chromePath: config.chromePath,
    userDataDir: config.userDataDir,
    reclaimStorage: async ({ profile }) => {
      await ensureGemmaProvisionSpace(profile)
    },
  })
  return {
    detail: `verified ${receipt.identity.name} in ${receipt.profile}`,
    lane: 'model',
    ready: true,
  }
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
      ...(existsSync(marker) ? [] : ['upstream/llama.cpp is not checked out']),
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
  logger.info('checking out upstream/llama.cpp…')
  await spawn(
    process.execPath,
    [PARTIAL_SUBMODULE_SCRIPT, 'clone', 'upstream/llama.cpp'],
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

export async function runLane(
  lane: LaneName,
  options: LaneOptions,
): Promise<LaneStatus> {
  if (lane === 'chrome') {
    return await chromeLane(options)
  }
  if (lane === 'model') {
    return await modelLane(options)
  }
  return await conformanceLane(options)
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
        '  AIAH_E2E=1 pnpm test test/backends/chrome-builtin.test.mts\n' +
        '  AIAH_CONFORMANCE=1 pnpm test test/integration\n' +
        '  pnpm run test:conformance',
    )
  }
  return ready ? 0 : 1
}

async function main(): Promise<number> {
  const { check, lanes } = parseSetupArgs(process.argv.slice(2))
  logger.log(check ? 'aiah optional test lanes:' : 'provisioning test lanes:')
  const statuses: LaneStatus[] = []
  for (let i = 0, { length } = lanes; i < length; i += 1) {
    statuses.push(await runLane(lanes[i]!, { check }))
  }
  return reportLanes(statuses)
}

const SCRIPT_META: ScriptMeta = {
  describe:
    'provisions the opt-in e2e lanes: real Chrome, the on-device model component, and the llama.cpp conformance prerequisites',
  help: 'Usage: node test/scripts/setup-e2e.mts [--check] [--chrome] [--model] [--conformance]',
  json: 'result',
}

if (isMainModule(import.meta.url)) {
  runMain(main, SCRIPT_META)
}
