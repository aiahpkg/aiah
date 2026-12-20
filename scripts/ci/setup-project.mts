import { execFile, execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  accessSync,
  appendFileSync,
  constants,
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  renameSync,
  rmSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { promisify } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

const execFileAsync = promisify(execFile)
const PNPM_VERSION = '12.30.1'
const CACHE_RESTORE_TIMEOUT_MS = 45_000

function sha256Files(paths: readonly string[]): string {
  const hash = createHash('sha256')
  for (const filePath of paths) {
    hash.update(readFileSync(filePath))
  }
  return hash.digest('hex')
}

function sha256CombinedLikeShell(paths: readonly string[]): string {
  const lines = paths.map(filePath => {
    const digest = createHash('sha256')
      .update(readFileSync(filePath))
      .digest('hex')
    return `${digest}  ${path.basename(filePath)}\n`
  })
  return createHash('sha256').update(lines.join('')).digest('hex')
}

function appendKv(
  filePath: string | undefined,
  pairs: Record<string, string>,
): void {
  if (!filePath) {
    return
  }
  const text = Object.entries(pairs)
    .map(([k, v]) => `${k}=${v}\n`)
    .join('')
  appendFileSync(filePath, text)
}

function parseCacheHitFromOutput(filePath: string): boolean {
  if (!existsSync(filePath)) {
    return false
  }
  const lines = readFileSync(filePath, 'utf8').split('\n')
  let hit = false
  for (const line of lines) {
    const idx = line.indexOf('=')
    if (idx > 0 && line.slice(0, idx) === 'cache-hit') {
      hit = line.slice(idx + 1).trim() === 'true'
    }
  }
  return hit
}

async function restoreCacheAsync(
  root: string,
  key: string,
  paths: readonly string[],
  env: NodeJS.ProcessEnv,
): Promise<boolean> {
  const tempDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-setup-cache-'))
  const outFile = path.join(tempDir, 'output')
  const args = [
    path.join(root, '.vowen/scripts/cache/restore.mts'),
    '--key',
    key,
    ...paths.flatMap(p => ['--path', p]),
  ]
  try {
    await execFileAsync(process.execPath, args, {
      cwd: root,
      env: { ...env, GITHUB_OUTPUT: outFile },
      timeout: CACHE_RESTORE_TIMEOUT_MS,
    })
    return parseCacheHitFromOutput(outFile)
  } catch {
    return parseCacheHitFromOutput(outFile)
  } finally {
    rmSync(tempDir, { recursive: true, force: true })
  }
}

async function runRuntimeRestoreCaches(
  root: string,
  nodeDir: string,
  env: NodeJS.ProcessEnv,
): Promise<Record<string, string>> {
  const rtKey = `aiah-rt-v2-${sha256Files([path.join(root, 'pnpm-lock.yaml')])}`
  const rtHit = await restoreCacheAsync(root, rtKey, ['node_modules'], env)
  const nodeMajor = Number.parseInt(
    process.versions.node.split('.')[0] ?? '0',
    10,
  )
  const nodeHit = nodeMajor >= 24
  if (nodeHit && env.GITHUB_PATH) {
    appendFileSync(env.GITHUB_PATH, `${path.dirname(process.execPath)}\n`)
  }
  const outputs = {
    'node-dir': nodeDir,
    'nm-key': rtKey,
    'node-hit': String(nodeHit),
    'nm-hit': String(rtHit),
    'extra-hit': 'false',
  }
  appendKv(env.GITHUB_OUTPUT, outputs)
  return outputs
}

function isExecutableFile(filePath: string): boolean {
  if (!existsSync(filePath)) {
    return false
  }
  try {
    accessSync(filePath, constants.X_OK)
    return true
  } catch {
    return false
  }
}

function tuneLinuxRunnerIfPresent(root: string, env: NodeJS.ProcessEnv): void {
  if (
    (env.RUNNER_OS || 'Linux') === 'Linux' &&
    existsSync(path.join(root, 'scripts/boot/tune-runner.sh'))
  ) {
    spawnSync('bash', ['scripts/boot/tune-runner.sh'], {
      cwd: root,
      stdio: 'inherit',
    })
  }
}

export async function runRestoreCaches(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): Promise<Record<string, string>> {
  tuneLinuxRunnerIfPresent(root, env)
  const nodeVer = readFileSync(path.join(root, '.node-version'), 'utf8').trim()
  const nodeDir = `${env.RUNNER_TOOL_CACHE || '/opt/hostedtoolcache'}/node/${nodeVer}`
  appendKv(env.GITHUB_ENV, {
    pnpm_config_enable_global_virtual_store: 'false',
    pnpm_config_virtual_store_type: 'local',
    pnpm_config_verify_deps_before_run: 'false',
  })
  if ((env.SETUP_MODE || 'full') === 'runtime') {
    return runRuntimeRestoreCaches(root, nodeDir, env)
  }

  const nodeKey = `aiah-node-v3-${env.RUNNER_OS || 'Linux'}-${env.RUNNER_ARCH || 'X64'}-${nodeVer}-pnpm-${PNPM_VERSION}`
  const nmKey = `aiah-nm-v3-${sha256CombinedLikeShell([
    path.join(root, 'pnpm-lock.yaml'),
    path.join(root, '.node-version'),
  ])}`
  const extraKey = (env.EXTRA_CACHE_KEY ?? '').trim()
  const extraPaths = (env.EXTRA_CACHE_PATHS ?? '')
    .split(',')
    .map(p => p.trim())
    .filter(Boolean)

  const [rawNodeHit, nmHit, extraHit] = await Promise.all([
    restoreCacheAsync(root, nodeKey, [nodeDir], env),
    restoreCacheAsync(root, nmKey, ['node_modules'], env),
    extraKey && extraPaths.length > 0
      ? restoreCacheAsync(root, extraKey, extraPaths, env)
      : Promise.resolve(false),
  ])

  const nodeHit =
    rawNodeHit && isExecutableFile(path.join(nodeDir, 'x64/bin/node'))
  if (nodeHit && env.GITHUB_PATH) {
    appendFileSync(env.GITHUB_PATH, `${path.join(nodeDir, 'x64/bin')}\n`)
  }

  const outputs = {
    'node-dir': nodeDir,
    'node-key': nodeKey,
    'node-hit': String(nodeHit),
    'nm-key': nmKey,
    'nm-hit': String(nmHit),
    'extra-hit': String(extraHit),
  }
  appendKv(env.GITHUB_OUTPUT, outputs)
  return outputs
}

function ensurePnpmInstalled(cwd: string, env: NodeJS.ProcessEnv): void {
  const check = spawnSync('pnpm', ['--version'], {
    cwd,
    env,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  })
  if (check.status === 0 && (check.stdout ?? '').trim() === PNPM_VERSION) {
    return
  }
  execFileSync('npm', ['install', '--global', `pnpm@${PNPM_VERSION}`], {
    cwd,
    env,
    stdio: 'inherit',
  })
}

export function runInstallNodeCache(
  env: NodeJS.ProcessEnv = process.env,
  workspace = env.GITHUB_WORKSPACE || REPO_ROOT,
): void {
  const cwd = env.RUNNER_TEMP || process.cwd()
  ensurePnpmInstalled(cwd, env)
  const nodeDir = env.NODE_DIR ?? ''
  const nodeKey = env.NODE_KEY ?? ''
  if (nodeDir && existsSync(nodeDir)) {
    rmSync(path.join(nodeDir, 'x64/include'), { recursive: true, force: true })
    rmSync(path.join(nodeDir, 'x64/share'), { recursive: true, force: true })
    if (nodeKey) {
      spawnSync(
        process.execPath,
        [
          path.join(workspace, '.vowen/scripts/cache/save.mts'),
          '--key',
          nodeKey,
          '--path',
          nodeDir,
        ],
        { cwd, env, stdio: 'inherit' },
      )
    }
  }
}

export function runInstallDeps(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  ensurePnpmInstalled(root, env)
  execFileSync('pnpm', ['install', '--frozen-lockfile'], {
    cwd: root,
    env: {
      ...env,
      pnpm_config_enable_global_virtual_store: 'false',
      pnpm_config_virtual_store_type: 'local',
    },
    stdio: 'inherit',
  })
  if ((env.SETUP_MODE || 'full') === 'runtime') {
    const rtDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-rt-nm-'))
    mkdirSync(path.join(rtDir, '@sinclair'), { recursive: true })
    mkdirSync(path.join(rtDir, '@socketsecurity'), { recursive: true })
    cpSync(
      path.join(root, 'node_modules/@sinclair/typebox'),
      path.join(rtDir, '@sinclair/typebox'),
      { recursive: true, dereference: true },
    )
    cpSync(
      path.join(root, 'node_modules/@socketsecurity/lib'),
      path.join(rtDir, '@socketsecurity/lib'),
      { recursive: true, dereference: true },
    )
    const nmPath = path.join(root, 'node_modules')
    rmSync(nmPath, { recursive: true, force: true })
    try {
      renameSync(rtDir, nmPath)
    } catch {
      cpSync(rtDir, nmPath, { recursive: true })
      rmSync(rtDir, { recursive: true, force: true })
    }
  }
  const nmKey = env.NM_KEY ?? ''
  if (nmKey) {
    spawnSync(
      process.execPath,
      [
        path.join(root, '.vowen/scripts/cache/save.mts'),
        '--key',
        nmKey,
        '--path',
        'node_modules',
      ],
      { cwd: root, env, stdio: 'inherit' },
    )
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Composite action helper for .github/actions/setup-project: restore parallel caches, cache pinned Node/pnpm, and install frozen dependencies.',
  help: 'Usage: node scripts/ci/setup-project.mts <restore-caches|install-node-cache|install-deps> [--dry-run] [--json]',
  category: 'setup',
  tags: ['ci', 'setup-project', 'cache', 'node', 'pnpm'],
  json: 'native',
  mutates: true,
}

async function main(): Promise<number> {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = args.includes('--dry-run')
  const json = args.includes('--json')
  const sub = args.find(arg => !arg.startsWith('-')) ?? 'restore-caches'
  if (dryRun) {
    const payload = { ok: true, dryRun: true, subcommand: sub }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run setup-project subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'restore-caches') {
    await runRestoreCaches()
    return 0
  }
  if (sub === 'install-node-cache') {
    runInstallNodeCache()
    return 0
  }
  if (sub === 'install-deps') {
    runInstallDeps()
    return 0
  }
  throw new Error(
    `Unknown setup-project subcommand "${sub}". Expected restore-caches, install-node-cache, or install-deps.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
