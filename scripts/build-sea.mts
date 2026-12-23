/**
 * @file Build a standalone native binary for the `aiah` CLI named
 *   `aiah-<os>-<arch>` using Perry (`v0.5.1665`) for Pulk's Homebrew formula
 *   channel (`publish-brew.yml`).
 */

import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export const PERRY_VERSION = 'v0.5.1665'
export const MAX_SEA_BINARY_BYTES = 35 * 1024 * 1024

export interface SeaSmokeCheck {
  readonly id:
    | 'exists'
    | 'size'
    | 'help'
    | 'backends'
    | 'invalid-command'
    | 'spaced-flags'
    | 'serve-health'
  readonly ok: boolean
  readonly detail: string
}

export interface SeaSmokeOptions {
  readonly binaryPath?: string | undefined
  readonly name?: string | undefined
  readonly outDir?: string | undefined
  readonly platform?: NodeJS.Platform | undefined
  readonly arch?: string | undefined
  readonly maxBytes?: number | undefined
  readonly dryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface SeaSmokeReport {
  readonly ok: boolean
  readonly verdict: 'pass' | 'fail' | 'dry-run'
  readonly dryRun: boolean
  readonly binaryPath: string
  readonly bytes?: number | undefined
  readonly maxBytes: number
  readonly checks: readonly SeaSmokeCheck[]
  readonly errors: readonly string[]
}

export interface SeaSmokeDeps {
  readonly execBin?:
    | ((
        binPath: string,
        args: readonly string[],
      ) => { exitCode: number; stdout: string; stderr: string })
    | undefined
  readonly checkServe?:
    | ((binPath: string) => { ok: boolean; detail: string })
    | undefined
  readonly fileExists?: ((filePath: string) => boolean) | undefined
  readonly fileSize?: ((filePath: string) => number) | undefined
}

export type SeaOs = 'macos' | 'linux'
export type SeaArch = 'arm64' | 'x86_64'
export type SeaPlatformKey =
  | 'macos-arm'
  | 'macos-intel'
  | 'linux-arm'
  | 'linux-intel'

export const PERRY_RELEASE_ASSETS: Readonly<
  Record<SeaPlatformKey, { readonly archive: string; readonly sha256: string }>
> = {
  'macos-arm': {
    archive: 'perry-macos-aarch64.tar.gz',
    sha256: '08d6ee4f314cd89805e3d445068b4c6a30c7120fb8c289a3eee872cbacc21037',
  },
  'macos-intel': {
    archive: 'perry-macos-x86_64.tar.gz',
    sha256: '69a4bd0099769a704158a6a5700b34756a871c5722ea9c0225d845a06283e4e6',
  },
  'linux-arm': {
    archive: 'perry-linux-aarch64.tar.gz',
    sha256: '6c611afcd05409112a29e347d526af9ec86dfcc4cb93d2a2d63643a03bd2442d',
  },
  'linux-intel': {
    archive: 'perry-linux-x86_64.tar.gz',
    sha256: 'df721129f7ebe3b022923af0761f97a39e63321fd8eee425169f9008df02202f',
  },
}

export interface SeaTarget {
  readonly os: SeaOs
  readonly arch: SeaArch
  readonly platformKey: SeaPlatformKey
  readonly assetName: string
}

export interface BuildSeaOptions {
  readonly name?: string | undefined
  readonly outDir?: string | undefined
  readonly platform?: NodeJS.Platform | undefined
  readonly arch?: string | undefined
  readonly perry?: string | undefined
  readonly verify?: boolean | undefined
  readonly dryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface BuildSeaResult {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly name: string
  readonly target: SeaTarget
  readonly outputPath: string
  readonly bytes?: number | undefined
  readonly sha256?: string | undefined
  readonly verified?: boolean | undefined
}

export function resolveSeaTarget(
  name = 'aiah',
  platform: NodeJS.Platform = process.platform,
  arch: string = process.arch,
): SeaTarget {
  const seaOs: SeaOs | undefined =
    platform === 'darwin' ? 'macos' : platform === 'linux' ? 'linux' : undefined
  const seaArch: SeaArch | undefined =
    arch === 'arm64' ? 'arm64' : arch === 'x64' ? 'x86_64' : undefined
  if (!seaOs || !seaArch) {
    throw new Error(
      `Unsupported Node SEA Homebrew target: platform=${platform}, arch=${arch} (supported: darwin/linux + arm64/x64).`,
    )
  }
  const archKey = seaArch === 'arm64' ? 'arm' : 'intel'
  return {
    os: seaOs,
    arch: seaArch,
    platformKey: `${seaOs}-${archKey}` as SeaPlatformKey,
    assetName: `${name}-${seaOs}-${seaArch}`,
  }
}

export function sha256File(filePath: string): string {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

async function ensurePerryBinary(
  target: SeaTarget,
  root: string,
  perryOverride?: string | undefined,
): Promise<string> {
  const explicit = perryOverride ?? process.env['PERRY_BIN']
  if (explicit) {
    if (!existsSync(explicit)) {
      throw new Error(`Configured Perry binary does not exist: ${explicit}`)
    }
    return explicit
  }
  const cacheDir = path.join(root, '.cache', 'perry', PERRY_VERSION)
  const cachedBin = path.join(cacheDir, 'perry')
  if (existsSync(cachedBin)) {
    return cachedBin
  }
  const asset = PERRY_RELEASE_ASSETS[target.platformKey]
  const url = `https://github.com/PerryTS/perry/releases/download/${PERRY_VERSION}/${asset.archive}`
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(
      `Failed to download Perry ${PERRY_VERSION} from ${url}: HTTP ${String(response.status)}`,
    )
  }
  const archiveBytes = Buffer.from(await response.arrayBuffer())
  const actualSha = createHash('sha256').update(archiveBytes).digest('hex')
  if (actualSha !== asset.sha256) {
    throw new Error(
      `Perry archive SHA-256 mismatch for ${asset.archive}: expected ${asset.sha256}, got ${actualSha}`,
    )
  }
  mkdirSync(cacheDir, { recursive: true })
  const archivePath = path.join(cacheDir, asset.archive)
  writeFileSync(archivePath, archiveBytes)
  try {
    execFileSync('tar', ['-xzf', archivePath, '-C', cacheDir], {
      stdio: 'pipe',
    })
  } finally {
    rmSync(archivePath, { force: true })
  }
  if (!existsSync(cachedBin)) {
    throw new Error(
      `Extracted Perry archive ${asset.archive} did not contain ${cachedBin}`,
    )
  }
  chmodSync(cachedBin, 0o755)
  return cachedBin
}

export async function buildSeaBinary(
  options: BuildSeaOptions = {},
): Promise<BuildSeaResult> {
  const root = options.root ?? REPO_ROOT
  const name = options.name ?? 'aiah'
  const target = resolveSeaTarget(name, options.platform, options.arch)
  const outDir = path.resolve(root, options.outDir ?? 'dist/sea')
  const outputPath = path.join(outDir, target.assetName)

  if (options.dryRun) {
    return {
      ok: true,
      dryRun: true,
      name,
      target,
      outputPath,
    }
  }

  mkdirSync(outDir, { recursive: true })
  const perryBin = await ensurePerryBinary(target, root, options.perry)
  const entryPath = path.join(root, 'src', 'cli.mts')
  execFileSync(
    perryBin,
    [
      'compile',
      entryPath,
      '--march',
      'generic',
      '--function-source',
      'header',
      '--source-root',
      root,
      '--strict-eval',
      '-o',
      outputPath,
    ],
    {
      cwd: root,
      env: { ...process.env, DO_NOT_TRACK: '1' },
      input: 'n\n',
      stdio: ['pipe', 'pipe', 'pipe'],
    },
  )
  chmodSync(outputPath, 0o755)

  if ((options.platform ?? process.platform) === 'darwin') {
    execFileSync('strip', ['-x', outputPath], { cwd: root, stdio: 'pipe' })
    execFileSync('codesign', ['--sign', '-', '--force', outputPath], {
      cwd: root,
      stdio: 'pipe',
    })
  } else {
    try {
      execFileSync('strip', ['--strip-all', outputPath], {
        cwd: root,
        stdio: 'pipe',
      })
    } catch {
      // Non-fatal when strip is unavailable.
    }
  }

  let verified = false
  if (options.verify !== false) {
    const helpOut = execFileSync(outputPath, ['--help'], {
      cwd: os.tmpdir(),
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    if (!helpOut.includes('Usage:') && !helpOut.includes('aiah')) {
      throw new Error(
        `Built binary "${outputPath}" did not emit expected --help usage output.`,
      )
    }
    verified = true
  }

  if (!existsSync(outputPath)) {
    throw new Error(`Expected standalone binary at ${outputPath}, not found.`)
  }

  return {
    ok: true,
    dryRun: false,
    name,
    target,
    outputPath,
    bytes: statSync(outputPath).size,
    sha256: sha256File(outputPath),
    verified,
  }
}

function defaultExecSmokeBin(
  binPath: string,
  args: readonly string[],
): { exitCode: number; stdout: string; stderr: string } {
  const res = spawnSync(binPath, [...args], {
    cwd: os.tmpdir(),
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 15_000,
  })
  if (res.error) {
    return { exitCode: 1, stdout: '', stderr: res.error.message }
  }
  return {
    exitCode: res.status ?? 1,
    stdout: res.stdout ?? '',
    stderr: res.stderr ?? '',
  }
}

const SERVE_SMOKE_PROBE = `
import { spawn } from 'node:child_process'
const binPath = process.argv[1]
const child = spawn(binPath, ['serve', '--backend', 'simulator', '--port', '0'], {
  cwd: process.cwd(),
  stdio: ['ignore', 'pipe', 'pipe'],
})
try {
  let stderr = ''
  const baseUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('serve startup timed out: ' + stderr.trim())), 10000)
    child.stderr.on('data', chunk => {
      stderr += chunk.toString('utf8')
      const match = /ANTHROPIC_BASE_URL=(http:\\/\\/\\S+)/.exec(stderr)
      if (match) {
        clearTimeout(timer)
        resolve(match[1])
      }
    })
    child.on('error', error => {
      clearTimeout(timer)
      reject(error)
    })
    child.on('exit', code => {
      clearTimeout(timer)
      reject(new Error('serve exited before binding (code ' + String(code) + '): ' + stderr.trim()))
    })
  })
  const healthRes = await fetch(baseUrl + '/health')
  const healthBody = await healthRes.json()
  if (healthRes.status !== 200 || healthBody?.status !== 'ok') {
    throw new Error('GET /health returned ' + String(healthRes.status) + ': ' + JSON.stringify(healthBody))
  }
  const chatRes = await fetch(baseUrl + '/v1/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: 'Bearer smoke' },
    body: JSON.stringify({ model: 'simulator', messages: [{ role: 'user', content: 'ping' }] }),
  })
  if (chatRes.status !== 200) {
    throw new Error('POST /v1/chat/completions returned ' + String(chatRes.status) + ': ' + (await chatRes.text()).slice(0, 200))
  }
  const msgRes = await fetch(baseUrl + '/v1/messages', {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-api-key': 'smoke', 'anthropic-version': '2023-06-01' },
    body: JSON.stringify({ model: 'simulator', max_tokens: 64, stream: true, messages: [{ role: 'user', content: 'ping' }] }),
  })
  const msgBody = await msgRes.text()
  if (msgRes.status !== 200 || !msgBody.includes('event: message_start')) {
    throw new Error('POST /v1/messages stream returned ' + String(msgRes.status) + ': ' + msgBody.slice(0, 200))
  }
  const exitCode = await new Promise(resolve => {
    const killTimer = setTimeout(() => {
      child.kill('SIGKILL')
      resolve(-1)
    }, 5000)
    child.on('exit', code => {
      clearTimeout(killTimer)
      resolve(code ?? 0)
    })
    child.kill('SIGTERM')
  })
  if (exitCode !== 0) {
    throw new Error('serve exited with ' + String(exitCode) + ' after SIGTERM')
  }
  process.stdout.write(JSON.stringify({ ok: true, detail: 'Live serve bound ' + baseUrl + ', passed /health, /v1/chat/completions, and streaming /v1/messages, and exited 0 on SIGTERM.' }))
} catch (error) {
  child.kill('SIGKILL')
  process.stdout.write(JSON.stringify({ ok: false, detail: error instanceof Error ? error.message : String(error) }))
  process.exitCode = 1
}
`

function defaultCheckServeBin(binPath: string): {
  ok: boolean
  detail: string
} {
  const res = spawnSync(
    process.execPath,
    ['--input-type=module', '-e', SERVE_SMOKE_PROBE, binPath],
    {
      cwd: os.tmpdir(),
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 20_000,
    },
  )
  const raw = (res.stdout ?? '').trim()
  if (raw) {
    try {
      const parsed = JSON.parse(raw) as { ok?: unknown; detail?: unknown }
      if (typeof parsed.ok === 'boolean' && typeof parsed.detail === 'string') {
        return { ok: parsed.ok, detail: parsed.detail }
      }
    } catch {
      // Fall through to generic failure detail below.
    }
  }
  const detail =
    res.error?.message ||
    (res.stderr ?? '').trim() ||
    `Live serve probe failed (exit ${String(res.status ?? 1)}).`
  return { ok: false, detail }
}

function checkSpacedFlags(
  binaryPath: string,
  execBin: NonNullable<SeaSmokeDeps['execBin']>,
): SeaSmokeCheck {
  const portRes = execBin(binaryPath, ['serve', '--port', '99999'])
  const portOk =
    portRes.exitCode === 2 && portRes.stderr.includes('--port 99999')
  const backendRes = execBin(binaryPath, [
    'triage',
    '--backend',
    '__invalid_sea_backend__',
  ])
  const backendOk =
    backendRes.exitCode === 2 &&
    backendRes.stderr.includes('--backend __invalid_sea_backend__')
  const ok = portOk && backendOk
  return {
    id: 'spaced-flags',
    ok,
    detail: ok
      ? 'Space-separated value flags (`--port <n>`, `--backend <name>`) parsed their next-token values.'
      : `Space-separated value flag check failed (port exit=${portRes.exitCode}, backend exit=${backendRes.exitCode}).`,
  }
}

function runSeaSmokeChecks(
  binaryPath: string,
  maxBytes: number,
  bytes: number,
  execBin: NonNullable<SeaSmokeDeps['execBin']>,
  checkServe: NonNullable<SeaSmokeDeps['checkServe']>,
): SeaSmokeCheck[] {
  const sizeOk = bytes > 0 && bytes < maxBytes
  const sizeDetail =
    bytes <= 0
      ? `Binary at ${binaryPath} is empty (0 bytes).`
      : sizeOk
        ? `Binary size ${bytes} bytes is within < ${maxBytes} bytes (${Math.round(maxBytes / (1024 * 1024))} MiB) budget.`
        : `Binary size ${bytes} bytes exceeds ${maxBytes} bytes (${Math.round(maxBytes / (1024 * 1024))} MiB) budget.`
  const checks: SeaSmokeCheck[] = [
    { id: 'exists', ok: true, detail: `Binary exists at ${binaryPath}.` },
    {
      id: 'size',
      ok: sizeOk,
      detail: sizeDetail,
    },
  ]

  const helpRes = execBin(binaryPath, ['--help'])
  const helpOk =
    helpRes.exitCode === 0 &&
    (helpRes.stdout.includes('Usage:') || helpRes.stdout.includes('aiah'))
  checks.push({
    id: 'help',
    ok: helpOk,
    detail: helpOk
      ? '`--help` exited 0 with expected usage output.'
      : `\`--help\` failed (exit ${helpRes.exitCode}).`,
  })

  const backendsRes = execBin(binaryPath, ['backends'])
  let backendsOk = false
  if (backendsRes.exitCode === 0) {
    try {
      const parsed = JSON.parse(backendsRes.stdout.trim()) as {
        backends?: unknown
      }
      backendsOk = Array.isArray(parsed.backends)
    } catch {
      backendsOk = false
    }
  }
  checks.push({
    id: 'backends',
    ok: backendsOk,
    detail: backendsOk
      ? '`backends` exited 0 with valid JSON backend list.'
      : `\`backends\` failed (exit ${backendsRes.exitCode}).`,
  })

  const invalidRes = execBin(binaryPath, ['__invalid_sea_smoke_cmd__'])
  const invalidOk = invalidRes.exitCode === 2
  checks.push({
    id: 'invalid-command',
    ok: invalidOk,
    detail: invalidOk
      ? 'Invalid command exited with usage error code 2.'
      : `Invalid command exited with ${invalidRes.exitCode} (expected 2).`,
  })

  checks.push(checkSpacedFlags(binaryPath, execBin))

  const serveRes = checkServe(binaryPath)
  checks.push({
    id: 'serve-health',
    ok: serveRes.ok,
    detail: serveRes.detail,
  })

  return checks
}

function resolveSmokeBinaryPath(options: SeaSmokeOptions): string {
  const root = options.root ?? REPO_ROOT
  if (options.binaryPath) {
    return path.resolve(root, options.binaryPath)
  }
  const name = options.name ?? 'aiah'
  return path.join(
    path.resolve(root, options.outDir ?? 'dist/sea'),
    resolveSeaTarget(name, options.platform, options.arch).assetName,
  )
}

export function smokeTestSeaBinary(
  options: SeaSmokeOptions = {},
  deps: SeaSmokeDeps = {},
): SeaSmokeReport {
  const maxBytes = options.maxBytes ?? MAX_SEA_BINARY_BYTES
  if (!Number.isInteger(maxBytes) || maxBytes <= 0) {
    throw new Error(
      `Invalid --max-bytes budget "${String(maxBytes)}": expected a positive integer.`,
    )
  }
  const binaryPath = resolveSmokeBinaryPath(options)

  if (options.dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      binaryPath,
      maxBytes,
      checks: [],
      errors: [],
    }
  }

  const fileExists = deps.fileExists ?? existsSync
  const fileSize = deps.fileSize ?? (p => statSync(p).size)
  const execBin = deps.execBin ?? defaultExecSmokeBin
  const checkServe = deps.checkServe ?? defaultCheckServeBin

  if (!fileExists(binaryPath)) {
    const detail = `Standalone SEA binary not found at ${binaryPath}; build it first with \`pnpm run build:sea\`.`
    return {
      ok: false,
      verdict: 'fail',
      dryRun: false,
      binaryPath,
      maxBytes,
      checks: [{ id: 'exists', ok: false, detail }],
      errors: [detail],
    }
  }

  const bytes = fileSize(binaryPath)
  const checks = runSeaSmokeChecks(
    binaryPath,
    maxBytes,
    bytes,
    execBin,
    checkServe,
  )
  const errors = checks.filter(c => !c.ok).map(c => `[${c.id}] ${c.detail}`)
  return {
    ok: errors.length === 0,
    verdict: errors.length === 0 ? 'pass' : 'fail',
    dryRun: false,
    binaryPath,
    bytes,
    maxBytes,
    checks,
    errors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Build or smoke-test a standalone native binary (aiah-<os>-<arch>) via Perry v0.5.1665 for GitHub Releases and Homebrew.',
  help: [
    'Usage: node scripts/build-sea.mts [--smoke] [--binary <path>] [--max-bytes <n>] [--out-dir <dir>] [--name <bin>] [--perry <path>] [--no-verify] [--dry-run] [--json]',
    '',
    'Options:',
    '  --smoke          Smoke-test an existing binary (size < 35 MiB, exit 0 on --help/backends, exit 2 on invalid cmd)',
    '  --binary <path>  Explicit binary path for --smoke (default: dist/sea/aiah-<os>-<arch>)',
    '  --max-bytes <n>  Maximum binary size budget in bytes for --smoke (default: 36700160 / 35 MiB)',
    '  --out-dir <dir>  Output directory (default: dist/sea)',
    '  --name <bin>     Binary base name (default: aiah)',
    '  --perry <path>   Explicit path to Perry compiler binary (default: PERRY_BIN or .cache/perry)',
    '  --no-verify      Skip running `<binary> --help` smoke check during build',
    '  --dry-run        Print planned target and output path without building or executing',
    '  --json           Emit machine-readable JSON output',
  ].join('\n'),
  category: 'release',
  tags: ['perry', 'sea', 'binary', 'homebrew', 'release', 'build', 'smoke'],
  examples: [
    'pnpm run build:sea -- --dry-run --json',
    'pnpm run sea:smoke -- --json',
    'node scripts/build-sea.mts --out-dir dist/sea --json',
  ],
  json: 'native',
  mutates: true,
}

function parsePositiveByteBudget(raw: string | undefined): number | undefined {
  if (raw === undefined) {
    return undefined
  }
  if (!/^\d+$/.test(raw.trim())) {
    throw new Error(
      `Flag --max-bytes must be a positive integer (got "${raw}").`,
    )
  }
  const n = Number.parseInt(raw.trim(), 10)
  if (!Number.isSafeInteger(n) || n <= 0) {
    throw new Error(
      `Flag --max-bytes must be a positive integer (got "${raw}").`,
    )
  }
  return n
}

async function main(): Promise<number> {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const { values } = parseArgs({
    args,
    options: {
      smoke: { type: 'boolean', default: false },
      binary: { type: 'string' },
      'max-bytes': { type: 'string' },
      'out-dir': { type: 'string' },
      name: { type: 'string' },
      perry: { type: 'string' },
      'no-verify': { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  if (values.smoke) {
    const maxBytes = parsePositiveByteBudget(values['max-bytes'])
    const report = smokeTestSeaBinary({
      binaryPath: values.binary,
      outDir: values['out-dir'],
      name: values.name,
      maxBytes,
      dryRun: values['dry-run'],
    })
    if (values.json) {
      process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
      return report.ok ? 0 : 1
    }
    if (report.dryRun) {
      process.stdout.write(
        `Dry-run: would smoke-test ${report.binaryPath} (maxBytes=${report.maxBytes})\n`,
      )
      return 0
    }
    for (const check of report.checks) {
      process.stdout.write(
        `${check.ok ? '✓' : '✗'} [${check.id}] ${check.detail}\n`,
      )
    }
    return report.ok ? 0 : 1
  }

  const result = await buildSeaBinary({
    outDir: values['out-dir'],
    name: values.name,
    perry: values.perry,
    verify: !values['no-verify'],
    dryRun: values['dry-run'],
  })
  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return 0
  }
  if (result.dryRun) {
    process.stdout.write(
      `Dry-run: would build ${result.target.assetName} at ${result.outputPath}\n`,
    )
    return 0
  }
  process.stdout.write(
    `Built ${result.target.assetName} (${String(result.bytes)} bytes, sha256=${result.sha256 ?? ''}) -> ${result.outputPath}\n`,
  )
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
