/**
 * @file Build a standalone native binary for the `aiah` CLI named
 *   `aiah-<os>-<arch>` using Perry (`v0.5.1665`) for Vowen's Homebrew formula
 *   channel (`publish-brew.yml`).
 */

import { execFileSync } from 'node:child_process'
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

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Build a standalone native binary (aiah-<os>-<arch>) via Perry v0.5.1665 for GitHub Releases and Homebrew.',
  help: [
    'Usage: node scripts/build-sea.mts [--out-dir <dir>] [--name <bin>] [--perry <path>] [--no-verify] [--dry-run] [--json]',
    '',
    'Options:',
    '  --out-dir <dir>  Output directory (default: dist/sea)',
    '  --name <bin>     Binary base name (default: aiah)',
    '  --perry <path>   Explicit path to Perry compiler binary (default: PERRY_BIN or .cache/perry)',
    '  --no-verify      Skip running `<binary> --help` smoke check',
    '  --dry-run        Print planned target and output path without building',
    '  --json           Emit machine-readable JSON output',
  ].join('\n'),
  category: 'release',
  tags: ['perry', 'sea', 'binary', 'homebrew', 'release', 'build'],
  examples: [
    'pnpm run build:sea -- --dry-run --json',
    'node scripts/build-sea.mts --out-dir dist/sea --json',
  ],
  json: 'native',
  mutates: true,
}

async function main(): Promise<void> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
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
  const result = await buildSeaBinary({
    outDir: values['out-dir'],
    name: values.name,
    perry: values.perry,
    verify: !values['no-verify'],
    dryRun: values['dry-run'],
  })
  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return
  }
  if (result.dryRun) {
    process.stdout.write(
      `Dry-run: would build ${result.target.assetName} at ${result.outputPath}\n`,
    )
    return
  }
  process.stdout.write(
    `Built ${result.target.assetName} (${String(result.bytes)} bytes, sha256=${result.sha256 ?? ''}) -> ${result.outputPath}\n`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
