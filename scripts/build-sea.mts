/**
 * @file Build a standalone Node.js Single Executable Application (SEA) binary
 *   for the `aiah` CLI named `aiah-<os>-<arch>` compatible with Vowen's
 *   Homebrew formula channel (`publish-brew.yml`).
 */

import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import { builtinModules } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { rolldown } from 'rolldown'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export type SeaOs = 'macos' | 'linux'
export type SeaArch = 'arm64' | 'x86_64'

export interface SeaTarget {
  readonly os: SeaOs
  readonly arch: SeaArch
  readonly platformKey:
    | 'macos-arm'
    | 'macos-intel'
    | 'linux-arm'
    | 'linux-intel'
  readonly assetName: string
}

export interface BuildSeaOptions {
  readonly name?: string | undefined
  readonly outDir?: string | undefined
  readonly platform?: NodeJS.Platform | undefined
  readonly arch?: string | undefined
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
    platformKey: `${seaOs}-${archKey}` as SeaTarget['platformKey'],
    assetName: `${name}-${seaOs}-${seaArch}`,
  }
}

export function sha256File(filePath: string): string {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

async function bundleSeaEntry(root: string, outFile: string): Promise<void> {
  const virtualEntryId = path.join(root, 'src', '__aiah_sea_entry__.mts')
  const virtualSource = [
    "import { getDefaultLogger } from '@socketsecurity/lib/logger/default'",
    "import { runCli } from './cli/run.mts'",
    '',
    'const logger = getDefaultLogger()',
    'runCli(process.argv.slice(2))',
    '  .then(code => {',
    '    process.exit(code)',
    '  })',
    '  .catch((error: unknown) => {',
    '    logger.fail(error)',
    '    process.exit(1)',
    '  })',
    '',
  ].join('\n')

  const bundle = await rolldown({
    cwd: root,
    input: virtualEntryId,
    platform: 'node',
    treeshake: true,
    plugins: [
      {
        name: 'aiah-sea-virtual-entry',
        resolveId(source) {
          if (source === virtualEntryId) {
            return virtualEntryId
          }
          return undefined
        },
        load(id) {
          if (id === virtualEntryId) {
            return virtualSource
          }
          return undefined
        },
      },
    ],
  })
  try {
    const written = await bundle.write({
      codeSplitting: false,
      file: outFile,
      format: 'cjs',
      minify: false,
      sourcemap: false,
    })
    const builtins = new Set([
      ...builtinModules,
      ...builtinModules.map(mod => `node:${mod}`),
    ])
    const unresolved: string[] = []
    for (const outputItem of written.output) {
      if (outputItem.type !== 'chunk') {
        continue
      }
      for (const specifier of [
        ...outputItem.imports,
        ...outputItem.dynamicImports,
      ]) {
        if (!builtins.has(specifier)) {
          unresolved.push(specifier)
        }
      }
    }
    if (unresolved.length > 0) {
      throw new Error(
        `SEA bundle contains non-builtin external imports that cannot resolve in a standalone binary: ${unresolved.join(', ')}`,
      )
    }
  } finally {
    await bundle.close()
  }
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
  const tempDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-sea-'))
  try {
    const bundlePath = path.join(tempDir, `${name}-sea.cjs`)
    await bundleSeaEntry(root, bundlePath)

    const seaConfigPath = path.join(tempDir, 'sea-config.json')
    writeFileSync(
      seaConfigPath,
      JSON.stringify(
        {
          main: bundlePath,
          output: outputPath,
          disableExperimentalSEAWarning: true,
          useSnapshot: false,
          useCodeCache: false,
        },
        null,
        2,
      ),
      'utf8',
    )

    execFileSync(process.execPath, ['--build-sea', seaConfigPath], {
      cwd: root,
      stdio: 'pipe',
    })
    chmodSync(outputPath, 0o755)

    if ((options.platform ?? process.platform) === 'darwin') {
      execFileSync('codesign', ['--sign', '-', '--force', outputPath], {
        cwd: root,
        stdio: 'pipe',
      })
    }

    let verified = false
    if (options.verify !== false) {
      const helpOut = execFileSync(outputPath, ['--help'], {
        cwd: tempDir,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
      })
      if (!helpOut.includes('Usage:') && !helpOut.includes('aiah')) {
        throw new Error(
          `Built SEA binary "${outputPath}" did not emit expected --help usage output.`,
        )
      }
      verified = true
    }

    if (!existsSync(outputPath)) {
      throw new Error(`Expected SEA output was not created: ${outputPath}`)
    }
    const bytes = statSync(outputPath).size
    const sha256 = sha256File(outputPath)
    return {
      ok: true,
      dryRun: false,
      name,
      target,
      outputPath,
      bytes,
      sha256,
      verified,
    }
  } finally {
    rmSync(tempDir, { recursive: true, force: true })
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Build a standalone Node.js SEA executable (aiah-<os>-<arch>) for GitHub Releases and Homebrew.',
  help: [
    'Usage: pnpm run build:sea [--out-dir <dir>] [--name <bin>] [--no-verify] [--dry-run] [--json]',
    '',
    'Options:',
    '  --out-dir <dir>  Output directory for built binary (default: dist/sea)',
    '  --name <bin>     Binary/formula name prefix (default: aiah)',
    '  --no-verify      Skip executing `<binary> --help` smoke check',
    '  --dry-run        Print planned target and output path without building',
    '  --json           Emit machine-readable JSON output',
  ].join('\n'),
  category: 'build',
  tags: ['build', 'sea', 'binary', 'homebrew', 'release', 'executable'],
  examples: [
    'pnpm run build:sea --dry-run --json',
    'pnpm run build:sea --json',
  ],
  npmScript: 'build:sea',
  json: 'native',
  mutates: true,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      'out-dir': { type: 'string' },
      name: { type: 'string' },
      'no-verify': { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
  })
  const result = await buildSeaBinary({
    outDir: values['out-dir'],
    name: values.name,
    verify: !values['no-verify'],
    dryRun: values['dry-run'],
  })
  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return result.ok ? 0 : 1
  }
  if (result.dryRun) {
    process.stdout.write(
      `Dry-run SEA plan: ${result.target.assetName} (${result.target.platformKey}) -> ${result.outputPath}\n`,
    )
    return 0
  }
  process.stdout.write(
    `Built ${result.outputPath} (${result.bytes} bytes, sha256=${result.sha256}, verified=${result.verified})\n`,
  )
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
