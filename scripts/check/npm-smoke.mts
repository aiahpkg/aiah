import { execFileSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { extractTarGz } from '@socketsecurity/lib-stable/archives/tar'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export type NpmSmokeSource = 'tarball' | 'registry'

export interface NpmSmokeStepResult {
  readonly name: string
  readonly ok: boolean
  readonly detail: string
}

export interface NpmSmokeReport {
  readonly ok: boolean
  readonly source: NpmSmokeSource
  readonly version: string
  readonly durationMs: number
  readonly steps: readonly NpmSmokeStepResult[]
}

export interface NpmSmokeOptions {
  readonly root?: string | undefined
  readonly source?: NpmSmokeSource | undefined
  readonly version?: string | undefined
  readonly keepTemp?: boolean | undefined
}

const SMOKE_PACKAGES = [
  { name: '@aiah/core', relDir: '.' },
  { name: '@aiah/node', relDir: 'packages/node' },
  { name: '@aiah/browser', relDir: 'packages/browser' },
] as const

function runCmd(command: string, args: readonly string[], cwd: string): string {
  return execFileSync(command, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, pnpm_config_verify_deps_before_run: 'false' },
    timeout: 120_000,
  })
}

async function installFromTarballs(
  root: string,
  consumerDir: string,
): Promise<void> {
  const packDir = path.join(consumerDir, '.packs')
  mkdirSync(packDir, { recursive: true })
  const coreManifest = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { dependencies?: Record<string, string> }

  for (const pkg of SMOKE_PACKAGES) {
    const pkgDir = path.resolve(root, pkg.relDir)
    const before = new Set(readdirSync(packDir))
    runCmd(
      'npm',
      ['pack', '--force', '--ignore-scripts', '--pack-destination', packDir],
      pkgDir,
    )
    const created = readdirSync(packDir).find(
      name => name.endsWith('.tgz') && !before.has(name),
    )
    if (!created) {
      throw new Error(`npm pack did not produce a tarball for ${pkg.name}.`)
    }
    const dest = path.join(consumerDir, 'node_modules', pkg.name)
    mkdirSync(dest, { recursive: true })
    await extractTarGz(path.join(packDir, created), dest, { strip: 1 })
  }

  // Link runtime dependencies (not @types/node!) so ESM imports resolve cleanly
  // while keeping zero @types/node in the isolated consumer.
  for (const dep of Object.keys(coreManifest.dependencies ?? {})) {
    const srcDep = path.join(root, 'node_modules', dep)
    if (!existsSync(srcDep)) {
      continue
    }
    const destDep = path.join(consumerDir, 'node_modules', dep)
    mkdirSync(path.dirname(destDep), { recursive: true })
    symlinkSync(realpathSync(srcDep), destDep, 'dir')
  }
}

function installFromRegistry(consumerDir: string, version: string): void {
  writeFileSync(
    path.join(consumerDir, 'package.json'),
    JSON.stringify({ name: 'aiah-npm-smoke', private: true, type: 'module' }),
    'utf8',
  )
  const specs = SMOKE_PACKAGES.map(pkg => `${pkg.name}@${version}`)
  runCmd(
    'npm',
    ['install', '--ignore-scripts', '--no-audit', ...specs],
    consumerDir,
  )
}

function verifyEsmImports(consumerDir: string): NpmSmokeStepResult {
  const script = [
    "import * as core from '@aiah/core'",
    "import * as nodePkg from '@aiah/node'",
    "import * as browserPkg from '@aiah/browser'",
    "if (typeof core !== 'object' || Object.keys(core).length === 0) throw new Error('@aiah/core exported nothing')",
    "if (typeof nodePkg !== 'object' || Object.keys(nodePkg).length === 0) throw new Error('@aiah/node exported nothing')",
    "if (typeof browserPkg !== 'object' || Object.keys(browserPkg).length === 0) throw new Error('@aiah/browser exported nothing')",
    'console.log(JSON.stringify({ core: Object.keys(core).length, node: Object.keys(nodePkg).length, browser: Object.keys(browserPkg).length }))',
  ].join('\n')
  const probePath = path.join(consumerDir, 'esm-smoke.mjs')
  writeFileSync(probePath, `${script}\n`, 'utf8')
  const stdout = runCmd(process.execPath, [probePath], consumerDir).trim()
  return {
    name: 'esm-imports',
    ok: true,
    detail: `Imported @aiah/{core,node,browser} cleanly (${stdout}).`,
  }
}

function verifyCliHelp(consumerDir: string): NpmSmokeStepResult {
  const coreCli = path.join(
    consumerDir,
    'node_modules',
    '@aiah',
    'core',
    'dist',
    'cli.js',
  )
  if (!existsSync(coreCli)) {
    throw new Error(`Missing CLI entrypoint in packed @aiah/core: ${coreCli}`)
  }
  const output = runCmd(process.execPath, [coreCli, '--help'], consumerDir)
  if (!output.trim()) {
    throw new Error('aiah --help produced empty output.')
  }
  return {
    name: 'cli-help',
    ok: true,
    detail: `aiah --help exited 0 (${output.trim().split('\n')[0]}).`,
  }
}

function verifyBrowserZeroNodeTypes(
  root: string,
  consumerDir: string,
): NpmSmokeStepResult {
  // Explicitly verify @types/node is NOT installed in the browser check consumer.
  const typesNodePath = path.join(consumerDir, 'node_modules', '@types', 'node')
  if (existsSync(typesNodePath)) {
    rmSync(typesNodePath, { recursive: true, force: true })
  }
  const probeTs = path.join(consumerDir, 'browser-types-smoke.mts')
  const tsconfigPath = path.join(consumerDir, 'tsconfig.browser-smoke.json')
  writeFileSync(
    probeTs,
    [
      "import type * as BrowserApi from '@aiah/browser'",
      "import * as BrowserRuntime from '@aiah/browser'",
      'export type SmokeCheck = typeof BrowserRuntime',
      'export type SmokeNamespace = typeof BrowserApi',
      '',
    ].join('\n'),
    'utf8',
  )
  writeFileSync(
    tsconfigPath,
    JSON.stringify(
      {
        compilerOptions: {
          strict: true,
          noEmit: true,
          target: 'ES2024',
          module: 'ESNext',
          moduleResolution: 'bundler',
          lib: ['ES2024', 'DOM'],
          types: [],
          skipLibCheck: false,
        },
        files: [probeTs],
      },
      null,
      2,
    ),
    'utf8',
  )
  const tscBin = path.join(root, 'node_modules', 'typescript', 'bin', 'tsc')
  if (!existsSync(tscBin)) {
    throw new Error(`TypeScript compiler not found at ${tscBin}`)
  }
  runCmd(
    process.execPath,
    [tscBin, '--project', tsconfigPath, '--noEmit'],
    consumerDir,
  )
  return {
    name: 'browser-zero-node-types',
    ok: true,
    detail:
      '@aiah/browser .d.mts compiled cleanly with types=[] and zero @types/node.',
  }
}

export async function runNpmSmoke(
  options: NpmSmokeOptions = {},
): Promise<NpmSmokeReport> {
  const startedAt = performance.now()
  const root = options.root ?? REPO_ROOT
  const source: NpmSmokeSource = options.source ?? 'tarball'
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = options.version ?? rootPkg.version ?? '0.0.0'
  const tempDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-npm-smoke-'))
  const steps: NpmSmokeStepResult[] = []

  try {
    if (source === 'tarball') {
      await installFromTarballs(root, tempDir)
      steps.push({
        name: 'install',
        ok: true,
        detail: `Packed and extracted @aiah/{core,node,browser} tarballs into ${tempDir}.`,
      })
    } else {
      installFromRegistry(tempDir, version)
      steps.push({
        name: 'install',
        ok: true,
        detail: `Installed @aiah/{core,node,browser}@${version} from npm registry.`,
      })
    }

    for (const check of [
      () => verifyEsmImports(tempDir),
      () => verifyCliHelp(tempDir),
      () => verifyBrowserZeroNodeTypes(root, tempDir),
    ]) {
      try {
        steps.push(check())
      } catch (error) {
        steps.push({
          name: 'smoke-step',
          ok: false,
          detail: error instanceof Error ? error.message : String(error),
        })
      }
    }
  } catch (error) {
    steps.push({
      name: 'install',
      ok: false,
      detail: error instanceof Error ? error.message : String(error),
    })
  } finally {
    if (!options.keepTemp) {
      rmSync(tempDir, { recursive: true, force: true })
    }
  }

  return {
    ok: steps.length > 0 && steps.every(step => step.ok),
    source,
    version,
    durationMs: Math.round(performance.now() - startedAt),
    steps,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Install @aiah/{core,node,browser} into an isolated temp consumer and verify ESM imports, aiah --help, and zero-@types/node browser .d.mts compilation.',
  help: [
    'Usage: pnpm run check:npm-smoke [--source tarball|registry] [--version <ver>] [--keep-temp] [--json]',
    '',
    'Options:',
    '  --source <mode>  Install from local tarballs (default) or live npm registry',
    '  --version <ver>  Package version when using --source registry (defaults to package.json)',
    '  --keep-temp      Preserve temporary consumer directory after run',
    '  --json           Emit machine-readable JSON report',
  ].join('\n'),
  category: 'check',
  tags: ['check', 'npm', 'smoke', 'tarball', 'browser', 'types', 'cli'],
  examples: [
    'pnpm run check:npm-smoke',
    'pnpm run check:npm-smoke --json',
    'pnpm run check:npm-smoke --source registry --version 0.2.2',
  ],
  npmScript: 'check:npm-smoke',
  json: 'native',
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      source: { type: 'string', default: 'tarball' },
      version: { type: 'string' },
      'keep-temp': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  if (values.source !== 'tarball' && values.source !== 'registry') {
    throw new Error(
      `Invalid --source "${values.source}" (expected "tarball" or "registry").`,
    )
  }

  const report = await runNpmSmoke({
    root: REPO_ROOT,
    source: values.source,
    version: values.version,
    keepTemp: values['keep-temp'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  for (const step of report.steps) {
    process.stdout.write(
      `${step.ok ? '✓' : '✗'} [${step.name}] ${step.detail}\n`,
    )
  }
  process.stdout.write(
    `\nnpm smoke check ${report.ok ? 'passed' : 'failed'} (${report.source}, v${report.version}, ${report.durationMs}ms).\n`,
  )
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
