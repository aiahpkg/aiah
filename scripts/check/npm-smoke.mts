import { execFileSync } from 'node:child_process'
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

/**
 * EX_UNAVAILABLE (sysexits.h): freshly published package quarantined by
 * VOWEN_PURL_GUARD_URL / registry soak guard (HTTP 403 Forbidden).
 */
export const NPM_SMOKE_QUARANTINED_EXIT_CODE = 69

export type NpmSmokeVerdict = 'passed' | 'failed' | 'dry-run' | 'quarantined'

export interface NpmSmokeStepResult {
  readonly name: string
  readonly ok: boolean
  readonly detail: string
}

export interface NpmSmokeReport {
  readonly ok: boolean
  readonly verdict: NpmSmokeVerdict
  readonly dryRun: boolean
  readonly quarantined: boolean
  readonly source: 'registry'
  readonly version: string
  readonly durationMs: number
  readonly steps: readonly NpmSmokeStepResult[]
}

export interface NpmSmokeOptions {
  readonly root?: string | undefined
  readonly version?: string | undefined
  readonly dryRun?: boolean | undefined
}

export interface NpmSmokeDeps {
  readonly runCmd?:
    | ((command: string, args: readonly string[], cwd: string) => string)
    | undefined
  readonly env?: NodeJS.ProcessEnv | undefined
}

const SMOKE_PACKAGES = ['@aiah/core', '@aiah/node', '@aiah/browser'] as const

const QUARANTINE_ERROR_RE =
  /\be403\b|\b403\b.*forbidden|forbidden.*\b403\b|quarantin|purl[_-]?guard|minimumreleaseage|soak/i

function extractErrorOutput(error: unknown): string {
  const parts: string[] = [
    error instanceof Error ? error.message : String(error),
  ]
  if (error && typeof error === 'object') {
    const rec = error as { stderr?: unknown; stdout?: unknown }
    for (const field of [rec.stderr, rec.stdout]) {
      if (typeof field === 'string' && field.trim()) {
        parts.push(field.trim())
      } else if (Buffer.isBuffer(field) && field.length > 0) {
        parts.push(field.toString('utf8').trim())
      }
    }
  }
  return parts.join('\n')
}

export function isRegistryQuarantineError(
  error: unknown,
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  const text = extractErrorOutput(error)
  if (QUARANTINE_ERROR_RE.test(text)) {
    return true
  }
  return Boolean(env.VOWEN_PURL_GUARD_URL) && /\b403\b/i.test(text)
}

function defaultRunCmd(
  command: string,
  args: readonly string[],
  cwd: string,
): string {
  return execFileSync(command, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 120_000,
  })
}

function installFromRegistry(
  consumerDir: string,
  version: string,
  runCmd: (command: string, args: readonly string[], cwd: string) => string,
): void {
  writeFileSync(
    path.join(consumerDir, 'package.json'),
    JSON.stringify({ name: 'aiah-npm-smoke', private: true, type: 'module' }),
    'utf8',
  )
  const specs = SMOKE_PACKAGES.map(pkg => `${pkg}@${version}`)
  runCmd(
    'npm',
    ['install', '--ignore-scripts', '--no-audit', ...specs],
    consumerDir,
  )
}

function verifyEsmImports(
  consumerDir: string,
  runCmd: (command: string, args: readonly string[], cwd: string) => string,
): NpmSmokeStepResult {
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

function verifyCliHelp(
  consumerDir: string,
  runCmd: (command: string, args: readonly string[], cwd: string) => string,
): NpmSmokeStepResult {
  const coreCli = path.join(
    consumerDir,
    'node_modules',
    '@aiah',
    'core',
    'dist',
    'cli.js',
  )
  if (!existsSync(coreCli)) {
    throw new Error(
      `Missing CLI entrypoint in installed @aiah/core: ${coreCli}`,
    )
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
  runCmd: (command: string, args: readonly string[], cwd: string) => string,
): NpmSmokeStepResult {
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

function executeSmokeChecks(
  root: string,
  tempDir: string,
  runCmd: (command: string, args: readonly string[], cwd: string) => string,
  steps: NpmSmokeStepResult[],
): void {
  const checks = [
    () => verifyEsmImports(tempDir, runCmd),
    () => verifyCliHelp(tempDir, runCmd),
    () => verifyBrowserZeroNodeTypes(root, tempDir, runCmd),
  ]
  for (const check of checks) {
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
}

function formatInstallFailureDetail(
  error: unknown,
  quarantined: boolean,
  version: string,
  env: NodeJS.ProcessEnv,
): string {
  if (quarantined) {
    const guard = env.VOWEN_PURL_GUARD_URL
      ? ` (${env.VOWEN_PURL_GUARD_URL})`
      : ''
    return `Registry install blocked by quarantine/403 guard${guard} for v${version} (exit ${NPM_SMOKE_QUARANTINED_EXIT_CODE}).`
  }
  return error instanceof Error ? error.message : String(error)
}

export async function runNpmSmoke(
  options: NpmSmokeOptions = {},
  deps: NpmSmokeDeps = {},
): Promise<NpmSmokeReport> {
  const startedAt = performance.now()
  const root = options.root ?? REPO_ROOT
  const runCmd = deps.runCmd ?? defaultRunCmd
  const env = deps.env ?? process.env
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = options.version ?? rootPkg.version ?? '0.0.0'

  if (options.dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      quarantined: false,
      source: 'registry',
      version,
      durationMs: Math.round(performance.now() - startedAt),
      steps: [
        {
          name: 'dry-run',
          ok: true,
          detail: `Would install @aiah/{core,node,browser}@${version} from live npm registry into a temp consumer and verify ESM imports, aiah --help, and zero-@types/node browser types.`,
        },
      ],
    }
  }

  const tempDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-npm-smoke-'))
  const steps: NpmSmokeStepResult[] = []
  let quarantined = false

  try {
    installFromRegistry(tempDir, version, runCmd)
    steps.push({
      name: 'install',
      ok: true,
      detail: `Installed @aiah/{core,node,browser}@${version} from npm registry.`,
    })
    executeSmokeChecks(root, tempDir, runCmd, steps)
  } catch (error) {
    quarantined = isRegistryQuarantineError(error, env)
    steps.push({
      name: 'install',
      ok: false,
      detail: formatInstallFailureDetail(error, quarantined, version, env),
    })
  } finally {
    rmSync(tempDir, { recursive: true, force: true })
  }

  const ok = !quarantined && steps.length > 0 && steps.every(step => step.ok)
  const verdict: NpmSmokeVerdict = quarantined
    ? 'quarantined'
    : ok
      ? 'passed'
      : 'failed'

  return {
    ok,
    verdict,
    dryRun: false,
    quarantined,
    source: 'registry',
    version,
    durationMs: Math.round(performance.now() - startedAt),
    steps,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Install published @aiah/{core,node,browser} from live npm registry into an isolated temp consumer and verify ESM imports, aiah --help, and zero-@types/node browser .d.mts compilation (exit 69 if quarantined).',
  help: [
    'Usage: pnpm run check:npm-smoke [--version <ver>] [--dry-run] [--json]',
    '',
    'Options:',
    '  --version <ver>  Published package version to verify (defaults to package.json)',
    '  --dry-run        Print planned registry smoke check without installing packages',
    '  --json           Emit machine-readable JSON report',
  ].join('\n'),
  category: 'check',
  tags: ['check', 'npm', 'smoke', 'registry', 'browser', 'types', 'cli'],
  examples: [
    'pnpm run check:npm-smoke',
    'pnpm run check:npm-smoke --dry-run --json',
    'pnpm run check:npm-smoke --version 0.2.3 --json',
  ],
  npmScript: 'check:npm-smoke',
  json: 'native',
  mutates: false,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      version: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = await runNpmSmoke({
    root: REPO_ROOT,
    version: values.version,
    dryRun: values['dry-run'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
  } else {
    for (const step of report.steps) {
      process.stdout.write(
        `${step.ok ? '✓' : '✗'} [${step.name}] ${step.detail}\n`,
      )
    }
    process.stdout.write(
      `\nnpm smoke check ${report.verdict} (${report.source}, v${report.version}, ${report.durationMs}ms).\n`,
    )
  }

  if (report.quarantined) {
    return NPM_SMOKE_QUARANTINED_EXIT_CODE
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
