import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import semver from 'semver'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'
import { resolveVowenPaths } from './vowen.mts'

export type DoctorCheckStatus = 'ok' | 'warn' | 'fail'

export interface DoctorCheckItem {
  readonly id:
    | 'node'
    | 'pnpm'
    | 'git-hooks'
    | 'gh-auth'
    | 'npm-auth'
    | 'vowen-checkout'
  readonly status: DoctorCheckStatus
  readonly ok: boolean
  readonly required: boolean
  readonly detail: string
  readonly remediation?: string | undefined
}

export interface DoctorOptions {
  readonly root?: string | undefined
  readonly strict?: boolean | undefined
}

export interface DoctorDeps {
  readonly nodeVersion?: string | undefined
  readonly runCmd?:
    | ((
        cmd: string,
        args: readonly string[],
        cwd: string,
      ) => { ok: boolean; stdout: string; stderr: string })
    | undefined
  readonly fileExists?: ((filePath: string) => boolean) | undefined
  readonly readText?: ((filePath: string) => string) | undefined
}

export interface DoctorReport {
  readonly ok: boolean
  readonly healthy: boolean
  readonly strict: boolean
  readonly checks: readonly DoctorCheckItem[]
  readonly warnings: readonly string[]
  readonly errors: readonly string[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Read-only developer environment preflight verifying local node, pnpm vs engines, gh auth, npm auth, git core.hooksPath, and sibling ../vowen checkout.',
  help: [
    'Usage: pnpm run doctor [--strict] [--json]',
    '',
    'Options:',
    '  --strict    Treat advisory checks (gh auth, npm auth, ../vowen checkout) as required failures',
    '  --json      Emit machine-readable JSON preflight report',
    '  --describe  Print script description (combine with --json for metadata)',
    '  -h, --help  Show usage and options',
  ].join('\n'),
  category: 'setup',
  tags: [
    'doctor',
    'preflight',
    'env',
    'node',
    'pnpm',
    'gh',
    'npm',
    'hooks',
    'vowen',
  ],
  examples: [
    'pnpm run doctor',
    'pnpm run doctor -- --json',
    'pnpm run doctor -- --strict --json',
  ],
  npmScript: 'doctor',
  json: 'native',
  mutates: false,
}

function defaultRunCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
): { ok: boolean; stdout: string; stderr: string } {
  try {
    const stdout = execFileSync(cmd, [...args], {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 10_000,
    }).trim()
    return { ok: true, stdout, stderr: '' }
  } catch (error) {
    const rec = error as {
      stdout?: unknown
      stderr?: unknown
      message?: string
    }
    const stdout =
      typeof rec.stdout === 'string'
        ? rec.stdout.trim()
        : Buffer.isBuffer(rec.stdout)
          ? rec.stdout.toString('utf8').trim()
          : ''
    const stderr =
      typeof rec.stderr === 'string'
        ? rec.stderr.trim()
        : Buffer.isBuffer(rec.stderr)
          ? rec.stderr.toString('utf8').trim()
          : (rec.message ?? String(error))
    return { ok: false, stdout, stderr }
  }
}

function readEngines(
  root: string,
  fileExists: (p: string) => boolean,
  readText: (p: string) => string,
): { node?: string; pnpm?: string } {
  const pkgPath = path.join(root, 'package.json')
  if (!fileExists(pkgPath)) {
    return {}
  }
  const parsed = JSON.parse(readText(pkgPath)) as {
    engines?: { node?: string; pnpm?: string }
  }
  return parsed.engines ?? {}
}

function checkNodeEngine(
  nodeVersion: string,
  expectedRange: string | undefined,
): DoctorCheckItem {
  const coerced = semver.coerce(nodeVersion)
  const satisfied =
    !expectedRange ||
    (coerced !== null && semver.satisfies(coerced, expectedRange))
  return {
    id: 'node',
    status: satisfied ? 'ok' : 'fail',
    ok: satisfied,
    required: true,
    detail: expectedRange
      ? `node ${nodeVersion} (${satisfied ? 'satisfies' : 'does not satisfy'} engines.node "${expectedRange}")`
      : `node ${nodeVersion}`,
    ...(!satisfied && expectedRange
      ? { remediation: `Install Node.js matching ${expectedRange}.` }
      : {}),
  }
}

function checkPnpmEngine(
  root: string,
  expectedRange: string | undefined,
  runCmd: NonNullable<DoctorDeps['runCmd']>,
): DoctorCheckItem {
  const res = runCmd('pnpm', ['--version'], root)
  if (!res.ok || !res.stdout) {
    return {
      id: 'pnpm',
      status: 'fail',
      ok: false,
      required: true,
      detail: `pnpm not found or failed: ${res.stderr.split('\n')[0] || 'unknown error'}`,
      remediation: expectedRange
        ? `Install pnpm matching ${expectedRange}.`
        : 'Install pnpm.',
    }
  }
  const version = res.stdout.split('\n')[0]!.trim()
  const coerced = semver.coerce(version)
  const satisfied =
    !expectedRange ||
    (coerced !== null && semver.satisfies(coerced, expectedRange))
  return {
    id: 'pnpm',
    status: satisfied ? 'ok' : 'fail',
    ok: satisfied,
    required: true,
    detail: expectedRange
      ? `pnpm ${version} (${satisfied ? 'satisfies' : 'does not satisfy'} engines.pnpm "${expectedRange}")`
      : `pnpm ${version}`,
    ...(!satisfied && expectedRange
      ? { remediation: `Upgrade pnpm to satisfy ${expectedRange}.` }
      : {}),
  }
}

function checkGitHooksPath(
  root: string,
  fileExists: (p: string) => boolean,
  runCmd: NonNullable<DoctorDeps['runCmd']>,
): DoctorCheckItem {
  if (!fileExists(path.join(root, '.git'))) {
    return {
      id: 'git-hooks',
      status: 'ok',
      ok: true,
      required: true,
      detail: 'No .git directory detected; skipped git core.hooksPath check.',
    }
  }
  const res = runCmd(
    'git',
    ['config', '--local', '--get', 'core.hooksPath'],
    root,
  )
  const current = res.ok ? res.stdout.trim() : ''
  const ok = current === '.git-hooks'
  return {
    id: 'git-hooks',
    status: ok ? 'ok' : 'fail',
    ok,
    required: true,
    detail: ok
      ? 'git core.hooksPath is configured to .git-hooks.'
      : `git core.hooksPath is "${current || '<unset>'}" (expected ".git-hooks").`,
    ...(!ok ? { remediation: 'Run `pnpm run setup:hooks`.' } : {}),
  }
}

function checkGhAuth(
  root: string,
  strict: boolean,
  runCmd: NonNullable<DoctorDeps['runCmd']>,
): DoctorCheckItem {
  const res = runCmd('gh', ['auth', 'status'], root)
  return {
    id: 'gh-auth',
    status: res.ok ? 'ok' : strict ? 'fail' : 'warn',
    ok: res.ok,
    required: strict,
    detail: res.ok
      ? 'GitHub CLI (`gh`) is authenticated.'
      : `GitHub CLI (\`gh\`) not authenticated: ${(res.stderr || res.stdout).split('\n')[0] || 'not logged in'}`,
    ...(!res.ok ? { remediation: 'Run `gh auth login`.' } : {}),
  }
}

function checkNpmAuth(
  root: string,
  strict: boolean,
  runCmd: NonNullable<DoctorDeps['runCmd']>,
): DoctorCheckItem {
  const res = runCmd('npm', ['whoami'], root)
  return {
    id: 'npm-auth',
    status: res.ok ? 'ok' : strict ? 'fail' : 'warn',
    ok: res.ok,
    required: strict,
    detail: res.ok
      ? `npm authenticated as "${res.stdout.split('\n')[0]}".`
      : `npm not authenticated: ${(res.stderr || res.stdout).split('\n')[0] || 'not logged in'}`,
    ...(!res.ok ? { remediation: 'Run `npm login`.' } : {}),
  }
}

function checkVowenCheckout(
  root: string,
  strict: boolean,
  fileExists: (p: string) => boolean,
): DoctorCheckItem {
  const { vowenRoot, vowenCli } = resolveVowenPaths(root)
  const dirPresent = fileExists(vowenRoot)
  const cliPresent = fileExists(vowenCli)
  const ok = dirPresent && cliPresent
  return {
    id: 'vowen-checkout',
    status: ok ? 'ok' : strict ? 'fail' : 'warn',
    ok,
    required: strict,
    detail: ok
      ? `Adjacent Vowen checkout found at ${vowenRoot} (${path.basename(vowenCli)}).`
      : dirPresent
        ? `Adjacent Vowen directory exists at ${vowenRoot} but CLI is missing (${vowenCli}).`
        : `Adjacent Vowen checkout not found at ${vowenRoot}.`,
    ...(!ok
      ? {
          remediation:
            'Clone/build sibling ../vowen checkout to enable `pnpm run vowen:plan` and `pnpm run vowen:sync`.',
        }
      : {}),
  }
}

export function runDoctor(
  options: DoctorOptions = {},
  deps: DoctorDeps = {},
): DoctorReport {
  const root = options.root ?? REPO_ROOT
  const strict = Boolean(options.strict)
  const runCmd = deps.runCmd ?? defaultRunCmd
  const fileExists = deps.fileExists ?? existsSync
  const readText = deps.readText ?? (p => readFileSync(p, 'utf8'))
  const nodeVersion = deps.nodeVersion ?? process.version
  const engines = readEngines(root, fileExists, readText)

  const checks: DoctorCheckItem[] = [
    checkNodeEngine(nodeVersion, engines.node),
    checkPnpmEngine(root, engines.pnpm, runCmd),
    checkGitHooksPath(root, fileExists, runCmd),
    checkGhAuth(root, strict, runCmd),
    checkNpmAuth(root, strict, runCmd),
    checkVowenCheckout(root, strict, fileExists),
  ]

  const errors = checks
    .filter(c => c.status === 'fail')
    .map(c => `[${c.id}] ${c.detail}`)
  const warnings = checks
    .filter(c => c.status === 'warn')
    .map(c => `[${c.id}] ${c.detail}`)

  return {
    ok: errors.length === 0,
    healthy: errors.length === 0 && warnings.length === 0,
    strict,
    checks,
    warnings,
    errors,
  }
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      strict: { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = runDoctor({ root: REPO_ROOT, strict: values.strict })
  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  for (const check of report.checks) {
    const icon =
      check.status === 'ok' ? '✓' : check.status === 'warn' ? '⚠' : '✗'
    process.stdout.write(`${icon} [${check.id}] ${check.detail}\n`)
    if (check.remediation) {
      process.stdout.write(`    Hint: ${check.remediation}\n`)
    }
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
