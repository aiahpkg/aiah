import { spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface ReleaseFinishStep {
  readonly id: string
  readonly command: readonly string[]
  readonly display: string
  readonly interactive: boolean
  readonly note: string
}

export interface ReleaseFinishStepResult {
  readonly id: string
  readonly display: string
  readonly ok: boolean
  readonly exitCode: number
  readonly dryRun: boolean
  readonly durationMs: number
  readonly error?: string | undefined
}

export interface ReleaseFinishOptions {
  readonly tag?: string | undefined
  readonly skipApprove?: boolean | undefined
  readonly skipBrew?: boolean | undefined
  readonly skipSmoke?: boolean | undefined
  readonly dryRun?: boolean | undefined
  readonly json?: boolean | undefined
  readonly root?: string | undefined
}

export interface ReleaseFinishReport {
  readonly ok: boolean
  readonly verdict: 'pass' | 'fail' | 'dry-run'
  readonly dryRun: boolean
  readonly tag: string
  readonly steps: readonly ReleaseFinishStepResult[]
  readonly errors: readonly string[]
}

export interface ReleaseFinishDeps {
  readonly execStep?:
    | ((
        step: ReleaseFinishStep,
        cwd: string,
        captureOutput: boolean,
      ) => { exitCode: number; error?: string | undefined })
    | undefined
}

function readPackageVersionTag(root: string): string {
  const pkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  if (!pkg.version) {
    throw new Error('Root package.json is missing a version field.')
  }
  return `v${pkg.version}`
}

export function buildReleaseFinishPlan(
  tag: string,
  options: Pick<ReleaseFinishOptions, 'skipApprove' | 'skipBrew' | 'skipSmoke'>,
): ReleaseFinishStep[] {
  const steps: ReleaseFinishStep[] = [
    {
      id: 'npm:staged',
      command: ['pnpm', 'run', 'npm:staged', '--', '--json'],
      display: 'pnpm run npm:staged -- --json',
      interactive: false,
      note: 'Inspect pending staged npm releases from journal and pnpm',
    },
  ]
  if (!options.skipApprove) {
    steps.push({
      id: 'npm:approve',
      command: ['pnpm', 'run', 'npm:approve'],
      display: 'pnpm run npm:approve',
      interactive: true,
      note: 'Approve pending staged npm releases with interactive 2FA',
    })
  }
  steps.push(
    {
      id: 'publish:npm',
      command: ['pnpm', 'run', 'publish:npm'],
      display: 'pnpm run publish:npm',
      interactive: false,
      note: 'Resume staged publish journal to finalize npm publish and auto-tag',
    },
    {
      id: 'release:github',
      command: ['pnpm', 'run', 'release:github', '--', '--tag', tag],
      display: `pnpm run release:github -- --tag ${tag}`,
      interactive: false,
      note: `Dispatch release-github.yml to create immutable GitHub Release ${tag}`,
    },
  )
  if (!options.skipBrew) {
    steps.push({
      id: 'publish:brew',
      command: ['pnpm', 'run', 'publish:brew', '--', '--tag', tag],
      display: `pnpm run publish:brew -- --tag ${tag}`,
      interactive: false,
      note: `Dispatch publish-brew.yml for ${tag}`,
    })
  }
  if (!options.skipSmoke) {
    steps.push({
      id: 'check:npm-smoke',
      command: ['pnpm', 'run', 'check:npm-smoke', '--', '--json'],
      display: 'pnpm run check:npm-smoke -- --json',
      interactive: false,
      note: 'Verify live npm packages in an isolated temp consumer',
    })
  }
  return steps
}

function defaultExecStep(
  step: ReleaseFinishStep,
  cwd: string,
  captureOutput: boolean,
): { exitCode: number; error?: string | undefined } {
  const [cmd, ...args] = step.command
  const result = spawnSync(cmd!, args, {
    cwd,
    encoding: 'utf8',
    stdio:
      step.interactive || !captureOutput
        ? 'inherit'
        : ['ignore', 'pipe', 'pipe'],
  })
  if (result.error) {
    return { exitCode: 1, error: result.error.message }
  }
  const exitCode = result.status ?? 1
  if (exitCode !== 0) {
    const detail = (result.stderr || result.stdout || '')
      .trim()
      .split('\n')
      .slice(-4)
      .join(' | ')
    return {
      exitCode,
      error: detail || `${step.display} exited with code ${exitCode}`,
    }
  }
  return { exitCode: 0 }
}

export function runReleaseFinish(
  options: ReleaseFinishOptions = {},
  deps: ReleaseFinishDeps = {},
): ReleaseFinishReport {
  const root = options.root ?? REPO_ROOT
  const tag = options.tag ?? readPackageVersionTag(root)
  const dryRun = Boolean(options.dryRun)
  const plan = buildReleaseFinishPlan(tag, options)
  const execStep = deps.execStep ?? defaultExecStep

  if (dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      tag,
      steps: plan.map(step => ({
        id: step.id,
        display: step.display,
        ok: true,
        exitCode: 0,
        dryRun: true,
        durationMs: 0,
      })),
      errors: [],
    }
  }

  const results: ReleaseFinishStepResult[] = []
  const errors: string[] = []
  for (const step of plan) {
    const startedAt = performance.now()
    const outcome = execStep(step, root, Boolean(options.json))
    const ok = outcome.exitCode === 0
    results.push({
      id: step.id,
      display: step.display,
      ok,
      exitCode: outcome.exitCode,
      dryRun: false,
      durationMs: Math.round(performance.now() - startedAt),
      ...(outcome.error ? { error: outcome.error } : {}),
    })
    if (!ok) {
      errors.push(
        `Step "${step.id}" failed (exit ${outcome.exitCode}): ${outcome.error ?? step.display}`,
      )
      break
    }
  }

  return {
    ok: errors.length === 0,
    verdict: errors.length === 0 ? 'pass' : 'fail',
    dryRun: false,
    tag,
    steps: results,
    errors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Complete a staged release after 2FA: check staged releases, approve with 2FA, resume publish:npm, dispatch GitHub Release & Homebrew publish, and run live npm smoke.',
  help: [
    'Usage: pnpm run release:finish [--tag <vX.Y.Z>] [--skip-approve] [--skip-brew] [--skip-smoke] [--dry-run] [--json]',
    '',
    'Options:',
    '  --tag <vX.Y.Z>    Release tag (default: v<package.json.version>)',
    '  --skip-approve    Skip interactive `pnpm run npm:approve` (if already approved)',
    '  --skip-brew       Skip Homebrew tap formula publish step',
    '  --skip-smoke      Skip live `pnpm run check:npm-smoke` verification',
    '  --dry-run         Print planned release completion steps without executing',
    '  --json            Emit machine-readable JSON report',
  ].join('\n'),
  category: 'release',
  tags: [
    'release',
    'finish',
    '2fa',
    'approve',
    'npm',
    'github',
    'brew',
    'smoke',
  ],
  examples: [
    'pnpm run release:finish --dry-run --json',
    'pnpm run release:finish',
    'pnpm run release:finish --skip-approve --tag v0.2.4',
  ],
  npmScript: 'release:finish',
  json: 'native',
  mutates: true,
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      tag: { type: 'string' },
      'skip-approve': { type: 'boolean', default: false },
      'skip-brew': { type: 'boolean', default: false },
      'skip-smoke': { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = runReleaseFinish({
    tag: values.tag,
    skipApprove: values['skip-approve'],
    skipBrew: values['skip-brew'],
    skipSmoke: values['skip-smoke'],
    dryRun: values['dry-run'],
    json: values.json,
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  process.stdout.write(
    `release:finish ${report.verdict} (tag=${report.tag}, steps=${report.steps.length})\n`,
  )
  for (const step of report.steps) {
    const marker = step.dryRun ? '[dry-run]' : step.ok ? '[ok]' : '[fail]'
    process.stdout.write(`  ${marker} ${step.display}\n`)
  }
  for (const err of report.errors) {
    process.stderr.write(`  - ${err}\n`)
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
