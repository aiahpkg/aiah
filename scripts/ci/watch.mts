import { execFileSync } from 'node:child_process'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export interface CiRunInfo {
  readonly databaseId: number
  readonly name: string
  readonly workflowName?: string | undefined
  readonly status: string
  readonly conclusion: string | null
  readonly url: string
  readonly headSha?: string | undefined
  readonly event?: string | undefined
}

export interface CiWatchOptions {
  readonly branch?: string | undefined
  readonly sha?: string | undefined
  readonly workflow?: string | undefined
  readonly repo?: string | undefined
  readonly timeoutSec?: number | undefined
  readonly waitAppearSec?: number | undefined
  readonly dryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface CiWatchReport {
  readonly ok: boolean
  readonly verdict: 'pass' | 'fail' | 'dry-run' | 'no-runs'
  readonly dryRun: boolean
  readonly repo: string
  readonly branch: string
  readonly sha: string
  readonly workflow?: string | undefined
  readonly runs: readonly CiRunInfo[]
  readonly plannedCommands: readonly string[]
  readonly errors: readonly string[]
}

export interface CiWatchDeps {
  readonly runCmd?:
    | ((cmd: string, args: readonly string[], cwd: string) => string)
    | undefined
  readonly sleep?: ((ms: number) => Promise<void>) | undefined
  readonly now?: (() => number) | undefined
}

const WATCH_TIMEOUT_MS = 30 * 60 * 1000
const SHORT_TIMEOUT_MS = 60_000

function defaultRunCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
  watchTimeoutMs = WATCH_TIMEOUT_MS,
): string {
  const isWatch = cmd === 'gh' && args[0] === 'run' && args[1] === 'watch'
  return execFileSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: isWatch ? watchTimeoutMs : SHORT_TIMEOUT_MS,
  }).trim()
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

function resolveGitValue(
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  args: readonly string[],
  cwd: string,
  fallback: string,
): string {
  try {
    const out = runCmd('git', args, cwd)
    return out || fallback
  } catch {
    return fallback
  }
}

function resolveRepo(
  explicitRepo: string | undefined,
  dryRun: boolean,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  cwd: string,
): string {
  if (explicitRepo) {
    return explicitRepo
  }
  if (dryRun) {
    return 'aiahpkg/aiah'
  }
  const out = runCmd(
    'gh',
    ['repo', 'view', '--json', 'nameWithOwner', '--jq', '.nameWithOwner'],
    cwd,
  )
  if (!out || !/^[\w.-]+\/[\w.-]+$/.test(out)) {
    throw new Error('Unable to resolve GitHub repository via `gh repo view`.')
  }
  return out
}

function buildListArgs(
  repo: string,
  branch: string,
  sha: string,
  workflow: string | undefined,
  explicitBranch: boolean,
): string[] {
  const args = ['run', 'list', '--repo', repo]
  // Detached HEAD reports literal "HEAD"; omit --branch so --commit still matches.
  if (branch && (explicitBranch || branch !== 'HEAD')) {
    args.push('--branch', branch)
  }
  args.push(
    '--commit',
    sha,
    '--limit',
    '20',
    '--json',
    'databaseId,name,workflowName,status,conclusion,url,headSha,event',
  )
  if (workflow) {
    args.push('--workflow', workflow)
  }
  return args
}

function parseRunsJson(raw: string): CiRunInfo[] {
  const parsed = JSON.parse(raw || '[]') as unknown
  if (!Array.isArray(parsed)) {
    return []
  }
  return parsed.filter(
    (item): item is CiRunInfo =>
      typeof item === 'object' &&
      item !== null &&
      typeof (item as CiRunInfo).databaseId === 'number',
  )
}

async function discoverRuns(
  listArgs: readonly string[],
  waitAppearSec: number,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  sleep: (ms: number) => Promise<void>,
  now: () => number,
  cwd: string,
): Promise<CiRunInfo[]> {
  const deadline = now() + waitAppearSec * 1000
  for (;;) {
    const runs = parseRunsJson(runCmd('gh', listArgs, cwd))
    if (runs.length > 0 || now() >= deadline) {
      return runs
    }
    await sleep(3000)
  }
}

function watchSingleRun(
  repo: string,
  run: CiRunInfo,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  cwd: string,
): CiRunInfo {
  if (run.status === 'completed') {
    return run
  }
  try {
    runCmd('gh', ['run', 'watch', String(run.databaseId), '--repo', repo], cwd)
  } catch {
    // Re-query authoritative run state below.
  }
  const raw = runCmd(
    'gh',
    [
      'run',
      'view',
      String(run.databaseId),
      '--repo',
      repo,
      '--json',
      'databaseId,name,workflowName,status,conclusion,url,headSha,event',
    ],
    cwd,
  )
  return JSON.parse(raw) as CiRunInfo
}

function isPassingConclusion(conclusion: string | null): boolean {
  return (
    conclusion === 'success' ||
    conclusion === 'skipped' ||
    conclusion === 'neutral'
  )
}

function collectRunFailures(runs: readonly CiRunInfo[]): string[] {
  const failures: string[] = []
  for (const run of runs) {
    if (run.status !== 'completed' || !isPassingConclusion(run.conclusion)) {
      failures.push(
        `Workflow "${run.workflowName ?? run.name}" (run ${run.databaseId}) finished with status=${run.status}, conclusion=${run.conclusion ?? 'none'} (${run.url}).`,
      )
    }
  }
  return failures
}

function resolveWatchContext(
  options: CiWatchOptions,
  dryRun: boolean,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
) {
  const branch =
    options.branch ??
    resolveGitValue(runCmd, ['rev-parse', '--abbrev-ref', 'HEAD'], root, 'main')
  const sha =
    options.sha ?? resolveGitValue(runCmd, ['rev-parse', 'HEAD'], root, 'HEAD')
  const repo = resolveRepo(options.repo, dryRun, runCmd, root)
  const listArgs = buildListArgs(
    repo,
    branch,
    sha,
    options.workflow,
    Boolean(options.branch),
  )
  const plannedCommands = [
    `gh ${listArgs.join(' ')}`,
    `gh run watch <run-id> --repo ${repo}`,
  ]
  return {
    listArgs,
    baseFields: {
      repo,
      branch,
      sha,
      ...(options.workflow ? { workflow: options.workflow } : {}),
      plannedCommands,
    },
  }
}

export async function runCiWatch(
  options: CiWatchOptions = {},
  deps: CiWatchDeps = {},
): Promise<CiWatchReport> {
  const root = options.root ?? REPO_ROOT
  const watchTimeoutMs =
    options.timeoutSec !== undefined
      ? options.timeoutSec * 1000
      : WATCH_TIMEOUT_MS
  const runCmd =
    deps.runCmd ??
    ((cmd: string, args: readonly string[], cwd: string) =>
      defaultRunCmd(cmd, args, cwd, watchTimeoutMs))
  const sleep = deps.sleep ?? defaultSleep
  const now = deps.now ?? Date.now
  const dryRun = Boolean(options.dryRun)
  const waitAppearSec = options.waitAppearSec ?? 30
  const { listArgs, baseFields } = resolveWatchContext(
    options,
    dryRun,
    runCmd,
    root,
  )

  if (dryRun) {
    return {
      ...baseFields,
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      runs: [],
      errors: [],
    }
  }

  const errors: string[] = []
  let runs: CiRunInfo[] = []
  try {
    const discovered = await discoverRuns(
      listArgs,
      waitAppearSec,
      runCmd,
      sleep,
      now,
      root,
    )
    if (discovered.length === 0) {
      return {
        ...baseFields,
        ok: false,
        verdict: 'no-runs',
        dryRun: false,
        runs: [],
        errors: [
          `No GitHub Actions runs found for ${baseFields.repo} branch "${baseFields.branch}" commit ${baseFields.sha.slice(0, 12)}.`,
        ],
      }
    }
    runs = discovered.map(run =>
      watchSingleRun(baseFields.repo, run, runCmd, root),
    )
    errors.push(...collectRunFailures(runs))
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
  }

  return {
    ...baseFields,
    ok: errors.length === 0,
    verdict: errors.length === 0 ? 'pass' : 'fail',
    dryRun: false,
    runs,
    errors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Watch GitHub Actions CI runs for the current branch and commit until completion and report pass/fail status.',
  help: [
    'Usage: pnpm run ci:watch [--branch <name>] [--sha <commit>] [--workflow <file>] [--repo <owner/name>] [--wait-appear <sec>] [--dry-run] [--json]',
    '',
    'Options:',
    '  --branch <name>       Git branch to inspect (default: current HEAD branch)',
    '  --sha <commit>        Commit SHA to match (default: current HEAD SHA)',
    '  --workflow <file>     Filter to a single workflow file (e.g. ci.yml)',
    '  --repo <owner/name>   Target GitHub repository (default: gh repo view)',
    '  --wait-appear <sec>   Seconds to wait for newly pushed runs to appear (default: 30)',
    '  --dry-run             Print planned gh commands without calling GitHub',
    '  --json                Emit machine-readable JSON report',
  ].join('\n'),
  category: 'check',
  tags: ['ci', 'watch', 'github', 'actions', 'runs', 'status', 'push'],
  examples: [
    'pnpm run ci:watch',
    'pnpm run ci:watch --workflow ci.yml --json',
    'pnpm run ci:watch --dry-run --json',
  ],
  npmScript: 'ci:watch',
  json: 'native',
  mutates: false,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      branch: { type: 'string' },
      sha: { type: 'string' },
      workflow: { type: 'string' },
      repo: { type: 'string' },
      'wait-appear': { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  const waitAppearRaw = values['wait-appear']
  const waitAppearSec =
    waitAppearRaw !== undefined ? Number.parseInt(waitAppearRaw, 10) : undefined
  if (
    waitAppearSec !== undefined &&
    (!Number.isFinite(waitAppearSec) || waitAppearSec < 0)
  ) {
    throw new Error('--wait-appear must be a non-negative integer.')
  }

  const report = await runCiWatch({
    branch: values.branch,
    sha: values.sha,
    workflow: values.workflow,
    repo: values.repo,
    waitAppearSec,
    dryRun: values['dry-run'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  process.stdout.write(
    `ci:watch ${report.verdict} (${report.repo} ${report.branch}@${report.sha.slice(0, 12)}, ${report.runs.length} run(s))\n`,
  )
  for (const run of report.runs) {
    process.stdout.write(
      `  [${run.conclusion ?? run.status}] ${run.workflowName ?? run.name} #${run.databaseId} ${run.url}\n`,
    )
  }
  for (const err of report.errors) {
    process.stderr.write(`  - ${err}\n`)
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
