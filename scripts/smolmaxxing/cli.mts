import { spawnSync } from 'node:child_process'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export type SmolmaxxingAction =
  | 'check'
  | 'status'
  | 'generate'
  | 'update'
  | 'prebake'

export interface SmolmaxxingCliOptions {
  readonly action: SmolmaxxingAction
  readonly root?: string | undefined
  readonly ref?: string | undefined
  readonly watch?: boolean | undefined
  readonly worktree?: string | undefined
  readonly smolRef?: string | undefined
  readonly dryRun?: boolean | undefined
  readonly json?: boolean | undefined
}

export interface SmolmaxxingCommandSpec {
  readonly cmd: string
  readonly args: readonly string[]
  readonly display: string
}

export interface SmolmaxxingCliResult {
  readonly ok: boolean
  readonly verdict: 'pass' | 'fail' | 'dry-run'
  readonly action: SmolmaxxingAction
  readonly dryRun: boolean
  readonly commands: readonly SmolmaxxingCommandSpec[]
  readonly exitCode: number
  readonly stdout?: string | undefined
  readonly stderr?: string | undefined
  readonly error?: string | undefined
}

export interface SmolmaxxingCliDeps {
  readonly execCmd?:
    | ((
        cmd: string,
        args: readonly string[],
        cwd: string,
        captureOutput: boolean,
      ) => {
        exitCode: number
        stdout?: string
        stderr?: string
        error?: string
      })
    | undefined
}

const VALID_ACTIONS = new Set<SmolmaxxingAction>([
  'check',
  'status',
  'generate',
  'update',
  'prebake',
])

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Typed CLI wrapper for smolmaxxing runtime verification (runtime.sh), candidate worktree updates (update.sh), and smolmaxxing-prebake.yml workflow dispatch.',
  help: [
    'Usage: node scripts/smolmaxxing/cli.mts <check|status|generate|update|prebake> [options]',
    '  pnpm run smolmaxxing:check [--dry-run] [--json]',
    '  pnpm run smolmaxxing:prebake [--ref <git-ref>] [--watch] [--dry-run] [--json]',
    '',
    'Options:',
    '  --ref <ref>        Git ref for smolmaxxing-prebake.yml dispatch (default: main)',
    '  --watch            Watch the dispatched smolmaxxing-prebake.yml run',
    '  --worktree <dir>   New worktree directory for `update` action',
    '  --smol-ref <ref>   Explicit upstream smolmaxxing ref for `update` action',
    '  --dry-run          Print planned commands without executing',
    '  --json             Emit machine-readable JSON result',
  ].join('\n'),
  category: 'metal',
  tags: [
    'smolmaxxing',
    'runtime',
    'prebake',
    'patch',
    'llama',
    'check',
    'dispatch',
  ],
  examples: [
    'pnpm run smolmaxxing:check -- --dry-run --json',
    'pnpm run smolmaxxing:prebake -- --dry-run --json',
    'node scripts/smolmaxxing/cli.mts status --json',
  ],
  npmScript: 'smolmaxxing:check',
  json: 'native',
  mutates: true,
}

function defaultExecCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
  captureOutput: boolean,
): { exitCode: number; stdout?: string; stderr?: string; error?: string } {
  const res = spawnSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: captureOutput ? ['ignore', 'pipe', 'pipe'] : 'inherit',
  })
  if (res.error) {
    return { exitCode: 1, error: res.error.message }
  }
  const exitCode = res.status ?? 1
  return {
    exitCode,
    ...(captureOutput && res.stdout ? { stdout: res.stdout.trim() } : {}),
    ...(captureOutput && res.stderr ? { stderr: res.stderr.trim() } : {}),
    ...(exitCode !== 0
      ? {
          error:
            (res.stderr || res.stdout || '')
              .trim()
              .split('\n')
              .slice(-4)
              .join(' | ') || `${cmd} exited with status ${exitCode}`,
        }
      : {}),
  }
}

export function buildSmolmaxxingCommands(
  options: SmolmaxxingCliOptions,
): SmolmaxxingCommandSpec[] {
  const root = options.root ?? REPO_ROOT
  const runtimeSh = path.join(root, 'scripts/smolmaxxing/runtime.sh')
  const updateSh = path.join(root, 'scripts/smolmaxxing/update.sh')

  if (
    options.action === 'check' ||
    options.action === 'status' ||
    options.action === 'generate'
  ) {
    const args = [runtimeSh, options.action]
    return [
      {
        cmd: 'bash',
        args,
        display: `bash scripts/smolmaxxing/runtime.sh ${options.action}`,
      },
    ]
  }

  if (options.action === 'update') {
    const worktree =
      options.worktree ?? (options.dryRun ? '<new-worktree>' : undefined)
    if (!worktree) {
      throw new Error('Action "update" requires --worktree <new-directory>.')
    }
    const args = [
      updateSh,
      worktree,
      ...(options.smolRef ? ['--smol-ref', options.smolRef] : []),
    ]
    return [
      {
        cmd: 'bash',
        args,
        display: `bash scripts/smolmaxxing/update.sh ${worktree}${options.smolRef ? ` --smol-ref ${options.smolRef}` : ''}`,
      },
    ]
  }

  const ref = options.ref ?? 'main'
  const dispatchArgs = [
    'workflow',
    'run',
    'smolmaxxing-prebake.yml',
    '--ref',
    ref,
  ]
  const commands: SmolmaxxingCommandSpec[] = [
    {
      cmd: 'gh',
      args: dispatchArgs,
      display: `gh ${dispatchArgs.join(' ')}`,
    },
  ]
  if (options.watch) {
    const listArgs = [
      'run',
      'list',
      '--workflow',
      'smolmaxxing-prebake.yml',
      '--branch',
      ref,
      '--event',
      'workflow_dispatch',
      '--limit',
      '1',
      '--json',
      'databaseId',
      '--jq',
      '.[0].databaseId',
    ]
    const watchArgs = ['run', 'watch', '<run-id>', '--exit-status']
    commands.push(
      {
        cmd: 'gh',
        args: listArgs,
        display: `gh ${listArgs.join(' ')}`,
      },
      {
        cmd: 'gh',
        args: watchArgs,
        display: `gh ${watchArgs.join(' ')}`,
      },
    )
  }
  return commands
}

function resolveWatchRunArgs(
  spec: SmolmaxxingCommandSpec,
  lastStdout: string | undefined,
): SmolmaxxingCommandSpec {
  if (!spec.args.includes('<run-id>')) {
    return spec
  }
  const runId = (lastStdout ?? '').trim().split('\n')[0]?.trim() ?? ''
  if (!/^\d+$/.test(runId)) {
    throw new Error(
      `Unable to resolve dispatched smolmaxxing-prebake.yml run ID (got "${runId || '<empty>'}").`,
    )
  }
  const args = spec.args.map(arg => (arg === '<run-id>' ? runId : arg))
  return { cmd: spec.cmd, args, display: `${spec.cmd} ${args.join(' ')}` }
}

function executeSmolmaxxingPlan(
  action: SmolmaxxingAction,
  commands: readonly SmolmaxxingCommandSpec[],
  root: string,
  jsonMode: boolean,
  execCmd: NonNullable<SmolmaxxingCliDeps['execCmd']>,
): SmolmaxxingCliResult {
  let lastStdout: string | undefined
  let lastStderr: string | undefined
  const executedCommands: SmolmaxxingCommandSpec[] = []
  for (const rawSpec of commands) {
    let spec: SmolmaxxingCommandSpec
    try {
      spec = resolveWatchRunArgs(rawSpec, lastStdout)
    } catch (error) {
      return {
        ok: false,
        verdict: 'fail',
        action,
        dryRun: false,
        commands: executedCommands,
        exitCode: 1,
        error: error instanceof Error ? error.message : String(error),
      }
    }
    executedCommands.push(spec)
    const needsCapture =
      jsonMode ||
      (spec.cmd === 'gh' && spec.args[0] === 'run' && spec.args[1] === 'list')
    const outcome = execCmd(spec.cmd, spec.args, root, needsCapture)
    lastStdout = outcome.stdout
    lastStderr = outcome.stderr
    if (outcome.exitCode !== 0) {
      return {
        ok: false,
        verdict: 'fail',
        action,
        dryRun: false,
        commands: executedCommands,
        exitCode: outcome.exitCode,
        ...(lastStdout ? { stdout: lastStdout } : {}),
        ...(lastStderr ? { stderr: lastStderr } : {}),
        error:
          outcome.error ?? `${spec.display} exited with ${outcome.exitCode}`,
      }
    }
  }
  return {
    ok: true,
    verdict: 'pass',
    action,
    dryRun: false,
    commands: executedCommands,
    exitCode: 0,
    ...(lastStdout ? { stdout: lastStdout } : {}),
    ...(lastStderr ? { stderr: lastStderr } : {}),
  }
}

export function runSmolmaxxingCli(
  options: SmolmaxxingCliOptions,
  deps: SmolmaxxingCliDeps = {},
): SmolmaxxingCliResult {
  const root = options.root ?? REPO_ROOT
  const dryRun = Boolean(options.dryRun)
  const commands = buildSmolmaxxingCommands(options)

  if (dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      action: options.action,
      dryRun: true,
      commands,
      exitCode: 0,
    }
  }

  return executeSmolmaxxingPlan(
    options.action,
    commands,
    root,
    Boolean(options.json),
    deps.execCmd ?? defaultExecCmd,
  )
}

function main(): number {
  const rawArgs = process.argv.slice(2).filter(arg => arg !== '--')
  const { values, positionals } = parseArgs({
    args: rawArgs,
    options: {
      ref: { type: 'string' },
      watch: { type: 'boolean', default: false },
      worktree: { type: 'string' },
      'smol-ref': { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: true,
  })

  const rawAction = (positionals[0] ?? 'check') as SmolmaxxingAction
  if (!VALID_ACTIONS.has(rawAction)) {
    throw new Error(
      `Unknown smolmaxxing action "${rawAction}". Expected one of: ${[...VALID_ACTIONS].join(', ')}`,
    )
  }

  const result = runSmolmaxxingCli({
    action: rawAction,
    root: REPO_ROOT,
    ref: values.ref,
    watch: values.watch,
    worktree: values.worktree,
    smolRef: values['smol-ref'],
    dryRun: values['dry-run'],
    json: values.json,
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return result.ok ? 0 : result.exitCode || 1
  }
  if (result.dryRun) {
    process.stdout.write(
      `[dry-run] smolmaxxing:${result.action} planned command(s):\n`,
    )
    for (const cmd of result.commands) {
      process.stdout.write(`  - ${cmd.display}\n`)
    }
    return 0
  }
  if (!result.ok) {
    process.stderr.write(`✗ ${result.error ?? 'smolmaxxing command failed.'}\n`)
    return result.exitCode || 1
  }
  process.stdout.write(`✓ smolmaxxing:${result.action} succeeded.\n`)
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
