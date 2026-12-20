import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface SetupHooksOptions {
  readonly hooksPath?: string | undefined
  readonly root?: string | undefined
  readonly dryRun?: boolean | undefined
}

export interface SetupHooksResult {
  readonly ok: boolean
  readonly verdict: 'configured' | 'dry-run' | 'error'
  readonly dryRun: boolean
  readonly hooksPath: string
  readonly previousHooksPath: string | null
  readonly plannedCommand: readonly string[]
  readonly errors: readonly string[]
}

function readCurrentHooksPath(root: string): string | null {
  try {
    const out = execFileSync(
      'git',
      ['config', '--local', '--get', 'core.hooksPath'],
      { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim()
    return out || null
  } catch {
    return null
  }
}

export function setupGitHooks(
  options: SetupHooksOptions = {},
): SetupHooksResult {
  const root = options.root ?? REPO_ROOT
  const hooksPath = options.hooksPath?.trim() || '.git-hooks'
  const dryRun = options.dryRun === true
  const plannedCommand = ['git', 'config', 'core.hooksPath', hooksPath]
  const previousHooksPath = readCurrentHooksPath(root)
  const errors: string[] = []

  if (!existsSync(path.resolve(root, hooksPath))) {
    errors.push(`Hooks directory "${hooksPath}" does not exist under ${root}.`)
  }
  if (!existsSync(path.resolve(root, '.git'))) {
    errors.push(`Not a git repository: ${root} is missing .git.`)
  }
  if (errors.length > 0) {
    return {
      ok: false,
      verdict: 'error',
      dryRun,
      hooksPath,
      previousHooksPath,
      plannedCommand,
      errors,
    }
  }
  if (dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      hooksPath,
      previousHooksPath,
      plannedCommand,
      errors: [],
    }
  }
  execFileSync('git', ['config', 'core.hooksPath', hooksPath], {
    cwd: root,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  return {
    ok: true,
    verdict: 'configured',
    dryRun: false,
    hooksPath,
    previousHooksPath,
    plannedCommand,
    errors: [],
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Configure git core.hooksPath to .git-hooks (pre-commit and pre-push codify guards).',
  help: [
    'Usage: pnpm run setup:hooks [--hooks-path <dir>] [--dry-run] [--json]',
    '',
    'Options:',
    '  --hooks-path <dir>  Hooks directory to configure (default: .git-hooks)',
    '  --dry-run           Preview git config change without modifying .git/config',
    '  --json              Emit structured JSON { ok, verdict, hooksPath, ... } output',
  ].join('\n'),
  category: 'setup',
  tags: ['hooks', 'git', 'pre-commit', 'pre-push', 'setup', 'codify', 'law'],
  examples: [
    'pnpm run setup:hooks',
    'pnpm run setup:hooks -- --dry-run --json',
    'pnpm run setup:hooks -- --json',
  ],
  npmScript: 'setup:hooks',
  json: 'native',
  mutates: true,
}

function main(): number {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const wantsJson = args.includes('--json')
  let values: {
    'hooks-path': string
    root?: string | undefined
    'dry-run': boolean
    json: boolean
  }
  try {
    values = parseArgs({
      args,
      options: {
        'hooks-path': { type: 'string', default: '.git-hooks' },
        root: { type: 'string' },
        'dry-run': { type: 'boolean', default: false },
        json: { type: 'boolean', default: false },
      },
      strict: true,
      allowPositionals: false,
    }).values
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (wantsJson) {
      process.stdout.write(
        `${JSON.stringify(
          {
            ok: false,
            verdict: 'error',
            dryRun: args.includes('--dry-run'),
            errors: [message],
          },
          null,
          2,
        )}\n`,
      )
      return 1
    }
    throw error
  }
  const result = setupGitHooks({
    hooksPath: values['hooks-path'],
    root: values.root ? path.resolve(values.root) : REPO_ROOT,
    dryRun: values['dry-run'],
  })
  if (values.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return result.ok ? 0 : 1
  }
  if (!result.ok) {
    for (const err of result.errors) {
      process.stderr.write(`${err}\n`)
    }
    return 1
  }
  process.stdout.write(
    result.dryRun
      ? `[dry-run] Would run: ${result.plannedCommand.join(' ')}\n`
      : `Configured git core.hooksPath to ${result.hooksPath}.\n`,
  )
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
