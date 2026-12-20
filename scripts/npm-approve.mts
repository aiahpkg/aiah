import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface NpmApproveStageItem {
  readonly pkg: string
  readonly version: string
  readonly stageId: string
}

export interface NpmApproveOptions {
  readonly root?: string | undefined
  readonly dryRun?: boolean | undefined
}

export interface NpmApproveResult {
  readonly ok: boolean
  readonly verdict: 'approved' | 'dry-run' | 'nothing-to-approve'
  readonly dryRun: boolean
  readonly version?: string | undefined
  readonly journalPath: string
  readonly pending: readonly NpmApproveStageItem[]
  readonly approved: readonly NpmApproveStageItem[]
  readonly commands: ReadonlyArray<readonly string[]>
  readonly resumeCommand: string
}

export interface NpmApproveDeps {
  readonly readText?: ((filePath: string) => string) | undefined
  readonly fileExists?: ((filePath: string) => boolean) | undefined
  readonly runInteractive?:
    | ((cmd: string, args: readonly string[], cwd: string) => number)
    | undefined
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Approve pending staged npm releases from .cache/vowen/npm-publish/journal.json with interactive 2FA stdio.',
  help: [
    'Usage: pnpm run npm:approve [--dry-run] [--json]',
    '',
    'Options:',
    '  --dry-run   Print planned pnpm stage approve commands without mutating',
    '  --json      Emit machine-readable JSON result',
    '  --describe  Print script description (combine with --json for metadata)',
    '  -h, --help  Show usage and options',
  ].join('\n'),
  category: 'release',
  tags: ['npm', 'approve', 'stage', 'publish', '2fa', 'journal'],
  examples: ['pnpm run npm:approve', 'pnpm run npm:approve --dry-run --json'],
  npmScript: 'npm:approve',
  json: 'native',
  mutates: true,
}

export function journalPathFor(root = REPO_ROOT): string {
  return join(root, '.cache', 'vowen', 'npm-publish', 'journal.json')
}

function defaultRunInteractive(
  cmd: string,
  args: readonly string[],
  cwd: string,
): number {
  const res = spawnSync(cmd, [...args], { cwd, stdio: 'inherit' })
  if (res.error) {
    throw res.error
  }
  return res.status ?? 1
}

function readPendingJournalStages(
  journalPath: string,
  fileExists: (p: string) => boolean,
  readText: (p: string) => string,
): { version?: string; staged: NpmApproveStageItem[] } {
  if (!fileExists(journalPath)) {
    return { staged: [] }
  }
  const parsed = JSON.parse(readText(journalPath)) as {
    targetVersion?: unknown
    staged?: unknown
  }
  const version =
    typeof parsed.targetVersion === 'string' && parsed.targetVersion
      ? parsed.targetVersion
      : undefined
  const staged: NpmApproveStageItem[] = []
  if (Array.isArray(parsed.staged)) {
    for (const item of parsed.staged) {
      if (!item || typeof item !== 'object') {
        continue
      }
      const rec = item as Record<string, unknown>
      if (
        typeof rec.pkg === 'string' &&
        typeof rec.version === 'string' &&
        typeof rec.stageId === 'string' &&
        rec.pkg &&
        rec.version &&
        rec.stageId
      ) {
        staged.push({
          pkg: rec.pkg,
          version: rec.version,
          stageId: rec.stageId,
        })
      }
    }
  }
  return { ...(version ? { version } : {}), staged }
}

export function runNpmApprove(
  options: NpmApproveOptions = {},
  deps: NpmApproveDeps = {},
): NpmApproveResult {
  const root = options.root ?? REPO_ROOT
  const dryRun = Boolean(options.dryRun)
  const fileExists = deps.fileExists ?? existsSync
  const readText = deps.readText ?? (p => readFileSync(p, 'utf8'))
  const runInteractive = deps.runInteractive ?? defaultRunInteractive
  const journalPath = journalPathFor(root)
  const { version, staged } = readPendingJournalStages(
    journalPath,
    fileExists,
    readText,
  )
  const commands = staged.map(item => [
    'pnpm',
    'stage',
    'approve',
    item.stageId,
  ])

  if (staged.length === 0) {
    return {
      ok: true,
      verdict: 'nothing-to-approve',
      dryRun,
      ...(version ? { version } : {}),
      journalPath,
      pending: [],
      approved: [],
      commands: [],
      resumeCommand: 'pnpm run publish:npm',
    }
  }

  if (dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      ...(version ? { version } : {}),
      journalPath,
      pending: staged,
      approved: [],
      commands,
      resumeCommand: 'pnpm run publish:npm',
    }
  }

  const approved: NpmApproveStageItem[] = []
  for (const item of staged) {
    const status = runInteractive(
      'pnpm',
      ['stage', 'approve', item.stageId],
      root,
    )
    if (status !== 0) {
      throw new Error(
        `pnpm stage approve ${item.stageId} (${item.pkg}@${item.version}) exited with status ${status}.`,
      )
    }
    approved.push(item)
  }

  return {
    ok: true,
    verdict: 'approved',
    dryRun: false,
    ...(version ? { version } : {}),
    journalPath,
    pending: staged,
    approved,
    commands,
    resumeCommand: 'pnpm run publish:npm',
  }
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  try {
    const result = runNpmApprove({ root: REPO_ROOT, dryRun: values['dry-run'] })

    if (values.json) {
      process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
      return result.ok ? 0 : 1
    }

    if (result.verdict === 'nothing-to-approve') {
      process.stdout.write(
        `No pending staged packages found in ${result.journalPath}.\n`,
      )
      return 0
    }
    if (result.verdict === 'dry-run') {
      process.stdout.write(
        `Dry-run npm:approve plan (${result.pending.length} pending stage(s)):\n`,
      )
      for (const item of result.pending) {
        process.stdout.write(
          `  - pnpm stage approve ${item.stageId}  # ${item.pkg}@${item.version}\n`,
        )
      }
      return 0
    }
    process.stdout.write(
      `Approved ${result.approved.length} staged package(s). Resume with: ${result.resumeCommand}\n`,
    )
    return 0
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (values.json) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, error: message }, null, 2)}\n`,
      )
      return 1
    }
    throw error
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
