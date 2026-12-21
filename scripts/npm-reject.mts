import { spawnSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
} from 'node:fs'
import path, { join } from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { journalPathFor } from './npm-approve.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface NpmRejectStageItem {
  readonly pkg: string
  readonly version: string
  readonly stageId: string
}

export interface NpmRejectOptions {
  readonly root?: string | undefined
  readonly dryRun?: boolean | undefined
  readonly clearJournal?: boolean | undefined
  readonly keepJournal?: boolean | undefined
  readonly json?: boolean | undefined
  readonly now?: (() => Date) | undefined
}

export interface NpmRejectResult {
  readonly ok: boolean
  readonly verdict:
    | 'rejected'
    | 'dry-run'
    | 'nothing-to-reject'
    | 'unauthenticated'
    | 'error'
  readonly dryRun: boolean
  readonly version?: string | undefined
  readonly journalPath: string
  readonly journalAction: 'archived' | 'cleared' | 'kept' | 'none'
  readonly archivedJournalPath?: string | undefined
  readonly pending: readonly NpmRejectStageItem[]
  readonly rejected: readonly NpmRejectStageItem[]
  readonly commands: ReadonlyArray<readonly string[]>
  readonly guidance?: string | undefined
  readonly error?: string | undefined
}

export interface NpmRejectDeps {
  readonly readText?: ((filePath: string) => string) | undefined
  readonly fileExists?: ((filePath: string) => boolean) | undefined
  readonly runInteractive?:
    | ((
        cmd: string,
        args: readonly string[],
        cwd: string,
      ) => { status: number; output?: string | undefined })
    | undefined
  readonly archiveFile?:
    | ((fromPath: string, toPath: string) => void)
    | undefined
  readonly removeFile?: ((filePath: string) => void) | undefined
}

const AUTH_ERROR_RE =
  /\b401\b|unauthorized|err_pnpm_stage_registry_error|\be401\b|\beneedauth\b|one-time password|not logged in|must be logged in|authentication/i

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Reject pending staged npm releases from .cache/vowen/npm-publish/journal.json with interactive stdio, clean 401 guidance, and journal archiving/clearing.',
  help: [
    'Usage: pnpm run npm:reject [--clear-journal] [--keep-journal] [--dry-run] [--json]',
    '',
    'Options:',
    '  --clear-journal  Delete the publish journal after rejecting instead of archiving it',
    '  --keep-journal   Keep the publish journal untouched after rejecting',
    '  --dry-run        Print planned pnpm stage reject commands and journal action without mutating',
    '  --json           Emit machine-readable JSON result',
    '  --describe       Print script description (combine with --json for metadata)',
    '  -h, --help       Show usage and options',
  ].join('\n'),
  category: 'release',
  tags: ['npm', 'reject', 'stage', 'publish', 'abort', 'journal'],
  examples: [
    'pnpm run npm:reject -- --dry-run --json',
    'pnpm run npm:reject',
    'pnpm run npm:reject -- --clear-journal',
  ],
  npmScript: 'npm:reject',
  json: 'native',
  mutates: true,
}

function defaultRunInteractive(
  cmd: string,
  args: readonly string[],
  cwd: string,
  jsonMode = false,
): { status: number; output?: string | undefined } {
  const res = spawnSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['inherit', 'pipe', 'pipe'],
  })
  const stdout = res.stdout ?? ''
  const stderr = res.stderr ?? ''
  if (stdout) {
    ;(jsonMode ? process.stderr : process.stdout).write(stdout)
  }
  if (stderr) {
    process.stderr.write(stderr)
  }
  if (res.error) {
    return { status: 1, output: res.error.message }
  }
  const combined = `${stderr}\n${stdout}`.trim()
  return {
    status: res.status ?? 1,
    ...(combined ? { output: combined } : {}),
  }
}

function defaultArchiveFile(fromPath: string, toPath: string): void {
  mkdirSync(path.dirname(toPath), { recursive: true })
  renameSync(fromPath, toPath)
}

function defaultRemoveFile(filePath: string): void {
  rmSync(filePath, { force: true })
}

function parseStageItem(item: unknown): NpmRejectStageItem | undefined {
  if (!item || typeof item !== 'object') {
    return undefined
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
    return { pkg: rec.pkg, version: rec.version, stageId: rec.stageId }
  }
  return undefined
}

function readPendingJournalStages(
  journalPath: string,
  fileExists: (p: string) => boolean,
  readText: (p: string) => string,
): {
  exists: boolean
  version?: string
  staged: NpmRejectStageItem[]
  parseError?: string
} {
  if (!fileExists(journalPath)) {
    return { exists: false, staged: [] }
  }
  let parsed: { targetVersion?: unknown; staged?: unknown }
  try {
    parsed = JSON.parse(readText(journalPath)) as {
      targetVersion?: unknown
      staged?: unknown
    }
  } catch (error) {
    return {
      exists: true,
      staged: [],
      parseError: `Failed to parse publish journal ${journalPath}: ${error instanceof Error ? error.message : String(error)}`,
    }
  }
  const version =
    typeof parsed.targetVersion === 'string' && parsed.targetVersion
      ? parsed.targetVersion
      : undefined
  const staged = Array.isArray(parsed.staged)
    ? parsed.staged
        .map(parseStageItem)
        .filter((item): item is NpmRejectStageItem => item !== undefined)
    : []
  return { exists: true, ...(version ? { version } : {}), staged }
}

function buildArchivePath(
  journalPath: string,
  version: string | undefined,
  now: Date,
): string {
  const stamp = now.toISOString().replaceAll(/[:.]/g, '-')
  const verLabel = version ? `v${version}-` : ''
  return join(
    path.dirname(journalPath),
    'archive',
    `journal-rejected-${verLabel}${stamp}.json`,
  )
}

function resolveJournalAction(
  options: NpmRejectOptions,
): 'archived' | 'cleared' | 'kept' {
  if (options.keepJournal && options.clearJournal) {
    throw new Error(
      'Flags --clear-journal and --keep-journal are mutually exclusive.',
    )
  }
  if (options.keepJournal) {
    return 'kept'
  }
  if (options.clearJournal) {
    return 'cleared'
  }
  return 'archived'
}

function rejectPendingStages(
  staged: readonly NpmRejectStageItem[],
  root: string,
  runInteractive: NonNullable<NpmRejectDeps['runInteractive']>,
): {
  rejected: NpmRejectStageItem[]
  failed?: { item: NpmRejectStageItem; status: number; output: string }
} {
  const rejected: NpmRejectStageItem[] = []
  for (const item of staged) {
    const outcome = runInteractive(
      'pnpm',
      ['stage', 'reject', item.stageId],
      root,
    )
    if (outcome.status !== 0) {
      return {
        rejected,
        failed: { item, status: outcome.status, output: outcome.output ?? '' },
      }
    }
    rejected.push(item)
  }
  return { rejected }
}

function buildRejectFailureResult(params: {
  failed: { item: NpmRejectStageItem; status: number; output: string }
  version?: string | undefined
  journalPath: string
  pending: readonly NpmRejectStageItem[]
  rejected: readonly NpmRejectStageItem[]
  commands: ReadonlyArray<readonly string[]>
}): NpmRejectResult {
  const { item, status, output } = params.failed
  const isAuth = AUTH_ERROR_RE.test(output)
  return {
    ok: false,
    verdict: isAuth ? 'unauthenticated' : 'error',
    dryRun: false,
    ...(params.version ? { version: params.version } : {}),
    journalPath: params.journalPath,
    journalAction: 'kept',
    pending: params.pending,
    rejected: params.rejected,
    commands: params.commands,
    guidance: isAuth
      ? 'Unauthenticated for npm stage registry (401 Unauthorized). Run `npm login` and retry `pnpm run npm:reject`, or reject the pending stages in the npm web UI.'
      : 'If pnpm returned 401 Unauthorized, run `npm login` and retry `pnpm run npm:reject`. Journal was preserved so no stage IDs were lost.',
    error: `pnpm stage reject ${item.stageId} (${item.pkg}@${item.version}) exited with status ${status}.${output ? ` ${output.split('\n')[0]}` : ''}`,
  }
}

function resolveNpmRejectDeps(deps: NpmRejectDeps, jsonMode: boolean) {
  return {
    fileExists: deps.fileExists ?? existsSync,
    readText: deps.readText ?? ((p: string) => readFileSync(p, 'utf8')),
    runInteractive:
      deps.runInteractive ??
      ((cmd: string, args: readonly string[], cwd: string) =>
        defaultRunInteractive(cmd, args, cwd, jsonMode)),
    archiveFile: deps.archiveFile ?? defaultArchiveFile,
    removeFile: deps.removeFile ?? defaultRemoveFile,
  }
}

function finalizeRejectedJournal(
  journalAction: 'archived' | 'cleared' | 'kept',
  journalPath: string,
  archivedJournalPath: string | undefined,
  deps: ReturnType<typeof resolveNpmRejectDeps>,
): void {
  if (journalAction === 'archived' && archivedJournalPath) {
    deps.archiveFile(journalPath, archivedJournalPath)
  } else if (journalAction === 'cleared') {
    deps.removeFile(journalPath)
  }
}

export function runNpmReject(
  options: NpmRejectOptions = {},
  deps: NpmRejectDeps = {},
): NpmRejectResult {
  const root = options.root ?? REPO_ROOT
  const dryRun = Boolean(options.dryRun)
  const resolved = resolveNpmRejectDeps(deps, Boolean(options.json))
  const journalAction = resolveJournalAction(options)
  const journalPath = journalPathFor(root)
  const { exists, version, staged, parseError } = readPendingJournalStages(
    journalPath,
    resolved.fileExists,
    resolved.readText,
  )
  if (parseError) {
    return {
      ok: false,
      verdict: 'error',
      dryRun,
      journalPath,
      journalAction: 'kept',
      pending: [],
      rejected: [],
      commands: [],
      error: parseError,
    }
  }
  const commands = staged.map(item => ['pnpm', 'stage', 'reject', item.stageId])
  const versionField = version ? { version } : {}

  if (!exists || staged.length === 0) {
    return {
      ok: true,
      verdict: 'nothing-to-reject',
      dryRun,
      ...versionField,
      journalPath,
      journalAction: 'none',
      pending: [],
      rejected: [],
      commands: [],
    }
  }

  const archivedJournalPath =
    journalAction === 'archived'
      ? buildArchivePath(
          journalPath,
          version,
          (options.now ?? (() => new Date()))(),
        )
      : undefined
  const archiveField = archivedJournalPath ? { archivedJournalPath } : {}

  if (dryRun) {
    return {
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
      ...versionField,
      journalPath,
      journalAction,
      ...archiveField,
      pending: staged,
      rejected: [],
      commands,
    }
  }

  const outcome = rejectPendingStages(staged, root, resolved.runInteractive)
  if (outcome.failed) {
    return buildRejectFailureResult({
      failed: outcome.failed,
      version,
      journalPath,
      pending: staged,
      rejected: outcome.rejected,
      commands,
    })
  }

  finalizeRejectedJournal(
    journalAction,
    journalPath,
    archivedJournalPath,
    resolved,
  )

  return {
    ok: true,
    verdict: 'rejected',
    dryRun: false,
    ...versionField,
    journalPath,
    journalAction,
    ...archiveField,
    pending: staged,
    rejected: outcome.rejected,
    commands,
  }
}

function main(): number {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const wantsJson = args.includes('--json')
  try {
    const { values } = parseArgs({
      args,
      options: {
        'clear-journal': { type: 'boolean', default: false },
        'keep-journal': { type: 'boolean', default: false },
        'dry-run': { type: 'boolean', default: false },
        json: { type: 'boolean', default: false },
      },
      strict: true,
      allowPositionals: false,
    })

    const result = runNpmReject({
      root: REPO_ROOT,
      dryRun: values['dry-run'],
      clearJournal: values['clear-journal'],
      keepJournal: values['keep-journal'],
      json: values.json,
    })

    if (values.json) {
      process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
      return result.ok ? 0 : 1
    }

    if (result.verdict === 'nothing-to-reject') {
      process.stdout.write(
        `No pending staged packages found in ${result.journalPath}.\n`,
      )
      return 0
    }
    if (result.verdict === 'dry-run') {
      process.stdout.write(
        `Dry-run npm:reject plan (${result.pending.length} pending stage(s), journal -> ${result.journalAction}):\n`,
      )
      for (const item of result.pending) {
        process.stdout.write(
          `  - pnpm stage reject ${item.stageId}  # ${item.pkg}@${item.version}\n`,
        )
      }
      if (result.archivedJournalPath) {
        process.stdout.write(
          `  - archive journal -> ${result.archivedJournalPath}\n`,
        )
      }
      return 0
    }
    if (!result.ok) {
      process.stderr.write(`✗ ${result.error ?? 'npm:reject failed.'}\n`)
      if (result.guidance) {
        process.stderr.write(`  Hint: ${result.guidance}\n`)
      }
      return 1
    }
    process.stdout.write(
      `Rejected ${result.rejected.length} staged package(s) (journal ${result.journalAction}${result.archivedJournalPath ? `: ${result.archivedJournalPath}` : ''}).\n`,
    )
    return 0
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (wantsJson) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, verdict: 'error', error: message }, null, 2)}\n`,
      )
      return 1
    }
    throw error
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
