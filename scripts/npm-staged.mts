import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface MergedStagedPackage {
  readonly pkg: string
  readonly version: string
  readonly stageId: string
  readonly source: 'journal' | 'registry' | 'both'
}

export interface NpmStagedReport {
  readonly ok: boolean
  readonly registryStatus: 'ok' | 'unauthenticated' | 'error'
  readonly registryMessage?: string | undefined
  readonly journalExists: boolean
  readonly journalPath: string
  readonly targetVersion?: string | undefined
  readonly staged: readonly MergedStagedPackage[]
}

export interface NpmStagedDeps {
  readonly readText?: ((filePath: string) => string) | undefined
  readonly fileExists?: ((filePath: string) => boolean) | undefined
  readonly run?:
    | ((cmd: string, args: readonly string[], cwd: string) => string)
    | undefined
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Merge local publish journal pending stages with live pnpm stage list (with graceful 401 handling).',
  help: [
    'Usage: pnpm run npm:staged [--json]',
    '',
    'Options:',
    '  --json      Emit machine-readable JSON report',
    '  --describe  Print script description (combine with --json for metadata)',
    '  -h, --help  Show usage and options',
  ].join('\n'),
  category: 'release',
  tags: ['npm', 'stage', 'staged', 'publish', 'approve', 'journal'],
  examples: ['pnpm run npm:staged', 'pnpm run npm:staged --json'],
  npmScript: 'npm:staged',
  json: 'native',
  mutates: false,
}

const AUTH_ERROR_RE =
  /\b401\b|unauthorized|err_pnpm_stage_registry_error|\be401\b|\beneedauth\b|one-time password|not logged in|must be logged in|authentication/i
const UUID_RE = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i
const PKG_AT_VER_RE =
  /(@?[a-z0-9._-]+(?:\/[a-z0-9._-]+)?)@([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)/i

function extractErrorText(error: unknown): string {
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

function parseSingleStageRow(
  row: unknown,
): { pkg: string; version: string; stageId: string } | undefined {
  if (!row || typeof row !== 'object') {
    return undefined
  }
  const rec = row as Record<string, unknown>
  const stageId = String(rec.id ?? rec.stageId ?? '')
  const pkg = String(rec.name ?? rec.pkg ?? rec.package ?? '')
  const version = String(rec.version ?? '')
  return stageId && pkg && version ? { pkg, version, stageId } : undefined
}

function parseJsonStageRows(
  trimmed: string,
): Array<{ pkg: string; version: string; stageId: string }> {
  if (!trimmed.startsWith('[') && !trimmed.startsWith('{')) {
    return []
  }
  try {
    const parsed = JSON.parse(trimmed) as unknown
    const rows = Array.isArray(parsed)
      ? parsed
      : parsed &&
          typeof parsed === 'object' &&
          Array.isArray((parsed as { stages?: unknown }).stages)
        ? (parsed as { stages: unknown[] }).stages
        : []
    const result: Array<{ pkg: string; version: string; stageId: string }> = []
    for (const row of rows) {
      const item = parseSingleStageRow(row)
      if (item) {
        result.push(item)
      }
    }
    return result
  } catch {
    return []
  }
}

export function parsePnpmStageList(
  output: string,
): Array<{ pkg: string; version: string; stageId: string }> {
  const trimmed = output.trim()
  if (!trimmed) {
    return []
  }
  const fromJson = parseJsonStageRows(trimmed)
  if (fromJson.length > 0) {
    return fromJson
  }

  const found: Array<{ pkg: string; version: string; stageId: string }> = []
  const seen = new Set<string>()
  for (const line of trimmed.split(/\r?\n/)) {
    const uuidMatch = UUID_RE.exec(line)
    if (!uuidMatch) {
      continue
    }
    const stageId = uuidMatch[0]
    if (seen.has(stageId)) {
      continue
    }
    const pkgMatch = PKG_AT_VER_RE.exec(line)
    seen.add(stageId)
    found.push({
      pkg: pkgMatch?.[1] ?? 'unknown',
      version: pkgMatch?.[2] ?? 'unknown',
      stageId,
    })
  }
  return found
}

function readJournalStages(
  journalPath: string,
  fileExists: (p: string) => boolean,
  readText: (p: string) => string,
): {
  exists: boolean
  targetVersion?: string
  staged: Array<{ pkg: string; version: string; stageId: string }>
} {
  if (!fileExists(journalPath)) {
    return { exists: false, staged: [] }
  }
  try {
    const parsed = JSON.parse(readText(journalPath)) as {
      targetVersion?: unknown
      staged?: unknown
    }
    const targetVersion =
      typeof parsed.targetVersion === 'string' && parsed.targetVersion
        ? parsed.targetVersion
        : undefined
    const staged: Array<{ pkg: string; version: string; stageId: string }> = []
    if (Array.isArray(parsed.staged)) {
      for (const item of parsed.staged) {
        if (!item || typeof item !== 'object') {
          continue
        }
        const rec = item as Record<string, unknown>
        if (
          typeof rec.pkg === 'string' &&
          typeof rec.version === 'string' &&
          typeof rec.stageId === 'string'
        ) {
          staged.push({
            pkg: rec.pkg,
            version: rec.version,
            stageId: rec.stageId,
          })
        }
      }
    }
    return {
      exists: true,
      ...(targetVersion ? { targetVersion } : {}),
      staged,
    }
  } catch {
    return { exists: true, staged: [] }
  }
}

function queryLiveRegistryStages(
  run: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): {
  status: 'ok' | 'unauthenticated' | 'error'
  message?: string | undefined
  stages: Array<{ pkg: string; version: string; stageId: string }>
} {
  try {
    return {
      status: 'ok',
      stages: parsePnpmStageList(run('pnpm', ['stage', 'list'], root)),
    }
  } catch (error) {
    const text = extractErrorText(error)
    if (AUTH_ERROR_RE.test(text)) {
      return {
        status: 'unauthenticated',
        message:
          'Unauthenticated for npm stage registry (401 Unauthorized); run `npm login` or inspect local journal stages below.',
        stages: [],
      }
    }
    return {
      status: 'error',
      message: text.split('\n')[0] || 'pnpm stage list failed.',
      stages: [],
    }
  }
}

function mergeStagedLists(
  journalStages: ReadonlyArray<{
    pkg: string
    version: string
    stageId: string
  }>,
  registryStages: ReadonlyArray<{
    pkg: string
    version: string
    stageId: string
  }>,
): MergedStagedPackage[] {
  const byId = new Map<string, MergedStagedPackage>()
  for (const item of journalStages) {
    byId.set(item.stageId, { ...item, source: 'journal' })
  }
  for (const item of registryStages) {
    const existing = byId.get(item.stageId)
    if (existing) {
      byId.set(item.stageId, {
        pkg: existing.pkg !== 'unknown' ? existing.pkg : item.pkg,
        version:
          existing.version !== 'unknown' ? existing.version : item.version,
        stageId: item.stageId,
        source: 'both',
      })
    } else {
      byId.set(item.stageId, { ...item, source: 'registry' })
    }
  }
  return [...byId.values()]
}

export function collectNpmStaged(
  options: { readonly root?: string | undefined } = {},
  deps: NpmStagedDeps = {},
): NpmStagedReport {
  const root = options.root ?? REPO_ROOT
  const fileExists = deps.fileExists ?? existsSync
  const readText = deps.readText ?? (p => readFileSync(p, 'utf8'))
  const run =
    deps.run ??
    ((cmd, args, cwd) =>
      execFileSync(cmd, [...args], {
        cwd,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
        timeout: 15_000,
      }))
  const journalPath = join(
    root,
    '.cache',
    'vowen',
    'npm-publish',
    'journal.json',
  )
  const journal = readJournalStages(journalPath, fileExists, readText)
  const live = queryLiveRegistryStages(run, root)
  const staged = mergeStagedLists(journal.staged, live.stages)

  return {
    ok: live.status !== 'error',
    registryStatus: live.status,
    ...(live.message ? { registryMessage: live.message } : {}),
    journalExists: journal.exists,
    journalPath,
    ...(journal.targetVersion ? { targetVersion: journal.targetVersion } : {}),
    staged,
  }
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = collectNpmStaged({ root: REPO_ROOT })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  if (report.registryMessage) {
    process.stdout.write(`Registry: ${report.registryMessage}\n`)
  }
  process.stdout.write(
    `Journal:  ${report.journalExists ? `ACTIVE (${report.journalPath}${report.targetVersion ? `, v${report.targetVersion}` : ''})` : 'none'}\n`,
  )
  if (report.staged.length === 0) {
    process.stdout.write('Staged:   none\n')
  } else {
    process.stdout.write(`Staged (${report.staged.length}):\n`)
    for (const item of report.staged) {
      process.stdout.write(
        `  - ${item.pkg}@${item.version}  ${item.stageId}  [${item.source}]\n`,
      )
    }
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
