/**
 * @file Journal persistence, validation, version resolution, and stage-ID
 *   extraction helpers for `publish-npm.mts`.
 */

import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import {
  mkdirSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import process from 'node:process'

export interface StagedPackage {
  pkg: string
  version: string
  stageId: string
}

export interface PublishNpmJournal {
  schemaVersion: 1
  coordinatorId: string
  repository: string
  ref: string
  distTag: string
  targetVersion: string
  releaseSha: string
  publishRunId?: number | undefined
  staged?: StagedPackage[] | undefined
  approved?: boolean | undefined
  published?: boolean | undefined
}

const SEMVER_RE = /^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?$/
const STAGE_LINE_RE =
  /\+\s+(@?[a-z0-9._-]+(?:\/[a-z0-9._-]+)?)@([0-9A-Za-z._-]+)\s+\(staged with id ([a-f0-9-]{36})\)/gi
const SHA_40_RE = /^[a-f0-9]{40}$/i
const STAGE_AUTH_ERROR_RE =
  /\b401\b|unauthorized|err_pnpm_stage_registry_error|\be401\b|\beotp\b|\beneedauth\b|one-time password|two-factor|\b2fa\b|not logged in|must be logged in|authentication required/i

export function resolveDistTag(version: string): 'latest' | 'next' {
  const base = version.split('+')[0] ?? version
  return base.includes('-') ? 'next' : 'latest'
}

export function isStageApprovalAuthError(error: unknown): boolean {
  const parts: string[] = []
  if (error instanceof Error) {
    parts.push(error.message)
  } else {
    parts.push(String(error))
  }
  if (error && typeof error === 'object') {
    const rec = error as { stderr?: unknown; stdout?: unknown; code?: unknown }
    for (const field of [rec.stderr, rec.stdout, rec.code]) {
      if (typeof field === 'string') {
        parts.push(field)
      } else if (Buffer.isBuffer(field)) {
        parts.push(field.toString('utf8'))
      }
    }
  }
  return STAGE_AUTH_ERROR_RE.test(parts.join('\n'))
}

export function resolveNextVersion(
  currentVersion: string,
  releaseAs: string | undefined,
): string {
  const match = SEMVER_RE.exec(currentVersion)
  assert(match, `Invalid current version: ${currentVersion}`)
  const major = Number(match[1])
  const minor = Number(match[2])
  const patch = Number(match[3])
  if (!releaseAs || releaseAs === 'patch') {
    return `${major}.${minor}.${patch + 1}`
  }
  if (releaseAs === 'minor') {
    return `${major}.${minor + 1}.0`
  }
  if (releaseAs === 'major') {
    return `${major + 1}.0.0`
  }
  assert(SEMVER_RE.test(releaseAs), `Invalid --release-as target: ${releaseAs}`)
  return releaseAs
}

export function extractStageIds(logText: string): StagedPackage[] {
  const found: StagedPackage[] = []
  const seen = new Set<string>()
  for (const match of logText.matchAll(STAGE_LINE_RE)) {
    const pkg = match[1]!
    const version = match[2]!
    const stageId = match[3]!
    if (!seen.has(pkg)) {
      seen.add(pkg)
      found.push({ pkg, version, stageId })
    }
  }
  return found
}

export function npmPublishJournalPath(cwd = process.cwd()): string {
  return join(cwd, '.cache', 'vowen', 'npm-publish', 'journal.json')
}

function isNonEmptyString(v: unknown): v is string {
  return typeof v === 'string' && v !== ''
}

function isValidStagedList(value: unknown): boolean {
  if (value === undefined) {
    return true
  }
  if (!Array.isArray(value)) {
    return false
  }
  return value.every(item => {
    if (!item || typeof item !== 'object') {
      return false
    }
    const s = item as Record<string, unknown>
    return [s.pkg, s.version, s.stageId].every(isNonEmptyString)
  })
}

function isValidPublishNpmJournal(value: unknown): value is PublishNpmJournal {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const j = value as Record<string, unknown>
  const hasCoreFields =
    j.schemaVersion === 1 &&
    [j.coordinatorId, j.repository, j.ref, j.distTag, j.targetVersion].every(
      isNonEmptyString,
    ) &&
    typeof j.releaseSha === 'string' &&
    SHA_40_RE.test(j.releaseSha)
  const validRunId =
    j.publishRunId === undefined ||
    (typeof j.publishRunId === 'number' &&
      Number.isSafeInteger(j.publishRunId) &&
      j.publishRunId > 0)
  return hasCoreFields && validRunId && isValidStagedList(j.staged)
}

export function readPublishNpmJournal(
  cwd = process.cwd(),
): PublishNpmJournal | undefined {
  const file = npmPublishJournalPath(cwd)
  let raw: string
  try {
    raw = readFileSync(file, 'utf8')
  } catch (error) {
    if ((error as { code?: string })?.code === 'ENOENT') {
      return undefined
    }
    throw error
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(raw) as unknown
  } catch {
    throw new Error(
      'Npm publish journal is malformed; refusing to dispatch again.',
    )
  }
  if (!isValidPublishNpmJournal(parsed)) {
    throw new Error(
      'Npm publish journal is malformed; refusing to dispatch again.',
    )
  }
  return parsed
}

export function writePublishNpmJournal(
  journal: PublishNpmJournal,
  cwd = process.cwd(),
): void {
  if (!isValidPublishNpmJournal(journal)) {
    throw new Error('Refusing to persist a malformed npm publish journal.')
  }
  const file = npmPublishJournalPath(cwd)
  const dir = dirname(file)
  mkdirSync(dir, { recursive: true })
  const tmp = join(dir, `journal.${randomUUID()}.tmp`)
  try {
    writeFileSync(tmp, `${JSON.stringify(journal, null, 2)}\n`, {
      mode: 0o600,
      flag: 'wx',
    })
    renameSync(tmp, file)
  } finally {
    try {
      unlinkSync(tmp)
    } catch {
      // Ignore missing temp file
    }
  }
}

export function archivePublishNpmJournal(
  journal: PublishNpmJournal,
  cwd = process.cwd(),
): string {
  assert(
    journal.published === true,
    'Refusing to archive an unfinished npm publish journal.',
  )
  const file = npmPublishJournalPath(cwd)
  const archiveDir = join(dirname(file), 'completed')
  const archivePath = join(archiveDir, `${journal.coordinatorId}.json`)
  mkdirSync(archiveDir, { recursive: true })
  renameSync(file, archivePath)
  return archivePath
}
