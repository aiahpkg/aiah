import { createHash } from 'node:crypto'
import {
  chmodSync,
  existsSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import path from 'node:path'

import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'

export const SNIPPETS_LOCK_PATH = '.vowen/snippets.lock.json'
const SHA256_RE = /^[0-9a-f]{64}$/

interface SnippetsLockFile {
  schemaVersion?: number
  sources?: Record<string, Record<string, string>>
  files?: Record<string, { sha256?: string; [k: string]: unknown }>
  [k: string]: unknown
}

function sha256File(filePath: string): string {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

export interface SyncSnippetsLockResult {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly lockExists: boolean
  readonly updatedFiles: readonly string[]
  readonly missingFiles: readonly string[]
}

export function syncSnippetsLock(
  root = REPO_ROOT,
  dryRun = false,
): SyncSnippetsLockResult {
  const lockPath = path.resolve(root, SNIPPETS_LOCK_PATH)
  if (!existsSync(lockPath)) {
    return {
      ok: true,
      dryRun,
      lockExists: false,
      updatedFiles: [],
      missingFiles: [],
    }
  }
  const lock = JSON.parse(readFileSync(lockPath, 'utf8')) as SnippetsLockFile
  const files = lock.files ?? {}
  const updatedFiles: string[] = []
  const missingFiles: string[] = []

  for (const [rel, entry] of Object.entries(files)) {
    const abs = path.resolve(root, rel)
    if (!existsSync(abs)) {
      missingFiles.push(rel)
      continue
    }
    const actual = sha256File(abs)
    if (entry?.sha256 !== actual) {
      updatedFiles.push(rel)
      files[rel] = { ...entry, sha256: actual }
    }
  }

  if (updatedFiles.length > 0 && !dryRun) {
    const origMode = statSync(lockPath).mode & 0o777
    const wasReadOnly = (origMode & 0o200) === 0
    if (wasReadOnly) {
      chmodSync(lockPath, origMode | 0o200)
    }
    try {
      lock.files = files
      writeFileSync(lockPath, `${JSON.stringify(lock, null, 2)}\n`, 'utf8')
    } finally {
      if (wasReadOnly) {
        chmodSync(lockPath, origMode)
      }
    }
  }

  return {
    ok: missingFiles.length === 0,
    dryRun,
    lockExists: true,
    updatedFiles,
    missingFiles,
  }
}

function verifySnippetsLockEntries(
  root: string,
  files: Record<string, { sha256?: string; [k: string]: unknown }>,
): { count: number; errors: string[] } {
  const errors: string[] = []
  const entries = Object.entries(files)
  for (const [rel, meta] of entries) {
    const expected = meta?.sha256
    if (typeof expected !== 'string' || !SHA256_RE.test(expected)) {
      errors.push(
        `${SNIPPETS_LOCK_PATH} entry "${rel}" has invalid sha256: ${String(expected ?? '<missing>')}`,
      )
      continue
    }
    const abs = path.resolve(root, rel)
    if (!existsSync(abs)) {
      errors.push(
        `${SNIPPETS_LOCK_PATH} references missing file on disk: ${rel}`,
      )
      continue
    }
    const actual = sha256File(abs)
    if (actual !== expected) {
      errors.push(
        `${SNIPPETS_LOCK_PATH} hash mismatch for ${rel} (lock=${expected.slice(0, 12)}, disk=${actual.slice(0, 12)}); run \`pnpm run check:codify -- --fix\`.`,
      )
    }
  }
  return { count: entries.length, errors }
}

export function checkSnippetsLockSync(root = REPO_ROOT): CodifyCheckResult {
  const lockPath = path.resolve(root, SNIPPETS_LOCK_PATH)
  if (!existsSync(lockPath)) {
    const hasVowenScripts = existsSync(path.resolve(root, '.vowen/scripts'))
    return {
      id: 'snippets-lock-sync',
      ok: !hasVowenScripts,
      summary: hasVowenScripts
        ? `Missing ${SNIPPETS_LOCK_PATH}.`
        : 'No .vowen/snippets.lock.json present; skipped.',
      errors: hasVowenScripts
        ? [`Missing ${SNIPPETS_LOCK_PATH} while .vowen/scripts/ is present.`]
        : [],
    }
  }

  let parsed: SnippetsLockFile
  try {
    parsed = JSON.parse(readFileSync(lockPath, 'utf8')) as SnippetsLockFile
  } catch (error) {
    return {
      id: 'snippets-lock-sync',
      ok: false,
      summary: `Invalid JSON in ${SNIPPETS_LOCK_PATH}.`,
      errors: [
        `Failed to parse ${SNIPPETS_LOCK_PATH}: ${error instanceof Error ? error.message : String(error)}`,
      ],
    }
  }

  const files = parsed.files
  if (!files || typeof files !== 'object' || Array.isArray(files)) {
    return {
      id: 'snippets-lock-sync',
      ok: false,
      summary: `${SNIPPETS_LOCK_PATH} is missing a valid "files" map.`,
      errors: [`${SNIPPETS_LOCK_PATH} must contain a "files" object.`],
    }
  }

  const { count, errors } = verifySnippetsLockEntries(root, files)
  return {
    id: 'snippets-lock-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All ${count} file SHA-256 hash(es) in ${SNIPPETS_LOCK_PATH} match disk.`
        : `${errors.length} ${SNIPPETS_LOCK_PATH} hash mismatch(es).`,
    errors,
  }
}
