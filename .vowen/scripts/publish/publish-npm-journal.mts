/**
 * @file Journal persistence, validation, version resolution, and stage-ID
 *   extraction helpers for `publish-npm.mts`.
 */

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import {
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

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

export interface PublishNpmArgs {
  releaseAs?: string | undefined
  dryRun: boolean
  json: boolean
  repo: string
  ref: string
}

export interface ManifestWritePlan {
  path: string
  original: string
  next: string
}

export interface ManifestDeps {
  readText: (filePath: string) => string
  writeText: (filePath: string, content: string) => void
}

export function resolveDefaultRepo(root = process.cwd()): string {
  try {
    const pkgPath = join(root, 'package.json')
    if (existsSync(pkgPath)) {
      const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as {
        repository?: string | { url?: string }
      }
      const rawUrl =
        typeof pkg.repository === 'string'
          ? pkg.repository
          : pkg.repository?.url
      if (rawUrl) {
        const match = rawUrl.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
        if (match?.[1]) {
          return match[1]
        }
      }
    }
  } catch {
    // Fall back to git remote
  }
  try {
    const url = execFileSync('git', ['config', '--get', 'remote.origin.url'], {
      cwd: root,
      encoding: 'utf8',
    }).trim()
    const match = url.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
    if (match?.[1]) {
      return match[1]
    }
  } catch {
    // Ignore
  }
  return ''
}

export function discoverPublishablePackages(
  readText: (filePath: string) => string,
  root = process.cwd(),
): Array<{ path: string; name: string }> {
  const candidates = ['package.json']
  const packagesDir = join(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, {
      withFileTypes: true,
    }).toSorted((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isDirectory()) {
        candidates.push(`packages/${entry.name}/package.json`)
      }
    }
  }
  const found: Array<{ path: string; name: string }> = []
  for (const pkgPath of candidates) {
    try {
      const parsed = JSON.parse(readText(pkgPath)) as {
        name?: string
        private?: boolean
      }
      if (parsed.name && !parsed.private) {
        found.push({ path: pkgPath, name: parsed.name })
      }
    } catch {
      // Ignore missing or unreadable package.json
    }
  }
  return found
}

export function parsePublishNpmArgs(argv: readonly string[]): PublishNpmArgs {
  const args = argv.filter(arg => arg !== '--')
  const { values } = parseArgs({
    args,
    options: {
      'release-as': { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    allowPositionals: false,
    strict: true,
  })
  return {
    ...(values['release-as'] !== undefined
      ? { releaseAs: values['release-as'] }
      : {}),
    dryRun: values['dry-run'],
    json: values.json,
    repo: resolveDefaultRepo(),
    ref: 'main',
  }
}

function detectJsonIndent(raw: string): string | number {
  const match = /\r?\n([ \t]+)"/.exec(raw)
  return match?.[1] ?? 2
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function extractStreamText(field: unknown): string {
  if (typeof field === 'string') {
    return field.trim()
  }
  if (Buffer.isBuffer(field)) {
    return field.toString('utf8').trim()
  }
  return ''
}

export function formatErrorMessage(error: unknown): string {
  const base = error instanceof Error ? error.message : String(error)
  if (!error || typeof error !== 'object') {
    return base
  }
  const rec = error as { stderr?: unknown; stdout?: unknown }
  const details: string[] = []
  for (const field of [rec.stderr, rec.stdout]) {
    const text = extractStreamText(field)
    if (text && !base.includes(text)) {
      details.push(text)
    }
  }
  return details.length > 0 ? `${base}\n${details.join('\n')}` : base
}

function readOptionalText(
  deps: Pick<ManifestDeps, 'readText'>,
  filePath: string,
): string | undefined {
  try {
    const content = deps.readText(filePath)
    return typeof content === 'string' && content.trim().length > 0
      ? content
      : undefined
  } catch {
    return undefined
  }
}

export function planManifestUpdates(
  deps: Pick<ManifestDeps, 'readText'>,
  packages: Array<{ path: string; name: string }>,
  nextVersion: string,
): ManifestWritePlan[] {
  const packageNames = new Set(packages.map(p => p.name))
  const plans: ManifestWritePlan[] = []
  for (const { path: pkgPath } of packages) {
    const original = deps.readText(pkgPath)
    const parsed: unknown = JSON.parse(original)
    assert(isPlainRecord(parsed), `Invalid ${pkgPath}: expected a JSON object.`)
    const pkg = parsed as {
      version: string
      dependencies?: Record<string, string>
    }
    let changed = pkg.version !== nextVersion
    pkg.version = nextVersion
    if (pkg.dependencies) {
      for (const depName of Object.keys(pkg.dependencies)) {
        const range = pkg.dependencies[depName]
        if (
          packageNames.has(depName) &&
          typeof range === 'string' &&
          !range.startsWith('workspace:') &&
          range !== nextVersion
        ) {
          pkg.dependencies[depName] = nextVersion
          changed = true
        }
      }
    }
    if (changed) {
      const next = `${JSON.stringify(pkg, null, detectJsonIndent(original))}\n`
      plans.push({ path: pkgPath, original, next })
    }
  }
  const rawRelease = readOptionalText(deps, '.config/release.json')
  if (rawRelease !== undefined) {
    const parsedRelease: unknown = JSON.parse(rawRelease)
    assert(
      isPlainRecord(parsedRelease),
      'Invalid .config/release.json: expected a JSON object.',
    )
    const releaseCfg = parsedRelease as {
      tag?: string
      [key: string]: unknown
    }
    const nextTag = `v${nextVersion}`
    if (releaseCfg.tag !== nextTag) {
      releaseCfg.tag = nextTag
      plans.push({
        path: '.config/release.json',
        original: rawRelease,
        next: `${JSON.stringify(releaseCfg, null, detectJsonIndent(rawRelease))}\n`,
      })
    }
  }
  return plans
}

export function applyManifestPlans(
  deps: Pick<ManifestDeps, 'writeText'>,
  plans: readonly ManifestWritePlan[],
  originals: Map<string, string>,
): string[] {
  const updatedPaths: string[] = []
  for (const plan of plans) {
    if (!originals.has(plan.path)) {
      originals.set(plan.path, plan.original)
    }
    deps.writeText(plan.path, plan.next)
    updatedPaths.push(plan.path)
  }
  return updatedPaths
}
