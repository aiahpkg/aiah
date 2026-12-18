import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export type ReleaseVerdict =
  | 'journal-in-progress'
  | 'version-drift'
  | 'ready-to-publish'
  | 'bump-needed'
  | 'bump-optional'
  | 'up-to-date'
  | 'offline'

export interface PackageReleaseStatus {
  readonly name: string
  readonly path: string
  readonly localVersion: string
  readonly registryVersion: string | null
  readonly registryError?: string | undefined
}

export interface ReleaseStatusReport {
  readonly ok: boolean
  readonly verdict: ReleaseVerdict
  readonly summary: string
  readonly rootVersion: string
  readonly releaseTag: string | null
  readonly latestGitTag: string | null
  readonly latestRemoteTag: string | null
  readonly remoteTagExists: boolean
  readonly remoteTagAhead: boolean
  readonly commitsSinceTag: number
  readonly srcCommitsSinceTag: number
  readonly nonSrcCommitsSinceTag: number
  readonly recentCommits: readonly string[]
  readonly srcCommits: readonly string[]
  readonly nonSrcCommits: readonly string[]
  readonly packages: readonly PackageReleaseStatus[]
  readonly journal: {
    readonly exists: boolean
    readonly path: string
    readonly targetVersion?: string | undefined
    readonly pendingStages?: number | undefined
  }
  readonly driftErrors: readonly string[]
}

export interface ReleaseStatusDeps {
  readonly fetchRegistryVersion?:
    | ((pkgName: string) => Promise<string | null>)
    | undefined
  readonly runGit?:
    | ((args: readonly string[], cwd: string) => string)
    | undefined
}

interface ParsedSemver {
  readonly major: number
  readonly minor: number
  readonly patch: number
  readonly prerelease: readonly string[]
}

const SEMVER_PARSE_RE =
  /^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/
const SRC_RELEASE_PATHS = ['src/', 'packages/'] as const

function parseSemver(raw: string): ParsedSemver | undefined {
  const match = SEMVER_PARSE_RE.exec(raw.trim())
  if (!match) {
    return undefined
  }
  return {
    major: Number(match[1]),
    minor: Number(match[2]),
    patch: Number(match[3]),
    prerelease: match[4] ? match[4].split('.') : [],
  }
}

function isValidSemver(raw: string): boolean {
  return parseSemver(raw) !== undefined
}

function compareIdentifiers(a: string, b: string): number {
  const aNum = /^\d+$/.test(a)
  const bNum = /^\d+$/.test(b)
  if (aNum && bNum) {
    return Number(a) - Number(b)
  }
  if (aNum !== bNum) {
    return aNum ? -1 : 1
  }
  return a < b ? -1 : a > b ? 1 : 0
}

function compareSemver(aRaw: string, bRaw: string): number {
  const a = parseSemver(aRaw)
  const b = parseSemver(bRaw)
  if (!a || !b) {
    return aRaw.localeCompare(bRaw)
  }
  if (a.major !== b.major) {
    return a.major - b.major
  }
  if (a.minor !== b.minor) {
    return a.minor - b.minor
  }
  if (a.patch !== b.patch) {
    return a.patch - b.patch
  }
  if (a.prerelease.length === 0 && b.prerelease.length === 0) {
    return 0
  }
  if (a.prerelease.length === 0) {
    return 1
  }
  if (b.prerelease.length === 0) {
    return -1
  }
  const len = Math.max(a.prerelease.length, b.prerelease.length)
  for (let i = 0; i < len; i += 1) {
    const ai = a.prerelease[i]
    const bi = b.prerelease[i]
    if (ai === undefined) {
      return -1
    }
    if (bi === undefined) {
      return 1
    }
    const diff = compareIdentifiers(ai, bi)
    if (diff !== 0) {
      return diff
    }
  }
  return 0
}

function semverGt(a: string, b: string): boolean {
  return compareSemver(a, b) > 0
}

function semverLt(a: string, b: string): boolean {
  return compareSemver(a, b) < 0
}

function defaultRunGit(args: readonly string[], cwd: string): string {
  return execFileSync('git', [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  }).trim()
}

async function defaultFetchRegistryVersion(
  pkgName: string,
): Promise<string | null> {
  const encoded = encodeURIComponent(pkgName).replace('%2F', '/')
  const url = `https://registry.npmjs.org/${encoded}/latest`
  const response = await fetch(url, {
    headers: { accept: 'application/json' },
    signal: AbortSignal.timeout(10_000),
  })
  if (response.status === 404) {
    return null
  }
  if (!response.ok) {
    throw new Error(`npm registry returned HTTP ${response.status}`)
  }
  const data = (await response.json()) as { version?: unknown }
  return typeof data.version === 'string' ? data.version : null
}

function discoverPublishableManifests(
  root: string,
): Array<{ name: string; relPath: string; version: string }> {
  const result: Array<{ name: string; relPath: string; version: string }> = []
  const rootPkgPath = path.join(root, 'package.json')
  const rootPkg = JSON.parse(readFileSync(rootPkgPath, 'utf8')) as {
    name?: string
    version?: string
    private?: boolean
  }
  if (rootPkg.name && rootPkg.version && rootPkg.private !== true) {
    result.push({
      name: rootPkg.name,
      relPath: 'package.json',
      version: rootPkg.version,
    })
  }
  const packagesDir = path.join(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, {
      withFileTypes: true,
    }).toSorted((a, b) => a.name.localeCompare(b.name))) {
      if (!entry.isDirectory()) {
        continue
      }
      const relPath = `packages/${entry.name}/package.json`
      const fullPath = path.join(root, relPath)
      if (!existsSync(fullPath)) {
        continue
      }
      const pkg = JSON.parse(readFileSync(fullPath, 'utf8')) as {
        name?: string
        version?: string
        private?: boolean
      }
      if (pkg.name && pkg.version && pkg.private !== true) {
        result.push({ name: pkg.name, relPath, version: pkg.version })
      }
    }
  }
  return result
}

function readReleaseConfigTag(root: string): string | null {
  const releasePath = path.join(root, '.config/release.json')
  if (!existsSync(releasePath)) {
    return null
  }
  const parsed = JSON.parse(readFileSync(releasePath, 'utf8')) as {
    tag?: unknown
  }
  return typeof parsed.tag === 'string' ? parsed.tag : null
}

export function parseRemoteSemverTagMap(
  lsRemoteOutput: string,
): Map<string, string> {
  const tagMap = new Map<string, string>()
  for (const rawLine of lsRemoteOutput.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line) {
      continue
    }
    const match =
      /^([0-9a-f]{7,40})\s+refs\/tags\/(v?\d+\.\d+\.\d+(?:[-+][^\s^]+)?)(\^\{\})?$/i.exec(
        line,
      )
    const sha = match?.[1]
    const tag = match?.[2]
    const peeled = Boolean(match?.[3])
    if (sha && tag && isValidSemver(tag) && (peeled || !tagMap.has(tag))) {
      tagMap.set(tag, sha)
    }
  }
  return tagMap
}

export function parseRemoteSemverTags(lsRemoteOutput: string): string[] {
  return [...parseRemoteSemverTagMap(lsRemoteOutput).keys()].toSorted((a, b) =>
    compareSemver(b, a),
  )
}

function readLatestLocalSemverTag(
  root: string,
  runGit: (args: readonly string[], cwd: string) => string,
): string | null {
  try {
    const tag = runGit(
      ['describe', '--tags', '--abbrev=0', '--match', 'v[0-9]*'],
      root,
    )
    if (tag) {
      return tag
    }
  } catch {
    // Fall back to unfiltered tag lookup when no v* tags match.
  }
  try {
    const tag = runGit(['describe', '--tags', '--abbrev=0'], root)
    return tag || null
  } catch {
    return null
  }
}

function inspectRemoteTags(
  root: string,
  offline: boolean,
  rootVersion: string,
  latestGitTag: string | null,
  runGit: (args: readonly string[], cwd: string) => string,
): {
  latestRemoteTag: string | null
  latestRemoteTagSha: string | null
  remoteTagExists: boolean
  remoteTagAhead: boolean
} {
  if (offline) {
    return {
      latestRemoteTag: null,
      latestRemoteTagSha: null,
      remoteTagExists: false,
      remoteTagAhead: false,
    }
  }
  try {
    const raw = runGit(['ls-remote', '--tags', 'origin'], root)
    const tagMap = parseRemoteSemverTagMap(raw)
    const remoteTags = [...tagMap.keys()].toSorted((a, b) =>
      compareSemver(b, a),
    )
    const latestRemoteTag = remoteTags[0] ?? null
    const latestRemoteTagSha = latestRemoteTag
      ? (tagMap.get(latestRemoteTag) ?? null)
      : null
    const expectedTag = `v${rootVersion}`
    const remoteTagExists = remoteTags.includes(expectedTag)
    const remoteTagAhead =
      latestRemoteTag !== null &&
      (latestGitTag === null ||
        !isValidSemver(latestGitTag) ||
        (isValidSemver(latestRemoteTag) &&
          semverGt(latestRemoteTag, latestGitTag)))
    return {
      latestRemoteTag,
      latestRemoteTagSha,
      remoteTagExists,
      remoteTagAhead,
    }
  } catch {
    return {
      latestRemoteTag: null,
      latestRemoteTagSha: null,
      remoteTagExists: false,
      remoteTagAhead: false,
    }
  }
}

function resolveHistoryBaseRef(
  root: string,
  latestGitTag: string | null,
  remote: {
    latestRemoteTagSha: string | null
    remoteTagAhead: boolean
  },
  runGit: (args: readonly string[], cwd: string) => string,
): string | null {
  if (remote.remoteTagAhead && remote.latestRemoteTagSha) {
    try {
      runGit(['cat-file', '-e', `${remote.latestRemoteTagSha}^{commit}`], root)
      return remote.latestRemoteTagSha
    } catch {
      // Remote tag commit is not fetched locally; fall back to local tag.
    }
  }
  return latestGitTag
}

function inspectGitHistory(
  root: string,
  baseRef: string | null,
  runGit: (args: readonly string[], cwd: string) => string,
): {
  commitsSinceTag: number
  srcCommitsSinceTag: number
  nonSrcCommitsSinceTag: number
  recentCommits: string[]
  srcCommits: string[]
  nonSrcCommits: string[]
} {
  try {
    const range = baseRef ? `${baseRef}..HEAD` : 'HEAD'
    const log = runGit(['log', '--oneline', '--max-count=20', range], root)
    const lines = log ? log.split('\n').filter(Boolean) : []
    const countRaw = runGit(['rev-list', '--count', range], root)
    const parsedTotal = Number.parseInt(countRaw, 10)
    const commitsSinceTag = Number.isFinite(parsedTotal)
      ? parsedTotal
      : lines.length

    let srcCommitsSinceTag = 0
    let srcCommits: string[] = []
    if (commitsSinceTag > 0) {
      try {
        const srcCountRaw = runGit(
          ['rev-list', '--count', range, '--', ...SRC_RELEASE_PATHS],
          root,
        )
        const parsedSrc = Number.parseInt(srcCountRaw, 10)
        srcCommitsSinceTag = Number.isFinite(parsedSrc)
          ? Math.min(Math.max(parsedSrc, 0), commitsSinceTag)
          : 0
      } catch {
        srcCommitsSinceTag = 0
      }
      if (srcCommitsSinceTag > 0) {
        try {
          const srcLog = runGit(
            [
              'log',
              '--oneline',
              '--max-count=20',
              range,
              '--',
              ...SRC_RELEASE_PATHS,
            ],
            root,
          )
          srcCommits = srcLog ? srcLog.split('\n').filter(Boolean) : []
        } catch {
          srcCommits = []
        }
      }
    }
    const srcSet = new Set(srcCommits)
    const nonSrcCommits = lines.filter(line => !srcSet.has(line))
    const nonSrcCommitsSinceTag = Math.max(
      0,
      commitsSinceTag - srcCommitsSinceTag,
    )
    return {
      commitsSinceTag,
      srcCommitsSinceTag,
      nonSrcCommitsSinceTag,
      recentCommits: lines,
      srcCommits,
      nonSrcCommits,
    }
  } catch {
    return {
      commitsSinceTag: 0,
      srcCommitsSinceTag: 0,
      nonSrcCommitsSinceTag: 0,
      recentCommits: [],
      srcCommits: [],
      nonSrcCommits: [],
    }
  }
}

function inspectJournal(root: string): {
  exists: boolean
  path: string
  targetVersion?: string | undefined
  pendingStages?: number | undefined
} {
  const journalPath = path.join(
    root,
    '.cache',
    'vowen',
    'npm-publish',
    'journal.json',
  )
  if (!existsSync(journalPath)) {
    return { exists: false, path: journalPath }
  }
  try {
    const parsed = JSON.parse(readFileSync(journalPath, 'utf8')) as {
      targetVersion?: unknown
      staged?: unknown
    }
    const targetVersion =
      typeof parsed.targetVersion === 'string' && parsed.targetVersion
        ? parsed.targetVersion
        : undefined
    const pendingStages = Array.isArray(parsed.staged)
      ? parsed.staged.length
      : 0
    return {
      exists: true,
      path: journalPath,
      ...(targetVersion ? { targetVersion } : {}),
      pendingStages,
    }
  } catch {
    return { exists: true, path: journalPath }
  }
}

function classifyVerdict(params: {
  offline: boolean
  driftErrors: readonly string[]
  journalExists: boolean
  packages: readonly PackageReleaseStatus[]
  commitsSinceTag: number
  srcCommitsSinceTag: number
  nonSrcCommitsSinceTag: number
  rootVersion: string
}): { verdict: ReleaseVerdict; summary: string } {
  if (params.journalExists) {
    return {
      verdict: 'journal-in-progress',
      summary:
        'An active npm publish journal exists; resume or archive it before bumping.',
    }
  }
  if (params.driftErrors.length > 0) {
    return {
      verdict: 'version-drift',
      summary: `${params.driftErrors.length} local version/release sync mismatch(es) detected.`,
    }
  }
  if (params.offline) {
    return {
      verdict: 'offline',
      summary: `Offline check for v${params.rootVersion} (${params.commitsSinceTag} commit(s) since last tag: ${params.srcCommitsSinceTag} src/package, ${params.nonSrcCommitsSinceTag} docs/tooling).`,
    }
  }
  const failedRegistries = params.packages.filter(p => Boolean(p.registryError))
  if (failedRegistries.length > 0) {
    return {
      verdict: 'offline',
      summary: `Registry lookup failed for ${failedRegistries.length} package(s) (${failedRegistries.map(p => `${p.name}: ${p.registryError}`).join('; ')}); rerun with --offline or retry when online.`,
    }
  }
  const registryVersions = params.packages
    .map(p => p.registryVersion)
    .filter((v): v is string => v !== null)
  const anyAhead = params.packages.some(
    p =>
      p.registryVersion === null ||
      (isValidSemver(p.localVersion) &&
        isValidSemver(p.registryVersion) &&
        semverGt(p.localVersion, p.registryVersion)),
  )
  const anyBehind = params.packages.some(
    p =>
      p.registryVersion !== null &&
      isValidSemver(p.localVersion) &&
      isValidSemver(p.registryVersion) &&
      semverLt(p.localVersion, p.registryVersion),
  )
  if (anyBehind) {
    return {
      verdict: 'version-drift',
      summary: `Local version ${params.rootVersion} is behind published npm version (${registryVersions.join(', ')}).`,
    }
  }
  if (anyAhead) {
    return {
      verdict: 'ready-to-publish',
      summary: `Local v${params.rootVersion} is ahead of npm; ready to publish without another bump.`,
    }
  }
  if (params.srcCommitsSinceTag > 0) {
    return {
      verdict: 'bump-needed',
      summary: `npm already has v${params.rootVersion} and ${params.srcCommitsSinceTag} src/package commit(s) (+ ${params.nonSrcCommitsSinceTag} docs/tooling) exist since last tag; a version bump is warranted.`,
    }
  }
  if (params.commitsSinceTag > 0) {
    return {
      verdict: 'bump-optional',
      summary: `npm already has v${params.rootVersion}; ${params.nonSrcCommitsSinceTag} docs/tooling-only commit(s) exist since last tag (0 src/package changes).`,
    }
  }
  return {
    verdict: 'up-to-date',
    summary: `Local v${params.rootVersion} matches live npm with 0 unreleased commits since last tag.`,
  }
}

async function resolvePackageStatuses(
  manifests: ReadonlyArray<{ name: string; relPath: string; version: string }>,
  offline: boolean,
  fetchRegistry: (pkgName: string) => Promise<string | null>,
): Promise<PackageReleaseStatus[]> {
  const packages: PackageReleaseStatus[] = []
  for (const pkg of manifests) {
    if (offline) {
      packages.push({
        name: pkg.name,
        path: pkg.relPath,
        localVersion: pkg.version,
        registryVersion: null,
      })
      continue
    }
    try {
      const registryVersion = await fetchRegistry(pkg.name)
      packages.push({
        name: pkg.name,
        path: pkg.relPath,
        localVersion: pkg.version,
        registryVersion,
      })
    } catch (error) {
      packages.push({
        name: pkg.name,
        path: pkg.relPath,
        localVersion: pkg.version,
        registryVersion: null,
        registryError: error instanceof Error ? error.message : String(error),
      })
    }
  }
  return packages
}

function collectDriftErrors(
  manifests: ReadonlyArray<{ relPath: string; version: string }>,
  rootVersion: string,
  releaseTag: string | null,
  latestRemoteTag: string | null,
): string[] {
  const driftErrors: string[] = []
  if (releaseTag !== null && releaseTag !== `v${rootVersion}`) {
    driftErrors.push(
      `.config/release.json tag (${releaseTag}) does not match package.json (${rootVersion}).`,
    )
  }
  for (const pkg of manifests) {
    if (pkg.version !== rootVersion) {
      driftErrors.push(
        `${pkg.relPath} version (${pkg.version}) does not match root package.json (${rootVersion}).`,
      )
    }
  }
  if (
    latestRemoteTag !== null &&
    isValidSemver(latestRemoteTag) &&
    isValidSemver(rootVersion) &&
    semverGt(latestRemoteTag, rootVersion)
  ) {
    driftErrors.push(
      `Remote git tag ${latestRemoteTag} on origin is ahead of local package.json (${rootVersion}).`,
    )
  }
  return driftErrors
}

export async function collectReleaseStatus(
  options: {
    readonly root?: string | undefined
    readonly offline?: boolean | undefined
  } = {},
  deps: ReleaseStatusDeps = {},
): Promise<ReleaseStatusReport> {
  const root = options.root ?? REPO_ROOT
  const offline = Boolean(options.offline)
  const runGit = deps.runGit ?? defaultRunGit
  const fetchRegistry = deps.fetchRegistryVersion ?? defaultFetchRegistryVersion

  const manifests = discoverPublishableManifests(root)
  const rootPkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const rootVersion = rootPkg.version ?? '0.0.0'
  const releaseTag = readReleaseConfigTag(root)
  const latestGitTag = readLatestLocalSemverTag(root, runGit)
  const remote = inspectRemoteTags(
    root,
    offline,
    rootVersion,
    latestGitTag,
    runGit,
  )
  const historyBaseRef = resolveHistoryBaseRef(
    root,
    latestGitTag,
    remote,
    runGit,
  )
  const history = inspectGitHistory(root, historyBaseRef, runGit)
  const driftErrors = collectDriftErrors(
    manifests,
    rootVersion,
    releaseTag,
    remote.latestRemoteTag,
  )
  const packages = await resolvePackageStatuses(
    manifests,
    offline,
    fetchRegistry,
  )
  const journalInfo = inspectJournal(root)
  const { verdict, summary } = classifyVerdict({
    offline,
    driftErrors,
    journalExists: journalInfo.exists,
    packages,
    commitsSinceTag: history.commitsSinceTag,
    srcCommitsSinceTag: history.srcCommitsSinceTag,
    nonSrcCommitsSinceTag: history.nonSrcCommitsSinceTag,
    rootVersion,
  })

  const hasRegistryErrors = packages.some(p => Boolean(p.registryError))

  return {
    ok: verdict !== 'version-drift' && !hasRegistryErrors,
    verdict,
    summary,
    rootVersion,
    releaseTag,
    latestGitTag,
    latestRemoteTag: remote.latestRemoteTag,
    remoteTagExists: remote.remoteTagExists,
    remoteTagAhead: remote.remoteTagAhead,
    commitsSinceTag: history.commitsSinceTag,
    srcCommitsSinceTag: history.srcCommitsSinceTag,
    nonSrcCommitsSinceTag: history.nonSrcCommitsSinceTag,
    recentCommits: history.recentCommits,
    srcCommits: history.srcCommits,
    nonSrcCommits: history.nonSrcCommits,
    packages,
    journal: {
      exists: journalInfo.exists,
      path: path.relative(root, journalInfo.path).replaceAll('\\', '/'),
      ...(journalInfo.targetVersion
        ? { targetVersion: journalInfo.targetVersion }
        : {}),
      ...(journalInfo.pendingStages !== undefined
        ? { pendingStages: journalInfo.pendingStages }
        : {}),
    },
    driftErrors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Compare live npm versions, package.json, git log since last tag, and active publish journal to emit a release verdict.',
  help: [
    'Usage: pnpm run release:status [--offline] [--json]',
    '',
    'Options:',
    '  --offline   Skip live npm registry queries (inspect git + local manifests + journal only)',
    '  --json      Emit machine-readable JSON status report',
  ].join('\n'),
  category: 'release',
  tags: ['release', 'status', 'npm', 'version', 'bump', 'journal'],
  examples: [
    'pnpm run release:status',
    'pnpm run release:status --json',
    'pnpm run release:status --offline --json',
  ],
  npmScript: 'release:status',
  json: 'native',
  mutates: false,
}

function formatRemoteTagSummary(
  report: ReleaseStatusReport,
  offline: boolean,
): string {
  if (offline) {
    return 'skipped (--offline)'
  }
  if (!report.latestRemoteTag) {
    return '<unavailable>'
  }
  const presence = report.remoteTagExists ? 'present' : 'not pushed'
  const behind = report.remoteTagAhead ? '; local tags behind origin' : ''
  return `latest=${report.latestRemoteTag} (v${report.rootVersion} ${presence}${behind})`
}

function writeHumanReleaseReport(
  report: ReleaseStatusReport,
  offline: boolean,
): void {
  process.stdout.write(`Release verdict: ${report.verdict}\n`)
  process.stdout.write(`Summary:         ${report.summary}\n`)
  process.stdout.write(
    `Local version:   v${report.rootVersion} (release.json: ${report.releaseTag ?? '<missing>'})\n`,
  )
  process.stdout.write(
    `Git history:     ${report.commitsSinceTag} commit(s) since ${report.latestGitTag ?? '<no tag>'} (${report.srcCommitsSinceTag} src/package, ${report.nonSrcCommitsSinceTag} docs/tooling)\n`,
  )
  process.stdout.write(
    `Remote tags:     ${formatRemoteTagSummary(report, offline)}\n`,
  )
  process.stdout.write(
    `Publish journal: ${report.journal.exists ? `ACTIVE (${report.journal.path})` : 'none'}\n`,
  )
  process.stdout.write('\nPackages:\n')
  for (const pkg of report.packages) {
    const remote = pkg.registryError
      ? `error (${pkg.registryError})`
      : (pkg.registryVersion ?? (offline ? 'skipped' : 'unpublished'))
    process.stdout.write(
      `  ${pkg.name.padEnd(16)} local=${pkg.localVersion}  npm=${remote}\n`,
    )
  }
  if (report.driftErrors.length > 0) {
    process.stderr.write('\nDrift errors:\n')
    for (const err of report.driftErrors) {
      process.stderr.write(`  - ${err}\n`)
    }
  }
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      offline: { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = await collectReleaseStatus({
    root: REPO_ROOT,
    offline: values.offline,
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  writeHumanReleaseReport(report, Boolean(values.offline))
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
