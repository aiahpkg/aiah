#!/usr/bin/env node
/**
 * Single-command OIDC staged npm publish orchestrator: bump -> local checks ->
 * push -> CI wait -> publish-npm.yml -> stage approve -> npm verify -> git tag
 * -> release-github.yml.
 */

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join } from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

export interface PublishNpmArgs {
  releaseAs?: string
  distTag: string
  dryRun: boolean
  skipBump: boolean
  repo: string
  ref: string
}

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
  publishRunId?: number
  staged?: StagedPackage[]
  approved?: boolean
  published?: boolean
}

export interface PublishNpmDeps {
  readText: (filePath: string) => string
  writeText: (filePath: string, content: string) => void
  run: (cmd: string, args: readonly string[]) => string
  verifyRegistry: (pkg: string, version: string) => Promise<boolean>
  sleep: (ms: number) => Promise<void>
  log: (msg: string) => void
  readJournal?: () => PublishNpmJournal | undefined
  writeJournal?: (journal: PublishNpmJournal) => void
  archiveJournal?: (journal: PublishNpmJournal) => void
}

const SEMVER_RE = /^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?$/
const STAGE_LINE_RE =
  /\+\s+(@?[a-z0-9._-]+(?:\/[a-z0-9._-]+)?)@([0-9A-Za-z._-]+)\s+\(staged with id ([a-f0-9-]{36})\)/gi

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
    for (const entry of readdirSync(packagesDir, { withFileTypes: true })) {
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
  const { values } = parseArgs({
    args: [...argv],
    options: {
      'release-as': { type: 'string' },
      'dist-tag': { type: 'string', default: 'latest' },
      'dry-run': { type: 'boolean', default: false },
      'skip-bump': { type: 'boolean', default: false },
      repo: { type: 'string', default: resolveDefaultRepo() },
      ref: { type: 'string', default: 'main' },
    },
    allowPositionals: false,
    strict: true,
  })
  return {
    ...(values['release-as'] !== undefined
      ? { releaseAs: values['release-as'] }
      : {}),
    distTag: values['dist-tag'],
    dryRun: values['dry-run'],
    skipBump: values['skip-bump'],
    repo: values.repo,
    ref: values.ref,
  }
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

function updatePackageJsonVersions(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  nextVersion: string,
): string[] {
  const packageNames = new Set(packages.map(p => p.name))
  const updatedPaths: string[] = []
  for (const { path: pkgPath } of packages) {
    const pkg = JSON.parse(deps.readText(pkgPath)) as {
      version: string
      dependencies?: Record<string, string>
    }
    pkg.version = nextVersion
    if (pkg.dependencies) {
      for (const depName of Object.keys(pkg.dependencies)) {
        if (packageNames.has(depName)) {
          pkg.dependencies[depName] = nextVersion
        }
      }
    }
    deps.writeText(pkgPath, `${JSON.stringify(pkg, null, 2)}\n`)
    updatedPaths.push(pkgPath)
  }
  try {
    const rawRelease = deps.readText('.config/release.json')
    if (typeof rawRelease === 'string' && rawRelease.trim().length > 0) {
      const releaseCfg = JSON.parse(rawRelease) as {
        tag?: string
        [key: string]: unknown
      }
      const nextTag = `v${nextVersion}`
      if (releaseCfg.tag !== nextTag) {
        releaseCfg.tag = nextTag
        deps.writeText(
          '.config/release.json',
          `${JSON.stringify(releaseCfg, null, 2)}\n`,
        )
        updatedPaths.push('.config/release.json')
      }
    }
  } catch {
    // Ignore when .config/release.json is absent in a repository or fixture.
  }
  return updatedPaths
}

async function waitForWorkflowRun(
  deps: PublishNpmDeps,
  repo: string,
  workflow: string,
  target: string,
  isTag = false,
  branch?: string,
): Promise<number> {
  const branchFlag = branch ? ['--branch', branch] : []
  for (let attempt = 0; attempt < 60; attempt++) {
    const raw = deps.run('gh', [
      'run',
      'list',
      '--repo',
      repo,
      '--workflow',
      workflow,
      ...branchFlag,
      '--limit',
      '5',
      '--json',
      'databaseId,headSha,headBranch,status,conclusion',
    ])
    const runs = JSON.parse(raw) as Array<{
      databaseId: number
      headSha: string
      headBranch: string
      status: string
      conclusion: string
    }>
    const match = runs.find(r =>
      isTag ? r.headBranch === target : r.headSha === target,
    )
    if (match && match.status === 'completed') {
      assert(
        match.conclusion === 'success',
        `${workflow} run ${match.databaseId} failed with conclusion=${match.conclusion}`,
      )
      return match.databaseId
    }
    await deps.sleep(10_000)
  }
  throw new Error(`Timed out waiting for ${workflow} (${target})`)
}

const SHA_40_RE = /^[a-f0-9]{40}$/i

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

function resumeExistingJournal(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  journal: PublishNpmJournal,
): {
  journal: PublishNpmJournal
  targetVersion: string
  releaseSha: string
  staged: StagedPackage[]
} {
  assert(
    journal.repository.toLowerCase() === args.repo.toLowerCase(),
    `Active npm publish journal is for ${journal.repository}, not ${args.repo}.`,
  )
  assert(
    journal.ref === args.ref,
    `Active npm publish journal is for ref ${journal.ref}, not ${args.ref}.`,
  )
  const headSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
  assert(
    headSha === journal.releaseSha,
    `Active npm publish journal is bound to ${journal.releaseSha}, but HEAD is ${headSha}; do not reuse v${journal.targetVersion} with different source bytes.`,
  )
  if (args.releaseAs !== undefined) {
    assert(
      args.releaseAs === journal.targetVersion,
      `Active npm publish journal is for v${journal.targetVersion}; finish or remove .cache/vowen/npm-publish/journal.json before starting ${args.releaseAs}.`,
    )
  }
  deps.log(
    `Resuming npm publish journal for v${journal.targetVersion} (${journal.releaseSha})...`,
  )
  return {
    journal,
    targetVersion: journal.targetVersion,
    releaseSha: journal.releaseSha,
    staged: journal.staged ?? [],
  }
}

function startNewRelease(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  currentVersion: string,
): {
  journal: PublishNpmJournal | undefined
  targetVersion: string
  releaseSha: string
  staged: StagedPackage[]
} {
  const targetVersion = args.skipBump
    ? currentVersion
    : resolveNextVersion(currentVersion, args.releaseAs)
  if (!args.skipBump) {
    const updatedPaths = updatePackageJsonVersions(
      deps,
      packages,
      targetVersion,
    )
    deps.run('./node_modules/.bin/oxfmt', ['--check', '.'])
    deps.run('./node_modules/.bin/oxlint', ['--deny-warnings', '.'])
    deps.run('./node_modules/.bin/tsc', [
      '--project',
      'tsconfig.json',
      '--noEmit',
    ])
    deps.run('node', ['scripts/build.mts'])
    deps.run('node', ['scripts/check/packed-package-is-valid.mts'])
    deps.run('node', [
      '.vowen/scripts/repository/commands.mts',
      'check:publish',
    ])
    deps.run('node', [
      '.vowen/scripts/repository/commands.mts',
      'check:release',
    ])
    deps.run('git', ['add', ...updatedPaths])
    deps.run('git', ['commit', '-m', `chore(release): v${targetVersion}`])
    deps.run('git', ['push', 'origin', args.ref])
  }
  const releaseSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
  let journal: PublishNpmJournal | undefined
  if (!args.dryRun) {
    journal = {
      schemaVersion: 1,
      coordinatorId: randomUUID(),
      repository: args.repo,
      ref: args.ref,
      distTag: args.distTag,
      targetVersion,
      releaseSha,
    }
    deps.writeJournal?.(journal)
  }
  return { journal, targetVersion, releaseSha, staged: [] }
}

async function stagePackagesInCi(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  journal: PublishNpmJournal | undefined,
  targetVersion: string,
  releaseSha: string,
): Promise<{
  journal: PublishNpmJournal | undefined
  staged: StagedPackage[]
  dryRunDone: boolean
}> {
  deps.log(`Waiting for ci.yml on ${releaseSha}...`)
  await waitForWorkflowRun(
    deps,
    args.repo,
    'ci.yml',
    releaseSha,
    false,
    args.ref,
  )

  let publishRunId = journal?.publishRunId
  if (!publishRunId) {
    deps.log(
      `Dispatching publish-npm.yml (dry_run=${String(args.dryRun)}) for v${targetVersion}...`,
    )
    deps.run('gh', [
      'workflow',
      'run',
      'publish-npm.yml',
      '--repo',
      args.repo,
      '--ref',
      args.ref,
      '-f',
      'package=all',
      '-f',
      `dry_run=${String(args.dryRun)}`,
    ])
    publishRunId = await waitForWorkflowRun(
      deps,
      args.repo,
      'publish-npm.yml',
      releaseSha,
      false,
      args.ref,
    )
    if (args.dryRun) {
      deps.log(`Dry-run publish-npm.yml (${publishRunId}) succeeded.`)
      return { journal, staged: [], dryRunDone: true }
    }
    if (journal) {
      journal = { ...journal, publishRunId }
      deps.writeJournal?.(journal)
    }
  }

  const publishLog = deps.run('gh', [
    'run',
    'view',
    String(publishRunId),
    '--repo',
    args.repo,
    '--log',
  ])
  const staged = extractStageIds(publishLog)
  assert(
    staged.length >= packages.length && staged.length > 0,
    `Expected at least ${packages.length} staged package(s), found ${staged.length}`,
  )
  for (const item of staged) {
    deps.log(`Staged ${item.pkg}@${item.version} -> ${item.stageId}`)
  }
  if (journal) {
    journal = { ...journal, staged }
    deps.writeJournal?.(journal)
  }
  return { journal, staged, dryRunDone: false }
}

async function approveAndVerifyPackages(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  staged: StagedPackage[],
  targetVersion: string,
): Promise<void> {
  const toVerify = [
    ...new Set([...packages.map(p => p.name), ...staged.map(s => s.pkg)]),
  ]
  const missing: string[] = []
  for (const pkgName of toVerify) {
    if (!(await deps.verifyRegistry(pkgName, targetVersion))) {
      missing.push(pkgName)
    }
  }
  if (missing.length === 0) {
    deps.log(
      `All packages for v${targetVersion} are already live on npm; skipping stage approval.`,
    )
    return
  }
  const missingSet = new Set(missing)
  for (const item of staged) {
    if (missingSet.has(item.pkg)) {
      deps.log(`Approving ${item.pkg}@${item.version} (${item.stageId})...`)
      deps.run('pnpm', ['stage', 'approve', item.stageId])
    }
  }
  for (const pkgName of missing) {
    const live = await deps.verifyRegistry(pkgName, targetVersion)
    assert(
      live,
      `${pkgName}@${targetVersion} is not live on npm after approval`,
    )
  }
}

async function tagAndReleaseGitHub(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  targetVersion: string,
  releaseSha: string,
): Promise<string> {
  const tag = `v${targetVersion}`
  const remoteTag = deps
    .run('git', ['ls-remote', '--tags', 'origin', `refs/tags/${tag}`])
    .trim()
  if (remoteTag.length > 0) {
    deps.log(
      `Tag ${tag} already exists on origin; dispatching release-github.yml...`,
    )
    deps.run('gh', [
      'workflow',
      'run',
      'release-github.yml',
      '--repo',
      args.repo,
      '--ref',
      args.ref,
      '-f',
      `tag=${tag}`,
      '-f',
      'release=true',
    ])
    await waitForWorkflowRun(
      deps,
      args.repo,
      'release-github.yml',
      releaseSha,
      false,
      args.ref,
    )
    return tag
  }
  deps.log(`Tagging and releasing ${tag} at ${releaseSha}...`)
  deps.run('git', ['tag', '-a', tag, releaseSha, '-m', tag])
  deps.run('git', ['push', 'origin', tag])
  await waitForWorkflowRun(deps, args.repo, 'release-github.yml', tag, true)
  return tag
}

export async function runPublishNpm(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
): Promise<{ version: string; staged: StagedPackage[] }> {
  const packages = discoverPublishablePackages(deps.readText)
  assert(packages.length > 0, 'No publishable npm packages found')
  const rootPkg = JSON.parse(deps.readText('package.json')) as {
    version: string
  }
  const existing = args.dryRun ? undefined : deps.readJournal?.()
  const state = existing
    ? resumeExistingJournal(args, deps, existing)
    : startNewRelease(args, deps, packages, rootPkg.version)

  let { journal, staged } = state
  const { targetVersion, releaseSha } = state

  if (!journal?.staged) {
    const stageRes = await stagePackagesInCi(
      args,
      deps,
      packages,
      journal,
      targetVersion,
      releaseSha,
    )
    if (stageRes.dryRunDone) {
      return { version: targetVersion, staged: [] }
    }
    journal = stageRes.journal
    staged = stageRes.staged
  }

  await approveAndVerifyPackages(deps, packages, staged, targetVersion)
  if (journal) {
    journal = { ...journal, approved: true }
    deps.writeJournal?.(journal)
  }

  const tag = await tagAndReleaseGitHub(args, deps, targetVersion, releaseSha)
  if (journal) {
    journal = { ...journal, published: true }
    deps.writeJournal?.(journal)
    deps.archiveJournal?.(journal)
  }
  deps.log(`Release ${tag} published on npm and GitHub.`)
  return { version: targetVersion, staged }
}

export async function main(argv = process.argv.slice(2)): Promise<void> {
  const args = parsePublishNpmArgs(argv)
  const deps: PublishNpmDeps = {
    readText: p => readFileSync(p, 'utf8'),
    writeText: (p, c) => writeFileSync(p, c, 'utf8'),
    run: (cmd, cmdArgs) =>
      execFileSync(cmd, [...cmdArgs], { encoding: 'utf8', stdio: 'pipe' }),
    verifyRegistry: async (pkg, version) => {
      const res = await fetch(
        `https://registry.npmjs.org/${encodeURIComponent(pkg)}`,
        {
          headers: { accept: 'application/json' },
          signal: AbortSignal.timeout(30_000),
        },
      )
      if (res.status === 404) {
        return false
      }
      assert(res.ok, `npm registry lookup failed: HTTP ${res.status}`)
      const data = (await res.json()) as { versions?: Record<string, unknown> }
      return Boolean(data.versions?.[version])
    },
    sleep: ms => new Promise(r => setTimeout(r, ms)),
    log: msg => console.log(msg),
    readJournal: () => readPublishNpmJournal(),
    writeJournal: j => writePublishNpmJournal(j),
    archiveJournal: j => archivePublishNpmJournal(j),
  }
  await runPublishNpm(args, deps)
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  await main()
}
