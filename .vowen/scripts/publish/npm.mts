#!/usr/bin/env node
// max-file-lines: cli-orchestrator: cohesive OIDC staged npm publish orchestrator and CLI runner.
/**
 * Single-command OIDC staged npm publish orchestrator: preflight + static
 * checks -> transactional bump (with rollback) -> post-bump checks -> commit ->
 * push -> CI wait -> publish-npm.yml -> stage approve -> npm verify -> git tag
 * -> release-github.yml.
 */

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import {
  existsSync,
  readdirSync,
  readFileSync,
  realpathSync,
  writeFileSync,
} from 'node:fs'
import { basename, join } from 'node:path'
import process from 'node:process'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

import {
  archivePublishNpmJournal,
  extractStageIds,
  isStageApprovalAuthError,
  npmPublishJournalPath,
  readPublishNpmJournal,
  resolveDistTag,
  resolveNextVersion,
  writePublishNpmJournal,
} from './publish-npm-journal.mts'
import type {
  PublishNpmJournal,
  StagedPackage,
} from './publish-npm-journal.mts'

export {
  archivePublishNpmJournal,
  extractStageIds,
  isStageApprovalAuthError,
  npmPublishJournalPath,
  readPublishNpmJournal,
  resolveDistTag,
  resolveNextVersion,
  writePublishNpmJournal,
}
export type { PublishNpmJournal, StagedPackage }

export interface PublishNpmArgs {
  releaseAs?: string | undefined
  dryRun: boolean
  json: boolean
  repo: string
  ref: string
}

export type PublishNpmVerdict = 'published' | 'dry-run' | 'awaiting-approval'

export interface PublishNpmResult {
  ok: boolean
  verdict: PublishNpmVerdict
  dryRun: boolean
  version: string
  currentVersion?: string | undefined
  releaseSha?: string | undefined
  repository: string
  ref: string
  distTag: 'latest' | 'next'
  packages: Array<{ path: string; name: string }>
  staged: StagedPackage[]
  plannedSteps?: string[] | undefined
  approveCommand?: string | undefined
  resumeCommand?: string | undefined
  journalPath?: string | undefined
  journalActive: boolean
}

export interface PublishNpmDeps {
  readText: (filePath: string) => string
  writeText: (filePath: string, content: string) => void
  run: (cmd: string, args: readonly string[]) => string
  verifyRegistry: (pkg: string, version: string) => Promise<boolean>
  sleep: (ms: number) => Promise<void>
  log: (msg: string) => void
  readJournal?: (() => PublishNpmJournal | undefined) | undefined
  writeJournal?: ((journal: PublishNpmJournal) => void) | undefined
  archiveJournal?: ((journal: PublishNpmJournal) => void) | undefined
}

export const SCRIPT_META = {
  describe:
    'Run OIDC staged npm publish orchestrator with auto-resume journal support.',
  help: [
    'Usage: pnpm run publish:npm [--release-as <patch|minor|major|X.Y.Z>] [--dry-run] [--json]',
    '',
    'Options:',
    '  --release-as <target>  Version bump target: patch (default), minor, major, or explicit X.Y.Z',
    '  --dry-run              Compute target version and print non-mutating publish plan',
    '  --json                 Emit machine-readable JSON result',
    '  --describe             Print script description (combine with --json for metadata)',
    '  -h, --help             Show usage and options',
  ].join('\n'),
  category: 'release',
  mutates: true,
  tags: ['publish', 'npm', 'release', 'oidc', 'journal'],
  examples: [
    'pnpm run publish:npm',
    'pnpm run publish:npm --dry-run --json',
    'pnpm run publish:npm --release-as minor',
  ],
  npmScript: 'publish:npm',
  json: 'native',
  intents: ['publish npm release', 'staged npm publish', 'resume npm publish'],
  replaces: ['npm publish', 'pnpm publish'],
} as const

function readLocalPackageVersion(root = process.cwd()): string {
  try {
    const pkg = JSON.parse(
      readFileSync(join(root, 'package.json'), 'utf8'),
    ) as {
      version?: unknown
    }
    return typeof pkg.version === 'string' && pkg.version
      ? pkg.version
      : '0.0.0'
  } catch {
    return '0.0.0'
  }
}

function buildDescribePayload(entryPath = process.argv[1]) {
  return {
    name: entryPath ? basename(entryPath) : 'publish-npm.mts',
    version: readLocalPackageVersion(),
    description: SCRIPT_META.describe,
    category: SCRIPT_META.category,
    tags: [...SCRIPT_META.tags],
    npmScript: SCRIPT_META.npmScript,
    help: SCRIPT_META.help,
    examples: [...SCRIPT_META.examples],
    json: SCRIPT_META.json,
  }
}

function handleMetaArgs(
  argv: readonly string[],
  entryPath = process.argv[1],
): boolean {
  const args = argv.filter(arg => arg !== '--')
  const json = args.includes('--json')
  if (args.includes('--describe')) {
    const out = json
      ? JSON.stringify(buildDescribePayload(entryPath))
      : SCRIPT_META.describe
    process.stdout.write(`${out}\n`)
    return true
  }
  if (args.includes('-h') || args.includes('--help')) {
    const out = json
      ? JSON.stringify(buildDescribePayload(entryPath))
      : `${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`
    process.stdout.write(`${out}\n`)
    return true
  }
  return false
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

interface ManifestWritePlan {
  path: string
  original: string
  next: string
}

interface ReleaseMutationState {
  preBumpHead: string
  originals: Map<string, string>
  updatedPaths: string[]
  stagedInGit: boolean
  committed: boolean
}

const MAX_TRANSIENT_POLL_ERRORS = 3
const MAX_REGISTRY_VERIFY_ATTEMPTS = 5
const REPO_SLUG_RE = /^[^/\s]+\/[^/\s]+$/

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
  deps: PublishNpmDeps,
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

function planManifestUpdates(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  nextVersion: string,
): ManifestWritePlan[] {
  const packageNames = new Set(packages.map(p => p.name))
  const plans: ManifestWritePlan[] = []
  for (const { path: pkgPath } of packages) {
    const original = deps.readText(pkgPath)
    const parsed: unknown = JSON.parse(original)
    assert(
      isPlainRecord(parsed),
      `Invalid ${pkgPath}: expected a JSON object.`,
    )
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

function applyManifestPlans(
  deps: PublishNpmDeps,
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

function assertLocalGitGuards(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
): void {
  assert(
    REPO_SLUG_RE.test(args.repo),
    `Could not resolve GitHub repository slug (expected "owner/repo", got "${args.repo}").`,
  )
  assert(
    args.ref.trim().length > 0,
    'Release git ref must be a non-empty branch name.',
  )
  const dirtyStatus = deps.run('git', ['status', '--porcelain']).trim()
  assert(
    dirtyStatus.length === 0,
    `Refusing to start npm publish with a dirty git working tree:\n${dirtyStatus}\nCommit, stash, or discard changes before running publish:npm.`,
  )
  const currentBranch = deps.run('git', ['branch', '--show-current']).trim()
  if (currentBranch.length > 0) {
    assert(
      currentBranch === args.ref,
      `Refusing to start npm publish from branch "${currentBranch}"; expected "${args.ref}".`,
    )
    return
  }
  try {
    deps.run('git', ['symbolic-ref', '--quiet', 'HEAD'])
  } catch {
    throw new Error(
      `Refusing to start npm publish from a detached HEAD; check out "${args.ref}" first.`,
    )
  }
}

async function assertRegistryAvailable(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  targetVersion: string,
): Promise<void> {
  for (const { name } of packages) {
    const alreadyLive = await deps.verifyRegistry(name, targetVersion)
    assert(
      !alreadyLive,
      `${name}@${targetVersion} is already published on npm; choose a newer version.`,
    )
  }
}

function runPreBumpChecks(deps: PublishNpmDeps): void {
  deps.run('./node_modules/.bin/oxfmt', ['--check', '.'])
  deps.run('./node_modules/.bin/oxlint', ['--deny-warnings', '.'])
  deps.run('./node_modules/.bin/tsc', [
    '--project',
    'tsconfig.json',
    '--noEmit',
  ])
}

function runPostBumpChecks(
  deps: PublishNpmDeps,
  updatedPaths: readonly string[],
): void {
  if (updatedPaths.length > 0) {
    deps.run('./node_modules/.bin/oxfmt', ['--check', ...updatedPaths])
  }
  deps.run('node', ['.vowen/scripts/repository/commands.mts', 'check:publish'])
  deps.run('node', ['scripts/build.mts'])
  deps.run('node', ['scripts/check/packed-package-is-valid.mts'])
  deps.run('node', ['.vowen/scripts/repository/commands.mts', 'check:release'])
}

function headMovedPastPreBump(
  deps: PublishNpmDeps,
  preBumpHead: string,
): boolean {
  if (!preBumpHead) {
    return false
  }
  try {
    const currentHead = deps.run('git', ['rev-parse', 'HEAD']).trim()
    return currentHead.length > 0 && currentHead !== preBumpHead
  } catch {
    return false
  }
}

function rollbackGitState(
  deps: PublishNpmDeps,
  state: ReleaseMutationState,
  rollbackErrors: string[],
): void {
  if (state.committed || headMovedPastPreBump(deps, state.preBumpHead)) {
    try {
      deps.run('git', ['reset', '--mixed', state.preBumpHead || 'HEAD~1'])
    } catch (rollbackError) {
      rollbackErrors.push(
        `git reset --mixed failed: ${formatErrorMessage(rollbackError)}`,
      )
    }
    return
  }
  if (state.stagedInGit && state.updatedPaths.length > 0) {
    try {
      deps.run('git', ['reset', 'HEAD', '--', ...state.updatedPaths])
    } catch (rollbackError) {
      rollbackErrors.push(
        `git reset HEAD failed: ${formatErrorMessage(rollbackError)}`,
      )
    }
  }
}

function rollbackReleaseMutation(
  deps: PublishNpmDeps,
  state: ReleaseMutationState,
  targetVersion: string,
  originalError: unknown,
): never {
  const rollbackErrors: string[] = []
  rollbackGitState(deps, state, rollbackErrors)
  for (const [filePath, originalContent] of state.originals) {
    try {
      deps.writeText(filePath, originalContent)
    } catch (rollbackError) {
      rollbackErrors.push(
        `restore ${filePath} failed: ${formatErrorMessage(rollbackError)}`,
      )
    }
  }
  if (rollbackErrors.length === 0) {
    deps.log(
      `Rolled back local release changes for v${targetVersion} after failure.`,
    )
    throw originalError
  }
  const combined = [
    formatErrorMessage(originalError),
    `Rollback for v${targetVersion} was incomplete (inspect git status):`,
    ...rollbackErrors.map(item => `  - ${item}`),
  ].join('\n')
  deps.log(combined)
  throw new Error(combined, { cause: originalError })
}

function bumpCheckCommitAndPush(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  plans: readonly ManifestWritePlan[],
  targetVersion: string,
): void {
  const state: ReleaseMutationState = {
    preBumpHead: deps.run('git', ['rev-parse', 'HEAD']).trim(),
    originals: new Map<string, string>(),
    updatedPaths: [],
    stagedInGit: false,
    committed: false,
  }
  let pushed = false
  try {
    state.updatedPaths = applyManifestPlans(deps, plans, state.originals)
    assert(
      state.updatedPaths.length > 0,
      `Version bump to v${targetVersion} produced no manifest changes.`,
    )
    runPostBumpChecks(deps, state.updatedPaths)
    state.stagedInGit = true
    deps.run('git', ['add', '--', ...state.updatedPaths])
    deps.run('git', [
      'commit',
      '--only',
      '-m',
      `chore(release): v${targetVersion}`,
      '--',
      ...state.updatedPaths,
    ])
    state.committed = true
    deps.run('git', ['push', 'origin', args.ref])
    pushed = true
  } catch (error) {
    if (!pushed) {
      rollbackReleaseMutation(deps, state, targetVersion, error)
    }
    throw error
  }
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
  let consecutiveErrors = 0
  for (let attempt = 0; attempt < 60; attempt++) {
    let runs: Array<{
      databaseId: number
      headSha: string
      headBranch: string
      status: string
      conclusion: string
    }>
    try {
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
      runs = JSON.parse(raw) as typeof runs
      consecutiveErrors = 0
    } catch (error) {
      consecutiveErrors += 1
      if (consecutiveErrors >= MAX_TRANSIENT_POLL_ERRORS) {
        throw error
      }
      deps.log(
        `Transient error polling ${workflow} (${consecutiveErrors}/${MAX_TRANSIENT_POLL_ERRORS}): ${formatErrorMessage(error)}`,
      )
      await deps.sleep(10_000)
      continue
    }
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

async function fetchPublishRunLog(
  deps: PublishNpmDeps,
  repo: string,
  publishRunId: number,
): Promise<string> {
  for (let attempt = 1; attempt <= MAX_TRANSIENT_POLL_ERRORS; attempt++) {
    try {
      const logText = deps.run('gh', [
        'run',
        'view',
        String(publishRunId),
        '--repo',
        repo,
        '--log',
      ])
      if (logText.trim().length > 0 || attempt === MAX_TRANSIENT_POLL_ERRORS) {
        return logText
      }
    } catch (error) {
      if (attempt === MAX_TRANSIENT_POLL_ERRORS) {
        throw error
      }
      deps.log(
        `Transient error fetching publish-npm.yml log (${attempt}/${MAX_TRANSIENT_POLL_ERRORS}): ${formatErrorMessage(error)}`,
      )
    }
    await deps.sleep(5000)
  }
  return ''
}

function buildDryRunResult(
  args: PublishNpmArgs,
  packages: Array<{ path: string; name: string }>,
  currentVersion: string,
  existing: PublishNpmJournal | undefined,
): PublishNpmResult {
  const targetVersion = existing
    ? existing.targetVersion
    : resolveNextVersion(currentVersion, args.releaseAs)
  const distTag = resolveDistTag(targetVersion)
  const pkgNames = packages.map(p => p.name).join(', ')
  const plannedSteps = existing
    ? [
        `Resume active publish journal for v${targetVersion} (${existing.releaseSha})`,
        ...(existing.staged
          ? [
              `Approve/verify ${existing.staged.length} staged package(s) on npm`,
            ]
          : [
              `Wait for ci.yml and dispatch publish-npm.yml on ${args.repo}@${args.ref}`,
            ]),
        `Verify ${pkgNames} @ ${targetVersion} on npm`,
        `Tag v${targetVersion} and run release-github.yml`,
      ]
    : [
        `Verify clean git working tree on ${args.ref}, registry availability, and pre-bump checks (oxfmt, oxlint, tsc)`,
        `Bump ${packages.length} package manifest(s) + .config/release.json from ${currentVersion} -> ${targetVersion} (dist-tag=${distTag}) with automatic rollback on failure`,
        'Run post-bump oxfmt, check:publish, build, check:package, check:release',
        `Commit chore(release): v${targetVersion} and push origin ${args.ref}`,
        `Wait for ci.yml and dispatch publish-npm.yml on ${args.repo}@${args.ref}`,
        `Approve staged packages (${pkgNames}) and verify on npm`,
        `Tag v${targetVersion} and run release-github.yml`,
      ]
  return {
    ok: true,
    verdict: 'dry-run',
    dryRun: true,
    version: targetVersion,
    currentVersion,
    ...(existing ? { releaseSha: existing.releaseSha } : {}),
    repository: args.repo,
    ref: args.ref,
    distTag,
    packages,
    staged: existing?.staged ?? [],
    plannedSteps,
    journalPath: npmPublishJournalPath(),
    journalActive: Boolean(existing),
  }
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

async function startNewRelease(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  currentVersion: string,
): Promise<{
  journal: PublishNpmJournal
  targetVersion: string
  releaseSha: string
  staged: StagedPackage[]
}> {
  const targetVersion = resolveNextVersion(currentVersion, args.releaseAs)
  const distTag = resolveDistTag(targetVersion)
  assertLocalGitGuards(args, deps)
  const plans = planManifestUpdates(deps, packages, targetVersion)
  if (plans.length > 0) {
    await assertRegistryAvailable(deps, packages, targetVersion)
    runPreBumpChecks(deps)
    bumpCheckCommitAndPush(args, deps, plans, targetVersion)
  }
  const releaseSha = deps.run('git', ['rev-parse', 'HEAD']).trim()
  const journal: PublishNpmJournal = {
    schemaVersion: 1,
    coordinatorId: randomUUID(),
    repository: args.repo,
    ref: args.ref,
    distTag,
    targetVersion,
    releaseSha,
  }
  deps.writeJournal?.(journal)
  return { journal, targetVersion, releaseSha, staged: [] }
}

async function stagePackagesInCi(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  journal: PublishNpmJournal,
  targetVersion: string,
  releaseSha: string,
): Promise<{
  journal: PublishNpmJournal
  staged: StagedPackage[]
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

  let publishRunId = journal.publishRunId
  if (!publishRunId) {
    deps.log(`Dispatching publish-npm.yml for v${targetVersion}...`)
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
      'dry_run=false',
    ])
    publishRunId = await waitForWorkflowRun(
      deps,
      args.repo,
      'publish-npm.yml',
      releaseSha,
      false,
      args.ref,
    )
    journal = { ...journal, publishRunId }
    deps.writeJournal?.(journal)
  }

  const publishLog = await fetchPublishRunLog(deps, args.repo, publishRunId)
  const staged = extractStageIds(publishLog)
  assert(
    staged.length >= packages.length && staged.length > 0,
    `Expected at least ${packages.length} staged package(s), found ${staged.length}`,
  )
  const stagedNames = new Set(staged.map(item => item.pkg))
  for (const pkg of packages) {
    assert(
      stagedNames.has(pkg.name),
      `Expected staged package ${pkg.name}@${targetVersion} was missing from publish-npm.yml log`,
    )
  }
  for (const item of staged) {
    assert(
      item.version === targetVersion,
      `Staged package ${item.pkg}@${item.version} does not match expected target version ${targetVersion}`,
    )
    deps.log(`Staged ${item.pkg}@${item.version} -> ${item.stageId}`)
  }
  journal = { ...journal, staged }
  deps.writeJournal?.(journal)
  return { journal, staged }
}

async function waitForRegistryVersion(
  deps: PublishNpmDeps,
  pkgName: string,
  targetVersion: string,
): Promise<boolean> {
  for (let attempt = 1; attempt <= MAX_REGISTRY_VERIFY_ATTEMPTS; attempt++) {
    try {
      if (await deps.verifyRegistry(pkgName, targetVersion)) {
        return true
      }
    } catch (error) {
      if (attempt === MAX_REGISTRY_VERIFY_ATTEMPTS) {
        throw error
      }
      deps.log(
        `Transient npm registry lookup error for ${pkgName}@${targetVersion} (${attempt}/${MAX_REGISTRY_VERIFY_ATTEMPTS}): ${formatErrorMessage(error)}`,
      )
    }
    if (attempt < MAX_REGISTRY_VERIFY_ATTEMPTS) {
      await deps.sleep(3000)
    }
  }
  return false
}

async function approveAndVerifyPackages(
  deps: PublishNpmDeps,
  packages: Array<{ path: string; name: string }>,
  staged: StagedPackage[],
  targetVersion: string,
): Promise<{ awaitingApproval: boolean }> {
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
    return { awaitingApproval: false }
  }
  const missingSet = new Set(missing)
  for (const item of staged) {
    if (!missingSet.has(item.pkg)) {
      continue
    }
    deps.log(`Approving ${item.pkg}@${item.version} (${item.stageId})...`)
    try {
      deps.run('pnpm', ['stage', 'approve', item.stageId])
    } catch (error) {
      if (isStageApprovalAuthError(error)) {
        return { awaitingApproval: true }
      }
      throw error
    }
  }
  for (const pkgName of missing) {
    const live = await waitForRegistryVersion(deps, pkgName, targetVersion)
    assert(
      live,
      `${pkgName}@${targetVersion} is not live on npm after approval`,
    )
  }
  return { awaitingApproval: false }
}

function resolveLocalTagSha(deps: PublishNpmDeps, tag: string): string {
  try {
    return deps.run('git', ['rev-list', '-n', '1', `refs/tags/${tag}`]).trim()
  } catch {
    return ''
  }
}

function parseRemoteTagSha(lsRemoteOutput: string, tag: string): string {
  const directRef = `refs/tags/${tag}`
  const peeledRef = `${directRef}^{}`
  let directSha = ''
  let peeledSha = ''
  for (const rawLine of lsRemoteOutput.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line) {
      continue
    }
    const parts = line.split(/\s+/)
    const sha = (parts[0] ?? '').toLowerCase()
    const ref = parts[1] ?? ''
    if (!/^[a-f0-9]{40}(?:[a-f0-9]{24})?$/.test(sha)) {
      continue
    }
    if (ref === peeledRef) {
      peeledSha = sha
    } else if (ref === directRef) {
      directSha = sha
    }
  }
  return peeledSha || directSha
}

async function tagAndReleaseGitHub(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
  targetVersion: string,
  releaseSha: string,
): Promise<string> {
  const tag = `v${targetVersion}`
  const remoteTag = deps
    .run('git', [
      'ls-remote',
      '--tags',
      'origin',
      `refs/tags/${tag}`,
      `refs/tags/${tag}^{}`,
    ])
    .trim()
  if (remoteTag.length > 0) {
    const remoteTagSha = parseRemoteTagSha(remoteTag, tag)
    assert(
      remoteTagSha.length > 0,
      `Unable to parse commit SHA for remote tag ${tag} on origin from ls-remote output: ${remoteTag}`,
    )
    assert(
      remoteTagSha === releaseSha.toLowerCase(),
      `Remote tag ${tag} on origin already points to ${remoteTagSha}, expected ${releaseSha}; resolve the tag mismatch before retrying.`,
    )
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
  const localTagSha = resolveLocalTagSha(deps, tag)
  if (localTagSha.length > 0) {
    assert(
      localTagSha === releaseSha,
      `Local tag ${tag} already exists at ${localTagSha}, expected ${releaseSha}; delete or resolve it before retrying.`,
    )
    deps.log(`Reusing existing local tag ${tag} at ${releaseSha}...`)
  } else {
    deps.log(`Tagging and releasing ${tag} at ${releaseSha}...`)
    deps.run('git', ['tag', '-a', tag, releaseSha, '-m', tag])
  }
  deps.run('git', ['push', 'origin', tag])
  await waitForWorkflowRun(deps, args.repo, 'release-github.yml', tag, true)
  return tag
}

export async function runPublishNpm(
  args: PublishNpmArgs,
  deps: PublishNpmDeps,
): Promise<PublishNpmResult> {
  const packages = discoverPublishablePackages(deps.readText)
  assert(packages.length > 0, 'No publishable npm packages found')
  const rootPkg = JSON.parse(deps.readText('package.json')) as {
    version: string
  }
  const existing = deps.readJournal?.()
  if (args.dryRun) {
    return buildDryRunResult(args, packages, rootPkg.version, existing)
  }

  const state = existing
    ? resumeExistingJournal(args, deps, existing)
    : await startNewRelease(args, deps, packages, rootPkg.version)

  let { journal, staged } = state
  const { targetVersion, releaseSha } = state
  const distTag = resolveDistTag(targetVersion)

  if (!journal.staged) {
    const stageRes = await stagePackagesInCi(
      args,
      deps,
      packages,
      journal,
      targetVersion,
      releaseSha,
    )
    journal = stageRes.journal
    staged = stageRes.staged
  }

  const approval = await approveAndVerifyPackages(
    deps,
    packages,
    staged,
    targetVersion,
  )
  if (approval.awaitingApproval) {
    return {
      ok: true,
      verdict: 'awaiting-approval',
      dryRun: false,
      version: targetVersion,
      releaseSha,
      repository: args.repo,
      ref: args.ref,
      distTag,
      packages,
      staged,
      approveCommand: 'pnpm run npm:approve',
      resumeCommand: 'pnpm run publish:npm',
      journalPath: npmPublishJournalPath(),
      journalActive: true,
    }
  }

  journal = { ...journal, approved: true }
  deps.writeJournal?.(journal)

  const tag = await tagAndReleaseGitHub(args, deps, targetVersion, releaseSha)
  journal = { ...journal, published: true }
  deps.writeJournal?.(journal)
  deps.archiveJournal?.(journal)
  deps.log(`Release ${tag} published on npm and GitHub.`)
  return {
    ok: true,
    verdict: 'published',
    dryRun: false,
    version: targetVersion,
    releaseSha,
    repository: args.repo,
    ref: args.ref,
    distTag,
    packages,
    staged,
    journalActive: false,
  }
}

function formatHumanPublishResult(result: PublishNpmResult): void {
  if (result.verdict === 'dry-run') {
    console.log(
      `Dry-run publish plan for v${result.version} (${result.repository}@${result.ref}, dist-tag=${result.distTag}):`,
    )
    for (const step of result.plannedSteps ?? []) {
      console.log(`  - ${step}`)
    }
    return
  }
  if (result.verdict === 'awaiting-approval') {
    console.log(
      `Packages for v${result.version} are staged and awaiting interactive 2FA approval.`,
    )
    for (const item of result.staged) {
      console.log(`  - ${item.pkg}@${item.version} (${item.stageId})`)
    }
    console.log(`Journal preserved at: ${result.journalPath}`)
    console.log(`Next steps:`)
    console.log(`  1. Run: ${result.approveCommand}`)
    console.log(`  2. Resume: ${result.resumeCommand}`)
  }
}

export async function main(argv = process.argv.slice(2)): Promise<void> {
  if (handleMetaArgs(argv)) {
    return
  }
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
          headers: {
            accept: 'application/json',
            'cache-control': 'no-cache',
          },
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
    log: msg => {
      if (!args.json) {
        console.log(msg)
      }
    },
    readJournal: () => readPublishNpmJournal(),
    writeJournal: j => writePublishNpmJournal(j),
    archiveJournal: j => archivePublishNpmJournal(j),
  }
  const result = await runPublishNpm(args, deps)
  if (args.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
    return
  }
  formatHumanPublishResult(result)
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  try {
    await main()
  } catch (error) {
    const message = formatErrorMessage(error)
    if (process.argv.slice(2).includes('--json')) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, error: message }, null, 2)}\n`,
      )
    } else {
      console.error(message)
    }
    process.exitCode = 1
  }
}
