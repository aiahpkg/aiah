import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'

import {
  checkNpmPackage,
  releaseChecks,
} from '../../../.vowen/scripts/repository/checks.mts'
import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'
import { readJsonFile, stripJsComments } from './utils.mts'

function checkZeroRuntimeDependencies(
  pkg: {
    dependencies?: Record<string, string>
    optionalDependencies?: Record<string, string>
  },
  label: string,
): string[] {
  const errors: string[] = []
  for (const section of ['dependencies', 'optionalDependencies'] as const) {
    const names = Object.keys(pkg[section] ?? {})
    if (names.length > 0) {
      errors.push(
        `${label} must have zero runtime ${section} (found: ${names.join(', ')}); bundle dependencies instead.`,
      )
    }
  }
  return errors
}

function checkWorkspacePackageVersions(
  root: string,
  rootName: string,
  rootVersion: string,
): string[] {
  const errors: string[] = []
  const packagesDir = path.resolve(root, 'packages')
  if (!existsSync(packagesDir)) {
    return errors
  }
  for (const entry of readdirSync(packagesDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) {
      continue
    }
    const pkgPath = path.join(packagesDir, entry.name, 'package.json')
    if (!existsSync(pkgPath)) {
      continue
    }
    const pkg = readJsonFile<{
      name?: string
      version?: string
      private?: boolean
      dependencies?: Record<string, string>
      optionalDependencies?: Record<string, string>
    }>(pkgPath)
    if (pkg.private === true) {
      continue
    }
    const label = `packages/${entry.name}/package.json`
    errors.push(...checkZeroRuntimeDependencies(pkg, label))
    if (pkg.version !== rootVersion) {
      errors.push(
        `${label} version (${pkg.version ?? '<missing>'}) does not match root package.json (${rootVersion}).`,
      )
    }
    const coreDep = pkg.dependencies?.[rootName]
    if (coreDep !== undefined && coreDep !== rootVersion) {
      errors.push(
        `${label} dependency "${rootName}": "${coreDep}" does not match root package.json (${rootVersion}).`,
      )
    }
  }
  return errors
}

function checkWorkspacePublishPackages(root: string): string[] {
  if (!existsSync(path.resolve(root, '.config/publish.json'))) {
    return []
  }
  const errors: string[] = [...releaseChecks(root, 'publish')]
  const packagesDir = path.resolve(root, 'packages')
  if (!existsSync(packagesDir)) {
    return errors
  }
  for (const entry of readdirSync(packagesDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) {
      continue
    }
    const rel = `packages/${entry.name}/package.json`
    const full = path.resolve(root, rel)
    if (!existsSync(full)) {
      continue
    }
    const pkg = readJsonFile<{ private?: boolean }>(full)
    if (pkg.private === true) {
      continue
    }
    for (const msg of checkNpmPackage(root, rel)) {
      errors.push(`${rel}: ${msg}`)
    }
  }
  return errors
}

function extractFunctionSlice(source: string, fnName: string): string {
  const start = source.indexOf(`function ${fnName}(`)
  if (start < 0) {
    return ''
  }
  const nextFn = source.indexOf('\nfunction ', start + 1)
  const nextAsyncFn = source.indexOf('\nasync function ', start + 1)
  const nextExportFn = source.indexOf('\nexport ', start + 1)
  const ends = [nextFn, nextAsyncFn, nextExportFn].filter(idx => idx > start)
  const end = ends.length > 0 ? Math.min(...ends) : source.length
  return source.slice(start, end)
}

function checkOrderedSubstrings(
  slice: string,
  orderedTokens: readonly string[],
  label: string,
  errors: string[],
): void {
  let prevIdx = -1
  let prevToken = ''
  for (const token of orderedTokens) {
    const idx = slice.indexOf(token)
    if (idx < 0) {
      errors.push(
        `${label} is missing required step "${token}" (publish-orchestrator resilience invariant).`,
      )
      return
    }
    if (idx < prevIdx) {
      errors.push(
        `${label} executes "${token}" before "${prevToken}" (violates pre-bump ordering invariant).`,
      )
      return
    }
    prevIdx = idx
    prevToken = token
  }
}

function checkPublishWrapper(root: string, errors: string[]): void {
  const wrapperPath = path.resolve(root, 'scripts/publish-npm.mts')
  if (
    existsSync(wrapperPath) &&
    !readFileSync(wrapperPath, 'utf8').includes(
      '../.vowen/scripts/publish/npm.mts',
    )
  ) {
    errors.push(
      'scripts/publish-npm.mts must re-export from ../.vowen/scripts/publish/npm.mts.',
    )
  }
}

function checkOrchestratorPreBumpAndOrdering(
  cleaned: string,
  orchestratorRel: string,
  errors: string[],
): void {
  const guardsBody = extractFunctionSlice(cleaned, 'assertLocalGitGuards')
  for (const req of [
    "'--porcelain'",
    "'--show-current'",
    "'symbolic-ref'",
  ] as const) {
    if (!guardsBody.includes(req)) {
      errors.push(
        `${orchestratorRel} assertLocalGitGuards must check ${req} before mutating manifests.`,
      )
    }
  }

  const startBody = extractFunctionSlice(cleaned, 'startNewRelease')
  checkOrderedSubstrings(
    startBody,
    [
      'assertLocalGitGuards(',
      'planManifestUpdates(',
      'assertRegistryAvailable(',
      'runPreBumpChecks(',
      'bumpCheckCommitAndPush(',
    ],
    `${orchestratorRel} startNewRelease`,
    errors,
  )

  const preBumpBody = extractFunctionSlice(cleaned, 'runPreBumpChecks')
  for (const tool of ['oxfmt', 'oxlint', 'tsc'] as const) {
    if (!preBumpBody.includes(tool)) {
      errors.push(
        `${orchestratorRel} runPreBumpChecks must run ${tool} before bumping manifests.`,
      )
    }
  }
}

function checkOrchestratorCommitRollbackAndTags(
  cleaned: string,
  orchestratorRel: string,
  errors: string[],
): void {
  const bumpBody = extractFunctionSlice(cleaned, 'bumpCheckCommitAndPush')
  if (!bumpBody.includes('rollbackReleaseMutation(')) {
    errors.push(
      `${orchestratorRel} bumpCheckCommitAndPush must invoke rollbackReleaseMutation on failure.`,
    )
  }
  if (
    !bumpBody.includes("'--only'") ||
    !bumpBody.includes('...state.updatedPaths')
  ) {
    errors.push(
      `${orchestratorRel} bumpCheckCommitAndPush must scope git commit with "--only" and "...state.updatedPaths" so unrelated files never leak into release commits.`,
    )
  }

  const rollbackBody =
    extractFunctionSlice(cleaned, 'rollbackGitState') +
    extractFunctionSlice(cleaned, 'rollbackReleaseMutation')
  if (
    !rollbackBody.includes("'--mixed'") ||
    !rollbackBody.includes("'reset'") ||
    !rollbackBody.includes('deps.writeText(')
  ) {
    errors.push(
      `${orchestratorRel} rollback logic must reset git commits (--mixed), unstage index, and restore original manifests.`,
    )
  }

  const tagBody = extractFunctionSlice(cleaned, 'tagAndReleaseGitHub')
  if (
    !tagBody.includes('localTagSha === releaseSha') ||
    !tagBody.includes('remoteTagSha === releaseSha')
  ) {
    errors.push(
      `${orchestratorRel} tagAndReleaseGitHub must verify both local and remote tag SHAs match releaseSha.`,
    )
  }
}

export function checkPublishOrchestratorInvariants(root = REPO_ROOT): string[] {
  const orchestratorRel = '.vowen/scripts/publish/npm.mts'
  const orchestratorPath = path.resolve(root, orchestratorRel)
  if (!existsSync(orchestratorPath)) {
    return []
  }
  const errors: string[] = []
  const cleaned = stripJsComments(readFileSync(orchestratorPath, 'utf8'))
  checkOrchestratorPreBumpAndOrdering(cleaned, orchestratorRel, errors)
  checkOrchestratorCommitRollbackAndTags(cleaned, orchestratorRel, errors)
  checkPublishWrapper(root, errors)
  return errors
}

export function checkReleaseSync(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = [
    ...releaseChecks(root, 'release'),
    ...checkWorkspacePublishPackages(root),
    ...checkPublishOrchestratorInvariants(root),
  ]
  const pkgPath = path.resolve(root, 'package.json')
  const releasePath = path.resolve(root, '.config/release.json')

  if (!existsSync(pkgPath)) {
    errors.push('Missing root package.json.')
  }
  if (existsSync(pkgPath) && existsSync(releasePath)) {
    const pkg = readJsonFile<{
      name?: string
      version?: string
      dependencies?: Record<string, string>
      optionalDependencies?: Record<string, string>
    }>(pkgPath)
    errors.push(...checkZeroRuntimeDependencies(pkg, 'package.json'))
    const releaseCfg = readJsonFile<{ tag?: string }>(releasePath)
    const expectedTag = pkg.version ? `v${pkg.version}` : ''
    if (!pkg.version) {
      errors.push('Root package.json is missing a version field.')
    } else if (releaseCfg.tag !== expectedTag) {
      errors.push(
        `.config/release.json tag (${releaseCfg.tag ?? '<missing>'}) does not match package.json version (${expectedTag}).`,
      )
    }
    if (pkg.name && pkg.version) {
      errors.push(...checkWorkspacePackageVersions(root, pkg.name, pkg.version))
    }
  }

  return {
    id: 'release-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? '.config/release.json and workspace package versions match package.json.'
        : `${errors.length} release/version sync violation(s).`,
    errors,
  }
}
