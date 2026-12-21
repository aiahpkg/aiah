import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, globSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import {
  isMap,
  isScalar,
  isSeq,
  LineCounter,
  parse as parseYaml,
  parseAllDocuments,
  parseDocument,
} from 'yaml'

import {
  checkNpmPackage,
  releaseChecks,
} from '../../.vowen/scripts/repository/checks.mts'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import {
  BADGE_ASSET_PATH,
  BADGE_PLACEHOLDER,
  coverageBadgeRef,
  coverageBadgeSvg,
  findCoverageBadgeReferences,
  hasUnrecognizedCoverageBadge,
  isPublishedPackage,
  parseBadgeSvgValue,
  readmeBadgeForm,
  repoGitHubSlug,
} from '../_shared/coverage-badge.mts'
import { parseMtpPin, verifyWeightPinCoupling } from '../boot/metal/stage.mts'
import { verifyCatalogIntegrity } from '../catalog.mts'
import { REPO_ROOT } from '../paths/root.mts'
import { applyCodifyFixes } from './codify-fix.mts'
import type { CodifyFixAction, CodifyFixReport } from './codify-fix.mts'
import {
  checkBotConfigSync,
  checkHooksIntegrity,
  checkPatchContracts,
  checkScriptMetaCoverage,
  checkShellScriptsAudit,
  checkSiblingIsaParity,
  checkThinWorkflows,
  MAX_WORKFLOW_RUN_STEP_LINES,
  SIBLING_ISA_ALLOWLIST,
  SIBLING_ISA_KERNEL_FILES,
  SIBLING_ISA_KERNEL_PAIRS,
} from './codify-extra.mts'

export {
  applyCodifyFixes,
  checkBotConfigSync,
  checkHooksIntegrity,
  checkPatchContracts,
  checkScriptMetaCoverage,
  checkShellScriptsAudit,
  checkSiblingIsaParity,
  checkThinWorkflows,
  MAX_WORKFLOW_RUN_STEP_LINES,
  SIBLING_ISA_ALLOWLIST,
  SIBLING_ISA_KERNEL_FILES,
  SIBLING_ISA_KERNEL_PAIRS,
}
export type { CodifyFixAction, CodifyFixReport }

export type CodifyCheckId =
  | 'pin-coupling'
  | 'release-sync'
  | 'formatter-guards'
  | 'lockfile-sync'
  | 'api-sync'
  | 'actions-sha-pin'
  | 'coverage-badges'
  | 'catalog-sync'
  | 'script-meta-coverage'
  | 'bot-config-sync'
  | 'thin-workflows'
  | 'hooks-integrity'
  | 'sibling-isa-parity'
  | 'shell-scripts-audit'
  | 'patch-contracts'

export interface CodifyCheckResult {
  readonly id: CodifyCheckId | 'staged-files'
  readonly ok: boolean
  readonly summary: string
  readonly errors: readonly string[]
}

export interface CodifyReport {
  readonly ok: boolean
  readonly durationMs: number
  readonly checks: readonly CodifyCheckResult[]
}

export interface CodifyRunOptions {
  readonly root?: string | undefined
  readonly only?: readonly CodifyCheckId[] | undefined
  readonly changedFiles?: readonly string[] | undefined
  readonly staged?: boolean | undefined
}

const SHA256_RE = /^[0-9a-f]{64}$/
const SHA40_RE = /^[0-9a-f]{40}$/
const ACTION_PIN_RE =
  /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(?:\/[^\s@]+)?@[0-9a-f]{40}$/
const SVG_SCRIPT_RE = /<script\b/iu
const SVG_JS_URI_RE = /\bjavascript\s*:/iu
const SVG_EVENT_HANDLER_RE = /\son[a-z]+\s*=/iu

export const REQUIRED_OXFMT_IGNORES = [
  '*.c',
  '*.h',
  '*.cc',
  '*.cpp',
  '*.cxx',
  '*.hh',
  '*.hpp',
  '*.inc',
  '*.s',
  '*.S',
  'patches/**',
  '.config/**',
  '.vowen/**',
  'upstream/**',
] as const

export const REQUIRED_OXLINT_IGNORES = [
  '.config/**',
  '.vowen/**',
  'patches/**',
  'upstream/**',
] as const

const FORBIDDEN_FORMAT_EXTENSIONS = new Set([
  '.c',
  '.h',
  '.cc',
  '.cpp',
  '.cxx',
  '.hh',
  '.hpp',
  '.inc',
  '.s',
  '.S',
  '.patch',
  '.diff',
])

const PUBLIC_API_ENTRYPOINTS = [
  'src/index.mts',
  'src/node.mts',
  'src/browser.mts',
  'src/bench/index.mts',
] as const

function readJsonFile<T>(filePath: string): T {
  return JSON.parse(readFileSync(filePath, 'utf8')) as T
}

function readMtpPinSha256(
  mtpPinPath: string,
  errors: string[],
): { hasMtpPin: boolean; expectedMtpPinSha256: string } {
  if (!existsSync(mtpPinPath)) {
    return { hasMtpPin: false, expectedMtpPinSha256: '' }
  }
  const rawMtpBytes = readFileSync(mtpPinPath)
  const expectedMtpPinSha256 = createHash('sha256')
    .update(rawMtpBytes)
    .digest('hex')
  try {
    parseMtpPin(rawMtpBytes.toString('utf8'))
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
  }
  return { hasMtpPin: true, expectedMtpPinSha256 }
}

export function checkPinCoupling(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const guestPinPath = path.resolve(root, 'scripts/boot/metal/guest.pin')
  const modelPinPath = path.resolve(root, 'scripts/smolmaxxing/model.pin')
  const mtpPinPath = path.resolve(root, 'scripts/smolmaxxing/mtp.pin')

  if (!existsSync(guestPinPath)) {
    errors.push(
      'Missing required weight pin file: scripts/boot/metal/guest.pin',
    )
  }
  if (!existsSync(modelPinPath)) {
    errors.push(
      'Missing required weight pin file: scripts/smolmaxxing/model.pin',
    )
  }
  if (errors.length > 0) {
    return {
      id: 'pin-coupling',
      ok: false,
      summary: 'Required metal weight pin files are missing.',
      errors,
    }
  }

  const modelLines = readFileSync(modelPinPath, 'utf8')
    .split('\n')
    .map(l => l.trim())
  const expectedModelDigest = modelLines[3] ?? ''
  if (!SHA256_RE.test(expectedModelDigest)) {
    errors.push(
      `Invalid model digest on line 4 of scripts/smolmaxxing/model.pin: ${expectedModelDigest || '<empty>'}`,
    )
  }

  const { hasMtpPin, expectedMtpPinSha256 } = readMtpPinSha256(
    mtpPinPath,
    errors,
  )
  const guestPinRaw = readFileSync(guestPinPath, 'utf8')
  try {
    const parsed = verifyWeightPinCoupling(guestPinRaw, {
      expectedModelDigest,
      expectedMtpPinSha256,
    })
    if (hasMtpPin && (!parsed.mtpSha256 || !parsed.mtpPinSha256)) {
      errors.push(
        'scripts/smolmaxxing/mtp.pin exists but scripts/boot/metal/guest.pin only has 4 fields (expected 6 fields with mtp and mtp_pin digests).',
      )
    }
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
  }

  return {
    id: 'pin-coupling',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? 'model.pin, mtp.pin, and guest.pin digests are coupled.'
        : `${errors.length} pin coupling violation(s).`,
    errors,
  }
}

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

export function extractGitmodulePaths(raw: string): string[] {
  const seen = new Set<string>()
  const paths: string[] = []
  for (const line of raw.split(/\r?\n/)) {
    const match = /^\s*path\s*=\s*(.+?)\s*$/.exec(line)
    if (!match) {
      continue
    }
    const unquoted = match[1]!.replace(/^(['"])(.*)\1$/, '$2')
    const normalized = unquoted
      .replaceAll('\\', '/')
      .replace(/^\.\//, '')
      .replace(/\/+$/, '')
    if (normalized && !seen.has(normalized)) {
      seen.add(normalized)
      paths.push(normalized)
    }
  }
  return paths
}

export function patternCoversSubmodule(
  pattern: string,
  subPath: string,
): boolean {
  const norm = pattern
    .replaceAll('\\', '/')
    .replace(/^\.\//, '')
    .replace(/\/+$/, '')
  if (
    norm === subPath ||
    norm === `${subPath}/**` ||
    norm === `**/${subPath}` ||
    norm === `**/${subPath}/**`
  ) {
    return true
  }
  const parts = subPath.split('/')
  for (let i = 1; i < parts.length; i += 1) {
    const prefix = parts.slice(0, i).join('/')
    if (norm === `${prefix}/**` || norm === `**/${prefix}/**`) {
      return true
    }
  }
  return false
}

function recommendedSubmoduleIgnore(subPath: string): string {
  return subPath.includes('/') ? `${subPath.split('/')[0]}/**` : `${subPath}/**`
}

export function computeMissingSubmoduleIgnores(
  root: string,
  existingPatterns: readonly string[],
): string[] {
  const gitmodulesPath = path.resolve(root, '.gitmodules')
  if (!existsSync(gitmodulesPath)) {
    return []
  }
  const subPaths = extractGitmodulePaths(readFileSync(gitmodulesPath, 'utf8'))
  const missing: string[] = []
  const seen = new Set<string>()
  for (const subPath of subPaths) {
    if (!existingPatterns.some(p => patternCoversSubmodule(p, subPath))) {
      const rec = recommendedSubmoduleIgnore(subPath)
      if (!seen.has(rec)) {
        seen.add(rec)
        missing.push(rec)
      }
    }
  }
  return missing
}

function checkIgnorePatternsFile(
  filePath: string,
  label: string,
  requiredPatterns: readonly string[],
  submodulePaths: readonly string[],
): string[] {
  if (!existsSync(filePath)) {
    return [`Missing ${label}.`]
  }
  const cfg = readJsonFile<{ ignorePatterns?: unknown }>(filePath)
  const patternList = Array.isArray(cfg.ignorePatterns)
    ? cfg.ignorePatterns.filter((p): p is string => typeof p === 'string')
    : []
  const patterns = new Set(patternList)
  const errors = requiredPatterns
    .filter(required => !patterns.has(required))
    .map(
      required =>
        `${label} ignorePatterns is missing required guard "${required}".`,
    )
  for (const subPath of submodulePaths) {
    if (!patternList.some(p => patternCoversSubmodule(p, subPath))) {
      errors.push(
        `${label} ignorePatterns does not ignore submodule "${subPath}" from .gitmodules (add "${recommendedSubmoduleIgnore(subPath)}").`,
      )
    }
  }
  return errors
}

function checkRepoCommandsFormatExtensions(repoCmdPath: string): string[] {
  if (!existsSync(repoCmdPath)) {
    return []
  }
  const errors: string[] = []
  const cfg = readJsonFile<{
    fileTools?: { format?: Array<{ extensions?: string[] }> }
  }>(repoCmdPath)
  for (const tool of cfg.fileTools?.format ?? []) {
    for (const ext of tool.extensions ?? []) {
      if (FORBIDDEN_FORMAT_EXTENSIONS.has(ext)) {
        errors.push(
          `.config/repository-commands.json fileTools.format must not include native/patch extension "${ext}".`,
        )
      }
    }
  }
  return errors
}

export function checkFormatterGuards(root = REPO_ROOT): CodifyCheckResult {
  const gitmodulesPath = path.resolve(root, '.gitmodules')
  const submodulePaths = existsSync(gitmodulesPath)
    ? extractGitmodulePaths(readFileSync(gitmodulesPath, 'utf8'))
    : []
  const errors: string[] = [
    ...checkIgnorePatternsFile(
      path.resolve(root, '.oxfmtrc.json'),
      '.oxfmtrc.json',
      REQUIRED_OXFMT_IGNORES,
      submodulePaths,
    ),
    ...checkIgnorePatternsFile(
      path.resolve(root, '.oxlintrc.json'),
      '.oxlintrc.json',
      REQUIRED_OXLINT_IGNORES,
      submodulePaths,
    ),
    ...checkRepoCommandsFormatExtensions(
      path.resolve(root, '.config/repository-commands.json'),
    ),
  ]

  return {
    id: 'formatter-guards',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? '.oxfmtrc.json and .oxlintrc.json native/patch/submodule ignore guards are intact.'
        : `${errors.length} formatter/linter guard violation(s).`,
    errors,
  }
}

interface LockfileDoc {
  catalogs?: {
    default?: Record<string, { specifier?: string; version?: string }>
  }
  patchedDependencies?: Record<string, string>
  importers?: Record<
    string,
    {
      dependencies?: Record<string, { specifier?: string; version?: string }>
      devDependencies?: Record<string, { specifier?: string; version?: string }>
      optionalDependencies?: Record<
        string,
        { specifier?: string; version?: string }
      >
    }
  >
}

interface WorkspaceYaml {
  catalog?: Record<string, string>
  overrides?: Record<string, string>
  patchedDependencies?: Record<string, string>
}

function matchingOverrideValues(
  pkgName: string,
  overrides: Record<string, string>,
): string[] {
  const values: string[] = []
  for (const [selector, value] of Object.entries(overrides)) {
    if (selector === pkgName || selector.startsWith(`${pkgName}@`)) {
      values.push(String(value))
    }
  }
  return values
}

function validateCatalogSpecifier(
  sectionName: string,
  dep: string,
  lockSpec: string,
  workspaceCatalog: Record<string, string>,
  lockCatalog: Record<string, { specifier?: string; version?: string }>,
  overrideTargets: readonly string[],
): string[] {
  const wsVersion = workspaceCatalog[dep]
  if (wsVersion === undefined) {
    return [
      `package.json ${sectionName}.${dep} uses "catalog:" but "${dep}" is missing from pnpm-workspace.yaml catalog.`,
    ]
  }
  const errors: string[] = []
  const wsSpecStr = String(wsVersion)
  const allowedSpecs = new Set(['catalog:', wsSpecStr, ...overrideTargets])
  if (!allowedSpecs.has(lockSpec)) {
    errors.push(
      `pnpm-lock.yaml ${sectionName}.${dep} specifier "${lockSpec}" diverges from catalog (${wsSpecStr}).`,
    )
  }
  if (lockSpec === 'catalog:') {
    const lockedCat = lockCatalog[dep]
    if (!lockedCat || String(lockedCat.specifier ?? '') !== wsSpecStr) {
      errors.push(
        `pnpm-lock.yaml catalogs.default.${dep} (${lockedCat?.specifier ?? '<missing>'}) does not match pnpm-workspace.yaml catalog (${wsSpecStr}).`,
      )
    }
  }
  return errors
}

function validateDepSection(
  sectionName: 'dependencies' | 'devDependencies' | 'optionalDependencies',
  pkgDeps: Record<string, string>,
  lockDeps: Record<string, { specifier?: string; version?: string }>,
  workspaceCatalog: Record<string, string>,
  lockCatalog: Record<string, { specifier?: string; version?: string }>,
  overrides: Record<string, string>,
): string[] {
  const errors: string[] = []
  for (const [dep, rawSpec] of Object.entries(pkgDeps)) {
    const lockEntry = lockDeps[dep]
    if (!lockEntry) {
      errors.push(
        `package.json ${sectionName}.${dep} (${rawSpec}) is missing from pnpm-lock.yaml importers["."].${sectionName}.`,
      )
      continue
    }
    const lockSpec = String(lockEntry.specifier ?? '')
    const overrideTargets = matchingOverrideValues(dep, overrides)
    if (rawSpec === 'catalog:') {
      errors.push(
        ...validateCatalogSpecifier(
          sectionName,
          dep,
          lockSpec,
          workspaceCatalog,
          lockCatalog,
          overrideTargets,
        ),
      )
    } else if (lockSpec !== rawSpec && !overrideTargets.includes(lockSpec)) {
      errors.push(
        `pnpm-lock.yaml ${sectionName}.${dep} specifier "${lockSpec}" does not match package.json "${rawSpec}".`,
      )
    }
  }

  for (const lockDep of Object.keys(lockDeps)) {
    if (!Object.hasOwn(pkgDeps, lockDep)) {
      errors.push(
        `pnpm-lock.yaml importers["."].${sectionName}.${lockDep} is orphaned (removed from package.json).`,
      )
    }
  }
  return errors
}

function findMainLockfileDoc(lockPath: string): LockfileDoc | undefined {
  const docs = parseAllDocuments(readFileSync(lockPath, 'utf8')).map(
    doc => doc.toJSON() as LockfileDoc | null,
  )
  return (
    docs.find(doc => {
      const rootImporter = doc?.importers?.['.']
      return (
        rootImporter !== undefined &&
        Boolean(
          rootImporter.dependencies ??
          rootImporter.devDependencies ??
          rootImporter.optionalDependencies,
        )
      )
    }) ?? undefined
  )
}

function readWorkspaceYaml(wsPath: string): {
  catalog: Record<string, string>
  overrides: Record<string, string>
  patchedDependencies: Record<string, string>
} {
  if (!existsSync(wsPath)) {
    return { catalog: {}, overrides: {}, patchedDependencies: {} }
  }
  const parsed = parseYaml(readFileSync(wsPath, 'utf8')) as WorkspaceYaml | null
  return {
    catalog: parsed?.catalog ?? {},
    overrides: parsed?.overrides ?? {},
    patchedDependencies: parsed?.patchedDependencies ?? {},
  }
}

function validatePatchedDependencies(
  root: string,
  wsPatched: Record<string, string>,
  lockPatched: Record<string, string>,
): string[] {
  const errors: string[] = []
  for (const [pkgKey, relPatch] of Object.entries(wsPatched)) {
    if (!existsSync(path.resolve(root, relPatch))) {
      errors.push(
        `pnpm-workspace.yaml patchedDependencies["${pkgKey}"] references missing patch file: ${relPatch}`,
      )
    }
    if (!Object.hasOwn(lockPatched, pkgKey)) {
      errors.push(
        `pnpm-workspace.yaml patchedDependencies["${pkgKey}"] is missing from pnpm-lock.yaml patchedDependencies.`,
      )
    }
  }
  return errors
}

function validateAllDepSections(
  pkg: {
    dependencies?: Record<string, string>
    devDependencies?: Record<string, string>
    optionalDependencies?: Record<string, string>
  },
  rootImporter: NonNullable<LockfileDoc['importers']>[string],
  wsCatalog: Record<string, string>,
  lockCatalog: Record<string, { specifier?: string; version?: string }>,
  overrides: Record<string, string>,
): string[] {
  const sections = [
    'dependencies',
    'devDependencies',
    'optionalDependencies',
  ] as const
  return sections.flatMap(section =>
    validateDepSection(
      section,
      pkg[section] ?? {},
      rootImporter[section] ?? {},
      wsCatalog,
      lockCatalog,
      overrides,
    ),
  )
}

export function checkLockfileSync(root = REPO_ROOT): CodifyCheckResult {
  const pkgPath = path.resolve(root, 'package.json')
  const lockPath = path.resolve(root, 'pnpm-lock.yaml')
  const missing = [
    ...(!existsSync(pkgPath) ? ['Missing required file: package.json'] : []),
    ...(!existsSync(lockPath) ? ['Missing required file: pnpm-lock.yaml'] : []),
  ]
  if (missing.length > 0) {
    return {
      id: 'lockfile-sync',
      ok: false,
      summary: 'Required manifest or lockfile is missing.',
      errors: missing,
    }
  }

  const mainDoc = findMainLockfileDoc(lockPath)
  const rootImporter = mainDoc?.importers?.['.']
  if (!mainDoc || !rootImporter) {
    return {
      id: 'lockfile-sync',
      ok: false,
      summary: 'Failed to parse root importer from pnpm-lock.yaml.',
      errors: [
        'Unable to locate root importer (importers["."]) with dependencies in pnpm-lock.yaml.',
      ],
    }
  }

  const pkg = readJsonFile<{
    dependencies?: Record<string, string>
    devDependencies?: Record<string, string>
    optionalDependencies?: Record<string, string>
  }>(pkgPath)
  const workspace = readWorkspaceYaml(path.resolve(root, 'pnpm-workspace.yaml'))
  const lockCatalog = mainDoc.catalogs?.default ?? {}
  const errors = [
    ...validateAllDepSections(
      pkg,
      rootImporter,
      workspace.catalog,
      lockCatalog,
      workspace.overrides,
    ),
    ...validatePatchedDependencies(
      root,
      workspace.patchedDependencies,
      mainDoc.patchedDependencies ?? {},
    ),
  ]

  return {
    id: 'lockfile-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? 'package.json, pnpm-workspace.yaml catalog, and pnpm-lock.yaml specifiers are consistent.'
        : `${errors.length} lockfile specifier mismatch(es).`,
    errors,
  }
}

function readQuotedLiteral(
  source: string,
  start: number,
  quote: string,
): { text: string; end: number } {
  let i = start + 1
  while (i < source.length) {
    const ch = source[i]!
    if (ch === '\\') {
      i += 2
      continue
    }
    if (ch === quote) {
      return { text: source.slice(start, i + 1), end: i }
    }
    i += 1
  }
  return { text: source.slice(start), end: source.length - 1 }
}

function readBlockCommentEnd(
  source: string,
  start: number,
): {
  newlines: string
  end: number
} {
  const closeIndex = source.indexOf('*/', start + 2)
  const end = closeIndex < 0 ? source.length - 1 : closeIndex + 1
  const slice = source.slice(start, end + 1)
  const newlines = '\n'.repeat((slice.match(/\n/g) ?? []).length)
  return { newlines, end }
}

function stripJsComments(source: string): string {
  let out = ''
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i]!
    if (ch === "'" || ch === '"' || ch === '`') {
      const lit = readQuotedLiteral(source, i, ch)
      out += lit.text
      i = lit.end
      continue
    }
    const next = source[i + 1]
    if (ch === '/' && next === '/') {
      const nl = source.indexOf('\n', i + 2)
      if (nl < 0) {
        break
      }
      out += '\n'
      i = nl
      continue
    }
    if (ch === '/' && next === '*') {
      const block = readBlockCommentEnd(source, i)
      out += block.newlines
      i = block.end
      continue
    }
    out += ch
  }
  return out
}

export function extractExportedSymbols(source: string): Set<string> {
  const cleanedSource = stripJsComments(source)
  const symbols = new Set<string>()
  for (const match of cleanedSource.matchAll(
    /export\s+(?:type\s+)?\{([^}]+)\}/g,
  )) {
    const body = match[1] ?? ''
    for (const part of body.split(',')) {
      const cleaned = part.replace(/^type\s+/, '').trim()
      if (!cleaned) {
        continue
      }
      const alias = cleaned.includes(' as ')
        ? cleaned
            .split(/\s+as\s+/)
            .pop()!
            .trim()
        : cleaned
      if (alias) {
        symbols.add(alias)
      }
    }
  }
  for (const match of cleanedSource.matchAll(
    /export\s+(?:declare\s+)?(?:async\s+)?(?:function|const|class|let|enum|interface|type)\s+([A-Za-z0-9_$]+)/g,
  )) {
    if (match[1]) {
      symbols.add(match[1])
    }
  }
  return symbols
}

function collectEntrypointExports(
  filePath: string,
  visited = new Set<string>(),
): Set<string> {
  const resolved = path.resolve(filePath)
  if (visited.has(resolved) || !existsSync(resolved)) {
    return new Set()
  }
  visited.add(resolved)
  const raw = readFileSync(resolved, 'utf8')
  const cleaned = stripJsComments(raw)
  const symbols = extractExportedSymbols(cleaned)
  for (const match of cleaned.matchAll(
    /export\s+(?:type\s+)?\*\s+from\s+['"]([^'"]+)['"]/g,
  )) {
    const spec = match[1]
    if (!spec || (!spec.startsWith('./') && !spec.startsWith('../'))) {
      continue
    }
    const target = path.resolve(path.dirname(resolved), spec)
    for (const nested of collectEntrypointExports(target, visited)) {
      symbols.add(nested)
    }
  }
  return symbols
}

export const API_UNDOCUMENTED_ALLOWLIST_PATH =
  '.config/api-undocumented-allowlist.json'

function loadApiUndocumentedAllowlist(
  root: string,
  errors: string[],
): Set<string> {
  const allowlistPath = path.resolve(root, API_UNDOCUMENTED_ALLOWLIST_PATH)
  if (!existsSync(allowlistPath)) {
    return new Set()
  }
  try {
    const raw = JSON.parse(readFileSync(allowlistPath, 'utf8')) as unknown
    if (
      !Array.isArray(raw) ||
      raw.some(item => typeof item !== 'string' || item.trim().length === 0)
    ) {
      errors.push(
        `${API_UNDOCUMENTED_ALLOWLIST_PATH} must be a JSON array of non-empty symbol names.`,
      )
      return new Set()
    }
    const seen = new Set<string>()
    for (const sym of raw) {
      if (seen.has(sym)) {
        errors.push(
          `${API_UNDOCUMENTED_ALLOWLIST_PATH} contains duplicate symbol "${sym}".`,
        )
      }
      seen.add(sym)
    }
    return seen
  } catch (error) {
    errors.push(
      `Failed to parse ${API_UNDOCUMENTED_ALLOWLIST_PATH}: ${error instanceof Error ? error.message : String(error)}`,
    )
    return new Set()
  }
}

function validateUndocumentedExports(
  root: string,
  apiDoc: string,
  allExports: ReadonlySet<string>,
  errors: string[],
): void {
  const documentedExports = new Set<string>()
  for (const match of apiDoc.matchAll(/`([A-Za-z0-9_$]+)`/g)) {
    const symbol = match[1]!
    if (allExports.has(symbol)) {
      documentedExports.add(symbol)
    }
  }

  const allowlist = loadApiUndocumentedAllowlist(root, errors)
  for (const symbol of [...allExports].toSorted()) {
    if (!documentedExports.has(symbol) && !allowlist.has(symbol)) {
      errors.push(
        `Public export "${symbol}" is not documented in docs/api.md (document it or allowlist in ${API_UNDOCUMENTED_ALLOWLIST_PATH}).`,
      )
    }
  }
  for (const symbol of [...allowlist].toSorted()) {
    if (!allExports.has(symbol)) {
      errors.push(
        `Stale ${API_UNDOCUMENTED_ALLOWLIST_PATH} entry "${symbol}" is no longer exported (remove it to tighten the ratchet).`,
      )
    } else if (documentedExports.has(symbol)) {
      errors.push(
        `Stale ${API_UNDOCUMENTED_ALLOWLIST_PATH} entry "${symbol}" is now documented in docs/api.md (remove it to tighten the ratchet).`,
      )
    }
  }
}

function validateApiDocsLinksAndTables(
  root: string,
  allExports: ReadonlySet<string>,
): string[] {
  const errors: string[] = []
  const apiDocPath = path.resolve(root, 'docs/api.md')
  if (!existsSync(apiDocPath)) {
    return ['Missing docs/api.md (required by agents/api-and-naming.md).']
  }
  const apiDoc = readFileSync(apiDocPath, 'utf8')

  for (const match of apiDoc.matchAll(/\]\(([^)#]+)(?:#[^)]*)?\)/g)) {
    const target = match[1]?.trim()
    if (!target || /^(?:https?:|mailto:)/.test(target)) {
      continue
    }
    if (!existsSync(path.resolve(path.dirname(apiDocPath), target))) {
      errors.push(`Broken link in docs/api.md: ${target}`)
    }
  }

  for (const line of apiDoc.split('\n')) {
    if (!line.startsWith('| `')) {
      continue
    }
    const firstColumn = line.split('|')[1] ?? ''
    for (const match of firstColumn.matchAll(/`([A-Za-z0-9_$]+)`/g)) {
      const symbol = match[1]!
      if (!allExports.has(symbol)) {
        errors.push(
          `docs/api.md documents "${symbol}" which is not exported by any public entrypoint.`,
        )
      }
    }
  }

  validateUndocumentedExports(root, apiDoc, allExports, errors)
  return errors
}

function checkNoWildcardExports(rel: string, cleanedSource: string): string[] {
  const errors: string[] = []
  for (const match of cleanedSource.matchAll(
    /export\s+(?:type\s+)?\*\s+from\s+['"]([^'"]+)['"]/g,
  )) {
    errors.push(
      `Public entrypoint "${rel}" uses wildcard re-export (\`export * from "${match[1]!}"\`); use explicit named exports instead.`,
    )
  }
  return errors
}

export function checkApiSync(
  root = REPO_ROOT,
  changedFiles?: readonly string[],
): CodifyCheckResult {
  const errors: string[] = []
  const allExports = new Set<string>()
  const existingEntrypoints: string[] = []

  for (const rel of PUBLIC_API_ENTRYPOINTS) {
    const fullPath = path.resolve(root, rel)
    if (!existsSync(fullPath)) {
      continue
    }
    existingEntrypoints.push(rel)
    errors.push(
      ...checkNoWildcardExports(
        rel,
        stripJsComments(readFileSync(fullPath, 'utf8')),
      ),
    )
    const exports = collectEntrypointExports(fullPath)
    for (const symbol of exports) {
      allExports.add(symbol)
      if (symbol.endsWith('_ENV_VAR') && !symbol.startsWith('AIAH_')) {
        errors.push(
          `Public env var export "${symbol}" in ${rel} must use the AIAH_ prefix (agents/api-and-naming.md).`,
        )
      }
    }
  }

  errors.push(...validateApiDocsLinksAndTables(root, allExports))

  const testFiles = globSync('test/**/*.test.mts', { cwd: root })
  if (existingEntrypoints.length > 0 && testFiles.length === 0) {
    errors.push('No test/**/*.test.mts files found for public API coverage.')
  }

  if (changedFiles && changedFiles.length > 0) {
    const normalized = changedFiles.map(f => f.replaceAll('\\', '/'))
    const touchedPublicEntry = normalized.filter(f =>
      (PUBLIC_API_ENTRYPOINTS as readonly string[]).includes(f),
    )
    if (touchedPublicEntry.length > 0) {
      const touchedDocs = normalized.some(f => f.startsWith('docs/'))
      const touchedTests = normalized.some(f => f.startsWith('test/'))
      if (!touchedDocs) {
        errors.push(
          `Public entrypoint changed (${touchedPublicEntry.join(', ')}) without updating docs/ (agents/api-and-naming.md).`,
        )
      }
      if (!touchedTests) {
        errors.push(
          `Public entrypoint changed (${touchedPublicEntry.join(', ')}) without updating test/ (agents/api-and-naming.md).`,
        )
      }
    }
  }

  return {
    id: 'api-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `Public API (${allExports.size} exports), docs/api.md links/tables, and Aiah naming are in sync.`
        : `${errors.length} public API sync violation(s).`,
    errors,
  }
}

function validateActionUsesNode(
  node: unknown,
  relPath: string,
  lineCounter: LineCounter,
  errors: string[],
): void {
  if (!isScalar(node) || typeof node.value !== 'string') {
    return
  }
  const ref = node.value.trim()
  if (!ref || ref.startsWith('./') || ref.startsWith('docker://')) {
    return
  }
  const atIndex = ref.indexOf('@')
  const sha = atIndex >= 0 ? ref.slice(atIndex + 1) : ''
  if (!ACTION_PIN_RE.test(ref) || !SHA40_RE.test(sha)) {
    const offset = node.range?.[0] ?? 0
    const line = lineCounter.linePos(offset).line
    errors.push(
      `${relPath}:${line} uses unpinned GitHub Action "${ref}" (must be pinned to a 40-char commit SHA).`,
    )
  }
}

function inspectStepsSequence(
  stepsNode: unknown,
  relPath: string,
  lineCounter: LineCounter,
  errors: string[],
): void {
  if (!isSeq(stepsNode)) {
    return
  }
  for (const step of stepsNode.items) {
    if (isMap(step)) {
      validateActionUsesNode(
        step.get('uses', true),
        relPath,
        lineCounter,
        errors,
      )
    }
  }
}

function inspectWorkflowFileActions(
  root: string,
  relPath: string,
  errors: string[],
): void {
  const raw = readFileSync(path.resolve(root, relPath), 'utf8')
  const lineCounter = new LineCounter()
  const doc = parseDocument(raw, { lineCounter })
  if (doc.errors.length > 0) {
    errors.push(`${relPath} has invalid YAML: ${doc.errors[0]!.message}`)
    return
  }
  const jobs = doc.get('jobs', true)
  if (isMap(jobs)) {
    for (const pair of jobs.items) {
      if (!isMap(pair.value)) {
        continue
      }
      validateActionUsesNode(
        pair.value.get('uses', true),
        relPath,
        lineCounter,
        errors,
      )
      inspectStepsSequence(
        pair.value.get('steps', true),
        relPath,
        lineCounter,
        errors,
      )
    }
  }
  inspectStepsSequence(
    doc.getIn(['runs', 'steps'], true),
    relPath,
    lineCounter,
    errors,
  )
}

export function checkActionsShaPins(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const workflowFiles = [
    ...globSync('.github/workflows/*.{yml,yaml}', { cwd: root }),
    ...globSync('.github/actions/**/action.{yml,yaml}', { cwd: root }),
  ].toSorted()

  for (const relPath of workflowFiles) {
    inspectWorkflowFileActions(root, relPath, errors)
  }

  return {
    id: 'actions-sha-pin',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All external GitHub Actions across ${workflowFiles.length} workflow/action files are SHA-pinned.`
        : `${errors.length} unpinned GitHub Action reference(s).`,
    errors,
  }
}

interface CoverageBadgeTarget {
  readonly badgeRelPath: string
  readonly readmeRelPath: string
}

function readmeMentionsCoverageBadge(readmePath: string): boolean {
  if (!existsSync(readmePath)) {
    return false
  }
  const readme = readFileSync(readmePath, 'utf8')
  return (
    readmeBadgeForm(readme) !== undefined ||
    hasUnrecognizedCoverageBadge(readme)
  )
}

function discoverCoverageBadgeTargets(root: string): CoverageBadgeTarget[] {
  const targets: CoverageBadgeTarget[] = []
  if (
    existsSync(path.resolve(root, BADGE_ASSET_PATH)) ||
    readmeMentionsCoverageBadge(path.resolve(root, 'README.md'))
  ) {
    targets.push({ badgeRelPath: BADGE_ASSET_PATH, readmeRelPath: 'README.md' })
  }
  const packagesDir = path.resolve(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, { withFileTypes: true })) {
      if (!entry.isDirectory()) {
        continue
      }
      const badgeRelPath = `packages/${entry.name}/assets/coverage.svg`
      const readmeRelPath = `packages/${entry.name}/README.md`
      if (
        existsSync(path.resolve(root, badgeRelPath)) ||
        readmeMentionsCoverageBadge(path.resolve(root, readmeRelPath))
      ) {
        targets.push({ badgeRelPath, readmeRelPath })
      }
    }
  }
  return targets.toSorted((a, b) =>
    a.badgeRelPath.localeCompare(b.badgeRelPath),
  )
}

function validateSvgSafety(relPath: string, svg: string): string[] {
  const errors: string[] = []
  if (SVG_SCRIPT_RE.test(svg)) {
    errors.push(`${relPath} contains a disallowed <script> tag.`)
  }
  if (SVG_JS_URI_RE.test(svg)) {
    errors.push(`${relPath} contains a disallowed javascript: URI.`)
  }
  if (SVG_EVENT_HANDLER_RE.test(svg)) {
    errors.push(`${relPath} contains a disallowed inline event handler.`)
  }
  return errors
}

function validateReadmeCoverageReference(
  readmePath: string,
  target: CoverageBadgeTarget,
  svg: string,
  slug: string | undefined,
  skipRefCheck: boolean,
): string[] {
  if (!existsSync(readmePath)) {
    return []
  }
  const errors: string[] = []
  const readme = readFileSync(readmePath, 'utf8')
  if (hasUnrecognizedCoverageBadge(readme)) {
    errors.push(
      `${target.readmeRelPath} contains an unrecognized coverage badge reference.`,
    )
  }
  if (skipRefCheck) {
    return errors
  }
  const expectedRef = coverageBadgeRef(
    slug,
    svg,
    target.badgeRelPath,
    target.readmeRelPath,
  )
  const refs = findCoverageBadgeReferences(readme)
  if (!readme.includes(expectedRef)) {
    errors.push(
      `${target.readmeRelPath} coverage badge markup is out of sync; expected ${expectedRef}`,
    )
  } else if (refs.length !== 1 || refs[0] !== expectedRef) {
    errors.push(
      `${target.readmeRelPath} contains duplicate or stale coverage badge references (expected only ${expectedRef}).`,
    )
  }
  return errors
}

function validateSingleCoverageBadge(
  root: string,
  target: CoverageBadgeTarget,
  slug: string | undefined,
  skipRefCheck: boolean,
): string[] {
  const errors: string[] = []
  const svgPath = path.resolve(root, target.badgeRelPath)
  const readmePath = path.resolve(root, target.readmeRelPath)
  if (!existsSync(svgPath)) {
    if (
      existsSync(readmePath) &&
      hasUnrecognizedCoverageBadge(readFileSync(readmePath, 'utf8'))
    ) {
      errors.push(
        `${target.readmeRelPath} contains an unrecognized coverage badge reference.`,
      )
    }
    errors.push(
      `${target.readmeRelPath} references a coverage badge but ${target.badgeRelPath} does not exist.`,
    )
    return errors
  }
  const svg = readFileSync(svgPath, 'utf8')
  errors.push(...validateSvgSafety(target.badgeRelPath, svg))

  const value = parseBadgeSvgValue(svg)
  if (value === undefined) {
    errors.push(
      `${target.badgeRelPath} is not a Vowen-aligned coverage badge (expected aria-label="Coverage: <N>%").`,
    )
    return errors
  }
  let expectedSvg: string
  if (value === BADGE_PLACEHOLDER) {
    expectedSvg = coverageBadgeSvg(undefined)
  } else {
    const parsedPct = Number.parseInt(value, 10)
    if (!Number.isInteger(parsedPct) || parsedPct < 0 || parsedPct > 100) {
      errors.push(
        `${target.badgeRelPath} has out-of-range coverage percentage "${value}" (expected 0%..100%).`,
      )
      return errors
    }
    expectedSvg = coverageBadgeSvg(parsedPct)
  }
  if (svg !== expectedSvg) {
    errors.push(
      `${target.badgeRelPath} does not match canonical Vowen coverage badge SVG formatting.`,
    )
  }

  errors.push(
    ...validateReadmeCoverageReference(
      readmePath,
      target,
      svg,
      slug,
      skipRefCheck,
    ),
  )
  return errors
}

export function checkCoverageBadges(root = REPO_ROOT): CodifyCheckResult {
  const targets = discoverCoverageBadgeTargets(root)
  const published = isPublishedPackage(root)
  const slug = published ? repoGitHubSlug(root) : undefined
  const missingPublishedSlug = published && slug === undefined
  const errors: string[] = []

  if (targets.length > 0 && missingPublishedSlug) {
    errors.push(
      'package.json is publishable but missing a GitHub repository slug for raw.githubusercontent.com coverage badge URLs.',
    )
  }

  for (const target of targets) {
    errors.push(
      ...validateSingleCoverageBadge(root, target, slug, missingPublishedSlug),
    )
  }

  return {
    id: 'coverage-badges',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `${targets.length} Vowen-aligned coverage badge(s) and README reference(s) verified.`
        : `${errors.length} coverage badge alignment violation(s).`,
    errors,
  }
}

export function checkCatalogSync(root = REPO_ROOT): CodifyCheckResult {
  const errors = verifyCatalogIntegrity(root)
  return {
    id: 'catalog-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? 'package.json scripts, SCRIPT_META, AGENTS.md, and .config/scripts-catalog.md are in sync.'
        : `${errors.length} script catalog violation(s).`,
    errors,
  }
}

export const ALL_CODIFY_IDS: readonly CodifyCheckId[] = [
  'pin-coupling',
  'release-sync',
  'formatter-guards',
  'lockfile-sync',
  'api-sync',
  'actions-sha-pin',
  'coverage-badges',
  'catalog-sync',
  'script-meta-coverage',
  'bot-config-sync',
  'thin-workflows',
  'hooks-integrity',
  'sibling-isa-parity',
  'shell-scripts-audit',
  'patch-contracts',
]

const CODIFY_RUNNERS: Record<
  CodifyCheckId,
  (root: string, changedFiles?: readonly string[]) => CodifyCheckResult
> = {
  'pin-coupling': root => checkPinCoupling(root),
  'release-sync': root => checkReleaseSync(root),
  'formatter-guards': root => checkFormatterGuards(root),
  'lockfile-sync': root => checkLockfileSync(root),
  'api-sync': (root, changedFiles) => checkApiSync(root, changedFiles),
  'actions-sha-pin': root => checkActionsShaPins(root),
  'coverage-badges': root => checkCoverageBadges(root),
  'catalog-sync': root => checkCatalogSync(root),
  'script-meta-coverage': root => checkScriptMetaCoverage(root),
  'bot-config-sync': root => checkBotConfigSync(root),
  'thin-workflows': root => checkThinWorkflows(root),
  'hooks-integrity': root => checkHooksIntegrity(root),
  'sibling-isa-parity': root => checkSiblingIsaParity(root),
  'shell-scripts-audit': root => checkShellScriptsAudit(root),
  'patch-contracts': root => checkPatchContracts(root),
}

const CORE_MANIFEST_EXACT = new Set([
  'package.json',
  'pnpm-lock.yaml',
  'pnpm-workspace.yaml',
  'AGENTS.md',
  'README.md',
  'docs/api.md',
  'assets/coverage.svg',
  '.gitmodules',
  '.oxfmtrc.json',
  '.oxlintrc.json',
])

const CORE_MANIFEST_PREFIXES = [
  '.config/',
  '.github/workflows/',
  '.github/actions/',
  '.git-hooks/',
] as const

const CORE_MANIFEST_PATTERNS = [
  /^packages\/[^/]+\/package\.json$/,
  /^packages\/[^/]+\/README\.md$/,
  /^packages\/[^/]+\/assets\/coverage\.svg$/,
] as const

export function isCoreCodifyManifestFile(relPath: string): boolean {
  const normalized = relPath.replaceAll('\\', '/')
  return (
    CORE_MANIFEST_EXACT.has(normalized) ||
    normalized.endsWith('.pin') ||
    CORE_MANIFEST_PREFIXES.some(prefix => normalized.startsWith(prefix)) ||
    CORE_MANIFEST_PATTERNS.some(pattern => pattern.test(normalized))
  )
}

export function isCodifyGovernedFile(relPath: string): boolean {
  const normalized = relPath.replaceAll('\\', '/')
  if (isCoreCodifyManifestFile(normalized)) {
    return true
  }
  return (
    (PUBLIC_API_ENTRYPOINTS as readonly string[]).includes(normalized) ||
    ((normalized.startsWith('src/') ||
      /^packages\/[^/]+\/src\//.test(normalized)) &&
      normalized.endsWith('.mts')) ||
    (normalized.startsWith('scripts/') && normalized.endsWith('.mts')) ||
    (normalized.startsWith('test/scripts/') && normalized.endsWith('.mts')) ||
    (normalized.startsWith('.vowen/scripts/') && normalized.endsWith('.mts')) ||
    normalized.startsWith('scripts/boot/metal/kernel/')
  )
}

function readGitNameOnly(root: string, gitArgs: readonly string[]): string[] {
  try {
    const out = execFileSync('git', [...gitArgs], {
      cwd: root,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    })
    return out
      .split('\n')
      .map(line => line.trim().replaceAll('\\', '/'))
      .filter(Boolean)
  } catch {
    return []
  }
}

export function checkStagedCodifyFiles(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  if (!existsSync(path.resolve(root, '.git'))) {
    return {
      id: 'staged-files',
      ok: true,
      summary: 'No git repository detected; skipped staged-index check.',
      errors,
    }
  }
  const staged = new Set(
    readGitNameOnly(root, ['diff', '--cached', '--name-only']),
  )
  const unstaged = readGitNameOnly(root, ['diff', '--name-only'])
  for (const file of unstaged.toSorted()) {
    if (staged.has(file) && isCodifyGovernedFile(file)) {
      errors.push(
        `Partially staged codify-governed file "${file}" has unstaged working-tree edits; stage all changes to ${file} before committing.`,
      )
    } else if (staged.size > 0 && isCoreCodifyManifestFile(file)) {
      errors.push(
        `Unstaged codify-governed file "${file}" diverges from index while committing; stage all changes to ${file} before committing.`,
      )
    }
  }
  return {
    id: 'staged-files',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `Staged index is clean across codify-governed files (${staged.size} staged file(s)).`
        : `${errors.length} partially-staged or unstaged codify-governed file(s) detected.`,
    errors,
  }
}

export function runCodifyChecks(options: CodifyRunOptions = {}): CodifyReport {
  const startedAt = performance.now()
  const root = options.root ?? REPO_ROOT
  const selectedIds = options.only?.length ? options.only : ALL_CODIFY_IDS
  const checks: CodifyCheckResult[] = []
  if (options.staged) {
    checks.push(checkStagedCodifyFiles(root))
  }
  for (const id of selectedIds) {
    checks.push(CODIFY_RUNNERS[id](root, options.changedFiles))
  }
  return {
    ok: checks.every(c => c.ok),
    durationMs: Math.round(performance.now() - startedAt),
    checks,
  }
}

function getStagedFiles(root: string): string[] {
  return readGitNameOnly(root, [
    'diff',
    '--cached',
    '--name-only',
    '--diff-filter=ACMR',
  ])
}

export function getDiffBaseFiles(root: string, diffBase: string): string[] {
  const trimmed = diffBase.trim()
  if (!trimmed || trimmed.startsWith('-')) {
    throw new Error(
      'Flag --diff-base requires a valid git ref (must not be empty or start with "-").',
    )
  }
  try {
    execFileSync(
      'git',
      ['rev-parse', '--verify', '--quiet', `${trimmed}^{commit}`],
      {
        cwd: root,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    )
  } catch (error) {
    throw new Error(
      `Unable to resolve --diff-base "${trimmed}": ${error instanceof Error ? error.message : String(error)}`,
    )
  }
  try {
    const out = execFileSync(
      'git',
      ['diff', '--name-only', '--diff-filter=ACMR', `${trimmed}...HEAD`],
      { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
    )
    return out
      .split('\n')
      .map(line => line.trim().replaceAll('\\', '/'))
      .filter(Boolean)
  } catch {
    try {
      const out = execFileSync(
        'git',
        ['diff', '--name-only', '--diff-filter=ACMR', trimmed, 'HEAD'],
        { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
      )
      return out
        .split('\n')
        .map(line => line.trim().replaceAll('\\', '/'))
        .filter(Boolean)
    } catch (error) {
      throw new Error(
        `Unable to resolve --diff-base "${trimmed}": ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }
}

function parseOnlyIds(raw: string | undefined): CodifyCheckId[] | undefined {
  if (raw === undefined) {
    return undefined
  }
  const ids = raw
    .split(',')
    .map(part => part.trim())
    .filter(Boolean)
  if (ids.length === 0) {
    throw new Error(
      `Flag --only requires at least one codify check id. Valid checks: ${ALL_CODIFY_IDS.join(', ')}`,
    )
  }
  const valid = new Set<string>(ALL_CODIFY_IDS)
  for (const id of ids) {
    if (!valid.has(id)) {
      throw new Error(
        `Unknown codify check "${id}". Valid checks: ${ALL_CODIFY_IDS.join(', ')}`,
      )
    }
  }
  return ids as CodifyCheckId[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Enforce all 15 Aiah codify guardrails (weight pins, release sync, formatter guards, lockfile sync, API sync, Actions SHA pins, coverage badges, catalog, script-meta, bot config, thin workflows/actions, hooks integrity, sibling ISA parity, shell script hygiene, and patch contracts).',
  help: [
    'Usage: pnpm run check:codify [--only <id[,id...]>] [--fix [--dry-run]] [--staged] [--diff-base <ref>] [--list|--list-checks] [--json]',
    '',
    'Options:',
    '  --fix                 Auto-remediate deterministic drift (catalog-sync, api-sync, release-sync, formatter-guards, hooks-integrity)',
    '  --dry-run             With --fix, preview planned remediations without modifying files',
    '',
    'Checks:',
    '  pin-coupling          Verify model.pin + mtp.pin + guest.pin coupling',
    '  release-sync          Verify .config/release.json, .config/publish.json, workspace versions, and publish-npm orchestrator invariants',
    '  formatter-guards      Verify .oxfmtrc.json / .oxlintrc.json protect C/C++/asm/.inc/patches and .gitmodules submodules',
    '  lockfile-sync         Verify package.json, pnpm-workspace.yaml catalog, and pnpm-lock.yaml match',
    '  api-sync              Verify bidirectional src/ <-> docs/api.md sync, Aiah env naming, and staged/PR diff coupling',
    '  actions-sha-pin       Verify all external GitHub Actions are pinned to 40-char commit SHAs',
    '  coverage-badges       Verify Vowen-aligned coverage SVG badges and README raw-GitHub markup',
    '  catalog-sync          Verify package.json scripts, SCRIPT_META, AGENTS.md, and .config/scripts-catalog.md',
    '  script-meta-coverage  Verify all runnable CLI entrypoints under scripts/ use runMain, define static SCRIPT_META + mutates, and have valid relative imports',
    '  bot-config-sync       Validate .config/aiah-bot.json against schema and package.json scripts',
    '  thin-workflows        Enforce <= 3-line inline run step budget across .github/workflows/*.yml and .github/actions/**/action.yml',
    '  hooks-integrity       Verify .git-hooks/{pre-commit,pre-push}, setup:hooks, and local git core.hooksPath',
    '  sibling-isa-parity    Audit AVX2 <-> AVX-512 sibling kernel parity across core.h, gemma4.c, moe.h, moe_model.c, quant.h, quant_avx{2,512}.c, qwen35.c, and qwen35_mtp.c',
    '  shell-scripts-audit   Audit shell scripts for shebangs, strict error policy, LF endings, and bash -n syntax',
    '  patch-contracts       Audit pnpm-workspace.yaml patchedDependencies comments, unified diff integrity, and zero orphaned patches',
  ].join('\n'),
  category: 'check',
  tags: [
    'codify',
    'code-is-law',
    'code-as-law',
    'law',
    'check',
    'pins',
    'release',
    'formatter',
    'lockfile',
    'api',
    'actions',
    'sha',
    'coverage',
    'badge',
    'catalog',
  ],
  examples: [
    'pnpm run check:codify',
    'pnpm run check:codify --json',
    'pnpm run check:codify --only pin-coupling,release-sync',
    'pnpm run check:codify -- --fix --dry-run --json',
    'pnpm run check:codify --staged',
    'pnpm run check:codify -- --diff-base origin/main',
    'pnpm run check:codify --list-checks',
  ],
  npmScript: 'check:codify',
  json: 'native',
  mutates: false,
}

function resolveChangedFiles(
  root: string,
  staged: boolean,
  diffBase: string | undefined,
): string[] | undefined {
  if (!staged && diffBase === undefined) {
    return undefined
  }
  const changedSet = new Set<string>()
  if (staged) {
    for (const file of getStagedFiles(root)) {
      changedSet.add(file)
    }
  }
  if (diffBase !== undefined) {
    for (const file of getDiffBaseFiles(root, diffBase)) {
      changedSet.add(file)
    }
  }
  return [...changedSet]
}

function renderCodifyFixOutput(
  fixReport: CodifyFixReport,
  json: boolean,
): number {
  if (json) {
    process.stdout.write(`${JSON.stringify(fixReport, null, 2)}\n`)
    return fixReport.ok ? 0 : 1
  }
  for (const action of fixReport.fixed) {
    process.stdout.write(
      `${action.dryRun ? '[dry-run]' : '[fixed]'} [${action.id}] ${action.summary}\n`,
    )
  }
  if (fixReport.unfixable.length > 0) {
    process.stderr.write(
      `Unfixable check(s) require manual action: ${fixReport.unfixable.join(', ')}\n`,
    )
  }
  return fixReport.ok ? 0 : 1
}

function renderCodifyReport(report: CodifyReport, json: boolean): number {
  if (json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  for (const check of report.checks) {
    const icon = check.ok ? '✓' : '✗'
    process.stdout.write(`${icon} [${check.id}] ${check.summary}\n`)
    for (const err of check.errors) {
      process.stderr.write(`    - ${err}\n`)
    }
  }
  process.stdout.write(
    `\nCodify check ${report.ok ? 'passed' : 'failed'} (${report.checks.filter(c => c.ok).length}/${report.checks.length} ok in ${report.durationMs}ms).\n`,
  )
  return report.ok ? 0 : 1
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      only: { type: 'string' },
      fix: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      staged: { type: 'boolean', default: false },
      'diff-base': { type: 'string' },
      list: { type: 'boolean', default: false },
      'list-checks': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  if (values.list || values['list-checks']) {
    process.stdout.write(
      values.json
        ? `${JSON.stringify({ checks: ALL_CODIFY_IDS }, null, 2)}\n`
        : `${ALL_CODIFY_IDS.join('\n')}\n`,
    )
    return 0
  }

  const only = parseOnlyIds(values.only)
  const changedFiles = resolveChangedFiles(
    REPO_ROOT,
    values.staged,
    values['diff-base'],
  )
  const runOnce = () =>
    runCodifyChecks({
      root: REPO_ROOT,
      only,
      changedFiles,
      staged: values.staged,
    })
  const report = runOnce()

  if (values.fix) {
    const fixReport = applyCodifyFixes(report, runOnce, {
      root: REPO_ROOT,
      dryRun: values['dry-run'],
    })
    return renderCodifyFixOutput(fixReport, values.json)
  }

  return renderCodifyReport(report, values.json)
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
