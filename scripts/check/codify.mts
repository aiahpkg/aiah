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

import { releaseChecks } from '../../.vowen/scripts/repository/checks.mts'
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
import {
  checkBotConfigSync,
  checkHooksIntegrity,
  checkScriptMetaCoverage,
  checkSiblingIsaParity,
  checkThinWorkflows,
  MAX_WORKFLOW_RUN_STEP_LINES,
  SIBLING_ISA_ALLOWLIST,
  SIBLING_ISA_KERNEL_FILES,
} from './codify-extra.mts'

export {
  checkBotConfigSync,
  checkHooksIntegrity,
  checkScriptMetaCoverage,
  checkSiblingIsaParity,
  checkThinWorkflows,
  MAX_WORKFLOW_RUN_STEP_LINES,
  SIBLING_ISA_ALLOWLIST,
  SIBLING_ISA_KERNEL_FILES,
}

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

export interface CodifyCheckResult {
  readonly id: CodifyCheckId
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
] as const

export const REQUIRED_OXLINT_IGNORES = [
  '.config/**',
  '.vowen/**',
  'patches/**',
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
    }>(pkgPath)
    if (pkg.private === true) {
      continue
    }
    const label = `packages/${entry.name}/package.json`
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

export function checkReleaseSync(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = [...releaseChecks(root, 'release')]
  const pkgPath = path.resolve(root, 'package.json')
  const releasePath = path.resolve(root, '.config/release.json')

  if (!existsSync(pkgPath)) {
    errors.push('Missing root package.json.')
  }
  if (existsSync(pkgPath) && existsSync(releasePath)) {
    const pkg = readJsonFile<{ name?: string; version?: string }>(pkgPath)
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

function checkIgnorePatternsFile(
  filePath: string,
  label: string,
  requiredPatterns: readonly string[],
): string[] {
  if (!existsSync(filePath)) {
    return [`Missing ${label}.`]
  }
  const cfg = readJsonFile<{ ignorePatterns?: unknown }>(filePath)
  const patterns = new Set(
    Array.isArray(cfg.ignorePatterns)
      ? cfg.ignorePatterns.filter((p): p is string => typeof p === 'string')
      : [],
  )
  return requiredPatterns
    .filter(required => !patterns.has(required))
    .map(
      required =>
        `${label} ignorePatterns is missing required guard "${required}".`,
    )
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
  const errors: string[] = [
    ...checkIgnorePatternsFile(
      path.resolve(root, '.oxfmtrc.json'),
      '.oxfmtrc.json',
      REQUIRED_OXFMT_IGNORES,
    ),
    ...checkIgnorePatternsFile(
      path.resolve(root, '.oxlintrc.json'),
      '.oxlintrc.json',
      REQUIRED_OXLINT_IGNORES,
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
        ? '.oxfmtrc.json and .oxlintrc.json native/patch ignore guards are intact.'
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
    if (
      !target ||
      target.startsWith('http://') ||
      target.startsWith('https://') ||
      target.startsWith('mailto:')
    ) {
      continue
    }
    const resolved = path.resolve(path.dirname(apiDocPath), target)
    if (!existsSync(resolved)) {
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
}

export function runCodifyChecks(options: CodifyRunOptions = {}): CodifyReport {
  const startedAt = performance.now()
  const root = options.root ?? REPO_ROOT
  const selectedIds = options.only?.length ? options.only : ALL_CODIFY_IDS
  const checks = selectedIds.map(id =>
    CODIFY_RUNNERS[id](root, options.changedFiles),
  )
  return {
    ok: checks.every(c => c.ok),
    durationMs: Math.round(performance.now() - startedAt),
    checks,
  }
}

function getStagedFiles(root: string): string[] {
  try {
    const out = execFileSync(
      'git',
      ['diff', '--cached', '--name-only', '--diff-filter=ACMR'],
      { cwd: root, encoding: 'utf8' },
    )
    return out
      .split('\n')
      .map(line => line.trim())
      .filter(Boolean)
  } catch {
    return []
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
    'Enforce all 13 Aiah codify guardrails (weight pins, release sync, formatter guards, lockfile sync, API sync, Actions SHA pins, coverage badges, catalog, script-meta, bot config, thin workflows, hooks integrity, and sibling ISA parity).',
  help: [
    'Usage: pnpm run check:codify [--only <id[,id...]>] [--staged] [--list|--list-checks] [--json]',
    '',
    'Checks:',
    '  pin-coupling          Verify model.pin + mtp.pin + guest.pin coupling',
    '  release-sync          Verify .config/release.json and workspace versions match package.json',
    '  formatter-guards      Verify .oxfmtrc.json / .oxlintrc.json protect C/C++/asm/.inc/patches',
    '  lockfile-sync         Verify package.json, pnpm-workspace.yaml catalog, and pnpm-lock.yaml match',
    '  api-sync              Verify src/ public exports, Aiah env naming, docs/api.md links/tables, and staged src/docs/test coupling',
    '  actions-sha-pin       Verify all external GitHub Actions are pinned to 40-char commit SHAs',
    '  coverage-badges       Verify Vowen-aligned coverage SVG badges and README raw-GitHub markup',
    '  catalog-sync          Verify package.json scripts, SCRIPT_META, AGENTS.md, and .config/scripts-catalog.md',
    '  script-meta-coverage  Verify all runnable CLI entrypoints under scripts/ use runMain and define static SCRIPT_META',
    '  bot-config-sync       Validate .config/aiah-bot.json against schema and package.json scripts',
    '  thin-workflows        Enforce <= 10-line inline run step budget across .github/workflows/*.yml',
    '  hooks-integrity       Verify .git-hooks/{pre-commit,pre-push}, setup:hooks, and local git core.hooksPath',
    '  sibling-isa-parity    Audit AVX2 <-> AVX-512 sibling kernel parity across core.h, qwen35.c, gemma4.c, and moe_model.c',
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
    'pnpm run check:codify --staged',
    'pnpm run check:codify --list-checks',
  ],
  npmScript: 'check:codify',
  json: 'native',
}

async function main(): Promise<number> {
  const { values } = parseArgs({
    options: {
      only: { type: 'string' },
      staged: { type: 'boolean', default: false },
      list: { type: 'boolean', default: false },
      'list-checks': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  if (values.list || values['list-checks']) {
    if (values.json) {
      process.stdout.write(
        `${JSON.stringify({ checks: ALL_CODIFY_IDS }, null, 2)}\n`,
      )
    } else {
      process.stdout.write(`${ALL_CODIFY_IDS.join('\n')}\n`)
    }
    return 0
  }

  const only = parseOnlyIds(values.only)
  const changedFiles = values.staged ? getStagedFiles(REPO_ROOT) : undefined
  const report = runCodifyChecks({ root: REPO_ROOT, only, changedFiles })

  if (values.json) {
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

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
