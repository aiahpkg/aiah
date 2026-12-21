import { execFileSync } from 'node:child_process'
import {
  chmodSync,
  existsSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import path from 'node:path'

import {
  BADGE_PLACEHOLDER,
  coverageBadgeRef,
  coverageBadgeSvg,
  findCoverageBadgeReferences,
  isPublishedPackage,
  parseBadgeSvgValue,
  repoGitHubSlug,
  updateReadmeCoverageBadge,
} from '../_shared/coverage-badge.mts'
import { syncCatalogDocs } from '../catalog.mts'
import { syncApiDocs } from '../docs-api.mts'
import { REPO_ROOT } from '../paths/root.mts'
import { discoverCoverageBadgeTargets } from './codify/coverage-badges.mts'
import {
  computeMissingSubmoduleIgnores,
  REQUIRED_OXFMT_IGNORES,
  REQUIRED_OXLINT_IGNORES,
} from './codify/formatter-guards.mts'
import { rebuildGeneratedSchemas } from './codify/schemas-sync.mts'
import {
  SNIPPETS_LOCK_PATH,
  syncSnippetsLock,
} from './codify/snippets-lock-sync.mts'
import type { CodifyCheckId, CodifyReport } from './codify/types.mts'

export interface CodifyFixAction {
  readonly id: CodifyCheckId
  readonly applied: boolean
  readonly dryRun: boolean
  readonly summary: string
  readonly changedFiles: readonly string[]
}

export interface CodifyFixReport {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly fixed: readonly CodifyFixAction[]
  readonly unfixable: readonly CodifyCheckId[]
  readonly before: CodifyReport
  readonly after: CodifyReport
}

function fixFormatterGuards(root: string, dryRun: boolean): CodifyFixAction {
  const changed: string[] = []
  for (const [rel, required] of [
    ['.oxfmtrc.json', REQUIRED_OXFMT_IGNORES],
    ['.oxlintrc.json', REQUIRED_OXLINT_IGNORES],
  ] as const) {
    const abs = path.resolve(root, rel)
    if (!existsSync(abs)) {
      continue
    }
    const cfg = JSON.parse(readFileSync(abs, 'utf8')) as {
      ignorePatterns?: string[]
      [k: string]: unknown
    }
    const existing = Array.isArray(cfg.ignorePatterns) ? cfg.ignorePatterns : []
    const missingStatic = required.filter(p => !existing.includes(p))
    const missingSubmodules = computeMissingSubmoduleIgnores(root, [
      ...existing,
      ...missingStatic,
    ])
    const missing = [...missingStatic, ...missingSubmodules]
    if (missing.length > 0) {
      changed.push(rel)
      if (!dryRun) {
        cfg.ignorePatterns = [...existing, ...missing]
        writeFileSync(abs, `${JSON.stringify(cfg, null, 2)}\n`, 'utf8')
      }
    }
  }
  return {
    id: 'formatter-guards',
    applied: changed.length > 0 && !dryRun,
    dryRun,
    summary:
      changed.length > 0
        ? `Restored required ignore patterns in ${changed.join(', ')}.`
        : 'Formatter/linter ignore guards already intact.',
    changedFiles: changed,
  }
}

function syncWorkspacePackageVersionsFix(
  root: string,
  rootVersion: string,
  dryRun: boolean,
  changed: string[],
): void {
  const packagesDir = path.resolve(root, 'packages')
  if (!existsSync(packagesDir)) {
    return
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
    const pkg = JSON.parse(readFileSync(full, 'utf8')) as {
      private?: boolean
      version?: string
      [k: string]: unknown
    }
    if (pkg.private === true) {
      continue
    }
    if (pkg.version !== rootVersion) {
      changed.push(rel)
      if (!dryRun) {
        pkg.version = rootVersion
        writeFileSync(full, `${JSON.stringify(pkg, null, 2)}\n`, 'utf8')
      }
    }
  }
}

function fixReleaseSync(root: string, dryRun: boolean): CodifyFixAction {
  const pkgPath = path.resolve(root, 'package.json')
  if (!existsSync(pkgPath)) {
    return {
      id: 'release-sync',
      applied: false,
      dryRun,
      summary: 'Root package.json missing; cannot sync versions.',
      changedFiles: [],
    }
  }
  const rootPkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as {
    version?: string
  }
  if (!rootPkg.version) {
    return {
      id: 'release-sync',
      applied: false,
      dryRun,
      summary: 'Root package.json missing version.',
      changedFiles: [],
    }
  }
  const changed: string[] = []
  const expectedTag = `v${rootPkg.version}`
  const releasePath = path.resolve(root, '.config/release.json')
  if (existsSync(releasePath)) {
    const releaseCfg = JSON.parse(readFileSync(releasePath, 'utf8')) as {
      tag?: string
      [k: string]: unknown
    }
    if (releaseCfg.tag !== expectedTag) {
      changed.push('.config/release.json')
      if (!dryRun) {
        releaseCfg.tag = expectedTag
        writeFileSync(
          releasePath,
          `${JSON.stringify(releaseCfg, null, 2)}\n`,
          'utf8',
        )
      }
    }
  }
  syncWorkspacePackageVersionsFix(root, rootPkg.version, dryRun, changed)
  return {
    id: 'release-sync',
    applied: changed.length > 0 && !dryRun,
    dryRun,
    summary:
      changed.length > 0
        ? `Synced version ${rootPkg.version} / ${expectedTag} in ${changed.join(', ')}.`
        : 'Release tag and workspace package versions already synced.',
    changedFiles: changed,
  }
}

function fixHooksIntegrity(root: string, dryRun: boolean): CodifyFixAction {
  const changed: string[] = []
  for (const hookName of ['pre-commit', 'pre-push'] as const) {
    const rel = `.git-hooks/${hookName}`
    const abs = path.resolve(root, rel)
    if (
      existsSync(abs) &&
      process.platform !== 'win32' &&
      (statSync(abs).mode & 0o111) === 0
    ) {
      changed.push(rel)
      if (!dryRun) {
        chmodSync(abs, 0o755)
      }
    }
  }
  if (existsSync(path.resolve(root, '.git'))) {
    let current = ''
    try {
      current = execFileSync(
        'git',
        ['config', '--local', '--get', 'core.hooksPath'],
        { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
      ).trim()
    } catch {
      current = ''
    }
    if (current !== '.git-hooks') {
      changed.push('.git/config (core.hooksPath=.git-hooks)')
      if (!dryRun) {
        execFileSync(
          'git',
          ['config', '--local', 'core.hooksPath', '.git-hooks'],
          {
            cwd: root,
            stdio: 'ignore',
          },
        )
      }
    }
  }
  return {
    id: 'hooks-integrity',
    applied: changed.length > 0 && !dryRun,
    dryRun,
    summary:
      changed.length > 0
        ? `Remediated git hooks: ${changed.join(', ')}.`
        : 'Git hooks and core.hooksPath already intact.',
    changedFiles: changed,
  }
}

function fixCatalogSync(root: string, dryRun: boolean): CodifyFixAction {
  if (!dryRun) {
    syncCatalogDocs(root)
  }
  return {
    id: 'catalog-sync',
    applied: !dryRun,
    dryRun,
    summary: dryRun
      ? 'Would regenerate AGENTS.md and .config/scripts-catalog.md via syncCatalogDocs.'
      : 'Regenerated AGENTS.md and .config/scripts-catalog.md.',
    changedFiles: ['AGENTS.md', '.config/scripts-catalog.md'],
  }
}

function fixApiSync(root: string, dryRun: boolean): CodifyFixAction {
  const res = syncApiDocs(root, { dryRun })
  return {
    id: 'api-sync',
    applied: res.changedFiles.length > 0 && !dryRun,
    dryRun,
    summary:
      res.changedFiles.length > 0
        ? `${dryRun ? 'Would sync' : 'Synced'} ${res.totalExports} public exports in ${res.changedFiles.join(', ')}.`
        : 'docs/api.md export index and allowlist already synced.',
    changedFiles: res.changedFiles,
  }
}

function canonicalizeBadgeSvg(svg: string): string | undefined {
  const value = parseBadgeSvgValue(svg)
  if (value === undefined) {
    return undefined
  }
  if (value === BADGE_PLACEHOLDER) {
    return coverageBadgeSvg(undefined)
  }
  const pct = Number.parseInt(value, 10)
  return Number.isInteger(pct) && pct >= 0 && pct <= 100
    ? coverageBadgeSvg(pct)
    : undefined
}

function replaceReadmeBadgeSingle(readme: string, expectedRef: string): string {
  const refs = findCoverageBadgeReferences(readme)
  if (refs.length === 1 && refs[0] === expectedRef) {
    return readme
  }
  if (refs.length <= 1) {
    return updateReadmeCoverageBadge(readme, expectedRef)
  }
  let updated = updateReadmeCoverageBadge(readme, expectedRef)
  for (let i = 1; i < refs.length; i += 1) {
    const extra = refs[i]!
    const idx = updated.lastIndexOf(extra)
    if (idx > updated.indexOf(expectedRef)) {
      updated = `${updated.slice(0, idx)}${updated.slice(idx + extra.length)}`
    }
  }
  return updated
}

function fixSingleCoverageBadgeTarget(
  root: string,
  target: { readonly badgeRelPath: string; readonly readmeRelPath: string },
  slug: string | undefined,
  dryRun: boolean,
  changed: string[],
): void {
  const svgPath = path.resolve(root, target.badgeRelPath)
  if (!existsSync(svgPath)) {
    return
  }
  const rawSvg = readFileSync(svgPath, 'utf8')
  const canonical = canonicalizeBadgeSvg(rawSvg)
  const effectiveSvg = canonical ?? rawSvg
  if (canonical !== undefined && rawSvg !== canonical) {
    changed.push(target.badgeRelPath)
    if (!dryRun) {
      writeFileSync(svgPath, canonical, 'utf8')
    }
  }
  const readmePath = path.resolve(root, target.readmeRelPath)
  if (!existsSync(readmePath)) {
    return
  }
  const readme = readFileSync(readmePath, 'utf8')
  const expectedRef = coverageBadgeRef(
    slug,
    effectiveSvg,
    target.badgeRelPath,
    target.readmeRelPath,
  )
  try {
    const nextReadme = replaceReadmeBadgeSingle(readme, expectedRef)
    if (nextReadme !== readme) {
      changed.push(target.readmeRelPath)
      if (!dryRun) {
        writeFileSync(readmePath, nextReadme, 'utf8')
      }
    }
  } catch {
    // Skip READMEs without a heading or badge anchor.
  }
}

function fixCoverageBadges(root: string, dryRun: boolean): CodifyFixAction {
  const targets = discoverCoverageBadgeTargets(root)
  const published = isPublishedPackage(root)
  const slug = published ? repoGitHubSlug(root) : undefined
  if (published && slug === undefined) {
    return {
      id: 'coverage-badges',
      applied: false,
      dryRun,
      summary:
        'Cannot auto-fix coverage badges: package.json is missing a GitHub repository slug.',
      changedFiles: [],
    }
  }
  const changed: string[] = []
  for (const target of targets) {
    fixSingleCoverageBadgeTarget(root, target, slug, dryRun, changed)
  }
  return {
    id: 'coverage-badges',
    applied: changed.length > 0 && !dryRun,
    dryRun,
    summary:
      changed.length > 0
        ? `${dryRun ? 'Would align' : 'Aligned'} coverage badge SVG/README markup in ${changed.join(', ')}.`
        : 'Coverage badges and README references already aligned.',
    changedFiles: changed,
  }
}

function fixSchemasSync(root: string, dryRun: boolean): CodifyFixAction {
  const res = rebuildGeneratedSchemas(root, dryRun)
  return {
    id: 'schemas-sync',
    applied: res.changedFiles.length > 0 && !dryRun,
    dryRun,
    summary: dryRun
      ? `Would rebuild compiled schemas via ata build${res.removedOrphans.length > 0 ? ` and remove ${res.removedOrphans.length} orphan(s)` : ''}.`
      : `Rebuilt compiled schemas via ata build${res.removedOrphans.length > 0 ? ` and removed ${res.removedOrphans.length} orphan(s)` : ''}.`,
    changedFiles: res.changedFiles,
  }
}

function fixSnippetsLockSync(root: string, dryRun: boolean): CodifyFixAction {
  const res = syncSnippetsLock(root, dryRun)
  const changed = res.updatedFiles.length > 0 ? [SNIPPETS_LOCK_PATH] : []
  return {
    id: 'snippets-lock-sync',
    applied: changed.length > 0 && !dryRun,
    dryRun,
    summary:
      res.updatedFiles.length > 0
        ? `${dryRun ? 'Would update' : 'Updated'} ${res.updatedFiles.length} SHA-256 hash(es) in ${SNIPPETS_LOCK_PATH} (${res.updatedFiles.join(', ')}).`
        : `${SNIPPETS_LOCK_PATH} hashes already match disk.`,
    changedFiles: changed,
  }
}

const FIXERS: Partial<
  Record<CodifyCheckId, (root: string, dryRun: boolean) => CodifyFixAction>
> = {
  'catalog-sync': fixCatalogSync,
  'api-sync': fixApiSync,
  'formatter-guards': fixFormatterGuards,
  'release-sync': fixReleaseSync,
  'hooks-integrity': fixHooksIntegrity,
  'coverage-badges': fixCoverageBadges,
  'schemas-sync': fixSchemasSync,
  'snippets-lock-sync': fixSnippetsLockSync,
}

export function applyCodifyFixes(
  before: CodifyReport,
  rerun: () => CodifyReport,
  options: {
    readonly root?: string | undefined
    readonly dryRun?: boolean | undefined
  } = {},
): CodifyFixReport {
  const root = options.root ?? REPO_ROOT
  const dryRun = Boolean(options.dryRun)
  const fixed: CodifyFixAction[] = []
  const unfixable: CodifyCheckId[] = []

  for (const check of before.checks) {
    if (check.ok || check.id === 'staged-files') {
      continue
    }
    const fixer = FIXERS[check.id]
    if (fixer) {
      fixed.push(fixer(root, dryRun))
    } else {
      unfixable.push(check.id)
    }
  }

  const after = dryRun || fixed.length === 0 ? before : rerun()
  return {
    ok: dryRun ? true : after.ok,
    dryRun,
    fixed,
    unfixable,
    before,
    after,
  }
}
