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

import { syncCatalogDocs } from '../catalog.mts'
import { syncApiDocs } from '../docs-api.mts'
import { REPO_ROOT } from '../paths/root.mts'
import type { CodifyCheckId, CodifyReport } from './codify.mts'
import {
  computeMissingSubmoduleIgnores,
  REQUIRED_OXFMT_IGNORES,
  REQUIRED_OXLINT_IGNORES,
} from './codify.mts'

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
  rootName: string | undefined,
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
      dependencies?: Record<string, string>
      [k: string]: unknown
    }
    if (pkg.private === true) {
      continue
    }
    let dirty = false
    if (pkg.version !== rootVersion) {
      pkg.version = rootVersion
      dirty = true
    }
    if (
      rootName &&
      pkg.dependencies &&
      Object.hasOwn(pkg.dependencies, rootName) &&
      pkg.dependencies[rootName] !== rootVersion
    ) {
      pkg.dependencies[rootName] = rootVersion
      dirty = true
    }
    if (dirty) {
      changed.push(rel)
      if (!dryRun) {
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
    name?: string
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
  syncWorkspacePackageVersionsFix(
    root,
    rootPkg.name,
    rootPkg.version,
    dryRun,
    changed,
  )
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

const FIXERS: Partial<
  Record<CodifyCheckId, (root: string, dryRun: boolean) => CodifyFixAction>
> = {
  'catalog-sync': fixCatalogSync,
  'api-sync': fixApiSync,
  'formatter-guards': fixFormatterGuards,
  'release-sync': fixReleaseSync,
  'hooks-integrity': fixHooksIntegrity,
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
