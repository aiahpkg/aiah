import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { parse as parseYaml, parseAllDocuments } from 'yaml'

import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'
import { readJsonFile } from './utils.mts'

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
