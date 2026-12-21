import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'
import { readJsonFile } from './utils.mts'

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
