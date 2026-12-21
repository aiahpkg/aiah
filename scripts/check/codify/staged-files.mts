import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'

import { REPO_ROOT } from '../../paths/root.mts'
import { PUBLIC_API_ENTRYPOINTS } from './api-sync.mts'
import type { CodifyCheckResult } from './types.mts'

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
  '.vowen/snippets.lock.json',
])

const CORE_MANIFEST_PREFIXES = [
  '.config/',
  '.github/workflows/',
  '.github/actions/',
  '.git-hooks/',
  'schemas/',
  'src/schemas/generated/',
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

export function readGitNameOnly(
  root: string,
  gitArgs: readonly string[],
): string[] {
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

export function getStagedFiles(root: string): string[] {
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
