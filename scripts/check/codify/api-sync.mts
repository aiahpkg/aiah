import { existsSync, globSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'
import { stripJsComments } from './utils.mts'

export const PUBLIC_API_ENTRYPOINTS = [
  'src/index.mts',
  'src/node.mts',
  'src/browser.mts',
  'src/bench/index.mts',
  'src/title.mts',
] as const

export const API_UNDOCUMENTED_ALLOWLIST_PATH =
  '.config/api-undocumented-allowlist.json'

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
