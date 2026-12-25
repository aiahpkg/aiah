import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export const API_EXPORTS_START = '<!-- api-exports:start -->'
export const API_EXPORTS_END = '<!-- api-exports:end -->'
export const API_DOC_PATH = 'docs/api.md'
export const API_ALLOWLIST_PATH = '.config/api-undocumented-allowlist.json'

export interface ExportedSymbolInfo {
  readonly symbol: string
  readonly kind: 'value' | 'type'
  readonly entrypoint: string
  readonly sourceFile: string
}

export interface ApiSyncReport {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly synced: boolean
  readonly totalExports: number
  readonly allowlistCount: number
  readonly entrypoints: Readonly<Record<string, number>>
  readonly changedFiles: readonly string[]
}

const ENTRYPOINT_SPECS = [
  { file: 'src/index.mts', label: '@aiah/core (`.`)' },
  { file: 'src/node.mts', label: '@aiah/node' },
  { file: 'src/browser.mts', label: '@aiah/browser' },
  { file: 'src/bench/index.mts', label: '@aiah/core/bench (`./bench`)' },
  { file: 'src/title.mts', label: '@aiah/core/title (`./title`)' },
] as const

function readQuoted(source: string, start: number, quote: string): number {
  let i = start + 1
  while (i < source.length) {
    if (source[i] === '\\') {
      i += 2
      continue
    }
    if (source[i] === quote) {
      return i
    }
    i += 1
  }
  return source.length - 1
}

function stripComments(source: string): string {
  let out = ''
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i]!
    if (ch === "'" || ch === '"' || ch === '`') {
      const end = readQuoted(source, i, ch)
      out += source.slice(i, end + 1)
      i = end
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
      const end = source.indexOf('*/', i + 2)
      const close = end < 0 ? source.length - 1 : end + 1
      out += '\n'.repeat((source.slice(i, close + 1).match(/\n/g) ?? []).length)
      i = close
      continue
    }
    out += ch
  }
  return out
}

function resolveReexportTarget(
  fromFile: string,
  spec: string,
): string | undefined {
  if (!spec.startsWith('./') && !spec.startsWith('../')) {
    return undefined
  }
  const direct = path.resolve(path.dirname(fromFile), spec)
  if (existsSync(direct)) {
    return direct
  }
  return undefined
}

function collectBraceExports(
  root: string,
  resolved: string,
  relSource: string,
  cleaned: string,
  record: (symbol: string, kind: 'value' | 'type', sourceFile: string) => void,
): void {
  for (const match of cleaned.matchAll(
    /export\s+(type\s+)?\{([^}]+)\}(?:\s*from\s*['"]([^'"]+)['"])?/g,
  )) {
    const isBlockType = Boolean(match[1])
    const body = match[2] ?? ''
    const fromSpec = match[3]
    const resolvedFrom = fromSpec
      ? resolveReexportTarget(resolved, fromSpec)
      : undefined
    const sourceFile = resolvedFrom
      ? path.relative(root, resolvedFrom).replaceAll('\\', '/')
      : relSource
    for (const part of body.split(',')) {
      const trimmed = part.trim()
      if (!trimmed) {
        continue
      }
      const isItemType = isBlockType || /^type\s+/.test(trimmed)
      const withoutType = trimmed.replace(/^type\s+/, '').trim()
      const alias = withoutType.includes(' as ')
        ? withoutType
            .split(/\s+as\s+/)
            .pop()!
            .trim()
        : withoutType
      if (alias) {
        record(alias, isItemType ? 'type' : 'value', sourceFile)
      }
    }
  }
}

function collectModuleExports(
  root: string,
  absFile: string,
  entrypoint: string,
  out: Map<string, ExportedSymbolInfo>,
  visited = new Set<string>(),
): void {
  const resolved = path.resolve(absFile)
  if (visited.has(resolved) || !existsSync(resolved)) {
    return
  }
  visited.add(resolved)
  const relSource = path.relative(root, resolved).replaceAll('\\', '/')
  const cleaned = stripComments(readFileSync(resolved, 'utf8'))

  const record = (
    symbol: string,
    kind: 'value' | 'type',
    sourceFile: string,
  ) => {
    const existing = out.get(symbol)
    if (!existing || (existing.kind === 'type' && kind === 'value')) {
      out.set(symbol, { symbol, kind, entrypoint, sourceFile })
    }
  }

  collectBraceExports(root, resolved, relSource, cleaned, record)

  for (const match of cleaned.matchAll(
    /export\s+(?:declare\s+)?(?:async\s+)?(function|const|class|let|enum|interface|type)\s+([A-Za-z0-9_$]+)/g,
  )) {
    const declKind = match[1]!
    const symbol = match[2]!
    const kind =
      declKind === 'interface' || declKind === 'type' ? 'type' : 'value'
    record(symbol, kind, relSource)
  }

  for (const match of cleaned.matchAll(
    /export\s+(?:type\s+)?\*\s+from\s+['"]([^'"]+)['"]/g,
  )) {
    const target = resolveReexportTarget(resolved, match[1]!)
    if (target) {
      collectModuleExports(root, target, entrypoint, out, visited)
    }
  }
}

export function collectAllPublicExports(
  root = REPO_ROOT,
): Map<string, readonly ExportedSymbolInfo[]> {
  const byEntrypoint = new Map<string, readonly ExportedSymbolInfo[]>()
  for (const spec of ENTRYPOINT_SPECS) {
    const abs = path.resolve(root, spec.file)
    const symbols = new Map<string, ExportedSymbolInfo>()
    if (existsSync(abs)) {
      collectModuleExports(root, abs, spec.file, symbols)
    }
    const sorted = [...symbols.values()].toSorted((a, b) =>
      a.symbol.localeCompare(b.symbol),
    )
    byEntrypoint.set(spec.file, sorted)
  }
  return byEntrypoint
}

function formatMarkdownTable(
  headers: readonly string[],
  rows: ReadonlyArray<readonly string[]>,
): string {
  const widths = headers.map((header, colIdx) =>
    Math.max(header.length, ...rows.map(row => (row[colIdx] ?? '').length)),
  )
  const formatRow = (cols: readonly string[]) =>
    `| ${cols.map((col, idx) => col.padEnd(widths[idx]!)).join(' | ')} |`
  const sep = `| ${widths.map(w => '-'.repeat(w)).join(' | ')} |`
  return [formatRow(headers), sep, ...rows.map(formatRow)].join('\n')
}

export function renderApiExportsBlock(root = REPO_ROOT): {
  block: string
  totalExports: number
  entrypoints: Record<string, number>
} {
  const byEntrypoint = collectAllPublicExports(root)
  const uniqueSymbols = new Set<string>()
  const entrypoints: Record<string, number> = {}
  const sections: string[] = [
    API_EXPORTS_START,
    '',
    '## Complete Public Export Index',
    '',
    'Auto-generated from `src/index.mts`, `src/node.mts`, `src/browser.mts`, `src/bench/index.mts`, and `src/title.mts` via `pnpm run docs:api -- --sync` (verified by `pnpm run check:codify`).',
  ]

  for (const spec of ENTRYPOINT_SPECS) {
    const items = byEntrypoint.get(spec.file) ?? []
    entrypoints[spec.file] = items.length
    for (const item of items) {
      uniqueSymbols.add(item.symbol)
    }
    if (items.length === 0) {
      continue
    }
    const byModule = new Map<string, ExportedSymbolInfo[]>()
    for (const item of items) {
      const list = byModule.get(item.sourceFile) ?? []
      list.push(item)
      byModule.set(item.sourceFile, list)
    }
    const rows: Array<readonly [string, string, string]> = []
    for (const [sourceFile, group] of [...byModule.entries()].toSorted(
      ([a], [b]) => a.localeCompare(b),
    )) {
      const values = group
        .filter(g => g.kind === 'value')
        .map(g => `\`${g.symbol}\``)
      const types = group
        .filter(g => g.kind === 'type')
        .map(g => `\`${g.symbol}\``)
      const relLink = `../${sourceFile}`
      if (values.length > 0) {
        rows.push([
          values.join(', '),
          'Value',
          `[\`${sourceFile}\`](${relLink})`,
        ])
      }
      if (types.length > 0) {
        rows.push([types.join(', '), 'Type', `[\`${sourceFile}\`](${relLink})`])
      }
    }
    sections.push(
      '',
      `### ${spec.label}`,
      '',
      formatMarkdownTable(['Exports', 'Kind', 'Source'], rows),
    )
  }

  sections.push('', API_EXPORTS_END)
  return {
    block: sections.join('\n'),
    totalExports: uniqueSymbols.size,
    entrypoints,
  }
}

export function spliceApiExportsBlock(
  currentDoc: string,
  renderedBlock: string,
): string {
  const startIdx = currentDoc.indexOf(API_EXPORTS_START)
  const endIdx = currentDoc.indexOf(API_EXPORTS_END)
  if (startIdx >= 0 && endIdx > startIdx) {
    const before = currentDoc.slice(0, startIdx).trimEnd()
    const after = currentDoc.slice(endIdx + API_EXPORTS_END.length).trimStart()
    return after
      ? `${before}\n\n${renderedBlock}\n\n${after}`
      : `${before}\n\n${renderedBlock}\n`
  }
  return `${currentDoc.trimEnd()}\n\n${renderedBlock}\n`
}

export function syncApiDocs(
  root = REPO_ROOT,
  options: { readonly dryRun?: boolean | undefined } = {},
): ApiSyncReport {
  const dryRun = Boolean(options.dryRun)
  const docPath = path.resolve(root, API_DOC_PATH)
  const allowlistPath = path.resolve(root, API_ALLOWLIST_PATH)
  const { block, totalExports, entrypoints } = renderApiExportsBlock(root)
  const currentDoc = existsSync(docPath)
    ? readFileSync(docPath, 'utf8')
    : '# API Reference\n'
  const nextDoc = spliceApiExportsBlock(currentDoc, block)
  const nextAllowlist = '[]\n'
  const currentAllowlist = existsSync(allowlistPath)
    ? readFileSync(allowlistPath, 'utf8')
    : ''

  const changedFiles: string[] = []
  if (currentDoc !== nextDoc) {
    changedFiles.push(API_DOC_PATH)
    if (!dryRun) {
      writeFileSync(docPath, nextDoc, 'utf8')
    }
  }
  if (currentAllowlist !== nextAllowlist) {
    changedFiles.push(API_ALLOWLIST_PATH)
    if (!dryRun) {
      writeFileSync(allowlistPath, nextAllowlist, 'utf8')
    }
  }

  return {
    ok: true,
    dryRun,
    synced: !dryRun,
    totalExports,
    allowlistCount: 0,
    entrypoints,
    changedFiles,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Generate, sync, or verify the complete public API export index in docs/api.md and burn down .config/api-undocumented-allowlist.json.',
  help: [
    'Usage: pnpm run docs:api [--sync] [--check] [--dry-run] [--json]',
    '',
    'Options:',
    '  --sync       Update docs/api.md export index and clear .config/api-undocumented-allowlist.json',
    '  --check      Verify docs/api.md export index and allowlist are in sync without writing',
    '  --dry-run    Preview files that would change without writing',
    '  --json       Emit machine-readable JSON report',
  ].join('\n'),
  category: 'check',
  tags: ['docs', 'api', 'exports', 'sync', 'codify'],
  examples: [
    'pnpm run docs:api -- --sync',
    'pnpm run docs:api -- --check --json',
    'pnpm run docs:api -- --dry-run --json',
  ],
  npmScript: 'docs:api',
  json: 'native',
  mutates: true,
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      sync: { type: 'boolean', default: false },
      check: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
      root: { type: 'string' },
    },
    strict: true,
    allowPositionals: false,
  })
  const root = values.root ? path.resolve(values.root) : REPO_ROOT
  const dryRun = values['dry-run'] || values.check || !values.sync
  const report = syncApiDocs(root, { dryRun })
  const checkFailed = values.check && report.changedFiles.length > 0
  const finalReport = { ...report, ok: !checkFailed }

  if (values.json) {
    process.stdout.write(`${JSON.stringify(finalReport, null, 2)}\n`)
    return finalReport.ok ? 0 : 1
  }
  if (checkFailed) {
    process.stderr.write(
      `docs/api.md out of sync (${finalReport.changedFiles.join(', ')}); run \`pnpm run docs:api -- --sync\`.\n`,
    )
    return 1
  }
  process.stdout.write(
    `docs:api ${dryRun ? 'preview' : 'synced'} (${finalReport.totalExports} exports, allowlist=0, changed=${finalReport.changedFiles.length})\n`,
  )
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
