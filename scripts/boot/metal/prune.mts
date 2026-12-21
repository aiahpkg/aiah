import { execFileSync } from 'node:child_process'
import { existsSync, globSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'
import { repoGitHubSlug } from '../../_shared/coverage-badge.mts'
import { REPO_ROOT } from '../../paths/root.mts'

const SHA256_DIGEST_RE = /sha256:([0-9a-f]{64})/g
const HEX64_RE = /^[0-9a-f]{64}$/
const TOK_CACHE_PREFIX = 'aiah-metal-tok'

export interface MetalPinSnapshot {
  readonly preservedDigests: readonly string[]
  readonly preservedCacheKeys: readonly string[]
  readonly sources: readonly string[]
}

export interface GhcrVersionEntry {
  readonly id: number
  readonly name: string
  readonly tags: readonly string[]
}

export interface ActionsCacheEntry {
  readonly id: number
  readonly key: string
  readonly sizeInBytes?: number | undefined
}

export interface MetalPruneOptions {
  readonly root?: string | undefined
  readonly owner?: string | undefined
  readonly repo?: string | undefined
  readonly packageName?: string | undefined
  readonly ghcr?: boolean | undefined
  readonly caches?: boolean | undefined
  readonly dryRun?: boolean | undefined
}

export interface MetalPruneDeps {
  readonly runCmd?:
    | ((
        cmd: string,
        args: readonly string[],
        cwd: string,
        timeoutMs: number,
      ) => string)
    | undefined
}

export interface MetalPruneSectionReport<T> {
  readonly enabled: boolean
  readonly status: 'ok' | 'skipped' | 'unavailable' | 'error'
  readonly message?: string | undefined
  readonly preserved: readonly T[]
  readonly candidates: readonly T[]
  readonly deleted: readonly T[]
}

export interface MetalPruneReport {
  readonly ok: boolean
  readonly verdict: 'pruned' | 'nothing-to-prune' | 'dry-run' | 'fail'
  readonly dryRun: boolean
  readonly owner: string
  readonly repo: string
  readonly packageName: string
  readonly pins: MetalPinSnapshot
  readonly ghcr: MetalPruneSectionReport<GhcrVersionEntry>
  readonly caches: MetalPruneSectionReport<ActionsCacheEntry>
  readonly plannedCommands: readonly string[]
  readonly errors: readonly string[]
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Prune untagged unpinned GHCR aiah-llama container versions and stale `aiah-metal-tok*` / `aiah-metal-tokenizer*` Actions caches while preserving pinned digests and active caches.',
  help: [
    'Usage: pnpm run metal:prune [--ghcr] [--caches] [--owner <org>] [--repo <owner/repo>] [--package <name>] [--dry-run] [--json]',
    '',
    'Options:',
    '  --ghcr              Prune untagged unpinned GHCR package versions (default: both --ghcr and --caches)',
    '  --caches            Prune stale aiah-metal-tok* / aiah-metal-tokenizer* Actions caches',
    '  --owner <org>       GHCR package owner (default: inferred from package.json repository)',
    '  --repo <owner/repo> GitHub repository slug (default: inferred from package.json repository)',
    '  --package <name>    GHCR container package name (default: aiah-llama)',
    '  --dry-run           Inspect pins and print planned deletions without deleting anything',
    '  --json              Emit machine-readable JSON report',
  ].join('\n'),
  category: 'metal',
  tags: ['metal', 'prune', 'ghcr', 'caches', 'cleanup', 'oci', 'tokenizer'],
  examples: [
    'pnpm run metal:prune -- --dry-run --json',
    'pnpm run metal:prune -- --ghcr --dry-run',
    'pnpm run metal:prune -- --caches',
  ],
  npmScript: 'metal:prune',
  json: 'native',
  mutates: true,
}

function defaultRunCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
  timeoutMs: number,
): string {
  return execFileSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: timeoutMs,
  }).trim()
}

export function readMetalPinSnapshot(root = REPO_ROOT): MetalPinSnapshot {
  const digests = new Set<string>()
  const cacheKeys = new Set<string>()
  const sources: string[] = []

  const guestPins = globSync('scripts/boot/metal/guest*.pin', { cwd: root })
    .map(p => p.replaceAll('\\', '/'))
    .toSorted()
  for (const rel of guestPins) {
    const abs = path.resolve(root, rel)
    if (!existsSync(abs)) {
      continue
    }
    sources.push(rel)
    const raw = readFileSync(abs, 'utf8').trim()
    for (const m of raw.matchAll(SHA256_DIGEST_RE)) {
      digests.add(`sha256:${m[1]!}`)
    }
    const fields = raw.split(/\s+/).filter(Boolean)
    const tokSha = fields[3]
    if (tokSha && HEX64_RE.test(tokSha)) {
      cacheKeys.add(`aiah-metal-tok-v1-${tokSha}`)
    }
  }

  const imagesPinRel = 'scripts/smolmaxxing/images.pin'
  const imagesPinPath = path.resolve(root, imagesPinRel)
  if (existsSync(imagesPinPath)) {
    sources.push(imagesPinRel)
    const raw = readFileSync(imagesPinPath, 'utf8')
    for (const m of raw.matchAll(SHA256_DIGEST_RE)) {
      digests.add(`sha256:${m[1]!}`)
    }
  }

  return {
    preservedDigests: [...digests].toSorted(),
    preservedCacheKeys: [...cacheKeys].toSorted(),
    sources,
  }
}

function findJsonValueEnd(text: string, start: number): number {
  const open = text[start]
  const close = open === '[' ? ']' : open === '{' ? '}' : undefined
  if (!close) {
    throw new Error(`Unexpected JSON token "${open ?? ''}" at offset ${start}.`)
  }
  let depth = 0
  let inString = false
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i]!
    if (inString) {
      if (ch === '\\') {
        i += 1
      } else if (ch === '"') {
        inString = false
      }
      continue
    }
    if (ch === '"') {
      inString = true
    } else if (ch === open) {
      depth += 1
    } else if (ch === close) {
      depth -= 1
      if (depth === 0) {
        return i
      }
    }
  }
  throw new Error(`Unterminated JSON payload starting at offset ${start}.`)
}

export function parseConcatenatedJsonArrays<T>(raw: string): T[] {
  const trimmed = raw.trim()
  if (!trimmed) {
    return []
  }
  const items: T[] = []
  let pos = 0
  while (pos < trimmed.length) {
    while (pos < trimmed.length && /\s/.test(trimmed[pos]!)) {
      pos += 1
    }
    if (pos >= trimmed.length) {
      break
    }
    const end = findJsonValueEnd(trimmed, pos)
    const chunk = JSON.parse(trimmed.slice(pos, end + 1)) as unknown
    if (Array.isArray(chunk)) {
      items.push(...(chunk as T[]))
    } else {
      items.push(chunk as T)
    }
    pos = end + 1
  }
  return items
}

function parseGhcrVersions(raw: string): GhcrVersionEntry[] {
  const rows = parseConcatenatedJsonArrays<Record<string, unknown>>(raw)
  const out: GhcrVersionEntry[] = []
  for (const row of rows) {
    const id = typeof row.id === 'number' ? row.id : Number(row.id)
    const name = typeof row.name === 'string' ? row.name : ''
    if (!Number.isFinite(id) || !name) {
      continue
    }
    const meta = row.metadata as { container?: { tags?: unknown } } | undefined
    const tags = Array.isArray(meta?.container?.tags)
      ? meta.container.tags.filter((t): t is string => typeof t === 'string')
      : []
    out.push({ id, name, tags })
  }
  return out
}

function parseActionsCaches(raw: string): ActionsCacheEntry[] {
  const chunks = parseConcatenatedJsonArrays<
    { actions_caches?: unknown } | Record<string, unknown>
  >(raw)
  const rows: Array<Record<string, unknown>> = []
  for (const chunk of chunks) {
    if (chunk && Array.isArray(chunk.actions_caches)) {
      rows.push(...(chunk.actions_caches as Array<Record<string, unknown>>))
    } else if (chunk && typeof chunk === 'object') {
      rows.push(chunk as Record<string, unknown>)
    }
  }
  const out: ActionsCacheEntry[] = []
  for (const row of rows) {
    const id = typeof row.id === 'number' ? row.id : Number(row.id)
    const key = typeof row.key === 'string' ? row.key : ''
    if (!Number.isFinite(id) || !key) {
      continue
    }
    const sizeInBytes =
      typeof row.size_in_bytes === 'number' ? row.size_in_bytes : undefined
    out.push({
      id,
      key,
      ...(sizeInBytes !== undefined ? { sizeInBytes } : {}),
    })
  }
  return out
}

function queryGhcrVersionsRaw(
  owner: string,
  packageName: string,
  root: string,
  timeoutMs: number,
  runCmd: NonNullable<MetalPruneDeps['runCmd']>,
): { listPath: string; raw: string } {
  const orgPath = `orgs/${owner}/packages/container/${packageName}/versions`
  try {
    return {
      listPath: orgPath,
      raw: runCmd('gh', ['api', '--paginate', orgPath], root, timeoutMs),
    }
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error)
    if (!/\b404\b|not found/i.test(msg)) {
      throw error
    }
    const userPath = `users/${owner}/packages/container/${packageName}/versions`
    return {
      listPath: userPath,
      raw: runCmd('gh', ['api', '--paginate', userPath], root, timeoutMs),
    }
  }
}

function pruneGhcrSection(ctx: {
  owner: string
  packageName: string
  root: string
  dryRun: boolean
  preservedDigests: ReadonlySet<string>
  runCmd: NonNullable<MetalPruneDeps['runCmd']>
  plannedCommands: string[]
  errors: string[]
}): MetalPruneSectionReport<GhcrVersionEntry> {
  const defaultListPath = `orgs/${ctx.owner}/packages/container/${ctx.packageName}/versions`
  const timeoutMs = ctx.dryRun ? 5000 : 30_000
  let listPath = defaultListPath
  let raw: string
  try {
    const res = queryGhcrVersionsRaw(
      ctx.owner,
      ctx.packageName,
      ctx.root,
      timeoutMs,
      ctx.runCmd,
    )
    listPath = res.listPath
    raw = res.raw
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (ctx.dryRun) {
      ctx.plannedCommands.push(`gh api --paginate ${defaultListPath}`)
      return {
        enabled: true,
        status: 'unavailable',
        message: `Skipped live GHCR query in dry-run (${message.split('\n')[0]})`,
        preserved: [],
        candidates: [],
        deleted: [],
      }
    }
    ctx.errors.push(
      `Failed to list GHCR versions (${defaultListPath}): ${message}`,
    )
    return {
      enabled: true,
      status: 'error',
      message,
      preserved: [],
      candidates: [],
      deleted: [],
    }
  }

  let versions: GhcrVersionEntry[]
  try {
    versions = parseGhcrVersions(raw)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    ctx.errors.push(`Failed to parse GHCR versions (${listPath}): ${message}`)
    return {
      enabled: true,
      status: 'error',
      message,
      preserved: [],
      candidates: [],
      deleted: [],
    }
  }
  const preserved: GhcrVersionEntry[] = []
  const candidates: GhcrVersionEntry[] = []
  for (const v of versions) {
    if (v.tags.length > 0 || ctx.preservedDigests.has(v.name)) {
      preserved.push(v)
    } else {
      candidates.push(v)
    }
  }

  const deleted: GhcrVersionEntry[] = []
  const sectionErrors: string[] = []
  for (const v of candidates) {
    const deletePath = `${listPath}/${v.id}`
    ctx.plannedCommands.push(`gh api --method DELETE ${deletePath}`)
    if (!ctx.dryRun) {
      try {
        ctx.runCmd(
          'gh',
          ['api', '--method', 'DELETE', deletePath],
          ctx.root,
          30_000,
        )
        deleted.push(v)
      } catch (error) {
        const msg = `Failed to delete GHCR version ${v.id} (${v.name}): ${error instanceof Error ? error.message : String(error)}`
        sectionErrors.push(msg)
        ctx.errors.push(msg)
      }
    }
  }

  return {
    enabled: true,
    status: sectionErrors.length === 0 ? 'ok' : 'error',
    preserved,
    candidates,
    deleted,
  }
}

function pruneCachesSection(ctx: {
  repo: string
  root: string
  dryRun: boolean
  preservedCacheKeys: ReadonlySet<string>
  runCmd: NonNullable<MetalPruneDeps['runCmd']>
  plannedCommands: string[]
  errors: string[]
}): MetalPruneSectionReport<ActionsCacheEntry> {
  const listPath = `repos/${ctx.repo}/actions/caches`
  const timeoutMs = ctx.dryRun ? 5000 : 30_000
  let raw: string
  try {
    raw = ctx.runCmd('gh', ['api', '--paginate', listPath], ctx.root, timeoutMs)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (ctx.dryRun) {
      ctx.plannedCommands.push(`gh api --paginate ${listPath}`)
      return {
        enabled: true,
        status: 'unavailable',
        message: `Skipped live Actions cache query in dry-run (${message.split('\n')[0]})`,
        preserved: [],
        candidates: [],
        deleted: [],
      }
    }
    ctx.errors.push(`Failed to list Actions caches (${listPath}): ${message}`)
    return {
      enabled: true,
      status: 'error',
      message,
      preserved: [],
      candidates: [],
      deleted: [],
    }
  }

  let tokCaches: ActionsCacheEntry[]
  try {
    tokCaches = parseActionsCaches(raw).filter(c =>
      c.key.startsWith(TOK_CACHE_PREFIX),
    )
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    ctx.errors.push(`Failed to parse Actions caches (${listPath}): ${message}`)
    return {
      enabled: true,
      status: 'error',
      message,
      preserved: [],
      candidates: [],
      deleted: [],
    }
  }
  const preserved: ActionsCacheEntry[] = []
  const candidates: ActionsCacheEntry[] = []
  for (const cache of tokCaches) {
    if (ctx.preservedCacheKeys.has(cache.key)) {
      preserved.push(cache)
    } else {
      candidates.push(cache)
    }
  }

  const deleted: ActionsCacheEntry[] = []
  const sectionErrors: string[] = []
  for (const cache of candidates) {
    const deletePath = `${listPath}/${cache.id}`
    ctx.plannedCommands.push(`gh api --method DELETE ${deletePath}`)
    if (!ctx.dryRun) {
      try {
        ctx.runCmd(
          'gh',
          ['api', '--method', 'DELETE', deletePath],
          ctx.root,
          30_000,
        )
        deleted.push(cache)
      } catch (error) {
        const msg = `Failed to delete Actions cache ${cache.id} (${cache.key}): ${error instanceof Error ? error.message : String(error)}`
        sectionErrors.push(msg)
        ctx.errors.push(msg)
      }
    }
  }

  return {
    enabled: true,
    status: sectionErrors.length === 0 ? 'ok' : 'error',
    preserved,
    candidates,
    deleted,
  }
}

function emptySkippedSection<T>(): MetalPruneSectionReport<T> {
  return {
    enabled: false,
    status: 'skipped',
    preserved: [],
    candidates: [],
    deleted: [],
  }
}

function resolvePruneVerdict(
  ok: boolean,
  dryRun: boolean,
  totalDeleted: number,
): MetalPruneReport['verdict'] {
  if (!ok) {
    return 'fail'
  }
  if (dryRun) {
    return 'dry-run'
  }
  return totalDeleted > 0 ? 'pruned' : 'nothing-to-prune'
}

export function runMetalPrune(
  options: MetalPruneOptions = {},
  deps: MetalPruneDeps = {},
): MetalPruneReport {
  const root = options.root ?? REPO_ROOT
  const dryRun = Boolean(options.dryRun)
  const runBoth = !options.ghcr && !options.caches
  const slug = options.repo ?? repoGitHubSlug(root) ?? 'aiahpkg/aiah'
  const owner = options.owner ?? slug.split('/')[0] ?? 'aiahpkg'
  const packageName = options.packageName ?? 'aiah-llama'
  const pins = readMetalPinSnapshot(root)
  const runCmd = deps.runCmd ?? defaultRunCmd
  const plannedCommands: string[] = []
  const errors: string[] = []

  const ghcr =
    runBoth || options.ghcr
      ? pruneGhcrSection({
          owner,
          packageName,
          root,
          dryRun,
          preservedDigests: new Set(pins.preservedDigests),
          runCmd,
          plannedCommands,
          errors,
        })
      : emptySkippedSection<GhcrVersionEntry>()

  const caches =
    runBoth || options.caches
      ? pruneCachesSection({
          repo: slug,
          root,
          dryRun,
          preservedCacheKeys: new Set(pins.preservedCacheKeys),
          runCmd,
          plannedCommands,
          errors,
        })
      : emptySkippedSection<ActionsCacheEntry>()

  const ok = errors.length === 0
  const totalDeleted = ghcr.deleted.length + caches.deleted.length
  return {
    ok,
    verdict: resolvePruneVerdict(ok, dryRun, totalDeleted),
    dryRun,
    owner,
    repo: slug,
    packageName,
    pins,
    ghcr,
    caches,
    plannedCommands,
    errors,
  }
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      ghcr: { type: 'boolean', default: false },
      caches: { type: 'boolean', default: false },
      owner: { type: 'string' },
      repo: { type: 'string' },
      package: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = runMetalPrune({
    root: REPO_ROOT,
    ghcr: values.ghcr,
    caches: values.caches,
    owner: values.owner,
    repo: values.repo,
    packageName: values.package,
    dryRun: values['dry-run'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  process.stdout.write(
    `metal:prune ${report.verdict} (preserved digests=${report.pins.preservedDigests.length}, preserved caches=${report.pins.preservedCacheKeys.length})\n`,
  )
  if (report.ghcr.enabled) {
    process.stdout.write(
      `  GHCR ${report.owner}/${report.packageName}: status=${report.ghcr.status}, preserved=${report.ghcr.preserved.length}, candidates=${report.ghcr.candidates.length}, deleted=${report.ghcr.deleted.length}\n`,
    )
  }
  if (report.caches.enabled) {
    process.stdout.write(
      `  Caches ${report.repo}: status=${report.caches.status}, preserved=${report.caches.preserved.length}, candidates=${report.caches.candidates.length}, deleted=${report.caches.deleted.length}\n`,
    )
  }
  for (const err of report.errors) {
    process.stderr.write(`  ✗ ${err}\n`)
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
