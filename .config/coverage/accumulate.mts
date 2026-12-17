import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, realpathSync } from 'node:fs'
import { createRequire } from 'node:module'
import path, { isAbsolute, relative, resolve, sep } from 'node:path'

const require = createRequire(import.meta.url)
const { createCoverageMap } = require('istanbul-lib-coverage')

export const BADGE_ASSET_PATH = 'assets/coverage.svg'
export const BADGE_HEIGHT = 20
export const BADGE_LABEL = 'Coverage'
export const BADGE_PLACEHOLDER = 'n/a'
export const RAW_HEAD_REF = 'HEAD'

const PAD = 10
const GITHUB_URL_SLUG_RE =
  /github\.com[:/]([^/]+)\/([^/#?]+?)(?:\.git)?(?:[#?].*)?$/
const BARE_SLUG_RE = /^([^/\s]+)\/([^/\s]+?)(?:\.git)?$/
const COVERAGE_BADGE_IMG_RE =
  /<img\b[^>]*\bsrc="(?:https:\/\/raw\.githubusercontent\.com\/[^"\s]+\/)?(?:\.\/)?(?:packages\/[^/\s"]+\/)?assets\/(?:badges\/[A-Za-z0-9_.-]+\.svg|(?:repo\/(?:badges\/)?)?coverage(?:-score)?\.svg)(?:\?[^"<>]*)?"[^>]*\/?>/
const COVERAGE_BADGE_MD_RE =
  /!\[[Cc]overage(?: score)?\]\((?:https:\/\/raw\.githubusercontent\.com\/[^)\s]+\/)?(?:\.\/)?(?:packages\/[^/\s)]+\/)?assets\/(?:badges\/[A-Za-z0-9_.-]+\.svg|(?:repo\/(?:badges\/)?)?coverage(?:-score)?\.svg)(?:\?[^)]*)?\)/
const SHIELDS_URL_SOURCE =
  'https:\\/\\/img\\.shields\\.io\\/badge\\/coverage-(?:<PCT>|\\d+(?:\\.\\d+)?)%25-[a-z]+'
const SHIELDS_MD_RE = new RegExp(`!\\[Coverage\\]\\(${SHIELDS_URL_SOURCE}\\)`)
const SHIELDS_IMG_RE = new RegExp(
  `<img\\b[^>]*\\bsrc="${SHIELDS_URL_SOURCE}"[^>]*>`,
)
const BADGE_REFERENCE_RE = new RegExp(
  `(?:<a\\b[^>]*>\\s*)?(?:<picture(?:\\s[^>]*)?>\\s*(?:<source\\b[^>]*\\/?>\\s*)*)?\\[?(?:${[
    SHIELDS_MD_RE,
    SHIELDS_IMG_RE,
    COVERAGE_BADGE_MD_RE,
    COVERAGE_BADGE_IMG_RE,
  ]
    .map(pattern => pattern.source)
    .join('|')})(?:\\]\\([^)]*\\))?(?:\\s*<\\/picture>)?(?:\\s*<\\/a>)?`,
)

export interface CoverageReceipt {
  version: 1
  platform: string
  arch: string
  node: string
  run: string
  suite: string
  shard: string
  passed: boolean
  root: string
  sources: Record<string, string>
  reportHash: string
  report: Record<string, CoverageFileEntry>
}

export interface CoverageFileEntry {
  path: string
  s?: Record<string, number>
  f?: Record<string, number>
  b?: Record<string, number[]>
  [key: string]: unknown
}

export function hash(bytes: string | Buffer): string {
  return createHash('sha256').update(bytes).digest('hex')
}

export function relativeSource(root: string, file: string): string {
  const name = relative(root, resolve(root, file)).replaceAll(sep, '/')
  if (!name || name === '..' || name.startsWith('../') || isAbsolute(name))
    throw new Error(`Coverage source outside repository: ${file}`)
  return name
}

export function sourceSnapshot(
  root: string,
  files: string[],
): Record<string, string> {
  return Object.fromEntries(
    files
      .map(file => {
        const name = relativeSource(root, file)
        relativeSource(realpathSync(root), realpathSync(resolve(root, name)))
        return [name, hash(readFileSync(resolve(root, name)))]
      })
      .toSorted(([a], [b]) => a!.localeCompare(b!)),
  )
}

export function makeReceipt(
  config: Omit<CoverageReceipt, 'version' | 'reportHash'>,
): CoverageReceipt {
  return {
    ...config,
    version: 1,
    reportHash: hash(JSON.stringify(config.report)),
  }
}

export function validateReceipt(receipt: CoverageReceipt): void {
  if (
    receipt?.version !== 1 ||
    receipt.passed !== true ||
    !receipt.run ||
    !receipt.suite ||
    !receipt.shard ||
    !['darwin', 'linux', 'win32'].includes(receipt.platform) ||
    !receipt.arch ||
    !receipt.node ||
    !receipt.root ||
    !receipt.sources ||
    Object.keys(receipt.sources).length === 0 ||
    !receipt.report ||
    hash(JSON.stringify(receipt.report)) !== receipt.reportHash
  )
    throw new Error('Incomplete or corrupt coverage receipt')
  for (const digest of Object.values(receipt.sources))
    if (!/^[a-f\d]{64}$/.test(digest))
      throw new Error('Invalid coverage source hash')
}

export function mergeReceipts(
  receipts: CoverageReceipt[],
  expected: string[] = [],
) {
  if (!receipts.length) throw new Error('No coverage receipts supplied')
  const first = receipts[0]!
  const seen = new Set<string>()
  const map = createCoverageMap({})
  const sources = JSON.stringify(first.sources)
  for (const receipt of receipts) {
    validateReceipt(receipt)
    if (
      receipt.platform !== first.platform ||
      receipt.arch !== first.arch ||
      receipt.node !== first.node
    ) {
      throw new Error(
        'Cannot merge different platforms, architectures, or Node versions',
      )
    }
    if (JSON.stringify(receipt.sources) !== sources)
      throw new Error(
        'Coverage source snapshot changed; recollect the affected runs',
      )
    const identity = `${receipt.run}/${receipt.suite}/${receipt.shard}`
    if (seen.has(identity))
      throw new Error(`Duplicate coverage receipt: ${identity}`)
    seen.add(identity)
    const report: Record<string, CoverageFileEntry> = {}
    for (const [file, entry] of Object.entries(receipt.report)) {
      const name = relativeSource(receipt.root, file)
      if (
        !Object.hasOwn(receipt.sources, name) ||
        relativeSource(receipt.root, entry.path) !== name
      )
        throw new Error('Coverage report is outside its source inventory')
      for (const counters of [entry.s, entry.f]) {
        if (
          !counters ||
          Object.values(counters).some(
            n => !Number.isSafeInteger(n) || (n as number) < 0,
          )
        )
          throw new Error('Invalid coverage hit count')
      }
      if (
        !entry.b ||
        Object.values(entry.b).some(
          counts =>
            !Array.isArray(counts) ||
            counts.some(n => !Number.isSafeInteger(n) || n < 0),
        )
      )
        throw new Error('Invalid branch hit count')
      report[name] = { ...entry, path: name }
    }
    // c8 --all supplies zero-hit entries too. Missing files must not quietly
    // disappear from the denominator merely because no suite imported them.
    for (const file of Object.keys(receipt.sources))
      if (!report[file]) throw new Error(`Missing coverage source: ${file}`)
    map.merge(report)
  }
  for (const identity of expected)
    if (!seen.has(identity))
      throw new Error(`Missing coverage receipt: ${identity}`)
  const total = map.getCoverageSummary().toJSON()
  if (total.lines.total === 0)
    throw new Error('Coverage contains no executable lines')
  return {
    platform: first.platform,
    arch: first.arch,
    node: first.node,
    runs: [...seen],
    total,
    report: map.toJSON(),
  }
}

export function coverageFailures(
  total: Record<string, { covered: number; total: number }>,
  threshold = 98,
): string[] {
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 100)
    throw new Error('Invalid coverage threshold')
  return ['lines', 'branches'].flatMap(metric => {
    const counts = total[metric]
    if (
      !counts ||
      !Number.isSafeInteger(counts.total) ||
      !Number.isSafeInteger(counts.covered) ||
      counts.total < 0 ||
      counts.covered < 0 ||
      counts.covered > counts.total
    )
      throw new Error('Invalid coverage totals')
    if (metric === 'lines' && counts.total === 0)
      return ['No executable line coverage']
    const percent =
      counts.total === 0 ? 100 : (counts.covered / counts.total) * 100
    return percent < threshold
      ? [`${metric}: ${percent.toFixed(2)}% < ${threshold}%`]
      : []
  })
}

export function percentBadgeColor(pct: number): string {
  if (pct >= 80) {
    return '#48bb78'
  }
  if (pct >= 60) {
    return '#ed8936'
  }
  return '#f56565'
}

export function coverageBadgePercentage(pct: number): number {
  const rounded = Math.round(pct)
  return pct < 100 ? Math.min(rounded, 99) : rounded
}

function charWidth(ch: string): number {
  if (ch >= '0' && ch <= '9') {
    return 7
  }
  if (ch === '%') {
    return 11
  }
  if (ch === '/') {
    return 5
  }
  return 6.5
}

function textWidth(text: string): number {
  let w = 0
  for (let i = 0; i < text.length; i += 1) {
    w += charWidth(text[i]!)
  }
  const width = Math.round(w)
  return width % 2 === 0 ? width + 1 : width
}

export function renderBadge(
  badgeLabel: string,
  text: string,
  color: string,
): string {
  const lw = textWidth(badgeLabel) + PAD
  const vw = textWidth(text) + PAD
  const w = lw + vw
  const lcx = lw * 5 + 10
  const vcx = (lw + vw / 2) * 10 - 10
  const ltl = (lw - PAD) * 10
  const vtl = (vw - PAD) * 10
  const label = `${badgeLabel}: ${text}`
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="20" role="img" aria-label="${label}">` +
    `<title>${label}</title>` +
    `<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#bbb" stop-opacity=".1"/><stop offset="1" stop-opacity=".1"/></linearGradient>` +
    `<clipPath id="r"><rect width="${w}" height="20" rx="3" fill="#fff"/></clipPath>` +
    `<g clip-path="url(#r)"><rect width="${lw}" height="20" fill="#555"/><rect x="${lw}" width="${vw}" height="20" fill="${color}"/><rect width="${w}" height="20" fill="url(#s)"/></g>` +
    `<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" text-rendering="geometricPrecision" font-size="110">` +
    `<text aria-hidden="true" x="${lcx}" y="150" fill="#010101" fill-opacity=".3" transform="scale(.1)" textLength="${ltl}">${badgeLabel}</text>` +
    `<text x="${lcx}" y="140" transform="scale(.1)" textLength="${ltl}">${badgeLabel}</text>` +
    `<text aria-hidden="true" x="${vcx}" y="150" fill="#010101" fill-opacity=".3" transform="scale(.1)" textLength="${vtl}">${text}</text>` +
    `<text x="${vcx}" y="140" transform="scale(.1)" textLength="${vtl}">${text}</text>` +
    `</g></svg>\n`
  )
}

export function coverageBadgeSvg(pct: number | undefined): string {
  if (pct === undefined) {
    return renderBadge(BADGE_LABEL, BADGE_PLACEHOLDER, '#9f9f9f')
  }
  if (!Number.isFinite(pct) || pct < 0 || pct > 100) {
    throw new RangeError(
      `Invalid coverage percentage: ${String(pct)} (expected 0..100).`,
    )
  }
  return renderBadge(
    BADGE_LABEL,
    `${coverageBadgePercentage(pct)}%`,
    percentBadgeColor(pct),
  )
}

export function coverageBadge(label: string, percent: number): string {
  if (
    !/^[a-zA-Z0-9 /-]+$/.test(label) ||
    !Number.isFinite(percent) ||
    percent < 0 ||
    percent > 100
  )
    throw new Error('Invalid badge data')
  const color =
    percent >= 98 ? '#238636' : percent >= 90 ? '#9e6a03' : '#cf222e'
  return renderBadge(label, `${percent.toFixed(2)}%`, color)
}

export function parseGitHubSlug(
  repository: string | { url?: string | undefined } | undefined,
): string | undefined {
  const raw =
    typeof repository === 'string' ? repository : (repository?.url ?? '')
  if (!raw) {
    return undefined
  }
  const m = GITHUB_URL_SLUG_RE.exec(raw) ?? BARE_SLUG_RE.exec(raw)
  return m ? `${m[1]}/${m[2]}` : undefined
}

function readJsonRecord(filePath: string): Record<string, unknown> | undefined {
  if (!existsSync(filePath)) {
    return undefined
  }
  try {
    const parsed: unknown = JSON.parse(readFileSync(filePath, 'utf8'))
    return typeof parsed === 'object' && parsed !== null
      ? (parsed as Record<string, unknown>)
      : undefined
  } catch {
    return undefined
  }
}

function readRepositoryField(
  repoRoot: string,
): string | { url: string } | undefined {
  const parsed = readJsonRecord(path.join(repoRoot, 'package.json'))
  const repository = parsed?.['repository']
  if (typeof repository === 'string') {
    return repository
  }
  if (typeof repository === 'object' && repository !== null) {
    const url = (repository as Record<string, unknown>)['url']
    return typeof url === 'string' ? { url } : undefined
  }
  return undefined
}

function workspacePublishesAMember(repoRoot: string): boolean {
  for (const dir of ['npm', 'packages', 'napi', 'crates']) {
    const members = path.join(repoRoot, dir)
    if (!existsSync(members)) {
      continue
    }
    for (const entry of readdirSync(members)) {
      const parsed = readJsonRecord(path.join(members, entry, 'package.json'))
      if (parsed && parsed['private'] !== true) {
        return true
      }
    }
  }
  return false
}

export function isPublishedPackage(repoRoot: string): boolean {
  if (workspacePublishesAMember(repoRoot)) {
    return true
  }
  const parsed = readJsonRecord(path.join(repoRoot, 'package.json'))
  if (!parsed) {
    return true
  }
  return parsed['private'] !== true
}

export function resolveCoverageBadgeSlug(repoRoot: string): string | undefined {
  if (!isPublishedPackage(repoRoot)) {
    return undefined
  }
  const field = readRepositoryField(repoRoot)
  const slug = parseGitHubSlug(field)
  if (slug === undefined) {
    const saw =
      field === undefined
        ? 'no usable `repository` field'
        : `\`repository\` resolved to ${JSON.stringify(
            typeof field === 'string' ? field : field.url,
          )}`
    throw new Error(
      [
        'Cannot resolve the GitHub owner/repo the README badge URLs need.',
        `  Where: ${path.join(repoRoot, 'package.json')} — the "repository" field.`,
        `  Saw: ${saw}; wanted a GitHub URL the slug parser understands — git+https://github.com/<owner>/<repo>.git, https://github.com/<owner>/<repo>, git@github.com:<owner>/<repo>.git, or a bare <owner>/<repo>.`,
        '  Fix: add `"repository": { "type": "git", "url": "git+https://github.com/<owner>/<repo>.git" }` to package.json, then re-run.',
      ].join('\n'),
    )
  }
  return slug
}

export function coverageBadgeRef(
  slug: string | undefined,
  svg: string,
  assetPath = BADGE_ASSET_PATH,
  readmePath = 'README.md',
): string {
  const normalizedAsset = assetPath.replaceAll('\\', '/').replace(/^\.\//, '')
  const normalizedReadme = readmePath.replaceAll('\\', '/').replace(/^\.\//, '')
  const src =
    slug === undefined
      ? path.posix
          .relative(path.posix.dirname(normalizedReadme), normalizedAsset)
          .replace(/^\.\//, '')
      : `https://raw.githubusercontent.com/${slug}/${RAW_HEAD_REF}/${normalizedAsset}`
  const revision = hash(svg).slice(0, 12)
  return `<picture><img src="${src}?v=${revision}" height="${BADGE_HEIGHT}" alt="${BADGE_LABEL}" /></picture>`
}

export function updateReadmeCoverageBadge(
  readme: string,
  badgeHtml: string,
): string {
  if (BADGE_REFERENCE_RE.test(readme)) {
    return readme.replace(BADGE_REFERENCE_RE, () => badgeHtml)
  }
  const inserted = readme.replace(
    /^(# [^\r\n]+)/m,
    (_match, heading: string) => `${heading}\n\n${badgeHtml}`,
  )
  if (!inserted.includes(badgeHtml)) {
    throw new Error('Expected a README title or an existing coverage badge')
  }
  return inserted
}
