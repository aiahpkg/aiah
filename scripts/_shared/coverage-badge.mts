/**
 * @file Shared Vowen-aligned coverage badge renderer, GitHub raw asset URL
 *   builder, and README badge updater. Matches Vowen's
 *   `.vowen/scripts/lib/coverage-badge.mts`, `percent-badge.mts`, and
 *   `github/raw-url.mts` byte-for-byte.
 */

import crypto from 'node:crypto'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'

export const BADGE_ASSET_PATH = 'assets/coverage.svg'
export const BADGE_HEIGHT = 20
export const BADGE_LABEL = 'Coverage'
export const BADGE_PLACEHOLDER = 'n/a'
export const RAW_HEAD_REF = 'HEAD'

const PAD = 10

const SVG_LABEL_RE = /aria-label="[Cc]overage: (\d+%|n\/a)"/
const GITHUB_URL_SLUG_RE =
  /github\.com[:/]([^/]+)\/([^/#?]+?)(?:\.git)?(?:[#?].*)?$/
const BARE_SLUG_RE = /^([^/\s]+)\/([^/\s]+?)(?:\.git)?$/

const COVERAGE_BADGE_IMG_RE =
  /<img\b[^>]*\bsrc="(?:https:\/\/raw\.githubusercontent\.com\/[^"\s]+\/)?(?:\.\/)?(?:packages\/[^/\s"]+\/)?assets\/(?:badges\/[A-Za-z0-9_.-]+\.svg|(?:repo\/(?:badges\/)?)?coverage(?:-score)?\.svg)(?:\?[^"<>]*)?"[^>]*\/?>/
const COVERAGE_BADGE_MD_RE =
  /!\[[Cc]overage(?: score)?\]\((?:https:\/\/raw\.githubusercontent\.com\/[^)\s]+\/)?(?:\.\/)?(?:packages\/[^/\s)]+\/)?assets\/(?:badges\/[A-Za-z0-9_.-]+\.svg|(?:repo\/(?:badges\/)?)?coverage(?:-score)?\.svg)(?:\?[^)]*)?\)/
const ABSOLUTE_IMG_BADGE_RE =
  /<img\b[^>]*\bsrc="https:\/\/raw\.githubusercontent\.com\/[^"\s]+\/(?:packages\/[^/\s"]+\/)?assets\/(?:badges\/[A-Za-z0-9_.-]+\.svg|coverage(?:-score)?\.svg)(?:\?[^"<>]*)?"[^>]*\/?>/
const RELATIVE_IMG_BADGE_RE =
  /<img\b[^>]*\bsrc="(?:\.\/)?(?:packages\/[^/\s"]+\/)?assets\/(?:badges\/[A-Za-z0-9_.-]+\.svg|coverage(?:-score)?\.svg)(?:\?[^"<>]*)?"[^>]*\/?>/
const LEGACY_IMG_BADGE_RE =
  /<img\b[^>]*\bsrc="(?:https:\/\/raw\.githubusercontent\.com\/[^"\s]+\/)?(?:\.\/)?(?:packages\/[^/\s"]+\/)?assets\/repo\/(?:badges\/)?coverage(?:-score)?\.svg(?:\?[^"<>]*)?"[^>]*\/?>/
const SHIELDS_URL_SOURCE =
  'https:\\/\\/img\\.shields\\.io\\/badge\\/coverage-(?:<PCT>|\\d+(?:\\.\\d+)?)%25-[a-z]+'
const SHIELDS_MD_RE = new RegExp(`!\\[Coverage\\]\\(${SHIELDS_URL_SOURCE}\\)`)
const SHIELDS_IMG_RE = new RegExp(
  `<img\\b[^>]*\\bsrc="${SHIELDS_URL_SOURCE}"[^>]*>`,
)
const COVERAGE_BADGE_MARKER_RE =
  /!\[[Cc]overage(?: score)?\]\(|<img\b[^>]*\balt="(?:Coverage|Source line coverage)[^"]*"/i

const BADGE_REFERENCE_SOURCE = `(?:<a\\b[^>]*>\\s*)?(?:<picture(?:\\s[^>]*)?>\\s*(?:<source\\b[^>]*\\/?>\\s*)*)?\\[?(?:${[
  SHIELDS_MD_RE,
  SHIELDS_IMG_RE,
  COVERAGE_BADGE_MD_RE,
  COVERAGE_BADGE_IMG_RE,
]
  .map(pattern => pattern.source)
  .join('|')})(?:\\]\\([^)]*\\))?(?:\\s*<\\/picture>)?(?:\\s*<\\/a>)?`

const BADGE_REFERENCE_RE = new RegExp(BADGE_REFERENCE_SOURCE)
const BADGE_REFERENCE_GLOBAL_RE = new RegExp(BADGE_REFERENCE_SOURCE, 'g')

export type BadgeForm =
  | 'img'
  | 'relative-img'
  | 'markdown'
  | 'legacy-asset'
  | 'shields'

/**
 * Colors used by Vowen's package score badges: green at 80, orange at 60,
 * and red below 60.
 */
export function percentBadgeColor(pct: number): string {
  if (pct >= 80) {
    return '#48bb78'
  }
  if (pct >= 60) {
    return '#ed8936'
  }
  return '#f56565'
}

/**
 * Rounded integer badge percentage matching Vowen: values strictly below 100
 * cap at 99 so 99.61% never rounds up to a misleading 100%.
 */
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

/**
 * Render a deterministic, SVGO-fixpoint two-segment badge SVG matching Vowen.
 */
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

export function renderCoverageBadge(text: string, color: string): string {
  return renderBadge(BADGE_LABEL, text, color)
}

export function coverageBadgeSvg(pct: number | undefined): string {
  if (pct === undefined) {
    return renderCoverageBadge(BADGE_PLACEHOLDER, '#9f9f9f')
  }
  if (!Number.isFinite(pct) || pct < 0 || pct > 100) {
    throw new RangeError(
      `Invalid coverage percentage: ${String(pct)} (expected 0..100).`,
    )
  }
  return renderCoverageBadge(
    `${coverageBadgePercentage(pct)}%`,
    percentBadgeColor(pct),
  )
}

export function parseBadgeSvgValue(svg: string): string | undefined {
  return SVG_LABEL_RE.exec(svg)?.[1]
}

export function badgeSvgRevision(svg: string): string {
  return crypto.createHash('sha256').update(svg).digest('hex').slice(0, 12)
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

export function rawBaseUrl(slug: string, ref: string): string {
  return `https://raw.githubusercontent.com/${slug}/${ref}/`
}

export function rawAssetUrl(slug: string, assetPath: string): string {
  const normalized = assetPath.replaceAll('\\', '/').replace(/^\.\//, '')
  return `${rawBaseUrl(slug, RAW_HEAD_REF)}${normalized}`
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

export function readRepositoryField(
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

export function repoGitHubSlug(repoRoot: string): string | undefined {
  return parseGitHubSlug(readRepositoryField(repoRoot))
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
    // Match Vowen's raw-url.mts: an absent or unreadable manifest is not
    // evidence of a private package, so keep callers on the absolute-URL path
    // where a missing slug is a hard stop instead of shipping broken npm images.
    return true
  }
  return parsed['private'] !== true
}

export function missingGitHubSlugMessage(repoRoot: string): string {
  const field = readRepositoryField(repoRoot)
  const saw =
    field === undefined
      ? 'no usable `repository` field'
      : `\`repository\` resolved to ${JSON.stringify(
          typeof field === 'string' ? field : field.url,
        )}`
  return [
    'Cannot resolve the GitHub owner/repo the README badge URLs need.',
    `  Where: ${path.join(repoRoot, 'package.json')} — the "repository" field.`,
    `  Saw: ${saw}; wanted a GitHub URL the slug parser understands — git+https://github.com/<owner>/<repo>.git, https://github.com/<owner>/<repo>, git@github.com:<owner>/<repo>.git, or a bare <owner>/<repo>.`,
    '  Fix: add `"repository": { "type": "git", "url": "git+https://github.com/<owner>/<repo>.git" }` to package.json, then re-run. A relative badge path is not a fallback — npm has no repository to resolve it against, so it ships a broken image on the package page.',
  ].join('\n')
}

export function resolveCoverageBadgeSlug(repoRoot: string): string | undefined {
  if (!isPublishedPackage(repoRoot)) {
    return undefined
  }
  const slug = repoGitHubSlug(repoRoot)
  if (slug === undefined) {
    throw new Error(missingGitHubSlugMessage(repoRoot))
  }
  return slug
}

export function badgeImgTag(src: string, alt: string): string {
  return `<img src="${src}" height="${BADGE_HEIGHT}" alt="${alt}" />`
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
      : rawAssetUrl(slug, normalizedAsset)
  const revision = badgeSvgRevision(svg)
  return `<picture>${badgeImgTag(`${src}?v=${revision}`, BADGE_LABEL)}</picture>`
}

export function readmeBadgeForm(readme: string): BadgeForm | undefined {
  if (ABSOLUTE_IMG_BADGE_RE.test(readme)) {
    return 'img'
  }
  if (RELATIVE_IMG_BADGE_RE.test(readme)) {
    return 'relative-img'
  }
  if (COVERAGE_BADGE_MD_RE.test(readme)) {
    return 'markdown'
  }
  if (LEGACY_IMG_BADGE_RE.test(readme)) {
    return 'legacy-asset'
  }
  if (SHIELDS_MD_RE.test(readme) || SHIELDS_IMG_RE.test(readme)) {
    return 'shields'
  }
  return undefined
}

export function hasUnrecognizedCoverageBadge(readme: string): boolean {
  const withoutRecognized = readme.replace(BADGE_REFERENCE_GLOBAL_RE, '')
  return COVERAGE_BADGE_MARKER_RE.test(withoutRecognized)
}

export function findCoverageBadgeReferences(readme: string): string[] {
  return [...readme.matchAll(BADGE_REFERENCE_GLOBAL_RE)].map(match => match[0])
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
