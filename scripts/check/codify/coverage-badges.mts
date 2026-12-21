import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'

import {
  BADGE_ASSET_PATH,
  BADGE_PLACEHOLDER,
  coverageBadgeRef,
  coverageBadgeSvg,
  findCoverageBadgeReferences,
  hasUnrecognizedCoverageBadge,
  isPublishedPackage,
  parseBadgeSvgValue,
  readmeBadgeForm,
  repoGitHubSlug,
} from '../../_shared/coverage-badge.mts'
import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'

const SVG_SCRIPT_RE = /<script\b/iu
const SVG_JS_URI_RE = /\bjavascript\s*:/iu
const SVG_EVENT_HANDLER_RE = /\son[a-z]+\s*=/iu

export interface CoverageBadgeTarget {
  readonly badgeRelPath: string
  readonly readmeRelPath: string
}

function readmeMentionsCoverageBadge(readmePath: string): boolean {
  if (!existsSync(readmePath)) {
    return false
  }
  const readme = readFileSync(readmePath, 'utf8')
  return (
    readmeBadgeForm(readme) !== undefined ||
    hasUnrecognizedCoverageBadge(readme)
  )
}

export function discoverCoverageBadgeTargets(
  root: string,
): CoverageBadgeTarget[] {
  const targets: CoverageBadgeTarget[] = []
  if (
    existsSync(path.resolve(root, BADGE_ASSET_PATH)) ||
    readmeMentionsCoverageBadge(path.resolve(root, 'README.md'))
  ) {
    targets.push({ badgeRelPath: BADGE_ASSET_PATH, readmeRelPath: 'README.md' })
  }
  const packagesDir = path.resolve(root, 'packages')
  if (existsSync(packagesDir)) {
    for (const entry of readdirSync(packagesDir, { withFileTypes: true })) {
      if (!entry.isDirectory()) {
        continue
      }
      const badgeRelPath = `packages/${entry.name}/assets/coverage.svg`
      const readmeRelPath = `packages/${entry.name}/README.md`
      if (
        existsSync(path.resolve(root, badgeRelPath)) ||
        readmeMentionsCoverageBadge(path.resolve(root, readmeRelPath))
      ) {
        targets.push({ badgeRelPath, readmeRelPath })
      }
    }
  }
  return targets.toSorted((a, b) =>
    a.badgeRelPath.localeCompare(b.badgeRelPath),
  )
}

function validateSvgSafety(relPath: string, svg: string): string[] {
  const errors: string[] = []
  if (SVG_SCRIPT_RE.test(svg)) {
    errors.push(`${relPath} contains a disallowed <script> tag.`)
  }
  if (SVG_JS_URI_RE.test(svg)) {
    errors.push(`${relPath} contains a disallowed javascript: URI.`)
  }
  if (SVG_EVENT_HANDLER_RE.test(svg)) {
    errors.push(`${relPath} contains a disallowed inline event handler.`)
  }
  return errors
}

function validateReadmeCoverageReference(
  readmePath: string,
  target: CoverageBadgeTarget,
  svg: string,
  slug: string | undefined,
  skipRefCheck: boolean,
): string[] {
  if (!existsSync(readmePath)) {
    return []
  }
  const errors: string[] = []
  const readme = readFileSync(readmePath, 'utf8')
  if (hasUnrecognizedCoverageBadge(readme)) {
    errors.push(
      `${target.readmeRelPath} contains an unrecognized coverage badge reference.`,
    )
  }
  if (skipRefCheck) {
    return errors
  }
  const expectedRef = coverageBadgeRef(
    slug,
    svg,
    target.badgeRelPath,
    target.readmeRelPath,
  )
  const refs = findCoverageBadgeReferences(readme)
  if (!readme.includes(expectedRef)) {
    errors.push(
      `${target.readmeRelPath} coverage badge markup is out of sync; expected ${expectedRef}`,
    )
  } else if (refs.length !== 1 || refs[0] !== expectedRef) {
    errors.push(
      `${target.readmeRelPath} contains duplicate or stale coverage badge references (expected only ${expectedRef}).`,
    )
  }
  return errors
}

function validateSingleCoverageBadge(
  root: string,
  target: CoverageBadgeTarget,
  slug: string | undefined,
  skipRefCheck: boolean,
): string[] {
  const errors: string[] = []
  const svgPath = path.resolve(root, target.badgeRelPath)
  const readmePath = path.resolve(root, target.readmeRelPath)
  if (!existsSync(svgPath)) {
    if (
      existsSync(readmePath) &&
      hasUnrecognizedCoverageBadge(readFileSync(readmePath, 'utf8'))
    ) {
      errors.push(
        `${target.readmeRelPath} contains an unrecognized coverage badge reference.`,
      )
    }
    errors.push(
      `${target.readmeRelPath} references a coverage badge but ${target.badgeRelPath} does not exist.`,
    )
    return errors
  }
  const svg = readFileSync(svgPath, 'utf8')
  errors.push(...validateSvgSafety(target.badgeRelPath, svg))

  const value = parseBadgeSvgValue(svg)
  if (value === undefined) {
    errors.push(
      `${target.badgeRelPath} is not a Vowen-aligned coverage badge (expected aria-label="Coverage: <N>%").`,
    )
    return errors
  }
  let expectedSvg: string
  if (value === BADGE_PLACEHOLDER) {
    expectedSvg = coverageBadgeSvg(undefined)
  } else {
    const parsedPct = Number.parseInt(value, 10)
    if (!Number.isInteger(parsedPct) || parsedPct < 0 || parsedPct > 100) {
      errors.push(
        `${target.badgeRelPath} has out-of-range coverage percentage "${value}" (expected 0%..100%).`,
      )
      return errors
    }
    expectedSvg = coverageBadgeSvg(parsedPct)
  }
  if (svg !== expectedSvg) {
    errors.push(
      `${target.badgeRelPath} does not match canonical Vowen coverage badge SVG formatting.`,
    )
  }

  errors.push(
    ...validateReadmeCoverageReference(
      readmePath,
      target,
      svg,
      slug,
      skipRefCheck,
    ),
  )
  return errors
}

export function checkCoverageBadges(root = REPO_ROOT): CodifyCheckResult {
  const targets = discoverCoverageBadgeTargets(root)
  const published = isPublishedPackage(root)
  const slug = published ? repoGitHubSlug(root) : undefined
  const missingPublishedSlug = published && slug === undefined
  const errors: string[] = []

  if (targets.length > 0 && missingPublishedSlug) {
    errors.push(
      'package.json is publishable but missing a GitHub repository slug for raw.githubusercontent.com coverage badge URLs.',
    )
  }

  for (const target of targets) {
    errors.push(
      ...validateSingleCoverageBadge(root, target, slug, missingPublishedSlug),
    )
  }

  return {
    id: 'coverage-badges',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `${targets.length} Vowen-aligned coverage badge(s) and README reference(s) verified.`
        : `${errors.length} coverage badge alignment violation(s).`,
    errors,
  }
}
