import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  BADGE_ASSET_PATH,
  coverageBadgeRef,
  coverageBadgeSvg,
  resolveCoverageBadgeSlug,
  updateReadmeCoverageBadge,
} from '../../../.config/coverage/accumulate.mts'

interface LineCounts {
  covered: number
  total: number
}

export function sourceLinePercent(
  root: string,
  report: Record<string, { lines?: LineCounts } | null>,
): number {
  const sourcePrefix = resolve(root, 'src') + sep
  let covered = 0
  let total = 0
  for (const [file, entry] of Object.entries(report)) {
    if (!resolve(root, file).startsWith(sourcePrefix)) {
      continue
    }
    const lines = entry?.lines
    if (
      !lines ||
      !Number.isSafeInteger(lines.covered) ||
      !Number.isSafeInteger(lines.total) ||
      lines.covered < 0 ||
      lines.covered > lines.total
    ) {
      throw new Error('Invalid line coverage for ' + file)
    }
    covered += lines.covered
    total += lines.total
  }
  if (total === 0) {
    throw new Error(
      'Expected per-file line coverage for executable files under src/',
    )
  }
  return (covered / total) * 100
}

export function updateCoverageBadge(root: string, reportPath: string): void {
  const report = JSON.parse(readFileSync(resolve(root, reportPath), 'utf8'))
  const badge = coverageBadgeSvg(sourceLinePercent(root, report))
  const slug = resolveCoverageBadgeSlug(root)
  const picture = coverageBadgeRef(slug, badge, BADGE_ASSET_PATH, 'README.md')
  const readmePath = resolve(root, 'README.md')
  const readme = readFileSync(readmePath, 'utf8')
  const updated = updateReadmeCoverageBadge(readme, picture)
  const output = resolve(root, BADGE_ASSET_PATH)
  mkdirSync(dirname(output), { recursive: true })
  writeFileSync(output, badge)
  writeFileSync(readmePath, updated)
}

export function main(args: string[], root = process.cwd()): void {
  if (args.length > 1 || args[0]?.startsWith('-')) {
    throw new Error(
      'Usage: node .vowen/scripts/coverage/badge.mts [coverage-summary.json]',
    )
  }
  updateCoverageBadge(root, args[0] ?? 'coverage/coverage-summary.json')
}

if (
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  main(process.argv.slice(2))
}
