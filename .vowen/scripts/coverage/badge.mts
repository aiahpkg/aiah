import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, dirname, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

interface CoverageBadgeAccumulate {
  readonly BADGE_ASSET_PATH: string
  readonly coverageBadgeRef: (
    slug: string | undefined,
    svg: string,
    assetPath: string,
    readmePath: string,
  ) => string
  readonly coverageBadgeSvg: (pct: number) => string
  readonly resolveCoverageBadgeSlug: (root: string) => string | undefined
  readonly updateReadmeCoverageBadge: (
    readme: string,
    picture: string,
  ) => string
}

const accumulateSpecifier: string = existsSync(
  new URL('./accumulate.mts', import.meta.url),
)
  ? './accumulate.mts'
  : '../../../.config/coverage/accumulate.mts'

const {
  BADGE_ASSET_PATH,
  coverageBadgeRef,
  coverageBadgeSvg,
  resolveCoverageBadgeSlug,
  updateReadmeCoverageBadge,
} = (await import(accumulateSpecifier)) as CoverageBadgeAccumulate

export const SCRIPT_META = {
  describe: 'Generate or update the repository coverage SVG badge.',
  help: 'Usage: pnpm run coverage:badge [coverage-summary.json] [--dry-run] [--json]',
  category: 'test',
  tags: ['coverage', 'badge', 'svg'],
  npmScript: 'coverage:badge',
  json: 'native',
  mutates: true,
} as const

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

function readLocalVersion(root: string): string {
  try {
    const pkg = JSON.parse(
      readFileSync(resolve(root, 'package.json'), 'utf8'),
    ) as {
      version?: unknown
    }
    return typeof pkg.version === 'string' && pkg.version
      ? pkg.version
      : '0.0.0'
  } catch {
    return '0.0.0'
  }
}

export function main(args: string[], root = process.cwd()): void {
  const normalized = args.filter(arg => arg !== '--')
  if (
    normalized.includes('--describe') ||
    normalized.includes('-h') ||
    normalized.includes('--help')
  ) {
    const json = normalized.includes('--json')
    const payload = {
      name: basename(fileURLToPath(import.meta.url)),
      version: readLocalVersion(root),
      description: SCRIPT_META.describe,
      category: SCRIPT_META.category,
      tags: [...SCRIPT_META.tags],
      npmScript: SCRIPT_META.npmScript,
      help: SCRIPT_META.help,
      json: SCRIPT_META.json,
      mutates: SCRIPT_META.mutates,
    }
    const text = normalized.includes('--describe')
      ? SCRIPT_META.describe
      : `${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`
    process.stdout.write(`${json ? JSON.stringify(payload) : text}\n`)
    return
  }
  const dryRun = normalized.includes('--dry-run')
  const json = normalized.includes('--json')
  const positionals = normalized.filter(
    arg => arg !== '--dry-run' && arg !== '--json',
  )
  if (positionals.length > 1 || positionals[0]?.startsWith('-')) {
    throw new Error(
      'Usage: node .vowen/scripts/coverage/badge.mts [coverage-summary.json] [--dry-run] [--json]',
    )
  }
  const reportPath = positionals[0] ?? 'coverage/coverage-summary.json'
  if (dryRun) {
    const result = {
      ok: true,
      dryRun: true,
      verdict: 'dry-run',
      reportPath,
      badgePath: BADGE_ASSET_PATH,
      readmePath: 'README.md',
      errors: [],
    }
    process.stdout.write(
      json
        ? `${JSON.stringify(result, null, 2)}\n`
        : `[dry-run] Would update ${BADGE_ASSET_PATH} and README.md from ${reportPath}.\n`,
    )
    return
  }
  updateCoverageBadge(root, reportPath)
  if (json) {
    process.stdout.write(
      `${JSON.stringify(
        {
          ok: true,
          dryRun: false,
          verdict: 'updated',
          reportPath,
          badgePath: BADGE_ASSET_PATH,
          readmePath: 'README.md',
          errors: [],
        },
        null,
        2,
      )}\n`,
    )
  }
}

if (
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const cliArgs = process.argv.slice(2)
  try {
    main(cliArgs)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (cliArgs.includes('--json')) {
      process.stdout.write(
        `${JSON.stringify(
          {
            ok: false,
            dryRun: cliArgs.includes('--dry-run'),
            verdict: 'fail',
            errors: [message],
          },
          null,
          2,
        )}\n`,
      )
    } else {
      process.stderr.write(`${message}\n`)
    }
    process.exitCode = 1
  }
}
