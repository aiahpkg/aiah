/**
 * @file Per-package V8 coverage gate (>= 99% across lines, statements,
 *   branches, and functions) and SVG badge generator for `@aiah/core`,
 *   `@aiah/node`, and `@aiah/browser`.
 */

import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { safeDelete } from '../_shared/fs-safe.mts'
import { spawn } from '../../src/_pulk/process/spawn.mts'

import { isMainModule, runMain } from '../_shared/cli.mts'
import {
  coverageBadgeRef,
  coverageBadgeSvg,
  resolveCoverageBadgeSlug,
  updateReadmeCoverageBadge,
} from '../_shared/coverage-badge.mts'
import { REPO_ROOT } from '../paths/root.mts'

export const COVERAGE_THRESHOLD = 99

export type PackageKey = 'browser' | 'core' | 'node'

export interface PackageCoverageSpec {
  readonly badgePath: string
  readonly exclude: readonly string[]
  readonly include: readonly string[]
  readonly name: string
  readonly readmePath: string
  readonly tests: readonly string[]
}

export const PACKAGE_COVERAGE_SPECS: Readonly<
  Record<PackageKey, PackageCoverageSpec>
> = {
  browser: {
    badgePath: 'packages/browser/assets/coverage.svg',
    exclude: ['**/*.d.ts', '**/*.d.mts'],
    include: ['src/browser/**/*.mts', 'src/backends/apple-fm/browser.mts'],
    name: '@aiah/browser',
    readmePath: 'packages/browser/README.md',
    tests: [
      'test/unit/browser/',
      'test/unit/backends/apple-fm/browser.test.mts',
    ],
  },
  core: {
    badgePath: 'assets/coverage.svg',
    exclude: [
      '**/*.d.ts',
      '**/*.d.mts',
      'src/browser/**',
      'src/browser.mts',
      'src/index.mts',
      'src/node.mts',
      'src/cli.mts',
      'src/cli/**',
      'src/kev.mts',
      'src/kev/**',
      'src/changelog.mts',
      'src/mock.mts',
      'src/backends/apple-fm/index.mts',
      'src/backends/apple-fm/browser.mts',
      'src/backends/apple-fm/shim.mts',
      'src/shim/**',
      'src/external/**',
      'src/_pulk/http-request.mts',
      'src/_pulk/objects/predicates.mts',
      'src/_pulk/process/spawn.mts',
    ],
    include: ['src/**/*.mts'],
    name: '@aiah/core',
    readmePath: 'README.md',
    tests: [
      'test/unit/_pulk/core.test.mts',
      'test/unit/availability.test.mts',
      'test/unit/backends/llama-server/',
      'test/unit/backends/registry.test.mts',
      'test/unit/backends/runtime-fallbacks.test.mts',
      'test/unit/backends/windows-phi-silica.test.mts',
      'test/unit/bench/',
      'test/unit/best-of-n.test.mts',
      'test/unit/cancellation.test.mts',
      'test/unit/control-tokens.test.mts',
      'test/unit/conversation/',
      'test/unit/debounce.test.mts',
      'test/unit/font-triage.test.mts',
      'test/unit/generate-verify.test.mts',
      'test/unit/hoist.test.mts',
      'test/unit/is-main-module.test.mts',
      'test/unit/json/',
      'test/unit/lifecycle.test.mts',
      'test/unit/lockfile-scan.test.mts',
      'test/unit/lockstep/',
      'test/unit/model/',
      'test/unit/network-isolation.test.mts',
      'test/unit/oracles-and-parsers.test.mts',
      'test/unit/osv.test.mts',
      'test/unit/parsers-fuzz.test.mts',
      'test/unit/proof.test.mts',
      'test/unit/provider.test.mts',
      'test/unit/routing.test.mts',
      'test/unit/sbom-scan.test.mts',
      'test/unit/schemas/parse.test.mts',
      'test/unit/security-fix.test.mts',
      'test/unit/session/',
      'test/unit/simulator.test.mts',
      'test/unit/stream/',
      'test/unit/tasks/',
      'test/unit/title.test.mts',
      'test/unit/weekly-update.test.mts',
      'test/integration/bench/',
      'test/integration/decision-fuzz.test.mts',
      'test/integration/lockstep/',
      'test/integration/model-identity.test.mts',
    ],
  },
  node: {
    badgePath: 'packages/node/assets/coverage.svg',
    exclude: ['**/*.d.ts', '**/*.d.mts'],
    include: [
      'src/cli.mts',
      'src/cli/**/*.mts',
      'src/kev.mts',
      'src/kev/**/*.mts',
      'src/changelog.mts',
      'src/mock.mts',
      'src/backends/apple-fm/index.mts',
      'src/backends/apple-fm/shim.mts',
      'src/shim/**/*.mts',
      'src/_pulk/http-request.mts',
      'src/_pulk/objects/predicates.mts',
      'src/_pulk/process/spawn.mts',
    ],
    name: '@aiah/node',
    readmePath: 'packages/node/README.md',
    tests: [
      'test/unit/_pulk/node.test.mts',
      'test/unit/backends/apple-fm/index.test.mts',
      'test/unit/backends/apple-fm/edges.test.mts',
      'test/unit/backends/apple-fm/import.test.mts',
      'test/unit/backends/apple-fm/shim/',
      'test/unit/backends/runtime-fallbacks.test.mts',
      'test/unit/changelog.test.mts',
      'test/unit/cli/',
      'test/unit/kev.test.mts',
      'test/unit/node.test.mts',
      'test/unit/oracles-and-parsers.test.mts',
      'test/unit/proof.test.mts',
      'test/unit/shim/',
      'test/integration/cli/',
      'test/integration/shim/',
    ],
  },
}

interface MetricSummary {
  covered: number
  pct: number
  total: number
}

interface CoverageSummaryReport {
  total: {
    branches: MetricSummary
    functions: MetricSummary
    lines: MetricSummary
    statements: MetricSummary
  }
}

async function writeBadgeAndReadmeHash(
  spec: PackageCoverageSpec,
  pct: number,
): Promise<void> {
  const svg = coverageBadgeSvg(pct)
  const slug = resolveCoverageBadgeSlug(REPO_ROOT)
  const badgeAbs = path.join(REPO_ROOT, spec.badgePath)
  await mkdir(path.dirname(badgeAbs), { recursive: true })
  await writeFile(badgeAbs, svg, 'utf8')
  const badgeHtml = coverageBadgeRef(slug, svg, spec.badgePath, spec.readmePath)
  const readmeAbs = path.join(REPO_ROOT, spec.readmePath)
  let readme: string
  try {
    readme = await readFile(readmeAbs, 'utf8')
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return
    }
    throw error
  }
  const updated = updateReadmeCoverageBadge(readme, badgeHtml)
  if (updated !== readme) {
    await writeFile(readmeAbs, updated, 'utf8')
  }
}

export async function runPackageCoverage(
  key: PackageKey,
  options: { writeBadge?: boolean | undefined } = {},
): Promise<CoverageSummaryReport['total']> {
  const spec = PACKAGE_COVERAGE_SPECS[key]
  const reportDir = await mkdtemp(path.join(os.tmpdir(), `aiah-cov-${key}-`))
  try {
    const vitestBin = path.join(
      REPO_ROOT,
      'node_modules',
      'vitest',
      'vitest.mjs',
    )
    const args = [
      vitestBin,
      'run',
      ...spec.tests,
      '--coverage',
      '--coverage.provider=v8',
      '--coverage.reporter=json-summary',
      `--coverage.reportsDirectory=${reportDir}`,
      ...spec.include.map(pattern => `--coverage.include=${pattern}`),
      ...spec.exclude.map(pattern => `--coverage.exclude=${pattern}`),
    ]
    await spawn(process.execPath, args, { cwd: REPO_ROOT, stdio: 'inherit' })
    const summary = JSON.parse(
      await readFile(path.join(reportDir, 'coverage-summary.json'), 'utf8'),
    ) as CoverageSummaryReport
    const { lines, statements, branches, functions } = summary.total
    const metrics: Array<[string, MetricSummary]> = [
      ['lines', lines],
      ['statements', statements],
      ['branches', branches],
      ['functions', functions],
    ]
    const failures = metrics.filter(([, m]) => m.pct < COVERAGE_THRESHOLD)
    process.stdout.write(
      `${spec.name} coverage: lines=${lines.pct.toFixed(2)}% statements=${statements.pct.toFixed(2)}% branches=${branches.pct.toFixed(2)}% functions=${functions.pct.toFixed(2)}%\n`,
    )
    if (options.writeBadge) {
      await writeBadgeAndReadmeHash(spec, lines.pct)
    }
    if (failures.length > 0) {
      const detail = failures
        .map(
          ([label, m]) =>
            `${label} ${m.pct.toFixed(2)}% < ${COVERAGE_THRESHOLD}%`,
        )
        .join(', ')
      throw new Error(
        `${spec.name} coverage below ${COVERAGE_THRESHOLD}%: ${detail}`,
      )
    }
    return summary.total
  } finally {
    await safeDelete(reportDir)
  }
}

export async function runSelectedPackages(
  options: { readonly writeBadge?: boolean | undefined } = {},
): Promise<void> {
  const args = process.argv.slice(2)
  const pkgArg = args.find(arg => arg.startsWith('--package='))
  const keys: PackageKey[] =
    pkgArg === undefined
      ? ['core', 'node', 'browser']
      : [pkgArg.slice('--package='.length) as PackageKey]
  for (const key of keys) {
    if (!Object.hasOwn(PACKAGE_COVERAGE_SPECS, key)) {
      throw new Error(
        `Unknown package "${String(key)}"; expected core, node, or browser.`,
      )
    }
    await runPackageCoverage(key, { writeBadge: options.writeBadge })
  }
}

async function main(): Promise<void> {
  await runSelectedPackages()
}

const SCRIPT_META = {
  describe:
    'Verify >= 99% V8 coverage (lines, statements, branches, functions) per package.',
  help: 'Usage: pnpm run coverage:packages [-- --package=core|node|browser]',
  category: 'test',
  tags: ['coverage', 'packages', 'v8', 'threshold'],
  npmScript: 'coverage:packages',
  json: 'result',
  mutates: false,
} as const

if (isMainModule(import.meta.url)) {
  runMain(main, SCRIPT_META)
}
