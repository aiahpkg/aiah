import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, it } from 'vitest'

import { coverageBadge } from '../../.config/coverage/accumulate.mts'
import {
  sourceLinePercent,
  updateCoverageBadge,
} from '../../.vowen/scripts/coverage/badge.mts'
import {
  coverageBadgePercentage,
  coverageBadgeRef,
  coverageBadgeSvg,
  hasUnrecognizedCoverageBadge,
  isPublishedPackage,
  parseBadgeSvgValue,
  parseGitHubSlug,
  percentBadgeColor,
  resolveCoverageBadgeSlug,
  updateReadmeCoverageBadge,
} from '../../scripts/_shared/coverage-badge.mts'

it('counts only source lines and weights each file by its executable lines', () => {
  expect(
    sourceLinePercent(process.cwd(), {
      'src/short.mts': { lines: { covered: 1, total: 1 } },
      'src/long.mts': { lines: { covered: 98, total: 99 } },
      'scripts/example.mts': { lines: { covered: 0, total: 100 } },
    }),
  ).toBe(99)
  expect(() =>
    sourceLinePercent(process.cwd(), {
      'src/invalid.mts': { lines: { covered: 2, total: 1 } },
    }),
  ).toThrow('Invalid line coverage')
  expect(() =>
    sourceLinePercent(process.cwd(), { 'scripts/example.mts': null }),
  ).toThrow('executable files under src/')
})

it('renders Vowen-aligned SVG badges, colors, percentages, and slugs', () => {
  expect(coverageBadgePercentage(99.61)).toBe(99)
  expect(coverageBadgePercentage(99.99)).toBe(99)
  expect(coverageBadgePercentage(100)).toBe(100)
  expect(percentBadgeColor(99)).toBe('#48bb78')
  expect(percentBadgeColor(75)).toBe('#ed8936')
  expect(percentBadgeColor(59.9)).toBe('#f56565')

  const svg99 = coverageBadgeSvg(99.61)
  expect(svg99).toContain('width="98" height="20"')
  expect(svg99).toContain('aria-label="Coverage: 99%"')
  expect(svg99).toContain('<title>Coverage: 99%</title>')
  expect(svg99).toContain('rx="3"')
  expect(svg99).toContain('fill="#48bb78"')
  expect(parseBadgeSvgValue(svg99)).toBe('99%')
  expect(createHash('sha256').update(svg99).digest('hex').slice(0, 12)).toBe(
    '66258ab9f3b4',
  )

  const svg100 = coverageBadgeSvg(100)
  expect(svg100).toContain('width="106" height="20"')
  expect(svg100).toContain('aria-label="Coverage: 100%"')
  expect(parseBadgeSvgValue(svg100)).toBe('100%')
  expect(createHash('sha256').update(svg100).digest('hex').slice(0, 12)).toBe(
    '4b7ce6d0e5bf',
  )

  const svgPlaceholder = coverageBadgeSvg(undefined)
  expect(parseBadgeSvgValue(svgPlaceholder)).toBe('n/a')
  expect(svgPlaceholder).toContain('fill="#9f9f9f"')

  const gateBadge = coverageBadge('Coverage', 99.61)
  expect(gateBadge).toContain('aria-label="Coverage: 99.61%"')
  expect(gateBadge).toContain('fill="#238636"')
  expect(() => coverageBadge('Bad<Label>', 99)).toThrow('Invalid badge data')

  expect(parseGitHubSlug('git+https://github.com/aiahpkg/aiah.git')).toBe(
    'aiahpkg/aiah',
  )
  expect(parseGitHubSlug({ url: 'git@github.com:aiahpkg/aiah.git' })).toBe(
    'aiahpkg/aiah',
  )
  expect(parseGitHubSlug('aiahpkg/aiah')).toBe('aiahpkg/aiah')
  expect(coverageBadgeRef('aiahpkg/aiah', svg99)).toBe(
    '<picture><img src="https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/assets/coverage.svg?v=66258ab9f3b4" height="20" alt="Coverage" /></picture>',
  )
  // Private workspace packages resolve relative to their own README directory.
  expect(
    coverageBadgeRef(
      undefined,
      svg100,
      'packages/node/assets/coverage.svg',
      'packages/node/README.md',
    ),
  ).toBe(
    '<picture><img src="assets/coverage.svg?v=4b7ce6d0e5bf" height="20" alt="Coverage" /></picture>',
  )

  // Rejects out-of-range / non-finite coverage percentages.
  for (const invalid of [
    -1,
    100.1,
    150,
    Number.NaN,
    Number.POSITIVE_INFINITY,
  ]) {
    expect(() => coverageBadgeSvg(invalid)).toThrow(
      'Invalid coverage percentage',
    )
  }
})

it('adds and migrates Vowen-aligned coverage badges for both published and private packages', () => {
  const root = mkdtempSync(join(tmpdir(), 'aiah-coverage-badge-'))
  try {
    const readme = join(root, 'README.md')
    const report = join(root, 'report.json')
    const badge = join(root, 'assets/coverage.svg')
    const pkgPath = join(root, 'package.json')

    // Published package with GitHub repository uses absolute raw.githubusercontent.com URL.
    writeFileSync(
      pkgPath,
      JSON.stringify({
        name: '@aiah/example',
        private: false,
        repository: {
          type: 'git',
          url: 'git+https://github.com/aiahpkg/aiah.git',
        },
      }),
    )
    writeFileSync(readme, '# Example\n\nIntroduction.\n')
    for (const covered of [99, 100]) {
      if (covered === 100) {
        writeFileSync(
          readme,
          readFileSync(readme, 'utf8').replace(
            'https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/assets/coverage.svg',
            'https://raw.githubusercontent.com/example/repo/HEAD/assets/repo/coverage.svg',
          ),
        )
      }
      writeFileSync(
        report,
        JSON.stringify({
          [join(root, 'src/main.mts')]: { lines: { covered, total: 100 } },
        }),
      )
      updateCoverageBadge(root, 'report.json')
      const svg = readFileSync(badge, 'utf8')
      const digest = createHash('sha256').update(svg).digest('hex').slice(0, 12)
      expect(svg).toContain(`Coverage: ${covered}%`)
      expect(readFileSync(readme, 'utf8')).toBe(
        `# Example\n\n<picture><img src="https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/assets/coverage.svg?v=${digest}" height="20" alt="Coverage" /></picture>\n\nIntroduction.\n`,
      )
    }

    // Private package uses relative assets/coverage.svg path and migrates legacy forms.
    writeFileSync(
      pkgPath,
      JSON.stringify({
        name: '@aiah/private-example',
        private: true,
        repository: 'aiahpkg/aiah',
      }),
    )
    writeFileSync(
      readme,
      '# Example\n\n<picture><img src="assets/coverage.svg?v=oldhash" height="20" alt="Source line coverage" /></picture>\n\nIntroduction.\n',
    )
    updateCoverageBadge(root, 'report.json')
    const svg = readFileSync(badge, 'utf8')
    const digest = createHash('sha256').update(svg).digest('hex').slice(0, 12)
    expect(readFileSync(readme, 'utf8')).toBe(
      `# Example\n\n<picture><img src="assets/coverage.svg?v=${digest}" height="20" alt="Coverage" /></picture>\n\nIntroduction.\n`,
    )

    // Migrates markdown and retired shields.io badges cleanly and errors when no H1/badge exists.
    const nextHtml = coverageBadgeRef('aiahpkg/aiah', svg)
    expect(
      updateReadmeCoverageBadge(
        '# Example\n\n![Coverage](assets/coverage.svg)\n',
        nextHtml,
      ),
    ).toBe(`# Example\n\n${nextHtml}\n`)
    expect(
      updateReadmeCoverageBadge(
        '# Example\n\n![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)\n',
        nextHtml,
      ),
    ).toBe(`# Example\n\n${nextHtml}\n`)
    // Replaces <picture><source .../><img .../></picture> cleanly without nesting <picture>.
    expect(
      updateReadmeCoverageBadge(
        '# Example\n\n<picture><source media="(prefers-color-scheme: dark)" srcset="assets/coverage-dark.svg" /><img src="assets/coverage.svg" height="20" alt="Coverage" /></picture>\n',
        nextHtml,
      ),
    ).toBe(`# Example\n\n${nextHtml}\n`)
    expect(() =>
      updateReadmeCoverageBadge('No heading here.\n', nextHtml),
    ).toThrow('Expected a README title or an existing coverage badge')

    // Unrecognized third-party badges are detected both standalone and alongside a valid badge.
    expect(
      hasUnrecognizedCoverageBadge(
        '# Example\n\n<img alt="Coverage" src="https://codecov.io/gh/aiahpkg/aiah/badge.svg" />\n',
      ),
    ).toBe(true)
    expect(
      hasUnrecognizedCoverageBadge(
        `# Example\n\n${nextHtml}\n<img alt="Coverage" src="https://codecov.io/gh/aiahpkg/aiah/badge.svg" />\n`,
      ),
    ).toBe(true)
    expect(hasUnrecognizedCoverageBadge(`# Example\n\n${nextHtml}\n`)).toBe(
      false,
    )

    // Fail-safe: publishable package (or missing manifest) without GitHub slug throws loudly.
    const noManifestDir = mkdtempSync(join(tmpdir(), 'aiah-no-manifest-'))
    try {
      expect(isPublishedPackage(noManifestDir)).toBe(true)
      expect(() => resolveCoverageBadgeSlug(noManifestDir)).toThrow(
        'Cannot resolve the GitHub owner/repo',
      )
    } finally {
      rmSync(noManifestDir, { recursive: true, force: true })
    }
    writeFileSync(
      pkgPath,
      JSON.stringify({ name: '@aiah/example', private: false }),
    )
    expect(() => updateCoverageBadge(root, 'report.json')).toThrow(
      'Cannot resolve the GitHub owner/repo',
    )
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})
