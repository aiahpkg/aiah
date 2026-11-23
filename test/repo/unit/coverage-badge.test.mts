import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'

import {
  sourceLinePercent,
  updateCoverageBadge,
} from '../../../.vowen/scripts/coverage/badge.mts'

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

it('adds the badge and replaces an existing version with the SVG content hash', () => {
  const root = mkdtempSync(join(tmpdir(), 'aiah-coverage-badge-'))
  try {
    const readme = join(root, 'README.md')
    const report = join(root, 'report.json')
    const badge = join(root, 'assets/coverage.svg')
    writeFileSync(readme, '# Example\n\nIntroduction.\n')
    for (const covered of [99, 98]) {
      if (covered === 98) {
        writeFileSync(
          readme,
          readFileSync(readme, 'utf8').replace(
            'assets/coverage.svg',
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
      expect(svg).toContain(`Source lines: ${covered}.00%`)
      expect(readFileSync(readme, 'utf8')).toBe(
        `# Example\n\n<picture><img src="assets/coverage.svg?v=${digest}" height="20" alt="Source line coverage" /></picture>\n\nIntroduction.\n`,
      )
    }
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})
