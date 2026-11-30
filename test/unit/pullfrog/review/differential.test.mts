import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'

import { main } from '../../../../scripts/pullfrog/review.mts'

const roots: string[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const root of roots.splice(0)) {
    rmSync(root, { recursive: true, force: true })
  }
})

it('prints only stable differential results tied to the reviewed changed line', async () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-review-differential-'))
  roots.push(cwd)
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, stdio: 'ignore' })
  const sha = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  git('init', '-q')
  git('config', 'user.name', 'Aiah Test')
  git('config', 'user.email', 'aiah-test@example.invalid')
  writeFileSync(join(cwd, 'source.py'), 'def value():\n    return 1\n')
  git('add', '.')
  git('commit', '-qm', 'base')
  const base = sha('rev-parse', 'HEAD')
  writeFileSync(join(cwd, 'source.py'), 'def value():\n    return 2\n')
  git('add', '.')
  git('commit', '-qm', 'head')
  const head = sha('rev-parse', 'HEAD')
  const evidence = join(cwd, 'evidence.json')
  writeFileSync(
    evidence,
    JSON.stringify({
      schemaVersion: 1,
      base,
      head,
      runner: 'python-fixture',
      oracle: { kind: 'assertion', source: 'source.test.py:4' },
      cases: [
        {
          id: 'boundary-1',
          group: 'boundary',
          path: 'source.py',
          line: 2,
          input: { value: 1 },
          expected: 1,
          base: [1, 1],
          head: [2, 2],
        },
      ],
      controls: [
        {
          id: 'control-1',
          group: 'boundary',
          path: 'source.py',
          line: 2,
          input: { value: 0 },
          expected: 0,
          base: [0, 0],
          head: [0, 0],
        },
        {
          id: 'control-2',
          group: 'boundary',
          path: 'source.py',
          line: 2,
          input: { value: -1 },
          expected: -1,
          base: [-1, -1],
          head: [-1, -1],
        },
      ],
    }),
  )
  const log = vi.spyOn(console, 'log').mockImplementation(() => undefined)
  await main(
    [
      '--base',
      base,
      '--head',
      head,
      '--verify-only',
      '--differential-evidence',
      evidence,
    ],
    cwd,
  )
  expect(log.mock.calls.map(call => call[0]).join('\n')).toContain(
    'Verified differential finding: source.py:2',
  )
  writeFileSync(
    evidence,
    JSON.stringify({
      ...JSON.parse(readFileSync(evidence, 'utf8')),
      head: 'c'.repeat(40),
    }),
  )
  await expect(
    main(
      [
        '--base',
        base,
        '--head',
        head,
        '--verify-only',
        '--differential-evidence',
        evidence,
      ],
      cwd,
    ),
  ).rejects.toThrow('must match the focused review base and head')
})
