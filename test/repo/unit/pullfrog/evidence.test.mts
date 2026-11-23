import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'

import {
  findEvidence,
  findEvidenceCandidates,
} from '../../../../scripts/pullfrog/review/evidence.mts'

it('quotes the related call from the frozen tree and skips same-name modules', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-evidence-'))
  const git = (...args: string[]) =>
    execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
  const write = (path: string, content: string) =>
    writeFileSync(join(cwd, path), content)
  try {
    git('init', '-q')
    mkdirSync(join(cwd, 'src'))
    write(
      'src/delay.ts',
      'export function delay() {\n  const value = 42\n  return value\n}',
    )
    write(
      'delay.spec.ts',
      "// import { delay } from './src/delay.js'\nimport { delay } from './other/delay.js'\ndelay()",
    )
    write(
      'src/delay-big.spec.ts',
      "import { delay } from './delay.js'\n" + ' '.repeat(140_000),
    )
    write(
      'timing.test.ts',
      "import { delay } from './src/delay.js'\nconst result = delay()\nexpect(result).toBe(42)",
    )
    write('delay.test.ts', "import { delay } from './src/delay.js'\n// delay()")
    write('consumer.ts', "import { delay } from './src/delay.js'\ndelay()")
    git('add', '.')
    const revision = git('write-tree')
    write('timing.test.ts', 'different working copy')
    const unit = {
      path: 'src/delay.ts',
      line: 2,
      patch: '@@ -2 +2 @@\n-  return 0\n+  return 42',
    }
    expect(findEvidence(cwd, revision, unit)).toEqual({
      path: 'timing.test.ts',
      line: 2,
      text: 'const result = delay()\nexpect(result).toBe(42)',
      kind: 'test',
    })
    expect(
      findEvidenceCandidates(cwd, revision, unit).map(site => [
        site.path,
        site.kind,
      ]),
    ).toEqual([
      ['timing.test.ts', 'test'],
      ['consumer.ts', 'caller'],
    ])
    git('rm', '-qf', 'timing.test.ts')
    expect(findEvidence(cwd, git('write-tree'), unit)).toMatchObject({
      path: 'consumer.ts',
      line: 2,
      kind: 'caller',
    })
    git('rm', '-qf', 'consumer.ts')
    expect(findEvidence(cwd, git('write-tree'), unit)).toBeUndefined()
  } finally {
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('rejects invalid revisions and unsupported paths before invoking Git', () => {
  const unit = { path: 'info.ts', line: 1, patch: '' }
  expect(findEvidence('/missing', 'main', unit)).toBeUndefined()
  expect(
    findEvidence('/missing', 'a'.repeat(40), { ...unit, path: 'info.md' }),
  ).toBeUndefined()
})
