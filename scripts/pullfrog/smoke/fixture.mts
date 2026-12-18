import { randomUUID } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { handleDryRunFlag, isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Create a randomized JSON smoke fixture for Pullfrog structured-output checks.',
  help: 'Usage: node scripts/pullfrog/smoke/fixture.mts [--dry-run] [--json]',
  category: 'pullfrog',
  tags: ['pullfrog', 'smoke', 'fixture'],
  json: 'native',
  mutates: true,
}

export const FIXTURE_PATH = '.pullfrog-smoke/fixture.json'

export function prepareFixture(cwd = process.cwd()): void {
  const path = join(cwd, FIXTURE_PATH)
  const fixture = { answer: randomUUID(), source: FIXTURE_PATH }
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, JSON.stringify(fixture) + '\n')
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return prepareFixture()
  }, SCRIPT_META)
}
