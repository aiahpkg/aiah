import { mkdirSync, writeFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'

import { handleDryRunFlag, isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Create randomized canary index and fallback fixture files for Pullfrog smoke tests.',
  help: 'Usage: node scripts/pullfrog/smoke/canary-fixture.mts [--dry-run] [--json]',
  category: 'pullfrog',
  tags: ['pullfrog', 'smoke', 'canary', 'fixture'],
  json: 'native',
  mutates: true,
}

export const CANARY_INDEX_PATH = '.pullfrog-smoke/canary-index.json'
export const CANARY_MISSING_PATH = '.pullfrog-smoke/missing-'
export const CANARY_FALLBACK_PATH = '.pullfrog-smoke/fallback-'

export function prepareCanaryFixture(
  cwd = process.cwd(),
  uuid = randomUUID(),
): {
  fallbackPath: string
  indexPath: string
  missingPath: string
  secret: string
} {
  const directory = `${cwd}/.pullfrog-smoke`
  mkdirSync(directory, { recursive: true })
  const missingPath = CANARY_MISSING_PATH + uuid + '.txt'
  const fallbackPath = CANARY_FALLBACK_PATH + uuid + '.txt'
  const secret = randomUUID()
  writeFileSync(`${cwd}/${fallbackPath}`, secret + '\n')
  writeFileSync(
    `${cwd}/${CANARY_INDEX_PATH}`,
    JSON.stringify({
      fallback: fallbackPath,
      missing: missingPath,
      source: fallbackPath,
    }) + '\n',
  )
  return { fallbackPath, indexPath: CANARY_INDEX_PATH, missingPath, secret }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return 0
    }
    return prepareCanaryFixture()
  }, SCRIPT_META)
}
