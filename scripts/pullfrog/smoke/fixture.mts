import { randomUUID } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { isMainModule } from '../../../src/is-main-module.mts'

export const FIXTURE_PATH = '.pullfrog-smoke/fixture.json'

export function prepareFixture(cwd = process.cwd()): void {
  const path = join(cwd, FIXTURE_PATH)
  const fixture = { answer: randomUUID(), source: FIXTURE_PATH }
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, JSON.stringify(fixture) + '\n')
}

if (isMainModule(import.meta.url)) {
  prepareFixture()
}
