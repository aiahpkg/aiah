import { existsSync } from 'node:fs'
import { expect, it } from 'vitest'

import {
  parseSetupArgs,
  PARTIAL_SUBMODULE_SCRIPT,
  reportLanes,
} from '../../scripts/setup-e2e.mts'

it('uses the repository partial-submodule helper for conformance', () => {
  expect(existsSync(PARTIAL_SUBMODULE_SCRIPT)).toBe(true)
})

it('returns failure when any requested prerequisite is missing', () => {
  const missing = [
    { detail: 'not installed', lane: 'conformance' as const, ready: false },
  ]
  const ready = [
    { detail: 'installed', lane: 'conformance' as const, ready: true },
  ]
  expect(reportLanes(missing)).toBe(1)
  expect(reportLanes(ready)).toBe(0)
})

it('selects the llama.cpp prerequisites with and without the explicit flag', () => {
  expect(parseSetupArgs([])).toEqual({ check: false, lanes: ['conformance'] })
  expect(parseSetupArgs(['--check', '--conformance'])).toEqual({
    check: true,
    lanes: ['conformance'],
  })
  expect(() => parseSetupArgs(['--unknown'])).toThrow('unknown option')
})
