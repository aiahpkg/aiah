import { readFileSync } from 'node:fs'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

import * as browser from '../../../src/browser.mts'
import * as core from '../../../src/index.mts'

describe('@aiah/browser explicit named exports', () => {
  it('re-exports every runtime export from @aiah/core without wildcard export *', () => {
    const browserSource = readFileSync(
      path.resolve(import.meta.dirname, '../../../src/browser.mts'),
      'utf8',
    )
    expect(browserSource).not.toMatch(/export\s+(?:type\s+)?\*\s+from\s+/)

    const browserKeys = new Set(Object.keys(browser))
    const missing = Object.keys(core).filter(key => !browserKeys.has(key))
    expect(missing).toEqual([])
  })
})
