import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

import { expect, it } from 'vitest'

it('updates, bakes, and reassembles verified model ranges', () => {
  const script = fileURLToPath(
    new URL('../../../../scripts/model-ranges.py', import.meta.url),
  )
  expect(() => execFileSync('python3', ['-I', '-B', script])).not.toThrow()
})
