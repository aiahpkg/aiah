// socket-lint: mirror-exempt — end-to-end router proof spanning provider.mts and the simulator backend by design; no single unit under test.
/**
 * @file End-to-end proof that aiah's `LanguageModelFactory` works as a keyless
 *   local provider backed by the hermetic `simulator` backend.
 */

import { describe, expect, it } from 'vitest'

import { createSimulatorBackend } from '../../src/backends/simulator.mts'
import {
  createLocalLanguageModelFactory,
  isLanguageModelFactory,
} from '../../src/provider.mts'

import type { SessionLike } from '../../src/types.mts'

describe('createLocalLanguageModelFactory integration', () => {
  it('exposes a LanguageModelFactory backed by the simulator backend', async () => {
    const factory = createLocalLanguageModelFactory({
      backend: createSimulatorBackend({ fallback: 'ok' }),
    })
    expect(isLanguageModelFactory(factory)).toBe(true)
    expect(await factory.availability()).toBe('available')
    const session = (await factory.create()) as SessionLike
    const reply = await session.prompt([{ content: 'hello', role: 'user' }])
    expect(reply).toBe('ok')
  })
})
