import { describe, expect, it } from 'vitest'

import { createSimulatorBackend } from '../../src/backends/simulator.mts'
import { createAiahModel } from '../../src/model/index.mts'

import { identitySchema } from '../_shared/identity-schema.mts'

/**
 * The stamp chain through the REAL simulator backend — no module mocks, so
 * CI proves the same code path production uses:
 * selectBackend -> session -> identity probe -> cached stamp on every
 * TaskResult. The simulator's rules make it accurate: it answers the
 * identity probe exactly like a named model would.
 */
describe('model identity through the simulator backend (CI-accurate)', () => {
  it('stamps the detected model identity the simulator reports', async () => {
    const backend = createSimulatorBackend({
      rules: [
        {
          response: 'Gemini Nano',
          when: (text: string) => text.includes('What model are you?'),
        },
        {
          response: '{"ok":true}',
          when: () => true,
        },
      ],
    })
    const model = await createAiahModel({ backend })
    const result = await model.promptStructured('{}', {
      prefill: '',
      retries: 0,
      schema: identitySchema,
    })
    expect(result.model).toBe('Gemini Nano')
  })

  it('falls back to the backend registry name when the model names nothing known', async () => {
    const backend = createSimulatorBackend({
      fallback: '{"ok":true}',
      rules: [
        {
          response: 'I am not a recognized family',
          when: (text: string) => text.includes('What model are you?'),
        },
      ],
    })
    const model = await createAiahModel({ backend })
    const result = await model.promptStructured('{}', {
      prefill: '',
      retries: 0,
      schema: identitySchema,
    })
    expect(result.model).toBe('simulator')
  })
})
