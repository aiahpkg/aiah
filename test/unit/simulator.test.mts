import { describe, expect, it } from 'vitest'

import { createSimulatorBackend } from '../../src/backends/simulator.mts'
import { createAiahModel } from '../../src/model/index.mts'
import { runEval } from '../../src/bench/index.mts'
import { createBenchResponseRules } from '../../src/bench/simulator.mts'
import { LanguageModelSimulator } from '../../src/simulator.mts'

describe('LanguageModelSimulator', () => {
  it('advertises availability directly', async () => {
    const simulator = new LanguageModelSimulator()
    expect(await simulator.availability()).toBe('available')
  })

  it('streams a canned response from the explicit simulator', async () => {
    const backend = createSimulatorBackend({ fallback: '{"ok":true}' })
    const model = await createAiahModel({ backend })
    const result = await model.promptStreaming('hello')
    expect(result.raw).toBe('{"ok":true}')
  })

  it('runs the bench battery with scenario-specific responses', async () => {
    const backend = createSimulatorBackend({
      fallback: '{"summary":"fallback"}',
      rules: createBenchResponseRules(),
    })
    const model = await createAiahModel({ backend })
    const report = await runEval({ model })
    expect(report.total).toBeGreaterThan(0)
    expect(report.score).toBe(1)
  })
})
