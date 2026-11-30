import { describe, expect, it } from 'vitest'

import { createMockModel } from '../../../src/mock.mts'
import { formatReport, runEval } from '../../../src/bench/index.mts'

describe('bench evaluator', () => {
  it('runs all scenarios against a mock model', async () => {
    const model = createMockModel(
      '{"summary":"found duplicate lodash versions","findings":[{"severity":"low","package":"lodash","reason":"duplicate version 4.17.15 alongside lodash-es 4.17.21"}],"suggestions":[{"packages":["chalk"],"recommendedVersion":"5.3.0","reasoning":"align on chalk 5"}],"patch":"--- a/greet.js\\n+++ b/greet.js\\n@@ -1,4 +1,4 @@\\n function greet(name) {\\n   const safeName = `${name}`\\n-  console.log(\\"Hello \\" + safeName);\\n+  console.log(`Hello ${safeName}`);\\n }","explanation":"use template literal","fixed":"import { join } from \'node:path\'\\n\\nexport function resolveConfigPath(root, name) {\\n  if (name === \'\') {\\n    return join(root, \'default.json\')\\n  }\\n  return join(root, name)\\n}","sentences":["There are 2 critical and 5 high findings."],"topConcern":"critical","intent":"fix","command":["fix"],"confidence":0.95,"alternative":"lodash-es","reasoning":"lodash-es is the ESM build","anomalies":["duplicate component: chalk appears as 5.3.0 and 4.1.2"]}',
    )
    const report = await runEval({ model })
    expect(report.total).toBeGreaterThan(0)
    expect(report.passed).toBeGreaterThan(0)
    expect(report.score).toBeGreaterThan(0)
    expect(formatReport(report)).toContain('passed')
  })

  it('records a per-scenario prompt duration and prints it', async () => {
    const model = createMockModel('{"summary":"ok"}')
    const report = await runEval({ model })
    for (const result of report.results) {
      expect(result.durationMs).toBeTypeOf('number')
      expect(result.durationMs).toBeGreaterThanOrEqual(0)
    }
    expect(formatReport(report)).toMatch(/\(\d+ms\)/)
  })

  it('omits the timing suffix when a result carries no duration', () => {
    const printed = formatReport({
      evidence: 'unverified',
      timing: 'warm-scenario',
      passed: 1,
      results: [
        {
          assertion: 'ok',
          durationMs: undefined,
          name: 'no-timing',
          ok: true,
          raw: '{}',
          score: 1,
        },
      ],
      score: 1,
      total: 1,
    })
    expect(printed).toContain('[PASS] no-timing')
    expect(printed).not.toMatch(/no-timing \(/)
  })

  it('scores an empty scenario battery as zero', async () => {
    const report = await runEval({
      model: createMockModel('{}'),
      scenarios: [],
    })
    expect(report.total).toBe(0)
    expect(report.score).toBe(0)
  })

  it('keeps a thrown scenario as a failure and runs subsequent scenarios', async () => {
    const report = await runEval({
      model: createMockModel('{}'),
      scenarios: [
        {
          name: 'backend-error',
          async run() {
            throw new Error('backend disconnected')
          },
        },
        {
          name: 'later-scenario',
          async run() {
            return {
              assertion: 'completed',
              name: 'later-scenario',
              ok: true,
              raw: '{}',
              score: 1,
            }
          },
        },
      ],
    })
    expect(report.total).toBe(2)
    expect(report.passed).toBe(1)
    expect(report.results[0]?.assertion).toContain('backend disconnected')
    expect(report.results[1]?.ok).toBe(true)
  })

  it('uses a model selected for each scenario', async () => {
    const selected = createMockModel('{}')
    const report = await runEval({
      model: createMockModel('unused default'),
      modelForScenario: async () => selected,
      scenarios: [
        {
          name: 'selected-model',
          async run(model) {
            expect(model).toBe(selected)
            return {
              assertion: 'selected model used',
              name: 'selected-model',
              ok: true,
              raw: '{}',
              score: 1,
            }
          },
        },
      ],
    })
    expect(report.passed).toBe(1)
  })

  it('propagates abort errors instead of converting them into scenario failures', async () => {
    const abort = Object.assign(new Error('cancelled'), { name: 'AbortError' })
    await expect(
      runEval({
        model: createMockModel('{}'),
        scenarios: [
          {
            name: 'cancelled-scenario',
            async run() {
              throw abort
            },
          },
        ],
      }),
    ).rejects.toBe(abort)
  })

  it('records the detected model name when identifyModel is set', async () => {
    const report = await runEval({
      identifyModel: true,
      model: createMockModel('I am Gemma 4.'),
      scenarios: [],
    })
    expect(report.model).toBe('Gemma 4')
    expect(formatReport(report)).toContain('model: Gemma 4')
  })

  it('leaves the model unset when identity is not requested', async () => {
    const report = await runEval({
      model: createMockModel('{"summary":"ok"}'),
      scenarios: [],
    })
    expect(report.model).toBe(undefined)
    expect(formatReport(report)).not.toContain('model:')
  })

  it('keeps evaluation usable when model identity probing throws', async () => {
    const model = createMockModel('{}')
    model.rawSession = () => {
      throw new Error('identity probe unavailable')
    }
    const report = await runEval({
      identifyModel: true,
      model,
      scenarios: [],
    })
    expect(report.model).toBeUndefined()
  })

  it('formats non-Error backend throws without losing the failure', async () => {
    const report = await runEval({
      model: createMockModel('{}'),
      scenarios: [
        {
          name: 'non-error-throw',
          async run() {
            throw 'backend unavailable'
          },
        },
      ],
    })
    expect(report.results[0]?.assertion).toContain('backend unavailable')
    expect(report.results[0]?.raw).toBe('backend unavailable')
  })
})
