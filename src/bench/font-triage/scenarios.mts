/**
 * @file Bench scenarios and simulator response rules for `font-triage`.
 */

import { triageFont } from '../../tasks/font-triage.mts'
import type { AiahModel } from '../../model/index.mts'
import type { ResponseRule } from '../../simulator.mts'
import { scoreTaskResult } from '../decision-scenarios.mts'
import type { Scenario } from '../scenarios.mts'
import { fontTriageCases } from './fixtures.mts'
import type { FontTriageCase } from './fixtures.mts'

export function createFontTriageResponseRules(): ResponseRule[] {
  return fontTriageCases.map(fixture => ({
    __proto__: null,
    response: JSON.stringify({
      classification: fixture.expectedClassification,
      confidence: 'high',
      summary: fixture.description,
      topSignals: [...fixture.expectedSignals],
      verdict: fixture.expectedVerdict,
    }),
    when: text => text.includes(fixture.input.sha256),
  }))
}

export function createFontTriageScenario(fixture: FontTriageCase): Scenario {
  return {
    name: `font-triage-${fixture.id}`,
    async run(model: AiahModel) {
      const result = await triageFont(model, fixture.input)
      return scoreTaskResult(result, value => {
        const classMatch =
          value.classification === fixture.expectedClassification
        const verdictMatch = value.verdict === fixture.expectedVerdict
        const ok = classMatch && verdictMatch
        return {
          __proto__: null,
          assertion: ok
            ? `classified "${value.classification}" (${value.verdict})`
            : `expected "${fixture.expectedClassification}" (${fixture.expectedVerdict}), got "${value.classification}" (${value.verdict})`,
          ok,
        }
      })
    },
  }
}

export const fontTriageScenarios: Scenario[] = fontTriageCases.map(
  createFontTriageScenario,
)
