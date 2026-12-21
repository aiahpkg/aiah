/**
 * @file Bench evaluator. Runs a battery of small, real-world scenarios
 *   against an AiahModel and reports pass/fail scores plus raw outputs.
 *   Designed to answer: "how well does an on-device model actually work for
 *   these tasks?"
 */

import { detectModelName } from '../model/identity.mts'
import type { AiahModel } from '../model/index.mts'
import { allScenarios } from './scenarios.mts'
import type { Scenario, ScenarioResult } from './scenarios.mts'
import { assessIntentQuality } from './intent/quality.mts'
import type { IntentObservation } from './intent/quality.mts'

export { allScenarios }
export type { Scenario, ScenarioResult }

// Published API shape; renaming the exported interface or reshaping the
// bag is a breaking change.
export interface EvalRunOptions {
  evidence?: 'real' | 'simulator' | 'unverified' | undefined
  intentBaseline?: ReadonlyMap<string, string | null> | undefined
  /**
   * When true, probe the running model's identity (an extra prompt) and record
   * it on the report as `model`. Failures are swallowed to `undefined`.
   */
  identifyModel?: boolean | undefined
  // oxlint-disable-next-line socket/no-required-in-options-bag -- public API
  model: AiahModel
  scenarios?: Scenario[] | undefined
  modelForScenario?: ((scenario: Scenario) => Promise<AiahModel>) | undefined
}

export interface EvalReport {
  evidence: 'real' | 'simulator' | 'unverified'
  timing: 'warm-scenario'
  intentQuality?: ReturnType<typeof assessIntentQuality> | undefined
  /**
   * The detected model name (e.g. "Gemma 4" / "Gemini Nano") when
   * `identifyModel` was set and the probe recognized the reply, else undefined.
   */
  model?: string | undefined
  passed: number
  results: ScenarioResult[]
  score: number
  total: number
}

export function formatReport(report: EvalReport): string {
  const lines: string[] = []
  lines.push(`aiah bench: ${report.passed}/${report.total} passed`)
  lines.push(`evidence: ${report.evidence}; timing: ${report.timing}`)
  if (report.intentQuality) {
    lines.push(
      `intent default enablement: ${report.intentQuality.eligible ? 'eligible' : 'not eligible'}`,
    )
    for (const reason of report.intentQuality.reasons) {
      lines.push(`  ${reason}`)
    }
  }
  if (report.model !== undefined) {
    lines.push(`model: ${report.model}`)
  }
  lines.push('')
  for (const result of report.results) {
    const icon = result.ok ? '[PASS]' : '[FAIL]'
    const timing =
      result.durationMs === undefined ? '' : ` (${result.durationMs}ms)`
    lines.push(`${icon} ${result.name}${timing}`)
    lines.push(`  assertion: ${result.assertion}`)
    if (result.verification !== undefined) {
      const first = result.verification.firstAttemptPassed ? 'pass' : 'fail'
      const accepted =
        result.verification.passedOnAttempt === undefined
          ? 'none'
          : String(result.verification.passedOnAttempt)
      lines.push(
        `  verification: first attempt ${first}; ${result.verification.attempts} attempt(s); accepted on ${accepted}`,
      )
    }
    lines.push(`  raw: ${truncate(result.raw, 200)}`)
    lines.push('')
  }
  lines.push(`score: ${(report.score * 100).toFixed(1)}%`)
  return lines.join('\n')
}

export async function runEval(options: EvalRunOptions): Promise<EvalReport> {
  const opts = { __proto__: null, ...options } as typeof options
  const scenarios = opts.scenarios ?? allScenarios
  const results: Array<ScenarioResult & { durationMs: number }> = []
  for (const scenario of scenarios) {
    results.push(await runScenario(scenario, opts))
  }
  const passed = results.reduce((acc, r) => acc + (r.ok ? 1 : 0), 0)
  const observations: IntentObservation[] = []
  for (let i = 0, { length } = results; i < length; i += 1) {
    const result = results[i]!
    if (result.intent?.split !== 'held-out') {
      continue
    }
    observations.push({
      caseId: result.intent.caseId,
      expectedActionId: result.intent.expectedActionId,
      actionId: result.intent.actionId,
      validOutput: result.intent.validOutput,
      baselineActionId: opts.intentBaseline?.get(result.intent.caseId),
      totalDurationMs: result.durationMs,
    })
  }
  const evidence = opts.evidence ?? 'unverified'
  let model: string | undefined
  if (opts.identifyModel) {
    try {
      const identity = await detectModelName(opts.model.rawSession())
      model = identity.name
    } catch {
      model = undefined
    }
  }
  return {
    evidence,
    timing: 'warm-scenario',
    ...(observations.length === 0
      ? {}
      : {
          intentQuality: assessIntentQuality(
            observations,
            evidence,
            'warm-scenario',
          ),
        }),
    model,
    passed,
    results,
    score: results.length > 0 ? passed / results.length : 0,
    total: results.length,
  }
}

async function runScenario(
  scenario: Scenario,
  opts: EvalRunOptions,
): Promise<ScenarioResult & { durationMs: number }> {
  const startedAt = performance.now()
  let partial: ScenarioResult
  try {
    const model =
      opts.modelForScenario === undefined
        ? opts.model
        : await opts.modelForScenario(scenario)
    partial = await scenario.run(model)
  } catch (error) {
    if (isAbortError(error)) {
      throw error
    }
    const detail = errorMessage(error)
    partial = {
      assertion: `scenario threw: ${detail}`,
      name: scenario.name,
      ok: false,
      raw: error instanceof Error ? (error.stack ?? detail) : detail,
      score: 0,
    }
  }
  const durationMs = Math.round(performance.now() - startedAt)
  return { ...partial, durationMs, name: scenario.name }
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    'name' in error &&
    error.name === 'AbortError'
  )
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) {
    return `${error.name}: ${error.message}`
  }
  return String(error)
}

export function truncate(value: string, max: number): string {
  if (value.length <= max) {
    return value
  }
  return `${value.slice(0, max)}…`
}
