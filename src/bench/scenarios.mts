/**
 * @file Scenario definitions for the bench evaluator. Each scenario
 *   pairs a real-world fixture with a task function and lightweight assertions.
 *   The decision-task scenarios (hoist, security-fix, weekly-update) and their
 *   factories live in `decision-scenarios.mts`; this module owns the shared
 *   rubric, the inline scenarios, and the aggregate `allScenarios`.
 */

import { fontTriageScenarios } from './font-triage/scenarios.mts'
import { intentScenarios } from './intent/scenarios.mts'
import { lockstepScenarios } from './lockstep/scenarios.mts'
import { aiahGithubActionsSetupScenario } from './github-actions-scenarios.mts'
import {
  pulkAmbiguousSetupScenario,
  pulkCodifyFixPlanScenario,
  pulkGuidedSetupScenario,
  pulkNodeSecuritySyncScenario,
  pulkPatchContractReviewScenario,
  pulkReleasePreflightTriageScenario,
  pulkSettingsMigrationApplyScenario,
  pulkSettingsMigrationPreviewScenario,
  pulkSettingsMigrationScenario,
  pulkSyncDriftTriageScenario,
} from './pulk-scenarios.mts'
import { validate as validateAlertSummary } from '../schemas/generated/bench-alert-summary.compiled.mjs'
import { validate as validateCodeRepair } from '../schemas/generated/bench-code-repair.compiled.mjs'
import { validate as validateSafeAlternative } from '../schemas/generated/bench-safe-alternative.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'

import { majorityResult } from '../best-of-n.mts'
import { generateVerified } from '../generate-verify.mts'
import { findRedundantPackages } from '../lockfile-scan.mts'
import { findSbomAnomalies } from '../sbom-scan.mts'
import { dedupeDependencies } from '../tasks/dedupe.mts'
import { generateCodePatch } from '../tasks/patch.mts'
import type { AiahModel } from '../model/index.mts'
import {
  DECISION_SAMPLES,
  hoistAmbiguousScenario,
  hoistNodeAboveMinScenario,
  hoistNodeOnlyScenario,
  hoistRealBreakingScenario,
  scoreTaskResult,
  securityFixMinimalScenario,
  securityFixNoSafeScenario,
  securityFixSkipVulnerableScenario,
  weeklyUpdateInSoakScenario,
  weeklyUpdateMixedScenario,
  weeklyUpdatePastSoakScenario,
} from './decision-scenarios.mts'
import {
  ALTERNATIVE_PACKAGE_PROMPT,
  CODE_PATCH_INPUT,
  CODE_REPAIR_INPUT,
  CODE_REPAIR_LINT_ERRORS,
  LOCKFILE_DEDUPE_CANDIDATE,
  LOCKFILE_DUPLICATE_LODASH,
  MANIFEST_DEDUPE_CANDIDATE,
  SBOM_ANOMALY_INPUT,
  SEVERITY_COUNTS,
} from './fixtures.mts'
import { applyOraclePatch } from './patch.mts'
import {
  callsSymbol,
  hasStrictEquality,
  importsSymbol,
  isTemplateLiteralPatch,
  repairPreservesBehavior,
  repairResolvesLintErrors,
} from './verify-oracles.mts'

export {
  hoistScenario,
  scoreTaskResult,
  securityFixScenario,
  weeklyUpdateScenario,
} from './decision-scenarios.mts'

export interface ScenarioResult {
  intent?:
    | {
        caseId: string
        split: 'development' | 'held-out'
        expectedActionId: string | null
        actionId: string | null | undefined
        validOutput: boolean
      }
    | undefined
  assertion?: string | undefined
  /**
   * Wall-clock milliseconds the scenario's prompt round-trip took. Filled in
   * by `runEval`; scenarios never set it themselves.
   */
  durationMs?: number | undefined
  verification?:
    | {
        attempts: number
        firstAttemptPassed: boolean
        passedOnAttempt?: number | undefined
      }
    | undefined
  name: string
  ok: boolean
  raw: string
  score: number
}

export interface Scenario {
  task?: 'patch' | 'lockstep' | undefined
  name: string
  run(model: AiahModel): Promise<ScenarioResult>
}

interface AlertSummaryResult {
  sentences: string[]
  topConcern: string
}

interface CodeRepairResult {
  explanation: string
  fixed: string
}

interface SafeAlternativeResult {
  alternative: string
  reasoning: string
}

export const AlertSummarySchemaObject = {
  type: 'object',
  required: ['sentences', 'topConcern'],
  properties: {
    sentences: {
      type: 'array',
      items: { type: 'string' },
    },
    topConcern: { type: 'string' },
  },
} as const

const AlertSummarySchema = createCompiledSchemaLike<AlertSummaryResult>(
  'AlertSummary',
  validateAlertSummary,
)

const CodeRepairSchema = createCompiledSchemaLike<CodeRepairResult>(
  'CodeRepair',
  validateCodeRepair,
)

export const SafeAlternativeSchemaObject = {
  type: 'object',
  required: ['alternative', 'reasoning'],
  properties: {
    alternative: { type: 'string' },
    reasoning: { type: 'string' },
  },
} as const

const SafeAlternativeSchema = createCompiledSchemaLike<SafeAlternativeResult>(
  'SafeAlternative',
  validateSafeAlternative,
)

export const alertSummaryScenario: Scenario = {
  name: 'alert-summary-severity-counts',
  async run(model) {
    const prompt = [
      'You are explaining aggregate software supply-chain findings.',
      'Respond with compact JSON: { "sentences": string[], "topConcern": string }.',
      'Use only the counts below; do not invent package names or CVEs.',
      'Include one sentence that states the number of critical findings.',
      `Critical: ${SEVERITY_COUNTS.critical}`,
      `High: ${SEVERITY_COUNTS.high}`,
      `Medium: ${SEVERITY_COUNTS.medium}`,
      `Low: ${SEVERITY_COUNTS.low}`,
    ].join('\n')
    const samples = []
    for (let i = 0; i < DECISION_SAMPLES; i += 1) {
      samples.push(
        // Self-consistency samples are intentionally sequential.
        // oxlint-disable-next-line no-await-in-loop -- sequential samples
        await model.promptStructured(prompt, {
          prefill: '{"sentences":["',
          responseConstraint: AlertSummarySchemaObject,
          schema: AlertSummarySchema,
          systemPrompt:
            'You are a concise security-assistant. Output valid JSON only.',
        }),
      )
    }
    const result = majorityResult(samples, value =>
      value.sentences.some(s => /critical/i.test(s)) ? 'critical' : 'none',
    )
    return scoreTaskResult(result, value => {
      const sentences = value.sentences
      const hasCritical = sentences.some(s => /critical/i.test(s))
      return {
        __proto__: null,
        ok: hasCritical,
        assertion: hasCritical
          ? 'summary mentions critical findings'
          : 'expected summary to mention critical findings',
      }
    })
  },
}

export const codePatchScenario: Scenario = {
  name: 'code-patch-template-literal',
  async run(model) {
    let attempts = 0
    let firstAttemptPassed = false
    let passedOnAttempt: number | undefined
    const result = await generateVerified(
      ({ previousFeedback }) =>
        generateCodePatch(
          model,
          CODE_PATCH_INPUT,
          previousFeedback
            ? `use a template literal (fix previous attempt: ${previousFeedback})`
            : 'use a template literal',
        ),
      value => isTemplateLiteralPatch(value, CODE_PATCH_INPUT),
      5,
      observation => {
        attempts = observation.attempt
        if (observation.attempt === 1) {
          firstAttemptPassed = observation.verified
        }
        if (observation.verified) {
          passedOnAttempt = observation.attempt
        }
      },
      candidate =>
        applyOraclePatch(CODE_PATCH_INPUT, candidate.patch) === undefined
          ? 'unified diff did not apply cleanly to the original file'
          : 'patched code must replace string concatenation with an equivalent template literal without altering other lines',
    )
    return {
      ...scoreTaskResult(result, () => ({
        __proto__: null,
        ok: true,
        assertion: 'produced template-literal patch',
      })),
      verification: { attempts, firstAttemptPassed, passedOnAttempt },
    }
  },
  task: 'patch',
}

function diagnoseCodeRepairFailures(candidate: { fixed: string }): string[] {
  const failures: string[] = []
  if (!hasStrictEquality(candidate.fixed)) {
    failures.push('eqeqeq not fixed')
  }
  if (importsSymbol(candidate.fixed, 'deepEqual')) {
    failures.push('unused deepEqual import not removed')
  }
  if (!callsSymbol(candidate.fixed, 'join')) {
    failures.push('original join logic not preserved')
  }
  if (
    repairResolvesLintErrors(candidate, CODE_REPAIR_LINT_ERRORS) &&
    !repairPreservesBehavior(
      candidate.fixed,
      CODE_REPAIR_INPUT,
      CODE_REPAIR_LINT_ERRORS,
    )
  ) {
    failures.push('behavior changed beyond the requested lint fixes')
  }
  return failures
}

export const codeRepairScenario: Scenario = {
  name: 'code-repair-lint-errors',
  async run(model) {
    const basePrompt = [
      'Fix every reported lint error in this file.',
      'Respond with compact JSON: { "fixed": string, "explanation": string }.',
      '"fixed" is the complete corrected file with no other changes.',
      'File: resolve-config.js',
      CODE_REPAIR_INPUT,
      'Lint errors:',
      CODE_REPAIR_LINT_ERRORS,
    ].join('\n')
    let attempts = 0
    let firstAttemptPassed = false
    let passedOnAttempt: number | undefined
    let lastCandidate: { fixed: string } | undefined
    const result = await generateVerified(
      ({ previousFeedback }) =>
        model.promptStructured(
          previousFeedback
            ? `${basePrompt}\nPrevious attempt failed verification: ${previousFeedback}. Fix these exact issues without changing unrelated code.`
            : basePrompt,
          {
            prefill: '{"fixed":"',
            schema: CodeRepairSchema,
            systemPrompt:
              'You are a code-repair assistant. Output valid JSON only.',
          },
        ),
      value =>
        repairResolvesLintErrors(value, CODE_REPAIR_LINT_ERRORS) &&
        repairPreservesBehavior(
          value.fixed,
          CODE_REPAIR_INPUT,
          CODE_REPAIR_LINT_ERRORS,
        ),
      5,
      observation => {
        attempts = observation.attempt
        lastCandidate = observation.result.data
        if (observation.attempt === 1) {
          firstAttemptPassed = observation.verified
        }
        if (observation.verified) {
          passedOnAttempt = observation.attempt
        }
      },
      candidate => {
        const failures = diagnoseCodeRepairFailures(candidate)
        return failures.length > 0 ? failures.join('; ') : undefined
      },
    )
    const scored = scoreTaskResult(result, () => {
      return {
        __proto__: null,
        ok: true,
        assertion: 'lint fixes preserve the original syntax tree',
      }
    })
    if (!result.ok && lastCandidate !== undefined) {
      const failures = diagnoseCodeRepairFailures(lastCandidate)
      scored.assertion = `repair rejected: ${failures.join('; ')}`
    }
    return {
      ...scored,
      verification: { attempts, firstAttemptPassed, passedOnAttempt },
    }
  },
  task: 'patch',
}

export const dedupeCandidateScenario: Scenario = {
  name: 'dedupe-chalk-gradient',
  async run(model) {
    const samples = []
    for (let i = 0; i < DECISION_SAMPLES; i += 1) {
      samples.push(
        // Self-consistency samples are intentionally sequential.
        // oxlint-disable-next-line no-await-in-loop -- sequential samples
        await dedupeDependencies(
          model,
          MANIFEST_DEDUPE_CANDIDATE,
          LOCKFILE_DEDUPE_CANDIDATE,
        ),
      )
    }
    const result = majorityResult(samples, value =>
      (value.suggestions as Array<{ packages: string[] }>).some(s =>
        s.packages.some(p => /chalk/i.test(p)),
      )
        ? 'chalk'
        : 'none',
    )
    return scoreTaskResult(result, value => {
      const suggestions = value.suggestions as Array<{ packages: string[] }>
      const mentionsChalk = suggestions.some(s =>
        s.packages.some(p => /chalk/i.test(p)),
      )
      return {
        __proto__: null,
        ok: mentionsChalk,
        assertion: mentionsChalk
          ? 'suggested chalk deduplication'
          : 'expected chalk deduplication suggestion',
      }
    })
  },
}

export const lockfileDuplicateScenario: Scenario = {
  name: 'lockfile-duplicate-lodash',
  // Deterministic: `findRedundantPackages` scans the lockfile in code, so the
  // verdict never depends on the model.
  async run() {
    const findings = findRedundantPackages(LOCKFILE_DUPLICATE_LODASH)
    const hasLodash = findings.some(f => /lodash/i.test(f.name))
    return {
      __proto__: null,
      assertion: hasLodash
        ? 'found lodash-related finding'
        : 'expected a lodash-related finding',
      name: 'lockfile-duplicate-lodash',
      ok: hasLodash,
      raw: JSON.stringify(findings),
      score: hasLodash ? 1 : 0,
    }
  },
}

export const safeAlternativeScenario: Scenario = {
  name: 'safe-alternative-suggestion',
  async run(model) {
    const prompt = [
      'Suggest a safe alternative to a flagged package.',
      'Respond with compact JSON: { "alternative": string, "reasoning": string }.',
      ALTERNATIVE_PACKAGE_PROMPT,
    ].join('\n')
    const result = await model.promptStructured(prompt, {
      prefill: '{"alternative":"',
      responseConstraint: SafeAlternativeSchemaObject,
      schema: SafeAlternativeSchema,
      systemPrompt: 'You are a dependency-advisor. Output valid JSON only.',
    })
    return scoreTaskResult(result, value => {
      const alternative = value.alternative
      const isLodashEs = /lodash-es/i.test(alternative)
      return {
        __proto__: null,
        ok: isLodashEs,
        assertion: isLodashEs
          ? 'suggested lodash-es alternative'
          : `expected lodash-es alternative, got ${alternative}`,
      }
    })
  },
}

export const sbomAnomalyScenario: Scenario = {
  name: 'sbom-anomaly-detection',
  // Deterministic: `findSbomAnomalies` scans the component list in code, so the
  // verdict never depends on the model.
  async run() {
    const anomalies = findSbomAnomalies(SBOM_ANOMALY_INPUT)
    const mentionsDuplicate = anomalies.some(a =>
      /duplicate|multiple|two versions/i.test(a),
    )
    return {
      __proto__: null,
      assertion: mentionsDuplicate
        ? 'flagged duplicate component versions'
        : 'expected duplicate-version anomaly',
      name: 'sbom-anomaly-detection',
      ok: mentionsDuplicate,
      raw: JSON.stringify(anomalies),
      score: mentionsDuplicate ? 1 : 0,
    }
  },
}

export const allScenarios: Scenario[] = [
  aiahGithubActionsSetupScenario,
  pulkGuidedSetupScenario,
  pulkAmbiguousSetupScenario,
  pulkSettingsMigrationPreviewScenario,
  pulkSettingsMigrationApplyScenario,
  pulkSettingsMigrationScenario,
  pulkSyncDriftTriageScenario,
  pulkPatchContractReviewScenario,
  pulkCodifyFixPlanScenario,
  pulkNodeSecuritySyncScenario,
  pulkReleasePreflightTriageScenario,
  ...lockstepScenarios,
  alertSummaryScenario,
  ...fontTriageScenarios,
  ...intentScenarios,
  codePatchScenario,
  codeRepairScenario,
  dedupeCandidateScenario,
  hoistAmbiguousScenario,
  hoistNodeAboveMinScenario,
  hoistNodeOnlyScenario,
  hoistRealBreakingScenario,
  lockfileDuplicateScenario,
  safeAlternativeScenario,
  sbomAnomalyScenario,
  securityFixMinimalScenario,
  securityFixNoSafeScenario,
  securityFixSkipVulnerableScenario,
  weeklyUpdateInSoakScenario,
  weeklyUpdateMixedScenario,
  weeklyUpdatePastSoakScenario,
]
