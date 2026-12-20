/**
 * @file Dependabot security-fix decision task. Data-source-agnostic: when a
 *   machine-readable OSV advisory is supplied (`input.osvAdvisory`) the
 *   affected version set is computed deterministically
 *   (`osvVulnerableVersions`) with no model call at all. Only when no OSV
 *   record is present does the model EXTRACT which versions the advisory text
 *   names as still vulnerable beyond the affected range. Either way
 *   deterministic code (`decideSecurityFix`) picks the safest minimal upgrade
 *   target with a pure semver compare, so the on-device verdict stays
 *   reliable.
 */

import { validate as validateSecurityFixExtraction } from '../schemas/generated/security-fix-extraction.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'

import { majorityResult } from '../best-of-n.mts'
import {
  createSecurityFixPrompt,
  SECURITY_FIX_FEW_SHOT,
  SECURITY_FIX_PREFILL,
  SECURITY_FIX_SYNONYM_MAP,
  SECURITY_FIX_SYSTEM_PROMPT,
} from '../prompts/security-fix.mts'
import type {
  SecurityFixAssessment,
  SecurityFixExtraction,
  SecurityFixInput,
} from '../prompts/security-fix.mts'
import { osvVulnerableVersions } from '../osv.mts'
import { compareSemverVersions, isVersionInAffectedRange } from '../semver.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { SecurityFixAssessment, SecurityFixExtraction, SecurityFixInput }

export const SecurityFixExtractionSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['alsoVulnerable'],
  properties: {
    alsoVulnerable: {
      type: 'array',
      items: { type: 'string' },
    },
  },
} as const

const rawSecurityFixExtractionSchema =
  createCompiledSchemaLike<SecurityFixExtraction>(
    'SecurityFixExtraction',
    validateSecurityFixExtraction,
  )

const SecurityFixExtractionSchemaLike = {
  parse(value: unknown): SecurityFixExtraction {
    const parsed = rawSecurityFixExtractionSchema.parse(value)
    return { alsoVulnerable: parsed.alsoVulnerable }
  },
}

export interface SecurityFixAssessOptions {
  samples?: number | undefined
}

export async function assessSecurityFix(
  model: AiahModel,
  input: SecurityFixInput,
  options?: SecurityFixAssessOptions | undefined,
): Promise<TaskResult<SecurityFixAssessment>> {
  const opts = { __proto__: null, ...options } as typeof options
  if (input.osvAdvisory !== undefined) {
    const alsoVulnerable = osvVulnerableVersions(
      input.osvAdvisory,
      input.availableVersions,
    )
    return {
      data: decideSecurityFix(input, alsoVulnerable),
      ok: true,
      raw: JSON.stringify({ alsoVulnerable }),
    }
  }
  async function runOnce(): Promise<TaskResult<SecurityFixAssessment>> {
    const extraction = await model.promptStructured<SecurityFixExtraction>(
      createSecurityFixPrompt(input),
      {
        initialPrompts: [
          { content: SECURITY_FIX_SYSTEM_PROMPT, role: 'system' },
          ...SECURITY_FIX_FEW_SHOT,
        ],
        prefill: SECURITY_FIX_PREFILL,
        responseConstraint: SecurityFixExtractionSchema,
        schema: SecurityFixExtractionSchemaLike,
        synonymMap: SECURITY_FIX_SYNONYM_MAP,
      },
    )
    if (!extraction.ok || extraction.data === undefined) {
      return { error: extraction.error, ok: false, raw: extraction.raw }
    }
    return {
      data: decideSecurityFix(input, extraction.data.alsoVulnerable),
      ok: true,
      raw: extraction.raw,
    }
  }
  const samples = opts?.samples ?? 1
  if (samples <= 1) {
    return runOnce()
  }
  const results: Array<TaskResult<SecurityFixAssessment>> = []
  for (let i = 0; i < samples; i += 1) {
    results.push(await runOnce())
  }
  return majorityResult(
    results,
    data => `${data.verdict}|${data.fixedVersion ?? ''}`,
  )
}

/**
 * Pick the safest minimal upgrade target from the input. Pure: the model never
 * does the semver comparison. From `input.availableVersions`, the numerically
 * lowest version that is outside `input.affectedRange` and not named in
 * `alsoVulnerable` becomes the `fixed` target; when none qualifies the verdict
 * is `no-safe-version`.
 */
export function decideSecurityFix(
  input: SecurityFixInput,
  alsoVulnerable: string[],
): SecurityFixAssessment {
  const flagged = new Set(alsoVulnerable)
  const ascending = [...input.availableVersions].toSorted(compareSemverVersions)
  const fixed = ascending.find(
    version =>
      !isVersionInAffectedRange(version, input.affectedRange) &&
      !flagged.has(version),
  )
  if (fixed === undefined) {
    return {
      fixedVersion: undefined,
      reason: `No available version is outside the affected range ${input.affectedRange} and free of advisory-flagged versions, so there is no safe upgrade.`,
      verdict: 'no-safe-version',
    }
  }
  const flaggedNote =
    alsoVulnerable.length > 0
      ? ' and is not among the advisory-flagged versions'
      : ''
  return {
    fixedVersion: fixed,
    reason: `${fixed} is the lowest available version outside the affected range ${input.affectedRange}${flaggedNote}.`,
    verdict: 'fixed',
  }
}
