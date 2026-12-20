/**
 * @file Weekly dependency-update plan task. The model EXTRACTS each outdated
 *   dependency into a structured candidate (name, from, to,
 *   days-since-published); deterministic code (`decideWeeklyUpdate`) applies
 *   the soak gate and flags major crossings. Keeping the day-count and major
 *   comparisons in code makes the on-device plan reliable.
 */

import { validate as validateWeeklyUpdateExtraction } from '../schemas/generated/weekly-update-extraction.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'

import { majorityResult } from '../best-of-n.mts'
import {
  createWeeklyUpdatePrompt,
  WEEKLY_UPDATE_FEW_SHOT,
  WEEKLY_UPDATE_PREFILL,
  WEEKLY_UPDATE_SYNONYM_MAP,
  WEEKLY_UPDATE_SYSTEM_PROMPT,
} from '../prompts/weekly-update.mts'
import type {
  WeeklyUpdateCandidate,
  WeeklyUpdateEntry,
  WeeklyUpdateExtraction,
  WeeklyUpdateInput,
  WeeklyUpdatePlan,
} from '../prompts/weekly-update.mts'
import { parseSemverParts } from '../semver.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type {
  WeeklyUpdateCandidate,
  WeeklyUpdateExtraction,
  WeeklyUpdateInput,
  WeeklyUpdatePlan,
}

export const WeeklyUpdateExtractionSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['candidates'],
  properties: {
    candidates: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['daysSincePublished', 'from', 'name', 'to'],
        properties: {
          daysSincePublished: { type: 'number' },
          from: { type: 'string' },
          name: { type: 'string' },
          to: { type: 'string' },
        },
      },
    },
  },
} as const

const rawWeeklyUpdateExtractionSchema =
  createCompiledSchemaLike<WeeklyUpdateExtraction>(
    'WeeklyUpdateExtraction',
    validateWeeklyUpdateExtraction,
  )

const WeeklyUpdateExtractionSchemaLike = {
  parse(value: unknown): WeeklyUpdateExtraction {
    const parsed = rawWeeklyUpdateExtractionSchema.parse(value)
    return {
      candidates: parsed.candidates.map(candidate => ({
        __proto__: null,
        daysSincePublished: candidate.daysSincePublished,
        from: candidate.from,
        name: candidate.name,
        to: candidate.to,
      })),
    }
  },
}

/**
 * Apply the soak gate to the extracted candidates. Pure: the model never
 * compares the day count to the window or the majors to each other. Keeps a
 * candidate only when it has soaked at least `soakWindowDays`; a kept bump
 * whose target major exceeds its source major is called out in the reason.
 * Existing local patches are reported separately so callers review them
 * against the target package before carrying them forward.
 */
export function decideWeeklyUpdate(
  candidates: WeeklyUpdateCandidate[],
  soakWindowDays: number,
  patchedDependencies: readonly string[] = [],
): WeeklyUpdatePlan {
  const updates: WeeklyUpdateEntry[] = []
  const patched = new Set(patchedDependencies)
  for (let i = 0, { length } = candidates; i < length; i += 1) {
    const candidate = candidates[i]!
    if (candidate.daysSincePublished < soakWindowDays) {
      continue
    }
    const fromMajor = parseSemverParts(candidate.from).major
    const toMajor = parseSemverParts(candidate.to).major
    const soakNote = `latest ${candidate.to} has soaked ${candidate.daysSincePublished} days, past the ${soakWindowDays}-day window`
    const reason =
      toMajor > fromMajor
        ? `${soakNote}; crosses a major version from ${fromMajor} to ${toMajor}.`
        : `${soakNote}.`
    updates.push({
      from: candidate.from,
      name: candidate.name,
      ...(patched.has(candidate.name)
        ? {
            patchReview:
              `Existing pnpm patch: verify it against ${candidate.to}; ` +
              'regenerate it if still needed, or remove it if ' +
              'the documented compatibility contract is satisfied without it.',
          }
        : {}),
      reason,
      to: candidate.to,
    })
  }
  return { updates }
}

export interface WeeklyUpdatePlanOptions {
  samples?: number | undefined
}

export async function planWeeklyUpdate(
  model: AiahModel,
  input: WeeklyUpdateInput,
  options?: WeeklyUpdatePlanOptions | undefined,
): Promise<TaskResult<WeeklyUpdatePlan>> {
  const opts = { __proto__: null, ...options } as typeof options
  async function runOnce(): Promise<TaskResult<WeeklyUpdatePlan>> {
    const extraction = await model.promptStructured<WeeklyUpdateExtraction>(
      createWeeklyUpdatePrompt(input),
      {
        initialPrompts: [
          { content: WEEKLY_UPDATE_SYSTEM_PROMPT, role: 'system' },
          ...WEEKLY_UPDATE_FEW_SHOT,
        ],
        prefill: WEEKLY_UPDATE_PREFILL,
        responseConstraint: WeeklyUpdateExtractionSchema,
        schema: WeeklyUpdateExtractionSchemaLike,
        synonymMap: WEEKLY_UPDATE_SYNONYM_MAP,
      },
    )
    if (!extraction.ok || extraction.data === undefined) {
      return { error: extraction.error, ok: false, raw: extraction.raw }
    }
    return {
      data: decideWeeklyUpdate(
        extraction.data.candidates,
        input.soakWindowDays,
        input.patchedDependencies,
      ),
      ok: true,
      raw: extraction.raw,
    }
  }
  const samples = opts?.samples ?? 1
  if (samples <= 1) {
    return runOnce()
  }
  const results: Array<TaskResult<WeeklyUpdatePlan>> = []
  for (let i = 0; i < samples; i += 1) {
    results.push(await runOnce())
  }
  return majorityResult(results, data =>
    data.updates
      .map(u => u.name)
      .toSorted()
      .join(','),
  )
}
