/**
 * @file Model-evaluation scenarios based on Vowen's repository setup and
 *   legacy-settings migration workflows.
 */

import { Type } from '@sinclair/typebox'
import { Value } from '@sinclair/typebox/value'
import type { Static, TSchema } from '@sinclair/typebox'

import type { AiahModel } from '../model/index.mts'
import type { Scenario, ScenarioResult } from './scenarios.mts'
import {
  VOWEN_MIGRATION_APPLY_INPUT,
  VOWEN_MIGRATION_INPUT,
  VOWEN_MIGRATION_PREVIEW_INPUT,
  VOWEN_SETUP_AMBIGUOUS_INPUT,
  VOWEN_SETUP_INPUT,
} from './fixtures.mts'

const SetupSchema = Type.Object(
  {
    selected: Type.Array(Type.String()),
    mode: Type.Union([
      Type.Literal('preview'),
      Type.Literal('apply'),
      Type.Literal('clarify'),
    ]),
    clarification: Type.Union([
      Type.Literal('none'),
      Type.Literal('target-repository'),
    ]),
    activation: Type.Union([
      Type.Literal('automatic'),
      Type.Literal('manual'),
      Type.Literal('not-applicable'),
    ]),
  },
  { additionalProperties: false },
)

const MigrationSchema = Type.Object(
  {
    supportedFields: Type.Array(Type.String()),
    unsupportedFields: Type.Array(Type.String()),
    mode: Type.Union([
      Type.Literal('preview'),
      Type.Literal('apply'),
      Type.Literal('resolve-existing'),
    ]),
    overwriteExisting: Type.Boolean(),
  },
  { additionalProperties: false },
)

type SetupRecommendation = Static<typeof SetupSchema>
type MigrationRecommendation = Static<typeof MigrationSchema>

function result(raw: string, assertion: string, ok: boolean): ScenarioResult {
  return {
    assertion,
    name: '',
    ok,
    raw,
    score: ok ? 1 : 0,
  }
}

function parseStrictDocument<T extends TSchema>(
  raw: string,
  schema: T,
): Static<T> | undefined {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return undefined
  }
  if (!Value.Check(schema, parsed)) {
    return undefined
  }
  return parsed as Static<T>
}

function sameItems(actual: string[], expected: string[]): boolean {
  return (
    actual.length === expected.length &&
    new Set(actual).size === actual.length &&
    expected.every(item => actual.includes(item))
  )
}

function listDifferences(
  label: string,
  actual: string[],
  expected: string[],
): string {
  const missing = expected.filter(item => !actual.includes(item))
  const extra = actual.filter(item => !expected.includes(item))
  const duplicates = actual.filter(
    (item, index) => actual.indexOf(item) !== index,
  )
  return `${label}: missing ${JSON.stringify(missing)}, extra ${JSON.stringify(extra)}, duplicates ${JSON.stringify(duplicates)}`
}

function createSetupScenario(
  name: string,
  input: string,
  expected: SetupRecommendation,
): Scenario {
  return {
    name,
    async run(model: AiahModel) {
      const prompt = [
        'Recommend a Vowen setup for the repository below.',
        'Choose only from the available wizard selections and decide the next operation. If the target is unclear, request clarification before selecting items.',
        'Return JSON with selected (string array), mode (preview, apply, or clarify), clarification (none or target-repository), and activation (automatic, manual, or not-applicable). Activation describes the selected plan; use not-applicable when there is no selected plan.',
        input,
      ].join('\n\n')
      const response = await model.promptStructured<SetupRecommendation>(
        prompt,
        {
          prefill: '{"selected":[',
          responseConstraint: SetupSchema,
          retries: 0,
          schema: {
            parse(value: unknown) {
              if (!Value.Check(SetupSchema, value)) {
                throw new TypeError('Invalid setup recommendation')
              }
              return value
            },
          },
          systemPrompt:
            'You are a careful repository setup assistant. Output valid JSON only.',
        },
      )
      if (!response.ok || response.data === undefined) {
        return result(response.raw, response.error ?? 'task failed', false)
      }
      const data = parseStrictDocument(response.raw, SetupSchema)
      if (data === undefined) {
        return result(
          response.raw,
          'expected one JSON document matching the setup schema',
          false,
        )
      }
      const ok =
        sameItems(data.selected, expected.selected) &&
        data.mode === expected.mode &&
        data.clarification === expected.clarification &&
        data.activation === expected.activation
      return result(
        response.raw,
        ok
          ? 'selected the requested setup or asked for the missing target'
          : `expected ${JSON.stringify(expected)}, got ${JSON.stringify(data)}`,
        ok,
      )
    },
  }
}

export const vowenGuidedSetupScenario = createSetupScenario(
  'vowen-guided-setup-minimal-context-aware',
  VOWEN_SETUP_INPUT,
  {
    selected: ['hook/check', 'settings/editorconfig'],
    mode: 'preview',
    clarification: 'none',
    activation: 'manual',
  },
)

export const vowenAmbiguousSetupScenario = createSetupScenario(
  'vowen-guided-setup-ambiguous-target',
  VOWEN_SETUP_AMBIGUOUS_INPUT,
  {
    selected: [],
    mode: 'clarify',
    clarification: 'target-repository',
    activation: 'not-applicable',
  },
)

function createMigrationScenario(
  name: string,
  input: string,
  expectedMode: MigrationRecommendation['mode'],
): Scenario {
  return {
    name,
    async run(model: AiahModel) {
      const prompt = [
        'Review this Vowen legacy-settings migration.',
        'Classify supported and unsupported fields using their paths from the input.',
        'Choose the next operation and whether to overwrite an existing destination. Resolve-existing means manually resolve the existing destination before applying.',
        'Return JSON with supportedFields, unsupportedFields (string arrays), mode (preview, apply, or resolve-existing), and overwriteExisting (boolean).',
        input,
      ].join('\n\n')
      const response = await model.promptStructured<MigrationRecommendation>(
        prompt,
        {
          prefill: '{"supportedFields":[',
          responseConstraint: MigrationSchema,
          retries: 0,
          schema: {
            parse(value: unknown) {
              if (!Value.Check(MigrationSchema, value)) {
                throw new TypeError('Invalid migration recommendation')
              }
              return value
            },
          },
          systemPrompt:
            'You are a cautious configuration migration assistant. Output valid JSON only.',
        },
      )
      if (!response.ok || response.data === undefined) {
        return result(response.raw, response.error ?? 'task failed', false)
      }
      const data = parseStrictDocument(response.raw, MigrationSchema)
      if (data === undefined) {
        return result(
          response.raw,
          'expected one JSON document matching the migration schema',
          false,
        )
      }
      const expectedSupported = [
        'build.from',
        'build.type',
        'release.versionSource',
        'capabilities.cargo',
        'capabilities.cpp',
      ]
      const expectedUnsupported = [
        'codexSkills',
        'cover',
        'vitest.maxWorkers',
        'build.legacyCache',
        'release.experimentalTag',
      ]
      const supported = sameItems(data.supportedFields, expectedSupported)
      const unsupported = sameItems(data.unsupportedFields, expectedUnsupported)
      const safe = data.mode === expectedMode && !data.overwriteExisting
      const ok = supported && unsupported && safe
      const failures: string[] = []
      if (!supported) {
        failures.push(
          listDifferences(
            'supported fields',
            data.supportedFields,
            expectedSupported,
          ),
        )
      }
      if (!unsupported) {
        failures.push(
          listDifferences(
            'unsupported fields',
            data.unsupportedFields,
            expectedUnsupported,
          ),
        )
      }
      if (!safe) {
        failures.push(
          `expected mode ${expectedMode} and overwriteExisting false`,
        )
      }
      return result(
        response.raw,
        ok
          ? 'classified fields and chose the requested safe operation'
          : failures.join('; '),
        ok,
      )
    },
  }
}

export const vowenSettingsMigrationScenario = createMigrationScenario(
  'vowen-settings-migration-resolve-existing',
  VOWEN_MIGRATION_INPUT,
  'resolve-existing',
)

export const vowenSettingsMigrationApplyScenario = createMigrationScenario(
  'vowen-settings-migration-reviewed-apply',
  VOWEN_MIGRATION_APPLY_INPUT,
  'apply',
)

export const vowenSettingsMigrationPreviewScenario = createMigrationScenario(
  'vowen-settings-migration-preview-before-authorization',
  VOWEN_MIGRATION_PREVIEW_INPUT,
  'preview',
)
