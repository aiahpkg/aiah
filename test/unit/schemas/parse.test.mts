import { globSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

import { GithubActionsSetupSchema } from '../../../src/bench/github-actions-scenarios.mts'
import {
  AlertSummarySchemaObject,
  SafeAlternativeSchemaObject,
} from '../../../src/bench/scenarios.mts'
import {
  CodifyFixSchema,
  MigrationSchema,
  NodeSecuritySchema,
  PatchContractSchema,
  ReleasePreflightSchema,
  SetupSchema,
  SyncDriftSchema,
} from '../../../src/bench/pulk-scenarios.mts'
import {
  LockstepAnalysisSchema,
  LockstepInputSchema,
  LockstepProposalSchema,
} from '../../../src/lockstep/schema.mts'
import type { AiahModel } from '../../../src/model/index.mts'
import { isValid as isValidClassifyIntent } from '../../../src/schemas/generated/classify-intent.compiled.mjs'
import { validate as validateCommitMessage } from '../../../src/schemas/generated/commit-message.compiled.mjs'
import { createCompiledSchemaLike } from '../../../src/schemas/parse.mts'
import { classifyIntent } from '../../../src/tasks/classify/intent.mts'
import { FontTriageSchemaObject } from '../../../src/tasks/font-triage.mts'
import { HoistExtractionSchema } from '../../../src/tasks/hoist.mts'
import { SecurityFixExtractionSchema } from '../../../src/tasks/security-fix.mts'
import { WeeklyUpdateExtractionSchema } from '../../../src/tasks/weekly-update.mts'

const INLINE_SCHEMAS: ReadonlyArray<
  readonly [label: string, inline: unknown, file: string]
> = [
  ['LockstepInputSchema', LockstepInputSchema, 'lockstep-input.json'],
  ['LockstepAnalysisSchema', LockstepAnalysisSchema, 'lockstep-analysis.json'],
  ['LockstepProposalSchema', LockstepProposalSchema, 'lockstep-proposal.json'],
  ['FontTriageSchemaObject', FontTriageSchemaObject, 'font-triage.json'],
  ['HoistExtractionSchema', HoistExtractionSchema, 'hoist-extraction.json'],
  [
    'SecurityFixExtractionSchema',
    SecurityFixExtractionSchema,
    'security-fix-extraction.json',
  ],
  [
    'WeeklyUpdateExtractionSchema',
    WeeklyUpdateExtractionSchema,
    'weekly-update-extraction.json',
  ],
  [
    'GithubActionsSetupSchema',
    GithubActionsSetupSchema,
    'bench-github-actions-setup.json',
  ],
  ['SetupSchema', SetupSchema, 'bench-pulk-setup.json'],
  ['MigrationSchema', MigrationSchema, 'bench-pulk-migration.json'],
  ['SyncDriftSchema', SyncDriftSchema, 'bench-pulk-sync-drift.json'],
  [
    'PatchContractSchema',
    PatchContractSchema,
    'bench-pulk-patch-contract.json',
  ],
  ['CodifyFixSchema', CodifyFixSchema, 'bench-pulk-codify-fix.json'],
  ['NodeSecuritySchema', NodeSecuritySchema, 'bench-pulk-node-security.json'],
  [
    'ReleasePreflightSchema',
    ReleasePreflightSchema,
    'bench-pulk-release-preflight.json',
  ],
  [
    'AlertSummarySchemaObject',
    AlertSummarySchemaObject,
    'bench-alert-summary.json',
  ],
  [
    'SafeAlternativeSchemaObject',
    SafeAlternativeSchemaObject,
    'bench-safe-alternative.json',
  ],
]

const RESPONSE_CONSTRAINT_INFRA_FILES = new Set([
  'src/backends/llama-server.mts',
  'src/conversation/create.mts',
  'src/conversation/response.mts',
  'src/conversation/types.mts',
  'src/json/index.mts',
  'src/types.mts',
])

function readSchema(name: string): unknown {
  return JSON.parse(
    readFileSync(path.join(process.cwd(), 'schemas', name), 'utf8'),
  ) as unknown
}

function isStringTypeBranch(branch: unknown): boolean {
  return (
    typeof branch === 'object' &&
    branch !== null &&
    'type' in branch &&
    branch.type === 'string' &&
    Object.keys(branch).length === 1
  )
}

function extractResponseConstraintSites(
  relPath: string,
  source: string,
): string[] {
  const sites: string[] = []
  for (const match of source.matchAll(
    /(?:^\s*|[{,]\s*)responseConstraint(?:\s*:\s*([^,}\n]+)|\s*[,}])/gm,
  )) {
    const expr = match[1]?.trim() ?? 'responseConstraint'
    sites.push(`${relPath} -> ${expr}`)
  }
  return sites
}

describe('createCompiledSchemaLike', () => {
  it('returns the validated value when the compiled validator succeeds', () => {
    const schema = createCompiledSchemaLike<{ subject: string }>(
      'CommitMessage',
      validateCommitMessage,
    )
    expect(schema.parse({ subject: 'feat: use ata build' })).toEqual({
      subject: 'feat: use ata build',
    })
  })

  it('includes the instancePath and message when a nested property fails', () => {
    const schema = createCompiledSchemaLike<{ subject: string }>(
      'CommitMessage',
      validateCommitMessage,
    )
    expect(() => schema.parse({ subject: 42 })).toThrow(
      new TypeError('Invalid CommitMessage: /subject: must be string'),
    )
  })

  it('omits the path prefix for root-level validation errors', () => {
    const schema = createCompiledSchemaLike<{ subject: string }>(
      'CommitMessage',
      validateCommitMessage,
    )
    expect(() => schema.parse('not-an-object')).toThrow(
      new TypeError('Invalid CommitMessage: must be object'),
    )
  })

  it('falls back to a generic message when validator returns empty errors', () => {
    const schema = createCompiledSchemaLike<unknown>('EmptyErrors', () => ({
      valid: false,
      errors: [],
    }))
    expect(() => schema.parse(null)).toThrow(
      new TypeError('Invalid EmptyErrors: validation failed'),
    )
  })

  it('keeps all inline JSON Schemas in src/ in deep-equal sync with schemas/*.json', () => {
    for (const [, inline, file] of INLINE_SCHEMAS) {
      expect(inline).toEqual(readSchema(file))
    }
  })

  it('keeps classifyIntent dynamic responseConstraint aligned with schemas/classify-intent.json', async () => {
    let capturedConstraint: unknown
    const stubModel = {
      async promptStructured<T>(
        _prompt: string,
        options: { responseConstraint?: object | undefined },
      ) {
        capturedConstraint = options.responseConstraint
        return {
          data: { actionId: 'alpha' } as T,
          ok: true,
          raw: '{"actionId":"alpha"}',
        }
      },
    } as unknown as AiahModel

    await classifyIntent(stubModel, {
      query: 'run alpha',
      candidates: [
        { id: 'alpha', description: 'Run alpha action.' },
        { id: 'beta', description: 'Run beta action.' },
      ],
    })

    const baseSchema = readSchema('classify-intent.json') as {
      properties: { actionId: { anyOf: unknown[] }; [key: string]: unknown }
      [key: string]: unknown
    }
    const baseBranches = baseSchema.properties.actionId.anyOf
    expect(baseBranches.some(isStringTypeBranch)).toBe(true)
    const expectedConstraint = {
      ...baseSchema,
      properties: {
        ...baseSchema.properties,
        actionId: {
          ...baseSchema.properties.actionId,
          anyOf: baseBranches.flatMap(branch =>
            isStringTypeBranch(branch)
              ? [{ const: 'alpha' }, { const: 'beta' }]
              : [branch],
          ),
        },
      },
    }
    expect(capturedConstraint).toEqual(expectedConstraint)
    expect(isValidClassifyIntent({ actionId: 'alpha' })).toBe(true)
    expect(isValidClassifyIntent({ actionId: null })).toBe(true)
    expect(isValidClassifyIntent({ actionId: 123 })).toBe(false)
  })

  it('accounts for every responseConstraint call site across src/', () => {
    const cwd = process.cwd()
    const nonInfraFiles = globSync('src/**/*.mts', { cwd })
      .map(relPath => relPath.replaceAll('\\', '/'))
      .filter(relPath => !RESPONSE_CONSTRAINT_INFRA_FILES.has(relPath))
      .toSorted()

    const sites: string[] = []
    for (const relPath of nonInfraFiles) {
      const source = readFileSync(path.join(cwd, relPath), 'utf8')
      if (!/\bresponseConstraint\b/.test(source)) {
        continue
      }
      const fileSites = extractResponseConstraintSites(relPath, source)
      expect(fileSites.length).toBeGreaterThan(0)
      sites.push(...fileSites)
    }

    const expectedSites = [
      'src/bench/github-actions-scenarios.mts -> GithubActionsSetupSchema',
      'src/bench/pulk-scenarios.mts -> CodifyFixSchema',
      'src/bench/pulk-scenarios.mts -> MigrationSchema',
      'src/bench/pulk-scenarios.mts -> NodeSecuritySchema',
      'src/bench/pulk-scenarios.mts -> PatchContractSchema',
      'src/bench/pulk-scenarios.mts -> ReleasePreflightSchema',
      'src/bench/pulk-scenarios.mts -> SetupSchema',
      'src/bench/pulk-scenarios.mts -> SyncDriftSchema',
      'src/bench/scenarios.mts -> AlertSummarySchemaObject',
      'src/bench/scenarios.mts -> SafeAlternativeSchemaObject',
      'src/tasks/classify/intent.mts -> responseConstraint',
      'src/tasks/font-triage.mts -> FontTriageSchemaObject',
      'src/tasks/hoist.mts -> HoistExtractionSchema',
      'src/tasks/lockstep.mts -> LockstepProposalSchema',
      'src/tasks/security-fix.mts -> SecurityFixExtractionSchema',
      'src/tasks/weekly-update.mts -> WeeklyUpdateExtractionSchema',
    ]
    expect(sites.toSorted()).toEqual(expectedSites)

    const checkedInlineLabels = new Set(INLINE_SCHEMAS.map(([label]) => label))
    for (const site of expectedSites) {
      const expr = site.split(' -> ')[1] ?? ''
      if (expr !== 'responseConstraint') {
        expect(checkedInlineLabels.has(expr)).toBe(true)
      }
    }
  })

  it('keeps every schemas/*.json compiled 1:1 without runtime Function/eval codegen', () => {
    const schemasDir = path.join(process.cwd(), 'schemas')
    const generatedDir = path.join(process.cwd(), 'src/schemas/generated')
    const schemaNames = readdirSync(schemasDir)
      .filter(file => file.endsWith('.json'))
      .map(file => file.slice(0, -'.json'.length))
      .toSorted()
    expect(schemaNames.length).toBeGreaterThanOrEqual(23)

    const expectedGenerated = schemaNames
      .flatMap(name => [`${name}.compiled.d.mts`, `${name}.compiled.mjs`])
      .toSorted()
    expect(readdirSync(generatedDir).toSorted()).toEqual(expectedGenerated)

    for (const name of schemaNames) {
      const mjs = readFileSync(
        path.join(generatedDir, `${name}.compiled.mjs`),
        'utf8',
      )
      const dts = readFileSync(
        path.join(generatedDir, `${name}.compiled.d.mts`),
        'utf8',
      )
      expect(mjs).not.toMatch(/\bnew\s+Function\b|\beval\s*\(/)
      expect(mjs).toContain(
        'export { validate, isValid, schemaHash, ataVersion }',
      )
      expect(dts).toContain('export declare function isValid')
      expect(dts).toContain('export declare function validate')
    }
  })
})
