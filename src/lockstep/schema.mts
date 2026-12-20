/**
 * @file Lockstep JSON Schemas and TypeScript contract types.
 */

export interface LockstepRow {
  id: string
  kind:
    | 'file-fork'
    | 'version-pin'
    | 'feature-parity'
    | 'spec-conformance'
    | 'lang-parity'
  materialization: 'full' | 'sparse'
  upstream: string
  baseSha: string
  targetSha: string
  localAreas: string[]
  testAreas: string[]
  deviations: string[]
  sparseCone: string[]
}

export interface LockstepEvidence {
  id: string
  side: 'upstream' | 'local' | 'test'
  path: string
  sha: string
  startLine: number
  text: string
}

export interface LockstepInput {
  version: 1
  row: LockstepRow
  evidence: LockstepEvidence[]
  truncated: boolean
}

export interface LockstepFact {
  description: string
  evidenceId: string
  startLine: number
  endLine: number
}

export interface LockstepPatch {
  path: string
  patch: string
}

export interface LockstepAnalysis {
  verdict: 'port' | 'no-change' | 'abstain'
  facts: LockstepFact[]
  patches: LockstepPatch[]
  questions: string[]
}

export interface LockstepChange {
  path: string
  evidenceId: string
  startLine: number
  endLine: number
  operation: 'replace' | 'append'
  text: string
}

export interface LockstepProposal {
  verdict: 'port' | 'no-change' | 'abstain'
  facts: LockstepFact[]
  changes: LockstepChange[]
  questions: string[]
}

const pathSchema = { type: 'string', minLength: 1, maxLength: 512 } as const
const shaSchema = {
  type: 'string',
  pattern: '^(?:[a-f0-9]{40}|[a-f0-9]{64})$',
} as const
const lineSchema = { type: 'integer', minimum: 1, maximum: 10_000_000 } as const
const areasSchema = {
  type: 'array',
  minItems: 1,
  maxItems: 16,
  uniqueItems: true,
  items: pathSchema,
} as const
const factsSchema = {
  type: 'array',
  maxItems: 32,
  items: {
    type: 'object',
    additionalProperties: false,
    required: ['description', 'evidenceId', 'startLine', 'endLine'],
    properties: {
      description: { type: 'string', minLength: 1, maxLength: 2000 },
      evidenceId: { type: 'string', minLength: 1, maxLength: 128 },
      startLine: lineSchema,
      endLine: lineSchema,
    },
  },
} as const
const questionsSchema = {
  type: 'array',
  maxItems: 16,
  items: { type: 'string', minLength: 1, maxLength: 2000 },
} as const

export const LockstepInputSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['version', 'row', 'evidence', 'truncated'],
  properties: {
    version: { const: 1 },
    row: {
      type: 'object',
      additionalProperties: false,
      required: [
        'id',
        'kind',
        'materialization',
        'upstream',
        'baseSha',
        'targetSha',
        'localAreas',
        'testAreas',
        'deviations',
        'sparseCone',
      ],
      properties: {
        id: { type: 'string', minLength: 1, maxLength: 128 },
        kind: {
          enum: [
            'file-fork',
            'version-pin',
            'feature-parity',
            'spec-conformance',
            'lang-parity',
          ],
        },
        materialization: { enum: ['full', 'sparse'] },
        upstream: { type: 'string', minLength: 1, maxLength: 128 },
        baseSha: shaSchema,
        targetSha: shaSchema,
        localAreas: areasSchema,
        testAreas: areasSchema,
        deviations: {
          type: 'array',
          maxItems: 32,
          items: { type: 'string', minLength: 1, maxLength: 2000 },
        },
        sparseCone: {
          type: 'array',
          maxItems: 32,
          uniqueItems: true,
          items: pathSchema,
        },
      },
    },
    evidence: {
      type: 'array',
      maxItems: 48,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['id', 'side', 'path', 'sha', 'startLine', 'text'],
        properties: {
          id: { type: 'string', minLength: 1, maxLength: 128 },
          side: { enum: ['upstream', 'local', 'test'] },
          path: pathSchema,
          sha: shaSchema,
          startLine: lineSchema,
          text: { type: 'string', minLength: 1, maxLength: 12_000 },
        },
      },
    },
    truncated: { type: 'boolean' },
  },
} as const

export const LockstepAnalysisSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['verdict', 'facts', 'patches', 'questions'],
  properties: {
    verdict: { enum: ['port', 'no-change', 'abstain'] },
    facts: factsSchema,
    patches: {
      type: 'array',
      maxItems: 16,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['path', 'patch'],
        properties: {
          path: pathSchema,
          patch: { type: 'string', minLength: 1, maxLength: 32_768 },
        },
      },
    },
    questions: questionsSchema,
  },
} as const

export const LockstepProposalSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['verdict', 'facts', 'changes', 'questions'],
  properties: {
    verdict: { enum: ['port', 'no-change', 'abstain'] },
    facts: factsSchema,
    changes: {
      type: 'array',
      maxItems: 16,
      items: {
        type: 'object',
        additionalProperties: false,
        required: [
          'path',
          'evidenceId',
          'startLine',
          'endLine',
          'operation',
          'text',
        ],
        properties: {
          path: pathSchema,
          evidenceId: { type: 'string', minLength: 1, maxLength: 128 },
          startLine: lineSchema,
          endLine: lineSchema,
          operation: { enum: ['replace', 'append'] },
          text: { type: 'string', minLength: 1, maxLength: 32_768 },
        },
      },
    },
    questions: questionsSchema,
  },
} as const
