import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import {
  DEFAULT_CONFIG_RELATIVE_PATH,
  loadBotConfig,
  validateBotConfig,
} from '../../../scripts/bot/config.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))

interface JsonSchemaNode {
  $schema?: string
  $id?: string
  title?: string
  description?: string
  type?: string
  const?: unknown
  enum?: unknown[]
  required?: string[]
  additionalProperties?: boolean | JsonSchemaNode
  properties?: Record<string, JsonSchemaNode>
  propertyNames?: JsonSchemaNode
  not?: JsonSchemaNode
  minProperties?: number
  minItems?: number
  maxItems?: number
  uniqueItems?: boolean
  items?: JsonSchemaNode
  minimum?: number
  maximum?: number
  minLength?: number
  maxLength?: number
  pattern?: string
}

const SUPPORTED_SCHEMA_KEYS = new Set([
  '$schema',
  '$id',
  'title',
  'description',
  'type',
  'const',
  'enum',
  'required',
  'additionalProperties',
  'properties',
  'propertyNames',
  'not',
  'minProperties',
  'minItems',
  'maxItems',
  'uniqueItems',
  'items',
  'minimum',
  'maximum',
  'minLength',
  'maxLength',
  'pattern',
])

function assertSupportedSchemaKeys(schema: JsonSchemaNode, loc = 'root'): void {
  for (const key of Object.keys(schema)) {
    if (!SUPPORTED_SCHEMA_KEYS.has(key)) {
      throw new Error(`Unhandled JSON Schema keyword "${key}" at ${loc}`)
    }
  }
  if (schema.properties) {
    for (const [k, v] of Object.entries(schema.properties)) {
      assertSupportedSchemaKeys(v, `${loc}.properties.${k}`)
    }
  }
  if (
    schema.additionalProperties &&
    typeof schema.additionalProperties === 'object'
  ) {
    assertSupportedSchemaKeys(
      schema.additionalProperties,
      `${loc}.additionalProperties`,
    )
  }
  if (schema.propertyNames) {
    assertSupportedSchemaKeys(schema.propertyNames, `${loc}.propertyNames`)
  }
  if (schema.not) {
    assertSupportedSchemaKeys(schema.not, `${loc}.not`)
  }
  if (schema.items) {
    assertSupportedSchemaKeys(schema.items, `${loc}.items`)
  }
}

const SCHEMA_TYPE_CHECKS: Record<string, (v: unknown) => boolean> = {
  boolean: v => typeof v === 'boolean',
  integer: v => typeof v === 'number' && Number.isInteger(v),
  number: v => typeof v === 'number' && Number.isFinite(v),
  string: v => typeof v === 'string',
  array: v => Array.isArray(v),
  object: v => v !== null && typeof v === 'object' && !Array.isArray(v),
}

function checkSchemaType(
  value: unknown,
  type: string | undefined,
  loc: string,
): string | undefined {
  if (type === undefined) {
    return undefined
  }
  const pred = SCHEMA_TYPE_CHECKS[type]
  return pred !== undefined && !pred(value)
    ? `${loc}: expected ${type}`
    : undefined
}

function validateNumberKeywords(
  value: number,
  schema: JsonSchemaNode,
  loc: string,
): string[] {
  const errors: string[] = []
  if (schema.minimum !== undefined && value < schema.minimum) {
    errors.push(`${loc}: ${value} < minimum ${schema.minimum}`)
  }
  if (schema.maximum !== undefined && value > schema.maximum) {
    errors.push(`${loc}: ${value} > maximum ${schema.maximum}`)
  }
  return errors
}

function validateStringKeywords(
  value: string,
  schema: JsonSchemaNode,
  loc: string,
): string[] {
  const errors: string[] = []
  if (schema.minLength !== undefined && value.length < schema.minLength) {
    errors.push(`${loc}: length ${value.length} < ${schema.minLength}`)
  }
  if (schema.maxLength !== undefined && value.length > schema.maxLength) {
    errors.push(`${loc}: length ${value.length} > ${schema.maxLength}`)
  }
  if (schema.pattern !== undefined && !new RegExp(schema.pattern).test(value)) {
    errors.push(`${loc}: "${value}" failed pattern ${schema.pattern}`)
  }
  return errors
}

function validateArrayKeywords(
  value: readonly unknown[],
  schema: JsonSchemaNode,
  loc: string,
): string[] {
  const errors: string[] = []
  if (schema.minItems !== undefined && value.length < schema.minItems) {
    errors.push(`${loc}: length ${value.length} < minItems ${schema.minItems}`)
  }
  if (schema.maxItems !== undefined && value.length > schema.maxItems) {
    errors.push(`${loc}: length ${value.length} > maxItems ${schema.maxItems}`)
  }
  if (schema.uniqueItems) {
    const seen = new Set(value.map(v => JSON.stringify(v)))
    if (seen.size !== value.length) {
      errors.push(`${loc}: duplicate items`)
    }
  }
  if (schema.items) {
    for (let i = 0; i < value.length; i++) {
      errors.push(
        ...validateAgainstJsonSchema(value[i], schema.items, `${loc}[${i}]`),
      )
    }
  }
  return errors
}

function validateObjectKeywords(
  obj: Record<string, unknown>,
  schema: JsonSchemaNode,
  loc: string,
): string[] {
  const errors: string[] = []
  const keys = Object.keys(obj)
  if (
    schema.minProperties !== undefined &&
    keys.length < schema.minProperties
  ) {
    errors.push(`${loc}: minProperties ${schema.minProperties}`)
  }
  for (const req of schema.required ?? []) {
    if (!(req in obj)) {
      errors.push(`${loc}.${req}: missing required property`)
    }
  }
  for (const [k, v] of Object.entries(obj)) {
    if (schema.propertyNames) {
      errors.push(
        ...validateAgainstJsonSchema(
          k,
          schema.propertyNames,
          `${loc}.<key:${k}>`,
        ),
      )
    }
    if (schema.properties && k in schema.properties) {
      errors.push(
        ...validateAgainstJsonSchema(v, schema.properties[k]!, `${loc}.${k}`),
      )
    } else if (schema.additionalProperties === false) {
      errors.push(`${loc}.${k}: additionalProperties disallowed`)
    } else if (
      schema.additionalProperties &&
      typeof schema.additionalProperties === 'object'
    ) {
      errors.push(
        ...validateAgainstJsonSchema(
          v,
          schema.additionalProperties,
          `${loc}.${k}`,
        ),
      )
    }
  }
  return errors
}

function validateAgainstJsonSchema(
  value: unknown,
  schema: JsonSchemaNode,
  loc = 'root',
): string[] {
  const errors: string[] = []
  if (schema.const !== undefined && value !== schema.const) {
    errors.push(`${loc}: expected const ${JSON.stringify(schema.const)}`)
  }
  if (schema.enum !== undefined && !schema.enum.includes(value)) {
    errors.push(`${loc}: expected one of ${JSON.stringify(schema.enum)}`)
  }
  if (
    schema.not !== undefined &&
    validateAgainstJsonSchema(value, schema.not, loc).length === 0
  ) {
    errors.push(`${loc}: matched forbidden "not" subschema`)
  }
  const typeErr = checkSchemaType(value, schema.type, loc)
  if (typeErr !== undefined) {
    return [...errors, typeErr]
  }
  if (typeof value === 'number') {
    errors.push(...validateNumberKeywords(value, schema, loc))
  } else if (typeof value === 'string') {
    errors.push(...validateStringKeywords(value, schema, loc))
  } else if (Array.isArray(value)) {
    errors.push(...validateArrayKeywords(value, schema, loc))
  } else if (value !== null && typeof value === 'object') {
    errors.push(
      ...validateObjectKeywords(value as Record<string, unknown>, schema, loc),
    )
  }
  return errors
}

function loadSchema(): JsonSchemaNode {
  return JSON.parse(
    readFileSync(path.join(repoRoot, '.config/aiah-bot.schema.json'), 'utf8'),
  ) as JsonSchemaNode
}

function cloneDefaultConfig(): Record<string, unknown> {
  return JSON.parse(
    readFileSync(path.join(repoRoot, DEFAULT_CONFIG_RELATIVE_PATH), 'utf8'),
  ) as Record<string, unknown>
}

describe('aiah-bot config schema', () => {
  it('loads and validates the checked-in .config/aiah-bot.json', () => {
    const config = loadBotConfig(repoRoot)
    expect(config.version).toBe(1)
    expect(config.trigger.command).toBe('/aiah')
    expect(config.trigger.allowAgentPrefix).toBe(true)
    expect(config.runtime.default).toBe('metal')
    expect(config.access.rateLimit.maxRepliesPerHourPerThread).toBe(5)
    expect(config.budgets.toolLimits.maxGrepQueryChars).toBe(256)
    expect(config.budgets.toolLimits.maxToolOutputLines).toBe(50)
    expect(config.budgets.toolLimits.maxToolOutputChars).toBe(16_000)
    expect(config.checks.maxAutoChecks).toBe(3)
    expect(config.checks.maxFollowUpChecks).toBe(1)
    expect(config.checks.maxAutoChangedFiles).toBe(100)
    expect(config.checks.allowed['test']?.allowSingleFile).toBe(true)
    expect(config.checks.allowed['test']?.allowFlags).toEqual([
      '--bail=1',
      '--reporter=verbose',
      '--maxWorkers=1',
      '--maxWorkers=2',
    ])
    expect(config.ciFailure).toEqual({
      enabled: true,
      workflows: ['CI'],
      outputTokens: 1024,
      timeoutMs: 180_000,
      skipDrafts: true,
      maxAnnotations: 10,
    })
  })

  it('validates .config/aiah-bot.json directly against .config/aiah-bot.schema.json with full runtime parity', () => {
    const schema = loadSchema()
    expect(schema.$schema).toBe('https://json-schema.org/draft/2020-12/schema')
    expect(schema.additionalProperties).toBe(false)
    assertSupportedSchemaKeys(schema)

    const checkedIn = cloneDefaultConfig()
    expect(validateAgainstJsonSchema(checkedIn, schema)).toEqual([])

    const mutate = (
      fn: (cfg: Record<string, unknown>) => void,
    ): Record<string, unknown> => {
      const cfg = cloneDefaultConfig()
      fn(cfg)
      return cfg
    }

    const validVariants: Array<[string, Record<string, unknown>]> = [
      [
        'without optional $schema',
        mutate(cfg => {
          delete cfg['$schema']
        }),
      ],
      [
        'without optional ciFailure (uses defaults)',
        mutate(cfg => {
          delete cfg['ciFailure']
        }),
      ],
      [
        'boundary minimums',
        mutate(cfg => {
          const rt = cfg['runtime'] as Record<string, unknown>
          rt['default'] = 'llama-server'
          rt['modelFamily'] = 'gemma4'
          rt['contextTokens'] = 1024
          rt['temperature'] = 0
          rt['topK'] = 1
          rt['batchConcurrency'] = 1
          const budgets = cfg['budgets'] as Record<string, unknown>
          budgets['maxToolSteps'] = 0
          const interactive = cfg['interactive'] as Record<string, unknown>
          interactive['structuredTasks'] = []
          const checks = cfg['checks'] as Record<string, unknown>
          checks['maxFollowUpChecks'] = 0
        }),
      ],
      [
        'boundary maximums',
        mutate(cfg => {
          const rt = cfg['runtime'] as Record<string, unknown>
          rt['modelFamily'] = 'moe'
          rt['contextTokens'] = 131_072
          rt['temperature'] = 1
          rt['topK'] = 100
          rt['batchConcurrency'] = 4
          const checks = cfg['checks'] as Record<string, unknown>
          checks['maxAutoChecks'] = 5
          checks['maxFollowUpChecks'] = 2
          checks['maxAutoChangedFiles'] = 200
          checks['timeoutMinutes'] = 45
        }),
      ],
    ]
    for (const [label, candidate] of validVariants) {
      expect(validateAgainstJsonSchema(candidate, schema), label).toEqual([])
      expect(() => validateBotConfig(candidate), label).not.toThrow()
    }

    const invalidVariants: Array<[string, Record<string, unknown>]> = [
      [
        'unknown root property',
        mutate(cfg => {
          cfg['unknown'] = true
        }),
      ],
      [
        'invalid trigger command pattern',
        mutate(cfg => {
          ;(cfg['trigger'] as Record<string, unknown>)['command'] = 'aiah'
        }),
      ],
      [
        'invalid runtime modelFamily',
        mutate(cfg => {
          ;(cfg['runtime'] as Record<string, unknown>)['modelFamily'] = 'llama'
        }),
      ],
      [
        'temperature out of range',
        mutate(cfg => {
          ;(cfg['runtime'] as Record<string, unknown>)['temperature'] = 1.5
        }),
      ],
      [
        'empty allowedPermissions',
        mutate(cfg => {
          ;(cfg['access'] as Record<string, unknown>)['allowedPermissions'] = []
        }),
      ],
      [
        'duplicate interactive events',
        mutate(cfg => {
          ;(cfg['interactive'] as Record<string, unknown>)['events'] = [
            'issues',
            'issues',
          ]
        }),
      ],
      [
        'maxAutoChecks > 5',
        mutate(cfg => {
          ;(cfg['checks'] as Record<string, unknown>)['maxAutoChecks'] = 6
        }),
      ],
      [
        'reserved check name pnpm',
        mutate(cfg => {
          ;(
            (cfg['checks'] as Record<string, unknown>)['allowed'] as Record<
              string,
              unknown
            >
          )['pnpm'] = {
            command: ['pnpm', 'run', 'lint'],
            allowSingleFile: false,
            allowFlags: [],
            description: 'Reserved',
          }
        }),
      ],
      [
        'empty check command array',
        mutate(cfg => {
          ;(
            (cfg['checks'] as Record<string, unknown>)['allowed'] as Record<
              string,
              Record<string, unknown>
            >
          )['lint']!['command'] = []
        }),
      ],
      [
        'non-integer maxReplyChars',
        mutate(cfg => {
          ;(cfg['budgets'] as Record<string, unknown>)['maxReplyChars'] = 5000.5
        }),
      ],
      [
        'empty ciFailure workflows',
        mutate(cfg => {
          ;(cfg['ciFailure'] as Record<string, unknown>)['workflows'] = []
        }),
      ],
      [
        'ciFailure maxAnnotations > 50',
        mutate(cfg => {
          ;(cfg['ciFailure'] as Record<string, unknown>)['maxAnnotations'] = 51
        }),
      ],
      [
        'unknown property in ciFailure',
        mutate(cfg => {
          ;(cfg['ciFailure'] as Record<string, unknown>)['extra'] = true
        }),
      ],
    ]
    for (const [label, candidate] of invalidVariants) {
      expect(
        validateAgainstJsonSchema(candidate, schema).length,
        `schema should reject: ${label}`,
      ).toBeGreaterThan(0)
      expect(
        () => validateBotConfig(candidate),
        `runtime should reject: ${label}`,
      ).toThrow()
    }
  })

  it('rejects unknown top-level and nested properties', () => {
    const top = cloneDefaultConfig()
    top['extra'] = true
    expect(() => validateBotConfig(top)).toThrow(/unknown property/)

    const nested = cloneDefaultConfig()
    ;(nested['runtime'] as Record<string, unknown>)['bogus'] = 1
    expect(() => validateBotConfig(nested)).toThrow(/unknown property/)
  })

  it('rejects reserved check names and unsafe flag patterns', () => {
    const reserved = cloneDefaultConfig()
    ;(
      (reserved['checks'] as Record<string, unknown>)['allowed'] as Record<
        string,
        unknown
      >
    )['auto'] = {
      command: ['pnpm', 'run', 'lint'],
      allowSingleFile: false,
      allowFlags: [],
      description: 'Reserved name',
    }
    expect(() => validateBotConfig(reserved)).toThrow(/reserved keyword/)

    const badFlag = cloneDefaultConfig()
    const testEntry = (
      (badFlag['checks'] as Record<string, unknown>)['allowed'] as Record<
        string,
        Record<string, unknown>
      >
    )['test']!
    testEntry['allowFlags'] = ['--bail=1;rm -rf /']
    expect(() => validateBotConfig(badFlag)).toThrow(/pattern/)
  })

  it('rejects out-of-range budgets and duplicate permissions or events', () => {
    const badBudget = cloneDefaultConfig()
    ;(badBudget['budgets'] as Record<string, unknown>)['maxToolSteps'] = 99
    expect(() => validateBotConfig(badBudget)).toThrow(/between 0 and 16/)

    const dupPerm = cloneDefaultConfig()
    ;(dupPerm['access'] as Record<string, unknown>)['allowedPermissions'] = [
      'write',
      'write',
    ]
    expect(() => validateBotConfig(dupPerm)).toThrow(/duplicate value/)

    const badVersion = cloneDefaultConfig()
    badVersion['version'] = 2
    expect(() => validateBotConfig(badVersion)).toThrow(/literal 1/)
  })
})
