import { ALLOWED_REQUEST_KEYS, VOCAB } from './constants.mts'
import { AdapterError } from './state.mts'

export type ChatRole = 'system' | 'developer' | 'user' | 'assistant' | 'tool'

export interface NormalizedToolFunction {
  name: string
  description: string | null
  parameters: Record<string, unknown>
  strict: boolean
}

export interface NormalizedTool {
  type: 'function'
  function: NormalizedToolFunction
}

export interface NormalizedMessage {
  role: ChatRole
  content: string | null
  tool_calls?: unknown[]
  tool_call_id?: string
  [key: string]: unknown
}

export interface JsonObjectResponseFormat {
  type: 'json_object'
  [key: string]: unknown
}

export interface JsonSchemaEnvelope {
  schema: Record<string, unknown>
  name?: string
  description?: string
  strict?: boolean
  [key: string]: unknown
}

export interface JsonSchemaResponseFormat {
  type: 'json_schema'
  json_schema: JsonSchemaEnvelope
  [key: string]: unknown
}

export type ResponseFormat = JsonObjectResponseFormat | JsonSchemaResponseFormat

export interface TemplatePayload {
  messages: NormalizedMessage[]
  tools: NormalizedTool[]
  tool_choice: 'auto' | 'none' | 'required'
  parallel_tool_calls: boolean
  response_format?: ResponseFormat
}

export interface SamplerParams {
  temperature: number
  top_p: number
  top_k: number
  presence_penalty: number
  frequency_penalty: number
  seed: number | null
}

export interface ValidatedCompletionBody {
  messages: unknown
  model: string | null
  stream: boolean
  cachePrompt: boolean
  params: SamplerParams
  stopSequences: string[]
  includeUsage: boolean
  tools: NormalizedTool[]
  toolChoice: string
  parallelToolCalls: boolean
  responseFormat: ResponseFormat | null
  hasMaxTokens: boolean
  rawMaxTokens: unknown
}

export interface ValidatedJsonOutput {
  text: string
  parsed: Record<string, unknown>
}

export interface ParsedToolCallOutput {
  name: string
  arguments: Record<string, unknown>
  argumentsText: string
  schemaValid: boolean
}

const SUPPORTED_SCHEMA_KEYWORDS: ReadonlySet<string> = new Set([
  'oneOf',
  'anyOf',
  'type',
  'const',
  'enum',
  'required',
  'properties',
  'additionalProperties',
  'maxLength',
  'minLength',
  'pattern',
  'minimum',
  'maximum',
  'exclusiveMinimum',
  'exclusiveMaximum',
  'minItems',
  'maxItems',
  'items',
  'description',
  'title',
  'default',
  'examples',
  '$schema',
  'format',
  'nullable',
  'strict',
])

const SCHEMA_META_KEYWORDS: ReadonlySet<string> = new Set([
  'description',
  'title',
  'default',
  'examples',
  '$schema',
  'format',
])

const SCHEMA_TYPES: ReadonlySet<string> = new Set([
  'object',
  'string',
  'integer',
  'number',
  'array',
  'boolean',
  'null',
])

const CHAT_ROLES: ReadonlySet<string> = new Set([
  'system',
  'developer',
  'user',
  'assistant',
  'tool',
])

const OBJECT_KEYWORDS = ['required', 'properties', 'additionalProperties']
const STRING_KEYWORDS = ['maxLength', 'minLength', 'pattern']
const NUMERIC_BOUND_KEYWORDS = [
  'minimum',
  'maximum',
  'exclusiveMinimum',
  'exclusiveMaximum',
]
const ARRAY_COUNT_KEYWORDS = ['minItems', 'maxItems']
const NON_NEGATIVE_INT_KEYWORDS = [
  'maxLength',
  'minLength',
  'minItems',
  'maxItems',
]

const TOOL_NAME_RE = /^[A-Za-z0-9_-]{1,64}$/
const TOOL_PROTOCOL_RE =
  /^[-*]\s+`?([A-Za-z0-9_-]{1,64})`?\s*[:(]|"name"\s*:\s*"([A-Za-z0-9_-]{1,64})"/gm
const SINGLE_WORD_DIRECTIVE_RE = /\bword\s+['"`]?([A-Za-z0-9_-]{1,32})['"`]?/
const MAX_UINT32 = 0xff_ff_ff_ff

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function hasAnyOwnKey(
  record: Record<string, unknown>,
  keys: readonly string[],
): boolean {
  return keys.some(key => Object.hasOwn(record, key))
}

function compilePattern(pattern: unknown): RegExp | null {
  if (typeof pattern !== 'string') {
    return null
  }
  try {
    return new RegExp(pattern)
  } catch {
    return null
  }
}

export function jsonEqual(left: unknown, right: unknown): boolean {
  if (
    left === null ||
    right === null ||
    typeof left !== 'object' ||
    typeof right !== 'object'
  ) {
    return left === right
  }
  const leftIsArray = Array.isArray(left)
  if (leftIsArray !== Array.isArray(right)) {
    return false
  }
  if (leftIsArray) {
    const rightArr = right as unknown[]
    return (
      left.length === rightArr.length &&
      left.every((item, index) => jsonEqual(item, rightArr[index]))
    )
  }
  const leftObj = left as Record<string, unknown>
  const rightObj = right as Record<string, unknown>
  const leftKeys = Object.keys(leftObj)
  if (leftKeys.length !== Object.keys(rightObj).length) {
    return false
  }
  return leftKeys.every(
    key =>
      Object.hasOwn(rightObj, key) && jsonEqual(leftObj[key], rightObj[key]),
  )
}

function schemaBranchSupported(
  schema: Record<string, unknown>,
  branchKey: 'oneOf' | 'anyOf',
): boolean {
  for (const key of Object.keys(schema)) {
    if (key !== branchKey && !SCHEMA_META_KEYWORDS.has(key)) {
      return false
    }
  }
  const branches = schema[branchKey]
  return (
    Array.isArray(branches) &&
    branches.length > 0 &&
    branches.every(item => schemaSupported(item))
  )
}

function extractSchemaTypes(
  schema: Record<string, unknown>,
): string[] | 'null-only' | null {
  if (!Object.hasOwn(schema, 'type')) {
    return []
  }
  const rawType = schema['type']
  const kinds = Array.isArray(rawType) ? rawType : [rawType]
  if (
    kinds.length === 0 ||
    kinds.some(item => typeof item !== 'string' || !SCHEMA_TYPES.has(item))
  ) {
    return null
  }
  if (kinds.length === 1 && kinds[0] === 'null') {
    return 'null-only'
  }
  return kinds as string[]
}

function numericBoundsSupported(
  schema: Record<string, unknown>,
  types: readonly string[],
): boolean {
  const allowsNumeric = types.includes('integer') || types.includes('number')
  for (const key of NUMERIC_BOUND_KEYWORDS) {
    if (!Object.hasOwn(schema, key)) {
      continue
    }
    if (!allowsNumeric || !isFiniteNumber(schema[key])) {
      return false
    }
  }
  return true
}

function keywordTypesSupported(
  schema: Record<string, unknown>,
  types: readonly string[],
): boolean {
  if (hasAnyOwnKey(schema, OBJECT_KEYWORDS) && !types.includes('object')) {
    return false
  }
  if (hasAnyOwnKey(schema, STRING_KEYWORDS) && !types.includes('string')) {
    return false
  }
  if (!numericBoundsSupported(schema, types)) {
    return false
  }
  if (
    (hasAnyOwnKey(schema, ARRAY_COUNT_KEYWORDS) ||
      Object.hasOwn(schema, 'items')) &&
    !types.includes('array')
  ) {
    return false
  }
  return true
}

function keywordValuesSupported(schema: Record<string, unknown>): boolean {
  if (Object.hasOwn(schema, 'required')) {
    const req = schema['required']
    if (!Array.isArray(req) || req.some(key => typeof key !== 'string')) {
      return false
    }
  }
  if (Object.hasOwn(schema, 'enum')) {
    const enumVals = schema['enum']
    if (!Array.isArray(enumVals) || enumVals.length === 0) {
      return false
    }
  }
  for (const key of NON_NEGATIVE_INT_KEYWORDS) {
    if (
      Object.hasOwn(schema, key) &&
      (!Number.isInteger(schema[key]) || (schema[key] as number) < 0)
    ) {
      return false
    }
  }
  if (
    Object.hasOwn(schema, 'pattern') &&
    compilePattern(schema['pattern']) === null
  ) {
    return false
  }
  return true
}

function nestedSchemasSupported(schema: Record<string, unknown>): boolean {
  if (Object.hasOwn(schema, 'properties')) {
    const props = schema['properties']
    if (
      !isRecord(props) ||
      !Object.values(props).every(item => schemaSupported(item))
    ) {
      return false
    }
  }
  if (Object.hasOwn(schema, 'items') && !schemaSupported(schema['items'])) {
    return false
  }
  if (Object.hasOwn(schema, 'additionalProperties')) {
    const additional = schema['additionalProperties']
    return typeof additional === 'boolean' || schemaSupported(additional)
  }
  return true
}

export function schemaSupported(schema: unknown): boolean {
  if (!isRecord(schema)) {
    return false
  }
  for (const key of Object.keys(schema)) {
    if (!SUPPORTED_SCHEMA_KEYWORDS.has(key)) {
      return false
    }
  }
  if (Object.hasOwn(schema, 'oneOf')) {
    return schemaBranchSupported(schema, 'oneOf')
  }
  if (Object.hasOwn(schema, 'anyOf')) {
    return schemaBranchSupported(schema, 'anyOf')
  }
  const types = extractSchemaTypes(schema)
  if (types === null) {
    return false
  }
  if (types === 'null-only') {
    return true
  }
  return (
    keywordTypesSupported(schema, types) &&
    keywordValuesSupported(schema) &&
    nestedSchemasSupported(schema)
  )
}

function validateObjectEntries(
  value: Record<string, unknown>,
  props: Record<string, unknown>,
  additional: unknown,
): boolean {
  for (const [key, item] of Object.entries(value)) {
    if (Object.hasOwn(props, key)) {
      if (!validateSchema(item, props[key])) {
        return false
      }
      continue
    }
    if (additional === false) {
      return false
    }
    if (isRecord(additional) && !validateSchema(item, additional)) {
      return false
    }
  }
  return true
}

function validateObject(
  value: unknown,
  schema: Record<string, unknown>,
): boolean {
  if (!isRecord(value)) {
    return false
  }
  const required = schema['required']
  if (Array.isArray(required)) {
    for (const key of required) {
      if (typeof key !== 'string' || !Object.hasOwn(value, key)) {
        return false
      }
    }
  }
  const props = isRecord(schema['properties']) ? schema['properties'] : {}
  const additional = Object.hasOwn(schema, 'additionalProperties')
    ? schema['additionalProperties']
    : true
  return validateObjectEntries(value, props, additional)
}

function validateString(
  value: unknown,
  schema: Record<string, unknown>,
): boolean {
  if (typeof value !== 'string') {
    return false
  }
  if (
    Object.hasOwn(schema, 'minLength') ||
    Object.hasOwn(schema, 'maxLength')
  ) {
    const length = [...value].length
    const minLen =
      typeof schema['minLength'] === 'number' ? schema['minLength'] : 0
    const maxLen =
      typeof schema['maxLength'] === 'number'
        ? schema['maxLength']
        : Number.POSITIVE_INFINITY
    if (length < minLen || length > maxLen) {
      return false
    }
  }
  if (Object.hasOwn(schema, 'pattern')) {
    const regex = compilePattern(schema['pattern'])
    if (regex === null || !regex.test(value)) {
      return false
    }
  }
  return true
}

function validateNumber(
  value: unknown,
  schema: Record<string, unknown>,
  kind: 'integer' | 'number',
): boolean {
  if (!isFiniteNumber(value)) {
    return false
  }
  if (kind === 'integer' && !Number.isInteger(value)) {
    return false
  }
  const minimum =
    typeof schema['minimum'] === 'number'
      ? schema['minimum']
      : Number.NEGATIVE_INFINITY
  const maximum =
    typeof schema['maximum'] === 'number'
      ? schema['maximum']
      : Number.POSITIVE_INFINITY
  const exclusiveMin =
    typeof schema['exclusiveMinimum'] === 'number'
      ? schema['exclusiveMinimum']
      : Number.NEGATIVE_INFINITY
  const exclusiveMax =
    typeof schema['exclusiveMaximum'] === 'number'
      ? schema['exclusiveMaximum']
      : Number.POSITIVE_INFINITY
  return (
    value >= minimum &&
    value <= maximum &&
    value > exclusiveMin &&
    value < exclusiveMax
  )
}

function validateArray(
  value: unknown,
  schema: Record<string, unknown>,
): boolean {
  if (!Array.isArray(value)) {
    return false
  }
  const minItems =
    typeof schema['minItems'] === 'number' ? schema['minItems'] : 0
  const maxItems =
    typeof schema['maxItems'] === 'number'
      ? schema['maxItems']
      : Number.POSITIVE_INFINITY
  if (value.length < minItems || value.length > maxItems) {
    return false
  }
  const itemSchema = Object.hasOwn(schema, 'items') ? schema['items'] : {}
  return value.every(item => validateSchema(item, itemSchema))
}

function validateSchemaByKind(
  value: unknown,
  schema: Record<string, unknown>,
  kind: unknown,
): boolean {
  if (kind === 'null') {
    return value === null
  }
  if (kind === undefined || kind === null) {
    return true
  }
  if (Array.isArray(kind)) {
    return kind.some(item => validateSchema(value, { ...schema, type: item }))
  }
  if (kind === 'object') {
    return validateObject(value, schema)
  }
  if (kind === 'string') {
    return validateString(value, schema)
  }
  if (kind === 'integer' || kind === 'number') {
    return validateNumber(value, schema, kind)
  }
  if (kind === 'array') {
    return validateArray(value, schema)
  }
  if (kind === 'boolean') {
    return typeof value === 'boolean'
  }
  return false
}

function validateOneOf(value: unknown, choices: unknown): boolean {
  if (!Array.isArray(choices)) {
    return false
  }
  let matches = 0
  for (const choice of choices) {
    if (validateSchema(value, choice)) {
      matches += 1
    }
  }
  return matches === 1
}

function validateConstAndEnum(
  value: unknown,
  schema: Record<string, unknown>,
): boolean {
  if (Object.hasOwn(schema, 'const') && !jsonEqual(value, schema['const'])) {
    return false
  }
  if (Object.hasOwn(schema, 'enum')) {
    const enumVals = schema['enum']
    if (
      !Array.isArray(enumVals) ||
      !enumVals.some(item => jsonEqual(value, item))
    ) {
      return false
    }
  }
  return true
}

export function validateSchema(value: unknown, schema: unknown): boolean {
  if (!isRecord(schema)) {
    return false
  }
  if (Object.hasOwn(schema, 'anyOf')) {
    const choices = schema['anyOf']
    return (
      Array.isArray(choices) &&
      choices.some(choice => validateSchema(value, choice))
    )
  }
  if (Object.hasOwn(schema, 'oneOf')) {
    return validateOneOf(value, schema['oneOf'])
  }
  if (!validateConstAndEnum(value, schema)) {
    return false
  }
  const kind = Object.hasOwn(schema, 'type') ? schema['type'] : undefined
  if (
    (kind === undefined || kind === null) &&
    Boolean(schema['nullable']) &&
    value === null
  ) {
    return true
  }
  return validateSchemaByKind(value, schema, kind)
}

export function normalizeContent(content: unknown, allowNone?: false): string
export function normalizeContent(
  content: unknown,
  allowNone: boolean,
): string | null
export function normalizeContent(
  content: unknown,
  allowNone = false,
): string | null {
  if ((content === null || content === undefined) && allowNone) {
    return null
  }
  if (typeof content === 'string') {
    return content
  }
  if (Array.isArray(content)) {
    const parts: string[] = []
    for (const item of content) {
      if (
        !isRecord(item) ||
        item['type'] !== 'text' ||
        typeof item['text'] !== 'string'
      ) {
        throw new AdapterError('message content must be text')
      }
      parts.push(item['text'])
    }
    return parts.join('')
  }
  throw new AdapterError('message content must be text')
}

export function prepareMessages(
  messages: readonly NormalizedMessage[],
  responseFormat: ResponseFormat | null | undefined,
): NormalizedMessage[] {
  if (responseFormat === null || responseFormat === undefined) {
    return [...messages]
  }
  const schema =
    responseFormat.type === 'json_schema' &&
    isRecord(responseFormat.json_schema) &&
    Object.hasOwn(responseFormat.json_schema, 'schema') &&
    responseFormat.json_schema['schema'] !== null &&
    responseFormat.json_schema['schema'] !== undefined
      ? responseFormat.json_schema['schema']
      : null
  const instruction =
    schema !== null
      ? `JSON Schema: ${JSON.stringify(schema)}`
      : 'Return exactly one complete JSON object.'
  const first = messages[0]
  if (first !== undefined && first.role === 'system') {
    return [
      { ...first, content: `${first.content ?? ''}\n${instruction}` },
      ...messages.slice(1),
    ]
  }
  return [{ role: 'system', content: instruction }, ...messages]
}

function normalizeToolDescription(
  spec: Record<string, unknown>,
): string | null {
  if (!Object.hasOwn(spec, 'description')) {
    return ''
  }
  const rawDescription = spec['description']
  if (rawDescription === null) {
    return null
  }
  if (typeof rawDescription !== 'string') {
    throw new AdapterError('Tool descriptions must be text')
  }
  return rawDescription
}

function normalizeSingleTool(
  tool: unknown,
  names: Set<string>,
): NormalizedTool {
  if (
    !isRecord(tool) ||
    tool['type'] !== 'function' ||
    !isRecord(tool['function'])
  ) {
    throw new AdapterError('Only function tools are supported')
  }
  const spec = tool['function']
  const strict = Object.hasOwn(spec, 'strict') ? spec['strict'] : false
  if (typeof strict !== 'boolean') {
    throw new AdapterError('Tool strict must be a boolean')
  }
  const name = spec['name']
  if (typeof name !== 'string' || !TOOL_NAME_RE.test(name) || names.has(name)) {
    throw new AdapterError('Tool names must be unique valid identifiers')
  }
  const schema = Object.hasOwn(spec, 'parameters') ? spec['parameters'] : {}
  if (!isRecord(schema) || !schemaSupported(schema)) {
    throw new AdapterError(
      'Tool parameters use unsupported JSON Schema keywords',
    )
  }
  const description = normalizeToolDescription(spec)
  names.add(name)
  return {
    type: 'function',
    function: {
      name,
      description,
      parameters: schema,
      strict,
    },
  }
}

export function normalizeTools(raw: unknown): NormalizedTool[] {
  if (raw === null || raw === undefined) {
    return []
  }
  if (!Array.isArray(raw) || raw.length > 128) {
    throw new AdapterError('tools must be an array')
  }
  const result: NormalizedTool[] = []
  const names = new Set<string>()
  for (const tool of raw) {
    result.push(normalizeSingleTool(tool, names))
  }
  return result
}

function extractToolChoiceName(rawChoice: unknown): string {
  if (rawChoice === null || rawChoice === undefined) {
    return 'auto'
  }
  if (
    rawChoice === 'auto' ||
    rawChoice === 'none' ||
    rawChoice === 'required'
  ) {
    return rawChoice
  }
  if (
    !isRecord(rawChoice) ||
    rawChoice['type'] !== 'function' ||
    !isRecord(rawChoice['function']) ||
    typeof rawChoice['function']['name'] !== 'string'
  ) {
    throw new AdapterError(
      'tool_choice must be auto, none, required, or a named function',
    )
  }
  return rawChoice['function']['name']
}

export function normalizeToolChoice(
  tools: readonly NormalizedTool[],
  rawChoice: unknown,
): string {
  const choice = extractToolChoiceName(rawChoice)
  if (choice === 'required' && tools.length === 0) {
    throw new AdapterError('tool_choice requires at least one tool')
  }
  const isKeyword =
    choice === 'auto' || choice === 'none' || choice === 'required'
  if (!isKeyword && !tools.some(tool => tool.function.name === choice)) {
    throw new AdapterError('tool_choice names an undeclared function')
  }
  return choice
}

function validateAssistantToolCall(call: unknown): void {
  if (!isRecord(call) || !isRecord(call['function'])) {
    throw new AdapterError('assistant tool call is malformed')
  }
  const callType = Object.hasOwn(call, 'type') ? call['type'] : 'function'
  if (
    typeof call['id'] !== 'string' ||
    !call['id'] ||
    callType !== 'function'
  ) {
    throw new AdapterError('assistant tool call requires a function call ID')
  }
  const fn = call['function']
  const rawArgs = Object.hasOwn(fn, 'arguments') ? fn['arguments'] : ''
  if (typeof rawArgs !== 'string') {
    throw new AdapterError('assistant tool call arguments must be JSON')
  }
  let parsedArgs: unknown
  try {
    parsedArgs = JSON.parse(rawArgs)
  } catch {
    throw new AdapterError('assistant tool call arguments must be JSON')
  }
  if (!isRecord(parsedArgs) || typeof fn['name'] !== 'string') {
    throw new AdapterError('assistant tool call is malformed')
  }
}

function normalizeTemplateMessage(message: unknown): NormalizedMessage {
  if (
    !isRecord(message) ||
    typeof message['role'] !== 'string' ||
    !CHAT_ROLES.has(message['role'])
  ) {
    throw new AdapterError('messages must contain supported chat roles')
  }
  const role = message['role'] as ChatRole
  const rawContent = message['content']
  if (
    role === 'assistant' &&
    message['tool_calls'] !== undefined &&
    message['tool_calls'] !== null
  ) {
    const calls = message['tool_calls']
    if (!Array.isArray(calls) || calls.length === 0) {
      throw new AdapterError('assistant tool_calls must be a non-empty array')
    }
    for (const call of calls) {
      validateAssistantToolCall(call)
    }
    return {
      role: 'assistant',
      content: normalizeContent(rawContent, true),
      tool_calls: calls,
    }
  }
  if (role === 'tool') {
    const callId = message['tool_call_id']
    if (typeof callId !== 'string' || !callId) {
      throw new AdapterError('tool messages require tool_call_id')
    }
    return {
      role: 'tool',
      tool_call_id: callId,
      content: normalizeContent(rawContent),
    }
  }
  return {
    ...message,
    role,
    content: normalizeContent(rawContent),
  }
}

function validateTemplateResponseFormat(
  responseFormat: unknown,
): ResponseFormat | null {
  if (responseFormat === null || responseFormat === undefined) {
    return null
  }
  if (isRecord(responseFormat) && responseFormat['type'] === 'text') {
    return null
  }
  if (
    !isRecord(responseFormat) ||
    (responseFormat['type'] !== 'json_schema' &&
      responseFormat['type'] !== 'json_object')
  ) {
    throw new AdapterError('Only JSON response formats are supported')
  }
  if (responseFormat['type'] === 'json_schema') {
    const envelope = responseFormat['json_schema']
    if (!isRecord(envelope) || !isRecord(envelope['schema'])) {
      throw new AdapterError('json_schema requires a schema object')
    }
    if (!schemaSupported(envelope['schema'])) {
      throw new AdapterError('json_schema uses unsupported validation keywords')
    }
    return responseFormat as JsonSchemaResponseFormat
  }
  return responseFormat as JsonObjectResponseFormat
}

function hasToolHistory(messages: readonly NormalizedMessage[]): boolean {
  return messages.some(
    msg =>
      msg.role === 'tool' ||
      (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0),
  )
}

function resolveTemplateToolsAndChoice(
  normalizedMessages: readonly NormalizedMessage[],
  validatedFormat: ResponseFormat | null,
  tools: readonly NormalizedTool[] | null,
  toolChoice: string | null,
): {
  readonly tools: NormalizedTool[]
  readonly toolChoice: 'auto' | 'none' | 'required'
} {
  const keepTools =
    toolChoice !== 'none' ||
    (validatedFormat === null && hasToolHistory(normalizedMessages))
  const templateTools = keepTools ? [...(tools ?? [])] : []
  const rawChoice = toolChoice || 'auto'
  if (
    rawChoice === 'auto' ||
    rawChoice === 'none' ||
    rawChoice === 'required'
  ) {
    return { tools: templateTools, toolChoice: rawChoice }
  }
  return {
    tools: templateTools.filter(item => item.function.name === rawChoice),
    toolChoice: 'required',
  }
}

export function buildTemplatePayload(
  messages: unknown,
  responseFormat: unknown = null,
  tools: readonly NormalizedTool[] | null = null,
  toolChoice: string | null = null,
  parallelToolCalls = true,
): TemplatePayload {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new AdapterError('messages must be a non-empty list')
  }
  const normalizedMessages = messages.map(normalizeTemplateMessage)
  const validatedFormat = validateTemplateResponseFormat(responseFormat)
  const prepared = prepareMessages(normalizedMessages, validatedFormat)
  const resolved = resolveTemplateToolsAndChoice(
    normalizedMessages,
    validatedFormat,
    tools,
    toolChoice,
  )
  const payload: TemplatePayload = {
    messages: prepared,
    tools: resolved.tools,
    tool_choice: resolved.toolChoice,
    parallel_tool_calls: parallelToolCalls,
  }
  if (validatedFormat !== null) {
    payload.response_format = validatedFormat
  }
  return payload
}

function schemaSampleObject(
  schema: Record<string, unknown>,
  depth: number,
): Record<string, unknown> {
  const props = schema['properties']
  if (!isRecord(props)) {
    return {}
  }
  const sample: Record<string, unknown> = {}
  for (const [key, propSchema] of Object.entries(props).slice(0, 12)) {
    sample[key] = schemaSampleValue(propSchema, depth + 1)
  }
  return sample
}

export function schemaSampleValue(schema: unknown, depth = 0): unknown {
  if (!isRecord(schema) || depth > 3) {
    return ''
  }
  if (Object.hasOwn(schema, 'const')) {
    return schema['const']
  }
  if (Array.isArray(schema['enum']) && schema['enum'].length > 0) {
    return schema['enum'][0]
  }
  const kind = schema['type']
  if (kind === 'object' || Object.hasOwn(schema, 'properties')) {
    return schemaSampleObject(schema, depth)
  }
  if (kind === 'array') {
    const item = schema['items']
    return isRecord(item) ? [schemaSampleValue(item, depth + 1)] : []
  }
  if (kind === 'boolean') {
    return false
  }
  if (kind === 'integer' || kind === 'number') {
    return 0
  }
  return ''
}

function isNonEmptySampleValue(value: unknown): boolean {
  if (Array.isArray(value)) {
    return value.length > 0
  }
  if (isRecord(value)) {
    return Object.keys(value).length > 0
  }
  return Boolean(value)
}

function appendPropertyVariants(
  variants: Array<Record<string, unknown>>,
  base: Record<string, unknown>,
  key: string,
  prop: unknown,
  maxVariants: number,
): void {
  if (!isRecord(prop)) {
    return
  }
  const enumVals = prop['enum']
  if (Array.isArray(enumVals) && enumVals.length > 1) {
    for (const alt of enumVals.slice(1, 4)) {
      if (variants.length >= maxVariants) {
        return
      }
      variants.push({ ...base, [key]: alt })
    }
    return
  }
  if (
    prop['type'] === 'array' &&
    isNonEmptySampleValue(base[key]) &&
    variants.length < maxVariants
  ) {
    variants.push({ ...base, [key]: [] })
  }
}

export function schemaSampleVariants(
  schema: unknown,
  maxVariants = 4,
): Array<Record<string, unknown>> {
  const base = schemaSampleValue(schema)
  if (!isRecord(base) || Object.keys(base).length === 0) {
    return []
  }
  const variants: Array<Record<string, unknown>> = [base]
  const props =
    isRecord(schema) && isRecord(schema['properties'])
      ? schema['properties']
      : null
  if (props === null) {
    return variants
  }
  for (const [key, prop] of Object.entries(props).slice(0, 12)) {
    appendPropertyVariants(variants, base, key, prop, maxVariants)
    if (variants.length >= maxVariants) {
      break
    }
  }
  return variants
}

function stringifySpacedJson(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value) ?? 'null'
  }
  if (Array.isArray(value)) {
    return `[${value.map(item => stringifySpacedJson(item)).join(', ')}]`
  }
  const pairs: string[] = []
  for (const [key, val] of Object.entries(value as Record<string, unknown>)) {
    if (val !== undefined) {
      pairs.push(`${JSON.stringify(key)}: ${stringifySpacedJson(val)}`)
    }
  }
  return `{${pairs.join(', ')}}`
}

function extractSchemaBranches(
  schema: Record<string, unknown>,
): Array<Record<string, unknown>> {
  const branches: Array<Record<string, unknown>> = []
  for (const key of ['oneOf', 'anyOf']) {
    const rawBranches = schema[key]
    if (!Array.isArray(rawBranches)) {
      continue
    }
    for (const branch of rawBranches) {
      if (isRecord(branch)) {
        branches.push(branch)
      }
    }
  }
  return branches.length > 0 ? branches.slice(0, 4) : [schema]
}

const MAX_SCHEMA_SKELETON_HINTS = 8
const MAX_SCHEMA_ALT_LAYOUT_HINTS = 8
const MAX_SCHEMA_PRETTY_HINT_CHARS = 256
const MAX_SCHEMA_TRANSITION_HINTS = 12

function transitionOpenSuffix(sampleVal: unknown): string {
  if (typeof sampleVal === 'string') {
    return '"'
  }
  if (Array.isArray(sampleVal)) {
    return '['
  }
  if (isRecord(sampleVal)) {
    return '{'
  }
  return ''
}

function emitObjectFieldTransitions(
  entries: ReadonlyArray<readonly [string, unknown]>,
  samples: readonly unknown[],
  addFrag: (text: string) => void,
  count: () => number,
  limit: number,
): void {
  if (!samples.includes('')) {
    return
  }
  for (let i = 0; i < entries.length && count() < limit; i++) {
    const key = entries[i]![0]
    const sampleVal = samples[i]
    const openSuffix = transitionOpenSuffix(sampleVal)
    if (i === 0) {
      if (sampleVal === '') {
        addFrag(`{${JSON.stringify(key)}:"`)
      }
    } else {
      const lead = typeof samples[i - 1] === 'string' ? '",' : ','
      addFrag(`${lead}${JSON.stringify(key)}:${openSuffix}`)
    }
  }
}

function collectObjectTransitionHints(
  schema: Record<string, unknown>,
  addFrag: (text: string) => void,
  count: () => number,
  limit: number,
  depth: number,
): void {
  if (depth > 2 || count() >= limit) {
    return
  }
  const props = schema['properties']
  if (!isRecord(props)) {
    return
  }
  const entries = Object.entries(props).slice(0, 12)
  const samples = entries.map(([, propSchema]) =>
    schemaSampleValue(propSchema, depth + 1),
  )
  emitObjectFieldTransitions(entries, samples, addFrag, count, limit)
  for (const [, propSchema] of entries) {
    if (count() >= limit) {
      return
    }
    if (!isRecord(propSchema)) {
      continue
    }
    if (
      propSchema['type'] === 'object' ||
      Object.hasOwn(propSchema, 'properties')
    ) {
      collectObjectTransitionHints(propSchema, addFrag, count, limit, depth + 1)
    } else if (
      propSchema['type'] === 'array' &&
      isRecord(propSchema['items'])
    ) {
      collectObjectTransitionHints(
        propSchema['items'],
        addFrag,
        count,
        limit,
        depth + 1,
      )
    }
  }
}

function emitBranchHintFragments(
  branch: Record<string, unknown>,
  thinkPrefix: string,
  addFrag: (text: string) => void,
  count: () => number,
): void {
  const variants = schemaSampleVariants(branch, 4)
  for (let idx = 0; idx < variants.length; idx++) {
    const sample = variants[idx]
    const compact = JSON.stringify(sample)
    addFrag(`${thinkPrefix}${compact}`)
    if (idx < 2) {
      const spaced = stringifySpacedJson(sample)
      if (spaced !== compact) {
        addFrag(`${thinkPrefix}${spaced}`)
      }
    }
    if (count() >= MAX_SCHEMA_SKELETON_HINTS) {
      return
    }
  }
}

function emitBranchAltLayoutFragments(
  branch: Record<string, unknown>,
  thinkPrefix: string,
  singleNewlinePrefix: string,
  addFrag: (text: string) => void,
  count: () => number,
  limit: number,
): void {
  if (count() >= limit) {
    return
  }
  const variants = schemaSampleVariants(branch, 3)
  for (let idx = 0; idx < variants.length && count() < limit; idx++) {
    const sample = variants[idx]
    const compact = JSON.stringify(sample)
    if (singleNewlinePrefix.length > 0) {
      addFrag(`${singleNewlinePrefix}${compact}`)
      if (count() >= limit) {
        return
      }
      if (idx < 2) {
        const spaced = stringifySpacedJson(sample)
        if (spaced !== compact) {
          addFrag(`${singleNewlinePrefix}${spaced}`)
          if (count() >= limit) {
            return
          }
        }
      }
    }
    if (idx < 2) {
      const pretty = JSON.stringify(sample, null, 2)
      if (pretty !== compact && pretty.length <= MAX_SCHEMA_PRETTY_HINT_CHARS) {
        addFrag(`${thinkPrefix}${pretty}`)
      }
    }
  }
}

function collectSchemaHintFragments(
  fmt: unknown,
  thinkPrefix: string,
  addFrag: (text: string) => void,
  count: () => number,
): void {
  if (!isRecord(fmt) || fmt['type'] !== 'json_schema') {
    return
  }
  const envelope = isRecord(fmt['json_schema']) ? fmt['json_schema'] : null
  const schema =
    envelope !== null && isRecord(envelope['schema'])
      ? envelope['schema']
      : null
  if (schema === null) {
    return
  }
  const branches = extractSchemaBranches(schema)
  for (const branch of branches) {
    emitBranchHintFragments(branch, thinkPrefix, addFrag, count)
    if (count() >= MAX_SCHEMA_SKELETON_HINTS) {
      break
    }
  }
  const singleNewlinePrefix = thinkPrefix.endsWith('\n\n')
    ? thinkPrefix.slice(0, -1)
    : ''
  const altLayoutLimit = count() + MAX_SCHEMA_ALT_LAYOUT_HINTS
  for (const branch of branches) {
    emitBranchAltLayoutFragments(
      branch,
      thinkPrefix,
      singleNewlinePrefix,
      addFrag,
      count,
      altLayoutLimit,
    )
    if (count() >= altLayoutLimit) {
      break
    }
  }
  const transitionLimit = count() + MAX_SCHEMA_TRANSITION_HINTS
  for (const branch of branches) {
    collectObjectTransitionHints(branch, addFrag, count, transitionLimit, 0)
    if (count() >= transitionLimit) {
      break
    }
  }
}

function collectSingleToolHintFragments(
  tool: NormalizedTool,
  thinkPrefix: string,
  addFrag: (text: string) => void,
): void {
  const fn = tool.function
  const name = fn.name
  if (!name) {
    return
  }
  const props = isRecord(fn.parameters['properties'])
    ? fn.parameters['properties']
    : {}
  const paramItems = Object.entries(props).slice(0, 8)
  if (paramItems.length === 0) {
    addFrag(
      `${thinkPrefix}<tool_call>\n<function=${name}>\n</function>\n</tool_call>`,
    )
    return
  }
  const body = paramItems
    .map(([param]) => `<parameter=${param}>\n</parameter>\n`)
    .join('')
  addFrag(
    `${thinkPrefix}<tool_call>\n<function=${name}>\n${body}</function>\n</tool_call>`,
  )
  const enumParts: string[] = []
  for (const [param, pschema] of paramItems) {
    if (isRecord(pschema) && Array.isArray(pschema['enum'])) {
      for (const enumVal of pschema['enum'].slice(0, 3)) {
        enumParts.push(
          `<parameter=${param}>\n${String(enumVal)}\n</parameter>\n`,
        )
      }
    }
  }
  if (enumParts.length > 0) {
    addFrag(
      `<tool_call>\n<function=${name}>\n${enumParts.join('')}</function>\n</tool_call>`,
    )
  }
}

function collectToolHintFragments(
  tools: readonly NormalizedTool[] | null | undefined,
  choice: string | null | undefined,
  thinkPrefix: string,
  addFrag: (text: string) => void,
): void {
  if (!Array.isArray(tools) || tools.length === 0 || choice === 'none') {
    return
  }
  const selected =
    choice !== 'auto' && choice !== 'required'
      ? tools.filter(tool => tool.function.name === choice)
      : tools.slice(0, 6)
  for (const tool of selected) {
    collectSingleToolHintFragments(tool, thinkPrefix, addFrag)
  }
}

function extractProtocolNames(
  rawContent: string,
  protocolNames: string[],
): void {
  for (const match of rawContent.matchAll(TOOL_PROTOCOL_RE)) {
    const toolName = match[1] ?? match[2]
    if (toolName && !protocolNames.includes(toolName)) {
      protocolNames.push(toolName)
      if (protocolNames.length >= 6) {
        return
      }
    }
  }
}

function extractToolResultHints(
  rawContent: string,
  thinkPrefix: string,
  addFrag: (text: string) => void,
): void {
  const stripped = rawContent.trim()
  let parsedTool: unknown = null
  try {
    parsedTool = JSON.parse(stripped)
  } catch {
    parsedTool = null
  }
  if (isRecord(parsedTool)) {
    for (const val of Object.values(parsedTool).slice(0, 4)) {
      if (typeof val === 'string' || typeof val === 'number') {
        const textVal = String(val).trim()
        if (textVal.length >= 2 && textVal.length <= 64) {
          addFrag(`${thinkPrefix}${textVal}`)
        }
      }
    }
    return
  }
  if (stripped.length >= 2 && stripped.length <= 64) {
    addFrag(`${thinkPrefix}${stripped}`)
  }
}

function collectProtocolAndToolHints(
  messages: readonly unknown[],
  thinkPrefix: string,
  addFrag: (text: string) => void,
): string[] {
  const protocolNames: string[] = []
  for (const msg of messages) {
    if (!isRecord(msg)) {
      continue
    }
    const role = msg['role']
    const rawContent = msg['content']
    if (typeof rawContent !== 'string' || !rawContent) {
      continue
    }
    if (
      (role === 'system' || role === 'developer') &&
      rawContent.includes('# Tool protocol')
    ) {
      extractProtocolNames(rawContent, protocolNames)
    } else if (role === 'tool' && rawContent.length <= 512) {
      extractToolResultHints(rawContent, thinkPrefix, addFrag)
    }
  }
  return protocolNames
}

function collectSingleWordHint(
  messages: readonly unknown[],
  thinkPrefix: string,
  addFrag: (text: string) => void,
): void {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i]
    if (
      isRecord(msg) &&
      msg['role'] === 'user' &&
      typeof msg['content'] === 'string'
    ) {
      const match = SINGLE_WORD_DIRECTIVE_RE.exec(msg['content'])
      if (match !== null && match[1] !== undefined) {
        addFrag(`${thinkPrefix}${match[1]}`)
      }
      break
    }
  }
}

function collectMessageHintFragments(
  messages: unknown,
  thinkPrefix: string,
  addFrag: (text: string) => void,
  count: () => number,
): void {
  if (!Array.isArray(messages) || count() > 0) {
    return
  }
  const protocolNames = collectProtocolAndToolHints(
    messages,
    thinkPrefix,
    addFrag,
  )
  for (const toolName of protocolNames) {
    addFrag(
      `${thinkPrefix}{"tool_calls":[{"name":"${toolName}","arguments":{}}]}`,
    )
    addFrag(
      `${thinkPrefix}<tool_call>\n<function=${toolName}>\n</function>\n</tool_call>`,
    )
  }
  if (count() === 0) {
    collectSingleWordHint(messages, thinkPrefix, addFrag)
  }
}

export function buildDraftHintFragments(
  fmt: unknown,
  tools: readonly NormalizedTool[] | null | undefined,
  choice: string | null | undefined,
  messages?: unknown,
  thinkEndTag: string | null = '</think>',
): string[] {
  const thinkPrefix =
    thinkEndTag !== null && thinkEndTag.length > 0 ? `${thinkEndTag}\n\n` : ''
  const fragments: string[] = []
  const seen = new Set<string>()
  const addFrag = (text: string): void => {
    if (text && !seen.has(text)) {
      seen.add(text)
      fragments.push(text)
    }
  }
  const count = (): number => fragments.length
  collectSchemaHintFragments(fmt, thinkPrefix, addFrag, count)
  collectToolHintFragments(tools, choice, thinkPrefix, addFrag)
  collectMessageHintFragments(messages, thinkPrefix, addFrag, count)
  return fragments
}

function validateBasicCompletionFields(body: Record<string, unknown>): {
  model: string | null
  stream: boolean
  cachePrompt: boolean
} {
  const unsupported = Object.keys(body)
    .filter(key => !ALLOWED_REQUEST_KEYS.has(key))
    .toSorted()
  if (unsupported.length > 0) {
    throw new AdapterError(`Unsupported option: ${unsupported[0]!}`)
  }
  if (Object.hasOwn(body, 'user') && typeof body['user'] !== 'string') {
    throw new AdapterError('user must be a string')
  }
  let model: string | null = null
  if (Object.hasOwn(body, 'model')) {
    const rawModel = body['model']
    if (
      typeof rawModel !== 'string' ||
      rawModel.trim().length === 0 ||
      rawModel.length > 256
    ) {
      throw new AdapterError(
        'model must be a non-empty string of at most 256 characters',
      )
    }
    model = rawModel
  }
  const n = Object.hasOwn(body, 'n') ? body['n'] : 1
  if (!Number.isInteger(n) || n !== 1) {
    throw new AdapterError('Only n=1 is supported')
  }
  if (Object.hasOwn(body, 'stream') && typeof body['stream'] !== 'boolean') {
    throw new AdapterError('stream must be a boolean')
  }
  if (
    Object.hasOwn(body, 'cache_prompt') &&
    typeof body['cache_prompt'] !== 'boolean'
  ) {
    throw new AdapterError('cache_prompt must be a boolean')
  }
  return {
    model,
    stream: body['stream'] === true,
    cachePrompt: body['cache_prompt'] !== false,
  }
}

function readFiniteParam(
  body: Record<string, unknown>,
  key: string,
  fallback: number,
  min: number,
  max: number,
  message: string,
  exclusiveMin = false,
): number {
  const value = Object.hasOwn(body, key) ? body[key] : fallback
  const belowMin = exclusiveMin
    ? !isFiniteNumber(value) || value <= min
    : !isFiniteNumber(value) || value < min
  if (belowMin || (value as number) > max) {
    throw new AdapterError(message)
  }
  return value as number
}

function readTopKParam(
  body: Record<string, unknown>,
  temperature: number,
  vocabSize: number,
): number {
  const rawTopK = body['top_k']
  const topK =
    rawTopK === undefined || rawTopK === null
      ? temperature > 0
        ? 40
        : 1
      : rawTopK
  if (
    !Number.isInteger(topK) ||
    (topK as number) < 1 ||
    (topK as number) > vocabSize
  ) {
    throw new AdapterError(`top_k must be an integer from 1 to ${vocabSize}`)
  }
  return topK as number
}

function readSeedParam(body: Record<string, unknown>): number | null {
  const seed = Object.hasOwn(body, 'seed') ? body['seed'] : null
  if (seed === null) {
    return null
  }
  if (
    !Number.isInteger(seed) ||
    (seed as number) < 0 ||
    (seed as number) > MAX_UINT32
  ) {
    throw new AdapterError('seed must be an unsigned 32-bit integer')
  }
  return seed as number
}

function validateSamplerParams(
  body: Record<string, unknown>,
  vocabSize: number,
): SamplerParams {
  const temperature = readFiniteParam(
    body,
    'temperature',
    0,
    0,
    2,
    'temperature must be between 0 and 2',
  )
  const topP = readFiniteParam(
    body,
    'top_p',
    1,
    0,
    1,
    'top_p must be greater than 0 and at most 1',
    true,
  )
  const topK = readTopKParam(body, temperature, vocabSize)
  const presencePenalty = readFiniteParam(
    body,
    'presence_penalty',
    0,
    -2,
    2,
    'presence_penalty must be between -2 and 2',
  )
  const frequencyPenalty = readFiniteParam(
    body,
    'frequency_penalty',
    0,
    -2,
    2,
    'frequency_penalty must be between -2 and 2',
  )
  const seed = readSeedParam(body)
  return {
    temperature,
    top_p: topP,
    top_k: topK,
    presence_penalty: presencePenalty,
    frequency_penalty: frequencyPenalty,
    seed,
  }
}

function validateStopSequences(stop: unknown): string[] {
  if (stop === null || stop === undefined) {
    return []
  }
  if (typeof stop === 'string' && stop.length > 0) {
    return [stop]
  }
  if (
    Array.isArray(stop) &&
    stop.length <= 4 &&
    stop.every(
      (item): item is string => typeof item === 'string' && item.length > 0,
    )
  ) {
    return stop
  }
  throw new AdapterError(
    'stop must be a non-empty string or an array of up to four non-empty strings',
  )
}

function validateStreamOptions(streamOptions: unknown): boolean {
  if (streamOptions === null || streamOptions === undefined) {
    return false
  }
  if (
    !isRecord(streamOptions) ||
    Object.keys(streamOptions).some(key => key !== 'include_usage')
  ) {
    throw new AdapterError('stream_options.include_usage must be a boolean')
  }
  const includeUsage = Object.hasOwn(streamOptions, 'include_usage')
    ? streamOptions['include_usage']
    : false
  if (typeof includeUsage !== 'boolean') {
    throw new AdapterError('stream_options.include_usage must be a boolean')
  }
  return includeUsage
}

function validateRequestResponseFormat(
  rawFormat: unknown,
  tools: readonly NormalizedTool[],
  toolChoice: string,
): ResponseFormat | null {
  if (rawFormat === null || rawFormat === undefined) {
    return null
  }
  if (
    !isRecord(rawFormat) ||
    (rawFormat['type'] !== 'text' &&
      rawFormat['type'] !== 'json_object' &&
      rawFormat['type'] !== 'json_schema')
  ) {
    throw new AdapterError(
      'Supported response formats are text, json_object, and json_schema',
    )
  }
  if (rawFormat['type'] === 'text') {
    return null
  }
  if (tools.length > 0 && toolChoice !== 'none') {
    throw new AdapterError('response_format and tools cannot be combined')
  }
  return rawFormat as ResponseFormat
}

export function validateCompletionBody(
  body: unknown,
  vocabSize: number = VOCAB,
): ValidatedCompletionBody {
  if (!isRecord(body)) {
    throw new AdapterError('Request body must be a JSON object')
  }
  const { model, stream, cachePrompt } = validateBasicCompletionFields(body)
  const params = validateSamplerParams(body, vocabSize)
  const stopSequences = validateStopSequences(body['stop'])
  const includeUsage = validateStreamOptions(body['stream_options'])
  const tools = normalizeTools(body['tools'])
  const rawChoice = Object.hasOwn(body, 'tool_choice')
    ? body['tool_choice']
    : 'auto'
  const toolChoice = normalizeToolChoice(tools, rawChoice)
  if (
    Object.hasOwn(body, 'parallel_tool_calls') &&
    typeof body['parallel_tool_calls'] !== 'boolean'
  ) {
    throw new AdapterError('parallel_tool_calls must be a boolean')
  }
  const parallelToolCalls = Object.hasOwn(body, 'parallel_tool_calls')
    ? (body['parallel_tool_calls'] as boolean)
    : true
  const responseFormat = validateRequestResponseFormat(
    body['response_format'],
    tools,
    toolChoice,
  )
  const hasMaxCompletionTokens = Object.hasOwn(body, 'max_completion_tokens')
  const hasMaxTokens =
    hasMaxCompletionTokens || Object.hasOwn(body, 'max_tokens')
  const rawMaxTokens = hasMaxCompletionTokens
    ? body['max_completion_tokens']
    : body['max_tokens']
  return {
    messages: body['messages'],
    model,
    stream,
    cachePrompt,
    params,
    stopSequences,
    includeUsage,
    tools,
    toolChoice,
    parallelToolCalls,
    responseFormat,
    hasMaxTokens,
    rawMaxTokens,
  }
}

export function resolveCompletionBudget(
  validated: Pick<ValidatedCompletionBody, 'hasMaxTokens' | 'rawMaxTokens'>,
  promptTokenCount: number,
  context: number,
): number {
  const remaining = context - promptTokenCount + 1
  if (remaining < 1) {
    throw new AdapterError(
      `Prompt uses ${promptTokenCount} tokens; the ${context}-token context leaves 0 tokens for completion`,
      400,
      'context_length_exceeded',
    )
  }
  const requested = validated.hasMaxTokens ? validated.rawMaxTokens : remaining
  if (!Number.isInteger(requested) || (requested as number) < 1) {
    throw new AdapterError('max_tokens must be a positive integer')
  }
  const count = requested as number
  if (count > remaining) {
    throw new AdapterError(
      `Prompt uses ${promptTokenCount} tokens; ${remaining} tokens remain, but the request asks for ${count}`,
      400,
      'context_length_exceeded',
    )
  }
  return count
}

export function stripThinking(
  rawText: string,
  promptOpensThink: boolean,
  thinkEndTag: string | null = '</think>',
): readonly [string, boolean] {
  if (!promptOpensThink || thinkEndTag === null || thinkEndTag.length === 0) {
    return [rawText, true]
  }
  const idx = rawText.indexOf(thinkEndTag)
  if (idx < 0) {
    return ['', false]
  }
  return [rawText.slice(idx + thinkEndTag.length).replace(/^\n+/, ''), true]
}

export function stripJsonFence(text: string): string {
  const candidate = text.trim()
  if (candidate.startsWith('```json') && candidate.endsWith('```')) {
    return candidate.slice(7, -3).trim()
  }
  return text
}

export function parseAndValidateJsonOutput(
  text: string,
  fmt: ResponseFormat,
): ValidatedJsonOutput {
  const unwrapped = stripJsonFence(text)
  let parsed: unknown
  try {
    parsed = JSON.parse(unwrapped)
  } catch {
    throw new AdapterError(
      'Guest did not produce a complete JSON object',
      502,
      'invalid_model_output',
    )
  }
  if (!isRecord(parsed)) {
    throw new AdapterError(
      'Guest JSON output is not an object',
      502,
      'invalid_model_output',
    )
  }
  if (fmt.type === 'json_schema') {
    const envelope = fmt.json_schema
    const schema = isRecord(envelope) ? envelope['schema'] : null
    if (!isRecord(schema) || !validateSchema(parsed, schema)) {
      throw new AdapterError(
        'Guest JSON output does not match the requested schema',
        502,
        'invalid_model_output',
      )
    }
  }
  return { text: unwrapped, parsed }
}

export function parseToolCallOutput(
  call: unknown,
  tools: readonly NormalizedTool[],
  choice: string,
): ParsedToolCallOutput {
  if (!isRecord(call)) {
    throw new AdapterError(
      'Tokenizer returned malformed tool call data',
      502,
      'invalid_model_output',
    )
  }
  const fn = isRecord(call['function']) ? call['function'] : call
  const name = fn['name']
  if (choice !== 'auto' && choice !== 'required' && name !== choice) {
    throw new AdapterError(
      'Guest called a different function than requested',
      502,
      'invalid_model_output',
    )
  }
  const matchedTool =
    typeof name === 'string'
      ? tools.find(tool => tool.function.name === name)
      : undefined
  if (matchedTool === undefined) {
    throw new AdapterError(
      'Guest called an undeclared function',
      502,
      'invalid_model_output',
    )
  }
  const rawArguments = fn['arguments']
  let parsedArguments: unknown
  if (typeof rawArguments === 'string') {
    try {
      parsedArguments = JSON.parse(rawArguments)
    } catch {
      throw new AdapterError(
        'Guest tool arguments are not valid JSON',
        502,
        'invalid_model_output',
      )
    }
  } else {
    parsedArguments = rawArguments
  }
  if (!isRecord(parsedArguments)) {
    throw new AdapterError(
      'Tokenizer returned malformed tool call data',
      502,
      'invalid_model_output',
    )
  }
  const schemaValid = validateSchema(
    parsedArguments,
    matchedTool.function.parameters,
  )
  if (!schemaValid && matchedTool.function.strict) {
    throw new AdapterError(
      'Guest tool arguments do not match the declared schema',
      502,
      'invalid_model_output',
    )
  }
  const argumentsText =
    typeof rawArguments === 'string'
      ? rawArguments
      : JSON.stringify(parsedArguments)
  return {
    name: matchedTool.function.name,
    arguments: parsedArguments,
    argumentsText,
    schemaValid,
  }
}
