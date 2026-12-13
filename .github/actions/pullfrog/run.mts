import { randomUUID } from 'node:crypto'
import {
  appendFileSync,
  lstatSync,
  readFileSync,
  realpathSync,
  statSync,
} from 'node:fs'
import { dirname, isAbsolute, relative, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import {
  formatProofBadge,
  parseInferenceProof,
  readProofFromHeaders,
} from '../../../src/proof.mts'
import type { InferenceProof } from '../../../src/proof.mts'

const DEFAULT_BASE_URL = 'http://127.0.0.1:8402/v1'
const DEFAULT_API_KEY = 'local'
const DEFAULT_MODEL = 'llama-server'
const DEFAULT_MAX_OUTPUT = 1024
const DEFAULT_TIMEOUT_MS = 12 * 60_000
const MAX_TURNS = 12

interface JsonSchema {
  type?: string | string[]
  const?: unknown
  enum?: unknown[]
  required?: string[]
  properties?: Record<string, JsonSchema>
  additionalProperties?: boolean | JsonSchema
  pattern?: string
  minLength?: number
  maxLength?: number
  minimum?: number
  maximum?: number
  exclusiveMinimum?: number
  exclusiveMaximum?: number
  items?: JsonSchema
  minItems?: number
  maxItems?: number
  allOf?: JsonSchema[]
  anyOf?: JsonSchema[]
  oneOf?: JsonSchema[]
  description?: string
}

interface ToolDefinition {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: Record<string, unknown>
  }
}

interface ToolCall {
  id: string
  type: 'function'
  function: {
    name: string
    arguments: string
  }
}

type ChatMessage =
  | { role: 'user'; content: string }
  | { role: 'assistant'; content: string | null; tool_calls?: ToolCall[] }
  | { role: 'tool'; tool_call_id: string; content: string }

interface CompletionTurn {
  content: string
  finishReason: string
  proof?: InferenceProof | undefined
  toolCalls: ToolCall[]
}

const TIMEOUT_UNITS: Record<string, number> = {
  ms: 1,
  s: 1000,
  m: 60_000,
  h: 3_600_000,
}

/**
 * Parse a duration input such as `12m`, `3m`, or `60s` into milliseconds.
 */
export function parseTimeoutMs(raw: string | undefined): number {
  const trimmed = raw?.trim()
  if (!trimmed) {
    return DEFAULT_TIMEOUT_MS
  }
  const match = /^(\d+(?:\.\d+)?)\s*(ms|s|m|h)?$/i.exec(trimmed)
  if (!match) {
    throw new Error(`Invalid timeout format: ${trimmed}`)
  }
  const value = Number(match[1])
  const unit = (match[2] ?? 's').toLowerCase()
  const ms = Math.ceil(value * TIMEOUT_UNITS[unit]!)
  if (!Number.isSafeInteger(ms) || ms <= 0) {
    throw new Error(`Timeout must be a positive duration: ${trimmed}`)
  }
  return ms
}

function parsePositiveInt(
  raw: string | undefined,
  fallback: number,
  name: string,
): number {
  const trimmed = raw?.trim()
  if (!trimmed) {
    return fallback
  }
  const parsed = Number(trimmed)
  if (!Number.isSafeInteger(parsed) || parsed <= 0) {
    throw new Error(`${name} must be a positive integer, got: ${trimmed}`)
  }
  return parsed
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function isInsideRoot(realRoot: string, realTarget: string): boolean {
  const rel = relative(realRoot, realTarget)
  return rel !== '..' && !rel.startsWith('../') && !isAbsolute(rel)
}

function findExistingAncestor(candidate: string): string {
  let current = candidate
  while (true) {
    const info = lstatSync(current, { throwIfNoEntry: false })
    if (info !== undefined) {
      return current
    }
    const parent = dirname(current)
    if (parent === current) {
      return current
    }
    current = parent
  }
}

function resolveWorkspaceFile(
  workspaceRoot: string,
  realRoot: string,
  rawPath: string,
):
  | { kind: 'ok'; realPath: string }
  | { kind: 'missing' }
  | { kind: 'denied'; reason: string } {
  if (!rawPath || rawPath.includes('\0')) {
    return { kind: 'denied', reason: 'path must be a non-empty string' }
  }
  const candidate = resolve(workspaceRoot, rawPath)
  const lexical = relative(workspaceRoot, candidate)
  if (
    lexical === '' ||
    lexical === '..' ||
    lexical.startsWith('../') ||
    isAbsolute(lexical)
  ) {
    return { kind: 'denied', reason: 'path escapes workspace root' }
  }
  const ancestor = findExistingAncestor(candidate)
  const realAncestor = realpathSync(ancestor)
  if (!isInsideRoot(realRoot, realAncestor)) {
    return { kind: 'denied', reason: 'path resolves outside workspace root' }
  }
  const info = lstatSync(candidate, { throwIfNoEntry: false })
  if (info === undefined) {
    return { kind: 'missing' }
  }
  const realTarget = realpathSync(candidate)
  if (!isInsideRoot(realRoot, realTarget)) {
    return { kind: 'denied', reason: 'symlink resolves outside workspace root' }
  }
  if (!statSync(realTarget).isFile()) {
    return { kind: 'denied', reason: 'path is not a regular file' }
  }
  return { kind: 'ok', realPath: realTarget }
}

function executeReadTool(
  args: Record<string, unknown>,
  workspaceRoot: string,
  realRoot: string,
): string {
  const rawPath =
    typeof args['path'] === 'string'
      ? args['path']
      : typeof args['filePath'] === 'string'
        ? args['filePath']
        : undefined
  if (rawPath === undefined) {
    return 'Error: read requires a string "path" argument.'
  }
  const resolved = resolveWorkspaceFile(workspaceRoot, realRoot, rawPath)
  if (resolved.kind === 'denied') {
    return `Error: access denied for ${rawPath}: ${resolved.reason}`
  }
  if (resolved.kind === 'missing') {
    // Match Aiah's OpenCode tool-trace missing envelope while preserving ENOENT text.
    return JSON.stringify({
      error: {
        type: 'tool.execution',
        message: `File not found: ${rawPath}\n\nError: ENOENT: file not found: ${rawPath}`,
      },
      content: [],
    })
  }
  const content = readFileSync(resolved.realPath, 'utf8')
  return `<path>${rawPath}</path>\n<type>file</type>\n${content}`
}

function deepEqual(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) {
    return true
  }
  if (typeof left !== typeof right || left === null || right === null) {
    return false
  }
  if (Array.isArray(left) && Array.isArray(right)) {
    return (
      left.length === right.length &&
      left.every((item, index) => deepEqual(item, right[index]))
    )
  }
  if (isPlainRecord(left) && isPlainRecord(right)) {
    const keys = Object.keys(left)
    return (
      keys.length === Object.keys(right).length &&
      keys.every(
        key => Object.hasOwn(right, key) && deepEqual(left[key], right[key]),
      )
    )
  }
  return false
}

function matchesJsonType(value: unknown, typeName: string): boolean {
  switch (typeName) {
    case 'null':
      return value === null
    case 'boolean':
      return typeof value === 'boolean'
    case 'string':
      return typeof value === 'string'
    case 'number':
      return typeof value === 'number' && Number.isFinite(value)
    case 'integer':
      return typeof value === 'number' && Number.isInteger(value)
    case 'array':
      return Array.isArray(value)
    case 'object':
      return isPlainRecord(value)
    default:
      return false
  }
}

function validateString(
  value: string,
  schema: JsonSchema,
  path: string,
): string[] {
  const errors: string[] = []
  const length = [...value].length
  if (schema.minLength !== undefined && length < schema.minLength) {
    errors.push(`${path} length ${length} is less than ${schema.minLength}`)
  }
  if (schema.maxLength !== undefined && length > schema.maxLength) {
    errors.push(`${path} length ${length} exceeds ${schema.maxLength}`)
  }
  if (schema.pattern !== undefined) {
    const regex = new RegExp(schema.pattern)
    if (!regex.test(value)) {
      errors.push(`${path} does not match pattern ${schema.pattern}`)
    }
  }
  return errors
}

function validateNumber(
  value: number,
  schema: JsonSchema,
  path: string,
): string[] {
  const errors: string[] = []
  if (schema.minimum !== undefined && value < schema.minimum) {
    errors.push(`${path} is less than minimum ${schema.minimum}`)
  }
  if (schema.maximum !== undefined && value > schema.maximum) {
    errors.push(`${path} exceeds maximum ${schema.maximum}`)
  }
  if (
    schema.exclusiveMinimum !== undefined &&
    value <= schema.exclusiveMinimum
  ) {
    errors.push(`${path} must be > ${schema.exclusiveMinimum}`)
  }
  if (
    schema.exclusiveMaximum !== undefined &&
    value >= schema.exclusiveMaximum
  ) {
    errors.push(`${path} must be < ${schema.exclusiveMaximum}`)
  }
  return errors
}

function validateObject(
  record: Record<string, unknown>,
  schema: JsonSchema,
  path: string,
): string[] {
  const errors: string[] = []
  for (const key of schema.required ?? []) {
    if (!Object.hasOwn(record, key)) {
      errors.push(`${path}.${key} is required`)
    }
  }
  const properties = schema.properties ?? {}
  for (const [key, propValue] of Object.entries(record)) {
    const propPath = `${path}.${key}`
    if (Object.hasOwn(properties, key)) {
      errors.push(...validateSchema(propValue, properties[key]!, propPath))
      continue
    }
    if (schema.additionalProperties === false) {
      errors.push(`${propPath} is not allowed`)
    } else if (isPlainRecord(schema.additionalProperties)) {
      errors.push(
        ...validateSchema(propValue, schema.additionalProperties, propPath),
      )
    }
  }
  return errors
}

function validateArray(
  items: unknown[],
  schema: JsonSchema,
  path: string,
): string[] {
  const errors: string[] = []
  if (schema.minItems !== undefined && items.length < schema.minItems) {
    errors.push(`${path} has fewer than ${schema.minItems} items`)
  }
  if (schema.maxItems !== undefined && items.length > schema.maxItems) {
    errors.push(`${path} has more than ${schema.maxItems} items`)
  }
  if (schema.items) {
    for (const [index, item] of items.entries()) {
      errors.push(...validateSchema(item, schema.items, `${path}[${index}]`))
    }
  }
  return errors
}

function validateCombinators(
  value: unknown,
  schema: JsonSchema,
  path: string,
): string[] {
  const errors: string[] = []
  for (const sub of schema.allOf ?? []) {
    errors.push(...validateSchema(value, sub, path))
  }
  if (
    schema.anyOf &&
    !schema.anyOf.some(sub => !validateSchema(value, sub).length)
  ) {
    errors.push(`${path} did not match anyOf schema`)
  }
  if (schema.oneOf) {
    const matches = schema.oneOf.filter(
      sub => validateSchema(value, sub).length === 0,
    ).length
    if (matches !== 1) {
      errors.push(`${path} matched ${matches} oneOf schemas (expected 1)`)
    }
  }
  return errors
}

/**
 * Validate a parsed JSON value against a lightweight draft-07 JSON Schema.
 */
export function validateSchema(
  value: unknown,
  schema: JsonSchema,
  path = '$',
): string[] {
  const errors: string[] = []
  if (schema.type !== undefined) {
    const allowed = Array.isArray(schema.type) ? schema.type : [schema.type]
    if (!allowed.some(typeName => matchesJsonType(value, typeName))) {
      return [`${path} expected type ${allowed.join(' | ')}`]
    }
  }
  if (schema.const !== undefined && !deepEqual(value, schema.const)) {
    errors.push(`${path} must equal ${JSON.stringify(schema.const)}`)
  }
  if (
    schema.enum !== undefined &&
    !schema.enum.some(candidate => deepEqual(value, candidate))
  ) {
    errors.push(`${path} must be one of ${JSON.stringify(schema.enum)}`)
  }
  if (typeof value === 'string') {
    errors.push(...validateString(value, schema, path))
  } else if (typeof value === 'number') {
    errors.push(...validateNumber(value, schema, path))
  } else if (Array.isArray(value)) {
    errors.push(...validateArray(value, schema, path))
  } else if (isPlainRecord(value)) {
    errors.push(...validateObject(value, schema, path))
  }
  errors.push(...validateCombinators(value, schema, path))
  return errors
}

function mergeStreamToolCallDelta(
  toolCalls: Map<number, ToolCall>,
  deltaCalls: unknown[],
): void {
  for (const rawDelta of deltaCalls) {
    if (!isPlainRecord(rawDelta)) {
      continue
    }
    const index = typeof rawDelta['index'] === 'number' ? rawDelta['index'] : 0
    const existing = toolCalls.get(index) ?? {
      id: `call_${index}`,
      type: 'function' as const,
      function: { name: '', arguments: '' },
    }
    if (typeof rawDelta['id'] === 'string' && rawDelta['id']) {
      existing.id = rawDelta['id']
    }
    const fn = isPlainRecord(rawDelta['function'])
      ? rawDelta['function']
      : undefined
    if (typeof fn?.['name'] === 'string') {
      existing.function.name += fn['name']
    }
    if (typeof fn?.['arguments'] === 'string') {
      existing.function.arguments += fn['arguments']
    }
    toolCalls.set(index, existing)
  }
}

async function readSseCompletion(response: Response): Promise<CompletionTurn> {
  if (!response.body) {
    throw new Error('OpenAI SSE response had no body.')
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let content = ''
  let finishReason = 'stop'
  let proof = readProofFromHeaders(response.headers)
  const toolCalls = new Map<number, ToolCall>()

  const processEvent = (block: string): boolean => {
    const data = block
      .split(/\r?\n/)
      .filter(line => line.startsWith('data:'))
      .map(line => line.slice(5).replace(/^ /, ''))
      .join('\n')
    if (!data) {
      return false
    }
    if (data === '[DONE]') {
      return true
    }
    const frame = JSON.parse(data) as Record<string, unknown>
    if (typeof frame['x_aiah_proof'] === 'string') {
      const parsed = parseInferenceProof(frame['x_aiah_proof'])
      if (parsed !== null) {
        proof = parsed
      }
    }
    if (isPlainRecord(frame['error'])) {
      const msg = frame['error']['message']
      throw new Error(
        typeof msg === 'string' ? msg : JSON.stringify(frame['error']),
      )
    }
    const choices = frame['choices']
    if (!Array.isArray(choices) || choices.length === 0) {
      return false
    }
    const choice = choices[0] as Record<string, unknown>
    if (typeof choice['finish_reason'] === 'string') {
      finishReason = choice['finish_reason']
    }
    const delta = isPlainRecord(choice['delta']) ? choice['delta'] : undefined
    if (typeof delta?.['content'] === 'string') {
      content += delta['content']
    }
    if (Array.isArray(delta?.['tool_calls'])) {
      mergeStreamToolCallDelta(toolCalls, delta['tool_calls'])
    }
    return false
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) {
      break
    }
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split(/\r?\n\r?\n/)
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      if (processEvent(part)) {
        return {
          content,
          finishReason,
          ...(proof !== undefined ? { proof } : {}),
          toolCalls: [...toolCalls.entries()]
            .toSorted(([a], [b]) => a - b)
            .map(([, call]) => call),
        }
      }
    }
  }
  buffer += decoder.decode()
  if (buffer.trim()) {
    processEvent(buffer)
  }
  return {
    content,
    finishReason,
    ...(proof !== undefined ? { proof } : {}),
    toolCalls: [...toolCalls.entries()]
      .toSorted(([a], [b]) => a - b)
      .map(([, call]) => call),
  }
}

async function readJsonCompletion(response: Response): Promise<CompletionTurn> {
  const headerProof = readProofFromHeaders(response.headers)
  const data = (await response.json()) as Record<string, unknown>
  if (isPlainRecord(data['error'])) {
    const msg = data['error']['message']
    throw new Error(
      typeof msg === 'string' ? msg : JSON.stringify(data['error']),
    )
  }
  const choices = data['choices']
  if (!Array.isArray(choices) || choices.length === 0) {
    throw new Error('OpenAI response did not include any choices.')
  }
  const choice = choices[0] as Record<string, unknown>
  const message = isPlainRecord(choice['message']) ? choice['message'] : {}
  const rawCalls = Array.isArray(message['tool_calls'])
    ? (message['tool_calls'] as ToolCall[])
    : []
  const proof =
    headerProof ??
    (typeof data['x_aiah_proof'] === 'string'
      ? (parseInferenceProof(data['x_aiah_proof']) ?? undefined)
      : undefined)
  return {
    content: typeof message['content'] === 'string' ? message['content'] : '',
    finishReason:
      typeof choice['finish_reason'] === 'string'
        ? choice['finish_reason']
        : 'stop',
    ...(proof !== undefined ? { proof } : {}),
    toolCalls: rawCalls,
  }
}

async function requestCompletion(
  baseUrl: string,
  apiKey: string,
  body: Record<string, unknown>,
  signal: AbortSignal,
): Promise<CompletionTurn> {
  const headers: Record<string, string> = {
    'content-type': 'application/json',
  }
  if (apiKey) {
    headers['authorization'] = `Bearer ${apiKey}`
  }
  const response = await fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`OpenAI request failed (${response.status}): ${detail}`)
  }
  const contentType = response.headers.get('content-type') ?? ''
  return contentType.includes('text/event-stream')
    ? readSseCompletion(response)
    : readJsonCompletion(response)
}

function resolvePrompt(env: NodeJS.ProcessEnv, workspaceRoot: string): string {
  const inline = env['INPUT_PROMPT']
  if (inline !== undefined && inline.trim() !== '') {
    return inline
  }
  const file = env['INPUT_PROMPT_FILE']?.trim()
  if (file) {
    const text = readFileSync(resolve(workspaceRoot, file), 'utf8')
    if (text.trim() === '') {
      throw new Error(`Prompt file is empty: ${file}`)
    }
    return text
  }
  throw new Error('Provide either prompt or prompt_file.')
}

function buildTools(
  prompt: string,
  outputSchema: JsonSchema | undefined,
  env: NodeJS.ProcessEnv,
): ToolDefinition[] {
  const hasSchema = outputSchema !== undefined
  const mentionsOutputTool = /\bpullfrog_set_output\b/.test(prompt)
  const mentionsRead =
    env['PULLFROG_TOOL_SMOKE'] === 'true' ||
    /\b(?:use\s+read|read\s+tool|with\s+the\s+read)\b/i.test(prompt)
  const tools: ToolDefinition[] = []
  if (hasSchema || mentionsRead || mentionsOutputTool) {
    tools.push({
      type: 'function',
      function: {
        name: 'read',
        description: 'Read a UTF-8 file relative to the workspace root.',
        parameters: {
          type: 'object',
          properties: {
            path: {
              type: 'string',
              description: 'Path to the file to read.',
            },
          },
          required: ['path'],
          additionalProperties: false,
        },
      },
    })
  }
  if (hasSchema || mentionsOutputTool) {
    tools.push({
      type: 'function',
      function: {
        name: 'pullfrog_set_output',
        description: 'Record the final structured output for the task.',
        parameters: (outputSchema ?? {
          type: 'object',
          properties: { output: { type: 'string' } },
          required: ['output'],
        }) as Record<string, unknown>,
      },
    })
  }
  return tools
}

function writeGitHubOutputField(
  githubOutput: string | undefined,
  name: string,
  value: string,
): void {
  if (!githubOutput) {
    return
  }
  let delimiter = `EOF_${randomUUID().replaceAll('-', '')}`
  while (value.includes(delimiter)) {
    delimiter = `EOF_${randomUUID().replaceAll('-', '')}`
  }
  appendFileSync(
    githubOutput,
    `${name}<<${delimiter}\n${value}\n${delimiter}\n`,
    'utf8',
  )
}

function writeGitHubOutput(
  githubOutput: string | undefined,
  result: string,
  proof?: InferenceProof | undefined,
): void {
  writeGitHubOutputField(githubOutput, 'result', result)
  if (proof !== undefined) {
    writeGitHubOutputField(githubOutput, 'proof', proof.rawHeader)
    writeGitHubOutputField(githubOutput, 'proof_badge', formatProofBadge(proof))
  }
}

function parseOutputSchema(raw: string | undefined): JsonSchema | undefined {
  const trimmed = raw?.trim()
  if (!trimmed) {
    return undefined
  }
  const parsed: unknown = JSON.parse(trimmed)
  if (!isPlainRecord(parsed)) {
    throw new Error('output_schema must be a JSON object.')
  }
  return parsed as JsonSchema
}

function handleToolCall(
  call: ToolCall,
  workspaceRoot: string,
  realRoot: string,
  outputSchema: JsonSchema | undefined,
  onSetOutput: (serialized: string) => void,
): string {
  let args: unknown
  try {
    args = JSON.parse(call.function.arguments || '{}')
  } catch (error) {
    return `Error: invalid JSON arguments: ${(error as Error).message}`
  }
  if (!isPlainRecord(args)) {
    return 'Error: tool arguments must be a JSON object.'
  }
  if (call.function.name === 'read') {
    return executeReadTool(args, workspaceRoot, realRoot)
  }
  if (call.function.name === 'pullfrog_set_output') {
    const schema: JsonSchema = outputSchema ?? {
      type: 'object',
      properties: { output: { type: 'string' } },
      required: ['output'],
    }
    const errors = validateSchema(args, schema)
    if (errors.length > 0) {
      return `Validation error: ${errors.join('; ')}`
    }
    onSetOutput(JSON.stringify(args))
    return 'Output recorded.'
  }
  return `Error: unknown tool: ${call.function.name}`
}

function loadActionConfig(env: NodeJS.ProcessEnv) {
  const workspaceRoot = resolve(
    env['INPUT_CWD']?.trim() ||
      env['GITHUB_WORKSPACE']?.trim() ||
      process.cwd(),
  )
  const realRoot = realpathSync(workspaceRoot)
  const prompt = resolvePrompt(env, workspaceRoot)
  const outputSchema = parseOutputSchema(env['INPUT_OUTPUT_SCHEMA'])
  const timeoutMs = parseTimeoutMs(env['INPUT_TIMEOUT'])
  const baseUrl = (
    env['INPUT_ENDPOINT']?.trim() ||
    env['OPENAI_COMPATIBLE_BASE_URL']?.trim() ||
    DEFAULT_BASE_URL
  ).replace(/\/+$/, '')
  const apiKey = env['OPENAI_COMPATIBLE_API_KEY'] ?? DEFAULT_API_KEY
  const model = env['OPENAI_COMPATIBLE_MODEL']?.trim() || DEFAULT_MODEL
  const maxOutput = parsePositiveInt(
    env['OPENAI_COMPATIBLE_MAX_OUTPUT'],
    DEFAULT_MAX_OUTPUT,
    'OPENAI_COMPATIBLE_MAX_OUTPUT',
  )
  return {
    workspaceRoot,
    realRoot,
    prompt,
    outputSchema,
    timeoutMs,
    baseUrl,
    apiKey,
    model,
    maxOutput,
    tools: buildTools(prompt, outputSchema, env),
  }
}

function formatTurnSummary(
  turn: number,
  reply: {
    finishReason: string
    proof?: InferenceProof | undefined
    toolCalls: readonly unknown[]
  },
): string {
  const proofSuffix =
    reply.proof !== undefined ? ` proof="${formatProofBadge(reply.proof)}"` : ''
  return `[pullfrog] turn=${turn} finish_reason=${reply.finishReason} tool_calls=${reply.toolCalls.length}${proofSuffix}`
}

/**
 * Execute the inlined Pullfrog OpenAI-compatible agent loop.
 */
export async function runPullfrogAction(
  env: NodeJS.ProcessEnv = process.env,
): Promise<string> {
  const config = loadActionConfig(env)
  const messages: ChatMessage[] = [{ role: 'user', content: config.prompt }]
  const signal = AbortSignal.timeout(config.timeoutMs)

  let recordedOutput: string | undefined
  let finalText = ''
  let completed = false
  let lastProof: InferenceProof | undefined

  for (let turn = 1; turn <= MAX_TURNS; turn++) {
    const requestBody: Record<string, unknown> = {
      model: config.model,
      messages,
      max_tokens: config.maxOutput,
      stream: true,
    }
    if (config.tools.length > 0) {
      requestBody['tools'] = config.tools
      requestBody['tool_choice'] = 'auto'
    }
    const reply = await requestCompletion(
      config.baseUrl,
      config.apiKey,
      requestBody,
      signal,
    )
    if (reply.proof !== undefined) {
      lastProof = reply.proof
    }
    console.log(formatTurnSummary(turn, reply))
    if (reply.toolCalls.length === 0) {
      finalText = reply.content
      completed = true
      break
    }
    messages.push({
      role: 'assistant',
      content: reply.content || null,
      tool_calls: reply.toolCalls,
    })
    for (const call of reply.toolCalls) {
      const toolResult = handleToolCall(
        call,
        config.workspaceRoot,
        config.realRoot,
        config.outputSchema,
        serialized => {
          recordedOutput = serialized
        },
      )
      messages.push({
        role: 'tool',
        tool_call_id: call.id,
        content: toolResult,
      })
    }
  }

  if (config.outputSchema !== undefined && recordedOutput === undefined) {
    throw new Error(
      'Model finished without calling pullfrog_set_output with valid schema output.',
    )
  }
  if (!completed && recordedOutput === undefined) {
    throw new Error(`Model did not finish within ${MAX_TURNS} turns.`)
  }
  const result = recordedOutput ?? finalText
  if (finalText.trim()) {
    console.log(finalText)
  } else if (result) {
    console.log(result)
  }
  writeGitHubOutput(env['GITHUB_OUTPUT'], result, lastProof)
  return result
}

const entry = process.argv[1]
if (entry && import.meta.url === pathToFileURL(realpathSync(entry)).href) {
  await runPullfrogAction()
}
