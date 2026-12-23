/**
 * @file Loopback shim server. Serves both wire formats llama-server does over
 *   any registry backend: the Anthropic Messages routes, so an
 *   Anthropic-speaking agent — Claude Code via ANTHROPIC_BASE_URL — runs
 *   against local inference with no key, and the OpenAI chat-completions
 *   routes, so anything pointed at an OpenAI base URL sees aiah as the
 *   llama-server it would otherwise talk to. Node-only. The backend is
 *   selected once at startup through the normal registry precedence; each
 *   request clones a fresh session and prompts the flattened conversation with
 *   decoding pinned greedy, then replies as one JSON object or as that
 *   format's SSE sequence. Loopback binding is asserted, mirroring the
 *   llama-server doctrine: the shim never listens on a routable interface.
 */

import { once } from 'node:events'
import { createHash, randomUUID } from 'node:crypto'
import { createServer } from 'node:http'

import { errorMessage } from '../_pulk/errors/message.mts'

import { readEnvBackend, selectBackend } from '../backends/registry.mts'
import { awaitCancellable } from '../cancellation.mts'
import { readJsonResponse } from '../json/response.mts'
import {
  parseInferenceProof,
  PROOF_OF_INFERENCE_HEADER_NAME,
  readProofFromHeaders,
  type InferenceProof,
} from '../proof.mts'
import { createWithFallback } from '../session.mts'
import {
  createLlamaServerBackend,
  LlamaCompletionError,
  LlamaRequestError,
} from '../backends/llama-server.mts'
import {
  STREAM_ABORTED,
  awaitStreamValue,
  consumeStream,
  mergeStreamChunk,
} from '../stream.mts'
import { destroySession } from '../model/index.mts'
import { replyToMessage, toBackendMessages } from './anthropic.mts'
import type {
  AnthropicMessageResult,
  AnthropicToolUseBlock,
} from './anthropic.mts'
import {
  anthropicToNativeOpenAiRequest,
  hasAnthropicToolHistory,
  nativeCompletionToAnthropicMessage,
  nativeStreamCallsToAnthropicMessage,
} from './anthropic-native.mts'
import {
  buildChatCompletionChunks,
  chatChunkEnvelope,
  chatRoleFrame,
  openStreamChoice,
  toStopSequences,
  openAiToBackendMessages,
  flattenOpenAiContent,
  replyToChatCompletion,
  toModelList,
} from './openai.mts'
import { estimateTokens, newId } from './protocol.mts'
import {
  anthropicMessageStartFrame,
  anthropicTextDeltaFrame,
  anthropicTextStartFrame,
  buildSseFrames,
  type SseFrame,
} from './sse.mts'
import type { IncomingMessage, Server, ServerResponse } from 'node:http'
import type { BackendName, AiahBackend } from '../backends/types.mts'
import type { LanguageModelLike, Message, SessionLike } from '../types.mts'
import type { AnthropicMessagesRequest } from './anthropic.mts'
import type {
  OpenAiChatCompletion,
  OpenAiChatRequest,
  OpenAiToolChoice,
} from './openai.mts'

const DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
export const AIAH_LLAMA_NATIVE_TOOLS_ENV_VAR = 'AIAH_LLAMA_NATIVE_TOOLS'
export const AIAH_TOOL_TRACE_ENV_VAR = 'AIAH_TOOL_TRACE'

const LOOPBACK_HOSTNAMES = new Set(['::1', '127.0.0.1', 'localhost'])

const MS_PER_SECOND = 1000

/**
 * Which error envelope a route answers with. The two formats disagree: an
 * Anthropic client reads `{type: "error", error: {...}}`, an OpenAI one reads
 * `{error: {code, message, type}}`.
 */
export type ErrorFormat = 'anthropic' | 'openai'

export interface ShimServerHandle {
  backendName: BackendName
  close(): Promise<void>
  port: number
  url: string
}

export interface ShimServerOptions {
  /**
   * Explicit backend instance. Wins over registry selection; the test injection
   * point.
   */
  backend?: AiahBackend | undefined
  /**
   * Registry backend name passed to selection when no instance is given.
   */
  backendName?: BackendName | undefined
  /**
   * Env source for registry selection, `process.env` by default.
   */
  env?: Record<string, string | undefined> | undefined
  /**
   * Bind hostname, 127.0.0.1 by default. Must be loopback.
   */
  hostname?: string | undefined
  /**
   * Diagnostic line sink. Silent by default; the serve entry wires stderr.
   */
  log?: ((line: string) => void) | undefined
  /**
   * Timeout for backend readiness probes.
   */
  readinessTimeoutMs?: number | undefined
  /**
   * Bind port. 0 by default: the OS picks a free port.
   */
  port?: number | undefined
}

export interface ShimState {
  expectedCompletion?: string | undefined
  factory: LanguageModelLike
  log: (line: string) => void
  /**
   * What `/v1/models` reports and what an OpenAI request that names no model
   * falls back to. The selected backend's name — llama-server serves one
   * model and ignores the field, and so does the shim.
   */
  modelId: string
  nativeChatCompletion?: AiahBackend['nativeChatCompletion'] | undefined
  nativeToolsEnabled?: boolean | undefined
  toolTraceEnabled?: boolean | undefined
  tracedToolCalls?: Set<string> | undefined
  toolTraceSequence?: number | undefined
  readiness: () => Promise<{ available: boolean; reason?: string | undefined }>
}

export interface ShimErrorReply {
  errorType: string
  format: ErrorFormat
  message: string
  retryAfter?: string | undefined
  status: number
}

export class ShimRequestError extends Error {
  errorType: string
  status: number
  constructor(status: number, errorType: string, message: string) {
    super(message)
    this.errorType = errorType
    this.status = status
  }
}

/**
 * The error envelope a path answers with. The OpenAI routes are the
 * chat-completions family and the model list; everything else is Anthropic.
 */
export function errorFormatFor(pathname: string): ErrorFormat {
  return pathname.startsWith('/chat/') ||
    pathname.startsWith('/v1/chat/') ||
    pathname === '/models' ||
    pathname === '/v1/models'
    ? 'openai'
    : 'anthropic'
}

export async function handleChatCompletions(
  state: ShimState,
  body: string,
  response: ServerResponse,
): Promise<void> {
  const request = parseChatCompletionsRequest(body, state.modelId)
  const useNativeTools = usesNativeChatTools(state, request)
  const parsed = useNativeTools ? request : restrictGenericOpenAiTools(request)
  const requestState = withChatRequestLog(state)
  if (state.toolTraceEnabled) {
    logToolResults(state, parsed.messages, requestState.log)
  }
  const messages = openAiToBackendMessages(parsed)
  const promptTokens = estimateTokens(joinContent(messages))
  requestState.log(
    `POST /v1/chat/completions model=${parsed.model} ` +
      `turns=${parsed.messages.length} tools=${parsed.tools?.length ?? 0} ` +
      `stream=${parsed.stream === true} input~${promptTokens}tok` +
      (useNativeTools ? ' transport=native' : ''),
  )
  if (useNativeTools) {
    // llama.cpp supports native function calling on its OpenAI-compatible
    // endpoint; preserve tool schemas and tool_calls as wire data instead of
    // flattening them into Aiah's text-only session protocol.
    // @see https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md
    await handleNativeChatCompletion(
      requestState,
      parsed,
      JSON.stringify(parsed),
      response,
    )
    return
  }
  if (parsed.stream === true) {
    await streamChatResponse(
      requestState,
      parsed,
      messages,
      promptTokens,
      response,
    )
    return
  }
  const { proofHeader, raw, truncated } = await promptOnceWithLimit(
    state,
    messages,
    response,
  )
  const completion = replyToChatCompletion(
    raw,
    truncated ? { ...parsed, tools: [] } : parsed,
    {
      createdAt: nowSeconds(),
      fingerprint: `aiah-${state.modelId}`,
      promptTokens,
    },
  )
  if (truncated) {
    completion.choices[0]!.finish_reason = 'length'
  }
  assertRequiredToolChoice(
    completion.choices[0]!.finish_reason,
    parsed.tool_choice === 'required',
  )
  writeJson(
    response,
    200,
    completion,
    proofHeader === undefined
      ? undefined
      : { [PROOF_OF_INFERENCE_HEADER_NAME]: proofHeader },
  )
  logChatCompletion(requestState, completion)
}

export function withChatRequestLog(state: ShimState): ShimState {
  const requestId = randomUUID()
  return {
    ...state,
    log: line =>
      state.log(`${line.replaceAll(/[\r\n]/g, ' ')} request_id=${requestId}`),
  }
}

/**
 * Log opt-in, content-free tool results for synthetic Pullfrog canaries.
 */
export function logToolResults(
  state: ShimState,
  messages: OpenAiChatRequest['messages'],
  log: ShimState['log'] = state.log,
): void {
  const calls = new Map<
    string,
    { name: string; path?: string; pathHash?: string }
  >()
  for (const message of messages) {
    for (const call of message.tool_calls ?? []) {
      calls.set(call.id, {
        name: call.function.name,
        ...toolPath(call.function.arguments),
      })
    }
    logToolResult(state, message, calls, log)
  }
}

export function toolPathHash(argumentsText: string): { pathHash?: string } {
  const path = toolPath(argumentsText).path
  return path === undefined ? {} : { pathHash: hashToolTraceValue(path) }
}

export function toolPath(argumentsText: string): {
  path?: string
  pathHash?: string
} {
  try {
    const args: unknown = JSON.parse(argumentsText)
    if (args && typeof args === 'object' && !Array.isArray(args)) {
      const path = Reflect.get(args, 'path') ?? Reflect.get(args, 'filePath')
      return typeof path === 'string'
        ? { path, pathHash: hashToolTraceValue(path) }
        : {}
    }
  } catch {
    // The native call validator reports malformed arguments downstream.
  }
  return {}
}

export function logToolResult(
  state: ShimState,
  message: OpenAiChatRequest['messages'][number],
  calls: Map<string, { name: string; path?: string; pathHash?: string }>,
  log: ShimState['log'] = state.log,
): void {
  if (message.role !== 'tool' || !message.tool_call_id) {
    return
  }
  const call = calls.get(message.tool_call_id)
  if (call?.name !== 'read' || !call.pathHash) {
    return
  }
  const seen = state.tracedToolCalls ?? (state.tracedToolCalls = new Set())
  if (seen.has(message.tool_call_id)) {
    return
  }
  seen.add(message.tool_call_id)
  const result =
    typeof message.content === 'string'
      ? message.content
      : Array.isArray(message.content)
        ? flattenOpenAiContent(message.content)
        : (JSON.stringify(message.content) ?? '')
  const outcome = openCodeReadOutcome(result, call.path)
  const sequence = (state.toolTraceSequence ?? 0) + 1
  state.toolTraceSequence = sequence
  log(
    `  -> tool_trace seq=${sequence} call_sha256=${hashToolTraceValue(message.tool_call_id)} ` +
      `tool=read path_sha256=${call.pathHash} outcome=${outcome}`,
  )
}

/**
 * Classify only structured OpenCode read results; prose can be ambiguous.
 *
 * @see https://github.com/anomalyco/opencode/blob/f4e363c8295fa90a03dddc451882fffe8fbce357/packages/opencode/src/tool/read.ts
 * @see https://github.com/anomalyco/opencode/blob/c0ad18b402eb2827fc1ee71c171b1177b3fc02d1/packages/core/src/tool/plugin/read.ts
 */
// oxlint-disable-next-line complexity -- envelope fields are classified together.
export function openCodeReadOutcome(
  result: string,
  expectedPath?: string,
): 'success' | 'missing' | 'unknown' {
  let parsed: unknown
  try {
    parsed = JSON.parse(result)
  } catch {
    return isOpenCodeReadSuccess(result, expectedPath) ? 'success' : 'unknown'
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return 'unknown'
  }
  const record = parsed as Record<string, unknown>
  const nested =
    record['result'] &&
    typeof record['result'] === 'object' &&
    !Array.isArray(record['result'])
      ? (record['result'] as Record<string, unknown>)
      : record
  if (
    nested['isError'] === true ||
    nested['is_error'] === true ||
    nested['error'] != null
  ) {
    return isOpenCodeMissingEnvelope(nested, expectedPath)
      ? 'missing'
      : 'unknown'
  }
  if (nested['content'] !== undefined && Array.isArray(nested['content'])) {
    const text = nested['content']
      .filter(
        (part: unknown) =>
          part &&
          typeof part === 'object' &&
          !Array.isArray(part) &&
          (part as Record<string, unknown>)['type'] === 'text',
      )
      .map((part: Record<string, unknown>) => part['text'])
      .filter((value: unknown): value is string => typeof value === 'string')
      .join('\n')
    return isOpenCodeReadSuccess(text, expectedPath) ? 'success' : 'unknown'
  }
  return 'unknown'
}

// oxlint-disable-next-line complexity -- checks the supported structured error shape.
export function isOpenCodeMissingEnvelope(
  record: Record<string, unknown>,
  path?: string,
): boolean {
  if (
    record['isError'] !== true &&
    record['is_error'] !== true &&
    record['error'] == null
  ) {
    return false
  }
  const content = Array.isArray(record['content'])
    ? record['content']
        .filter(
          (part: unknown) =>
            part &&
            typeof part === 'object' &&
            (part as Record<string, unknown>)['type'] === 'text',
        )
        .map((part: Record<string, unknown>) => part['text'])
        .filter((value: unknown): value is string => typeof value === 'string')
        .join('\n')
    : ''
  const error = record['error']
  const errorRecord =
    error && typeof error === 'object' && !Array.isArray(error)
      ? (error as Record<string, unknown>)
      : undefined
  const text =
    typeof error === 'string'
      ? error
      : typeof errorRecord?.['message'] === 'string'
        ? errorRecord['message']
        : content || ''
  const firstParagraph = text.trim().split(/\n\s*\n/, 1)[0]!
  return (
    path !== undefined &&
    firstParagraph === `File not found: ${path}` &&
    (typeof error !== 'object' || errorRecord?.['type'] === 'tool.execution')
  )
}

export function isOpenCodeReadSuccess(text: string, path?: string): boolean {
  if (path === undefined) {
    return false
  }
  const trimmed = text.trim()
  return (
    trimmed === `Read file ${path}, 0 lines` ||
    (trimmed.startsWith(`Read file ${path}, lines `) &&
      /^Read file .*?, lines \d+-\d+(?:\n|$)/.test(trimmed)) ||
    trimmed.startsWith(`<path>${path}</path>\n<type>file</type>\n`)
  )
}

export function hashToolTraceValue(value: string): string {
  return createHash('sha256').update(value).digest('hex').slice(0, 16)
}

export function usesNativeChatTools(
  state: ShimState,
  request: OpenAiChatRequest,
): boolean {
  return (
    state.nativeToolsEnabled === true &&
    (request.tools?.length ?? 0) > 0 &&
    state.nativeChatCompletion !== undefined
  )
}

export function usesNativeAnthropicTools(
  state: ShimState,
  request: AnthropicMessagesRequest,
): boolean {
  return (
    state.nativeToolsEnabled === true &&
    state.nativeChatCompletion !== undefined &&
    ((request.tools?.length ?? 0) > 0 ||
      hasAnthropicToolHistory(request.messages))
  )
}

export interface NativeCompletionMetadata {
  finishReason: 'length' | 'stop' | 'tool_calls'
  outputTokens: number
  toolNames?: string[] | undefined
}

export interface NativeToolCallDeltaState {
  arguments: string
  id: string
  name: string
}

export interface NativeStreamState {
  toolPolicy: OpenAiToolPolicy
  completionTokens?: number | undefined
  firstOutput: boolean
  semanticPending?: boolean | undefined
  finishReason?: NativeCompletionMetadata['finishReason'] | undefined
  rawOutput: string
  rawText?: string | undefined
  toolCalls: Map<number, NativeToolCallDeltaState>
}

export interface OpenAiToolPolicy {
  names: ReadonlySet<string>
  parallel: boolean
  required: boolean
}

export function openAiToolPolicy(request: OpenAiChatRequest): OpenAiToolPolicy {
  const declared = new Set(request.tools?.map(tool => tool.function.name))
  const parallel = request.parallel_tool_calls !== false
  const choice = request.tool_choice
  // https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
  if (choice === 'none') {
    return { names: new Set(), parallel, required: false }
  }
  if (choice == null || choice === 'auto') {
    return { names: declared, parallel, required: false }
  }
  if (choice === 'required' && declared.size > 0) {
    return { names: declared, parallel, required: true }
  }
  if (typeof choice === 'object' && choice.type === 'function') {
    const name = choice.function?.name
    if (declared.has(name)) {
      return { names: new Set([name]), parallel, required: true }
    }
  }
  if (typeof choice === 'object' && choice.type === 'allowed_tools') {
    return openAiAllowedToolPolicy(choice.allowed_tools, declared, parallel)
  }
  throw new ShimRequestError(
    400,
    'invalid_request_error',
    'tool_choice must refer to declared functions.',
  )
}

export function openAiAllowedToolPolicy(
  allowed: Extract<
    OpenAiToolChoice,
    { type: 'allowed_tools' }
  >['allowed_tools'],
  declared: ReadonlySet<string>,
  parallel: boolean,
): OpenAiToolPolicy {
  if (
    !Array.isArray(allowed?.tools) ||
    (allowed.mode !== 'auto' && allowed.mode !== 'required') ||
    (allowed.mode === 'required' && allowed.tools.length === 0) ||
    !allowed.tools.every(
      tool => tool?.type === 'function' && declared.has(tool.function?.name),
    )
  ) {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'allowed_tools must refer to declared functions.',
    )
  }
  return {
    names: new Set(allowed.tools.map(tool => tool.function.name)),
    parallel,
    required: allowed.mode === 'required',
  }
}

export function restrictGenericOpenAiTools(
  request: OpenAiChatRequest,
): OpenAiChatRequest {
  const policy = openAiToolPolicy(request)
  return {
    ...request,
    tool_choice: policy.required ? 'required' : 'auto',
    tools: request.tools?.filter(tool => policy.names.has(tool.function.name)),
  }
}

export function assertNativeToolSelection(
  finishReason: NativeCompletionMetadata['finishReason'],
  names: string[],
  policy: OpenAiToolPolicy,
): void {
  if (!policy.parallel && names.length > 1) {
    throw new Error(
      'llama-server returned parallel calls when the client disabled them.',
    )
  }
  assertRequiredToolChoice(finishReason, policy.required)
}

export function assertRequiredToolChoice(
  finishReason: NativeCompletionMetadata['finishReason'],
  required: boolean,
): void {
  if (required && finishReason === 'stop') {
    throw new Error('Backend completed without the required tool call.')
  }
}

function resolveUpstreamProofHeader(
  headers: Headers,
  body: Record<string, unknown>,
): Record<string, string> | undefined {
  const proof =
    readProofFromHeaders(headers) ??
    (typeof body['x_aiah_proof'] === 'string'
      ? (parseInferenceProof(body['x_aiah_proof']) ?? undefined)
      : undefined)
  return proof !== undefined
    ? { [PROOF_OF_INFERENCE_HEADER_NAME]: proof.rawHeader }
    : undefined
}

async function writeRemainingChatFrames(
  frames: ReadonlyArray<Record<string, unknown>>,
  includeUsage: boolean,
  session: SessionLike,
  writeFrame: (
    frame: Record<string, unknown>,
    semantic?: boolean,
  ) => Promise<void>,
): Promise<void> {
  const sessionProof = session.lastProof?.()
  const finishIndex = frames.length - (includeUsage ? 2 : 1)
  for (let index = 1; index < frames.length; index++) {
    const frame =
      sessionProof !== undefined && index === frames.length - 1
        ? { ...frames[index]!, x_aiah_proof: sessionProof.rawHeader }
        : frames[index]!
    await writeFrame(frame, index < finishIndex)
  }
}

export async function handleNativeChatCompletion(
  state: ShimState,
  request: OpenAiChatRequest,
  body: string,
  response: ServerResponse,
): Promise<void> {
  const controller = new AbortController()
  const { signal } = controller
  const disconnect = (): void => {
    if (!response.writableEnded) {
      controller.abort(new DOMException('Client disconnected', 'AbortError'))
    }
  }
  response.once('close', disconnect)
  try {
    const nativeRequest = state.nativeChatCompletion
    if (nativeRequest === undefined) {
      throw new Error('Native OpenAI tool forwarding is unavailable.')
    }
    const started = performance.now()
    const policy = openAiToolPolicy(request)
    const upstream = await awaitCancellable(
      nativeRequest(body, { abortSignal: signal }),
      signal,
      late => void late.body?.cancel().catch(() => undefined),
    )
    if (request.stream === true) {
      await streamNativeChatCompletion(
        state,
        upstream,
        response,
        signal,
        started,
        policy,
      )
      return
    }
    const completion = (await readJsonResponse(upstream, signal, {
      bytes: DEFAULT_MAX_BODY_BYTES,
      source: 'llama-server native completion',
    })) as Record<string, unknown>
    signal.throwIfAborted()
    const metadata = validateNativeCompletion(completion, policy)
    writeJson(
      response,
      200,
      completion,
      resolveUpstreamProofHeader(upstream.headers, completion),
    )
    logNativeCompletion(state, metadata)
  } finally {
    response.off('close', disconnect)
  }
}

export function validateNativeCompletion(
  completion: Record<string, unknown>,
  policy: OpenAiToolPolicy,
): NativeCompletionMetadata {
  assertNoNativeError(completion)
  const choice = firstNativeChoice(completion)
  const reason = nativeFinishReason(choice['finish_reason'])
  const message = toNativeMessage(choice['message'])
  const toolNames = validateNativeToolCalls(message['tool_calls'])
  assertDeclaredNativeTools(toolNames, policy.names)
  assertToolCallsForFinishReason(reason, toolNames)
  assertNativeToolSelection(reason, toolNames, policy)
  const usage = completion['usage'] as
    | { completion_tokens?: unknown }
    | undefined
  const output =
    typeof usage?.completion_tokens === 'number'
      ? usage.completion_tokens
      : estimateTokens(JSON.stringify(message))
  return {
    finishReason: reason,
    outputTokens: output,
    ...(toolNames.length === 0 ? {} : { toolNames }),
  }
}

export function toNativeMessage(message: unknown): Record<string, unknown> {
  if (
    message === null ||
    typeof message !== 'object' ||
    Array.isArray(message)
  ) {
    throw new Error('llama-server returned no completion message.')
  }
  const record = message as Record<string, unknown>
  const content = record['content']
  if (
    content !== undefined &&
    content !== null &&
    typeof content !== 'string'
  ) {
    throw new Error('llama-server returned malformed completion content.')
  }
  if (content === undefined && record['tool_calls'] === undefined) {
    throw new Error(
      'llama-server returned no completion content or tool calls.',
    )
  }
  return record
}

export function assertNoNativeError(record: Record<string, unknown>): void {
  const error = record['error']
  if (error !== undefined && error !== null) {
    throw new Error(
      `llama-server returned an error: ${nativeErrorDetail(error)}`,
    )
  }
}

export function firstNativeChoice(
  record: Record<string, unknown>,
): Record<string, unknown> {
  const choices = record['choices']
  if (!Array.isArray(choices) || choices.length === 0) {
    throw new Error('llama-server returned no completion choices.')
  }
  const choice: unknown = choices[0]
  if (choices.length !== 1) {
    throw new Error('llama-server returned more than one completion choice.')
  }
  if (choice === null || typeof choice !== 'object' || Array.isArray(choice)) {
    throw new Error('llama-server returned a malformed completion choice.')
  }
  const recordChoice = choice as Record<string, unknown>
  if (recordChoice['index'] !== undefined && recordChoice['index'] !== 0) {
    throw new Error('llama-server returned a nonzero completion choice index.')
  }
  return recordChoice
}

export function nativeFinishReason(
  reason: unknown,
): NativeCompletionMetadata['finishReason'] {
  // https://developers.openai.com/api/reference/resources/chat
  if (reason !== 'stop' && reason !== 'tool_calls' && reason !== 'length') {
    throw new Error(
      `llama-server completion ended with unsupported finish_reason ${String(reason)}.`,
    )
  }
  return reason
}

export function validateNativeToolCalls(calls: unknown): string[] {
  if (calls === undefined || calls === null) {
    return []
  }
  if (!Array.isArray(calls)) {
    throw new Error('llama-server returned malformed tool_calls.')
  }
  const names: string[] = []
  const ids = new Set<string>()
  for (const [index, value] of calls.entries()) {
    if (value === null || typeof value !== 'object') {
      throw new Error(`llama-server tool call ${index} is malformed.`)
    }
    const call = value as {
      function?: { arguments?: unknown; name?: unknown }
      id?: unknown
      type?: unknown
    }
    assertNativeToolType(call.type)
    if (typeof call.id !== 'string' || call.id === '') {
      throw new Error(`llama-server tool call ${index} has no id.`)
    }
    recordNativeToolId(ids, call.id)
    const name = call.function?.name
    if (typeof name !== 'string' || name === '') {
      throw new Error(`llama-server tool call ${index} has no function name.`)
    }
    const args = call.function?.arguments
    if (typeof args !== 'string') {
      throw new Error(`llama-server tool call ${index} has no JSON arguments.`)
    }
    assertToolArguments(index, args)
    names.push(name)
  }
  return names
}

export function assertDeclaredNativeTools(
  names: string[],
  declaredTools: ReadonlySet<string>,
): void {
  if (names.some(name => !declaredTools.has(name))) {
    throw new Error('llama-server returned a tool the client did not allow.')
  }
}

export function recordNativeToolId(ids: Set<string>, id: string): void {
  if (ids.has(id)) {
    throw new Error('llama-server returned duplicate tool call IDs.')
  }
  ids.add(id)
}

export function assertNativeToolType(type: unknown): void {
  if (type !== undefined && type !== 'function') {
    throw new Error('llama-server returned an unsupported tool call type.')
  }
}

export function assertToolArguments(
  index: number,
  argumentsText: string,
): void {
  let parsed: unknown
  try {
    parsed = JSON.parse(argumentsText)
  } catch {
    throw new Error(
      `llama-server tool call ${index} has malformed JSON arguments.`,
    )
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(
      `llama-server tool call ${index} arguments must be a JSON object.`,
    )
  }
}

export function assertToolCallsForFinishReason(
  reason: NativeCompletionMetadata['finishReason'],
  toolNames: string[],
): void {
  if (reason === 'tool_calls' && toolNames.length === 0) {
    throw new Error(
      'llama-server reported tool_calls without a tool call in its completion.',
    )
  }
  if (reason !== 'tool_calls' && toolNames.length > 0) {
    throw new Error(
      `llama-server reported ${reason} with a tool call in its completion.`,
    )
  }
}

export function nativeErrorDetail(error: unknown): string {
  if (typeof error === 'string') {
    return error
  }
  if (error !== null && typeof error === 'object') {
    const message = (error as { message?: unknown }).message
    if (typeof message === 'string') {
      return message
    }
  }
  return 'unspecified upstream error'
}

export function logNativeCompletion(
  state: ShimState,
  metadata: NativeCompletionMetadata,
): void {
  state.log(
    `  -> finish_reason=${metadata.finishReason} output~${metadata.outputTokens}tok transport=native` +
      (metadata.toolNames === undefined
        ? ''
        : ` tools=${JSON.stringify(metadata.toolNames)}`),
  )
}

export async function streamNativeChatCompletion(
  state: ShimState,
  upstream: Response,
  response: ServerResponse,
  signal: AbortSignal,
  started: number,
  toolPolicy: OpenAiToolPolicy,
): Promise<void> {
  const elapsed = (): number => Math.round(performance.now() - started)
  const body = upstream.body
  if (body === null) {
    throw new Error('llama-server native streaming response had no body.')
  }
  const reader = body.getReader()
  const streamState: NativeStreamState = {
    toolPolicy,
    firstOutput: false,
    rawOutput: '',
    toolCalls: new Map(),
  }
  const upstreamProof = readProofFromHeaders(upstream.headers)
  response.writeHead(200, {
    'cache-control': 'no-cache',
    'content-type': 'text/event-stream',
    ...(upstreamProof !== undefined
      ? { [PROOF_OF_INFERENCE_HEADER_NAME]: upstreamProof.rawHeader }
      : {}),
  })
  let bodyEnded = false
  try {
    const streamResult = await forwardNativeSse(
      reader,
      response,
      signal,
      event => inspectNativeSseEvent(event, streamState),
      () => {
        if (streamState.semanticPending && !streamState.firstOutput) {
          streamState.firstOutput = true
          state.log(`  -> first_output_ms=${elapsed()}`)
        }
        streamState.semanticPending = false
      },
    )
    bodyEnded = streamResult.bodyEnded
    if (streamState.finishReason === undefined || !streamResult.doneSeen) {
      throw new Error(
        `llama-server native stream ended before finish_reason and [DONE] (finish_reason=${streamState.finishReason ?? 'missing'}).`,
      )
    }
    const toolNames = validateStreamToolCalls(streamState)
    assertToolCallsForFinishReason(streamState.finishReason, toolNames)
    const metadata: NativeCompletionMetadata = {
      finishReason: streamState.finishReason,
      outputTokens:
        streamState.completionTokens ?? estimateTokens(streamState.rawOutput),
      ...(toolNames.length === 0 ? {} : { toolNames }),
    }
    response.end()
    state.log(`  -> stream_duration_ms=${elapsed()}`)
    logNativeCompletion(state, metadata)
  } catch (error) {
    if (!signal.aborted && !response.destroyed) {
      finishFailedShimStream(
        state,
        response,
        error,
        'openai',
        'shim native stream failed',
      )
    }
  } finally {
    if (!bodyEnded) {
      void reader.cancel().catch(() => undefined)
    }
    reader.releaseLock()
  }
}

export function inspectNativeSseEvent(
  event: string,
  streamState: NativeStreamState,
): 'delta' | 'terminal' | 'control' | 'done' {
  const payload = event
    .split(/\r?\n/)
    .filter(line => line.startsWith('data:'))
    .map(line => line.slice(5).replace(/^ /, ''))
    .join('\n')
  if (payload === '') {
    return 'control'
  }
  if (payload === '[DONE]') {
    if (streamState.finishReason === undefined) {
      throw new Error(
        'llama-server native stream sent [DONE] without a valid finish_reason.',
      )
    }
    const toolNames = validateStreamToolCalls(streamState)
    assertToolCallsForFinishReason(streamState.finishReason, toolNames)
    assertNativeToolSelection(
      streamState.finishReason,
      toolNames,
      streamState.toolPolicy,
    )
    return 'done'
  }
  const frame = parseNativeFrame(payload)
  assertNoNativeStreamError(frame)
  const usage = frame['usage'] as { completion_tokens?: unknown } | undefined
  if (typeof usage?.completion_tokens === 'number') {
    streamState.completionTokens = usage.completion_tokens
  }
  const choices = frame['choices']
  if (
    choices === undefined ||
    (Array.isArray(choices) && choices.length === 0)
  ) {
    return usage === undefined ? 'control' : 'terminal'
  }
  const choice = firstNativeChoice(frame)
  recordNativeStreamChoice(choice, streamState)
  // Clients must only receive tool data once [DONE] confirms the call.
  if (
    streamState.finishReason !== undefined ||
    streamState.toolCalls.size > 0
  ) {
    return 'terminal'
  }
  return choiceHasOutput(choice) ? 'delta' : 'control'
}

export function choiceHasOutput(choice: Record<string, unknown>): boolean {
  const delta = choice['delta'] as Record<string, unknown> | undefined
  return (
    (typeof delta?.['content'] === 'string' && delta['content'].length > 0) ||
    (Array.isArray(delta?.['tool_calls']) && delta['tool_calls'].length > 0)
  )
}

export function parseNativeFrame(payload: string): Record<string, unknown> {
  try {
    return JSON.parse(payload) as Record<string, unknown>
  } catch {
    throw new Error('llama-server emitted malformed native SSE JSON.')
  }
}

export function assertNoNativeStreamError(
  frame: Record<string, unknown>,
): void {
  const error = frame['error']
  if (error !== undefined && error !== null) {
    throw new Error(
      `llama-server stream returned an error: ${nativeErrorDetail(error)}`,
    )
  }
}

export function recordNativeStreamChoice(
  choice: Record<string, unknown>,
  streamState: NativeStreamState,
): void {
  if (streamState.finishReason !== undefined) {
    throw new Error(
      'llama-server sent a native stream choice after finish_reason.',
    )
  }
  const reason = choice['finish_reason']
  if (reason !== undefined && reason !== null) {
    streamState.finishReason = nativeFinishReason(reason)
  }
  const delta = choice['delta'] as Record<string, unknown> | undefined
  const text = appendNativeContent(delta, streamState)
  const tools = appendNativeToolDeltas(delta, streamState)
  if (text && !streamState.firstOutput && streamState.toolCalls.size === 0) {
    streamState.semanticPending = true
  }
  if (tools && !streamState.firstOutput) {
    streamState.semanticPending = true
  }
}

export function appendNativeContent(
  delta: Record<string, unknown> | undefined,
  state: NativeStreamState,
): boolean {
  const content = delta?.['content']
  if (typeof content !== 'string') {
    return false
  }
  state.rawOutput += content
  if (state.rawText !== undefined) {
    state.rawText += content
  }
  return content.length > 0
}

export function appendNativeToolDeltas(
  delta: Record<string, unknown> | undefined,
  state: NativeStreamState,
): boolean {
  const toolDeltas = delta?.['tool_calls']
  if (toolDeltas === undefined || toolDeltas === null) {
    return false
  }
  if (!Array.isArray(toolDeltas)) {
    throw new Error('llama-server returned malformed tool_calls.')
  }
  let meaningful = false
  for (const item of toolDeltas) {
    meaningful = appendNativeToolDelta(item, state) || meaningful
  }
  return meaningful
}

export function appendNativeToolDelta(
  item: unknown,
  state: NativeStreamState,
): boolean {
  const tool = asNativeToolDelta(item)
  const index = tool.index
  const call = state.toolCalls.get(index) ?? {
    arguments: '',
    id: '',
    name: '',
  }
  call.id += tool.id
  call.name += tool.name
  call.arguments += tool.arguments
  state.rawOutput += tool.name + tool.arguments
  state.toolCalls.set(index, call)
  return tool.name.length > 0 || tool.arguments.length > 0
}

export function asNativeToolDelta(item: unknown): {
  arguments: string
  id: string
  index: number
  name: string
} {
  if (item === null || typeof item !== 'object') {
    throw new Error('llama-server emitted a malformed tool call delta.')
  }
  const tool = item as {
    function?: { arguments?: unknown; name?: unknown }
    id?: unknown
    index?: unknown
    type?: unknown
  }
  assertNativeToolType(tool.type)
  const index = nativeToolIndex(tool.index)
  return {
    arguments: nativeToolText(tool.function?.arguments, 'arguments', index),
    id: nativeToolText(tool.id, 'id', index),
    index,
    name: nativeToolText(tool.function?.name, 'name', index),
  }
}

export function nativeToolIndex(value: unknown): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw new Error('llama-server tool call delta has an invalid index.')
  }
  return value as number
}

export function nativeToolText(
  value: unknown,
  field: 'arguments' | 'id' | 'name',
  index: number,
): string {
  if (value === undefined) {
    return ''
  }
  if (typeof value !== 'string') {
    throw new Error(`llama-server tool call ${index} has a malformed ${field}.`)
  }
  return value
}

export function validateStreamToolCalls(state: NativeStreamState): string[] {
  if (state.toolCalls.size === 0) {
    return []
  }
  const indexes = [...state.toolCalls.keys()].toSorted(
    (left, right) => left - right,
  )
  for (let position = 0; position < indexes.length; position += 1) {
    const index = indexes[position]!
    if (index !== position) {
      throw new Error('llama-server native stream omitted a tool call index.')
    }
  }
  const names: string[] = []
  const ids = new Set<string>()
  const sorted = [...state.toolCalls.entries()].toSorted(
    ([left], [right]) => left - right,
  )
  for (const [index, call] of sorted) {
    if (call.id === '') {
      throw new Error(`llama-server tool call ${index} has no id.`)
    }
    recordNativeToolId(ids, call.id)
    if (call.name === '') {
      throw new Error(`llama-server tool call ${index} has no function name.`)
    }
    if (call.arguments === '') {
      throw new Error(`llama-server tool call ${index} has no JSON arguments.`)
    }
    assertToolArguments(index, call.arguments)
    names.push(call.name)
  }
  assertDeclaredNativeTools(names, state.toolPolicy.names)
  return names
}

export async function forwardNativeSse(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  response: ServerResponse,
  signal: AbortSignal,
  inspectEvent: (event: string) => 'delta' | 'terminal' | 'control' | 'done',
  onWrite?: (() => void) | undefined,
): Promise<{ bodyEnded: boolean; doneSeen: boolean }> {
  const decoder = new TextDecoder()
  let buffer = ''
  let terminalFrames = ''
  let bodyEnded = false
  let doneSeen = false
  let bytes = 0
  while (!doneSeen) {
    const result = await awaitCancellable(reader.read(), signal)
    if (result.done) {
      bodyEnded = true
      break
    }
    bytes += result.value.byteLength
    if (bytes > DEFAULT_MAX_BODY_BYTES) {
      throw new Error(
        'llama-server native stream exceeded the response size limit.',
      )
    }
    buffer += decoder.decode(result.value, { stream: true })
    const parsed = await inspectNativeEvents(
      buffer,
      response,
      signal,
      inspectEvent,
      terminalFrames,
      onWrite,
    )
    buffer = parsed.buffer
    terminalFrames = parsed.terminalFrames
    doneSeen = parsed.doneSeen
  }
  buffer += decoder.decode()
  return { bodyEnded, doneSeen }
}

export async function inspectNativeEvents(
  buffer: string,
  response: ServerResponse,
  signal: AbortSignal,
  inspectEvent: (event: string) => 'delta' | 'terminal' | 'control' | 'done',
  initialTerminalFrames: string,
  onWrite?: (() => void) | undefined,
): Promise<{
  buffer: string
  doneSeen: boolean
  terminalFrames: string
}> {
  let terminalFrames = initialTerminalFrames
  let separator = /\r?\n\r?\n/.exec(buffer)
  while (separator !== null) {
    const event = buffer.slice(0, separator.index)
    const raw = event + separator[0]
    buffer = buffer.slice(separator.index + separator[0].length)
    const kind = inspectEvent(event)
    if (kind === 'done') {
      await writeNativeSseText(
        response,
        terminalFrames + raw,
        signal,
        terminalFrames === '' ? undefined : onWrite,
      )
      return { buffer, doneSeen: true, terminalFrames: '' }
    }
    if (kind === 'terminal' || terminalFrames !== '') {
      terminalFrames += raw
    } else {
      await writeNativeSseText(
        response,
        raw,
        signal,
        kind === 'delta' ? onWrite : undefined,
      )
    }
    separator = /\r?\n\r?\n/.exec(buffer)
  }
  return { buffer, doneSeen: false, terminalFrames }
}

export async function writeNativeSseText(
  response: ServerResponse,
  text: string,
  signal: AbortSignal,
  onWrite?: (() => void) | undefined,
): Promise<void> {
  signal.throwIfAborted()
  const ready = response.write(text)
  onWrite?.()
  if (!ready) {
    await once(response, 'drain', { signal })
  }
}

export function logChatCompletion(
  state: ShimState,
  completion: OpenAiChatCompletion,
  content = completion.choices[0]!.message.content,
): void {
  const choice = completion.choices[0]!
  const tool = choice.message.tool_calls?.[0]?.function.name
  const matched = state.expectedCompletion
    ? ` expected_output=${choice.finish_reason === 'stop' && content?.trim() === state.expectedCompletion ? 'matched' : 'unmatched'}`
    : ''
  state.log(
    `  -> finish_reason=${choice.finish_reason} output~${completion.usage.completion_tokens}tok` +
      (tool === undefined ? '' : ` tool=${tool}`) +
      matched,
  )
}

/**
 * Keep possible stop sequences and a trailing high surrogate for the next
 * chunk.
 */
export function safeTextEnd(
  text: string,
  start: number,
  stops: string[],
): number {
  let end = text.length
  for (const stop of stops) {
    const match = text.indexOf(stop, start)
    if (match !== -1) {
      end = Math.min(end, match)
    }
    for (
      let length = Math.min(stop.length - 1, end - start);
      length > 0;
      length--
    ) {
      if (text.endsWith(stop.slice(0, length), end)) {
        end -= length
        break
      }
    }
  }
  const last = text.charCodeAt(end - 1)
  return last >= 0xd8_00 && last <= 0xdb_ff ? end - 1 : end
}

export function mayStartToolCall(text: string): boolean {
  const prefix = text.trimStart()
  if (prefix === '' || prefix.startsWith('{')) {
    return true
  }
  if (!prefix.startsWith('`')) {
    return false
  }
  // Match extractJsonFence's opening line, including trailing whitespace and CRLF.
  const newline = prefix.indexOf('\n')
  if (newline < 0) {
    const opening = prefix.trimEnd()
    return (
      '```json'.startsWith(prefix) || opening === '```' || opening === '```json'
    )
  }
  const opening = prefix.slice(0, newline).trimEnd()
  if (opening !== '```' && opening !== '```json') {
    return false
  }
  const body = prefix.slice(newline + 1).trimStart()
  return body === '' || body.startsWith('{')
}

export async function streamChatResponse(
  state: ShimState,
  request: OpenAiChatRequest,
  messages: Message[],
  promptTokens: number,
  response: ServerResponse,
): Promise<void> {
  const started = performance.now()
  const elapsed = (): number => Math.round(performance.now() - started)
  const controller = new AbortController()
  const signal = controller.signal
  const disconnect = (): void => controller.abort()
  response.once('close', disconnect)
  const generationController = new AbortController()
  const generationSignal = AbortSignal.any([
    signal,
    generationController.signal,
  ])
  const metadata = {
    createdAt: nowSeconds(),
    fingerprint: `aiah-${state.modelId}`,
    promptTokens,
  }
  const id = newId('chatcmpl', '-')
  const includeUsage = request.stream_options?.include_usage === true
  const envelope = chatChunkEnvelope(
    {
      created: metadata.createdAt,
      id,
      model: request.model,
      system_fingerprint: metadata.fingerprint,
    },
    includeUsage,
  )
  const stops = toStopSequences(request.stop)
  let session: SessionLike | undefined
  let raw = ''
  let emitted = 0
  let pendingTool = Boolean(request.tools?.length)
  let firstOutput = false

  async function writeFrame(
    frame: Record<string, unknown>,
    semantic = false,
  ): Promise<void> {
    signal.throwIfAborted()
    const ready = response.write(`data: ${JSON.stringify(frame)}\n\n`)
    if (semantic && !firstOutput) {
      firstOutput = true
      state.log(`  -> first_output_ms=${elapsed()}`)
    }
    if (!ready) {
      await once(response, 'drain', { signal })
    }
  }

  async function acceptChunk(chunk: string): Promise<void> {
    raw = mergeStreamChunk(raw, chunk, session?.streamChunkMode)
    if (pendingTool) {
      pendingTool = mayStartToolCall(raw)
      if (pendingTool) {
        return
      }
    }
    const end = safeTextEnd(raw, emitted, stops)
    if (end > emitted) {
      await writeFrame(
        {
          ...envelope,
          choices: [openStreamChoice({ content: raw.slice(emitted, end) })],
        },
        true,
      )
      emitted = end
    }
    if (stops.some(stop => raw.includes(stop))) {
      generationController.abort(
        new DOMException('Stop sequence reached', 'AbortError'),
      )
    }
  }

  try {
    if (response.destroyed) {
      return
    }
    session = await createWithFallback(state.factory, {
      abortSignal: signal,
      temperature: 0,
      topK: 1,
    })
    signal.throwIfAborted()
    response.writeHead(200, {
      'cache-control': 'no-cache',
      'content-type': 'text/event-stream',
    })
    await writeFrame(chatRoleFrame(envelope))
    const truncated = await streamPromptWithLimit(
      session,
      messages,
      acceptChunk,
      generationSignal,
    )
    signal.throwIfAborted()
    const completion = replyToChatCompletion(
      raw,
      truncated ? { ...request, tools: [] } : request,
      metadata,
    )
    completion.id = id
    const choice = completion.choices[0]!
    if (truncated && !generationController.signal.aborted) {
      choice.finish_reason = 'length'
    }
    assertRequiredToolChoice(
      choice.finish_reason,
      request.tool_choice === 'required',
    )
    const content = choice.message.content
    if (choice.message.content !== null) {
      choice.message.content = choice.message.content.slice(emitted)
    }
    const frames = buildChatCompletionChunks(completion, { includeUsage })
    await writeRemainingChatFrames(frames, includeUsage, session, writeFrame)
    response.end('data: [DONE]\n\n')
    state.log(`  -> stream_duration_ms=${elapsed()}`)
    logChatCompletion(state, completion, content)
  } catch (error) {
    if (!signal.aborted && !response.destroyed) {
      if (!response.headersSent) {
        throw error
      }
      finishFailedShimStream(
        state,
        response,
        error,
        'openai',
        'shim stream failed',
      )
    }
  } finally {
    response.off('close', disconnect)
    if (session !== undefined) {
      destroySession(session)
    }
  }
}

export function handleGetRequest(
  state: ShimState,
  pathname: string,
  response: ServerResponse,
): boolean {
  if (pathname === '/health' || pathname === '/v1/health') {
    writeJson(response, 200, { status: 'ok' })
    return true
  }
  if (pathname === '/models' || pathname === '/v1/models') {
    writeJson(response, 200, toModelList(state.modelId, nowSeconds()))
    return true
  }
  return false
}

export async function handleMessages(
  state: ShimState,
  body: string,
  response: ServerResponse,
): Promise<void> {
  const parsed = parseMessagesRequest(body)
  const useNativeTools = usesNativeAnthropicTools(state, parsed)
  const messages = toBackendMessages(parsed)
  const inputTokens = estimateTokens(joinContent(messages))
  const requestState = useNativeTools ? withChatRequestLog(state) : state
  requestState.log(
    `POST /v1/messages model=${parsed.model} turns=${parsed.messages.length} ` +
      `tools=${parsed.tools?.length ?? 0} stream=${parsed.stream === true} ` +
      `input~${inputTokens}tok` +
      (useNativeTools ? ' transport=native' : ''),
  )
  if (useNativeTools) {
    await handleNativeAnthropicMessage(
      requestState,
      parsed,
      inputTokens,
      response,
    )
    return
  }
  if (parsed.stream === true) {
    await streamAnthropicResponse(
      state,
      parsed,
      messages,
      inputTokens,
      response,
    )
    return
  }
  const { proofHeader, raw, truncated } = await promptOnceWithLimit(
    state,
    messages,
    response,
  )
  const message = replyToMessage(
    raw,
    truncated ? { ...parsed, tools: [] } : parsed,
    inputTokens,
  )
  if (truncated) {
    message.stop_reason = 'max_tokens'
    message.stop_sequence = null
  }
  logAnthropicCompletion(state, message)
  writeJson(
    response,
    200,
    message,
    proofHeader === undefined
      ? undefined
      : { [PROOF_OF_INFERENCE_HEADER_NAME]: proofHeader },
  )
}

export async function handleNativeAnthropicMessage(
  state: ShimState,
  request: AnthropicMessagesRequest,
  fallbackInputTokens: number,
  response: ServerResponse,
): Promise<void> {
  const controller = new AbortController()
  const { signal } = controller
  const disconnect = (): void => {
    if (!response.writableEnded) {
      controller.abort(new DOMException('Client disconnected', 'AbortError'))
    }
  }
  response.once('close', disconnect)
  try {
    const nativeRequest = state.nativeChatCompletion
    if (nativeRequest === undefined) {
      throw new Error('Native OpenAI tool forwarding is unavailable.')
    }
    const openAiRequest = anthropicToNativeOpenAiRequest(request)
    if (state.toolTraceEnabled) {
      logToolResults(state, openAiRequest.messages, state.log)
    }
    const policy = openAiToolPolicy(openAiRequest)
    const started = performance.now()
    const upstream = await awaitCancellable(
      nativeRequest(JSON.stringify(openAiRequest), { abortSignal: signal }),
      signal,
      late => void late.body?.cancel().catch(() => undefined),
    )
    if (request.stream === true) {
      await streamNativeAnthropicCompletion(
        state,
        request,
        upstream,
        response,
        signal,
        started,
        policy,
        fallbackInputTokens,
      )
      return
    }
    const completion = (await readJsonResponse(upstream, signal, {
      bytes: DEFAULT_MAX_BODY_BYTES,
      source: 'llama-server native completion',
    })) as Record<string, unknown>
    signal.throwIfAborted()
    const metadata = validateNativeCompletion(completion, policy)
    const message = nativeCompletionToAnthropicMessage(
      completion,
      request,
      metadata,
      fallbackInputTokens,
    )
    writeJson(
      response,
      200,
      message,
      resolveUpstreamProofHeader(upstream.headers, completion),
    )
    logAnthropicCompletion(state, message, 'native')
  } finally {
    response.off('close', disconnect)
  }
}

export async function consumeNativeAnthropicSse(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  signal: AbortSignal,
  streamState: NativeStreamState,
  stops: string[],
  writeFrame: (frame: SseFrame, semantic?: boolean) => Promise<void>,
): Promise<{ bodyEnded: boolean; doneSeen: boolean; emittedText: number }> {
  const decoder = new TextDecoder()
  let buffer = ''
  let bodyEnded = false
  let doneSeen = false
  let emittedText = 0
  let bytes = 0
  while (!doneSeen) {
    const result = await awaitCancellable(reader.read(), signal)
    if (result.done) {
      bodyEnded = true
      break
    }
    bytes += result.value.byteLength
    if (bytes > DEFAULT_MAX_BODY_BYTES) {
      throw new Error(
        'llama-server native stream exceeded the response size limit.',
      )
    }
    buffer += decoder.decode(result.value, { stream: true })
    let separator = /\r?\n\r?\n/.exec(buffer)
    while (separator !== null) {
      const event = buffer.slice(0, separator.index)
      buffer = buffer.slice(separator.index + separator[0].length)
      const kind = inspectNativeSseEvent(event, streamState)
      if (kind === 'done') {
        doneSeen = true
        break
      }
      if (
        kind === 'delta' &&
        streamState.toolCalls.size === 0 &&
        streamState.finishReason === undefined
      ) {
        const text = streamState.rawText ?? ''
        const end = safeTextEnd(text, emittedText, stops)
        if (end > emittedText) {
          if (emittedText === 0) {
            await writeFrame(anthropicTextStartFrame(0))
          }
          await writeFrame(
            anthropicTextDeltaFrame(0, text.slice(emittedText, end)),
            true,
          )
          emittedText = end
        }
      }
      separator = /\r?\n\r?\n/.exec(buffer)
    }
  }
  buffer += decoder.decode()
  return { bodyEnded, doneSeen, emittedText }
}

export async function streamNativeAnthropicCompletion(
  state: ShimState,
  request: AnthropicMessagesRequest,
  upstream: Response,
  response: ServerResponse,
  signal: AbortSignal,
  started: number,
  toolPolicy: OpenAiToolPolicy,
  fallbackInputTokens: number,
): Promise<void> {
  const elapsed = (): number => Math.round(performance.now() - started)
  const body = upstream.body
  if (body === null) {
    throw new Error('llama-server native streaming response had no body.')
  }
  const reader = body.getReader()
  const streamState: NativeStreamState & { rawText: string } = {
    firstOutput: false,
    rawOutput: '',
    rawText: '',
    toolCalls: new Map(),
    toolPolicy,
  }
  const id = newId('msg')
  const writeFrame = async (
    { data, event }: SseFrame,
    semantic = false,
  ): Promise<void> => {
    signal.throwIfAborted()
    const ready = response.write(`event: ${event}\ndata: ${data}\n\n`)
    if (semantic && !streamState.firstOutput) {
      streamState.firstOutput = true
      state.log(`  -> first_output_ms=${elapsed()}`)
    }
    if (!ready) {
      await once(response, 'drain', { signal })
    }
  }
  const upstreamProof = readProofFromHeaders(upstream.headers)
  response.writeHead(200, {
    'cache-control': 'no-cache',
    'content-type': 'text/event-stream',
    ...(upstreamProof !== undefined
      ? { [PROOF_OF_INFERENCE_HEADER_NAME]: upstreamProof.rawHeader }
      : {}),
  })
  let bodyEnded = false
  try {
    await writeFrame(
      anthropicMessageStartFrame(id, request.model, {
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        input_tokens: fallbackInputTokens,
      }),
    )
    const streamResult = await consumeNativeAnthropicSse(
      reader,
      signal,
      streamState,
      request.stop_sequences ?? [],
      writeFrame,
    )
    bodyEnded = streamResult.bodyEnded
    if (streamState.finishReason === undefined || !streamResult.doneSeen) {
      throw new Error(
        `llama-server native stream ended before finish_reason and [DONE] (finish_reason=${streamState.finishReason ?? 'missing'}).`,
      )
    }
    const toolNames = validateStreamToolCalls(streamState)
    assertToolCallsForFinishReason(streamState.finishReason, toolNames)
    assertNativeToolSelection(streamState.finishReason, toolNames, toolPolicy)
    const message = nativeStreamCallsToAnthropicMessage({
      completionTokens: streamState.completionTokens,
      fallbackInputTokens,
      finishReason: streamState.finishReason,
      id,
      rawOutput: streamState.rawOutput,
      rawText: streamState.rawText,
      request,
      toolCalls: streamState.toolCalls,
    })
    for (const frame of buildSseFrames(message, {
      emittedText: streamResult.emittedText,
    })) {
      await writeFrame(frame, frame.event === 'content_block_delta')
    }
    response.end()
    state.log(`  -> stream_duration_ms=${elapsed()}`)
    logAnthropicCompletion(state, message, 'native')
  } catch (error) {
    if (!signal.aborted && !response.destroyed) {
      finishFailedShimStream(
        state,
        response,
        error,
        'anthropic',
        'shim native stream failed',
      )
    }
  } finally {
    if (!bodyEnded) {
      void reader.cancel().catch(() => undefined)
    }
    reader.releaseLock()
  }
}

export function logAnthropicCompletion(
  state: ShimState,
  message: AnthropicMessageResult,
  transport?: 'native' | undefined,
): void {
  if (transport === 'native') {
    const toolNames = message.content
      .filter(
        (block): block is AnthropicToolUseBlock => block.type === 'tool_use',
      )
      .map(block => block.name)
    state.log(
      `  -> stop_reason=${message.stop_reason} output~` +
        `${message.usage.output_tokens}tok transport=native` +
        (toolNames.length === 0 ? '' : ` tools=${JSON.stringify(toolNames)}`),
    )
    return
  }
  const block = message.content[0]
  state.log(
    `  -> stop_reason=${message.stop_reason} output~` +
      `${message.usage.output_tokens}tok ` +
      (block?.type === 'tool_use' ? `tool=${block.name}` : ''),
  )
}

export async function streamAnthropicResponse(
  state: ShimState,
  request: AnthropicMessagesRequest,
  messages: Message[],
  inputTokens: number,
  response: ServerResponse,
): Promise<void> {
  const controller = new AbortController()
  const { signal } = controller
  const disconnect = (): void => {
    if (!response.writableEnded) {
      controller.abort(new DOMException('Client disconnected', 'AbortError'))
    }
  }
  response.once('close', disconnect)
  let session: SessionLike | undefined
  let raw = ''
  let emitted = 0
  let pendingTool = Boolean(request.tools?.length)
  const stops = request.stop_sequences ?? []
  const generationController = new AbortController()
  const generationSignal = AbortSignal.any([
    signal,
    generationController.signal,
  ])
  const id = newId('msg')
  const writeFrame = async ({ event, data }: SseFrame): Promise<void> => {
    signal.throwIfAborted()
    const ready = response.write(`event: ${event}\ndata: ${data}\n\n`)
    if (!ready) {
      await once(response, 'drain', { signal })
    }
  }
  try {
    session = await createWithFallback(state.factory, {
      abortSignal: signal,
      temperature: 0,
      topK: 1,
    })
    signal.throwIfAborted()
    response.writeHead(200, {
      'cache-control': 'no-cache',
      'content-type': 'text/event-stream',
    })
    await writeFrame(
      anthropicMessageStartFrame(id, request.model, {
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        input_tokens: inputTokens,
      }),
    )
    const acceptChunk = async (chunk: string): Promise<void> => {
      raw = mergeStreamChunk(raw, chunk, session?.streamChunkMode)
      if (pendingTool) {
        pendingTool = mayStartToolCall(raw)
        if (pendingTool) {
          return
        }
      }
      const end = safeTextEnd(raw, emitted, stops)
      if (end > emitted) {
        if (emitted === 0) {
          await writeFrame(anthropicTextStartFrame(0))
        }
        await writeFrame(anthropicTextDeltaFrame(0, raw.slice(emitted, end)))
        emitted = end
      }
      if (stops.some(sequence => raw.includes(sequence))) {
        generationController.abort(
          new DOMException('Stop sequence reached', 'AbortError'),
        )
      }
    }
    const truncated = await streamPromptWithLimit(
      session,
      messages,
      acceptChunk,
      generationSignal,
    )
    signal.throwIfAborted()
    const message = replyToMessage(
      raw,
      pendingTool && !truncated ? request : { ...request, tools: [] },
      inputTokens,
    )
    if (truncated && !generationController.signal.aborted) {
      message.stop_reason = 'max_tokens'
      message.stop_sequence = null
    }
    for (const frame of buildSseFrames(message, { emittedText: emitted })) {
      await writeFrame(frame)
    }
    response.end()
    logAnthropicCompletion(state, message)
  } catch (error) {
    if (!signal.aborted && !response.destroyed) {
      if (!response.headersSent) {
        throw error
      }
      finishFailedShimStream(
        state,
        response,
        error,
        'anthropic',
        'shim stream failed',
      )
    }
  } finally {
    response.off('close', disconnect)
    if (session !== undefined) {
      destroySession(session)
    }
  }
}

export async function handleRequest(
  state: ShimState,
  request: IncomingMessage,
  response: ServerResponse,
): Promise<void> {
  const pathname = (request.url ?? '').split('?')[0]!
  const format = errorFormatFor(pathname)
  try {
    if (
      request.method === 'GET' &&
      (await handleGetRoute(state, pathname, response))
    ) {
      return
    }
    if (request.method !== 'POST') {
      writeError(response, {
        errorType: 'not_found_error',
        format,
        message: `No route for ${pathname}.`,
        status: 404,
      })
      return
    }
    const body = await readBody(request)
    await handlePostRoute(state, pathname, format, body, response)
  } catch (error) {
    if (response.destroyed || response.writableEnded) {
      return
    }
    if (error instanceof ShimRequestError) {
      if (error.status === 413) {
        response.setHeader('connection', 'close')
      }
      writeError(response, {
        errorType: error.errorType,
        format,
        message: error.message,
        status: error.status,
      })
      return
    }
    const failure = describeShimFailure(error, format)
    state.log(`shim request failed: ${JSON.stringify(failure.message)}`)
    writeError(response, failure)
  }
}

async function handleGetRoute(
  state: ShimState,
  pathname: string,
  response: ServerResponse,
): Promise<boolean> {
  if (pathname === '/ready' || pathname === '/v1/ready') {
    await handleReadyRequest(state, response)
    return true
  }
  return handleGetRequest(state, pathname, response)
}

async function handlePostRoute(
  state: ShimState,
  pathname: string,
  format: ErrorFormat,
  body: string,
  response: ServerResponse,
): Promise<void> {
  switch (pathname) {
    // llama-server registers the OpenAI routes at both the bare and the
    // `/v1` path, and its own test suite posts to the bare one.
    case '/chat/completions':
    case '/v1/chat/completions':
      await handleChatCompletions(state, body, response)
      return
    case '/chat/completions/input_tokens':
    case '/v1/chat/completions/input_tokens': {
      const parsed = restrictGenericOpenAiTools(
        parseChatCompletionsRequest(body, state.modelId),
      )
      writeJson(response, 200, {
        input_tokens: estimateTokens(
          joinContent(openAiToBackendMessages(parsed)),
        ),
        object: 'response.input_tokens',
      })
      return
    }
    case '/v1/messages':
      await handleMessages(state, body, response)
      return
    case '/v1/messages/count_tokens': {
      const parsed = parseMessagesRequest(body)
      writeJson(response, 200, {
        input_tokens: estimateTokens(joinContent(toBackendMessages(parsed))),
      })
      return
    }
    default:
      writeError(response, {
        errorType: 'not_found_error',
        format,
        message: `No route for ${pathname}.`,
        status: 404,
      })
  }
}

async function handleReadyRequest(
  state: ShimState,
  response: ServerResponse,
): Promise<void> {
  response.setHeader('cache-control', 'no-store')
  let result: Awaited<ReturnType<ShimState['readiness']>>
  try {
    result = await state.readiness()
  } catch (error) {
    result = {
      available: false,
      reason: `Selected backend readiness probe failed: ${errorMessage(error)}`,
    }
  }
  writeJson(
    response,
    result.available ? 200 : 503,
    result.available
      ? { status: 'ready' }
      : {
          reason: result.reason ?? 'Selected backend is unavailable.',
          status: 'not_ready',
        },
  )
}

export function createReadinessProbe(
  backend: AiahBackend,
  timeoutMs: number,
): ShimState['readiness'] {
  let inFlight: ReturnType<ShimState['readiness']> | undefined
  const probe = async () => {
    const abortSignal = AbortSignal.timeout(timeoutMs)
    return await awaitCancellable(
      backend.availability({ abortSignal }),
      abortSignal,
    )
  }
  return () =>
    (inFlight ??= probe().finally(() => {
      inFlight = undefined
    }))
}

export function joinContent(messages: readonly Message[]): string {
  return messages.map(message => message.content).join('\n')
}

export function nowSeconds(): number {
  return Math.floor(Date.now() / MS_PER_SECOND)
}

/**
 * Parse a chat-completions body. `model` is optional, as it is on
 * llama-server: a single-model server has nothing to route, so an absent field
 * takes the shim's own model id rather than failing the request.
 */
export function parseChatCompletionsRequest(
  body: string,
  fallbackModel: string,
): OpenAiChatRequest {
  const record = parseJsonObject(body)
  if (!Array.isArray(record['messages']) || record['messages'].length === 0) {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'messages must be a non-empty array.',
    )
  }
  validateOpenAiRequestShape(record)
  // OpenAI defaults to one choice. The shim supports this single-choice path.
  // https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
  const choices = record['n']
  if (choices !== undefined && choices !== null && choices !== 1) {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'The shim supports one completion choice per request (n = 1).',
    )
  }
  const model = record['model']
  return {
    ...record,
    model: typeof model === 'string' && model !== '' ? model : fallbackModel,
  } as unknown as OpenAiChatRequest
}

// oxlint-disable-next-line complexity -- independent optional wire fields are validated before inference.
export function validateOpenAiRequestShape(
  record: Record<string, unknown>,
): void {
  const invalid = (field: string): never => {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      `${field} is malformed.`,
    )
  }
  for (const message of record['messages'] as unknown[]) {
    if (!message || typeof message !== 'object' || Array.isArray(message)) {
      invalid('messages item')
    }
    const item = message as Record<string, unknown>
    if (
      typeof item['role'] !== 'string' ||
      !['system', 'developer', 'user', 'assistant', 'tool'].includes(
        item['role'],
      )
    ) {
      invalid('messages role')
    }
    if (
      item['content'] !== undefined &&
      item['content'] !== null &&
      typeof item['content'] !== 'string' &&
      !Array.isArray(item['content'])
    ) {
      invalid('messages content')
    }
    if (Array.isArray(item['content'])) {
      for (const part of item['content']) {
        if (!part || typeof part !== 'object' || Array.isArray(part)) {
          invalid('messages content part')
        }
        const value = part as Record<string, unknown>
        if (typeof value['type'] !== 'string' || value['type'] === '') {
          invalid('messages content type')
        }
        if (value['type'] === 'text' && typeof value['text'] !== 'string') {
          invalid('messages content text')
        }
        if (
          value['type'] === 'image_url' &&
          (!value['image_url'] ||
            typeof value['image_url'] !== 'object' ||
            Array.isArray(value['image_url']) ||
            typeof (value['image_url'] as Record<string, unknown>)['url'] !==
              'string')
        ) {
          invalid('messages image_url')
        }
        if (
          value['type'] === 'input_audio' &&
          (!value['input_audio'] ||
            typeof value['input_audio'] !== 'object' ||
            Array.isArray(value['input_audio']) ||
            typeof (value['input_audio'] as Record<string, unknown>)['data'] !==
              'string' ||
            typeof (value['input_audio'] as Record<string, unknown>)[
              'format'
            ] !== 'string')
        ) {
          invalid('messages input_audio')
        }
      }
    }
    if (item['tool_calls'] !== undefined) {
      const calls = item['tool_calls']
      if (!Array.isArray(calls)) {
        invalid('messages tool_calls')
      }
      for (const call of calls as unknown[]) {
        if (!call || typeof call !== 'object' || Array.isArray(call)) {
          invalid('messages tool_call')
        }
        const c = call as Record<string, unknown>
        const fn = c['function'] as Record<string, unknown> | null
        if (
          c['type'] !== 'function' ||
          typeof c['id'] !== 'string' ||
          !fn ||
          typeof fn !== 'object' ||
          typeof fn['name'] !== 'string' ||
          typeof fn['arguments'] !== 'string'
        ) {
          invalid('messages tool_call')
        }
      }
    }
    if (
      item['tool_call_id'] !== undefined &&
      typeof item['tool_call_id'] !== 'string'
    ) {
      invalid('messages tool_call_id')
    }
  }
  if (record['tools'] !== undefined) {
    const tools = record['tools']
    if (!Array.isArray(tools)) {
      invalid('tools')
    }
    for (const tool of tools as unknown[]) {
      if (!tool || typeof tool !== 'object' || Array.isArray(tool)) {
        invalid('tools item')
      }
      const fn = (tool as Record<string, unknown>)['function']
      if (
        (tool as Record<string, unknown>)['type'] !== 'function' ||
        !fn ||
        typeof fn !== 'object' ||
        typeof (fn as Record<string, unknown>)['name'] !== 'string'
      ) {
        invalid('tools item')
      }
    }
  }
  if (record['stream'] !== undefined && typeof record['stream'] !== 'boolean') {
    invalid('stream')
  }
  if (record['stream_options'] !== undefined) {
    const value = record['stream_options']
    if (
      !value ||
      typeof value !== 'object' ||
      Array.isArray(value) ||
      ((value as Record<string, unknown>)['include_usage'] !== undefined &&
        typeof (value as Record<string, unknown>)['include_usage'] !==
          'boolean')
    ) {
      invalid('stream_options')
    }
  }
  for (const field of ['tool_choice', 'parallel_tool_calls']) {
    if (
      field === 'parallel_tool_calls' &&
      record[field] !== undefined &&
      typeof record[field] !== 'boolean'
    ) {
      invalid(field)
    }
    if (
      field === 'tool_choice' &&
      record[field] !== undefined &&
      record[field] !== null &&
      typeof record[field] !== 'string' &&
      (typeof record[field] !== 'object' || Array.isArray(record[field]))
    ) {
      invalid(field)
    }
  }
}

export function parseJsonObject(body: string): Record<string, unknown> {
  let parsed: unknown
  try {
    parsed = JSON.parse(body)
  } catch {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'Request body is not valid JSON.',
    )
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'Request body must be a JSON object.',
    )
  }
  return parsed as Record<string, unknown>
}

export function parseMessagesRequest(body: string): AnthropicMessagesRequest {
  const record = parseJsonObject(body)
  if (!Array.isArray(record['messages']) || record['messages'].length === 0) {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'messages must be a non-empty array.',
    )
  }
  if (typeof record['model'] !== 'string' || record['model'] === '') {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'model must be a non-empty string.',
    )
  }
  validateAnthropicRequestShape(record)
  return record as unknown as AnthropicMessagesRequest
}

// oxlint-disable-next-line complexity -- nested wire data is validated before inference.
export function validateAnthropicRequestShape(
  record: Record<string, unknown>,
): void {
  const invalid = (field: string): never => {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      `${field} is malformed.`,
    )
  }
  if (Array.isArray(record['system'])) {
    validateAnthropicContentBlocks(record['system'], 'system')
  } else if (
    record['system'] !== undefined &&
    record['system'] !== null &&
    typeof record['system'] !== 'string'
  ) {
    invalid('system')
  }
  for (const message of record['messages'] as unknown[]) {
    if (!message || typeof message !== 'object' || Array.isArray(message)) {
      invalid('messages item')
    }
    const item = message as Record<string, unknown>
    if (item['role'] !== 'user' && item['role'] !== 'assistant') {
      invalid('messages role')
    }
    if (
      typeof item['content'] !== 'string' &&
      !Array.isArray(item['content'])
    ) {
      invalid('messages content')
    }
    if (Array.isArray(item['content'])) {
      validateAnthropicContentBlocks(item['content'], 'messages content')
    }
  }
  if (record['tools'] !== undefined) {
    const tools = record['tools']
    if (!Array.isArray(tools)) {
      invalid('tools')
    }
    for (const tool of tools as unknown[]) {
      if (
        !tool ||
        typeof tool !== 'object' ||
        Array.isArray(tool) ||
        typeof (tool as Record<string, unknown>)['name'] !== 'string'
      ) {
        invalid('tools item')
      }
    }
  }
  if (record['tool_choice'] !== undefined && record['tool_choice'] !== null) {
    validateAnthropicToolChoice(record['tool_choice'])
  }
  if (record['stream'] !== undefined && typeof record['stream'] !== 'boolean') {
    invalid('stream')
  }
}

export function validateAnthropicToolChoice(choice: unknown): void {
  const invalid = (): never => {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      'tool_choice is malformed.',
    )
  }
  if (!choice || typeof choice !== 'object' || Array.isArray(choice)) {
    invalid()
  }
  const item = choice as Record<string, unknown>
  const type = item['type']
  if (type !== 'auto' && type !== 'any' && type !== 'none' && type !== 'tool') {
    invalid()
  }
  if (
    item['disable_parallel_tool_use'] !== undefined &&
    typeof item['disable_parallel_tool_use'] !== 'boolean'
  ) {
    invalid()
  }
  if (
    type === 'tool' &&
    (typeof item['name'] !== 'string' || item['name'] === '')
  ) {
    invalid()
  }
}

// oxlint-disable-next-line complexity -- validates supported Anthropic block variants before inference.
export function validateAnthropicContentBlocks(
  blocks: unknown[],
  field: string,
  depth = 0,
): void {
  const invalid = (): never => {
    throw new ShimRequestError(
      400,
      'invalid_request_error',
      `${field} block is malformed.`,
    )
  }
  if (depth > 8) {
    invalid()
  }
  for (const block of blocks) {
    if (!block || typeof block !== 'object' || Array.isArray(block)) {
      invalid()
    }
    const item = block as Record<string, unknown>
    if (typeof item['type'] !== 'string' || item['type'] === '') {
      invalid()
    }
    if (item['type'] === 'text') {
      if (typeof item['text'] !== 'string') {
        invalid()
      }
      continue
    }
    if (item['type'] === 'image') {
      continue
    }
    if (item['type'] === 'tool_use') {
      if (
        typeof item['id'] !== 'string' ||
        typeof item['name'] !== 'string' ||
        !item['input'] ||
        typeof item['input'] !== 'object' ||
        Array.isArray(item['input'])
      ) {
        invalid()
      }
      continue
    }
    if (item['type'] === 'tool_result') {
      if (
        typeof item['tool_use_id'] !== 'string' ||
        (item['content'] !== undefined &&
          typeof item['content'] !== 'string' &&
          !Array.isArray(item['content']))
      ) {
        invalid()
      }
      if (Array.isArray(item['content'])) {
        validateAnthropicContentBlocks(item['content'], field, depth + 1)
      }
      continue
    }
    // Unknown typed extensions were previously passed through and ignored by
    // the text-only translator. Preserve that behavior after checking type.
  }
}

/**
 * One turn against a fresh session: decoding is pinned greedy so a request
 * replays identically, and the session is destroyed whether the prompt
 * succeeded or threw.
 */
export async function promptOnce(
  state: ShimState,
  messages: Message[],
  abortSignal?: AbortSignal | undefined,
  onProof?: ((proof: InferenceProof) => void) | undefined,
): Promise<string> {
  const session: SessionLike = await createWithFallback(state.factory, {
    ...(abortSignal === undefined ? {} : { abortSignal }),
    temperature: 0,
    topK: 1,
  })
  try {
    abortSignal?.throwIfAborted()
    const pending = session.prompt(
      messages,
      abortSignal === undefined ? undefined : { abortSignal },
    )
    const result =
      abortSignal === undefined
        ? await pending
        : await awaitCancellable(pending, abortSignal)
    abortSignal?.throwIfAborted()
    const proof = session.lastProof?.()
    if (proof !== undefined) {
      onProof?.(proof)
    }
    return result
  } finally {
    destroySession(session)
  }
}

export async function promptOnceWithLimit(
  state: ShimState,
  messages: Message[],
  response: ServerResponse,
): Promise<{
  proofHeader?: string | undefined
  raw: string
  truncated: boolean
}> {
  let capturedProof: InferenceProof | undefined
  try {
    const raw = await promptOnceForRequest(state, messages, response, proof => {
      capturedProof = proof
    })
    return {
      ...(capturedProof === undefined
        ? {}
        : { proofHeader: capturedProof.rawHeader }),
      raw,
      truncated: false,
    }
  } catch (error) {
    if (
      !(error instanceof LlamaCompletionError) ||
      error.finishReason !== 'length'
    ) {
      throw error
    }
    return { raw: error.partialContent, truncated: true }
  }
}

/**
 * A token limit is a terminal state for text, while transport errors still
 * propagate.
 */
export async function streamPromptWithLimit(
  session: SessionLike,
  messages: Message[],
  acceptChunk: (chunk: string) => Promise<void>,
  signal: AbortSignal,
): Promise<boolean> {
  try {
    if (typeof session.promptStreaming === 'function') {
      await consumeStream(
        session.promptStreaming(messages, { abortSignal: signal }),
        acceptChunk,
        signal,
      )
    } else {
      const result = await awaitStreamValue(
        session.prompt(messages, { abortSignal: signal }),
        signal,
      )
      if (result !== STREAM_ABORTED) {
        await acceptChunk(result)
      }
    }
    return false
  } catch (error) {
    if (
      !(error instanceof LlamaCompletionError) ||
      error.finishReason !== 'length'
    ) {
      throw error
    }
    if (error.partialContent !== '') {
      await acceptChunk(error.partialContent)
    }
    return true
  }
}

export async function promptOnceForRequest(
  state: ShimState,
  messages: Message[],
  response: ServerResponse,
  onProof?: ((proof: InferenceProof) => void) | undefined,
): Promise<string> {
  const controller = new AbortController()
  const disconnect = (): void => {
    if (!response.writableEnded) {
      controller.abort(new DOMException('Client disconnected', 'AbortError'))
    }
  }
  response.once('close', disconnect)
  try {
    const result = await promptOnce(state, messages, controller.signal, onProof)
    controller.signal.throwIfAborted()
    return result
  } finally {
    response.off('close', disconnect)
  }
}

export async function readBody(request: IncomingMessage): Promise<string> {
  const sizeError = (): ShimRequestError =>
    new ShimRequestError(
      413,
      'invalid_request_error',
      'Request body exceeds the shim size limit.',
    )
  if (Number(request.headers['content-length']) > DEFAULT_MAX_BODY_BYTES) {
    throw sizeError()
  }
  // Read via stream events instead of request.iterator() for Perry SEA
  // compatibility while leaving the socket writable on 413 rejection.
  return await new Promise<string>((resolve, reject) => {
    const chunks: Buffer[] = []
    const progress = { rejected: false, total: 0 }
    const onData = (chunk: Buffer | string): void => {
      if (progress.rejected) {
        return
      }
      const buffer =
        typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk
      progress.total += buffer.length
      if (progress.total > DEFAULT_MAX_BODY_BYTES) {
        progress.rejected = true
        if (typeof request.pause === 'function') {
          request.pause()
        }
        if (typeof request.removeListener === 'function') {
          request.removeListener('data', onData)
        }
        reject(sizeError())
        return
      }
      chunks.push(buffer)
    }
    request.on('data', onData)
    request.on('end', () => {
      if (!progress.rejected) {
        resolve(Buffer.concat(chunks).toString('utf8'))
      }
    })
    request.on('error', reject)
  })
}

/**
 * Format errors thrown while starting the loopback shim, including plain or
 * null-prototype `{ code, message }` objects emitted by native runtimes (such
 * as Perry's HTTP server) that are not `Error` instances.
 */
export function formatServeError(error: unknown): string {
  let base = 'Unknown error'
  try {
    base = errorMessage(error)
  } catch {
    // Null-prototype objects and throwing toString() getters fail String(value).
  }
  if (base !== 'Unknown error') {
    return base
  }
  if (typeof error === 'object' && error !== null) {
    const record = error as { code?: unknown; message?: unknown }
    const code = typeof record.code === 'string' ? record.code.trim() : ''
    const message =
      typeof record.message === 'string' ? record.message.trim() : ''
    if (code.length > 0 && message.length > 0) {
      return message.includes(code) ? message : `${code}: ${message}`
    }
    if (message.length > 0) {
      return message
    }
    if (code.length > 0) {
      return code
    }
    try {
      const serialized = JSON.stringify(error)
      if (serialized !== undefined && serialized !== '{}') {
        return serialized
      }
    } catch {
      // Fall through to generic Unknown error.
    }
  }
  return base
}

export function listenShimServer(
  server: Pick<Server, 'listen' | 'on'> & {
    removeListener?: Server['removeListener'] | undefined
  },
  port: number,
  hostname: string,
): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let settled = false
    const detachError = (): void => {
      if (typeof server.removeListener === 'function') {
        server.removeListener('error', onError)
      }
    }
    const onError = (error: unknown): void => {
      if (settled) {
        return
      }
      settled = true
      detachError()
      reject(error)
    }
    server.on('error', onError)
    try {
      server.listen(port, hostname, () => {
        if (settled) {
          return
        }
        settled = true
        detachError()
        resolve()
      })
    } catch (error) {
      onError(error)
    }
  })
}

export async function startShimServer(
  options?: ShimServerOptions | undefined,
): Promise<ShimServerHandle> {
  const opts = { __proto__: null, ...options } as ShimServerOptions
  const hostname = opts.hostname ?? '127.0.0.1'
  if (!LOOPBACK_HOSTNAMES.has(hostname)) {
    throw new Error(
      `Shim hostname "${hostname}" is not loopback. The shim is ` +
        'local-only and refuses to listen on a routable interface.',
    )
  }
  const log = opts.log ?? (() => undefined)
  const backend = await selectShimBackend(opts)
  const factory = await backend.languageModel()
  const state: ShimState = {
    expectedCompletion: (opts.env ?? process.env)['AIAH_SMOKE_EXPECTED'],
    factory,
    log,
    modelId: backend.name,
    nativeChatCompletion: backend.nativeChatCompletion?.bind(backend),
    nativeToolsEnabled:
      (opts.env ?? process.env)[AIAH_LLAMA_NATIVE_TOOLS_ENV_VAR] === 'true',
    toolTraceEnabled:
      (opts.env ?? process.env)[AIAH_TOOL_TRACE_ENV_VAR] === 'true',
    readiness: createReadinessProbe(backend, opts.readinessTimeoutMs ?? 2000),
  }
  const server: Server = createServer((request, response) => {
    void handleRequest(state, request, response)
  })
  try {
    await listenShimServer(server, opts.port ?? 0, hostname)
  } catch (error) {
    const closeable = backend as AiahBackend & {
      close?: (() => Promise<void>) | undefined
    }
    await closeable.close?.().catch(() => undefined)
    throw error
  }
  const { port } = server.address() as { port: number }
  const urlHost = hostname.includes(':') ? `[${hostname}]` : hostname
  const url = `http://${urlHost}:${port}`
  let closing: Promise<void> | undefined
  log(`shim listening at ${url} over backend "${backend.name}"`)
  return {
    backendName: backend.name,
    close(): Promise<void> {
      return (closing ??= closeShimServer(server, backend))
    },
    port,
    url,
  }
}

export async function selectShimBackend(
  opts: ShimServerOptions,
): Promise<AiahBackend> {
  if (opts.backend !== undefined) {
    return opts.backend
  }
  const env = opts.env ?? process.env
  if ((opts.backendName ?? readEnvBackend(env)) === 'llama-server') {
    // An explicitly configured upstream can recover while the shim is listening.
    return createLlamaServerBackend({ env })
  }
  return await selectBackend({ backend: opts.backendName, env })
}

export async function closeShimServer(
  server: Server,
  backend: AiahBackend,
): Promise<void> {
  // https://nodejs.org/api/http.html#servercloseallconnections
  await new Promise<void>((resolve, reject) => {
    server.close(error => (error === undefined ? resolve() : reject(error)))
    server.closeAllConnections()
  })
  const closeable = backend as { close?: (() => Promise<void>) | undefined }
  await closeable.close?.().catch(() => undefined)
}

export function writeError(
  response: ServerResponse,
  reply: ShimErrorReply,
): void {
  if (reply.retryAfter !== undefined) {
    response.setHeader('retry-after', reply.retryAfter)
  }
  writeJson(response, reply.status, formatShimError(reply))
}

export function describeShimFailure(
  error: unknown,
  format: ErrorFormat,
): ShimErrorReply {
  const message = errorMessage(error)
  const status =
    error instanceof LlamaRequestError
      ? error.status
      : error instanceof Error && error.name === 'TimeoutError'
        ? 504
        : 500
  const retryAfter =
    error instanceof LlamaRequestError ? error.retryAfter : undefined
  if (status === 503 && format === 'anthropic') {
    // https://platform.claude.com/docs/en/api/errors
    return {
      errorType: 'overloaded_error',
      format,
      message,
      retryAfter,
      status: 529,
    }
  }
  const errorType =
    status === 429
      ? 'rate_limit_error'
      : status === 504
        ? 'timeout_error'
        : 'api_error'
  return { errorType, format, message, retryAfter, status }
}

export function finishFailedShimStream(
  state: ShimState,
  response: ServerResponse,
  error: unknown,
  format: ErrorFormat,
  logPrefix: string,
): void {
  const failure = describeShimFailure(error, format)
  state.log(`${logPrefix}: ${failure.message}`)
  const event = format === 'anthropic' ? 'event: error\n' : ''
  response.end(`${event}data: ${JSON.stringify(formatShimError(failure))}\n\n`)
}

export function formatShimError(reply: ShimErrorReply): object {
  const { errorType, format, message, status } = {
    __proto__: null,
    ...reply,
  } as ShimErrorReply
  return format === 'openai'
    ? { error: { code: status, message, type: errorType } }
    : { error: { message, type: errorType }, type: 'error' }
}

export function writeJson(
  response: ServerResponse,
  status: number,
  payload: unknown,
  extraHeaders?: Readonly<Record<string, string>> | undefined,
): void {
  const text = JSON.stringify(payload)
  response.writeHead(status, {
    'content-type': 'application/json',
    ...extraHeaders,
  })
  response.end(text)
}
