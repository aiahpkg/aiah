/**
 * @file Llama-server backend. Adapts any OpenAI-compatible
 *   `/v1/chat/completions` endpoint — llama.cpp's `llama-server`, ollama,
 *   Foundry Local, and anything speaking the same protocol — to the session
 *   interface. Loopback only: the URL is validated at config time and a
 *   non-loopback host throws, whether it arrives via the option or the env var.
 *   Availability is a live `GET /health` probe. Structured requests with a
 *   response constraint use the server's JSON Schema decoder and require a
 *   complete JSON reply.
 */

import { errorMessage } from '@socketsecurity/lib/errors/message'

import { awaitCancellable } from '../cancellation.mts'
import { readJsonResponse, readTextResponse } from '../json/response.mts'
import { parseInferenceProof, readProofFromHeaders } from '../proof.mts'
import type { InferenceProof } from '../proof.mts'
import type { CreateOptions } from '../session.mts'
import type { LanguageModelLike, Message, SessionLike } from '../types.mts'
import type { BackendAvailability, AiahBackend } from './types.mts'

export const DEFAULT_LLAMA_URL = 'http://127.0.0.1:8080'
export const AIAH_LLAMA_MODEL_ENV_VAR = 'AIAH_LLAMA_MODEL'
export const AIAH_LLAMA_URL_ENV_VAR = 'AIAH_LLAMA_URL'

const DEFAULT_HEALTH_TIMEOUT_MS = 2000
const MAX_HEALTH_RESPONSE_BYTES = 4096
const DEFAULT_REQUEST_TIMEOUT_MS = 120_000
const MAX_LLAMA_RESPONSE_BYTES = 32 * 1024 * 1024
const ERROR_DETAIL_MAX_LENGTH = 300
const ERROR_DETAIL_MAX_BYTES = 4 * ERROR_DETAIL_MAX_LENGTH
const ERROR_DETAIL_TIMEOUT_MS = 500

/**
 * The only hosts the adapter will speak to. URL hostname parsing lowercases
 * names and keeps IPv6 brackets, so `[::1]` is the bracketed spelling.
 */
const LOOPBACK_HOSTNAMES = new Set(['[::1]', '127.0.0.1', 'localhost'])

export interface LlamaServerBackendOptions {
  /**
   * Env source, `process.env` by default. Injectable for tests.
   */
  env?: Record<string, string | undefined> | undefined
  /**
   * Timeout for the `/health` availability probe.
   */
  healthTimeoutMs?: number | undefined
  /**
   * Model name passed through in the request body. llama-server serves one
   * model and ignores it; ollama and multi-model gateways require it. Falls
   * back to the `AIAH_LLAMA_MODEL` env var; omitted from the body when unset.
   */
  model?: string | undefined
  /**
   * Timeout for each chat-completion request, streaming included.
   */
  requestTimeoutMs?: number | undefined
  /**
   * Server base URL. Falls back to the `AIAH_LLAMA_URL` env var, then to
   * `http://127.0.0.1:8080` — llama-server's default bind. Loopback only:
   * a host other than `127.0.0.1`, `::1`, or `localhost` throws at config
   * time, whichever source it came from.
   */
  url?: string | undefined
}

export interface LlamaConfig {
  model: string | undefined
  requestTimeoutMs: number
  url: string
}

export interface SseEvent {
  delta: string | undefined
  done: boolean
  error?: string | undefined
  proof?: string | undefined
}

export class LlamaCompletionError extends Error {
  readonly finishReason: string
  readonly partialContent: string

  constructor(finishReason: string, partialContent = '') {
    super(
      `llama-server stream completed with finish_reason "${finishReason}"; ` +
        'Aiah requires a complete, unfiltered response.',
    )
    this.name = 'LlamaCompletionError'
    this.finishReason = finishReason
    this.partialContent = partialContent
  }
}

export class LlamaRequestError extends Error {
  readonly status: number
  readonly retryAfter: string | undefined

  constructor(
    message: string,
    status: number,
    retryAfter?: string,
    options?: ErrorOptions,
  ) {
    super(message, options)
    this.name = 'LlamaRequestError'
    this.status = status
    this.retryAfter = retryAfter
  }
}

/**
 * Config-time loopback gate. The doctrine is enforced here, ahead of any
 * network call, so a remote URL can never be probed or prompted — not even
 * through the env var.
 */
export function assertLoopbackUrl(url: string): string {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new Error(
      `llama-server URL "${url}" is not a valid URL. aiah is local-only — ` +
        'no cloud, no remote endpoints, no keys; point ' +
        `${AIAH_LLAMA_URL_ENV_VAR} at 127.0.0.1, ::1, or localhost.`,
    )
  }
  // RFC 6761: `localhost` and any `*.localhost` name always resolve to the
  // loopback interface, so a portless `<name>.localhost` URL is loopback-safe.
  if (
    !['http:', 'https:'].includes(parsed.protocol) ||
    parsed.username !== '' ||
    parsed.password !== ''
  ) {
    throw new Error('Local inference requires HTTP(S) without URL credentials.')
  }
  const { hostname } = parsed
  if (!LOOPBACK_HOSTNAMES.has(hostname) && !hostname.endsWith('.localhost')) {
    throw new Error(
      `llama-server URL "${url}" is not loopback. aiah is local-only — ` +
        'no cloud, no remote endpoints, no keys; the llama-server backend ' +
        'only speaks to 127.0.0.1, ::1, localhost, or a *.localhost name.',
    )
  }
  return url
}

export function buildRequestBody(
  config: LlamaConfig,
  createOptions: CreateOptions,
  messages: Message[],
  requestOptions: { stream: boolean; responseConstraint?: object | undefined },
): string {
  const combined: Message[] = []
  const hasSystem = messages.some(message => message.role === 'system')
  if (createOptions.initialPrompts !== undefined) {
    combined.push(...createOptions.initialPrompts)
  } else if (createOptions.systemPrompt !== undefined && !hasSystem) {
    combined.push({ content: createOptions.systemPrompt, role: 'system' })
  }
  combined.push(...messages)
  const constraint = requestOptions.responseConstraint
  if (constraint !== undefined) {
    // A constrained decoder starts a complete document, so omit the prefill.
    if (combined.at(-1)?.role === 'assistant') {
      combined.pop()
    }
    combined.push({
      role: 'user',
      content:
        'Return one JSON value matching the requested schema. Omit Markdown fences, commentary, and alternatives.',
    })
  }
  const body: Record<string, unknown> = {
    messages: combined.map(message => ({
      __proto__: null,
      content: message.content,
      role: message.role,
    })),
    stream: requestOptions.stream,
  }
  if (constraint !== undefined) {
    body['response_format'] = {
      type: 'json_schema',
      json_schema: { name: 'response', strict: true, schema: constraint },
    }
  }
  if (config.model !== undefined) {
    body['model'] = config.model
  }
  if (createOptions.temperature !== undefined) {
    body['temperature'] = createOptions.temperature
  }
  if (createOptions.topK !== undefined) {
    body['top_k'] = createOptions.topK
  }
  return JSON.stringify(body)
}

export function createLlamaServerBackend(
  options?: LlamaServerBackendOptions | undefined,
): AiahBackend {
  const opts = { __proto__: null, ...options } as LlamaServerBackendOptions
  const env = opts.env ?? (typeof process === 'undefined' ? {} : process.env)
  const url = normalizeUrl(
    assertLoopbackUrl(
      opts.url ?? env[AIAH_LLAMA_URL_ENV_VAR] ?? DEFAULT_LLAMA_URL,
    ),
  )
  const config: LlamaConfig = {
    model: opts.model ?? env[AIAH_LLAMA_MODEL_ENV_VAR],
    requestTimeoutMs: opts.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
    url,
  }
  const healthTimeoutMs = opts.healthTimeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS
  return {
    async availability(
      probeOptions?:
        | {
            abortSignal?: AbortSignal | undefined
          }
        | undefined,
    ): Promise<BackendAvailability> {
      const endpoint = `${url}/health`
      const remedy =
        `Start llama-server, or point ${AIAH_LLAMA_URL_ENV_VAR} at an ` +
        'OpenAI-compatible endpoint.'
      let response: Response
      const timeout = AbortSignal.timeout(healthTimeoutMs)
      const signal =
        probeOptions?.abortSignal === undefined
          ? timeout
          : AbortSignal.any([timeout, probeOptions.abortSignal])
      try {
        // This file ships in the browser bundle and httpRequest is
        // Node-only; fetch is the one isomorphic client here.
        // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- isomorphic client
        response = await awaitCancellable(
          fetch(endpoint, {
            redirect: 'error',
            signal,
          }),
          signal,
          late => void late.body?.cancel().catch(() => undefined),
        )
      } catch (error) {
        return {
          available: false,
          reason:
            `llama-server is not reachable at ${endpoint}: ` +
            `${describeRequestError(error, healthTimeoutMs)}. ${remedy}`,
        }
      }
      if (!response.ok) {
        void response.body?.cancel().catch(() => undefined)
        return {
          available: false,
          reason:
            `llama-server health check at ${endpoint} returned ` +
            `HTTP ${response.status}. ${remedy}`,
        }
      }
      return await readLlamaReadiness(response, signal, endpoint)
    },
    async languageModel(): Promise<LanguageModelLike> {
      return {
        async availability(): Promise<string> {
          return 'available'
        },
        async create(createOptions?: object | undefined): Promise<SessionLike> {
          return createLlamaSession(config, createOptions ?? {})
        },
      }
    },
    async nativeChatCompletion(
      body: string,
      requestOptions?: { abortSignal?: AbortSignal | undefined } | undefined,
    ): Promise<Response> {
      return await postChat(config, body, requestOptions)
    },
    name: 'llama-server',
  }
}

export async function readLlamaReadiness(
  response: Response,
  signal: AbortSignal,
  endpoint: string,
): Promise<BackendAvailability> {
  if (response.body === null) {
    return { available: true }
  }
  try {
    const text = await readTextResponse(response, signal, {
      bytes: MAX_HEALTH_RESPONSE_BYTES,
      source: 'llama-server health check',
    })
    if (isLlamaReady(text)) {
      return { available: true }
    }
    throw new Error('expected a ready health response')
  } catch (error) {
    return {
      available: false,
      reason: `llama-server health check at ${endpoint} failed: ${errorMessage(error)}.`,
    }
  }
}

export function isLlamaReady(text: string): boolean {
  // https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#api-endpoints
  const token = text.trim().toLowerCase()
  if (token === '' || token === 'ok' || token === 'ready') {
    return true
  }
  try {
    const result: unknown = JSON.parse(text)
    return (
      isLlamaRecord(result) &&
      result['error'] == null &&
      (result['status'] === 'ok' || result['status'] === 'ready')
    )
  } catch {
    return false
  }
}

export function createLlamaSession(
  config: LlamaConfig,
  createOptions: CreateOptions,
): SessionLike {
  const controller = new AbortController()
  let lastCapturedProof: InferenceProof | undefined
  return {
    streamChunkMode: 'delta',
    destroy(): void {
      controller.abort(new DOMException('Session closed', 'AbortError'))
    },
    lastProof(): InferenceProof | undefined {
      return lastCapturedProof
    },
    async prompt(
      messages: Message[],
      promptOptions?: Parameters<SessionLike['prompt']>[1],
    ): Promise<string> {
      lastCapturedProof = undefined
      const abortSignal = AbortSignal.any([
        controller.signal,
        ...(promptOptions?.abortSignal === undefined
          ? []
          : [promptOptions.abortSignal]),
      ])
      const signal = llamaRequestSignal(config, abortSignal)
      const response = await postChat(
        config,
        buildRequestBody(config, createOptions, messages, {
          responseConstraint: promptOptions?.responseConstraint,
          stream: false,
        }),
        { abortSignal },
        signal,
      )
      const headerProof = readProofFromHeaders(response.headers)
      const payload = await readJsonResponse(response, signal, {
        bytes: MAX_LLAMA_RESPONSE_BYTES,
        source: 'llama-server completion',
      })
      const bodyProofRaw =
        isLlamaRecord(payload) && typeof payload['x_aiah_proof'] === 'string'
          ? payload['x_aiah_proof']
          : undefined
      lastCapturedProof =
        headerProof ??
        (bodyProofRaw !== undefined
          ? (parseInferenceProof(bodyProofRaw) ?? undefined)
          : undefined)
      const choice = readLlamaChoice(payload, 'completion')
      const content = readLlamaContent(choice?.['message'])
      assertLlamaFinishReason(choice?.['finish_reason'], content)
      if (typeof content !== 'string') {
        throw new Error(
          `llama-server at ${config.url} returned no ` +
            'choices[0].message.content; expected an OpenAI-compatible ' +
            '/v1/chat/completions response.',
        )
      }
      if (promptOptions?.responseConstraint !== undefined) {
        JSON.parse(content)
      }
      return content
    },
    promptStreaming(
      messages: Message[],
      options?: { abortSignal?: AbortSignal | undefined } | undefined,
    ): AsyncIterable<string> {
      lastCapturedProof = undefined
      const opts = { __proto__: null, ...options } as typeof options
      return streamChat(config, createOptions, messages, {
        abortSignal: AbortSignal.any([
          controller.signal,
          ...(opts?.abortSignal === undefined ? [] : [opts.abortSignal]),
        ]),
        onProof: proof => {
          lastCapturedProof = proof
        },
      })
    },
  }
}

export function describeRequestError(
  error: unknown,
  timeoutMs: number,
): string {
  if (error instanceof Error && error.name === 'TimeoutError') {
    return `timed out after ${timeoutMs}ms`
  }
  const message = errorMessage(error)
  const cause = (error as { cause?: unknown | undefined }).cause
  if (cause instanceof Error && cause.message !== message) {
    return `${message} (${cause.message})`
  }
  return message
}

export function normalizeUrl(url: string): string {
  return url.endsWith('/') ? url.slice(0, -1) : url
}

export function parseSseLine(line: string): SseEvent | undefined {
  const trimmed = line.trim()
  if (!trimmed.startsWith('data:')) {
    return undefined
  }
  const payload = trimmed.slice(5).trim()
  if (payload === '') {
    return undefined
  }
  if (payload === '[DONE]') {
    return { delta: undefined, done: true }
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(payload)
  } catch (error) {
    throw new Error('llama-server stream returned malformed SSE JSON.', {
      cause: error,
    })
  }
  return parseSsePayload(parsed)
}

export function parseSseEvent(event: string): SseEvent | undefined {
  // SSE joins multiple data fields with newlines before dispatching an event.
  const data = event.split(/\r?\n/).filter(line => line.startsWith('data:'))
  const payload = data.map(line => line.slice(5).replace(/^ /, '')).join('\n')
  return parseSseLine(`data: ${payload}`)
}

export function isLlamaRecord(
  value: unknown,
): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

export function readLlamaChoice(
  payload: unknown,
  source: 'stream' | 'completion',
): Record<string, unknown> | undefined {
  if (!isLlamaRecord(payload)) {
    const type = source === 'stream' ? 'SSE' : 'completion'
    throw new Error(`llama-server returned an invalid ${type} payload.`)
  }
  const { choices, error } = payload
  if (error != null) {
    const detail = isLlamaRecord(error) ? error['message'] : error
    throw new Error(
      `llama-server ${source} returned an error: ${
        typeof detail === 'string' ? detail : 'unspecified upstream error'
      }`,
    )
  }
  if (choices === undefined && source === 'stream') {
    return undefined
  }
  if (!Array.isArray(choices) || choices.length > 1) {
    throw new Error(`llama-server ${source} returned an invalid choices array.`)
  }
  if (choices.length === 0) {
    return undefined
  }
  const choice: unknown = choices[0]
  if (!isLlamaRecord(choice)) {
    throw new Error(`llama-server ${source} returned an invalid choice.`)
  }
  if (choice['index'] !== undefined && choice['index'] !== 0) {
    throw new Error(`llama-server ${source} returned a nonzero choice index.`)
  }
  return choice
}

export function readLlamaContent(message: unknown): string | undefined {
  if (message == null) {
    return undefined
  }
  if (!isLlamaRecord(message)) {
    throw new Error('llama-server returned a malformed message or delta.')
  }
  const content = message['content']
  if (content == null) {
    return undefined
  }
  if (typeof content !== 'string') {
    throw new Error('llama-server returned malformed content.')
  }
  return content
}

export function assertLlamaFinishReason(
  reason: unknown,
  content?: string,
): void {
  if (reason == null || reason === 'stop') {
    return
  }
  if (typeof reason !== 'string') {
    throw new Error('llama-server returned malformed finish_reason.')
  }
  throw new LlamaCompletionError(reason, content ?? '')
}

export function parseSsePayload(parsed: unknown): SseEvent {
  const choice = readLlamaChoice(parsed, 'stream')
  const content = readLlamaContent(choice?.['delta'])
  const finishReason = choice?.['finish_reason']
  const proof =
    isLlamaRecord(parsed) && typeof parsed['x_aiah_proof'] === 'string'
      ? parsed['x_aiah_proof']
      : undefined
  assertLlamaFinishReason(finishReason, content)
  return {
    delta: content,
    // OpenAI-compatible servers may end on a finish_reason without sending
    // the optional [DONE] sentinel. Treat the protocol's terminal choice as
    // complete, while rejecting a connection that simply drops mid-response.
    done: finishReason === 'stop',
    ...(proof !== undefined ? { proof } : {}),
  }
}

export function llamaRequestSignal(
  config: LlamaConfig,
  caller?: AbortSignal,
): AbortSignal {
  const timeout = AbortSignal.timeout(config.requestTimeoutMs)
  return caller === undefined ? timeout : AbortSignal.any([timeout, caller])
}

export function llamaFetchFailureStatus(error: unknown): number {
  if (error instanceof Error) {
    if (error.name === 'TimeoutError') {
      return 504
    }
    if (isLlamaRecord(error.cause) && error.cause['code'] === 'ECONNREFUSED') {
      return 503
    }
  }
  return 502
}

export function llamaRetryAfter(response: Response): string | undefined {
  // https://www.rfc-editor.org/rfc/rfc9110.html#name-retry-after
  const value = response.headers.get('retry-after')
  if (value === null || value.length > 64) {
    return undefined
  }
  if (/^\d+$/.test(value)) {
    return value
  }
  const hasZone = /^[a-z]{3,9}, [\da-z :-]+ GMT$/i.test(value)
  const asctime = /^[a-z]{3} [a-z]{3} [ \d]\d \d\d:\d\d:\d\d \d{4}$/i.test(
    value,
  )
  if (!hasZone && !asctime) {
    return undefined
  }
  const date = Date.parse(hasZone ? value : value + ' GMT')
  return Number.isFinite(date) ? new Date(date).toUTCString() : undefined
}

export async function postChat(
  config: LlamaConfig,
  body: string,
  options: { abortSignal?: AbortSignal | undefined } = {},
  signal = llamaRequestSignal(config, options.abortSignal),
): Promise<Response> {
  const endpoint = `${config.url}/v1/chat/completions`
  let response: Response
  try {
    // SSE streaming needs incremental response.body reads and this file
    // ships in the browser bundle; httpRequest is Node-only and buffers
    // the whole body.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- SSE streaming
    response = await fetch(endpoint, {
      body,
      headers: { 'content-type': 'application/json' },
      method: 'POST',
      redirect: 'error',
      signal,
    })
  } catch (error) {
    options.abortSignal?.throwIfAborted()
    throw new LlamaRequestError(
      `llama-server request to ${endpoint} failed: ` +
        `${describeRequestError(error, config.requestTimeoutMs)}. ` +
        `Check the server and ${AIAH_LLAMA_URL_ENV_VAR}.`,
      llamaFetchFailureStatus(error),
      undefined,
      { cause: error },
    )
  }
  if (!response.ok) {
    const detail = await readErrorDetail(response, signal)
    options.abortSignal?.throwIfAborted()
    const status =
      response.status === 529
        ? 503
        : [429, 503, 504].includes(response.status)
          ? response.status
          : 502
    throw new LlamaRequestError(
      `llama-server request to ${endpoint} failed: ` +
        `HTTP ${response.status}${detail}`,
      status,
      llamaRetryAfter(response),
    )
  }
  return response
}

export async function readErrorDetail(
  response: Response,
  callerSignal?: AbortSignal,
): Promise<string> {
  const reader = response.body?.getReader()
  if (reader === undefined) {
    return ''
  }
  const timeout = AbortSignal.timeout(ERROR_DETAIL_TIMEOUT_MS)
  const signal =
    callerSignal === undefined
      ? timeout
      : AbortSignal.any([timeout, callerSignal])
  const decoder = new TextDecoder()
  let text = ''
  let remaining = ERROR_DETAIL_MAX_BYTES
  try {
    while (remaining > 0 && text.trimStart().length < ERROR_DETAIL_MAX_LENGTH) {
      const chunk = await awaitCancellable(reader.read(), signal)
      if (chunk.done) {
        text += decoder.decode()
        break
      }
      const prefix = chunk.value.subarray(0, remaining)
      remaining -= prefix.byteLength
      text += decoder.decode(prefix, { stream: true })
    }
  } catch {
    // Keep any received prefix. The HTTP status still describes the failure.
  } finally {
    void reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
  const trimmed = text.trim()
  if (trimmed === '') {
    return ''
  }
  return ` — ${trimmed.slice(0, ERROR_DETAIL_MAX_LENGTH)}`
}

function emitEventProof(
  event: { proof?: string | undefined } | null | undefined,
  onProof?: ((proof: InferenceProof) => void) | undefined,
): void {
  if (event?.proof === undefined || onProof === undefined) {
    return
  }
  const parsed = parseInferenceProof(event.proof)
  if (parsed !== null) {
    onProof(parsed)
  }
}

function emitHeaderProof(
  headers: Headers,
  onProof?: ((proof: InferenceProof) => void) | undefined,
): void {
  if (onProof === undefined) {
    return
  }
  const headerProof = readProofFromHeaders(headers)
  if (headerProof !== undefined) {
    onProof(headerProof)
  }
}

export async function* streamChat(
  config: LlamaConfig,
  createOptions: CreateOptions,
  messages: Message[],
  options: {
    abortSignal?: AbortSignal | undefined
    onProof?: ((proof: InferenceProof) => void) | undefined
  } = {},
): AsyncGenerator<string> {
  const signal = llamaRequestSignal(config, options.abortSignal)
  const response = await postChat(
    config,
    buildRequestBody(config, createOptions, messages, { stream: true }),
    options,
    signal,
  )
  emitHeaderProof(response.headers, options.onProof)
  const body = response.body
  if (body === null) {
    throw new Error(
      `llama-server streaming request to ${config.url} returned no body.`,
    )
  }
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let bytes = 0
  try {
    while (true) {
      const result = await awaitCancellable(reader.read(), signal)
      if (result.done) {
        break
      }
      bytes += result.value.byteLength
      if (bytes > MAX_LLAMA_RESPONSE_BYTES) {
        throw new Error('llama-server stream exceeded the response size limit.')
      }
      buffer += decoder.decode(result.value, { stream: true })
      let separator = /\r?\n\r?\n/.exec(buffer)
      while (separator !== null) {
        const event = parseSseEvent(buffer.slice(0, separator.index))
        buffer = buffer.slice(separator.index + separator[0].length)
        emitEventProof(event, options.onProof)
        if (event?.delta !== undefined) {
          yield event.delta
        }
        if (event?.done) {
          return
        }
        separator = /\r?\n\r?\n/.exec(buffer)
      }
    }
    const tail = parseSseEvent(buffer + decoder.decode())
    emitEventProof(tail, options.onProof)
    if (tail?.delta !== undefined) {
      yield tail.delta
    }
    if (!tail?.done) {
      throw new Error(
        `llama-server stream from ${config.url} ended before a finish_reason or [DONE] marker.`,
      )
    }
  } finally {
    void reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
}
