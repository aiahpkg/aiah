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

import type { CreateOptions } from '../session.mts'
import type { LanguageModelLike, Message, SessionLike } from '../types.mts'
import type { BackendAvailability, AiahBackend } from './types.mts'

export const DEFAULT_LLAMA_URL = 'http://127.0.0.1:8080'
export const AIAH_LLAMA_MODEL_ENV_VAR = 'AIAH_LLAMA_MODEL'
export const AIAH_LLAMA_URL_ENV_VAR = 'AIAH_LLAMA_URL'

const DEFAULT_HEALTH_TIMEOUT_MS = 2000
const DEFAULT_REQUEST_TIMEOUT_MS = 120_000
const ERROR_DETAIL_MAX_LENGTH = 300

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

export interface ChatCompletionChunk {
  choices?:
    | Array<{ delta?: { content?: unknown | undefined } | undefined }>
    | undefined
}

export interface ChatCompletionResponse {
  choices?:
    | Array<{ message?: { content?: unknown | undefined } | undefined }>
    | undefined
}

export interface LlamaConfig {
  model: string | undefined
  requestTimeoutMs: number
  url: string
}

export interface SseEvent {
  delta: string | undefined
  done: boolean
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
      try {
        // This file ships in the browser bundle and httpRequest is
        // Node-only; fetch is the one isomorphic client here.
        // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- isomorphic client
        response = await fetch(endpoint, {
          redirect: 'error',
          signal: AbortSignal.any([
            AbortSignal.timeout(healthTimeoutMs),
            ...(probeOptions?.abortSignal === undefined
              ? []
              : [probeOptions.abortSignal]),
          ]),
        })
      } catch (error) {
        return {
          available: false,
          reason:
            `llama-server is not reachable at ${endpoint}: ` +
            `${describeRequestError(error, healthTimeoutMs)}. ${remedy}`,
        }
      }
      if (response.ok) {
        return { available: true }
      }
      return {
        available: false,
        reason:
          `llama-server health check at ${endpoint} returned ` +
          `HTTP ${response.status}. ${remedy}`,
      }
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
    name: 'llama-server',
  }
}

export function createLlamaSession(
  config: LlamaConfig,
  createOptions: CreateOptions,
): SessionLike {
  const controller = new AbortController()
  return {
    destroy(): void {
      controller.abort(new DOMException('Session closed', 'AbortError'))
    },
    async prompt(
      messages: Message[],
      promptOptions?: Parameters<SessionLike['prompt']>[1],
    ): Promise<string> {
      const response = await postChat(
        config,
        buildRequestBody(config, createOptions, messages, {
          responseConstraint: promptOptions?.responseConstraint,
          stream: false,
        }),
        {
          abortSignal: AbortSignal.any([
            controller.signal,
            ...(promptOptions?.abortSignal === undefined
              ? []
              : [promptOptions.abortSignal]),
          ]),
        },
      )
      const payload = (await response.json()) as ChatCompletionResponse
      const content = payload.choices?.[0]?.message?.content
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
      const opts = { __proto__: null, ...options } as typeof options
      return streamChat(config, createOptions, messages, {
        abortSignal: AbortSignal.any([
          controller.signal,
          ...(opts?.abortSignal === undefined ? [] : [opts.abortSignal]),
        ]),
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
  if (payload === '[DONE]') {
    return { delta: undefined, done: true }
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(payload)
  } catch {
    return undefined
  }
  const content = (parsed as ChatCompletionChunk).choices?.[0]?.delta?.content
  return {
    delta: typeof content === 'string' ? content : undefined,
    done: false,
  }
}

export async function postChat(
  config: LlamaConfig,
  body: string,
  options: { abortSignal?: AbortSignal | undefined } = {},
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
      signal: AbortSignal.any([
        AbortSignal.timeout(config.requestTimeoutMs),
        ...(options.abortSignal === undefined ? [] : [options.abortSignal]),
      ]),
    })
  } catch (error) {
    options.abortSignal?.throwIfAborted()
    throw new Error(
      `llama-server request to ${endpoint} failed: ` +
        `${describeRequestError(error, config.requestTimeoutMs)}. ` +
        `Check the server and ${AIAH_LLAMA_URL_ENV_VAR}.`,
      { cause: error },
    )
  }
  if (!response.ok) {
    const detail = await readErrorDetail(response)
    throw new Error(
      `llama-server request to ${endpoint} failed: ` +
        `HTTP ${response.status}${detail}`,
    )
  }
  return response
}

export async function readErrorDetail(response: Response): Promise<string> {
  let text: string
  try {
    text = await response.text()
  } catch {
    return ''
  }
  const trimmed = text.trim()
  if (trimmed === '') {
    return ''
  }
  return ` — ${trimmed.slice(0, ERROR_DETAIL_MAX_LENGTH)}`
}

export async function* streamChat(
  config: LlamaConfig,
  createOptions: CreateOptions,
  messages: Message[],
  options: { abortSignal?: AbortSignal | undefined } = {},
): AsyncGenerator<string> {
  const response = await postChat(
    config,
    buildRequestBody(config, createOptions, messages, { stream: true }),
    options,
  )
  const body = response.body
  if (body === null) {
    throw new Error(
      `llama-server streaming request to ${config.url} returned no body.`,
    )
  }
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const result = await reader.read()
      if (result.done) {
        break
      }
      buffer += decoder.decode(result.value, { stream: true })
      let newlineIndex = buffer.indexOf('\n')
      while (newlineIndex !== -1) {
        const line = buffer.slice(0, newlineIndex)
        buffer = buffer.slice(newlineIndex + 1)
        const event = parseSseLine(line)
        if (event?.done) {
          return
        }
        if (event?.delta !== undefined) {
          yield event.delta
        }
        newlineIndex = buffer.indexOf('\n')
      }
    }
    const tail = parseSseLine(buffer)
    if (tail !== undefined && !tail.done && tail.delta !== undefined) {
      yield tail.delta
    }
  } finally {
    reader.releaseLock()
  }
}
