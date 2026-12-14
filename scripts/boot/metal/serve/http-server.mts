import { randomUUID } from 'node:crypto'
import {
  createServer as createHttpServer,
  type IncomingMessage,
  type Server,
  type ServerResponse,
} from 'node:http'
import type { AddressInfo } from 'node:net'

import type { ContinuousBatchTelemetry } from './batch-scheduler.mts'
import { MODEL_ID } from './constants.mts'
import {
  formatProofHeader,
  PROOF_OF_INFERENCE_HEADER_NAME,
} from './proof-of-inference.mts'
import type { InferenceReceipt } from './proof-of-inference.mts'
import { renderRooflineStepSummary } from './roofline-report.mts'
import type {
  RooflineCallRecord,
  RooflineSummaryOptions,
} from './roofline-report.mts'
import { isRecord } from './schema.mts'
import {
  AdapterError,
  StreamState,
  StreamStateMachine,
  type StreamStateValue,
} from './state.mts'

export const SERVER_VERSION = 'AiahMetal/1'
export const MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024

const HEALTH_PATHS: ReadonlySet<string> = new Set([
  '/health',
  '/healthz',
  '/v1/health',
  '/ready',
  '/v1/ready',
])

const MODEL_PATHS: ReadonlySet<string> = new Set(['/models', '/v1/models'])

const METRICS_PATHS: ReadonlySet<string> = new Set(['/metrics', '/v1/metrics'])

const ROOFLINE_METRICS_PATHS: ReadonlySet<string> = new Set([
  '/metrics/roofline',
  '/v1/metrics/roofline',
])

const INPUT_TOKEN_PATHS: ReadonlySet<string> = new Set([
  '/chat/completions/input_tokens',
  '/v1/chat/completions/input_tokens',
])

const COMPLETION_PATHS: ReadonlySet<string> = new Set([
  '/chat/completions',
  '/v1/chat/completions',
])

const DISCONNECT_ERROR_CODES: ReadonlySet<string> = new Set([
  'EPIPE',
  'ECONNRESET',
  'ERR_STREAM_DESTROYED',
  'ERR_STREAM_PREMATURE_CLOSE',
  'ABORT_ERR',
])

const utf8Decoder = new TextDecoder('utf-8', { fatal: true })

export interface HttpToolCall {
  readonly id: string
  readonly name: string
  readonly arguments: Record<string, unknown>
}

export interface HttpCompletionResult {
  readonly text: string
  readonly promptTokens: number
  readonly completionTokens: number
  readonly parsed: Record<string, unknown> | null
  readonly finishReason: string
  readonly cachedTokens?: number
  readonly toolCalls?: readonly HttpToolCall[]
  readonly proof?: InferenceReceipt | undefined
}

export type HttpTextCallback = (delta: string) => void

export type HttpToolCallback = (
  index: number,
  callId: string,
  nameDelta: string,
  argumentsDelta: string,
  initial: boolean,
) => void

export interface HttpCompletionCallbacks {
  onText?: HttpTextCallback | undefined
  onTool?: HttpToolCallback | undefined
  signal?: AbortSignal | undefined
}

export interface HttpAdapter {
  readonly lastCachedTokens?: number
  readonly maxConcurrentRequests?: number
  readonly modelFamily?: string | undefined
  getBatchTelemetry?: () => ContinuousBatchTelemetry | null
  getRooflineRecords?: () => readonly RooflineCallRecord[]
  getRooflineStepSummary?: (options?: RooflineSummaryOptions) => string
  promptTokens(body: Record<string, unknown>): Promise<number>
  completion(
    body: Record<string, unknown>,
    callbacks?: HttpCompletionCallbacks,
  ): Promise<HttpCompletionResult>
}

export interface HttpServerOptions {
  log?: ((line: string) => void) | undefined
  maxConcurrentRequests?: number | undefined
}

export interface ListenAddress {
  readonly host: string
  readonly port: number
  readonly url: string
}

class MalformedJsonError extends Error {
  constructor() {
    super('Malformed JSON request')
    this.name = 'MalformedJsonError'
  }
}

function defaultLog(line: string): void {
  process.stdout.write(`${line}\n`)
}

function isDisconnectError(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return false
  }
  const code = (error as NodeJS.ErrnoException).code
  return (
    (typeof code === 'string' && DISCONNECT_ERROR_CODES.has(code)) ||
    error.message === 'aborted'
  )
}

function formatHttpLog(
  req: IncomingMessage,
  status: number,
  log: (line: string) => void,
): void {
  const method = req.method ?? 'UNKNOWN'
  const url = req.url ?? ''
  log(`metal-http: "${method} ${url} HTTP/${req.httpVersion}" ${status} -`)
}

function sendJson(
  res: ServerResponse,
  status: number,
  value: unknown,
  closeConnection = false,
  extraHeaders?: Readonly<Record<string, string>>,
): void {
  if (res.destroyed || res.writableEnded) {
    return
  }
  const payload = Buffer.from(JSON.stringify(value), 'utf8')
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    'Content-Length': String(payload.byteLength),
    Server: SERVER_VERSION,
    ...extraHeaders,
  }
  if (closeConnection) {
    headers['Connection'] = 'close'
  }
  res.writeHead(status, headers)
  res.end(payload)
}

function sendText(
  res: ServerResponse,
  status: number,
  contentType: string,
  text: string,
): void {
  if (res.destroyed || res.writableEnded) {
    return
  }
  const payload = Buffer.from(text, 'utf8')
  res.writeHead(status, {
    'Content-Type': contentType,
    'Content-Length': String(payload.byteLength),
    Server: SERVER_VERSION,
  })
  res.end(payload)
}

function formatOptionalProofHeader(
  result: HttpCompletionResult,
): string | null {
  if (result.proof === undefined) {
    return null
  }
  try {
    return formatProofHeader(result.proof)
  } catch {
    return null
  }
}

function buildProofHeaders(
  result: HttpCompletionResult,
): Record<string, string> | undefined {
  const header = formatOptionalProofHeader(result)
  return header !== null
    ? { [PROOF_OF_INFERENCE_HEADER_NAME]: header }
    : undefined
}

function parseRequestUrl(rawUrl: string): {
  readonly pathname: string
  readonly searchParams: URLSearchParams | null
} {
  const queryIndex = rawUrl.indexOf('?')
  if (queryIndex < 0) {
    return { pathname: rawUrl, searchParams: null }
  }
  return {
    pathname: rawUrl.slice(0, queryIndex),
    searchParams: new URLSearchParams(rawUrl.slice(queryIndex + 1)),
  }
}

function sendNotFound(res: ServerResponse): number {
  sendJson(res, 404, {
    error: { message: 'Not found', type: 'invalid_request_error' },
  })
  return 404
}

async function readRequestBody(req: IncomingMessage): Promise<Buffer> {
  const rawLength = req.headers['content-length']
  if (rawLength !== undefined) {
    const trimmed = rawLength.trim()
    if (!/^\d+$/u.test(trimmed)) {
      throw new MalformedJsonError()
    }
    const declared = Number(trimmed)
    if (
      !Number.isSafeInteger(declared) ||
      declared < 1 ||
      declared > MAX_REQUEST_BODY_BYTES
    ) {
      throw new MalformedJsonError()
    }
  }
  const chunks: Buffer[] = []
  let total = 0
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk)
      ? chunk
      : Buffer.from(chunk as Uint8Array)
    total += buf.byteLength
    if (total > MAX_REQUEST_BODY_BYTES) {
      throw new MalformedJsonError()
    }
    chunks.push(buf)
  }
  if (total < 1) {
    throw new MalformedJsonError()
  }
  return chunks.length === 1 ? chunks[0]! : Buffer.concat(chunks, total)
}

async function parseJsonObjectBody(
  req: IncomingMessage,
): Promise<Record<string, unknown>> {
  const rawBody = await readRequestBody(req)
  let decoded: string
  try {
    decoded = utf8Decoder.decode(rawBody)
  } catch {
    throw new MalformedJsonError()
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(decoded)
  } catch {
    throw new MalformedJsonError()
  }
  if (!isRecord(parsed)) {
    throw new AdapterError('Request body must be a JSON object')
  }
  return parsed
}

function shouldIncludeUsage(body: Record<string, unknown>): boolean {
  const streamOptions = body['stream_options']
  return isRecord(streamOptions) && streamOptions['include_usage'] === true
}

function isStructuredFormat(body: Record<string, unknown>): boolean {
  const rawFormat = body['response_format']
  if (rawFormat === undefined || rawFormat === null) {
    return false
  }
  return !(isRecord(rawFormat) && rawFormat['type'] === 'text')
}

function hasActiveTools(body: Record<string, unknown>): boolean {
  const rawTools = body['tools']
  const hasTools = Array.isArray(rawTools)
    ? rawTools.length > 0
    : Boolean(rawTools)
  return hasTools && body['tool_choice'] !== 'none'
}

function resolveModelId(body: Record<string, unknown>): string {
  const model = body['model']
  return typeof model === 'string' && model.length > 0 ? model : MODEL_ID
}

function buildUsagePayload(
  result: HttpCompletionResult,
  adapter: HttpAdapter,
): Record<string, unknown> {
  const cachedTokens = result.cachedTokens ?? adapter.lastCachedTokens ?? 0
  return {
    prompt_tokens: result.promptTokens,
    completion_tokens: result.completionTokens,
    total_tokens: result.promptTokens + result.completionTokens,
    prompt_tokens_details: { cached_tokens: cachedTokens },
  }
}

function formatToolCall(raw: unknown): Record<string, unknown> {
  const call = isRecord(raw) ? raw : {}
  const args = call['arguments']
  const serializedArgs =
    typeof args === 'string' ? args : JSON.stringify(args ?? {})
  return {
    id: call['id'],
    type: 'function',
    function: {
      name: call['name'],
      arguments: serializedArgs,
    },
  }
}

function buildCompletionMessage(
  result: HttpCompletionResult,
): Record<string, unknown> {
  const parsed = result.parsed
  const rawCalls =
    parsed !== null && Array.isArray(parsed['__tool_calls'])
      ? parsed['__tool_calls']
      : result.toolCalls
  if (rawCalls !== undefined && rawCalls.length > 0) {
    return {
      role: 'assistant',
      content: null,
      tool_calls: rawCalls.map(formatToolCall),
    }
  }
  return { role: 'assistant', content: result.text }
}

function createDisconnectMonitor(
  req: IncomingMessage,
  res: ServerResponse,
): { controller: AbortController; cleanup: () => void } {
  const controller = new AbortController()
  const onClose = (): void => {
    if (!res.writableEnded) {
      controller.abort()
    }
  }
  res.on('close', onClose)
  if (res.destroyed || req.socket.destroyed) {
    onClose()
  }
  return {
    controller,
    cleanup: () => {
      res.off('close', onClose)
    },
  }
}

class SseStreamWriter {
  readonly machine = new StreamStateMachine()
  private readonly res: ServerResponse
  private readonly ident: string
  private readonly created: number
  private readonly modelId: string
  private readonly includeUsage: boolean
  private _proofHeader: string | null = null

  constructor(
    res: ServerResponse,
    ident: string,
    created: number,
    modelId: string,
    includeUsage: boolean,
  ) {
    this.res = res
    this.ident = ident
    this.created = created
    this.modelId = modelId
    this.includeUsage = includeUsage
  }

  setProofHeader(header: string | null): void {
    this._proofHeader = header
  }

  private writeData(payload: unknown): void {
    if (this.res.destroyed || this.res.writableEnded) {
      return
    }
    this.res.write(`data: ${JSON.stringify(payload)}\n\n`)
  }

  private writeChunk(
    choices: ReadonlyArray<Record<string, unknown>>,
    extraFields?: Readonly<Record<string, unknown>>,
  ): void {
    const chunk: Record<string, unknown> = {
      id: this.ident,
      object: 'chat.completion.chunk',
      created: this.created,
      model: this.modelId,
      choices,
      ...extraFields,
    }
    if (this.includeUsage) {
      chunk['usage'] = null
    }
    this.writeData(chunk)
  }

  private sendHeadersAndRole(): void {
    this.res.socket?.setNoDelay(true)
    const headers: Record<string, string> = {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      Server: SERVER_VERSION,
    }
    if (this._proofHeader !== null) {
      headers[PROOF_OF_INFERENCE_HEADER_NAME] = this._proofHeader
    }
    this.res.writeHead(200, headers)
    this.res.flushHeaders()
    this.writeChunk([
      {
        index: 0,
        delta: { role: 'assistant' },
        finish_reason: null,
      },
    ])
  }

  private advance(target: StreamStateValue): void {
    const wasIdle = !this.machine.started
    this.machine.transition(target)
    if (wasIdle) {
      this.sendHeadersAndRole()
    }
  }

  emitText(delta: string): void {
    this.advance(StreamState.TEXT_STREAMING)
    this.writeChunk([
      {
        index: 0,
        delta: { content: delta },
        finish_reason: null,
      },
    ])
  }

  emitTool(
    index: number,
    callId: string,
    nameDelta: string,
    argumentsDelta: string,
    initial: boolean,
  ): void {
    if (!nameDelta && !argumentsDelta && !initial) {
      return
    }
    this.advance(StreamState.TOOL_EMITTED)
    const fn: Record<string, string> = {}
    if (nameDelta || initial) {
      fn['name'] = nameDelta
    }
    if (argumentsDelta || initial) {
      fn['arguments'] = argumentsDelta
    }
    const call: Record<string, unknown> = initial
      ? { index, id: callId, type: 'function', function: fn }
      : { index, function: fn }
    this.writeChunk([
      {
        index: 0,
        delta: { tool_calls: [call] },
        finish_reason: null,
      },
    ])
  }

  emitFinish(result: HttpCompletionResult, adapter: HttpAdapter): void {
    const proofHeader = formatOptionalProofHeader(result)
    if (proofHeader !== null && !this.machine.started) {
      this.setProofHeader(proofHeader)
    }
    this.advance(StreamState.FINISHED)
    this.writeChunk(
      [
        {
          index: 0,
          delta: {},
          finish_reason: result.finishReason,
        },
      ],
      proofHeader !== null ? { x_aiah_proof: proofHeader } : undefined,
    )
    if (this.includeUsage) {
      this.writeData({
        id: this.ident,
        object: 'chat.completion.chunk',
        created: this.created,
        model: this.modelId,
        choices: [],
        usage: buildUsagePayload(result, adapter),
      })
    }
    if (!this.res.destroyed && !this.res.writableEnded) {
      this.res.end('data: [DONE]\n\n')
    }
  }

  emitError(message: string, type: string): void {
    this.machine.transition(StreamState.FINISHED)
    this.writeData({ error: { message, type } })
    if (!this.res.destroyed && !this.res.writableEnded) {
      this.res.end()
    }
  }
}

function handleRooflineMetricsGet(
  adapter: HttpAdapter,
  res: ServerResponse,
  searchParams: URLSearchParams | null,
): number {
  if (searchParams?.get('format') === 'json') {
    const records = adapter.getRooflineRecords?.() ?? []
    const batching = adapter.getBatchTelemetry?.() ?? null
    sendJson(res, 200, {
      status: 'ok',
      count: records.length,
      records,
      ...(batching !== null ? { batching } : {}),
    })
    return 200
  }
  const markdown =
    adapter.getRooflineStepSummary?.() ??
    renderRooflineStepSummary(adapter.getRooflineRecords?.() ?? [])
  sendText(res, 200, 'text/markdown; charset=utf-8', markdown)
  return 200
}

function buildHealthPayload(adapter: HttpAdapter): Record<string, unknown> {
  const telemetry = adapter.getBatchTelemetry?.() ?? null
  const payload: Record<string, unknown> = { status: 'ok' }
  if (adapter.modelFamily !== undefined && adapter.modelFamily !== 'qwen35') {
    payload['model_family'] = adapter.modelFamily
  }
  if (telemetry !== null) {
    payload['batch_concurrency'] = telemetry.maxBatchSize
    payload['batching'] = telemetry
  }
  return payload
}

function handleGet(
  adapter: HttpAdapter,
  res: ServerResponse,
  path: string,
  configuredMaxBatch: number | undefined,
): number {
  const { pathname, searchParams } = parseRequestUrl(path)
  if (ROOFLINE_METRICS_PATHS.has(pathname)) {
    return handleRooflineMetricsGet(adapter, res, searchParams)
  }
  if (HEALTH_PATHS.has(path)) {
    sendJson(res, 200, buildHealthPayload(adapter))
    return 200
  }
  if (METRICS_PATHS.has(path)) {
    const telemetry = adapter.getBatchTelemetry?.() ?? null
    const maxConcurrent =
      telemetry?.maxBatchSize ??
      adapter.maxConcurrentRequests ??
      configuredMaxBatch ??
      1
    sendJson(res, 200, {
      status: 'ok',
      max_concurrent_requests: maxConcurrent,
      batching: telemetry,
    })
    return 200
  }
  if (MODEL_PATHS.has(path)) {
    sendJson(res, 200, {
      object: 'list',
      data: [
        {
          id: MODEL_ID,
          object: 'model',
          created: 0,
          owned_by: 'aiah',
        },
      ],
    })
    return 200
  }
  return sendNotFound(res)
}

async function handleInputTokens(
  adapter: HttpAdapter,
  body: Record<string, unknown>,
  res: ServerResponse,
): Promise<number> {
  if (!Array.isArray(body['messages'])) {
    throw new AdapterError('messages must be a list')
  }
  const inputTokens = await adapter.promptTokens(body)
  sendJson(res, 200, { input_tokens: inputTokens })
  return 200
}

async function handleStreamingCompletion(
  adapter: HttpAdapter,
  body: Record<string, unknown>,
  res: ServerResponse,
  signal: AbortSignal,
  ident: string,
  created: number,
  modelId: string,
): Promise<number> {
  const writer = new SseStreamWriter(
    res,
    ident,
    created,
    modelId,
    shouldIncludeUsage(body),
  )
  const structured = isStructuredFormat(body)
  const toolsActive = hasActiveTools(body)
  let result: HttpCompletionResult
  try {
    result = await adapter.completion(body, {
      onText: structured
        ? undefined
        : delta => {
            writer.emitText(delta)
          },
      onTool: toolsActive
        ? (index, callId, nameDelta, argumentsDelta, initial) => {
            writer.emitTool(index, callId, nameDelta, argumentsDelta, initial)
          }
        : undefined,
      signal,
    })
  } catch (error) {
    if (!writer.machine.started) {
      throw error
    }
    if (error instanceof AdapterError) {
      writer.emitError(error.message, error.code)
      return 200
    }
    if (!isDisconnectError(error)) {
      writer.emitError('Internal server error', 'server_error')
    }
    return 200
  }
  if (structured) {
    writer.setProofHeader(formatOptionalProofHeader(result))
    writer.emitText(result.text)
  }
  writer.emitFinish(result, adapter)
  return 200
}

async function handleBufferedCompletion(
  adapter: HttpAdapter,
  body: Record<string, unknown>,
  res: ServerResponse,
  signal: AbortSignal,
  ident: string,
  created: number,
  modelId: string,
): Promise<number> {
  const result = await adapter.completion(body, { signal })
  sendJson(
    res,
    200,
    {
      id: ident,
      object: 'chat.completion',
      created,
      model: modelId,
      choices: [
        {
          index: 0,
          message: buildCompletionMessage(result),
          finish_reason: result.finishReason,
        },
      ],
      usage: buildUsagePayload(result, adapter),
    },
    false,
    buildProofHeaders(result),
  )
  return 200
}

async function handlePost(
  adapter: HttpAdapter,
  req: IncomingMessage,
  res: ServerResponse,
  path: string,
): Promise<number> {
  const body = await parseJsonObjectBody(req)
  if (INPUT_TOKEN_PATHS.has(path)) {
    return await handleInputTokens(adapter, body, res)
  }
  if (!COMPLETION_PATHS.has(path)) {
    return sendNotFound(res)
  }
  const ident = `chatcmpl-${randomUUID().replaceAll('-', '')}`
  const created = Math.floor(Date.now() / 1000)
  const modelId = resolveModelId(body)
  const { controller, cleanup } = createDisconnectMonitor(req, res)
  try {
    if (body['stream'] === true) {
      return await handleStreamingCompletion(
        adapter,
        body,
        res,
        controller.signal,
        ident,
        created,
        modelId,
      )
    }
    return await handleBufferedCompletion(
      adapter,
      body,
      res,
      controller.signal,
      ident,
      created,
      modelId,
    )
  } finally {
    cleanup()
  }
}

async function handleRequest(
  adapter: HttpAdapter,
  req: IncomingMessage,
  res: ServerResponse,
  log: (line: string) => void,
  configuredMaxBatch: number | undefined,
): Promise<void> {
  res.on('error', () => {})
  const method = req.method ?? ''
  const path = req.url ?? ''
  try {
    let status: number
    if (method === 'GET') {
      status = handleGet(adapter, res, path, configuredMaxBatch)
    } else if (method === 'POST') {
      status = await handlePost(adapter, req, res, path)
    } else {
      status = 501
      sendJson(
        res,
        501,
        {
          error: {
            message: `Unsupported method (${method})`,
            type: 'invalid_request_error',
          },
        },
        !req.readableEnded,
      )
    }
    formatHttpLog(req, status, log)
  } catch (error) {
    handleRequestError(error, req, res, log)
  }
}

function handleRequestError(
  error: unknown,
  req: IncomingMessage,
  res: ServerResponse,
  log: (line: string) => void,
): void {
  if (isDisconnectError(error)) {
    return
  }
  const closeConnection = !req.readableEnded
  if (error instanceof MalformedJsonError) {
    sendJson(
      res,
      400,
      {
        error: {
          message: 'Malformed JSON request',
          type: 'invalid_request_error',
        },
      },
      closeConnection,
    )
    formatHttpLog(req, 400, log)
    return
  }
  if (error instanceof AdapterError) {
    log(`metal-http error=${error.code} status=${error.status}`)
    sendJson(
      res,
      error.status,
      { error: { message: error.message, type: error.code } },
      closeConnection,
    )
    formatHttpLog(req, error.status, log)
    return
  }
  if (!res.headersSent) {
    sendJson(
      res,
      500,
      {
        error: {
          message: 'Internal server error',
          type: 'server_error',
        },
      },
      closeConnection,
    )
    formatHttpLog(req, 500, log)
  }
}

export function createHttpRequestHandler(
  adapter: HttpAdapter,
  options?: HttpServerOptions,
): (req: IncomingMessage, res: ServerResponse) => Promise<void> {
  const log = options?.log ?? defaultLog
  const configuredMaxBatch = options?.maxConcurrentRequests
  return (req, res) => handleRequest(adapter, req, res, log, configuredMaxBatch)
}

export function createServer(
  adapter: HttpAdapter,
  options?: HttpServerOptions,
): Server {
  const handler = createHttpRequestHandler(adapter, options)
  return createHttpServer((req, res) => {
    void handler(req, res)
  })
}

export function listenServer(
  server: Server,
  host: string,
  port: number,
): Promise<ListenAddress> {
  return new Promise<ListenAddress>((resolve, reject) => {
    const onError = (error: Error): void => {
      server.off('listening', onListening)
      reject(error)
    }
    const onListening = (): void => {
      server.off('error', onError)
      const address = server.address()
      if (address === null || typeof address === 'string') {
        reject(new Error('HTTP server did not bind to an IP address'))
        return
      }
      const boundPort = (address as AddressInfo).port
      const formattedHost = host.includes(':') ? `[${host}]` : host
      resolve({
        host,
        port: boundPort,
        url: `http://${formattedHost}:${boundPort}`,
      })
    }
    server.once('error', onError)
    server.once('listening', onListening)
    server.listen(port, host)
  })
}
