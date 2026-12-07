import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { request as httpRequest } from 'node:http'
import type { IncomingHttpHeaders, IncomingMessage, Server } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'

import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import type {
  GenerateOptions,
  MetalAdapterOptions,
} from '../../../../../scripts/boot/metal/serve/adapter.mts'
import { PREFIX_CACHE_ABI } from '../../../../../scripts/boot/metal/serve/constants.mts'
import {
  createServer,
  listenServer,
} from '../../../../../scripts/boot/metal/serve/http-server.mts'
import type { HttpAdapter } from '../../../../../scripts/boot/metal/serve/http-server.mts'
import { getModelIdentity } from '../../../../../scripts/boot/metal/serve/prefix-cache.mts'
import { AdapterError } from '../../../../../scripts/boot/metal/serve/state.mts'
import { LineReader } from '../../../../../scripts/boot/metal/serve/tokenizer.mts'

function makeRange(length: number, start = 0): number[] {
  return Array.from({ length }, (_, index) => start + index)
}

interface Deferred<T = void> {
  readonly promise: Promise<T>
  readonly resolve: (value: T) => void
  readonly reject: (error: unknown) => void
  isSettled: boolean
}

function createDeferred<T = void>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const state: Deferred<T> = {
    promise: null as unknown as Promise<T>,
    resolve: value => {
      state.isSettled = true
      resolve(value)
    },
    reject: error => {
      state.isSettled = true
      reject(error)
    },
    isSettled: false,
  }
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return Object.assign(state, { promise })
}

function withTimeout<T>(
  promise: Promise<T>,
  ms: number,
  message: string,
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(message))
    }, ms)
    promise.then(
      value => {
        clearTimeout(timer)
        resolve(value)
      },
      error => {
        clearTimeout(timer)
        reject(error)
      },
    )
  })
}

class FakeAdapter extends MetalAdapter {
  output: string
  promptSize: number
  requestedCount = 0
  sampler: Record<string, unknown> | null = null
  cachePlan: readonly [number, number] = [0, 0]
  decodeCalls = 0
  toolCalls: Array<Record<string, unknown>> = []
  stderrLines: string[] = []

  constructor(
    output: string,
    promptSize = 10,
    extraOptions: Partial<MetalAdapterOptions> = {},
  ) {
    const stderrLines: string[] = []
    super({
      guestDir: 'unused',
      tokenizer: () => ({}),
      stderrWrite: line => {
        stderrLines.push(line)
      },
      ...extraOptions,
    })
    this.output = output
    this.promptSize = promptSize
    this.stderrLines = stderrLines
  }

  override async tokenizePrompt(
    ..._args: Parameters<MetalAdapter['tokenizePrompt']>
  ): Promise<number[]> {
    return makeRange(this.promptSize)
  }

  override async generate(
    _tokens: readonly number[],
    count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    this.requestedCount = count
    this.sampler = options.sampler ?? null
    this.cachePlan = [options.reuseCheckpoint ?? 0, options.saveCheckpoint ?? 0]
    const result = [7, 8, 9, 1]
    const generated: number[] = []
    for (const token of result) {
      generated.push(token)
      if (options.onToken !== undefined && (await options.onToken(generated))) {
        break
      }
    }
    return generated
  }

  override async decode(_tokens: readonly number[]): Promise<string> {
    this.decodeCalls += 1
    return this.output
  }

  override async tokenizerRequest(
    op: string,
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    if (op === 'parse-chat') {
      return {
        message: {
          content: this.output,
          tool_calls: this.toolCalls,
        },
      }
    }
    return super.tokenizerRequest(op, payload)
  }
}

class SplitStopAdapter extends FakeAdapter {
  override async generate(
    _tokens: readonly number[],
    _count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    const generated: number[] = []
    for (const token of [7, 8, 9, 10]) {
      generated.push(token)
      if (options.onToken !== undefined && (await options.onToken(generated))) {
        break
      }
    }
    return generated
  }

  override async decode(tokens: readonly number[]): Promise<string> {
    const map: Record<number, string> = {
      1: 'answer<',
      2: 'answer<EN',
      3: 'answer<END>tail',
      4: 'answer<END>tail',
    }
    return map[tokens.length] ?? 'answer<END>tail'
  }
}

class SlowAdapter extends FakeAdapter {
  readonly started = createDeferred<void>()
  readonly cancelled = createDeferred<void>()

  constructor() {
    super('OK')
  }

  override async generate(
    _tokens: readonly number[],
    _count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    this.started.resolve()
    const signal = options.signal
    if (signal === undefined) {
      throw new Error('Expected AbortSignal for disconnect cancellation')
    }
    if (!signal.aborted) {
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(() => {
          signal.removeEventListener('abort', onAbort)
          reject(
            new Error('Expected HTTP disconnect monitor to cancel generation'),
          )
        }, 3000)
        const onAbort = (): void => {
          clearTimeout(timer)
          resolve()
        }
        signal.addEventListener('abort', onAbort, { once: true })
      })
    }
    this.cancelled.resolve()
    throw new AdapterError('Client disconnected', 499, 'client_cancelled')
  }
}

class IncrementalToolAdapter extends FakeAdapter {
  readonly started = createDeferred<void>()
  readonly allowFinish = createDeferred<void>()
  readonly guestFinished = createDeferred<void>()
  readonly invalidFinal: boolean

  constructor(invalidFinal = false) {
    super('')
    this.invalidFinal = invalidFinal
  }

  override async generate(
    _tokens: readonly number[],
    _count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    const generated = [7]
    this.started.resolve()
    if (options.onToken !== undefined) {
      await options.onToken(generated)
    }
    await withTimeout(
      this.allowFinish.promise,
      3000,
      'Test must release incremental tool guest',
    )
    generated.push(8)
    if (options.onToken !== undefined) {
      await options.onToken(generated)
    }
    generated.push(1)
    if (options.onToken !== undefined) {
      await options.onToken(generated)
    }
    this.guestFinished.resolve()
    return generated
  }

  override async decode(): Promise<string> {
    return '<|tool_call>call:read_file{path:"README.md"}<tool_call|>'
  }

  override async tokenizerRequest(
    op: string,
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    if (op === 'parse-chat') {
      const isPartial = payload['partial'] === true
      const tokens = Array.isArray(payload['tokens'])
        ? (payload['tokens'] as unknown[])
        : []
      const callName =
        this.invalidFinal && !isPartial ? 'unknown_tool' : 'read_file'
      const argumentsText =
        isPartial && tokens.length === 1
          ? '{"path":"REA'
          : '{"path":"README.md"}'
      return {
        message: {
          content: '',
          tool_calls: [
            {
              id: 'native-id',
              type: 'function',
              function: { name: callName, arguments: argumentsText },
            },
          ],
        },
      }
    }
    return super.tokenizerRequest(op, payload)
  }
}

class IncrementalTextWithToolsAdapter extends FakeAdapter {
  readonly started = createDeferred<void>()
  readonly allowFinish = createDeferred<void>()
  readonly guestFinished = createDeferred<void>()

  constructor() {
    super('Hello')
  }

  override async generate(
    _tokens: readonly number[],
    _count: number,
    options: GenerateOptions = {},
  ): Promise<number[]> {
    const generated = [7]
    this.started.resolve()
    if (options.onToken !== undefined) {
      await options.onToken(generated)
    }
    await withTimeout(
      this.allowFinish.promise,
      3000,
      'Test must release incremental text guest',
    )
    generated.push(8)
    if (options.onToken !== undefined) {
      await options.onToken(generated)
    }
    generated.push(1)
    if (options.onToken !== undefined) {
      await options.onToken(generated)
    }
    this.guestFinished.resolve()
    return generated
  }

  override async tokenizerRequest(
    op: string,
    payload: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    if (op === 'parse-chat') {
      const isPartial = payload['partial'] === true
      const tokens = Array.isArray(payload['tokens'])
        ? (payload['tokens'] as unknown[])
        : []
      const content = isPartial && tokens.length === 1 ? 'Hel' : 'Hello'
      return { message: { content } }
    }
    return super.tokenizerRequest(op, payload)
  }
}

interface HttpResult {
  readonly status: number
  readonly headers: IncomingHttpHeaders
  readonly rawBody: Buffer
  readonly text: string
  json(): Record<string, unknown>
}

function sendHttp(
  port: number,
  method: string,
  path: string,
  body?: string | Buffer,
): Promise<HttpResult> {
  return new Promise<HttpResult>((resolve, reject) => {
    const payload =
      body === undefined
        ? undefined
        : Buffer.isBuffer(body)
          ? body
          : Buffer.from(body, 'utf8')
    const headers: Record<string, string | number> = {
      Connection: 'close',
    }
    if (payload !== undefined) {
      headers['Content-Length'] = payload.byteLength
      headers['Content-Type'] = 'application/json'
    }
    const req = httpRequest(
      {
        host: '127.0.0.1',
        port,
        method,
        path,
        agent: false,
        headers,
      },
      res => {
        const chunks: Buffer[] = []
        res.on('data', chunk => {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk))
        })
        res.on('end', () => {
          const rawBody = Buffer.concat(chunks)
          const text = rawBody.toString('utf8')
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            rawBody,
            text,
            json: () => JSON.parse(text) as Record<string, unknown>,
          })
        })
        res.on('error', reject)
      },
    )
    req.on('error', reject)
    if (payload !== undefined) {
      req.write(payload)
    }
    req.end()
  })
}

function openStreamingRequest(
  port: number,
  path: string,
  body: Record<string, unknown>,
): Promise<{
  readonly res: IncomingMessage
  readonly reader: LineReader
  readonly abort: () => void
}> {
  return new Promise((resolve, reject) => {
    const payload = Buffer.from(JSON.stringify(body), 'utf8')
    const req = httpRequest(
      {
        host: '127.0.0.1',
        port,
        method: 'POST',
        path,
        agent: false,
        headers: {
          Connection: 'close',
          'Content-Type': 'application/json',
          'Content-Length': payload.byteLength,
        },
      },
      res => {
        resolve({
          res,
          reader: new LineReader(res),
          abort: () => {
            req.destroy()
          },
        })
      },
    )
    req.on('error', reject)
    req.write(payload)
    req.end()
  })
}

async function readNextDataFrame(
  reader: LineReader,
): Promise<Record<string, unknown>> {
  while (true) {
    const line = await withTimeout(
      reader.readLine(),
      3000,
      'Timed out waiting for SSE data frame',
    )
    if (line === null) {
      throw new Error('SSE stream ended before expected data frame')
    }
    if (line.startsWith('data: {')) {
      return JSON.parse(line.slice(6)) as Record<string, unknown>
    }
  }
}

async function readRestOfStream(reader: LineReader): Promise<string> {
  const lines: string[] = []
  while (true) {
    const line = await withTimeout(
      reader.readLine(),
      3000,
      'Timed out reading remainder of SSE stream',
    )
    if (line === null) {
      break
    }
    lines.push(line)
  }
  return lines.join('\n')
}

function parseSseFrames(raw: string): Array<Record<string, unknown>> {
  return raw
    .split('\n')
    .filter(line => line.startsWith('data: {'))
    .map(line => JSON.parse(line.slice(6)) as Record<string, unknown>)
}

const activeServers: Server[] = []
const cleanupDirs: string[] = []

async function startTestServer(adapter: HttpAdapter): Promise<{
  readonly server: Server
  readonly port: number
  readonly close: () => Promise<void>
}> {
  const server = createServer(adapter, { log: () => {} })
  activeServers.push(server)
  const bound = await listenServer(server, '127.0.0.1', 0)
  const close = (): Promise<void> =>
    new Promise<void>(resolve => {
      const idx = activeServers.indexOf(server)
      if (idx >= 0) {
        activeServers.splice(idx, 1)
      }
      server.close(() => {
        resolve()
      })
      server.closeAllConnections()
    })
  return { server, port: bound.port, close }
}

describe('Metal serve completion pipeline and HTTP server', () => {
  afterEach(async () => {
    while (activeServers.length > 0) {
      const server = activeServers.pop()
      if (server !== undefined) {
        await new Promise<void>(resolve => {
          server.close(() => {
            resolve()
          })
          server.closeAllConnections()
        })
      }
    }
    while (cleanupDirs.length > 0) {
      const dir = cleanupDirs.pop()
      if (dir !== undefined) {
        rmSync(dir, { recursive: true, force: true })
      }
    }
  })

  it('invalidates prefix checkpoint on aborted request before generation', async () => {
    const adapter = new FakeAdapter('OK')
    adapter.prefixCache.machine.setCache({
      checkpoint: 128,
      tokens: makeRange(128),
      context: adapter.context,
      model: null,
      abi: PREFIX_CACHE_ABI,
    })
    const ac = new AbortController()
    ac.abort()

    await expect(
      adapter.completion(
        { messages: [{ role: 'user', content: 'x' }] },
        { signal: ac.signal },
      ),
    ).rejects.toThrow(/Client disconnected/)
    expect(adapter.prefixCache.cache).toBeNull()
  })

  it('rejects streaming unsupported options with 400 JSON before SSE headers and echoes client model alias', async () => {
    const { port, close } = await startTestServer(new FakeAdapter('OK'))
    try {
      const bad = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hello' }],
          stream: true,
          best_of: 2,
        }),
      )
      expect(bad.status).toBe(400)
      expect(bad.headers['content-type']).toBe('application/json')
      expect((bad.json()['error'] as Record<string, unknown>)['type']).toBe(
        'invalid_request_error',
      )

      const ok = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hello' }],
          stream: true,
        }),
      )
      expect(ok.status).toBe(200)
      expect(ok.text).toContain('"content":"OK"')
      expect(ok.text).toContain('data: [DONE]')

      const aliasRes = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          model: 'openai/gpt-4.1',
          messages: [{ role: 'user', content: 'hello' }],
        }),
      )
      expect(aliasRes.status).toBe(200)
      expect(aliasRes.json()['model']).toBe('openai/gpt-4.1')
    } finally {
      await close()
    }
  })

  it('validates json_schema before emit, buffers streaming structured output, and fails closed on mismatch or incomplete UTF-8', async () => {
    const schema = {
      type: 'json_schema',
      json_schema: {
        strict: true,
        schema: {
          oneOf: [
            {
              type: 'object',
              required: ['verdict', 'explanation'],
              properties: {
                verdict: { const: 'regression' },
                explanation: { type: 'string', maxLength: 12 },
              },
              additionalProperties: false,
            },
            {
              type: 'object',
              required: ['verdict'],
              properties: {
                verdict: { enum: ['no finding', 'unknown'] },
                ignored: {},
              },
              additionalProperties: false,
            },
          ],
        },
      },
    }

    const adapter = new FakeAdapter(
      '{"verdict":"regression","explanation":"valid"}',
    )
    const result = await adapter.completion({
      messages: [{ role: 'user', content: 'review' }],
      max_tokens: 20,
      top_k: 1,
      response_format: schema,
    })
    expect((result.parsed as Record<string, unknown>)['verdict']).toBe(
      'regression',
    )
    expect(adapter.requestedCount).toBe(20)

    // Streaming with json_schema buffers until final validation and only decodes once.
    const chunks: string[] = []
    const streamed = new FakeAdapter(
      '{"verdict":"regression","explanation":"valid"}',
    )
    await streamed.completion(
      {
        messages: [{ role: 'user', content: 'review' }],
        max_tokens: 20,
        response_format: schema,
      },
      {
        onText: delta => {
          chunks.push(delta)
        },
      },
    )
    expect(chunks).toEqual([])
    expect(streamed.decodeCalls).toBe(1)

    // Schema mismatch fails closed with 502 invalid_model_output.
    const mismatch = new FakeAdapter('{"verdict":"regression","extra":true}')
    await expect(
      mismatch.completion({
        messages: [{ role: 'user', content: 'review' }],
        max_tokens: 20,
        response_format: {
          type: 'json_schema',
          json_schema: {
            schema: {
              type: 'object',
              required: ['verdict'],
              properties: { verdict: { const: 'regression' } },
              additionalProperties: false,
            },
          },
        },
      }),
    ).rejects.toThrow(/does not match/)

    // Incomplete UTF-8 replacement character fails closed.
    const badUtf8 = new FakeAdapter('{"verdict":"unknown"}\ufffd')
    await expect(
      badUtf8.completion({
        messages: [{ role: 'user', content: 'review' }],
        max_tokens: 20,
      }),
    ).rejects.toThrow(/incomplete UTF-8/)
  })

  it('rejects output window overrun, overlong prompts, and unknown decoding options', async () => {
    const adapter = new FakeAdapter('{}', 120, { context: 128 })
    const args = {
      messages: [{ role: 'user', content: 'review' }],
      max_tokens: 10,
    }
    await expect(adapter.completion(args)).rejects.toThrow(/9 tokens remain/)

    const overlong = new FakeAdapter('OK', 130, { context: 128 })
    try {
      await overlong.completion({
        messages: [{ role: 'user', content: 'long' }],
      })
      expect.unreachable('Expected context_length_exceeded')
    } catch (error) {
      expect(error).toBeInstanceOf(AdapterError)
      const adapterErr = error as AdapterError
      expect(adapterErr.message).toMatch(
        /Prompt uses 130 tokens.*leaves 0 tokens/,
      )
      expect(adapterErr.code).toBe('context_length_exceeded')
    }

    await expect(adapter.completion({ ...args, best_of: 2 })).rejects.toThrow(
      /Unsupported option/,
    )
  })

  it('returns OpenAI tool_calls in JSON and SSE deltas and enforces strict vs non-strict schema validation', async () => {
    const tools = [
      {
        type: 'function',
        function: {
          name: 'read_file',
          description: 'Read a file',
          parameters: {
            type: 'object',
            properties: {
              path: { type: 'string', description: 'Path' },
            },
            required: ['path'],
            additionalProperties: false,
          },
        },
      },
    ]

    const adapter = new FakeAdapter('')
    adapter.toolCalls = [
      {
        id: 'call-native-1',
        type: 'function',
        function: { name: 'read_file', arguments: { path: 'README.md' } },
      },
    ]
    const body = {
      messages: [{ role: 'user', content: 'Read README.md' }],
      tools,
    }
    const direct = await adapter.completion(body)
    expect(direct.finishReason).toBe('tool_calls')

    const { port, close } = await startTestServer(adapter)
    try {
      const jsonRes = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify(body),
      )
      expect(jsonRes.status).toBe(200)
      const payload = jsonRes.json()
      const choice = (payload['choices'] as Array<Record<string, unknown>>)[0]!
      expect(choice['finish_reason']).toBe('tool_calls')
      const message = choice['message'] as Record<string, unknown>
      expect(message['content']).toBeNull()
      const calls = message['tool_calls'] as Array<Record<string, unknown>>
      expect((calls[0]!['function'] as Record<string, unknown>)['name']).toBe(
        'read_file',
      )

      const sseRes = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({ ...body, stream: true }),
      )
      expect(sseRes.status).toBe(200)
      expect(sseRes.text).toContain('"finish_reason":"tool_calls"')
      expect(sseRes.text).toContain(
        '"arguments":"{\\"path\\":\\"README.md\\"}"',
      )
    } finally {
      await close()
    }

    // Non-strict (omitted or false) returns 200 and logs mismatch; strict: true returns 502.
    const strictCases: Array<readonly [boolean | undefined, number]> = [
      [undefined, 200],
      [false, 200],
      [true, 502],
    ]
    for (const [strict, expectedStatus] of strictCases) {
      const mismatchAdapter = new FakeAdapter('')
      mismatchAdapter.toolCalls = [
        {
          id: 'call-native-1',
          type: 'function',
          function: { name: 'read_file', arguments: '{}' },
        },
      ]
      const fnDef: Record<string, unknown> = {
        name: 'read_file',
        parameters: {
          type: 'object',
          properties: { path: { type: 'string' } },
          required: ['path'],
          additionalProperties: false,
        },
      }
      if (strict !== undefined) {
        fnDef['strict'] = strict
      }
      const srv = await startTestServer(mismatchAdapter)
      try {
        const res = await sendHttp(
          srv.port,
          'POST',
          '/v1/chat/completions',
          JSON.stringify({
            messages: [{ role: 'user', content: 'Read a file' }],
            tools: [{ type: 'function', function: fnDef }],
            max_tokens: 20,
          }),
        )
        expect(res.status).toBe(expectedStatus)
        const data = res.json()
        if (expectedStatus === 200) {
          const c = (data['choices'] as Array<Record<string, unknown>>)[0]!
          expect(c['finish_reason']).toBe('tool_calls')
          const tc = (
            (c['message'] as Record<string, unknown>)['tool_calls'] as Array<
              Record<string, unknown>
            >
          )[0]!
          expect((tc['function'] as Record<string, unknown>)['arguments']).toBe(
            '{}',
          )
          expect(mismatchAdapter.stderrLines.join('')).toContain(
            'metal-tool-schema-mismatch name=read_file',
          )
        } else {
          expect((data['error'] as Record<string, unknown>)['type']).toBe(
            'invalid_model_output',
          )
        }
      } finally {
        await srv.close()
      }
    }
  })

  it('streams tool deltas before guest finishes and emits SSE error without [DONE] on invalid final call', async () => {
    const tools = [
      {
        type: 'function',
        function: {
          name: 'read_file',
          parameters: {
            type: 'object',
            properties: { path: { type: 'string' } },
            required: ['path'],
            additionalProperties: false,
          },
        },
      },
    ]

    for (const invalid of [false, true]) {
      const adapter = new IncrementalToolAdapter(invalid)
      const { port, close } = await startTestServer(adapter)
      let reader: LineReader | null = null
      let abortClient: (() => void) | null = null
      try {
        const opened = await openStreamingRequest(
          port,
          '/v1/chat/completions',
          {
            messages: [{ role: 'user', content: 'Read README.md' }],
            tools,
            stream: true,
            max_tokens: 20,
          },
        )
        reader = opened.reader
        abortClient = opened.abort

        const roleChunk = await readNextDataFrame(reader)
        const roleChoice = (
          roleChunk['choices'] as Array<Record<string, unknown>>
        )[0]!
        expect((roleChoice['delta'] as Record<string, unknown>)['role']).toBe(
          'assistant',
        )

        const toolChunk = await readNextDataFrame(reader)
        const toolChoice = (
          toolChunk['choices'] as Array<Record<string, unknown>>
        )[0]!
        const delta = (
          (toolChoice['delta'] as Record<string, unknown>)[
            'tool_calls'
          ] as Array<Record<string, unknown>>
        )[0]!
        const fn = delta['function'] as Record<string, unknown>
        expect(fn['name']).toBe('read_file')
        expect(fn['arguments']).toBe('{"path":"REA')
        expect(adapter.started.isSettled).toBe(true)
        expect(adapter.guestFinished.isSettled).toBe(false)

        adapter.allowFinish.resolve()
        const rest = await readRestOfStream(reader)
        expect(rest).not.toContain('<|tool_call>')
        if (invalid) {
          expect(rest).toContain('"error"')
          expect(rest).not.toContain('[DONE]')
        } else {
          expect(rest).toContain('"finish_reason":"tool_calls"')
          expect(rest).toContain('[DONE]')
        }
      } finally {
        adapter.allowFinish.resolve()
        reader?.close()
        abortClient?.()
        await close()
      }
    }
  })

  it('streams plain text incrementally before guest finishes when optional tools are advertised', async () => {
    const tools = [
      {
        type: 'function',
        function: {
          name: 'read_file',
          parameters: {
            type: 'object',
            properties: { path: { type: 'string' } },
          },
        },
      },
    ]
    const adapter = new IncrementalTextWithToolsAdapter()
    const { port, close } = await startTestServer(adapter)
    let reader: LineReader | null = null
    let abortClient: (() => void) | null = null
    try {
      const opened = await openStreamingRequest(port, '/v1/chat/completions', {
        messages: [{ role: 'user', content: 'Say hello.' }],
        tools,
        stream: true,
        max_tokens: 20,
      })
      reader = opened.reader
      abortClient = opened.abort

      const roleChunk = await readNextDataFrame(reader)
      expect(
        (
          (roleChunk['choices'] as Array<Record<string, unknown>>)[0]![
            'delta'
          ] as Record<string, unknown>
        )['role'],
      ).toBe('assistant')

      const textChunk = await readNextDataFrame(reader)
      const firstContent = (
        (textChunk['choices'] as Array<Record<string, unknown>>)[0]![
          'delta'
        ] as Record<string, unknown>
      )['content']
      expect(firstContent).toBe('Hel')
      expect(adapter.started.isSettled).toBe(true)
      expect(adapter.guestFinished.isSettled).toBe(false)

      adapter.allowFinish.resolve()
      const rest = await readRestOfStream(reader)
      const remainingFrames = parseSseFrames(rest)
      const allFrames = [textChunk, ...remainingFrames]
      const content = allFrames
        .map(frame => {
          const choices = frame['choices'] as Array<Record<string, unknown>>
          const delta = choices[0]?.['delta'] as
            | Record<string, unknown>
            | undefined
          return typeof delta?.['content'] === 'string' ? delta['content'] : ''
        })
        .join('')
      expect(content).toBe('Hello')
      expect(rest).toContain('"finish_reason":"stop"')
      expect(rest).toContain('[DONE]')
    } finally {
      adapter.allowFinish.resolve()
      reader?.close()
      abortClient?.()
      await close()
    }
  })

  it('forwards non-greedy sampler options and treats text response_format as plain text', async () => {
    const adapter = new FakeAdapter('OK')
    await adapter.completion({
      messages: [{ role: 'user', content: 'hello' }],
      max_tokens: 20,
      temperature: 0.8,
      top_p: 0.9,
      seed: 17,
      presence_penalty: 0.2,
      frequency_penalty: 0.1,
    })
    expect(adapter.sampler).toEqual({
      temperature: 0.8,
      top_p: 0.9,
      top_k: 40,
      presence_penalty: 0.2,
      frequency_penalty: 0.1,
      seed: 17,
      prompt_tokens: makeRange(10),
    })

    const plainAdapter = new FakeAdapter('plain answer')
    const plainRes = await plainAdapter.completion({
      messages: [{ role: 'user', content: 'hello' }],
      max_tokens: 20,
      response_format: { type: 'text' },
    })
    expect(plainRes.text).toBe('plain answer')
    expect(plainAdapter.sampler).toBeNull()
  })

  it('hides split stop sequences across tokens from both stream deltas and usage', async () => {
    const adapter = new SplitStopAdapter('')
    const chunks: string[] = []
    const result = await adapter.completion(
      {
        messages: [{ role: 'user', content: 'hello' }],
        max_tokens: 20,
        stop: '<END>',
      },
      {
        onText: delta => {
          chunks.push(delta)
        },
      },
    )
    expect(result.text).toBe('answer')
    expect(result.completionTokens).toBe(3)
    expect(chunks.join('')).toBe('answer')
    expect(result.finishReason).toBe('stop')

    const { port, close } = await startTestServer(new SplitStopAdapter(''))
    try {
      const res = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hello' }],
          max_tokens: 20,
          stream: true,
          stop: '<END>',
          stream_options: { include_usage: true },
        }),
      )
      expect(res.status).toBe(200)
      const frames = parseSseFrames(res.text)
      const emitted = frames
        .filter(
          frame =>
            Array.isArray(frame['choices']) &&
            (frame['choices'] as unknown[]).length > 0,
        )
        .map(frame => {
          const choice = (
            frame['choices'] as Array<Record<string, unknown>>
          )[0]!
          const delta = choice['delta'] as Record<string, unknown>
          return typeof delta['content'] === 'string' ? delta['content'] : ''
        })
        .join('')
      expect(emitted).toBe('answer')
      expect(res.text).not.toContain('<END>')
      expect(frames[frames.length - 1]!['usage']).toEqual({
        prompt_tokens: 10,
        completion_tokens: 3,
        total_tokens: 13,
        prompt_tokens_details: { cached_tokens: 0 },
      })
    } finally {
      await close()
    }
  })

  it('cancels buffered JSON and tool generations when the HTTP client disconnects', async () => {
    const extras: Array<Record<string, unknown>> = [
      { response_format: { type: 'json_object' } },
      {
        tools: [
          {
            type: 'function',
            function: { name: 'read_file', parameters: { type: 'object' } },
          },
        ],
      },
    ]

    for (const extra of extras) {
      const adapter = new SlowAdapter()
      const { port, close } = await startTestServer(adapter)
      try {
        const payload = Buffer.from(
          JSON.stringify({
            messages: [{ role: 'user', content: 'do work' }],
            max_tokens: 20,
            stream: true,
            ...extra,
          }),
          'utf8',
        )
        const req = httpRequest({
          host: '127.0.0.1',
          port,
          method: 'POST',
          path: '/v1/chat/completions',
          agent: false,
          headers: {
            'Content-Type': 'application/json',
            'Content-Length': payload.byteLength,
          },
        })
        req.on('error', () => {})
        req.write(payload)
        req.end()

        await withTimeout(
          adapter.started.promise,
          2000,
          'SlowAdapter did not start',
        )
        req.destroy()
        await withTimeout(
          adapter.cancelled.promise,
          2000,
          'Expected client disconnect to cancel buffered generation',
        )
      } finally {
        await close()
      }
    }
  })

  it('supports llama-server route aliases (/v1/health, /ready, /v1/ready, /models, /chat/completions, /chat/completions/input_tokens)', async () => {
    const { port, close } = await startTestServer(new FakeAdapter('OK'))
    try {
      for (const path of ['/v1/health', '/ready', '/v1/ready']) {
        const res = await sendHttp(port, 'GET', path)
        expect(res.status).toBe(200)
        expect(res.json()).toEqual({ status: 'ok' })
      }

      const v1Models = await sendHttp(port, 'GET', '/v1/models')
      expect(v1Models.status).toBe(200)
      const v1ModelsPayload = v1Models.json()
      expect(v1ModelsPayload['object']).toBe('list')
      expect(Array.isArray(v1ModelsPayload['data'])).toBe(true)

      const models = await sendHttp(port, 'GET', '/models')
      expect(models.status).toBe(200)
      expect(models.json()).toEqual(v1ModelsPayload)

      const bodyStr = JSON.stringify({
        messages: [{ role: 'user', content: 'hello' }],
      })
      const inputTokens = await sendHttp(
        port,
        'POST',
        '/chat/completions/input_tokens',
        bodyStr,
      )
      expect(inputTokens.status).toBe(200)
      expect(inputTokens.json()).toEqual({ input_tokens: 10 })

      const chat = await sendHttp(port, 'POST', '/chat/completions', bodyStr)
      expect(chat.status).toBe(200)
      const chatPayload = chat.json()
      expect(chatPayload['object']).toBe('chat.completion')
      const choice = (
        chatPayload['choices'] as Array<Record<string, unknown>>
      )[0]!
      expect(choice['message']).toEqual({ role: 'assistant', content: 'OK' })
      expect(choice['finish_reason']).toBe('stop')
    } finally {
      await close()
    }
  })

  it('handles harmless fields, cache_prompt=false, cached_tokens in JSON/SSE usage, image_url 400, and invalid stream_options', async () => {
    // 1. Non-text content parts (image_url) return HTTP 400.
    const realPromptAdapter = new FakeAdapter('OK', 10, {
      tokenizer: op =>
        op === 'apply-template'
          ? { prompt: 'rendered' }
          : { tokens: [1, 2, 3] },
    })
    realPromptAdapter.tokenizePrompt =
      MetalAdapter.prototype.tokenizePrompt.bind(realPromptAdapter)
    const imgSrv = await startTestServer(realPromptAdapter)
    try {
      const imgRes = await sendHttp(
        imgSrv.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [
            {
              role: 'user',
              content: [
                {
                  type: 'image_url',
                  image_url: { url: 'https://example.com/a.png' },
                },
              ],
            },
          ],
        }),
      )
      expect(imgRes.status).toBe(400)
      expect((imgRes.json()['error'] as Record<string, unknown>)['type']).toBe(
        'invalid_request_error',
      )
    } finally {
      await imgSrv.close()
    }

    // 2. Harmless fields on /chat/completions alias + invalid stream_options -> 400.
    const aliasSrv = await startTestServer(new FakeAdapter('OK'))
    try {
      const okRes = await sendHttp(
        aliasSrv.port,
        'POST',
        '/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          slot_id: 2,
          metadata: { request_id: 'req-1' },
          store: true,
          reasoning_effort: 'medium',
          service_tier: 'auto',
          stream_options: { include_usage: false },
        }),
      )
      expect(okRes.status).toBe(200)
      const okChoice = (
        okRes.json()['choices'] as Array<Record<string, unknown>>
      )[0]!
      expect((okChoice['message'] as Record<string, unknown>)['content']).toBe(
        'OK',
      )

      for (const badOptions of [
        { unknown: true },
        { include_usage: 'yes' },
        'bad',
      ]) {
        const errRes = await sendHttp(
          aliasSrv.port,
          'POST',
          '/v1/chat/completions',
          JSON.stringify({
            messages: [{ role: 'user', content: 'hi' }],
            stream_options: badOptions,
          }),
        )
        expect(errRes.status).toBe(400)
        expect(
          (errRes.json()['error'] as Record<string, unknown>)['type'],
        ).toBe('invalid_request_error')
      }
    } finally {
      await aliasSrv.close()
    }

    // 3. cached_tokens in JSON & SSE usage and cache_prompt: false bypass.
    const tmpDir = mkdtempSync(join(tmpdir(), 'aiah-cached-http-'))
    cleanupDirs.push(tmpDir)
    const modelPath = join(tmpDir, 'model.gguf')
    writeFileSync(modelPath, 'model')

    const cachedAdapter = new FakeAdapter('OK', 256, {
      context: 1024,
      model: modelPath,
    })
    cachedAdapter.prefixCache.highRamPath = '/private/job-high-ram'
    cachedAdapter.prefixCache.prefixCacheEnabled = true
    cachedAdapter.prefixCache.prefixModelIdentity = getModelIdentity(modelPath)

    await expect(
      cachedAdapter.completion({
        messages: [{ role: 'user', content: 'hi' }],
        cache_prompt: 'false',
      }),
    ).rejects.toThrow(/cache_prompt must be a boolean/)

    const harmless = {
      slot_id: 0,
      metadata: { trace: 'abc' },
      store: false,
      reasoning_effort: 'low',
      service_tier: 'default',
    }

    const { port, close } = await startTestServer(cachedAdapter)
    try {
      // Cold run -> 0 cached tokens, saves checkpoint at 240.
      const cold = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [
            { role: 'user', content: [{ type: 'text', text: 'hello' }] },
          ],
          max_tokens: 8,
          ...harmless,
        }),
      )
      expect(cold.status).toBe(200)
      expect(
        (cold.json()['usage'] as Record<string, unknown>)[
          'prompt_tokens_details'
        ],
      ).toEqual({ cached_tokens: 0 })
      expect(cachedAdapter.cachePlan).toEqual([0, 240])

      // Second run reuses 240 cached tokens in non-streaming usage.
      const warm = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hello' }],
          max_tokens: 8,
          ...harmless,
        }),
      )
      expect(warm.status).toBe(200)
      expect(
        (warm.json()['usage'] as Record<string, unknown>)[
          'prompt_tokens_details'
        ],
      ).toEqual({ cached_tokens: 240 })
      expect(cachedAdapter.cachePlan).toEqual([240, 240])

      // Streaming with include_usage also reports cached_tokens.
      const streamed = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hello' }],
          max_tokens: 8,
          stream: true,
          stream_options: { include_usage: true },
          ...harmless,
        }),
      )
      expect(streamed.status).toBe(200)
      const frames = parseSseFrames(streamed.text)
      expect(
        (frames[frames.length - 1]!['usage'] as Record<string, unknown>)[
          'prompt_tokens_details'
        ],
      ).toEqual({ cached_tokens: 240 })

      // cache_prompt: false bypasses prefix plan and reports 0 cached tokens.
      const nocache = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hello' }],
          max_tokens: 8,
          cache_prompt: false,
          ...harmless,
        }),
      )
      expect(nocache.status).toBe(200)
      expect(
        (nocache.json()['usage'] as Record<string, unknown>)[
          'prompt_tokens_details'
        ],
      ).toEqual({ cached_tokens: 0 })
      expect(cachedAdapter.cachePlan).toEqual([0, 0])
      expect(cachedAdapter.prefixCache.pending).toBeNull()
    } finally {
      await close()
    }
  })

  it('succeeds when lock is released before timeout and returns 503 server_busy after timeout', async () => {
    const adapter = new FakeAdapter('OK', 10, { lockTimeoutMs: 50 })

    expect(await adapter.transactionLock.acquire()).toBe(true)
    const timer = setTimeout(() => {
      adapter.transactionLock.release()
    }, 10)
    try {
      const res = await adapter.completion({
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 4,
      })
      expect(res.text).toBe('OK')
    } finally {
      clearTimeout(timer)
    }

    expect(await adapter.transactionLock.acquire()).toBe(true)
    try {
      await adapter.completion({
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 4,
      })
      expect.unreachable('Expected 503 server_busy')
    } catch (error) {
      expect(error).toBeInstanceOf(AdapterError)
      const adapterErr = error as AdapterError
      expect(adapterErr.status).toBe(503)
      expect(adapterErr.code).toBe('server_busy')
    } finally {
      adapter.transactionLock.release()
    }
  })

  it('enforces tool_choice none, required, and named function HTTP parity', async () => {
    const tools = [
      {
        type: 'function',
        function: { name: 'foo', parameters: { type: 'object' } },
      },
      {
        type: 'function',
        function: { name: 'bar', parameters: { type: 'object' } },
      },
    ]

    class ToolParityAdapter extends FakeAdapter {
      readonly templateCalls: Array<Record<string, unknown>> = []

      constructor(output = '', toolCalls: Array<Record<string, unknown>> = []) {
        super(output)
        this.toolCalls = toolCalls
      }

      override async tokenizePrompt(
        ...args: Parameters<MetalAdapter['tokenizePrompt']>
      ): Promise<number[]> {
        return MetalAdapter.prototype.tokenizePrompt.apply(this, args)
      }

      override async tokenizerRequest(
        op: string,
        payload: Record<string, unknown>,
      ): Promise<Record<string, unknown>> {
        if (op === 'apply-template') {
          this.templateCalls.push(payload)
          return { prompt: 'rendered' }
        }
        if (op === 'prompt-tokens') {
          return { tokens: [1, 2, 3] }
        }
        return super.tokenizerRequest(op, payload)
      }
    }

    // 1. tool_choice: "none" strips tools, ignores parsed tool_calls, permits response_format.
    const noneAdapter = new ToolParityAdapter('{"ok":true}', [
      {
        id: 'c1',
        type: 'function',
        function: { name: 'foo', arguments: '{}' },
      },
    ])
    const srv1 = await startTestServer(noneAdapter)
    try {
      const res = await sendHttp(
        srv1.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          tools,
          tool_choice: 'none',
          response_format: { type: 'json_object' },
        }),
      )
      expect(res.status).toBe(200)
      const payload = res.json()
      const choice = (payload['choices'] as Array<Record<string, unknown>>)[0]!
      expect(choice['finish_reason']).toBe('stop')
      expect(choice['message']).toEqual({
        role: 'assistant',
        content: '{"ok":true}',
      })
      expect(noneAdapter.templateCalls[0]!['tools']).toEqual([])
      expect(noneAdapter.templateCalls[0]!['tool_choice']).toBe('none')
    } finally {
      await srv1.close()
    }

    // 2. Named tool_choice filters tools to selected function & sets required; unknown name / conflict -> 400.
    const namedAdapter = new ToolParityAdapter('', [
      {
        id: 'c1',
        type: 'function',
        function: { name: 'foo', arguments: '{}' },
      },
    ])
    const srv2 = await startTestServer(namedAdapter)
    try {
      const res = await sendHttp(
        srv2.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'call foo' }],
          tools,
          tool_choice: { type: 'function', function: { name: 'foo' } },
        }),
      )
      expect(res.status).toBe(200)
      const choice = (
        res.json()['choices'] as Array<Record<string, unknown>>
      )[0]!
      expect(choice['finish_reason']).toBe('tool_calls')
      const tc = (
        (choice['message'] as Record<string, unknown>)['tool_calls'] as Array<
          Record<string, unknown>
        >
      )[0]!
      expect((tc['function'] as Record<string, unknown>)['name']).toBe('foo')
      const sentTools = namedAdapter.templateCalls[0]!['tools'] as Array<
        Record<string, unknown>
      >
      expect(
        sentTools.map(t => (t['function'] as Record<string, unknown>)['name']),
      ).toEqual(['foo'])
      expect(namedAdapter.templateCalls[0]!['tool_choice']).toBe('required')

      const badName = await sendHttp(
        srv2.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'call missing' }],
          tools,
          tool_choice: { type: 'function', function: { name: 'unknown_fn' } },
        }),
      )
      expect(badName.status).toBe(400)
      expect((badName.json()['error'] as Record<string, unknown>)['type']).toBe(
        'invalid_request_error',
      )

      const conflict = await sendHttp(
        srv2.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'both' }],
          tools,
          tool_choice: 'required',
          response_format: { type: 'json_object' },
        }),
      )
      expect(conflict.status).toBe(400)
    } finally {
      await srv2.close()
    }

    // 3. tool_choice: "required" without tools -> 400; with tools but no emitted call -> 502.
    const reqAdapter = new ToolParityAdapter('plain text without tool call', [])
    const srv3 = await startTestServer(reqAdapter)
    try {
      const noTools = await sendHttp(
        srv3.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'need tool' }],
          tool_choice: 'required',
        }),
      )
      expect(noTools.status).toBe(400)

      const missed = await sendHttp(
        srv3.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'need tool' }],
          tools,
          tool_choice: 'required',
        }),
      )
      expect(missed.status).toBe(502)
      expect((missed.json()['error'] as Record<string, unknown>)['type']).toBe(
        'invalid_model_output',
      )
    } finally {
      await srv3.close()
    }
  })

  it('enforces response_format json_object (including ```json fence), json_schema, and bad types HTTP parity', async () => {
    // 1. json_object strips ```json fence and rejects unsupported type with 400.
    const srv1 = await startTestServer(
      new FakeAdapter('```json\n{"status":"ok"}\n```'),
    )
    try {
      const ok = await sendHttp(
        srv1.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'json' }],
          response_format: { type: 'json_object' },
        }),
      )
      expect(ok.status).toBe(200)
      const choice = (
        ok.json()['choices'] as Array<Record<string, unknown>>
      )[0]!
      expect((choice['message'] as Record<string, unknown>)['content']).toBe(
        '{"status":"ok"}',
      )

      const badFmt = await sendHttp(
        srv1.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'xml' }],
          response_format: { type: 'xml' },
        }),
      )
      expect(badFmt.status).toBe(400)
      expect((badFmt.json()['error'] as Record<string, unknown>)['type']).toBe(
        'invalid_request_error',
      )
    } finally {
      await srv1.close()
    }

    // 2. json_object rejects non-object JSON and non-JSON with 502.
    for (const badOutput of ['[1,2,3]', 'not json']) {
      const srv = await startTestServer(new FakeAdapter(badOutput))
      try {
        const res = await sendHttp(
          srv.port,
          'POST',
          '/v1/chat/completions',
          JSON.stringify({
            messages: [{ role: 'user', content: 'json' }],
            response_format: { type: 'json_object' },
          }),
        )
        expect(res.status).toBe(502)
        expect((res.json()['error'] as Record<string, unknown>)['type']).toBe(
          'invalid_model_output',
        )
      } finally {
        await srv.close()
      }
    }

    // 3. json_schema mismatch -> 502; unsupported schema -> 400.
    const schemaAdapter = new FakeAdapter('{"verdict":"other"}', 10, {
      tokenizer: op =>
        op === 'apply-template'
          ? { prompt: 'rendered' }
          : { tokens: [1, 2, 3] },
    })
    schemaAdapter.tokenizePrompt =
      MetalAdapter.prototype.tokenizePrompt.bind(schemaAdapter)
    const srv3 = await startTestServer(schemaAdapter)
    try {
      const mismatch = await sendHttp(
        srv3.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'review' }],
          response_format: {
            type: 'json_schema',
            json_schema: {
              schema: {
                type: 'object',
                required: ['verdict'],
                properties: { verdict: { const: 'ok' } },
                additionalProperties: false,
              },
            },
          },
        }),
      )
      expect(mismatch.status).toBe(502)
      expect(
        (mismatch.json()['error'] as Record<string, unknown>)['type'],
      ).toBe('invalid_model_output')

      const badSchema = await sendHttp(
        srv3.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'review' }],
          response_format: {
            type: 'json_schema',
            json_schema: {
              schema: { type: 'object', patternProperties: {} },
            },
          },
        }),
      )
      expect(badSchema.status).toBe(400)
      expect(
        (badSchema.json()['error'] as Record<string, unknown>)['type'],
      ).toBe('invalid_request_error')
    } finally {
      await srv3.close()
    }
  })

  it('enforces max_tokens vs max_completion_tokens and context_length_exceeded over HTTP', async () => {
    const adapter = new FakeAdapter('OK', 100, { context: 128 })
    const srv = await startTestServer(adapter)
    try {
      // max_completion_tokens overrides max_tokens.
      const res = await sendHttp(
        srv.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          max_tokens: 12,
          max_completion_tokens: 5,
        }),
      )
      expect(res.status).toBe(200)
      expect(adapter.requestedCount).toBe(5)

      // Invalid / non-positive token limits -> 400.
      for (const field of ['max_tokens', 'max_completion_tokens']) {
        for (const bad of [0, -3, true, '5']) {
          const err = await sendHttp(
            srv.port,
            'POST',
            '/v1/chat/completions',
            JSON.stringify({
              messages: [{ role: 'user', content: 'hi' }],
              [field]: bad,
            }),
          )
          expect(err.status).toBe(400)
          expect((err.json()['error'] as Record<string, unknown>)['type']).toBe(
            'invalid_request_error',
          )
        }
      }

      // Requested completion exceeding remaining context -> 400 context_length_exceeded.
      const overRem = await sendHttp(
        srv.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          max_completion_tokens: 40,
        }),
      )
      expect(overRem.status).toBe(400)
      expect((overRem.json()['error'] as Record<string, unknown>)['type']).toBe(
        'context_length_exceeded',
      )
    } finally {
      await srv.close()
    }

    // Prompt exceeding context -> 400 context_length_exceeded.
    const overPrompt = new FakeAdapter('OK', 130, { context: 128 })
    const srv2 = await startTestServer(overPrompt)
    try {
      const res = await sendHttp(
        srv2.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'long' }],
        }),
      )
      expect(res.status).toBe(400)
      expect((res.json()['error'] as Record<string, unknown>)['type']).toBe(
        'context_length_exceeded',
      )
    } finally {
      await srv2.close()
    }
  })

  it('satisfies SSE contract (headers, frames, include_usage, and finish_reason=length)', async () => {
    class UnstoppedAdapter extends FakeAdapter {
      override async generate(
        _tokens: readonly number[],
        _count: number,
        options: GenerateOptions = {},
      ): Promise<number[]> {
        const generated = [7, 8]
        if (options.onToken !== undefined) {
          await options.onToken(generated)
        }
        return generated
      }
    }

    const srv1 = await startTestServer(new FakeAdapter('Hello'))
    try {
      // Default stream (include_usage omitted): no usage key on frames.
      const res = await sendHttp(
        srv1.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          stream: true,
        }),
      )
      expect(res.status).toBe(200)
      expect(res.headers['content-type']).toBe('text/event-stream')
      expect(res.headers['cache-control']).toBe('no-cache')
      expect(res.text.endsWith('data: [DONE]\n\n')).toBe(true)
      const frames = parseSseFrames(res.text)
      expect(
        frames.every(frame => frame['object'] === 'chat.completion.chunk'),
      ).toBe(true)
      expect(frames.every(frame => !Object.hasOwn(frame, 'usage'))).toBe(true)
      expect(frames[0]!['choices']).toEqual([
        { index: 0, delta: { role: 'assistant' }, finish_reason: null },
      ])
      expect(frames[1]!['choices']).toEqual([
        { index: 0, delta: { content: 'Hello' }, finish_reason: null },
      ])
      expect(frames[frames.length - 1]!['choices']).toEqual([
        { index: 0, delta: {}, finish_reason: 'stop' },
      ])

      // With stream_options.include_usage=true: earlier frames have usage=null, final frame has choices=[] + usage.
      const incRes = await sendHttp(
        srv1.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          stream: true,
          stream_options: { include_usage: true },
        }),
      )
      expect(incRes.status).toBe(200)
      expect(incRes.text.endsWith('data: [DONE]\n\n')).toBe(true)
      const incFrames = parseSseFrames(incRes.text)
      expect(
        incFrames.slice(0, -1).every(frame => frame['usage'] === null),
      ).toBe(true)
      expect(incFrames[incFrames.length - 2]!['choices']).toEqual([
        { index: 0, delta: {}, finish_reason: 'stop' },
      ])
      expect(incFrames[incFrames.length - 1]!['choices']).toEqual([])
      expect(incFrames[incFrames.length - 1]!['usage']).toEqual({
        prompt_tokens: 10,
        completion_tokens: 4,
        total_tokens: 14,
        prompt_tokens_details: { cached_tokens: 0 },
      })
    } finally {
      await srv1.close()
    }

    // Truncated output without stop token emits finish_reason="length".
    const srv2 = await startTestServer(new UnstoppedAdapter('Partial'))
    try {
      const res = await sendHttp(
        srv2.port,
        'POST',
        '/v1/chat/completions',
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          stream: true,
        }),
      )
      expect(res.status).toBe(200)
      const frames = parseSseFrames(res.text)
      const lastChoice = (
        frames[frames.length - 1]!['choices'] as Array<Record<string, unknown>>
      )[0]!
      expect(lastChoice['finish_reason']).toBe('length')
    } finally {
      await srv2.close()
    }
  })

  it('enforces HTTP route/method status codes (404, 501), malformed JSON & invalid UTF-8 400, and 503 server_busy', async () => {
    const adapter = new FakeAdapter('OK', 10, { lockTimeoutMs: 20 })
    const { port, close } = await startTestServer(adapter)
    try {
      for (const path of ['/health', '/healthz']) {
        const res = await sendHttp(port, 'GET', path)
        expect(res.status).toBe(200)
        expect(res.json()).toEqual({ status: 'ok' })
      }

      const notFoundCases: Array<
        readonly [string, string, string | undefined]
      > = [
        ['GET', '/unknown', undefined],
        ['GET', '/v1/chat/completions', undefined],
        ['POST', '/v1/unknown', '{}'],
        ['POST', '/v1/models', '{}'],
      ]
      for (const [method, path, body] of notFoundCases) {
        const res = await sendHttp(port, method, path, body)
        expect(res.status).toBe(404)
        expect((res.json()['error'] as Record<string, unknown>)['type']).toBe(
          'invalid_request_error',
        )
      }

      const putRes = await sendHttp(port, 'PUT', '/v1/chat/completions', '{}')
      expect(putRes.status).toBe(501)

      // Malformed JSON bodies AND invalid UTF-8 0xff -> 400 invalid_request_error.
      const badBodies: Array<string | Buffer> = [
        '',
        '{not-json',
        '[1,2]',
        Buffer.from([0x7b, 0xff, 0x7d]),
      ]
      for (const badBody of badBodies) {
        const res = await sendHttp(
          port,
          'POST',
          '/v1/chat/completions',
          badBody,
        )
        expect(res.status).toBe(400)
        expect((res.json()['error'] as Record<string, unknown>)['type']).toBe(
          'invalid_request_error',
        )
      }

      // Valid request still succeeds cleanly after invalid UTF-8 decoding failure.
      const tokRes = await sendHttp(
        port,
        'POST',
        '/v1/chat/completions/input_tokens',
        JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] }),
      )
      expect(tokRes.status).toBe(200)
      expect(tokRes.json()).toEqual({ input_tokens: 10 })

      // Held transactionLock -> 503 server_busy on both completion and input_tokens endpoints.
      expect(await adapter.transactionLock.acquire()).toBe(true)
      try {
        for (const path of [
          '/v1/chat/completions',
          '/v1/chat/completions/input_tokens',
        ]) {
          const busyRes = await sendHttp(
            port,
            'POST',
            path,
            JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] }),
          )
          expect(busyRes.status).toBe(503)
          expect(
            (busyRes.json()['error'] as Record<string, unknown>)['type'],
          ).toBe('server_busy')
        }
      } finally {
        adapter.transactionLock.release()
      }
    } finally {
      await close()
    }
  })
})
