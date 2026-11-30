// socket-lint: mirror-exempt — cross-module shim protocol and server edge-case tests
import { EventEmitter } from 'node:events'
import { createServer } from 'node:http'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { flattenContent } from '../../../../src/shim/anthropic.mts'
import {
  buildChatCompletionChunks,
  flattenOpenAiContent,
  openAiToBackendMessages,
  replyToChatCompletion,
} from '../../../../src/shim/openai.mts'
import { extractToolCall } from '../../../../src/shim/protocol.mts'
import {
  appendNativeToolDeltas,
  choiceHasOutput,
  closeShimServer,
  handleNativeChatCompletion,
  handleRequest,
  inspectNativeEvents,
  inspectNativeSseEvent,
  isOpenCodeMissingEnvelope,
  isOpenCodeReadSuccess,
  logToolResult,
  nativeErrorDetail,
  openCodeReadOutcome,
  promptOnceForRequest,
  selectShimBackend,
  startShimServer,
  streamAnthropicResponse,
  streamNativeChatCompletion,
  validateAnthropicContentBlocks,
  validateAnthropicRequestShape,
  validateOpenAiRequestShape,
} from '../../../../src/shim/server.mts'
import { buildSseFrames } from '../../../../src/shim/sse.mts'
import { createScriptedBackend } from '../../../_shared/scripted-backend.mts'
import type { AiahBackend } from '../../../../src/backends/types.mts'
import type { AnthropicMessageResult } from '../../../../src/shim/anthropic.mts'
import type {
  OpenAiChatCompletion,
  OpenAiChatRequest,
} from '../../../../src/shim/openai.mts'
import type {
  NativeStreamState,
  ShimServerHandle,
  ShimState,
} from '../../../../src/shim/server.mts'
import type { IncomingMessage, ServerResponse } from 'node:http'

const servers: ShimServerHandle[] = []

afterEach(async () => {
  while (servers.length > 0) {
    const server = servers.pop()!
    await server.close()
  }
})

function nativeState(): NativeStreamState {
  return {
    firstOutput: false,
    rawOutput: '',
    toolCalls: new Map(),
    toolPolicy: {
      names: new Set(['read', 'write']),
      parallel: true,
      required: false,
    },
  }
}

function makeFakeResponse(options?: { emitCloseOnEnd?: boolean }): {
  chunks: string[]
  headers: Record<string, string>
  response: ServerResponse
  statusCode: number
} {
  const emitter = new EventEmitter()
  const chunks: string[] = []
  let statusCode = 0
  let headers: Record<string, string> = {}
  const fake = Object.assign(emitter, {
    destroyed: false,
    end(chunk?: string) {
      if (typeof chunk === 'string') {
        chunks.push(chunk)
      }
      fake.writableEnded = true
      if (options?.emitCloseOnEnd) {
        emitter.emit('close')
      }
    },
    headersSent: false,
    setHeader(name: string, value: string) {
      headers[name.toLowerCase()] = value
    },
    writableEnded: false,
    write(chunk: string) {
      chunks.push(chunk)
      return true
    },
    writeHead(code: number, hdrs?: Record<string, string>) {
      statusCode = code
      fake.headersSent = true
      if (hdrs) {
        headers = { ...headers, ...hdrs }
      }
    },
  })
  return {
    chunks,
    get headers() {
      return headers
    },
    response: fake as unknown as ServerResponse,
    get statusCode() {
      return statusCode
    },
  }
}

describe('Anthropic, OpenAI, protocol, and SSE wire-format edge cases', () => {
  it('handles malformed block fields in Anthropic flattenContent', () => {
    const result = flattenContent([
      { text: 123, type: 'text' },
      { content: 'ok', tool_use_id: 42, type: 'tool_result' },
      { input: { a: 1 }, name: 99, type: 'tool_use' },
    ])
    expect(result).toBe(
      '[tool_result id=unknown]\nok\n{"tool_call":{"input":{"a":1},"name":""}}',
    )
  })

  it('handles null content, non-string text parts, plain assistant turns, and unmatched stop sequences in OpenAI helpers', () => {
    const completion: OpenAiChatCompletion = {
      choices: [
        {
          finish_reason: 'stop',
          index: 0,
          // oxlint-disable-next-line socket/prefer-undefined-over-null -- testing OpenAI null content contract
          message: { content: null, role: 'assistant' },
        },
      ],
      created: 1_760_000_000,
      id: 'chatcmpl-1',
      model: 'local',
      object: 'chat.completion',
      system_fingerprint: 'fp',
      usage: { completion_tokens: 0, prompt_tokens: 1, total_tokens: 1 },
    }
    const frames = buildChatCompletionChunks(completion)
    expect(frames).toHaveLength(2)

    expect(
      flattenOpenAiContent([
        { text: 123, type: 'text' },
        { text: 'valid', type: 'text' },
      ]),
    ).toBe('valid')

    const backendMessages = openAiToBackendMessages({
      messages: [
        { content: 'hi', role: 'user' },
        { content: 'plain assistant reply', role: 'assistant' },
      ],
      model: 'local',
    })
    expect(backendMessages).toEqual([
      { content: 'hi', role: 'user' },
      { content: 'plain assistant reply', role: 'assistant' },
    ])

    const reply = replyToChatCompletion(
      'hello world',
      {
        messages: [{ content: 'hi', role: 'user' }],
        model: 'local',
        stop: ['NOT_PRESENT'],
      },
      { createdAt: 1_760_000_000, fingerprint: 'fp', promptTokens: 2 },
    )
    expect(reply.choices[0]?.message.content).toBe('hello world')
  })

  it('returns undefined from extractToolCall when a brace-delimited block is invalid JSON', () => {
    expect(extractToolCall('{bad: json}', new Set(['Bash']))).toBeUndefined()
  })

  it('emits full text for subsequent text blocks in buildSseFrames when streaming', () => {
    const message: AnthropicMessageResult = {
      content: [
        { text: 'first', type: 'text' },
        { text: 'second', type: 'text' },
      ],
      id: 'msg_1',
      model: 'claude',
      role: 'assistant',
      // oxlint-disable-next-line socket/prefer-undefined-over-null -- Anthropic wire contract
      stop_sequence: null,
      stop_reason: 'end_turn',
      type: 'message',
      usage: {
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        input_tokens: 5,
        output_tokens: 10,
      },
    }
    const frames = buildSseFrames(message, { emittedText: 5 })
    const starts = frames.filter(f => f.event === 'content_block_start')
    expect(starts).toHaveLength(1)
    expect(JSON.parse(starts[0]!.data)).toMatchObject({ index: 1 })
    const deltas = frames.filter(f => f.event === 'content_block_delta')
    expect(deltas).toHaveLength(1)
    expect(JSON.parse(deltas[0]!.data)).toMatchObject({
      delta: { text: 'second', type: 'text_delta' },
      index: 1,
    })
  })
})

describe('shim server tool-trace and OpenCode outcome helpers', () => {
  it('handles non-string non-array tool content in logToolResult', () => {
    const log = vi.fn()
    const state = { log, modelId: 'llama-server' } as unknown as ShimState
    const calls = new Map([
      ['call_obj', { name: 'read', path: 'a.txt', pathHash: 'aaaa' }],
      ['call_undef', { name: 'read', path: 'b.txt', pathHash: 'bbbb' }],
    ])

    logToolResult(
      state,
      {
        content: { ok: true } as unknown as string,
        role: 'tool',
        tool_call_id: 'call_obj',
      },
      calls,
    )
    logToolResult(
      state,
      {
        content: undefined as unknown as string,
        role: 'tool',
        tool_call_id: 'call_undef',
      },
      calls,
    )
    expect(log).toHaveBeenCalledTimes(2)
    expect(log.mock.calls[0]?.[0]).toContain('outcome=unknown')
    expect(log.mock.calls[1]?.[0]).toContain('outcome=unknown')
  })

  it('classifies primitive JSON, nested result envelopes, error envelopes, and plain objects in openCodeReadOutcome', () => {
    const path = 'src/example.mts'
    expect(openCodeReadOutcome('null', path)).toBe('unknown')
    expect(openCodeReadOutcome('123', path)).toBe('unknown')
    expect(openCodeReadOutcome('[]', path)).toBe('unknown')

    expect(
      openCodeReadOutcome(
        JSON.stringify({
          result: {
            content: [{ text: `Read file ${path}, 0 lines`, type: 'text' }],
          },
        }),
        path,
      ),
    ).toBe('success')

    expect(
      openCodeReadOutcome(
        JSON.stringify({ error: 'Permission denied', isError: true }),
        path,
      ),
    ).toBe('unknown')

    expect(openCodeReadOutcome(JSON.stringify({ ok: true }), path)).toBe(
      'unknown',
    )
  })

  it('checks missing envelope and read success edge cases directly', () => {
    const path = 'missing.txt'
    expect(isOpenCodeMissingEnvelope({}, path)).toBe(false)
    expect(
      isOpenCodeMissingEnvelope(
        { error: `File not found: ${path}`, isError: true },
        path,
      ),
    ).toBe(true)
    expect(
      isOpenCodeMissingEnvelope({ content: [], isError: true }, path),
    ).toBe(false)
    expect(isOpenCodeReadSuccess(`Read file ${path}, 0 lines`, undefined)).toBe(
      false,
    )
  })
})

describe('shim server native SSE and error helpers', () => {
  it('handles non-object errors in nativeErrorDetail', () => {
    expect(nativeErrorDetail(undefined)).toBe('unspecified upstream error')
    expect(nativeErrorDetail(42)).toBe('unspecified upstream error')
  })

  it('classifies empty-choices SSE frames without usage as control', () => {
    expect(inspectNativeSseEvent('data: {"choices":[]}', nativeState())).toBe(
      'control',
    )
  })

  it('detects tool_calls deltas in choiceHasOutput and non-meaningful tool deltas in appendNativeToolDeltas', () => {
    expect(choiceHasOutput({ delta: { tool_calls: [{ index: 0 }] } })).toBe(
      true,
    )
    expect(choiceHasOutput({ delta: { tool_calls: [] } })).toBe(false)

    const state = nativeState()
    expect(
      appendNativeToolDeltas(
        { tool_calls: [{ id: 'call_1', index: 0 }] },
        state,
      ),
    ).toBe(false)
  })

  it('writes [DONE] without calling onWrite when no terminal frames were buffered', async () => {
    const fake = makeFakeResponse()
    const onWrite = vi.fn()
    const result = await inspectNativeEvents(
      'data: [DONE]\n\n',
      fake.response,
      new AbortController().signal,
      () => 'done',
      '',
      onWrite,
    )
    expect(result.doneSeen).toBe(true)
    expect(onWrite).not.toHaveBeenCalled()
    expect(fake.chunks.join('')).toBe('data: [DONE]\n\n')
  })

  it('reports missing finish_reason when a native stream ends before finish_reason and [DONE]', async () => {
    const encoder = new TextEncoder()
    const upstream = new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
            ),
          )
          controller.close()
        },
      }),
    )
    const log = vi.fn()
    const state = { log, modelId: 'llama-server' } as unknown as ShimState
    const fake = makeFakeResponse()
    await streamNativeChatCompletion(
      state,
      upstream,
      fake.response,
      new AbortController().signal,
      performance.now(),
      { names: new Set(), parallel: true, required: false },
    )
    expect(log).toHaveBeenCalledWith(
      expect.stringContaining('finish_reason=missing'),
    )
  })

  it('ignores close events emitted after writableEnded in native, anthropic, and promptOnce handlers', async () => {
    const encoder = new TextEncoder()
    const log = vi.fn()
    const nativeFake = makeFakeResponse({ emitCloseOnEnd: true })
    const nativeStateObj = {
      log,
      modelId: 'llama-server',
      nativeChatCompletion: async () =>
        new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                ),
              )
              controller.close()
            },
          }),
        ),
    } as unknown as ShimState

    const nativeRequest: OpenAiChatRequest = {
      messages: [{ content: 'hi', role: 'user' }],
      model: 'llama-server',
      stream: true,
    }
    await handleNativeChatCompletion(
      nativeStateObj,
      nativeRequest,
      JSON.stringify(nativeRequest),
      nativeFake.response,
    )
    expect(nativeFake.statusCode).toBe(200)

    const backend = createScriptedBackend([['ST', 'OP']])
    const factory = await backend.languageModel()
    const anthropicFake = makeFakeResponse({ emitCloseOnEnd: true })
    const anthropicState = {
      factory,
      log,
      modelId: 'simulator',
      readiness: async () => ({ available: true }),
    } as unknown as ShimState

    await streamAnthropicResponse(
      anthropicState,
      {
        max_tokens: 64,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'claude',
        stop_sequences: ['STOP'],
        stream: true,
      },
      [{ content: 'hi', role: 'user' }],
      3,
      anthropicFake.response,
    )
    expect(anthropicFake.statusCode).toBe(200)
    expect(anthropicFake.chunks.join('')).toContain('stop_sequence')

    const promptFake = makeFakeResponse()
    const promptState = {
      factory: {
        availability: async () => 'available',
        create: async () => ({
          prompt: async () => {
            ;(promptFake.response as { writableEnded: boolean }).writableEnded =
              true
            promptFake.response.emit('close')
            return 'done'
          },
          async *promptStreaming() {
            yield 'done'
          },
        }),
      },
      log,
      modelId: 'simulator',
    } as unknown as ShimState

    await expect(
      promptOnceForRequest(
        promptState,
        [{ content: 'hi', role: 'user' }],
        promptFake.response,
      ),
    ).resolves.toBe('done')
  })
})

describe('shim server validation, routing, readiness, and lifecycle', () => {
  it('validates OpenAI image_url.url and input_audio.format fields', () => {
    expect(() =>
      validateOpenAiRequestShape({
        messages: [
          {
            content: [{ image_url: { url: 123 }, type: 'image_url' }],
            role: 'user',
          },
        ],
      }),
    ).toThrow('messages image_url is malformed.')

    expect(() =>
      validateOpenAiRequestShape({
        messages: [
          {
            content: [
              {
                input_audio: { data: 'AA==', format: 123 },
                type: 'input_audio',
              },
            ],
            role: 'user',
          },
        ],
      }),
    ).toThrow('messages input_audio is malformed.')

    expect(() =>
      validateOpenAiRequestShape({
        messages: [
          {
            content: [
              {
                image_url: { url: 'data:image/png;base64,AA==' },
                type: 'image_url',
              },
              {
                input_audio: { data: 'AA==', format: 'wav' },
                type: 'input_audio',
              },
            ],
            role: 'user',
          },
        ],
      }),
    ).not.toThrow()
  })

  it('validates Anthropic array system and text/image/empty-type content blocks', () => {
    expect(() =>
      validateAnthropicRequestShape({
        messages: [
          {
            content: [{ text: 'hello', type: 'text' }, { type: 'image' }],
            role: 'user',
          },
        ],
        system: [{ text: 'be concise', type: 'text' }],
      }),
    ).not.toThrow()

    expect(() =>
      validateAnthropicContentBlocks([{ type: '' }], 'system'),
    ).toThrow('system block is malformed.')
  })

  it('handles missing request.url in handleRequest with 404', async () => {
    const fake = makeFakeResponse()
    const state = {
      log: vi.fn(),
      modelId: 'simulator',
      readiness: async () => ({ available: true }),
    } as unknown as ShimState
    await handleRequest(
      state,
      { method: 'DELETE', url: undefined } as unknown as IncomingMessage,
      fake.response,
    )
    expect(fake.statusCode).toBe(404)
  })

  it('serves bare /chat/completions, bare /chat/completions/input_tokens, and /ready default unavailable reason', async () => {
    const scripted = createScriptedBackend(['bare reply'])
    const unavailableBackend: AiahBackend = {
      ...scripted,
      async availability() {
        return { available: false }
      },
    }
    const handle = await startShimServer({ backend: unavailableBackend })
    servers.push(handle)

    const ready = await fetch(`${handle.url}/ready`)
    expect(ready.status).toBe(503)
    expect(await ready.json()).toEqual({
      reason: 'Selected backend is unavailable.',
      status: 'not_ready',
    })

    const tokens = await fetch(`${handle.url}/chat/completions/input_tokens`, {
      body: JSON.stringify({
        messages: [{ content: 'hello', role: 'user' }],
        model: 'simulator',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(tokens.status).toBe(200)
    expect(await tokens.json()).toMatchObject({
      object: 'response.input_tokens',
    })

    const completion = await fetch(`${handle.url}/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'hello', role: 'user' }],
        model: 'simulator',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(completion.status).toBe(200)
    const body = (await completion.json()) as OpenAiChatCompletion
    expect(body.choices[0]?.message.content).toBe('bare reply')
  })

  it('selects llama-server with default process.env and rejects closeShimServer on an unstarted server', async () => {
    const backend = await selectShimBackend({ backendName: 'llama-server' })
    expect(backend.name).toBe('llama-server')

    const unstarted = createServer()
    await expect(
      closeShimServer(unstarted, createScriptedBackend([])),
    ).rejects.toThrow()
  })
})
