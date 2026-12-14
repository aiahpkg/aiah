import { EventEmitter } from 'node:events'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { LlamaRequestError } from '../../../../src/backends/llama-server.mts'
import {
  PROOF_OF_INFERENCE_HEADER_NAME,
  formatProofHeader,
  parseInferenceProof,
} from '../../../../src/proof.mts'
import { computeInferenceReceipt } from '../../../../src/proof-verify.mts'
import {
  consumeNativeAnthropicSse,
  handleChatCompletions,
  handleMessages,
  handleNativeAnthropicMessage,
  handleNativeChatCompletion,
  handleRequest,
  isOpenCodeMissingEnvelope,
  selectShimBackend,
  startShimServer,
  streamNativeAnthropicCompletion,
  validateAnthropicToolChoice,
  type ShimServerHandle,
  type ShimState,
} from '../../../../src/shim/server.mts'
import { createScriptedBackend } from '../../../_shared/scripted-backend.mts'
import type { AiahBackend } from '../../../../src/backends/types.mts'
import type {
  AnthropicMessageResult,
  AnthropicMessagesRequest,
} from '../../../../src/shim/anthropic.mts'
import type { OpenAiChatRequest } from '../../../../src/shim/openai.mts'

const receiptParameters = {
  additionalProperties: false,
  properties: {},
  required: [],
  type: 'object',
}

const receiptTool = {
  description: 'Get the receipt number.',
  input_schema: receiptParameters,
  name: 'lookup_receipt',
}

const receiptPrompt =
  'Look up my receipt. After the lookup, return only the receipt number.'

interface ParsedSseEvent {
  data: Record<string, unknown>
  event: string
}

function createNativeBackend(
  nativeChatCompletion: NonNullable<AiahBackend['nativeChatCompletion']>,
  replies: Array<string | string[]> = [],
): AiahBackend {
  return {
    ...createScriptedBackend(replies),
    nativeChatCompletion,
  }
}

function postMessages(
  handle: ShimServerHandle,
  body: Partial<AnthropicMessagesRequest> & Record<string, unknown>,
): Promise<Response> {
  // Assert on the raw HTTP / SSE wire format.
  // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
  return fetch(`${handle.url}/v1/messages`, {
    body: JSON.stringify({
      max_tokens: 384,
      messages: [{ content: receiptPrompt, role: 'user' }],
      model: 'llama-server',
      ...body,
    }),
    headers: {
      'anthropic-version': '2023-06-01',
      'content-type': 'application/json',
    },
    method: 'POST',
  })
}

function parseAnthropicSse(text: string): ParsedSseEvent[] {
  return text
    .trim()
    .split(/\r?\n\r?\n/)
    .filter(Boolean)
    .map(block => {
      let event = ''
      let data = ''
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith('event:')) {
          event = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          data += line.slice(5).trim()
        }
      }
      return { data: JSON.parse(data) as Record<string, unknown>, event }
    })
}

function openAiSse(frames: Array<object | '[DONE]'>): Response {
  const body = frames
    .map(frame =>
      frame === '[DONE]'
        ? 'data: [DONE]\n\n'
        : `data: ${JSON.stringify(frame)}\n\n`,
    )
    .join('')
  return new Response(body, {
    headers: { 'content-type': 'text/event-stream' },
    status: 200,
  })
}

describe('Anthropic /v1/messages native tool forwarding', () => {
  let handle: ShimServerHandle | undefined

  afterEach(async () => {
    if (handle !== undefined) {
      await handle.close()
      handle = undefined
    }
  })

  it('forwards non-streaming /v1/messages with tool_choice: tool, any, none and tool_result follow-up', async () => {
    const forwarded: OpenAiChatRequest[] = []
    const nativeChatCompletion = vi.fn(async (body: string) => {
      const request = JSON.parse(body) as OpenAiChatRequest
      forwarded.push(request)
      if (forwarded.length <= 2) {
        return Response.json({
          choices: [
            {
              finish_reason: 'tool_calls',
              index: 0,
              message: {
                content: null,
                role: 'assistant',
                tool_calls: [
                  {
                    function: { arguments: '{}', name: 'lookup_receipt' },
                    id: `call_${forwarded.length}`,
                    type: 'function',
                  },
                ],
              },
            },
          ],
          usage: {
            completion_tokens: 15,
            prompt_tokens: 272,
            prompt_tokens_details: { cached_tokens: 272 },
          },
        })
      }
      return Response.json({
        choices: [
          {
            finish_reason: 'stop',
            index: 0,
            message: { content: 'rcpt-8842', role: 'assistant' },
          },
        ],
        usage: { completion_tokens: 6, prompt_tokens: 310 },
      })
    })
    const logs: string[] = []
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      log: line => logs.push(line),
    })

    // 1. tool_choice: { type: 'tool', name }
    const namedReply = await postMessages(handle, {
      tool_choice: { name: 'lookup_receipt', type: 'tool' },
      tools: [receiptTool],
    })
    expect(namedReply.status).toBe(200)
    const namedMessage = (await namedReply.json()) as AnthropicMessageResult
    expect(namedMessage.stop_reason).toBe('tool_use')
    expect(namedMessage.content).toEqual([
      { id: 'call_1', input: {}, name: 'lookup_receipt', type: 'tool_use' },
    ])
    expect(namedMessage.usage).toEqual({
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 272,
      input_tokens: 272,
      output_tokens: 15,
    })
    expect(forwarded[0]?.tool_choice).toEqual({
      function: { name: 'lookup_receipt' },
      type: 'function',
    })

    // 2. tool_choice: { type: 'any' }
    const anyReply = await postMessages(handle, {
      tool_choice: { type: 'any' },
      tools: [receiptTool],
    })
    expect(anyReply.status).toBe(200)
    const anyMessage = (await anyReply.json()) as AnthropicMessageResult
    expect(anyMessage.stop_reason).toBe('tool_use')
    expect(forwarded[1]?.tool_choice).toBe('required')

    // 3. tool_result follow-up with tool_choice: { type: 'none' }
    const followUp = await postMessages(handle, {
      messages: [
        { content: receiptPrompt, role: 'user' },
        { content: namedMessage.content, role: 'assistant' },
        {
          content: [
            {
              content: JSON.stringify({ receipt: 'rcpt-8842' }),
              tool_use_id: 'call_1',
              type: 'tool_result',
            },
          ],
          role: 'user',
        },
      ],
      tool_choice: { type: 'none' },
      tools: [receiptTool],
    })
    expect(followUp.status).toBe(200)
    const finalMessage = (await followUp.json()) as AnthropicMessageResult
    expect(finalMessage.stop_reason).toBe('end_turn')
    expect(finalMessage.content).toEqual([{ text: 'rcpt-8842', type: 'text' }])
    expect(forwarded[2]?.tool_choice).toBe('none')
    expect(forwarded[2]?.messages).toEqual([
      { content: receiptPrompt, role: 'user' },
      {
        content: null,
        role: 'assistant',
        tool_calls: [
          {
            function: { arguments: '{}', name: 'lookup_receipt' },
            id: 'call_1',
            type: 'function',
          },
        ],
      },
      {
        content: '{"receipt":"rcpt-8842"}',
        role: 'tool',
        tool_call_id: 'call_1',
      },
    ])

    // 4. tool_result follow-up even when tools array is omitted on the turn
    const historyOnly = await postMessages(handle, {
      messages: [
        { content: receiptPrompt, role: 'user' },
        { content: namedMessage.content, role: 'assistant' },
        {
          content: [
            {
              content: JSON.stringify({ receipt: 'rcpt-8842' }),
              tool_use_id: 'call_1',
              type: 'tool_result',
            },
          ],
          role: 'user',
        },
      ],
    })
    expect(historyOnly.status).toBe(200)
    expect(nativeChatCompletion).toHaveBeenCalledTimes(4)
    expect(
      logs.some(
        line =>
          line.includes('POST /v1/messages') &&
          line.includes('transport=native'),
      ),
    ).toBe(true)
    expect(
      logs.some(
        line =>
          line.includes('stop_reason=tool_use') &&
          line.includes('transport=native'),
      ),
    ).toBe(true)
  })

  it('produces identical OpenAI messages, tools, and max_tokens as /v1/chat/completions for check/tools.mts', async () => {
    const seen: OpenAiChatRequest[] = []
    const nativeChatCompletion = vi.fn(async (body: string) => {
      seen.push(JSON.parse(body) as OpenAiChatRequest)
      return Response.json({
        choices: [
          {
            finish_reason: 'tool_calls',
            index: 0,
            message: {
              content: null,
              role: 'assistant',
              tool_calls: [
                {
                  function: { arguments: '{}', name: 'lookup_receipt' },
                  id: 'call_receipt',
                  type: 'function',
                },
              ],
            },
          },
        ],
      })
    })
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })

    // OpenAI Call 3 from check/tools.mts
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const openAiRes = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        max_tokens: 384,
        messages: [{ content: receiptPrompt, role: 'user' }],
        model: 'llama-server',
        tool_choice: 'required',
        tools: [
          {
            function: {
              description: 'Get the receipt number.',
              name: 'lookup_receipt',
              parameters: receiptParameters,
            },
            type: 'function',
          },
        ],
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(openAiRes.status).toBe(200)

    // Anthropic Call 6 from check/tools.mts
    const anthropicRes = await postMessages(handle, {
      tool_choice: { name: 'lookup_receipt', type: 'tool' },
      tools: [receiptTool],
    })
    expect(anthropicRes.status).toBe(200)

    expect(seen).toHaveLength(2)
    const [openAiPayload, anthropicPayload] = seen
    expect(anthropicPayload?.model).toEqual(openAiPayload?.model)
    expect(anthropicPayload?.max_tokens).toEqual(openAiPayload?.max_tokens)
    expect(anthropicPayload?.messages).toEqual(openAiPayload?.messages)
    expect(anthropicPayload?.tools).toEqual(openAiPayload?.tools)
    expect(anthropicPayload?.parallel_tool_calls).toEqual(
      openAiPayload?.parallel_tool_calls,
    )
    expect(anthropicPayload?.tool_choice).toEqual({
      function: { name: 'lookup_receipt' },
      type: 'function',
    })
  })

  it('streams native tool_use SSE events for /v1/messages with stream: true', async () => {
    const nativeChatCompletion = vi.fn(async (body: string) => {
      const request = JSON.parse(body) as OpenAiChatRequest
      expect(request.stream).toBe(true)
      return openAiSse([
        {
          choices: [
            {
              delta: {
                role: 'assistant',
                tool_calls: [
                  {
                    function: { arguments: '', name: 'lookup_receipt' },
                    id: 'call_stream_1',
                    index: 0,
                    type: 'function',
                  },
                ],
              },
              finish_reason: null,
              index: 0,
            },
          ],
        },
        {
          choices: [
            {
              delta: {
                tool_calls: [{ function: { arguments: '{}' }, index: 0 }],
              },
              finish_reason: null,
              index: 0,
            },
          ],
        },
        {
          choices: [{ delta: {}, finish_reason: 'tool_calls', index: 0 }],
          usage: { completion_tokens: 11, prompt_tokens: 272 },
        },
        '[DONE]',
      ])
    })
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })

    const response = await postMessages(handle, {
      stream: true,
      tool_choice: { name: 'lookup_receipt', type: 'tool' },
      tools: [receiptTool],
    })
    expect(response.status).toBe(200)
    expect(response.headers.get('content-type')).toBe('text/event-stream')
    const events = parseAnthropicSse(await response.text())
    expect(events.map(item => item.event)).toEqual([
      'message_start',
      'content_block_start',
      'content_block_delta',
      'content_block_stop',
      'message_delta',
      'message_stop',
    ])
    expect(events[0]?.data).toMatchObject({
      message: { model: 'llama-server', role: 'assistant', type: 'message' },
      type: 'message_start',
    })
    expect(events[1]?.data).toEqual({
      content_block: {
        id: 'call_stream_1',
        input: {},
        name: 'lookup_receipt',
        type: 'tool_use',
      },
      index: 0,
      type: 'content_block_start',
    })
    expect(events[2]?.data).toEqual({
      delta: { partial_json: '{}', type: 'input_json_delta' },
      index: 0,
      type: 'content_block_delta',
    })
    expect(events[3]?.data).toEqual({ index: 0, type: 'content_block_stop' })
    expect(events[4]?.data).toEqual({
      delta: { stop_reason: 'tool_use', stop_sequence: null },
      type: 'message_delta',
      usage: { output_tokens: 11 },
    })
    expect(events[5]?.data).toEqual({ type: 'message_stop' })
  })

  it('streams incremental text deltas and text-plus-tool-use SSE sequences', async () => {
    let call = 0
    const nativeChatCompletion = vi.fn(async () => {
      call += 1
      if (call === 1) {
        // Pure text stream with stop_sequences truncation.
        return openAiSse([
          {
            choices: [
              {
                delta: { content: 'The receipt is ', role: 'assistant' },
                finish_reason: null,
                index: 0,
              },
            ],
          },
          {
            choices: [
              {
                delta: { content: 'abc123<END>ignored' },
                finish_reason: null,
                index: 0,
              },
            ],
          },
          {
            choices: [{ delta: {}, finish_reason: 'stop', index: 0 }],
            usage: { completion_tokens: 8, prompt_tokens: 100 },
          },
          '[DONE]',
        ])
      }
      // Text preamble followed by tool_use block.
      return openAiSse([
        {
          choices: [
            {
              delta: { content: 'Checking receipt...', role: 'assistant' },
              finish_reason: null,
              index: 0,
            },
          ],
        },
        {
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    function: { arguments: '{}', name: 'lookup_receipt' },
                    id: 'call_after_text',
                    index: 0,
                    type: 'function',
                  },
                ],
              },
              finish_reason: 'tool_calls',
              index: 0,
            },
          ],
        },
        '[DONE]',
      ])
    })
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })

    const textStream = await postMessages(handle, {
      stop_sequences: ['<END>'],
      stream: true,
      tool_choice: { type: 'none' },
      tools: [receiptTool],
    })
    expect(textStream.status).toBe(200)
    const textEvents = parseAnthropicSse(await textStream.text())
    const streamedText = textEvents
      .filter(
        event =>
          event.event === 'content_block_delta' &&
          (event.data['delta'] as Record<string, unknown>)?.['type'] ===
            'text_delta',
      )
      .map(
        event =>
          (event.data['delta'] as Record<string, unknown>)['text'] as string,
      )
      .join('')
    expect(streamedText).toBe('The receipt is abc123')
    expect(
      textEvents.find(event => event.event === 'message_delta')?.data,
    ).toEqual({
      delta: { stop_reason: 'stop_sequence', stop_sequence: '<END>' },
      type: 'message_delta',
      usage: { output_tokens: 8 },
    })

    const mixedStream = await postMessages(handle, {
      stream: true,
      tools: [receiptTool],
    })
    expect(mixedStream.status).toBe(200)
    const mixedEvents = parseAnthropicSse(await mixedStream.text())
    expect(mixedEvents.map(event => event.event)).toEqual([
      'message_start',
      'content_block_start',
      'content_block_delta',
      'content_block_stop',
      'content_block_start',
      'content_block_delta',
      'content_block_stop',
      'message_delta',
      'message_stop',
    ])
    expect(mixedEvents[1]?.data).toMatchObject({
      content_block: { text: '', type: 'text' },
      index: 0,
    })
    expect(mixedEvents[2]?.data).toMatchObject({
      delta: { text: 'Checking receipt...', type: 'text_delta' },
      index: 0,
    })
    expect(mixedEvents[4]?.data).toMatchObject({
      content_block: {
        id: 'call_after_text',
        input: {},
        name: 'lookup_receipt',
        type: 'tool_use',
      },
      index: 1,
    })
  })

  it('validates tool_choice, enforces disable_parallel_tool_use, and surfaces Anthropic errors', async () => {
    const nativeChatCompletion = vi.fn(async (body: string) => {
      const request = JSON.parse(body) as OpenAiChatRequest
      if (request.parallel_tool_calls === false) {
        return Response.json({
          choices: [
            {
              finish_reason: 'tool_calls',
              index: 0,
              message: {
                content: null,
                role: 'assistant',
                tool_calls: [
                  {
                    function: { arguments: '{}', name: 'lookup_receipt' },
                    id: 'call_a',
                    type: 'function',
                  },
                  {
                    function: { arguments: '{}', name: 'lookup_receipt' },
                    id: 'call_b',
                    type: 'function',
                  },
                ],
              },
            },
          ],
        })
      }
      if (request.stream) {
        return openAiSse([
          {
            choices: [
              { delta: { content: 'partial' }, finish_reason: null, index: 0 },
            ],
          },
        ])
      }
      throw new LlamaRequestError('model is loading', 503, '2')
    })
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })

    // Malformed tool_choice -> 400 Anthropic error
    const malformed = await postMessages(handle, {
      tool_choice: {
        type: 'tool',
      } as unknown as AnthropicMessagesRequest['tool_choice'],
      tools: [receiptTool],
    })
    expect(malformed.status).toBe(400)
    await expect(malformed.json()).resolves.toMatchObject({
      error: { type: 'invalid_request_error' },
      type: 'error',
    })

    // Undeclared tool in tool_choice -> 400 Anthropic error
    const undeclared = await postMessages(handle, {
      tool_choice: { name: 'unknown_tool', type: 'tool' },
      tools: [receiptTool],
    })
    expect(undeclared.status).toBe(400)
    await expect(undeclared.json()).resolves.toMatchObject({
      error: { type: 'invalid_request_error' },
      type: 'error',
    })

    // disable_parallel_tool_use violated -> 500 Anthropic error
    const parallelViolation = await postMessages(handle, {
      tool_choice: {
        disable_parallel_tool_use: true,
        name: 'lookup_receipt',
        type: 'tool',
      },
      tools: [receiptTool],
    })
    expect(parallelViolation.status).toBe(500)
    await expect(parallelViolation.json()).resolves.toMatchObject({
      error: {
        message: expect.stringContaining('parallel calls'),
        type: 'api_error',
      },
      type: 'error',
    })

    // Upstream 503 -> 529 overloaded_error
    const overloaded = await postMessages(handle, {
      tools: [receiptTool],
    })
    expect(overloaded.status).toBe(529)
    expect(overloaded.headers.get('retry-after')).toBe('2')
    await expect(overloaded.json()).resolves.toMatchObject({
      error: { type: 'overloaded_error' },
      type: 'error',
    })

    // Truncated stream without [DONE] -> Anthropic SSE error event
    const brokenStream = await postMessages(handle, {
      stream: true,
      tools: [receiptTool],
    })
    expect(brokenStream.status).toBe(200)
    const brokenEvents = parseAnthropicSse(await brokenStream.text())
    expect(brokenEvents.at(-1)?.event).toBe('error')
    expect(brokenEvents.some(event => event.event === 'message_stop')).toBe(
      false,
    )
  })

  it('keeps the text-protocol path when AIAH_LLAMA_NATIVE_TOOLS is not enabled', async () => {
    const nativeChatCompletion = vi.fn(async () => {
      throw new Error('nativeChatCompletion should not be called')
    })
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion, [
        '{"tool_call":{"name":"lookup_receipt","input":{}}}',
      ]),
    })
    const response = await postMessages(handle, {
      tool_choice: { name: 'lookup_receipt', type: 'tool' },
      tools: [receiptTool],
    })
    expect(response.status).toBe(200)
    const message = (await response.json()) as AnthropicMessageResult
    expect(message.stop_reason).toBe('tool_use')
    expect(message.content[0]).toMatchObject({
      input: {},
      name: 'lookup_receipt',
      type: 'tool_use',
    })
    expect(nativeChatCompletion).not.toHaveBeenCalled()
  })

  it('covers native Anthropic/OpenAI proof forwarding, disconnect cleanup, backpressure, validation, and backend selection edges', async () => {
    const receipt = computeInferenceReceipt({
      elfSha256: '1'.repeat(64),
      isa: 'avx512-vnni',
      modelSha256: '2'.repeat(64),
      output: 'ok',
      outputTokens: [1],
      prompt: 'hi',
    })
    const proofHeader = formatProofHeader(receipt)
    const parsedProof = parseInferenceProof(proofHeader)!

    // validateAnthropicToolChoice malformed cases.
    expect(() => validateAnthropicToolChoice(null)).toThrow('tool_choice')
    expect(() => validateAnthropicToolChoice([])).toThrow('tool_choice')
    expect(() => validateAnthropicToolChoice({ type: 'bogus' })).toThrow(
      'tool_choice',
    )
    expect(() =>
      validateAnthropicToolChoice({
        disable_parallel_tool_use: 'yes',
        type: 'auto',
      }),
    ).toThrow('tool_choice')

    // selectShimBackend fallback to selectBackend for simulator.
    const simBackend = await selectShimBackend({
      backendName: 'simulator',
      env: {},
    })
    expect(simBackend.name).toBe('simulator')

    const makeMockRes = (backpressure = false) => {
      const ee = new EventEmitter()
      let statusCode = 0
      let headers: Record<string, string> = {}
      const chunks: string[] = []
      let firstWrite = true
      const res = Object.assign(ee, {
        destroyed: false,
        headersSent: false,
        writableEnded: false,
        writeHead(status: number, hdrs: Record<string, string>) {
          statusCode = status
          headers = hdrs
          res.headersSent = true
          return res
        },
        write(chunk: string) {
          chunks.push(chunk)
          if (backpressure && firstWrite) {
            firstWrite = false
            queueMicrotask(() => ee.emit('drain'))
            return false
          }
          return true
        },
        end(chunk?: string) {
          if (chunk !== undefined) {
            chunks.push(chunk)
          }
          res.writableEnded = true
          return res
        },
      })
      return {
        ee,
        getBody: () => chunks.join(''),
        getHeaders: () => headers,
        getStatus: () => statusCode,
        res: res as unknown as ServerResponse,
      }
    }

    const baseState: ShimState = {
      backendName: 'llama-server',
      factory: {
        create: async () => ({
          lastProof: () => parsedProof,
          prompt: async () => 'hello',
          promptStreaming: async function* () {
            yield 'hello'
          },
          streamChunkMode: 'delta',
        }),
      },
      log: () => undefined,
      maxBodyBytes: 1024 * 1024,
      modelId: 'llama-server',
      toolTraceEnabled: true,
    }

    // 1. Missing nativeChatCompletion rejects clearly.
    await expect(
      handleNativeAnthropicMessage(
        baseState,
        {
          max_tokens: 16,
          messages: [{ content: 'hi', role: 'user' }],
          model: 'llama-server',
        },
        4,
        makeMockRes().res,
      ),
    ).rejects.toThrow('Native OpenAI tool forwarding is unavailable')

    // 2. Non-native handleMessages & handleChatCompletions forward session.lastProof() header via promptOnceWithLimit.
    const nonNativeOut = makeMockRes()
    await handleMessages(
      baseState,
      JSON.stringify({
        max_tokens: 16,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
      }),
      nonNativeOut.res,
    )
    expect(nonNativeOut.getStatus()).toBe(200)
    expect(nonNativeOut.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(
      proofHeader,
    )

    const nonNativeChatOut = makeMockRes()
    await handleChatCompletions(
      baseState,
      JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
      }),
      nonNativeChatOut.res,
    )
    expect(nonNativeChatOut.getStatus()).toBe(200)
    expect(nonNativeChatOut.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(
      proofHeader,
    )

    // 2b. Native OpenAI SSE stream forwards X-Aiah-Proof header.
    const nativeChatSseOut = makeMockRes()
    await handleNativeChatCompletion(
      {
        ...baseState,
        nativeChatCompletion: async () =>
          new Response(
            new ReadableStream<Uint8Array>({
              start(controller) {
                controller.enqueue(
                  new TextEncoder().encode(
                    'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                  ),
                )
                controller.close()
              },
            }),
            {
              headers: {
                'content-type': 'text/event-stream',
                [PROOF_OF_INFERENCE_HEADER_NAME]: proofHeader,
              },
              status: 200,
            },
          ),
      },
      {
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
        stream: true,
      },
      JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
        stream: true,
      }),
      nativeChatSseOut.res,
    )
    expect(nativeChatSseOut.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(
      proofHeader,
    )

    // 2c. OpenCode missing envelope with empty error body + handleRequest missing url + consumeNativeAnthropicSse with undefined rawText.
    expect(isOpenCodeMissingEnvelope({ isError: true }, 'missing.txt')).toBe(
      false,
    )
    const noUrlOut = makeMockRes()
    await handleRequest(
      baseState,
      { method: 'GET' } as IncomingMessage,
      noUrlOut.res,
    )
    expect(noUrlOut.getStatus()).toBe(404)
    const emptyRawStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          new TextEncoder().encode(
            'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n' +
              'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n' +
              'data: [DONE]\n\n',
          ),
        )
        controller.close()
      },
    })
    const emptyRawReader = emptyRawStream.getReader()
    const consumed = await consumeNativeAnthropicSse(
      emptyRawReader,
      new AbortController().signal,
      {
        firstOutput: false,
        rawOutput: '',
        toolCalls: new Map(),
        toolPolicy: {
          allowedNames: new Set(),
          parallelAllowed: true,
          required: false,
        },
      },
      [],
      async () => undefined,
    )
    expect(consumed.doneSeen).toBe(true)
    emptyRawReader.releaseLock()

    // 3. Body x_aiah_proof fallback (valid and malformed) + toolTraceEnabled path.
    for (const [bodyProof, expectedHeader] of [
      [proofHeader, proofHeader],
      ['malformed', undefined],
    ] as const) {
      const out = makeMockRes()
      await handleNativeAnthropicMessage(
        {
          ...baseState,
          nativeChatCompletion: async () =>
            new Response(
              JSON.stringify({
                choices: [
                  {
                    finish_reason: 'stop',
                    index: 0,
                    message: { content: 'done', role: 'assistant' },
                  },
                ],
                x_aiah_proof: bodyProof,
              }),
              { headers: { 'content-type': 'application/json' }, status: 200 },
            ),
        },
        {
          max_tokens: 16,
          messages: [{ content: 'hi', role: 'user' }],
          model: 'llama-server',
        },
        4,
        out.res,
      )
      expect(out.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(
        expectedHeader,
      )
    }

    // 4. Client disconnect during pending nativeChatCompletion (both Anthropic and OpenAI) cancels late upstream body.
    for (const kind of ['anthropic', 'openai'] as const) {
      let resolveUpstream!: (res: Response) => void
      const cancelCalled = vi.fn(async () => {
        throw new Error('ignore cancel rejection')
      })
      const lateResponse = {
        body: { cancel: cancelCalled },
      } as unknown as Response
      const out = makeMockRes()
      const stateWithSlowUpstream: ShimState = {
        ...baseState,
        nativeChatCompletion: () =>
          new Promise<Response>(resolve => {
            resolveUpstream = resolve
          }),
      }
      const pending =
        kind === 'anthropic'
          ? handleNativeAnthropicMessage(
              stateWithSlowUpstream,
              {
                max_tokens: 16,
                messages: [{ content: 'hi', role: 'user' }],
                model: 'llama-server',
              },
              4,
              out.res,
            )
          : handleNativeChatCompletion(
              stateWithSlowUpstream,
              {
                messages: [{ content: 'hi', role: 'user' }],
                model: 'llama-server',
              },
              '{}',
              out.res,
            )
      out.ee.emit('close')
      await expect(pending).rejects.toThrow('Client disconnected')
      resolveUpstream(lateResponse)
      await new Promise(resolve => setTimeout(resolve, 10))
      expect(cancelCalled).toHaveBeenCalledTimes(1)
    }

    // 5. streamNativeAnthropicCompletion null body throws.
    await expect(
      streamNativeAnthropicCompletion(
        baseState,
        {
          max_tokens: 16,
          messages: [{ content: 'hi', role: 'user' }],
          model: 'llama-server',
          stream: true,
        },
        new Response(null, { status: 200 }),
        makeMockRes().res,
        new AbortController().signal,
        performance.now(),
        { allowedNames: new Set(), parallelAllowed: true, required: false },
        4,
      ),
    ).rejects.toThrow('had no body')

    // 6. streamNativeAnthropicCompletion forwards X-Aiah-Proof header, handles backpressure drain, and cancels unread reader on error.
    const sseEncoder = new TextEncoder()
    const streamOut = makeMockRes(true)
    const okStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          sseEncoder.encode(
            'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n' +
              'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n' +
              'data: [DONE]\n\n',
          ),
        )
        controller.close()
      },
    })
    await streamNativeAnthropicCompletion(
      baseState,
      {
        max_tokens: 16,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
        stream: true,
      },
      new Response(okStream, {
        headers: {
          'content-type': 'text/event-stream',
          [PROOF_OF_INFERENCE_HEADER_NAME]: proofHeader,
        },
        status: 200,
      }),
      streamOut.res,
      new AbortController().signal,
      performance.now(),
      { allowedNames: new Set(), parallelAllowed: true, required: false },
      4,
    )
    expect(streamOut.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(
      proofHeader,
    )
    expect(streamOut.getBody()).toContain('message_stop')

    // Reader cancel error swallowed when stream aborts before EOF (bodyEnded=false).
    const cancelFailStream = new ReadableStream<Uint8Array>({
      cancel() {
        return Promise.reject(new Error('cancel failure'))
      },
      start(controller) {
        // Exceed DEFAULT_MAX_BODY_BYTES (32 MiB) in a single chunk without closing.
        controller.enqueue(new Uint8Array(32 * 1024 * 1024 + 1))
      },
    })
    const oversizedOut = makeMockRes()
    await streamNativeAnthropicCompletion(
      baseState,
      {
        max_tokens: 16,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
        stream: true,
      },
      new Response(cancelFailStream, { status: 200 }),
      oversizedOut.res,
      new AbortController().signal,
      performance.now(),
      { allowedNames: new Set(), parallelAllowed: true, required: false },
      4,
    )
    expect(oversizedOut.getBody()).toContain('event: error')

    // 6b. Client abort mid-stream suppresses error frames, and late 'close' after writableEnded is a no-op.
    const abortController = new AbortController()
    const abortingStream = new ReadableStream<Uint8Array>({
      pull() {
        abortController.abort(
          new DOMException('Client disconnected', 'AbortError'),
        )
        return new Promise(() => {})
      },
    })
    const abortedOut = makeMockRes()
    await streamNativeAnthropicCompletion(
      baseState,
      {
        max_tokens: 16,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
        stream: true,
      },
      new Response(abortingStream, { status: 200 }),
      abortedOut.res,
      abortController.signal,
      performance.now(),
      { allowedNames: new Set(), parallelAllowed: true, required: false },
      4,
    )
    expect(abortedOut.getBody()).not.toContain('event: error')

    const endedOut = makeMockRes()
    await handleNativeAnthropicMessage(
      {
        ...baseState,
        nativeChatCompletion: async () => {
          endedOut.res.end()
          endedOut.ee.emit('close')
          return new Response(
            JSON.stringify({
              choices: [
                {
                  finish_reason: 'stop',
                  index: 0,
                  message: { content: 'done', role: 'assistant' },
                },
              ],
            }),
            { headers: { 'content-type': 'application/json' }, status: 200 },
          )
        },
      },
      {
        max_tokens: 16,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'llama-server',
      },
      4,
      endedOut.res,
    )

    // 7. startShimServer closes backend (swallowing close errors) if listen fails on occupied port.
    handle = await startShimServer({
      backend: createScriptedBackend(['ok']),
    })
    const closeSpy = vi.fn(async () => {
      throw new Error('close failure')
    })
    await expect(
      startShimServer({
        backend: {
          ...createScriptedBackend(['ok']),
          close: closeSpy,
        } as AiahBackend,
        port: handle.port,
      }),
    ).rejects.toThrow()
    expect(closeSpy).toHaveBeenCalledTimes(1)
  })
})
