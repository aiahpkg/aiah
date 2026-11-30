import { request } from 'node:http'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { startShimServer } from '../../../../src/shim/server.mts'
import { checkCompletion } from '../../../../scripts/pullfrog/check/finish-reason.mts'
import { LlamaCompletionError } from '../../../../src/backends/llama-server.mts'
import { createScriptedBackend } from '../../../_shared/scripted-backend.mts'
import type { AiahBackend } from '../../../../src/backends/types.mts'
import type {
  OpenAiChatRequest,
  OpenAiTool,
  OpenAiUsage,
} from '../../../../src/shim/openai.mts'
import type { ShimServerHandle } from '../../../../src/shim/server.mts'
import type { SessionLike } from '../../../../src/types.mts'

const timeTool: OpenAiTool = {
  function: {
    description: 'Get the current time.',
    name: 'get_time',
    parameters: {
      properties: { zone: { type: 'string' } },
      type: 'object',
    },
  },
  type: 'function',
}

const nativeTimeCall = {
  function: { arguments: '{}', name: 'get_time' },
  id: 'call_time',
  type: 'function',
}

const fallbackTool: OpenAiTool = {
  type: 'function',
  function: { name: 'fallback' },
}

interface ChatChunk {
  choices: Array<{
    delta: {
      content?: string | null
      role?: string
      tool_calls?: Array<{
        function: { arguments: string; name?: string }
        id?: string
        index: number
        type?: string
      }>
    }
    finish_reason: string | null
  }>
  created: number
  id: string
  model: string
  object: string
  system_fingerprint: string
  usage?: OpenAiUsage | null
}

function createStreamingBackend(
  promptStreaming: SessionLike['promptStreaming'],
  destroy = vi.fn(),
): AiahBackend {
  return {
    ...createScriptedBackend([]),
    async languageModel() {
      return {
        availability: async () => 'available',
        create: async () => ({
          destroy,
          prompt: async () => 'unexpected non-streaming reply',
          promptStreaming,
        }),
      }
    },
  }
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

function streamChat(
  handle: ShimServerHandle,
  body?: Partial<OpenAiChatRequest>,
  signal?: AbortSignal,
): Promise<Response> {
  // Assert on the raw SSE wire format.
  // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
  return fetch(`${handle.url}/v1/chat/completions`, {
    body: JSON.stringify({
      messages: [{ content: 'hi', role: 'user' }],
      stream: true,
      ...body,
    }),
    headers: { 'content-type': 'application/json' },
    method: 'POST',
    signal,
  })
}

function parseDataFrames(text: string): string[] {
  const frames: string[] = []
  const blocks = text.split('\n\n')
  for (let i = 0, { length } = blocks; i < length; i += 1) {
    const match = blocks[i]!.match(/^data: (.+)$/m)
    if (match?.[1] !== undefined) {
      frames.push(match[1])
    }
  }
  return frames
}

function parseChatChunks(text: string): ChatChunk[] {
  const frames = parseDataFrames(text)
  expect(frames.pop()).toBe('[DONE]')
  return frames.map(frame => JSON.parse(frame) as ChatChunk)
}

describe('startShimServer OpenAI routes', () => {
  let handle: ShimServerHandle | undefined

  afterEach(async () => {
    await handle?.close()
    handle = undefined
  })

  it('lists one model and answers both health paths', async () => {
    handle = await startShimServer({ backend: createScriptedBackend([]) })
    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // Response body.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const models = await fetch(`${handle.url}/v1/models`)
    expect(models.status).toBe(200)
    const list = (await models.json()) as {
      data: Array<{ id: string; object: string; owned_by: string }>
      object: string
    }
    expect(list.object).toBe('list')
    expect(list.data).toHaveLength(1)
    expect(list.data[0]?.id).toBe('simulator')
    expect(list.data[0]?.owned_by).toBe('aiah')

    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // Response status.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const aliased = await fetch(`${handle.url}/v1/health`)
    expect(aliased.status).toBe(200)
  })

  it.each([
    {
      path: '/v1/messages',
      headers: { 'content-length': 33 * 1024 * 1024 },
      upload: false,
      error: { type: 'error', error: { type: 'invalid_request_error' } },
    },
    {
      path: '/v1/chat/completions',
      headers: { 'transfer-encoding': 'chunked' },
      upload: true,
      error: { error: { code: 413, type: 'invalid_request_error' } },
    },
  ])(
    'rejects an unfinished oversized upload to $path',
    async ({ path, headers, upload, error }) => {
      handle = await startShimServer({ backend: createScriptedBackend([]) })
      const reply = await new Promise<{
        body: string
        connection: string | undefined
        status: number | undefined
      }>((resolve, reject) => {
        const outgoing = request(
          new URL(path, handle!.url),
          { headers, method: 'POST', signal: AbortSignal.timeout(3000) },
          incoming => {
            incoming.setEncoding('utf8')
            let body = ''
            incoming.on('data', chunk => {
              body += chunk as string
            })
            incoming.on('error', reject)
            incoming.on('end', () => {
              resolve({
                body,
                connection: incoming.headers.connection,
                status: incoming.statusCode,
              })
            })
          },
        )
        outgoing.on('error', reject)
        if (upload) {
          // Cross the limit without queuing more writes after the server closes.
          outgoing.write(Buffer.alloc(32 * 1024 * 1024), writeError => {
            if (writeError) {
              reject(writeError)
            } else {
              outgoing.write('x')
            }
          })
        }
        outgoing.flushHeaders()
      })
      expect(reply).toMatchObject({ connection: 'close', status: 413 })
      expect(JSON.parse(reply.body)).toMatchObject(error)
    },
  )

  it('reports unsupported choice counts before sending a streaming response', async () => {
    handle = await startShimServer({ backend: createScriptedBackend([]) })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        n: 2,
        stream: true,
      }),
      method: 'POST',
    })
    expect(response.status).toBe(400)
    await expect(response.json()).resolves.toMatchObject({
      error: { message: expect.stringContaining('one completion choice') },
    })
  })

  it('rejects extra native choices on both completion paths', async () => {
    const choices = [
      { delta: { content: 'first' }, finish_reason: 'stop', index: 0 },
      { delta: { content: 'extra' }, finish_reason: 'stop', index: 1 },
    ]
    handle = await startShimServer({
      backend: createNativeBackend(async body =>
        (JSON.parse(body) as OpenAiChatRequest).stream
          ? new Response(
              `data: ${JSON.stringify({ choices })}\n\ndata: [DONE]\n\n`,
            )
          : Response.json({ choices }),
      ),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })
    const stream = await streamChat(handle, { tools: [timeTool] })
    const frames = parseDataFrames(await stream.text())
    expect(frames).toHaveLength(1)
    expect(JSON.parse(frames[0]!)).toMatchObject({
      error: {
        message: expect.stringContaining('more than one completion choice'),
      },
    })
    const completion = await streamChat(handle, {
      stream: false,
      tools: [timeTool],
    })
    expect(completion.status).toBe(500)
    await expect(completion.json()).resolves.toMatchObject({
      error: {
        message: expect.stringContaining('more than one completion choice'),
      },
    })
  })

  it('serves a non-streaming chat completion and defaults an absent model', async () => {
    const backend = createScriptedBackend(['plain answer'])
    handle = await startShimServer({ backend })
    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // Response body.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [
          { content: 'be terse', role: 'system' },
          { content: 'hi', role: 'user' },
        ],
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(response.status).toBe(200)
    const completion = (await response.json()) as {
      choices: Array<{
        finish_reason: string
        message: { content: string; role: string }
      }>
      model: string
      object: string
      usage: { prompt_tokens: number; total_tokens: number }
    }
    expect(completion.object).toBe('chat.completion')
    // No model field arrived, so the shim answers with the backend it selected.
    expect(completion.model).toBe('simulator')
    expect(completion.choices[0]?.finish_reason).toBe('stop')
    expect(completion.choices[0]?.message.content).toBe('plain answer')
    expect(completion.usage.total_tokens).toBeGreaterThan(0)
    expect(backend.prompts[0]?.[0]).toEqual({
      content: 'be terse',
      role: 'system',
    })
  })

  it('forwards native tool streams intact only when explicitly enabled', async () => {
    const inputMessages = [
      { content: 'inspect this repo', role: 'user' },
      { content: 'Use the read tool.', role: 'system' },
    ]
    const inputTools = [
      {
        function: {
          description: 'Read a file.',
          name: 'read',
          parameters: {
            properties: { path: { type: 'string' } },
            type: 'object',
          },
        },
        type: 'function' as const,
      },
    ]
    const toolDeltas = [
      {
        choices: [
          {
            delta: { role: 'assistant' },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  function: { arguments: '', name: 'read' },
                  id: 'call_native_1',
                  index: 0,
                  type: 'function',
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                { function: { arguments: '{"path":"README.md"}' }, index: 0 },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
      {
        choices: [],
        usage: { completion_tokens: 17, prompt_tokens: 8, total_tokens: 25 },
      },
    ]
    const wire = `:keepalive\n\n${toolDeltas.map(frame => `data: ${JSON.stringify(frame)}\n\n`).join('')}data: [DONE]\n\n`
    let forwardedBody: Record<string, unknown> | undefined
    const log: string[] = []
    const backend = createNativeBackend(async body => {
      forwardedBody = JSON.parse(body) as Record<string, unknown>
      return new Response(wire, {
        headers: { 'content-type': 'text/event-stream' },
      })
    })
    handle = await startShimServer({
      backend,
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      log: line => log.push(line),
    })
    const response = await streamChat(handle, {
      messages: inputMessages,
      tools: inputTools,
    })
    expect(response.status).toBe(200)
    const body = await response.text()
    expect(body).toBe(wire)
    expect(forwardedBody).toMatchObject({
      messages: inputMessages,
      stream: true,
      tools: inputTools,
    })
    const frames = parseChatChunks(body)
    const call = frames
      .flatMap(frame => frame.choices[0]?.delta.tool_calls ?? [])
      .reduce(
        (all, delta) => ({
          arguments: all.arguments + delta.function.arguments,
          name: delta.function.name ?? all.name,
        }),
        { arguments: '', name: '' },
      )
    expect(call).toEqual({ arguments: '{"path":"README.md"}', name: 'read' })
    expect(log).toContainEqual(expect.stringContaining('transport=native'))
    expect(log).toContainEqual(expect.stringContaining('first_output_ms='))
    expect(log).toContainEqual(
      expect.stringContaining(
        'finish_reason=tool_calls output~17tok transport=native tools=["read"]',
      ),
    )
    expect(log).toContainEqual(expect.stringContaining('stream_duration_ms='))
  })

  it('logs opt-in read outcomes with ordered path and call hashes only', async () => {
    const log: string[] = []
    const backend = createNativeBackend(
      async () =>
        new Response(
          'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n' +
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n' +
            'data: [DONE]\n\n',
          { headers: { 'content-type': 'text/event-stream' } },
        ),
    )
    handle = await startShimServer({
      backend,
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true', AIAH_TOOL_TRACE: 'true' },
      log: line => log.push(line),
    })
    const response = await streamChat(handle, {
      messages: [
        { content: 'lookup', role: 'user' },
        {
          content: null,
          role: 'assistant',
          tool_calls: [
            {
              function: {
                arguments: '{"path":".pullfrog-smoke/index-abc.json"}',
                name: 'read',
              },
              id: 'synthetic-index-call',
              type: 'function',
            },
          ],
        },
        {
          content: JSON.stringify({
            content: [
              {
                type: 'text',
                text: 'Read file .pullfrog-smoke/index-abc.json, lines 1-1\n1: value',
              },
            ],
          }),
          role: 'tool',
          tool_call_id: 'synthetic-index-call',
        },
        {
          content: null,
          role: 'assistant',
          tool_calls: [
            {
              function: {
                arguments: '{"path":".pullfrog-smoke/missing-abc.txt"}',
                name: 'read',
              },
              id: 'synthetic-missing-call',
              type: 'function',
            },
          ],
        },
        {
          content: JSON.stringify({
            error: {
              type: 'tool.execution',
              message: 'File not found: .pullfrog-smoke/missing-abc.txt',
            },
            content: [],
          }),
          role: 'tool',
          tool_call_id: 'synthetic-missing-call',
        },
        {
          content: null,
          role: 'assistant',
          tool_calls: [
            {
              function: {
                arguments: '{"filePath":".pullfrog-smoke/fallback-abc.txt"}',
                name: 'read',
              },
              id: 'synthetic-fallback-call',
              type: 'function',
            },
          ],
        },
        {
          content: JSON.stringify({
            content: [
              {
                type: 'text',
                text: 'Read file .pullfrog-smoke/fallback-abc.txt, 0 lines',
              },
            ],
          }),
          role: 'tool',
          tool_call_id: 'synthetic-fallback-call',
        },
      ],
      tools: [timeTool],
    })
    expect(response.status).toBe(200)
    await response.text()
    const events = log.filter(line => line.includes('tool_trace'))
    expect(events).toHaveLength(3)
    const requestId = log
      .find(line => line.includes('POST /v1/chat/completions'))
      ?.match(/request_id=([\w-]+)/)?.[1]
    expect(requestId).toBeDefined()
    expect(events.every(line => line.includes(`request_id=${requestId}`))).toBe(
      true,
    )
    expect(events.map(line => line.match(/seq=(\d+)/)?.[1])).toEqual([
      '1',
      '2',
      '3',
    ])
    expect(events.map(line => line.match(/outcome=(\w+)/)?.[1])).toEqual([
      'success',
      'missing',
      'success',
    ])
    expect(
      events.map(line => line.match(/path_sha256=([a-f\d]+)/)?.[1]),
    ).toHaveLength(3)
    expect(events.join('\n')).not.toContain('.pullfrog-smoke')
    expect(events.join('\n')).not.toContain('synthetic secret')
    expect(events.join('\n')).not.toContain('synthetic-index-call')
  })

  it('validates interleaved native tool calls before success and recovers after an invalid call', async () => {
    const nativeTools: OpenAiTool[] = ['read', 'write'].map(name => ({
      function: {
        name,
        parameters: {
          properties: { path: { type: 'string' } },
          type: 'object',
        },
      },
      type: 'function',
    }))
    const frame = (payload: object): string =>
      `data: ${JSON.stringify(payload)}\n\n`
    const malformed = [
      frame({
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  function: { arguments: '{"path":"first"}', name: 'read' },
                  id: 'call_read',
                  index: 0,
                },
              ],
            },
            finish_reason: null,
          },
        ],
      }),
      frame({
        choices: [
          {
            delta: {
              tool_calls: [
                { function: { arguments: '{}' }, id: 'call_write', index: 1 },
              ],
            },
            finish_reason: null,
          },
        ],
      }),
      frame({ choices: [{ delta: {}, finish_reason: 'tool_calls' }] }),
      frame({ choices: [], usage: { completion_tokens: 14 } }),
      'data: [DONE]\n\n',
    ].join('')
    const valid = [
      frame({
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  function: { arguments: '{"path":"', name: 'write' },
                  id: 'call_write',
                  index: 1,
                },
              ],
            },
            finish_reason: null,
          },
        ],
      }),
      frame({
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  function: { arguments: '{"path":"', name: 'read' },
                  id: 'call_read',
                  index: 0,
                },
              ],
            },
            finish_reason: null,
          },
        ],
      }),
      frame({
        choices: [
          {
            delta: {
              tool_calls: [
                { function: { arguments: 'second"}' }, index: 1 },
                { function: { arguments: 'first"}' }, index: 0 },
              ],
            },
            finish_reason: null,
          },
        ],
      }),
      frame({ choices: [{ delta: {}, finish_reason: 'tool_calls' }] }),
      frame({ choices: [], usage: { completion_tokens: 22 } }),
      'data: [DONE]\n\n',
    ].join('')
    const responses = [new Response(malformed), new Response(valid)]
    const log: string[] = []
    const backend = createNativeBackend(async () => responses.shift()!)
    handle = await startShimServer({
      backend,
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      log: line => log.push(line),
    })

    const failed = await streamChat(handle, { tools: nativeTools })
    const failedBody = await failed.text()
    expect(failedBody).toContain('tool call 1 has no function name')
    expect(failedBody).not.toContain('data: [DONE]')
    expect(failedBody).not.toContain('"finish_reason":"tool_calls"')
    expect(failedBody).not.toContain('"tool_calls":')
    expect(log).not.toContainEqual(
      expect.stringContaining('finish_reason=tool_calls'),
    )

    const recovered = await streamChat(handle, { tools: nativeTools })
    const recoveredBody = await recovered.text()
    expect(recoveredBody.endsWith('data: [DONE]\n\n')).toBe(true)
    const frames = parseChatChunks(recoveredBody)
    const calls = new Map<number, { arguments: string; name: string }>()
    for (const call of frames.flatMap(
      item => item.choices[0]?.delta.tool_calls ?? [],
    )) {
      const index = call.index
      const accumulated = calls.get(index) ?? { arguments: '', name: '' }
      accumulated.name += call.function.name ?? ''
      accumulated.arguments += call.function.arguments
      calls.set(index, accumulated)
    }
    expect([...calls.entries()].toSorted(([a], [b]) => a - b)).toEqual([
      [0, { arguments: '{"path":"first"}', name: 'read' }],
      [1, { arguments: '{"path":"second"}', name: 'write' }],
    ])
    expect(log).toContainEqual(
      expect.stringContaining(
        'finish_reason=tool_calls output~22tok transport=native tools=["read","write"]',
      ),
    )
  })

  it('preserves native non-stream tool calls and validates the terminal reason', async () => {
    const completion = {
      choices: [
        {
          finish_reason: 'tool_calls',
          index: 0,
          message: {
            content: null,
            role: 'assistant',
            tool_calls: [
              {
                function: { arguments: '{"zone":"UTC"}', name: 'get_time' },
                id: 'call_native_2',
                type: 'function',
              },
            ],
          },
        },
      ],
      usage: { completion_tokens: 19, prompt_tokens: 9, total_tokens: 28 },
    }
    const nativeChatCompletion = vi.fn(
      async () =>
        new Response(JSON.stringify(completion), {
          headers: { 'content-type': 'application/json' },
        }),
    )
    const log: string[] = []
    handle = await startShimServer({
      backend: createNativeBackend(nativeChatCompletion),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      log: line => log.push(line),
    })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'read src/index.mts', role: 'user' }],
        model: 'gemma-local',
        parallel_tool_calls: false,
        stream: false,
        tool_choice: { type: 'function', function: { name: 'get_time' } },
        tools: [timeTool],
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(response.status).toBe(200)
    await expect(response.json()).resolves.toEqual(completion)
    expect(nativeChatCompletion).toHaveBeenCalledOnce()
    expect(log).toContainEqual(
      expect.stringContaining(
        'finish_reason=tool_calls output~19tok transport=native tools=["get_time"]',
      ),
    )
  })

  it.each([
    { error: 'native backend failed' },
    { error: { message: 'native backend failed' } },
    { choices: [] },
    { choices: [{ finish_reason: 'stop' }] },
    { choices: [{ finish_reason: 'stop', message: {} }] },
    { choices: [{ finish_reason: 'stop', message: { content: 1 } }] },
    {
      choices: [
        { finish_reason: 'content_filter', message: { content: null } },
      ],
    },
    {
      choices: [
        {
          finish_reason: 'length',
          message: {
            tool_calls: [
              { id: 'call', function: { arguments: '{}', name: 'get_time' } },
            ],
          },
        },
      ],
    },
    {
      choices: [{ finish_reason: 'tool_calls', message: { tool_calls: [] } }],
    },
    {
      choices: [
        {
          finish_reason: 'tool_calls',
          message: {
            tool_calls: [
              {
                function: { arguments: '[]', name: 'read' },
                id: 'call_bad_args',
              },
            ],
          },
        },
      ],
    },
  ])('rejects invalid native non-stream completion %#', async payload => {
    handle = await startShimServer({
      backend: createNativeBackend(
        async () => new Response(JSON.stringify(payload)),
      ),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'call the tool', role: 'user' }],
        model: 'gemma-local',
        stream: false,
        tools: [timeTool],
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(response.status).toBe(500)
    await expect(response.json()).resolves.toMatchObject({
      error: { type: 'api_error' },
    })
  })

  it('keeps valid native partial text on both completion paths', async () => {
    const message = { content: 'partial answer', role: 'assistant' }
    const completion = { choices: [{ finish_reason: 'length', message }] }
    const wire =
      [
        { choices: [{ delta: message, finish_reason: null }] },
        { choices: [{ delta: {}, finish_reason: 'length' }] },
      ]
        .map(frame => `data: ${JSON.stringify(frame)}\n\n`)
        .join('') + 'data: [DONE]\n\n'
    handle = await startShimServer({
      backend: createNativeBackend(async body =>
        (JSON.parse(body) as OpenAiChatRequest).stream
          ? new Response(wire)
          : Response.json(completion),
      ),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })
    const streamed = await streamChat(handle, {
      tool_choice: 'required',
      tools: [timeTool],
    })
    expect(await streamed.text()).toBe(wire)
    const buffered = await streamChat(handle, {
      stream: false,
      tool_choice: 'required',
      tools: [timeTool],
    })
    expect(buffered.status).toBe(200)
    await expect(buffered.json()).resolves.toEqual(completion)
  })

  it.each([
    {
      toolCalls: [
        {
          ...nativeTimeCall,
          function: { arguments: '{}', name: 'unlisted_tool' },
        },
      ],
      error: 'the client did not allow',
    },
    {
      toolCalls: [nativeTimeCall, nativeTimeCall],
      error: 'duplicate tool call IDs',
    },
    {
      toolCalls: [{ ...nativeTimeCall, type: 'custom' }],
      error: 'unsupported tool call type',
    },
    {
      toolCalls: { unexpected: true },
      error: 'malformed tool_calls',
    },
    {
      toolCalls: [nativeTimeCall],
      options: { tool_choice: 'none' as const },
      error: 'the client did not allow',
    },
    {
      toolCalls: [nativeTimeCall, { ...nativeTimeCall, id: 'call_second' }],
      options: { parallel_tool_calls: false },
      error: 'parallel calls when the client disabled them',
    },
    {
      toolCalls: [nativeTimeCall],
      options: {
        tool_choice: {
          type: 'function' as const,
          function: { name: 'fallback' },
        },
      },
      error: 'the client did not allow',
    },
    {
      toolCalls: [nativeTimeCall],
      options: {
        tool_choice: {
          type: 'allowed_tools' as const,
          allowed_tools: {
            mode: 'auto' as const,
            tools: [fallbackTool],
          },
        },
      },
      error: 'the client did not allow',
    },
    {
      toolCalls: [],
      options: { tool_choice: 'required' as const },
      error: 'without the required tool call',
    },
  ])(
    'rejects $error on both native completion paths',
    async ({ toolCalls, error, options }) => {
      const finish =
        Array.isArray(toolCalls) && toolCalls.length === 0
          ? 'stop'
          : 'tool_calls'
      const delta = Array.isArray(toolCalls)
        ? toolCalls.map((call, index) => ({ ...call, index }))
        : toolCalls
      const wire =
        [
          ...(finish === 'stop'
            ? []
            : [
                {
                  choices: [
                    { delta: { tool_calls: delta }, finish_reason: null },
                  ],
                },
              ]),
          { choices: [{ delta: {}, finish_reason: finish }] },
        ]
          .map(frame => `data: ${JSON.stringify(frame)}\n\n`)
          .join('') + 'data: [DONE]\n\n'
      const completion = {
        choices: [
          { finish_reason: finish, message: { tool_calls: toolCalls } },
        ],
      }
      handle = await startShimServer({
        backend: createNativeBackend(async body =>
          (JSON.parse(body) as OpenAiChatRequest).stream
            ? new Response(wire)
            : Response.json(completion),
        ),
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      const chatOptions = { ...options, tools: [timeTool, fallbackTool] }
      const streamed = await streamChat(handle, chatOptions)
      const frames = parseDataFrames(await streamed.text())
      expect(frames).toHaveLength(1)
      expect(JSON.parse(frames[0]!)).toMatchObject({
        error: { message: expect.stringContaining(error) },
      })
      const buffered = await streamChat(handle, {
        stream: false,
        ...chatOptions,
      })
      expect(buffered.status).toBe(500)
      await expect(buffered.json()).resolves.toMatchObject({
        error: { message: expect.stringContaining(error) },
      })
    },
  )

  it.each([
    { type: 'function' as const, function: { name: 'fallback' } },
    {
      type: 'allowed_tools' as const,
      allowed_tools: { mode: 'required' as const, tools: [] },
    },
    {
      type: 'allowed_tools' as const,
      allowed_tools: { mode: 'auto' as const, tools: [fallbackTool] },
    },
  ])(
    'rejects an impossible $type selection before contacting the backend',
    async toolChoice => {
      const native = vi.fn(async () => new Response())
      handle = await startShimServer({
        backend: createNativeBackend(native),
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      const response = await streamChat(handle, {
        tools: [timeTool],
        tool_choice: toolChoice,
      })
      expect(response.status).toBe(400)
      await expect(response.json()).resolves.toMatchObject({
        error: {
          message: expect.stringContaining('must refer to declared functions'),
        },
      })
      expect(native).not.toHaveBeenCalled()
    },
  )

  it('treats model output as text when generic tool calling is disabled by the client', async () => {
    const text = '{"tool_call":{"name":"get_time","input":{}}}'
    const backend = createScriptedBackend([text])
    handle = await startShimServer({ backend })
    const response = await streamChat(handle, {
      stream: false,
      tools: [timeTool],
      tool_choice: 'none',
    })
    await expect(response.json()).resolves.toMatchObject({
      choices: [{ finish_reason: 'stop', message: { content: text } }],
    })
    expect(JSON.stringify(backend.prompts)).not.toContain('Tool protocol')
  })

  it.each([false, true])(
    'enforces a named function on the generic path with stream=%s',
    async stream => {
      const backend = createScriptedBackend([
        '{"tool_call":{"name":"get_time","input":{}}}',
        '{"tool_call":{"name":"fallback","input":{}}}',
      ])
      handle = await startShimServer({ backend })
      const options = {
        stream,
        tools: [timeTool, fallbackTool],
        tool_choice: {
          type: 'function' as const,
          function: { name: 'fallback' },
        },
      }
      const wrong = await streamChat(handle, options)
      expect(wrong.status).toBe(stream ? 200 : 500)
      const wrongBody = await wrong.text()
      expect(wrongBody).toContain('without the required tool call')
      expect(wrongBody).not.toContain('data: [DONE]')
      const prompt = backend.prompts[0]?.[0]?.content
      expect(prompt).toContain('### fallback')
      expect(prompt).not.toContain('### get_time')
      expect(prompt).toContain('For this turn, call one of the listed tools.')
      const correct = await streamChat(handle, options)
      expect(correct.status).toBe(200)
      const correctBody = await correct.text()
      expect(correctBody).toContain('"name":"fallback"')
      expect(correctBody).toContain('"finish_reason":"tool_calls"')
    },
  )

  it('rejects required generic tool choice with no declared tools', async () => {
    const backend = createScriptedBackend([])
    handle = await startShimServer({ backend })
    const response = await streamChat(handle, { tool_choice: 'required' })
    expect(response.status).toBe(400)
    await response.text()
    expect(backend.prompts).toEqual([])
  })

  it.each([false, true])(
    'rejects a native response without a body with stream=%s',
    async stream => {
      handle = await startShimServer({
        backend: createNativeBackend(async () => new Response(null)),
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      const response = await streamChat(handle, { stream, tools: [timeTool] })
      expect(response.status).toBe(500)
      await expect(response.json()).resolves.toMatchObject({
        error: { type: 'api_error' },
      })
    },
  )

  it('cancels a native response that arrives after the client disconnects', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const upstream = Promise.withResolvers<Response>()
    const cancel = vi.fn()
    handle = await startShimServer({
      backend: createNativeBackend(async (_body, options) => {
        started.resolve(options?.abortSignal)
        return await upstream.promise
      }),
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })
    const controller = new AbortController()
    const response = streamChat(
      handle,
      { stream: false, tools: [timeTool] },
      controller.signal,
    )
    const disconnected = expect(response).rejects.toThrow()
    const signal = await started.promise
    controller.abort()
    await disconnected
    await vi.waitFor(() => expect(signal?.aborted).toBe(true))
    upstream.resolve(new Response(new ReadableStream({ cancel })))
    await vi.waitFor(() => expect(cancel).toHaveBeenCalledOnce())
  })

  it.each([false, true])(
    'caps the native response size with stream=%s',
    async stream => {
      const cancel = vi.fn()
      handle = await startShimServer({
        backend: createNativeBackend(
          async () =>
            new Response(
              new ReadableStream<Uint8Array>({
                start(controller) {
                  controller.enqueue(new Uint8Array(32 * 1024 * 1024 + 1))
                },
                cancel,
              }),
            ),
        ),
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      const response = await streamChat(handle, { stream, tools: [timeTool] })
      expect(await response.text()).toContain(
        'exceeded the response size limit',
      )
      expect(cancel).toHaveBeenCalledOnce()
    },
  )

  it('keeps native terminal frames private when the stream is truncated or errors', async () => {
    for (const wire of [
      'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n',
      'data: {"error":{"message":"native stream failed"}}\n\n',
      'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n',
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call","function":{"name":"get_time","arguments":"{}"}}]},"finish_reason":null}]}\n\n' +
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
      'data: [DONE]\n\n',
    ]) {
      handle = await startShimServer({
        backend: createNativeBackend(async () => new Response(wire)),
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      const response = await streamChat(handle, {
        tools: [timeTool],
      })
      const body = await response.text()
      expect(body).toContain('"error"')
      expect(body).not.toContain('data: [DONE]')
      expect(body).not.toContain('"choices"')
      await handle.close()
      handle = undefined
    }
  })

  it.each(['client disconnect', 'server shutdown'])(
    'cancels a stalled native JSON body after %s',
    async mode => {
      const reading = Promise.withResolvers<void>()
      const cancel = vi.fn()
      const backendClose = vi.fn(async () => {})
      const backend = createNativeBackend(
        async () =>
          new Response(
            new ReadableStream<Uint8Array>({
              pull(controller) {
                controller.enqueue(new TextEncoder().encode('{"choices":'))
                reading.resolve()
                return new Promise<void>(() => undefined)
              },
              cancel,
            }),
          ),
      )
      const server = await startShimServer({
        backend: { ...backend, close: backendClose } as AiahBackend,
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      handle = server
      const controller = new AbortController()
      const requestSignal = AbortSignal.any([
        controller.signal,
        AbortSignal.timeout(3000),
      ])
      const response = streamChat(
        server,
        { stream: false, tools: [timeTool] },
        requestSignal,
      )
      const disconnected = expect(response).rejects.toThrow()
      await reading.promise
      if (mode === 'server shutdown') {
        const first = server.close()
        expect(server.close()).toBe(first)
        await first
        expect(backendClose).toHaveBeenCalledOnce()
      } else {
        controller.abort()
      }
      await disconnected
      await vi.waitFor(() => expect(cancel).toHaveBeenCalledOnce())
    },
  )

  it('aborts the native upstream stream when the caller disconnects', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const backend = createNativeBackend(async (_body, options) => {
      const signal = options?.abortSignal
      started.resolve(signal)
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              new TextEncoder().encode(
                'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
              ),
            )
            signal?.addEventListener(
              'abort',
              () => controller.error(signal.reason),
              { once: true },
            )
          },
        }),
        { headers: { 'content-type': 'text/event-stream' } },
      )
    })
    handle = await startShimServer({
      backend,
      env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
    })
    const client = new AbortController()
    const response = await streamChat(
      handle,
      { tools: [timeTool] },
      client.signal,
    )
    const reading = response.text()
    const upstreamSignal = await started.promise
    client.abort()
    await expect(reading).rejects.toMatchObject({ name: 'AbortError' })
    await vi.waitFor(() => expect(upstreamSignal?.aborted).toBe(true))
  })

  it('keeps the generic tool protocol when native forwarding is not enabled', async () => {
    const nativeChatCompletion = vi.fn(
      async () => new Response(JSON.stringify({ choices: [] })),
    )
    const backend = createNativeBackend(nativeChatCompletion, [
      '{"tool_call":{"name":"get_time","input":{"zone":"UTC"}}}',
    ])
    handle = await startShimServer({ backend })
    const response = await streamChat(handle, {
      stream: false,
      tools: [timeTool],
    })
    const completion = (await response.json()) as {
      choices: Array<{
        finish_reason: string
        message: { tool_calls?: unknown[] }
      }>
    }
    expect(nativeChatCompletion).not.toHaveBeenCalled()
    expect(completion.choices[0]?.finish_reason).toBe('tool_calls')
    expect(completion.choices[0]?.message.tool_calls).toHaveLength(1)
  })

  it('aborts a generic non-stream Chat Completion and recovers its session slot', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const destroy = vi.fn()
    let creates = 0
    const backend: AiahBackend = {
      ...createScriptedBackend([]),
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => {
            creates += 1
            if (creates === 1) {
              return {
                destroy,
                prompt: async (_messages, options) => {
                  started.resolve(options?.abortSignal)
                  return await new Promise<string>(() => undefined)
                },
              }
            }
            return {
              destroy,
              prompt: async () => 'recovered reply',
            }
          },
        }
      },
    }
    handle = await startShimServer({ backend })
    const client = new AbortController()
    const pending = fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'first request', role: 'user' }],
        model: 'm',
        stream: false,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
      signal: client.signal,
    })
    const signal = await started.promise
    client.abort()
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    await vi.waitFor(() => {
      expect(signal?.aborted).toBe(true)
      expect(destroy).toHaveBeenCalledOnce()
    })

    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const recovered = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'second request', role: 'user' }],
        model: 'm',
        stream: false,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(recovered.status).toBe(200)
    await expect(recovered.json()).resolves.toMatchObject({
      choices: [{ message: { content: 'recovered reply' } }],
    })
    expect(creates).toBe(2)
  })

  it.each([
    'partial answer',
    '{"tool_call":{"name":"get_time","input":{"zone":"UTC"}}}',
  ])(
    'returns truncated output as text with an OpenAI length finish reason: %s',
    async partial => {
      const backend: AiahBackend = {
        ...createScriptedBackend([]),
        async languageModel() {
          return {
            availability: async () => 'available',
            create: async () => ({
              prompt: async () => {
                throw new LlamaCompletionError('length', partial)
              },
            }),
          }
        },
      }
      handle = await startShimServer({ backend })
      // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
      const response = await fetch(`${handle.url}/v1/chat/completions`, {
        body: JSON.stringify({
          messages: [{ content: 'answer', role: 'user' }],
          model: 'm',
          stream: false,
          tools: [timeTool],
        }),
        headers: { 'content-type': 'application/json' },
        method: 'POST',
      })
      expect(response.status).toBe(200)
      await expect(response.json()).resolves.toMatchObject({
        choices: [
          {
            finish_reason: 'length',
            message: { content: partial },
          },
        ],
      })
    },
  )

  it.each([
    { label: 'without tools', declareTools: false, opening: ['First words'] },
    { label: 'with tools', declareTools: true, opening: ['First words'] },
    {
      label: 'with tools and an inline filename',
      declareTools: true,
      opening: ['`', 'src/model/index.mts` needs a guard'],
    },
  ])(
    'streams prose $label before the backend completes',
    async ({ declareTools, opening }) => {
      const gate = Promise.withResolvers<void>()
      const destroy = vi.fn()
      const backend = createStreamingBackend(async function* () {
        yield* opening
        await gate.promise
        yield ' and more 🌙.'
      }, destroy)
      handle = await startShimServer({ backend })

      try {
        const response = await streamChat(
          handle,
          {
            model: 'local-model',
            stream_options: { include_usage: true },
            tools: declareTools ? [timeTool] : undefined,
          },
          AbortSignal.timeout(2000),
        )
        expect(response.status).toBe(200)
        expect(response.headers.get('content-type')).toBe('text/event-stream')
        const reader = response
          .body!.pipeThrough(new TextDecoderStream())
          .getReader()
        let text = ''
        while (!text.includes(opening.at(-1)!)) {
          const result = await reader.read()
          expect(result.done).toBe(false)
          text += result.value
        }
        expect(destroy).not.toHaveBeenCalled()

        gate.resolve()
        for (;;) {
          const result = await reader.read()
          if (result.done) {
            break
          }
          text += result.value
        }
        reader.releaseLock()

        const chunks = parseChatChunks(text)
        const first = chunks[0]!
        expect(first.choices[0]).toMatchObject({
          delta: { content: null, role: 'assistant' },
          finish_reason: null,
        })
        expect(
          chunks.map(chunk => chunk.choices[0]?.delta.content ?? '').join(''),
        ).toBe(`${opening.join('')} and more 🌙.`)
        expect(chunks.at(-2)?.choices[0]?.finish_reason).toBe('stop')
        for (const chunk of chunks) {
          expect(chunk).toMatchObject({
            created: first.created,
            id: first.id,
            model: 'local-model',
            object: 'chat.completion.chunk',
            system_fingerprint: first.system_fingerprint,
          })
        }
        expect(chunks.slice(0, -1).every(chunk => chunk.usage === null)).toBe(
          true,
        )
        const final = chunks.at(-1)!
        expect(final.choices).toEqual([])
        expect(final.usage?.completion_tokens).toBeGreaterThan(0)
        expect(final.usage?.total_tokens).toBe(
          final.usage!.prompt_tokens + final.usage!.completion_tokens,
        )
        expect(destroy).toHaveBeenCalledOnce()
      } finally {
        gate.resolve()
      }
    },
  )

  it('stops across backend chunk boundaries without emitting the stop sequence', async () => {
    const backend = createScriptedBackend([['good EN', 'D hidden']])
    handle = await startShimServer({ backend })
    const response = await streamChat(handle, { stop: ['END'] })
    const chunks = parseChatChunks(await response.text())
    expect(
      chunks.map(chunk => chunk.choices[0]?.delta.content ?? '').join(''),
    ).toBe('good ')
    expect(chunks.at(-1)?.choices[0]?.finish_reason).toBe('stop')
    expect(chunks.some(chunk => 'usage' in chunk)).toBe(false)
  })

  it('releases the backend when a completed stop sequence precedes a stalled stream', async () => {
    const cancel = vi.fn()
    const destroy = vi.fn()
    handle = await startShimServer({
      backend: createStreamingBackend(
        () =>
          new ReadableStream<string>({
            cancel,
            start(controller) {
              controller.enqueue('good EN')
              controller.enqueue('D hidden')
            },
          }),
        destroy,
      ),
    })
    const response = await streamChat(
      handle,
      { stop: ['END'], tools: [timeTool] },
      AbortSignal.timeout(2000),
    )
    const chunks = parseChatChunks(await response.text())
    expect(
      chunks.map(chunk => chunk.choices[0]?.delta.content ?? '').join(''),
    ).toBe('good ')
    expect(chunks.at(-1)?.choices[0]?.finish_reason).toBe('stop')
    expect(cancel).toHaveBeenCalledOnce()
    expect(destroy).toHaveBeenCalledOnce()
  })

  it.each([
    [
      'an undeclared tool',
      ['  {"tool_call":', '{"name":"other","input":{}}}\n'],
    ],
    ['a non-tool fence', ['``', '`json\n{"answer":', '42}\n```']],
    ['prose containing JSON', ['Example: ', '{"name":"get_time","input":{}}']],
  ])('preserves literal output for %s', async (_label, pieces) => {
    handle = await startShimServer({ backend: createScriptedBackend([pieces]) })
    const response = await streamChat(handle, { tools: [timeTool] })
    const chunks = parseChatChunks(await response.text())
    expect(
      chunks.every(chunk => chunk.choices[0]?.delta.tool_calls === undefined),
    ).toBe(true)
    expect(
      chunks.map(chunk => chunk.choices[0]?.delta.content ?? '').join(''),
    ).toBe(pieces.join(''))
    expect(chunks.at(-1)?.choices[0]?.finish_reason).toBe('stop')
  })

  it('sends an SSE error when the backend fails after sending content', async () => {
    const destroy = vi.fn()
    handle = await startShimServer({
      backend: createStreamingBackend(async function* () {
        yield 'partial answer'
        throw new Error('backend stopped')
      }, destroy),
    })
    const response = await streamChat(handle)
    expect(response.status).toBe(200)
    const frames = parseDataFrames(await response.text())
    expect(frames).not.toContain('[DONE]')
    expect(frames.some(frame => frame.includes('partial answer'))).toBe(true)
    expect(JSON.parse(frames.at(-1)!)).toMatchObject({
      error: { message: 'backend stopped' },
    })
    expect(destroy).toHaveBeenCalledOnce()
  })

  it.each([
    ['partial ', 'tail'],
    ['{"tool_call":', '{"name":"get_time","input":{}}}'],
  ])(
    'finishes token-limited streams as text, including the terminal fragment: %s',
    async (first, last) => {
      handle = await startShimServer({
        backend: createStreamingBackend(async function* () {
          yield first
          throw new LlamaCompletionError('length', last)
        }),
      })
      const response = await streamChat(handle, { tools: [timeTool] })
      const chunks = parseChatChunks(await response.text())
      expect(
        chunks.map(chunk => chunk.choices[0]?.delta.content ?? '').join(''),
      ).toBe(first + last)
      expect(chunks.at(-1)?.choices[0]?.finish_reason).toBe('length')
      expect(
        chunks.every(chunk => chunk.choices[0]?.delta.tool_calls === undefined),
      ).toBe(true)
    },
  )

  it('matches the complete streamed smoke answer and rejects extra text', async () => {
    const log = vi.fn<(line: string) => void>()
    handle = await startShimServer({
      backend: {
        ...createScriptedBackend([
          ['Aiah is', ' serving Pullfrog.'],
          ['Answer: ', 'Aiah is serving Pullfrog.'],
        ]),
        name: 'llama-server',
      },
      env: { AIAH_SMOKE_EXPECTED: 'Aiah is serving Pullfrog.' },
      log,
    })
    for (const expected of ['matched', 'unmatched']) {
      parseChatChunks(await (await streamChat(handle)).text())
      expect(log).toHaveBeenLastCalledWith(
        expect.stringMatching(
          new RegExp(` expected_output=${expected} request_id=[a-f0-9-]+$`),
        ),
      )
      const verify = () =>
        checkCompletion(log.mock.calls.flat().join('\n'), true)
      if (expected === 'matched') {
        expect(verify).not.toThrow()
      } else {
        expect(verify).toThrow('expected final response')
      }
    }
  })

  it('honors a stop sequence completed by the token-limit fragment', async () => {
    handle = await startShimServer({
      backend: createStreamingBackend(async function* () {
        yield 'visible EN'
        throw new LlamaCompletionError('length', 'D hidden')
      }),
    })
    const response = await streamChat(handle, { stop: ['END'] })
    const chunks = parseChatChunks(await response.text())
    expect(
      chunks.map(chunk => chunk.choices[0]?.delta.content ?? '').join(''),
    ).toBe('visible ')
    expect(chunks.at(-1)?.choices[0]?.finish_reason).toBe('stop')
  })

  it('aborts generation and destroys the session when the client disconnects', async () => {
    const destroy = vi.fn()
    const started = Promise.withResolvers<AbortSignal | undefined>()
    handle = await startShimServer({
      backend: createStreamingBackend((_messages, options) => {
        started.resolve(options?.abortSignal)
        return new ReadableStream<string>({
          start(controller) {
            controller.enqueue('partial answer')
          },
        })
      }, destroy),
    })
    const client = new AbortController()
    try {
      const response = await streamChat(
        handle,
        undefined,
        AbortSignal.any([client.signal, AbortSignal.timeout(2000)]),
      )
      expect(response.status).toBe(200)
      const backendSignal = await started.promise
      expect(backendSignal?.aborted).toBe(false)
      client.abort()
      await vi.waitFor(() => {
        expect(backendSignal?.aborted).toBe(true)
        expect(destroy).toHaveBeenCalledOnce()
      })
    } finally {
      client.abort()
    }
  })

  it('drives a full streaming tool_calls round-trip', async () => {
    const backend = createScriptedBackend([
      [
        ' \n`',
        '``j',
        'son\n{"tool_',
        'call": {"name": "get_time", "input": {"zone": "UTC"}}}\n``',
        '`\n',
      ],
      'The time is 12:00 UTC.',
    ])
    handle = await startShimServer({ backend })
    const tools = [timeTool]

    // Exercising the shim's raw HTTP surface end to end, SSE text included.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const first = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [{ content: 'what time is it in UTC?', role: 'user' }],
        model: 'local-model',
        stream: true,
        stream_options: { include_usage: true },
        tools,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(first.status).toBe(200)
    expect(first.headers.get('content-type')).toBe('text/event-stream')
    const chunks = parseChatChunks(await first.text())
    const toolDeltas = chunks.flatMap(
      chunk => chunk.choices[0]?.delta.tool_calls ?? [],
    )
    const opening = toolDeltas[0]!
    expect(opening).toMatchObject({
      function: { arguments: '', name: 'get_time' },
      index: 0,
      type: 'function',
    })
    const toolCallId = opening.id!
    expect(toolCallId).toMatch(/^call-/)
    expect(toolDeltas.map(delta => delta.function.arguments).join('')).toBe(
      '{"zone":"UTC"}',
    )
    expect(chunks.every(chunk => !chunk.choices[0]?.delta.content)).toBe(true)
    expect(chunks.at(-2)?.choices[0]?.finish_reason).toBe('tool_calls')
    expect(chunks.at(-1)?.usage?.total_tokens).toBeGreaterThan(0)
    const systemMessage = backend.prompts[0]?.[0]
    expect(systemMessage?.content).toContain('# Tool protocol')

    // Exercising the shim's raw HTTP surface end to end, SSE text included.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const second = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({
        messages: [
          { content: 'what time is it in UTC?', role: 'user' },
          {
            content: '',
            role: 'assistant',
            tool_calls: [
              {
                function: { arguments: '{"zone":"UTC"}', name: 'get_time' },
                id: toolCallId,
                type: 'function',
              },
            ],
          },
          { content: '12:00', role: 'tool', tool_call_id: toolCallId },
        ],
        model: 'local-model',
        tools,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(second.status).toBe(200)
    const finished = (await second.json()) as {
      choices: Array<{ finish_reason: string; message: { content: string } }>
    }
    expect(finished.choices[0]?.finish_reason).toBe('stop')
    expect(finished.choices[0]?.message.content).toBe('The time is 12:00 UTC.')
    const replay = backend.prompts[1]!
    expect(replay.some(message => message.role === 'assistant')).toBe(true)
    expect(replay.at(-1)?.content).toContain(`[tool_result id=${toolCallId}]`)
    expect(replay.at(-1)?.content).toContain('12:00')
  })

  it('counts input tokens and answers errors in the OpenAI envelope', async () => {
    handle = await startShimServer({ backend: createScriptedBackend([]) })
    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // Response body.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const counted = await fetch(
      `${handle.url}/v1/chat/completions/input_tokens`,
      {
        body: JSON.stringify({
          messages: [{ content: 'x'.repeat(400), role: 'user' }],
          model: 'local-model',
          tool_choice: 'none',
          tools: [timeTool],
        }),
        headers: { 'content-type': 'application/json' },
        method: 'POST',
      },
    )
    expect(counted.status).toBe(200)
    expect(await counted.json()).toEqual({
      input_tokens: 100,
      object: 'response.input_tokens',
    })

    // Exercising the shim's raw error path; the assertion is on the bare
    // error Response shape.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const bad = await fetch(`${handle.url}/v1/chat/completions`, {
      body: 'not json',
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(bad.status).toBe(400)
    const badBody = (await bad.json()) as {
      error: { code: number; type: string }
    }
    expect(badBody.error.code).toBe(400)
    expect(badBody.error.type).toBe('invalid_request_error')

    // Exercising the shim's raw error path; the assertion is on the bare
    // error Response shape.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const empty = await fetch(`${handle.url}/v1/chat/completions`, {
      body: JSON.stringify({ messages: [], model: 'local-model' }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(empty.status).toBe(400)

    // A JSON array body is valid JSON and still not a request object.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const array = await fetch(`${handle.url}/v1/messages`, {
      body: '[1,2]',
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(array.status).toBe(400)
    const arrayBody = (await array.json()) as { type: string }
    expect(arrayBody.type).toBe('error')
  })
})
