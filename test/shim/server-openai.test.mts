import { afterEach, describe, expect, it, vi } from 'vitest'

import { startShimServer } from '../../src/shim/server.mts'
import { createScriptedBackend } from './_shared/scripted-backend.mts'
import type { AiahBackend } from '../../src/backends/types.mts'
import type {
  OpenAiChatRequest,
  OpenAiTool,
  OpenAiUsage,
} from '../../src/shim/openai.mts'
import type { ShimServerHandle } from '../../src/shim/server.mts'
import type { SessionLike } from '../../src/types.mts'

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

  it.each([
    { label: 'without tools', declareTools: false, opening: ['First words'] },
    { label: 'with tools', declareTools: true, opening: ['First words'] },
    {
      label: 'with tools and an inline filename',
      declareTools: true,
      opening: ['`', 'src/model.mts` needs a guard'],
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

  it('matches the complete streamed smoke answer and rejects extra text', async () => {
    const log = vi.fn()
    handle = await startShimServer({
      backend: createScriptedBackend([
        ['Aiah is', ' serving Pullfrog.'],
        ['Answer: ', 'Aiah is serving Pullfrog.'],
      ]),
      env: { AIAH_SMOKE_EXPECTED: 'Aiah is serving Pullfrog.' },
      log,
    })
    for (const expected of ['matched', 'unmatched']) {
      parseChatChunks(await (await streamChat(handle)).text())
      expect(log).toHaveBeenLastCalledWith(
        expect.stringMatching(new RegExp(` expected_output=${expected}$`)),
      )
    }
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
