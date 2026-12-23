import { EventEmitter } from 'node:events'
import { createServer } from 'node:http'
import { Readable } from 'node:stream'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  createReadinessProbe,
  handleMessages,
  listenShimServer,
  parseMessagesRequest,
  parseChatCompletionsRequest,
  readBody,
  ShimRequestError,
  startShimServer,
} from '../../../../src/shim/server.mts'
import {
  createLlamaServerBackend,
  LlamaCompletionError,
} from '../../../../src/backends/llama-server.mts'
import { createScriptedBackend } from '../../../_shared/scripted-backend.mts'
import type { ShimServerHandle } from '../../../../src/shim/server.mts'
import type { IncomingMessage } from 'node:http'
import type { ServerResponse } from 'node:http'
import type { AiahBackend } from '../../../../src/backends/types.mts'

interface SseEvent {
  data: Record<string, unknown>
  event: string
}

function parseSse(text: string): SseEvent[] {
  const events: SseEvent[] = []
  const blocks = text.split('\n\n')
  for (let i = 0, { length } = blocks; i < length; i += 1) {
    const block = blocks[i]!
    const eventMatch = block.match(/^event: (.+)$/m)
    const dataMatch = block.match(/^data: (.+)$/m)
    if (eventMatch?.[1] !== undefined && dataMatch?.[1] !== undefined) {
      events.push({
        data: JSON.parse(dataMatch[1]) as Record<string, unknown>,
        event: eventMatch[1],
      })
    }
  }
  return events
}

describe('startShimServer', () => {
  let handle: ShimServerHandle | undefined

  afterEach(async () => {
    await handle?.close()
    handle = undefined
  })

  it('refuses to bind a non-loopback hostname', async () => {
    await expect(
      startShimServer({
        backend: createScriptedBackend([]),
        hostname: '0.0.0.0',
      }),
    ).rejects.toThrow(/not loopback/)
  })

  it('closes an initialized backend once when binding fails', async () => {
    const blocker = createServer()
    await new Promise<void>(resolve => blocker.listen(0, '127.0.0.1', resolve))
    const address = blocker.address()
    if (!address || typeof address === 'string') {
      throw new Error('missing test port')
    }
    const close = vi.fn(async () => undefined)
    const backend = { ...createScriptedBackend([]), close }
    await expect(
      startShimServer({ backend, port: address.port }),
    ).rejects.toThrow()
    expect(close).toHaveBeenCalledTimes(1)
    await new Promise<void>((resolve, reject) =>
      blocker.close(error => (error ? reject(error) : resolve())),
    )
  })

  it('brackets IPv6 loopback in its advertised URL', async () => {
    try {
      handle = await startShimServer({
        backend: createScriptedBackend([]),
        hostname: '::1',
      })
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'EADDRNOTAVAIL') {
        return
      }
      throw error
    }
    expect(handle.url).toMatch(/^http:\/\/\[::1\]:\d+$/)
  })

  it('serves a non-streaming text turn', async () => {
    const backend = createScriptedBackend(['plain answer'])
    handle = await startShimServer({ backend })
    // Exercising the shim's raw HTTP surface end to end, SSE text and
    // Response status included.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        max_tokens: 128,
        messages: [{ content: 'hi', role: 'user' }],
        model: 'claude-sonnet-4-5',
        system: 'be terse',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(response.status).toBe(200)
    const message = (await response.json()) as {
      content: Array<{ text: string; type: string }>
      stop_reason: string
      usage: { input_tokens: number; output_tokens: number }
    }
    expect(message.stop_reason).toBe('end_turn')
    expect(message.content).toEqual([{ text: 'plain answer', type: 'text' }])
    expect(message.usage.input_tokens).toBeGreaterThan(0)
    expect(backend.prompts[0]?.[0]).toEqual({
      content: 'be terse',
      role: 'system',
    })
  })

  it.each([
    'partial answer',
    '{"tool_call":{"name":"get_time","input":{"zone":"UTC"}}}',
  ])(
    'returns truncated output as text with Anthropic max_tokens: %s',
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
      const response = await fetch(`${handle.url}/v1/messages`, {
        body: JSON.stringify({
          messages: [{ content: 'answer', role: 'user' }],
          model: 'm',
          tools: [{ name: 'get_time', input_schema: { type: 'object' } }],
        }),
        headers: { 'content-type': 'application/json' },
        method: 'POST',
      })
      expect(response.status).toBe(200)
      await expect(response.json()).resolves.toMatchObject({
        content: [{ text: partial, type: 'text' }],
        stop_reason: 'max_tokens',
        stop_sequence: null,
      })
    },
  )

  it('drives a full streaming tool_use round-trip', async () => {
    const backend = createScriptedBackend([
      [
        '  `',
        '``json\r\n',
        '{"tool_call": {"name": "get_time", ',
        '"input": {"zone": "UTC"}}}\n',
        '```',
      ],
      'The time is 12:00 UTC.',
    ])
    handle = await startShimServer({ backend })
    const tools = [
      {
        description: 'Get the current time.',
        input_schema: {
          properties: { zone: { type: 'string' } },
          type: 'object',
        },
        name: 'get_time',
      },
    ]

    // Exercising the shim's raw HTTP surface end to end, SSE text and
    // Response status included.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const first = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        max_tokens: 128,
        messages: [{ content: 'what time is it in UTC?', role: 'user' }],
        model: 'claude-sonnet-4-5',
        stream: true,
        tools,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(first.status).toBe(200)
    expect(first.headers.get('content-type')).toBe('text/event-stream')
    const events = parseSse(await first.text())
    expect(events.map(event => event.event)).toEqual([
      'message_start',
      'content_block_start',
      'content_block_delta',
      'content_block_stop',
      'message_delta',
      'message_stop',
    ])
    const blockStart = events[1]!.data as {
      content_block: { id: string; input: object; name: string; type: string }
    }
    expect(blockStart.content_block.type).toBe('tool_use')
    expect(blockStart.content_block.name).toBe('get_time')
    expect(events[2]!.data).toMatchObject({
      delta: { partial_json: '{"zone":"UTC"}', type: 'input_json_delta' },
    })
    const toolUseId = blockStart.content_block.id
    expect(toolUseId).toMatch(/^toolu_/)
    const messageDelta = events[4]!.data as {
      delta: { stop_reason: string }
    }
    expect(messageDelta.delta.stop_reason).toBe('tool_use')
    const systemMessage = backend.prompts[0]?.[0]
    expect(systemMessage?.role).toBe('system')
    expect(systemMessage?.content).toContain('# Tool protocol')
    expect(systemMessage?.content).toContain('### get_time')

    // Exercising the shim's raw HTTP surface end to end, SSE text and
    // Response status included.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const second = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        max_tokens: 128,
        messages: [
          { content: 'what time is it in UTC?', role: 'user' },
          {
            content: [
              {
                id: toolUseId,
                input: { zone: 'UTC' },
                name: 'get_time',
                type: 'tool_use',
              },
            ],
            role: 'assistant',
          },
          {
            content: [
              {
                content: '12:00',
                tool_use_id: toolUseId,
                type: 'tool_result',
              },
            ],
            role: 'user',
          },
        ],
        model: 'claude-sonnet-4-5',
        stream: true,
        tools,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(second.status).toBe(200)
    const secondEvents = parseSse(await second.text())
    const finalDelta = secondEvents.find(
      event => event.event === 'message_delta',
    )!.data as { delta: { stop_reason: string } }
    expect(finalDelta.delta.stop_reason).toBe('end_turn')
    const joined = secondEvents
      .filter(event => event.event === 'content_block_delta')
      .map(event => (event.data as { delta: { text: string } }).delta.text)
      .join('')
    expect(joined).toBe('The time is 12:00 UTC.')
    const replay = backend.prompts[1]!
    expect(replay.some(message => message.role === 'assistant')).toBe(true)
    const toolResultTurn = replay.at(-1)!
    expect(toolResultTurn.role).toBe('user')
    expect(toolResultTurn.content).toContain(`[tool_result id=${toolUseId}]`)
    expect(toolResultTurn.content).toContain('12:00')
  })

  it('estimates tokens on count_tokens and rejects bad bodies', async () => {
    const backend = createScriptedBackend([])
    handle = await startShimServer({ backend })
    // Exercising the shim's raw HTTP surface end to end, SSE text and
    // Response status included.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const count = await fetch(`${handle.url}/v1/messages/count_tokens`, {
      body: JSON.stringify({
        messages: [{ content: 'x'.repeat(400), role: 'user' }],
        model: 'claude-sonnet-4-5',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(count.status).toBe(200)
    const counted = (await count.json()) as { input_tokens: number }
    expect(counted.input_tokens).toBe(100)

    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // error Response shape.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const bad = await fetch(`${handle.url}/v1/messages`, {
      body: 'not json',
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(bad.status).toBe(400)
    const badBody = (await bad.json()) as {
      error: { type: string }
      type: string
    }
    expect(badBody.type).toBe('error')
    expect(badBody.error.type).toBe('invalid_request_error')

    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // Response status.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const missing = await fetch(`${handle.url}/v1/nope`, {
      body: '{}',
      method: 'POST',
    })
    expect(missing.status).toBe(404)

    // Exercising the shim's raw HTTP surface; the assertion is on the bare
    // Response status.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const health = await fetch(`${handle.url}/health`)
    expect(health.status).toBe(200)
  })

  it('keeps liveness healthy while readiness reports a lost backend', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: false, reason: 'llama-server is restarting' }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({ prompt: async () => 'ok' }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const live = await fetch(`${handle.url}/health`)
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const ready = await fetch(`${handle.url}/ready`)
    expect(live.status).toBe(200)
    expect(ready.status).toBe(503)
    await expect(ready.json()).resolves.toMatchObject({
      reason: 'llama-server is restarting',
      status: 'not_ready',
    })
  })

  it('reports ready when the selected backend probe succeeds', async () => {
    handle = await startShimServer({ backend: createScriptedBackend([]) })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const ready = await fetch(`${handle.url}/v1/ready`)
    expect(ready.status).toBe(200)
    expect(ready.headers.get('cache-control')).toBe('no-store')
    await expect(ready.json()).resolves.toEqual({ status: 'ready' })
  })

  it('reports transient inference errors on both APIs and recovers on a later request', async () => {
    let recovering = true
    let requests = 0
    const upstream = createServer((request, response) => {
      request.resume()
      request.once('end', () => {
        requests++
        if (recovering) {
          response.writeHead(503, { 'retry-after': '2' })
          response.end('model is loading')
        } else {
          response.end(
            JSON.stringify({
              choices: [
                { finish_reason: 'stop', message: { content: 'recovered' } },
              ],
            }),
          )
        }
      })
    })
    await new Promise<void>(resolve => upstream.listen(0, '127.0.0.1', resolve))
    try {
      const address = upstream.address()
      if (address === null || typeof address === 'string') {
        throw new Error('Expected a local upstream port.')
      }
      handle = await startShimServer({
        backend: createLlamaServerBackend({
          url: `http://127.0.0.1:${address.port}`,
        }),
        env: { AIAH_LLAMA_NATIVE_TOOLS: 'true' },
      })
      for (const scenario of [
        {
          path: '/v1/chat/completions',
          stream: true,
          native: true,
          status: 503,
          type: 'api_error',
        },
        {
          path: '/v1/chat/completions',
          stream: false,
          native: false,
          status: 503,
          type: 'api_error',
        },
        {
          path: '/v1/chat/completions',
          stream: true,
          native: false,
          status: 200,
          type: 'api_error',
        },
        {
          path: '/v1/messages',
          stream: false,
          native: false,
          status: 529,
          type: 'overloaded_error',
        },
        {
          path: '/v1/messages',
          stream: true,
          native: false,
          status: 200,
          type: 'overloaded_error',
        },
      ]) {
        // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
        const reply = await fetch(handle.url + scenario.path, {
          body: JSON.stringify({
            model: 'llama-server',
            messages: [{ role: 'user', content: 'hi' }],
            stream: scenario.stream,
            ...(scenario.native
              ? { tools: [{ type: 'function', function: { name: 'read' } }] }
              : {}),
          }),
          method: 'POST',
        })
        expect(reply.status).toBe(scenario.status)
        const body = await reply.text()
        expect(body).toContain('HTTP 503')
        if (scenario.status === 200) {
          expect(body).toContain(`"type":"${scenario.type}"`)
          expect(body).not.toContain('data: [DONE]')
          expect(body).not.toContain('event: message_stop')
          if (scenario.path === '/v1/chat/completions') {
            expect(body).toContain('"code":503')
          }
        } else {
          expect(reply.headers.get('retry-after')).toBe('2')
          expect(JSON.parse(body)).toMatchObject({
            error: { type: scenario.type },
          })
        }
      }
      expect(requests).toBe(5)
      recovering = false
      // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
      const recovered = await fetch(handle.url + '/v1/chat/completions', {
        body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] }),
        method: 'POST',
      })
      expect(recovered.status).toBe(200)
      await expect(recovered.json()).resolves.toMatchObject({
        choices: [{ message: { content: 'recovered' } }],
      })
      expect(requests).toBe(6)
    } finally {
      await new Promise<void>(resolve => upstream.close(() => resolve()))
    }
  })

  it('shares only the active readiness probe and checks again after a failure', async () => {
    const firstProbe = Promise.withResolvers<{ available: boolean }>()
    const availability = vi
      .fn()
      .mockReturnValueOnce(firstProbe.promise)
      .mockResolvedValueOnce({ available: true })
    const probe = createReadinessProbe(
      { ...createScriptedBackend([]), availability },
      1000,
    )
    const first = probe()
    expect(probe()).toBe(first)
    expect(availability).toHaveBeenCalledOnce()
    firstProbe.resolve({ available: false })
    await expect(first).resolves.toEqual({ available: false })
    await expect(probe()).resolves.toEqual({ available: true })
    expect(availability).toHaveBeenCalledTimes(2)
  })

  it.each(['option', 'environment'])(
    'recovers when the llama backend selected by %s starts out unavailable',
    async source => {
      let upstreamReady = false
      const upstream = createServer((_request, response) => {
        response.statusCode = upstreamReady ? 200 : 503
        response.end(
          JSON.stringify({ status: upstreamReady ? 'ok' : 'loading' }),
        )
      })
      await new Promise<void>(resolve =>
        upstream.listen(0, '127.0.0.1', resolve),
      )
      try {
        const address = upstream.address()
        if (address === null || typeof address === 'string') {
          throw new Error('Expected a local upstream port.')
        }
        handle = await startShimServer({
          ...(source === 'option'
            ? { backendName: 'llama-server' as const }
            : {}),
          env: {
            ...(source === 'environment'
              ? { AIAH_BACKEND: 'llama-server' }
              : {}),
            AIAH_LLAMA_URL: `http://127.0.0.1:${address.port}`,
          },
        })
        // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
        const unavailable = await fetch(`${handle.url}/ready`)
        expect(unavailable.status).toBe(503)
        expect(unavailable.headers.get('cache-control')).toBe('no-store')
        await unavailable.text()
        upstreamReady = true
        // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
        const recovered = await fetch(`${handle.url}/ready`)
        expect(recovered.status).toBe(200)
        await expect(recovered.json()).resolves.toEqual({ status: 'ready' })
      } finally {
        await new Promise<void>(resolve => upstream.close(() => resolve()))
      }
    },
  )

  it('completes Anthropic SSE writes after the response drains', async () => {
    const backend = createScriptedBackend(['x'.repeat(40_000)])
    const state = {
      factory: await backend.languageModel(),
      log: () => undefined,
      modelId: backend.name,
      readiness: async () => ({ available: true }),
    }
    const response = new EventEmitter() as EventEmitter & {
      destroyed: boolean
      headersSent: boolean
      writableEnded: boolean
      writeHead: (status: number, headers: object) => void
      write: (chunk: string) => boolean
      end: () => void
    }
    response.destroyed = false
    response.headersSent = false
    response.writableEnded = false
    response.writeHead = () => {
      response.headersSent = true
    }
    response.write = () => {
      setImmediate(() => response.emit('drain'))
      return false
    }
    response.end = () => {
      response.writableEnded = true
    }
    await handleMessages(
      state,
      JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      response as unknown as ServerResponse,
    )
    expect(response.writableEnded).toBe(true)
  })

  it('bounds readiness probes that do not settle', async () => {
    const backend: AiahBackend = {
      availability: async () => await new Promise<never>(() => undefined),
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({ prompt: async () => 'ok' }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend, readinessTimeoutMs: 10 })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const ready = await fetch(`${handle.url}/ready`)
    expect(ready.status).toBe(503)
    await expect(ready.json()).resolves.toMatchObject({ status: 'not_ready' })
  })

  it('cancels an Anthropic request while waiting for the first model output', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const destroy = vi.fn()
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            destroy,
            prompt: async (_messages, options) => {
              started.resolve(options?.abortSignal)
              return await new Promise<string>(() => undefined)
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    const controller = new AbortController()
    const pending = fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
      signal: controller.signal,
    })
    const backendSignal = await started.promise
    controller.abort()
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    await vi.waitFor(() => {
      expect(backendSignal?.aborted).toBe(true)
      expect(destroy).toHaveBeenCalledOnce()
    })
  })

  it('releases an uncooperative Anthropic stream after client disconnect', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const destroy = vi.fn()
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            destroy,
            prompt: async () => 'unused',
            async *promptStreaming(_messages, options) {
              started.resolve(options?.abortSignal)
              await new Promise<void>(() => undefined)
              yield 'late output'
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    const controller = new AbortController()
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
      signal: controller.signal,
    })
    const reading = response.text()
    const backendSignal = await started.promise
    controller.abort()
    await expect(reading).rejects.toMatchObject({ name: 'AbortError' })
    await vi.waitFor(() => {
      expect(backendSignal?.aborted).toBe(true)
      expect(destroy).toHaveBeenCalledOnce()
    })
  })

  it.each([
    { mode: 'without tools', tools: [] },
    { mode: 'with tools', tools: [{ name: 'get_time' }] },
  ])(
    'forwards Anthropic text before generation completes $mode',
    async ({ tools }) => {
      const release = Promise.withResolvers<void>()
      const backend: AiahBackend = {
        async availability() {
          return { available: true }
        },
        async languageModel() {
          return {
            availability: async () => 'available',
            create: async () => ({
              prompt: async () => 'unused',
              async *promptStreaming() {
                yield 'early text'
                await release.promise
                yield ' and final text'
              },
            }),
          }
        },
        name: 'simulator',
      }
      handle = await startShimServer({ backend })
      // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
      const response = await fetch(`${handle.url}/v1/messages`, {
        body: JSON.stringify({
          messages: [{ content: 'hi', role: 'user' }],
          model: 'm',
          stream: true,
          tools,
        }),
        headers: { 'content-type': 'application/json' },
        method: 'POST',
        signal: AbortSignal.timeout(5000),
      })
      expect(response.status).toBe(200)
      expect(response.headers.get('content-type')).toBe('text/event-stream')
      const reader = response.body!.getReader()
      const decoder = new TextDecoder()
      let received = ''
      while (!received.includes('early text')) {
        const result = await reader.read()
        expect(result.done).toBe(false)
        received += decoder.decode(result.value, { stream: true })
      }
      expect(received).toContain('event: content_block_delta')
      release.resolve()
      while (true) {
        const result = await reader.read()
        if (result.done) {
          break
        }
        received += decoder.decode(result.value, { stream: true })
      }
      expect(received).toContain('final text')
      expect(received).toContain('event: message_stop')
    },
  )

  it.each([
    {
      output: '{"tool_call":{"name":"unknown","input":{}}}',
      reason: 'end_turn',
    },
    {
      output: '{"tool_call":{"name":"get_time","input":{}}',
      reason: 'max_tokens',
    },
  ])(
    'returns a rejected tool candidate as text with $reason',
    async ({ output, reason }) => {
      const backend: AiahBackend = {
        ...createScriptedBackend([]),
        async languageModel() {
          return {
            availability: async () => 'available',
            create: async () => ({
              prompt: async () => 'unused',
              async *promptStreaming() {
                yield output
                if (reason === 'max_tokens') {
                  throw new LlamaCompletionError('length', '')
                }
              },
            }),
          }
        },
      }
      handle = await startShimServer({ backend })
      // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
      const response = await fetch(`${handle.url}/v1/messages`, {
        body: JSON.stringify({
          messages: [{ content: 'hi', role: 'user' }],
          model: 'm',
          stream: true,
          tools: [{ name: 'get_time' }],
        }),
        method: 'POST',
      })
      const events = parseSse(await response.text())
      expect(events.map(frame => frame.event)).toEqual([
        'message_start',
        'content_block_start',
        'content_block_delta',
        'content_block_stop',
        'message_delta',
        'message_stop',
      ])
      expect(events[1]!.data).toMatchObject({ content_block: { type: 'text' } })
      expect(events[2]!.data).toMatchObject({
        delta: { text: output, type: 'text_delta' },
      })
      expect(events[4]!.data).toMatchObject({ delta: { stop_reason: reason } })
    },
  )

  it('stops Anthropic text generation at a stop sequence', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            prompt: async () => 'unused',
            async *promptStreaming() {
              yield 'visible<END>hidden'
              yield ' later'
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stop_sequences: ['<END>'],
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    const events = await response.text()
    expect(events).toContain('visible')
    expect(events).not.toContain('hidden')
    expect(events).toContain('"stop_reason":"stop_sequence"')
    expect(events).toContain('event: message_stop')
  })

  it('emits an Anthropic stream error when generation fails after text starts', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            prompt: async () => 'unused',
            async *promptStreaming() {
              yield 'partial'
              throw new Error('engine failed mid-stream')
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    const events = await response.text()
    expect(events).toContain('partial')
    expect(events).toContain('event: error')
    expect(events).toContain('engine failed mid-stream')
    expect(events).not.toContain('event: message_stop')
  })

  it('finishes a token-limited Anthropic text stream with max_tokens', async () => {
    const backend: AiahBackend = {
      ...createScriptedBackend([]),
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            prompt: async () => 'unused',
            async *promptStreaming() {
              yield 'partial '
              throw new LlamaCompletionError('length', 'tail')
            },
          }),
        }
      },
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'answer', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    const events = await response.text()
    expect(events).toContain('"text":"partial "')
    expect(events).toContain('"text":"tail"')
    expect(events).toContain('"stop_reason":"max_tokens"')
    expect(events).toContain('event: message_stop')
    expect(events).not.toContain('event: error')
  })

  it('uses the prompt fallback for Anthropic streaming when a backend has no stream API', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            prompt: async () => 'complete fallback reply',
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    const events = await response.text()
    expect(events).toContain('complete fallback reply')
    expect(events).toContain('event: message_stop')
  })

  it('stops waiting for a non-streaming prompt when an Anthropic stream disconnects', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const destroy = vi.fn()
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            destroy,
            prompt: async (_messages, options) => {
              started.resolve(options?.abortSignal)
              return await new Promise<string>(() => undefined)
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    const controller = new AbortController()
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
      signal: controller.signal,
    })
    const reading = response.text()
    const backendSignal = await started.promise
    controller.abort()
    await expect(reading).rejects.toMatchObject({ name: 'AbortError' })
    await vi.waitFor(() => {
      expect(backendSignal?.aborted).toBe(true)
      expect(destroy).toHaveBeenCalledOnce()
    })
  })

  it('flushes a withheld stop-sequence prefix after fallback completion', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({ prompt: async () => 'answer<EN' }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stop_sequences: ['<END>'],
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    const events = await response.text()
    expect(events).toContain('answer')
    expect(events).toContain('<EN')
    expect(events).toContain('event: message_stop')
  })

  it('returns a regular API error if Anthropic stream session creation fails', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => {
            throw new Error('session could not start')
          },
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(response.status).toBe(500)
    await expect(response.json()).resolves.toMatchObject({
      error: { message: 'session could not start', type: 'api_error' },
    })
  })

  it('stops waiting for a non-streaming backend when an Anthropic client disconnects', async () => {
    const started = Promise.withResolvers<AbortSignal | undefined>()
    const destroy = vi.fn()
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            destroy,
            prompt: async (_messages, options) => {
              started.resolve(options?.abortSignal)
              return await new Promise<string>(() => undefined)
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    const controller = new AbortController()
    const pending = fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
      signal: controller.signal,
    })
    const backendSignal = await started.promise
    controller.abort()
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    await vi.waitFor(() => {
      expect(backendSignal?.aborted).toBe(true)
      expect(destroy).toHaveBeenCalledOnce()
    })
  })

  it('drains large Anthropic SSE writes under backpressure', async () => {
    const largeReply = 'x'.repeat(40_000)
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            prompt: async () => 'unused',
            async *promptStreaming() {
              yield largeReply
            },
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
        stream: true,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    const events = await response.text()
    expect(events).toContain(largeReply)
    expect(events).toContain('event: message_stop')
  })

  it('404s a non-POST route that is not /health', async () => {
    handle = await startShimServer({ backend: createScriptedBackend([]) })
    // Exercising the shim's bare HTTP route table; the assertion is on the
    // raw Response status.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`)
    expect(response.status).toBe(404)
  })

  it('reports a 500 api_error when the backend prompt throws', async () => {
    const backend: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return {
          availability: async () => 'available',
          create: async () => ({
            prompt: async () => {
              throw new Error('engine unresponsive')
            },
            promptStreaming: () =>
              (async function* generate(): AsyncGenerator<string> {})(),
          }),
        }
      },
      name: 'simulator',
    }
    handle = await startShimServer({ backend })
    // Exercising the shim's raw error path; the assertion is on the bare
    // error Response shape.
    // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- raw HTTP
    const response = await fetch(`${handle.url}/v1/messages`, {
      body: JSON.stringify({
        messages: [{ content: 'hi', role: 'user' }],
        model: 'm',
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    })
    expect(response.status).toBe(500)
    const body = (await response.json()) as { error: { type: string } }
    expect(body.error.type).toBe('api_error')
  })

  it('closes the backend when the handle closes', async () => {
    let closed = false
    const backend = {
      ...createScriptedBackend([]),
      async close(): Promise<void> {
        closed = true
      },
    }
    const local = await startShimServer({ backend })
    await local.close()
    expect(closed).toBe(true)
  })
})

describe('parseMessagesRequest', () => {
  it.each([
    [
      'system shape',
      { system: {}, messages: [{ role: 'user', content: 'x' }] },
    ],
    ['role', { messages: [{ role: 'tool', content: 'x' }] }],
    ['content', { messages: [{ role: 'user', content: 3 }] }],
    ['tools array', { messages: [{ role: 'user', content: 'x' }], tools: {} }],
    [
      'tool entry',
      { messages: [{ role: 'user', content: 'x' }], tools: [null] },
    ],
    ['stream flag', { messages: [{ role: 'user', content: 'x' }], stream: 1 }],
    [
      'text block',
      { messages: [{ role: 'user', content: [{ type: 'text', text: 2 }] }] },
    ],
    [
      'tool use block',
      {
        messages: [
          {
            role: 'user',
            content: [{ type: 'tool_use', id: 'i', name: 'n', input: [] }],
          },
        ],
      },
    ],
    [
      'tool result block',
      {
        messages: [
          {
            role: 'user',
            content: [{ type: 'tool_result', tool_use_id: 'i', content: {} }],
          },
        ],
      },
    ],
  ])('rejects malformed Anthropic %s', (_label, value) => {
    expect(() =>
      parseMessagesRequest(JSON.stringify({ model: 'm', ...value })),
    ).toThrow()
  })

  it('rejects deeply nested tool result blocks before inference', () => {
    let nested: unknown = [{ type: 'text', text: 'x' }]
    for (let index = 0; index < 10; index += 1) {
      nested = [{ type: 'tool_result', tool_use_id: 'id', content: nested }]
    }
    expect(() =>
      parseMessagesRequest(
        JSON.stringify({
          model: 'm',
          messages: [{ role: 'user', content: nested }],
        }),
      ),
    ).toThrow()
  })

  it('rejects malformed nested Anthropic messages before inference', () => {
    expect(() =>
      parseMessagesRequest('{"model":"m","messages":[null]}'),
    ).toThrow(/messages item/)
    expect(() =>
      parseMessagesRequest(
        '{"model":"m","messages":[{"role":"user","content":{}}]}',
      ),
    ).toThrow(/messages content/)
  })
  it('rejects a non-JSON body', () => {
    expect(() => parseMessagesRequest('not json')).toThrow(/not valid JSON/)
  })

  it('rejects malformed supported blocks and preserves ignored typed extensions', () => {
    expect(() =>
      parseMessagesRequest(
        '{"model":"m","messages":[{"role":"user","content":[{"type":"text"}]}]}',
      ),
    ).toThrow(/block/)
    expect(() =>
      parseMessagesRequest(
        '{"model":"m","messages":[{"role":"user","content":[null]}]}',
      ),
    ).toThrow(/content block/)
    expect(
      parseMessagesRequest(
        '{"model":"m","messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"hidden"}]}]}',
      ).messages,
    ).toHaveLength(1)
  })

  it('rejects an empty or missing messages array', () => {
    expect(() => parseMessagesRequest('{"model":"m","messages":[]}')).toThrow(
      /non-empty array/,
    )
    expect(() => parseMessagesRequest('{"model":"m"}')).toThrow(
      /non-empty array/,
    )
  })

  it('rejects a missing or empty model', () => {
    expect(() =>
      parseMessagesRequest('{"messages":[{"role":"user","content":"x"}]}'),
    ).toThrow(/model must be/)
    expect(() =>
      parseMessagesRequest(
        '{"model":"","messages":[{"role":"user","content":"x"}]}',
      ),
    ).toThrow(/model must be/)
  })

  it('accepts a well-formed request', () => {
    const parsed = parseMessagesRequest(
      '{"model":"m","messages":[{"role":"user","content":"hi"}]}',
    )
    expect(parsed.model).toBe('m')
  })
})

describe('parseChatCompletionsRequest nested validation', () => {
  it.each([
    ['part type', { role: 'user', content: [{ type: 1 }] }],
    ['text part', { role: 'user', content: [{ type: 'text' }] }],
    [
      'image part',
      { role: 'user', content: [{ type: 'image_url', image_url: [] }] },
    ],
    [
      'audio part',
      {
        role: 'user',
        content: [{ type: 'input_audio', input_audio: { data: 3 } }],
      },
    ],
    ['tool_calls array', { role: 'assistant', content: null, tool_calls: {} }],
    ['tool call', { role: 'assistant', content: null, tool_calls: [null] }],
    ['tool_call_id', { role: 'tool', content: 'x', tool_call_id: 2 }],
  ])('rejects malformed OpenAI %s', (_label, message) => {
    expect(() =>
      parseChatCompletionsRequest(JSON.stringify({ messages: [message] }), 'm'),
    ).toThrow()
  })

  it.each([
    ['tools array', { messages: [{ role: 'user', content: 'x' }], tools: {} }],
    [
      'tool entry',
      { messages: [{ role: 'user', content: 'x' }], tools: [null] },
    ],
    [
      'stream flag',
      { messages: [{ role: 'user', content: 'x' }], stream: 'true' },
    ],
    [
      'parallel flag',
      { messages: [{ role: 'user', content: 'x' }], parallel_tool_calls: 1 },
    ],
    [
      'tool choice',
      { messages: [{ role: 'user', content: 'x' }], tool_choice: [] },
    ],
  ])('rejects malformed OpenAI option %s', (_label, value) => {
    expect(() =>
      parseChatCompletionsRequest(JSON.stringify(value), 'm'),
    ).toThrow()
  })

  it('rejects malformed nested OpenAI messages and tool declarations', () => {
    expect(() =>
      parseChatCompletionsRequest('{"messages":[null]}', 'm'),
    ).toThrow(/messages item/)
    expect(() =>
      parseChatCompletionsRequest(
        '{"messages":[{"role":"user","content":{}}]}',
        'm',
      ),
    ).toThrow(/messages content/)
    expect(() =>
      parseChatCompletionsRequest(
        '{"messages":[{"role":["user"],"content":"x"}]}',
        'm',
      ),
    ).toThrow(/messages role/)
    expect(() =>
      parseChatCompletionsRequest(
        '{"messages":[{"role":"user","content":[null]}]}',
        'm',
      ),
    ).toThrow(/content part/)
    expect(
      parseChatCompletionsRequest(
        '{"messages":[{"role":"assistant","content":[{"type":"refusal","refusal":"no"}]}]}',
        'm',
      ).messages,
    ).toHaveLength(1)
    expect(() =>
      parseChatCompletionsRequest(
        '{"messages":[{"role":"assistant","content":null,"tool_calls":[{}]}]}',
        'm',
      ),
    ).toThrow(/messages tool_call/)
    expect(() =>
      parseChatCompletionsRequest(
        '{"messages":[{"role":"user","content":"x"}],"tools":[{}]}',
        'm',
      ),
    ).toThrow(/tools item/)
    expect(() =>
      parseChatCompletionsRequest(
        '{"messages":[{"role":"user","content":"x"}],"stream_options":[]} ',
        'm',
      ),
    ).toThrow(/stream_options/)
  })
})

describe('readBody', () => {
  it('concatenates Buffer and string request chunks into a string', async () => {
    const request = Readable.from([Buffer.from('{"a":'), '1}'])
    const incoming = Object.assign(request, {
      headers: {},
    }) as unknown as IncomingMessage
    expect(await readBody(incoming)).toBe('{"a":1}')
  })

  it('rejects a body that exceeds the size limit without destroying the stream', async () => {
    const oversized = Buffer.alloc(33 * 1024 * 1024)
    const request = Readable.from([oversized, Buffer.from('trailing')])
    const incoming = Object.assign(request, {
      headers: {},
    }) as unknown as IncomingMessage
    await expect(readBody(incoming)).rejects.toBeInstanceOf(ShimRequestError)
    expect(request.destroyed).toBe(false)
    request.destroy()
  })

  it('propagates stream errors from the request', async () => {
    const request = new Readable({
      read() {
        this.destroy(new Error('stream boom'))
      },
    })
    const incoming = Object.assign(request, {
      headers: {},
    }) as unknown as IncomingMessage
    await expect(readBody(incoming)).rejects.toThrow('stream boom')
  })

  it('guards missing pause and removeListener on oversized streams and ignores trailing chunks', async () => {
    const emitter = new EventEmitter()
    const request = {
      headers: {},
      on: emitter.on.bind(emitter),
    } as unknown as IncomingMessage
    const promise = readBody(request)
    const oversized = Buffer.alloc(33 * 1024 * 1024)
    emitter.emit('data', oversized)
    emitter.emit('data', Buffer.from('trailing'))
    emitter.emit('end')
    await expect(promise).rejects.toBeInstanceOf(ShimRequestError)
  })
})

describe('listenShimServer', () => {
  it('resolves when removeListener is absent and ignores late errors', async () => {
    const emitter = new EventEmitter()
    let listenCallback: (() => void) | undefined
    const server = {
      listen: (_port: number, _host: string, cb?: () => void) => {
        listenCallback = cb
        return server
      },
      on: emitter.on.bind(emitter),
    } as unknown as Parameters<typeof listenShimServer>[0]
    const listening = listenShimServer(server, 0, '127.0.0.1')
    listenCallback?.()
    await expect(listening).resolves.toBeUndefined()
    // Late error after settling must be ignored without unhandled throws.
    emitter.emit('error', { code: 'EPIPE', message: 'late error' })
  })

  it('rejects with plain error objects when removeListener is absent and ignores late listen callbacks', async () => {
    const emitter = new EventEmitter()
    let listenCallback: (() => void) | undefined
    const server = {
      listen: (_port: number, _host: string, cb?: () => void) => {
        listenCallback = cb
        return server
      },
      on: emitter.on.bind(emitter),
    } as unknown as Parameters<typeof listenShimServer>[0]
    const plainError = { code: 'EADDRINUSE', message: 'Address already in use' }
    const listening = listenShimServer(server, 8080, '127.0.0.1')
    emitter.emit('error', plainError)
    listenCallback?.()
    await expect(listening).rejects.toBe(plainError)
  })

  it('detaches the error listener via removeListener when present', async () => {
    const emitter = new EventEmitter()
    const removeSpy = vi.spyOn(emitter, 'removeListener')
    const server = {
      listen: (_port: number, _host: string, cb?: () => void) => {
        cb?.()
        return server
      },
      on: emitter.on.bind(emitter),
      removeListener: emitter.removeListener.bind(emitter),
    } as unknown as Parameters<typeof listenShimServer>[0]
    await expect(
      listenShimServer(server, 0, '127.0.0.1'),
    ).resolves.toBeUndefined()
    expect(removeSpy).toHaveBeenCalledTimes(1)
    expect(emitter.listenerCount('error')).toBe(0)
  })

  it('detaches the error listener and settles when listen throws synchronously', async () => {
    const emitter = new EventEmitter()
    const removeSpy = vi.spyOn(emitter, 'removeListener')
    const syncError = new RangeError('bad port')
    const server = {
      listen: () => {
        throw syncError
      },
      on: emitter.on.bind(emitter),
      removeListener: emitter.removeListener.bind(emitter),
    } as unknown as Parameters<typeof listenShimServer>[0]
    await expect(listenShimServer(server, -1, '127.0.0.1')).rejects.toBe(
      syncError,
    )
    expect(removeSpy).toHaveBeenCalledTimes(1)
    expect(emitter.listenerCount('error')).toBe(0)
  })
})
