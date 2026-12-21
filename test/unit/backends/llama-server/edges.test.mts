import { afterEach, expect, test, vi } from 'vitest'

import {
  assertLlamaFinishReason,
  assertLoopbackUrl,
  buildRequestBody,
  createLlamaServerBackend,
  createLlamaSession,
  LlamaCompletionError,
  normalizeUrl,
  parseSseLine,
  postChat,
  readErrorDetail,
  readLlamaChoice,
  readLlamaContent,
  streamChat,
} from '../../../../src/backends/llama-server.mts'

const config = {
  healthTimeoutMs: 1000,
  model: undefined,
  requestTimeoutMs: 1000,
  url: 'http://127.0.0.1:8080',
}

const textChoice = {
  delta: { content: 'partial answer' },
  finish_reason: 'stop',
  message: { content: 'answer' },
}

afterEach(() => {
  vi.unstubAllGlobals()
})

test.each([
  'file:///tmp/model',
  'http://example-user@localhost:8080',
  'http://:example-password@localhost:8080',
])('rejects a nonlocal transport contract: %s', url => {
  expect(() => assertLoopbackUrl(url)).toThrow()
})

test('an unavailable error body yields no fabricated server detail', async () => {
  const response = new Response(
    new ReadableStream({
      start(controller) {
        controller.error(new Error('fixture body failed'))
      },
    }),
  )
  expect(await readErrorDetail(response)).toBe('')
  expect(await readErrorDetail(new Response('  '))).toBe('')
  expect(await readErrorDetail(new Response())).toBe('')
})

test('reports the upstream status and any received detail when the error body stalls', async () => {
  const cancel = vi.fn()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('model is loading'))
    },
    cancel,
  })
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(new Response(body, { status: 503 })),
  )
  await expect(postChat(config, '{}')).rejects.toThrow(
    'HTTP 503 — model is loading',
  )
  expect(cancel).toHaveBeenCalledOnce()
})

test.each([
  { upstream: 429, status: 429, retry: '10', expected: '10' },
  {
    upstream: 529,
    status: 503,
    retry: 'Wed, 21 Oct 2015 07:28:00 GMT',
    expected: 'Wed, 21 Oct 2015 07:28:00 GMT',
  },
  { upstream: 504, status: 504, retry: 'Invalid Date', expected: undefined },
  {
    upstream: 503,
    status: 503,
    retry: 'Sun Nov  6 08:49:37 1994',
    expected: 'Sun, 06 Nov 1994 08:49:37 GMT',
  },
  { upstream: 400, status: 502, retry: 'bad retry', expected: undefined },
])(
  'classifies HTTP $upstream before returning a llama error',
  async ({ upstream, status, retry, expected }) => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response('failed', {
          headers: { 'retry-after': retry },
          status: upstream,
        }),
      ),
    )
    await expect(postChat(config, '{}')).rejects.toMatchObject({
      name: 'LlamaRequestError',
      retryAfter: expected,
      status,
    })
  },
)

test.each([
  {
    cause: new Error('connection refused', { cause: { code: 'ECONNREFUSED' } }),
    status: 503,
  },
  { cause: new DOMException('timed out', 'TimeoutError'), status: 504 },
  { cause: new Error('connection reset'), status: 502 },
])('maps a failed fetch to $status', async ({ cause, status }) => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(cause))
  await expect(postChat(config, '{}')).rejects.toMatchObject({ cause, status })
})

test('reads only a bounded prefix of an oversized error body', async () => {
  const cancel = vi.fn()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('🐸'.repeat(800)))
    },
    cancel,
  })
  expect(await readErrorDetail(new Response(body))).toBe(
    ' — ' + '🐸'.repeat(150),
  )
  expect(cancel).toHaveBeenCalledOnce()
})

test.each([
  { body: '{"status":"ok"}', status: 200, ready: true },
  { body: 'ready', status: 200, ready: true },
  { body: '', status: 200, ready: true },
  { body: null, status: 204, ready: true },
  { body: '<html>running</html>', status: 200, ready: false },
  { body: '{"status":"loading"}', status: 200, ready: false },
  { body: '{"status":"ok","error":"restarting"}', status: 200, ready: false },
])(
  'checks the health payload with HTTP $status and body $body',
  async ({ body, status, ready }) => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(body, { status })),
    )
    const result = await createLlamaServerBackend(config).availability()
    expect(result.available).toBe(ready)
  },
)

test.each([200, 503])(
  'cancels an unfinished HTTP %s health body',
  async status => {
    const cancel = vi.fn()
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          new Response(new ReadableStream({ cancel }), { status }),
        ),
    )
    const result = await createLlamaServerBackend({
      ...config,
      healthTimeoutMs: 25,
    }).availability()
    expect(result.available).toBe(false)
    expect(result.reason).toContain(status === 503 ? 'HTTP 503' : 'timeout')
    expect(cancel).toHaveBeenCalledOnce()
  },
)

test('cancels a health response that arrives after the probe deadline', async () => {
  const late = Promise.withResolvers<Response>()
  const cancel = vi.fn()
  vi.stubGlobal('fetch', vi.fn().mockReturnValue(late.promise))
  const backend = createLlamaServerBackend({ ...config, healthTimeoutMs: 25 })
  await expect(backend.availability()).resolves.toMatchObject({
    available: false,
    reason: expect.stringContaining('timed out after 25ms'),
  })
  late.resolve(new Response(new ReadableStream({ cancel })))
  await vi.waitFor(() => expect(cancel).toHaveBeenCalledOnce())
})

test('streaming rejects an HTTP success without a response body', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(new Response(undefined, { status: 204 })),
  )
  await expect(streamChat(config, {}, []).next()).rejects.toBeInstanceOf(Error)
})

test.each([
  {
    payload: { error: { message: 'model failed' }, choices: [textChoice] },
    error: 'model failed',
  },
  {
    payload: { choices: [textChoice, textChoice] },
    error: 'invalid choices array',
  },
  { payload: { choices: [null] }, error: 'invalid choice' },
  {
    payload: { choices: [{ ...textChoice, index: 1 }] },
    error: 'nonzero choice index',
  },
  {
    payload: { choices: [{ ...textChoice, finish_reason: 2 }] },
    error: 'malformed finish_reason',
  },
  {
    payload: { choices: [{ ...textChoice, delta: 2, message: 2 }] },
    error: 'malformed message or delta',
  },
  {
    payload: {
      choices: [
        { ...textChoice, delta: { content: 2 }, message: { content: 2 } },
      ],
    },
    error: 'malformed content',
  },
])(
  'rejects $error in both llama response modes',
  async ({ payload, error }) => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(Response.json(payload))
        .mockResolvedValueOnce(
          new Response(`data: ${JSON.stringify(payload)}\n\ndata: [DONE]\n\n`),
        ),
    )
    const backend = createLlamaServerBackend(config)
    const session = await (await backend.languageModel()).create()
    await expect(session.prompt([])).rejects.toThrow(error)
    await expect(streamChat(config, {}, []).next()).rejects.toThrow(error)
  },
)

test.each([
  { kind: 'stalled', oversized: false, error: 'timeout' },
  {
    kind: 'oversized',
    oversized: true,
    error: 'exceeded the response size limit',
  },
])(
  'cancels a $kind body in both llama response modes',
  async ({ oversized, error }) => {
    const cancel = vi.fn()
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(
            new ReadableStream<Uint8Array>({
              start(controller) {
                controller.enqueue(
                  oversized
                    ? new Uint8Array(32 * 1024 * 1024 + 1)
                    : new Uint8Array([0x7b]),
                )
              },
              cancel,
            }),
          ),
      ),
    )
    const bounded = { ...config, requestTimeoutMs: 50 }
    const session = await (
      await createLlamaServerBackend(bounded).languageModel()
    ).create()
    await expect(session.prompt([])).rejects.toThrow(error)
    await expect(streamChat(bounded, {}, []).next()).rejects.toThrow(error)
    expect(cancel).toHaveBeenCalledTimes(2)
  },
)

test.each(['data: [DONE]', 'data: {"choices":[{"finish_reason":"stop"}]}'])(
  'streaming accepts a terminal tail without a text delta: %s',
  tail => {
    return (async () => {
      const response = new Response(tail)
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response))
      const chunks = []
      for await (const chunk of streamChat(config, {}, [])) {
        chunks.push(chunk)
      }
      expect(chunks).toEqual([])
      expect(response.body?.locked).toBe(false)
    })()
  },
)

test.each(['', 'data: {"choices":[]}'])(
  'streaming rejects EOF without a terminal marker: %s',
  async tail => {
    const response = new Response(tail)
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response))
    await expect(streamChat(config, {}, []).next()).rejects.toThrow(
      'ended before a finish_reason or [DONE] marker',
    )
    expect(response.body?.locked).toBe(false)
  },
)

test('the selected llama factory advertises available sessions', async () => {
  const backend = createLlamaServerBackend({ env: {}, url: config.url })
  const factory = await backend.languageModel()
  expect(await factory.availability?.()).toBe('available')
})

test('ignores malformed SSE x_aiah_proof and tolerates body/reader cancel rejections', async () => {
  const onProof = vi.fn()
  const stream = new ReadableStream<Uint8Array>({
    cancel() {
      return Promise.reject(new Error('reader cancel failure'))
    },
    start(controller) {
      controller.enqueue(
        new TextEncoder().encode(
          'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"x_aiah_proof":"not-a-valid-proof"}\n\ndata: [DONE]\n\n',
        ),
      )
      controller.close()
    },
  })
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(stream)))
  const chunks: string[] = []
  for await (const chunk of streamChat(config, {}, [], { onProof })) {
    chunks.push(chunk)
  }
  expect(chunks).toEqual(['hi'])
  expect(onProof).not.toHaveBeenCalled()

  // Non-ok health check tolerates response.body.cancel() rejection.
  const nonOkCancel = vi.fn(() => Promise.reject(new Error('cancel failed')))
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue({
      body: { cancel: nonOkCancel },
      ok: false,
      status: 503,
    }),
  )
  const backend = createLlamaServerBackend({
    env: {},
    healthTimeoutMs: 50,
    url: config.url,
  })
  const nonOkAvailability = await backend.availability()
  expect(nonOkAvailability.available).toBe(false)
  expect(nonOkCancel).toHaveBeenCalledTimes(1)

  // Timed-out health check tolerates late response.body.cancel() rejection.
  let resolveLate!: (value: unknown) => void
  const lateCancel = vi.fn(() =>
    Promise.reject(new Error('late cancel failed')),
  )
  vi.stubGlobal(
    'fetch',
    vi.fn(
      () =>
        new Promise(resolve => {
          resolveLate = resolve
        }),
    ),
  )
  const slowAvailability = await backend.availability()
  expect(slowAvailability.available).toBe(false)
  resolveLate({ body: { cancel: lateCancel }, ok: true, status: 200 })
  await new Promise(resolve => setTimeout(resolve, 10))
  expect(lateCancel).toHaveBeenCalledTimes(1)
})

test('covers llama-server helpers, error classes, native passthrough, and stream tail/cancel edges', async () => {
  expect(() => assertLoopbackUrl('not a valid url')).toThrow(
    'is not a valid URL',
  )
  expect(normalizeUrl('http://127.0.0.1:8080/')).toBe('http://127.0.0.1:8080')
  expect(normalizeUrl('http://127.0.0.1:8080')).toBe('http://127.0.0.1:8080')

  const defaultErr = new LlamaCompletionError('length')
  expect(defaultErr.finishReason).toBe('length')
  expect(defaultErr.partialContent).toBe('')

  const bodyWithInitial = JSON.parse(
    buildRequestBody(
      { ...config, model: 'gemma-4' },
      { initialPrompts: [{ content: 'init', role: 'system' }] },
      [{ content: 'hi', role: 'user' }],
      { stream: false },
    ),
  ) as { messages: Array<{ content: string; role: string }>; model?: string }
  expect(bodyWithInitial.model).toBe('gemma-4')
  expect(bodyWithInitial.messages[0]).toEqual({
    content: 'init',
    role: 'system',
  })

  const bodyWithSystem = JSON.parse(
    buildRequestBody(
      config,
      { systemPrompt: 'sys' },
      [{ content: 'hi', role: 'user' }],
      { stream: false },
    ),
  ) as { messages: Array<{ content: string; role: string }> }
  expect(bodyWithSystem.messages[0]).toEqual({
    content: 'sys',
    role: 'system',
  })

  const bodyWithExistingSystem = JSON.parse(
    buildRequestBody(
      config,
      { systemPrompt: 'ignored' },
      [
        { content: 'existing', role: 'system' },
        { content: 'hi', role: 'user' },
      ],
      { stream: false },
    ),
  ) as { messages: Array<{ content: string; role: string }> }
  expect(bodyWithExistingSystem.messages[0]).toEqual({
    content: 'existing',
    role: 'system',
  })

  expect(parseSseLine(': keep-alive')).toBeUndefined()
  expect(() => parseSseLine('data: {bad')).toThrow('malformed SSE JSON')
  expect(() => readLlamaChoice(null, 'stream')).toThrow('invalid SSE payload')
  expect(readLlamaContent({ content: null })).toBeUndefined()
  expect(() => assertLlamaFinishReason(42)).toThrow('malformed finish_reason')
  expect(() => assertLlamaFinishReason('length')).toThrow(LlamaCompletionError)
  expect(() => assertLlamaFinishReason('length', 'partial')).toThrow(
    LlamaCompletionError,
  )

  // nativeChatCompletion passthrough
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(new Response('{"ok":true}', { status: 200 })),
  )
  const backend = createLlamaServerBackend({ env: {}, url: config.url })
  const nativeRes = await backend.nativeChatCompletion!('{"messages":[]}')
  expect(await nativeRes.text()).toBe('{"ok":true}')

  // Non-string content in completion response
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          choices: [{ finish_reason: 'stop', message: { content: null } }],
        }),
        { headers: { 'content-type': 'application/json' }, status: 200 },
      ),
    ),
  )
  const session = createLlamaSession(config, {})
  await expect(
    session.prompt([{ content: 'hello', role: 'user' }]),
  ).rejects.toThrow('returned no choices[0].message.content')

  // Stream with trailing delta in final tail (no trailing blank line)
  const tailStream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(
        new TextEncoder().encode(
          'data: {"choices":[{"delta":{"content":"tail-only"},"finish_reason":"stop"}]}',
        ),
      )
      controller.close()
    },
  })
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(tailStream)))
  const tailChunks: string[] = []
  for await (const chunk of streamChat(config, {}, [])) {
    tailChunks.push(chunk)
  }
  expect(tailChunks).toEqual(['tail-only'])

  // Unclosed stream whose reader.cancel() rejects on early return
  const unclosedCancel = vi.fn(() =>
    Promise.reject(new Error('unclosed cancel failure')),
  )
  const unclosedStream = new ReadableStream<Uint8Array>({
    cancel: unclosedCancel,
    start(controller) {
      controller.enqueue(
        new TextEncoder().encode(
          'data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}\n\n',
        ),
      )
    },
  })
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(new Response(unclosedStream)),
  )
  const unclosedChunks: string[] = []
  for await (const chunk of streamChat(config, {}, [])) {
    unclosedChunks.push(chunk)
  }
  expect(unclosedChunks).toEqual(['done'])
  expect(unclosedCancel).toHaveBeenCalledTimes(1)
})
