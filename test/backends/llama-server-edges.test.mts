import { afterEach, expect, test, vi } from 'vitest'

import {
  assertLoopbackUrl,
  createLlamaServerBackend,
  postChat,
  readErrorDetail,
  streamChat,
} from '../../src/backends/llama-server.mts'

const config = {
  healthTimeoutMs: 1000,
  model: undefined,
  requestTimeoutMs: 1000,
  url: 'http://127.0.0.1:8080',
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

test('streaming rejects an HTTP success without a response body', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(new Response(undefined, { status: 204 })),
  )
  await expect(streamChat(config, {}, []).next()).rejects.toBeInstanceOf(Error)
})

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
