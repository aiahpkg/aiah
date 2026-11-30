import { afterEach, expect, it, vi } from 'vitest'

import {
  countPromptTokens,
  type ReviewMessage,
} from '../../../scripts/pullfrog/review/tokenizer.mts'

const messages: ReviewMessage[] = [
  { role: 'system', content: 'Follow the review instructions.' },
  { role: 'user', content: 'Use the café example.' },
]
const base = 'http://127.0.0.1:8402/v1'

afterEach(() => vi.unstubAllGlobals())

it('counts the formatted review prompt with the native server', async () => {
  const request = vi.fn(async (_url: URL, _options: RequestInit) =>
    Response.json({ input_tokens: 37, object: 'response.input_tokens' }),
  )
  vi.stubGlobal('fetch', request)
  await expect(countPromptTokens(base, messages)).resolves.toBe(37)
  expect(request).toHaveBeenCalledOnce()
  const [url, options] = request.mock.calls[0]!
  expect(url.href).toBe(base + '/chat/completions/input_tokens')
  expect(options).toMatchObject({ method: 'POST', redirect: 'error' })
  expect(JSON.parse(String(options.body))).toEqual({
    messages,
    response_format: { type: 'json_object' },
  })
})

it('sends the selected response schema when counting a focused review prompt', async () => {
  const responseFormat = {
    type: 'json_schema',
    json_schema: { name: 'review', strict: true, schema: { type: 'object' } },
  }
  const request = vi.fn(async () =>
    Response.json({ input_tokens: 52, object: 'response.input_tokens' }),
  )
  vi.stubGlobal('fetch', request)
  await expect(
    countPromptTokens(base, messages, undefined, responseFormat),
  ).resolves.toBe(52)
  expect(JSON.parse(String(request.mock.calls[0]![1].body))).toEqual({
    messages,
    response_format: responseFormat,
  })
})

it.each([
  'http://example.com/v1',
  'https://127.0.0.1/v1',
  'http://user:password@127.0.0.1/v1',
  'http://127.0.0.1/v1?other=1',
  'http://127.0.0.1/v1#fragment',
  'http://127.0.0.1/model/v1',
])('rejects an unsupported review endpoint %s', async endpoint => {
  const request = vi.fn()
  vi.stubGlobal('fetch', request)
  await expect(countPromptTokens(endpoint, messages)).rejects.toThrow(
    'loopback HTTP /v1',
  )
  expect(request).not.toHaveBeenCalled()
})

it.each([
  null,
  {},
  { input_tokens: '37' },
  { input_tokens: -1 },
  { input_tokens: 1.5 },
  { input_tokens: 37, error: { message: 'tokenization failed' } },
])('rejects an invalid token count response', async payload => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json(payload)),
  )
  await expect(countPromptTokens(base, messages)).rejects.toThrow(
    'invalid input token count',
  )
})

it('reports a tokenizer HTTP failure', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(null, { status: 503 })),
  )
  await expect(countPromptTokens(base, messages)).rejects.toThrow('HTTP 503')
})

it('cancels a tokenizer response stuck after headers when the review deadline expires', async () => {
  const started = Promise.withResolvers<void>()
  const cancel = vi.fn()
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(
          new ReadableStream({
            pull() {
              started.resolve()
              return new Promise<void>(() => undefined)
            },
            cancel,
          }),
        ),
    ),
  )
  const controller = new AbortController()
  const pending = expect(
    countPromptTokens(base, messages, controller.signal),
  ).rejects.toThrow('review deadline')
  await started.promise
  controller.abort(new Error('review deadline'))
  await pending
  expect(cancel).toHaveBeenCalledOnce()
})
