import { readJsonResponse } from '../../../src/json/response.mts'

const REQUEST_MS = 120_000
const MAX_TOKENIZER_RESPONSE_BYTES = 16 * 1024

export interface ReviewMessage {
  role: 'system' | 'user'
  content: string
}

export type ReviewResponseFormat = object

export function reviewEndpoint(base: string, path: string): URL {
  const url = new URL(base)
  if (
    url.protocol !== 'http:' ||
    !['127.0.0.1', '[::1]'].includes(url.hostname) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !/^\/v1\/?$/.test(url.pathname)
  ) {
    throw new Error('Set AIAH_REVIEW_BASE_URL to a loopback HTTP /v1 endpoint.')
  }
  url.pathname = path
  return url
}

export async function countPromptTokens(
  base: string,
  messages: ReviewMessage[],
  signal?: AbortSignal,
  responseFormat: ReviewResponseFormat = { type: 'json_object' },
): Promise<number> {
  const endpoint = reviewEndpoint(base, '/v1/chat/completions/input_tokens')
  const requestSignal = AbortSignal.any([
    ...(signal ? [signal] : []),
    AbortSignal.timeout(REQUEST_MS),
  ])
  // The native server applies the chat template and counts special tokens
  // with the same settings it uses to generate a completion.
  const response = await fetch(endpoint, {
    method: 'POST',
    redirect: 'error',
    signal: requestSignal,
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      messages,
      response_format: responseFormat,
    }),
  })
  if (!response.ok) {
    void response.body?.cancel().catch(() => undefined)
    throw new Error('Local tokenizer returned HTTP ' + response.status)
  }
  const result = (await readJsonResponse(response, requestSignal, {
    bytes: MAX_TOKENIZER_RESPONSE_BYTES,
    source: 'Local tokenizer',
  })) as {
    error?: unknown
    input_tokens?: unknown
  } | null
  const count = result?.input_tokens
  if (
    result?.error != null ||
    typeof count !== 'number' ||
    !Number.isSafeInteger(count) ||
    count <= 0
  ) {
    throw new Error('Local tokenizer returned an invalid input token count.')
  }
  return count
}
