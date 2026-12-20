/**
 * @file Vowen copypasta: minimal `node:http`/`node:https`-backed HTTP request
 *   helper.
 */

import http from 'node:http'
import https from 'node:https'

export interface HttpRequestOptions {
  headers?: Record<string, string> | undefined
  maxRedirects?: number | undefined
  signal?: AbortSignal | undefined
  timeout?: number | undefined
}

export interface HttpResponse {
  status: number
  body: Buffer
}

const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])
const SENSITIVE_HEADERS = new Set(['authorization', 'cookie'])

function stripSensitiveHeaders(
  headers: Record<string, string> | undefined,
): Record<string, string> | undefined {
  if (!headers) {
    return undefined
  }
  const next: Record<string, string> = {}
  for (const [key, value] of Object.entries(headers)) {
    if (!SENSITIVE_HEADERS.has(key.toLowerCase())) {
      next[key] = value
    }
  }
  return next
}

function sendSingleRequest(
  parsed: URL,
  options: HttpRequestOptions,
): Promise<{
  status: number
  headers: http.IncomingHttpHeaders
  body: Buffer
}> {
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    return Promise.reject(
      new TypeError(`Unsupported HTTP protocol: ${parsed.protocol}`),
    )
  }
  const transport = parsed.protocol === 'https:' ? https : http
  return new Promise((resolve, reject) => {
    const req = transport.request(
      parsed,
      {
        headers: options.headers,
        method: 'GET',
        signal: options.signal,
        timeout: options.timeout,
      },
      res => {
        const chunks: Buffer[] = []
        res.on('data', chunk => {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk))
        })
        res.on('error', reject)
        res.on('end', () => {
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers ?? {},
            body: Buffer.concat(chunks),
          })
        })
      },
    )
    req.on('timeout', () => {
      req.destroy(new Error('HTTP request timed out'))
    })
    req.on('error', reject)
    req.end()
  })
}

export async function httpRequest(
  url: string,
  options: HttpRequestOptions = {},
): Promise<HttpResponse> {
  const maxRedirects = options.maxRedirects ?? 5
  let currentUrl = new URL(url)
  let currentHeaders = options.headers

  for (let redirects = 0; redirects <= maxRedirects; redirects += 1) {
    const response = await sendSingleRequest(currentUrl, {
      headers: currentHeaders,
      signal: options.signal,
      timeout: options.timeout,
    })
    const location = response.headers['location']
    if (
      !REDIRECT_STATUSES.has(response.status) ||
      typeof location !== 'string' ||
      location.length === 0
    ) {
      return { status: response.status, body: response.body }
    }
    if (redirects === maxRedirects) {
      throw new Error(`Too many redirects (max ${maxRedirects})`)
    }
    const nextUrl = new URL(location, currentUrl)
    if (nextUrl.origin !== currentUrl.origin) {
      currentHeaders = stripSensitiveHeaders(currentHeaders)
    }
    currentUrl = nextUrl
  }
  /* c8 ignore next -- loop always returns or throws */
  throw new Error(`Too many redirects (max ${maxRedirects})`)
}
