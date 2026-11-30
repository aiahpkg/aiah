import { awaitCancellable } from '../cancellation.mts'

export async function readJsonResponse(
  response: Response,
  signal: AbortSignal,
  limit: { bytes: number; source: string },
): Promise<unknown> {
  const text = await readTextResponse(response, signal, limit)
  signal.throwIfAborted()
  return JSON.parse(text) as unknown
}

export async function readTextResponse(
  response: Response,
  signal: AbortSignal,
  limit: { bytes: number; source: string },
): Promise<string> {
  const reader = response.body?.getReader()
  if (reader === undefined) {
    throw new Error(limit.source + ' had no response body.')
  }
  const decoder = new TextDecoder('utf-8', { fatal: true })
  let text = ''
  let bytes = 0
  try {
    while (true) {
      const result = await awaitCancellable(reader.read(), signal)
      if (result.done) {
        signal.throwIfAborted()
        return text + decoder.decode()
      }
      bytes += result.value.byteLength
      if (bytes > limit.bytes) {
        throw new Error(limit.source + ' exceeded the response size limit.')
      }
      text += decoder.decode(result.value, { stream: true })
    }
  } finally {
    void reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
}
