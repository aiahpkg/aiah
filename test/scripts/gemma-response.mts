/**
 * @file Conformance check verifying strict JSON-schema extraction on a running
 *   llama-server / OpenAI-compatible endpoint.
 */

import { realpathSync } from 'node:fs'
import { resolve } from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

const SCHEMA = {
  type: 'object',
  properties: { port: { type: 'integer' } },
  required: ['port'],
  additionalProperties: false,
}

const REQUEST_BODY = {
  messages: [
    {
      role: 'user',
      content: 'The service listens on port 8081. Extract the port as JSON.',
    },
  ],
  response_format: {
    type: 'json_schema',
    json_schema: { name: 'result', strict: true, schema: SCHEMA },
  },
  temperature: 0,
  // Must exceed the server's --reasoning-budget 256 so Qwen3.5 finishes </think> before emitting JSON.
  max_tokens: 512,
}

function isExpectedPortResponse(value: unknown): boolean {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const keys = Object.keys(value)
  return (
    keys.length === 1 &&
    keys[0] === 'port' &&
    (value as { port?: unknown }).port === 8081
  )
}

export async function checkGemmaResponse(
  endpoint: string,
  options: { timeoutMs?: number; fetchImpl?: typeof fetch } = {},
): Promise<void> {
  const timeoutMs = options.timeoutMs ?? 120_000
  const fetchImpl = options.fetchImpl ?? fetch
  const response = await fetchImpl(`${endpoint}/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(REQUEST_BODY),
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!response.ok) {
    throw new Error(
      `Model endpoint returned HTTP ${response.status}: ${await response.text()}`,
    )
  }
  const payload = (await response.json()) as {
    choices?: Array<{ message?: { content?: string } }>
  }
  const raw = payload.choices?.[0]?.message?.content
  if (typeof raw !== 'string' || raw.trim().length === 0) {
    throw new Error(`Unexpected model response: ${JSON.stringify(payload)}`)
  }
  let value: unknown
  try {
    value = JSON.parse(raw)
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error)
    throw new Error(
      `Unexpected model response (${detail}): ${JSON.stringify(payload)}`,
    )
  }
  if (!isExpectedPortResponse(value)) {
    throw new Error(`Unexpected model response: ${JSON.stringify(value)}`)
  }
}

export async function main(
  argv: readonly string[] = process.argv.slice(2),
): Promise<void> {
  const endpoint = argv[0]
  if (!endpoint) {
    throw new Error('Usage: gemma-response.mts <endpoint>')
  }
  await checkGemmaResponse(endpoint)
}

function isMainModule(): boolean {
  const entry = process.argv[1]
  if (!entry) {
    return false
  }
  try {
    return (
      realpathSync(resolve(entry)) ===
      realpathSync(fileURLToPath(import.meta.url))
    )
  } catch {
    return false
  }
}

if (isMainModule()) {
  try {
    await main()
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error))
    process.exitCode = 1
  }
}
