// socket-lint: mirror-exempt — cross-cutting property/fuzz suite across shim protocol extraction, OpenAI/Anthropic translation, and live HTTP server boundaries
/**
 * @file Property/fuzz suite for the Aiah HTTP shim boundary:
 *
 *   - Tool-call extraction and unbalanced JSON repair (`src/shim/protocol.mts`)
 *   - OpenAI/Anthropic content & argument parsers (`src/shim/openai.mts`,
 *     `src/shim/anthropic.mts`)
 *   - Live HTTP server robustness on hostile/malformed POST payloads across
 *     `/v1/chat/completions` and `/v1/messages` (`src/shim/server.mts`).
 */

import fc from 'fast-check'
import { describe, expect, test } from 'vitest'

import { flattenContent, flattenSystem } from '../../../src/shim/anthropic.mts'
import {
  flattenOpenAiContent,
  parseArguments,
} from '../../../src/shim/openai.mts'
import {
  closeUnbalancedJson,
  extractToolCall,
  findJsonClosingSuffix,
  unwrapToolCall,
} from '../../../src/shim/protocol.mts'
import { startShimServer } from '../../../src/shim/server.mts'
import { createScriptedBackend } from '../../_shared/scripted-backend.mts'

const ALLOWED_TOOLS = new Set([
  'read_file',
  'glob',
  'grep',
  'pullfrog_set_output',
])

const hostileJsonArb: fc.Arbitrary<string> = fc.oneof(
  fc.string({ maxLength: 300 }),
  fc.json(),
  fc.constantFrom(
    '',
    '{}',
    '[]',
    'null',
    '{"__proto__":{"polluted":true}}',
    '{"constructor":{"prototype":{"polluted":true}}}',
    '{"tool_call":{"name":"read_file","input":{"path":"README.md"',
    '```json\n{"name":"read_file","input":{"a":1}}\n```',
    '{"name":"not_allowed","input":{}}',
    '{"messages":[{"role":"user","content":null}]}',
    '{"messages":"not-an-array"}',
    '{"model":123,"messages":[]}',
    '{"messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"tool_result","content":123}]}]}',
    '{'.repeat(64),
    '\u0000\u0001\u0002',
  ),
  fc
    .record({
      name: fc.oneof(
        fc.constantFrom(...ALLOWED_TOOLS),
        fc.string({ maxLength: 40 }),
      ),
      input: fc.jsonValue(),
      truncate: fc.integer({ min: 0, max: 12 }),
    })
    .map(({ name, input, truncate }) => {
      const full = JSON.stringify({ tool_call: { name, input } })
      return truncate === 0
        ? full
        : full.slice(0, Math.max(1, full.length - truncate))
    }),
)

describe.concurrent('shim protocol and HTTP server fuzzing', () => {
  test.concurrent('extractToolCall never throws, only returns allowlisted tools, and never pollutes Object.prototype', () => {
    fc.assert(
      fc.property(hostileJsonArb, raw => {
        const result = extractToolCall(raw, ALLOWED_TOOLS)
        if (result !== undefined) {
          expect(ALLOWED_TOOLS.has(result.name)).toBe(true)
          expect(typeof result.input).toBe('object')
          expect(result.input).not.toBeNull()
        }
        expect(({} as Record<string, unknown>)['polluted']).toBeUndefined()
      }),
      { numRuns: 200 },
    )
  })

  test.concurrent('closeUnbalancedJson and findJsonClosingSuffix never throw on arbitrary strings', () => {
    fc.assert(
      fc.property(hostileJsonArb, raw => {
        const suffix = findJsonClosingSuffix(raw)
        expect(suffix === undefined || typeof suffix === 'string').toBe(true)
        const closed = closeUnbalancedJson(raw)
        expect(closed === undefined || typeof closed === 'string').toBe(true)
        if (closed !== undefined && suffix !== undefined) {
          expect(closed.endsWith(suffix)).toBe(true)
        }
      }),
      { numRuns: 200 },
    )
  })

  test.concurrent('unwrapToolCall, parseArguments, and content flatteners are total on arbitrary values', () => {
    fc.assert(
      fc.property(fc.anything(), hostileJsonArb, (value, raw) => {
        const unwrapped = unwrapToolCall(value)
        if (unwrapped !== undefined) {
          expect(typeof unwrapped.name).toBe('string')
          expect(unwrapped.name.length).toBeGreaterThan(0)
        }
        const args = parseArguments(raw)
        expect(typeof args).toBe('object')
        expect(args).not.toBeNull()
        expect(typeof flattenOpenAiContent(value)).toBe('string')
        expect(typeof flattenContent(value)).toBe('string')
        const sys = flattenSystem(value)
        expect(sys === undefined || typeof sys === 'string').toBe(true)
      }),
      { numRuns: 200 },
    )
  })

  test.concurrent('startShimServer never returns 500 or crashes on hostile/malformed POST payloads', async () => {
    const backend = createScriptedBackend(
      Array.from({ length: 100 }, () => 'ok'),
    )
    const server = await startShimServer({ backend })
    try {
      await fc.assert(
        fc.asyncProperty(
          fc.constantFrom('/v1/chat/completions', '/v1/messages'),
          hostileJsonArb,
          async (endpoint, body) => {
            const res = await fetch(`${server.url}${endpoint}`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body,
            })
            await res.arrayBuffer()
            expect(res.status).not.toBe(500)
            expect([200, 400, 404, 413, 415, 422]).toContain(res.status)
          },
        ),
        { numRuns: 40 },
      )

      const ready = await fetch(`${server.url}/ready`)
      expect(ready.status).toBe(200)
    } finally {
      await server.close()
    }
  }, 20_000)
})
