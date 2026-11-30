import { describe, expect, it } from 'vitest'
import {
  replyToChatCompletion,
  buildChatCompletionChunks,
} from '../../../src/shim/openai.mts'
import { replyToMessage } from '../../../src/shim/anthropic.mts'
import { buildSseFrames } from '../../../src/shim/sse.mts'
import { chunkText } from '../../../src/shim/protocol.mts'

const metadata = { createdAt: 0, fingerprint: 'aiah-test', promptTokens: 7 }
const request = { model: 'local', messages: [] }
const payloads = [
  ['empty', ''],
  ['plain', 'hello'],
  ['unicode', '東京🐸'],
  ['multiline', 'one\ntwo\r\nthree'],
  ['escaped', '"quote", slash \\ and tab\t'],
  ['control', 'null character \u0000'],
  ['at frame boundary', 'x'.repeat(119) + '🐸end'],
  ['multiple frames', '🐸x'.repeat(240)],
] as const
describe.each(['chat', 'messages'] as const)(
  '%s client streaming contract',
  format => {
    it.each(payloads)(
      'reassembles %s text from independently decoded deltas',
      (_label, raw) => {
        let pieces: string[]
        if (format === 'chat') {
          const reply = replyToChatCompletion(raw, request, metadata)
          const chunks = buildChatCompletionChunks(reply, {
            includeUsage: true,
          })
          const choices = chunks.flatMap(
            chunk =>
              chunk['choices'] as Array<{
                delta: { content?: string }
                finish_reason?: string
              }>,
          )
          pieces = choices.flatMap(c =>
            typeof c.delta.content === 'string' ? [c.delta.content] : [],
          )
          expect(choices.at(-1)?.finish_reason).toBe('stop')
          expect(chunks.at(-1)?.['usage']).toEqual(reply.usage)
        } else {
          const reply = replyToMessage(raw, request, 7)
          const frames = buildSseFrames(reply)
          pieces = frames
            .filter(f => f.event === 'content_block_delta')
            .map(f => JSON.parse(f.data).delta.text)
          expect(frames.at(-1)?.event).toBe('message_stop')
          expect(reply.stop_reason).toBe('end_turn')
        }
        expect(pieces.map(p => Buffer.from(p).toString()).join('')).toBe(raw)
      },
    )
    it.each(payloads)(
      'reassembles %s tool arguments with a stable call identifier',
      (_label, value) => {
        const input = { path: value, nested: { enabled: true, lines: [1, 2] } }
        const raw = JSON.stringify({ tool_call: { name: 'read', input } })
        let pieces: string[]
        if (format === 'chat') {
          const reply = replyToChatCompletion(
            raw,
            {
              ...request,
              tools: [{ type: 'function', function: { name: 'read' } }],
            },
            metadata,
          )
          const call = reply.choices[0]!.message.tool_calls![0]!
          const chunks = buildChatCompletionChunks(reply)
          const calls = chunks.flatMap(chunk =>
            (
              chunk['choices'] as Array<{
                delta: {
                  tool_calls?: Array<{
                    index: number
                    id?: string
                    function: { arguments: string }
                  }>
                }
              }>
            ).flatMap(c => c.delta.tool_calls ?? []),
          )
          expect(calls[0]?.id).toBe(call.id)
          expect(call.id).toBeTruthy()
          expect(calls.every(c => c.index === 0)).toBe(true)
          expect(reply.choices[0]!.finish_reason).toBe('tool_calls')
          pieces = calls.map(c => c.function.arguments)
        } else {
          const reply = replyToMessage(
            raw,
            { ...request, tools: [{ name: 'read' }] },
            7,
          )
          const frames = buildSseFrames(reply)
          const start = JSON.parse(
            frames.find(f => f.event === 'content_block_start')!.data,
          )
          expect(start.content_block).toMatchObject({
            type: 'tool_use',
            name: 'read',
            id: expect.stringMatching(/^toolu/),
          })
          expect(reply.content[0]).toMatchObject({ id: start.content_block.id })
          expect(reply.stop_reason).toBe('tool_use')
          pieces = frames
            .filter(f => f.event === 'content_block_delta')
            .map(f => JSON.parse(f.data).delta.partial_json)
        }
        expect(
          JSON.parse(pieces.map(p => Buffer.from(p).toString()).join('')),
        ).toEqual(input)
      },
    )
  },
)
describe('SSE text boundaries', () => {
  it.each([0, -1, NaN, 1.5, Infinity])('rejects invalid chunk size %s', size =>
    expect(() => chunkText('hi', size)).toThrow(RangeError),
  )
  it('keeps a surrogate pair together even for one-unit chunks', () =>
    expect(chunkText('a🐸b', 1)).toEqual(['a', '🐸', 'b']))
})
