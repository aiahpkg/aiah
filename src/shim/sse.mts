/**
 * @file SSE encoding for Anthropic text and tool-use blocks.
 *
 * @see https://github.com/anthropics/anthropic-sdk-typescript/blob/3edf5ebe90b1b40a5ed3b065139b3c7727c88b01/src/lib/MessageStream.ts
 * @see https://platform.claude.com/docs/en/build-with-claude/streaming
 */

import { chunkText } from './protocol.mts'
import type { AnthropicMessageResult, AnthropicUsage } from './anthropic.mts'

/**
 * One serialized SSE frame: the `event:` name plus the JSON `data:` payload.
 */
export interface SseFrame {
  data: string
  event: string
}

export function anthropicFrame(event: string, payload: object): SseFrame {
  return { data: JSON.stringify({ ...payload, type: event }), event }
}

export function anthropicMessageStartFrame(
  id: string,
  model: string,
  usage: Omit<AnthropicUsage, 'output_tokens'>,
): SseFrame {
  return anthropicFrame('message_start', {
    message: {
      content: [],
      id,
      model,
      role: 'assistant',
      stop_reason: null,
      stop_sequence: null,
      type: 'message',
      usage: { ...usage, output_tokens: 0 },
    },
  })
}

export function anthropicTextStartFrame(index: number): SseFrame {
  return anthropicFrame('content_block_start', {
    content_block: { text: '', type: 'text' },
    index,
  })
}

export function anthropicTextDeltaFrame(index: number, text: string): SseFrame {
  return anthropicFrame('content_block_delta', {
    delta: { text, type: 'text_delta' },
    index,
  })
}

/**
 * Replay a finished message as SSE. Tool blocks start with empty input and send
 * the validated arguments in input_json_delta frames. A live stream has already
 * sent message_start and may have streamed part of its first text block.
 */
export function buildSseFrames(
  message: AnthropicMessageResult,
  stream?: { emittedText: number },
): SseFrame[] {
  const frames: SseFrame[] = []
  if (stream === undefined) {
    frames.push(
      anthropicMessageStartFrame(message.id, message.model, message.usage),
    )
  }
  for (const [index, block] of message.content.entries()) {
    if (block.type === 'text') {
      const emitted = index === 0 ? (stream?.emittedText ?? 0) : 0
      if (emitted === 0) {
        frames.push(anthropicTextStartFrame(index))
      }
      for (const piece of chunkText(block.text.slice(emitted))) {
        frames.push(anthropicTextDeltaFrame(index, piece))
      }
    } else {
      frames.push(
        anthropicFrame('content_block_start', {
          content_block: {
            id: block.id,
            input: {},
            name: block.name,
            type: 'tool_use',
          },
          index,
        }),
      )
      for (const piece of chunkText(JSON.stringify(block.input))) {
        frames.push(
          anthropicFrame('content_block_delta', {
            delta: { partial_json: piece, type: 'input_json_delta' },
            index,
          }),
        )
      }
    }
    frames.push(anthropicFrame('content_block_stop', { index }))
  }
  frames.push(
    anthropicFrame('message_delta', {
      delta: {
        stop_reason: message.stop_reason,
        stop_sequence: message.stop_sequence,
      },
      usage: { output_tokens: message.usage.output_tokens },
    }),
    anthropicFrame('message_stop', {}),
  )
  return frames
}
