/**
 * @file A backend whose replies are scripted, shared by the shim route tests.
 *   Each prompt pops the next scripted reply and records the messages it was
 *   given. Array replies specify the chunks in a streaming reply.
 */

import type { AiahBackend } from '../../../src/backends/types.mts'
import type { Message } from '../../../src/types.mts'

export interface ScriptedBackend extends AiahBackend {
  prompts: Message[][]
}

export function createScriptedBackend(
  replies: Array<string | string[]>,
): ScriptedBackend {
  const prompts: Message[][] = []
  let call = 0
  function nextReply(messages: Message[]): string[] {
    prompts.push(messages)
    const reply = replies[call] ?? 'no scripted reply left'
    call += 1
    return typeof reply === 'string' ? [reply] : reply
  }
  return {
    async availability() {
      return { available: true }
    },
    async languageModel() {
      return {
        availability: async () => 'available',
        create: async () => ({
          prompt: async messages => nextReply(messages).join(''),
          async *promptStreaming(messages) {
            yield* nextReply(messages)
          },
        }),
      }
    },
    name: 'simulator',
    prompts,
  }
}
