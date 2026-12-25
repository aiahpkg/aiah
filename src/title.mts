/**
 * @file Fast offline chat and conversation titling backed by the tiny CPU
 *   `chat-title` model (no LLM backend required). Exported on the separate
 *   `@aiah/core/title` subpath so `@aiah/core` and `@aiah/browser` stay lean.
 */

import { title as extractChatTitle } from 'chat-title'
import type { Options as RawChatTitleOptions } from 'chat-title'

import type { Conversation } from './conversation/types.mts'
import type { Message } from './types.mts'

export interface ChatTitleOptions {
  /**
   * Fallback file names when the message and images have no words.
   */
  files?: readonly string[] | undefined
  /**
   * Optional OCR text from screenshots, one string per image.
   */
  images?: readonly string[] | undefined
  /**
   * Maximum title length in Unicode code points (spaces included).
   */
  maxLength?: number | undefined
  /**
   * Preferred minimum title length in Unicode code points.
   */
  minLength?: number | undefined
}

export type ConversationTitleSource = Conversation | readonly Message[]

function toRawOptions(
  options: ChatTitleOptions | undefined,
): RawChatTitleOptions | undefined {
  if (options === undefined) {
    return undefined
  }
  const raw: RawChatTitleOptions = {}
  if (options.maxLength !== undefined) {
    raw.maxLength = options.maxLength
  }
  if (options.minLength !== undefined) {
    raw.minLength = options.minLength
  }
  if (options.files !== undefined) {
    raw.files = [...options.files]
  }
  return raw
}

/**
 * Name a chat, prompt, or issue from its first message on CPU (~4 ms) without
 * starting an LLM backend.
 */
export function suggestChatTitle(
  message: string,
  options?: ChatTitleOptions | undefined,
): string {
  if (typeof message !== 'string') {
    throw new TypeError('suggestChatTitle expects a string message.')
  }
  const opts =
    options === undefined
      ? undefined
      : ({ __proto__: null, ...options } as ChatTitleOptions)
  const images = opts?.images === undefined ? undefined : [...opts.images]
  const rawOptions = toRawOptions(opts)
  if (images !== undefined) {
    return rawOptions === undefined
      ? extractChatTitle(message, images)
      : extractChatTitle(message, images, rawOptions)
  }
  return rawOptions === undefined
    ? extractChatTitle(message)
    : extractChatTitle(message, rawOptions)
}

/**
 * Derive a short title from the first non-empty user turn of a `Conversation`
 * or saved `Message[]` transcript.
 */
export function titleConversation(
  source: ConversationTitleSource,
  options?: ChatTitleOptions | undefined,
): string {
  const messages: readonly Message[] = Array.isArray(source)
    ? source
    : (source as Conversation).messages()
  const firstUser = messages.find(
    entry => entry.role === 'user' && entry.content.trim().length > 0,
  )
  return suggestChatTitle(firstUser?.content ?? '', options)
}
