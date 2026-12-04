/**
 * @file Best-effort, self-reported identity for local model responses.
 */

import type { Message, SessionLike } from '../types.mts'

export interface ModelIdentity {
  /**
   * Canonical model name when a known family matched the reply, else undefined.
   */
  name: string | undefined
  /**
   * The raw model reply, kept for diagnostics and for callers that want to
   * apply their own matching.
   */
  raw: string
}

export const IDENTITY_PROMPT =
  'What model are you? Answer with just the model name.'

const KNOWN_MODELS: ReadonlyArray<readonly [RegExp, string]> = [
  [/qwen\s*3\.5/i, 'Qwen 3.5'],
  [/qwen/i, 'Qwen'],
  [/gemma\s*4/i, 'Gemma 4'],
  [/gemma/i, 'Gemma'],
  [/gemini\s*nano/i, 'Gemini Nano'],
  [/gemini/i, 'Gemini'],
]

/**
 * Ask a live session which model it is and match the reply. The returned
 * `name` is undefined when the reply names no known family. Errors from the
 * session propagate — a caller that treats identity as optional should catch.
 */
export async function detectModelName(
  session: SessionLike,
): Promise<ModelIdentity> {
  const messages: Message[] = [{ content: IDENTITY_PROMPT, role: 'user' }]
  const raw = await session.prompt(messages)
  return { name: matchModelName(raw), raw }
}

/**
 * Match a known on-device model family in a free-text reply. Returns the
 * canonical name of the first (most-specific) family that matches, or undefined
 * when none is recognized.
 */
export function matchModelName(reply: string): string | undefined {
  for (let i = 0, { length } = KNOWN_MODELS; i < length; i += 1) {
    const { 0: pattern, 1: name } = KNOWN_MODELS[i]!
    if (pattern.test(reply)) {
      return name
    }
  }
  return undefined
}
