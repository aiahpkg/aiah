/**
 * @file Create a warm model session using the supported session options.
 */

import { awaitCancellable } from './cancellation.mts'

import { parseControlTokens } from './control-tokens.mts'
import type { LanguageModelLike, Message, SessionLike } from './types.mts'

export function buildCreateOptions(
  options: CreateSessionOptions,
): CreateOptions {
  const opts = { __proto__: null, ...options } as typeof options
  const result: CreateOptions = {}
  const initialPrompts = resolveInitialPrompts(options)
  if (initialPrompts !== undefined) {
    result.initialPrompts = initialPrompts
  } else if (opts.systemPrompt !== undefined) {
    result.systemPrompt = opts.systemPrompt
  }
  if (opts.temperature !== undefined) {
    result.temperature = opts.temperature
  }
  if (opts.topK !== undefined) {
    result.topK = opts.topK
  }
  return result
}

export function createSessionAttempt(
  model: LanguageModelLike,
  options: object,
  abortSignal: AbortSignal | undefined,
): Promise<SessionLike> {
  abortSignal?.throwIfAborted()
  return awaitCancellable(model.create(options), abortSignal, session =>
    session.destroy?.(),
  )
}

export async function createWithFallback(
  model: LanguageModelLike,
  options: CreateSessionOptions,
): Promise<SessionLike> {
  const opts = { __proto__: null, ...options } as typeof options
  const full = buildCreateOptions(options)
  try {
    return await createSessionAttempt(model, full, opts.abortSignal)
  } catch (error) {
    if (!isUnsupportedError(error)) {
      throw error
    }
  }

  const reduced: CreateSessionOptions = {
    initialPrompts: resolveInitialPrompts(options),
  }
  try {
    return await createSessionAttempt(model, reduced, opts.abortSignal)
  } catch (error) {
    if (!isUnsupportedError(error)) {
      throw error
    }
  }

  const systemOnly: CreateSessionOptions = {
    systemPrompt: opts.systemPrompt,
  }
  return await createSessionAttempt(model, systemOnly, opts.abortSignal)
}

export interface CreateSessionOptions {
  abortSignal?: AbortSignal | undefined
  /**
   * A control-token template (`$SYSTEM` / `$USER` / `$MODEL` / `$END`).
   * Parsed into `initialPrompts` when `initialPrompts` is not given explicitly.
   */
  controlTemplate?: string | undefined
  initialPrompts?: Message[] | undefined
  systemPrompt?: string | undefined
  temperature?: number | undefined
  topK?: number | undefined
}

export function isUnsupportedError(error: unknown): boolean {
  if (!(error instanceof Error)) {
    return false
  }
  const name = error.name
  return (
    name === 'TypeError' ||
    name === 'NotSupportedError' ||
    error.message.toLowerCase().includes('not supported')
  )
}

export interface CreateOptions {
  initialPrompts?: Message[] | undefined
  systemPrompt?: string | undefined
  temperature?: number | undefined
  topK?: number | undefined
}

export function resolveInitialPrompts(
  options: CreateSessionOptions,
): Message[] | undefined {
  const opts = { __proto__: null, ...options } as typeof options
  if (opts.initialPrompts !== undefined && opts.initialPrompts.length > 0) {
    return opts.initialPrompts
  }
  if (opts.controlTemplate !== undefined) {
    const parsed = parseControlTokens(opts.controlTemplate)
    if (parsed.length > 0) {
      return parsed
    }
  }
  return undefined
}
