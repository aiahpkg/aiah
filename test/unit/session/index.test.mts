import { describe, expect, it, vi } from 'vitest'

import {
  buildCreateOptions,
  createWithFallback,
  isUnsupportedError,
  resolveInitialPrompts,
} from '../../../src/session.mts'

import type { LanguageModelLike } from '../../../src/types.mts'

describe('buildCreateOptions', () => {
  it('prefers initialPrompts over systemPrompt', () => {
    expect(
      buildCreateOptions({
        initialPrompts: [{ content: 'sys', role: 'system' }],
        systemPrompt: 'ignored',
        temperature: 0.4,
        topK: 2,
      }),
    ).toEqual({
      initialPrompts: [{ content: 'sys', role: 'system' }],
      temperature: 0.4,
      topK: 2,
    })
  })

  it('uses systemPrompt when initialPrompts is empty', () => {
    expect(
      buildCreateOptions({ initialPrompts: [], systemPrompt: 'be terse' }),
    ).toEqual({ systemPrompt: 'be terse' })
  })

  it('returns an empty bag when nothing is provided', () => {
    expect(buildCreateOptions({})).toEqual({})
  })

  it('parses a controlTemplate into initialPrompts', () => {
    expect(
      buildCreateOptions({
        controlTemplate: ['$SYSTEM', 'be terse', '$END', '$USER', 'hi'].join(
          '\n',
        ),
      }),
    ).toEqual({
      initialPrompts: [
        { content: 'be terse', role: 'system' },
        { content: 'hi', role: 'user' },
      ],
    })
  })
})

describe('resolveInitialPrompts', () => {
  it('prefers explicit initialPrompts over a controlTemplate', () => {
    expect(
      resolveInitialPrompts({
        controlTemplate: '$USER\nfrom template\n$END',
        initialPrompts: [{ content: 'explicit', role: 'user' }],
      }),
    ).toEqual([{ content: 'explicit', role: 'user' }])
  })

  it('is undefined when the controlTemplate yields no messages', () => {
    expect(resolveInitialPrompts({ controlTemplate: 'no tokens' })).toBe(
      undefined,
    )
  })
})

describe('createWithFallback', () => {
  it('walks the full ladder down to the system-only options', async () => {
    const create = vi
      .fn()
      .mockRejectedValueOnce(new TypeError('full unsupported'))
      .mockRejectedValueOnce(new TypeError('initialPrompts unsupported'))
      .mockResolvedValueOnce({ prompt: vi.fn() })
    const model = { create } as unknown as LanguageModelLike
    const session = await createWithFallback(model, {
      initialPrompts: [{ content: 'sys', role: 'system' }],
      systemPrompt: 'be terse',
    })
    expect(session).toBeDefined()
    expect(create).toHaveBeenCalledTimes(3)
    expect(create.mock.calls[2]?.[0]).toEqual({ systemPrompt: 'be terse' })
  })

  it('rethrows an error that is not an unsupported-option error', async () => {
    const create = vi.fn().mockRejectedValue(new Error('network down'))
    const model = { create } as unknown as LanguageModelLike
    await expect(createWithFallback(model, {})).rejects.toThrow('network down')
    expect(create).toHaveBeenCalledTimes(1)
  })

  it('rethrows when the reduced attempt fails for a non-option reason', async () => {
    const create = vi
      .fn()
      .mockRejectedValueOnce(new TypeError('full unsupported'))
      .mockRejectedValueOnce(new Error('disk full'))
    const model = { create } as unknown as LanguageModelLike
    await expect(
      createWithFallback(model, {
        initialPrompts: [{ content: 'sys', role: 'system' }],
      }),
    ).rejects.toThrow('disk full')
    expect(create).toHaveBeenCalledTimes(2)
  })
})

describe('isUnsupportedError', () => {
  it('is true for TypeError and NotSupportedError names', () => {
    expect(isUnsupportedError(new TypeError('x'))).toBe(true)
    const named = new Error('x')
    named.name = 'NotSupportedError'
    expect(isUnsupportedError(named)).toBe(true)
  })

  it('is true when the message mentions not supported', () => {
    expect(isUnsupportedError(new Error('topK is not supported here'))).toBe(
      true,
    )
  })

  it('is false for unrelated errors and non-errors', () => {
    expect(isUnsupportedError(new Error('boom'))).toBe(false)
    expect(isUnsupportedError('not an error')).toBe(false)
  })
})
