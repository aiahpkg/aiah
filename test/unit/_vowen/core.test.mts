import { afterEach, describe, expect, it, vi } from 'vitest'

import { isLanguageModelFactory } from '../../../src/_vowen/ai/builtin.mts'
import { joinOr } from '../../../src/_vowen/arrays/join.mts'
import { errorMessage } from '../../../src/_vowen/errors/message.mts'
import { getDefaultLogger } from '../../../src/_vowen/logger/default.mts'

afterEach(() => {
  vi.restoreAllMocks()
})

describe('_vowen core helpers', () => {
  it('detects LanguageModelFactory shapes including WebIDL class constructors', () => {
    expect(isLanguageModelFactory(null)).toBe(false)
    expect(isLanguageModelFactory('nope')).toBe(false)
    expect(isLanguageModelFactory({ availability: () => 'ok' })).toBe(false)
    expect(isLanguageModelFactory(() => {})).toBe(false)
    class FakeWebIdlLanguageModel {
      static async availability() {
        return 'available'
      }
      static async create() {
        return {}
      }
    }
    expect(isLanguageModelFactory(FakeWebIdlLanguageModel)).toBe(true)
    expect(
      isLanguageModelFactory({
        availability: async () => 'available',
        create: async () => ({}),
      }),
    ).toBe(true)
  })

  it('formats disjunction lists with joinOr', () => {
    expect(joinOr([])).toBe('')
    expect(joinOr(['a'])).toBe('a')
    expect(joinOr(['a', 'b'])).toBe('a or b')
    expect(joinOr(['a', 'b', 'c'])).toBe('a, b, or c')
  })

  it('formats errors, cause chains, cycles, and fallback values', () => {
    const inner = new Error('root cause')
    const outer = new Error('outer failure', { cause: inner })
    expect(errorMessage(outer)).toBe('outer failure: root cause')

    const cyclic = new Error('loop') as Error & { cause?: unknown }
    cyclic.cause = cyclic
    expect(errorMessage(cyclic)).toBe('loop')

    const dup = new Error('same', { cause: new Error('same') })
    expect(errorMessage(dup)).toBe('same')

    expect(errorMessage(new Error(''))).toBe('Unknown error')
    expect(errorMessage(null)).toBe('Unknown error')
    expect(errorMessage(undefined)).toBe('Unknown error')
    expect(errorMessage('')).toBe('Unknown error')
    expect(errorMessage({})).toBe('Unknown error')
    expect(errorMessage('plain text')).toBe('plain text')
  })

  it('provides a chainable default logger', () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {})
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
    const logger = getDefaultLogger()
    expect(logger.log('a').info('i').warn('b').error('c').fail('d')).toBe(
      logger,
    )
    expect(logSpy).toHaveBeenCalledWith('a')
    expect(warnSpy).toHaveBeenCalledWith('b')
    expect(errorSpy).toHaveBeenCalledWith('i')
    expect(errorSpy).toHaveBeenCalledWith('c')
    expect(errorSpy).toHaveBeenCalledWith('d')
  })
})
