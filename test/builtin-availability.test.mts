import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LanguageModelFactory } from '@socketsecurity/lib/ai/builtin'

import {
  getLanguageModel,
  isAvailableState,
  probeBuiltinAvailability,
  readAvailability,
} from '../src/builtin-availability.mts'
import type { LanguageModelLike } from '../src/types.mts'

// The built-in resolver lives in socket-lib's `ai/builtin`; aiah delegates to it
// and adapts the result. Mock that injection point so each case controls exactly which
// factory (if any) the runtime resolves, without socket-lib's module-scope probe
// cache leaking across cases.
const builtin = vi.hoisted(() => ({
  factory: undefined as LanguageModelFactory | undefined,
}))
vi.mock(import('@socketsecurity/lib/ai/builtin'), () => ({
  getLanguageModel: () => builtin.factory,
}))

describe('availability', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    builtin.factory = undefined
  })

  it('leaves unknown resolver factories in replay mode', () => {
    builtin.factory = {
      availability: async () => 'available',
      create: async () => ({ prompt: async () => 'reply' }),
    }
    expect(getLanguageModel()?.contextMode).toBeUndefined()
  })

  it('recognizes the native global factory and maps its signal', async () => {
    const prompt = vi.fn().mockResolvedValue('reply')
    builtin.factory = {
      availability: async () => 'available',
      create: async () => ({ prompt }),
    }
    vi.stubGlobal('LanguageModel', builtin.factory)
    const factory = getLanguageModel()!
    expect(factory.contextMode).toBe('native')
    const session = await factory.create()
    const controller = new AbortController()
    await session.prompt([], { abortSignal: controller.signal })
    expect(prompt).toHaveBeenCalledWith([], {
      signal: controller.signal,
      responseConstraint: undefined,
    })
    expect(await session.contextStatus!()).toMatchObject({ overflowed: false })
  })

  it('detects modern namespace as available', async () => {
    builtin.factory = {
      async availability() {
        return 'available'
      },
      async create() {
        return { prompt: async () => '' }
      },
    }
    const result = await probeBuiltinAvailability()
    expect(result.namespace).toBe('modern')
    expect(result.available).toBe(true)
    expect(result.cloneCapable).toBe(true)
  })

  it('reports unavailable when no api is present', async () => {
    builtin.factory = undefined
    const result = await probeBuiltinAvailability()
    expect(result.namespace).toBe('none')
    expect(result.available).toBe(false)
  })

  it('treats a modern-namespace downloadable model as unavailable', async () => {
    builtin.factory = {
      async availability() {
        return 'downloadable'
      },
      async create() {
        return { prompt: async () => '' }
      },
    }
    const result = await probeBuiltinAvailability()
    expect(result.namespace).toBe('modern')
    expect(result.available).toBe(false)
    expect(result.cloneCapable).toBe(true)
  })
})

describe('isAvailableState', () => {
  it('accepts both available spellings', () => {
    expect(isAvailableState('available')).toBe(true)
    expect(isAvailableState('readily')).toBe(true)
  })

  it('rejects other states', () => {
    expect(isAvailableState('downloadable')).toBe(false)
    expect(isAvailableState(undefined)).toBe(false)
  })
})

describe('readAvailability', () => {
  it('returns undefined when the model has no availability method', async () => {
    expect(await readAvailability({} as LanguageModelLike)).toBeUndefined()
  })

  it('passes a string availability through', async () => {
    const model = {
      async availability() {
        return 'available'
      },
    } as unknown as LanguageModelLike
    expect(await readAvailability(model)).toBe('available')
  })

  it('reads the availability field of an exotic object result', async () => {
    const model = {
      async availability() {
        return { availability: 'downloadable' }
      },
    } as unknown as LanguageModelLike
    expect(await readAvailability(model)).toBe('downloadable')
  })

  it('returns undefined for an unrecognized result shape', async () => {
    const model = {
      async availability() {
        return 42
      },
    } as unknown as LanguageModelLike
    expect(await readAvailability(model)).toBeUndefined()
  })
})
