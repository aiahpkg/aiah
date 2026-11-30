import { mkdtemp, writeFile } from 'node:fs/promises'
import { createServer } from 'node:net'
import os from 'node:os'
import path from 'node:path'
import nock from 'nock'

import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'

import { AIAH_APPLE_FM_SHIM_ENV_VAR } from '../../../src/backends/apple-fm/index.mts'
import {
  backendNames,
  createBackend,
  defaultProbeOrder,
  selectInteractiveBackend,
  selectBackend,
} from '../../../src/backends/registry.mts'
import { AIAH_LLAMA_URL_ENV_VAR } from '../../../src/backends/llama-server.mts'
import { LanguageModelSimulator } from '../../../src/simulator.mts'

import type { AiahBackend } from '../../../src/backends/types.mts'

/**
 * Mock apple-fm shim reporting deviceNotEligible, so registry results don't
 * depend on this machine's macOS version or Apple Intelligence state.
 */
const APPLE_FM_MOCK_SHIM_SOURCE = `import readline from 'node:readline'
const rl = readline.createInterface({ input: process.stdin })
rl.on('line', () => {
  process.stdout.write(JSON.stringify({ ok: true, availability: 'unavailable', reason: 'deviceNotEligible' }) + '\\n')
})
`

/**
 * Reserve an ephemeral port and release it, so the llama-server probe hits a
 * port that is closed no matter what runs on this machine.
 */
async function reserveClosedPort(): Promise<number> {
  return await new Promise((resolve, reject) => {
    const server = createServer()
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const address = server.address()
      const port =
        typeof address === 'object' && address !== null ? address.port : 0
      server.close(() => resolve(port))
    })
  })
}

describe('backend registry', () => {
  let originalAppleFmShim: string | undefined
  let originalLlamaUrl: string | undefined

  beforeAll(async () => {
    originalLlamaUrl = process.env[AIAH_LLAMA_URL_ENV_VAR]
    const closedPort = await reserveClosedPort()
    process.env[AIAH_LLAMA_URL_ENV_VAR] = `http://127.0.0.1:${closedPort}`
    originalAppleFmShim = process.env[AIAH_APPLE_FM_SHIM_ENV_VAR]
    const mockDir = await mkdtemp(path.join(os.tmpdir(), 'aiah-registry-'))
    const mockShimPath = path.join(mockDir, 'apple-fm-mock-shim.mjs')
    await writeFile(mockShimPath, APPLE_FM_MOCK_SHIM_SOURCE)
    process.env[AIAH_APPLE_FM_SHIM_ENV_VAR] = mockShimPath
  })

  afterAll(() => {
    if (originalLlamaUrl === undefined) {
      delete process.env[AIAH_LLAMA_URL_ENV_VAR]
    } else {
      process.env[AIAH_LLAMA_URL_ENV_VAR] = originalLlamaUrl
    }
    if (originalAppleFmShim === undefined) {
      delete process.env[AIAH_APPLE_FM_SHIM_ENV_VAR]
    } else {
      process.env[AIAH_APPLE_FM_SHIM_ENV_VAR] = originalAppleFmShim
    }
  })

  it('declares four backends and excludes the simulator from automatic discovery', () => {
    expect([...backendNames].toSorted()).toEqual([
      'apple-fm',
      'llama-server',
      'simulator',
      'windows-phi-silica',
    ])
    expect(defaultProbeOrder[0]).toBe('llama-server')
    expect(defaultProbeOrder).not.toContain('simulator')
  })

  it('auto-selects the available loopback llama-server', async () => {
    const url = 'http://127.0.0.1:8402'
    const health = nock(url).get('/health').reply(200, { status: 'ok' })
    const backend = await selectBackend({ env: { AIAH_LLAMA_URL: url } })
    expect(backend.name).toBe('llama-server')
    expect(health.isDone()).toBe(true)
  })

  it('reports availability per backend with a reason when unavailable', async () => {
    expect(await createBackend('simulator').availability()).toEqual({
      available: true,
    })
    const llama = await createBackend('llama-server').availability()
    expect(llama.available).toBe(false)
    expect(llama.reason).toContain('not reachable')
    const apple = await createBackend('apple-fm').availability()
    expect(apple.available).toBe(false)
    expect(apple.reason).toContain('deviceNotEligible')
    const phiSilica = await createBackend('windows-phi-silica').availability()
    expect(phiSilica.available).toBe(false)
    expect(phiSilica.reason).toContain('Phi Silica (Copilot+)')
  })

  it('prefers the explicit backend option over env and probe', async () => {
    const backend = await selectBackend({
      backend: 'simulator',
      env: { AIAH_BACKEND: 'apple-fm' },
    })
    expect(backend.name).toBe('simulator')
  })

  it('accepts a caller-built backend instance when it is available', async () => {
    const custom: AiahBackend = {
      async availability() {
        return { available: true }
      },
      async languageModel() {
        return new LanguageModelSimulator()
      },
      name: 'simulator',
    }
    const backend = await selectBackend({ backend: custom })
    expect(backend).toBe(custom)
  })

  it('throws with the reason when the explicit backend is unavailable', async () => {
    await expect(selectBackend({ backend: 'apple-fm' })).rejects.toThrow(
      /apple-fm.*deviceNotEligible/s,
    )
  })

  it('rejects promptly when a backend availability probe ignores abort', async () => {
    const controller = new AbortController()
    const never = new Promise<{ available: boolean }>(() => {})
    const availability = vi.fn(() => never)
    const backend: AiahBackend = {
      availability,
      async languageModel() {
        return new LanguageModelSimulator()
      },
      name: 'simulator',
    }
    const pending = selectBackend({ backend, abortSignal: controller.signal })
    controller.abort(new DOMException('cancelled', 'AbortError'))
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    expect(availability).toHaveBeenCalledWith({
      abortSignal: controller.signal,
    })
  })

  it('does not start an interactive probe with an already-aborted signal', async () => {
    const controller = new AbortController()
    controller.abort(new DOMException('cancelled', 'AbortError'))
    await expect(
      selectInteractiveBackend({ abortSignal: controller.signal, env: {} }),
    ).rejects.toMatchObject({ name: 'AbortError' })
  })

  it('prefers AIAH_BACKEND env over the probe order', async () => {
    const backend = await selectBackend({ env: { AIAH_BACKEND: 'simulator' } })
    expect(backend.name).toBe('simulator')
  })

  it('throws with the reason when AIAH_BACKEND names an unavailable backend', async () => {
    await expect(
      selectBackend({ env: { AIAH_BACKEND: 'llama-server' } }),
    ).rejects.toThrow(/llama-server.*not reachable/s)
  })

  it('rejects an unknown AIAH_BACKEND value listing valid names', async () => {
    await expect(
      selectBackend({ env: { AIAH_BACKEND: 'gpt-42' } }),
    ).rejects.toThrow(/gpt-42.*simulator/s)
  })

  it('rejects the retired Chrome backend in existing environment configurations', async () => {
    await expect(
      selectBackend({ env: { AIAH_BACKEND: 'chrome-builtin' } }),
    ).rejects.toThrow(/AIAH_BACKEND.*llama-server/s)
  })

  it('rejects when real backends are unavailable in a bare runtime', async () => {
    await expect(
      selectBackend({ env: { ...process.env, AIAH_BACKEND: undefined } }),
    ).rejects.toThrow()
  })

  it('aggregates every probed reason when no backend is available', async () => {
    await expect(
      selectBackend({
        env: { ...process.env, AIAH_BACKEND: undefined },
        probe: ['llama-server', 'apple-fm'],
      }),
    ).rejects.toThrow(/llama-server.*apple-fm/s)
  })
})
