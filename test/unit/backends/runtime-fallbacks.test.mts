// socket-lint: mirror-exempt — runtime fallback and protocol edge tests for src/backends/*
import os from 'node:os'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  defaultCacheDir,
  resolveShimCommand,
} from '../../../src/backends/apple-fm/index.mts'
import {
  createShimSession,
  currentHost,
} from '../../../src/backends/apple-fm/shim.mts'
import {
  buildRequestBody,
  createLlamaServerBackend,
  llamaFetchFailureStatus,
  llamaRetryAfter,
  readLlamaChoice,
} from '../../../src/backends/llama-server.mts'
import {
  AIAH_BACKEND_ENV_VAR,
  createBackend,
  requireAvailable,
  selectBackend,
  selectInteractiveBackend,
} from '../../../src/backends/registry.mts'
import { probeWindowsPhiSilica } from '../../../src/backends/windows-phi-silica.mts'
import type { ShimCommand } from '../../../src/backends/apple-fm/shim.mts'
import type {
  AiahBackend,
  BackendAvailability,
  BackendName,
} from '../../../src/backends/types.mts'

function inlineNodeShim(script: string): ShimCommand {
  return {
    args: ['-e', script],
    command: process.execPath,
  }
}

describe('backend runtime fallbacks and protocol edges', () => {
  const originalAiahBackend = process.env[AIAH_BACKEND_ENV_VAR]

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    if (originalAiahBackend === undefined) {
      delete process.env[AIAH_BACKEND_ENV_VAR]
    } else {
      process.env[AIAH_BACKEND_ENV_VAR] = originalAiahBackend
    }
  })

  describe('llama-server', () => {
    it('keeps trailing user message when responseConstraint is set', () => {
      const raw = buildRequestBody(
        {
          model: undefined,
          requestTimeoutMs: 5000,
          url: 'http://127.0.0.1:8080',
        },
        {},
        [{ content: 'classify this', role: 'user' }],
        { responseConstraint: { type: 'object' }, stream: false },
      )
      const parsed = JSON.parse(raw) as {
        messages: Array<{ content: string; role: string }>
        response_format: { type: string }
      }
      expect(parsed.messages).toHaveLength(2)
      expect(parsed.messages[0]).toEqual({
        content: 'classify this',
        role: 'user',
      })
      expect(parsed.messages[1]?.content).toContain('Return one JSON value')
      expect(parsed.response_format.type).toBe('json_schema')
    })

    it('falls back to an empty env when process is undefined', () => {
      let backend: AiahBackend
      vi.stubGlobal('process', undefined)
      try {
        backend = createLlamaServerBackend()
      } finally {
        vi.unstubAllGlobals()
      }
      expect(backend.name).toBe('llama-server')
    })

    it('handles completion invalid payload, non-record error, non-string error detail, and missing choices', () => {
      expect(() => readLlamaChoice(null, 'completion')).toThrow(
        'llama-server returned an invalid completion payload.',
      )
      expect(() =>
        readLlamaChoice({ error: 'upstream boom' }, 'completion'),
      ).toThrow('llama-server completion returned an error: upstream boom')
      expect(() =>
        readLlamaChoice({ error: { code: 500 } }, 'completion'),
      ).toThrow(
        'llama-server completion returned an error: unspecified upstream error',
      )
      expect(readLlamaChoice({}, 'stream')).toBeUndefined()
      expect(() => readLlamaChoice({}, 'completion')).toThrow(
        'llama-server completion returned an invalid choices array.',
      )
    })

    it('maps non-Error fetch failures to HTTP 502', () => {
      expect(llamaFetchFailureStatus('network failure')).toBe(502)
    })

    it('returns undefined from llamaRetryAfter when a matched date string is unparseable', () => {
      const response = new Response(null, {
        headers: { 'retry-after': 'Mon, 99 Zzz 2026 99:99:99 GMT' },
      })
      expect(llamaRetryAfter(response)).toBeUndefined()
    })
  })

  describe('registry', () => {
    it('throws on an unknown backend name', () => {
      expect(() => createBackend('unknown' as BackendName)).toThrow(
        /Unknown aiah backend "unknown"/,
      )
    })

    it('falls back to "no reason given" when requireAvailable sees no reason', async () => {
      const unavailable: AiahBackend = {
        async availability() {
          return { available: false }
        },
        async languageModel() {
          throw new Error('unused')
        },
        name: 'simulator',
      }
      await expect(requireAvailable(unavailable, 'test')).rejects.toThrow(
        'Backend "simulator" (selected via test) is unavailable: no reason given',
      )
    })

    it('reads process.env when env option is omitted in selectBackend', async () => {
      delete process.env[AIAH_BACKEND_ENV_VAR]
      const backend = await selectBackend({ probe: ['simulator'] })
      expect(backend.name).toBe('simulator')
    })

    it('falls back to empty env when process is undefined in selectBackend', async () => {
      let promise: Promise<AiahBackend>
      vi.stubGlobal('process', undefined)
      try {
        promise = selectBackend({ probe: ['simulator'] })
      } finally {
        vi.unstubAllGlobals()
      }
      const backend = await promise
      expect(backend.name).toBe('simulator')
    })

    it('falls back to empty env when process is undefined in selectInteractiveBackend', async () => {
      let promise: Promise<AiahBackend>
      vi.stubGlobal('process', undefined)
      try {
        promise = selectInteractiveBackend({ backend: 'simulator' })
      } finally {
        vi.unstubAllGlobals()
      }
      await expect(promise).rejects.toThrow(
        'Interactive inference requires the cancellable local llama-server backend.',
      )
    })

    it('defaults interactive selection to llama-server and rejects when unavailable', async () => {
      vi.stubGlobal(
        'fetch',
        vi.fn(async () => new Response(null, { status: 503 })),
      )
      await expect(selectInteractiveBackend({ env: {} })).rejects.toThrow(
        'Local llama-server is unavailable. Start the local server explicitly.',
      )
    })
  })

  describe('apple-fm-shim', () => {
    it('reuses the spawned shim handle across prompts and defaults missing text to empty string', async () => {
      const command = inlineNodeShim(`
        const readline = require('node:readline');
        const rl = readline.createInterface({ input: process.stdin });
        let prompts = 0;
        rl.on('line', line => {
          const req = JSON.parse(line);
          if (req.op === 'create') {
            process.stdout.write(JSON.stringify({ ok: true }) + '\\n');
          } else if (req.op === 'prompt') {
            prompts += 1;
            const reply = prompts === 1 ? { ok: true } : { ok: true, text: 'second' };
            process.stdout.write(JSON.stringify(reply) + '\\n');
          }
        });
      `)
      const session = createShimSession({ command })
      try {
        expect(await session.prompt([{ content: 'one', role: 'user' }])).toBe(
          '',
        )
        expect(await session.prompt([{ content: 'two', role: 'user' }])).toBe(
          'second',
        )
      } finally {
        session.destroy()
      }
    })

    it('uses default error messages when create or prompt fails without an error field', async () => {
      const createFail = createShimSession({
        command: inlineNodeShim(`
          const readline = require('node:readline');
          const rl = readline.createInterface({ input: process.stdin });
          rl.on('line', () => {
            process.stdout.write(JSON.stringify({ ok: false }) + '\\n');
          });
        `),
      })
      await expect(
        createFail.prompt([{ content: 'hi', role: 'user' }]),
      ).rejects.toThrow('shim create failed')
      createFail.destroy()

      const promptFail = createShimSession({
        command: inlineNodeShim(`
          const readline = require('node:readline');
          const rl = readline.createInterface({ input: process.stdin });
          rl.on('line', line => {
            const req = JSON.parse(line);
            const ok = req.op === 'create';
            process.stdout.write(JSON.stringify({ ok }) + '\\n');
          });
        `),
      })
      try {
        await expect(
          promptFail.prompt([{ content: 'hi', role: 'user' }]),
        ).rejects.toThrow('shim prompt failed')
      } finally {
        promptFail.destroy()
      }
    })

    it('allows destroy() before a session has spawned a handle', () => {
      const session = createShimSession({
        command: { args: [], command: process.execPath },
      })
      expect(() => session.destroy()).not.toThrow()
    })

    it('falls back to darwinMajor 0 when os.release() is non-numeric', () => {
      vi.spyOn(os, 'release').mockReturnValueOnce('non-numeric')
      expect(currentHost().darwinMajor).toBe(0)
    })
  })

  describe('windows-phi-silica', () => {
    it('reports browser host when process is undefined', () => {
      let result: BackendAvailability
      vi.stubGlobal('process', undefined)
      try {
        result = probeWindowsPhiSilica()
      } finally {
        vi.unstubAllGlobals()
      }
      expect(result.available).toBe(false)
      expect(result.reason).toContain('this host is browser.')
    })
  })

  describe('apple-fm', () => {
    it('falls back to defaultCacheDir when cacheDir is omitted in resolveShimCommand', async () => {
      const ensureShimBinary = vi.fn(async (dir: string) => `${dir}/shim`)
      const resolved = await resolveShimCommand(
        { env: {} },
        {
          createShimSession: vi.fn() as never,
          currentHost: vi.fn() as never,
          ensureShimBinary,
          spawnShim: vi.fn() as never,
        },
      )
      expect(ensureShimBinary).toHaveBeenCalledWith(defaultCacheDir())
      expect(resolved).toEqual({
        args: [],
        command: `${defaultCacheDir()}/shim`,
      })
    })
  })
})
