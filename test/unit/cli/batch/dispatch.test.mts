// socket-lint: mirror-exempt — batch, dispatch, and CLI runtime fallback tests for src/cli/*
import { describe, expect, it, vi } from 'vitest'

import {
  parseBatchInstruction,
  parseBatchManifest,
} from '../../../../src/cli/batch.mts'
import { runTask } from '../../../../src/cli/dispatch.mts'
import {
  AIAH_TIMEOUT_ENV_VAR,
  DEFAULT_SERVE_PORT,
  EXIT_OK,
  EXIT_TASK_FAILURE,
  runCli,
} from '../../../../src/cli/run.mts'
import { createMockModel } from '../../../../src/mock.mts'
import type { AiahBackend } from '../../../../src/backends/types.mts'
import type { ShimServerHandle } from '../../../../src/shim/server.mts'

describe('CLI batch, dispatch, and runtime fallbacks', () => {
  describe('dispatch', () => {
    it('routes pricing through extractPrices', async () => {
      const model = createMockModel(
        JSON.stringify({
          prices: [
            {
              inputPerMillion: 2.5,
              model: 'gpt-4o',
              outputPerMillion: 10,
            },
          ],
        }),
      )
      const result = await runTask(
        'pricing',
        model,
        JSON.stringify({
          models: ['gpt-4o'],
          sourceText: 'gpt-4o: $2.50 / 1M input, $10.00 / 1M output',
        }),
        undefined,
      )
      expect(result).toHaveProperty('ok')
    })
  })

  describe('batch', () => {
    it('accepts a non-empty patch instruction and rejects an empty string', () => {
      expect(parseBatchInstruction('rename x to y', 'patch', 1)).toBe(
        'rename x to y',
      )
      expect(() => parseBatchInstruction('', 'patch', 2)).toThrow(
        /line 2 patch needs an "instruction" string/,
      )
    })

    it('preserves instruction on parsed patch entries in parseBatchManifest', () => {
      const entries = parseBatchManifest(
        JSON.stringify({
          id: 'p1',
          input: 'const x = 1',
          instruction: 'rename x to y',
          task: 'patch',
        }),
      )
      expect(entries).toEqual([
        {
          id: 'p1',
          input: 'const x = 1',
          instruction: 'rename x to y',
          task: 'patch',
        },
      ])
    })
  })

  describe('run', () => {
    it('rethrows non-CliUsageError failures during argument and timeout resolution', async () => {
      const badEnv = Object.defineProperty({}, AIAH_TIMEOUT_ENV_VAR, {
        enumerable: true,
        get() {
          throw new TypeError('env lookup exploded')
        },
      }) as Record<string, string | undefined>
      await expect(
        runCli(['summarize'], {
          env: badEnv,
          stderr: () => undefined,
          stdout: () => undefined,
        }),
      ).rejects.toThrow('env lookup exploded')
    })

    it('selects backend from --backend and defaults serve port to DEFAULT_SERVE_PORT', async () => {
      let resolveStop!: () => void
      const stopServing = new Promise<void>(resolve => {
        resolveStop = resolve
      })
      let startedHandle: ShimServerHandle | undefined
      const stderrLines: string[] = []
      const code = await runCli(['serve', '--backend', 'simulator'], {
        env: {},
        onServeStart: handle => {
          startedHandle = handle
          resolveStop()
        },
        stderr: line => {
          stderrLines.push(line)
        },
        stopServing,
      })
      expect(code).toBe(EXIT_OK)
      expect(startedHandle?.url).toBe(`http://127.0.0.1:${DEFAULT_SERVE_PORT}`)
    })

    it('skips destroySession and still closes backend when createAiahModel fails', async () => {
      const close = vi.fn(async () => undefined)
      const failingBackend: AiahBackend = {
        async availability() {
          return { available: true }
        },
        close,
        async languageModel() {
          throw new Error('model init failed')
        },
        name: 'simulator',
      }
      const stderrLines: string[] = []
      const code = await runCli(['summarize'], {
        backend: failingBackend,
        env: {},
        readStdin: async () => 'some text to summarize',
        stderr: line => {
          stderrLines.push(line)
        },
        stdout: () => undefined,
      })
      expect(code).toBe(EXIT_TASK_FAILURE)
      expect(stderrLines.join('\n')).toContain('model init failed')
      expect(close).toHaveBeenCalledTimes(1)
    })
  })
})
