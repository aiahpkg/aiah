import { mkdtemp, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import nock from 'nock'
import { describe, expect, it } from 'vitest'

import { createSimulatorBackend } from '../../../../src/backends/simulator.mts'
import {
  closeBackend,
  runCli,
  truncateForLog,
  withTimeout,
} from '../../../../src/cli/run.mts'
import type { AiahBackend } from '../../../../src/backends/types.mts'
import type { SessionLike } from '../../../../src/types.mts'

interface Capture {
  lines: string[]
  text: () => string
  write: (line: string) => void
}

function createCapture(): Capture {
  const lines: string[] = []
  return {
    lines,
    text: () => lines.join('\n'),
    write: (line: string) => {
      lines.push(line)
    },
  }
}

function createUnavailableBackend(reason: string): AiahBackend {
  return {
    async availability() {
      return { available: false, reason }
    },
    async languageModel() {
      throw new Error('unavailable backend has no language model')
    },
    name: 'llama-server',
  }
}

function createHangingBackend(): AiahBackend {
  const session: SessionLike = {
    prompt: messages =>
      messages[0]?.content.startsWith('What model are you?')
        ? Promise.resolve('simulator')
        : new Promise<string>(() => {}),
    promptStreaming: () =>
      (async function* generate(): AsyncGenerator<string> {})(),
  }
  return {
    async availability() {
      return { available: true }
    },
    async languageModel() {
      return {
        availability: async () => 'available',
        create: async () => session,
      }
    },
    name: 'simulator',
  }
}

function createTriageBackend(): AiahBackend {
  return createSimulatorBackend({
    fallback: 'no rule matched',
    rules: [
      {
        response:
          '{"sentences":["There are 2 critical and 5 high findings."],"topConcern":"critical"}',
        when: text => text.includes('Critical: 2'),
      },
    ],
  })
}

describe('runCli', () => {
  it.each([true, false])(
    'uses the command environment and reports invalid backend configuration (valid: %s)',
    async valid => {
      const url = 'http://127.0.0.1:8414'
      const health = valid
        ? nock(url).get('/health').reply(200, { status: 'ok' })
        : undefined
      const stdout = createCapture()
      await expect(
        runCli(['backends'], {
          env: {
            AIAH_LLAMA_URL: valid ? url : 'invalid-url',
            AIAH_APPLE_FM_SHIM: '/fixture/missing-apple-shim',
          },
          stdout: stdout.write,
        }),
      ).resolves.toBe(0)
      const { backends } = JSON.parse(stdout.text()) as {
        backends: Array<{ name: string; available: boolean; reason?: string }>
      }
      expect(backends.find(row => row.name === 'llama-server')).toMatchObject({
        available: valid,
      })
      expect(backends.find(row => row.name === 'simulator')?.available).toBe(
        true,
      )
      if (health !== undefined) {
        expect(health.isDone()).toBe(true)
      }
    },
  )
  it('runs triage through an available backend and prints parsed JSON', async () => {
    const stdout = createCapture()
    const stderr = createCapture()
    const code = await runCli(['triage'], {
      backend: createTriageBackend(),
      env: {},
      readStdin: async () => 'Critical: 2\nHigh: 5\nMedium: 1\nLow: 4',
      stderr: stderr.write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    const parsed = JSON.parse(stdout.lines[0]!) as {
      sentences: string[]
      topConcern: string
    }
    expect(parsed.topConcern).toBe('critical')
    expect(parsed.sentences[0]).toContain('critical')
  })

  it('prints the raw reply with --raw', async () => {
    const stdout = createCapture()
    const code = await runCli(['triage', '--raw'], {
      backend: createTriageBackend(),
      env: {},
      readStdin: async () => 'Critical: 2',
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    expect(stdout.lines[0]).toContain('"topConcern":"critical"')
  })

  it('runs commit-msg through a canned backend', async () => {
    const stdout = createCapture()
    const code = await runCli(['commit-msg'], {
      backend: createSimulatorBackend({
        fallback: '{"subject":"chore: fallback"}',
        rules: [
          {
            response: '{"subject":"fix(parse): handle empty input"}',
            when: text => text.includes('diff --git'),
          },
        ],
      }),
      env: {},
      readStdin: async () => 'diff --git a/parse.js b/parse.js',
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    expect(JSON.parse(stdout.lines[0]!)).toEqual({
      subject: 'fix(parse): handle empty input',
    })
  })

  it('exits 69 with provisioning help when no backend is available', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage'], {
      backend: createUnavailableBackend('engine offline'),
      env: {},
      readStdin: async () => 'Critical: 2',
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(69)
    expect(stderr.text()).toContain('engine offline')
    expect(stderr.text()).toContain('Provisioning:')
    expect(stderr.text()).toContain('AIAH_LLAMA_URL')
    expect(stderr.text()).toContain('clean-skip signal')
  })

  it('exits 1 with a loud budget message when the prompt times out', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage', '--timeout', '50'], {
      backend: createHangingBackend(),
      env: {},
      readStdin: async () => 'Critical: 2',
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(1)
    expect(stderr.text()).toContain('did not finish within 50ms')
    expect(stderr.text()).toContain('AIAH_TIMEOUT_MS')
  })

  it('reads the timeout from AIAH_TIMEOUT_MS', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage'], {
      backend: createHangingBackend(),
      env: { AIAH_TIMEOUT_MS: '60' },
      readStdin: async () => 'Critical: 2',
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(1)
    expect(stderr.text()).toContain('did not finish within 60ms')
  })

  it('rejects an invalid AIAH_TIMEOUT_MS as a usage error', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage'], {
      backend: createTriageBackend(),
      env: { AIAH_TIMEOUT_MS: 'soon' },
      readStdin: async () => 'Critical: 2',
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(2)
    expect(stderr.text()).toContain('AIAH_TIMEOUT_MS')
  })

  it('exits 1 when the reply fails validation', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage'], {
      backend: createSimulatorBackend({ fallback: '{"sentences":"prose"}' }),
      env: {},
      readStdin: async () => 'Critical: 2',
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(1)
    expect(stderr.text()).toContain('failed validation')
    expect(stderr.text()).toContain('raw reply:')
  })

  it('exits 2 on usage errors and prints usage', async () => {
    const stderr = createCapture()
    const code = await runCli(['deploy'], {
      env: {},
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(2)
    expect(stderr.text()).toContain('unknown command')
    expect(stderr.text()).toContain('Usage: aiah')
  })

  it('exits 2 when no command is given', async () => {
    const stderr = createCapture()
    const code = await runCli([], {
      env: {},
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(2)
    expect(stderr.text()).toContain('no command given')
  })

  it('exits 2 when the input is empty', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage'], {
      backend: createTriageBackend(),
      env: {},
      readStdin: async () => '   ',
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(2)
    expect(stderr.text()).toContain('input is empty')
  })

  it('exits 2 when --input names a missing file', async () => {
    const stderr = createCapture()
    const code = await runCli(['triage', '--input', 'no/such/file.txt'], {
      backend: createTriageBackend(),
      env: {},
      stderr: stderr.write,
      stdout: createCapture().write,
    })
    expect(code).toBe(2)
    expect(stderr.text()).toContain('cannot read --input')
  })

  it('prints usage on --help and exits 0', async () => {
    const stdout = createCapture()
    const code = await runCli(['--help'], {
      env: {},
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    expect(stdout.text()).toContain('Usage: aiah')
  })

  it('lists availability per backend for the backends command', async () => {
    const stdout = createCapture()
    const code = await runCli(['backends'], {
      env: {},
      probeBackends: [
        createTriageBackend(),
        createUnavailableBackend('engine offline'),
      ],
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    const parsed = JSON.parse(stdout.text()) as {
      backends: Array<{
        available: boolean
        name: string
        reason?: string | undefined
      }>
    }
    expect(parsed.backends).toHaveLength(2)
    expect(parsed.backends[0]).toEqual({ available: true, name: 'simulator' })
    expect(parsed.backends[1]).toEqual({
      available: false,
      name: 'llama-server',
      reason: 'engine offline',
    })
  })

  it('exits 69 from the backends command when nothing is available', async () => {
    const stdout = createCapture()
    const code = await runCli(['backends'], {
      env: {},
      probeBackends: [createUnavailableBackend('engine offline')],
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(69)
  })

  it('honors AIAH_BACKEND from the injected env', async () => {
    const stdout = createCapture()
    const code = await runCli(['triage'], {
      env: { AIAH_BACKEND: 'simulator' },
      readStdin: async () => 'Critical: 2',
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(1)
  })
})

describe('runCli input and diagnostics', () => {
  it('reads input from a --input file', async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), 'aiah-cli-input-'))
    const file = path.join(dir, 'alerts.txt')
    await writeFile(file, 'Critical: 2\nHigh: 5')
    const stdout = createCapture()
    const code = await runCli(['triage', '--input', file], {
      backend: createTriageBackend(),
      env: {},
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    expect(JSON.parse(stdout.lines[0]!)).toHaveProperty('topConcern')
  })

  it('reports availability probe failures per backend', async () => {
    const throwing: AiahBackend = {
      async availability(): Promise<never> {
        throw new Error('probe exploded')
      },
      async languageModel() {
        throw new Error('n/a')
      },
      name: 'llama-server',
    }
    const stdout = createCapture()
    const code = await runCli(['backends'], {
      env: {},
      probeBackends: [throwing],
      stderr: createCapture().write,
      stdout: stdout.write,
    })
    expect(code).toBe(69)
    const parsed = JSON.parse(stdout.text()) as {
      backends: Array<{ available: boolean; reason?: string | undefined }>
    }
    expect(parsed.backends[0]?.reason).toContain('probe exploded')
  })

  it('falls back to the default logger sinks and reports no command', async () => {
    const code = await runCli([])
    expect(code).toBe(2)
  })

  it('rejects a TTY with no input source as a usage error', async () => {
    const wasTty = process.stdin.isTTY
    Object.defineProperty(process.stdin, 'isTTY', {
      configurable: true,
      value: true,
    })
    try {
      const stderr = createCapture()
      const code = await runCli(['triage'], {
        backend: createTriageBackend(),
        env: {},
        stderr: stderr.write,
        stdout: createCapture().write,
      })
      expect(code).toBe(2)
      expect(stderr.text()).toContain('nothing to read')
    } finally {
      Object.defineProperty(process.stdin, 'isTTY', {
        configurable: true,
        value: wasTty,
      })
    }
  })

  it('titles text offline via aiah title without any LLM backend', async () => {
    const stdout = createCapture()
    const stderr = createCapture()
    const code = await runCli(['title', '--max-length', '30'], {
      env: {},
      readStdin: async () =>
        'Show me all users who signed up last week but never placed an order',
      stderr: stderr.write,
      stdout: stdout.write,
    })
    expect(code).toBe(0)
    const payload = JSON.parse(stdout.text()) as { title: string }
    expect(payload.title.length).toBeGreaterThan(0)
    expect(payload.title.length).toBeLessThanOrEqual(30)

    const rawOut = createCapture()
    const rawCode = await runCli(['title', '--raw'], {
      env: {},
      readStdin: async () =>
        'Can you explain how the server replays chats to the window?',
      stderr: createCapture().write,
      stdout: rawOut.write,
    })
    expect(rawCode).toBe(0)
    expect(rawOut.text().trim()).toBe(
      'How the server replays chats to the window',
    )

    const emptyErr = createCapture()
    expect(
      await runCli(['title'], {
        env: {},
        readStdin: async () => '   ',
        stderr: emptyErr.write,
        stdout: createCapture().write,
      }),
    ).toBe(2)
    expect(emptyErr.text()).toContain('input is empty')

    const missingErr = createCapture()
    expect(
      await runCli(['title', '--input', 'no/such/title-input.txt'], {
        env: {},
        stderr: missingErr.write,
        stdout: createCapture().write,
      }),
    ).toBe(2)
    expect(missingErr.text()).toContain('cannot read --input')
  })
})

describe('closeBackend', () => {
  it('tolerates an undefined backend', async () => {
    await expect(closeBackend(undefined)).resolves.toBeUndefined()
  })

  it('swallows a rejecting close', async () => {
    const backend = {
      async close(): Promise<void> {
        throw new Error('close failed')
      },
    } as unknown as AiahBackend
    await expect(closeBackend(backend)).resolves.toBeUndefined()
  })

  it('awaits a resolving close', async () => {
    let closed = false
    const backend = {
      async close(): Promise<void> {
        closed = true
      },
    } as unknown as AiahBackend
    await closeBackend(backend)
    expect(closed).toBe(true)
  })
})

describe('truncateForLog', () => {
  it('returns short values unchanged', () => {
    expect(truncateForLog('short')).toBe('short')
  })

  it('truncates and appends an ellipsis past the limit', () => {
    const truncated = truncateForLog('x'.repeat(500))
    expect(truncated.endsWith('…')).toBe(true)
    expect(truncated).toHaveLength(401)
  })
})

describe('withTimeout', () => {
  it('resolves when the promise beats the budget', async () => {
    const value = await withTimeout(Promise.resolve('fast'), 1000, 'the test')
    expect(value).toBe('fast')
  })

  it('rejects with CliTimeoutError when the budget is blown', async () => {
    await expect(
      withTimeout(new Promise<string>(() => {}), 20, 'the test'),
    ).rejects.toThrow(/did not finish within 20ms/)
  })

  it('wraps a non-Error rejection as an Error', async () => {
    await expect(
      withTimeout(Promise.reject('plain string'), 1000, 'the test'),
    ).rejects.toThrow('plain string')
  })
})
