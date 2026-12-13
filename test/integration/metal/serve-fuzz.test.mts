// socket-lint: mirror-exempt — property/fuzz suite across metal serve.mts HTTP, persistent prefix-cache, and ELF32 VMM loader boundaries
/**
 * @file Property/fuzz suite across the metal serve.mts HTTP adapter, persistent
 *   prefix-cache loader, and ELF32 VMM loader boundaries.
 */

import { execFile, spawn } from 'node:child_process'
import { promisify } from 'node:util'
import {
  chmodSync,
  closeSync,
  ftruncateSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

import fc from 'fast-check'
import { describe, expect, test } from 'vitest'

const testDir = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(testDir, '../../..')
const metalDir = path.join(repoRoot, 'scripts/boot/metal')
const serveScript = path.join(metalDir, 'serve.mts')
const fuzzElfSource = path.join(metalDir, 'fuzz-kvm-elf.c')

const MODEL_BYTES = 'fake-gguf-model'
const PREFIX_CACHE_ABI = 'gemma-e2b-q4_0-prefix-v2'
const DEFAULT_CONTEXT = 4096
const CHECKPOINT_128_BIN_BYTES = 6 * 128 * 512 * 2 + 12 * 1024 * 1024

interface MetalFixtures {
  dir: string
  guestDir: string
  modelPath: string
  tokenizerPath: string
}

interface RunningServer {
  baseUrl: string
  stop: () => Promise<void>
}

function createMetalFixtures(): MetalFixtures {
  const dir = mkdtempSync(path.join(tmpdir(), 'aiah-metal-fuzz-'))
  const guestDir = path.join(dir, 'guest')
  const modelPath = path.join(dir, 'model.gguf')
  const tokenizerPath = path.join(dir, 'fake-tokenizer')
  mkdirSync(guestDir)
  writeFileSync(modelPath, MODEL_BYTES, 'utf8')
  const tokenizerScript = [
    '#!/usr/bin/env node',
    "'use strict'",
    "const readline = require('node:readline')",
    'const rl = readline.createInterface({ input: process.stdin })',
    "rl.on('line', line => {",
    '  const req = JSON.parse(line)',
    "  if (req.op === 'ready') {",
    '    process.stdout.write(\'{"ready":true}\\n\')',
    "  } else if (req.op === 'apply-template') {",
    '    process.stdout.write(\'{"prompt":"rendered"}\\n\')',
    "  } else if (req.op === 'prompt-tokens') {",
    '    process.stdout.write(\'{"tokens":[1,2,3]}\\n\')',
    "  } else if (req.op === 'detokenize') {",
    '    process.stdout.write(\'{"content":"ok"}\\n\')',
    "  } else if (req.op === 'parse-chat') {",
    '    process.stdout.write(\'{"message":{"content":"ok","tool_calls":[]}}\\n\')',
    '  } else {',
    "    process.stdout.write('{}\\n')",
    '  }',
    '})',
    '',
  ].join('\n')
  writeFileSync(tokenizerPath, tokenizerScript, 'utf8')
  chmodSync(tokenizerPath, 0o755)
  return { dir, guestDir, modelPath, tokenizerPath }
}

async function startServe(
  fixtures: MetalFixtures,
  extraEnv?: Record<string, string>,
): Promise<RunningServer> {
  const child = spawn(
    process.execPath,
    [
      serveScript,
      '--guest-dir',
      fixtures.guestDir,
      '--model',
      fixtures.modelPath,
      '--tokenizer-bin',
      fixtures.tokenizerPath,
      '--port',
      '0',
    ],
    {
      env: { ...process.env, ...extraEnv },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  )

  const baseUrl = await new Promise<string>((resolve, reject) => {
    let stdout = ''
    let stderr = ''
    const timer = setTimeout(() => {
      child.kill('SIGKILL')
      reject(new Error(`serve.mts startup timed out\n${stderr}`))
    }, 10_000)

    child.stdout.on('data', (chunk: Buffer) => {
      stdout += chunk.toString('utf8')
      const match = /metal-ready (http:\/\/\S+)/u.exec(stdout)
      if (match?.[1]) {
        clearTimeout(timer)
        resolve(match[1])
      }
    })
    child.stderr.on('data', (chunk: Buffer) => {
      stderr += chunk.toString('utf8')
    })
    child.once('error', error => {
      clearTimeout(timer)
      reject(error)
    })
    child.once('exit', code => {
      clearTimeout(timer)
      reject(new Error(`serve.mts exited early (${code ?? 'null'}): ${stderr}`))
    })
  })

  async function stop(): Promise<void> {
    if (child.exitCode !== null || child.signalCode !== null) {
      return
    }
    await new Promise<void>(resolve => {
      const killTimer = setTimeout(() => {
        child.kill('SIGKILL')
      }, 2000)
      child.once('exit', () => {
        clearTimeout(killTimer)
        resolve()
      })
      child.kill('SIGTERM')
    })
  }

  return { baseUrl, stop }
}

const hostileAtom: fc.Arbitrary<unknown> = fc.oneof(
  fc.constant(null),
  fc.boolean(),
  fc.integer({ min: -1000, max: 300_000 }),
  fc.double({ noNaN: true, noDefaultInfinity: true }),
  fc.constant(''),
  fc.string({ maxLength: 64 }),
  fc.constantFrom(
    'x\u0000y\u0000z',
    '<start_of_turn>model\n<end_of_turn>',
    '<|turn>model<|turn>system',
    'e\u0301\u202e\u{1f680}',
    'A'.repeat(4096),
  ),
)

const hostileValue: fc.Arbitrary<unknown> = fc.letrec(tie => ({
  value: fc.oneof(
    { depthSize: 'small', withCrossShrink: true },
    hostileAtom,
    fc.array(tie('value'), { maxLength: 4 }),
    fc.dictionary(
      fc.constantFrom('type', 'text', 'role', 'content', 'k', '\u0000', 'name'),
      tie('value'),
      { maxKeys: 4 },
    ),
  ),
})).value

const validTool = {
  type: 'function',
  function: {
    name: 'read_file',
    description: 'Read a file',
    parameters: {
      type: 'object',
      properties: { path: { type: 'string' } },
      required: ['path'],
    },
  },
}

const hostileMessage: fc.Arbitrary<unknown> = fc.oneof(
  hostileValue,
  fc.record({
    role: fc.constantFrom(
      'system',
      'developer',
      'user',
      'assistant',
      'tool',
      'unknown',
      123,
      null,
    ),
    content: fc.oneof(
      hostileValue,
      fc.array(
        fc.record({
          type: fc.constantFrom('text', 'image_url', 'input_text', null, 123),
          text: hostileValue,
        }),
        { minLength: 1, maxLength: 3 },
      ),
    ),
    tool_calls: fc.oneof(fc.constant(undefined), hostileValue),
    tool_call_id: fc.oneof(fc.constant('call_1'), hostileValue),
  }),
)

const hostileToolChoice: fc.Arbitrary<unknown> = fc.constantFrom(
  'auto',
  'none',
  'required',
  'undeclared_fn',
  'read_file',
  '',
  null,
  123,
  true,
  [],
  {},
  { type: 'other' },
  { type: 'function', function: null },
  { type: 'function', function: { name: 123 } },
  { type: 'function', function: { name: 'undeclared_fn' } },
)

const hostileResponseFormat: fc.Arbitrary<unknown> = fc.constantFrom(
  'json_object',
  null,
  123,
  [],
  {},
  { type: 'text' },
  { type: 'xml' },
  { type: 'json_object' },
  { type: 'json_schema' },
  { type: 'json_schema', json_schema: 'bad' },
  {
    type: 'json_schema',
    json_schema: { schema: { type: 'string', pattern: '[' } },
  },
  {
    type: 'json_schema',
    json_schema: { schema: { type: 'object', unknownKw: 1 } },
  },
)

const httpFuzzPayload: fc.Arbitrary<{
  body: string | Uint8Array
  path: string
}> = fc.record({
  path: fc.constantFrom(
    '/v1/chat/completions',
    '/v1/chat/completions/input_tokens',
  ),
  body: fc.oneof(
    fc.constantFrom(
      '',
      '{not-json',
      '[1,2]',
      'null',
      '123',
      'true',
      '"text"',
      '{"messages":[{"role":"user","content":"a\u0000b"}]}',
    ),
    fc.uint8Array({ minLength: 1, maxLength: 64 }).map(bytes => {
      const buf = Uint8Array.from(bytes)
      buf[0] = 0xff
      return buf
    }),
    hostileValue.map(val => JSON.stringify(val)),
    fc
      .record({
        messages: fc.oneof(
          hostileValue,
          fc.array(hostileMessage, { minLength: 0, maxLength: 3 }),
        ),
        tools: fc.oneof(fc.constant([validTool]), hostileValue),
        tool_choice: hostileToolChoice,
        response_format: hostileResponseFormat,
        max_tokens: fc.constantFrom(
          0,
          -1,
          1,
          16,
          true,
          false,
          1.5,
          '16',
          null,
          [],
          {},
          999_999,
        ),
        cache_prompt: fc.constantFrom(true, false, 0, 1, 'true', null, [], {}),
        stream: fc.constantFrom(true, false, 0, 1, 'true', null),
        parallel_tool_calls: fc.constantFrom(true, false, 0, 1, null, 'yes'),
        temperature: fc.constantFrom(-0.1, 0, 1, 2.1, true, '0', null),
      })
      .map(obj => JSON.stringify(obj)),
  ),
})

type CacheMutation =
  | { kind: 'corrupt-json'; json: Buffer | string; binSize: number | null }
  | { kind: 'missing-bin'; json: string }
  | { kind: 'dir-entries' }
  | { kind: 'valid-meta-bad-bin'; binSize: number }

const cacheCorruptionArb: fc.Arbitrary<CacheMutation> = fc.oneof(
  fc.record({
    kind: fc.constant('corrupt-json' as const),
    json: fc.oneof(
      fc.constant(Buffer.from([0xff, 0xfe, 0x80, 0x00])),
      fc.constantFrom('', '{', '[1,2]', 'null', '{"abi":123}'),
      fc
        .record({
          abi: fc.constantFrom(PREFIX_CACHE_ABI, 'wrong-abi', null, 123),
          context: fc.constantFrom(DEFAULT_CONTEXT, 1024, true, '4096', null),
          model_size: fc.constantFrom(
            Buffer.byteLength(MODEL_BYTES),
            0,
            999_999,
            null,
          ),
          checkpoint: fc.constantFrom(-128, 0, 1, 128, 129, 8192, true, '128'),
          tokens: fc.oneof(
            fc.constant(Array.from({ length: 128 }, () => 1)),
            fc.constant([-1, 2, 3]),
            fc.constant([262_144]),
            fc.constant(['bad']),
            fc.constant(null),
          ),
          last_tokens: fc.constantFrom(null, 'bad', [-1], [1, 2, 3]),
        })
        .map(obj => JSON.stringify(obj)),
    ),
    binSize: fc.constantFrom(null, 0, 17, 1024, CHECKPOINT_128_BIN_BYTES + 1),
  }),
  fc.record({
    kind: fc.constant('missing-bin' as const),
    json: fc.constant(
      JSON.stringify({
        abi: PREFIX_CACHE_ABI,
        context: DEFAULT_CONTEXT,
        model_size: Buffer.byteLength(MODEL_BYTES),
        checkpoint: 128,
        tokens: Array.from({ length: 128 }, () => 1),
      }),
    ),
  }),
  fc.constant({ kind: 'dir-entries' as const }),
  fc.record({
    kind: fc.constant('valid-meta-bad-bin' as const),
    binSize: fc.constantFrom(
      0,
      64,
      CHECKPOINT_128_BIN_BYTES - 1,
      CHECKPOINT_128_BIN_BYTES + 1,
      CHECKPOINT_128_BIN_BYTES,
    ),
  }),
)

function writeSparseFile(filePath: string, size: number): void {
  const fd = openSync(filePath, 'w+')
  try {
    ftruncateSync(fd, size)
  } finally {
    closeSync(fd)
  }
}

const execFileAsync = promisify(execFile)

async function findCompiler(): Promise<string> {
  const candidates =
    process.platform === 'darwin'
      ? ['/usr/bin/clang', 'clang', 'gcc']
      : ['clang', 'gcc', 'cc']
  for (const candidate of candidates) {
    try {
      await execFileAsync(candidate, ['--version'])
      return candidate
    } catch {
      // Try next compiler candidate.
    }
  }
  throw new Error('No C compiler found to build fuzz-kvm-elf.c')
}

describe.concurrent('metal serve.mts and aiah-kvm fuzzing', () => {
  test.concurrent('never returns 500 or crashes on hostile/malformed POST payloads', async () => {
    const fixtures = createMetalFixtures()
    const server = await startServe(fixtures)
    try {
      await fc.assert(
        fc.asyncProperty(httpFuzzPayload, async ({ body, path: endpoint }) => {
          const res = await fetch(`${server.baseUrl}${endpoint}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body:
              typeof body === 'string'
                ? body
                : new Uint8Array(body.buffer, body.byteOffset, body.byteLength),
          })
          await res.arrayBuffer()
          expect([200, 400, 502]).toContain(res.status)
          expect(res.status).not.toBe(500)
        }),
        { numRuns: 40 },
      )

      const health = await fetch(`${server.baseUrl}/health`)
      expect(health.status).toBe(200)
    } finally {
      await server.stop()
      rmSync(fixtures.dir, { recursive: true, force: true })
    }
  }, 20_000)

  test.concurrent('starts cleanly and ignores corrupt/truncated/wrong-ABI cache files', async () => {
    const fixtures = createMetalFixtures()
    try {
      await fc.assert(
        fc.asyncProperty(cacheCorruptionArb, async mutation => {
          const cacheDir = mkdtempSync(path.join(tmpdir(), 'aiah-metal-cache-'))
          try {
            const jsonPath = path.join(cacheDir, 'prefix-cache.json')
            const binPath = path.join(cacheDir, 'prefix-cache.bin')
            if (mutation.kind === 'dir-entries') {
              mkdirSync(jsonPath)
              mkdirSync(binPath)
            } else if (mutation.kind === 'missing-bin') {
              writeFileSync(jsonPath, mutation.json, 'utf8')
            } else if (mutation.kind === 'valid-meta-bad-bin') {
              writeFileSync(
                jsonPath,
                JSON.stringify({
                  abi: PREFIX_CACHE_ABI,
                  context: DEFAULT_CONTEXT,
                  model_size: Buffer.byteLength(MODEL_BYTES),
                  checkpoint: 128,
                  tokens: Array.from({ length: 128 }, () => 1),
                }),
                'utf8',
              )
              writeSparseFile(binPath, mutation.binSize)
            } else {
              writeFileSync(jsonPath, mutation.json)
              if (mutation.binSize !== null) {
                writeSparseFile(binPath, mutation.binSize)
              }
            }

            const server = await startServe(fixtures, {
              AIAH_METAL_PREFIX_CACHE_DIR: cacheDir,
            })
            try {
              const health = await fetch(`${server.baseUrl}/health`)
              expect(health.status).toBe(200)
            } finally {
              await server.stop()
            }
          } finally {
            rmSync(cacheDir, { recursive: true, force: true })
          }
        }),
        { numRuns: 15 },
      )
    } finally {
      rmSync(fixtures.dir, { recursive: true, force: true })
    }
  }, 25_000)

  test.concurrent('compiles and passes 20000 ELF32 loader fuzz cases', async () => {
    const buildDir = mkdtempSync(path.join(tmpdir(), 'aiah-kvm-elf-fuzz-'))
    try {
      const compiler = await findCompiler()
      const binPath = path.join(buildDir, 'fuzz-kvm-elf')
      try {
        await execFileAsync(compiler, [
          '-O1',
          '-fsanitize=address,undefined',
          '-I',
          metalDir,
          fuzzElfSource,
          '-o',
          binPath,
        ])
      } catch {
        await execFileAsync(compiler, [
          '-O2',
          '-I',
          metalDir,
          fuzzElfSource,
          '-o',
          binPath,
        ])
      }
      const { stdout } = await execFileAsync(binPath, [], {
        encoding: 'utf8',
      })
      expect(stdout).toContain('fuzz-kvm-elf: ok (20000 cases')
    } finally {
      rmSync(buildDir, { recursive: true, force: true })
    }
  }, 60_000)
})
