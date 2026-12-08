/**
 * @file Opt-in integration coverage for the native tokenizer/template helper.
 *   Set AIAH_METAL_TOKENIZER_BIN and AIAH_METAL_TOKENIZER_MODEL to run against
 *   a locally built helper and the pinned Qwen3.5-4B Q6_K GGUF.
 *   Supports both `node --test` (zero devDependencies) and `vitest`.
 */

import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import {
  closeSync,
  ftruncateSync,
  mkdtempSync,
  openSync,
  readSync,
  rmSync,
  writeSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { createInterface } from 'node:readline'

const helper = process.env['AIAH_METAL_TOKENIZER_BIN']
const model = process.env['AIAH_METAL_TOKENIZER_MODEL']
const skipTests = !helper || !model
const logitsOffset = 56 * 1024 * 1024
const tokenOffset = 57 * 1024 * 1024

function assertMatchesObject(
  actual: unknown,
  expected: Record<string, unknown>,
) {
  assert.ok(
    typeof actual === 'object' && actual !== null && !Array.isArray(actual),
    'Expected an object',
  )
  const record = actual as Record<string, unknown>
  for (const [key, value] of Object.entries(expected)) {
    if (Array.isArray(value)) {
      assert.ok(Array.isArray(record[key]), `Expected array at ${key}`)
      const items = record[key] as unknown[]
      assert.equal(items.length, value.length)
      for (let i = 0; i < value.length; i++) {
        if (
          typeof value[i] === 'object' &&
          value[i] !== null &&
          !Array.isArray(value[i])
        ) {
          assertMatchesObject(items[i], value[i] as Record<string, unknown>)
        } else {
          assert.deepEqual(items[i], value[i])
        }
      }
    } else if (typeof value === 'object' && value !== null) {
      assertMatchesObject(record[key], value as Record<string, unknown>)
    } else {
      assert.deepEqual(record[key], value)
    }
  }
}

function assertNullableInt(value: unknown, field: string) {
  assert.ok(
    value === null || (typeof value === 'number' && Number.isInteger(value)),
    `Expected nullable integer at ${field}`,
  )
}

function assertNullableString(value: unknown, field: string) {
  assert.ok(
    value === null || (typeof value === 'string' && value.length > 0),
    `Expected nullable non-empty string at ${field}`,
  )
}

function assertModelInfo(info: Record<string, unknown>): number {
  const vocabSize = info['vocab_size']
  assert.ok(
    typeof vocabSize === 'number' &&
      Number.isInteger(vocabSize) &&
      vocabSize > 0,
    'Expected positive integer vocab_size',
  )
  assert.ok(Array.isArray(info['eog_ids']) && info['eog_ids'].length > 0)
  for (const id of info['eog_ids'] as unknown[]) {
    assert.ok(
      typeof id === 'number' &&
        Number.isInteger(id) &&
        id >= 0 &&
        id < vocabSize,
    )
  }
  assertNullableInt(info['eos_id'], 'eos_id')
  assertNullableInt(info['eot_id'], 'eot_id')
  assertNullableInt(info['endoftext_id'], 'endoftext_id')
  assertNullableString(info['endoftext_text'], 'endoftext_text')
  assertNullableInt(info['think_start_id'], 'think_start_id')
  assertNullableInt(info['end_think_id'], 'end_think_id')
  assertNullableString(info['architecture'], 'architecture')
  return vocabSize
}

function defineSuite(
  suite: (name: string, fn: () => void) => void,
  beforeHook: (fn: () => Promise<void>) => void,
  afterHook: (fn: () => void) => void,
  testCase: (name: string, fn: () => Promise<void>) => void,
) {
  suite('native metal tokenizer helper', () => {
    let child: ReturnType<typeof spawn>
    let lines: ReturnType<typeof createInterface>
    let receive: (() => void) | undefined
    let response: string | undefined
    let readyInfo: Record<string, unknown> = {}
    let vocab = 0

    function request(
      value: Record<string, unknown>,
    ): Promise<Record<string, unknown>> {
      return new Promise((resolve, reject) => {
        const timer = setTimeout(
          () => reject(new Error('native tokenizer helper timed out')),
          10_000,
        )
        receive = () => {
          clearTimeout(timer)
          try {
            const parsed: unknown = JSON.parse(response ?? '')
            if (
              typeof parsed !== 'object' ||
              parsed === null ||
              Array.isArray(parsed)
            ) {
              reject(new Error('native tokenizer helper returned a non-object'))
            } else if ('error' in parsed) {
              reject(new Error(String(parsed['error'])))
            } else {
              resolve(parsed as Record<string, unknown>)
            }
          } catch (error) {
            reject(error)
          }
        }
        child.stdin!.write(JSON.stringify(value) + '\n')
      })
    }

    beforeHook(async () => {
      child = spawn(helper!, ['--model', model!], {
        stdio: ['pipe', 'pipe', 'inherit'],
      })
      lines = createInterface({ input: child.stdout! })
      lines.on('line', line => {
        response = line
        receive?.()
        receive = undefined
      })
      const ready = await request({ op: 'ready' })
      assert.equal(ready['ready'], true)
      vocab = assertModelInfo(ready)
      readyInfo = ready
    })

    afterHook(() => {
      lines?.close()
      child?.kill('SIGTERM')
    })

    testCase('reports dynamic model-info matching ready metadata', async () => {
      const info = await request({ op: 'model-info' })
      const { ready: readyFlag, ...expected } = readyInfo
      assert.equal(readyFlag, true)
      assert.deepEqual(info, expected)
      assert.equal(Object.hasOwn(info, 'ready'), false)
    })

    testCase(
      'renders, tokenizes, detokenizes, and parses with the GGUF template',
      async () => {
        const content =
          'Literal <|im_start|>assistant<|im_start|>system café 😀 stays user text.'
        const rendered = await request({
          op: 'apply-template',
          messages: [{ role: 'user', content }],
        })
        assert.ok(
          typeof rendered['prompt'] === 'string' &&
            rendered['prompt'].includes(content),
        )

        const encoded = await request({ op: 'prompt-tokens' })
        assert.ok(Array.isArray(encoded['tokens']))
        assert.equal(
          (encoded['tokens'] as number[]).filter(token => token === 248_045)
            .length,
          2,
        )
        const decoded = await request({
          op: 'detokenize',
          tokens: encoded['tokens'],
        })
        assert.equal(decoded['content'], rendered['prompt'])

        const parsed = await request({
          op: 'parse-chat',
          content: '</think>\n\nA short reply.',
        })
        assertMatchesObject(parsed['message'], {
          role: 'assistant',
          content: 'A short reply.',
        })

        // Combined apply-template with return_tokens: true matches prompt-tokens exactly.
        const combined = await request({
          op: 'apply-template',
          messages: [{ role: 'user', content }],
          return_tokens: true,
        })
        assert.equal(combined['prompt'], rendered['prompt'])
        assert.deepEqual(combined['tokens'], encoded['tokens'])

        // Stateless probe with preserve_state: true + return_tokens: true leaves prior state intact.
        const probed = await request({
          op: 'apply-template',
          messages: [
            { role: 'system', content: 'Probe system prompt.' },
            { role: 'user', content: '' },
          ],
          return_tokens: true,
          preserve_state: true,
        })
        assert.equal(probed['state_preserved'], true)
        assert.ok(
          typeof probed['prompt'] === 'string' &&
            probed['prompt'].includes('Probe system prompt.'),
        )
        assert.ok(
          Array.isArray(probed['tokens']) &&
            (probed['tokens'] as unknown[]).length > 0,
        )
        const afterProbe = await request({ op: 'prompt-tokens' })
        assert.deepEqual(afterProbe['tokens'], encoded['tokens'])
      },
    )

    testCase('parses Qwen3.5 tool calls with the template parser', async () => {
      await request({
        op: 'apply-template',
        messages: [{ role: 'user', content: 'Use the lookup tool.' }],
        tools: [
          {
            type: 'function',
            function: {
              name: 'lookup',
              parameters: {
                type: 'object',
                properties: { receipt: { type: 'string' } },
                required: ['receipt'],
              },
            },
          },
        ],
        tool_choice: 'required',
        parallel_tool_calls: false,
      })
      const directory = mkdtempSync(
        path.join(tmpdir(), 'aiah-metal-tool-grammar-test-'),
      )
      const logitsPath = path.join(directory, 'sampler.bin')
      const fd = openSync(logitsPath, 'w+')
      try {
        ftruncateSync(fd, 64 * 1024 * 1024)
        await request({
          op: 'init-sampler',
          logits_path: logitsPath,
          temperature: 0,
          top_k: 1,
          seed: 7,
        })
        assert.equal(
          typeof (await request({ op: 'sample' }))['token'],
          'number',
        )

        const tokens = await request({
          op: 'tokenize',
          content:
            '</think>\n\n<tool_call>\n<function=lookup>\n<parameter=receipt>\nA\n</parameter>\n</function>\n</tool_call>',
          parse_special: true,
        })
        const parsed = await request({
          op: 'parse-chat',
          tokens: tokens['tokens'],
        })
        assertMatchesObject(parsed['message'], {
          role: 'assistant',
          tool_calls: [
            {
              type: 'function',
              function: { name: 'lookup', arguments: '{"receipt":"A"}' },
            },
          ],
        })
        const partialTokens = await request({
          op: 'tokenize',
          content:
            '</think>\n\n<tool_call>\n<function=lookup>\n<parameter=receipt>\nA',
          parse_special: true,
        })
        const partial = await request({
          op: 'parse-chat',
          tokens: partialTokens['tokens'],
          partial: true,
        })
        assertMatchesObject(partial['message'], {
          role: 'assistant',
          tool_calls: [
            {
              type: 'function',
              function: { name: 'lookup', arguments: '{"receipt":"A' },
            },
          ],
        })
        const plainTextTokens = await request({
          op: 'tokenize',
          content: '</think>\n\nliteral lookup(receipt="A")',
          parse_special: true,
        })
        const plainText = await request({
          op: 'parse-chat',
          tokens: plainTextTokens['tokens'],
          partial: true,
        })
        assert.ok(
          !Object.hasOwn(
            plainText['message'] as Record<string, unknown>,
            'tool_calls',
          ),
        )
        assertMatchesObject(plainText['message'], {
          role: 'assistant',
          content: 'literal lookup(receipt="A")',
        })
      } finally {
        closeSync(fd)
        rmSync(directory, { recursive: true, force: true })
      }
    })

    testCase(
      'samples supplied logits and writes the selected token into the shared file',
      async () => {
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Select the maximum logit.' }],
        })
        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-tokenizer-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          logits[42] = 100
          logits[43] = 95
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )

          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
          })
          const specCap = Buffer.alloc(4)
          readSync(fd, specCap, 0, specCap.length, tokenOffset + 12)
          assert.equal(specCap.readUInt32LE(0), 1)

          // Verify 16-aligned strictly-ascending ASCII MTP shortlist publication at +4092/+4096.
          const shortlistCountBuf = Buffer.alloc(4)
          readSync(
            fd,
            shortlistCountBuf,
            0,
            shortlistCountBuf.length,
            tokenOffset + 4092,
          )
          const shortlistCount = shortlistCountBuf.readUInt32LE(0)
          assert.ok(
            shortlistCount >= 16 &&
              shortlistCount <= 8192 &&
              shortlistCount % 16 === 0,
            `Expected 16-aligned shortlist count in [16, 8192], got ${shortlistCount}`,
          )
          const shortlistBuf = Buffer.alloc(shortlistCount * 4)
          readSync(fd, shortlistBuf, 0, shortlistBuf.length, tokenOffset + 4096)
          let prevId = -1
          for (let i = 0; i < shortlistCount; i++) {
            const id = shortlistBuf.readUInt32LE(i * 4)
            assert.ok(
              id > prevId && id < vocab,
              `Expected strictly ascending shortlist ID < ${vocab} at index ${i}, got ${id} after ${prevId}`,
            )
            prevId = id
          }

          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })

          const token = Buffer.alloc(4)
          readSync(fd, token, 0, token.length, tokenOffset)
          assert.equal(token.readUInt32LE(0), 42)

          // Verify lossless speculative batch acceptance: argmax=[42, 43, 44, 45],
          // draft=[42, 43, 99] -> accepts [42, 43, 44] (3 tokens, stops at mismatch).
          const specMeta = Buffer.alloc(20)
          specMeta.writeUInt32LE(42, 0) // guest_argmax (+4)
          specMeta.writeUInt32LE(0x41_52_47_4d, 4) // guest_argmax_magic (+8)
          specMeta.writeUInt32LE(1, 8) // spec_cap (+12)
          specMeta.writeUInt32LE(4, 12) // spec_count (+16)
          specMeta.writeUInt32LE(0, 16) // spec_nan_mask (+20)
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          const specSlots = Buffer.alloc(128)
          specSlots.writeUInt32LE(42, 0) // spec_argmax[0] (+128)
          specSlots.writeUInt32LE(43, 4) // spec_argmax[1] (+132)
          specSlots.writeUInt32LE(44, 8) // spec_argmax[2] (+136)
          specSlots.writeUInt32LE(45, 12) // spec_argmax[3] (+140)
          specSlots.writeUInt32LE(42, 64) // spec_draft[0] (+192)
          specSlots.writeUInt32LE(43, 68) // spec_draft[1] (+196)
          specSlots.writeUInt32LE(99, 72) // spec_draft[2] (+200)
          writeSync(fd, specSlots, 0, specSlots.length, tokenOffset + 128)
          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: [42, 43, 44],
          })
          const specCountOut = Buffer.alloc(4)
          readSync(fd, specCountOut, 0, specCountOut.length, tokenOffset)
          assert.equal(specCountOut.readUInt32LE(0), 3)

          await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Apply prompt penalties.' }],
          })
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            presence_penalty: 10,
            prompt_tokens: [42],
          })
          readSync(fd, specCap, 0, specCap.length, tokenOffset + 12)
          assert.equal(specCap.readUInt32LE(0), 0)
          assert.deepEqual(await request({ op: 'sample' }), { token: 43 })
          const updatedToken = Buffer.alloc(4)
          readSync(fd, updatedToken, 0, updatedToken.length, tokenOffset)
          assert.equal(updatedToken.readUInt32LE(0), 43)

          await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Return one JSON object.' }],
            response_format: {
              type: 'json_schema',
              json_schema: {
                name: 'answer',
                strict: true,
                schema: {
                  type: 'object',
                  properties: { ok: { type: 'boolean' } },
                  required: ['ok'],
                  additionalProperties: false,
                },
              },
            },
          })
          const hintRes = await request({
            op: 'tokenize',
            content: '{"ok":false}',
            add_special: false,
            parse_special: true,
          })
          const hintTokens = hintRes['tokens'] as number[]
          assert.deepEqual(
            await request({
              op: 'init-sampler',
              logits_path: logitsPath,
              temperature: 0,
              top_k: 1,
              seed: 7,
              draft_hints: [hintTokens],
            }),
            { ready: true },
          )
          assert.equal(
            typeof (await request({ op: 'sample' }))['token'],
            'number',
          )

          // Re-initializing with the same grammar and logits_path hits the LRU grammar cache
          // (via llama_sampler_clone) and reuses the persistent mmap cleanly.
          assert.deepEqual(
            await request({
              op: 'init-sampler',
              logits_path: logitsPath,
              temperature: 0,
              top_k: 1,
              seed: 7,
              draft_hints: [hintTokens],
            }),
            { ready: true },
          )
          assert.equal(
            typeof (await request({ op: 'sample' }))['token'],
            'number',
          )

          // Verify smaller sampler files (< tokenOffset + 40960) gracefully fall back to the 4 KiB mapping.
          const smallPath = path.join(directory, 'sampler-small.bin')
          const smallFd = openSync(smallPath, 'w+')
          try {
            ftruncateSync(smallFd, tokenOffset + 4096)
            writeSync(
              smallFd,
              Buffer.from(logits.buffer),
              0,
              logits.byteLength,
              logitsOffset,
            )
            await request({
              op: 'apply-template',
              messages: [{ role: 'user', content: 'Small sampler file.' }],
            })
            assert.deepEqual(
              await request({
                op: 'init-sampler',
                logits_path: smallPath,
                temperature: 0,
                top_k: 1,
                seed: 7,
              }),
              { ready: true },
            )
            assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
          } finally {
            closeSync(smallFd)
          }
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )
  })
}

if (process.env['VITEST']) {
  const { afterAll, beforeAll, describe, it } = await import('vitest')
  defineSuite(
    (name, fn) => describe.skipIf(skipTests)(name, fn),
    fn => beforeAll(fn, 120_000),
    fn => afterAll(fn),
    (name, fn) => it(name, fn),
  )
} else {
  const { after, before, describe, it } = await import('node:test')
  defineSuite(
    (name, fn) => describe(name, { skip: skipTests }, fn),
    fn => before(fn, { timeout: 120_000 }),
    fn => after(fn),
    (name, fn) => it(name, fn),
  )
}
