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
  existsSync,
  ftruncateSync,
  mkdtempSync,
  openSync,
  readSync,
  rmSync,
  writeSync,
} from 'node:fs'
import { createConnection } from 'node:net'
import { tmpdir } from 'node:os'
import path from 'node:path'
import process from 'node:process'
import { createInterface } from 'node:readline'

const helper = process.env['AIAH_METAL_TOKENIZER_BIN']
const model = process.env['AIAH_METAL_TOKENIZER_MODEL']
const skipTests = !helper || !model
const logitsOffset = 56 * 1024 * 1024
const tokenOffset = 57 * 1024 * 1024
const specNanMaskLoRel = 20
const specNanMaskHiRel = 48
const grammarForcedMaskLoRel = 52
const grammarForcedMaskHiRel = 56
const specArgmaxRel = 2560
const specDraftRel = 2816
const specSlotsBytes = 512
const specDraftInSlots = specDraftRel - specArgmaxRel
const grammarDraftCountRel = 3072
const grammarDraftRel = 3076
const grammarSubsetCountRel = 3328
const grammarSubsetIdsRel = 3332
const maxSpecBatch = 64
const maxGrammarDraft = 63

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
              shortlistCount <= 15_344 &&
              shortlistCount % 16 === 0,
            `Expected 16-aligned shortlist count in [16, 15344], got ${shortlistCount}`,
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
          specMeta.writeUInt32LE(0, specNanMaskLoRel - 4) // spec_nan_mask_lo (+20)
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          const specNanMaskHiBuf = Buffer.alloc(4)
          writeSync(
            fd,
            specNanMaskHiBuf,
            0,
            specNanMaskHiBuf.length,
            tokenOffset + specNanMaskHiRel,
          )
          const specSlots = Buffer.alloc(specSlotsBytes)
          specSlots.writeUInt32LE(42, 0) // spec_argmax[0] (+2560)
          specSlots.writeUInt32LE(43, 4) // spec_argmax[1] (+2564)
          specSlots.writeUInt32LE(44, 8) // spec_argmax[2] (+2568)
          specSlots.writeUInt32LE(45, 12) // spec_argmax[3] (+2572)
          specSlots.writeUInt32LE(42, specDraftInSlots) // spec_draft[0] (+2816)
          specSlots.writeUInt32LE(43, specDraftInSlots + 4) // spec_draft[1] (+2820)
          specSlots.writeUInt32LE(99, specDraftInSlots + 8) // spec_draft[2] (+2824)
          writeSync(
            fd,
            specSlots,
            0,
            specSlots.length,
            tokenOffset + specArgmaxRel,
          )
          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: [42, 43, 44],
          })
          const specCountOut = Buffer.alloc(4)
          readSync(fd, specCountOut, 0, specCountOut.length, tokenOffset)
          assert.equal(specCountOut.readUInt32LE(0), 3)

          // Verify batch_n = 57 and batch_n = 64 (kMaxSpecBatch = 64, K_MAX = 63)
          // at the shared +2560/+2816 offsets, plus spec_nan_mask_hi (+48) for slots 32..63.
          const maxBatchTokens = Array.from(
            { length: maxSpecBatch },
            (_, i) => 42 + i,
          )
          const fullSpecSlots = Buffer.alloc(specSlotsBytes)
          for (let i = 0; i < maxSpecBatch; i++) {
            fullSpecSlots.writeUInt32LE(maxBatchTokens[i]!, i * 4)
          }
          for (let i = 0; i < maxGrammarDraft; i++) {
            fullSpecSlots.writeUInt32LE(
              maxBatchTokens[i]!,
              specDraftInSlots + i * 4,
            )
          }
          writeSync(
            fd,
            fullSpecSlots,
            0,
            fullSpecSlots.length,
            tokenOffset + specArgmaxRel,
          )

          // batch_n = 57 (56 draft tokens + 1 bonus token)
          specMeta.writeUInt32LE(57, 12) // spec_count (+16)
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          specNanMaskHiBuf.writeUInt32LE(0, 0)
          writeSync(
            fd,
            specNanMaskHiBuf,
            0,
            specNanMaskHiBuf.length,
            tokenOffset + specNanMaskHiRel,
          )
          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: maxBatchTokens.slice(0, 57),
          })
          readSync(fd, specCountOut, 0, specCountOut.length, tokenOffset)
          assert.equal(specCountOut.readUInt32LE(0), 57)

          // batch_n = 64 (63 draft tokens + 1 bonus token)
          specMeta.writeUInt32LE(maxSpecBatch, 12) // spec_count (+16)
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          writeSync(
            fd,
            fullSpecSlots,
            0,
            fullSpecSlots.length,
            tokenOffset + specArgmaxRel,
          )
          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: maxBatchTokens,
          })
          readSync(fd, specCountOut, 0, specCountOut.length, tokenOffset)
          assert.equal(specCountOut.readUInt32LE(0), maxSpecBatch)

          // spec_nan_mask_hi (+48): NaN bit at slot 35 (bit 3 of hi word) stops
          // acceptance right before slot 35 (returns 35 tokens).
          specMeta.writeUInt32LE(maxSpecBatch, 12)
          specMeta.writeUInt32LE(0, specNanMaskLoRel - 4) // spec_nan_mask_lo (+20) = 0
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          specNanMaskHiBuf.writeUInt32LE(1 << (35 - 32), 0)
          writeSync(
            fd,
            specNanMaskHiBuf,
            0,
            specNanMaskHiBuf.length,
            tokenOffset + specNanMaskHiRel,
          )
          writeSync(
            fd,
            fullSpecSlots,
            0,
            fullSpecSlots.length,
            tokenOffset + specArgmaxRel,
          )
          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: maxBatchTokens.slice(0, 35),
          })
          readSync(fd, specCountOut, 0, specCountOut.length, tokenOffset)
          assert.equal(specCountOut.readUInt32LE(0), 35)

          // spec_nan_mask_hi (+48): NaN bit at slot 63 (bit 31 of hi word) stops
          // acceptance right before slot 63 (returns 63 tokens).
          specNanMaskHiBuf.writeUInt32LE((1 << 31) >>> 0, 0)
          writeSync(
            fd,
            specNanMaskHiBuf,
            0,
            specNanMaskHiBuf.length,
            tokenOffset + specNanMaskHiRel,
          )
          writeSync(
            fd,
            fullSpecSlots,
            0,
            fullSpecSlots.length,
            tokenOffset + specArgmaxRel,
          )
          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: maxBatchTokens.slice(0, 63),
          })
          readSync(fd, specCountOut, 0, specCountOut.length, tokenOffset)
          assert.equal(specCountOut.readUInt32LE(0), 63)

          specNanMaskHiBuf.writeUInt32LE(0, 0)
          writeSync(
            fd,
            specNanMaskHiBuf,
            0,
            specNanMaskHiBuf.length,
            tokenOffset + specNanMaskHiRel,
          )
          specMeta.writeUInt32LE(maxSpecBatch + 1, 12) // spec_count (+16) > kMaxSpecBatch
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          await assert.rejects(
            request({ op: 'sample-spec' }),
            /invalid speculative verification batch size/,
          )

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

          // Verify smaller sampler files (< tokenOffset + 65536) gracefully fall back to the 4 KiB mapping.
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
            assert.deepEqual(
              await request({
                op: 'write-shortlist',
                logits_path: smallPath,
              }),
              { ok: true, count: 0 },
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

    testCase(
      'publishes shortlist via write-shortlist and skips redundant rewrite in init-sampler',
      async () => {
        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-shortlist-op-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          logits[42] = 100
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )

          const published = await request({
            op: 'write-shortlist',
            logits_path: logitsPath,
          })
          assert.equal(published['ok'], true)
          const count = published['count']
          assert.ok(
            typeof count === 'number' &&
              Number.isInteger(count) &&
              count >= 16 &&
              count <= 15_344 &&
              count % 16 === 0,
            `Expected 16-aligned shortlist count in [16, 15344], got ${String(count)}`,
          )

          const countBuf = Buffer.alloc(4)
          readSync(fd, countBuf, 0, countBuf.length, tokenOffset + 4092)
          assert.equal(countBuf.readUInt32LE(0), count)

          const idsBuf = Buffer.alloc(count * 4)
          readSync(fd, idsBuf, 0, idsBuf.length, tokenOffset + 4096)
          let prevId = -1
          for (let i = 0; i < count; i++) {
            const id = idsBuf.readUInt32LE(i * 4)
            assert.ok(
              id > prevId && id < vocab,
              `Expected strictly ascending shortlist ID < ${vocab} at index ${i}, got ${id} after ${prevId}`,
            )
            prevId = id
          }

          // Mark slot 0 with a sentinel; subsequent init-sampler on the same path
          // must skip re-writing because shortlist_written_path already matches.
          const sentinel = Buffer.alloc(4)
          sentinel.writeUInt32LE(0xde_ad_be_ef, 0)
          writeSync(fd, sentinel, 0, sentinel.length, tokenOffset + 4096)

          await request({
            op: 'apply-template',
            messages: [
              { role: 'user', content: 'Reuse prewritten shortlist.' },
            ],
          })
          assert.deepEqual(
            await request({
              op: 'init-sampler',
              logits_path: logitsPath,
              temperature: 0,
              top_k: 1,
              seed: 7,
            }),
            { ready: true },
          )
          const checkBuf = Buffer.alloc(4)
          readSync(fd, checkBuf, 0, checkBuf.length, tokenOffset + 4096)
          assert.equal(checkBuf.readUInt32LE(0), 0xde_ad_be_ef)
          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })

          // Guest ack sentinel (0x80000000 | count) written after loading the
          // shortlist must also skip redundant rewrites in init-sampler and
          // preserve the ack word, while zeroing the count forces a rewrite.
          const ackWord = (0x80_00_00_00 | count) >>> 0
          const ackBuf = Buffer.alloc(4)
          ackBuf.writeUInt32LE(ackWord, 0)
          writeSync(fd, ackBuf, 0, ackBuf.length, tokenOffset + 4092)
          assert.deepEqual(
            await request({
              op: 'init-sampler',
              logits_path: logitsPath,
              temperature: 0,
              top_k: 1,
              seed: 7,
            }),
            { ready: true },
          )
          readSync(fd, checkBuf, 0, checkBuf.length, tokenOffset + 4096)
          assert.equal(checkBuf.readUInt32LE(0), 0xde_ad_be_ef)
          readSync(fd, countBuf, 0, countBuf.length, tokenOffset + 4092)
          assert.equal(countBuf.readUInt32LE(0), ackWord)

          const zeroBuf = Buffer.alloc(4)
          writeSync(fd, zeroBuf, 0, zeroBuf.length, tokenOffset + 4092)
          assert.deepEqual(
            await request({
              op: 'init-sampler',
              logits_path: logitsPath,
              temperature: 0,
              top_k: 1,
              seed: 7,
            }),
            { ready: true },
          )
          readSync(fd, countBuf, 0, countBuf.length, tokenOffset + 4092)
          assert.equal(countBuf.readUInt32LE(0), count)
          readSync(fd, checkBuf, 0, checkBuf.length, tokenOffset + 4096)
          assert.equal(checkBuf.readUInt32LE(0), idsBuf.readUInt32LE(0))
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'selects shortest-with-slack </think> hint at both forced and natural </think>',
      async () => {
        const endThinkId = readyInfo['end_think_id']
        if (typeof endThinkId !== 'number') {
          return
        }
        const schema = {
          type: 'object',
          properties: {
            verdict: {
              type: 'string',
              enum: ['regression', 'no finding', 'unknown'],
            },
            summary: { type: 'string' },
          },
          required: ['verdict'],
          additionalProperties: false,
        }
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Classify this change.' }],
          reasoning_budget: 16,
          response_format: {
            type: 'json_schema',
            json_schema: {
              name: 'review',
              strict: true,
              schema,
            },
          },
        })
        const longHint = (
          await request({
            op: 'tokenize',
            content:
              '</think>\n\n{"verdict":"regression","summary":"A much longer regression explanation with many extra distinct words, concrete line references, call stack frames, invariants, boundary checks, edge cases, and detailed diagnostic context so the tokenized hint reliably exceeds sixty four tokens for testing exact grammar draft caps across sixty three slots."}',
            add_special: false,
            parse_special: true,
          })
        )['tokens'] as number[]
        const enum0Hint = (
          await request({
            op: 'tokenize',
            content: '</think>\n\n{"verdict":"no finding"}',
            add_special: false,
            parse_special: true,
          })
        )['tokens'] as number[]
        const enum1Hint = (
          await request({
            op: 'tokenize',
            content: '</think>\n\n{"verdict":"unknown"}',
            add_special: false,
            parse_special: true,
          })
        )['tokens'] as number[]
        assert.equal(longHint[0], endThinkId)
        assert.equal(enum0Hint[0], endThinkId)
        assert.equal(enum1Hint[0], endThinkId)
        assert.ok(
          enum0Hint.length + 2 < longHint.length,
          `Expected enum0Hint (${enum0Hint.length}) + 2 < longHint (${longHint.length})`,
        )
        assert.ok(
          enum1Hint.length < enum0Hint.length &&
            enum1Hint.length + 2 >= enum0Hint.length,
          `Expected enum1Hint (${enum1Hint.length}) within 2 tokens of enum0Hint (${enum0Hint.length})`,
        )

        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-end-think-tiebreak-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          logits[42] = 100
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )

          // Forced </think>: budget=1; after sampling 1 thinking token, draft must
          // choose enum0Hint over longHint and NOT let 1-token-shorter enum1Hint override it.
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 1,
            draft_hints: [longHint, enum0Hint, enum1Hint],
          })
          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
          const forcedCountBuf = Buffer.alloc(4)
          readSync(
            fd,
            forcedCountBuf,
            0,
            forcedCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          const forcedCount = forcedCountBuf.readUInt32LE(0)
          assert.ok(
            forcedCount >= 2,
            `Expected forced </think> draft count >= 2, got ${forcedCount}`,
          )
          const forcedDraftBuf = Buffer.alloc(forcedCount * 4)
          readSync(
            fd,
            forcedDraftBuf,
            0,
            forcedDraftBuf.length,
            tokenOffset + grammarDraftRel,
          )
          const forcedDraft = Array.from({ length: forcedCount }, (_, i) =>
            forcedDraftBuf.readUInt32LE(i * 4),
          )
          assert.deepEqual(forcedDraft, enum0Hint.slice(0, forcedCount))

          // Proactive </think> at r_rem == 1 (reasoning_tokens == reasoning_budget - 1):
          // budget=2; after sampling 1 thinking token, publish the shortest-with-slack
          // </think> skeleton capped at kMaxGrammarDraft - 1 (28) so the guest can
          // prepend a 1-step MTP token within K_MAX = 29.
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 2,
            draft_hints: [longHint, enum0Hint, enum1Hint],
          })
          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
          const proactiveCountBuf = Buffer.alloc(4)
          readSync(
            fd,
            proactiveCountBuf,
            0,
            proactiveCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          const proactiveCount = proactiveCountBuf.readUInt32LE(0)
          assert.ok(
            proactiveCount >= 2 && proactiveCount <= maxGrammarDraft - 1,
            `Expected proactive </think> draft count in [2, ${maxGrammarDraft - 1}], got ${proactiveCount}`,
          )
          const proactiveDraftBuf = Buffer.alloc(proactiveCount * 4)
          readSync(
            fd,
            proactiveDraftBuf,
            0,
            proactiveDraftBuf.length,
            tokenOffset + grammarDraftRel,
          )
          const proactiveDraft = Array.from(
            { length: proactiveCount },
            (_, i) => proactiveDraftBuf.readUInt32LE(i * 4),
          )
          assert.equal(proactiveDraft[0], endThinkId)
          assert.deepEqual(proactiveDraft, enum0Hint.slice(0, proactiveCount))

          // Verify exact draft caps on a long valid </think> hint (>= 30 tokens):
          // r_rem == 1 caps at 28 (kMaxGrammarDraft - 1); r_rem == 0 caps at 29 (kMaxGrammarDraft).
          assert.ok(
            longHint.length >= maxSpecBatch,
            `Expected longHint length >= ${maxSpecBatch}, got ${longHint.length}`,
          )
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 2,
            draft_hints: [longHint],
          })
          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
          readSync(
            fd,
            proactiveCountBuf,
            0,
            proactiveCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          assert.equal(proactiveCountBuf.readUInt32LE(0), maxGrammarDraft - 1)
          const proactiveLongBuf = Buffer.alloc((maxGrammarDraft - 1) * 4)
          readSync(
            fd,
            proactiveLongBuf,
            0,
            proactiveLongBuf.length,
            tokenOffset + grammarDraftRel,
          )
          assert.deepEqual(
            Array.from({ length: maxGrammarDraft - 1 }, (_, i) =>
              proactiveLongBuf.readUInt32LE(i * 4),
            ),
            longHint.slice(0, maxGrammarDraft - 1),
          )
          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
          readSync(
            fd,
            forcedCountBuf,
            0,
            forcedCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          assert.equal(forcedCountBuf.readUInt32LE(0), maxGrammarDraft)
          const forcedLongBuf = Buffer.alloc(maxGrammarDraft * 4)
          readSync(
            fd,
            forcedLongBuf,
            0,
            forcedLongBuf.length,
            tokenOffset + grammarDraftRel,
          )
          assert.deepEqual(
            Array.from({ length: maxGrammarDraft }, (_, i) =>
              forcedLongBuf.readUInt32LE(i * 4),
            ),
            longHint.slice(0, maxGrammarDraft),
          )

          // Natural </think>: emitting </think> before budget exhaustion must apply
          // the same shortest-with-slack rule across seq[0] == endThinkId hints.
          logits[42] = -100
          logits[endThinkId] = 100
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
            reasoning_budget: 16,
            draft_hints: [longHint, enum0Hint, enum1Hint],
          })
          assert.deepEqual(await request({ op: 'sample' }), {
            token: endThinkId,
          })
          const naturalCountBuf = Buffer.alloc(4)
          readSync(
            fd,
            naturalCountBuf,
            0,
            naturalCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          const naturalCount = naturalCountBuf.readUInt32LE(0)
          assert.ok(
            naturalCount >= 2,
            `Expected natural </think> draft count >= 2, got ${naturalCount}`,
          )
          const naturalDraftBuf = Buffer.alloc(naturalCount * 4)
          readSync(
            fd,
            naturalDraftBuf,
            0,
            naturalDraftBuf.length,
            tokenOffset + grammarDraftRel,
          )
          const naturalDraft = Array.from({ length: naturalCount }, (_, i) =>
            naturalDraftBuf.readUInt32LE(i * 4),
          )
          assert.deepEqual(naturalDraft, enum0Hint.slice(1, 1 + naturalCount))

          // Post-</think> general hint matching (e.g. after {"verdict":") must
          // also choose shortest-with-slack (enum0Hint) over longHint and enum1Hint.
          let sharedLen = 1
          while (
            sharedLen < enum0Hint.length &&
            sharedLen < longHint.length &&
            sharedLen < enum1Hint.length &&
            enum0Hint[sharedLen] === longHint[sharedLen] &&
            enum0Hint[sharedLen] === enum1Hint[sharedLen]
          ) {
            sharedLen += 1
          }
          if (sharedLen >= 2 && enum0Hint.length - sharedLen >= 2) {
            const clearMagic = Buffer.alloc(4)
            for (let i = 1; i < sharedLen; i++) {
              logits.fill(-100)
              logits[enum0Hint[i]!] = 100
              writeSync(
                fd,
                Buffer.from(logits.buffer),
                0,
                logits.byteLength,
                logitsOffset,
              )
              writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
              assert.deepEqual(await request({ op: 'sample' }), {
                token: enum0Hint[i],
              })
            }
            const postCountBuf = Buffer.alloc(4)
            readSync(
              fd,
              postCountBuf,
              0,
              postCountBuf.length,
              tokenOffset + grammarDraftCountRel,
            )
            const postCount = postCountBuf.readUInt32LE(0)
            assert.ok(
              postCount >= 2,
              `Expected post-</think> hint draft count >= 2, got ${postCount}`,
            )
            const postDraftBuf = Buffer.alloc(postCount * 4)
            readSync(
              fd,
              postDraftBuf,
              0,
              postDraftBuf.length,
              tokenOffset + grammarDraftRel,
            )
            const postDraft = Array.from({ length: postCount }, (_, i) =>
              postDraftBuf.readUInt32LE(i * 4),
            )
            assert.deepEqual(
              postDraft,
              enum0Hint.slice(sharedLen, sharedLen + postCount),
            )
          }
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'preserves high-ID special tokens in structural_vocab when draft_hints exceed cap',
      async () => {
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Use the lookup tool.' }],
          reasoning_budget: 0,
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
        const prefixTokens = (
          await request({
            op: 'tokenize',
            content:
              '<tool_call>\n<function=lookup>\n<parameter=receipt>\nA\n</parameter>\n</function>\n',
            add_special: false,
            parse_special: true,
          })
        )['tokens'] as number[]
        const closeToolTokens = (
          await request({
            op: 'tokenize',
            content: '</tool_call>',
            add_special: false,
            parse_special: true,
          })
        )['tokens'] as number[]
        if (closeToolTokens.length !== 1) {
          return
        }
        const closeToolId = closeToolTokens[0]!
        const eogIds = readyInfo['eog_ids'] as number[]
        const endTok = eogIds[0]!

        // Pack > 140 distinct low-ID English word tokens before closeToolId so a
        // naive sort+truncate would drop high-ID special tokens like </tool_call>
        // and <|im_end|>, without injecting '<' (which is a valid grammar prefix).
        const fillerWords = [
          'alpha',
          'beta',
          'gamma',
          'delta',
          'epsilon',
          'zeta',
          'theta',
          'lambda',
          'sigma',
          'omega',
          'apple',
          'banana',
          'cherry',
          'date',
          'elder',
          'fig',
          'grape',
          'honey',
          'iris',
          'jade',
          'kiwi',
          'lemon',
          'mango',
          'nectar',
          'olive',
          'peach',
          'quince',
          'rose',
          'sage',
          'thyme',
          'umber',
          'violet',
          'walnut',
          'xenon',
          'yarrow',
          'zinc',
          'amber',
          'birch',
          'cedar',
          'dune',
          'elm',
          'fern',
          'grove',
          'heath',
          'ivy',
          'juniper',
          'kelp',
          'larch',
          'maple',
          'nettle',
          'oak',
          'pine',
          'quartz',
          'reed',
          'spruce',
          'tulip',
          'urchin',
          'vale',
          'willow',
          'yew',
          'zenith',
          'anchor',
          'bridge',
          'canyon',
          'delta',
          'estuary',
          'fjord',
          'glacier',
          'harbor',
          'island',
          'jungle',
          'knoll',
          'lagoon',
          'meadow',
          'nebula',
          'oasis',
          'prairie',
          'quarry',
          'ridge',
          'summit',
          'tundra',
          'upland',
          'valley',
          'water',
          'cloud',
          'storm',
          'frost',
          'breeze',
          'flame',
          'spark',
          'stone',
          'flint',
          'slate',
          'chalk',
          'clay',
          'sand',
          'silt',
          'loam',
          'moss',
          'bark',
          'leaf',
          'stem',
          'root',
          'seed',
          'bloom',
          'thorn',
          'petal',
          'berry',
          'acorn',
          'cone',
          'branch',
          'trunk',
          'crown',
          'forest',
          'timber',
          'lumber',
          'board',
          'plank',
          'beam',
          'pillar',
          'arch',
          'vault',
          'dome',
          'spire',
          'tower',
          'castle',
          'palace',
          'temple',
          'shrine',
          'chapel',
          'abbey',
          'manor',
          'villa',
          'cabin',
          'lodge',
          'cottage',
          'house',
          'home',
          'room',
          'hall',
          'court',
          'plaza',
          'square',
          'street',
          'avenue',
          'lane',
          'path',
          'trail',
          'track',
          'road',
          'route',
          'way',
          'pass',
          'gate',
          'door',
          'port',
          'dock',
          'pier',
          'wharf',
          'quay',
          'slip',
          'lock',
          'canal',
          'river',
          'brook',
          'creek',
          'stream',
          'spring',
          'well',
          'pond',
          'lake',
          'marsh',
          'swamp',
          'bog',
          'fen',
          'moor',
          'plain',
          'steppe',
          'desert',
          'mesa',
          'butte',
          'cliff',
          'bluff',
          'crag',
          'peak',
          'crest',
          'slope',
          'ledge',
          'shelf',
        ]
        const fillerToks = (
          await request({
            op: 'tokenize',
            content: fillerWords.join(' '),
            add_special: false,
            parse_special: false,
          })
        )['tokens'] as number[]
        const fillerIds = [...new Set(fillerToks)].filter(
          id => id < closeToolId,
        )
        assert.ok(
          fillerIds.length >= 140,
          `Expected >= 140 filler token IDs, got ${fillerIds.length}`,
        )
        const fillerHints: number[][] = []
        for (let i = 0; i + 4 < fillerIds.length; i += 5) {
          fillerHints.push(fillerIds.slice(i, i + 5))
        }
        fillerHints.push([fillerIds[0]!, fillerIds[1]!, closeToolId, endTok])

        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-structural-vocab-test-'),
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
            reasoning_budget: 0,
            draft_hints: fillerHints,
          })
          const logits = new Float32Array(vocab).fill(-100)
          for (const tok of prefixTokens) {
            logits.fill(-100)
            logits[tok] = 100
            writeSync(
              fd,
              Buffer.from(logits.buffer),
              0,
              logits.byteLength,
              logitsOffset,
            )
            assert.deepEqual(await request({ op: 'sample' }), { token: tok })
          }
          const draftCountBuf = Buffer.alloc(4)
          readSync(
            fd,
            draftCountBuf,
            0,
            draftCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          const draftCount = draftCountBuf.readUInt32LE(0)
          assert.ok(
            draftCount >= 1,
            `Expected structural_vocab to draft </tool_call>, got count=${draftCount}`,
          )
          const draftTokBuf = Buffer.alloc(4)
          readSync(
            fd,
            draftTokBuf,
            0,
            draftTokBuf.length,
            tokenOffset + grammarDraftRel,
          )
          assert.equal(draftTokBuf.readUInt32LE(0), closeToolId)
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'services direct Unix-domain socket sampler IPC and survives client reconnect',
      async () => {
        const directory = mkdtempSync(path.join(tmpdir(), 'aiah-ipc-'))
        const sockPath = path.join(directory, 'ipc.sock')
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        let ipcChild: ReturnType<typeof spawn> | undefined
        let ipcLines: ReturnType<typeof createInterface> | undefined
        let sock1: ReturnType<typeof createConnection> | undefined
        let sock2: ReturnType<typeof createConnection> | undefined
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          logits[42] = 100
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )

          ipcChild = spawn(
            helper!,
            ['--model', model!, '--sampler-ipc-sock', sockPath],
            { stdio: ['pipe', 'pipe', 'inherit'] },
          )
          ipcLines = createInterface({ input: ipcChild.stdout! })
          let pendingResolve: ((line: string) => void) | undefined
          ipcLines.on('line', line => {
            const resolve = pendingResolve
            pendingResolve = undefined
            resolve?.(line)
          })
          const ipcRequest = (
            value: Record<string, unknown>,
          ): Promise<Record<string, unknown>> =>
            new Promise((resolve, reject) => {
              const timer = setTimeout(
                () => reject(new Error('sampler-ipc helper timed out')),
                10_000,
              )
              pendingResolve = line => {
                clearTimeout(timer)
                try {
                  const parsed: unknown = JSON.parse(line)
                  if (
                    typeof parsed !== 'object' ||
                    parsed === null ||
                    Array.isArray(parsed)
                  ) {
                    reject(new Error('sampler-ipc helper returned non-object'))
                  } else if ('error' in parsed) {
                    reject(new Error(String(parsed['error'])))
                  } else {
                    resolve(parsed as Record<string, unknown>)
                  }
                } catch (error) {
                  reject(error)
                }
              }
              ipcChild!.stdin!.write(JSON.stringify(value) + '\n')
            })

          const ready = await ipcRequest({ op: 'ready' })
          assert.equal(ready['ready'], true)
          assert.equal(existsSync(sockPath), true)

          await ipcRequest({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Direct IPC sample test.' }],
          })
          await ipcRequest({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
          })

          const connectSocket = (): Promise<
            ReturnType<typeof createConnection>
          > =>
            new Promise((resolve, reject) => {
              const conn = createConnection(sockPath)
              conn.once('connect', () => {
                conn.removeListener('error', reject)
                resolve(conn)
              })
              conn.once('error', reject)
            })

          const sendByte = (
            conn: ReturnType<typeof createConnection>,
            byte: string,
          ): Promise<string> =>
            new Promise((resolve, reject) => {
              const timer = setTimeout(
                () => reject(new Error(`sampler-ipc timed out on ${byte}`)),
                10_000,
              )
              const onError = (error: Error) => {
                clearTimeout(timer)
                conn.removeListener('data', onData)
                reject(error)
              }
              const onData = (chunk: Buffer) => {
                clearTimeout(timer)
                conn.removeListener('error', onError)
                resolve(chunk.toString('utf8'))
              }
              conn.once('error', onError)
              conn.once('data', onData)
              conn.write(byte)
            })

          sock1 = await connectSocket()
          assert.equal(await sendByte(sock1, 'S'), 'K')
          const tokenBuf = Buffer.alloc(4)
          readSync(fd, tokenBuf, 0, tokenBuf.length, tokenOffset)
          assert.equal(tokenBuf.readUInt32LE(0), 42)

          // Verify 'P' (sample-spec) over direct IPC socket.
          const specMeta = Buffer.alloc(20)
          specMeta.writeUInt32LE(42, 0)
          specMeta.writeUInt32LE(0x41_52_47_4d, 4)
          specMeta.writeUInt32LE(1, 8)
          specMeta.writeUInt32LE(4, 12)
          specMeta.writeUInt32LE(0, 16)
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          const specSlots = Buffer.alloc(specSlotsBytes)
          specSlots.writeUInt32LE(42, 0)
          specSlots.writeUInt32LE(43, 4)
          specSlots.writeUInt32LE(44, 8)
          specSlots.writeUInt32LE(45, 12)
          specSlots.writeUInt32LE(42, specDraftInSlots)
          specSlots.writeUInt32LE(43, specDraftInSlots + 4)
          specSlots.writeUInt32LE(99, specDraftInSlots + 8)
          writeSync(
            fd,
            specSlots,
            0,
            specSlots.length,
            tokenOffset + specArgmaxRel,
          )
          assert.equal(await sendByte(sock1, 'P'), 'K')
          readSync(fd, tokenBuf, 0, tokenBuf.length, tokenOffset)
          assert.equal(tokenBuf.readUInt32LE(0), 3)

          // Disconnect and reconnect to verify warm guest respawn resilience.
          sock1.destroy()
          sock1 = undefined

          logits[42] = -100
          logits[43] = 100
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )
          // Clear stale guest_argmax_magic so full logits are sampled.
          const clearMagic = Buffer.alloc(4)
          writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)

          sock2 = await connectSocket()
          assert.equal(await sendByte(sock2, 'S'), 'K')
          readSync(fd, tokenBuf, 0, tokenBuf.length, tokenOffset)
          assert.equal(tokenBuf.readUInt32LE(0), 43)

          sock2.destroy()
          sock2 = undefined

          // Clean EOF shutdown must unlink the Unix socket file.
          const exitCode = await new Promise<number | null>(resolve => {
            ipcChild!.once('exit', code => resolve(code))
            ipcChild!.stdin!.end()
          })
          assert.equal(exitCode, 0)
          assert.equal(existsSync(sockPath), false)
        } finally {
          sock1?.destroy()
          sock2?.destroy()
          ipcLines?.close()
          if (ipcChild && ipcChild.exitCode === null) {
            ipcChild.kill('SIGTERM')
          }
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'publishes safe_think_bitmap at +65536, sets SAMPLER_THINK_BYPASS=1, and syncs SAMPLER_REASONING_TOKENS across sample-spec',
      async () => {
        const endThinkId = readyInfo['end_think_id']
        if (typeof endThinkId !== 'number') {
          return
        }
        const wordToks = (
          await request({
            op: 'tokenize',
            content: 'hello',
            add_special: false,
            parse_special: false,
          })
        )['tokens'] as number[]
        const ltToks = (
          await request({
            op: 'tokenize',
            content: '<',
            add_special: false,
            parse_special: false,
          })
        )['tokens'] as number[]
        assert.ok(wordToks.length >= 1)
        assert.ok(ltToks.length >= 1)
        const safeWordId = wordToks[0]!
        const ltId = ltToks[0]!
        const eogId = (readyInfo['eog_ids'] as number[])[0]!

        const schema = {
          type: 'object',
          properties: {
            verdict: { type: 'string', enum: ['ok', 'fail'] },
          },
          required: ['verdict'],
          additionalProperties: false,
        }
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Classify briefly.' }],
          reasoning_budget: 16,
          response_format: {
            type: 'json_schema',
            json_schema: { name: 'check', strict: true, schema },
          },
        })
        const hintTokens = (
          await request({
            op: 'tokenize',
            content: '</think>\n\n{"verdict":"ok"}',
            add_special: false,
            parse_special: true,
          })
        )['tokens'] as number[]
        assert.equal(hintTokens[0], endThinkId)

        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-safe-think-bypass-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          logits[safeWordId] = 100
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
            reasoning_budget: 16,
            draft_hints: [hintTokens],
          })

          // Verify safe_think_bitmap (32 KiB) at tokenOffset + 65536.
          const bitmap = Buffer.alloc(32_768)
          readSync(fd, bitmap, 0, bitmap.length, tokenOffset + 65_536)
          const bitOf = (id: number): number =>
            (bitmap[id >>> 3]! >>> (id & 7)) & 1
          assert.equal(bitOf(safeWordId), 1)
          assert.equal(bitOf(ltId), 0)
          assert.equal(bitOf(endThinkId), 0)
          assert.equal(bitOf(eogId), 0)

          // Verify safe '<' tokens (exact state_0 -> state_0 self-loops such as
          // " <=", " < ", "<0", "<=") have bit 1 in safe_think_bitmap, while
          // delimiter-prefix and delimiter tokens ("<", " <", "</", "<t",
          // "</think>", "<tool_call>") remain bit 0.
          let checkedSafeLt = 0
          for (const piece of [
            ' <=',
            ' < ',
            '<0',
            '<=',
            '<div>',
            '<span>',
            ' <0',
          ]) {
            const toks = (
              await request({
                op: 'tokenize',
                content: piece,
                add_special: false,
                parse_special: false,
              })
            )['tokens'] as number[]
            if (toks.length === 1) {
              assert.equal(
                bitOf(toks[0]!),
                1,
                `Expected safe '<' token ${JSON.stringify(piece)} (id=${toks[0]}) to be in safe_think_bitmap`,
              )
              checkedSafeLt += 1
            }
          }
          assert.ok(
            checkedSafeLt >= 1,
            'Expected at least one single-token safe "<" piece (e.g. " <=", " < ", "<0", "<=") in vocab',
          )
          let checkedUnsafeLt = 0
          for (const piece of [
            '<',
            ' <',
            '</',
            '</t',
            '<t',
            '<tool',
            '</think>',
            '<tool_call>',
          ]) {
            const toks = (
              await request({
                op: 'tokenize',
                content: piece,
                add_special: false,
                parse_special: false,
              })
            )['tokens'] as number[]
            if (toks.length === 1) {
              assert.equal(
                bitOf(toks[0]!),
                0,
                `Expected unsafe '<' prefix/delimiter token ${JSON.stringify(piece)} (id=${toks[0]}) to be excluded from safe_think_bitmap`,
              )
              checkedUnsafeLt += 1
            }
          }
          assert.ok(
            checkedUnsafeLt >= 2,
            'Expected at least two single-token unsafe "<" prefix pieces (e.g. "<", " <", "</") in vocab',
          )
          for (const specialDelim of ['</think>', '<tool_call>']) {
            const specialToks = (
              await request({
                op: 'tokenize',
                content: specialDelim,
                add_special: false,
                parse_special: true,
              })
            )['tokens'] as number[]
            if (specialToks.length === 1) {
              assert.equal(
                bitOf(specialToks[0]!),
                0,
                `Expected special delimiter ${JSON.stringify(specialDelim)} (id=${specialToks[0]}) to be excluded from safe_think_bitmap`,
              )
            }
          }

          // Verify complete valid UTF-8 prose tokens (—, ’, ≤, →) are marked safe
          // in safe_think_bitmap while incomplete UTF-8 byte tokens are NOT.
          let checkedUtf8Safe = 0
          for (const ch of ['—', '’', '≤', '→']) {
            const toks = (
              await request({
                op: 'tokenize',
                content: ch,
                add_special: false,
                parse_special: false,
              })
            )['tokens'] as number[]
            if (toks.length === 1) {
              assert.equal(
                bitOf(toks[0]!),
                1,
                `Expected valid UTF-8 token ${JSON.stringify(ch)} (id=${toks[0]}) to be in safe_think_bitmap`,
              )
              checkedUtf8Safe += 1
            } else {
              for (const tok of toks) {
                const piece = (
                  await request({ op: 'detokenize', tokens: [tok] })
                )['content'] as string
                if (piece.includes('\uFFFD')) {
                  assert.equal(
                    bitOf(tok),
                    0,
                    `Expected incomplete UTF-8 byte token id=${tok} from ${JSON.stringify(ch)} to be excluded from safe_think_bitmap`,
                  )
                }
              }
            }
          }
          assert.ok(
            checkedUtf8Safe >= 1,
            'Expected at least one complete multi-byte UTF-8 prose token (—, ’, ≤, →) in vocab',
          )
          const splitUtf8Toks = (
            await request({
              op: 'tokenize',
              content: '\u{10437}',
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
          assert.ok(
            splitUtf8Toks.length >= 2,
            `Expected U+10437 to split into partial UTF-8 byte tokens, got ${splitUtf8Toks.length}`,
          )
          assert.equal(
            bitOf(splitUtf8Toks[0]!),
            0,
            `Expected incomplete UTF-8 lead byte token id=${splitUtf8Toks[0]} to be excluded from safe_think_bitmap`,
          )

          // Verify SAMPLER_REASONING_TOKENS (+28) == 0 and SAMPLER_THINK_BYPASS (+32) == 1.
          const bypassHeader = Buffer.alloc(8)
          readSync(fd, bypassHeader, 0, bypassHeader.length, tokenOffset + 28)
          assert.equal(bypassHeader.readUInt32LE(0), 0)
          assert.equal(bypassHeader.readUInt32LE(4), 1)

          // Simulate guest advancing SAMPLER_REASONING_TOKENS (+28) to 13 (budget - 3),
          // then running sample-spec with 2 safe-think tokens -> reaches 15 (budget - 1)
          // and must publish the proactive </think> draft at +368/+372!
          const rtBuf = Buffer.alloc(4)
          rtBuf.writeUInt32LE(13, 0)
          writeSync(fd, rtBuf, 0, rtBuf.length, tokenOffset + 28)

          const specMeta = Buffer.alloc(20)
          specMeta.writeUInt32LE(safeWordId, 0) // guest_argmax (+4)
          specMeta.writeUInt32LE(0x41_52_47_4d, 4) // guest_argmax_magic (+8)
          specMeta.writeUInt32LE(1, 8) // spec_cap (+12)
          specMeta.writeUInt32LE(2, 12) // spec_count (+16)
          specMeta.writeUInt32LE(0, 16) // spec_nan_mask (+20)
          writeSync(fd, specMeta, 0, specMeta.length, tokenOffset + 4)
          const specSlots = Buffer.alloc(specSlotsBytes)
          specSlots.writeUInt32LE(safeWordId, 0) // spec_argmax[0]
          specSlots.writeUInt32LE(safeWordId, 4) // spec_argmax[1]
          specSlots.writeUInt32LE(safeWordId, specDraftInSlots) // spec_draft[0]
          writeSync(
            fd,
            specSlots,
            0,
            specSlots.length,
            tokenOffset + specArgmaxRel,
          )

          assert.deepEqual(await request({ op: 'sample-spec' }), {
            tokens: [safeWordId, safeWordId],
          })

          const draftCountBuf = Buffer.alloc(4)
          readSync(
            fd,
            draftCountBuf,
            0,
            draftCountBuf.length,
            tokenOffset + grammarDraftCountRel,
          )
          const draftCount = draftCountBuf.readUInt32LE(0)
          assert.ok(
            draftCount >= 2 && draftCount <= maxGrammarDraft - 1,
            `Expected proactive </think> draft count in [2, ${maxGrammarDraft - 1}], got ${draftCount}`,
          )
          const draftBuf = Buffer.alloc(draftCount * 4)
          readSync(
            fd,
            draftBuf,
            0,
            draftBuf.length,
            tokenOffset + grammarDraftRel,
          )
          assert.equal(draftBuf.readUInt32LE(0), endThinkId)

          // One more safe-think token hits budget (16), then next sample forces </think>.
          assert.deepEqual(await request({ op: 'sample' }), {
            token: safeWordId,
          })
          assert.deepEqual(await request({ op: 'sample' }), {
            token: endThinkId,
          })
          // Once thinking ends, SAMPLER_THINK_BYPASS (+32) must flip to 0.
          const afterThinkBypass = Buffer.alloc(4)
          readSync(
            fd,
            afterThinkBypass,
            0,
            afterThinkBypass.length,
            tokenOffset + 32,
          )
          assert.equal(afterThinkBypass.readUInt32LE(0), 0)
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'keeps grammar synchronized across partial "<" sequences inside <think> and forces </think> on the exact budget token',
      async () => {
        const endThinkId = readyInfo['end_think_id']
        if (typeof endThinkId !== 'number') {
          return
        }
        const tokOf = async (text: string): Promise<number[]> =>
          (
            await request({
              op: 'tokenize',
              content: text,
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
        const ltToks = await tokOf('<')
        const spaceZeroToks = await tokOf(' 0')
        const slashToks = await tokOf('/')
        const tToks = await tokOf('t')
        const xToks = await tokOf('x')
        assert.equal(ltToks.length, 1)
        assert.ok(spaceZeroToks.length >= 1)
        assert.equal(slashToks.length, 1)
        assert.equal(tToks.length, 1)
        assert.equal(xToks.length, 1)
        const ltId = ltToks[0]!
        const spaceZeroId = spaceZeroToks[0]!
        const slashId = slashToks[0]!
        const tId = tToks[0]!
        const xId = xToks[0]!

        const schema = {
          type: 'object',
          properties: {
            verdict: { type: 'string', enum: ['ok', 'fail'] },
          },
          required: ['verdict'],
          additionalProperties: false,
        }
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Check comparison x < 0.' }],
          reasoning_budget: 6,
          response_format: {
            type: 'json_schema',
            json_schema: { name: 'check', strict: true, schema },
          },
        })
        const jsonReplyToks = (
          await request({
            op: 'tokenize',
            content: '\n\n{"verdict":"ok"}',
            add_special: false,
            parse_special: false,
          })
        )['tokens'] as number[]
        assert.ok(jsonReplyToks.length >= 2)

        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-partial-lt-sync-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          const setHotLogit = (id: number) => {
            logits.fill(-100)
            logits[id] = 100
            writeSync(
              fd,
              Buffer.from(logits.buffer),
              0,
              logits.byteLength,
              logitsOffset,
            )
            // Clear guest_argmax_magic so sample_slot0 reads logits directly.
            const clearMagic = Buffer.alloc(4)
            writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
          }
          const readBypassFlag = (): number => {
            const buf = Buffer.alloc(4)
            readSync(fd, buf, 0, buf.length, tokenOffset + 32)
            return buf.readUInt32LE(0)
          }

          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 6,
            draft_hints: [[endThinkId, ...jsonReplyToks]],
          })
          assert.equal(readBypassFlag(), 1)

          // Token 1/6: "<" -> enters partial delimiter state; SAMPLER_THINK_BYPASS must flip to 0.
          setHotLogit(ltId)
          assert.deepEqual(await request({ op: 'sample' }), { token: ltId })
          assert.equal(readBypassFlag(), 0)

          // Token 2/6: " 0" (safe-think token!) -> MUST be accepted by grammar (returning DFA to
          // state_0) and flip SAMPLER_THINK_BYPASS back to 1.
          setHotLogit(spaceZeroId)
          assert.deepEqual(await request({ op: 'sample' }), {
            token: spaceZeroId,
          })
          assert.equal(readBypassFlag(), 1)

          // Tokens 3..6/6: multi-token partial prefix "<" -> "/" -> "t" -> "x".
          // SAMPLER_THINK_BYPASS must stay 0 across "<", "/", "t" and return to 1 on "x".
          setHotLogit(ltId)
          assert.deepEqual(await request({ op: 'sample' }), { token: ltId })
          assert.equal(readBypassFlag(), 0)

          setHotLogit(slashId)
          assert.deepEqual(await request({ op: 'sample' }), { token: slashId })
          assert.equal(readBypassFlag(), 0)

          setHotLogit(tId)
          assert.deepEqual(await request({ op: 'sample' }), { token: tId })
          assert.equal(readBypassFlag(), 0)

          setHotLogit(xId)
          assert.deepEqual(await request({ op: 'sample' }), { token: xId })
          assert.equal(readBypassFlag(), 1)

          // Reasoning budget (6) is now exhausted: the very next sample MUST immediately
          // force </think> (0 extra wasted tokens!) and flip SAMPLER_THINK_BYPASS to 0.
          setHotLogit(xId)
          assert.deepEqual(await request({ op: 'sample' }), {
            token: endThinkId,
          })
          assert.equal(readBypassFlag(), 0)

          // Valid JSON matching the strict schema must be accepted cleanly after </think>.
          for (const tok of jsonReplyToks) {
            setHotLogit(tok)
            assert.deepEqual(await request({ op: 'sample' }), { token: tok })
          }
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'selects the exact first allowed rank across batched Top-512 greedy grammar fallback',
      async () => {
        const schema = {
          type: 'object',
          properties: { ok: { type: 'boolean' } },
          required: ['ok'],
          additionalProperties: false,
        }
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Return JSON.' }],
          reasoning_budget: 0,
          response_format: {
            type: 'json_schema',
            json_schema: { name: 'top512_check', strict: true, schema },
          },
        })

        // Find at least two distinct single-token allowed JSON object openers.
        const allowedCandidates: number[] = []
        for (const opener of ['{', '{"', '{ ']) {
          const toks = (
            await request({
              op: 'tokenize',
              content: opener,
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
          if (toks.length === 1 && !allowedCandidates.includes(toks[0]!)) {
            allowedCandidates.push(toks[0]!)
          }
        }
        assert.ok(
          allowedCandidates.length >= 2,
          `Expected >= 2 single-token JSON openers, got ${allowedCandidates.length}`,
        )
        const allowedA = allowedCandidates[0]!
        const allowedB = allowedCandidates[1]!

        // Collect >= 90 distinct alphabetic tokens disallowed at JSON object root.
        const words = [
          'alpha',
          'beta',
          'gamma',
          'delta',
          'epsilon',
          'zeta',
          'theta',
          'lambda',
          'sigma',
          'omega',
          'apple',
          'banana',
          'cherry',
          'date',
          'elder',
          'fig',
          'grape',
          'honey',
          'iris',
          'jade',
          'kiwi',
          'lemon',
          'mango',
          'nectar',
          'olive',
          'peach',
          'quince',
          'rose',
          'sage',
          'thyme',
          'umber',
          'violet',
          'walnut',
          'xenon',
          'yarrow',
          'zinc',
          'amber',
          'birch',
          'cedar',
          'dune',
          'elm',
          'fern',
          'grove',
          'heath',
          'ivy',
          'juniper',
          'kelp',
          'larch',
          'maple',
          'nettle',
          'oak',
          'pine',
          'quartz',
          'reed',
          'spruce',
          'tulip',
          'urchin',
          'vale',
          'willow',
          'yew',
          'zenith',
          'anchor',
          'bridge',
          'canyon',
          'estuary',
          'fjord',
          'glacier',
          'harbor',
          'island',
          'jungle',
          'knoll',
          'lagoon',
          'meadow',
          'nebula',
          'oasis',
          'prairie',
          'quarry',
          'ridge',
          'summit',
          'tundra',
          'upland',
          'valley',
          'water',
          'cloud',
          'storm',
          'frost',
          'breeze',
          'flame',
          'spark',
          'stone',
          'flint',
          'slate',
          'chalk',
          'clay',
          'sand',
          'silt',
          'loam',
          'moss',
          'bark',
          'leaf',
          'stem',
          'root',
          'seed',
          'bloom',
          'thorn',
          'petal',
          'berry',
          'acorn',
          'cone',
          'branch',
        ]
        const rawToks = (
          await request({
            op: 'tokenize',
            content: words.join('/'),
            add_special: false,
            parse_special: false,
          })
        )['tokens'] as number[]
        const slashId = (
          (
            await request({
              op: 'tokenize',
              content: '/',
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
        )[0]
        const disallowedIds = [...new Set(rawToks)].filter(
          id => id !== slashId && id !== allowedA && id !== allowedB,
        )
        assert.ok(
          disallowedIds.length >= 80,
          `Expected >= 80 distinct disallowed tokens, got ${disallowedIds.length}`,
        )

        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-top512-batch-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab)
          const clearMagic = Buffer.alloc(4)

          // Batch 1 (top[4..63]): 12 disallowed tokens at ranks 0..11,
          // allowedB at rank 12 (higher logit), allowedA at rank 13 (lower logit).
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 0,
          })
          logits.fill(-100)
          for (let i = 0; i < 12; i++) {
            logits[disallowedIds[i]!] = 100 - i
          }
          logits[allowedB] = 80
          logits[allowedA] = 75
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )
          writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
          assert.deepEqual(await request({ op: 'sample' }), { token: allowedB })

          // Batch 2 (top[64..511]) + exact ascending-ID tie-break:
          // 80 disallowed tokens at ranks 0..79, both allowedA and allowedB tied at rank 80..81.
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 0,
          })
          logits.fill(-100)
          for (let i = 0; i < 80; i++) {
            logits[disallowedIds[i]!] = 200 - i
          }
          logits[allowedA] = 100
          logits[allowedB] = 100
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )
          writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
          assert.deepEqual(await request({ op: 'sample' }), {
            token: Math.min(allowedA, allowedB),
          })
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'prewarms grammar_cache via apply-template prewarm_grammar+preserve_state and prewarm-grammar without mutating sampler_state',
      async () => {
        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-prewarm-grammar-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          logits[42] = 100
          writeSync(
            fd,
            Buffer.from(logits.buffer),
            0,
            logits.byteLength,
            logitsOffset,
          )

          // Establish active prompt + sampler state (no grammar).
          await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Keep this active state.' }],
          })
          const activePromptTokens = (await request({ op: 'prompt-tokens' }))[
            'tokens'
          ]
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
          })

          const prewarmSchema = {
            type: 'json_schema',
            json_schema: {
              name: 'prewarm_unique_schema',
              strict: true,
              schema: {
                type: 'object',
                properties: {
                  prewarm_only_field: { type: 'integer' },
                },
                required: ['prewarm_only_field'],
                additionalProperties: false,
              },
            },
          }

          // First prewarm compiles and inserts into grammar_cache while preserving state.
          const first = await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Prewarm probe.' }],
            response_format: prewarmSchema,
            return_tokens: true,
            preserve_state: true,
            prewarm_grammar: true,
          })
          assert.equal(first['state_preserved'], true)
          assert.equal(first['grammar_prewarmed'], true)
          assert.equal(first['grammar_cached'], false)
          assert.ok(Array.isArray(first['tokens']))

          // Second identical prewarm hits grammar_cache immediately.
          const second = await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Prewarm probe 2.' }],
            response_format: prewarmSchema,
            preserve_state: true,
            prewarm_grammar: true,
          })
          assert.equal(second['state_preserved'], true)
          assert.equal(second['grammar_prewarmed'], true)
          assert.equal(second['grammar_cached'], true)

          // Standalone prewarm-grammar op compiles/caches without touching sampler_state.
          const standalone1 = await request({
            op: 'prewarm-grammar',
            grammar: 'root ::= "prewarm-ok"',
          })
          assert.deepEqual(standalone1, { ok: true, cached: false })
          const standalone2 = await request({
            op: 'prewarm-grammar',
            grammar: 'root ::= "prewarm-ok"',
          })
          assert.deepEqual(standalone2, { ok: true, cached: true })

          // Prior prompt_state and active sampler_state must remain completely untouched.
          assert.deepEqual(
            (await request({ op: 'prompt-tokens' }))['tokens'],
            activePromptTokens,
          )
          assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'publishes exact full-vocab grammar forced-mask (+52/+56) and slot-0 subset (+3328/+3332) on deterministic transitions and zeroes on init-sampler, <think>, and free text',
      async () => {
        const endThinkId = readyInfo['end_think_id']
        const eogIds = readyInfo['eog_ids'] as number[]
        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-grammar-subset-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          const clearMagic = Buffer.alloc(4)
          const setHotLogit = (id: number) => {
            logits.fill(-100)
            logits[id] = 100
            writeSync(
              fd,
              Buffer.from(logits.buffer),
              0,
              logits.byteLength,
              logitsOffset,
            )
            writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
          }
          const readU32 = (rel: number): number => {
            const buf = Buffer.alloc(4)
            readSync(fd, buf, 0, 4, tokenOffset + rel)
            return buf.readUInt32LE(0)
          }
          const readSubset = (): number[] => {
            const count = readU32(grammarSubsetCountRel)
            assert.ok(
              count <= 128,
              `Expected grammar subset count <= 128, got ${count}`,
            )
            if (count === 0) {
              return []
            }
            const buf = Buffer.alloc(count * 4)
            readSync(fd, buf, 0, buf.length, tokenOffset + grammarSubsetIdsRel)
            const ids = Array.from({ length: count }, (_, i) =>
              buf.readUInt32LE(i * 4),
            )
            for (let i = 0; i < ids.length; i++) {
              assert.ok(ids[i]! >= 0 && ids[i]! < vocab)
              if (i > 0) {
                assert.ok(
                  ids[i]! > ids[i - 1]!,
                  `Expected strictly ascending subset IDs at index ${i}`,
                )
              }
            }
            return ids
          }

          const schema = {
            type: 'object',
            properties: {
              verdict: {
                type: 'string',
                enum: ['regression', 'no finding', 'unknown'],
              },
              summary: { type: 'string' },
            },
            required: ['verdict', 'summary'],
            additionalProperties: false,
          }
          await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Review this patch.' }],
            reasoning_budget: 8,
            response_format: {
              type: 'json_schema',
              json_schema: { name: 'review_subset', strict: true, schema },
            },
          })

          // Pre-fill forced-mask and subset-count with non-zero sentinels so we
          // prove init-sampler explicitly zeroes +52, +56, and +3328.
          const sentinel = Buffer.alloc(4)
          sentinel.writeUInt32LE(0x12_34_56_78, 0)
          writeSync(fd, sentinel, 0, 4, tokenOffset + grammarForcedMaskLoRel)
          writeSync(fd, sentinel, 0, 4, tokenOffset + grammarForcedMaskHiRel)
          writeSync(fd, sentinel, 0, 4, tokenOffset + grammarSubsetCountRel)

          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 8,
          })
          assert.equal(readU32(grammarForcedMaskLoRel), 0)
          assert.equal(readU32(grammarForcedMaskHiRel), 0)
          assert.equal(readU32(grammarSubsetCountRel), 0)

          // Inside <think>, forced-mask and subset-count must stay 0.
          if (typeof endThinkId === 'number') {
            setHotLogit(42)
            assert.deepEqual(await request({ op: 'sample' }), { token: 42 })
            assert.equal(readU32(grammarForcedMaskLoRel), 0)
            assert.equal(readU32(grammarForcedMaskHiRel), 0)
            assert.equal(readU32(grammarSubsetCountRel), 0)

            // Emit </think> to leave thinking and enter JSON schema grammar.
            setHotLogit(endThinkId)
            assert.deepEqual(await request({ op: 'sample' }), {
              token: endThinkId,
            })
          }

          // Sample up through '{"verdict":' (deterministic enum value transition).
          const prefixEnum = (
            await request({
              op: 'tokenize',
              content: '\n\n{"verdict":',
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
          for (const tok of prefixEnum) {
            setHotLogit(tok)
            assert.deepEqual(await request({ op: 'sample' }), { token: tok })
          }
          const enumSubset = readSubset()
          assert.ok(
            enumSubset.length >= 1 && enumSubset.length <= 128,
            `Expected exact subset in [1, 128] before enum value, got ${enumSubset.length}`,
          )

          // Sample into the free-text string field '"no finding","summary":"'.
          // Free-text allows non-ASCII / thousands of tokens -> subset_count and
          // forced_mask MUST be 0 (never drop valid tokens).
          const toFreeText = (
            await request({
              op: 'tokenize',
              content: '"no finding","summary":"',
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
          for (const tok of toFreeText) {
            setHotLogit(tok)
            assert.deepEqual(await request({ op: 'sample' }), { token: tok })
          }
          assert.equal(readU32(grammarSubsetCountRel), 0)
          assert.equal(readU32(grammarForcedMaskLoRel), 0)
          assert.equal(readU32(grammarForcedMaskHiRel), 0)

          // Close the JSON object 'ok"}' -> only EOG tokens remain allowed.
          const closeJson = (
            await request({
              op: 'tokenize',
              content: 'ok"}',
              add_special: false,
              parse_special: false,
            })
          )['tokens'] as number[]
          for (const tok of closeJson) {
            setHotLogit(tok)
            assert.deepEqual(await request({ op: 'sample' }), { token: tok })
          }
          const eogSubset = readSubset()
          assert.equal(eogSubset.length, eogIds.length)
          for (const eogId of eogIds) {
            assert.ok(
              eogSubset.includes(eogId),
              `Expected EOG token ${eogId} in post-JSON subset`,
            )
          }

          // Verify deterministic tool-call closing transition publishes exact subset
          // (and forced_mask bit 0 when </tool_call> is uniquely forced).
          await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Call lookup.' }],
            reasoning_budget: 0,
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
          const toolPrefix = (
            await request({
              op: 'tokenize',
              content:
                '<tool_call>\n<function=lookup>\n<parameter=receipt>\nA\n</parameter>\n</function>\n',
              add_special: false,
              parse_special: true,
            })
          )['tokens'] as number[]
          const closeTool = (
            await request({
              op: 'tokenize',
              content: '</tool_call>',
              add_special: false,
              parse_special: true,
            })
          )['tokens'] as number[]
          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 0,
          })
          assert.equal(readU32(grammarForcedMaskLoRel), 0)
          assert.equal(readU32(grammarForcedMaskHiRel), 0)
          assert.equal(readU32(grammarSubsetCountRel), 0)
          for (const tok of toolPrefix) {
            setHotLogit(tok)
            assert.deepEqual(await request({ op: 'sample' }), { token: tok })
          }
          const closeToolSubset = readSubset()
          assert.ok(
            closeToolSubset.length >= 1 && closeToolSubset.length <= 128,
            `Expected exact subset in [1, 128] before </tool_call>, got ${closeToolSubset.length}`,
          )
          if (closeTool.length === 1) {
            assert.ok(closeToolSubset.includes(closeTool[0]!))
            if (closeToolSubset.length === 1) {
              assert.equal(readU32(grammarForcedMaskLoRel) & 1, 1)
              assert.equal(readU32(grammarDraftCountRel) >= 1, true)
            }
          }
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'preserves shortest-with-slack across single/double newline post-</think> hints and exact forced_mask on draft slots >= 1',
      async () => {
        const endThinkId = readyInfo['end_think_id']
        if (typeof endThinkId !== 'number') {
          return
        }
        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-hint-longest-m2-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab).fill(-100)
          const clearMagic = Buffer.alloc(4)
          const setHotLogit = (id: number) => {
            logits.fill(-100)
            logits[id] = 100
            writeSync(
              fd,
              Buffer.from(logits.buffer),
              0,
              logits.byteLength,
              logitsOffset,
            )
            writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
          }
          const readU32 = (rel: number): number => {
            const buf = Buffer.alloc(4)
            readSync(fd, buf, 0, 4, tokenOffset + rel)
            return buf.readUInt32LE(0)
          }
          const readDraft = (): number[] => {
            const count = readU32(grammarDraftCountRel)
            if (count === 0) {
              return []
            }
            const buf = Buffer.alloc(count * 4)
            readSync(fd, buf, 0, buf.length, tokenOffset + grammarDraftRel)
            return Array.from({ length: count }, (_, i) =>
              buf.readUInt32LE(i * 4),
            )
          }

          const schema = {
            oneOf: [
              {
                type: 'object',
                properties: {
                  verdict: { const: 'regression' },
                  contract: { type: 'string' },
                  explanation: { type: 'string' },
                },
                required: ['verdict', 'contract', 'explanation'],
                additionalProperties: false,
              },
              {
                type: 'object',
                properties: {
                  verdict: { const: 'no finding' },
                },
                required: ['verdict'],
                additionalProperties: false,
              },
            ],
          }
          await request({
            op: 'apply-template',
            messages: [{ role: 'user', content: 'Review this patch.' }],
            reasoning_budget: 8,
            response_format: {
              type: 'json_schema',
              json_schema: { name: 'review_m2', strict: true, schema },
            },
          })

          const tokenizeFrag = async (content: string): Promise<number[]> =>
            (
              await request({
                op: 'tokenize',
                content,
                add_special: false,
                parse_special: true,
              })
            )['tokens'] as number[]

          const longDouble = await tokenizeFrag(
            '</think>\n\n{"verdict":"regression","contract":"","explanation":""}',
          )
          const shortDouble = await tokenizeFrag(
            '</think>\n\n{"verdict":"no finding"}',
          )
          const longSingle = await tokenizeFrag(
            '</think>\n{"verdict":"regression","contract":"","explanation":""}',
          )
          const fullSingleNoFinding = await tokenizeFrag(
            '</think>\n{"verdict":"no finding"}',
          )
          const singleNewlineToks = await tokenizeFrag('\n')
          assert.equal(singleNewlineToks.length, 1)

          await request({
            op: 'init-sampler',
            logits_path: logitsPath,
            temperature: 0,
            top_k: 1,
            seed: 7,
            reasoning_budget: 8,
            draft_hints: [
              longDouble,
              shortDouble,
              longSingle,
              fullSingleNoFinding,
            ],
          })

          // Step 1: m == 1 (</think>) MUST prefer the earlier shortDouble no-finding branch over long branches.
          setHotLogit(endThinkId)
          assert.deepEqual(await request({ op: 'sample' }), {
            token: endThinkId,
          })
          const afterEndThinkDraft = readDraft()
          assert.deepEqual(
            afterEndThinkDraft.slice(0, shortDouble.length - 1),
            shortDouble.slice(1),
          )

          // Step 2: Emit single '\n' so emitted_tail ends with [</think>, '\n'] (m == 2).
          // Even though longSingle appears earlier, shortest-with-slack MUST pick fullSingleNoFinding.
          setHotLogit(singleNewlineToks[0]!)
          assert.deepEqual(await request({ op: 'sample' }), {
            token: singleNewlineToks[0]!,
          })
          const afterSingleNlDraft = readDraft()
          assert.deepEqual(
            afterSingleNlDraft.slice(0, fullSingleNoFinding.length - 2),
            fullSingleNoFinding.slice(2),
          )
        } finally {
          closeSync(fd)
          rmSync(directory, { recursive: true, force: true })
        }
      },
    )

    testCase(
      'selects exact 0-ULP grammar-subset argmax with lowest-ID tie-break when Top-512 are all rejected',
      async () => {
        const schema = {
          type: 'object',
          properties: {
            verdict: {
              type: 'string',
              enum: ['regression', 'no finding', 'unknown'],
            },
            summary: { type: 'string' },
          },
          required: ['verdict', 'summary'],
          additionalProperties: false,
        }
        await request({
          op: 'apply-template',
          messages: [{ role: 'user', content: 'Return JSON verdict.' }],
          reasoning_budget: 0,
          response_format: {
            type: 'json_schema',
            json_schema: {
              name: 'subset_fallback_check',
              strict: true,
              schema,
            },
          },
        })
        const prefixEnum = (
          await request({
            op: 'tokenize',
            content: '{"verdict":',
            add_special: false,
            parse_special: false,
          })
        )['tokens'] as number[]

        const directory = mkdtempSync(
          path.join(tmpdir(), 'aiah-metal-subset-fallback-test-'),
        )
        const logitsPath = path.join(directory, 'sampler.bin')
        const fd = openSync(logitsPath, 'w+')
        try {
          ftruncateSync(fd, 64 * 1024 * 1024)
          const logits = new Float32Array(vocab)
          const clearMagic = Buffer.alloc(4)
          const writeLogits = () => {
            writeSync(
              fd,
              Buffer.from(logits.buffer),
              0,
              logits.byteLength,
              logitsOffset,
            )
            writeSync(fd, clearMagic, 0, clearMagic.length, tokenOffset + 8)
          }
          const readU32 = (rel: number): number => {
            const buf = Buffer.alloc(4)
            readSync(fd, buf, 0, 4, tokenOffset + rel)
            return buf.readUInt32LE(0)
          }
          const readSubset = (): number[] => {
            const count = readU32(grammarSubsetCountRel)
            if (count === 0) {
              return []
            }
            const buf = Buffer.alloc(count * 4)
            readSync(fd, buf, 0, buf.length, tokenOffset + grammarSubsetIdsRel)
            return Array.from({ length: count }, (_, i) =>
              buf.readUInt32LE(i * 4),
            )
          }
          const advanceToEnum = async () => {
            await request({
              op: 'init-sampler',
              logits_path: logitsPath,
              temperature: 0,
              top_k: 1,
              seed: 7,
              reasoning_budget: 0,
            })
            for (const tok of prefixEnum) {
              logits.fill(-100)
              logits[tok] = 100
              writeLogits()
              assert.deepEqual(await request({ op: 'sample' }), { token: tok })
            }
          }

          await advanceToEnum()
          const exactSubset = readSubset()
          assert.ok(
            exactSubset.length >= 2 && exactSubset.length <= 128,
            `Expected exact subset in [2, 128] before enum value, got ${exactSubset.length}`,
          )
          const allowedLo = exactSubset[0]!
          const allowedHi = exactSubset[exactSubset.length - 1]!
          assert.ok(allowedLo < allowedHi)

          const allowedSet = new Set(exactSubset)
          const disallowedIds: number[] = []
          for (let id = 0; id < vocab && disallowedIds.length < 520; id++) {
            if (!allowedSet.has(id)) {
              disallowedIds.push(id)
            }
          }
          assert.equal(disallowedIds.length, 520)

          // Case 1: All Top-512 logits are grammar-rejected; allowedHi > allowedLo outside Top-512.
          logits.fill(-100)
          for (let i = 0; i < disallowedIds.length; i++) {
            logits[disallowedIds[i]!] = 200 - i * 0.1
          }
          logits[allowedLo] = -10
          logits[allowedHi] = -5
          writeLogits()
          assert.deepEqual(await request({ op: 'sample' }), {
            token: allowedHi,
          })

          // Case 2: Exact tie outside Top-512 must pick the lower token ID (0-ULP greedy contract).
          await advanceToEnum()
          logits.fill(-100)
          for (let i = 0; i < disallowedIds.length; i++) {
            logits[disallowedIds[i]!] = 200 - i * 0.1
          }
          logits[allowedLo] = -5
          logits[allowedHi] = -5
          writeLogits()
          assert.deepEqual(await request({ op: 'sample' }), {
            token: allowedLo,
          })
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
