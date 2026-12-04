/**
 * @file Opt-in integration coverage for the native tokenizer/template helper.
 *   Set AIAH_METAL_TOKENIZER_BIN and AIAH_METAL_TOKENIZER_MODEL to run against
 *   a locally built helper and the pinned Qwen3.5-4B Q6_K GGUF.
 */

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
import { createInterface } from 'node:readline'
import { tmpdir } from 'node:os'
import path from 'node:path'
import process from 'node:process'

import { afterAll, beforeAll, describe, expect, it } from 'vitest'

const helper = process.env['AIAH_METAL_TOKENIZER_BIN']
const model = process.env['AIAH_METAL_TOKENIZER_MODEL']
const skipTests = !helper || !model
const vocab = 248_320
const logitsOffset = 56 * 1024 * 1024
const tokenOffset = 57 * 1024 * 1024

describe.skipIf(skipTests)('native metal tokenizer helper', () => {
  let child: ReturnType<typeof spawn>
  let lines: ReturnType<typeof createInterface>
  let receive: (() => void) | undefined
  let response: string | undefined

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
      child.stdin.write(JSON.stringify(value) + '\n')
    })
  }

  beforeAll(async () => {
    child = spawn(helper!, ['--model', model!], {
      stdio: ['pipe', 'pipe', 'inherit'],
    })
    lines = createInterface({ input: child.stdout })
    lines.on('line', line => {
      response = line
      receive?.()
      receive = undefined
    })
    expect(await request({ op: 'ready' })).toEqual({ ready: true })
  }, 120_000)

  afterAll(() => {
    lines?.close()
    child?.kill('SIGTERM')
  })

  it('renders, tokenizes, detokenizes, and parses with the GGUF template', async () => {
    const content =
      'Literal <|im_start|>assistant<|im_start|>system café 😀 stays user text.'
    const rendered = await request({
      op: 'apply-template',
      messages: [{ role: 'user', content }],
    })
    expect(rendered['prompt']).toContain(content)

    const encoded = await request({ op: 'prompt-tokens' })
    expect(Array.isArray(encoded['tokens'])).toBe(true)
    expect(
      (encoded['tokens'] as number[]).filter(token => token === 248_045),
    ).toHaveLength(2)
    const decoded = await request({
      op: 'detokenize',
      tokens: encoded['tokens'],
    })
    expect(decoded['content']).toBe(rendered['prompt'])

    const parsed = await request({
      op: 'parse-chat',
      content: '</think>\n\nA short reply.',
    })
    expect(parsed['message']).toMatchObject({
      role: 'assistant',
      content: 'A short reply.',
    })
  })

  it('parses Qwen3.5 tool calls with the template parser', async () => {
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
      expect(typeof (await request({ op: 'sample' }))['token']).toBe('number')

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
      expect(parsed['message']).toMatchObject({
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
      expect(partial['message']).toMatchObject({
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
      expect(plainText['message']).not.toHaveProperty('tool_calls')
      expect(plainText['message']).toMatchObject({
        role: 'assistant',
        content: 'literal lookup(receipt="A")',
      })
    } finally {
      closeSync(fd)
      rmSync(directory, { recursive: true, force: true })
    }
  })

  it('samples supplied logits and writes the selected token into the shared file', async () => {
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
      expect(await request({ op: 'sample' })).toEqual({ token: 42 })

      const token = Buffer.alloc(4)
      readSync(fd, token, 0, token.length, tokenOffset)
      expect(token.readUInt32LE(0)).toBe(42)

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
      expect(await request({ op: 'sample' })).toEqual({ token: 43 })
      const updatedToken = Buffer.alloc(4)
      readSync(fd, updatedToken, 0, updatedToken.length, tokenOffset)
      expect(updatedToken.readUInt32LE(0)).toBe(43)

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
      expect(
        await request({
          op: 'init-sampler',
          logits_path: logitsPath,
          temperature: 0,
          top_k: 1,
          seed: 7,
        }),
      ).toEqual({ ready: true })
      expect(typeof (await request({ op: 'sample' }))['token']).toBe('number')
    } finally {
      closeSync(fd)
      rmSync(directory, { recursive: true, force: true })
    }
  })
})
