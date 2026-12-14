import { EventEmitter } from 'node:events'
import type { ServerResponse } from 'node:http'
import nock from 'nock'
import { afterEach, describe, expect, it } from 'vitest'

import { createLlamaServerBackend } from '../../src/backends/llama-server.mts'
import { runBatchEntries } from '../../src/cli/batch.mts'
import { runCli } from '../../src/cli/run.mts'
import { createAiahModel } from '../../src/model/index.mts'
import {
  handleNativeAnthropicMessage,
  handleNativeChatCompletion,
  streamChatResponse,
  type ShimState,
} from '../../src/shim/server.mts'
import {
  formatProofBadge,
  formatProofCommentBadge,
  formatProofHeader,
  parseInferenceProof,
  parseProofHeader,
  PROOF_OF_INFERENCE_HEADER_NAME,
  readProofFromHeaders,
} from '../../src/proof.mts'
import {
  computeInferenceReceipt,
  verifyInferenceReceipt,
  verifyProofHeader,
  verifyProofPayload,
  verifyReceiptTranscript,
} from '../../src/proof-verify.mts'
import { renderProofBadgeSection } from '../../scripts/pullfrog/publish.mts'
import {
  reportDiagnostics,
  resolveReviewConcurrency,
  type ReviewUnit,
} from '../../scripts/pullfrog/review.mts'
import { extractProofBadgeFromDiagnostics } from '../../scripts/pullfrog/review-workflow.mts'
import { triageAlerts } from '../../src/tasks/triage.mts'

const ELF_SHA = '1'.repeat(64)
const MODEL_SHA = '2'.repeat(64)
const MTP_SHA = '3'.repeat(64)

function sampleInput() {
  return {
    elfSha256: ELF_SHA,
    modelSha256: MODEL_SHA,
    mtpSha256: MTP_SHA,
    isa: 'avx512-vnni',
    prompt: 'Review this patch.',
    output: '{"verdict":"no finding"}',
    outputTokens: [101, 202, 303],
    zeroUlp: true,
  } as const
}

afterEach(() => {
  nock.cleanAll()
})

describe('Proof-of-Inference receipts, client capture, CLI verifier, and Pullfrog wiring', () => {
  it('computes, formats, parses, and verifies receipts and compact badges', () => {
    const input = sampleInput()
    const receipt = computeInferenceReceipt(input)
    const header = formatProofHeader(receipt)

    expect(verifyInferenceReceipt(receipt, input)).toBe(true)
    expect(verifyReceiptTranscript(receipt)).toBe(true)
    expect(verifyProofHeader(header, receipt)).toBe(true)

    const parsed = parseProofHeader(`X-Aiah-Proof: ${header}`)
    expect(parsed).toEqual({
      version: 1,
      receiptSha256: receipt.receiptSha256,
      modelPrefix: MODEL_SHA.slice(0, 12),
      elfPrefix: ELF_SHA.slice(0, 12),
      mtpPrefix: MTP_SHA.slice(0, 12),
      isa: 'avx512-vnni',
      zeroUlp: true,
    })

    const withRaw = parseInferenceProof(header)
    expect(withRaw?.rawHeader).toBe(header)

    const badge = formatProofBadge(header)
    expect(badge).toBe(
      `0-ULP verified · sha256:${receipt.receiptSha256.slice(0, 12)} · avx512-vnni`,
    )
    expect(formatProofBadge(header, { fullDigest: true })).toBe(
      `0-ULP verified · sha256:${receipt.receiptSha256} · avx512-vnni`,
    )

    const commentBadge = formatProofCommentBadge(header)
    expect(commentBadge).toContain(`<!-- aiah-proof:${header} -->`)
    expect(commentBadge).toContain(`\`${badge}\``)

    // Rejects tampered inputs and malformed headers.
    expect(
      verifyInferenceReceipt(receipt, { ...input, output: 'tampered' }),
    ).toBe(false)
    expect(
      verifyReceiptTranscript({ ...receipt, receiptSha256: 'f'.repeat(64) }),
    ).toBe(false)
    expect(parseProofHeader('v=2;receipt=bad')).toBeNull()
    expect(readProofFromHeaders(new Headers())).toBeUndefined()
    expect(
      readProofFromHeaders(
        new Headers({ [PROOF_OF_INFERENCE_HEADER_NAME]: header }),
      )?.receiptSha256,
    ).toBe(receipt.receiptSha256)
  })

  it('captures X-Aiah-Proof end-to-end across buffered JSON and SSE streaming completions', async () => {
    const input = sampleInput()
    const receipt = computeInferenceReceipt(input)
    const header = formatProofHeader(receipt)
    const url = 'http://127.0.0.1:18491'

    const replyJson = JSON.stringify({
      sentences: ['Critical: 2 issues found.'],
      topConcern: 'critical',
    })

    // 1. Health probe + model detection probe + structured prompt capture X-Aiah-Proof header.
    const scope = nock(url)
      .get('/health')
      .reply(200, { status: 'ok' })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: 'Qwen3.5-4B' },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .reply(
        200,
        {
          choices: [
            {
              index: 0,
              message: { content: replyJson },
              finish_reason: 'stop',
            },
          ],
        },
        { [PROOF_OF_INFERENCE_HEADER_NAME]: header },
      )
      .post('/v1/chat/completions')
      .reply(
        200,
        [
          'data: {"choices":[{"index":0,"delta":{"content":"hello "},"finish_reason":null}]}',
          `data: {"choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}],"x_aiah_proof":"${header}"}`,
          'data: [DONE]',
          '',
        ].join('\n\n'),
        { 'content-type': 'text/event-stream' },
      )

    const backend = createLlamaServerBackend({ url })
    const model = await createAiahModel({ backend, temperature: 0, topK: 1 })

    const taskRes = await triageAlerts(model, 'Critical: 2')
    expect(taskRes.ok).toBe(true)
    expect(taskRes.proof).toEqual({
      version: 1,
      receiptSha256: receipt.receiptSha256,
      modelPrefix: MODEL_SHA.slice(0, 12),
      elfPrefix: ELF_SHA.slice(0, 12),
      mtpPrefix: MTP_SHA.slice(0, 12),
      isa: 'avx512-vnni',
      zeroUlp: true,
      rawHeader: header,
    })

    const streamRes = await model.promptStreaming('Say hello world')
    expect(streamRes.raw).toBe('hello world')
    expect(streamRes.proof?.receiptSha256).toBe(receipt.receiptSha256)
    expect(streamRes.proof?.rawHeader).toBe(header)

    // 2. Buffered JSON fallback to body x_aiah_proof (valid & malformed),
    // streaming HTTP header X-Aiah-Proof, and failed structured parse retaining proof.
    const extraScope = nock(url)
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: replyJson },
            finish_reason: 'stop',
          },
        ],
        x_aiah_proof: header,
      })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: '{"wrong":1}' },
            finish_reason: 'stop',
          },
        ],
        x_aiah_proof: header,
      })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: replyJson },
            finish_reason: 'stop',
          },
        ],
        x_aiah_proof: 'malformed-body-proof',
      })
      .post('/v1/chat/completions')
      .reply(
        200,
        [
          'data: {"choices":[{"index":0,"delta":{"content":"hdr"},"finish_reason":"stop"}]}',
          'data: [DONE]',
          '',
        ].join('\n\n'),
        {
          'content-type': 'text/event-stream',
          [PROOF_OF_INFERENCE_HEADER_NAME]: header,
        },
      )

    const bodyProofRes = await triageAlerts(model, 'Critical: 2')
    expect(bodyProofRes.ok).toBe(true)
    expect(bodyProofRes.proof?.receiptSha256).toBe(receipt.receiptSha256)

    const failedWithProof = await model.promptStructured('return valid json', {
      prefill: '',
      retries: 0,
      schema: {
        parse(): { answer: string } {
          throw new Error('schema mismatch')
        },
      },
    })
    expect(failedWithProof.ok).toBe(false)
    expect(failedWithProof.proof?.receiptSha256).toBe(receipt.receiptSha256)

    const badBodyProofRes = await triageAlerts(model, 'Critical: 2')
    expect(badBodyProofRes.ok).toBe(true)
    expect(badBodyProofRes.proof).toBeUndefined()

    const hdrStreamRes = await model.promptStreaming('Header stream')
    expect(hdrStreamRes.raw).toBe('hdr')
    expect(hdrStreamRes.proof?.receiptSha256).toBe(receipt.receiptSha256)

    scope.done()
    extraScope.done()
  })

  it('verifies headers, transcripts, and full bundles offline via aiah verify-proof and supports --proof and batch proofs', async () => {
    const input = sampleInput()
    const receipt = computeInferenceReceipt(input)
    const header = formatProofHeader(receipt)

    // 1. Header-only verification.
    const out1: string[] = []
    const err1: string[] = []
    expect(
      await runCli(['verify-proof'], {
        readStdin: async () => header,
        stdout: line => out1.push(line),
        stderr: line => err1.push(line),
      }),
    ).toBe(0)
    expect(JSON.parse(out1[0]!)).toMatchObject({
      ok: true,
      mode: 'header',
      badge: formatProofBadge(header),
    })

    // 2. Full cryptographic bundle verification.
    const out2: string[] = []
    expect(
      await runCli(['verify-proof'], {
        readStdin: async () => JSON.stringify({ receipt, input, header }),
        stdout: line => out2.push(line),
        stderr: () => undefined,
      }),
    ).toBe(0)
    expect(JSON.parse(out2[0]!)).toMatchObject({
      ok: true,
      mode: 'receipt',
      headerMatches: true,
    })

    // 3. Tampered bundle fails with exit code 1.
    const out3: string[] = []
    const err3: string[] = []
    expect(
      await runCli(['verify-proof'], {
        readStdin: async () =>
          JSON.stringify({
            receipt,
            input: { ...input, output: 'tampered output' },
          }),
        stdout: line => out3.push(line),
        stderr: line => err3.push(line),
      }),
    ).toBe(1)
    expect(JSON.parse(out3[0]!).ok).toBe(false)
    expect(err3.join('\n')).toContain('verify-proof')

    // 4. Empty input exits 2.
    expect(
      await runCli(['verify-proof'], {
        readStdin: async () => '   ',
        stdout: () => undefined,
        stderr: () => undefined,
      }),
    ).toBe(2)

    // 5. Standalone receipt transcript check via verifyProofPayload.
    expect(verifyProofPayload(JSON.stringify(receipt))).toMatchObject({
      ok: true,
      mode: 'transcript',
    })

    // 5b. { input, header } bundle verifies cryptographically (and rejects tampering).
    expect(verifyProofPayload(JSON.stringify({ input, header }))).toMatchObject(
      {
        ok: true,
        mode: 'header-input',
        headerMatches: true,
      },
    )
    expect(
      verifyProofPayload(
        JSON.stringify({
          input: { ...input, output: 'tampered output' },
          header,
        }),
      ),
    ).toMatchObject({
      ok: false,
      mode: 'header-input',
      headerMatches: false,
    })

    // 5c. Malformed receipt must never silently fall through to header-only ok.
    expect(
      verifyProofPayload(JSON.stringify({ receipt: { bad: true }, header })),
    ).toMatchObject({
      ok: false,
      mode: 'invalid',
    })
    expect(verifyProofPayload(JSON.stringify({ input }))).toMatchObject({
      ok: false,
      mode: 'invalid',
    })

    // 5d. --proof CLI usage rejections on non-task commands and with --raw.
    for (const cmd of ['backends', 'batch', 'serve', 'verify-proof']) {
      expect(
        await runCli([cmd, '--proof'], {
          readStdin: async () => '',
          stdout: () => undefined,
          stderr: () => undefined,
        }),
      ).toBe(2)
    }
    expect(
      await runCli(['triage', '--raw', '--proof'], {
        readStdin: async () => '',
        stdout: () => undefined,
        stderr: () => undefined,
      }),
    ).toBe(2)

    // 5e. verify-proof missing --input file exits 2, unexpected readStdin error propagates.
    expect(
      await runCli(
        ['verify-proof', '--input', '/nonexistent/aiah-proof.json'],
        {
          readStdin: async () => '',
          stdout: () => undefined,
          stderr: () => undefined,
        },
      ),
    ).toBe(2)
    await expect(
      runCli(['verify-proof'], {
        readStdin: async () => {
          throw new Error('stdin boom')
        },
        stdout: () => undefined,
        stderr: () => undefined,
      }),
    ).rejects.toThrow('stdin boom')

    // 6. --proof on a task command wraps { data, proof, badge } and batch attaches proof.
    const url = 'http://127.0.0.1:18492'
    const replyJson = JSON.stringify({
      sentences: ['Critical: 1 issue found.'],
      topConcern: 'critical',
    })
    const scope = nock(url)
      .get('/health')
      .times(3)
      .reply(200, { status: 'ok' })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: 'Qwen3.5-4B' },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .reply(
        200,
        {
          choices: [
            {
              index: 0,
              message: { content: replyJson },
              finish_reason: 'stop',
            },
          ],
        },
        { [PROOF_OF_INFERENCE_HEADER_NAME]: header },
      )
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: 'Qwen3.5-4B' },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .reply(
        200,
        {
          choices: [
            {
              index: 0,
              message: { content: replyJson },
              finish_reason: 'stop',
            },
          ],
        },
        { [PROOF_OF_INFERENCE_HEADER_NAME]: header },
      )

    const outProof: string[] = []
    expect(
      await runCli(['triage', '--proof'], {
        backend: createLlamaServerBackend({ url }),
        env: {},
        readStdin: async () => 'Critical: 1',
        stdout: line => outProof.push(line),
        stderr: () => undefined,
      }),
    ).toBe(0)
    const parsedProofEnvelope = JSON.parse(outProof[0]!)
    expect(parsedProofEnvelope).toMatchObject({
      data: { topConcern: 'critical' },
      badge: formatProofBadge(header),
      proof: { receiptSha256: receipt.receiptSha256 },
    })
    expect(verifyProofPayload(outProof[0]!)).toMatchObject({
      ok: true,
      mode: 'header',
      badge: formatProofBadge(header),
    })

    const batchModel = await createAiahModel({
      backend: createLlamaServerBackend({ url }),
      temperature: 0,
      topK: 1,
    })
    const batchLines: string[] = []
    await runBatchEntries(
      batchModel,
      [{ id: 'item-1', task: 'triage', input: 'Critical: 1' }],
      10_000,
      line => batchLines.push(line),
    )
    expect(JSON.parse(batchLines[0]!)).toMatchObject({
      id: 'item-1',
      ok: true,
      proof: { receiptSha256: receipt.receiptSha256 },
    })

    // 7. Standard task command (without --proof) logs proof header to stderr,
    // --proof without proof omits badge/proof, and failed batch entry retains proof.
    const extraCliScope = nock(url)
      .get('/health')
      .times(5)
      .reply(200, { status: 'ok' })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: 'Qwen3.5-4B' },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .reply(
        200,
        {
          choices: [
            {
              index: 0,
              message: { content: replyJson },
              finish_reason: 'stop',
            },
          ],
        },
        { [PROOF_OF_INFERENCE_HEADER_NAME]: header },
      )
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: 'Qwen3.5-4B' },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: replyJson },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .reply(200, {
        choices: [
          {
            index: 0,
            message: { content: 'Qwen3.5-4B' },
            finish_reason: 'stop',
          },
        ],
      })
      .post('/v1/chat/completions')
      .times(3)
      .reply(
        200,
        {
          choices: [
            {
              index: 0,
              message: { content: '{"bad":"shape"}' },
              finish_reason: 'stop',
            },
          ],
        },
        { [PROOF_OF_INFERENCE_HEADER_NAME]: header },
      )

    const stderrProof: string[] = []
    expect(
      await runCli(['triage'], {
        backend: createLlamaServerBackend({ url }),
        env: {},
        readStdin: async () => 'Critical: 1',
        stdout: () => undefined,
        stderr: line => stderrProof.push(line),
      }),
    ).toBe(0)
    expect(stderrProof.join('\n')).toContain(`X-Aiah-Proof: ${header}`)

    const noProofEnvelope: string[] = []
    expect(
      await runCli(['triage', '--proof'], {
        backend: createLlamaServerBackend({ url }),
        env: {},
        readStdin: async () => 'Critical: 1',
        stdout: line => noProofEnvelope.push(line),
        stderr: () => undefined,
      }),
    ).toBe(0)
    expect(JSON.parse(noProofEnvelope[0]!)).toEqual({
      data: {
        sentences: ['Critical: 1 issue found.'],
        topConcern: 'critical',
      },
    })

    const failBatchModel = await createAiahModel({
      backend: createLlamaServerBackend({ url }),
      temperature: 0,
      topK: 1,
    })
    const failBatchLines: string[] = []
    await runBatchEntries(
      failBatchModel,
      [{ id: 'item-fail', task: 'triage', input: 'Critical: 1' }],
      10_000,
      line => failBatchLines.push(line),
    )
    expect(JSON.parse(failBatchLines[0]!)).toMatchObject({
      id: 'item-fail',
      ok: false,
      proof: { receiptSha256: receipt.receiptSha256 },
    })

    scope.done()
    extraCliScope.done()
  })

  it('dispatches Pullfrog multi-hunk diagnostics concurrently (4-way batching) and renders PR comment badges', async () => {
    const receipt = computeInferenceReceipt(sampleInput())
    const header = formatProofHeader(receipt)

    expect(
      resolveReviewConcurrency({ AIAH_METAL_BATCH_CONCURRENCY: '4' }),
    ).toBe(4)
    expect(
      resolveReviewConcurrency({
        AIAH_REVIEW_CONCURRENCY: '2',
        AIAH_METAL_BATCH_CONCURRENCY: '4',
      }),
    ).toBe(2)
    expect(resolveReviewConcurrency({})).toBe(1)

    const badgeSection = renderProofBadgeSection(header)
    expect(badgeSection).toContain(
      `0-ULP verified · sha256:${receipt.receiptSha256.slice(0, 12)} · avx512-vnni`,
    )
    expect(renderProofBadgeSection('malformed-proof')).toBeUndefined()

    expect(
      extractProofBadgeFromDiagnostics(
        `Model diagnostics attempted 4 of 4 eligible hunks.\nX-Aiah-Proof: ${header}\n`,
      ),
    ).toContain(
      `0-ULP verified · sha256:${receipt.receiptSha256.slice(0, 12)} · avx512-vnni`,
    )

    // Verify 4 concurrent hunks actually overlap in flight!
    const url = 'http://127.0.0.1:18493'
    let inFlight = 0
    let maxInFlight = 0
    const scope = nock(url)
      .post('/v1/chat/completions')
      .times(4)
      .reply(async () => {
        inFlight += 1
        maxInFlight = Math.max(maxInFlight, inFlight)
        await new Promise(resolve => setTimeout(resolve, 25))
        inFlight -= 1
        return [
          200,
          {
            choices: [
              {
                index: 0,
                finish_reason: 'stop',
                message: { content: '{"verdict":"no finding"}' },
              },
            ],
          },
          { [PROOF_OF_INFERENCE_HEADER_NAME]: header },
        ]
      })

    const units: ReviewUnit[] = [0, 1, 2, 3].map(i => ({
      path: `src/file-${i}.mts`,
      line: 10 + i,
      side: 'head',
      patch: `@@ -10,1 +10,1 @@\n-const x = ${i}\n+const x = ${i + 1}`,
    }))

    const proofs = await reportDiagnostics(
      units,
      '',
      new URL(`${url}/v1/chat/completions`),
      AbortSignal.timeout(10_000),
      { concurrency: 4 },
    )
    expect(maxInFlight).toBe(4)
    expect(proofs).toHaveLength(4)
    expect(proofs[0]?.receiptSha256).toBe(receipt.receiptSha256)
    scope.done()
  })

  it('forwards X-Aiah-Proof across shim native OpenAI/Anthropic JSON and non-native OpenAI SSE', async () => {
    const receipt = computeInferenceReceipt(sampleInput())
    const header = formatProofHeader(receipt)
    const parsedProof = parseInferenceProof(header)!

    const makeResponse = () => {
      const ee = new EventEmitter()
      let statusCode = 0
      let headers: Record<string, string> = {}
      const chunks: string[] = []
      let writableEnded = false
      const res = Object.assign(ee, {
        destroyed: false,
        headersSent: false,
        get writableEnded() {
          return writableEnded
        },
        writeHead(status: number, hdrs: Record<string, string>) {
          statusCode = status
          headers = hdrs
          res.headersSent = true
          return res
        },
        write(chunk: string) {
          chunks.push(chunk)
          return true
        },
        end(chunk?: string) {
          if (chunk !== undefined) {
            chunks.push(chunk)
          }
          writableEnded = true
          return res
        },
      })
      return {
        res: res as unknown as ServerResponse,
        getStatus: () => statusCode,
        getHeaders: () => headers,
        getBody: () => chunks.join(''),
      }
    }

    const baseState: ShimState = {
      backendName: 'llama-server',
      factory: {
        create: async () => ({
          streamChunkMode: 'delta',
          lastProof: () => parsedProof,
          prompt: async () => 'hello',
          promptStreaming: async function* () {
            yield 'hello '
            yield 'world'
          },
        }),
      },
      log: () => undefined,
      maxBodyBytes: 1024 * 1024,
      modelId: 'llama-server',
      nativeChatCompletion: async () =>
        new Response(
          JSON.stringify({
            id: 'chatcmpl-1',
            object: 'chat.completion',
            created: 1,
            model: 'llama-server',
            choices: [
              {
                index: 0,
                message: { role: 'assistant', content: 'ok' },
                finish_reason: 'stop',
              },
            ],
            usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          }),
          {
            status: 200,
            headers: {
              'content-type': 'application/json',
              [PROOF_OF_INFERENCE_HEADER_NAME]: header,
            },
          },
        ),
      toolTraceEnabled: false,
    }

    // 1. Native buffered OpenAI forwards X-Aiah-Proof header.
    const openaiOut = makeResponse()
    const openaiReq = {
      model: 'llama-server',
      messages: [{ role: 'user' as const, content: 'hi' }],
    }
    await handleNativeChatCompletion(
      baseState,
      openaiReq,
      JSON.stringify(openaiReq),
      openaiOut.res,
    )
    expect(openaiOut.getStatus()).toBe(200)
    expect(openaiOut.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(header)

    // 2. Native buffered Anthropic forwards X-Aiah-Proof header.
    const anthropicOut = makeResponse()
    await handleNativeAnthropicMessage(
      baseState,
      {
        model: 'llama-server',
        max_tokens: 16,
        messages: [{ role: 'user', content: 'hi' }],
      },
      5,
      anthropicOut.res,
    )
    expect(anthropicOut.getStatus()).toBe(200)
    expect(anthropicOut.getHeaders()[PROOF_OF_INFERENCE_HEADER_NAME]).toBe(
      header,
    )

    // 3. Non-native OpenAI SSE emits x_aiah_proof on final frame.
    const sseOut = makeResponse()
    await streamChatResponse(
      baseState,
      {
        model: 'llama-server',
        stream: true,
        messages: [{ role: 'user', content: 'hi' }],
      },
      [{ role: 'user', content: 'hi' }],
      5,
      sseOut.res,
    )
    expect(sseOut.getStatus()).toBe(200)
    expect(sseOut.getBody()).toContain(`"x_aiah_proof":"${header}"`)
  })

  it('validates all proof formatting, parsing, badge, and offline verification edge cases', () => {
    const input = sampleInput()
    const receipt = computeInferenceReceipt(input)
    const header = formatProofHeader(receipt)

    // Without mtpSha256, Uint8Array prompt/output, zeroUlp: false, and default zeroUlp: undefined.
    const noMtpInput = {
      elfSha256: ELF_SHA,
      modelSha256: MODEL_SHA,
      isa: 'avx2',
      prompt: new TextEncoder().encode('prompt bytes'),
      output: new TextEncoder().encode('output bytes'),
      outputTokens: [1, 2],
      zeroUlp: false,
    }
    const noMtpReceipt = computeInferenceReceipt(noMtpInput)
    expect(noMtpReceipt.mtpSha256).toBeUndefined()
    expect(noMtpReceipt.zeroUlp).toBe(false)
    expect(verifyReceiptTranscript(noMtpReceipt)).toBe(true)
    expect(verifyInferenceReceipt(noMtpReceipt, noMtpInput)).toBe(true)
    expect(verifyInferenceReceipt(receipt, noMtpInput)).toBe(false)
    expect(
      verifyInferenceReceipt(
        { ...noMtpReceipt, mtpSha256: MTP_SHA },
        noMtpInput,
      ),
    ).toBe(false)
    expect(
      verifyInferenceReceipt({ ...receipt, mtpSha256: undefined }, input),
    ).toBe(false)

    const defaultZeroUlp = computeInferenceReceipt({
      elfSha256: ELF_SHA,
      modelSha256: MODEL_SHA,
      isa: 'avx2',
      prompt: 'p',
      output: 'o',
      outputTokens: [],
    })
    expect(defaultZeroUlp.zeroUlp).toBe(true)

    const noMtpHeader = formatProofHeader(noMtpReceipt)
    expect(noMtpHeader).toContain('ulp=1')
    expect(noMtpHeader).not.toContain('mtp=')
    expect(verifyProofHeader(noMtpHeader, noMtpReceipt)).toBe(true)
    expect(verifyProofHeader(header, noMtpReceipt)).toBe(false)
    expect(verifyProofHeader('bad-header', receipt)).toBe(false)

    // Parsed header without mtp and non-0-ULP badge formatting.
    const parsedNoMtp = parseProofHeader(noMtpHeader)!
    expect(parsedNoMtp.mtpPrefix).toBeUndefined()
    expect(parsedNoMtp.zeroUlp).toBe(false)
    expect(formatProofBadge(parsedNoMtp)).toBe(
      `verified · sha256:${noMtpReceipt.receiptSha256.slice(0, 12)} · avx2`,
    )

    // formatProofCommentBadge across InferenceProof, InferenceReceipt, and plain ParsedProofHeader.
    const parsedProof = parseInferenceProof(header)!
    expect(formatProofCommentBadge(parsedProof)).toContain(
      `<!-- aiah-proof:${header} -->`,
    )
    expect(formatProofCommentBadge(receipt)).toContain(
      `<!-- aiah-proof:${header} -->`,
    )
    expect(formatProofCommentBadge(parsedNoMtp)).toBe(
      `\`${formatProofBadge(parsedNoMtp)}\``,
    )

    // Validation errors in proof.mts.
    expect(() =>
      formatProofHeader({ ...receipt, receiptSha256: 'not-hex' }),
    ).toThrow(RangeError)
    expect(() => formatProofHeader({ ...receipt, isa: 'bad isa!' })).toThrow(
      RangeError,
    )
    expect(() => formatProofBadge('invalid-header')).toThrow(RangeError)

    // Malformed proof headers in parseProofHeader / parseInferenceProof / readProofFromHeaders.
    for (const bad of [
      '',
      'X-Aiah-Proof:   ',
      'v=1;broken',
      'v=1;=value',
      'v=1;unknown=abc',
      'v=1;v=1',
      'v=1;isa=  ',
      `v=1;receipt=${receipt.receiptSha256};model=${MODEL_SHA.slice(0, 12)};elf=${ELF_SHA.slice(0, 12)};isa=avx2;ulp=2`,
      `v=1;receipt=${receipt.receiptSha256};model=short;elf=${ELF_SHA.slice(0, 12)};isa=avx2;ulp=0`,
      `v=1;receipt=${receipt.receiptSha256};model=${MODEL_SHA.slice(0, 12)};elf=${ELF_SHA.slice(0, 12)};isa=avx2;ulp=0;mtp=bad`,
    ]) {
      expect(parseProofHeader(bad)).toBeNull()
      expect(parseInferenceProof(bad)).toBeNull()
    }
    expect(
      readProofFromHeaders({
        get: name => (name === 'x-aiah-proof' ? header : null),
      })?.receiptSha256,
    ).toBe(receipt.receiptSha256)
    expect(
      readProofFromHeaders(
        new Headers({ [PROOF_OF_INFERENCE_HEADER_NAME]: 'not-a-proof' }),
      ),
    ).toBeUndefined()

    // Validation errors in proof-verify.mts.
    expect(() =>
      computeInferenceReceipt({ ...input, elfSha256: 'short' }),
    ).toThrow(RangeError)
    expect(() => computeInferenceReceipt({ ...input, isa: ' ' })).toThrow(
      RangeError,
    )
    expect(() =>
      computeInferenceReceipt({ ...input, outputTokens: [-1] }),
    ).toThrow(RangeError)
    expect(() =>
      computeInferenceReceipt({ ...input, outputTokens: [1.5] }),
    ).toThrow(RangeError)
    expect(() =>
      computeInferenceReceipt({ ...input, outputTokens: [0x1_00_00_00_00] }),
    ).toThrow(RangeError)

    // verifyReceiptTranscript & verifyInferenceReceipt defensive rejections.
    expect(
      verifyReceiptTranscript({
        ...receipt,
        version: 2 as unknown as 1,
      }),
    ).toBe(false)
    expect(verifyReceiptTranscript({ ...receipt, tokenCount: -1 })).toBe(false)
    expect(verifyReceiptTranscript({ ...receipt, elfSha256: 'bad' })).toBe(
      false,
    )
    expect(
      verifyInferenceReceipt({ ...receipt, version: 2 as unknown as 1 }, input),
    ).toBe(false)
    expect(
      verifyInferenceReceipt(receipt, { ...input, elfSha256: 'bad' }),
    ).toBe(false)
    expect(
      verifyInferenceReceipt({ ...receipt, elfSha256: 'abcd' }, input),
    ).toBe(false)

    // verifyProofPayload across all modes and error branches.
    expect(verifyProofPayload('   ')).toMatchObject({
      ok: false,
      mode: 'invalid',
    })
    expect(verifyProofPayload('{not json')).toMatchObject({
      ok: false,
      mode: 'invalid',
    })
    expect(verifyProofPayload('{}')).toMatchObject({
      ok: false,
      mode: 'invalid',
    })
    expect(verifyProofPayload('malformed-header')).toMatchObject({
      ok: false,
      mode: 'header',
    })
    expect(verifyProofPayload(`X-Aiah-Proof: ${header}`)).toMatchObject({
      ok: true,
      mode: 'header',
      header,
    })
    expect(
      verifyProofPayload(JSON.stringify({ receipt: 'not-an-object' })),
    ).toMatchObject({ ok: false, mode: 'invalid' })
    expect(
      verifyProofPayload(JSON.stringify({ receipt, input: 'not-an-object' })),
    ).toMatchObject({ ok: false, mode: 'receipt' })
    expect(
      verifyProofPayload(JSON.stringify({ receipt, input })),
    ).toMatchObject({ ok: true, mode: 'receipt', header })
    expect(
      verifyProofPayload(
        JSON.stringify({ receipt, input, header: noMtpHeader }),
      ),
    ).toMatchObject({
      ok: false,
      mode: 'receipt',
      headerMatches: false,
    })

    // header-receipt mode (valid, mismatched header, tampered transcript).
    expect(
      verifyProofPayload(JSON.stringify({ receipt, header })),
    ).toMatchObject({
      ok: true,
      mode: 'header-receipt',
      headerMatches: true,
    })
    expect(
      verifyProofPayload(JSON.stringify({ receipt, header: noMtpHeader })),
    ).toMatchObject({
      ok: false,
      mode: 'header-receipt',
      headerMatches: false,
    })
    expect(
      verifyProofPayload(
        JSON.stringify({
          receipt: { ...receipt, receiptSha256: 'f'.repeat(64) },
          header,
        }),
      ),
    ).toMatchObject({
      ok: false,
      mode: 'header-receipt',
    })

    // standalone tampered transcript.
    expect(
      verifyProofPayload(
        JSON.stringify({ ...receipt, receiptSha256: 'f'.repeat(64) }),
      ),
    ).toMatchObject({
      ok: false,
      mode: 'transcript',
    })

    // rawHeader extraction + header-only malformed.
    expect(
      verifyProofPayload(JSON.stringify({ rawHeader: header })),
    ).toMatchObject({
      ok: true,
      mode: 'header',
      header,
    })
    expect(verifyProofPayload(JSON.stringify({ header: 'bad' }))).toMatchObject(
      {
        ok: false,
        mode: 'header',
      },
    )

    // header-input error branches.
    expect(
      verifyProofPayload(JSON.stringify({ header: 'bad', input })),
    ).toMatchObject({
      ok: false,
      mode: 'header-input',
    })
    expect(
      verifyProofPayload(JSON.stringify({ header, input: 'bad' })),
    ).toMatchObject({
      ok: false,
      mode: 'header-input',
    })
    expect(
      verifyProofPayload(
        JSON.stringify({ header, input: { ...input, elfSha256: 'bad' } }),
      ),
    ).toMatchObject({
      ok: false,
      mode: 'header-input',
    })
  })
})
