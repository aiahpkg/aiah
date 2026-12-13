import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'

import {
  computeInferenceReceipt,
  formatProofHeader,
  parseProofHeader,
  PROOF_OF_INFERENCE_DOMAIN,
  PROOF_OF_INFERENCE_HEADER_NAME,
  PROOF_OF_INFERENCE_VERSION,
  verifyInferenceReceipt,
  verifyProofHeader,
} from '../../../../../scripts/boot/metal/serve/proof-of-inference.mts'
import type { InferenceReceiptInput } from '../../../../../scripts/boot/metal/serve/proof-of-inference.mts'
import { renderRooflineStepSummary } from '../../../../../scripts/boot/metal/serve/roofline-report.mts'
import type {
  PhaseCyclesSummary,
  RooflineCallRecord,
} from '../../../../../scripts/boot/metal/serve/roofline-report.mts'

const SAMPLE_ELF_SHA =
  '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
const SAMPLE_MODEL_SHA =
  'fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210'
const SAMPLE_MTP_SHA =
  'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'

function makeSampleInput(
  overrides: Partial<InferenceReceiptInput> = {},
): InferenceReceiptInput {
  return {
    elfSha256: SAMPLE_ELF_SHA,
    modelSha256: SAMPLE_MODEL_SHA,
    isa: 'avx512-vnni',
    prompt: 'Review PR #42 for scripts/boot/metal/kernel/moe.h',
    output: '{"ok":true,"summary":"0-ULP verified"}',
    outputTokens: [101, 202, 303, 151_645],
    ...overrides,
  }
}

describe('proof-of-inference', () => {
  it('computes canonical domain-separated SHA-256 digests including LE uint32 token stream', () => {
    const input = makeSampleInput()
    const receipt = computeInferenceReceipt(input)

    expect(receipt.version).toBe(PROOF_OF_INFERENCE_VERSION)
    expect(receipt.zeroUlp).toBe(true)
    expect(receipt.tokenCount).toBe(4)
    expect(receipt.mtpSha256).toBeUndefined()

    // Independently recompute tokenStreamSha256 from exact LE uint32 bytes.
    const leBuf = Buffer.alloc(16)
    leBuf.writeUInt32LE(101, 0)
    leBuf.writeUInt32LE(202, 4)
    leBuf.writeUInt32LE(303, 8)
    leBuf.writeUInt32LE(151_645, 12)
    const expectedTokenHash = createHash('sha256')
      .update(`${PROOF_OF_INFERENCE_DOMAIN}\0tokens\0`, 'utf8')
      .update(leBuf)
      .digest('hex')
    expect(receipt.tokenStreamSha256).toBe(expectedTokenHash)

    // String vs Uint8Array inputs produce identical receipts.
    const bytesReceipt = computeInferenceReceipt(
      makeSampleInput({
        prompt: Buffer.from(input.prompt as string, 'utf8'),
        output: Buffer.from(input.output as string, 'utf8'),
      }),
    )
    expect(bytesReceipt).toEqual(receipt)

    // Domain separation: identical payload bytes in prompt vs output hash differently.
    const samePayload = computeInferenceReceipt(
      makeSampleInput({ prompt: 'same', output: 'same' }),
    )
    expect(samePayload.promptSha256).not.toBe(samePayload.outputSha256)
  })

  it('verifies intact receipts and rejects any single-field tamper', () => {
    const input = makeSampleInput({ mtpSha256: SAMPLE_MTP_SHA })
    const receipt = computeInferenceReceipt(input)

    expect(verifyInferenceReceipt(receipt, input)).toBe(true)
    // Removing mtpSha256 changes receiptSha256 and fails verification.
    expect(
      verifyInferenceReceipt(
        receipt,
        makeSampleInput({ mtpSha256: undefined }),
      ),
    ).toBe(false)
    // Tampering prompt, output, token stream, elf, model, ISA, or zeroUlp fails.
    expect(
      verifyInferenceReceipt(
        receipt,
        makeSampleInput({
          mtpSha256: SAMPLE_MTP_SHA,
          prompt: `${input.prompt as string} `,
        }),
      ),
    ).toBe(false)
    expect(
      verifyInferenceReceipt(
        receipt,
        makeSampleInput({
          mtpSha256: SAMPLE_MTP_SHA,
          outputTokens: [101, 202, 304, 151_645],
        }),
      ),
    ).toBe(false)
    expect(
      verifyInferenceReceipt(
        receipt,
        makeSampleInput({ mtpSha256: SAMPLE_MTP_SHA, isa: 'avx2' }),
      ),
    ).toBe(false)
    expect(
      verifyInferenceReceipt(
        receipt,
        makeSampleInput({ mtpSha256: SAMPLE_MTP_SHA, zeroUlp: false }),
      ),
    ).toBe(false)
    expect(
      verifyInferenceReceipt(
        {
          ...receipt,
          receiptSha256: `${receipt.receiptSha256.slice(0, 63)}${receipt.receiptSha256.endsWith('0') ? '1' : '0'}`,
        },
        input,
      ),
    ).toBe(false)
  })

  it('formats, parses, and verifies X-Aiah-Proof headers losslessly', () => {
    const receipt = computeInferenceReceipt(makeSampleInput())
    const headerValue = formatProofHeader(receipt)
    expect(headerValue).toBe(
      `v=1;receipt=${receipt.receiptSha256};model=${SAMPLE_MODEL_SHA.slice(0, 12)};elf=${SAMPLE_ELF_SHA.slice(0, 12)};isa=avx512-vnni;ulp=0`,
    )

    const parsed = parseProofHeader(headerValue)
    expect(parsed).toEqual({
      version: 1,
      receiptSha256: receipt.receiptSha256,
      modelPrefix: SAMPLE_MODEL_SHA.slice(0, 12),
      elfPrefix: SAMPLE_ELF_SHA.slice(0, 12),
      isa: 'avx512-vnni',
      zeroUlp: true,
    })

    // Also accepts full HTTP header line prefix.
    expect(
      parseProofHeader(`${PROOF_OF_INFERENCE_HEADER_NAME}: ${headerValue}`),
    ).toEqual(parsed)
    expect(verifyProofHeader(headerValue, receipt)).toBe(true)

    // With optional MTP digest and non-zero ULP flag.
    const mtpReceipt = computeInferenceReceipt(
      makeSampleInput({ mtpSha256: SAMPLE_MTP_SHA, zeroUlp: false }),
    )
    const mtpHeader = formatProofHeader(mtpReceipt)
    expect(mtpHeader).toContain(`;ulp=1;mtp=${SAMPLE_MTP_SHA.slice(0, 12)}`)
    expect(parseProofHeader(mtpHeader)?.mtpPrefix).toBe(
      SAMPLE_MTP_SHA.slice(0, 12),
    )
    expect(parseProofHeader(mtpHeader)?.zeroUlp).toBe(false)
    expect(verifyProofHeader(mtpHeader, mtpReceipt)).toBe(true)
    expect(verifyProofHeader(mtpHeader, receipt)).toBe(false)
  })

  it('rejects malformed headers and invalid receipt inputs', () => {
    expect(parseProofHeader('')).toBeNull()
    expect(parseProofHeader('v=2;receipt=abc')).toBeNull()
    expect(
      parseProofHeader(
        `v=1;receipt=${SAMPLE_ELF_SHA};model=0123456789ab;elf=0123456789ab;isa=avx2;ulp=2`,
      ),
    ).toBeNull()
    expect(
      parseProofHeader(
        `v=1;receipt=${SAMPLE_ELF_SHA};model=0123456789ab;elf=0123456789ab;isa=avx2;ulp=0;extra=1`,
      ),
    ).toBeNull()
    expect(
      parseProofHeader(
        `v=1;v=1;receipt=${SAMPLE_ELF_SHA};model=0123456789ab;elf=0123456789ab;isa=avx2;ulp=0`,
      ),
    ).toBeNull()

    expect(() =>
      computeInferenceReceipt(makeSampleInput({ elfSha256: 'not-hex' })),
    ).toThrow(RangeError)
    expect(() =>
      computeInferenceReceipt(makeSampleInput({ isa: 'bad isa;' })),
    ).toThrow(RangeError)
    expect(() =>
      computeInferenceReceipt(makeSampleInput({ outputTokens: [-1] })),
    ).toThrow(RangeError)
  })
})

describe('renderRooflineStepSummary', () => {
  it('renders a clean empty state when no calls are provided', () => {
    const md = renderRooflineStepSummary([], { title: 'Empty Roofline' })
    expect(md).toContain('## Empty Roofline')
    expect(md).toContain('No inference calls recorded.')
  })

  it('renders KPI header, per-call table with roofline bars, rdtsc phase bars, provenance, and PoI badge', () => {
    const receipt = computeInferenceReceipt(makeSampleInput())
    const phasesCall1: PhaseCyclesSummary = {
      prefill: 120_000_000,
      specVerify: 480_000_000,
      mtpDraft: 90_000_000,
      attention: 160_000_000,
      lmHead: 130_000_000,
      sampler: 20_000_000,
    }
    const calls: RooflineCallRecord[] = [
      {
        label: 'review-1',
        inputTokens: 2048,
        reusedPrefixTokens: 1920,
        outputTokens: 160,
        totalMs: 2000,
        specEvents: 40,
        specAcceptedDrafts: 120,
        draftAccepted: 120,
        draftDrafted: 160,
        estDramGbS: 25,
        phaseCycles: phasesCall1,
        provenance: {
          grammar: 20,
          diffTrie: 40,
          mtp: 60,
          target: 40,
        },
      },
      {
        label: 'review-2',
        inputTokens: 1024,
        reusedPrefixTokens: 1024,
        outputTokens: 240,
        totalMs: 3000,
        specEvents: 40,
        specAcceptedDrafts: 200,
        draftAccepted: 200,
        draftDrafted: 240,
        estDramGbS: 40,
        provenance: {
          grammar: 20,
          diffTrie: 60,
          mtp: 100,
          target: 60,
        },
      },
    ]

    const md = renderRooflineStepSummary(calls, {
      title: 'PR Review Metal Roofline',
      modelName: 'qwen35-4b-q6_k',
      isa: 'avx512-vnni',
      runnerRooflineGbS: 50,
      proofReceiptSha256: receipt.receiptSha256,
    })

    // Header & metadata badges
    expect(md).toContain('## PR Review Metal Roofline')
    expect(md).toContain('**Model:** `qwen35-4b-q6_k`')
    expect(md).toContain('**ISA:** `avx512-vnni`')
    expect(md).toContain(
      `**Proof-of-Inference:** \`0-ULP\` · \`sha256:${receipt.receiptSha256.slice(0, 16)}\``,
    )

    // KPI header metrics: 2 calls, 5000.0 ms, 400 tokens -> 80.0 tok/s, peak 40.0 GB/s (80.0%), avg accept 5.00
    expect(md).toContain(
      '| 2 | 5000.0 ms | 80.0 tok/s | 40.0 GB/s (80.0%) | 5.00 tok/step |',
    )

    // Per-call table rows with exact roofline bars (25/50 = 50% -> ████░░░░, 40/50 = 80% -> ██████░░)
    expect(md).toContain(
      '| Call | Prompt/Reused | Output | Total ms | tok/s | Avg Accept | Draft Hit % | DRAM GB/s | Roofline % |',
    )
    expect(md).toContain(
      '| review-1 | 2048/1920 | 160 | 2000.0 | 80.0 | 4.00 | 75.0% | 25.0 | `████░░░░` 50.0% |',
    )
    expect(md).toContain(
      '| review-2 | 1024/1024 | 240 | 3000.0 | 80.0 | 6.00 | 83.3% | 40.0 | `██████░░` 80.0% |',
    )
    expect(md).toContain(
      '| **Total** | 3072/2944 | **400** | **5000.0** | **80.0** | **5.00** | **80.0%** | **34.0** |',
    )

    // rdtsc phase breakdown section
    expect(md).toContain('### Phase Breakdown (`rdtsc`)')
    expect(md).toContain('| Prefill | 120.00M | 12.0% |')
    expect(md).toContain('| Spec Verify | 480.00M | 48.0% |')
    expect(md).toContain('| MTP Draft | 90.00M | 9.0% |')
    expect(md).toContain('| Attention/DeltaNet | 160.00M | 16.0% |')
    expect(md).toContain('| LM Head | 130.00M | 13.0% |')
    expect(md).toContain('| Sampler | 20.00M | 2.0% |')

    // Token provenance section (400 total: Grammar 40=10%, Diff-Trie 100=25%, MTP 160=40%, Target 100=25%)
    expect(md).toContain('### Token Provenance')
    expect(md).toContain('| Grammar | 40 | 10.0% |')
    expect(md).toContain('| Diff-Trie | 100 | 25.0% |')
    expect(md).toContain('| MTP | 160 | 40.0% |')
    expect(md).toContain('| Target | 100 | 25.0% |')
  })

  it('omits optional phase and provenance sections when absent and handles partial metrics gracefully', () => {
    const md = renderRooflineStepSummary(
      [
        {
          outputTokens: 50,
          totalMs: 1000,
        },
      ],
      {
        proofHeader: formatProofHeader(
          computeInferenceReceipt(makeSampleInput()),
        ),
      },
    )

    expect(md).toContain('| 1 | - | 50 | 1000.0 | 50.0 | - | - | - | - |')
    expect(md).toContain('**Proof-of-Inference:** `v=1;receipt=')
    expect(md).not.toContain('Phase Breakdown')
    expect(md).not.toContain('Token Provenance')
  })
})
