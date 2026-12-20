// Exercise the Pullfrog review client and Aiah's native streaming backend
// against a running loopback metal adapter.
import assert from 'node:assert/strict'

import { createLlamaServerBackend } from '../../../../src/backends/llama-server.mts'
import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify Pullfrog review client and native streaming against a loopback bare-metal adapter.',
  help: 'Usage: node scripts/boot/metal/check/review.mts <http://127.0.0.1:PORT/v1> [--with-tools] [--batch-review]',
  category: 'metal',
  tags: ['metal', 'check', 'review', 'streaming', 'tools'],
  mutates: false,
}
import {
  askReviewer,
  reviewMessages,
  reviewResponseFormat,
  type ReviewUnit,
} from '../../../pullfrog/review/client.mts'
import {
  countPromptTokens,
  reviewEndpoint,
} from '../../../pullfrog/review/tokenizer.mts'
import type * as ToolsModule from './tools.mts'

export interface ReviewCheckOptions {
  onReviewStarted?: () => void
}

export async function runReviewCheck(
  base: string,
  options?: ReviewCheckOptions,
) {
  const deadline = AbortSignal.timeout(4 * 60 * 1000)
  const contract =
    'For every finite, non-negative attempt value, retryDelay must return at most 1000 milliseconds.'
  const unit: ReviewUnit = {
    path: 'src/retry.mts',
    line: 2,
    side: 'head',
    patch: [
      'diff --git a/src/retry.mts b/src/retry.mts',
      '--- a/src/retry.mts',
      '+++ b/src/retry.mts',
      '@@ -1,4 +1,4 @@',
      ' export function retryDelay(attempt: number): number {',
      '-  // Delay is capped at one second.',
      '+  // Delay is capped at 1000 milliseconds.',
      '   return Math.min(Math.max(attempt, 0) * 100, 1000)',
      ' }',
    ].join('\n'),
  }
  const messages = reviewMessages(unit, contract)

  const promptTokens = await countPromptTokens(
    base,
    messages,
    deadline,
    reviewResponseFormat(contract),
  )
  assert.ok(
    promptTokens > 128,
    'Review must exercise the expanded guest context',
  )

  const reviewPromise = askReviewer(
    unit,
    contract,
    reviewEndpoint(base, '/v1/chat/completions'),
    deadline,
  )
  options?.onReviewStarted?.()
  const review = await reviewPromise
  const verdict = JSON.parse(review)
  assert.deepEqual(verdict, { verdict: 'no finding' })

  const endpoint = new URL(base)
  const backend = createLlamaServerBackend({
    env: {},
    requestTimeoutMs: 4 * 60 * 1000,
    url: endpoint.origin,
  })
  const languageModel = await backend.languageModel()
  const session = await languageModel.create({ temperature: 0, topK: 1 })
  let generated = ''
  try {
    for await (const chunk of session.promptStreaming(
      [{ role: 'user', content: 'Reply with only the word OK.' }],
      { abortSignal: deadline },
    )) {
      generated += chunk
    }
  } finally {
    session.destroy?.()
  }
  assert.equal(generated.trim(), 'OK')

  console.log(
    JSON.stringify({
      promptTokens,
      reviewVerdict: verdict.verdict,
      nativeStreaming: generated.trim(),
    }),
  )
}

export async function runBatchReviewCheck(base: string) {
  const deadline = AbortSignal.timeout(4 * 60 * 1000)
  const contract =
    'For every finite, non-negative attempt value, retryDelay must return at most 1000 milliseconds.'
  const units: ReviewUnit[] = [0, 1].map(idx => ({
    path: `src/retry-${idx}.mts`,
    line: 2,
    side: 'head',
    patch: [
      `diff --git a/src/retry-${idx}.mts b/src/retry-${idx}.mts`,
      `--- a/src/retry-${idx}.mts`,
      `+++ b/src/retry-${idx}.mts`,
      '@@ -1,4 +1,4 @@',
      ' export function retryDelay(attempt: number): number {',
      '-  // Delay is capped at one second.',
      '+  // Delay is capped at 1000 milliseconds.',
      '   return Math.min(Math.max(attempt, 0) * 100, 1000)',
      ' }',
    ].join('\n'),
  }))
  const endpoint = reviewEndpoint(base, '/v1/chat/completions')
  const reviews = await Promise.all(
    units.map(unit => askReviewer(unit, contract, endpoint, deadline)),
  )
  for (const review of reviews) {
    assert.deepEqual(JSON.parse(review), { verdict: 'no finding' })
  }
  console.log(JSON.stringify({ batchReviewCount: reviews.length }))
}

if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    const args = process.argv.slice(2)
    const withTools = args.includes('--with-tools')
    const batchReview = args.includes('--batch-review')
    const positional = args.filter(
      arg => arg !== '--with-tools' && arg !== '--batch-review',
    )
    const [base] = positional
    if (!base || positional.length !== 1) {
      throw new Error(
        'check-review.mts http://127.0.0.1:PORT/v1 [--with-tools] [--batch-review]',
      )
    }
    let toolsPromise: Promise<typeof ToolsModule> | null = null
    const setToolsPromise = (p: Promise<typeof ToolsModule>) => {
      toolsPromise = p
    }
    await runReviewCheck(
      base,
      withTools
        ? {
            onReviewStarted: () => {
              const p = import('./tools.mts')
              void p.catch(() => {})
              setToolsPromise(p)
            },
          }
        : undefined,
    )
    if (batchReview) {
      await runBatchReviewCheck(base)
    }
    const pendingTools = toolsPromise as Promise<typeof ToolsModule> | null
    if (pendingTools !== null) {
      const { runToolsCheck } = await pendingTools
      await runToolsCheck(base)
    }
  }, SCRIPT_META)
}
