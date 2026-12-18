import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Format a structured maintenance feedback issue JSON payload from stdin.',
  help: 'Usage: node scripts/ship/feedback.mts < feedback.json',
  category: 'ship',
  tags: ['ship', 'feedback', 'issue', 'maintenance'],
  mutates: false,
}

const categories = [
  'false-positive',
  'missed-regression',
  'flaky-ci',
  'ci-failure',
  'slow-run',
  'workflow-friction',
] as const

export interface HarnessFeedback {
  category: (typeof categories)[number]
  repository: string
  proof: string
  summary: string
  acceptance: string
}

export function feedbackIssue(input: unknown) {
  const value = input as HarnessFeedback
  assert(
    value &&
      Object.keys(value).length === 5 &&
      categories.includes(value.category) &&
      /^[\w.-]+\/[\w.-]+$/.test(value.repository),
    'Expected categorized project feedback',
  )
  const proof = new URL(value.proof)
  assert(
    proof.origin === 'https://github.com' &&
      !proof.username &&
      !proof.password &&
      !proof.search &&
      !proof.hash &&
      /^\/(?:[\w.-]+\/){2}(?:actions\/runs|pull|issues)\/[1-9]\d*$/.test(
        proof.pathname,
      ) &&
      proof.pathname.startsWith('/' + value.repository + '/'),
    'Feedback requires a GitHub issue, PR, or run from the same repository',
  )
  const plain = (text: string, max: number) => {
    assert(
      typeof text === 'string' &&
        text.trim() &&
        text.length <= max &&
        !/[\x00-\x1f\x7f]/.test(text),
      'Expected a short, single-line redacted note',
    )
    return text
      .trim()
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('@', '&#64;')
  }
  const summary = plain(value.summary, 130)
  const acceptance = plain(value.acceptance, 300)
  const key = createHash('sha256')
    .update(JSON.stringify([value.category, proof.href, summary]))
    .digest('hex')
    .slice(0, 24)
  return {
    key,
    label: 'aiah-maintenance',
    title: summary,
    body: `<!-- aiah-harness-feedback:${key} -->\n\n**Category** ${value.category}\n\n**Evidence** ${proof.href}\n\n**Acceptance check** ${acceptance}\n`,
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    const data = readFileSync(0, 'utf8')
    assert(
      Buffer.byteLength(data) <= 8192,
      'Feedback exceeds the input size limit',
    )
    console.log(JSON.stringify(feedbackIssue(JSON.parse(data)), null, 2))
  }, SCRIPT_META)
}
