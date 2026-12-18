import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { Type } from '@sinclair/typebox'
import { Value } from '@sinclair/typebox/value'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run the Pullfrog pilot review benchmark suite against a local OpenAI-compatible review endpoint.',
  help: 'Usage: node scripts/pullfrog/pilot/review.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'pilot', 'review', 'benchmark'],
  mutates: false,
}
import { extractJsonFence } from '../../../src/json/index.mts'
import { FOCUSED_REVIEW_TARGET_MS } from '../../smolmaxxing/context.mts'
import { requestReviewCompletion } from '../review.mts'
import { reviewEndpoint } from '../review/tokenizer.mts'
import { fixtureIds, fixturePrompt, fixtures, languages } from './fixtures.mts'
import type { Fixture } from './fixtures.mts'

const languageTimeoutMs = Math.floor(
  FOCUSED_REVIEW_TARGET_MS / languages.length,
)

const Finding = Type.Object(
  {
    line: Type.Integer({ minimum: 1 }),
    input: Type.Integer(),
    expected: Type.Integer(),
    actual: Type.Integer(),
  },
  { additionalProperties: false },
)
const Review = Type.Union([
  Type.Object(
    {
      status: Type.Literal('findings'),
      findings: Type.Array(Finding, { minItems: 1, maxItems: 5 }),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    { status: Type.Literal('no-finding') },
    { additionalProperties: false },
  ),
  Type.Object(
    { status: Type.Literal('abstain') },
    { additionalProperties: false },
  ),
])

const schema = Type.Object(
  { a: Review, b: Review, c: Review },
  { additionalProperties: false },
)

export const fixtureDigest = createHash('sha256')
  .update(JSON.stringify(fixtures))
  .digest('hex')

type Language = (typeof languages)[number]

export function scoreResult(language: Language, raw: string) {
  const result: unknown = JSON.parse(extractJsonFence(raw) ?? raw)
  assert(
    Value.Check(schema, result),
    'The local model returned an invalid review result',
  )
  const counts = {
    confirmed: 0,
    incorrect: 0,
    cleanCasesFlagged: 0,
    duplicates: 0,
    abstentions: 0,
    missed: 0,
    falsePositives: 0,
  }
  for (const id of fixtureIds) {
    const fixture: Fixture = fixtures[language][id]
    const review = result[id]
    let confirmed = false
    if (review.status === 'abstain') {
      counts.abstentions++
    }
    if (review.status === 'findings') {
      counts.cleanCasesFlagged += Number(fixture.actual === undefined)
      counts.falsePositives += Number(fixture.actual === undefined)
      for (const { line, input, expected, actual } of review.findings) {
        const index = fixture.inputs.indexOf(input)
        if (
          line !== 2 ||
          index === -1 ||
          actual === expected ||
          fixture.expected[index] !== expected ||
          fixture.actual?.[index] !== actual
        ) {
          counts.incorrect++
          // On a broken control, an unverified claim is a false positive;
          // clean-control findings are counted once per flagged control below.
          counts.falsePositives += Number(fixture.actual !== undefined)
        } else if (confirmed) {
          counts.duplicates++
        } else {
          counts.confirmed++
          confirmed = true
        }
      }
    }
    counts.missed += Number(fixture.actual !== undefined && !confirmed)
  }
  return {
    ...counts,
    promotionEligible: counts.falsePositives === 0,
  }
}

export async function runPilot(
  base: string,
  signal = AbortSignal.timeout(FOCUSED_REVIEW_TARGET_MS),
) {
  const endpoint = reviewEndpoint(base, '/v1/chat/completions')
  const instructions = readFileSync(
    new URL('../../../docs/pullfrog-review-instructions.md', import.meta.url),
    'utf8',
  )
  const started = performance.now()
  const results = []
  for (const language of languages) {
    const languageSignal = AbortSignal.any([
      signal,
      AbortSignal.timeout(languageTimeoutMs),
    ])
    let raw: string
    const requestStarted = performance.now()
    try {
      raw = await requestReviewCompletion(
        [
          { role: 'system', content: instructions },
          {
            role: 'user',
            content: [
              `Compare the Before and After functions for each of the three independent ${language} changes.`,
              'Consider only the supported inputs. For the same input, compute expected by evaluating Before and actual by evaluating After.',
              'Report a finding only if expected and actual differ. Do not report unchanged outputs, enumerate test results, or guess.',
              'If all supported inputs produce the same Before and After output, use {"status":"no-finding"}. If unsure, use {"status":"abstain"}.',
              'For a regression, report one counterexample using {"status":"findings","findings":[{"line":2,"input":...,"expected":...,"actual":...}]}. Replace the ellipses with integers.',
              'Return one JSON object with exactly the keys a, b, and c and a verdict object for each.',
              ...fixtureIds.map(
                id =>
                  `\nFixture ${id}:\n${fixturePrompt(fixtures[language][id])}`,
              ),
            ].join('\n'),
          },
        ],
        endpoint,
        languageSignal,
      )
    } catch {
      results.push({
        language,
        status: languageSignal.aborted
          ? ('timed out' as const)
          : ('request failed' as const),
      })
      continue
    }
    try {
      const counts = scoreResult(language, raw)
      results.push({
        language,
        status: 'scored' as const,
        latencyMs: Math.round(performance.now() - requestStarted),
        ...counts,
      })
    } catch {
      // JSON parser errors can contain model-generated text.
      results.push({ language, status: 'invalid review result' as const })
    }
  }
  return {
    fixtureDigest,
    elapsedMs: Math.round(performance.now() - started),
    runnerTimeMs: Math.round(performance.now() - started),
    results,
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    const report = await runPilot(
      process.env.AIAH_REVIEW_BASE_URL ?? 'http://127.0.0.1:8402/v1',
    )
    console.log(JSON.stringify(report, null, 2))
    if (report.results.some(result => result.status !== 'scored')) {
      process.exitCode = 1
    }
  }, SCRIPT_META)
}
