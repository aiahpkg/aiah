import { execFileSync } from 'node:child_process'
import nock from 'nock'
import { expect, it, vi } from 'vitest'

import {
  fixtureIds,
  fixturePrompt,
  fixtures,
  languages,
} from '../../../../scripts/pullfrog/pilot/fixtures.mts'
import type { Fixture } from '../../../../scripts/pullfrog/pilot/fixtures.mts'
import {
  fixtureDigest,
  runPilot,
  scoreResult,
} from '../../../../scripts/pullfrog/pilot/review.mts'

import { FOCUSED_REVIEW_TARGET_MS } from '../../../../scripts/smolmaxxing/context.mts'

const noFinding = { status: 'no-finding' }
const abstain = { status: 'abstain' }
const jsRegression = { line: 2, input: 0, expected: 0, actual: 12 }
const tsRegression = { line: 2, input: 1, expected: 30, actual: 0 }
const pythonRegression = { line: 2, input: 5, expected: 2, actual: 1 }
const report = (...findings: Array<typeof jsRegression>) => ({
  status: 'findings',
  findings,
})
const responses = {
  JavaScript: { a: noFinding, b: noFinding, c: report(jsRegression) },
  TypeScript: { a: noFinding, b: report(tsRegression), c: noFinding },
  Python: { a: report(pythonRegression), b: noFinding, c: noFinding },
}

const cleanScore = {
  confirmed: 1,
  incorrect: 0,
  cleanCasesFlagged: 0,
  duplicates: 0,
  abstentions: 0,
  missed: 0,
  falsePositives: 0,
  promotionEligible: true,
}

it.each(languages)(
  'confirms the known %s regression and the clean cases',
  language => {
    expect(scoreResult(language, JSON.stringify(responses[language]))).toEqual(
      cleanScore,
    )
  },
)

it('scores a JSON answer wrapped in a Markdown fence', () => {
  const fenced = ['```json', JSON.stringify(responses.JavaScript), '```'].join(
    '\n',
  )
  expect(scoreResult('JavaScript', fenced)).toEqual(cleanScore)
})

it('counts false positives, wrong values, and repeated witnesses separately', () => {
  expect(
    scoreResult(
      'Python',
      JSON.stringify({
        a: report(
          pythonRegression,
          { line: 2, input: 1, expected: 1, actual: 0 },
          { ...pythonRegression, line: 1 },
          { ...pythonRegression, actual: 0 },
        ),
        b: report({ line: 2, input: -1, expected: -1, actual: 0 }),
        c: noFinding,
      }),
    ),
  ).toEqual({
    ...cleanScore,
    incorrect: 3,
    cleanCasesFlagged: 1,
    duplicates: 1,
    falsePositives: 3,
    promotionEligible: false,
  })
})

it('does not confirm unchanged inputs in the regression fixture', () => {
  expect(
    scoreResult(
      'Python',
      JSON.stringify({
        a: report({ line: 2, input: 4, expected: 1, actual: 1 }),
        b: noFinding,
        c: noFinding,
      }),
    ),
  ).toEqual({
    ...cleanScore,
    confirmed: 0,
    incorrect: 1,
    missed: 1,
    falsePositives: 1,
    promotionEligible: false,
  })
})

it('distinguishes abstention from a missed issue and rejects missing verdicts', () => {
  expect(
    scoreResult(
      'JavaScript',
      JSON.stringify({ a: noFinding, b: noFinding, c: noFinding }),
    ).missed,
  ).toBe(1)
  expect(
    scoreResult(
      'JavaScript',
      JSON.stringify({ a: abstain, b: noFinding, c: abstain }),
    ),
  ).toEqual({
    ...cleanScore,
    confirmed: 0,
    abstentions: 2,
    missed: 1,
    promotionEligible: true,
  })
  for (const raw of [
    '{',
    '{"a":{"status":"no-finding"}}',
    JSON.stringify({ a: report(), b: noFinding, c: noFinding }),
  ]) {
    expect(() => scoreResult('JavaScript', raw)).toThrow()
  }
})

it('blocks promotion on any clean-control finding and reports unsupported abstentions', () => {
  const cleanFinding = scoreResult(
    'JavaScript',
    JSON.stringify({
      a: report(jsRegression),
      b: noFinding,
      c: report(jsRegression),
    }),
  )
  expect(cleanFinding.cleanCasesFlagged).toBe(1)
  expect(cleanFinding.falsePositives).toBe(1)
  expect(cleanFinding.promotionEligible).toBe(false)

  const unsupported = scoreResult(
    'JavaScript',
    JSON.stringify({ a: abstain, b: noFinding, c: report(jsRegression) }),
  )
  expect(unsupported.abstentions).toBe(1)
  expect(unsupported.confirmed).toBe(1)
  expect(unsupported.promotionEligible).toBe(true)
})

it.each(languages)(
  'executes the before and after %s fixtures to verify the scoring oracle',
  language => {
    for (const id of fixtureIds) {
      const fixture: Fixture = fixtures[language][id]
      const inputs = JSON.stringify(fixture.inputs)
      for (const revision of ['before', 'after'] as const) {
        const source = fixture[revision]
        const output =
          language === 'Python'
            ? execFileSync(
                'python3',
                [
                  '-c',
                  'import json\n' +
                    source +
                    '\nprint(json.dumps([run(value) for value in ' +
                    inputs +
                    ']))',
                ],
                { encoding: 'utf8' },
              )
            : execFileSync(
                process.execPath,
                [
                  language === 'TypeScript'
                    ? '--input-type=module-typescript'
                    : '--input-type=module',
                  '-e',
                  source +
                    '\nconsole.log(JSON.stringify(' +
                    inputs +
                    '.map(run)))',
                ],
                { encoding: 'utf8' },
              )
        expect(JSON.parse(output)).toEqual(
          revision === 'after'
            ? (fixture.actual ?? fixture.expected)
            : fixture.expected,
        )
      }
    }
  },
)

it('runs all three languages on loopback and reports only scores and timing', async () => {
  const scope = nock('http://127.0.0.1:8402')
  for (const language of languages) {
    scope
      .post(
        '/v1/chat/completions',
        body =>
          body.model === 'llama-server' &&
          body.response_format.type === 'json_object' &&
          fixtureIds.every(id =>
            body.messages[1].content.includes(
              fixturePrompt(fixtures[language][id]),
            ),
          ) &&
          body.messages[1].content.includes('independent ' + language),
      )
      .reply(200, {
        choices: [
          {
            finish_reason: 'stop',
            message: { content: JSON.stringify(responses[language]) },
          },
        ],
      })
  }
  expect(await runPilot('http://127.0.0.1:8402/v1')).toEqual({
    fixtureDigest,
    elapsedMs: expect.any(Number),
    runnerTimeMs: expect.any(Number),
    results: languages.map(language => ({
      language,
      status: 'scored',
      latencyMs: expect.any(Number),
      ...cleanScore,
    })),
  })
  scope.done()
})

it('rejects remote endpoints, blocks redirects, and preserves successful language scores', async () => {
  await expect(runPilot('https://model.example/v1')).rejects.toThrow('loopback')
  const scope = nock('http://127.0.0.1:8402')
    .post('/v1/chat/completions')
    .reply(307, '', { location: 'https://model.example/v1/chat/completions' })
    .post('/v1/chat/completions')
    .reply(200, {
      choices: [
        { finish_reason: 'stop', message: { content: 'untrusted model text' } },
      ],
    })
    .post('/v1/chat/completions')
    .reply(200, {
      choices: [
        {
          finish_reason: 'stop',
          message: { content: JSON.stringify(responses.Python) },
        },
      ],
    })
  expect((await runPilot('http://127.0.0.1:8402/v1')).results).toEqual([
    { language: 'JavaScript', status: 'request failed' },
    { language: 'TypeScript', status: 'invalid review result' },
    {
      language: 'Python',
      status: 'scored',
      latencyMs: expect.any(Number),
      ...cleanScore,
    },
  ])
  scope.done()
})

it('times out one stalled language and still scores the remaining languages', async () => {
  const timeout = AbortSignal.timeout.bind(AbortSignal)
  let languageRequests = 0
  const stub = vi
    .spyOn(AbortSignal, 'timeout')
    .mockImplementation(ms =>
      timeout(
        ms === Math.floor(FOCUSED_REVIEW_TARGET_MS / languages.length) &&
          languageRequests++ === 0
          ? 100
          : ms,
      ),
    )
  const completion = (language: 'TypeScript' | 'Python') => ({
    choices: [
      {
        finish_reason: 'stop',
        message: { content: JSON.stringify(responses[language]) },
      },
    ],
  })
  try {
    const scope = nock('http://127.0.0.1:8402')
      .post('/v1/chat/completions')
      .delay(1000)
      .reply(200, completion('TypeScript'))
      .post('/v1/chat/completions')
      .reply(200, completion('TypeScript'))
      .post('/v1/chat/completions')
      .reply(200, completion('Python'))
    expect((await runPilot('http://127.0.0.1:8402/v1')).results).toEqual([
      { language: 'JavaScript', status: 'timed out' },
      {
        language: 'TypeScript',
        status: 'scored',
        latencyMs: expect.any(Number),
        ...cleanScore,
      },
      {
        language: 'Python',
        status: 'scored',
        latencyMs: expect.any(Number),
        ...cleanScore,
      },
    ])
    scope.done()
  } finally {
    stub.mockRestore()
  }
})
