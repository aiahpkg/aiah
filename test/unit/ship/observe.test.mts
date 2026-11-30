import { expect, it, vi } from 'vitest'
import { unchangedCiControls } from '../../../scripts/ship/ci.mts'

import { shipCi } from '../../../scripts/ship/observe.mts'
import { evaluateShipObserver } from '../../../scripts/ship/policy.mts'

const { execute } = vi.hoisted(() => ({ execute: vi.fn() }))
vi.mock('node:child_process', () => ({ execFileSync: execute }))

const head = 'b'.repeat(40)
const subject = { number: 17, base: 'a'.repeat(40) }
const linkedPull = [
  { number: subject.number, base: { sha: subject.base }, head: { sha: head } },
]

it('requires exact trusted workflow evidence for the requested PR head', () => {
  execute.mockReturnValueOnce(
    JSON.stringify({
      workflow_runs: [
        {
          path: '.github/workflows/ci.yml',
          head_sha: head,
          event: 'pull_request',
          status: 'completed',
          conclusion: 'success',
          id: 42,
          run_attempt: 1,
          pull_requests: linkedPull,
        },
      ],
    }),
  )
  execute.mockReturnValueOnce(
    JSON.stringify({ files: [{ filename: 'src/feature.mts' }] }),
  )
  execute.mockReturnValueOnce(
    JSON.stringify({
      jobs: [
        'Check',
        'Agent client compatibility',
        'llama.cpp server conformance',
      ].map(name => ({
        name,
        conclusion: 'success',
      })),
    }),
  )
  expect(shipCi(head, subject, { GH_TOKEN: 'token' }, '/repo')).toMatchObject({
    state: 'success',
    workflowPath: '.github/workflows/ci.yml',
    headSha: head,
  })
  expect(execute).toHaveBeenCalledWith(
    'gh',
    [
      'api',
      `repos/{owner}/{repo}/actions/workflows/ci.yml/runs?head_sha=${head}&event=pull_request&per_page=100`,
    ],
    expect.objectContaining({ cwd: '/repo', env: { GH_TOKEN: 'token' } }),
  )
})

it('holds when CI is absent, incomplete, or comes from a different workflow', () => {
  execute.mockReturnValueOnce(
    JSON.stringify({
      workflow_runs: [
        {
          path: '.github/workflows/untrusted.yml',
          head_sha: head,
          event: 'pull_request',
          status: 'completed',
          conclusion: 'success',
        },
      ],
    }),
  )
  expect(shipCi(head, subject).state).toBe('unknown')
  execute.mockReturnValueOnce(
    JSON.stringify({
      workflow_runs: [
        {
          path: '.github/workflows/ci.yml',
          head_sha: head,
          event: 'pull_request',
          status: 'in_progress',
          pull_requests: linkedPull,
        },
      ],
    }),
  )
  expect(shipCi(head, subject).state).toBe('unknown')
})

it('emits a typed hold for stale heads and never implies approval', () => {
  const result = evaluateShipObserver({
    pull: {
      number: 17,
      title: 'Change',
      url: 'https://example.invalid/17',
      state: 'open',
      draft: false,
      base: 'a'.repeat(40),
      head,
    },
    expectedHead: 'c'.repeat(40),
    ci: { state: 'success', detail: 'Trusted CI passed' },
    findings: 0,
    gaps: [],
  })
  expect(result.decision).toBe('hold')
  expect(result.summary).toContain('did not match')
  expect(result.summary).not.toMatch(/approved|merge/i)
})

it('only marks a clean, covered PR eligible for human review', () => {
  const pull = {
    number: 17,
    title: 'Change',
    url: 'https://example.invalid/17',
    state: 'open',
    draft: false,
    base: 'a'.repeat(40),
    head,
  }
  expect(
    evaluateShipObserver({
      pull,
      expectedHead: head,
      ci: { state: 'success', detail: 'Trusted CI passed' },
      findings: 0,
      gaps: [],
    }).decision,
  ).toBe('eligible-for-human-review')
  expect(
    evaluateShipObserver({
      pull,
      expectedHead: head,
      ci: { state: 'unknown', detail: 'CI unavailable' },
      findings: 0,
      gaps: [],
    }).decision,
  ).toBe('hold')
})

it('attributes a failure only to the exact current PR and a required job', () => {
  const base = 'a'.repeat(40)
  const run = {
    path: '.github/workflows/ci.yml',
    head_sha: head,
    event: 'pull_request',
    status: 'completed',
    conclusion: 'failure',
    id: 42,
    run_attempt: 2,
    pull_requests: [{ number: 17, base: { sha: base }, head: { sha: head } }],
  }
  execute.mockReturnValueOnce(JSON.stringify({ workflow_runs: [run] }))
  expect(shipCi(head, { number: 18, base }, {}, '/repo').state).toBe('unknown')
  execute.mockReturnValueOnce(JSON.stringify({ workflow_runs: [run] }))
  execute.mockReturnValueOnce(
    JSON.stringify({ files: [{ filename: 'src/feature.mts' }] }),
  )
  execute.mockReturnValueOnce(
    JSON.stringify({
      jobs: [
        { name: 'Check', conclusion: 'failure' },
        { name: 'Agent client compatibility', conclusion: 'success' },
        { name: 'llama.cpp server conformance', conclusion: 'cancelled' },
        { name: 'Unrelated job', conclusion: 'failure' },
      ],
    }),
  )
  expect(shipCi(head, { number: 17, base }, {}, '/repo')).toMatchObject({
    state: 'failure',
    runId: 42,
    failedJobs: ['Check'],
  })
})

it('holds if the PR changes CI controls, including renames or a truncated file list', () => {
  expect(unchangedCiControls([{ filename: 'src/main.mts' }])).toBe(true)
  expect(
    unchangedCiControls([
      {
        filename: 'notes.md',
        previous_filename: '.github/workflows/ci.yml',
      },
    ]),
  ).toBe(false)
  expect(
    unchangedCiControls([{ filename: '.config/repository-commands.json' }]),
  ).toBe(false)
  expect(
    unchangedCiControls(
      Array.from({ length: 300 }, () => ({ filename: 'src/main.mts' })),
    ),
  ).toBe(false)
  expect(unchangedCiControls(undefined)).toBe(false)
})
