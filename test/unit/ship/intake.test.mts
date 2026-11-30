import { expect, it, vi } from 'vitest'
import { ciIssue, findCiIntake } from '../../../scripts/ship/intake.mts'
import { observerDispatch } from '../../../scripts/ship/run.mts'

const { execute } = vi.hoisted(() => ({ execute: vi.fn() }))
vi.mock('node:child_process', () => ({ execFileSync: execute }))

const repo = 'example/aiah'
const head = 'a'.repeat(40)
const base = 'b'.repeat(40)
const pull = {
  number: 17,
  state: 'open',
  head: { sha: head, repo: { full_name: repo } },
  base: { sha: base, ref: 'main' },
}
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
const failing = {
  state: 'failure' as const,
  headSha: head,
  runId: 42,
  failedJobs: ['Check'],
  detail: 'failure',
}

it('deduplicates repeated CI failures on the same PR head', () => {
  const issue = ciIssue(repo, pull, failing)!
  expect(issue.key).toBe(ciIssue(repo, pull, { ...failing, runId: 43 })?.key)
  expect(issue.body).toContain(
    'https://github.com/example/aiah/actions/runs/42',
  )
  expect(ciIssue(repo, pull, { ...failing, headSha: base })).toBeUndefined()
})

it('skips stale and already recorded CI failures before drafting', () => {
  const queueFailure = () => {
    execute.mockReturnValueOnce(JSON.stringify({ workflow_runs: [run] }))
    execute.mockReturnValueOnce(
      JSON.stringify({ files: [{ filename: 'src/feature.mts' }] }),
    )
    execute.mockReturnValueOnce(
      JSON.stringify({ jobs: [{ name: 'Check', conclusion: 'failure' }] }),
    )
  }
  queueFailure()
  execute.mockReturnValueOnce(
    JSON.stringify({ ...pull, head: { ...pull.head, sha: base } }),
  )
  expect(findCiIntake(repo, 'main', [pull], 'read', '/repo')).toBeUndefined()
  queueFailure()
  expect(
    findCiIntake(repo, 'main', [pull], 'read', '/repo', [
      ciIssue(repo, pull, failing)!.body,
    ]),
  ).toBeUndefined()
  queueFailure()
  execute.mockReturnValueOnce(JSON.stringify(pull))
  expect(findCiIntake(repo, 'main', [pull], 'read', '/repo')).toEqual(
    ciIssue(repo, pull, failing),
  )
})

it('dispatches the observer on the default branch with the exact head', () => {
  expect(observerDispatch('17', head, undefined, repo, 'main')).toEqual([
    'workflow',
    'run',
    'ship-observe.yml',
    '--repo',
    repo,
    '--ref',
    'main',
    '--raw-field',
    'pr=17',
    '--raw-field',
    `head=${head}`,
  ])
  expect(() => observerDispatch('17', head, base, repo, 'main')).toThrow(
    'PR head changed',
  )
})
