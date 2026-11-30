import { expect, it, vi } from 'vitest'
import {
  dispatchApprovedRepair,
  eligibleRepairPull,
  parseRepairIssue,
  type DispatchApi,
  type DispatchContext,
  type RepairIssue,
  type RepairPull,
} from '../../../scripts/ship/dispatch.mts'

const head = 'a'.repeat(40)
const repo = 'example/aiah'
const issue: RepairIssue = {
  number: 17,
  state: 'open',
  author_association: 'MEMBER',
  labels: [{ name: 'aiah-maintenance' }, { name: 'aiah-repair-ready' }],
  body: `<!-- aiah-repair\n{"pr":23,"head":"${head}","path":"src/fallback.mts"}\n-->\nHuman context is ignored.`,
}
const pull: RepairPull = {
  number: 23,
  state: 'open',
  draft: false,
  head: { sha: head, repo: { full_name: repo } },
  base: { ref: 'main', repo: { full_name: repo } },
}
const context: DispatchContext = {
  repo,
  branch: 'main',
  token: 'read-only-token',
  controlToken: 'control-token',
  enabled: 'true',
  weeklyLimit: '100',
  reservedMinutes: 40,
  issueNumber: 17,
}

function api(overrides: Partial<DispatchApi> = {}) {
  const calls: string[] = []
  let currentIssue = issue
  const value: DispatchApi = {
    getIssue: () => currentIssue,
    getPull: () => pull,
    addClaim: () => {
      calls.push('claim')
      currentIssue = {
        ...currentIssue,
        labels: [...currentIssue.labels, { name: 'aiah-repair-dispatched' }],
      }
    },
    hasPriorRun: () => false,
    hasActiveDraft: () => false,
    dispatch: () => calls.push('dispatch'),
    minutes: () => 10,
    writesEnabled: () => true,
    ...overrides,
  }
  return { value, calls }
}

it('parses only maintainer-approved strict metadata and an eligible live PR', () => {
  expect(parseRepairIssue(issue)).toEqual({
    issue: 17,
    pr: '23',
    head,
    path: 'src/fallback.mts',
  })
  expect(eligibleRepairPull(parseRepairIssue(issue)!, pull, repo, 'main')).toBe(
    true,
  )
  expect(
    parseRepairIssue({ ...issue, author_association: 'CONTRIBUTOR' }),
  ).toBeUndefined()
  expect(
    parseRepairIssue({
      ...issue,
      body: issue.body?.replace('"pr":23', '"pr":23,"command":"run"'),
    }),
  ).toBeUndefined()
  expect(
    parseRepairIssue({ ...issue, labels: [{ name: 'aiah-maintenance' }] }),
  ).toBeUndefined()
})

it('claims and dispatches once after rechecking controls, budget, PR, and run history', () => {
  const writesEnabled = vi.fn(() => true)
  const minutes = vi.fn(() => 10)
  const hasPriorRun = vi.fn(() => false)
  const { value, calls } = api({ writesEnabled, minutes, hasPriorRun })
  expect(dispatchApprovedRepair(context, value)).toEqual({
    issue: 17,
    pr: '23',
    head,
    path: 'src/fallback.mts',
  })
  expect(calls).toEqual(['claim', 'dispatch'])
  expect(writesEnabled).toHaveBeenCalledTimes(2)
  expect(minutes).toHaveBeenCalledTimes(2)
  expect(hasPriorRun).toHaveBeenCalledTimes(2)
})

it('does not claim or dispatch when stopped, over budget, stale, or already claimed', () => {
  for (const overrides of [
    { writesEnabled: () => false },
    { minutes: () => 61 },
    {
      getPull: () => ({ ...pull, head: { ...pull.head, sha: 'b'.repeat(40) } }),
    },
    { hasPriorRun: () => true },
    {
      getIssue: () => ({
        ...issue,
        labels: [...issue.labels, { name: 'aiah-repair-dispatched' }],
      }),
    },
  ]) {
    const { value, calls } = api(overrides)
    try {
      expect(dispatchApprovedRepair(context, value)).toBeUndefined()
    } catch (error) {
      // Stale live state throws; ineligible or already claimed queue entries are no-ops.
      expect(error).toBeInstanceOf(Error)
    }
    expect(calls).toEqual([])
  }
})

it('keeps the claim but dispatches nothing if issue approval or the active queue changes', () => {
  const changed = {
    ...issue,
    body: issue.body?.replace('src/fallback.mts', 'src/other.mts'),
    labels: [...issue.labels, { name: 'aiah-repair-dispatched' }],
  }
  const issueRead = vi
    .fn()
    .mockReturnValueOnce(issue)
    .mockReturnValueOnce(changed)
  const edited = api({ getIssue: issueRead })
  expect(() => dispatchApprovedRepair(context, edited.value)).toThrow(
    'Approved issue changed',
  )
  expect(edited.calls).toEqual(['claim'])

  const draft = vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true)
  const competing = api({ hasActiveDraft: draft })
  expect(() => dispatchApprovedRepair(context, competing.value)).toThrow(
    'active managed PR',
  )
  expect(competing.calls).toEqual(['claim'])
})
