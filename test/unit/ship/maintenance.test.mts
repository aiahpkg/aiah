import { expect, it } from 'vitest'
import {
  confirmedProtection,
  ciChecks,
  writeEnabled,
} from '../../../scripts/ship/control.mts'
import { nextWork } from '../../../scripts/ship/manager.mts'
import { budgetAllows, jobMinutes } from '../../../scripts/ship/budget.mts'
import { feedbackIssue } from '../../../scripts/ship/feedback.mts'

it('requires no bypass, no force pushes, fresh independent review, and Actions-sourced checks', () => {
  const rules = {
    enforce_admins: { enabled: true },
    allow_force_pushes: { enabled: false },
    required_pull_request_reviews: {
      dismiss_stale_reviews: true,
      require_last_push_approval: true,
      require_code_owner_reviews: true,
      required_approving_review_count: 1,
      bypass_pull_request_allowances: {},
    },
    required_status_checks: {
      strict: true,
      checks: ciChecks.map(context => ({ context, app_id: 15_368 })),
    },
  }
  expect(confirmedProtection(rules)).toBe(true)
  expect(
    confirmedProtection({ ...rules, allow_force_pushes: { enabled: true } }),
  ).toBe(false)
  expect(
    confirmedProtection({
      ...rules,
      required_status_checks: { strict: true, checks: [] },
    }),
  ).toBe(false)
  expect(
    confirmedProtection({
      ...rules,
      required_pull_request_reviews: {
        ...rules.required_pull_request_reviews,
        bypass_pull_request_allowances: { apps: ['pr-bot'] },
      },
    }),
  ).toBe(false)
  expect(
    writeEnabled({ repo: 'example/aiah', branch: 'main', enabled: 'false' }),
  ).toBe(false)
  expect(
    writeEnabled({ repo: 'example/aiah', branch: 'main', enabled: 'true' }),
  ).toBe(false)
})

it('prioritizes the oldest active bot PR and charges running jobs against the budget', () => {
  const input = { number: 1, created_at: '2026-01-01T00:00:00Z' }
  const bot = {
    number: 2,
    created_at: '2026-01-02T00:00:00Z',
    head: { ref: 'aiah/dependencies-1' },
  }
  expect(nextWork([input], [bot])).toEqual({ kind: 'follow-up', number: 2 })
  expect(nextWork([input], [])).toEqual({ kind: 'triage', number: 1 })
  expect(nextWork([], [])).toEqual({ kind: 'idle' })
  expect(
    nextWork(
      [
        {
          ...input,
          number: 4,
          state: 'open',
          author_association: 'MEMBER',
          labels: [{ name: 'aiah-maintenance' }, { name: 'aiah-repair-ready' }],
          body: `<!-- aiah-repair\n{"pr":23,"head":"${'a'.repeat(40)}","path":"src/fallback.mts"}\n-->`,
        },
      ],
      [],
    ),
  ).toEqual({ kind: 'repair', number: 4 })
  const now = Date.parse('2026-01-03T00:00:00Z')
  const used = jobMinutes(
    [
      {
        status: 'in_progress',
        started_at: '2026-01-02T23:58:01Z',
        completed_at: null,
      },
      {
        status: 'completed',
        started_at: '2026-01-02T23:55:00Z',
        completed_at: '2026-01-02T23:58:00Z',
      },
    ],
    now,
  )
  expect(used).toBe(5)
  expect(budgetAllows('10', used, 5)).toBe(true)
  expect(budgetAllows('9', used, 5)).toBe(false)
  expect(budgetAllows(undefined, used, 0)).toBe(false)
})

it('normalizes redacted harness feedback into a stable same-repository issue draft', () => {
  const input = {
    category: 'false-positive',
    repository: 'example/aiah',
    proof: 'https://github.com/example/aiah/actions/runs/6',
    summary: 'Check false report from @agent',
    acceptance: 'The known-clean test stays quiet',
  }
  const first = feedbackIssue(input)
  expect(first.label).toBe('aiah-maintenance')
  expect(first.body).toContain(first.key)
  expect(first.title).toContain('&#64;agent')
  expect(feedbackIssue({ ...input }).key).toBe(first.key)
  expect(() =>
    feedbackIssue({
      ...input,
      proof: 'https://github.com/other/aiah/actions/runs/6',
    }),
  ).toThrow('same repository')
  expect(() => feedbackIssue({ ...input, raw: 'unexpected log' })).toThrow(
    'categorized',
  )
})
