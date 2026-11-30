import { expect, it } from 'vitest'
import { currentApproval } from '../../../scripts/ship/approval.mts'
import type { ShipReview } from '../../../scripts/ship/approval.mts'

const head = 'a'.repeat(40)
const old = 'b'.repeat(40)
const approved: ShipReview = {
  id: 10,
  state: 'APPROVED',
  commit_id: head,
  submitted_at: '2026-01-03T00:00:00Z',
  author_association: 'MEMBER',
  user: { id: 20, type: 'User' },
}

it('requires a current approval by a human reviewer independent of the author', () => {
  expect(currentApproval([approved], head, 1)).toBe('current-human-approval')
  expect(currentApproval([approved], head, 20)).toBe('required')
  expect(currentApproval([approved], old, 1)).toBe('required')
  expect(
    currentApproval([{ ...approved, user: { id: 20, type: 'Bot' } }], head, 1),
  ).toBe('required')
  expect(
    currentApproval(
      [{ ...approved, author_association: 'CONTRIBUTOR' }],
      head,
      1,
    ),
  ).toBe('required')
})

it('honors newer dismissals and requests for changes even with out-of-order history', () => {
  const next = {
    ...approved,
    id: 11,
    submitted_at: '2026-01-04T00:00:00Z',
  }
  expect(
    currentApproval([{ ...next, state: 'DISMISSED' }, approved], head, 1),
  ).toBe('required')
  expect(
    currentApproval([{ ...next, state: 'COMMENTED' }, approved], head, 1),
  ).toBe('current-human-approval')
  expect(
    currentApproval(
      [
        approved,
        { ...next, state: 'CHANGES_REQUESTED', user: { id: 25, type: 'User' } },
      ],
      head,
      1,
    ),
  ).toBe('changes-requested')
})
