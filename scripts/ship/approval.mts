import { ghJson } from './control.mts'

export interface ShipReview {
  user?: { id: number; type: string } | null
  author_association?: string
  id: number
  state: string
  submitted_at?: string | null
  commit_id?: string | null
}

export type ApprovalEvidence =
  | 'current-human-approval'
  | 'changes-requested'
  | 'required'
  | 'unknown'

export function independentReviewer(
  review: ShipReview,
  authorId: number,
): number | undefined {
  const user = review.user
  return user &&
    Number.isSafeInteger(user.id) &&
    user.type === 'User' &&
    user.id !== authorId &&
    ['OWNER', 'MEMBER', 'COLLABORATOR'].includes(
      review.author_association ?? '',
    )
    ? user.id
    : undefined
}

export function currentApproval(
  reviews: readonly ShipReview[],
  head: string,
  authorId: number,
): ApprovalEvidence {
  const latest = new Map<number, ShipReview>()
  // A comment never clears an approval or a request for changes.
  for (const review of reviews) {
    const reviewer = independentReviewer(review, authorId)
    if (
      !reviewer ||
      !['APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'].includes(review.state) ||
      !review.submitted_at
    ) {
      continue
    }
    const previous = latest.get(reviewer)
    const order =
      previous?.submitted_at?.localeCompare(review.submitted_at) ?? -1
    if (order < 0 || (order === 0 && (previous?.id ?? 0) < review.id)) {
      latest.set(reviewer, review)
    }
  }
  const observed = [...latest.values()]
  if (observed.some(review => review.state === 'CHANGES_REQUESTED')) {
    return 'changes-requested'
  }
  return observed.some(
    review => review.state === 'APPROVED' && review.commit_id === head,
  )
    ? 'current-human-approval'
    : 'required'
}

export function readApproval(
  pr: number,
  head: string,
  authorId: number | undefined,
  env = process.env,
  cwd = process.cwd(),
): ApprovalEvidence {
  const { GITHUB_REPOSITORY: repo, GH_TOKEN: token } = env
  if (!repo || !token || !authorId) {
    return 'unknown'
  }
  try {
    const reviews = ghJson<ShipReview[]>(
      `repos/${repo}/pulls/${pr}/reviews?per_page=100`,
      token,
      cwd,
    )
    return reviews.length < 100
      ? currentApproval(reviews, head, authorId)
      : 'unknown'
  } catch {
    return 'unknown'
  }
}
