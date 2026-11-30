import type { ApprovalEvidence } from './approval.mts'

export type ShipDecision = 'eligible-for-human-review' | 'hold'

export interface ShipCiEvidence {
  state: 'success' | 'failure' | 'unknown'
  workflowPath?: string
  headSha?: string
  runId?: number
  failedJobs?: string[]
  detail: string
}

export interface ShipObservationInput {
  pull: {
    number: number
    title: string
    url: string
    state: string
    draft: boolean
    base: string
    head: string
  }
  expectedHead: string
  expectedBase?: string
  ci: ShipCiEvidence
  approval?: ApprovalEvidence
  findings: number
  evidence?: string[]
  gaps: string[]
}

export interface ShipObservation {
  decision: ShipDecision
  summary: string
  pull: ShipObservationInput['pull']
  head: string
  ci: ShipCiEvidence
  approval: ApprovalEvidence
  findings: number
  evidence: string[]
  gaps: string[]
}

export function evaluateShipObserver(
  input: ShipObservationInput,
): ShipObservation {
  const reasons: string[] = []
  if (input.pull.head !== input.expectedHead) {
    reasons.push('PR head changed or did not match the requested commit')
  }
  if (input.expectedBase && input.pull.base !== input.expectedBase) {
    reasons.push('PR base changed while the report was being prepared')
  }
  if (input.pull.state !== 'open') {
    reasons.push('PR is not open')
  }
  if (input.pull.draft) {
    reasons.push('PR is a draft')
  }
  if (input.ci.state !== 'success') {
    reasons.push(input.ci.detail)
  }
  if (input.findings > 0) {
    reasons.push(
      `${input.findings} independently verified regression finding(s)`,
    )
  }
  if (input.gaps.length > 0) {
    reasons.push(`${input.gaps.length} review coverage gap(s)`)
  }
  const decision = reasons.length ? 'hold' : 'eligible-for-human-review'
  const summary =
    decision === 'hold'
      ? `Hold for human review: ${reasons.join('; ')}.`
      : 'Eligible for human review: the requested PR head is current, trusted CI passed, and deterministic review found no verified regression or coverage gap. This report does not approve or merge the PR.'
  return {
    decision,
    summary,
    pull: input.pull,
    head: input.pull.head,
    ci: input.ci,
    approval: input.approval ?? 'unknown',
    findings: input.findings,
    evidence: input.evidence ?? [],
    gaps: input.gaps,
  }
}
