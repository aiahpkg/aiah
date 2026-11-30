import { shipCi } from './ci.mts'
import { ghJson } from './control.mts'
import { feedbackIssue } from './feedback.mts'
import type { ShipCiEvidence } from './policy.mts'

export interface IntakePull {
  number: number
  state?: string
  draft?: boolean
  head?: { sha: string; repo: { full_name: string } | null }
  base?: { sha: string; ref: string }
}

export function ciIssue(
  repo: string,
  pull: IntakePull,
  evidence: ShipCiEvidence,
) {
  if (
    evidence.state !== 'failure' ||
    !evidence.runId ||
    !evidence.failedJobs?.length ||
    !pull.head ||
    evidence.headSha !== pull.head.sha
  ) {
    return undefined
  }
  // Use the PR and head for a stable key across repeated attempts of the same check.
  const candidate = feedbackIssue({
    category: 'ci-failure',
    repository: repo,
    proof: `https://github.com/${repo}/pull/${pull.number}`,
    summary: `Triage CI failure on PR #${pull.number} at ${pull.head.sha}`,
    acceptance:
      'Reproduce the failure, establish whether it is flaky or a regression, and verify the failing check passes on the proposed fix.',
  })
  return {
    ...candidate,
    body:
      candidate.body +
      `\n**Failed checks** ${evidence.failedJobs.join(', ')}\n\n**Workflow run** https://github.com/${repo}/actions/runs/${evidence.runId}\n`,
  }
}

export function currentIntake(
  current: IntakePull,
  recorded: IntakePull,
  repo: string,
  branch: string,
): boolean {
  return (
    current.state === 'open' &&
    current.draft !== true &&
    current.head?.sha === recorded.head?.sha &&
    current.head?.repo?.full_name === repo &&
    current.base?.sha === recorded.base?.sha &&
    current.base?.ref === branch
  )
}

export function findCiIntake(
  repo: string,
  branch: string,
  pulls: readonly IntakePull[],
  token: string,
  cwd: string,
  recorded: readonly string[] = [],
) {
  const candidates = pulls
    .filter(
      pull =>
        !pull.draft &&
        pull.base?.ref === branch &&
        pull.head?.repo?.full_name === repo,
    )
    .slice(0, 10)
  for (const pull of candidates) {
    if (pull.base && pull.head) {
      const evidence = shipCi(
        pull.head.sha,
        { number: pull.number, base: pull.base.sha },
        { ...process.env, GH_TOKEN: token },
        cwd,
      )
      const issue = ciIssue(repo, pull, evidence)
      if (
        !issue ||
        recorded.some(body =>
          body.includes(`<!-- aiah-harness-feedback:${issue.key} -->`),
        )
      ) {
        continue
      }
      const current = ghJson<IntakePull>(
        `repos/${repo}/pulls/${pull.number}`,
        token,
        cwd,
      )
      if (currentIntake(current, pull, repo, branch)) {
        return issue
      }
    }
  }
  return undefined
}
