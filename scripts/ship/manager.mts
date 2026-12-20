import assert from 'node:assert/strict'
import { appendFileSync } from 'node:fs'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Inspect ship maintenance queue, weekly runner budget, and emit GitHub Actions outputs/summary.',
  help: 'Usage: node scripts/ship/manager.mts',
  category: 'ship',
  tags: ['ship', 'manager', 'queue', 'budget', 'ci'],
  mutates: false,
}
import { ghJson, isManagedBranch } from './control.mts'
import { budgetAllows, runnerMinutes } from './budget.mts'
import { parseRepairIssue, type RepairIssue } from './dispatch.mts'
import { findCiIntake, type IntakePull } from './intake.mts'

export interface QueueItem {
  number: number
  created_at: string
  merged_at?: string | null
  pull_request?: object
  body?: string | null
  head?: { ref: string }
  author_association?: string
  labels?: Array<{ name: string }>
}

export function managedPull(pr: QueueItem): boolean {
  return isManagedBranch(pr.head?.ref)
}

export function mergedThisWeek(
  pulls: readonly QueueItem[],
  now: number,
): number {
  const since = now - 7 * 24 * 60 * 60_000
  return pulls.filter(
    pr =>
      managedPull(pr) &&
      pr.merged_at &&
      Date.parse(pr.merged_at) >= since &&
      Date.parse(pr.merged_at) <= now,
  ).length
}

export function nextWork(
  issues: readonly QueueItem[],
  pulls: readonly QueueItem[],
) {
  const oldest = (entries: readonly QueueItem[]) =>
    entries.toSorted(
      (a, b) => a.created_at.localeCompare(b.created_at) || a.number - b.number,
    )[0]
  const active = oldest(pulls.filter(managedPull))
  if (active) {
    return { kind: 'follow-up', number: active.number } as const
  }
  const repair = oldest(
    issues.filter(issue => {
      return (
        !issue.pull_request &&
        parseRepairIssue({
          ...issue,
          labels: issue.labels ?? [],
        } as unknown as RepairIssue) !== undefined
      )
    }),
  )
  if (repair) {
    return { kind: 'repair', number: repair.number } as const
  }
  const next = oldest(issues.filter(issue => !issue.pull_request))
  return next
    ? ({ kind: 'triage', number: next.number } as const)
    : ({ kind: 'idle' } as const)
}

export function inspectQueue(
  repo: string,
  token: string,
  cwd = process.cwd(),
  branch?: string,
) {
  const pulls = ghJson<Array<QueueItem & IntakePull>>(
    `repos/${repo}/pulls?state=open&per_page=100`,
    token,
    cwd,
  )
  // A truncated listing cannot prove that there is no other bot PR.
  assert(pulls.length < 100, 'Open PR listing exceeded the queue limit')
  const issues = ghJson<QueueItem[]>(
    `repos/${repo}/issues?state=open&labels=aiah-maintenance&per_page=100&sort=created&direction=asc`,
    token,
    cwd,
  )
  const current = nextWork(issues, pulls)
  if (!branch || current.kind !== 'idle' || !pulls.length) {
    return current
  }
  const history = ghJson<QueueItem[]>(
    `repos/${repo}/issues?state=closed&labels=aiah-maintenance&per_page=100`,
    token,
    cwd,
  )
  assert(
    history.length < 100,
    'Maintenance issue history exceeded the queue limit',
  )
  const prior = history.map(issue => issue.body ?? '')
  const draft = findCiIntake(repo, branch, pulls, token, cwd, prior)
  return draft ? ({ kind: 'ci-intake', draft } as const) : current
}

if (isMainModule(import.meta.url)) {
  // oxlint-disable-next-line complexity -- CLI entrypoint reporting weekly budget and queue state.
  void runMain(() => {
    const {
      GH_TOKEN = '',
      GITHUB_REPOSITORY = '',
      GITHUB_STEP_SUMMARY,
      GITHUB_OUTPUT,
    } = process.env
    assert(
      GH_TOKEN && GITHUB_REPOSITORY && GITHUB_STEP_SUMMARY && GITHUB_OUTPUT,
      'Expected repository credentials and Actions output files',
    )
    const work = inspectQueue(
      GITHUB_REPOSITORY,
      GH_TOKEN,
      process.cwd(),
      process.env.SHIP_DEFAULT_BRANCH,
    )
    let usage = 'unavailable'
    let allowed = false
    let cost = 'unavailable'
    if (process.env.SHIP_WEEKLY_MINUTES) {
      try {
        const used = runnerMinutes(GITHUB_REPOSITORY, GH_TOKEN)
        usage = String(used)
        allowed = budgetAllows(
          process.env.SHIP_WEEKLY_MINUTES,
          used,
          Number(process.env.SHIP_RESERVED_MINUTES ?? 40),
        )
      } catch {
        // An unreadable budget never makes a scheduled write eligible.
      }
    }
    if (usage !== 'unavailable') {
      try {
        const recent = ghJson<QueueItem[]>(
          `repos/${GITHUB_REPOSITORY}/pulls?state=closed&sort=updated&direction=desc&per_page=100`,
          GH_TOKEN,
        )
        if (recent.length < 100) {
          const merged = mergedThisWeek(recent, Date.now())
          cost = merged
            ? (Number(usage) / merged).toFixed(1)
            : 'no bot PRs merged this week'
        }
      } catch {
        // This read does not affect the runner-minute cap.
      }
    }
    appendFileSync(GITHUB_OUTPUT, `budget=${allowed}\n`)
    appendFileSync(GITHUB_OUTPUT, `kind=${work.kind}\n`)
    if ('number' in work) {
      appendFileSync(GITHUB_OUTPUT, `issue=${work.number}\n`)
    }
    const target = 'number' in work ? ` #${work.number}` : ''
    const draft =
      work.kind === 'ci-intake'
        ? `\n### Draft maintenance issue\n\n${work.draft.title}\n\n${work.draft.body}\n\nSearch key: \`${work.draft.key}\`.\n`
        : ''
    appendFileSync(
      GITHUB_STEP_SUMMARY,
      `## Aiah maintenance\n\nNext work is **${work.kind}**${target}.\n\nManaged runner minutes this week: ${usage}.\n\nRunner minutes per merged bot PR: ${cost}.\n${draft}`,
    )
  }, SCRIPT_META)
}
