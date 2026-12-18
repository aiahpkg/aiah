import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { appendFileSync } from 'node:fs'
import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Dispatch an approved ship repair workflow when budget and control gates pass.',
  help: 'Usage: node scripts/ship/dispatch.mts [--dry-run] [--json]',
  category: 'ship',
  tags: ['ship', 'dispatch', 'repair', 'ci'],
  json: 'native',
  mutates: true,
}
import { budgetAllows, runnerMinutes } from './budget.mts'
import { ghJson, isManagedBranch, writeEnabled } from './control.mts'

export const readyLabel = 'aiah-repair-ready'
export const claimedLabel = 'aiah-repair-dispatched'
const sha = /^[a-f0-9]{40}$/
const sourcePath = /^src\/(?:[\w-]+\/)*[\w-]+\.mts$/

export interface RepairIssue {
  number: number
  state: string
  author_association?: string
  body?: string | null
  labels: Array<{ name: string }>
}

export interface RepairPull {
  number: number
  state: string
  draft: boolean
  head: { sha: string; repo: { full_name: string } | null }
  base: { ref: string; repo: { full_name: string } }
}

export interface RepairDispatch {
  issue: number
  pr: string
  head: string
  path: string
}

export function parseRepairIssue(
  issue: RepairIssue,
): RepairDispatch | undefined {
  const labels = new Set(issue.labels.map(label => label.name))
  if (
    issue.state !== 'open' ||
    !labels.has('aiah-maintenance') ||
    !labels.has(readyLabel) ||
    labels.has(claimedLabel) ||
    !['OWNER', 'MEMBER', 'COLLABORATOR'].includes(
      issue.author_association ?? '',
    )
  ) {
    return undefined
  }

  return parseRepairMetadata(issue.number, issue.body)
}

export function parseRepairMetadata(
  issue: number,
  body: string | null | undefined,
): RepairDispatch | undefined {
  // The metadata is a standalone JSON block. Never interpret issue prose as instructions.
  const match = /^<!-- aiah-repair\n([\s\S]{1,1024}?)\n-->(?:\n|$)/.exec(
    body ?? '',
  )
  if (!match) {
    return undefined
  }
  try {
    const data = JSON.parse(match[1]!) as Record<string, unknown>
    if (
      Object.keys(data).toSorted().join(',') !== 'head,path,pr' ||
      typeof data.pr !== 'number' ||
      !Number.isSafeInteger(data.pr) ||
      data.pr < 1 ||
      typeof data.head !== 'string' ||
      !sha.test(data.head) ||
      typeof data.path !== 'string' ||
      !sourcePath.test(data.path)
    ) {
      return undefined
    }
    return {
      issue,
      pr: String(data.pr),
      head: data.head,
      path: data.path,
    }
  } catch {
    return undefined
  }
}

export function eligibleRepairPull(
  target: RepairDispatch,
  pull: RepairPull,
  repo: string,
  branch: string,
): boolean {
  return (
    pull.number === Number(target.pr) &&
    pull.state === 'open' &&
    !pull.draft &&
    pull.head.sha === target.head &&
    pull.head.repo?.full_name === repo &&
    pull.base.repo.full_name === repo &&
    pull.base.ref === branch
  )
}

export interface DispatchContext {
  repo: string
  branch: string
  token: string
  controlToken: string
  enabled?: string
  weeklyLimit?: string
  reservedMinutes: number
  issueNumber: number
  cwd?: string
}

export interface DispatchApi {
  getIssue: (issue: number) => RepairIssue
  getPull: (pr: string) => RepairPull
  addClaim: (issue: number) => void
  hasPriorRun: (issue: number, head: string) => boolean
  hasActiveDraft: () => boolean
  dispatch: (target: RepairDispatch, branch: string) => void
  minutes: () => number
  writesEnabled: () => boolean
}

export function dispatchApprovedRepair(
  context: DispatchContext,
  api: DispatchApi,
): RepairDispatch | undefined {
  const target = parseRepairIssue(api.getIssue(context.issueNumber))
  if (!target) {
    return undefined
  }
  const verifyLive = () => {
    assert(
      api.writesEnabled(),
      'Live stop switch or branch protections block writes',
    )
    assert(!api.hasActiveDraft(), 'An active managed PR already exists')
    assert(
      budgetAllows(context.weeklyLimit, api.minutes(), context.reservedMinutes),
      'Weekly runner budget is exhausted or unavailable',
    )
  }
  verifyLive()
  const pull = api.getPull(target.pr)
  assert(
    eligibleRepairPull(target, pull, context.repo, context.branch),
    'PR is no longer an eligible same-repository repair target',
  )
  assert(
    !api.hasPriorRun(target.issue, target.head),
    'A repair run already exists for this issue and head',
  )
  api.addClaim(target.issue)

  // Re-read the claim, target, budget, stop switch, and run history immediately before dispatch.
  const claimed = api.getIssue(context.issueNumber)
  assert(
    claimed.labels.some(label => label.name === claimedLabel),
    'Dispatch claim was not recorded',
  )
  const currentTarget = parseRepairIssue({
    ...claimed,
    labels: claimed.labels.filter(label => label.name !== claimedLabel),
  })
  assert.deepEqual(
    currentTarget,
    target,
    'Approved issue changed before dispatch',
  )
  const currentPull = api.getPull(target.pr)
  assert(
    eligibleRepairPull(target, currentPull, context.repo, context.branch),
    'PR changed before dispatch',
  )
  verifyLive()
  assert(
    !api.hasPriorRun(target.issue, target.head),
    'A repair run appeared before dispatch',
  )
  api.dispatch(target, context.branch)
  return target
}

function ghWrite(path: string, token: string, fields: string[], cwd: string) {
  execFileSync('gh', ['api', '--method', 'POST', path, ...fields], {
    cwd,
    env: { ...process.env, GH_TOKEN: token },
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 30_000,
  })
}

export function runDispatch(
  env = process.env,
  cwd = process.cwd(),
): RepairDispatch | undefined {
  const repo = env.GITHUB_REPOSITORY ?? ''
  const branch = env.SHIP_DEFAULT_BRANCH ?? ''
  const token = env.GH_TOKEN ?? ''
  const issueNumber = Number(env.SHIP_ISSUE ?? '')
  assert(
    /^[\w.-]+\/[\w.-]+$/.test(repo) &&
      branch &&
      token &&
      Number.isSafeInteger(issueNumber) &&
      issueNumber > 0,
    'Expected repository, branch, token, and approved issue number',
  )
  const context: DispatchContext = {
    repo,
    branch,
    token,
    controlToken: env.SHIP_CONTROL_TOKEN ?? '',
    enabled: env.SHIP_ENABLED,
    weeklyLimit: env.SHIP_WEEKLY_MINUTES,
    reservedMinutes: Number(env.SHIP_RESERVED_MINUTES ?? 40),
    issueNumber,
    cwd,
  }
  const api: DispatchApi = {
    getIssue: issue => ghJson(`repos/${repo}/issues/${issue}`, token, cwd),
    getPull: pr => ghJson(`repos/${repo}/pulls/${pr}`, token, cwd),
    hasActiveDraft: () => {
      const pulls = ghJson<Array<{ head?: { ref?: string } }>>(
        `repos/${repo}/pulls?state=open&per_page=100`,
        token,
        cwd,
      )
      assert(pulls.length < 100, 'Open PR listing exceeded the queue limit')
      return pulls.some(pull => isManagedBranch(pull.head?.ref))
    },
    addClaim: issue =>
      ghWrite(
        `repos/${repo}/issues/${issue}/labels`,
        token,
        ['-f', `labels[]=${claimedLabel}`],
        cwd,
      ),
    hasPriorRun: (issue, head) => {
      const { workflow_runs: runs, total_count: count } = ghJson<{
        workflow_runs: Array<{ display_title: string }>
        total_count: number
      }>(
        `repos/${repo}/actions/workflows/ship-repair.yml/runs?per_page=100`,
        token,
        cwd,
      )
      assert(
        count <= runs.length && runs.length < 100,
        'Repair run history is truncated',
      )
      return runs.some(
        run => run.display_title === `Repair issue #${issue} ${head}`,
      )
    },
    dispatch: (target, ref) =>
      ghWrite(
        `repos/${repo}/actions/workflows/ship-repair.yml/dispatches`,
        token,
        [
          '-f',
          `ref=${ref}`,
          '-f',
          `inputs[pr]=${target.pr}`,
          '-f',
          `inputs[head]=${target.head}`,
          '-f',
          `inputs[path]=${target.path}`,
          '-f',
          `inputs[issue]=${target.issue}`,
          '-f',
          `inputs[open-draft]=${env.SHIP_SCHEDULED_DRAFTS === 'true'}`,
        ],
        cwd,
      ),
    minutes: () => runnerMinutes(repo, token, Date.now(), cwd),
    writesEnabled: () =>
      writeEnabled(
        { repo, branch, token: context.controlToken, enabled: context.enabled },
        cwd,
      ),
  }
  return dispatchApprovedRepair(context, api)
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return
    }
    const target = runDispatch()
    appendFileSync(
      process.env.GITHUB_OUTPUT ?? '',
      `dispatched=${target ? 'true' : 'false'}\n`,
    )
  }, SCRIPT_META)
}
