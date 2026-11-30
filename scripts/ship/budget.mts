import assert from 'node:assert/strict'
import { ghJson } from './control.mts'

const weekMs = 7 * 24 * 60 * 60_000
const managedWorkflows = ['automation-review.yml', 'ship-repair.yml']

interface WorkJob {
  status: string
  started_at: string | null
  completed_at: string | null
}

export function jobMinutes(jobs: readonly WorkJob[], now: number): number {
  return jobs.reduce((total, job) => {
    if (!job.started_at || job.status === 'queued') {
      return total
    }
    const start = Math.max(now - weekMs, Date.parse(job.started_at))
    const end = Math.min(
      now,
      job.completed_at ? Date.parse(job.completed_at) : now,
    )
    assert(
      Number.isFinite(start) && Number.isFinite(end),
      'Invalid job timestamps',
    )
    return total + Math.ceil(Math.max(0, end - start) / 60_000)
  }, 0)
}

export function runnerMinutes(
  repo: string,
  token: string,
  now = Date.now(),
  cwd = process.cwd(),
): number {
  const since = encodeURIComponent('>=' + new Date(now - weekMs).toISOString())
  let minutes = 0
  for (const workflow of managedWorkflows) {
    const { workflow_runs: runs, total_count: count } = ghJson<{
      workflow_runs: Array<{ id: number }>
      total_count: number
    }>(
      `repos/${repo}/actions/workflows/${workflow}/runs?created=${since}&per_page=100`,
      token,
      cwd,
    )
    assert(
      count <= runs.length && runs.length <= 100,
      'Run history exceeds the budget lookup limit',
    )
    for (const { id } of runs) {
      const { jobs, total_count: jobCount } = ghJson<{
        jobs: WorkJob[]
        total_count: number
      }>(
        `repos/${repo}/actions/runs/${id}/jobs?filter=all&per_page=100`,
        token,
        cwd,
      )
      assert(
        jobCount <= jobs.length && jobs.length <= 100,
        'Job history exceeds the budget lookup limit',
      )
      minutes += jobMinutes(jobs, now)
    }
  }
  return minutes
}

export function budgetAllows(
  limit: string | undefined,
  used: number,
  reservation: number,
): boolean {
  const cap = Number(limit)
  return (
    /^[1-9]\d*$/.test(limit ?? '') &&
    Number.isSafeInteger(cap) &&
    used + reservation <= cap
  )
}
