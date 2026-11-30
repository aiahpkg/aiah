import { execFileSync } from 'node:child_process'
import { ciChecks } from './control.mts'
import type { ShipCiEvidence } from './policy.mts'

const sha = /^[0-9a-f]{40}$/i
const trustedWorkflowPath = '.github/workflows/ci.yml'

function api<T>(path: string, env: NodeJS.ProcessEnv, cwd: string): T {
  return JSON.parse(
    execFileSync('gh', ['api', path], {
      cwd,
      encoding: 'utf8',
      env,
      timeout: 30_000,
      stdio: ['ignore', 'pipe', 'pipe'],
    }),
  ) as T
}

interface ComparedFile {
  filename: string
  previous_filename?: string
}

export function isCiControlPath(path: string): boolean {
  return /^(?:\.github\/|\.vowen\/|scripts\/|test\/scripts\/|\.config\/repository-commands\.|(?:vitest|vite)\.config\.|tsconfig(?:\.[^/]+)?\.json$|package\.json$|pnpm-(?:lock|workspace)\.yaml$|\.(?:npmrc|pnpmfile\.cjs|node-version|gitmodules|gitattributes)$|\.ox(?:lint|fmt)rc\.)/.test(
    path,
  )
}

export function unchangedCiControls(
  files: ComparedFile[] | undefined,
): boolean {
  // GitHub caps the comparison's file list at 300. At the limit, absence is not evidence.
  return (
    Array.isArray(files) &&
    files.length < 300 &&
    files.every(
      file =>
        typeof file.filename === 'string' &&
        !isCiControlPath(file.filename) &&
        (!file.previous_filename || !isCiControlPath(file.previous_filename)),
    )
  )
}

export function readCiControls(
  base: string,
  head: string,
  env: NodeJS.ProcessEnv,
  cwd: string,
): ShipCiEvidence | undefined {
  if (!sha.test(base)) {
    return { state: 'unknown', detail: 'The requested PR base is invalid' }
  }
  const comparison = api<{ files?: ComparedFile[] }>(
    `repos/{owner}/{repo}/compare/${base}...${head}?per_page=1`,
    env,
    cwd,
  )
  return unchangedCiControls(comparison.files)
    ? undefined
    : {
        state: 'unknown',
        detail:
          'The PR changes CI controls or GitHub did not provide a complete file list',
      }
}

export function shipCi(
  head: string,
  subject: { number: number; base: string },
  env = process.env,
  cwd = process.cwd(),
): ShipCiEvidence {
  if (!sha.test(head)) {
    return {
      state: 'unknown',
      detail: 'Requested PR head is not a full commit SHA',
    }
  }
  try {
    const result = api<{
      workflow_runs?: Array<{
        path?: string
        head_sha?: string
        event?: string
        status?: string
        conclusion?: string
        id?: number
        run_attempt?: number
        pull_requests?: Array<{
          number: number
          base: { sha: string }
          head: { sha: string }
        }>
      }>
    }>(
      `repos/{owner}/{repo}/actions/workflows/ci.yml/runs?head_sha=${head}&event=pull_request&per_page=100`,
      env,
      cwd,
    )
    const matched = (result.workflow_runs ?? []).find(
      run =>
        run.path === trustedWorkflowPath &&
        run.head_sha === head &&
        run.event === 'pull_request' &&
        run.pull_requests?.some(
          pr =>
            pr.number === subject.number &&
            pr.base.sha === subject.base &&
            pr.head.sha === head,
        ),
    )
    if (!matched) {
      return {
        state: 'unknown',
        detail: 'No exact trusted CI workflow run was found for this PR head',
      }
    }
    if (matched.status !== 'completed') {
      return {
        state: 'unknown',
        workflowPath: matched.path,
        headSha: head,
        detail: 'Trusted CI is still running or incomplete',
      }
    }
    if (
      !Number.isSafeInteger(matched.id) ||
      !Number.isSafeInteger(matched.run_attempt)
    ) {
      return { state: 'unknown', detail: 'Trusted CI run identity is missing' }
    }
    const hold = readCiControls(subject.base, head, env, cwd)
    if (hold) {
      return hold
    }
    const { jobs } = api<{ jobs: Array<{ name: string; conclusion: string }> }>(
      `repos/{owner}/{repo}/actions/runs/${matched.id}/attempts/${matched.run_attempt}/jobs?per_page=100`,
      env,
      cwd,
    )
    const jobResults = ciChecks.map(name =>
      jobs.filter(job => job.name === name),
    )
    const common = {
      workflowPath: matched.path,
      headSha: head,
      runId: matched.id!,
    }
    if (matched.conclusion === 'failure') {
      const failedJobs = jobResults.flatMap(matches =>
        matches.length === 1 && matches[0]?.conclusion === 'failure'
          ? [matches[0].name]
          : [],
      )
      if (failedJobs.length) {
        return {
          ...common,
          state: 'failure',
          failedJobs,
          detail: 'Trusted CI concluded failure',
        }
      }
    }
    if (
      matched.conclusion === 'success' &&
      jobResults.every(
        matches => matches.length === 1 && matches[0]?.conclusion === 'success',
      )
    ) {
      return {
        ...common,
        state: 'success',
        detail: 'All trusted CI jobs passed for the exact PR head',
      }
    }
    return {
      state: 'unknown',
      detail: 'Trusted CI did not report every required job as successful',
    }
  } catch {
    return { state: 'unknown', detail: 'Trusted CI evidence could not be read' }
  }
}
