import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { appendFileSync } from 'node:fs'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify ship control switch and branch protection before authorizing automated writes.',
  help: 'Usage: node scripts/ship/control.mts',
  category: 'ship',
  tags: ['ship', 'control', 'branch-protection', 'ci'],
  mutates: false,
}

export const ciChecks = [
  'Check',
  'Agent client compatibility',
  'llama.cpp server conformance',
] as const

export function isManagedBranch(ref: string | undefined): boolean {
  return /^aiah\/(?:dependencies-|repair\/)/.test(ref ?? '')
}

export function ghJson<T>(path: string, token: string, cwd = process.cwd()): T {
  return JSON.parse(
    execFileSync('gh', ['api', path], {
      cwd,
      env: { ...process.env, GH_TOKEN: token },
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 30_000,
    }),
  ) as T
}

export interface BranchProtection {
  enforce_admins?: { enabled?: boolean }
  allow_force_pushes?: { enabled?: boolean }
  required_status_checks?: {
    strict?: boolean
    checks?: Array<{ context: string; app_id: number | null }>
  }
  required_pull_request_reviews?: {
    dismiss_stale_reviews?: boolean
    require_last_push_approval?: boolean
    require_code_owner_reviews?: boolean
    required_approving_review_count?: number
    bypass_pull_request_allowances?: Record<string, unknown[]>
  }
}

export function confirmedProtection(value: BranchProtection): boolean {
  const review = value.required_pull_request_reviews
  const status = value.required_status_checks
  return (
    value.enforce_admins?.enabled === true &&
    value.allow_force_pushes?.enabled === false &&
    review?.dismiss_stale_reviews === true &&
    review.require_last_push_approval === true &&
    review.require_code_owner_reviews === true &&
    (review.required_approving_review_count ?? 0) > 0 &&
    Object.values(review.bypass_pull_request_allowances ?? {}).every(
      actors => actors.length === 0,
    ) &&
    status?.strict === true &&
    ciChecks.every(context =>
      status.checks?.some(
        check => check.context === context && check.app_id === 15_368,
      ),
    )
  )
}

export interface ShipControl {
  enabled?: string
  repo: string
  branch: string
  token?: string
}

export function writeEnabled(
  control: ShipControl,
  cwd = process.cwd(),
): boolean {
  if (control.enabled !== 'true' || !control.token) {
    return false
  }
  try {
    // Read the switch at the write boundary, since workflow variables are a dispatch snapshot.
    const current = ghJson<{ value?: string }>(
      `repos/${control.repo}/actions/variables/AIAH_SHIP_ENABLED`,
      control.token,
      cwd,
    )
    if (current.value !== 'true') {
      return false
    }
    const protection = ghJson<BranchProtection>(
      `repos/${control.repo}/branches/${encodeURIComponent(control.branch)}/protection`,
      control.token,
      cwd,
    )
    return confirmedProtection(protection)
  } catch {
    return false
  }
}

export function controlFromEnv(env = process.env): ShipControl {
  const {
    GITHUB_REPOSITORY = '',
    SHIP_DEFAULT_BRANCH = '',
    SHIP_CONTROL_TOKEN,
    SHIP_ENABLED,
  } = env
  assert(
    /^[\w.-]+\/[\w.-]+$/.test(GITHUB_REPOSITORY) && SHIP_DEFAULT_BRANCH,
    'Expected repository and default branch',
  )
  return {
    repo: GITHUB_REPOSITORY,
    branch: SHIP_DEFAULT_BRANCH,
    ...(SHIP_CONTROL_TOKEN ? { token: SHIP_CONTROL_TOKEN } : {}),
    ...(SHIP_ENABLED ? { enabled: SHIP_ENABLED } : {}),
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    const enabled = writeEnabled(controlFromEnv())
    assert(process.env.GITHUB_OUTPUT, 'Expected a GitHub Actions output file')
    appendFileSync(process.env.GITHUB_OUTPUT, `enabled=${enabled}\n`)
    if (!enabled) {
      console.log(
        'Writes are paused until the switch and branch protection can be verified.',
      )
    }
  }, SCRIPT_META)
}
