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

const AUTO_MERGE_QUERY = `query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) { autoMergeAllowed }
}`

export function readAutoMergeAllowed(
  repo: string,
  token: string,
  cwd = process.cwd(),
): boolean | undefined {
  const slash = repo.indexOf('/')
  if (slash <= 0 || slash === repo.length - 1) {
    return undefined
  }
  const owner = repo.slice(0, slash)
  const name = repo.slice(slash + 1)
  try {
    const parsed = JSON.parse(
      execFileSync(
        'gh',
        [
          'api',
          'graphql',
          '-f',
          `query=${AUTO_MERGE_QUERY}`,
          '-f',
          `owner=${owner}`,
          '-f',
          `name=${name}`,
        ],
        {
          cwd,
          env: { ...process.env, GH_TOKEN: token },
          encoding: 'utf8',
          stdio: ['ignore', 'pipe', 'pipe'],
          timeout: 30_000,
        },
      ),
    ) as { data?: { repository?: { autoMergeAllowed?: unknown } | null } }
    const allowed = parsed.data?.repository?.autoMergeAllowed
    return typeof allowed === 'boolean' ? allowed : undefined
  } catch {
    return undefined
  }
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

export interface BranchRule {
  type: string
  ruleset_source_type?: string
  ruleset_source?: string
  ruleset_id?: number
  parameters?: {
    dismiss_stale_reviews_on_push?: boolean
    require_last_push_approval?: boolean
    require_code_owner_review?: boolean
    required_approving_review_count?: number
    strict_required_status_checks_policy?: boolean
    required_status_checks?: Array<{
      context: string
      integration_id?: number | null
    }>
  }
}

export interface RulesetBypassActor {
  actor_id?: number | null
  actor_type?: string
  bypass_mode?: string
}

export interface RepositoryRuleset {
  id: number
  enforcement?: string
  bypass_actors?: RulesetBypassActor[]
  current_user_can_bypass?: string
}

const REPO_ADMIN_ROLE_ID = 5

function isAllowedRulesetBypassActor(actor: unknown): boolean {
  if (actor === null || typeof actor !== 'object') {
    return false
  }
  const candidate = actor as RulesetBypassActor
  return (
    candidate.actor_type === 'RepositoryRole' &&
    candidate.actor_id === REPO_ADMIN_ROLE_ID &&
    candidate.bypass_mode === 'pull_request'
  )
}

function hasAllowedRulesetBypass(
  ruleset: RepositoryRuleset | undefined,
): boolean {
  if (ruleset?.enforcement !== 'active') {
    return false
  }
  if (Array.isArray(ruleset.bypass_actors)) {
    return ruleset.bypass_actors.every(isAllowedRulesetBypassActor)
  }
  // GitHub REST omits `bypass_actors` on GET /rulesets/{id} for read-only
  // `administration: read` tokens; require explicit `current_user_can_bypass: 'never'`.
  return (
    ruleset.bypass_actors === undefined &&
    ruleset.current_user_can_bypass === 'never'
  )
}

export interface BranchProtectionVerification {
  protected: boolean
  source: 'classic' | 'ruleset' | 'none'
  readable: boolean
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

export function confirmedRulesetProtection(
  rules: readonly BranchRule[],
  rulesets: ReadonlyMap<number, RepositoryRuleset>,
): boolean {
  const enforced = rules.filter(rule => {
    if (typeof rule.ruleset_id !== 'number') {
      return false
    }
    const ruleset = rulesets.get(rule.ruleset_id)
    return hasAllowedRulesetBypass(ruleset)
  })
  const blocksForcePush = enforced.some(
    rule => rule.type === 'non_fast_forward',
  )
  const prRules = enforced.filter(rule => rule.type === 'pull_request')
  const dismissStale = prRules.some(
    rule => rule.parameters?.dismiss_stale_reviews_on_push === true,
  )
  const lastPushApproval = prRules.some(
    rule => rule.parameters?.require_last_push_approval === true,
  )
  const codeOwnerReview = prRules.some(
    rule => rule.parameters?.require_code_owner_review === true,
  )
  const approvingReviewCount = prRules.some(
    rule => (rule.parameters?.required_approving_review_count ?? 0) > 0,
  )
  const statusRules = enforced.filter(
    rule => rule.type === 'required_status_checks',
  )
  const strictStatus = statusRules.some(
    rule => rule.parameters?.strict_required_status_checks_policy === true,
  )
  const checks = statusRules.flatMap(
    rule => rule.parameters?.required_status_checks ?? [],
  )
  const allChecks = ciChecks.every(context =>
    checks.some(
      check => check.context === context && check.integration_id === 15_368,
    ),
  )
  return (
    blocksForcePush &&
    dismissStale &&
    lastPushApproval &&
    codeOwnerReview &&
    approvingReviewCount &&
    strictStatus &&
    allChecks
  )
}

function collectRulesetTargets(
  repo: string,
  rules: readonly BranchRule[],
): Map<number, string> {
  const targets = new Map<number, string>()
  for (const rule of rules) {
    if (typeof rule.ruleset_id !== 'number') {
      continue
    }
    if (
      rule.ruleset_source_type === 'Organization' &&
      typeof rule.ruleset_source === 'string' &&
      /^[\w.-]+$/.test(rule.ruleset_source)
    ) {
      targets.set(
        rule.ruleset_id,
        `orgs/${rule.ruleset_source}/rulesets/${rule.ruleset_id}`,
      )
    } else if (!targets.has(rule.ruleset_id)) {
      targets.set(rule.ruleset_id, `repos/${repo}/rulesets/${rule.ruleset_id}`)
    }
  }
  return targets
}

function readVerifiedRulesets(
  targets: ReadonlyMap<number, string>,
  read: <T>(path: string) => T,
): Map<number, RepositoryRuleset> {
  const rulesets = new Map<number, RepositoryRuleset>()
  for (const [id, rulesetPath] of targets) {
    try {
      const ruleset = read<RepositoryRuleset>(rulesetPath)
      if (ruleset && typeof ruleset.id === 'number' && ruleset.id === id) {
        rulesets.set(ruleset.id, ruleset)
      }
    } catch {
      // Unreadable rulesets fail closed (excluded from active zero-bypass set).
    }
  }
  return rulesets
}

export function verifyBranchProtection(
  repo: string,
  branch: string,
  read: <T>(path: string) => T,
): BranchProtectionVerification {
  let readable = false
  try {
    const protection = read<BranchProtection>(
      `repos/${repo}/branches/${encodeURIComponent(branch)}/protection`,
    )
    if (protection && typeof protection === 'object') {
      readable = true
      if (confirmedProtection(protection)) {
        return { protected: true, source: 'classic', readable: true }
      }
    }
  } catch {
    // Classic branch protection may be 404 when the repository uses Rulesets.
  }
  try {
    const rules = read<BranchRule[]>(
      `repos/${repo}/rules/branches/${encodeURIComponent(branch)}`,
    )
    if (Array.isArray(rules)) {
      const targets = collectRulesetTargets(repo, rules)
      const rulesets = readVerifiedRulesets(targets, read)
      if (confirmedRulesetProtection(rules, rulesets)) {
        return { protected: true, source: 'ruleset', readable: true }
      }
      if (targets.size === 0 || rulesets.size === targets.size) {
        readable = true
      }
    }
  } catch {
    // Repository rulesets endpoint could not be read.
  }
  return { protected: false, source: 'none', readable }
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
  read?: <T>(path: string) => T,
): boolean {
  if (control.enabled !== 'true' || !control.token) {
    return false
  }
  const fetchJson =
    read ?? (<T,>(path: string) => ghJson<T>(path, control.token!, cwd))
  try {
    // Read the switch at the write boundary, since workflow variables are a dispatch snapshot.
    const current = fetchJson<{ value?: string }>(
      `repos/${control.repo}/actions/variables/AIAH_SHIP_ENABLED`,
    )
    if (current.value !== 'true') {
      return false
    }
    return verifyBranchProtection(control.repo, control.branch, fetchJson)
      .protected
  } catch {
    return false
  }
}

export function controlFromEnv(env = process.env): ShipControl {
  const {
    GITHUB_REPOSITORY = '',
    SHIP_DEFAULT_BRANCH = '',
    SHIP_CHECK_TOKEN,
    SHIP_ENABLED,
  } = env
  assert(
    /^[\w.-]+\/[\w.-]+$/.test(GITHUB_REPOSITORY) && SHIP_DEFAULT_BRANCH,
    'Expected repository and default branch',
  )
  return {
    repo: GITHUB_REPOSITORY,
    branch: SHIP_DEFAULT_BRANCH,
    ...(SHIP_CHECK_TOKEN ? { token: SHIP_CHECK_TOKEN } : {}),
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
