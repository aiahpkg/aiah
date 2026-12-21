#!/usr/bin/env node
// max-file-lines: shipped-cli: standalone shipped Homebrew tap setup and ruleset configuration CLI.
/**
 * Guided setup for Vowen Homebrew publishing:
 * checks/creates the homebrew-tap repository, tap append-only main branch and
 * immutable tag protection rulesets, source immutable tag protection ruleset,
 * branch-restricted publish-brew GitHub Actions environment, and PR/Release bot
 * App installation guidance.
 */

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, realpathSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'

export const SCRIPT_META = {
  describe:
    'Guided setup for Vowen Homebrew publishing: checks/creates homebrew-tap repository, branch/tag protection rulesets, and publish-brew environment.',
  help: 'Usage: node packages/ship/scripts/setup-brew.mts [--repo <owner/repo>] [--tap <owner/tap>] [--mode pr|push] [--apply] [--dry-run] [--json]',
  json: 'native',
  intents: [
    'setup homebrew tap',
    'setup brew publishing',
    'configure homebrew tap',
  ],
  mutates: true,
  replaces: ['brew tap-new'],
  recipes: [
    {
      intent: 'preview homebrew tap setup dry run',
      args: ['--dry-run', '--json'],
      mutates: false,
      describe: 'Inspect Homebrew tap setup state and planned actions without mutating',
    },
  ],
} as const

export interface BrewSetupArgs {
  repo: string
  tap: string
  mode: 'pr' | 'push'
  apply: boolean
  json: boolean
}

export interface BrewSetupDeps {
  run: (cmd: string, args: readonly string[], input?: string) => string
  log: (msg: string) => void
}

export interface BrewSetupReport {
  repo: string
  tap: string
  mode: 'pr' | 'push'
  applied: boolean
  tapExists: boolean
  tapMainProtected: boolean
  tapTagsProtected: boolean
  sourceTagsProtected: boolean
  environmentReady: boolean
  prBotConfigured: boolean
  releaseBotConfigured: boolean
  appInstallUrl: string
  actions: string[]
}

export const MANAGED_MAIN_RULESET_NAME = 'vowen-main-protection'
export const MANAGED_TAG_RULESET_NAME = 'vowen-tag-protection'

const REPOSITORY_ADMIN_BYPASS = Object.freeze({
  actor_id: 5,
  actor_type: 'RepositoryRole',
  bypass_mode: 'always',
})

export function tapMainRulesetPayload(
  mode: 'pr' | 'push',
): Record<string, unknown> {
  const rules: Array<Record<string, unknown>> = [
    { type: 'deletion' },
    { type: 'non_fast_forward' },
    { type: 'required_linear_history' },
  ]
  if (mode === 'pr') {
    rules.push({
      type: 'pull_request',
      parameters: {
        required_approving_review_count: 1,
        dismiss_stale_reviews_on_push: false,
        require_code_owner_review: false,
        require_last_push_approval: false,
        required_review_thread_resolution: true,
      },
    })
  }
  return {
    name: MANAGED_MAIN_RULESET_NAME,
    target: 'branch',
    enforcement: 'active',
    bypass_actors: [REPOSITORY_ADMIN_BYPASS],
    conditions: {
      ref_name: {
        include: ['~DEFAULT_BRANCH'],
        exclude: [],
      },
    },
    rules,
  }
}

export function tagProtectionRulesetPayload(
  includePattern: string,
): Record<string, unknown> {
  return {
    name: MANAGED_TAG_RULESET_NAME,
    target: 'tag',
    enforcement: 'active',
    bypass_actors: [REPOSITORY_ADMIN_BYPASS],
    conditions: {
      ref_name: {
        include: [includePattern],
        exclude: [],
      },
    },
    rules: [
      { type: 'deletion' },
      { type: 'non_fast_forward' },
      { type: 'update' },
    ],
  }
}

interface RulesetListItem {
  id?: number
  name?: string
  target?: string
  enforcement?: string
  source_type?: string
}

interface RulesetDetail {
  id?: number
  name?: string
  target?: string
  enforcement?: string
  conditions?: {
    ref_name?: {
      include?: string[]
      exclude?: string[]
    }
  }
  rules?: Array<{ type?: string }>
}

function rulesetDetailMatches(
  detail: RulesetDetail,
  target: 'branch' | 'tag',
  acceptedIncludes: readonly string[],
  requiredRules: readonly string[],
): boolean {
  if (detail.enforcement !== 'active' || detail.target !== target) {
    return false
  }
  const include = detail.conditions?.ref_name?.include ?? []
  const exclude = detail.conditions?.ref_name?.exclude ?? []
  if (exclude.length > 0) {
    return false
  }
  if (!acceptedIncludes.some(pattern => include.includes(pattern))) {
    return false
  }
  const ruleTypes = new Set(
    (detail.rules ?? [])
      .map(r => r.type)
      .filter((t): t is string => typeof t === 'string'),
  )
  return requiredRules.every(rule => ruleTypes.has(rule))
}

function inspectRulesets(
  repo: string,
  target: 'branch' | 'tag',
  acceptedIncludes: readonly string[],
  requiredRules: readonly string[],
  managedName: string,
  deps: BrewSetupDeps,
): { satisfied: boolean; managedId: number | undefined } {
  let list: RulesetListItem[] = []
  try {
    const raw = deps.run('gh', ['api', `/repos/${repo}/rulesets`])
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) {
      return { satisfied: false, managedId: undefined }
    }
    list = parsed as RulesetListItem[]
  } catch {
    return { satisfied: false, managedId: undefined }
  }

  let managedId: number | undefined
  let satisfied = false
  for (const item of list) {
    if (item.target !== target || typeof item.id !== 'number') {
      continue
    }
    const isRepoManaged =
      item.name === managedName &&
      (item.source_type === undefined || item.source_type === 'Repository')
    if (isRepoManaged) {
      managedId = item.id
    }
    try {
      const detail = JSON.parse(
        deps.run('gh', ['api', `/repos/${repo}/rulesets/${item.id}`]),
      ) as RulesetDetail
      if (
        rulesetDetailMatches(detail, target, acceptedIncludes, requiredRules)
      ) {
        satisfied = true
      }
    } catch {
      // Ignore unreadable ruleset detail
    }
  }
  return { satisfied, managedId }
}

function applyRuleset(
  repo: string,
  managedId: number | undefined,
  payload: Record<string, unknown>,
  deps: BrewSetupDeps,
): void {
  const endpoint =
    managedId === undefined
      ? `/repos/${repo}/rulesets`
      : `/repos/${repo}/rulesets/${managedId}`
  const method = managedId === undefined ? 'POST' : 'PUT'
  deps.run(
    'gh',
    ['api', '--method', method, endpoint, '--input', '-'],
    JSON.stringify(payload),
  )
}

export function resolveDefaultRepo(root = process.cwd()): string {
  try {
    const pkgPath = join(root, 'package.json')
    if (existsSync(pkgPath)) {
      const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as {
        repository?: string | { url?: string }
      }
      const rawUrl =
        typeof pkg.repository === 'string'
          ? pkg.repository
          : pkg.repository?.url
      if (rawUrl) {
        const match = rawUrl.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
        if (match?.[1]) {
          return match[1]
        }
      }
    }
  } catch {
    // Fall back to git remote
  }
  try {
    const url = execFileSync('git', ['config', '--get', 'remote.origin.url'], {
      cwd: root,
      encoding: 'utf8',
    }).trim()
    const match = url.match(/github\.com[:/]([^/]+\/[^/.]+)(?:\.git)?$/)
    if (match?.[1]) {
      return match[1]
    }
  } catch {
    // Ignore
  }
  return ''
}

export function resolveDefaultTap(repo: string): string {
  const owner = repo.split('/')[0] ?? ''
  return owner ? `${owner}/homebrew-tap` : ''
}

export function botInstallSettingsUrl(
  owner: string,
  accountType: 'Organization' | 'User' = 'Organization',
): string {
  return accountType === 'Organization'
    ? `https://github.com/organizations/${owner}/settings/installations`
    : 'https://github.com/settings/installations'
}

export function parseBrewSetupArgs(
  argv: readonly string[],
  root = process.cwd(),
): BrewSetupArgs {
  const defaultRepo = resolveDefaultRepo(root)
  const { values } = parseArgs({
    args: [...argv],
    options: {
      repo: { type: 'string', default: defaultRepo },
      tap: { type: 'string' },
      mode: { type: 'string', default: 'pr' },
      apply: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
  })
  const repo = values.repo
  if (!repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error(`--repo must be in owner/repo format, got "${repo}"`)
  }
  const tap = values.tap ?? resolveDefaultTap(repo)
  if (!tap || !/^[\w.-]+\/[\w.-]+$/.test(tap)) {
    throw new Error(`--tap must be in owner/repo format, got "${tap}"`)
  }
  if (values.mode !== 'pr' && values.mode !== 'push') {
    throw new Error(`--mode must be "pr" or "push", got "${values.mode}"`)
  }
  return {
    repo,
    tap,
    mode: values.mode,
    apply: values.apply && !values['dry-run'],
    json: values.json,
  }
}

function readActionsNames(
  repo: string,
  kind: 'variables' | 'secrets',
  deps: BrewSetupDeps,
): Set<string> {
  const names = new Set<string>()
  try {
    const raw = deps.run('gh', ['api', `/repos/${repo}/actions/${kind}`])
    const parsed = JSON.parse(raw) as Record<
      string,
      Array<{ name?: string }> | undefined
    >
    for (const entry of parsed[kind] ?? []) {
      if (entry.name) {
        names.add(entry.name)
      }
    }
  } catch {
    // Ignore missing/unauthorized read
  }
  return names
}

function hasAnyName(
  names: readonly string[],
  ...sets: ReadonlyArray<Set<string>>
): boolean {
  return names.some(name => sets.some(set => set.has(name)))
}

export function inspectBotCredentials(
  repo: string,
  deps: BrewSetupDeps,
): {
  prBotConfigured: boolean
  releaseBotConfigured: boolean
  missing: string[]
} {
  const varNames = readActionsNames(repo, 'variables', deps)
  const secretNames = readActionsNames(repo, 'secrets', deps)

  const hasPrId = hasAnyName(
    ['VOWEN_PR_CLIENT_ID', 'AIAH_PR_BOT_APP_ID'],
    varNames,
    secretNames,
  )
  const hasPrKey = hasAnyName(
    ['VOWEN_PR_APP_PRIVATE_KEY', 'AIAH_PR_BOT_PRIVATE_KEY'],
    secretNames,
  )
  const hasReleaseId = hasAnyName(
    ['VOWEN_RELEASE_CLIENT_ID', 'AIAH_RELEASE_BOT_APP_ID'],
    varNames,
    secretNames,
  )
  const hasReleaseKey = hasAnyName(
    ['VOWEN_RELEASE_APP_PRIVATE_KEY', 'AIAH_RELEASE_BOT_PRIVATE_KEY'],
    secretNames,
  )

  const missing: string[] = []
  if (!hasPrId) {
    missing.push('VOWEN_PR_CLIENT_ID (or AIAH_PR_BOT_APP_ID)')
  }
  if (!hasPrKey) {
    missing.push('VOWEN_PR_APP_PRIVATE_KEY (or AIAH_PR_BOT_PRIVATE_KEY)')
  }
  if (!hasReleaseId) {
    missing.push('VOWEN_RELEASE_CLIENT_ID (or AIAH_RELEASE_BOT_APP_ID)')
  }
  if (!hasReleaseKey) {
    missing.push(
      'VOWEN_RELEASE_APP_PRIVATE_KEY (or AIAH_RELEASE_BOT_PRIVATE_KEY)',
    )
  }

  return {
    prBotConfigured: hasPrId && hasPrKey,
    releaseBotConfigured: hasReleaseId && hasReleaseKey,
    missing,
  }
}

function initTapFormulaDir(tap: string, deps: BrewSetupDeps): void {
  deps.run('gh', [
    'api',
    '--method',
    'PUT',
    `/repos/${tap}/contents/Formula/.gitkeep`,
    '-f',
    'message=chore: initialize Formula directory',
    '-f',
    'content=',
  ])
}

function isTapRepoEmpty(tap: string, deps: BrewSetupDeps): boolean {
  try {
    deps.run('gh', ['api', `/repos/${tap}/git/ref/heads/main`])
    return false
  } catch {
    return true
  }
}

function ensureTapRepo(
  args: BrewSetupArgs,
  tapOwner: string,
  actions: string[],
  deps: BrewSetupDeps,
): boolean {
  let tapExists = false
  try {
    deps.run('gh', ['api', `/repos/${args.tap}`])
    tapExists = true
  } catch {
    tapExists = false
  }
  if (tapExists) {
    if (isTapRepoEmpty(args.tap, deps)) {
      actions.push(
        `Initialize empty Homebrew tap repo ${args.tap} with Formula/.gitkeep on main`,
      )
      if (args.apply) {
        initTapFormulaDir(args.tap, deps)
      }
    }
    return true
  }
  actions.push(
    `Create public Homebrew tap repo ${args.tap} with Formula/.gitkeep`,
  )
  if (!args.apply) {
    return false
  }
  deps.run('gh', [
    'repo',
    'create',
    args.tap,
    '--public',
    '--description',
    `Homebrew formulae for ${tapOwner}`,
  ])
  initTapFormulaDir(args.tap, deps)
  return true
}

function ensureRuleset(config: {
  repo: string
  target: 'branch' | 'tag'
  acceptedIncludes: readonly string[]
  requiredRules: readonly string[]
  managedName: string
  payload: Record<string, unknown>
  actionDescription: string
  canCheck: boolean
  apply: boolean
  actions: string[]
  deps: BrewSetupDeps
}): boolean {
  const check = config.canCheck
    ? inspectRulesets(
        config.repo,
        config.target,
        config.acceptedIncludes,
        config.requiredRules,
        config.managedName,
        config.deps,
      )
    : { satisfied: false, managedId: undefined }
  if (check.satisfied) {
    return true
  }
  config.actions.push(config.actionDescription)
  if (!config.apply || !config.canCheck) {
    return false
  }
  applyRuleset(config.repo, check.managedId, config.payload, config.deps)
  return true
}

function readRepoMeta(
  repo: string,
  deps: BrewSetupDeps,
): { defaultBranch: string; accountType: 'Organization' | 'User' } {
  let defaultBranch = 'main'
  let accountType: 'Organization' | 'User' = 'Organization'
  try {
    const repoInfo = JSON.parse(deps.run('gh', ['api', `/repos/${repo}`])) as {
      default_branch?: string
      owner?: { type?: string }
    }
    if (repoInfo.default_branch) {
      defaultBranch = repoInfo.default_branch
    }
    if (repoInfo.owner?.type === 'User') {
      accountType = 'User'
    }
  } catch {
    // Use defaults
  }
  return { defaultBranch, accountType }
}

function ensurePublishEnvironment(
  args: BrewSetupArgs,
  defaultBranch: string,
  actions: string[],
  deps: BrewSetupDeps,
): boolean {
  let environmentReady = false
  try {
    deps.run('gh', ['api', `/repos/${args.repo}/environments/publish-brew`])
    environmentReady = true
  } catch {
    environmentReady = false
  }
  if (environmentReady) {
    return true
  }
  actions.push(
    `Create branch-restricted GitHub Actions environment "publish-brew" on ${args.repo} (allowed: ${defaultBranch}, v* tags)`,
  )
  if (!args.apply) {
    return false
  }
  deps.run('gh', [
    'api',
    '--method',
    'PUT',
    `/repos/${args.repo}/environments/publish-brew`,
    '-F',
    'deployment_branch_policy[protected_branches]=false',
    '-F',
    'deployment_branch_policy[custom_branch_policies]=true',
  ])
  deps.run('gh', [
    'api',
    '--method',
    'POST',
    `/repos/${args.repo}/environments/publish-brew/deployment-branch-policies`,
    '-f',
    `name=${defaultBranch}`,
    '-f',
    'type=branch',
  ])
  deps.run('gh', [
    'api',
    '--method',
    'POST',
    `/repos/${args.repo}/environments/publish-brew/deployment-branch-policies`,
    '-f',
    'name=v*',
    '-f',
    'type=tag',
  ])
  return true
}

function printSetupReport(
  args: BrewSetupArgs,
  report: BrewSetupReport,
  deps: BrewSetupDeps,
): void {
  if (args.json) {
    deps.log(JSON.stringify(report, null, 2))
    return
  }
  deps.log(
    `Vowen Homebrew setup (${args.repo} -> ${args.tap}, mode=${args.mode})`,
  )
  deps.log(`  tapExists:            ${String(report.tapExists)}`)
  deps.log(`  tapMainProtected:     ${String(report.tapMainProtected)}`)
  deps.log(`  tapTagsProtected:     ${String(report.tapTagsProtected)}`)
  deps.log(`  sourceTagsProtected:  ${String(report.sourceTagsProtected)}`)
  deps.log(`  environmentReady:     ${String(report.environmentReady)}`)
  deps.log(`  prBotConfigured:      ${String(report.prBotConfigured)}`)
  deps.log(`  releaseBotConfigured: ${String(report.releaseBotConfigured)}`)
  deps.log(`  appInstallUrl:        ${report.appInstallUrl}`)
  deps.log('Actions:')
  for (const action of report.actions) {
    deps.log(`  - ${action}`)
  }
  deps.log(
    `Dry-run dispatch: gh workflow run publish-brew.yml --repo ${args.repo} -f tag=vX.Y.Z -f name=<bin> -f tap=${args.tap} -f mode=${args.mode} -f dry_run=true`,
  )
  deps.log(
    'Client hardening: HOMEBREW_VERIFY_ATTESTATIONS=1 HOMEBREW_REQUIRE_TAP_TRUST=1 HOMEBREW_CASK_OPTS=--require-sha',
  )
}

export function setupBrewPublish(
  args: BrewSetupArgs,
  deps: BrewSetupDeps,
): BrewSetupReport {
  const actions: string[] = []
  const tapOwner = args.tap.split('/')[0]!
  const tapExists = ensureTapRepo(args, tapOwner, actions, deps)

  const requiredTapMainRules =
    args.mode === 'pr'
      ? [
          'deletion',
          'non_fast_forward',
          'required_linear_history',
          'pull_request',
        ]
      : ['deletion', 'non_fast_forward', 'required_linear_history']
  const tapMainProtected = ensureRuleset({
    repo: args.tap,
    target: 'branch',
    acceptedIncludes: ['~DEFAULT_BRANCH', 'refs/heads/main'],
    requiredRules: requiredTapMainRules,
    managedName: MANAGED_MAIN_RULESET_NAME,
    payload: tapMainRulesetPayload(args.mode),
    actionDescription: `Configure append-only branch protection ruleset "${MANAGED_MAIN_RULESET_NAME}" on ${args.tap} (${requiredTapMainRules.join(', ')})`,
    canCheck: tapExists,
    apply: args.apply,
    actions,
    deps,
  })
  const tapTagsProtected = ensureRuleset({
    repo: args.tap,
    target: 'tag',
    acceptedIncludes: ['refs/tags/*-v*', '~ALL'],
    requiredRules: ['deletion', 'non_fast_forward', 'update'],
    managedName: MANAGED_TAG_RULESET_NAME,
    payload: tagProtectionRulesetPayload('refs/tags/*-v*'),
    actionDescription: `Configure immutable tag protection ruleset "${MANAGED_TAG_RULESET_NAME}" on ${args.tap} (refs/tags/*-v*: deletion, non_fast_forward, update)`,
    canCheck: tapExists,
    apply: args.apply,
    actions,
    deps,
  })
  const sourceTagsProtected = ensureRuleset({
    repo: args.repo,
    target: 'tag',
    acceptedIncludes: ['refs/tags/v*', '~ALL'],
    requiredRules: ['deletion', 'non_fast_forward', 'update'],
    managedName: MANAGED_TAG_RULESET_NAME,
    payload: tagProtectionRulesetPayload('refs/tags/v*'),
    actionDescription: `Configure immutable tag protection ruleset "${MANAGED_TAG_RULESET_NAME}" on ${args.repo} (refs/tags/v*: deletion, non_fast_forward, update)`,
    canCheck: true,
    apply: args.apply,
    actions,
    deps,
  })

  const { defaultBranch, accountType } = readRepoMeta(args.repo, deps)
  const environmentReady = ensurePublishEnvironment(
    args,
    defaultBranch,
    actions,
    deps,
  )

  const bots = inspectBotCredentials(args.repo, deps)
  const appInstallUrl = botInstallSettingsUrl(tapOwner, accountType)
  actions.push(
    `Confirm GitHub Immutable Releases is enabled on ${args.repo} (Settings -> General -> Releases -> Enforce immutable releases)`,
    `Install PR/Release GitHub App on ${args.tap} ONLY with Contents: Read & write + Pull requests: Read & write -> ${appInstallUrl}`,
  )
  if (args.mode === 'pr' && !bots.prBotConfigured) {
    actions.push(
      `Configure PR bot credentials on ${args.repo}: VOWEN_PR_CLIENT_ID / VOWEN_PR_APP_PRIVATE_KEY (or AIAH_PR_BOT_APP_ID / AIAH_PR_BOT_PRIVATE_KEY)`,
    )
  }
  if (args.mode === 'push' && !bots.releaseBotConfigured) {
    actions.push(
      `Configure Release bot credentials on ${args.repo}: VOWEN_RELEASE_CLIENT_ID / VOWEN_RELEASE_APP_PRIVATE_KEY (or AIAH_RELEASE_BOT_APP_ID / AIAH_RELEASE_BOT_PRIVATE_KEY)`,
    )
  }

  const report: BrewSetupReport = {
    repo: args.repo,
    tap: args.tap,
    mode: args.mode,
    applied: args.apply,
    tapExists,
    tapMainProtected,
    tapTagsProtected,
    sourceTagsProtected,
    environmentReady,
    prBotConfigured: bots.prBotConfigured,
    releaseBotConfigured: bots.releaseBotConfigured,
    appInstallUrl,
    actions,
  }

  printSetupReport(args, report, deps)
  return report
}

export async function main(argv = process.argv.slice(2)): Promise<void> {
  const normalized = argv[0] === '--' ? argv.slice(1) : argv
  if (normalized.includes('--describe')) {
    if (normalized.includes('--json')) {
      console.log(JSON.stringify(SCRIPT_META))
    } else {
      console.log(SCRIPT_META.describe)
    }
    return
  }
  if (normalized.includes('--help') || normalized.includes('-h')) {
    console.log(`${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`)
    return
  }
  const args = parseBrewSetupArgs(normalized)
  const deps: BrewSetupDeps = {
    run: (cmd, cmdArgs, input) =>
      execFileSync(cmd, [...cmdArgs], {
        encoding: 'utf8',
        ...(input === undefined
          ? { stdio: ['ignore', 'pipe', 'pipe'] }
          : { input, stdio: ['pipe', 'pipe', 'pipe'] }),
      }),
    log: msg => console.log(msg),
  }
  setupBrewPublish(args, deps)
}

if (
  process.argv[1] &&
  pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url
) {
  await main()
}
