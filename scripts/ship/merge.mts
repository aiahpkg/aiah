// Guarded native GitHub auto-merge request. This never calls a merge endpoint;
// GitHub applies its configured branch rules when the PR becomes mergeable.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { appendFileSync } from 'node:fs'
import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Preflight or enable guarded native GitHub auto-merge for a verified PR head SHA.',
  help: 'Usage: node scripts/ship/merge.mts <preflight|enable> [--dry-run] [--json]',
  category: 'ship',
  tags: ['ship', 'merge', 'auto-merge', 'pr'],
  json: 'native',
  mutates: true,
}
import { readApproval } from './approval.mts'
import { shipCi } from './ci.mts'
import { ghJson, readAutoMergeAllowed, writeEnabled } from './control.mts'

const sha = /^[0-9a-f]{40}$/i
const mutation = `mutation($id: ID!, $head: GitObjectID!, $method: PullRequestMergeMethod!) {
  enablePullRequestAutoMerge(input: {pullRequestId: $id, expectedHeadOid: $head, mergeMethod: $method}) {
    pullRequest { number headRefOid merged mergedAt autoMergeRequest { enabledAt mergeMethod } }
  }
}`
const inspection = `query($id: ID!) {
  node(id: $id) { ... on PullRequest { number headRefOid autoMergeRequest { enabledAt mergeMethod } } }
}`

interface Pull {
  number: number
  state: string
  draft?: boolean
  head: { sha: string; repo?: { full_name?: string } | null }
  base: { sha: string; ref: string; repo?: { full_name?: string } }
  user?: { id: number }
  node_id: string
  html_url: string
}
interface Repository {
  default_branch: string
  allow_auto_merge?: boolean
}
interface MergeSnapshot {
  pull: Pull
  repo: Repository
  node: {
    number: number
    headRefOid: string
    autoMergeRequest?: { enabledAt: string; mergeMethod: string } | null
  }
}

function graphql<T>(
  query: string,
  fields: string[],
  token: string,
  cwd: string,
): T {
  return JSON.parse(
    execFileSync('gh', ['api', 'graphql', '-f', `query=${query}`, ...fields], {
      cwd,
      encoding: 'utf8',
      env: { ...process.env, GH_TOKEN: token },
      timeout: 30_000,
      stdio: ['ignore', 'pipe', 'pipe'],
    }),
  ) as T
}

export interface MergeConfig {
  repo: string
  branch: string
  pr: string
  head: string
  controlToken: string
  readToken?: string
  appToken?: string
  enabled?: string
}

export interface MergeResult {
  decision: 'enabled' | 'already-enabled' | 'merged'
  number: number
  head: string
  url: string
}

function snapshot(config: MergeConfig, cwd: string): MergeSnapshot {
  assert(/^[\w.-]+\/[\w.-]+$/.test(config.repo), 'Invalid repository')
  assert(/^[1-9][0-9]*$/.test(config.pr), 'PR must be a positive number')
  assert(sha.test(config.head), 'Expected head must be a full commit SHA')
  const token = config.readToken ?? config.controlToken
  const pull = ghJson<Pull>(
    `repos/${config.repo}/pulls/${config.pr}`,
    token,
    cwd,
  )
  const repo = ghJson<Repository>(
    `repos/${config.repo}`,
    config.controlToken,
    cwd,
  )
  assert(pull.number === Number(config.pr), 'GitHub returned a different PR')
  assert(
    pull.state === 'open' && pull.draft !== true,
    'PR must be open and ready',
  )
  assert(
    pull.head.sha.toLowerCase() === config.head.toLowerCase(),
    'PR head does not match expected head',
  )
  assert(
    pull.base.ref === config.branch && pull.base.ref === repo.default_branch,
    'PR must target the default branch',
  )
  assert(
    pull.head.repo?.full_name?.toLowerCase() === config.repo.toLowerCase(),
    'PR must come from this repository',
  )
  assert(
    pull.base.repo?.full_name?.toLowerCase() === config.repo.toLowerCase(),
    'PR base repository mismatch',
  )
  const allowAutoMerge =
    typeof repo.allow_auto_merge === 'boolean'
      ? repo.allow_auto_merge
      : readAutoMergeAllowed(config.repo, config.controlToken, cwd)
  assert(allowAutoMerge === true, 'Repository native auto-merge is not enabled')
  const node = graphql<{ data: { node: MergeSnapshot['node'] | null } }>(
    inspection,
    [`-F`, `id=${pull.node_id}`],
    token,
    cwd,
  ).data.node
  assert(
    node && node.number === pull.number,
    'Could not inspect native auto-merge state',
  )
  assert(
    node.headRefOid.toLowerCase() === config.head.toLowerCase(),
    'GraphQL head does not match expected head',
  )
  return { pull, repo, node }
}

function preflight(config: MergeConfig, cwd: string): MergeSnapshot {
  assert(
    config.enabled === 'true',
    'Workflow dispatch did not carry the enabled switch',
  )
  assert(config.controlToken, 'Missing read-only check App token')
  assert(
    writeEnabled(
      {
        enabled: config.enabled,
        repo: config.repo,
        branch: config.branch,
        token: config.controlToken,
      },
      cwd,
    ),
    'Live ship switch or native branch protection is not confirmed',
  )
  const current = snapshot(config, cwd)
  const readToken = config.readToken ?? config.controlToken
  assert(
    readApproval(
      Number(config.pr),
      config.head,
      current.pull.user?.id,
      { ...process.env, GITHUB_REPOSITORY: config.repo, GH_TOKEN: readToken },
      cwd,
    ) === 'current-human-approval',
    'Current independent human approval is required',
  )
  assert(
    shipCi(
      config.head,
      { number: current.pull.number, base: current.pull.base.sha },
      { ...process.env, GH_TOKEN: readToken },
      cwd,
    ).state === 'success',
    'Trusted exact-head CI must pass',
  )
  return current
}

export function requestAutoMerge(
  config: MergeConfig,
  cwd = process.cwd(),
): MergeResult {
  const current = preflight(config, cwd)
  if (current.node.autoMergeRequest?.enabledAt) {
    assert(
      current.node.autoMergeRequest.mergeMethod === 'SQUASH',
      'Existing native auto-merge uses a different method',
    )
    return {
      decision: 'already-enabled',
      number: current.pull.number,
      head: config.head,
      url: current.pull.html_url,
    }
  }
  assert(config.appToken, 'Missing narrowly scoped GitHub App token')
  // Repeat all evidence after App token creation, at the mutation boundary.
  const final = preflight(config, cwd)
  if (final.node.autoMergeRequest?.enabledAt) {
    assert(
      final.node.autoMergeRequest.mergeMethod === 'SQUASH',
      'Existing native auto-merge uses a different method',
    )
    return {
      decision: 'already-enabled',
      number: final.pull.number,
      head: config.head,
      url: final.pull.html_url,
    }
  }
  const result = graphql<{
    data?: {
      enablePullRequestAutoMerge?: {
        pullRequest?: {
          number: number
          headRefOid: string
          merged: boolean
          mergedAt?: string | null
          autoMergeRequest?: { enabledAt: string; mergeMethod: string } | null
        }
      }
    }
    errors?: unknown[]
  }>(
    mutation,
    [
      '-F',
      `id=${final.pull.node_id}`,
      '-F',
      `head=${config.head}`,
      '-F',
      'method=SQUASH',
    ],
    config.appToken,
    cwd,
  )
  const enabled = result.data?.enablePullRequestAutoMerge?.pullRequest
  assert(
    !result.errors?.length && enabled?.number === Number(config.pr),
    'GitHub did not accept native auto-merge request',
  )
  assert(
    enabled.headRefOid.toLowerCase() === config.head.toLowerCase(),
    'GitHub returned a different PR head',
  )
  assert(
    enabled.merged || enabled.autoMergeRequest?.mergeMethod === 'SQUASH',
    'GitHub did not confirm native auto-merge',
  )
  return {
    decision: enabled.merged ? 'merged' : 'enabled',
    number: enabled.number,
    head: config.head,
    url: final.pull.html_url,
  }
}

function configFromEnv(env = process.env): MergeConfig {
  assert(
    env.GITHUB_REPOSITORY && env.SHIP_DEFAULT_BRANCH,
    'Expected repository and default branch',
  )
  return {
    repo: env.GITHUB_REPOSITORY,
    branch: env.SHIP_DEFAULT_BRANCH,
    pr: env.SHIP_PR ?? '',
    head: env.SHIP_HEAD ?? '',
    controlToken: env.SHIP_CHECK_TOKEN ?? '',
    ...(env.GH_TOKEN ? { readToken: env.GH_TOKEN } : {}),
    ...(env.GITHUB_APP_TOKEN ? { appToken: env.GITHUB_APP_TOKEN } : {}),
    ...(env.SHIP_ENABLED ? { enabled: env.SHIP_ENABLED } : {}),
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return
    }
    const mode = process.argv[2]
    const config = configFromEnv()
    if (mode === 'preflight') {
      const result = preflight(config, process.cwd())
      if (process.env.GITHUB_OUTPUT) {
        appendFileSync(
          process.env.GITHUB_OUTPUT,
          `already-enabled=${result.node.autoMergeRequest?.enabledAt ? 'true' : 'false'}\n`,
        )
      }
      console.log(
        `Preflight passed for PR #${result.pull.number} at ${config.head}`,
      )
    } else {
      assert(mode === 'enable', 'Expected preflight or enable mode')
      console.log(JSON.stringify(requestAutoMerge(config)))
    }
  }, SCRIPT_META)
}
