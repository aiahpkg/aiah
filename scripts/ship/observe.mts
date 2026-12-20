// Report-only ship observer. All GitHub calls are reads; PR code is read from
// pinned Git objects and is never checked out or executed.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { appendFileSync } from 'node:fs'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Observe PR CI, human approval, and verified findings to emit a ship readiness decision.',
  help: 'Usage: node scripts/ship/observe.mts',
  category: 'ship',
  tags: ['ship', 'observe', 'ci', 'pr'],
  mutates: false,
}
import { resolveReviewRefs } from '../pullfrog/review-workflow.mts'
import {
  collectVerifiedFindings,
  formatVerifiedFinding,
  readChanges,
} from '../pullfrog/review.mts'
import { evaluateShipObserver } from './policy.mts'
import { shipCi } from './ci.mts'
import { readApproval } from './approval.mts'
export { shipCi } from './ci.mts'
import type { ShipObservation } from './policy.mts'

const sha = /^[0-9a-f]{40}$/i

interface PullResponse {
  user?: { id: number }
  number: number
  title: string
  html_url: string
  state: string
  draft?: boolean
  base: { sha: string }
  head: { sha: string }
}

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

export interface ShipPull {
  number: number
  authorId?: number | undefined
  title: string
  url: string
  state: string
  draft: boolean
  base: string
  head: string
}

export function readShipPull(
  prNumber: string,
  env = process.env,
  cwd = process.cwd(),
): ShipPull {
  assert(/^[1-9][0-9]*$/.test(prNumber), 'PR must be a positive number')
  const value = api<PullResponse>(
    `repos/{owner}/{repo}/pulls/${prNumber}`,
    env,
    cwd,
  )
  assert(
    value.number === Number(prNumber),
    'GitHub returned a different PR number',
  )
  assert(
    sha.test(value.base?.sha) && sha.test(value.head?.sha),
    'GitHub returned invalid PR commit IDs',
  )
  return {
    number: value.number,
    authorId: value.user?.id,
    title: value.title,
    url: value.html_url,
    state: value.state,
    draft: value.draft === true,
    base: value.base.sha,
    head: value.head.sha,
  }
}

export async function observeShip(
  prNumber: string,
  expectedHead: string,
  env = process.env,
  cwd = process.cwd(),
): Promise<ShipObservation> {
  assert(sha.test(expectedHead), 'Expected head must be a full commit SHA')
  // Fetch only the GitHub API's pinned objects. The credential helper is
  // scoped to this fetch and the proposed tree is never checked out.
  const pinned = resolveReviewRefs(prNumber, env, cwd)
  const pull = readShipPull(prNumber, env, cwd)
  if (
    pull.head !== expectedHead ||
    pull.head !== pinned.head ||
    pull.base !== pinned.base
  ) {
    return evaluateShipObserver({
      pull,
      expectedHead,
      ci: {
        state: 'unknown',
        detail: 'PR head does not match the requested commit',
      },
      findings: 0,
      gaps: [],
    })
  }
  const ci = shipCi(pull.head, pull, env, cwd)
  const ghToken = process.env.GH_TOKEN
  const githubToken = process.env.GITHUB_TOKEN
  delete process.env.GH_TOKEN
  delete process.env.GITHUB_TOKEN
  let changes: Awaited<ReturnType<typeof readChanges>>
  let verified: ReturnType<typeof collectVerifiedFindings>
  try {
    changes = await readChanges(cwd, {
      base: pull.base,
      head: pull.head,
      verifyOnly: true,
    })
    verified = collectVerifiedFindings(cwd, changes)
  } finally {
    if (ghToken !== undefined) {
      process.env.GH_TOKEN = ghToken
    }
    if (githubToken !== undefined) {
      process.env.GITHUB_TOKEN = githubToken
    }
  }
  const approval =
    pull.state === 'open' && !pull.draft
      ? readApproval(pull.number, pull.head, pull.authorId, env, cwd)
      : 'unknown'
  // Re-read refs after the expensive review so a concurrent force-push cannot
  // make this report look current.
  const current = readShipPull(prNumber, env, cwd)
  return evaluateShipObserver({
    pull: current,
    expectedHead,
    expectedBase: pull.base,
    ci,
    approval:
      current.head === pull.head &&
      current.base === pull.base &&
      current.state === 'open' &&
      !current.draft
        ? approval
        : 'unknown',
    findings: verified.findings.length,
    evidence: verified.findings.map(formatVerifiedFinding),
    gaps: [
      ...changes.gaps,
      ...verified.unverified.map(
        item =>
          `${JSON.stringify(item.path)}:${item.line} (${item.reasons.join(', ')})`,
      ),
      ...(!verified.supported
        ? ['No committed assertions were supported.']
        : []),
    ],
  })
}

export function writeShipSummary(
  result: ShipObservation,
  path = process.env.GITHUB_STEP_SUMMARY,
): void {
  assert(path, 'Expected GitHub Actions summary path')
  const esc = (value: string) =>
    value
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('[', '&#91;')
      .replaceAll(']', '&#93;')
      .replaceAll('@', '&#64;')
      .replaceAll('\n', ' ')
  appendFileSync(
    path,
    `## Aiah ship observer\n\n**Decision:** \`${result.decision}\`\n\n${esc(result.summary)}\n\nPR: #${result.pull.number} ${esc(result.pull.title)}\n\nHead: \`${result.head}\`\n\nTrusted CI: ${esc(result.ci.detail)}\n\nHuman review evidence: \`${result.approval}\` (advisory)\n\nVerified findings: ${result.findings}\n${result.evidence.map(item => `- ${esc(item)}`).join('\n')}\n\nCoverage gaps: ${result.gaps.length ? result.gaps.map(gap => `- ${esc(gap)}`).join('\n') : 'None'}\n`,
  )
}

export async function main(env = process.env): Promise<void> {
  const result = await observeShip(env.SHIP_PR ?? '', env.SHIP_HEAD ?? '')
  writeShipSummary(result, env.GITHUB_STEP_SUMMARY)
  console.log(JSON.stringify(result))
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
