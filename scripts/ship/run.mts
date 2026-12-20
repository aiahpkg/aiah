import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Dispatch the ship observer workflow for a pull request at its current head SHA.',
  help: 'Usage: node scripts/ship/run.mts <pr-number> [expected-decision]',
  category: 'ship',
  tags: ['ship', 'run', 'dispatch', 'observe'],
  mutates: false,
}

const prNumber = /^[1-9]\d*$/
const commitSha = /^[0-9a-f]{40}$/

export function observerDispatch(
  pr: string,
  currentHead: string,
  requestedHead: string | undefined,
  repo: string,
  branch: string,
) {
  assert(
    prNumber.test(pr) && commitSha.test(currentHead),
    'Expected a PR number and a full GitHub head SHA',
  )
  assert(
    !requestedHead || requestedHead === currentHead,
    'PR head changed; the observer was not dispatched',
  )
  assert(
    /^[\w.-]+\/[\w.-]+$/.test(repo) && branch,
    'Expected a GitHub repository and default branch',
  )
  return [
    'workflow',
    'run',
    'ship-observe.yml',
    '--repo',
    repo,
    '--ref',
    branch,
    '--raw-field',
    `pr=${pr}`,
    '--raw-field',
    `head=${currentHead}`,
  ]
}

export function main(args = process.argv.slice(2), cwd = process.cwd()): void {
  const [pr, expected] = args
  assert(
    args.length <= 2 &&
      pr &&
      prNumber.test(pr) &&
      (!expected || commitSha.test(expected)),
    'Usage: node scripts/ship/run.mts PR_NUMBER [EXPECTED_HEAD_SHA]',
  )
  const read = (command: string[]) =>
    JSON.parse(
      execFileSync('gh', command, {
        cwd,
        encoding: 'utf8',
        timeout: 30_000,
      }),
    )
  const repo = read([
    'repo',
    'view',
    '--json',
    'nameWithOwner,defaultBranchRef',
  ]) as {
    nameWithOwner: string
    defaultBranchRef: { name: string }
  }
  const pull = read([
    'pr',
    'view',
    pr,
    '--repo',
    repo.nameWithOwner,
    '--json',
    'headRefOid',
  ]) as { headRefOid: string }
  execFileSync(
    'gh',
    observerDispatch(
      pr,
      pull.headRefOid,
      expected,
      repo.nameWithOwner,
      repo.defaultBranchRef.name,
    ),
    {
      cwd,
      stdio: 'inherit',
      timeout: 30_000,
    },
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(() => main(), SCRIPT_META)
}
