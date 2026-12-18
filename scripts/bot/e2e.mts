import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export interface BotE2eOptions {
  readonly command?: string | undefined
  readonly autoReview?: boolean | undefined
  readonly base?: string | undefined
  readonly repo?: string | undefined
  readonly workflow?: string | undefined
  readonly timeoutSec?: number | undefined
  readonly dryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface BotE2eReport {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly mode: 'comment' | 'auto-review'
  readonly repo: string
  readonly base: string
  readonly branch: string
  readonly command: string
  readonly prNumber?: number | undefined
  readonly runId?: number | undefined
  readonly replyMatched?: boolean | undefined
  readonly proofBadgePresent?: boolean | undefined
  readonly cleanedUp: boolean
  readonly errors: readonly string[]
}

export interface BotE2eDeps {
  readonly runCmd?: (
    cmd: string,
    args: readonly string[],
    cwd: string,
  ) => string
  readonly sleep?: (ms: number) => Promise<void>
  readonly now?: () => number
}

const PROOF_BADGE_RE =
  /<!--\s*aiah-proof:|(?:0-ULP\s+)?verified\s*·\s*sha256:[0-9a-f]{12}/i

const FAILED_REPLY_RE = /<!--\s*aiah-bot-reply:[^>]*:mode=failed\s*-->/
const INVALID_REPLY_RE = /<!--\s*aiah-bot-reply:[^>]*:mode=invalid\s*-->/
const PROGRESS_ONLY_RE =
  /^\s*(?:<!--\s*aiah-bot-reply:[^>]*-->\s*)?Working on [^\n]+ at `[0-9a-f]{12}`\.\.\./

const WATCH_CMD_TIMEOUT_MS = 20 * 60 * 1000
const SHORT_CMD_TIMEOUT_MS = 180_000

function defaultRunCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
): string {
  const isWatch = cmd === 'gh' && args[0] === 'run' && args[1] === 'watch'
  return execFileSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: isWatch ? WATCH_CMD_TIMEOUT_MS : SHORT_CMD_TIMEOUT_MS,
  }).trim()
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

function readBotConfigFlags(root: string): {
  showProofBadge: boolean
  autoReviewEnabled: boolean
  autoReviewSkipDrafts: boolean
} {
  try {
    const cfg = JSON.parse(
      readFileSync(path.join(root, '.config/aiah-bot.json'), 'utf8'),
    ) as {
      runtime?: { showProofBadge?: boolean }
      autoReview?: { enabled?: boolean; skipDrafts?: boolean }
    }
    return {
      showProofBadge: cfg.runtime?.showProofBadge !== false,
      autoReviewEnabled: cfg.autoReview?.enabled === true,
      autoReviewSkipDrafts: cfg.autoReview?.skipDrafts !== false,
    }
  } catch {
    return {
      showProofBadge: true,
      autoReviewEnabled: true,
      autoReviewSkipDrafts: true,
    }
  }
}

export function resolveGitHubRepo(
  explicitRepo: string | undefined,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  cwd: string,
): string {
  if (explicitRepo) {
    return explicitRepo
  }
  const out = runCmd(
    'gh',
    ['repo', 'view', '--json', 'nameWithOwner', '--jq', '.nameWithOwner'],
    cwd,
  )
  if (!out || !/^[\w.-]+\/[\w.-]+$/.test(out)) {
    throw new Error('Unable to resolve GitHub repository from gh repo view.')
  }
  return out
}

export function assertBotReplyComments(
  comments: ReadonlyArray<{ body: string; user?: { login?: string } }>,
  triggerCommand: string,
  requireProofBadge: boolean,
): { replyMatched: boolean; proofBadgePresent: boolean; errors: string[] } {
  const errors: string[] = []
  const replies = comments.filter(
    c =>
      c.body.trim() !== triggerCommand.trim() &&
      (/aiah/i.test(c.body) || c.user?.login?.includes('[bot]')),
  )
  const completedReplies = replies.filter(
    c =>
      !FAILED_REPLY_RE.test(c.body) &&
      !INVALID_REPLY_RE.test(c.body) &&
      !PROGRESS_ONLY_RE.test(c.body),
  )
  const replyMatched = completedReplies.length > 0
  if (replies.length === 0) {
    errors.push('No bot reply comment was found on the ephemeral PR.')
  } else if (!replyMatched) {
    if (replies.some(c => FAILED_REPLY_RE.test(c.body))) {
      errors.push('Bot reply reported a failed /aiah run.')
    } else if (replies.some(c => INVALID_REPLY_RE.test(c.body))) {
      errors.push('Bot reply rejected the trigger command as invalid.')
    } else {
      errors.push('Bot reply remained stuck on its initial progress comment.')
    }
  }
  const proofBadgePresent = completedReplies.some(c =>
    PROOF_BADGE_RE.test(c.body),
  )
  if (requireProofBadge && !proofBadgePresent) {
    errors.push(
      'Bot reply comment did not include an expected Aiah proof badge.',
    )
  }
  return { replyMatched, proofBadgePresent, errors }
}

function listBotWorkflowRuns(
  repo: string,
  workflow: string,
  eventName: 'issue_comment' | 'pull_request',
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  cwd: string,
): Array<{ databaseId: number; createdAt: string; event?: string }> {
  const raw = runCmd(
    'gh',
    [
      'run',
      'list',
      '--repo',
      repo,
      '--workflow',
      workflow,
      '--event',
      eventName,
      '--limit',
      '10',
      '--json',
      'databaseId,createdAt,status,event',
    ],
    cwd,
  )
  return JSON.parse(raw || '[]') as Array<{
    databaseId: number
    createdAt: string
    event?: string
  }>
}

function snapshotBotRunIds(
  repo: string,
  workflow: string,
  eventName: 'issue_comment' | 'pull_request',
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  cwd: string,
): Set<number> | undefined {
  try {
    const runs = listBotWorkflowRuns(repo, workflow, eventName, runCmd, cwd)
    return new Set(
      runs
        .filter(r => !r.event || r.event === eventName)
        .map(r => r.databaseId)
        .filter((id): id is number => typeof id === 'number'),
    )
  } catch {
    return undefined
  }
}

async function waitForBotWorkflowRun(
  repo: string,
  workflow: string,
  eventName: 'issue_comment' | 'pull_request',
  startedAtIso: string,
  priorRunIds: ReadonlySet<number> | undefined,
  timeoutSec: number,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  sleep: (ms: number) => Promise<void>,
  now: () => number,
  cwd: string,
): Promise<number> {
  const deadline = now() + timeoutSec * 1000
  while (now() < deadline) {
    const runs = listBotWorkflowRuns(repo, workflow, eventName, runCmd, cwd)
    const matched = runs.find(
      r =>
        (!r.event || r.event === eventName) &&
        (priorRunIds
          ? !priorRunIds.has(r.databaseId)
          : r.createdAt >= startedAtIso),
    )
    if (matched) {
      return matched.databaseId
    }
    await sleep(3000)
  }
  throw new Error(
    `Timed out waiting for ${workflow} ${eventName} run triggered after ${startedAtIso}.`,
  )
}

function createEphemeralPr(
  params: {
    repo: string
    base: string
    branch: string
    stamp: string
    command: string
    draft: boolean
    root: string
  },
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  onBranchCreated: () => void,
): number {
  const { repo, base, branch, stamp, command, draft, root } = params
  const baseSha = runCmd(
    'gh',
    ['api', `repos/${repo}/git/ref/heads/${base}`, '--jq', '.object.sha'],
    root,
  )
  const baseCommitTree = runCmd(
    'gh',
    ['api', `repos/${repo}/git/commits/${baseSha}`, '--jq', '.tree.sha'],
    root,
  )
  const emptyCommitSha = runCmd(
    'gh',
    [
      'api',
      `repos/${repo}/git/commits`,
      '--method',
      'POST',
      '-f',
      `message=chore(bot-e2e): ephemeral PR probe ${stamp}`,
      '-f',
      `tree=${baseCommitTree}`,
      '-f',
      `parents[]=${baseSha}`,
      '--jq',
      '.sha',
    ],
    root,
  )
  runCmd(
    'gh',
    [
      'api',
      `repos/${repo}/git/refs`,
      '--method',
      'POST',
      '-f',
      `ref=refs/heads/${branch}`,
      '-f',
      `sha=${emptyCommitSha}`,
    ],
    root,
  )
  onBranchCreated()
  const prCreateArgs = [
    'pr',
    'create',
    '--repo',
    repo,
    ...(draft ? ['--draft'] : []),
    '--base',
    base,
    '--head',
    branch,
    '--title',
    `[bot-e2e] ${command} (${stamp})`,
    '--body',
    'Automated ephemeral E2E probe created by `pnpm run bot:e2e`. Will close automatically.',
  ]
  const prOut = runCmd('gh', prCreateArgs, root)
  const numMatch = /\/pull\/(\d+)/.exec(prOut)
  if (!numMatch) {
    throw new Error(`Could not parse PR number from gh output: ${prOut}`)
  }
  return Number.parseInt(numMatch[1]!, 10)
}

function cleanupEphemeralPr(
  params: {
    repo: string
    branch: string
    prNumber: number | undefined
    branchCreated: boolean
    root: string
  },
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  errors: string[],
): boolean {
  let closeOk = true
  if (params.prNumber !== undefined) {
    try {
      runCmd(
        'gh',
        [
          'pr',
          'close',
          String(params.prNumber),
          '--repo',
          params.repo,
          '--comment',
          'Closing ephemeral bot-e2e PR.',
        ],
        params.root,
      )
    } catch (cleanupErr) {
      closeOk = false
      errors.push(
        `Cleanup failed closing PR #${params.prNumber}: ${cleanupErr instanceof Error ? cleanupErr.message : String(cleanupErr)}`,
      )
    }
  }
  if (params.branchCreated) {
    try {
      runCmd(
        'gh',
        [
          'api',
          `repos/${params.repo}/git/refs/heads/${params.branch}`,
          '--method',
          'DELETE',
        ],
        params.root,
      )
    } catch (cleanupErr) {
      closeOk = false
      errors.push(
        `Cleanup failed deleting branch ${params.branch}: ${cleanupErr instanceof Error ? cleanupErr.message : String(cleanupErr)}`,
      )
    }
  }
  return closeOk
}

function resolveBotE2eConfig(
  options: BotE2eOptions,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  now: () => number,
) {
  const root = options.root ?? REPO_ROOT
  const autoReview = Boolean(options.autoReview)
  const mode: 'comment' | 'auto-review' = autoReview ? 'auto-review' : 'comment'
  const command = autoReview
    ? '(auto-review)'
    : (options.command ?? '/aiah run check:codify')
  const base = options.base ?? 'main'
  const workflow = options.workflow ?? 'aiah-bot.yml'
  const timeoutSec = options.timeoutSec ?? 600
  const dryRun = Boolean(options.dryRun)
  const stamp = new Date(now()).toISOString().replaceAll(/[:.]/g, '-')
  const branch = `aiah-bot-e2e/${stamp}`
  const repo = dryRun
    ? (options.repo ?? 'aiahpkg/aiah')
    : resolveGitHubRepo(options.repo, runCmd, root)
  return {
    root,
    autoReview,
    mode,
    command,
    base,
    workflow,
    timeoutSec,
    dryRun,
    stamp,
    branch,
    repo,
  }
}

async function executeLiveBotE2e(params: {
  readonly cfg: ReturnType<typeof resolveBotE2eConfig>
  readonly botConfig: ReturnType<typeof readBotConfigFlags>
  readonly runCmd: (cmd: string, args: readonly string[], cwd: string) => string
  readonly sleep: (ms: number) => Promise<void>
  readonly now: () => number
  readonly onPrNumber: (n: number) => void
  readonly onBranchCreated: () => void
}): Promise<{
  runId: number
  replyMatched: boolean
  proofBadgePresent: boolean
  errors: string[]
}> {
  const { cfg, botConfig, runCmd, sleep, now, onPrNumber, onBranchCreated } =
    params
  const {
    root,
    autoReview,
    command,
    base,
    workflow,
    timeoutSec,
    stamp,
    branch,
    repo,
  } = cfg
  if (autoReview && !botConfig.autoReviewEnabled) {
    throw new Error(
      'Automatic PR review is disabled in .config/aiah-bot.json (set autoReview.enabled=true).',
    )
  }
  const eventName: 'issue_comment' | 'pull_request' = autoReview
    ? 'pull_request'
    : 'issue_comment'
  let priorRunIds = autoReview
    ? snapshotBotRunIds(repo, workflow, eventName, runCmd, root)
    : undefined
  let triggerIso = new Date(now() - 2000).toISOString()
  const prNumber = createEphemeralPr(
    {
      repo,
      base,
      branch,
      stamp,
      command,
      draft: !autoReview || !botConfig.autoReviewSkipDrafts,
      root,
    },
    runCmd,
    onBranchCreated,
  )
  onPrNumber(prNumber)
  if (!autoReview) {
    priorRunIds = snapshotBotRunIds(repo, workflow, eventName, runCmd, root)
    triggerIso = new Date(now() - 2000).toISOString()
    runCmd(
      'gh',
      ['pr', 'comment', String(prNumber), '--repo', repo, '--body', command],
      root,
    )
  }
  const runId = await waitForBotWorkflowRun(
    repo,
    workflow,
    eventName,
    triggerIso,
    priorRunIds,
    timeoutSec,
    runCmd,
    sleep,
    now,
    root,
  )
  runCmd(
    'gh',
    ['run', 'watch', String(runId), '--repo', repo, '--exit-status'],
    root,
  )
  const commentsRaw = runCmd(
    'gh',
    ['api', `repos/${repo}/issues/${prNumber}/comments`],
    root,
  )
  const comments = JSON.parse(commentsRaw || '[]') as Array<{
    body: string
    user?: { login?: string }
  }>
  const assertion = assertBotReplyComments(
    comments,
    command,
    botConfig.showProofBadge,
  )
  return {
    runId,
    replyMatched: assertion.replyMatched,
    proofBadgePresent: assertion.proofBadgePresent,
    errors: assertion.errors,
  }
}

export async function runBotE2e(
  options: BotE2eOptions = {},
  deps: BotE2eDeps = {},
): Promise<BotE2eReport> {
  const runCmd = deps.runCmd ?? defaultRunCmd
  const sleep = deps.sleep ?? defaultSleep
  const now = deps.now ?? Date.now
  const cfg = resolveBotE2eConfig(options, runCmd, now)
  const { root, autoReview, mode, command, base, dryRun, branch, repo } = cfg
  const botConfig = readBotConfigFlags(root)

  if (dryRun) {
    return {
      ok: !autoReview || botConfig.autoReviewEnabled,
      dryRun: true,
      mode,
      repo,
      base,
      branch,
      command,
      cleanedUp: true,
      errors:
        autoReview && !botConfig.autoReviewEnabled
          ? ['Automatic PR review is disabled in .config/aiah-bot.json.']
          : [],
    }
  }

  const errors: string[] = []
  let prNumber: number | undefined
  let runId: number | undefined
  let replyMatched = false
  let proofBadgePresent = false
  let branchCreated = false
  let cleanedUp = false

  try {
    const res = await executeLiveBotE2e({
      cfg,
      botConfig,
      runCmd,
      sleep,
      now,
      onPrNumber: n => {
        prNumber = n
      },
      onBranchCreated: () => {
        branchCreated = true
      },
    })
    runId = res.runId
    replyMatched = res.replyMatched
    proofBadgePresent = res.proofBadgePresent
    errors.push(...res.errors)
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
  } finally {
    cleanedUp = cleanupEphemeralPr(
      { repo, branch, prNumber, branchCreated, root },
      runCmd,
      errors,
    )
  }

  return {
    ok: errors.length === 0,
    dryRun: false,
    mode,
    repo,
    base,
    branch,
    command,
    ...(prNumber !== undefined ? { prNumber } : {}),
    ...(runId !== undefined ? { runId } : {}),
    replyMatched,
    proofBadgePresent,
    cleanedUp,
    errors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Run a deterministic PR E2E test for /aiah bot (interactive comment or --auto-review), watch the run, assert reply + proof badge, and clean up in finally.',
  help: [
    'Usage: pnpm run bot:e2e [--command "<cmd>"] [--auto-review] [--dry-run] [--json]',
    '',
    'Options:',
    '  --command <cmd>    Trigger comment body (default: "/aiah run check:codify")',
    '  --auto-review      Open an ephemeral PR without commenting to verify automatic PR review',
    '  --dry-run          Print planned branch/command without calling GitHub',
    '  --json             Emit machine-readable JSON report',
  ].join('\n'),
  category: 'bot',
  tags: ['bot', 'e2e', 'github', 'pr', 'proof', 'aiah-bot', 'auto-review'],
  examples: [
    'pnpm run bot:e2e --dry-run --json',
    'pnpm run bot:e2e --auto-review --dry-run --json',
    'pnpm run bot:e2e --command "/aiah run check:codify"',
  ],
  npmScript: 'bot:e2e',
  json: 'native',
  mutates: true,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      command: { type: 'string' },
      'auto-review': { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  const report = await runBotE2e({
    command: values.command,
    autoReview: values['auto-review'],
    dryRun: values['dry-run'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  process.stdout.write(
    `bot:e2e ${report.ok ? 'passed' : 'failed'} (mode=${report.mode}, repo=${report.repo}, branch=${report.branch}, dryRun=${report.dryRun}, cleanedUp=${report.cleanedUp})\n`,
  )
  if (report.prNumber !== undefined) {
    process.stdout.write(
      `  PR #${report.prNumber}, run ${report.runId ?? '<none>'}, reply=${report.replyMatched}, proofBadge=${report.proofBadgePresent}\n`,
    )
  }
  for (const err of report.errors) {
    process.stderr.write(`  - ${err}\n`)
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
