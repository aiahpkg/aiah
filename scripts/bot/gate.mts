/**
 * @file Gate & triage entrypoint for `.github/workflows/aiah-bot.yml`.
 *   Validates triggers, command grammar, live human write/maintain/admin
 *   access, fresh PR source & fork blocking, SHA pinning, and rolling 1-hour
 *   per-thread rate limits, then posts the single progress comment.
 */

import { randomBytes } from 'node:crypto'
import { appendFileSync, readFileSync } from 'node:fs'
import { isMainModule } from '../../src/is-main-module.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { runMain } from '../_shared/cli.mts'
import type { AiahBotConfig } from './config.mts'
import { loadBotConfig } from './config.mts'
import type {
  BotReplyMode,
  BotThreadKind,
  GitHubClient,
  NormalizedBotEvent,
} from './github.mts'
import {
  formatReplyMarker,
  GitHubClient as GitHubRestClient,
  isBotReplyBody,
  normalizeGitHubEvent,
  resolveBotGitHubToken,
} from './github.mts'
import type { ParsedBotCommand, ValidatedCheckSpec } from './grammar.mts'
import { parseBotCommandMatch } from './grammar.mts'

export type GateChecksMode = 'none' | 'named' | 'auto'

export interface GateRequestPayload {
  readonly mode: 'interactive' | 'auto-review'
  readonly command: ParsedBotCommand
  readonly isPullRequest: boolean
  readonly number: number
  readonly title: string
  readonly actorLogin: string
  readonly threadKind: BotThreadKind
  readonly replyCommentId: number
  readonly baseSha: string
  readonly headSha: string
  readonly sourceContext?: string | undefined
  readonly skippedChecksReason?: string | undefined
  readonly inlineContext?: NormalizedBotEvent['inlineContext']
}

export type GateDecision =
  | {
      readonly shouldRun: false
      readonly reason: string
      readonly replyCommentId?: number | undefined
    }
  | {
      readonly shouldRun: true
      readonly reason: string
      readonly checksMode: GateChecksMode
      readonly checks: readonly ValidatedCheckSpec[]
      readonly request: GateRequestPayload
    }

export interface GateOptions {
  readonly eventName: string
  readonly payload: unknown
  readonly config: AiahBotConfig
  readonly github: GitHubClient
  readonly runId: string
  readonly runUrl: string
  readonly nowMs?: number | undefined
}

function buildProgressBody(
  runId: string,
  headSha: string,
  runUrl: string,
  summary: string,
  mode: BotReplyMode = 'interactive',
): string {
  const marker = formatReplyMarker(runId, headSha, mode)
  const shortSha = headSha.slice(0, 12)
  const link = runUrl ? ` ([workflow run](${runUrl}))` : ''
  return [marker, `Working on ${summary} at \`${shortSha}\`...${link}`].join(
    '\n',
  )
}

function buildInvalidCommandBody(
  runId: string,
  headSha: string,
  runUrl: string,
  reason: string,
  help: string,
): string {
  const marker = formatReplyMarker(runId, headSha, 'invalid')
  const link = runUrl ? `\n\n[Workflow run](${runUrl})` : ''
  return (
    [
      marker,
      `**Could not run that \`/aiah\` command:** ${reason}`,
      '',
      help,
    ].join('\n') + link
  )
}

function describeCommand(
  mode: 'interactive' | 'auto-review',
  command: ParsedBotCommand,
): string {
  if (mode === 'auto-review') {
    return 'automatic pull request review'
  }
  switch (command.kind) {
    case 'run':
      return `\`/aiah run ${command.check.name}\``
    case 'run-auto':
      return '`/aiah run auto`'
    case 'task':
      return `\`/aiah ${command.task}\``
    case 'review':
      return '`/aiah review`'
    default:
      return 'your `/aiah` request'
  }
}

async function resolvePinnedShas(
  event: NormalizedBotEvent,
  config: AiahBotConfig,
  github: GitHubClient,
): Promise<
  | { ok: true; baseSha: string; headSha: string; title: string }
  | { ok: false; reason: string }
> {
  if (!event.isPullRequest) {
    const sha = await github.fetchDefaultBranchSha(event.defaultBranch)
    return { ok: true, baseSha: sha, headSha: sha, title: event.title }
  }
  const pr = await github.fetchVerifiedPullRequest(event.number)
  if (config.access.blockForkPRs && pr.isFork) {
    return {
      ok: false,
      reason: `Blocked fork pull request #${event.number} (head repository does not match ${github.repository}).`,
    }
  }
  if (event.isAutoReview && config.autoReview.skipDrafts && pr.draft) {
    return {
      ok: false,
      reason: `Skipped automatic review for draft pull request #${event.number}.`,
    }
  }
  return {
    ok: true,
    baseSha: pr.baseSha,
    headSha: pr.headSha,
    title: pr.title || event.title,
  }
}

function resolveCommandForEvent(
  event: NormalizedBotEvent,
  config: AiahBotConfig,
):
  | {
      ok: true
      mode: 'interactive' | 'auto-review'
      command: ParsedBotCommand
      sourceContext: string
    }
  | { ok: false; reason: string } {
  if (event.isAutoReview) {
    if (!config.autoReview.enabled) {
      return { ok: false, reason: 'Automatic PR review is disabled in config.' }
    }
    if (config.autoReview.skipDrafts && event.isDraft) {
      return { ok: false, reason: 'Skipped draft PR for automatic review.' }
    }
    return {
      ok: true,
      mode: 'auto-review',
      command: {
        kind: 'review',
        prompt:
          'Review this pull request for bugs, regressions, edge cases, and Markdown (.md) spelling or proofreading fixes.',
        rawRequest: 'review',
        truncated: false,
        agentPrefixed: false,
      },
      sourceContext: event.body.trim().slice(0, config.budgets.maxRequestChars),
    }
  }
  if (!config.interactive.enabled) {
    return { ok: false, reason: 'Interactive /aiah replies are disabled.' }
  }
  if (
    !config.interactive.events.includes(
      event.eventName as AiahBotConfig['interactive']['events'][number],
    )
  ) {
    return {
      ok: false,
      reason: `Event "${event.eventName}" is not enabled in interactive.events.`,
    }
  }
  if (isBotReplyBody(event.body)) {
    return { ok: false, reason: 'Ignored comment authored by aiah-bot.' }
  }
  const matched = parseBotCommandMatch(event.body, config)
  if (matched === undefined) {
    return { ok: false, reason: 'No actionable /aiah command found.' }
  }
  return {
    ok: true,
    mode: 'interactive',
    command: matched.command,
    sourceContext: matched.precedingContext,
  }
}

function resolveChecksPlan(
  event: NormalizedBotEvent,
  command: ParsedBotCommand,
): {
  checksMode: GateChecksMode
  checks: readonly ValidatedCheckSpec[]
  skippedChecksReason?: string | undefined
} {
  if (command.kind === 'run') {
    if (!event.isPullRequest) {
      return {
        checksMode: 'none',
        checks: [],
        skippedChecksReason:
          'Skipped PR checks because this request was posted on an issue rather than a pull request.',
      }
    }
    return { checksMode: 'named', checks: [command.check] }
  }
  if (command.kind === 'run-auto') {
    if (!event.isPullRequest) {
      return {
        checksMode: 'none',
        checks: [],
        skippedChecksReason:
          'Skipped PR checks because `/aiah run auto` only runs checks on pull requests.',
      }
    }
    return { checksMode: 'auto', checks: [] }
  }
  return { checksMode: 'none', checks: [] }
}

export async function evaluateGate(
  options: GateOptions,
): Promise<GateDecision> {
  const { eventName, payload, config, github, runId, runUrl } = options
  const event = normalizeGitHubEvent(eventName, payload)
  if (event === undefined) {
    return {
      shouldRun: false,
      reason: `Event "${eventName}" is not handled by aiah-bot.`,
    }
  }

  const resolved = resolveCommandForEvent(event, config)
  if (!resolved.ok) {
    return { shouldRun: false, reason: resolved.reason }
  }

  const access = await github.checkActorPermission(
    event.actorLogin,
    event.actorType,
    config,
  )
  if (!access.allowed) {
    return { shouldRun: false, reason: access.reason }
  }

  const shas = await resolvePinnedShas(event, config, github)
  if (!shas.ok) {
    return { shouldRun: false, reason: shas.reason }
  }

  const target = {
    threadKind: event.threadKind,
    number: event.number,
    ...(event.replyToCommentId !== undefined
      ? { replyToCommentId: event.replyToCommentId }
      : {}),
  }
  let existingAutoReviewCommentId: number | undefined
  if (resolved.mode === 'auto-review') {
    const existing = await github.findAutoReviewComment(target, shas.headSha)
    if (existing.alreadyReviewedSha) {
      return {
        shouldRun: false,
        reason: `Skipped automatic review: commit ${shas.headSha.slice(0, 12)} was already reviewed.`,
      }
    }
    existingAutoReviewCommentId = existing.existingCommentId
  }

  const rateLimit = await github.checkThreadRateLimit(
    target,
    config,
    options.nowMs,
  )
  if (!rateLimit.allowed) {
    return {
      shouldRun: false,
      reason: `Thread rate limit reached (${rateLimit.recentCount}/${rateLimit.limit} replies in the last ${rateLimit.windowMinutes} minutes).`,
    }
  }

  if (resolved.command.kind === 'invalid') {
    const posted = await github.postProgressComment(
      target,
      buildInvalidCommandBody(
        runId,
        shas.headSha,
        runUrl,
        resolved.command.reason,
        resolved.command.help,
      ),
    )
    return {
      shouldRun: false,
      reason: `Invalid command: ${resolved.command.reason}`,
      replyCommentId: posted.id,
    }
  }

  const progress = await github.upsertProgressComment(
    target,
    buildProgressBody(
      runId,
      shas.headSha,
      runUrl,
      describeCommand(resolved.mode, resolved.command),
      resolved.mode,
    ),
    existingAutoReviewCommentId,
  )

  const plan = resolveChecksPlan(event, resolved.command)
  return {
    shouldRun: true,
    reason: access.reason,
    checksMode: plan.checksMode,
    checks: plan.checks,
    request: {
      mode: resolved.mode,
      command: resolved.command,
      isPullRequest: event.isPullRequest,
      number: event.number,
      title: shas.title,
      actorLogin: event.actorLogin,
      threadKind: event.threadKind,
      replyCommentId: progress.id,
      baseSha: shas.baseSha,
      headSha: shas.headSha,
      ...(resolved.sourceContext
        ? { sourceContext: resolved.sourceContext }
        : {}),
      ...(plan.skippedChecksReason !== undefined
        ? { skippedChecksReason: plan.skippedChecksReason }
        : {}),
      ...(event.inlineContext !== undefined
        ? { inlineContext: event.inlineContext }
        : {}),
    },
  }
}

export function writeGitHubOutput(
  outputPath: string,
  entries: Record<string, string>,
): void {
  const delimiter = `AIAH_EOF_${randomBytes(8).toString('hex')}`
  const lines: string[] = []
  for (const [key, value] of Object.entries(entries)) {
    if (value.includes('\n') || value.includes('\r')) {
      lines.push(`${key}<<${delimiter}\n${value}\n${delimiter}`)
    } else {
      lines.push(`${key}=${value}`)
    }
  }
  appendFileSync(outputPath, lines.join('\n') + '\n', 'utf8')
}

const SCRIPT_META: ScriptMeta = {
  describe:
    'Evaluate /aiah trigger grammar, live permissions, fork guard, SHA pinning, and per-thread rate limits.',
  help: `Usage: node scripts/bot/gate.mts [--config <path>]

Reads GitHub Actions environment variables (GITHUB_EVENT_NAME, GITHUB_EVENT_PATH,
GITHUB_REPOSITORY, AIAH_BOT_TOKEN/GH_TOKEN/GITHUB_TOKEN, GITHUB_RUN_ID,
GITHUB_SERVER_URL, GITHUB_API_URL, GITHUB_OUTPUT), posts the single progress
comment, and writes step outputs.`,
  mutates: false,
}

function readFlag(argv: readonly string[], name: string): string {
  const idx = argv.indexOf(name)
  return idx !== -1 && argv[idx + 1] !== undefined ? argv[idx + 1]! : ''
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2)
  const eventName = process.env['GITHUB_EVENT_NAME'] ?? ''
  const eventPath = process.env['GITHUB_EVENT_PATH'] ?? ''
  const repository = process.env['GITHUB_REPOSITORY'] ?? ''
  const token = resolveBotGitHubToken(process.env)
  const runId = process.env['GITHUB_RUN_ID'] ?? 'local'
  const serverUrl = process.env['GITHUB_SERVER_URL'] ?? 'https://github.com'
  const apiBaseUrl = process.env['GITHUB_API_URL'] || undefined
  const runUrl = `${serverUrl}/${repository}/actions/runs/${runId}`
  const outputPath = process.env['GITHUB_OUTPUT'] ?? ''

  if (!eventPath) {
    throw new Error('GITHUB_EVENT_PATH is required')
  }
  const config = loadBotConfig(
    process.cwd(),
    readFlag(argv, '--config') || undefined,
  )
  const payload = JSON.parse(readFileSync(eventPath, 'utf8')) as unknown
  const github = new GitHubRestClient({ repository, token, apiBaseUrl })
  const decision = await evaluateGate({
    eventName,
    payload,
    config,
    github,
    runId,
    runUrl,
  })
  console.log(`[aiah-bot] gate: ${decision.reason}`)

  if (outputPath) {
    if (!decision.shouldRun) {
      writeGitHubOutput(outputPath, {
        should_run: 'false',
        checks_mode: 'none',
        checks_json: '[]',
        runtime: config.runtime.default,
        model_family: config.runtime.modelFamily,
        context_tokens: String(config.runtime.contextTokens),
        batch_concurrency: String(config.runtime.batchConcurrency),
        check_timeout_minutes: String(config.checks.timeoutMinutes),
      })
    } else {
      writeGitHubOutput(outputPath, {
        should_run: 'true',
        mode: decision.request.mode,
        command_kind: decision.request.command.kind,
        checks_mode: decision.checksMode,
        checks_json: JSON.stringify(decision.checks),
        is_pr: String(decision.request.isPullRequest),
        number: String(decision.request.number),
        thread_kind: decision.request.threadKind,
        reply_comment_id: String(decision.request.replyCommentId),
        base_sha: decision.request.baseSha,
        head_sha: decision.request.headSha,
        question:
          decision.request.command.kind === 'run-auto'
            ? decision.request.command.question
            : decision.request.command.rawRequest,
        request_json: JSON.stringify(decision.request),
        runtime: config.runtime.default,
        model_family: config.runtime.modelFamily,
        context_tokens: String(config.runtime.contextTokens),
        batch_concurrency: String(config.runtime.batchConcurrency),
        check_timeout_minutes: String(config.checks.timeoutMinutes),
      })
    }
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(main, SCRIPT_META)
}
