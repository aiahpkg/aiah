/**
 * @file Bounded GitHub REST API client, event normalization, live actor
 *   permission verification, fresh PR lookup & fork blocking, rolling-window
 *   per-thread rate limiting, and single progress→final comment lifecycle.
 */

import { readJsonResponse, readTextResponse } from '../../src/json/response.mts'
import type { AiahBotConfig, BotPermission } from './config.mts'

export const REPLY_MARKER_PREFIX = '<!-- aiah-bot-reply:'
const SHA_RE = /^[a-f0-9]{40}$/
const REPO_RE = /^[a-z\d-]+\/(?!\.{1,2}$)[\w.-]+$/i
const MAX_GITHUB_JSON_BYTES = 8 * 1024 * 1024
const MAX_GITHUB_LOG_BYTES = 2 * 1024 * 1024
const MAX_INLINE_DIFF_HUNK_CHARS = 4000
const MAX_TITLE_CHARS = 512
const DEFAULT_API_TIMEOUT_MS = 20_000

export type BotThreadKind = 'issue-comment' | 'review-comment'
export type BotReplyMode =
  | 'interactive'
  | 'auto-review'
  | 'ci-failure'
  | 'invalid'
  | 'failed'

export interface WorkflowRunContext {
  readonly runId: number
  readonly workflowName: string
  readonly conclusion: string
  readonly headSha: string
  readonly htmlUrl?: string | undefined
  readonly headRepository?: string | undefined
  readonly pullRequestNumbers?: readonly number[] | undefined
}

export interface NormalizedBotEvent {
  readonly eventName: string
  readonly action: string
  readonly repository: string
  readonly defaultBranch: string
  readonly number: number
  readonly isPullRequest: boolean
  readonly isAutoReview: boolean
  readonly isCiFailure?: boolean | undefined
  readonly isDraft: boolean
  readonly actorLogin: string
  readonly actorType: string
  readonly body: string
  readonly title: string
  readonly threadKind: BotThreadKind
  readonly replyToCommentId?: number | undefined
  readonly workflowRun?: WorkflowRunContext | undefined
  readonly inlineContext?:
    | {
        readonly path: string
        readonly line?: number | undefined
        readonly diffHunk?: string | undefined
      }
    | undefined
}

export interface VerifiedPullRequest {
  readonly number: number
  readonly state: string
  readonly draft: boolean
  readonly title: string
  readonly body: string
  readonly baseSha: string
  readonly headSha: string
  readonly baseRef: string
  readonly headRef: string
  readonly isFork: boolean
  readonly sameRepository: boolean
}

export interface RateLimitCheck {
  readonly allowed: boolean
  readonly recentCount: number
  readonly limit: number
  readonly windowMinutes: number
}

export interface GitHubClientOptions {
  readonly repository: string
  readonly token: string
  readonly fallbackToken?: string | undefined
  readonly apiBaseUrl?: string | undefined
  readonly fetchImpl?: typeof fetch | undefined
  readonly timeoutMs?: number | undefined
}

export interface ReplyCommentTarget {
  readonly threadKind: BotThreadKind
  readonly number: number
  readonly replyToCommentId?: number | undefined
}

export interface PostedReplyComment {
  readonly id: number
  readonly htmlUrl?: string | undefined
  readonly threadKind: BotThreadKind
}

export interface PullRequestReviewCommentInput {
  readonly path: string
  readonly line: number
  readonly side: 'RIGHT'
  readonly start_line?: number | undefined
  readonly start_side?: 'RIGHT' | undefined
  readonly body: string
}

export interface CreatedPullRequestReview {
  readonly id: number
  readonly htmlUrl?: string | undefined
}

export interface CiJobSummary {
  readonly id: number
  readonly name: string
  readonly status: string
  readonly conclusion: string | null
  readonly htmlUrl?: string | undefined
}

export interface CheckRunSummary {
  readonly id: number
  readonly name: string
  readonly status: string
  readonly conclusion: string | null
  readonly htmlUrl?: string | undefined
  readonly detailsUrl?: string | undefined
  readonly appSlug?: string | undefined
  readonly outputTitle?: string | undefined
  readonly outputSummary?: string | undefined
  readonly annotationsCount?: number | undefined
}

export interface CheckRunAnnotation {
  readonly path: string
  readonly startLine: number
  readonly endLine: number
  readonly annotationLevel: string
  readonly message: string
  readonly title?: string | undefined
}

export interface CiCheckRunStatus {
  readonly headSha: string
  readonly failing: readonly CheckRunSummary[]
  readonly pending: readonly CheckRunSummary[]
  readonly passed: readonly CheckRunSummary[]
  readonly skippedBotChecks: number
  readonly annotationsByCheckRunId: Readonly<
    Record<number, readonly CheckRunAnnotation[]>
  >
}

export const FAILING_WORKFLOW_CONCLUSIONS: ReadonlySet<string> = new Set([
  'failure',
  'timed_out',
  'startup_failure',
])

export const FAILING_CHECK_CONCLUSIONS: ReadonlySet<string> = new Set([
  'failure',
  'timed_out',
  'action_required',
  'startup_failure',
])

const PASSING_CHECK_CONCLUSIONS: ReadonlySet<string> = new Set([
  'success',
  'neutral',
  'skipped',
])

const BOT_WORKFLOW_JOB_NAMES: ReadonlySet<string> = new Set([
  'gate and pin commits',
  'plan automatic checks',
  'install dependencies (isolated)',
  'plan optional follow-up check',
  'follow-up check',
  'generate and post reply',
])

export function isBotCheckRun(
  checkRun: Pick<
    CheckRunSummary,
    'name' | 'appSlug' | 'detailsUrl' | 'htmlUrl'
  >,
  currentRunId?: string | undefined,
): boolean {
  const safeRunId =
    currentRunId !== undefined && /^\d+$/.test(currentRunId.trim())
      ? currentRunId.trim()
      : undefined
  if (safeRunId !== undefined) {
    const marker = `/actions/runs/${safeRunId}/`
    if (
      checkRun.detailsUrl?.includes(marker) ||
      checkRun.htmlUrl?.includes(marker)
    ) {
      return true
    }
  }
  if (checkRun.appSlug?.toLowerCase() === 'aiah-bot') {
    return true
  }
  const normalizedName = checkRun.name.trim().toLowerCase()
  return (
    BOT_WORKFLOW_JOB_NAMES.has(normalizedName) ||
    normalizedName.startsWith('aiah bot') ||
    normalizedName.startsWith('aiah-bot')
  )
}

export function formatReplyMarker(
  runId: string,
  headSha: string,
  mode?: BotReplyMode | undefined,
): string {
  const safeRun = runId.replaceAll(/[^A-Za-z0-9_-]/g, '') || 'local'
  const safeSha = SHA_RE.test(headSha) ? headSha : 'none'
  const modeSuffix =
    mode !== undefined && mode !== 'interactive' ? `:mode=${mode}` : ''
  return `${REPLY_MARKER_PREFIX}run=${safeRun}:sha=${safeSha}${modeSuffix} -->`
}

export function isBotReplyBody(body: unknown): boolean {
  return typeof body === 'string' && body.includes(REPLY_MARKER_PREFIX)
}

export function isBotReplyForMode(
  body: unknown,
  mode: Exclude<BotReplyMode, 'interactive'>,
): boolean {
  return (
    typeof body === 'string' &&
    body.includes(REPLY_MARKER_PREFIX) &&
    body.includes(`:mode=${mode} -->`)
  )
}

export function isBotReplyForSha(
  body: unknown,
  headSha: string,
  mode?: BotReplyMode | undefined,
): boolean {
  if (typeof body !== 'string' || !SHA_RE.test(headSha)) {
    return false
  }
  if (!body.includes(REPLY_MARKER_PREFIX)) {
    return false
  }
  if (mode !== undefined && mode !== 'interactive') {
    return body.includes(`:sha=${headSha}:mode=${mode} -->`)
  }
  return (
    body.includes(`:sha=${headSha} -->`) || body.includes(`:sha=${headSha}:`)
  )
}

export function parseLastPageFromLinkHeader(
  linkHeader: string | null | undefined,
): number | undefined {
  if (!linkHeader) {
    return undefined
  }
  const match = /<[^>]*[?&]page=(\d+)[^>]*>;\s*rel="last"/i.exec(linkHeader)
  if (!match) {
    return undefined
  }
  const parsed = Number.parseInt(match[1]!, 10)
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : undefined
}

function asObj(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined
}

function asStr(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

function asNum(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
    ? value
    : undefined
}

function boundDiffHunk(raw: string): string {
  if (raw.length <= MAX_INLINE_DIFF_HUNK_CHARS) {
    return raw
  }
  const prefix = '... [earlier diff hunk omitted]\n'
  const keep = MAX_INLINE_DIFF_HUNK_CHARS - prefix.length
  return prefix + raw.slice(-keep)
}

function boundTitle(raw: string): string {
  return raw.length > MAX_TITLE_CHARS ? raw.slice(0, MAX_TITLE_CHARS) : raw
}

function normalizeIssueComment(
  payload: Record<string, unknown>,
  base: {
    action: string
    repository: string
    defaultBranch: string
    actorLogin: string
    actorType: string
  },
): NormalizedBotEvent | undefined {
  if (base.action !== 'created') {
    return undefined
  }
  const issue = asObj(payload['issue'])
  const comment = asObj(payload['comment'])
  const number = asNum(issue?.['number'])
  if (number === undefined || comment === undefined) {
    return undefined
  }
  return {
    eventName: 'issue_comment',
    ...base,
    number,
    isPullRequest: asObj(issue?.['pull_request']) !== undefined,
    isAutoReview: false,
    isDraft: issue?.['draft'] === true,
    body: asStr(comment['body']),
    title: boundTitle(asStr(issue?.['title'])),
    threadKind: 'issue-comment',
  }
}

function normalizePullRequestReview(
  payload: Record<string, unknown>,
  base: {
    action: string
    repository: string
    defaultBranch: string
    actorLogin: string
    actorType: string
  },
): NormalizedBotEvent | undefined {
  if (base.action !== 'submitted') {
    return undefined
  }
  const pr = asObj(payload['pull_request'])
  const review = asObj(payload['review'])
  const number = asNum(pr?.['number'])
  if (number === undefined || review === undefined) {
    return undefined
  }
  return {
    eventName: 'pull_request_review',
    ...base,
    number,
    isPullRequest: true,
    isAutoReview: false,
    isDraft: pr?.['draft'] === true,
    body: asStr(review['body']),
    title: boundTitle(asStr(pr?.['title'])),
    threadKind: 'issue-comment',
  }
}

function normalizeReviewComment(
  payload: Record<string, unknown>,
  base: {
    action: string
    repository: string
    defaultBranch: string
    actorLogin: string
    actorType: string
  },
): NormalizedBotEvent | undefined {
  if (base.action !== 'created') {
    return undefined
  }
  const pr = asObj(payload['pull_request'])
  const comment = asObj(payload['comment'])
  const number = asNum(pr?.['number'])
  const commentId = asNum(comment?.['id'])
  if (
    number === undefined ||
    comment === undefined ||
    commentId === undefined
  ) {
    return undefined
  }
  const replyToCommentId = asNum(comment['in_reply_to_id']) ?? commentId
  const filePath = asStr(comment['path'])
  const line = asNum(comment['line']) ?? asNum(comment['original_line'])
  const rawDiffHunk = asStr(comment['diff_hunk'])
  const diffHunk = rawDiffHunk ? boundDiffHunk(rawDiffHunk) : ''
  return {
    eventName: 'pull_request_review_comment',
    ...base,
    number,
    isPullRequest: true,
    isAutoReview: false,
    isDraft: pr?.['draft'] === true,
    body: asStr(comment['body']),
    title: boundTitle(asStr(pr?.['title'])),
    threadKind: 'review-comment',
    replyToCommentId,
    ...(filePath
      ? {
          inlineContext: {
            path: filePath,
            ...(line !== undefined ? { line } : {}),
            ...(diffHunk ? { diffHunk } : {}),
          },
        }
      : {}),
  }
}

function normalizeIssueOpened(
  payload: Record<string, unknown>,
  base: {
    action: string
    repository: string
    defaultBranch: string
    actorLogin: string
    actorType: string
  },
): NormalizedBotEvent | undefined {
  if (base.action !== 'opened') {
    return undefined
  }
  const issue = asObj(payload['issue'])
  const number = asNum(issue?.['number'])
  if (number === undefined) {
    return undefined
  }
  return {
    eventName: 'issues',
    ...base,
    number,
    isPullRequest: false,
    isAutoReview: false,
    isDraft: false,
    body: asStr(issue?.['body']),
    title: boundTitle(asStr(issue?.['title'])),
    threadKind: 'issue-comment',
  }
}

function normalizePullRequestAutoReview(
  payload: Record<string, unknown>,
  base: {
    action: string
    repository: string
    defaultBranch: string
    actorLogin: string
    actorType: string
  },
): NormalizedBotEvent | undefined {
  if (!['opened', 'synchronize', 'ready_for_review'].includes(base.action)) {
    return undefined
  }
  const pr = asObj(payload['pull_request'])
  const number = asNum(pr?.['number'])
  if (number === undefined) {
    return undefined
  }
  return {
    eventName: 'pull_request',
    ...base,
    number,
    isPullRequest: true,
    isAutoReview: true,
    isDraft: pr?.['draft'] === true,
    body: asStr(pr?.['body']),
    title: boundTitle(asStr(pr?.['title'])),
    threadKind: 'issue-comment',
  }
}

function extractWorkflowRunPrNumbers(run: Record<string, unknown>): number[] {
  const rawPrs = Array.isArray(run['pull_requests']) ? run['pull_requests'] : []
  const seen = new Set<number>()
  const numbers: number[] = []
  for (const item of rawPrs) {
    const num = asNum(asObj(item)?.['number'])
    if (num !== undefined && !seen.has(num)) {
      seen.add(num)
      numbers.push(num)
      if (numbers.length >= 5) {
        break
      }
    }
  }
  return numbers
}

function isPullRequestWorkflowRun(
  run: Record<string, unknown>,
  prNumbers: readonly number[],
): boolean {
  if (prNumbers.length > 0) {
    return true
  }
  const triggerEvent = asStr(run['event'])
  return (
    triggerEvent === 'pull_request' || triggerEvent === 'pull_request_target'
  )
}

function normalizeWorkflowRun(
  payload: Record<string, unknown>,
  base: {
    action: string
    repository: string
    defaultBranch: string
    actorLogin: string
    actorType: string
  },
): NormalizedBotEvent | undefined {
  if (base.action !== 'completed') {
    return undefined
  }
  const run = asObj(payload['workflow_run'])
  if (run === undefined) {
    return undefined
  }
  const conclusion = asStr(run['conclusion'])
  const headSha = asStr(run['head_sha'])
  const workflowName = asStr(run['name']).trim()
  const runId = asNum(run['id'])
  if (
    !FAILING_WORKFLOW_CONCLUSIONS.has(conclusion) ||
    !SHA_RE.test(headSha) ||
    !workflowName ||
    runId === undefined
  ) {
    return undefined
  }
  const prNumbers = extractWorkflowRunPrNumbers(run)
  if (!isPullRequestWorkflowRun(run, prNumbers)) {
    return undefined
  }
  const htmlUrl = asStr(run['html_url']) || undefined
  const headRepository =
    asStr(asObj(run['head_repository'])?.['full_name']) || undefined
  return {
    eventName: 'workflow_run',
    ...base,
    number: prNumbers[0] ?? 0,
    isPullRequest: true,
    isAutoReview: false,
    isCiFailure: true,
    isDraft: false,
    body: '',
    title: '',
    threadKind: 'issue-comment',
    workflowRun: {
      runId,
      workflowName,
      conclusion,
      headSha,
      ...(htmlUrl !== undefined ? { htmlUrl } : {}),
      ...(headRepository !== undefined ? { headRepository } : {}),
      ...(prNumbers.length > 0 ? { pullRequestNumbers: prNumbers } : {}),
    },
  }
}

export function normalizeGitHubEvent(
  eventName: string,
  rawPayload: unknown,
): NormalizedBotEvent | undefined {
  const payload = asObj(rawPayload)
  if (payload === undefined) {
    return undefined
  }
  const repoObj = asObj(payload['repository'])
  const sender = asObj(payload['sender'])
  const repository = asStr(repoObj?.['full_name'])
  const defaultBranch = asStr(repoObj?.['default_branch']) || 'main'
  const actorLogin = asStr(sender?.['login'])
  const actorType = asStr(sender?.['type'])
  const action = asStr(payload['action'])
  if (!REPO_RE.test(repository) || !actorLogin) {
    return undefined
  }
  const base = { action, repository, defaultBranch, actorLogin, actorType }
  switch (eventName) {
    case 'issue_comment':
      return normalizeIssueComment(payload, base)
    case 'pull_request_review':
      return normalizePullRequestReview(payload, base)
    case 'pull_request_review_comment':
      return normalizeReviewComment(payload, base)
    case 'issues':
      return normalizeIssueOpened(payload, base)
    case 'pull_request':
      return normalizePullRequestAutoReview(payload, base)
    case 'workflow_run':
      return normalizeWorkflowRun(payload, base)
    default:
      return undefined
  }
}

function isSameRepository(
  repository: string,
  baseRepo: Record<string, unknown> | undefined,
  headRepo: Record<string, unknown> | undefined,
): boolean {
  const baseRepoId = asNum(baseRepo?.['id'])
  const headRepoId = asNum(headRepo?.['id'])
  const headFullName = asStr(headRepo?.['full_name']).toLowerCase()
  const baseFullName = asStr(baseRepo?.['full_name']).toLowerCase()
  const expected = repository.toLowerCase()
  return (
    baseRepoId !== undefined &&
    headRepoId !== undefined &&
    baseRepoId === headRepoId &&
    headFullName === expected &&
    baseFullName === expected
  )
}

export function isHumanActor(
  actorLogin: string,
  actorType: string,
  blockBots: boolean,
): boolean {
  if (!actorLogin) {
    return false
  }
  if (!blockBots) {
    return true
  }
  return actorType === 'User' && !actorLogin.toLowerCase().endsWith('[bot]')
}

export function resolveBotGitHubToken(
  env: NodeJS.ProcessEnv = process.env,
): string {
  return (
    env['AIAH_BOT_TOKEN']?.trim() ||
    env['GH_TOKEN']?.trim() ||
    env['GITHUB_TOKEN']?.trim() ||
    ''
  )
}

export function resolveFallbackGitHubToken(
  env: NodeJS.ProcessEnv = process.env,
): string | undefined {
  const primary = resolveBotGitHubToken(env)
  const fallback = env['GH_TOKEN']?.trim() || env['GITHUB_TOKEN']?.trim() || ''
  return fallback && fallback !== primary ? fallback : undefined
}

function isReadPermissionError(error: unknown): boolean {
  const msg = (error as Error).message
  return msg.includes('HTTP 403') || msg.includes('HTTP 404')
}

function boundShortText(raw: string, maxChars: number): string | undefined {
  const cleaned = raw.replaceAll('\r\n', '\n').trim()
  if (!cleaned) {
    return undefined
  }
  return cleaned.length > maxChars
    ? cleaned.slice(0, maxChars).trimEnd() + '…'
    : cleaned
}

function parseCheckRunOutput(
  rawOutput: unknown,
): Pick<CheckRunSummary, 'outputTitle' | 'outputSummary' | 'annotationsCount'> {
  const output = asObj(rawOutput)
  const outputTitle = boundShortText(asStr(output?.['title']), 160)
  const outputSummary = boundShortText(asStr(output?.['summary']), 320)
  const rawCount = output?.['annotations_count']
  const annotationsCount =
    typeof rawCount === 'number' &&
    Number.isSafeInteger(rawCount) &&
    rawCount >= 0
      ? rawCount
      : undefined
  return {
    ...(outputTitle !== undefined ? { outputTitle } : {}),
    ...(outputSummary !== undefined ? { outputSummary } : {}),
    ...(annotationsCount !== undefined ? { annotationsCount } : {}),
  }
}

function parseCheckRunSummary(raw: unknown): CheckRunSummary | undefined {
  const obj = asObj(raw)
  if (obj === undefined) {
    return undefined
  }
  const id = asNum(obj['id'])
  const name = asStr(obj['name']).trim()
  if (id === undefined || !name) {
    return undefined
  }
  const htmlUrl = asStr(obj['html_url']) || undefined
  const detailsUrl = asStr(obj['details_url']) || undefined
  const appSlug = asStr(asObj(obj['app'])?.['slug']) || undefined
  return {
    id,
    name,
    status: asStr(obj['status']),
    conclusion:
      typeof obj['conclusion'] === 'string' ? obj['conclusion'] : null,
    ...(htmlUrl !== undefined ? { htmlUrl } : {}),
    ...(detailsUrl !== undefined ? { detailsUrl } : {}),
    ...(appSlug !== undefined ? { appSlug } : {}),
    ...parseCheckRunOutput(obj['output']),
  }
}

function classifyCheckRuns(
  runs: readonly CheckRunSummary[],
  currentRunId: string | undefined,
): {
  failing: CheckRunSummary[]
  pending: CheckRunSummary[]
  passed: CheckRunSummary[]
  skippedBotChecks: number
} {
  const failing: CheckRunSummary[] = []
  const pending: CheckRunSummary[] = []
  const passed: CheckRunSummary[] = []
  let skippedBotChecks = 0
  for (const run of runs) {
    if (isBotCheckRun(run, currentRunId)) {
      skippedBotChecks++
      continue
    }
    if (
      run.conclusion !== null &&
      FAILING_CHECK_CONCLUSIONS.has(run.conclusion)
    ) {
      failing.push(run)
    } else if (run.status !== 'completed') {
      pending.push(run)
    } else if (
      run.conclusion !== null &&
      PASSING_CHECK_CONCLUSIONS.has(run.conclusion)
    ) {
      passed.push(run)
    }
  }
  return { failing, pending, passed, skippedBotChecks }
}

function parseCheckRunAnnotation(raw: unknown): CheckRunAnnotation | undefined {
  const obj = asObj(raw)
  if (obj === undefined) {
    return undefined
  }
  const message = boundShortText(asStr(obj['message']), 400)
  if (!message) {
    return undefined
  }
  const path = asStr(obj['path']).trim() || '(workflow)'
  const startLine = asNum(obj['start_line']) ?? 1
  const endLine = asNum(obj['end_line']) ?? startLine
  const annotationLevel = asStr(obj['annotation_level']) || 'failure'
  const title = boundShortText(asStr(obj['title']), 160)
  return {
    path,
    startLine,
    endLine,
    annotationLevel,
    message,
    ...(title !== undefined ? { title } : {}),
  }
}

function deduplicateLatestCheckRuns(
  runs: readonly CheckRunSummary[],
): CheckRunSummary[] {
  const byKey = new Map<string, CheckRunSummary>()
  for (const run of runs) {
    const key = `${run.appSlug?.toLowerCase() ?? ''}:${run.name.toLowerCase()}`
    const prev = byKey.get(key)
    if (prev === undefined || run.id > prev.id) {
      byKey.set(key, run)
    }
  }
  return [...byKey.values()]
}

export class GitHubClient {
  readonly repository: string
  readonly #token: string
  readonly #fallbackToken: string | undefined
  readonly #apiBaseUrl: string
  readonly #fetchImpl: typeof fetch
  readonly #timeoutMs: number

  constructor(options: GitHubClientOptions) {
    if (!REPO_RE.test(options.repository)) {
      throw new Error(`Invalid GitHub repository "${options.repository}"`)
    }
    if (!options.token) {
      throw new Error('Expected a non-empty GitHub token')
    }
    this.repository = options.repository
    this.#token = options.token
    this.#fallbackToken =
      options.fallbackToken && options.fallbackToken !== options.token
        ? options.fallbackToken
        : undefined
    this.#apiBaseUrl = (options.apiBaseUrl ?? 'https://api.github.com').replace(
      /\/+$/,
      '',
    )
    this.#fetchImpl = options.fetchImpl ?? fetch
    this.#timeoutMs = options.timeoutMs ?? DEFAULT_API_TIMEOUT_MS
  }

  async requestJson<T>(
    apiPath: string,
    method: 'GET' | 'POST' | 'PATCH' = 'GET',
    body?: object,
  ): Promise<T> {
    const { data } = await this.#requestJsonWithHeaders<T>(
      apiPath,
      method,
      body,
    )
    return data
  }

  async #requestJsonWithReadFallback<T>(apiPath: string): Promise<T> {
    try {
      const { data } = await this.#requestJsonWithHeaders<T>(apiPath, 'GET')
      return data
    } catch (error) {
      if (this.#fallbackToken !== undefined && isReadPermissionError(error)) {
        const { data } = await this.#requestJsonWithHeaders<T>(
          apiPath,
          'GET',
          undefined,
          this.#fallbackToken,
        )
        return data
      }
      throw error
    }
  }

  async #requestJsonWithHeaders<T>(
    apiPath: string,
    method: 'GET' | 'POST' | 'PATCH' = 'GET',
    body?: object,
    tokenOverride?: string | undefined,
  ): Promise<{ data: T; headers: Headers }> {
    const signal = AbortSignal.timeout(this.#timeoutMs)
    const token = tokenOverride ?? this.#token
    const response = await this.#fetchImpl(this.#apiBaseUrl + apiPath, {
      method,
      redirect: 'error',
      cache: 'no-store',
      signal,
      headers: {
        authorization: `Bearer ${token}`,
        accept: 'application/vnd.github+json',
        'x-github-api-version': '2022-11-28',
        ...(body !== undefined ? { 'content-type': 'application/json' } : {}),
      },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    })
    if (!response.ok) {
      void response.body?.cancel().catch(() => undefined)
      throw new Error(
        `GitHub API ${method} ${apiPath} failed with HTTP ${response.status}`,
      )
    }
    const data = (await readJsonResponse(response, signal, {
      bytes: MAX_GITHUB_JSON_BYTES,
      source: 'GitHub API',
    })) as T
    return { data, headers: response.headers }
  }

  async requestText(
    apiPath: string,
    tokenOverride?: string | undefined,
  ): Promise<string> {
    const signal = AbortSignal.timeout(this.#timeoutMs)
    const token = tokenOverride ?? this.#token
    const response = await this.#fetchImpl(this.#apiBaseUrl + apiPath, {
      method: 'GET',
      redirect: 'manual',
      cache: 'no-store',
      signal,
      headers: {
        authorization: `Bearer ${token}`,
        accept: 'application/vnd.github+json',
        'x-github-api-version': '2022-11-28',
      },
    })
    let targetResponse = response
    if (
      response.status === 301 ||
      response.status === 302 ||
      response.status === 303 ||
      response.status === 307 ||
      response.status === 308
    ) {
      const location = response.headers.get('location')
      void response.body?.cancel().catch(() => undefined)
      if (!location) {
        throw new Error(
          `GitHub API GET ${apiPath} returned HTTP ${response.status} without Location header`,
        )
      }
      const redirectUrl = new URL(location, this.#apiBaseUrl)
      const apiOrigin = new URL(this.#apiBaseUrl).origin
      if (
        redirectUrl.protocol !== 'https:' &&
        redirectUrl.origin !== apiOrigin
      ) {
        throw new Error(
          `Refused non-HTTPS log redirect (${redirectUrl.protocol})`,
        )
      }
      // Follow pre-signed log URL without sending the GitHub API Bearer token.
      targetResponse = await this.#fetchImpl(redirectUrl.toString(), {
        method: 'GET',
        redirect: 'error',
        cache: 'no-store',
        signal,
      })
    }
    if (!targetResponse.ok) {
      void targetResponse.body?.cancel().catch(() => undefined)
      throw new Error(
        `GitHub API GET ${apiPath} failed with HTTP ${targetResponse.status}`,
      )
    }
    return readTextResponse(targetResponse, signal, {
      bytes: MAX_GITHUB_LOG_BYTES,
      source: 'GitHub log API',
    })
  }

  async checkActorPermission(
    username: string,
    actorType: string,
    config: AiahBotConfig,
  ): Promise<{ allowed: boolean; permission?: string; reason: string }> {
    if (!isHumanActor(username, actorType, config.access.blockBots)) {
      return {
        allowed: false,
        reason: `Actor "${username}" (type: ${actorType || 'unknown'}) is blocked by bot policy.`,
      }
    }
    const encoded = encodeURIComponent(username)
    let data: { permission?: unknown }
    try {
      data = await this.requestJson<{ permission?: unknown }>(
        `/repos/${this.repository}/collaborators/${encoded}/permission`,
      )
    } catch (error) {
      const msg = (error as Error).message
      if (msg.includes('HTTP 403') || msg.includes('HTTP 404')) {
        return {
          allowed: false,
          reason: `Could not verify collaborator permission for "${username}" (${msg}).`,
        }
      }
      throw error
    }
    const permission = asStr(data?.permission)
    const allowedSet = new Set<string>(config.access.allowedPermissions)
    if (!allowedSet.has(permission)) {
      return {
        allowed: false,
        permission,
        reason: `Actor "${username}" has "${permission || 'none'}" permission; requires one of ${config.access.allowedPermissions.join(', ')}.`,
      }
    }
    return {
      allowed: true,
      permission: permission as BotPermission,
      reason: `Verified live "${permission}" permission for "${username}".`,
    }
  }

  async fetchVerifiedPullRequest(
    prNumber: number,
  ): Promise<VerifiedPullRequest> {
    const raw = await this.requestJson<Record<string, unknown>>(
      `/repos/${this.repository}/pulls/${prNumber}`,
    )
    const base = asObj(raw['base'])
    const head = asObj(raw['head'])
    const baseRepo = asObj(base?.['repo'])
    const headRepo = asObj(head?.['repo'])
    const baseSha = asStr(base?.['sha'])
    const headSha = asStr(head?.['sha'])
    if (!SHA_RE.test(baseSha) || !SHA_RE.test(headSha)) {
      throw new Error(
        `Pull request #${prNumber} did not return valid 40-character base/head SHAs`,
      )
    }
    const sameRepository = isSameRepository(this.repository, baseRepo, headRepo)
    const isFork = !sameRepository
    return {
      number: prNumber,
      state: asStr(raw['state']),
      draft: raw['draft'] === true,
      title: boundTitle(asStr(raw['title'])),
      body: asStr(raw['body']),
      baseSha,
      headSha,
      baseRef: asStr(base?.['ref']),
      headRef: asStr(head?.['ref']),
      isFork,
      sameRepository,
    }
  }

  async fetchDefaultBranchSha(branch: string): Promise<string> {
    const encoded = encodeURIComponent(branch)
    const raw = await this.requestJson<{ commit?: { sha?: unknown } }>(
      `/repos/${this.repository}/branches/${encoded}`,
    )
    const sha = asStr(raw?.commit?.sha)
    if (!SHA_RE.test(sha)) {
      throw new Error(`Branch "${branch}" did not return a valid commit SHA`)
    }
    return sha
  }

  async checkThreadRateLimit(
    target: ReplyCommentTarget,
    config: AiahBotConfig,
    nowMs = Date.now(),
  ): Promise<RateLimitCheck> {
    const { maxRepliesPerHourPerThread: limit, windowMinutes } =
      config.access.rateLimit
    const cutoffMs = nowMs - windowMinutes * 60_000
    let recentCount = 0
    await this.#scanThreadComments(
      target,
      {
        sinceIso: new Date(cutoffMs).toISOString(),
        preferNewestPages: true,
      },
      comment => {
        if (!isBotReplyBody(comment.body)) {
          return false
        }
        const createdAt = Date.parse(comment.created_at ?? '')
        if (Number.isFinite(createdAt) && createdAt >= cutoffMs) {
          recentCount++
          if (recentCount >= limit) {
            return true
          }
        }
        return false
      },
    )
    return {
      allowed: recentCount < limit,
      recentCount,
      limit,
      windowMinutes,
    }
  }

  async hasBotReplyForSha(
    target: ReplyCommentTarget,
    headSha: string,
    mode?: BotReplyMode | undefined,
  ): Promise<boolean> {
    if (!SHA_RE.test(headSha)) {
      return false
    }
    let found = false
    await this.#scanThreadComments(
      target,
      { preferNewestPages: true },
      comment => {
        if (isBotReplyForSha(comment.body, headSha, mode)) {
          found = true
          return true
        }
        return false
      },
    )
    return found
  }

  async findBotModeComment(
    target: ReplyCommentTarget,
    headSha: string,
    mode: 'auto-review' | 'ci-failure',
  ): Promise<{
    alreadyPostedSha: boolean
    existingCommentId?: number | undefined
  }> {
    let alreadyPostedSha = false
    let existingCommentId: number | undefined
    await this.#scanThreadComments(
      target,
      { preferNewestPages: true },
      comment => {
        if (
          SHA_RE.test(headSha) &&
          isBotReplyForSha(comment.body, headSha, mode)
        ) {
          alreadyPostedSha = true
          return true
        }
        if (isBotReplyForMode(comment.body, mode)) {
          const id = asNum(comment.id)
          if (
            id !== undefined &&
            (existingCommentId === undefined || id > existingCommentId)
          ) {
            existingCommentId = id
          }
        }
        return false
      },
    )
    return {
      alreadyPostedSha,
      ...(existingCommentId !== undefined ? { existingCommentId } : {}),
    }
  }

  async findAutoReviewComment(
    target: ReplyCommentTarget,
    headSha: string,
  ): Promise<{
    alreadyReviewedSha: boolean
    existingCommentId?: number | undefined
  }> {
    const found = await this.findBotModeComment(target, headSha, 'auto-review')
    return {
      alreadyReviewedSha: found.alreadyPostedSha,
      ...(found.existingCommentId !== undefined
        ? { existingCommentId: found.existingCommentId }
        : {}),
    }
  }

  #buildCommentsEndpoint(
    target: ReplyCommentTarget,
    options: { sinceIso?: string; preferNewestPages: boolean },
  ): string {
    const params = ['per_page=100']
    if (options.sinceIso !== undefined) {
      params.push(`since=${encodeURIComponent(options.sinceIso)}`)
    }
    if (target.threadKind === 'review-comment') {
      if (options.preferNewestPages && options.sinceIso === undefined) {
        params.push('sort=created', 'direction=desc')
      }
      return `/repos/${this.repository}/pulls/${target.number}/comments?${params.join('&')}`
    }
    return `/repos/${this.repository}/issues/${target.number}/comments?${params.join('&')}`
  }

  #visitCommentPage(
    target: ReplyCommentTarget,
    items: ReadonlyArray<{
      id?: number
      in_reply_to_id?: number
      body?: unknown
      created_at?: string
    }>,
    visitor: (comment: {
      id?: number
      in_reply_to_id?: number
      body?: unknown
      created_at?: string
    }) => boolean,
  ): boolean {
    for (const item of items) {
      if (target.threadKind === 'review-comment') {
        const rootId = item.in_reply_to_id ?? item.id
        if (rootId !== target.replyToCommentId) {
          continue
        }
      }
      if (visitor(item)) {
        return true
      }
    }
    return false
  }

  #nextPagesToScan(
    lastPage: number | undefined,
    preferNewestPages: boolean,
    isAlreadyDescending: boolean,
  ): number[] {
    if (
      preferNewestPages &&
      !isAlreadyDescending &&
      lastPage !== undefined &&
      lastPage > 1
    ) {
      const pages: number[] = []
      const floor = Math.max(2, lastPage - 9)
      for (let p = lastPage; p >= floor; p--) {
        pages.push(p)
      }
      return pages
    }
    const maxPage = lastPage !== undefined ? Math.min(lastPage, 10) : 10
    const pages: number[] = []
    for (let p = 2; p <= maxPage; p++) {
      pages.push(p)
    }
    return pages
  }

  async #scanThreadComments(
    target: ReplyCommentTarget,
    options: { sinceIso?: string; preferNewestPages: boolean },
    visitor: (comment: {
      id?: number
      in_reply_to_id?: number
      body?: unknown
      created_at?: string
    }) => boolean,
  ): Promise<void> {
    const endpoint = this.#buildCommentsEndpoint(target, options)
    const isAlreadyDescending =
      target.threadKind === 'review-comment' &&
      options.preferNewestPages &&
      options.sinceIso === undefined
    const first = await this.#requestJsonWithHeaders<
      Array<{
        id?: number
        in_reply_to_id?: number
        body?: unknown
        created_at?: string
      }>
    >(`${endpoint}&page=1`)
    if (!Array.isArray(first.data)) {
      return
    }
    if (this.#visitCommentPage(target, first.data, visitor)) {
      return
    }
    if (first.data.length < 100) {
      return
    }
    const lastPage = parseLastPageFromLinkHeader(first.headers.get('link'))
    const pages = this.#nextPagesToScan(
      lastPage,
      options.preferNewestPages,
      isAlreadyDescending,
    )
    for (const page of pages) {
      const pageItems = await this.requestJson<
        Array<{
          id?: number
          in_reply_to_id?: number
          body?: unknown
          created_at?: string
        }>
      >(`${endpoint}&page=${page}`)
      if (!Array.isArray(pageItems)) {
        break
      }
      if (this.#visitCommentPage(target, pageItems, visitor)) {
        return
      }
      if (lastPage === undefined && pageItems.length < 100) {
        break
      }
    }
  }

  async postProgressComment(
    target: ReplyCommentTarget,
    body: string,
  ): Promise<PostedReplyComment> {
    const apiPath =
      target.threadKind === 'review-comment' &&
      target.replyToCommentId !== undefined
        ? `/repos/${this.repository}/pulls/${target.number}/comments/${target.replyToCommentId}/replies`
        : `/repos/${this.repository}/issues/${target.number}/comments`
    const created = await this.requestJson<{
      id?: unknown
      html_url?: unknown
    }>(apiPath, 'POST', { body })
    const id = asNum(created?.id)
    if (id === undefined) {
      throw new Error('GitHub API did not return a comment ID')
    }
    const htmlUrl = asStr(created?.html_url) || undefined
    return {
      id,
      ...(htmlUrl !== undefined ? { htmlUrl } : {}),
      threadKind: target.threadKind,
    }
  }

  async upsertProgressComment(
    target: ReplyCommentTarget,
    body: string,
    existingCommentId?: number | undefined,
  ): Promise<PostedReplyComment> {
    if (existingCommentId !== undefined) {
      try {
        await this.updateReplyComment(
          target.threadKind,
          existingCommentId,
          body,
        )
        return {
          id: existingCommentId,
          threadKind: target.threadKind,
        }
      } catch (error) {
        if (!(error as Error).message.includes('HTTP 404')) {
          throw error
        }
      }
    }
    return this.postProgressComment(target, body)
  }

  async updateReplyComment(
    threadKind: BotThreadKind,
    commentId: number,
    body: string,
  ): Promise<void> {
    const apiPath =
      threadKind === 'review-comment'
        ? `/repos/${this.repository}/pulls/comments/${commentId}`
        : `/repos/${this.repository}/issues/comments/${commentId}`
    await this.requestJson(apiPath, 'PATCH', { body })
  }

  async createPullRequestReview(params: {
    readonly pullNumber: number
    readonly commitId: string
    readonly body: string
    readonly event?: 'COMMENT' | undefined
    readonly comments: readonly PullRequestReviewCommentInput[]
  }): Promise<CreatedPullRequestReview> {
    if (!Number.isSafeInteger(params.pullNumber) || params.pullNumber <= 0) {
      throw new Error(`Invalid pull request number "${params.pullNumber}"`)
    }
    if (!SHA_RE.test(params.commitId)) {
      throw new Error(`Invalid commit SHA "${params.commitId}" for PR review`)
    }
    if (params.comments.length === 0) {
      throw new Error('Expected at least one inline comment for PR review')
    }
    const sanitizedComments = params.comments.map(comment => {
      if (
        !comment.path ||
        !Number.isInteger(comment.line) ||
        comment.line < 1 ||
        !comment.body.trim()
      ) {
        throw new Error(
          `Invalid inline review comment for "${comment.path}:${comment.line}"`,
        )
      }
      const hasStart =
        typeof comment.start_line === 'number' &&
        Number.isInteger(comment.start_line) &&
        comment.start_line >= 1 &&
        comment.start_line < comment.line
      return {
        path: comment.path,
        line: comment.line,
        side: comment.side,
        ...(hasStart
          ? {
              start_line: comment.start_line,
              start_side: comment.start_side ?? 'RIGHT',
            }
          : {}),
        body: comment.body,
      }
    })
    const created = await this.requestJson<{
      id?: unknown
      html_url?: unknown
    }>(`/repos/${this.repository}/pulls/${params.pullNumber}/reviews`, 'POST', {
      commit_id: params.commitId,
      event: params.event ?? 'COMMENT',
      body: params.body,
      comments: sanitizedComments,
    })
    const id = asNum(created?.id)
    if (id === undefined) {
      throw new Error('GitHub API did not return a pull request review ID')
    }
    const htmlUrl = asStr(created?.html_url) || undefined
    return {
      id,
      ...(htmlUrl !== undefined ? { htmlUrl } : {}),
    }
  }

  async listPullRequestsForCommit(headSha: string): Promise<number[]> {
    if (!SHA_RE.test(headSha)) {
      return []
    }
    const items = await this.#requestJsonWithReadFallback<
      Array<{
        number?: unknown
        state?: unknown
        head?: { sha?: unknown }
      }>
    >(`/repos/${this.repository}/commits/${headSha}/pulls?per_page=10`)
    if (!Array.isArray(items)) {
      return []
    }
    const numbers: number[] = []
    for (const pr of items) {
      const num = asNum(pr?.number)
      if (
        num !== undefined &&
        asStr(pr?.state) === 'open' &&
        asStr(pr?.head?.sha) === headSha
      ) {
        numbers.push(num)
      }
    }
    return numbers
  }

  async listCheckRunsForCommit(headSha: string): Promise<CheckRunSummary[]> {
    if (!SHA_RE.test(headSha)) {
      return []
    }
    const collected: CheckRunSummary[] = []
    for (let page = 1; page <= 3; page++) {
      const response = await this.#requestJsonWithReadFallback<{
        total_count?: unknown
        check_runs?: unknown
      }>(
        `/repos/${this.repository}/commits/${headSha}/check-runs?filter=latest&per_page=100&page=${page}`,
      )
      const rawRuns = Array.isArray(response?.check_runs)
        ? response.check_runs
        : []
      for (const raw of rawRuns) {
        const parsed = parseCheckRunSummary(raw)
        if (parsed !== undefined) {
          collected.push(parsed)
        }
      }
      const totalCount = asNum(response?.total_count)
      if (
        rawRuns.length < 100 ||
        (totalCount !== undefined && collected.length >= totalCount)
      ) {
        break
      }
    }
    return deduplicateLatestCheckRuns(collected)
  }

  async listCheckRunAnnotations(
    checkRunId: number,
    maxAnnotations = 10,
  ): Promise<CheckRunAnnotation[]> {
    if (!Number.isSafeInteger(checkRunId) || checkRunId <= 0) {
      return []
    }
    const limit = Math.max(1, Math.min(50, Math.floor(maxAnnotations)))
    const rawItems = await this.#requestJsonWithReadFallback<unknown[]>(
      `/repos/${this.repository}/check-runs/${checkRunId}/annotations?per_page=${limit}`,
    )
    if (!Array.isArray(rawItems)) {
      return []
    }
    const annotations: CheckRunAnnotation[] = []
    for (const item of rawItems) {
      if (annotations.length >= limit) {
        break
      }
      const parsed = parseCheckRunAnnotation(item)
      if (parsed !== undefined) {
        annotations.push(parsed)
      }
    }
    return annotations
  }

  async inspectCommitCheckRuns(
    headSha: string,
    options?: {
      readonly currentRunId?: string | undefined
      readonly maxFailingChecksForAnnotations?: number | undefined
      readonly maxAnnotationsPerCheck?: number | undefined
    },
  ): Promise<CiCheckRunStatus> {
    const runs = await this.listCheckRunsForCommit(headSha)
    const classified = classifyCheckRuns(runs, options?.currentRunId)
    const maxFailingForAnnotations =
      options?.maxFailingChecksForAnnotations ?? 5
    const maxAnnotationsPerCheck = options?.maxAnnotationsPerCheck ?? 10
    const annotationsByCheckRunId: Record<
      number,
      readonly CheckRunAnnotation[]
    > = Object.create(null)
    if (maxAnnotationsPerCheck > 0 && maxFailingForAnnotations > 0) {
      for (const run of classified.failing.slice(0, maxFailingForAnnotations)) {
        if (run.annotationsCount === 0) {
          continue
        }
        try {
          const items = await this.listCheckRunAnnotations(
            run.id,
            maxAnnotationsPerCheck,
          )
          if (items.length > 0) {
            annotationsByCheckRunId[run.id] = items
          }
        } catch {
          // Gracefully degrade when annotations are unavailable for a check run.
        }
      }
    }
    return {
      headSha,
      ...classified,
      annotationsByCheckRunId,
    }
  }

  async listJobsForWorkflowRun(runId: number): Promise<CiJobSummary[]> {
    if (!Number.isSafeInteger(runId) || runId <= 0) {
      return []
    }
    const response = await this.#requestJsonWithReadFallback<{
      jobs?: Array<{
        id?: unknown
        name?: unknown
        status?: unknown
        conclusion?: unknown
        html_url?: unknown
      }>
    }>(`/repos/${this.repository}/actions/runs/${runId}/jobs?per_page=100`)
    const jobs: CiJobSummary[] = []
    for (const job of response.jobs ?? []) {
      const id = asNum(job?.id)
      if (id === undefined) {
        continue
      }
      const htmlUrl = asStr(job.html_url) || undefined
      jobs.push({
        id,
        name: asStr(job.name),
        status: asStr(job.status),
        conclusion: typeof job.conclusion === 'string' ? job.conclusion : null,
        ...(htmlUrl !== undefined ? { htmlUrl } : {}),
      })
    }
    return jobs
  }

  async listCiJobsForCommit(headSha: string): Promise<CiJobSummary[]> {
    if (!SHA_RE.test(headSha)) {
      return []
    }
    const runs = await this.#requestJsonWithReadFallback<{
      workflow_runs?: Array<{ id?: unknown }>
    }>(`/repos/${this.repository}/actions/runs?head_sha=${headSha}&per_page=10`)
    const jobs: CiJobSummary[] = []
    for (const run of runs.workflow_runs ?? []) {
      const runId = asNum(run?.id)
      if (runId === undefined) {
        continue
      }
      jobs.push(...(await this.listJobsForWorkflowRun(runId)))
    }
    return jobs
  }

  async fetchJobLogText(jobId: number): Promise<string> {
    const apiPath = `/repos/${this.repository}/actions/jobs/${jobId}/logs`
    try {
      return await this.requestText(apiPath)
    } catch (error) {
      if (this.#fallbackToken !== undefined && isReadPermissionError(error)) {
        return this.requestText(apiPath, this.#fallbackToken)
      }
      throw error
    }
  }
}
