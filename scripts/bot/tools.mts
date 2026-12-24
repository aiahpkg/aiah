/**
 * @file Bounded read-only local git and CI tools for the `/aiah` reply job.
 *   All repository inspection operates on pinned git object SHAs (`baseSha`,
 *   `headSha`) so the reply job working directory stays strictly on the
 *   trusted default branch with zero untrusted PR files checked out.
 */

import { spawnSync } from 'node:child_process'
import type { AiahBotConfig } from './config.mts'
import type { GitHubClient } from './github.mts'
import { validateSafeRepoPath } from './grammar.mts'

const SHA_RE = /^[a-f0-9]{40}$/
const GIT_TIMEOUT_MS = 15_000

export interface BotToolContext {
  readonly cwd: string
  readonly baseSha: string
  readonly headSha: string
  readonly isPullRequest: boolean
  readonly config: AiahBotConfig
  readonly github?: GitHubClient | undefined
  readonly maxDiffChars?: number | undefined
}

export interface ToolExecutionResult {
  readonly ok: boolean
  readonly output: string
  readonly truncated: boolean
}

export interface OpenAiToolDefinition {
  readonly type: 'function'
  readonly function: {
    readonly name: string
    readonly description: string
    readonly parameters: Record<string, unknown>
  }
}

export function assertCommitSha(sha: string, label: string): void {
  if (!SHA_RE.test(sha)) {
    throw new Error(`Invalid ${label} SHA "${sha}"`)
  }
}

export function truncateToolOutput(
  text: string,
  maxLines: number,
  maxChars: number,
): { text: string; truncated: boolean } {
  const normalized = text.replaceAll('\r\n', '\n')
  const lines = normalized.split('\n')
  let truncated = false
  let limited = normalized
  if (lines.length > maxLines) {
    limited = lines.slice(0, maxLines).join('\n')
    truncated = true
  }
  if (limited.length > maxChars) {
    limited = limited.slice(0, maxChars)
    truncated = true
  }
  if (truncated) {
    limited += `\n... [truncated to max ${maxLines} lines / ${maxChars} chars]`
  }
  return { text: limited, truncated }
}

interface GitExecResult {
  readonly status: number
  readonly stdout: string
  readonly stderr: string
  readonly errorCode?: string | undefined
}

function runGit(
  cwd: string,
  args: readonly string[],
  maxBuffer = 4 * 1024 * 1024,
): GitExecResult {
  const result = spawnSync('git', ['-c', 'core.quotePath=false', ...args], {
    cwd,
    encoding: 'utf8',
    timeout: GIT_TIMEOUT_MS,
    maxBuffer,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      PATH: process.env['PATH'] ?? '/usr/bin:/bin',
      HOME: process.env['HOME'] ?? '/tmp',
      GIT_TERMINAL_PROMPT: '0',
      GIT_CONFIG_GLOBAL: '/dev/null',
      GIT_CONFIG_NOSYSTEM: '1',
      LC_ALL: 'C',
    },
  })
  const errorCode = (result.error as NodeJS.ErrnoException | undefined)?.code
  const stderr =
    result.stderr ||
    (result.error !== undefined
      ? result.error.message
      : result.signal !== null
        ? `terminated by signal ${result.signal}`
        : '')
  return {
    status: result.status ?? 1,
    stdout: result.stdout ?? '',
    stderr,
    ...(errorCode !== undefined
      ? { errorCode }
      : result.signal !== null
        ? { errorCode: result.signal }
        : {}),
  }
}

function runGitDiffRange(
  cwd: string,
  baseArgs: readonly string[],
  baseSha: string,
  headSha: string,
  tailArgs: readonly string[] = [],
): GitExecResult {
  // Prefer three-dot merge-base diff so unrelated commits on the base branch
  // do not pollute PR diffs or changed-file lists; fall back to two-dot only
  // if base and head have no common ancestor.
  const threeDot = runGit(cwd, [
    ...baseArgs,
    `${baseSha}...${headSha}`,
    ...tailArgs,
  ])
  if (threeDot.status === 0 || threeDot.errorCode === 'ENOBUFS') {
    return threeDot
  }
  return runGit(cwd, [...baseArgs, `${baseSha}..${headSha}`, ...tailArgs])
}

export function countPullRequestCommits(
  cwd: string,
  baseSha: string,
  headSha: string,
): number | undefined {
  assertCommitSha(baseSha, 'base')
  assertCommitSha(headSha, 'head')
  if (baseSha === headSha) {
    return 0
  }
  const res = runGit(cwd, ['rev-list', '--count', `${baseSha}..${headSha}`])
  if (res.status !== 0) {
    return undefined
  }
  const raw = res.stdout.trim()
  if (!/^\d+$/.test(raw)) {
    return undefined
  }
  const parsed = Number.parseInt(raw, 10)
  return Number.isSafeInteger(parsed) ? parsed : undefined
}

export function getChangedFiles(
  cwd: string,
  baseSha: string,
  headSha: string,
  maxFiles: number,
): { files: string[]; totalCount: number; truncated: boolean } {
  assertCommitSha(baseSha, 'base')
  assertCommitSha(headSha, 'head')
  if (baseSha === headSha) {
    return { files: [], totalCount: 0, truncated: false }
  }
  const res = runGitDiffRange(
    cwd,
    ['diff', '--no-ext-diff', '--name-only', '--no-renames'],
    baseSha,
    headSha,
  )
  if (res.status !== 0) {
    throw new Error(
      `git diff --name-only failed: ${res.stderr.trim() || 'unknown error'}`,
    )
  }
  const all = res.stdout
    .split('\n')
    .map(line => line.trim())
    .filter(Boolean)
  const truncated = all.length > maxFiles
  return {
    files: truncated ? all.slice(0, maxFiles) : all,
    totalCount: all.length,
    truncated,
  }
}

export function getRenameSources(
  cwd: string,
  baseSha: string,
  headSha: string,
): Map<string, string> {
  assertCommitSha(baseSha, 'base')
  assertCommitSha(headSha, 'head')
  const renames = new Map<string, string>()
  if (baseSha === headSha) {
    return renames
  }
  const res = runGitDiffRange(
    cwd,
    ['diff', '--no-ext-diff', '-M', '--name-status', '-z'],
    baseSha,
    headSha,
  )
  if (res.status !== 0 || !res.stdout) {
    return renames
  }
  const tokens = res.stdout.split('\0')
  let i = 0
  while (i < tokens.length) {
    const status = tokens[i]
    if (!status) {
      break
    }
    if (status.startsWith('R') || status.startsWith('C')) {
      const oldPath = tokens[i + 1]
      const newPath = tokens[i + 2]
      if (status.startsWith('R') && oldPath && newPath) {
        renames.set(newPath, oldPath)
      }
      i += 3
    } else {
      i += 2
    }
  }
  return renames
}

function execBoundedGitDiff(
  ctx: BotToolContext,
  diffArgs: readonly string[],
  tailArgs: readonly string[],
): ToolExecutionResult {
  const res = runGitDiffRange(
    ctx.cwd,
    diffArgs,
    ctx.baseSha,
    ctx.headSha,
    tailArgs,
  )
  const hitBufferCap = res.errorCode === 'ENOBUFS' && res.stdout.length > 0
  if (res.status !== 0 && !hitBufferCap) {
    return {
      ok: false,
      output: `git diff failed: ${res.stderr.trim() || 'unknown error'}`,
      truncated: false,
    }
  }
  const limits = ctx.config.budgets.toolLimits
  const maxChars =
    ctx.maxDiffChars !== undefined
      ? Math.min(limits.maxToolOutputChars, ctx.maxDiffChars)
      : limits.maxToolOutputChars
  const diffText =
    res.stdout.trim() === '' ? '(empty diff)' : res.stdout.replace(/\r?\n$/, '')
  const bounded = truncateToolOutput(
    diffText,
    limits.maxToolOutputLines,
    maxChars,
  )
  return {
    ok: true,
    output: bounded.text,
    truncated: bounded.truncated || hitBufferCap,
  }
}

export function getReviewFileDiff(
  ctx: BotToolContext,
  filePath: string,
  renameSource?: string | undefined,
): ToolExecutionResult {
  if (!renameSource) {
    return runGitDiffTool(ctx, { path: filePath })
  }
  assertCommitSha(ctx.baseSha, 'base')
  assertCommitSha(ctx.headSha, 'head')
  if (!ctx.isPullRequest || ctx.baseSha === ctx.headSha) {
    return {
      ok: true,
      output: 'No pull request diff is available for this thread.',
      truncated: false,
    }
  }
  const safeNew = validateSafeRepoPath(filePath.trim())
  const safeOld = validateSafeRepoPath(renameSource.trim())
  if (safeNew === undefined || safeOld === undefined) {
    return { ok: false, output: 'Invalid repository path.', truncated: false }
  }
  return execBoundedGitDiff(
    ctx,
    ['diff', '--no-ext-diff', '--no-color', '-M'],
    ['--', safeOld, safeNew],
  )
}

function runGitDiffTool(
  ctx: BotToolContext,
  args: Record<string, unknown>,
): ToolExecutionResult {
  assertCommitSha(ctx.baseSha, 'base')
  assertCommitSha(ctx.headSha, 'head')
  if (!ctx.isPullRequest || ctx.baseSha === ctx.headSha) {
    return {
      ok: true,
      output: 'No pull request diff is available for this thread.',
      truncated: false,
    }
  }
  const tailArgs: string[] = []
  if (typeof args['path'] === 'string' && args['path'].trim() !== '') {
    const safePath = validateSafeRepoPath(args['path'].trim())
    if (safePath === undefined) {
      return { ok: false, output: 'Invalid repository path.', truncated: false }
    }
    tailArgs.push('--', safePath)
  }
  return execBoundedGitDiff(
    ctx,
    ['diff', '--no-ext-diff', '--no-color'],
    tailArgs,
  )
}

function runGitLogTool(
  ctx: BotToolContext,
  args: Record<string, unknown>,
): ToolExecutionResult {
  assertCommitSha(ctx.baseSha, 'base')
  assertCommitSha(ctx.headSha, 'head')
  const limits = ctx.config.budgets.toolLimits
  const requested =
    typeof args['limit'] === 'number' && Number.isInteger(args['limit'])
      ? args['limit']
      : 20
  const count = Math.max(1, Math.min(requested, limits.maxToolOutputLines))
  const range =
    ctx.isPullRequest && ctx.baseSha !== ctx.headSha
      ? `${ctx.baseSha}..${ctx.headSha}`
      : ctx.headSha
  const res = runGit(ctx.cwd, [
    'log',
    '--no-color',
    '--format=%h %s (%an)',
    '-n',
    String(count),
    range,
  ])
  if (res.status !== 0) {
    return {
      ok: false,
      output: `git log failed: ${res.stderr.trim() || 'unknown error'}`,
      truncated: false,
    }
  }
  const bounded = truncateToolOutput(
    res.stdout.trimEnd() || '(no commits)',
    limits.maxToolOutputLines,
    limits.maxToolOutputChars,
  )
  return { ok: true, output: bounded.text, truncated: bounded.truncated }
}

function validateGrepQuery(
  rawQuery: unknown,
  maxChars: number,
): { ok: true; query: string } | { ok: false; error: string } {
  const query = typeof rawQuery === 'string' ? rawQuery : ''
  if (query.length === 0) {
    return { ok: false, error: 'Grep query must be non-empty.' }
  }
  if (query.length > maxChars) {
    return {
      ok: false,
      error: `Grep query exceeds the ${maxChars}-character limit.`,
    }
  }
  if (query.includes('\0') || query.includes('\n')) {
    return {
      ok: false,
      error: 'Grep query must be a single line without NUL characters.',
    }
  }
  return { ok: true, query }
}

function buildGitGrepArgs(
  headSha: string,
  query: string,
  rawPath: unknown,
): { ok: true; args: string[] } | { ok: false; error: string } {
  const gitArgs = [
    'grep',
    '-F',
    '-n',
    '--no-color',
    '-I',
    '--max-count=10',
    '-e',
    query,
    headSha,
  ]
  if (typeof rawPath === 'string' && rawPath.trim() !== '') {
    const safePath = validateSafeRepoPath(rawPath.trim())
    if (safePath === undefined) {
      return { ok: false, error: 'Invalid repository path.' }
    }
    gitArgs.push('--', safePath)
  }
  return { ok: true, args: gitArgs }
}

function runGitGrepTool(
  ctx: BotToolContext,
  args: Record<string, unknown>,
): ToolExecutionResult {
  assertCommitSha(ctx.headSha, 'head')
  const limits = ctx.config.budgets.toolLimits
  const validated = validateGrepQuery(args['query'], limits.maxGrepQueryChars)
  if (!validated.ok) {
    return { ok: false, output: validated.error, truncated: false }
  }
  const built = buildGitGrepArgs(ctx.headSha, validated.query, args['path'])
  if (!built.ok) {
    return { ok: false, output: built.error, truncated: false }
  }
  const res = runGit(ctx.cwd, built.args)
  // git grep returns exit status 1 when there are zero matches (only when git itself ran cleanly).
  if (res.errorCode === undefined && res.status === 1 && res.stdout === '') {
    return { ok: true, output: '(no matches)', truncated: false }
  }
  const hitBufferCap = res.errorCode === 'ENOBUFS' && res.stdout.length > 0
  if (
    !hitBufferCap &&
    (res.errorCode !== undefined || (res.status !== 0 && res.status !== 1))
  ) {
    return {
      ok: false,
      output: `git grep failed: ${res.stderr.trim() || 'unknown error'}`,
      truncated: false,
    }
  }
  const prefix = `${ctx.headSha}:`
  const cleaned = res.stdout
    .split('\n')
    .map(line => (line.startsWith(prefix) ? line.slice(prefix.length) : line))
    .join('\n')
    .trimEnd()
  const bounded = truncateToolOutput(
    cleaned || '(no matches)',
    limits.maxToolOutputLines,
    limits.maxToolOutputChars,
  )
  return {
    ok: true,
    output: bounded.text,
    truncated: bounded.truncated || hitBufferCap,
  }
}

function sliceNumberedFile(
  rawStdout: string,
  args: Record<string, unknown>,
  limits: AiahBotConfig['budgets']['toolLimits'],
  forceByteTruncated = false,
): ToolExecutionResult {
  const byteTruncated =
    forceByteTruncated ||
    Buffer.byteLength(rawStdout, 'utf8') > limits.maxFileReadBytes
  const rawText = byteTruncated
    ? Buffer.from(rawStdout, 'utf8')
        .subarray(0, limits.maxFileReadBytes)
        .toString('utf8')
    : rawStdout
  const allLines = rawText.replaceAll('\r\n', '\n').split('\n')
  const startLine =
    typeof args['startLine'] === 'number' && Number.isInteger(args['startLine'])
      ? Math.max(1, args['startLine'])
      : 1
  const requestedLines =
    typeof args['lineCount'] === 'number' && Number.isInteger(args['lineCount'])
      ? args['lineCount']
      : limits.maxToolOutputLines
  const lineCount = Math.max(
    1,
    Math.min(requestedLines, limits.maxToolOutputLines),
  )
  const byteNote = byteTruncated
    ? `, capped at ${limits.maxFileReadBytes} bytes`
    : ''
  if (startLine > allLines.length) {
    return {
      ok: true,
      output: `(startLine ${startLine} is past end of file; ${allLines.length} lines available${byteNote})`,
      truncated: byteTruncated,
    }
  }
  const slice = allLines.slice(startLine - 1, startLine - 1 + lineCount)
  const numbered = slice
    .map((line, i) => `${startLine + i}: ${line}`)
    .join('\n')
  const hasMore = startLine - 1 + slice.length < allLines.length
  const bounded = truncateToolOutput(
    numbered,
    limits.maxToolOutputLines,
    limits.maxToolOutputChars,
  )
  const footerNote =
    !bounded.truncated && (hasMore || byteTruncated)
      ? `\n... [${allLines.length} lines${byteNote}]`
      : ''
  return {
    ok: true,
    output: bounded.text + footerNote,
    truncated: bounded.truncated || hasMore || byteTruncated,
  }
}

function runReadFileTool(
  ctx: BotToolContext,
  args: Record<string, unknown>,
): ToolExecutionResult {
  assertCommitSha(ctx.baseSha, 'base')
  assertCommitSha(ctx.headSha, 'head')
  const rawPath = typeof args['path'] === 'string' ? args['path'].trim() : ''
  const safePath = validateSafeRepoPath(rawPath)
  if (safePath === undefined) {
    return { ok: false, output: 'Invalid repository path.', truncated: false }
  }
  const refChoice = args['ref'] === 'base' ? ctx.baseSha : ctx.headSha
  const limits = ctx.config.budgets.toolLimits
  const res = runGit(
    ctx.cwd,
    ['show', `${refChoice}:${safePath}`],
    limits.maxFileReadBytes + 65_536,
  )
  const hitBufferCap = res.errorCode === 'ENOBUFS' && res.stdout.length > 0
  if (res.status !== 0 && !hitBufferCap) {
    return {
      ok: false,
      output: `Could not read "${safePath}" at ${refChoice.slice(0, 12)}.`,
      truncated: false,
    }
  }
  if (res.stdout.includes('\0')) {
    return {
      ok: false,
      output: `Cannot read binary file "${safePath}".`,
      truncated: false,
    }
  }
  return sliceNumberedFile(res.stdout, args, limits, hitBufferCap)
}

function tailLogText(
  header: string,
  rawLog: string,
  maxLogLines: number,
  maxChars: number,
): { text: string; truncated: boolean } {
  const normalized = rawLog.replaceAll('\r\n', '\n').replace(/\n+$/, '')
  const lines = normalized ? normalized.split('\n') : []
  const bodyMaxLines = Math.max(1, maxLogLines - 1)
  let truncated = lines.length > bodyMaxLines
  let body = (truncated ? lines.slice(-bodyMaxLines) : lines).join('\n')
  const prefix = `${header}\n`
  const marker = '... [earlier log output omitted]\n'
  const maxBodyChars = Math.max(
    64,
    maxChars - prefix.length - (truncated ? marker.length : 0),
  )
  if (body.length > maxBodyChars) {
    truncated = true
    const keepChars = Math.max(64, maxChars - prefix.length - marker.length)
    body = body.slice(-keepChars)
  }
  const text = truncated ? `${prefix}${marker}${body}` : `${prefix}${body}`
  return { text, truncated }
}

async function runCiLogsTool(
  ctx: BotToolContext,
  args: Record<string, unknown>,
): Promise<ToolExecutionResult> {
  if (ctx.github === undefined) {
    return {
      ok: false,
      output: 'CI job log lookup is not configured in this environment.',
      truncated: false,
    }
  }
  const limits = ctx.config.budgets.toolLimits
  let jobs: Awaited<ReturnType<GitHubClient['listCiJobsForCommit']>>
  try {
    jobs = await ctx.github.listCiJobsForCommit(ctx.headSha)
  } catch (error) {
    return {
      ok: false,
      output: `Failed to list CI jobs: ${(error as Error).message}`,
      truncated: false,
    }
  }
  if (jobs.length === 0) {
    return {
      ok: true,
      output: `No GitHub Actions jobs found for commit ${ctx.headSha.slice(0, 12)}.`,
      truncated: false,
    }
  }
  const requestedJobId =
    typeof args['jobId'] === 'number' && Number.isInteger(args['jobId'])
      ? args['jobId']
      : undefined
  const targetJob =
    requestedJobId !== undefined
      ? jobs.find(j => j.id === requestedJobId)
      : jobs.find(
          j => j.conclusion === 'failure' || j.conclusion === 'timed_out',
        )
  if (targetJob === undefined) {
    const summary = jobs
      .map(
        j => `${j.id} | ${j.name} | ${j.status} | ${j.conclusion ?? 'pending'}`,
      )
      .join('\n')
    const bounded = truncateToolOutput(
      summary,
      limits.maxToolOutputLines,
      limits.maxToolOutputChars,
    )
    return { ok: true, output: bounded.text, truncated: bounded.truncated }
  }
  let rawLog: string
  try {
    rawLog = await ctx.github.fetchJobLogText(targetJob.id)
  } catch (error) {
    return {
      ok: false,
      output: `Could not fetch logs for job ${targetJob.id} (${targetJob.name}): ${(error as Error).message}`,
      truncated: false,
    }
  }
  const header = `Job ${targetJob.id}: ${targetJob.name} (${targetJob.conclusion ?? targetJob.status})`
  const bounded = tailLogText(
    header,
    rawLog,
    limits.maxLogTailLines,
    limits.maxToolOutputChars,
  )
  return {
    ok: true,
    output: bounded.text,
    truncated: bounded.truncated,
  }
}

export function botToolDefinitions(
  config: AiahBotConfig,
): OpenAiToolDefinition[] {
  const limits = config.budgets.toolLimits
  return [
    {
      type: 'function',
      function: {
        name: 'git_diff',
        description: `Read the pinned base..head git diff (optional single repo-relative file path). Bounded to ${limits.maxToolOutputLines} lines / ${limits.maxToolOutputChars} chars.`,
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            path: {
              type: 'string',
              description:
                'Optional repo-relative file path to filter the diff.',
            },
          },
        },
      },
    },
    {
      type: 'function',
      function: {
        name: 'git_log',
        description: `List commits in the pinned base..head range (or recent commits on the default branch for issues).`,
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            limit: {
              type: 'integer',
              minimum: 1,
              maximum: limits.maxToolOutputLines,
            },
          },
        },
      },
    },
    {
      type: 'function',
      function: {
        name: 'git_grep',
        description: `Fixed-string (git grep -F) search at the pinned head SHA. Query max ${limits.maxGrepQueryChars} chars; output max ${limits.maxToolOutputLines} lines / ${limits.maxToolOutputChars} chars.`,
        parameters: {
          type: 'object',
          additionalProperties: false,
          required: ['query'],
          properties: {
            query: {
              type: 'string',
              minLength: 1,
              maxLength: limits.maxGrepQueryChars,
            },
            path: {
              type: 'string',
              description: 'Optional repo-relative path or directory prefix.',
            },
          },
        },
      },
    },
    {
      type: 'function',
      function: {
        name: 'read_file',
        description: `Read lines of a file at the pinned head (default) or base SHA without checking out untrusted files.`,
        parameters: {
          type: 'object',
          additionalProperties: false,
          required: ['path'],
          properties: {
            path: { type: 'string' },
            ref: { type: 'string', enum: ['head', 'base'] },
            startLine: { type: 'integer', minimum: 1 },
            lineCount: {
              type: 'integer',
              minimum: 1,
              maximum: limits.maxToolOutputLines,
            },
          },
        },
      },
    },
    {
      type: 'function',
      function: {
        name: 'ci_logs',
        description: `Inspect GitHub Actions CI job statuses or the bounded tail of a failed job log for the pinned head SHA.`,
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            jobId: { type: 'integer', minimum: 1 },
          },
        },
      },
    },
  ]
}

export async function executeBotTool(
  name: string,
  rawArgs: unknown,
  ctx: BotToolContext,
): Promise<ToolExecutionResult> {
  const args =
    rawArgs !== null && typeof rawArgs === 'object' && !Array.isArray(rawArgs)
      ? (rawArgs as Record<string, unknown>)
      : {}
  switch (name) {
    case 'git_diff':
      return runGitDiffTool(ctx, args)
    case 'git_log':
      return runGitLogTool(ctx, args)
    case 'git_grep':
      return runGitGrepTool(ctx, args)
    case 'read_file':
      return runReadFileTool(ctx, args)
    case 'ci_logs':
      return runCiLogsTool(ctx, args)
    default:
      return {
        ok: false,
        output: `Tool "${name}" is not available. Only read-only git and CI log tools are allowed.`,
        truncated: false,
      }
  }
}
