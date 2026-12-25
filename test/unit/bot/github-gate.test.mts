import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'
import packageJson from '../../../package.json' with { type: 'json' }
import { loadBotConfig } from '../../../scripts/bot/config.mts'
import { evaluateGate, writeGitHubOutput } from '../../../scripts/bot/gate.mts'
import {
  formatReplyMarker,
  GitHubClient,
  isBotCheckRun,
  normalizeGitHubEvent,
  parseLastPageFromLinkHeader,
  resolveFallbackGitHubToken,
} from '../../../scripts/bot/github.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))
const config = loadBotConfig(repoRoot)
const BASE_SHA = '1'.repeat(40)
const HEAD_SHA = '2'.repeat(40)
const MAIN_SHA = '3'.repeat(40)

interface MockCall {
  method: string
  path: string
  body?: unknown
}

function createMockGitHub(
  handlers: Record<string, (method: string, body?: unknown) => unknown>,
): { client: GitHubClient; calls: MockCall[] } {
  const calls: MockCall[] = []
  const fetchImpl: typeof fetch = async (input, init) => {
    const url = new URL(String(input))
    const pathKey = url.pathname + url.search
    const method = init?.method ?? 'GET'
    const body =
      typeof init?.body === 'string'
        ? (JSON.parse(init.body) as unknown)
        : undefined
    calls.push({ method, path: pathKey, body })
    const handler =
      handlers[`${method} ${pathKey}`] ??
      handlers[`${method} ${url.pathname}`] ??
      handlers[url.pathname]
    if (handler === undefined) {
      return new Response(JSON.stringify({ message: 'Not Found' }), {
        status: 404,
      })
    }
    const result = handler(method, body)
    return new Response(JSON.stringify(result), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })
  }
  const client = new GitHubClient({
    repository: 'aiahpkg/aiah',
    token: 'test-token',
    apiBaseUrl: 'https://api.github.test',
    fetchImpl,
  })
  return { client, calls }
}

describe('aiah-bot GitHub event normalization and gate', () => {
  it('normalizes PR comments, submitted reviews, inline review threads, and issues', () => {
    const inline = normalizeGitHubEvent('pull_request_review_comment', {
      action: 'created',
      repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
      sender: { login: 'alice', type: 'User' },
      pull_request: { number: 42, title: 'Fix parser', draft: false },
      comment: {
        id: 502,
        in_reply_to_id: 500,
        body: '/aiah Review this line.',
        path: 'scripts/bot/grammar.mts',
        line: 88,
        diff_hunk: '@@ -80,5 +80,6 @@',
      },
    })
    expect(inline).toMatchObject({
      eventName: 'pull_request_review_comment',
      number: 42,
      isPullRequest: true,
      threadKind: 'review-comment',
      replyToCommentId: 500,
      inlineContext: {
        path: 'scripts/bot/grammar.mts',
        line: 88,
      },
    })

    const issue = normalizeGitHubEvent('issues', {
      action: 'opened',
      repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
      sender: { login: 'alice', type: 'User' },
      issue: { number: 7, title: 'Question', body: '/aiah Where is CLI?' },
    })
    expect(issue).toMatchObject({
      eventName: 'issues',
      number: 7,
      isPullRequest: false,
      threadKind: 'issue-comment',
    })
  })

  it('blocks bots, users without write/maintain/admin, and fork PRs', async () => {
    const botMock = createMockGitHub({})
    const botDecision = await evaluateGate({
      eventName: 'issue_comment',
      payload: {
        action: 'created',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'dependabot[bot]', type: 'Bot' },
        issue: { number: 12, title: 'PR', pull_request: {} },
        comment: { body: '/aiah run lint' },
      },
      config,
      github: botMock.client,
      runId: '100',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/100',
    })
    expect(botDecision.shouldRun).toBe(false)
    expect(botDecision.reason).toMatch(/bot policy/i)
    expect(botMock.calls).toHaveLength(0)

    const readOnlyMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/bob/permission': () => ({
        permission: 'read',
      }),
    })
    const readOnlyDecision = await evaluateGate({
      eventName: 'issue_comment',
      payload: {
        action: 'created',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'bob', type: 'User' },
        issue: { number: 12, title: 'PR', pull_request: {} },
        comment: { body: '/aiah run lint' },
      },
      config,
      github: readOnlyMock.client,
      runId: '101',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/101',
    })
    expect(readOnlyDecision.shouldRun).toBe(false)
    expect(readOnlyDecision.reason).toMatch(/permission/i)

    const forkMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/12': () => ({
        state: 'open',
        draft: false,
        title: 'Fork PR',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'patch-1',
          repo: { id: 999, full_name: 'outsider/aiah', fork: true },
        },
      }),
    })
    const forkDecision = await evaluateGate({
      eventName: 'issue_comment',
      payload: {
        action: 'created',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'alice', type: 'User' },
        issue: { number: 12, title: 'Fork PR', pull_request: {} },
        comment: { body: '/aiah run lint' },
      },
      config,
      github: forkMock.client,
      runId: '102',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/102',
    })
    expect(forkDecision.shouldRun).toBe(false)
    expect(forkDecision.reason).toMatch(/fork pull request/i)
  })

  it('enforces the rolling 1-hour per-thread reply limit', async () => {
    const now = Date.parse('2026-12-17T12:00:00Z')
    const recentMarker = formatReplyMarker('1', HEAD_SHA)
    const oldTime = '2026-12-17T10:30:00Z'
    const recentTime = '2026-12-17T11:30:00Z'

    const mock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'maintain',
      }),
      'GET /repos/aiahpkg/aiah/branches/main': () => ({
        commit: { sha: MAIN_SHA },
      }),
      'GET /repos/aiahpkg/aiah/issues/9/comments': () => [
        { id: 1, body: `${recentMarker}\n1`, created_at: recentTime },
        { id: 2, body: `${recentMarker}\n2`, created_at: recentTime },
        { id: 3, body: `${recentMarker}\n3`, created_at: recentTime },
        { id: 4, body: `${recentMarker}\n4`, created_at: recentTime },
        { id: 5, body: `${recentMarker}\n5`, created_at: recentTime },
        { id: 6, body: `${recentMarker}\nold`, created_at: oldTime },
      ],
    })
    const decision = await evaluateGate({
      eventName: 'issue_comment',
      payload: {
        action: 'created',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'alice', type: 'User' },
        issue: { number: 9, title: 'Issue' },
        comment: { body: '/aiah Where is config loaded?' },
      },
      config,
      github: mock.client,
      runId: '103',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/103',
      nowMs: now,
    })
    expect(decision.shouldRun).toBe(false)
    expect(decision.reason).toMatch(/rate limit reached \(5\/5/i)
  })

  it('skips PR checks on issues while still posting a progress reply', async () => {
    const mock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'admin',
      }),
      'GET /repos/aiahpkg/aiah/branches/main': () => ({
        commit: { sha: MAIN_SHA },
      }),
      'GET /repos/aiahpkg/aiah/issues/5/comments': () => [],
      'POST /repos/aiahpkg/aiah/issues/5/comments': () => ({
        id: 777,
        html_url: 'https://github.com/aiahpkg/aiah/issues/5#issuecomment-777',
      }),
    })
    const decision = await evaluateGate({
      eventName: 'issues',
      payload: {
        action: 'opened',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'alice', type: 'User' },
        issue: {
          number: 5,
          title: 'Bug report',
          body: '/aiah run lint',
        },
      },
      config,
      github: mock.client,
      runId: '104',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/104',
    })
    expect(decision.shouldRun).toBe(true)
    if (decision.shouldRun) {
      expect(decision.checksMode).toBe('none')
      expect(decision.checks).toEqual([])
      expect(decision.request.replyCommentId).toBe(777)
      expect(decision.request.skippedChecksReason).toMatch(/issue/i)
      expect(decision.request.headSha).toBe(MAIN_SHA)
    }
  })

  it('pins PR SHAs and posts inline progress replies inside the original review thread', async () => {
    const mock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/42': () => ({
        state: 'open',
        draft: false,
        title: 'Add bot',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/bot',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
      }),
      'GET /repos/aiahpkg/aiah/pulls/42/comments': () => [],
      'POST /repos/aiahpkg/aiah/pulls/42/comments/500/replies': () => ({
        id: 888,
      }),
    })
    const decision = await evaluateGate({
      eventName: 'pull_request_review_comment',
      payload: {
        action: 'created',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'alice', type: 'User' },
        pull_request: { number: 42, title: 'Add bot', draft: false },
        comment: {
          id: 505,
          in_reply_to_id: 500,
          body: '/aiah run test test/unit/bot/grammar.test.mts --bail=1',
          path: 'scripts/bot/grammar.mts',
          line: 10,
        },
      },
      config,
      github: mock.client,
      runId: '105',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/105',
    })
    expect(decision.shouldRun).toBe(true)
    if (decision.shouldRun) {
      expect(decision.checksMode).toBe('named')
      expect(decision.checks).toEqual([
        {
          name: 'test',
          file: 'test/unit/bot/grammar.test.mts',
          flags: ['--bail=1'],
        },
      ])
      expect(decision.request.threadKind).toBe('review-comment')
      expect(decision.request.replyCommentId).toBe(888)
      expect(decision.request.baseSha).toBe(BASE_SHA)
      expect(decision.request.headSha).toBe(HEAD_SHA)
    }
    const postCall = mock.calls.find(c => c.method === 'POST')
    expect(postCall?.path).toBe(
      '/repos/aiahpkg/aiah/pulls/42/comments/500/replies',
    )
    const rateLimitCall = mock.calls.find(c =>
      c.path.includes('/pulls/42/comments?'),
    )
    expect(rateLimitCall?.path).toContain('since=')
  })

  it('handles autoReview enabled, draft skipping, per-commit dedup, 403 permission denial, and sourceContext', async () => {
    const autoConfig = {
      ...config,
      autoReview: { ...config.autoReview, enabled: true, skipDrafts: true },
    }
    const basePrPayload = {
      action: 'opened',
      repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
      sender: { login: 'alice', type: 'User' },
      pull_request: {
        number: 55,
        title: 'Auto review PR',
        body: 'Refactors error handling.',
        draft: false,
      },
    }

    // Draft PR skipped before any API call.
    const draftMock = createMockGitHub({})
    const draftDecision = await evaluateGate({
      eventName: 'pull_request',
      payload: {
        ...basePrPayload,
        pull_request: { ...basePrPayload.pull_request, draft: true },
      },
      config: autoConfig,
      github: draftMock.client,
      runId: '200',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/200',
    })
    expect(draftDecision.shouldRun).toBe(false)
    expect(draftDecision.reason).toMatch(/draft/i)
    expect(draftMock.calls).toHaveLength(0)

    // Same headSha already reviewed -> deduplicated.
    const dupMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/55': () => ({
        state: 'open',
        draft: false,
        title: 'Auto review PR',
        body: 'Refactors error handling.',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/auto',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/55/comments': () => [
        {
          id: 90,
          body: `${formatReplyMarker('199', HEAD_SHA, 'auto-review')}\nReviewed.`,
          created_at: '2026-12-17T01:00:00Z',
        },
      ],
    })
    const dupDecision = await evaluateGate({
      eventName: 'pull_request',
      payload: { ...basePrPayload, action: 'ready_for_review' },
      config: autoConfig,
      github: dupMock.client,
      runId: '201',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/201',
    })
    expect(dupDecision.shouldRun).toBe(false)
    expect(dupDecision.reason).toMatch(/already reviewed/i)

    // Interactive, invalid, or failed replies on the same headSha must NOT suppress auto-review.
    const nonAutoMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/55': () => ({
        state: 'open',
        draft: false,
        title: 'Auto review PR',
        body: 'Refactors error handling.',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/auto',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/55/comments': () => [
        {
          id: 91,
          body: `${formatReplyMarker('190', HEAD_SHA)}\nInteractive answer.`,
          created_at: '2026-12-17T01:00:00Z',
        },
        {
          id: 92,
          body: `${formatReplyMarker('191', HEAD_SHA, 'invalid')}\nBad command.`,
          created_at: '2026-12-17T01:05:00Z',
        },
        {
          id: 93,
          body: `${formatReplyMarker('192', HEAD_SHA, 'failed')}\nTimed out.`,
          created_at: '2026-12-17T01:10:00Z',
        },
      ],
      'POST /repos/aiahpkg/aiah/issues/55/comments': () => ({ id: 94 }),
    })
    const autoAfterInteractive = await evaluateGate({
      eventName: 'pull_request',
      payload: { ...basePrPayload, action: 'ready_for_review' },
      config: autoConfig,
      github: nonAutoMock.client,
      runId: '202',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/202',
    })
    expect(autoAfterInteractive.shouldRun).toBe(true)
    const autoPost = nonAutoMock.calls.find(c => c.method === 'POST')
    expect((autoPost?.body as { body?: string })?.body).toContain(
      `<!-- aiah-bot-reply:run=202:sha=${HEAD_SHA}:mode=auto-review -->`,
    )

    // Pushing a new commit updates the single existing auto-review comment in place (PATCH, no POST).
    const olderSha = '9'.repeat(40)
    const updateMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/55': () => ({
        state: 'open',
        draft: false,
        title: 'Auto review PR',
        body: 'Refactors error handling.',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/auto',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/55/comments': () => [
        {
          id: 80,
          body: `${formatReplyMarker('180', olderSha, 'auto-review')}\nOld auto review.`,
          created_at: '2026-12-17T00:10:00Z',
        },
        {
          id: 85,
          body: `${formatReplyMarker('185', olderSha, 'auto-review')}\nNewer auto review.`,
          created_at: '2026-12-17T00:30:00Z',
        },
        {
          id: 88,
          body: `${formatReplyMarker('188', olderSha)}\nInteractive reply.`,
          created_at: '2026-12-17T00:40:00Z',
        },
      ],
      'PATCH /repos/aiahpkg/aiah/issues/comments/85': () => ({ id: 85 }),
    })
    const syncDecision = await evaluateGate({
      eventName: 'pull_request',
      payload: { ...basePrPayload, action: 'synchronize' },
      config: autoConfig,
      github: updateMock.client,
      runId: '205',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/205',
    })
    expect(syncDecision.shouldRun).toBe(true)
    if (syncDecision.shouldRun) {
      expect(syncDecision.request.replyCommentId).toBe(85)
    }
    expect(updateMock.calls.some(c => c.method === 'POST')).toBe(false)
    const patchCall = updateMock.calls.find(c => c.method === 'PATCH')
    expect(patchCall?.path).toBe('/repos/aiahpkg/aiah/issues/comments/85')
    expect((patchCall?.body as { body?: string })?.body).toContain(
      `<!-- aiah-bot-reply:run=205:sha=${HEAD_SHA}:mode=auto-review -->`,
    )

    // If the existing auto-review comment was deleted (PATCH 404), fall back to POST.
    const fallbackMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/55': () => ({
        state: 'open',
        draft: false,
        title: 'Auto review PR',
        body: 'Refactors error handling.',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/auto',
          repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/55/comments': () => [
        {
          id: 85,
          body: `${formatReplyMarker('185', olderSha, 'auto-review')}\nDeleted comment.`,
          created_at: '2026-12-17T00:30:00Z',
        },
      ],
      'POST /repos/aiahpkg/aiah/issues/55/comments': () => ({ id: 99 }),
    })
    const fallbackDecision = await evaluateGate({
      eventName: 'pull_request',
      payload: { ...basePrPayload, action: 'synchronize' },
      config: autoConfig,
      github: fallbackMock.client,
      runId: '206',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/206',
    })
    expect(fallbackDecision.shouldRun).toBe(true)
    if (fallbackDecision.shouldRun) {
      expect(fallbackDecision.request.replyCommentId).toBe(99)
    }
    expect(fallbackMock.calls.some(c => c.method === 'PATCH')).toBe(true)
    expect(fallbackMock.calls.some(c => c.method === 'POST')).toBe(true)

    // Oversized inline diff_hunk is bounded so request_json never overflows env limits (E2BIG).
    const hugeHunk = 'x'.repeat(200_000) + '\n+const tailMarker = true'
    const boundedInline = normalizeGitHubEvent('pull_request_review_comment', {
      action: 'created',
      repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
      sender: { login: 'alice', type: 'User' },
      pull_request: { number: 55, title: 'T'.repeat(700), draft: false },
      comment: {
        id: 601,
        body: '/aiah Review this line.',
        path: 'src/big.mts',
        line: 999,
        diff_hunk: hugeHunk,
      },
    })
    expect(boundedInline?.title.length).toBeLessThanOrEqual(512)
    expect(boundedInline?.inlineContext?.diffHunk?.length).toBeLessThanOrEqual(
      4000,
    )
    expect(boundedInline?.inlineContext?.diffHunk).toContain(
      'const tailMarker = true',
    )

    // HTTP 404 on collaborator permission fails closed cleanly without throwing.
    const deniedMock = createMockGitHub({})
    const deniedDecision = await evaluateGate({
      eventName: 'issue_comment',
      payload: {
        action: 'created',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'outsider', type: 'User' },
        issue: { number: 55, title: 'PR', pull_request: {} },
        comment: { body: '/aiah run lint' },
      },
      config,
      github: deniedMock.client,
      runId: '202',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/202',
    })
    expect(deniedDecision.shouldRun).toBe(false)
    expect(deniedDecision.reason).toMatch(/could not verify/i)

    // Issue body preceding /aiah triage is preserved as sourceContext.
    const ctxMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'admin',
      }),
      'GET /repos/aiahpkg/aiah/branches/main': () => ({
        commit: { sha: MAIN_SHA },
      }),
      'GET /repos/aiahpkg/aiah/issues/8/comments': () => [],
      'POST /repos/aiahpkg/aiah/issues/8/comments': () => ({ id: 808 }),
    })
    const ctxDecision = await evaluateGate({
      eventName: 'issues',
      payload: {
        action: 'opened',
        repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
        sender: { login: 'alice', type: 'User' },
        issue: {
          number: 8,
          title: 'CLI crash',
          body: 'Passing empty input throws TypeError in src/cli.mts.\n\n/aiah triage',
        },
      },
      config,
      github: ctxMock.client,
      runId: '203',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/203',
    })
    expect(ctxDecision.shouldRun).toBe(true)
    if (ctxDecision.shouldRun) {
      expect(ctxDecision.request.sourceContext).toContain(
        'Passing empty input throws TypeError',
      )
    }

    // writeGitHubOutput escapes both \n and \r using heredoc delimiters.
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-gh-out-'))
    try {
      const outFile = path.join(tmp, 'github_output')
      writeGitHubOutput(outFile, {
        simple: 'ok',
        multiline: 'a\nb',
        bareCr: 'c\rd',
      })
      const text = readFileSync(outFile, 'utf8')
      expect(text).toContain('simple=ok\n')
      expect(text).toMatch(/multiline<<AIAH_EOF_[0-9a-f]+\na\nb\nAIAH_EOF_/)
      expect(text).toMatch(/bareCr<<AIAH_EOF_[0-9a-f]+\nc\rd\nAIAH_EOF_/)
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })

  it('scans newest pages via Link rel="last" on >1000-comment PRs and sorts review comments newest-first', async () => {
    expect(
      parseLastPageFromLinkHeader(
        '<https://api.github.com/repos/aiahpkg/aiah/issues/55/comments?per_page=100&page=2>; rel="next", <https://api.github.com/repos/aiahpkg/aiah/issues/55/comments?per_page=100&page=15>; rel="last"',
      ),
    ).toBe(15)
    expect(parseLastPageFromLinkHeader(null)).toBeUndefined()

    const requestedPages: string[] = []
    const fillerPage = Array.from({ length: 100 }, (_, i) => ({
      id: i + 1,
      body: `regular discussion comment ${i + 1}`,
      created_at: '2026-12-17T00:00:00Z',
    }))
    const client = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        requestedPages.push(url.pathname + url.search)
        const page = Number(url.searchParams.get('page') ?? '1')
        if (url.pathname.endsWith('/issues/55/comments')) {
          if (page === 1) {
            return new Response(JSON.stringify(fillerPage), {
              status: 200,
              headers: {
                'content-type': 'application/json',
                link: '<https://api.github.test/repos/aiahpkg/aiah/issues/55/comments?per_page=100&page=2>; rel="next", <https://api.github.test/repos/aiahpkg/aiah/issues/55/comments?per_page=100&page=15>; rel="last"',
              },
            })
          }
          if (page === 15) {
            return new Response(
              JSON.stringify([
                {
                  id: 1500,
                  body: `${formatReplyMarker('420', HEAD_SHA)}\nReviewed.`,
                  created_at: '2026-12-17T11:55:00Z',
                },
              ]),
              { status: 200, headers: { 'content-type': 'application/json' } },
            )
          }
          return new Response(JSON.stringify(fillerPage), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        }
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      },
    })

    // Bot review sits on page 15 (comment #1500); backwards scan finds it on request #2.
    const found = await client.hasBotReplyForSha(
      { threadKind: 'issue-comment', number: 55 },
      HEAD_SHA,
    )
    expect(found).toBe(true)
    expect(requestedPages).toEqual([
      '/repos/aiahpkg/aiah/issues/55/comments?per_page=100&page=1',
      '/repos/aiahpkg/aiah/issues/55/comments?per_page=100&page=15',
    ])

    // Review-comment SHA checks request descending sort so newest comments arrive first.
    requestedPages.length = 0
    const foundReview = await client.hasBotReplyForSha(
      { threadKind: 'review-comment', number: 55, replyToCommentId: 500 },
      HEAD_SHA,
    )
    expect(foundReview).toBe(false)
    expect(requestedPages[0]).toContain('sort=created&direction=desc')
  })

  it('spawns scripts/bot/gate.mts end-to-end as a CLI subprocess (--describe, --help, and full gate run)', () => {
    const gateScript = path.join(repoRoot, 'scripts/bot/gate.mts')
    const descOut = execFileSync(
      process.execPath,
      [gateScript, '--describe', '--json'],
      { cwd: repoRoot, encoding: 'utf8' },
    )
    expect(JSON.parse(descOut)).toMatchObject({
      name: 'gate.mts',
      version: packageJson.version,
    })

    const helpOut = execFileSync(process.execPath, [gateScript, '--help'], {
      cwd: repoRoot,
      encoding: 'utf8',
    })
    expect(helpOut).toContain('Usage: node scripts/bot/gate.mts')

    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-gate-cli-'))
    try {
      const eventPath = path.join(tmp, 'event.json')
      const outPath = path.join(tmp, 'github_output')
      const logPath = path.join(tmp, 'requests.json')
      const preloadPath = path.join(tmp, 'mock-fetch.mjs')

      writeFileSync(
        eventPath,
        JSON.stringify({
          action: 'created',
          repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
          sender: { login: 'alice', type: 'User' },
          issue: { number: 42, title: 'CLI test PR', pull_request: {} },
          comment: { body: '/aiah run lint' },
        }),
        'utf8',
      )
      writeFileSync(
        preloadPath,
        `import { writeFileSync } from 'node:fs';
const calls = [];
globalThis.fetch = async (input, init) => {
  const url = new URL(String(input));
  const method = init?.method ?? 'GET';
  const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
  const auth = init?.headers && typeof init.headers === 'object' ? init.headers.authorization : undefined;
  calls.push({ method, path: url.pathname + url.search, body, auth });
  writeFileSync(${JSON.stringify(logPath)}, JSON.stringify(calls), 'utf8');
  if (url.pathname.endsWith('/collaborators/alice/permission')) {
    return new Response(JSON.stringify({ permission: 'write' }), { status: 200 });
  }
  if (url.pathname.endsWith('/pulls/42')) {
    return new Response(JSON.stringify({
      state: 'open', draft: false, title: 'CLI test PR', body: '',
      base: { sha: '${BASE_SHA}', ref: 'main', repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false } },
      head: { sha: '${HEAD_SHA}', ref: 'feat/cli', repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false } },
    }), { status: 200 });
  }
  if (method === 'GET' && url.pathname.endsWith('/issues/42/comments')) {
    return new Response(JSON.stringify([]), { status: 200 });
  }
  if (method === 'POST' && url.pathname.endsWith('/issues/42/comments')) {
    return new Response(JSON.stringify({ id: 912, html_url: 'https://github.com/aiahpkg/aiah/pull/42#issuecomment-912' }), { status: 201 });
  }
  return new Response('{}', { status: 404 });
};
`,
        'utf8',
      )

      const stdout = execFileSync(
        process.execPath,
        ['--import', pathToFileURL(preloadPath).href, gateScript],
        {
          cwd: repoRoot,
          encoding: 'utf8',
          env: {
            ...process.env,
            GITHUB_EVENT_NAME: 'issue_comment',
            GITHUB_EVENT_PATH: eventPath,
            GITHUB_REPOSITORY: 'aiahpkg/aiah',
            GITHUB_RUN_ID: '777',
            GITHUB_SERVER_URL: 'https://github.com',
            GITHUB_API_URL: 'https://api.github.test',
            GITHUB_OUTPUT: outPath,
            AIAH_BOT_TOKEN: 'aiah-bot-app-token',
            GH_TOKEN: 'test-token',
          },
        },
      )
      expect(stdout).toContain('[aiah-bot] gate:')
      const outputs = readFileSync(outPath, 'utf8')
      expect(outputs).toContain('should_run=true\n')
      expect(outputs).toContain('checks_mode=named\n')
      expect(outputs).toContain('reply_comment_id=912\n')
      expect(outputs).toContain(`head_sha=${HEAD_SHA}\n`)

      const recorded = JSON.parse(readFileSync(logPath, 'utf8')) as Array<{
        method: string
        path: string
        body?: { body?: string }
        auth?: string
      }>
      expect(recorded.length).toBeGreaterThan(0)
      for (const call of recorded) {
        expect(call.auth).toBe('Bearer aiah-bot-app-token')
      }
      const posted = recorded.find(c => c.method === 'POST')
      expect(posted?.path).toBe('/repos/aiahpkg/aiah/issues/42/comments')
      expect(posted?.body?.body).toContain(
        `<!-- aiah-bot-reply:run=777:sha=${HEAD_SHA} -->`,
      )
      expect(posted?.body?.body).toContain(
        'https://github.com/aiahpkg/aiah/actions/runs/777',
      )
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })

  it('posts inline PR review comments via createPullRequestReview and validates inputs', async () => {
    const requests: Array<{
      url: string
      method: string
      body: Record<string, unknown>
    }> = []
    const client = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'bot-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async (input, init) => {
        requests.push({
          url: String(input),
          method: init?.method ?? 'GET',
          body: JSON.parse(String(init?.body ?? '{}')) as Record<
            string,
            unknown
          >,
        })
        return new Response(
          JSON.stringify({
            id: 4041,
            html_url:
              'https://github.com/aiahpkg/aiah/pull/42#pullrequestreview-4041',
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })

    const created = await client.createPullRequestReview({
      pullNumber: 42,
      commitId: HEAD_SHA,
      body: 'Inline ideas from Aiah.',
      comments: [
        {
          path: 'src/index.mts',
          start_line: 10,
          start_side: 'RIGHT',
          line: 12,
          side: 'RIGHT',
          body: 'Fix zero check.\n\n```suggestion\n  return value ?? 30\n```',
        },
        {
          path: 'README.md',
          line: 3,
          side: 'RIGHT',
          body: 'Make this shorter.\n\n```suggestion\nRun `pnpm run check`.\n```',
        },
      ],
    })
    expect(created).toEqual({
      id: 4041,
      htmlUrl: 'https://github.com/aiahpkg/aiah/pull/42#pullrequestreview-4041',
    })
    expect(requests).toHaveLength(1)
    expect(requests[0]!.method).toBe('POST')
    expect(requests[0]!.url).toBe(
      'https://api.github.test/repos/aiahpkg/aiah/pulls/42/reviews',
    )
    expect(requests[0]!.body).toEqual({
      commit_id: HEAD_SHA,
      event: 'COMMENT',
      body: 'Inline ideas from Aiah.',
      comments: [
        {
          path: 'src/index.mts',
          start_line: 10,
          start_side: 'RIGHT',
          line: 12,
          side: 'RIGHT',
          body: 'Fix zero check.\n\n```suggestion\n  return value ?? 30\n```',
        },
        {
          path: 'README.md',
          line: 3,
          side: 'RIGHT',
          body: 'Make this shorter.\n\n```suggestion\nRun `pnpm run check`.\n```',
        },
      ],
    })

    await expect(
      client.createPullRequestReview({
        pullNumber: 0,
        commitId: HEAD_SHA,
        body: 'x',
        comments: [{ path: 'a.ts', line: 1, side: 'RIGHT', body: 'hi' }],
      }),
    ).rejects.toThrow(/Invalid pull request number/)
    await expect(
      client.createPullRequestReview({
        pullNumber: 42,
        commitId: 'not-a-sha',
        body: 'x',
        comments: [{ path: 'a.ts', line: 1, side: 'RIGHT', body: 'hi' }],
      }),
    ).rejects.toThrow(/Invalid commit SHA/)
    await expect(
      client.createPullRequestReview({
        pullNumber: 42,
        commitId: HEAD_SHA,
        body: 'x',
        comments: [],
      }),
    ).rejects.toThrow(/at least one inline comment/)
    await expect(
      client.createPullRequestReview({
        pullNumber: 42,
        commitId: HEAD_SHA,
        body: 'x',
        comments: [{ path: 'a.ts', line: 0, side: 'RIGHT', body: 'hi' }],
      }),
    ).rejects.toThrow(/Invalid inline review comment/)
  })

  it('normalizes failed CI workflow_run events, ignores passing/cancelled/push runs, and evaluates ci-failure gate rules', async () => {
    // Non-completed, passing, cancelled, and non-PR push workflow_run events are ignored.
    const baseRunPayload = {
      action: 'completed',
      repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
      sender: { login: 'alice', type: 'User' },
      workflow_run: {
        id: 8801,
        name: 'CI',
        event: 'pull_request',
        status: 'completed',
        conclusion: 'failure',
        head_sha: HEAD_SHA,
        html_url: 'https://github.com/aiahpkg/aiah/actions/runs/8801',
        head_repository: { full_name: 'aiahpkg/aiah' },
        pull_requests: [{ number: 25 }],
      },
    }
    expect(
      normalizeGitHubEvent('workflow_run', {
        ...baseRunPayload,
        action: 'requested',
      }),
    ).toBeUndefined()
    expect(
      normalizeGitHubEvent('workflow_run', {
        ...baseRunPayload,
        workflow_run: { ...baseRunPayload.workflow_run, conclusion: 'success' },
      }),
    ).toBeUndefined()
    expect(
      normalizeGitHubEvent('workflow_run', {
        ...baseRunPayload,
        workflow_run: {
          ...baseRunPayload.workflow_run,
          conclusion: 'cancelled',
        },
      }),
    ).toBeUndefined()
    expect(
      normalizeGitHubEvent('workflow_run', {
        ...baseRunPayload,
        workflow_run: {
          ...baseRunPayload.workflow_run,
          event: 'push',
          pull_requests: [],
        },
      }),
    ).toBeUndefined()

    const normalized = normalizeGitHubEvent('workflow_run', baseRunPayload)
    expect(normalized).toMatchObject({
      eventName: 'workflow_run',
      number: 25,
      isPullRequest: true,
      isAutoReview: false,
      isCiFailure: true,
      workflowRun: {
        runId: 8801,
        workflowName: 'CI',
        conclusion: 'failure',
        headSha: HEAD_SHA,
      },
    })

    // Allows failed CI on an open same-repo PR with matching head SHA, updating an older ci-failure comment in place.
    const oldMarker = formatReplyMarker('7700', BASE_SHA, 'ci-failure')
    const okMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/25': () => ({
        state: 'open',
        draft: false,
        title: 'Add font triage task',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/font-triage',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/25/comments': () => [
        {
          id: 910,
          body: `${oldMarker}\nOld failure`,
          created_at: '2026-12-24T00:00:00Z',
        },
      ],
      'PATCH /repos/aiahpkg/aiah/issues/comments/910': () => ({ id: 910 }),
    })
    const okDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: baseRunPayload,
      config,
      github: okMock.client,
      runId: '9901',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9901',
    })
    expect(okDecision.shouldRun).toBe(true)
    if (okDecision.shouldRun) {
      expect(okDecision.checksMode).toBe('none')
      expect(okDecision.request.mode).toBe('ci-failure')
      expect(okDecision.request.number).toBe(25)
      expect(okDecision.request.replyCommentId).toBe(910)
      expect(okDecision.request.workflowRun?.runId).toBe(8801)
    }

    // Deduplicates already-reported head SHA for ci-failure mode.
    const sameShaMarker = formatReplyMarker('9901', HEAD_SHA, 'ci-failure')
    const dupMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/25': () => ({
        state: 'open',
        draft: false,
        title: 'Add font triage task',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/font-triage',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/25/comments': () => [
        {
          id: 910,
          body: `${sameShaMarker}\nAlready reported`,
          created_at: '2026-12-24T00:00:00Z',
        },
      ],
    })
    const dupDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: baseRunPayload,
      config,
      github: dupMock.client,
      runId: '9902',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9902',
    })
    expect(dupDecision.shouldRun).toBe(false)
    expect(dupDecision.reason).toMatch(/already reported/i)

    // Falls back to /commits/{sha}/pulls when workflow_run.pull_requests is empty.
    const emptyPrPayload = {
      ...baseRunPayload,
      workflow_run: { ...baseRunPayload.workflow_run, pull_requests: [] },
    }
    const fallbackPrMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'maintain',
      }),
      [`GET /repos/aiahpkg/aiah/commits/${HEAD_SHA}/pulls`]: () => [
        { number: 33, state: 'open', head: { sha: HEAD_SHA } },
      ],
      'GET /repos/aiahpkg/aiah/pulls/33': () => ({
        state: 'open',
        draft: false,
        title: 'Fallback PR',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/fallback',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/33/comments': () => [],
      'POST /repos/aiahpkg/aiah/issues/33/comments': () => ({ id: 933 }),
    })
    const fallbackDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: emptyPrPayload,
      config,
      github: fallbackPrMock.client,
      runId: '9903',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9903',
    })
    expect(fallbackDecision.shouldRun).toBe(true)
    if (fallbackDecision.shouldRun) {
      expect(fallbackDecision.request.number).toBe(33)
      expect(fallbackDecision.request.replyCommentId).toBe(933)
    }

    // Skips stale commits (PR moved), closed PRs, draft PRs, fork workflow_run, and unlisted workflows.
    const staleMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/25': () => ({
        state: 'open',
        draft: false,
        title: 'Moved PR',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: MAIN_SHA,
          ref: 'feat/moved',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
    })
    const staleDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: baseRunPayload,
      config,
      github: staleMock.client,
      runId: '9904',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9904',
    })
    expect(staleDecision.shouldRun).toBe(false)
    expect(staleDecision.reason).toMatch(/stale/i)

    const closedMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/25': () => ({
        state: 'closed',
        draft: false,
        title: 'Closed PR',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/closed',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
    })
    const closedDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: baseRunPayload,
      config,
      github: closedMock.client,
      runId: '9905',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9905',
    })
    expect(closedDecision.shouldRun).toBe(false)
    expect(closedDecision.reason).toMatch(/closed pull request/i)

    const forkDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: {
        ...baseRunPayload,
        workflow_run: {
          ...baseRunPayload.workflow_run,
          head_repository: { full_name: 'outsider/aiah' },
        },
      },
      config,
      github: createMockGitHub({}).client,
      runId: '9906',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9906',
    })
    expect(forkDecision.shouldRun).toBe(false)
    expect(forkDecision.reason).toMatch(/fork workflow_run/i)

    const unlistedDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: {
        ...baseRunPayload,
        workflow_run: {
          ...baseRunPayload.workflow_run,
          name: 'Nightly Bench',
        },
      },
      config,
      github: createMockGitHub({}).client,
      runId: '9907',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9907',
    })
    expect(unlistedDecision.shouldRun).toBe(false)
    expect(unlistedDecision.reason).toMatch(
      /not listed in ciFailure\.workflows/i,
    )

    // When workflow_run.pull_requests lists a closed PR before an open matching PR, selects the open PR.
    const multiPrMock = createMockGitHub({
      'GET /repos/aiahpkg/aiah/collaborators/alice/permission': () => ({
        permission: 'write',
      }),
      'GET /repos/aiahpkg/aiah/pulls/24': () => ({
        state: 'closed',
        draft: false,
        title: 'Closed older PR',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/old',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
      'GET /repos/aiahpkg/aiah/pulls/25': () => ({
        state: 'open',
        draft: false,
        title: 'Active PR',
        body: '',
        base: {
          sha: BASE_SHA,
          ref: 'main',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
        head: {
          sha: HEAD_SHA,
          ref: 'feat/active',
          repo: { id: 1, full_name: 'aiahpkg/aiah' },
        },
      }),
      'GET /repos/aiahpkg/aiah/issues/25/comments': () => [],
      'POST /repos/aiahpkg/aiah/issues/25/comments': () => ({ id: 925 }),
    })
    const multiPrDecision = await evaluateGate({
      eventName: 'workflow_run',
      payload: {
        ...baseRunPayload,
        workflow_run: {
          ...baseRunPayload.workflow_run,
          pull_requests: [{ number: 24 }, { number: 25 }],
        },
      },
      config,
      github: multiPrMock.client,
      runId: '9908',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/9908',
    })
    expect(multiPrDecision.shouldRun).toBe(true)
    if (multiPrDecision.shouldRun) {
      expect(multiPrDecision.request.number).toBe(25)
      expect(multiPrDecision.request.replyCommentId).toBe(925)
    }
  })

  it('inspects commit check runs, filters self-bot jobs, fetches annotations, and falls back to GH_TOKEN on 403', async () => {
    expect(
      resolveFallbackGitHubToken({
        AIAH_BOT_TOKEN: 'app-token',
        GH_TOKEN: 'gh-token',
      }),
    ).toBe('gh-token')
    expect(
      resolveFallbackGitHubToken({
        GH_TOKEN: 'gh-token',
      }),
    ).toBeUndefined()

    expect(
      isBotCheckRun(
        {
          name: 'Generate and post reply',
          appSlug: 'github-actions',
          detailsUrl: 'https://github.com/aiahpkg/aiah/actions/runs/500/job/1',
        },
        '500',
      ),
    ).toBe(true)
    expect(
      isBotCheckRun({
        name: 'Aiah Bot Check',
        appSlug: 'aiah-bot',
      }),
    ).toBe(true)
    // CI shard checks must never be misclassified as bot checks.
    expect(
      isBotCheckRun(
        {
          name: 'Check (shard 2/4)',
          appSlug: 'github-actions',
          detailsUrl: 'https://github.com/aiahpkg/aiah/actions/runs/777/job/2',
        },
        '500',
      ),
    ).toBe(false)
    expect(
      isBotCheckRun(
        {
          name: 'Check',
          appSlug: 'github-actions',
          detailsUrl: 'https://github.com/aiahpkg/aiah/actions/runs/777/job/1',
        },
        '500',
      ),
    ).toBe(false)

    const seenAuthHeaders: string[] = []
    const client = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'app-token-without-checks-read',
      fallbackToken: 'gh-token-with-checks-read',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async (input, init) => {
        const url = new URL(String(input))
        const auth = String(
          (init?.headers as Record<string, string> | undefined)?.[
            'authorization'
          ] ?? '',
        )
        seenAuthHeaders.push(`${url.pathname}:${auth}`)
        if (auth === 'Bearer app-token-without-checks-read') {
          return new Response(
            JSON.stringify({
              message: 'Resource not accessible by integration',
            }),
            { status: 403 },
          )
        }
        if (url.pathname.endsWith(`/commits/${HEAD_SHA}/check-runs`)) {
          return new Response(
            JSON.stringify({
              total_count: 5,
              check_runs: [
                {
                  id: 10,
                  name: 'Gate and pin commits',
                  status: 'completed',
                  conclusion: 'success',
                  details_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/500/job/10',
                  app: { slug: 'github-actions' },
                },
                {
                  id: 11,
                  name: 'Generate and post reply',
                  status: 'in_progress',
                  conclusion: null,
                  details_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/500/job/11',
                  app: { slug: 'github-actions' },
                },
                {
                  id: 21,
                  name: 'Check (shard 2/4)',
                  status: 'completed',
                  conclusion: 'failure',
                  html_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/777/job/21',
                  details_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/777/job/21',
                  app: { slug: 'github-actions' },
                  output: {
                    title: 'Vitest shard 2/4 failed',
                    annotations_count: 1,
                  },
                },
                {
                  id: 22,
                  name: 'Coverage (@aiah/core)',
                  status: 'in_progress',
                  conclusion: null,
                  html_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/777/job/22',
                  app: { slug: 'github-actions' },
                },
                {
                  id: 23,
                  name: 'Official SDK conformance',
                  status: 'completed',
                  conclusion: 'success',
                  app: { slug: 'github-actions' },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/check-runs/21/annotations')) {
          return new Response(
            JSON.stringify([
              {
                path: 'test/unit/tasks/font-triage.test.mts',
                start_line: 42,
                end_line: 42,
                annotation_level: 'failure',
                title: 'AssertionError',
                message: 'expected 0.99 to be greater than or equal to 1',
              },
            ]),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({ message: 'Not Found' }), {
          status: 404,
        })
      },
    })

    const status = await client.inspectCommitCheckRuns(HEAD_SHA, {
      currentRunId: '500',
    })
    expect(status.skippedBotChecks).toBe(2)
    expect(status.failing.map(c => c.name)).toEqual(['Check (shard 2/4)'])
    expect(status.pending.map(c => c.name)).toEqual(['Coverage (@aiah/core)'])
    expect(status.passed.map(c => c.name)).toEqual(['Official SDK conformance'])
    expect(status.annotationsByCheckRunId[21]).toEqual([
      {
        path: 'test/unit/tasks/font-triage.test.mts',
        startLine: 42,
        endLine: 42,
        annotationLevel: 'failure',
        title: 'AssertionError',
        message: 'expected 0.99 to be greater than or equal to 1',
      },
    ])
    expect(
      seenAuthHeaders.some(entry =>
        entry.includes('Bearer gh-token-with-checks-read'),
      ),
    ).toBe(true)
  })
})
