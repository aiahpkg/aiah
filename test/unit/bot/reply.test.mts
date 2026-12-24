import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import packageJson from '../../../package.json' with { type: 'json' }
import { loadBotConfig } from '../../../scripts/bot/config.mts'
import type { GateRequestPayload } from '../../../scripts/bot/gate.mts'
import {
  GitHubClient,
  isBotReplyBody,
  isBotReplyForSha,
  resolveBotGitHubToken,
} from '../../../scripts/bot/github.mts'
import {
  autoReviewResponseFormat,
  collectPullfrogReviewContext,
  collectUpstreamFailures,
  filterExcludedPaths,
  formatAutoReviewOutput,
  formatFinalReply,
  formatStructuredTaskOutput,
  generateBotReply,
  readReplyCliEnv,
} from '../../../scripts/bot/reply.mts'
import { countPullRequestCommits } from '../../../scripts/bot/tools.mts'
import type { CheckRunResult } from '../../../scripts/bot/run-check.mts'
import {
  buildTemplatePayload,
  parseAndValidateJsonOutput,
  validateCompletionBody,
} from '../../../scripts/boot/metal/serve/schema.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))
const config = loadBotConfig(repoRoot)

function git(cwd: string, ...args: string[]): string {
  return execFileSync('git', ['-c', 'commit.gpgsign=false', ...args], {
    cwd,
    encoding: 'utf8',
    env: {
      ...process.env,
      GIT_CONFIG_GLOBAL: '/dev/null',
      GIT_CONFIG_NOSYSTEM: '1',
      GIT_AUTHOR_NAME: 'Test',
      GIT_AUTHOR_EMAIL: 'test@example.com',
      GIT_COMMITTER_NAME: 'Test',
      GIT_COMMITTER_EMAIL: 'test@example.com',
    },
  }).trim()
}

describe('aiah-bot reply orchestrator', () => {
  let tmpDir = ''
  let baseSha = ''
  let headSha = ''

  beforeAll(() => {
    tmpDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-reply-'))
    git(tmpDir, 'init', '-b', 'main')
    writeFileSync(
      path.join(tmpDir, 'handler.ts'),
      'export const x = 1\n',
      'utf8',
    )
    git(tmpDir, 'add', '.')
    git(tmpDir, 'commit', '-m', 'init')
    baseSha = git(tmpDir, 'rev-parse', 'HEAD')

    git(tmpDir, 'checkout', '-b', 'feat')
    writeFileSync(
      path.join(tmpDir, 'handler.ts'),
      'export function handleError(err: Error) { return err.message }\n',
      'utf8',
    )
    git(tmpDir, 'add', '.')
    git(tmpDir, 'commit', '-m', 'feat: add error handler')
    headSha = git(tmpDir, 'rev-parse', 'HEAD')
    git(tmpDir, 'checkout', 'main')
  })

  afterAll(() => {
    if (tmpDir) {
      rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it('executes bounded read-only tools, surfaces X-Aiah-Proof badge, check table, and moved-head notice', async () => {
    const movedSha = 'f'.repeat(40)
    const proofHeader = `v=1; receipt=${'e'.repeat(64)}; model=${'b'.repeat(12)}; elf=${'a'.repeat(12)}; isa=avx512; ulp=0`

    let turn = 0
    const modelFetch: typeof fetch = async () => {
      turn++
      if (turn === 1) {
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_1',
                      type: 'function',
                      function: {
                        name: 'git_grep',
                        arguments: JSON.stringify({ query: 'handleError' }),
                      },
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      }
      return new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content:
                  'Errors are handled in `handler.ts` by `handleError(err)` and the `lint` check passed.',
              },
            },
          ],
        }),
        {
          status: 200,
          headers: {
            'content-type': 'application/json',
            'x-aiah-proof': proofHeader,
          },
        },
      )
    }

    const github = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            state: 'open',
            draft: false,
            title: 'Error handling',
            body: '',
            base: {
              sha: baseSha,
              ref: 'main',
              repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
            },
            head: {
              sha: movedSha,
              ref: 'feat',
              repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false },
            },
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
    })

    const request: GateRequestPayload = {
      mode: 'interactive',
      command: {
        kind: 'question',
        prompt: 'Where is this error handled?',
        rawRequest: 'Where is this error handled?',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 17,
      title: 'Error handling',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 901,
      baseSha,
      headSha,
    }

    const checkResults: CheckRunResult[] = [
      {
        key: 'lint',
        spec: { name: 'lint', flags: [] },
        headSha,
        ok: true,
        exitCode: 0,
        durationMs: 2400,
        output: 'ok',
        truncated: false,
      },
    ]

    const result = await generateBotReply({
      cwd: tmpDir,
      request,
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      checkResults,
      github,
      runId: '555',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/555',
      fetchImpl: modelFetch,
    })

    expect(result.toolCallsExecuted).toBe(1)
    expect(result.movedToHeadSha).toBe(movedSha)
    expect(result.body).toContain(
      `<!-- aiah-bot-reply:run=555:sha=${headSha} -->`,
    )
    expect(result.body).toContain(
      `Checked pinned commit \`${headSha.slice(0, 12)}\``,
    )
    expect(result.body).toContain(`\`${movedSha.slice(0, 12)}\``)
    expect(result.body).toContain('| `lint` | — | PASS | 2.4s |')
    expect(result.body).toContain('0-ULP verified')
    expect(result.body).toContain(
      '[workflow run](https://github.com/aiahpkg/aiah/actions/runs/555)',
    )
  })

  it('renders Aiah-native structured tasks (summarize, triage, commit-msg)', async () => {
    const request: GateRequestPayload = {
      mode: 'interactive',
      command: {
        kind: 'task',
        task: 'commit-msg',
        prompt: '',
        rawRequest: 'commit-msg',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 18,
      title: 'Error handling',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 902,
      baseSha,
      headSha,
    }
    const result = await generateBotReply({
      cwd: tmpDir,
      request,
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '556',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/556',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    subject: 'feat(handler): add handleError helper',
                    rationale: 'Adds an exported error message helper.',
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
    })
    expect(result.body).toContain('### Suggested commit message')
    expect(result.body).toContain('feat(handler): add handleError helper')

    expect(
      formatStructuredTaskOutput(
        'triage',
        JSON.stringify({
          severity: 'high',
          summary: 'Missing bounds check',
          actions: ['Add length cap', 'Add unit test'],
        }),
      ),
    ).toContain('### Triage (`high`)')

    expect(
      formatStructuredTaskOutput(
        'summarize',
        JSON.stringify({
          summary: 'Adds the /aiah bot.',
          keyPoints: ['Validates config', 'Isolates check runners'],
        }),
      ),
    ).toContain('- Isolates check runners')
  })

  it('filters nested excluded globs, surfaces upstream job failure banners, and preserves footer/proof on truncation', async () => {
    const filtered = filterExcludedPaths(
      [
        'pnpm-lock.yaml',
        'dist/index.js',
        'dist/bench/index.js',
        'test/snapshots/vite/foo.snap',
        'src/index.mts',
      ],
      config.autoReview.excludePaths,
    )
    expect(filtered).toEqual(['src/index.mts'])

    const failures = collectUpstreamFailures({
      AIAH_BOT_INSTALL_RESULT: 'failure',
      AIAH_BOT_CHECKS_RESULT: 'skipped',
      AIAH_BOT_PLAN_AUTO_RESULT: 'success',
      AIAH_BOT_PLAN_FOLLOWUP_RESULT: 'failure',
      AIAH_BOT_FOLLOWUP_RESULT: 'cancelled',
    })
    expect(failures).toHaveLength(3)
    expect(failures[0]).toMatch(/Dependency installation failed/i)
    expect(failures[1]).toMatch(/Follow-up check planning/i)
    expect(failures[2]).toMatch(/follow-up check job/i)

    const truncated = formatFinalReply({
      runId: '557',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/557',
      headSha,
      upstreamFailures: failures,
      answer: 'x'.repeat(2000),
      showProofBadge: false,
      maxReplyChars: 600,
    })
    expect(truncated.length).toBeLessThanOrEqual(600)
    expect(truncated).toContain('Dependency installation failed')
    expect(truncated).toContain('... [reply truncated')
    expect(truncated).toContain(
      '[workflow run](https://github.com/aiahpkg/aiah/actions/runs/557)',
    )

    // Verify sourceContext and upstreamFailures reach the model prompt.
    let capturedUserPrompt = ''
    const request: GateRequestPayload = {
      mode: 'interactive',
      command: {
        kind: 'run',
        check: { name: 'lint', flags: [] },
        note: '',
        rawRequest: 'run lint',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 19,
      title: 'Broken lockfile',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 903,
      baseSha,
      headSha,
      sourceContext: 'Please verify after lockfile bump.',
    }
    const out = await generateBotReply({
      cwd: tmpDir,
      request,
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      upstreamFailures: [failures[0]!],
      runId: '558',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/558',
      fetchImpl: async (_url, init) => {
        const parsed = JSON.parse(String(init?.body)) as {
          messages: Array<{ content: string }>
        }
        capturedUserPrompt = parsed.messages[1]?.content ?? ''
        return new Response(
          JSON.stringify({
            choices: [
              { message: { content: 'Install failed due to lockfile.' } },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(capturedUserPrompt).toContain('Please verify after lockfile bump.')
    expect(capturedUserPrompt).toContain('Dependency installation failed')
    expect(out.body).toContain('> **Warning:** Dependency installation failed')
  })

  it('caps tool calls per turn and filters autoReview excludePaths before maxFiles slicing', async () => {
    // Cap tool calls per turn (6 returned -> 4 executed, 2 gracefully skipped with tool messages).
    let turn = 0
    let secondTurnToolMessages = 0
    const toolCapOut = await generateBotReply({
      cwd: tmpDir,
      request: {
        mode: 'interactive',
        command: {
          kind: 'question',
          prompt: 'Check handler',
          rawRequest: 'Check handler',
          truncated: false,
          agentPrefixed: false,
        },
        isPullRequest: true,
        number: 20,
        title: 'Tool cap test',
        actorLogin: 'alice',
        threadKind: 'issue-comment',
        replyCommentId: 904,
        baseSha,
        headSha,
      },
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '559',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/559',
      fetchImpl: async (_url, init) => {
        turn++
        if (turn === 1) {
          return new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: Array.from({ length: 6 }, (_, i) => ({
                      id: `call_${i + 1}`,
                      type: 'function',
                      function: {
                        name: 'git_grep',
                        arguments: JSON.stringify({ query: 'handleError' }),
                      },
                    })),
                  },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        const payload = JSON.parse(String(init?.body)) as {
          messages: Array<{ role: string; content: string }>
        }
        secondTurnToolMessages = payload.messages.filter(
          m => m.role === 'tool',
        ).length
        return new Response(
          JSON.stringify({
            choices: [
              { message: { content: 'Done with bounded tool calls.' } },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(toolCapOut.toolCallsExecuted).toBe(4)
    expect(secondTurnToolMessages).toBe(6)

    // Malformed tool_calls (bad JSON, non-object args, empty id) are sanitized so Turn 2 passes real metal server validation.
    let sanitizeTurn = 0
    let turn2Validated = false
    const sanitizedOut = await generateBotReply({
      cwd: tmpDir,
      request: {
        mode: 'interactive',
        command: {
          kind: 'question',
          prompt: 'Inspect handler',
          rawRequest: 'Inspect handler',
          truncated: false,
          agentPrefixed: false,
        },
        isPullRequest: true,
        number: 22,
        title: 'Sanitize tool calls',
        actorLogin: 'alice',
        threadKind: 'issue-comment',
        replyCommentId: 906,
        baseSha,
        headSha,
      },
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '561',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/561',
      fetchImpl: async (_url, init) => {
        sanitizeTurn++
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>
        const validated = validateCompletionBody(body)
        buildTemplatePayload(
          validated.messages,
          validated.responseFormat,
          validated.tools,
          validated.toolChoice,
          validated.parallelToolCalls,
        )
        if (sanitizeTurn === 1) {
          return new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: [
                      {
                        id: '',
                        type: 'function',
                        function: { name: 'git_grep', arguments: '{broken' },
                      },
                      {
                        id: 'call_arr',
                        type: 'function',
                        function: { name: 'git_grep', arguments: '[1,2]' },
                      },
                    ],
                  },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        turn2Validated = true
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: 'Recovered cleanly.' } }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(turn2Validated).toBe(true)
    expect(sanitizedOut.toolCallsExecuted).toBe(0)
    expect(sanitizedOut.body).toContain('Recovered cleanly.')

    // Tool-output context budget respects contextTokens so replies stop gathering tool output before hitting context_length_exceeded.
    let budgetTurn = 0
    let exhaustedNoticeSeen = false
    const tightConfig = {
      ...config,
      runtime: { ...config.runtime, contextTokens: 1024 },
      interactive: { ...config.interactive, outputTokens: 256 },
    }
    const budgetOut = await generateBotReply({
      cwd: tmpDir,
      request: {
        mode: 'interactive',
        command: {
          kind: 'question',
          prompt: 'Q'.repeat(3000),
          rawRequest: 'Q'.repeat(3000),
          truncated: false,
          agentPrefixed: false,
        },
        isPullRequest: true,
        number: 24,
        title: 'Tight context budget',
        actorLogin: 'alice',
        threadKind: 'issue-comment',
        replyCommentId: 908,
        baseSha,
        headSha,
      },
      config: tightConfig,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '563',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/563',
      fetchImpl: async (_url, init) => {
        budgetTurn++
        if (budgetTurn === 1) {
          return new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: [
                      {
                        id: 'call_budget_1',
                        type: 'function',
                        function: {
                          name: 'git_grep',
                          arguments: JSON.stringify({ query: 'handleError' }),
                        },
                      },
                    ],
                  },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        const payload = JSON.parse(String(init?.body)) as {
          messages: Array<{ role: string; content: string }>
        }
        exhaustedNoticeSeen = payload.messages.some(
          m =>
            m.role === 'tool' &&
            m.content.includes('tool output context budget exhausted'),
        )
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: 'Answered within budget.' } }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(exhaustedNoticeSeen).toBe(true)
    expect(budgetOut.toolCallsExecuted).toBe(0)

    // All structured task schemas (summarize, triage, commit-msg) pass real metal server request + JSON output validation.
    for (const [task, sample] of [
      ['summarize', { summary: 'Adds bot.', keyPoints: ['Validated config'] }],
      [
        'triage',
        { severity: 'low', summary: 'Minor issue', actions: ['Add test'] },
      ],
      [
        'commit-msg',
        { subject: 'feat: add bot', rationale: 'Adds keyless /aiah bot.' },
      ],
    ] as const) {
      await generateBotReply({
        cwd: tmpDir,
        request: {
          mode: 'interactive',
          command: {
            kind: 'task',
            task,
            prompt: '',
            rawRequest: task,
            truncated: false,
            agentPrefixed: false,
          },
          isPullRequest: true,
          number: 23,
          title: 'Structured task schema interop',
          actorLogin: 'alice',
          threadKind: 'issue-comment',
          replyCommentId: 907,
          baseSha,
          headSha,
        },
        config,
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '562',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/562',
        fetchImpl: async (_url, init) => {
          const body = JSON.parse(String(init?.body)) as Record<string, unknown>
          const validated = validateCompletionBody(body)
          buildTemplatePayload(
            validated.messages,
            validated.responseFormat,
            validated.tools,
            validated.toolChoice,
            validated.parallelToolCalls,
          )
          const rawJson = JSON.stringify(sample)
          expect(
            parseAndValidateJsonOutput(rawJson, validated.responseFormat!)
              .parsed,
          ).toEqual(sample)
          return new Response(
            JSON.stringify({ choices: [{ message: { content: rawJson } }] }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        },
      })
    }

    // autoReview filters excludePaths BEFORE applying maxFiles so excluded files do not crowd out real changes.
    const repo2 = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-auto-'))
    try {
      git(repo2, 'init', '-b', 'main')
      writeFileSync(path.join(repo2, 'README.md'), 'init\n', 'utf8')
      git(repo2, 'add', '.')
      git(repo2, 'commit', '-m', 'base')
      const base2 = git(repo2, 'rev-parse', 'HEAD')

      git(repo2, 'checkout', '-b', 'feat-auto')
      writeFileSync(path.join(repo2, 'pnpm-lock.yaml'), 'lock\n', 'utf8')
      writeFileSync(
        path.join(repo2, 'z-real.ts'),
        'export const z = 1\n',
        'utf8',
      )
      git(repo2, 'add', '.')
      git(repo2, 'commit', '-m', 'add lockfile and real file')
      const head2 = git(repo2, 'rev-parse', 'HEAD')
      git(repo2, 'checkout', 'main')

      let promptSeen = ''
      await generateBotReply({
        cwd: repo2,
        request: {
          mode: 'auto-review',
          command: {
            kind: 'review',
            prompt: 'Review',
            rawRequest: 'review',
            truncated: false,
            agentPrefixed: false,
          },
          isPullRequest: true,
          number: 21,
          title: 'Auto review',
          actorLogin: 'alice',
          threadKind: 'issue-comment',
          replyCommentId: 905,
          baseSha: base2,
          headSha: head2,
        },
        config: {
          ...config,
          autoReview: { ...config.autoReview, enabled: true, maxFiles: 1 },
        },
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '560',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/560',
        fetchImpl: async (_url, init) => {
          const parsed = JSON.parse(String(init?.body)) as {
            messages: Array<{ content: string }>
          }
          promptSeen = parsed.messages[1]?.content ?? ''
          return new Response(
            JSON.stringify({
              choices: [{ message: { content: 'Looks good.' } }],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        },
      })
      expect(promptSeen).toContain('z-real.ts')
      expect(promptSeen).not.toContain('pnpm-lock.yaml')
    } finally {
      rmSync(repo2, { recursive: true, force: true })
    }
  })

  it('runs structured auto-review with Pullfrog deterministic verifier, AST context, path filtering, and bounded JSON retry', async () => {
    const repo = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-pullfrog-'))
    try {
      git(repo, 'init', '-b', 'main')
      writeFileSync(
        path.join(repo, 'fallback.mjs'),
        'export function fallback(value) {\n  return value ?? 30\n}\n',
        'utf8',
      )
      writeFileSync(
        path.join(repo, 'fallback.test.mjs'),
        "import assert from 'node:assert/strict'\nimport { test } from 'node:test'\nimport { fallback } from './fallback.mjs'\ntest('preserves zero', () => { assert.equal(fallback(0), 0) })\n",
        'utf8',
      )
      git(repo, 'add', '.')
      git(repo, 'commit', '-m', 'base')
      const base = git(repo, 'rev-parse', 'HEAD')

      git(repo, 'checkout', '-b', 'regression')
      writeFileSync(
        path.join(repo, 'fallback.mjs'),
        'export function fallback(value) {\n  return value || 30\n}\n',
        'utf8',
      )
      git(repo, 'add', '.')
      git(repo, 'commit', '-m', 'introduce zero regression')
      const head = git(repo, 'rev-parse', 'HEAD')
      git(repo, 'checkout', 'main')

      let attempts = 0
      let capturedUserPrompt = ''
      const out = await generateBotReply({
        cwd: repo,
        request: {
          mode: 'auto-review',
          command: {
            kind: 'review',
            prompt: 'Review',
            rawRequest: 'review',
            truncated: false,
            agentPrefixed: false,
          },
          isPullRequest: true,
          number: 25,
          title: 'Change fallback',
          actorLogin: 'alice',
          threadKind: 'issue-comment',
          replyCommentId: 910,
          baseSha: base,
          headSha: head,
        },
        config,
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '565',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/565',
        fetchImpl: async (_url, init) => {
          attempts++
          const body = JSON.parse(String(init?.body)) as Record<string, unknown>
          const validated = validateCompletionBody(body)
          buildTemplatePayload(
            validated.messages,
            validated.responseFormat,
            validated.tools,
            validated.toolChoice,
            validated.parallelToolCalls,
          )
          if (attempts === 1) {
            capturedUserPrompt = String(validated.messages[1]?.content ?? '')
            // Return malformed JSON on attempt 1 to exercise bounded retry.
            return new Response(
              JSON.stringify({
                choices: [{ message: { content: '{broken' } }],
              }),
              { status: 200, headers: { 'content-type': 'application/json' } },
            )
          }
          const validReview = {
            verdict: 'approve',
            summary: 'Checked fallback.',
            findings: [
              {
                severity: 'high',
                path: 'fallback.mjs',
                symbol: 'fallback',
                line: 2,
                issue: 'Using || breaks falsy zero values.',
                suggestion: 'Restore ?? nullish coalescing.',
              },
              {
                severity: 'low',
                path: 'hallucinated-file.mjs',
                symbol: 'ghost',
                issue:
                  'Should be filtered out because path is not in changedFiles.',
                suggestion: 'Drop me.',
              },
            ],
          }
          const rawJson = JSON.stringify(validReview)
          expect(
            parseAndValidateJsonOutput(rawJson, validated.responseFormat!)
              .parsed,
          ).toEqual(validReview)
          return new Response(
            JSON.stringify({ choices: [{ message: { content: rawJson } }] }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        },
      })

      expect(attempts).toBe(2)
      expect(capturedUserPrompt).toContain(
        'Pullfrog deterministic verified regressions',
      )
      expect(capturedUserPrompt).toContain('AST/symbol-scoped context')
      expect(capturedUserPrompt).toContain('symbol: fallback')
      expect(out.body).toContain('### Verified regressions (Pullfrog)')
      expect(out.body).toContain('fallback with {"value":0} now returns 30')
      // Deterministic Pullfrog finding upgrades verdict from approve -> request-changes.
      expect(out.body).toContain('### Automated review (`request-changes`)')
      expect(out.body).toContain('`fallback.mjs:2`')
      expect(out.body).not.toContain('hallucinated-file.mjs')
      expect(autoReviewResponseFormat()).toMatchObject({ type: 'json_schema' })
      expect(
        formatAutoReviewOutput('Plain fallback prose', [], ['fallback.mjs']),
      ).toBe('Plain fallback prose')

      // Fenced JSON parses cleanly, high findings upgrade approve -> request-changes,
      // and all-hallucinated request-changes downgrades to comment.
      const fencedHigh =
        '```json\n' +
        JSON.stringify({
          verdict: 'approve',
          summary: 'High severity bug found.',
          findings: [
            {
              severity: 'high',
              path: 'fallback.mjs',
              symbol: 'fallback',
              line: 2,
              issue: 'Zero values become 30.',
              suggestion: 'Use ?? instead of ||.',
            },
          ],
        }) +
        '\n```'
      expect(
        formatAutoReviewOutput(fencedHigh, [], ['fallback.mjs']),
      ).toContain('### Automated review (`request-changes`)')

      const allHallucinated = JSON.stringify({
        verdict: 'request-changes',
        summary: 'Hallucinated file.',
        findings: [
          {
            severity: 'high',
            path: 'not-in-diff.mjs',
            symbol: 'ghost',
            issue: 'Does not exist.',
            suggestion: 'Ignore.',
          },
        ],
      })
      expect(
        formatAutoReviewOutput(allHallucinated, [], ['fallback.mjs']),
      ).toContain('### Automated review (`comment`)')

      // Interactive `/aiah review` also deterministically prepends verified Pullfrog regressions.
      const interactiveReview = await generateBotReply({
        cwd: repo,
        request: {
          mode: 'interactive',
          command: {
            kind: 'review',
            prompt: 'check regressions',
            rawRequest: 'review check regressions',
            truncated: false,
            agentPrefixed: false,
          },
          isPullRequest: true,
          number: 78,
          title: 'Interactive review of fallback',
          actorLogin: 'alice',
          threadKind: 'issue-comment',
          replyCommentId: 911,
          baseSha: base,
          headSha: head,
        },
        config,
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '566',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/566',
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              choices: [{ message: { content: 'Looks clean to me.' } }],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          ),
      })
      expect(interactiveReview.body).toContain(
        '### Verified regressions (Pullfrog)',
      )
      expect(interactiveReview.body).toContain(
        'fallback with {"value":0} now returns 30',
      )

      // Fenced JSON also parses in structured tasks, and `.ts` files recover AST/symbol witnesses
      // even though `canVerifyModule` excludes `.ts` during `verifyOnly: true`.
      expect(
        formatStructuredTaskOutput(
          'summarize',
          '```json\n{"summary":"Short summary.","keyPoints":["Point A"]}\n```',
        ),
      ).toContain('### Summary\n\nShort summary.')
      writeFileSync(
        path.join(repo, 'helper.ts'),
        'export function clamp(n: number): number {\n  return n < 0 ? 0 : n\n}\n',
        'utf8',
      )
      writeFileSync(
        path.join(repo, 'helper.test.ts'),
        "import { clamp } from './helper.ts'\nexport const check = () => clamp(-1)\n",
        'utf8',
      )
      git(repo, 'add', 'helper.ts', 'helper.test.ts')
      git(repo, 'commit', '-q', '-m', 'add ts helper')
      const tsBase = git(repo, 'rev-parse', 'HEAD')
      writeFileSync(
        path.join(repo, 'helper.ts'),
        'export function clamp(n: number): number {\n  return n <= 0 ? 0 : n\n}\n',
        'utf8',
      )
      git(repo, 'add', 'helper.ts')
      git(repo, 'commit', '-q', '-m', 'tweak clamp')
      const tsHead = git(repo, 'rev-parse', 'HEAD')
      const tsCtx = await collectPullfrogReviewContext(repo, tsBase, tsHead, [
        'helper.ts',
      ])
      expect(tsCtx.symbolContext.join('\n')).toContain('symbol: clamp')
      expect(tsCtx.symbolContext.join('\n')).toContain('helper.test.ts')
    } finally {
      rmSync(repo, { recursive: true, force: true })
    }
  })

  it('spawns scripts/bot/reply.mts end-to-end as a CLI subprocess (--describe, normal, and --fail modes)', () => {
    const replyScript = path.join(repoRoot, 'scripts/bot/reply.mts')
    const descOut = execFileSync(
      process.execPath,
      [replyScript, '--describe', '--json'],
      { cwd: repoRoot, encoding: 'utf8' },
    )
    expect(JSON.parse(descOut)).toMatchObject({
      name: 'reply.mts',
      version: packageJson.version,
    })
    const helpOut = execFileSync(process.execPath, [replyScript, '--help'], {
      cwd: repoRoot,
      encoding: 'utf8',
    })
    expect(helpOut).toContain('Usage: node scripts/bot/reply.mts')

    const cliTmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-reply-cli-'))
    try {
      const requestPath = path.join(cliTmp, 'request.json')
      const logPath = path.join(cliTmp, 'patches.json')
      const preloadPath = path.join(cliTmp, 'mock-reply-fetch.mjs')
      const request: GateRequestPayload = {
        mode: 'interactive',
        command: {
          kind: 'question',
          prompt: 'Where is handleError?',
          rawRequest: 'Where is handleError?',
          truncated: false,
          agentPrefixed: false,
        },
        isPullRequest: true,
        number: 17,
        title: 'Error handling',
        actorLogin: 'alice',
        threadKind: 'issue-comment',
        replyCommentId: 999,
        baseSha,
        headSha,
      }
      writeFileSync(requestPath, JSON.stringify(request), 'utf8')
      writeFileSync(
        preloadPath,
        `import { writeFileSync } from 'node:fs';
const patches = [];
globalThis.fetch = async (input, init) => {
  const url = new URL(String(input));
  const method = init?.method ?? 'GET';
  if (url.pathname.endsWith('/v1/chat/completions')) {
    return new Response(JSON.stringify({
      choices: [{ message: { content: 'Defined in handler.ts as handleError.' } }],
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  }
  if (url.pathname.endsWith('/pulls/17')) {
    return new Response(JSON.stringify({
      state: 'open', draft: false, title: 'Error handling', body: '',
      base: { sha: '${baseSha}', ref: 'main', repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false } },
      head: { sha: '${headSha}', ref: 'feat', repo: { id: 1, full_name: 'aiahpkg/aiah', fork: false } },
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  }
  if (method === 'PATCH' && url.pathname.endsWith('/issues/comments/999')) {
    const auth = init?.headers && typeof init.headers === 'object' ? init.headers.authorization : undefined;
    patches.push({ ...JSON.parse(String(init?.body ?? '{}')), auth });
    writeFileSync(${JSON.stringify(logPath)}, JSON.stringify(patches), 'utf8');
    return new Response(JSON.stringify({ id: 999 }), { status: 200, headers: { 'content-type': 'application/json' } });
  }
  return new Response('{}', { status: 404 });
};
`,
        'utf8',
      )

      const normalOut = execFileSync(
        process.execPath,
        [
          '--import',
          pathToFileURL(preloadPath).href,
          replyScript,
          '--config',
          path.join(repoRoot, '.config/aiah-bot.json'),
          '--request-file',
          requestPath,
          '--endpoint',
          'http://127.0.0.1:8402/v1',
        ],
        {
          cwd: tmpDir,
          encoding: 'utf8',
          env: {
            ...process.env,
            GITHUB_REPOSITORY: 'aiahpkg/aiah',
            GITHUB_RUN_ID: '888',
            GITHUB_SERVER_URL: 'https://github.com',
            GITHUB_API_URL: 'https://api.github.test',
            AIAH_BOT_TOKEN: 'aiah-bot-app-token',
            GH_TOKEN: 'test-token',
          },
        },
      )
      expect(normalOut).toContain('updated comment #999')
      const patchedNormal = JSON.parse(readFileSync(logPath, 'utf8')) as Array<{
        body: string
        auth?: string
      }>
      expect(patchedNormal[0]?.auth).toBe('Bearer aiah-bot-app-token')
      expect(patchedNormal[0]?.body).toContain(
        'Defined in handler.ts as handleError.',
      )
      expect(patchedNormal[0]?.body).toContain(
        'https://github.com/aiahpkg/aiah/actions/runs/888',
      )

      const failOut = execFileSync(
        process.execPath,
        [
          '--import',
          pathToFileURL(preloadPath).href,
          replyScript,
          '--config',
          path.join(repoRoot, '.config/aiah-bot.json'),
          '--request-file',
          requestPath,
          '--fail',
          '--reason',
          'Model server crashed.',
        ],
        {
          cwd: tmpDir,
          encoding: 'utf8',
          env: {
            ...process.env,
            GITHUB_REPOSITORY: 'aiahpkg/aiah',
            GITHUB_RUN_ID: '888',
            GITHUB_SERVER_URL: 'https://github.com',
            GITHUB_API_URL: 'https://api.github.test',
            AIAH_BOT_TOKEN: 'aiah-bot-app-token',
            GH_TOKEN: 'test-token',
          },
        },
      )
      expect(failOut).toContain('failure status')
      const patchedFail = JSON.parse(readFileSync(logPath, 'utf8')) as Array<{
        body: string
        auth?: string
      }>
      expect(patchedFail[0]?.auth).toBe('Bearer aiah-bot-app-token')
      expect(patchedFail[0]?.body).toContain('Model server crashed.')
      expect(patchedFail[0]?.body).toContain(
        `<!-- aiah-bot-reply:run=888:sha=${headSha}:mode=failed -->`,
      )
      expect(isBotReplyBody(patchedFail[0]?.body)).toBe(true)
      expect(
        isBotReplyForSha(patchedFail[0]?.body, headSha, 'auto-review'),
      ).toBe(false)
    } finally {
      rmSync(cliTmp, { recursive: true, force: true })
    }
  })

  it('prefers AIAH_BOT_TOKEN over GH_TOKEN and GITHUB_TOKEN in reply/gate token resolution', () => {
    expect(
      resolveBotGitHubToken({
        AIAH_BOT_TOKEN: '  app-installation-token  ',
        GH_TOKEN: 'gh-fallback',
        GITHUB_TOKEN: 'actions-fallback',
      }),
    ).toBe('app-installation-token')
    expect(
      resolveBotGitHubToken({
        AIAH_BOT_TOKEN: '   ',
        GH_TOKEN: 'gh-fallback',
        GITHUB_TOKEN: 'actions-fallback',
      }),
    ).toBe('gh-fallback')
    expect(
      resolveBotGitHubToken({
        AIAH_BOT_TOKEN: '',
        GH_TOKEN: '',
        GITHUB_TOKEN: 'actions-fallback',
      }),
    ).toBe('actions-fallback')
    expect(resolveBotGitHubToken({})).toBe('')

    const cliEnv = readReplyCliEnv({
      GITHUB_REPOSITORY: 'aiahpkg/aiah',
      AIAH_BOT_TOKEN: 'aiah-bot-app-token',
      GH_TOKEN: 'github-actions-token',
      GITHUB_RUN_ID: '42',
    })
    expect(cliEnv.token).toBe('aiah-bot-app-token')
    expect(cliEnv.runUrl).toBe(
      'https://github.com/aiahpkg/aiah/actions/runs/42',
    )
  })

  it('surfaces HTTP 502 error details and retries once on retryable structured output truncation', async () => {
    const summarizeReq: GateRequestPayload = {
      mode: 'interactive',
      command: {
        kind: 'task',
        task: 'summarize',
        prompt: 'Summarize this PR',
        rawRequest: 'summarize',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 44,
      title: 'Structured retry test',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 990,
      baseSha,
      headSha,
    }

    const seenSystems: string[] = []
    let taskCalls = 0
    const taskResult = await generateBotReply({
      cwd: tmpDir,
      request: summarizeReq,
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '701',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/701',
      fetchImpl: async (_url, init) => {
        taskCalls++
        const parsed = JSON.parse(String(init?.body ?? '{}')) as {
          messages: Array<{ role: string; content: string }>
        }
        seenSystems.push(parsed.messages[0]?.content ?? '')
        if (taskCalls === 1) {
          return new Response(
            JSON.stringify({
              error: {
                message: 'Guest did not produce a complete JSON object',
                type: 'invalid_model_output',
              },
            }),
            { status: 502, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    summary: 'Recovered cleanly on concise retry.',
                    keyPoints: ['Added bounded retry'],
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(taskCalls).toBe(2)
    expect(seenSystems[1]).toContain('very concise')
    expect(taskResult.body).toContain('Recovered cleanly on concise retry.')

    const autoReq: GateRequestPayload = {
      ...summarizeReq,
      mode: 'auto-review',
      command: {
        kind: 'review',
        prompt: '',
        rawRequest: 'review',
        truncated: false,
        agentPrefixed: false,
      },
    }
    let autoCalls = 0
    const autoResult = await generateBotReply({
      cwd: tmpDir,
      request: autoReq,
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '702',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/702',
      fetchImpl: async () => {
        autoCalls++
        if (autoCalls === 1) {
          return new Response(
            JSON.stringify({
              error: {
                message: 'Guest reached its output limit before a stop token',
                type: 'incomplete_completion',
              },
            }),
            { status: 502, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    verdict: 'approve',
                    summary: 'Clean change after concise retry.',
                    findings: [],
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(autoCalls).toBe(2)
    expect(autoResult.body).toContain('Clean change after concise retry.')

    // Non-retryable 502 (e.g. guest_error) fails fast and includes detailed server message.
    let failCalls = 0
    await expect(
      generateBotReply({
        cwd: tmpDir,
        request: summarizeReq,
        config,
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '703',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/703',
        fetchImpl: async () => {
          failCalls++
          return new Response(
            JSON.stringify({
              error: {
                message: 'Persistent metal guest failed to boot',
                type: 'guest_error',
              },
            }),
            { status: 502, headers: { 'content-type': 'application/json' } },
          )
        },
      }),
    ).rejects.toThrow(
      'Local model endpoint returned HTTP 502 (guest_error): Persistent metal guest failed to boot',
    )
    expect(failCalls).toBe(1)
  })

  it('notes multi-commit PRs during review and stays silent for single-commit PRs', async () => {
    expect(countPullRequestCommits(tmpDir, baseSha, baseSha)).toBe(0)
    expect(countPullRequestCommits(tmpDir, baseSha, headSha)).toBe(1)
    expect(countPullRequestCommits(tmpDir, baseSha, '0'.repeat(40))).toBe(
      undefined,
    )
    expect(
      formatFinalReply({
        runId: '704a',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/704a',
        headSha,
        prCommitCount: undefined,
        answer: 'LGTM',
        showProofBadge: false,
        maxReplyChars: 4000,
      }),
    ).not.toContain('Keep open PRs to 1 commit')

    git(tmpDir, 'checkout', '-b', 'multi-commit', headSha)
    writeFileSync(
      path.join(tmpDir, 'handler.ts'),
      'export function handleError(err: Error) { return err.message.trim() }\n',
      'utf8',
    )
    git(tmpDir, 'add', '.')
    git(tmpDir, 'commit', '-m', 'fix: trim error message')
    const twoCommitHead = git(tmpDir, 'rev-parse', 'HEAD')
    git(tmpDir, 'checkout', 'main')

    expect(countPullRequestCommits(tmpDir, baseSha, twoCommitHead)).toBe(2)

    const okReviewFetch: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  verdict: 'approve',
                  summary: 'Looks good.',
                  findings: [],
                }),
              },
            },
          ],
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      )

    const singleCommitReply = await generateBotReply({
      cwd: tmpDir,
      request: {
        mode: 'auto-review',
        command: {
          kind: 'review',
          prompt: '',
          rawRequest: 'review',
          truncated: false,
          agentPrefixed: false,
        },
        isPullRequest: true,
        number: 51,
        title: 'Single commit PR',
        actorLogin: 'alice',
        threadKind: 'issue-comment',
        replyCommentId: 991,
        baseSha,
        headSha,
      },
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '704',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/704',
      fetchImpl: okReviewFetch,
    })
    expect(singleCommitReply.body).not.toContain('Keep open PRs to 1 commit')

    const multiCommitReply = await generateBotReply({
      cwd: tmpDir,
      request: {
        mode: 'auto-review',
        command: {
          kind: 'review',
          prompt: '',
          rawRequest: 'review',
          truncated: false,
          agentPrefixed: false,
        },
        isPullRequest: true,
        number: 52,
        title: 'Multi commit PR',
        actorLogin: 'alice',
        threadKind: 'issue-comment',
        replyCommentId: 992,
        baseSha,
        headSha: twoCommitHead,
      },
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '705',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/705',
      fetchImpl: okReviewFetch,
    })
    expect(multiCommitReply.body).toContain(
      'This PR has 2 commits. Keep open PRs to 1 commit',
    )
  })
})
