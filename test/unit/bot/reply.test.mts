import { execFileSync } from 'node:child_process'
import {
  mkdtempSync,
  readFileSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import packageJson from '../../../package.json' with { type: 'json' }
import { loadBotConfig } from '../../../scripts/bot/config.mts'
import type { GateRequestPayload } from '../../../scripts/bot/gate.mts'
import { evaluateGate } from '../../../scripts/bot/gate.mts'
import {
  GitHubClient,
  isBotReplyBody,
  isBotReplyForSha,
  resolveBotGitHubToken,
} from '../../../scripts/bot/github.mts'
import {
  annotateDiffWithLineNumbers,
  autoReviewResponseFormat,
  backtickSingleQuotedCodeIdentifiers,
  BOT_CODE_QUOTING_INSTRUCTION,
  BOT_INLINE_SUGGESTION_INSTRUCTION,
  BOT_MARKDOWN_PROOFREAD_INSTRUCTION,
  BOT_MARKDOWN_STYLE_INSTRUCTION,
  BOT_WRITING_STYLE_INSTRUCTION,
  buildInlineReviewComments,
  collectPullfrogReviewContext,
  collectUpstreamFailures,
  filterExcludedPaths,
  formatAutoReviewOutput,
  formatFailingCiChecksSection,
  formatFinalReply,
  formatStructuredTaskOutput,
  formatSuggestionFence,
  generateBotReply,
  parseAutoReviewOutput,
  parseSingleFileDiffHunks,
  parseSingleFileDiffRightLines,
  postInlineReviewIfPresent,
  readReplyCliEnv,
} from '../../../scripts/bot/reply.mts'
import {
  countPullRequestCommits,
  getRenameSources,
  getReviewFileDiff,
} from '../../../scripts/bot/tools.mts'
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
                line: 1,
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

  it('builds GitHub inline ```suggestion comments, enforces pithy 3rd-grade style prompts, and posts PR reviews cleanly', async () => {
    // formatSuggestionFence preserves leading indentation, strips trailing newline, handles empty deletions,
    // and widens fence length when the suggested Markdown itself contains triple backticks.
    expect(formatSuggestionFence('  return value ?? 30\r\n')).toBe(
      '```suggestion\n  return value ?? 30\n```',
    )
    expect(formatSuggestionFence('')).toBe('```suggestion\n```')
    expect(
      formatSuggestionFence('Run it:\n\n```sh\npnpm run check\n```\n'),
    ).toBe('````suggestion\nRun it:\n\n```sh\npnpm run check\n```\n````')

    // parseSingleFileDiffHunks tracks per-hunk RIGHT-side ranges and skips pure deletions.
    const sampleDiff = [
      'diff --git a/docs/guide.md b/docs/guide.md',
      '--- a/docs/guide.md',
      '+++ b/docs/guide.md',
      '@@ -1,2 +1,3 @@',
      ' # Guide',
      '-Old long text.',
      '+Short line.',
      '+Second line.',
      '@@ -20,2 +21,0 @@',
      '-Deleted line 1',
      '-Deleted line 2',
      '@@ -30 +30 @@',
      '-Old tail',
      '+New tail',
    ].join('\n')
    const hunks = parseSingleFileDiffHunks(sampleDiff)
    expect(hunks).toEqual([
      { start: 1, end: 3 },
      { start: 30, end: 30 },
    ])

    // buildInlineReviewComments maps valid lines, keeps same-hunk multi-line ranges,
    // drops cross-hunk startLine safely, skips out-of-diff lines, and deduplicates.
    const diffMap = new Map([['docs/guide.md', hunks]])
    const built = buildInlineReviewComments(
      [
        {
          severity: 'medium',
          path: 'docs/guide.md',
          symbol: 'Guide',
          startLine: 2,
          line: 3,
          issue: 'Too wordy.',
          suggestion: 'Use short words.',
          suggestedCode: 'Keep it short.\nUse plain words.',
        },
        {
          severity: 'low',
          path: 'docs/guide.md',
          symbol: 'Guide',
          startLine: 2,
          line: 3,
          issue: 'Duplicate location should be skipped.',
          suggestion: 'Skip me.',
        },
        {
          severity: 'low',
          path: 'docs/guide.md',
          symbol: 'Tail',
          startLine: 2,
          line: 30,
          issue: 'Cross-hunk startLine should collapse to line 30.',
          suggestion: 'Keep single line.',
          suggestedCode: 'Clean tail.',
        },
        {
          severity: 'high',
          path: 'docs/guide.md',
          symbol: 'Unchanged',
          line: 15,
          issue: 'Outside diff hunk so cannot be placed inline.',
          suggestion: 'Skip inline.',
        },
      ],
      diffMap,
    )
    expect(built).toEqual([
      {
        path: 'docs/guide.md',
        start_line: 2,
        start_side: 'RIGHT',
        line: 3,
        side: 'RIGHT',
        body: '**[medium]** Too wordy.\n\n```suggestion\nKeep it short.\nUse plain words.\n```',
      },
      {
        path: 'docs/guide.md',
        line: 30,
        side: 'RIGHT',
        body: '**[low]** Cross-hunk startLine should collapse to line 30.\n\n```suggestion\nClean tail.\n```',
      },
    ])

    // Schema requires `line` on findings so structured generation always anchors inline suggestions.
    const schema = autoReviewResponseFormat().json_schema.schema as {
      properties: { findings: { items: { required: string[] } } }
    }
    expect(schema.properties.findings.items.required).toContain('line')

    // Fallback: when `line` is omitted, an explicit `Line <N>` mention in `issue` resolves within hunk bounds
    // and still applies no-op suggestion filtering against right-side diff text.
    const rightLinesMap = new Map([
      ['docs/guide.md', new Map([[30, 'Exact existing line.']])],
    ])
    expect(
      buildInlineReviewComments(
        [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Tail',
            issue: 'Line 30 has a typo.',
            suggestion: 'Fix spelling.',
            suggestedCode: 'Fixed line.',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Tail',
            issue: 'Line 30 repeats existing text.',
            suggestion: 'No change needed.',
            suggestedCode: 'Exact existing line.',
          },
        ],
        diffMap,
        rightLinesMap,
      ),
    ).toEqual([
      {
        path: 'docs/guide.md',
        line: 30,
        side: 'RIGHT',
        body: '**[low]** Line 30 has a typo.\n\n```suggestion\nFixed line.\n```',
      },
    ])
    expect(
      buildInlineReviewComments(
        [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Tail',
            issue: 'Line 30 repeats existing text.',
            suggestion: 'No change needed.',
            suggestedCode: 'Exact existing line.',
          },
        ],
        diffMap,
        rightLinesMap,
      ),
    ).toEqual([
      {
        path: 'docs/guide.md',
        line: 30,
        side: 'RIGHT',
        body: '**[low]** Line 30 repeats existing text.\n\nNo change needed.',
      },
    ])

    // Strips stray leading '+' diff markers from suggestedCode while preserving
    // indentation, Markdown '+ ' bullets, '++' expressions, and no-op filtering.
    const plusDiffMap = new Map([
      ['docs/guide.md', [{ start: 1, end: 5 }]],
      ['src/check.mts', [{ start: 10, end: 14 }]],
    ])
    const plusRightLines = new Map([
      [
        'docs/guide.md',
        new Map([
          [3, 'The CLI runs comands.'],
          [4, 'Plain item'],
        ]),
      ],
      [
        'src/check.mts',
        new Map([
          [10, '    const ok = size >= 0'],
          [11, '    const count = i'],
          [12, '    return ok'],
        ]),
      ],
    ])
    expect(
      buildInlineReviewComments(
        [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Intro',
            line: 3,
            issue: 'Fix typo.',
            suggestion: 'Use commands.',
            suggestedCode: '+The CLI runs commands.',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'List',
            line: 4,
            issue: 'Make it a list item.',
            suggestion: 'Use a list marker.',
            suggestedCode: '+ Plain item',
          },
          {
            severity: 'high',
            path: 'src/check.mts',
            symbol: 'check',
            line: 10,
            issue: 'No-op with stray plus.',
            suggestion: 'Use > 0.',
            suggestedCode: '+    const ok = size >= 0',
          },
          {
            severity: 'medium',
            path: 'src/check.mts',
            symbol: 'check',
            line: 11,
            issue: 'Increment counter.',
            suggestion: 'Use ++i.',
            suggestedCode: '++i',
          },
          {
            severity: 'high',
            path: 'src/check.mts',
            symbol: 'check',
            line: 12,
            issue: 'Return strict result.',
            suggestion: 'Check ok.',
            suggestedCode: '+    return Boolean(ok)',
          },
        ],
        plusDiffMap,
        plusRightLines,
      ),
    ).toEqual([
      {
        path: 'docs/guide.md',
        line: 3,
        side: 'RIGHT',
        body: '**[low]** Fix typo.\n\n```suggestion\nThe CLI runs commands.\n```',
      },
      {
        path: 'docs/guide.md',
        line: 4,
        side: 'RIGHT',
        body: '**[low]** Make it a list item.\n\n```suggestion\n+ Plain item\n```',
      },
      {
        path: 'src/check.mts',
        line: 10,
        side: 'RIGHT',
        body: '**[high]** No-op with stray plus.\n\nUse > 0.',
      },
      {
        path: 'src/check.mts',
        line: 11,
        side: 'RIGHT',
        body: '**[medium]** Increment counter.\n\n```suggestion\n++i\n```',
      },
      {
        path: 'src/check.mts',
        line: 12,
        side: 'RIGHT',
        body: '**[high]** Return strict result.\n\n```suggestion\n    return Boolean(ok)\n```',
      },
    ])
    const summaryWithStrayPlus = formatAutoReviewOutput(
      JSON.stringify({
        verdict: 'comment',
        summary: 'Two quick fixes.',
        findings: [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Intro',
            line: 3,
            issue: 'Fix typo.',
            suggestion: 'Use commands.',
            suggestedCode: '+The CLI runs commands.',
          },
          {
            severity: 'high',
            path: 'src/check.mts',
            symbol: 'check',
            line: 10,
            issue: 'No-op with stray plus.',
            suggestion: 'Use > 0.',
            suggestedCode: '+    const ok = size >= 0',
          },
        ],
      }),
      [],
      ['docs/guide.md', 'src/check.mts'],
      plusRightLines,
    )
    expect(summaryWithStrayPlus).toContain(
      '```suggestion\nThe CLI runs commands.\n```',
    )
    expect(summaryWithStrayPlus).not.toContain('+The CLI runs commands.')
    expect(summaryWithStrayPlus).not.toContain('const ok = size >= 0')

    // Wraps single-quoted function names/identifiers in backticks across inline comments,
    // summary comments, and issue/PR replies while leaving contractions and code blocks intact.
    expect(
      backtickSingleQuotedCodeIdentifiers(
        "Function name uses 'isDiffPrefixedSuggestionLine' which is unclear. Consider 'isSuggestionLineWithDiffPrefix' or function 'parse' (don't change 'high' or `const s = 'keepMe'`).\n```suggestion\nconst fn = 'isDiffPrefixedSuggestionLine'\n```",
      ),
    ).toBe(
      "Function name uses `isDiffPrefixedSuggestionLine` which is unclear. Consider `isSuggestionLineWithDiffPrefix` or function `parse` (don't change 'high' or `const s = 'keepMe'`).\n```suggestion\nconst fn = 'isDiffPrefixedSuggestionLine'\n```",
    )
    expect(
      buildInlineReviewComments(
        [
          {
            severity: 'low',
            path: 'src/check.mts',
            symbol: 'isDiffPrefixedSuggestionLine',
            line: 11,
            issue:
              "Function name uses 'isDiffPrefixedSuggestionLine' which is unclear.",
            suggestion: "Consider 'isSuggestionLineWithDiffPrefix'.",
          },
        ],
        plusDiffMap,
        plusRightLines,
      ),
    ).toEqual([
      {
        path: 'src/check.mts',
        line: 11,
        side: 'RIGHT',
        body: '**[low]** Function name uses `isDiffPrefixedSuggestionLine` which is unclear.\n\nConsider `isSuggestionLineWithDiffPrefix`.',
      },
    ])
    expect(BOT_CODE_QUOTING_INSTRUCTION).toContain('backticks')

    // Drops misaligned single-line suggestedCode copied verbatim from a different diff line.
    const misalignedDiffMap = new Map([
      ['test/reply.test.mts', [{ start: 10, end: 14 }]],
    ])
    const misalignedRightLines = new Map([
      [
        'test/reply.test.mts',
        new Map([
          [10, '    // Strips stray diff markers while keeping indentation'],
          [13, "      ['docs/guide.md', [{ start: 1, end: 5 }]],"],
        ]),
      ],
    ])
    expect(
      buildInlineReviewComments(
        [
          {
            severity: 'low',
            path: 'test/reply.test.mts',
            symbol: 'test',
            line: 10,
            issue: 'Clarify comment.',
            suggestion: 'Rewrite comment.',
            suggestedCode: "['docs/guide.md', [{ start: 1, end: 5 }]],",
          },
        ],
        misalignedDiffMap,
        misalignedRightLines,
      ),
    ).toEqual([
      {
        path: 'test/reply.test.mts',
        line: 10,
        side: 'RIGHT',
        body: '**[low]** Clarify comment.\n\nRewrite comment.',
      },
    ])

    // End-to-end auto-review verifies Metal schema interop with startLine + suggestedCode,
    // pithy 3rd-grade style instructions for reviews & .md changes, and inline PR review posting.
    let capturedAutoSystem = ''
    const autoReq: GateRequestPayload = {
      mode: 'auto-review',
      command: {
        kind: 'review',
        prompt: 'Review',
        rawRequest: 'review',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 88,
      title: 'Add error helper',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 988,
      baseSha,
      headSha,
    }
    const autoOut = await generateBotReply({
      cwd: tmpDir,
      request: autoReq,
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '710',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/710',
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
        capturedAutoSystem = String(validated.messages[0]?.content ?? '')
        const payload = {
          verdict: 'comment',
          summary: 'Small fix needed in handler.',
          findings: [
            {
              severity: 'medium',
              path: 'handler.ts',
              symbol: 'handleError',
              line: 1,
              issue: 'Handle empty message.',
              suggestion: 'Fall back to a short default.',
              suggestedCode:
                "export function handleError(err: Error) { return err.message || 'Unknown error' }",
            },
          ],
        }
        const rawJson = JSON.stringify(payload)
        expect(
          parseAndValidateJsonOutput(rawJson, validated.responseFormat!).parsed,
        ).toEqual(payload)
        return new Response(
          JSON.stringify({ choices: [{ message: { content: rawJson } }] }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })

    expect(capturedAutoSystem).toContain(BOT_WRITING_STYLE_INSTRUCTION)
    expect(capturedAutoSystem).toContain(BOT_MARKDOWN_PROOFREAD_INSTRUCTION)
    expect(capturedAutoSystem).toContain(BOT_MARKDOWN_STYLE_INSTRUCTION)
    expect(capturedAutoSystem).toContain('```suggestion')
    expect(autoOut.body).toContain('```suggestion')
    expect(autoOut.inlineReviewBody).toBeDefined()
    expect(isBotReplyBody(autoOut.inlineReviewBody)).toBe(true)
    const inlineMarker = `<!-- aiah-bot-reply:run=710:sha=${headSha}:mode=auto-review -->`
    expect(autoOut.inlineReviewComments).toEqual([
      {
        path: 'handler.ts',
        line: 1,
        side: 'RIGHT',
        body: `${inlineMarker}\n**[medium]** Handle empty message.\n\n\`\`\`suggestion\nexport function handleError(err: Error) { return err.message || 'Unknown error' }\n\`\`\``,
      },
    ])
    expect(isBotReplyBody(autoOut.inlineReviewComments![0]!.body)).toBe(true)

    // postInlineReviewIfPresent submits a COMMENT PR review with clickable suggestion blocks
    // and degrades cleanly on GitHub API errors.
    const postedReviews: Array<Record<string, unknown>> = []
    const okGh = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'bot-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async (_input, init) => {
        postedReviews.push(
          JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>,
        )
        return new Response(JSON.stringify({ id: 5001 }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      },
    })
    const createdReview = await postInlineReviewIfPresent(
      okGh,
      autoReq,
      autoOut,
    )
    expect(createdReview?.id).toBe(5001)
    expect(postedReviews).toHaveLength(1)
    expect(postedReviews[0]).toMatchObject({
      commit_id: headSha,
      event: 'COMMENT',
      comments: autoOut.inlineReviewComments,
    })

    const warnings: string[] = []
    const failingGh = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'bot-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async () =>
        new Response('Unprocessable Entity', { status: 422 }),
    })
    expect(
      await postInlineReviewIfPresent(failingGh, autoReq, autoOut, msg =>
        warnings.push(msg),
      ),
    ).toBeUndefined()
    expect(warnings[0]).toContain('HTTP 422')

    // Interactive PR prompts also carry the pithy 3rd-grade, .md, and ```suggestion rules.
    let interactiveSystem = ''
    await generateBotReply({
      cwd: tmpDir,
      request: {
        ...autoReq,
        mode: 'interactive',
        command: {
          kind: 'review',
          prompt: 'review README.md',
          rawRequest: 'review README.md',
          truncated: false,
          agentPrefixed: false,
        },
      },
      config,
      endpoint: 'http://127.0.0.1:8402/v1',
      runId: '711',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/711',
      fetchImpl: async (_url, init) => {
        const body = JSON.parse(String(init?.body)) as {
          messages: Array<{ content: string }>
        }
        interactiveSystem = body.messages[0]?.content ?? ''
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: 'Looks clean.' } }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(interactiveSystem).toContain(BOT_WRITING_STYLE_INSTRUCTION)
    expect(interactiveSystem).toContain(BOT_MARKDOWN_PROOFREAD_INSTRUCTION)
    expect(interactiveSystem).toContain(BOT_MARKDOWN_STYLE_INSTRUCTION)
    expect(interactiveSystem).toContain(BOT_INLINE_SUGGESTION_INSTRUCTION)
  })

  it('hardens inline PR suggestions against empty/fenced suggestedCode, webhook self-loops, line-numbered diffs, and renamed files', async () => {
    // 1. annotateDiffWithLineNumbers prefixes RIGHT-side lines with exact line numbers
    //    and leaves deleted/header/pure-deletion/no-newline lines unnumbered.
    const annotated = annotateDiffWithLineNumbers(
      [
        'diff --git a/src/a.mts b/src/a.mts',
        '--- a/src/a.mts',
        '+++ b/src/a.mts',
        '@@ -10,3 +10,4 @@ export function f() {',
        '   const a = 1',
        '-  const b = 2',
        '+  const b = 3',
        '+  const c = 4',
        '\\ No newline at end of file',
        '@@ -20,2 +21,0 @@',
        '-removed 1',
        '-removed 2',
      ].join('\n'),
    )
    expect(annotated).toBe(
      [
        'diff --git a/src/a.mts b/src/a.mts',
        '--- a/src/a.mts',
        '+++ b/src/a.mts',
        '@@ -10,3 +10,4 @@ export function f() {',
        'L10 |   const a = 1',
        '    |-  const b = 2',
        'L11 |+  const b = 3',
        'L12 |+  const c = 4',
        '\\ No newline at end of file',
        '@@ -20,2 +21,0 @@',
        '-removed 1',
        '-removed 2',
      ].join('\n'),
    )

    // 2. Empty/whitespace suggestedCode falls back to text suggestion instead of emitting a delete block;
    //    accidental outer ```ts / ```suggestion wrappers are unwrapped; legitimate ```sh in .md is preserved.
    const parsed = parseAutoReviewOutput(
      JSON.stringify({
        verdict: 'comment',
        summary: 'Found a few small fixes.',
        findings: [
          {
            severity: 'medium',
            path: 'src/a.mts',
            symbol: 'f',
            line: 10,
            issue: 'Null check missing.',
            suggestion: 'Guard against null.',
            suggestedCode: '   \n',
          },
          {
            severity: 'high',
            path: 'src/a.mts',
            symbol: 'f',
            line: 11,
            issue: 'Wrong default.',
            suggestion: 'Use nullish coalescing.',
            suggestedCode: '```ts\n  return value ?? 30\n```',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'CLI',
            line: 2,
            issue: 'Fix command.',
            suggestion: 'Use pnpm run check.',
            suggestedCode: '```sh\npnpm run check\n```',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Intro',
            line: 3,
            issue: 'Keep it short.',
            suggestion: 'Use plain words.',
            suggestedCode:
              '````suggestion\nRun it:\n\n```sh\npnpm test\n```\n````',
          },
        ],
      }),
    )
    expect(parsed?.findings[0]?.suggestedCode).toBeUndefined()
    expect(parsed?.findings[1]?.suggestedCode).toBe('  return value ?? 30')
    expect(parsed?.findings[2]?.suggestedCode).toBe(
      '```sh\npnpm run check\n```',
    )
    expect(parsed?.findings[3]?.suggestedCode).toBe(
      'Run it:\n\n```sh\npnpm test\n```',
    )

    const hunks = new Map([
      ['src/a.mts', [{ start: 10, end: 12 }]],
      ['docs/guide.md', [{ start: 1, end: 5 }]],
    ])
    const comments = buildInlineReviewComments(parsed!.findings, hunks)
    expect(comments).toEqual([
      {
        path: 'src/a.mts',
        line: 10,
        side: 'RIGHT',
        body: '**[medium]** Null check missing.\n\nGuard against null.',
      },
      {
        path: 'src/a.mts',
        line: 11,
        side: 'RIGHT',
        body: '**[high]** Wrong default.\n\n```suggestion\n  return value ?? 30\n```',
      },
      {
        path: 'docs/guide.md',
        line: 2,
        side: 'RIGHT',
        body: '**[low]** Fix command.\n\n````suggestion\n```sh\npnpm run check\n```\n````',
      },
      {
        path: 'docs/guide.md',
        line: 3,
        side: 'RIGHT',
        body: '**[low]** Keep it short.\n\n````suggestion\nRun it:\n\n```sh\npnpm test\n```\n````',
      },
    ])

    // Metal schema rejects empty string for optional suggestedCode (minLength: 1).
    const validatedReq = validateCompletionBody({
      messages: [{ role: 'user', content: 'review' }],
      response_format: autoReviewResponseFormat(),
    })
    expect(() =>
      parseAndValidateJsonOutput(
        JSON.stringify({
          verdict: 'comment',
          summary: 'Check',
          findings: [
            {
              severity: 'low',
              path: 'src/a.mts',
              symbol: 'f',
              line: 1,
              issue: 'Issue',
              suggestion: 'Fix',
              suggestedCode: '',
            },
          ],
        }),
        validatedReq.responseFormat!,
      ),
    ).toThrow()

    // 3. Rename-aware diff + line-number annotations + self-loop guard on inline comments.
    const renameRepo = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-rename-'))
    try {
      git(renameRepo, 'init', '-b', 'main')
      const lines = Array.from(
        { length: 30 },
        (_, i) => `export const v${i + 1} = ${i + 1}`,
      )
      writeFileSync(
        path.join(renameRepo, 'old.ts'),
        lines.join('\n') + '\n',
        'utf8',
      )
      writeFileSync(
        path.join(renameRepo, 'plain.ts'),
        'export const plain = 1\n',
        'utf8',
      )
      git(renameRepo, 'add', '.')
      git(renameRepo, 'commit', '-m', 'base')
      const rBase = git(renameRepo, 'rev-parse', 'HEAD')

      git(renameRepo, 'checkout', '-b', 'rename-pr')
      unlinkSync(path.join(renameRepo, 'old.ts'))
      unlinkSync(path.join(renameRepo, 'plain.ts'))
      lines[15] = 'export const v16 = 999'
      writeFileSync(
        path.join(renameRepo, 'new.ts'),
        lines.join('\n') + '\n',
        'utf8',
      )
      writeFileSync(
        path.join(renameRepo, 'moved.ts'),
        'export const plain = 1\n',
        'utf8',
      )
      git(renameRepo, 'add', '.')
      git(renameRepo, 'commit', '-m', 'rename with single edit')
      const rHead = git(renameRepo, 'rev-parse', 'HEAD')
      git(renameRepo, 'checkout', 'main')

      const renames = getRenameSources(renameRepo, rBase, rHead)
      expect(renames.get('new.ts')).toBe('old.ts')
      expect(renames.get('moved.ts')).toBe('plain.ts')

      let capturedUser = ''
      const out = await generateBotReply({
        cwd: renameRepo,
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
          number: 99,
          title: 'Rename files',
          actorLogin: 'alice',
          threadKind: 'issue-comment',
          replyCommentId: 999,
          baseSha: rBase,
          headSha: rHead,
        },
        config,
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '712',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/712',
        fetchImpl: async (_url, init) => {
          const body = JSON.parse(String(init?.body)) as {
            messages: Array<{ content: string }>
          }
          capturedUser = body.messages[1]?.content ?? ''
          return new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: JSON.stringify({
                      verdict: 'comment',
                      summary: 'Check line 16 in new.ts.',
                      findings: [
                        {
                          severity: 'low',
                          path: 'new.ts',
                          symbol: 'v5',
                          line: 5,
                          issue: 'Untouched line outside GitHub rename hunk.',
                          suggestion: 'Should be skipped inline.',
                          suggestedCode: 'export const v5 = 5',
                        },
                        {
                          severity: 'low',
                          path: 'moved.ts',
                          symbol: 'plain',
                          line: 1,
                          issue: 'Pure rename has no diff hunk.',
                          suggestion: 'Should be skipped inline.',
                          suggestedCode: 'export const plain = 2',
                        },
                        {
                          severity: 'medium',
                          path: 'new.ts',
                          symbol: 'v16',
                          line: 16,
                          issue: 'Use /aiah review hint on magic value.',
                          suggestion: 'Keep 16.',
                          suggestedCode:
                            '// /aiah review note\nexport const v16 = 16',
                        },
                      ],
                    }),
                  },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        },
      })

      // Diff sent to the model carries L16 |+ and does NOT show untouched L1..L5.
      expect(capturedUser).toContain('L16 |+export const v16 = 999')
      expect(capturedUser).not.toContain('L5 |')
      // Only line 16 of new.ts survives inline hunk filtering (line 5 & pure rename moved.ts skipped).
      expect(out.inlineReviewComments).toHaveLength(1)
      expect(out.inlineReviewComments![0]!.path).toBe('new.ts')
      expect(out.inlineReviewComments![0]!.line).toBe(16)
      expect(isBotReplyBody(out.inlineReviewComments![0]!.body)).toBe(true)

      // Feeding the bot's own inline comment (even though its text mentions `/aiah review`)
      // back into evaluateGate as a pull_request_review_comment webhook immediately ignores it
      // with zero GitHub API calls.
      let ghCalls = 0
      const gateDecision = await evaluateGate({
        eventName: 'pull_request_review_comment',
        payload: {
          action: 'created',
          repository: { full_name: 'aiahpkg/aiah', default_branch: 'main' },
          sender: { login: 'alice', type: 'User' },
          pull_request: { number: 99, title: 'Rename files', draft: false },
          comment: {
            id: 7001,
            path: 'new.ts',
            line: 16,
            body: out.inlineReviewComments![0]!.body,
          },
        },
        config,
        github: new GitHubClient({
          repository: 'aiahpkg/aiah',
          token: 'test-token',
          apiBaseUrl: 'https://api.github.test',
          fetchImpl: async () => {
            ghCalls++
            throw new Error('Unexpected GitHub API call on bot self-comment')
          },
        }),
        runId: '713',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/713',
      })
      expect(gateDecision.shouldRun).toBe(false)
      expect(gateDecision.reason).toContain(
        'Ignored comment authored by aiah-bot',
      )
      expect(ghCalls).toBe(0)
    } finally {
      rmSync(renameRepo, { recursive: true, force: true })
    }
  })

  it('wires Markdown (.md) spelling & proofreading inline suggestions, strips diff line-number echoes, and drops no-op suggestion blocks', async () => {
    // 1. parseSingleFileDiffRightLines maps RIGHT-side line numbers to exact text and skips pure deletions.
    const mdDiff = [
      'diff --git a/docs/guide.md b/docs/guide.md',
      '--- a/docs/guide.md',
      '+++ b/docs/guide.md',
      '@@ -1,2 +1,4 @@',
      ' # Guide',
      '-Old text.',
      '+Run pnpm run check befor pushing.',
      '+This line is already clean.',
      '+First wordy line.',
      '@@ -10,2 +12,0 @@',
      '-Removed 1',
      '-Removed 2',
    ].join('\r\n')
    const rightLines = parseSingleFileDiffRightLines(mdDiff)
    expect([...rightLines.entries()]).toEqual([
      [1, '# Guide'],
      [2, 'Run pnpm run check befor pushing.'],
      [3, 'This line is already clean.'],
      [4, 'First wordy line.'],
    ])

    // 2. stripDiffLineNumberPrefixes cleans accidental L<num> |+ and L<num> |  echoes
    //    (including inside ```suggestion wrappers) while leaving mismatched line prefixes untouched.
    const parsedPrefixes = parseAutoReviewOutput(
      JSON.stringify({
        verdict: 'comment',
        summary: 'Fixed typos in docs.',
        findings: [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            line: 2,
            issue: 'Fix spelling of before.',
            suggestion: 'Change befor to before.',
            suggestedCode: 'L2 |+Run pnpm run check before pushing.',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: '',
            startLine: 3,
            line: 4,
            issue: 'Shorten wording.',
            suggestion: 'Use plain words.',
            suggestedCode:
              '```suggestion\nL3 | This line is already clean.\nL4 |+Keep it short.\n```',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Other',
            line: 10,
            issue: 'Preserve literal text when line number does not match.',
            suggestion: 'Keep text.',
            suggestedCode: 'L1 | keep literal',
          },
        ],
      }),
    )
    expect(parsedPrefixes?.findings[0]?.suggestedCode).toBe(
      'Run pnpm run check before pushing.',
    )
    expect(parsedPrefixes?.findings[1]?.suggestedCode).toBe(
      'This line is already clean.\nKeep it short.',
    )
    expect(parsedPrefixes?.findings[2]?.suggestedCode).toBe('L1 | keep literal')

    // 3. End-to-end auto-review on a `.md` PR posts clickable ```suggestion comments for
    //    spelling/proofreading fixes and strips no-op suggestedCode identical to the diff.
    const mdRepo = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-md-'))
    try {
      git(mdRepo, 'init', '-b', 'main')
      writeFileSync(
        path.join(mdRepo, 'docs.md'),
        '# Docs\n\nInitial text.\n',
        'utf8',
      )
      git(mdRepo, 'add', '.')
      git(mdRepo, 'commit', '-m', 'base docs')
      const mdBase = git(mdRepo, 'rev-parse', 'HEAD')

      git(mdRepo, 'checkout', '-b', 'docs-typo')
      writeFileSync(
        path.join(mdRepo, 'docs.md'),
        [
          '# Docs',
          '',
          'Run `pnpm run check` befor you push.',
          'This sentence is already fine.',
          'In order to utilize the tool, run it.',
          '',
        ].join('\n'),
        'utf8',
      )
      git(mdRepo, 'add', '.')
      git(mdRepo, 'commit', '-m', 'docs: add usage guide')
      const mdHead = git(mdRepo, 'rev-parse', 'HEAD')
      git(mdRepo, 'checkout', 'main')

      let capturedSystem = ''
      let capturedUser = ''
      const out = await generateBotReply({
        cwd: mdRepo,
        request: {
          mode: 'auto-review',
          command: {
            kind: 'review',
            prompt:
              'Review this pull request for bugs, regressions, edge cases, and Markdown (.md) spelling or proofreading fixes.',
            rawRequest: 'review',
            truncated: false,
            agentPrefixed: false,
          },
          isPullRequest: true,
          number: 105,
          title: 'docs: add usage guide',
          actorLogin: 'alice',
          threadKind: 'issue-comment',
          replyCommentId: 1005,
          baseSha: mdBase,
          headSha: mdHead,
        },
        config,
        endpoint: 'http://127.0.0.1:8402/v1',
        runId: '720',
        runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/720',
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
          capturedSystem = String(validated.messages[0]?.content ?? '')
          capturedUser = String(validated.messages[1]?.content ?? '')
          const payload = {
            verdict: 'comment',
            summary: 'Found one typo and one wordy line in docs.md.',
            findings: [
              {
                severity: 'low',
                path: 'docs.md',
                symbol: 'Docs',
                line: 3,
                issue: 'Fix typo: "befor" should be "before".',
                suggestion: 'Change "befor" to "before".',
                suggestedCode: 'L3 |+Run `pnpm run check` before you push.',
              },
              {
                severity: 'low',
                path: 'docs.md',
                symbol: 'Docs',
                line: 4,
                issue: 'No-op suggestion should not emit a suggestion fence.',
                suggestion: 'Keep as is.',
                suggestedCode: 'This sentence is already fine.',
              },
              {
                severity: 'low',
                path: 'docs.md',
                symbol: '',
                line: 5,
                issue: 'Use plain words.',
                suggestion: 'Say "To use the tool, run it."',
                suggestedCode: 'To use the tool, run it.',
              },
            ],
          }
          const rawJson = JSON.stringify(payload)
          expect(
            parseAndValidateJsonOutput(rawJson, validated.responseFormat!)
              .parsed,
          ).toEqual(payload)
          return new Response(
            JSON.stringify({ choices: [{ message: { content: rawJson } }] }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        },
      })

      expect(capturedSystem).toContain(BOT_MARKDOWN_PROOFREAD_INSTRUCTION)
      expect(capturedSystem).toContain(BOT_MARKDOWN_STYLE_INSTRUCTION)
      expect(capturedUser).toContain(
        'L3 |+Run `pnpm run check` befor you push.',
      )
      const marker = `<!-- aiah-bot-reply:run=720:sha=${mdHead}:mode=auto-review -->`
      expect(out.inlineReviewComments).toEqual([
        {
          path: 'docs.md',
          line: 3,
          side: 'RIGHT',
          body: `${marker}\n**[low]** Fix typo: "befor" should be "before".\n\n\`\`\`suggestion\nRun \`pnpm run check\` before you push.\n\`\`\``,
        },
        {
          path: 'docs.md',
          line: 4,
          side: 'RIGHT',
          body: `${marker}\n**[low]** No-op suggestion should not emit a suggestion fence.\n\nKeep as is.`,
        },
        {
          path: 'docs.md',
          line: 5,
          side: 'RIGHT',
          body: `${marker}\n**[low]** Use plain words.\n\n\`\`\`suggestion\nTo use the tool, run it.\n\`\`\``,
        },
      ])
      // Top-level summary comment also strips the no-op suggestion fence while keeping real fixes.
      expect(out.body).toContain(
        '```suggestion\nRun `pnpm run check` before you push.\n```',
      )
      expect(out.body).toContain('```suggestion\nTo use the tool, run it.\n```')
      expect(out.body).not.toContain(
        '```suggestion\nThis sentence is already fine.\n```',
      )
    } finally {
      rmSync(mdRepo, { recursive: true, force: true })
    }
  })

  it('preserves intentional Markdown blank lines, strips trimmed L<num> | prefixes, guards cross-hunk multi-line suggestions, and keeps trailing blank diff context lines', () => {
    // 1. Multi-line Markdown suggestions ending with an intentional blank line are not double-stripped,
    //    and trimmed blank context prefixes ("L2 |") are cleanly removed.
    const parsed = parseAutoReviewOutput(
      JSON.stringify({
        verdict: 'comment',
        summary: 'Blank-line and prefix edge cases.',
        findings: [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            startLine: 1,
            line: 2,
            issue: 'Keep blank line after heading (prefixed).',
            suggestion: 'Preserve blank line.',
            suggestedCode: 'L1 |+# Guide\nL2 |+',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            startLine: 1,
            line: 2,
            issue: 'Keep blank line after heading (fenced).',
            suggestion: 'Preserve blank line.',
            suggestedCode: '```suggestion\n# Guide\n\n```',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            startLine: 1,
            line: 2,
            issue: 'Keep blank line after heading (trailing newline).',
            suggestion: 'Preserve blank line.',
            suggestedCode: '# Guide\n\n',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            startLine: 1,
            line: 3,
            issue: 'Strip trimmed blank context line prefix.',
            suggestion: 'Fix typo.',
            suggestedCode: 'L1 |+# Guide\nL2 |\nL3 |+Fixed typo.',
          },
        ],
      }),
    )
    expect(parsed?.findings[0]?.suggestedCode).toBe('# Guide\n')
    expect(parsed?.findings[1]?.suggestedCode).toBe('# Guide\n')
    expect(parsed?.findings[2]?.suggestedCode).toBe('# Guide\n')
    expect(parsed?.findings[3]?.suggestedCode).toBe('# Guide\n\nFixed typo.')

    // 2. isNoOpSuggestedCode distinguishes adding a trailing blank line vs matching an existing blank line,
    //    and rendering preserves the trailing blank line inside the ```suggestion block.
    const hunks = new Map([
      [
        'docs/guide.md',
        [
          { start: 1, end: 3 },
          { start: 20, end: 20 },
        ],
      ],
    ])
    const rightLines = new Map([
      [
        'docs/guide.md',
        new Map([
          [1, '# Guide'],
          [2, ''],
          [3, 'Old typo.'],
          [20, 'Tail line.'],
        ]),
      ],
    ])
    const built = buildInlineReviewComments(
      [
        {
          severity: 'low',
          path: 'docs/guide.md',
          symbol: 'Guide',
          line: 1,
          issue: 'Add blank line after heading.',
          suggestion: 'Add blank line.',
          suggestedCode: '# Guide\n',
        },
        {
          severity: 'low',
          path: 'docs/guide.md',
          symbol: 'Guide',
          startLine: 1,
          line: 2,
          issue: 'Identical heading + blank line is a no-op.',
          suggestion: 'Keep as is.',
          suggestedCode: '# Guide\n',
        },
        {
          severity: 'medium',
          path: 'docs/guide.md',
          symbol: 'Tail',
          startLine: 2,
          line: 20,
          issue: 'Cross-hunk multi-line replacement must fall back to text.',
          suggestion: 'Edit lines 2 through 20 manually.',
          suggestedCode: 'Line 2\nLine 20',
        },
      ],
      hunks,
      rightLines,
    )
    expect(built).toEqual([
      {
        path: 'docs/guide.md',
        line: 1,
        side: 'RIGHT',
        body: '**[low]** Add blank line after heading.\n\n```suggestion\n# Guide\n\n```',
      },
      {
        path: 'docs/guide.md',
        start_line: 1,
        start_side: 'RIGHT',
        line: 2,
        side: 'RIGHT',
        body: '**[low]** Identical heading + blank line is a no-op.\n\nKeep as is.',
      },
      {
        path: 'docs/guide.md',
        line: 20,
        side: 'RIGHT',
        body: '**[medium]** Cross-hunk multi-line replacement must fall back to text.\n\nEdit lines 2 through 20 manually.',
      },
    ])

    // Summary output also preserves the trailing blank line and suppresses the 2-line blank no-op.
    const summary = formatAutoReviewOutput(
      JSON.stringify({
        verdict: 'comment',
        summary: 'Blank line check.',
        findings: [
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            line: 1,
            issue: 'Add blank line.',
            suggestion: 'Insert blank line.',
            suggestedCode: '# Guide\n\n',
          },
          {
            severity: 'low',
            path: 'docs/guide.md',
            symbol: 'Guide',
            startLine: 1,
            line: 2,
            issue: 'Same two lines.',
            suggestion: 'No change.',
            suggestedCode: '# Guide\n\n',
          },
        ],
      }),
      [],
      ['docs/guide.md'],
      rightLines,
    )
    expect(summary).toContain('```suggestion\n# Guide\n\n```')
    expect(summary.match(/```suggestion/g)).toHaveLength(1)

    // 3. getReviewFileDiff preserves a trailing blank context line (" ") at the end of a diff hunk.
    const blankRepo = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-blank-'))
    try {
      git(blankRepo, 'init', '-b', 'main')
      writeFileSync(
        path.join(blankRepo, 'note.md'),
        '# Note\n\nOld text.\n\n',
        'utf8',
      )
      git(blankRepo, 'add', '.')
      git(blankRepo, 'commit', '-m', 'base')
      const bBase = git(blankRepo, 'rev-parse', 'HEAD')
      git(blankRepo, 'checkout', '-b', 'edit-note')
      writeFileSync(
        path.join(blankRepo, 'note.md'),
        '# Note\n\nNew text.\n\n',
        'utf8',
      )
      git(blankRepo, 'add', '.')
      git(blankRepo, 'commit', '-m', 'edit')
      const bHead = git(blankRepo, 'rev-parse', 'HEAD')
      git(blankRepo, 'checkout', 'main')

      const diffRes = getReviewFileDiff(
        {
          cwd: blankRepo,
          baseSha: bBase,
          headSha: bHead,
          isPullRequest: true,
          config,
        },
        'note.md',
      )
      expect(diffRes.ok).toBe(true)
      const parsedLines = parseSingleFileDiffRightLines(diffRes.output)
      expect([...parsedLines.entries()]).toEqual([
        [1, '# Note'],
        [2, ''],
        [3, 'New text.'],
        [4, ''],
      ])
    } finally {
      rmSync(blankRepo, { recursive: true, force: true })
    }
  })

  it('deterministically blocks auto-review approve when any non-bot CI check run fails (including mid-run failures) and diagnoses ci-failure workflow_run events', async () => {
    // 1. Direct formatter guardrail: even if model returns verdict "approve" with zero findings,
    // failing non-bot CI check runs deterministically force "request-changes" and render annotations.
    const failingStatus = {
      headSha,
      failing: [
        {
          id: 301,
          name: 'Check (shard 2/4)',
          status: 'completed',
          conclusion: 'failure',
          htmlUrl: 'https://github.com/aiahpkg/aiah/actions/runs/900/job/301',
          outputTitle: '3 tests failed',
        },
        {
          id: 302,
          name: 'Check (shard 3/4)',
          status: 'completed',
          conclusion: 'failure',
          htmlUrl: 'https://github.com/aiahpkg/aiah/actions/runs/900/job/302',
        },
      ],
      pending: [],
      passed: [],
      skippedBotChecks: 1,
      annotationsByCheckRunId: {
        301: [
          {
            path: 'handler.ts',
            startLine: 1,
            endLine: 1,
            annotationLevel: 'failure',
            title: 'TypeError',
            message: 'Cannot read properties of undefined',
          },
        ],
      },
    }
    const guarded = formatAutoReviewOutput(
      JSON.stringify({
        verdict: 'approve',
        summary: 'Looks clean to me.',
        findings: [],
      }),
      [],
      ['handler.ts'],
      undefined,
      failingStatus,
    )
    expect(guarded).toContain('### Failing CI checks')
    expect(guarded).toContain(
      '[Check (shard 2/4)](https://github.com/aiahpkg/aiah/actions/runs/900/job/301)',
    )
    expect(guarded).toContain(
      '`handler.ts:1` (failure): TypeError: Cannot read properties of undefined',
    )
    expect(guarded).toContain('### Automated review (`request-changes`)')
    expect(guarded).not.toContain('### Automated review (`approve`)')
    expect(guarded).toContain(
      'Changed verdict from `approve` to `request-changes` because 2 non-bot CI check(s) failed',
    )

    // 2. Race-window guardrail: check runs are in_progress before inference, then FAIL during inference.
    // Re-checking after inference must still flip verdict from approve -> request-changes.
    let checkRunPollCount = 0
    const raceGithub = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        if (url.pathname.endsWith(`/commits/${headSha}/check-runs`)) {
          checkRunPollCount++
          const isSecondPoll = checkRunPollCount >= 2
          return new Response(
            JSON.stringify({
              total_count: 2,
              check_runs: [
                {
                  id: 500,
                  name: 'Generate and post reply',
                  status: 'in_progress',
                  conclusion: null,
                  details_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/777/job/500',
                  app: { slug: 'github-actions' },
                },
                {
                  id: 601,
                  name: 'Check (shard 4/4)',
                  status: isSecondPoll ? 'completed' : 'in_progress',
                  conclusion: isSecondPoll ? 'failure' : null,
                  html_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/901/job/601',
                  app: { slug: 'github-actions' },
                  output: { annotations_count: isSecondPoll ? 1 : 0 },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/check-runs/601/annotations')) {
          return new Response(
            JSON.stringify([
              {
                path: 'handler.ts',
                start_line: 1,
                end_line: 1,
                annotation_level: 'failure',
                message: 'handleError throws on null input',
              },
            ]),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/pulls/25')) {
          return new Response(
            JSON.stringify({
              state: 'open',
              draft: false,
              title: 'Add handler',
              body: '',
              base: {
                sha: baseSha,
                ref: 'main',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
              head: {
                sha: headSha,
                ref: 'feat',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({ message: 'Not Found' }), {
          status: 404,
        })
      },
    })
    const autoReq: GateRequestPayload = {
      mode: 'auto-review',
      command: {
        kind: 'review',
        prompt: 'Review PR',
        rawRequest: 'review',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 25,
      title: 'Add handler',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 1200,
      baseSha,
      headSha,
    }
    const raceOut = await generateBotReply({
      cwd: tmpDir,
      request: autoReq,
      config,
      endpoint: 'http://127.0.0.1:8080',
      github: raceGithub,
      runId: '777',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/777',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    verdict: 'approve',
                    summary: 'Change looks good.',
                    findings: [],
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
    })
    expect(checkRunPollCount).toBe(2)
    expect(raceOut.body).toContain('### Failing CI checks')
    expect(raceOut.body).toContain('Check (shard 4/4)')
    expect(raceOut.body).toContain('handleError throws on null input')
    expect(raceOut.body).toContain('### Automated review (`request-changes`)')
    expect(raceOut.body).not.toContain('### Automated review (`approve`)')

    // 3. Pending non-bot check runs with 0 failures add a note without falsely flagging failure.
    const pendingGithub = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        if (url.pathname.endsWith(`/commits/${headSha}/check-runs`)) {
          return new Response(
            JSON.stringify({
              total_count: 1,
              check_runs: [
                {
                  id: 701,
                  name: 'Check (shard 2/4)',
                  status: 'in_progress',
                  conclusion: null,
                  app: { slug: 'github-actions' },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/pulls/25')) {
          return new Response(
            JSON.stringify({
              state: 'open',
              draft: false,
              title: 'Add handler',
              body: '',
              base: {
                sha: baseSha,
                ref: 'main',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
              head: {
                sha: headSha,
                ref: 'feat',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({}), { status: 200 })
      },
    })
    const pendingOut = await generateBotReply({
      cwd: tmpDir,
      request: autoReq,
      config,
      endpoint: 'http://127.0.0.1:8080',
      github: pendingGithub,
      runId: '778',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/778',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    verdict: 'approve',
                    summary: 'Clean diff.',
                    findings: [],
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
    })
    expect(pendingOut.body).toContain('1 CI check(s) are still running')
    expect(pendingOut.body).toContain('### Automated review (`approve`)')
    expect(pendingOut.body).not.toContain('### Failing CI checks')

    // 4. ci-failure workflow_run mode reports failing checks, annotations, failed job log tails, and model diagnosis.
    let capturedPrompt = ''
    const ciFailureGithub = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        if (url.pathname.endsWith(`/commits/${headSha}/check-runs`)) {
          return new Response(
            JSON.stringify({
              total_count: 1,
              check_runs: [
                {
                  id: 801,
                  name: 'Check (shard 3/4)',
                  status: 'completed',
                  conclusion: 'failure',
                  html_url:
                    'https://github.com/aiahpkg/aiah/actions/runs/950/job/801',
                  app: { slug: 'github-actions' },
                  output: {
                    title: 'Shard 3 failed',
                    annotations_count: 1,
                  },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/check-runs/801/annotations')) {
          return new Response(
            JSON.stringify([
              {
                path: 'handler.ts',
                start_line: 1,
                end_line: 1,
                annotation_level: 'failure',
                message: 'Expected string return',
              },
            ]),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/actions/runs')) {
          return new Response(
            JSON.stringify({ workflow_runs: [{ id: 950 }] }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/actions/runs/950/jobs')) {
          return new Response(
            JSON.stringify({
              jobs: [
                {
                  id: 801,
                  name: 'Check (shard 3/4)',
                  status: 'completed',
                  conclusion: 'failure',
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/actions/jobs/801/logs')) {
          return new Response(
            'FAIL handler.test.ts\nAssertionError: expected string return\n',
            { status: 200, headers: { 'content-type': 'text/plain' } },
          )
        }
        if (url.pathname.endsWith('/pulls/25')) {
          return new Response(
            JSON.stringify({
              state: 'open',
              draft: false,
              title: 'Add handler',
              body: '',
              base: {
                sha: baseSha,
                ref: 'main',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
              head: {
                sha: headSha,
                ref: 'feat',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({ message: 'Not Found' }), {
          status: 404,
        })
      },
    })
    const ciFailureReq: GateRequestPayload = {
      mode: 'ci-failure',
      command: {
        kind: 'question',
        prompt: 'Diagnose why workflow "CI" failed.',
        rawRequest: 'ci-failure: CI (failure)',
        truncated: false,
        agentPrefixed: false,
      },
      isPullRequest: true,
      number: 25,
      title: 'Add handler',
      actorLogin: 'alice',
      threadKind: 'issue-comment',
      replyCommentId: 1201,
      baseSha,
      headSha,
      workflowRun: {
        runId: 950,
        workflowName: 'CI',
        conclusion: 'failure',
        headSha,
        htmlUrl: 'https://github.com/aiahpkg/aiah/actions/runs/950',
      },
    }
    const ciFailureOut = await generateBotReply({
      cwd: tmpDir,
      request: ciFailureReq,
      config,
      endpoint: 'http://127.0.0.1:8080',
      github: ciFailureGithub,
      runId: '779',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/779',
      fetchImpl: async (_url, init) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          messages?: Array<{ content?: string }>
        }
        capturedPrompt = (body.messages ?? [])
          .map(m => m.content ?? '')
          .join('\n')
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content:
                    '`handler.ts` needs to guard null errors before reading `err.message`.',
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(capturedPrompt).toContain('Failed workflow run: CI')
    expect(capturedPrompt).toContain('AssertionError: expected string return')
    expect(ciFailureOut.body).toContain(':mode=ci-failure -->')
    expect(ciFailureOut.body).toContain('### Failing CI checks')
    expect(ciFailureOut.body).toContain(
      'Workflow **CI** finished with `failure` ([workflow run](https://github.com/aiahpkg/aiah/actions/runs/950))',
    )
    expect(ciFailureOut.body).toContain(
      '`handler.ts:1` (failure): Expected string return',
    )
    expect(ciFailureOut.body).toContain('### CI failure diagnosis')
    expect(ciFailureOut.body).toContain(
      '`handler.ts` needs to guard null errors before reading `err.message`.',
    )

    // 5. Fallback formatting when workflow_run failed but latest check runs show no active failures.
    const clearedSection = formatFailingCiChecksSection(
      {
        headSha,
        failing: [],
        pending: [],
        passed: [],
        skippedBotChecks: 0,
        annotationsByCheckRunId: {},
      },
      ciFailureReq.workflowRun,
    )
    expect(clearedSection).toContain('### Failing CI checks')
    expect(clearedSection).toContain('No failing non-bot check runs')

    // 6. Guardrail callout also explains comment -> request-changes escalation when CI fails.
    const commentEscalated = formatAutoReviewOutput(
      JSON.stringify({
        verdict: 'comment',
        summary: 'Minor note.',
        findings: [],
      }),
      [],
      ['handler.ts'],
      undefined,
      failingStatus,
    )
    expect(commentEscalated).toContain(
      '### Automated review (`request-changes`)',
    )
    expect(commentEscalated).toContain(
      'Changed verdict from `comment` to `request-changes` because 2 non-bot CI check(s) failed',
    )

    // 7. When 1 shard already failed AND another shard was pending before inference,
    // post-inference refresh still runs and captures the 2nd shard that failed mid-run.
    let partialPollCount = 0
    const partialRaceGithub = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        if (url.pathname.endsWith(`/commits/${headSha}/check-runs`)) {
          partialPollCount++
          const isSecond = partialPollCount >= 2
          return new Response(
            JSON.stringify({
              total_count: 2,
              check_runs: [
                {
                  id: 611,
                  name: 'Check (shard 2/4)',
                  status: 'completed',
                  conclusion: 'failure',
                  app: { slug: 'github-actions' },
                  output: { annotations_count: 0 },
                },
                {
                  id: 612,
                  name: 'Check (shard 3/4)',
                  status: isSecond ? 'completed' : 'in_progress',
                  conclusion: isSecond ? 'failure' : null,
                  app: { slug: 'github-actions' },
                  output: { annotations_count: 0 },
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/pulls/25')) {
          return new Response(
            JSON.stringify({
              state: 'open',
              draft: false,
              title: 'Add handler',
              body: '',
              base: {
                sha: baseSha,
                ref: 'main',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
              head: {
                sha: headSha,
                ref: 'feat',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({}), { status: 200 })
      },
    })
    const partialRaceOut = await generateBotReply({
      cwd: tmpDir,
      request: autoReq,
      config,
      endpoint: 'http://127.0.0.1:8080',
      github: partialRaceGithub,
      runId: '780',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/780',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    verdict: 'approve',
                    summary: 'Clean diff.',
                    findings: [],
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
    })
    expect(partialPollCount).toBe(2)
    expect(partialRaceOut.body).toContain('Check (shard 2/4)')
    expect(partialRaceOut.body).toContain('Check (shard 3/4)')
    expect(partialRaceOut.body).toContain(
      'because 2 non-bot CI check(s) failed',
    )

    // 8. ci-failure log collection directly queries workflowRun.runId (capturing 3 failing shards,
    // skipping bot jobs, and never calling /actions/runs?head_sha=...).
    let listedAllRuns = false
    let multiShardPrompt = ''
    const directRunGithub = new GitHubClient({
      repository: 'aiahpkg/aiah',
      token: 'test-token',
      apiBaseUrl: 'https://api.github.test',
      fetchImpl: async input => {
        const url = new URL(String(input))
        if (url.pathname.endsWith('/actions/runs')) {
          listedAllRuns = true
          return new Response(JSON.stringify({ workflow_runs: [] }), {
            status: 200,
          })
        }
        if (url.pathname.endsWith('/actions/runs/950/jobs')) {
          return new Response(
            JSON.stringify({
              jobs: [
                {
                  id: 901,
                  name: 'Check (shard 1/4)',
                  status: 'completed',
                  conclusion: 'failure',
                },
                {
                  id: 902,
                  name: 'Check (shard 2/4)',
                  status: 'completed',
                  conclusion: 'failure',
                },
                {
                  id: 903,
                  name: 'Check (shard 3/4)',
                  status: 'completed',
                  conclusion: 'failure',
                },
              ],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        if (url.pathname.endsWith('/actions/jobs/901/logs')) {
          return new Response('FAIL shard-1-err\n', { status: 200 })
        }
        if (url.pathname.endsWith('/actions/jobs/902/logs')) {
          return new Response('FAIL shard-2-err\n', { status: 200 })
        }
        if (url.pathname.endsWith('/actions/jobs/903/logs')) {
          return new Response('FAIL shard-3-err\n', { status: 200 })
        }
        if (url.pathname.endsWith(`/commits/${headSha}/check-runs`)) {
          return new Response(
            JSON.stringify({ total_count: 0, check_runs: [] }),
            { status: 200 },
          )
        }
        if (url.pathname.endsWith('/pulls/25')) {
          return new Response(
            JSON.stringify({
              state: 'open',
              draft: false,
              title: 'Add handler',
              body: '',
              base: {
                sha: baseSha,
                ref: 'main',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
              head: {
                sha: headSha,
                ref: 'feat',
                repo: { id: 1, full_name: 'aiahpkg/aiah' },
              },
            }),
            { status: 200 },
          )
        }
        return new Response(JSON.stringify({}), { status: 404 })
      },
    })
    await generateBotReply({
      cwd: tmpDir,
      request: ciFailureReq,
      config,
      endpoint: 'http://127.0.0.1:8080',
      github: directRunGithub,
      runId: '781',
      runUrl: 'https://github.com/aiahpkg/aiah/actions/runs/781',
      fetchImpl: async (_url, init) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          messages?: Array<{ content?: string }>
        }
        multiShardPrompt = (body.messages ?? [])
          .map(m => m.content ?? '')
          .join('\n')
        return new Response(
          JSON.stringify({
            choices: [{ message: { content: 'Fix all 3 shards.' } }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        )
      },
    })
    expect(listedAllRuns).toBe(false)
    expect(multiShardPrompt).toContain('FAIL shard-1-err')
    expect(multiShardPrompt).toContain('FAIL shard-2-err')
    expect(multiShardPrompt).toContain('FAIL shard-3-err')
  })
})
