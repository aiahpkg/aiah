import { execFileSync } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  dependencyItems,
  escapeHtml,
  filterAndFormatProseFindings,
  main as reviewMain,
  patchedPackageNames,
  PROSE_REVIEW_RESPONSE_FORMAT,
  proseItems,
  reviewItems,
} from '../../../scripts/automation/review.mts'
import {
  parseAndValidateJsonOutput,
  validateCompletionBody,
} from '../../../scripts/boot/metal/serve/schema.mts'
import { extractIncludes } from '../../../scripts/smolmaxxing/extract-includes.mts'
import { checkGemmaResponse } from '../../scripts/gemma-response.mts'

const tempDirs: string[] = []

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()
    if (dir) {
      rmSync(dir, { recursive: true, force: true })
    }
  }
})

describe('scripts/automation/review.mts', () => {
  it('extracts scoped and unscoped patched package names and escapes HTML', () => {
    expect(
      [
        ...patchedPackageNames({
          '@scope/pkg@1.2.3': 'patches/a.patch',
          'brace-expansion@2.0.1': 'patches/b.patch',
          plain: 'patches/c.patch',
        }),
      ].toSorted(),
    ).toEqual(['@scope/pkg', 'brace-expansion', 'plain'])
    expect(escapeHtml(`<a href="x">&'test'</a>`)).toBe(
      '&lt;a href=&quot;x&quot;&gt;&amp;&#x27;test&#x27;&lt;/a&gt;',
    )
  })

  it('discovers dependency updates, probes brace-expansion, and chunks by 4', () => {
    const dir = makeTempDir('aiah-auto-review-')
    const summaryPath = join(dir, 'summary.md')
    const logs: string[] = []
    const tazeCalls: string[][] = []

    const batches = dependencyItems({
      env: { GITHUB_STEP_SUMMARY: summaryPath },
      now: () => Date.parse('2026-12-10T00:00:00Z'),
      log: msg => {
        logs.push(msg)
      },
      runCommand: (cmd, args) => {
        if (
          cmd === 'pnpm' &&
          args[0] === 'config' &&
          args[2] === 'minimumReleaseAge'
        ) {
          return '4320\n'
        }
        if (
          cmd === 'pnpm' &&
          args[0] === 'config' &&
          args[2] === 'patchedDependencies'
        ) {
          return JSON.stringify({
            'brace-expansion@2.0.1': 'patches/brace.patch',
            'vitest@5.0.0': 'patches/vitest.patch',
          })
        }
        tazeCalls.push([...args])
        if (args.includes('--include')) {
          return JSON.stringify({
            packages: [
              {
                resolved: [
                  {
                    name: 'brace-expansion',
                    currentVersion: '2.0.1',
                    targetVersion: '2.0.2',
                    targetVersionTime: '2026-12-01T00:00:00Z',
                    update: true,
                  },
                ],
              },
            ],
          })
        }
        return JSON.stringify({
          packages: [
            {
              resolved: [1, 2, 3, 4].map(n => ({
                name: `pkg-${n}`,
                currentVersion: '1.0.0',
                targetVersion: '1.0.1',
                targetVersionTime: '2026-12-05T00:00:00Z',
                update: true,
              })),
            },
          ],
        })
      },
      runSubprocess: () => ({ status: 0, stdout: 'ok', stderr: '' }),
    })

    expect(tazeCalls).toHaveLength(2)
    expect(logs[0]).toContain('@vitest/*')
    expect(batches).toHaveLength(2)
    expect(batches[0]?.[0]).toBe('Dependency updates')
    expect(batches[0]?.[1].split('\n')).toHaveLength(4)
    expect(batches[1]?.[1]).toContain(
      'brace-expansion 2.0.1 -> 2.0.2 (9 days since publication)',
    )
    const summary = readFileSync(summaryPath, 'utf8')
    expect(summary).toContain('Packages held for patch review')
    expect(summary).toContain(
      'Unpatched brace-expansion 2.0.2: contract passed',
    )
  })

  it('discovers prose diff chunks and reviews prose + dependencies via main()', async () => {
    const dir = makeTempDir('aiah-prose-review-')
    const itemsFile = join(dir, 'items.json')
    const outputFile = join(dir, 'output.txt')
    const summaryFile = join(dir, 'summary.md')

    const discovered = proseItems('abc', 'def', {
      runCommand: (_cmd, args) => {
        if (args.includes('--name-only')) {
          return 'docs/a.md\0src/code.ts\0notes.TXT\0'
        }
        return 'diff --git a/x b/x\n@@ -1,0 +1,2 @@\n+Hello world\n+   \n+Second line\n'
      },
    })
    expect(discovered).toEqual([
      ['docs/a.md', 'Hello world\nSecond line'],
      ['notes.TXT', 'Hello world\nSecond line'],
    ])

    await reviewMain(['discover', 'prose', itemsFile, 'abc', 'def'], {
      env: { GITHUB_OUTPUT: outputFile },
      log: () => {},
      runCommand: (_cmd, args) =>
        args.includes('--name-only')
          ? 'docs/a.md\0'
          : 'diff\n@@ -0,0 +1 @@\n+Line one\n',
    })
    expect(readFileSync(outputFile, 'utf8')).toBe('work=true\n')

    await reviewItems(
      [['docs/a.md', 'Line one']],
      'http://127.0.0.1:8080/v1',
      summaryFile,
      'prose',
      {
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              choices: [{ message: { content: 'Looks <good>.' } }],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
      },
    )
    expect(readFileSync(summaryFile, 'utf8')).toContain(
      '<h3>docs/a.md</h3>\n<pre>Looks &lt;good&gt;.</pre>\n',
    )

    // Structured prose review extracts JSON findings and deterministically drops hallucinated quotes and no-ops.
    const sourceProse = 'Run pnpm run check befor pushing to main.'
    const structuredJson = JSON.stringify({
      findings: [
        {
          category: 'typo',
          quote: 'befor pushing',
          correction: 'before pushing',
          reason: 'Fix spelling of before.',
        },
        {
          category: 'typo',
          quote: 'nonexistent hallucinated phrase',
          correction: 'something else',
          reason: 'Must be dropped because quote is absent from source.',
        },
        {
          category: 'clarity',
          quote: 'pnpm run check',
          correction: 'pnpm run check',
          reason: 'No-op must be dropped.',
        },
      ],
    })
    const validatedReq = validateCompletionBody({
      model: 'llama-server',
      messages: [{ role: 'user', content: sourceProse }],
      temperature: 0,
      top_k: 1,
      max_tokens: 400,
      response_format: PROSE_REVIEW_RESPONSE_FORMAT,
    })
    expect(
      parseAndValidateJsonOutput(structuredJson, validatedReq.responseFormat!)
        .parsed,
    ).toBeDefined()

    const filtered = filterAndFormatProseFindings(structuredJson, sourceProse)
    expect(filtered).toContain('[typo] "befor pushing" -> "before pushing"')
    expect(filtered).not.toContain('nonexistent hallucinated phrase')
    expect(filtered).not.toContain('No-op')

    // Markdown-fenced JSON, whitespace-only no-ops, and duplicate findings are normalized deterministically.
    const fencedAndDuped =
      '```json\n' +
      JSON.stringify({
        findings: [
          {
            category: 'typo',
            quote: 'befor pushing',
            correction: 'before pushing',
            reason: 'Fix spelling.',
          },
          {
            category: 'typo',
            quote: 'befor   pushing',
            correction: 'before pushing',
            reason: 'Duplicate entry.',
          },
          {
            category: 'clarity',
            quote: 'pnpm run check',
            correction: 'pnpm  run  check',
            reason: 'Whitespace-only no-op.',
          },
        ],
      }) +
      '\n```'
    const normalizedFiltered = filterAndFormatProseFindings(
      fencedAndDuped,
      sourceProse,
    )
    expect(normalizedFiltered.split('\n')).toHaveLength(1)
    expect(normalizedFiltered).toContain(
      '[typo] "befor pushing" -> "before pushing"',
    )
    expect(
      filterAndFormatProseFindings(
        JSON.stringify({ findings: [] }),
        sourceProse,
      ),
    ).toBe('No concrete prose corrections needed.')
  })

  it('requests 1024 max_tokens for prose review and retries once on HTTP 502 invalid_model_output', async () => {
    const dir = makeTempDir('aiah-prose-retry-')
    const summaryPath = join(dir, 'summary.md')
    const seenBodies: Array<{
      max_tokens: number
      messages: Array<{ role: string; content: string }>
    }> = []
    let calls = 0

    await reviewItems(
      [['docs/guide.md', 'Run pnpm run check befor pushing.']],
      'http://127.0.0.1:8080/v1',
      summaryPath,
      'prose',
      {
        fetchImpl: async (_url, init) => {
          calls++
          seenBodies.push(
            JSON.parse(String(init?.body ?? '{}')) as {
              max_tokens: number
              messages: Array<{ role: string; content: string }>
            },
          )
          if (calls === 1) {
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
                      findings: [
                        {
                          category: 'typo',
                          quote: 'befor pushing',
                          correction: 'before pushing',
                          reason: 'Spelling.',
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
      },
    )

    expect(calls).toBe(2)
    expect(seenBodies[0]?.max_tokens).toBe(1024)
    expect(seenBodies[1]?.max_tokens).toBe(1024)
    expect(seenBodies[1]?.messages[0]?.content).toContain('very concise')
    expect(readFileSync(summaryPath, 'utf8')).toContain(
      '&quot;befor pushing&quot; -&gt; &quot;before pushing&quot;',
    )
  })
})

describe('scripts/smolmaxxing/extract-includes.mts', () => {
  it('extracts staged .inc files and tvbox C++ blocks into includes directory', () => {
    const root = makeTempDir('aiah-extract-inc-')
    const tree = join(root, 'tree')
    const includes = join(root, 'includes')
    const cpuDir = join(tree, 'ggml', 'src', 'ggml-cpu')
    mkdirSync(cpuDir, { recursive: true })

    execFileSync('git', ['init', '-q'], { cwd: tree })
    execFileSync('git', ['config', 'user.email', 'test@example.com'], {
      cwd: tree,
    })
    execFileSync('git', ['config', 'user.name', 'Test'], { cwd: tree })

    const opsOrig = [
      'int before_ops = 1;',
      '// tvbox: flash attention over',
      '#ifdef TVBOX',
      'static bool ggml_flash_attn_q8_tv(const ggml_compute_params *, ggml_tensor *) { return true; }',
      '#else',
      'static bool ggml_flash_attn_q8_tv(const ggml_compute_params *, ggml_tensor *) { return false; }',
      '#endif',
      'int after_ops = 2;',
      '',
    ].join('\n')
    const repackOrig = [
      'int before_repack = 1;',
      '// tvbox: file-backed repack cache.',
      '#ifdef TVBOX',
      'static ggml_backend_buffer_t repack_cache_alloc(size_t) { return nullptr; }',
      '#endif',
      'int after_repack = 2;',
      '',
    ].join('\n')

    writeFileSync(join(cpuDir, 'ops.cpp'), opsOrig, 'utf8')
    writeFileSync(join(cpuDir, 'repack.cpp'), repackOrig, 'utf8')
    execFileSync(
      'git',
      ['add', 'ggml/src/ggml-cpu/ops.cpp', 'ggml/src/ggml-cpu/repack.cpp'],
      {
        cwd: tree,
      },
    )
    execFileSync('git', ['commit', '-q', '-m', 'base'], { cwd: tree })

    writeFileSync(join(cpuDir, 'extra.inc'), '// staged include\n', 'utf8')
    execFileSync('git', ['add', 'ggml/src/ggml-cpu/extra.inc'], { cwd: tree })

    extractIncludes(tree, includes)

    expect(
      readFileSync(
        join(includes, 'ggml', 'src', 'ggml-cpu', 'extra.inc'),
        'utf8',
      ),
    ).toBe('// staged include\n')
    expect(
      readFileSync(
        join(includes, 'ggml', 'src', 'ggml-cpu', 'flash-attn-q8-tv.inc'),
        'utf8',
      ),
    ).toContain('// tvbox: flash attention over')
    expect(
      readFileSync(
        join(includes, 'ggml', 'src', 'ggml-cpu', 'repack-cache-tv.inc'),
        'utf8',
      ),
    ).toContain('// tvbox: file-backed repack cache.')
    expect(readFileSync(join(cpuDir, 'ops.cpp'), 'utf8')).toBe(
      'int before_ops = 1;\n#include "flash-attn-q8-tv.inc"\nint after_ops = 2;\n',
    )
    expect(readFileSync(join(cpuDir, 'repack.cpp'), 'utf8')).toBe(
      'int before_repack = 1;\n#include "repack-cache-tv.inc"\nint after_repack = 2;\n',
    )
  })
})

describe('test/scripts/gemma-response.mts', () => {
  it('accepts exact { port: 8081 } JSON response, budgets headroom above reasoning, and rejects mismatches', async () => {
    let sentBody: { max_tokens?: number } | undefined
    await expect(
      checkGemmaResponse('http://127.0.0.1:8080/v1', {
        fetchImpl: async (_url, init) => {
          sentBody = JSON.parse(String(init?.body)) as { max_tokens?: number }
          return new Response(
            JSON.stringify({
              choices: [{ message: { content: '{"port":8081}' } }],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          )
        },
      }),
    ).resolves.toBeUndefined()
    expect(sentBody?.max_tokens).toBeGreaterThanOrEqual(384)

    await expect(
      checkGemmaResponse('http://127.0.0.1:8080/v1', {
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              choices: [{ message: { content: '{"port":8081,"extra":1}' } }],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
      }),
    ).rejects.toThrow(/Unexpected model response/)

    await expect(
      checkGemmaResponse('http://127.0.0.1:8080/v1', {
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              choices: [
                {
                  finish_reason: 'length',
                  message: { content: '', reasoning_content: 'thinking...' },
                },
              ],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
      }),
    ).rejects.toThrow(/Unexpected model response.*"finish_reason":"length"/)

    await expect(
      checkGemmaResponse('http://127.0.0.1:8080/v1', {
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              choices: [{ message: { content: '{"port":' } }],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          ),
      }),
    ).rejects.toThrow(/Unexpected model response/)
  })
})
