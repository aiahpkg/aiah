// Upstream OpenCode provider tests use mock transports. This suite exercises
// the same protocol through each released CLI against a real Aiah HTTP server.
// https://github.com/anomalyco/opencode/blob/f4e363c8295fa90a03dddc451882fffe8fbce357/packages/llm/test/provider/openai-compatible-chat.test.ts
// https://github.com/anomalyco/opencode/blob/c0ad18b402eb2827fc1ee71c171b1177b3fc02d1/packages/ai/test/provider/openai-compatible-chat.test.ts
// https://code.claude.com/docs/en/llm-gateway
import { execFile } from 'node:child_process'
import { mkdtemp, mkdir, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { randomUUID } from 'node:crypto'

import { describe, expect, it } from 'vitest'

import { startShimServer } from '../../src/shim/server.mts'
import { createScriptedBackend } from '../_shared/scripted-backend.mts'

const run = promisify(execFile)
const clients = [
  {
    name: 'OpenCode v1',
    binary: process.env['AIAH_TEST_OPENCODE_V1'],
    major: 1,
  },
  {
    name: 'OpenCode v2',
    binary: process.env['AIAH_TEST_OPENCODE_V2'],
    major: 2,
  },
  { name: 'Claude Code', binary: process.env['AIAH_TEST_CLAUDE'], major: 0 },
]

for (const { name, binary, major } of clients) {
  describe.concurrent.skipIf(!binary)(name, () => {
    for (const mode of major === 2
      ? ['text', 'read', 'missing-read']
      : ['text', 'read']) {
      const withTool = mode !== 'text'
      const expectedReadOutcomes =
        major && withTool
          ? mode === 'missing-read'
            ? ['missing', 'success']
            : ['success']
          : []
      it.concurrent(
        mode === 'missing-read'
          ? 'reports a missing file before reading the fallback'
          : withTool
            ? 'executes a read and returns the tool result to Aiah'
            : 'decodes a text completion from Aiah',
        async () => {
          const root = await realpath(
            await mkdtemp(join(tmpdir(), 'aiah-client-')),
          )
          const cwd = join(root, 'project')
          await mkdir(cwd)
          const file = join(cwd, 'note.txt')
          const receipt = randomUUID()
          const reply = 'Aiah ✓ 🐸'
          const tool = major
            ? {
                name: 'read',
                input: major === 2 ? { path: 'note.txt' } : { filePath: file },
              }
            : { name: 'Read', input: { file_path: file } }
          const missingRead = {
            tool_call: {
              name: 'read',
              input: { path: 'deliberately-missing.txt' },
            },
          }
          const backend = createScriptedBackend([
            ...(mode === 'missing-read' ? [JSON.stringify(missingRead)] : []),
            ...(withTool ? [JSON.stringify({ tool_call: tool })] : []),
            reply,
          ])
          const trace: string[] = []
          const server = await startShimServer({
            backend,
            env: { AIAH_TOOL_TRACE: 'true' },
            log: line => trace.push(line),
          })
          try {
            await writeFile(file, receipt)
            const home = join(root, 'home')
            await mkdir(home)
            const env: NodeJS.ProcessEnv = {
              PATH: process.env['PATH'],
              HOME: home,
              TMPDIR: tmpdir(),
              XDG_CONFIG_HOME: join(home, 'config'),
              XDG_CACHE_HOME: join(home, 'cache'),
              XDG_STATE_HOME: join(home, 'state'),
              XDG_DATA_HOME: join(home, 'data'),
              CLAUDE_CONFIG_DIR: join(home, 'claude'),
              CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: '1',
              ...(major
                ? {}
                : {
                    ANTHROPIC_BASE_URL: server.url,
                    ANTHROPIC_API_KEY: 'local',
                  }),
            }
            await run('git', ['init', '-q'], { cwd, env })
            const prompt = withTool
              ? 'Read note.txt and report its contents.'
              : 'Say hello.'
            const args = major
              ? [
                  'run',
                  ...(major === 2 ? ['--standalone'] : []),
                  '--title',
                  'Aiah compatibility test',
                  '--model',
                  'openai-compatible/simulator',
                  '--format',
                  'json',
                  prompt,
                ]
              : [
                  '-p',
                  '--bare',
                  '--model',
                  'claude-sonnet-4-5',
                  '--tools',
                  withTool ? 'Read' : '',
                  '--output-format',
                  'json',
                  prompt,
                ]
            if (major) {
              const config = {
                snapshot: false,
                small_model: 'openai-compatible/simulator',
                enabled_providers: ['openai-compatible'],
                permission: { read: 'allow' },
                provider: {
                  'openai-compatible': {
                    npm: '@ai-sdk/openai-compatible',
                    name: 'Aiah',
                    options: { baseURL: server.url + '/v1', apiKey: 'local' },
                    models: {
                      simulator: {
                        name: 'simulator',
                        limit: { context: 32_768, output: 1024 },
                      },
                    },
                  },
                },
              }
              env['OPENCODE_CONFIG_CONTENT'] = JSON.stringify(config)
              await writeFile(
                join(cwd, 'opencode.json'),
                JSON.stringify(config),
              )
            }
            const execution = run(binary!, args, {
              cwd,
              env,
              timeout: 75_000,
              maxBuffer: 2 ** 20,
            })
            // OpenCode v1 appends piped stdin to the prompt and waits for EOF.
            execution.child.stdin?.end()
            const { stdout } = await execution
            if (major) {
              const events = stdout
                .trim()
                .split('\n')
                .map(line => JSON.parse(line))
              expect(events.filter(event => event.type === 'error')).toEqual([])
              expect(
                events.some(
                  event => event.type === 'text' && event.part.text === reply,
                ),
              ).toBe(true)
            } else {
              expect(JSON.parse(stdout)).toMatchObject({
                is_error: false,
                result: reply,
              })
            }
            expect(
              backend.prompts[0]?.some(m => String(m.content).includes(prompt)),
            ).toBe(true)
            if (withTool) {
              expect(
                backend.prompts
                  .slice(1)
                  .some(turn =>
                    turn.some(m => String(m.content).includes(receipt)),
                  ),
              ).toBe(true)
            }
            expect(trace.filter(line => line.includes('tool_trace'))).toEqual(
              expectedReadOutcomes.map((outcome, index) =>
                expect.stringMatching(
                  new RegExp(
                    `^  -> tool_trace seq=${index + 1} .*tool=read .*outcome=${outcome} request_id=[\\w-]+$`,
                  ),
                ),
              ),
            )
          } finally {
            await server.close()
            await rm(root, { recursive: true, force: true, maxRetries: 3 })
          }
        },
        90_000,
      )
    }
  })
}
