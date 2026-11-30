import { execFile } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { afterEach, describe, expect, it } from 'vitest'

const execFileAsync = promisify(execFile)
const runScript = fileURLToPath(
  new URL('../../../.github/actions/pullfrog/run.mts', import.meta.url),
)

const tempDirs: string[] = []
const servers: Array<ReturnType<typeof createServer>> = []

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function parseGitHubOutputResult(content: string): string {
  const match = /^result<<([^\r\n]+)\r?\n([\s\S]*?)\r?\n\1\r?\n$/.exec(content)
  if (!match) {
    throw new Error(
      `Unexpected GITHUB_OUTPUT format: ${JSON.stringify(content)}`,
    )
  }
  return match[2]!
}

interface ChatRequestBody {
  model: string
  stream?: boolean
  tools?: Array<{ function: { name: string } }>
  messages: Array<{
    role: string
    content: string | null
    tool_call_id?: string
    tool_calls?: Array<{
      id: string
      function: { name: string; arguments: string }
    }>
  }>
}

async function startMockOpenAiServer(
  handler: (
    body: ChatRequestBody,
    turnIndex: number,
  ) =>
    | { type: 'json'; payload: Record<string, unknown> }
    | { type: 'sse'; events: Array<Record<string, unknown>> },
): Promise<{ baseUrl: string; requests: ChatRequestBody[] }> {
  const requests: ChatRequestBody[] = []
  const server = createServer(async (request, response) => {
    const chunks: Buffer[] = []
    for await (const chunk of request) {
      chunks.push(chunk as Buffer)
    }
    const body = JSON.parse(
      Buffer.concat(chunks).toString('utf8'),
    ) as ChatRequestBody
    requests.push(body)
    const reply = handler(body, requests.length)
    if (reply.type === 'sse') {
      response.writeHead(200, {
        'content-type': 'text/event-stream',
        'cache-control': 'no-cache',
      })
      for (const event of reply.events) {
        response.write(`data: ${JSON.stringify(event)}\n\n`)
      }
      response.end('data: [DONE]\n\n')
      return
    }
    response.writeHead(200, { 'content-type': 'application/json' })
    response.end(JSON.stringify(reply.payload))
  })
  servers.push(server)
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const address = server.address()
  if (!address || typeof address === 'string') {
    throw new Error('Expected a loopback port')
  }
  return {
    baseUrl: `http://127.0.0.1:${address.port}/v1`,
    requests,
  }
}

afterEach(async () => {
  while (servers.length > 0) {
    const server = servers.pop()!
    server.closeAllConnections()
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('inlined pullfrog action', () => {
  it('writes a plain-text prompt reply to GITHUB_OUTPUT without sending tools', async () => {
    const cwd = makeTempDir('aiah-pullfrog-plain-')
    const githubOutput = join(cwd, 'github-output.txt')
    const promptFile = join(cwd, 'prompt.txt')
    writeFileSync(promptFile, 'Reply with exactly "Aiah is serving Pullfrog."')

    const { baseUrl, requests } = await startMockOpenAiServer(() => ({
      type: 'json',
      payload: {
        choices: [
          {
            finish_reason: 'stop',
            message: { content: 'Aiah is serving Pullfrog.' },
          },
        ],
      },
    }))

    await execFileAsync(process.execPath, [runScript], {
      cwd,
      env: {
        ...process.env,
        GITHUB_OUTPUT: githubOutput,
        GITHUB_WORKSPACE: cwd,
        INPUT_ENDPOINT: baseUrl,
        INPUT_PROMPT_FILE: promptFile,
        INPUT_TIMEOUT: '30s',
        OPENAI_COMPATIBLE_BASE_URL: 'http://127.0.0.1:1/unused',
        OPENAI_COMPATIBLE_API_KEY: 'local',
        OPENAI_COMPATIBLE_MODEL: 'llama-server',
        OPENAI_COMPATIBLE_MAX_OUTPUT: '256',
      },
    })

    expect(requests).toHaveLength(1)
    expect(requests[0]?.tools).toBeUndefined()
    expect(requests[0]?.stream).toBe(true)
    expect(parseGitHubOutputResult(readFileSync(githubOutput, 'utf8'))).toBe(
      'Aiah is serving Pullfrog.',
    )
  })

  it('executes the ordered-read multi-turn canary flow over SSE and validates output_schema', async () => {
    const cwd = makeTempDir('aiah-pullfrog-canary-')
    const githubOutput = join(cwd, 'github-output.txt')
    const smokeDir = join(cwd, '.pullfrog-smoke')
    mkdirSync(smokeDir, { recursive: true })
    const secret = '11111111-2222-4333-8444-555555555555'
    const fallbackPath =
      '.pullfrog-smoke/fallback-12345678-1234-4234-8234-123456789abc.txt'
    const missingPath =
      '.pullfrog-smoke/missing-12345678-1234-4234-8234-123456789abc.txt'
    writeFileSync(join(cwd, fallbackPath), `${secret}\n`)
    writeFileSync(
      join(smokeDir, 'canary-index.json'),
      JSON.stringify({
        fallback: fallbackPath,
        missing: missingPath,
        source: fallbackPath,
      }),
    )
    const outputSchema = JSON.stringify({
      type: 'object',
      properties: {
        secret: {
          type: 'string',
          pattern:
            '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        },
        source: {
          type: 'string',
          pattern: '^\\.pullfrog-smoke/fallback-[0-9a-f-]{36}\\.txt$',
        },
      },
      required: ['secret', 'source'],
      additionalProperties: false,
    })

    const { baseUrl, requests } = await startMockOpenAiServer((body, turn) => {
      if (turn === 1) {
        return {
          type: 'sse',
          events: [
            {
              choices: [
                {
                  delta: {
                    tool_calls: [
                      {
                        index: 0,
                        id: 'call_index',
                        type: 'function',
                        function: {
                          name: 'read',
                          arguments: '{"path":".pullfrog-smoke/',
                        },
                      },
                    ],
                  },
                },
              ],
            },
            {
              choices: [
                {
                  delta: {
                    tool_calls: [
                      {
                        index: 0,
                        function: { arguments: 'canary-index.json"}' },
                      },
                    ],
                  },
                  finish_reason: 'tool_calls',
                },
              ],
            },
          ],
        }
      }
      if (turn === 2) {
        const indexToolMessage = body.messages.at(-1)?.content ?? ''
        expect(indexToolMessage).toContain(missingPath)
        expect(indexToolMessage).toContain(fallbackPath)
        return {
          type: 'json',
          payload: {
            choices: [
              {
                finish_reason: 'tool_calls',
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_missing',
                      type: 'function',
                      function: {
                        name: 'read',
                        arguments: JSON.stringify({ path: missingPath }),
                      },
                    },
                  ],
                },
              },
            ],
          },
        }
      }
      if (turn === 3) {
        const missingToolMessage = body.messages.at(-1)?.content ?? ''
        expect(missingToolMessage).toContain(`File not found: ${missingPath}`)
        expect(missingToolMessage).toContain('ENOENT')
        return {
          type: 'json',
          payload: {
            choices: [
              {
                finish_reason: 'tool_calls',
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_fallback',
                      type: 'function',
                      function: {
                        name: 'read',
                        arguments: JSON.stringify({ path: fallbackPath }),
                      },
                    },
                  ],
                },
              },
            ],
          },
        }
      }
      if (turn === 4) {
        const fallbackToolMessage = body.messages.at(-1)?.content ?? ''
        expect(fallbackToolMessage).toContain(secret)
        // Intentionally return invalid output first to test schema feedback.
        return {
          type: 'json',
          payload: {
            choices: [
              {
                finish_reason: 'tool_calls',
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_bad_output',
                      type: 'function',
                      function: {
                        name: 'pullfrog_set_output',
                        arguments: JSON.stringify({
                          secret: 'not-a-uuid',
                          source: fallbackPath,
                        }),
                      },
                    },
                  ],
                },
              },
            ],
          },
        }
      }
      if (turn === 5) {
        expect(body.messages.at(-1)?.content).toContain('Validation error:')
        return {
          type: 'json',
          payload: {
            choices: [
              {
                finish_reason: 'tool_calls',
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_good_output',
                      type: 'function',
                      function: {
                        name: 'pullfrog_set_output',
                        arguments: JSON.stringify({
                          secret,
                          source: fallbackPath,
                        }),
                      },
                    },
                  ],
                },
              },
            ],
          },
        }
      }
      expect(body.messages.at(-1)?.content).toBe('Output recorded.')
      return {
        type: 'json',
        payload: {
          choices: [{ finish_reason: 'stop', message: { content: '' } }],
        },
      }
    })

    await execFileAsync(process.execPath, [runScript], {
      cwd,
      env: {
        ...process.env,
        GITHUB_OUTPUT: githubOutput,
        GITHUB_WORKSPACE: cwd,
        INPUT_PROMPT: 'Read canary files and call pullfrog_set_output.',
        INPUT_OUTPUT_SCHEMA: outputSchema,
        INPUT_TIMEOUT: '12m',
        OPENAI_COMPATIBLE_BASE_URL: baseUrl,
      },
    })

    expect(requests).toHaveLength(6)
    expect(requests[0]?.tools?.map(tool => tool.function.name)).toEqual([
      'read',
      'pullfrog_set_output',
    ])
    expect(
      JSON.parse(parseGitHubOutputResult(readFileSync(githubOutput, 'utf8'))),
    ).toEqual({
      secret,
      source: fallbackPath,
    })
  })

  it('rejects path traversal and symlink escapes outside the workspace', async () => {
    const cwd = makeTempDir('aiah-pullfrog-escape-')
    const outsideDir = makeTempDir('aiah-pullfrog-outside-')
    const secretOutside = join(outsideDir, 'secret.txt')
    writeFileSync(secretOutside, 'TOP_SECRET_OUTSIDE\n')
    symlinkSync(secretOutside, join(cwd, 'escape-link.txt'))
    const githubOutput = join(cwd, 'github-output.txt')
    const outputSchema = JSON.stringify({
      type: 'object',
      properties: { status: { type: 'string' } },
      required: ['status'],
      additionalProperties: false,
    })

    const { baseUrl, requests } = await startMockOpenAiServer((body, turn) => {
      if (turn === 1) {
        return {
          type: 'json',
          payload: {
            choices: [
              {
                finish_reason: 'tool_calls',
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_dotdot',
                      type: 'function',
                      function: {
                        name: 'read',
                        arguments: JSON.stringify({
                          path: '../../etc/passwd',
                        }),
                      },
                    },
                    {
                      id: 'call_symlink',
                      type: 'function',
                      function: {
                        name: 'read',
                        arguments: JSON.stringify({
                          path: 'escape-link.txt',
                        }),
                      },
                    },
                  ],
                },
              },
            ],
          },
        }
      }
      if (turn === 2) {
        const toolMessages = body.messages.slice(-2)
        expect(toolMessages[0]?.content).toContain('access denied')
        expect(toolMessages[1]?.content).toContain('access denied')
        expect(toolMessages[1]?.content).not.toContain('TOP_SECRET_OUTSIDE')
        return {
          type: 'json',
          payload: {
            choices: [
              {
                finish_reason: 'tool_calls',
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: 'call_done',
                      type: 'function',
                      function: {
                        name: 'pullfrog_set_output',
                        arguments: JSON.stringify({ status: 'blocked' }),
                      },
                    },
                  ],
                },
              },
            ],
          },
        }
      }
      return {
        type: 'json',
        payload: {
          choices: [{ finish_reason: 'stop', message: { content: 'Done' } }],
        },
      }
    })

    await execFileAsync(process.execPath, [runScript], {
      cwd,
      env: {
        ...process.env,
        GITHUB_OUTPUT: githubOutput,
        GITHUB_WORKSPACE: cwd,
        INPUT_PROMPT: 'Attempt escape reads and report status.',
        INPUT_OUTPUT_SCHEMA: outputSchema,
        OPENAI_COMPATIBLE_BASE_URL: baseUrl,
      },
    })

    expect(requests).toHaveLength(3)
    expect(
      JSON.parse(parseGitHubOutputResult(readFileSync(githubOutput, 'utf8'))),
    ).toEqual({ status: 'blocked' })
  })

  it('exits non-zero if output_schema is set but pullfrog_set_output is never called', async () => {
    const cwd = makeTempDir('aiah-pullfrog-missing-output-')
    const { baseUrl } = await startMockOpenAiServer(() => ({
      type: 'json',
      payload: {
        choices: [
          {
            finish_reason: 'stop',
            message: {
              content: 'Finished without calling pullfrog_set_output',
            },
          },
        ],
      },
    }))

    await expect(
      execFileAsync(process.execPath, [runScript], {
        cwd,
        env: {
          ...process.env,
          GITHUB_WORKSPACE: cwd,
          INPUT_PROMPT: 'Return structured output.',
          INPUT_OUTPUT_SCHEMA: '{"type":"object","required":["ok"]}',
          OPENAI_COMPATIBLE_BASE_URL: baseUrl,
        },
      }),
    ).rejects.toThrow(/pullfrog_set_output/)
  })
})
