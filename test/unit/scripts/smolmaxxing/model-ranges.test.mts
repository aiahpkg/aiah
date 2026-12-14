import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  chmod,
  mkdir,
  mkdtemp,
  open,
  readFile,
  realpath,
  rm,
  writeFile,
} from 'node:fs/promises'
import http from 'node:http'
import type { IncomingMessage, Server, ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { delimiter, join } from 'node:path'
import { performance } from 'node:perf_hooks'
import { Readable } from 'node:stream'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  COALESCE_BUFFER_SIZE,
  KeepAlivePool,
  MAX_ATTEMPTS,
  Model,
  PermanentRangeError,
  Pin,
  TransientRangeError,
  allocate,
  buildRangeJobs,
  copySegments,
  download,
  fetchRange,
  parseAlsoArg,
  readPin,
} from '../../../../scripts/smolmaxxing/download-model.mts'
import { main as updateMain } from '../../../../scripts/smolmaxxing/update-model.mts'

const execFileAsync = promisify(execFile)

const ROOT = fileURLToPath(new URL('../../../..', import.meta.url))
const SCRIPTS = join(ROOT, 'scripts', 'smolmaxxing')
const SPAN = 64
const REVISION = 'a'.repeat(40)
// The first two ranges have identical contents. The last range is short.
const RANGE_BYTES = Buffer.from(Array.from({ length: SPAN }, (_, i) => i))
const DATA = Buffer.concat([
  RANGE_BYTES,
  RANGE_BYTES,
  Buffer.alloc(SPAN, 'z'),
  Buffer.from('tail'),
])
const SHA = createHash('sha256').update(DATA).digest('hex')

type RequestHandler = (req: IncomingMessage, res: ServerResponse) => void

interface LocalServer {
  server: Server
  baseUrl: string
  setHandler: (handler: RequestHandler) => void
  close: () => Promise<void>
}

async function startLocalServer(
  initialHandler: RequestHandler,
): Promise<LocalServer> {
  let activeHandler = initialHandler
  const server = http.createServer((req, res) => {
    activeHandler(req, res)
  })
  await new Promise<void>(resolve => {
    server.listen(0, '127.0.0.1', resolve)
  })
  const address = server.address() as AddressInfo
  return {
    server,
    baseUrl: `http://127.0.0.1:${address.port}`,
    setHandler(handler: RequestHandler) {
      activeHandler = handler
    },
    async close() {
      server.closeAllConnections()
      await new Promise<void>((resolve, reject) => {
        server.close(err => (err ? reject(err) : resolve()))
      })
    },
  }
}

function parseRangeHeader(req: IncomingMessage): readonly [number, number] {
  const header = req.headers['range']
  const match =
    typeof header === 'string' ? /^bytes=(\d+)-(\d+)$/.exec(header) : null
  if (!match) {
    throw new Error(`missing or invalid Range header: ${String(header)}`)
  }
  return [Number(match[1]), Number(match[2])]
}

function createStandardHandler(state: {
  published: Buffer
  requests: number[]
}): RequestHandler {
  return (req, res) => {
    const url = req.url ?? ''
    if (url.includes('/paths-info/')) {
      req.resume()
      const body = JSON.stringify([
        { path: 'test.gguf', size: DATA.length, lfs: { oid: SHA } },
      ])
      res.writeHead(200, {
        'Content-Type': 'application/json',
        'Content-Length': String(Buffer.byteLength(body)),
      })
      res.end(body)
      return
    }
    if (req.method === 'HEAD') {
      res.writeHead(200, { 'Content-Length': String(state.published.length) })
      res.end()
      return
    }
    const [start, end] = parseRangeHeader(req)
    state.requests.push(start)
    const slice = state.published.subarray(start, end + 1)
    res.writeHead(206, {
      'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
      'Content-Length': String(slice.length),
    })
    res.end(slice)
  }
}

interface PrepareResult {
  exitCode: number
  stdout: string
  stderr: string
  trace: string
  ranges: string
  output: string
  runtime: string
}

async function writeExecutable(
  dir: string,
  name: string,
  contents: string,
): Promise<string> {
  const scriptPath = join(dir, name)
  await writeFile(scriptPath, `#!/bin/bash\n${contents}`, 'utf8')
  await chmod(scriptPath, 0o755)
  return scriptPath
}

describe('smolmaxxing model ranges downloader & updater', () => {
  let root: string
  let pinPath: string
  let targetPath: string
  let state: { published: Buffer; requests: number[] }
  let local: LocalServer

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), 'aiah-model-ranges-'))
    pinPath = join(root, 'gemma.pin')
    targetPath = join(root, 'assembled')
    state = { published: DATA, requests: [] }
    local = await startLocalServer(createStandardHandler(state))
  })

  afterEach(async () => {
    await local.close()
    await rm(root, { recursive: true, force: true })
  })

  async function runUpdate(): Promise<void> {
    await updateMain(['test/repo', REVISION, 'test.gguf', '--pin', pinPath], {
      rangeSize: SPAN,
      workers: 2,
      baseUrl: local.baseUrl,
    })
  }

  async function runPrepare(
    pullError: string,
    options: {
      imageOverride?: string
      cachedModel?: boolean
      imageMatches?: boolean
    } = {},
  ): Promise<PrepareResult> {
    const {
      imageOverride = '',
      cachedModel = false,
      imageMatches = false,
    } = options
    await runUpdate()
    const project = join(root, 'aiah')
    const scriptDir = join(project, 'scripts', 'smolmaxxing')
    await mkdir(scriptDir, { recursive: true })
    await writeFile(join(scriptDir, 'model.pin'), await readFile(pinPath))
    const runtime = `ghcr.io/example/aiah@sha256:${'b'.repeat(64)}`
    await writeFile(join(scriptDir, 'images.pin'), `runtime ${runtime}\n`)

    const binDir = join(root, 'bin')
    await mkdir(binDir, { recursive: true })
    await writeExecutable(binDir, 'nproc', 'echo 4\n')
    await writeExecutable(binDir, 'timeout', 'shift\nexec "$@"\n')
    await writeExecutable(binDir, 'date', 'echo 123000\n')
    await writeExecutable(binDir, 'curl', 'exit 0\n')
    const fakeNode = await writeExecutable(
      binDir,
      'node',
      `if [[ $1 == *download-model.mts ]]; then
  exec "$TEST_NODE" "$TEST_DOWNLOADER" "\${@:2}" --pin "$TEST_PIN"
fi
echo 4096
`,
    )
    await writeExecutable(
      binDir,
      'docker',
      `if [[ $1 == image && $4 == *RepoDigests* ]]; then
  [[ $TEST_IMAGE_MATCHES == true ]] || exit 1
  echo "$5"
  exit 0
fi
printf '%s\\n' "$*" >> "$DOCKER_TRACE"
case "$1" in
  pull)
    if [[ -n $TEST_PULL_ERROR ]]; then
      printf '%s\\n' "$TEST_PULL_ERROR" >&2
      exit 1
    fi
    ;;
  image)
    if [[ $TEST_IMAGE_MATCHES == true ]]; then
      hash=$(sha256sum < "$TEST_PIN")
      echo "\${hash%% *}"
    else
      echo stale-model-pin
    fi
    ;;
  run) echo container-id ;;
  port) echo 127.0.0.1:32765 ;;
  logs) echo model loaded ;;
  *) exit 1 ;;
esac
`,
    )

    const trace = join(root, 'docker.log')
    const ranges = join(root, 'ranges.log')
    const output = join(root, 'output')
    const modelCache = join(root, 'models')
    if (cachedModel) {
      await mkdir(modelCache, { recursive: true })
      await writeFile(join(modelCache, `${SHA}.gguf`), DATA)
    }

    local.setHandler((req, res) => {
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Length': String(DATA.length) })
        res.end()
        return
      }
      const [start, end] = parseRangeHeader(req)
      void writeFile(ranges, `${start}\n`, { flag: 'a' }).then(() => {
        const slice = DATA.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
      })
    })

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PATH: `${binDir}${delimiter}${process.env['PATH'] ?? ''}`,
      AIAH_ROOT: project,
      AIAH_NODE: fakeNode,
      AIAH_MODEL_CACHE_DIR: modelCache,
      AIAH_HF_BASE_URL: local.baseUrl,
      DOCKER_TRACE: trace,
      GITHUB_OUTPUT: output,
      GITHUB_STATE: join(root, 'state'),
      INPUT_CACHE: 'false',
      INPUT_IMAGE: imageOverride,
      INPUT_SERVE: 'true',
      INPUT_TOKEN: '',
      TEST_NODE: process.execPath,
      TEST_DOWNLOADER: join(SCRIPTS, 'download-model.mts'),
      TEST_PIN: join(scriptDir, 'model.pin'),
      TEST_PULL_ERROR: pullError,
      TEST_IMAGE_MATCHES: String(imageMatches),
      TEST_RUNTIME_IMAGE: runtime,
    }

    let exitCode = 0
    let stdout = ''
    let stderr = ''
    try {
      const res = await execFileAsync(
        'bash',
        [join(ROOT, '.github/actions/prepare-gemma/prepare.sh')],
        { env, timeout: 15_000 },
      )
      stdout = res.stdout
      stderr = res.stderr
    } catch (error) {
      const err = error as {
        code?: number
        stdout?: string
        stderr?: string
      }
      exitCode = typeof err.code === 'number' ? err.code : 1
      stdout = err.stdout ?? ''
      stderr = err.stderr ?? ''
    }
    return { exitCode, stdout, stderr, trace, ranges, output, runtime }
  }

  it('shared memory allocation sizes and resets the target without fallocate', async () => {
    await writeFile(targetPath, Buffer.alloc(128, 'x'))
    const reserveDisk = vi.fn(() => true)
    await allocate(targetPath, 64, {
      sharedMemory: await realpath(root),
      reserveDisk,
    })
    expect(reserveDisk).not.toHaveBeenCalled()
    expect(await readFile(targetPath)).toEqual(Buffer.alloc(64))
  })

  it('disk allocation still reserves space outside shared memory', async () => {
    const reserveDisk = vi.fn(() => false)
    await allocate(targetPath, 64, { reserveDisk })
    expect(reserveDisk).toHaveBeenCalledTimes(1)
    expect(reserveDisk).toHaveBeenCalledWith(targetPath, 64)
    expect(await readFile(targetPath)).toEqual(Buffer.alloc(64))
  })

  it('grouped ranges verify each part and handle short tail', async () => {
    await runUpdate()
    state.requests = []
    await download(pinPath, targetPath, {
      groupRanges: 3,
      copyBufferSize: 7,
      baseUrl: local.baseUrl,
    })
    expect(state.requests.toSorted((a, b) => a - b)).toEqual([0, 3 * SPAN])
    expect(await readFile(targetPath)).toEqual(DATA)

    state.published = Buffer.concat([
      DATA.subarray(0, SPAN),
      Buffer.from('?'),
      DATA.subarray(SPAN + 1),
    ])
    await expect(
      download(pinPath, targetPath, {
        groupRanges: 3,
        copyBufferSize: 7,
        baseUrl: local.baseUrl,
      }),
    ).rejects.toThrow(/verification/)
  })

  it('transient range retries honor Retry-After then verify', async () => {
    await runUpdate()
    const model = readPin(pinPath, local.baseUrl).model
    const retryTarget = join(root, 'retry-target')
    await allocate(retryTarget, DATA.length)
    let calls = 0

    local.setHandler((_req, res) => {
      calls++
      if (calls === 1) {
        res.writeHead(503, { 'Retry-After': '0' })
        res.end('busy')
        return
      }
      const slice = DATA.subarray(0, SPAN)
      res.writeHead(206, {
        'Content-Range': `bytes 0-${SPAN - 1}/${DATA.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })

    const expected = createHash('sha256')
      .update(DATA.subarray(0, SPAN))
      .digest('hex')
    const retries = await fetchRange(model, [0, SPAN], retryTarget, 0, expected)
    expect(retries).toBe(1)
    expect(calls).toBe(2)
    expect((await readFile(retryTarget)).subarray(0, SPAN)).toEqual(
      DATA.subarray(0, SPAN),
    )
  })

  it('transient range exhaustion is bounded by MAX_ATTEMPTS', async () => {
    await runUpdate()
    const model = readPin(pinPath, local.baseUrl).model
    const target = join(root, 'retry-exhausted')
    await allocate(target, DATA.length)
    let calls = 0

    local.setHandler((_req, res) => {
      calls++
      res.writeHead(503, { 'Retry-After': '0' })
      res.end('busy')
    })

    await expect(
      fetchRange(model, [0, SPAN], target, 0, null),
    ).rejects.toBeInstanceOf(TransientRangeError)
    expect(calls).toBe(MAX_ATTEMPTS)
  })

  it('truncated body recovers on a fresh verified attempt', async () => {
    await runUpdate()
    const model = readPin(pinPath, local.baseUrl).model
    const target = join(root, 'truncated-target')
    await allocate(target, DATA.length)
    let calls = 0

    local.setHandler((_req, res) => {
      calls++
      const slice =
        calls === 1 ? DATA.subarray(0, SPAN - 1) : DATA.subarray(0, SPAN)
      res.writeHead(206, {
        'Content-Range': `bytes 0-${SPAN - 1}/${DATA.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })

    const expected = createHash('sha256')
      .update(DATA.subarray(0, SPAN))
      .digest('hex')
    await fetchRange(model, [0, SPAN], target, 0, expected, {
      sleep: async () => {},
    })
    expect(calls).toBe(2)
    expect((await readFile(target)).subarray(0, SPAN)).toEqual(
      DATA.subarray(0, SPAN),
    )
  })

  it('invalid range digest, bad Content-Range, and local IO fail without retry', async () => {
    await runUpdate()
    const model = readPin(pinPath, local.baseUrl).model
    const target = join(root, 'permanent-target')
    await allocate(target, DATA.length)

    const cases: Array<{ contentRange: string; expected: string | null }> = [
      { contentRange: 'bytes 1-64/196', expected: null },
      {
        contentRange: `bytes 0-${SPAN - 1}/${DATA.length}`,
        expected: '0'.repeat(64),
      },
    ]

    for (const testCase of cases) {
      let calls = 0
      local.setHandler((_req, res) => {
        calls++
        const slice = DATA.subarray(0, SPAN)
        res.writeHead(206, {
          'Content-Range': testCase.contentRange,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
      })
      await expect(
        fetchRange(model, [0, SPAN], target, 0, testCase.expected),
      ).rejects.toBeInstanceOf(PermanentRangeError)
      expect(calls).toBe(1)
    }

    let calls = 0
    const directory = join(root, 'not-a-file')
    await mkdir(directory)
    local.setHandler((_req, res) => {
      calls++
      const slice = DATA.subarray(0, SPAN)
      res.writeHead(206, {
        'Content-Range': `bytes 0-${SPAN - 1}/${DATA.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })
    await expect(
      fetchRange(model, [0, SPAN], directory, 0, null),
    ).rejects.toThrow(/EISDIR|illegal operation on a directory/i)
    expect(calls).toBe(1)
  })

  it('permanent failure cancels and drains stalled workers', async () => {
    await runUpdate()
    const calls: number[] = []
    let notifyFirstRead!: () => void
    const firstRead = new Promise<void>(resolve => {
      notifyFirstRead = resolve
    })
    let releaseFirst!: () => void
    const released = new Promise<void>(resolve => {
      releaseFirst = resolve
    })

    local.setHandler((req, res) => {
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Length': String(DATA.length) })
        res.end()
        return
      }
      const [start, end] = parseRangeHeader(req)
      calls.push(start)
      if (start === 0) {
        const slice = DATA.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
          'Content-Length': String(slice.length),
        })
        res.write(slice.subarray(0, 16))
        notifyFirstRead()
        void Promise.race([
          released,
          new Promise<void>(resolve => setTimeout(resolve, 1000)),
        ]).then(() => {
          if (!res.destroyed) {
            res.end(slice.subarray(16))
          }
        })
        return
      }
      void firstRead.then(() => {
        releaseFirst()
        res.writeHead(404)
        res.end('missing range')
      })
    })

    const started = performance.now()
    await expect(
      download(pinPath, targetPath, { baseUrl: local.baseUrl }),
    ).rejects.toThrow(/permanent HTTP 404/)
    expect(performance.now() - started).toBeLessThan(1000)

    const snapshot = await readFile(targetPath)
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(await readFile(targetPath)).toEqual(snapshot)
    expect(calls.toSorted((a, b) => a - b)).toEqual([0, SPAN])
  })

  it('range timeout bounds a blocked request', async () => {
    await runUpdate()
    const model = readPin(pinPath, local.baseUrl).model
    const target = join(root, 'timeout-target')
    await allocate(target, DATA.length)
    let sawRequest = false

    local.setHandler((_req, _res) => {
      sawRequest = true
      // Intentionally never respond so client socket timeout triggers.
    })

    const started = performance.now()
    await expect(
      fetchRange(model, [0, SPAN], target, 0, null, {
        timeoutMs: 50,
        maxAttempts: 1,
      }),
    ).rejects.toBeInstanceOf(TransientRangeError)
    expect(sawRequest).toBe(true)
    expect(performance.now() - started).toBeLessThan(2000)
  })

  it('standard runner groups unseeded download and uses allocated CPUs', async () => {
    const res = await runPrepare('')
    expect(res.exitCode, res.stderr).toBe(0)
    expect((await readFile(res.ranges, 'utf8')).trim().split('\n')).toEqual([
      '0',
    ])
    const calls = (await readFile(res.trace, 'utf8')).trim().split('\n')
    const runCall = calls.find(call => call.startsWith('run '))
    expect(runCall).toContain('-t 4 ')
    const outputs = Object.fromEntries(
      (await readFile(res.output, 'utf8'))
        .trim()
        .split('\n')
        .map(line => {
          const idx = line.indexOf('=')
          return [line.slice(0, idx), line.slice(idx + 1)]
        }),
    )
    expect(await readFile(outputs['model']!)).toEqual(DATA)
  })

  it('pull error does not replace an explicit image', async () => {
    const explicit = `ghcr.io/example/custom@sha256:${'c'.repeat(64)}`
    const res = await runPrepare('HTTP 503 Service Unavailable', {
      imageOverride: explicit,
    })
    expect(res.exitCode).not.toBe(0)
    expect((await readFile(res.trace, 'utf8')).trim().split('\n')).toEqual([
      `pull ${explicit}`,
    ])
    await expect(readFile(res.output)).rejects.toThrow()
  })

  it('uses the runtime with a cached model', async () => {
    const res = await runPrepare('', { cachedModel: true })
    expect(res.exitCode, res.stderr).toBe(0)
    await expect(readFile(res.ranges)).rejects.toThrow()
    const calls = (await readFile(res.trace, 'utf8')).trim().split('\n')
    const runCall = calls.find(call => call.startsWith('run '))
    expect(runCall).toContain(res.runtime)
  })

  it('matching runtime is used with a cached model without docker pull', async () => {
    const res = await runPrepare('', {
      cachedModel: true,
      imageMatches: true,
    })
    expect(res.exitCode, res.stderr).toBe(0)
    await expect(readFile(res.ranges)).rejects.toThrow()
    const traceText = await readFile(res.trace, 'utf8')
    expect(traceText).toContain(res.runtime)
    expect(
      traceText
        .trim()
        .split('\n')
        .some(call => call.startsWith('pull ')),
    ).toBe(false)
  })

  it('image conformance uses the same model in both cache modes', async () => {
    const trace = join(root, 'conformance.log')
    const binDir = join(root, 'bin')
    await mkdir(binDir, { recursive: true })
    await writeExecutable(
      binDir,
      'docker',
      `printf 'docker %s\\n' "$*" >> "$TEST_TRACE"
case "$1" in
  run) echo fake-container ;;
  port) echo 127.0.0.1:32765 ;;
  rm) ;;
  *) exit 1 ;;
esac
`,
    )
    await writeExecutable(binDir, 'curl', 'exit 0\n')
    await writeExecutable(
      binDir,
      'node',
      `printf 'request %s\\n' "$2" >> "$TEST_TRACE"\n`,
    )
    const model = join(root, 'verified.gguf')
    const image = `ghcr.io/example/aiah@sha256:${'b'.repeat(64)}`
    const { stderr } = await execFileAsync(
      'bash',
      [
        join(ROOT, 'test/scripts/gemma-image-conformance.sh'),
        image,
        model,
        'true',
      ],
      {
        env: {
          ...process.env,
          PATH: `${binDir}${delimiter}${process.env['PATH'] ?? ''}`,
          TEST_TRACE: trace,
        },
        timeout: 5000,
      },
    )
    expect(stderr).toBe('')
    const calls = (await readFile(trace, 'utf8')).trim().split('\n')
    expect(calls).toHaveLength(10)
    for (const [offset, keepCache] of [
      [0, 0],
      [5, 1],
    ] as const) {
      expect(calls[offset]).toContain(
        `-e AIAH_KEEP_MODEL_FILE_CACHE=${keepCache} -v ${model}:/model.gguf:ro ${image}`,
      )
      expect(calls.slice(offset + 2, offset + 4)).toEqual([
        'request http://127.0.0.1:32765/v1',
        'request http://127.0.0.1:32765/v1',
      ])
      expect(calls[offset + 4]).toBe('docker rm -f fake-container')
    }
  })

  it('reports registry authentication errors', async () => {
    const res = await runPrepare('403 Forbidden: denied')
    expect(res.exitCode).not.toBe(0)
    expect((await readFile(res.trace, 'utf8')).trim().split('\n')).toHaveLength(
      1,
    )
    await expect(readFile(res.output)).rejects.toThrow()
  })

  it('failed update preserves old pin', async () => {
    await runUpdate()
    const original = await readFile(pinPath)
    state.published = Buffer.alloc(DATA.length, 'q')
    await expect(runUpdate()).rejects.toThrow(/published size and SHA-256/)
    expect(await readFile(pinPath)).toEqual(original)
  })

  it('legacy pin and invalid remote data', async () => {
    const header = [
      'test/repo',
      REVISION,
      'test.gguf',
      SHA,
      String(DATA.length),
    ]
    const digests = [0, 1, 2].map(i =>
      createHash('sha256')
        .update(
          DATA.subarray(
            Math.floor((DATA.length * i) / 3),
            Math.floor((DATA.length * (i + 1)) / 3),
          ),
        )
        .digest('hex'),
    )
    await writeFile(pinPath, `${[...header, ...digests].join('\n')}\n`, 'utf8')
    await download(pinPath, targetPath, { baseUrl: local.baseUrl })
    expect(await readFile(targetPath)).toEqual(DATA)

    state.published = Buffer.alloc(DATA.length, 'q')
    await expect(
      download(pinPath, targetPath, {
        baseUrl: local.baseUrl,
        sleep: async () => {},
      }),
    ).rejects.toThrow(/GGUF range failed verification/)

    await writeFile(
      pinPath,
      `${[...header, `seed ${'0'.repeat(64)}`, ...digests].join('\n')}\n`,
      'utf8',
    )
    expect(() => readPin(pinPath)).toThrow(/invalid GGUF range manifest/)
  })

  it('supports --range0-ready, --also, HTTP redirects, and keep-alive reuse', async () => {
    await runUpdate()
    const readyFile = join(root, 'range0.ready')
    const alsoTarget = join(root, 'also-target')
    const parsedAlso = parseAlsoArg(`${alsoTarget}:${pinPath}`)
    expect(parsedAlso).toEqual([alsoTarget, pinPath])
    expect(() => parseAlsoArg('no-colon')).toThrow(/invalid --also target/)

    const sockets = new Set<unknown>()
    const getSockets = new Set<unknown>()
    const connectionHeaders: Array<string | undefined> = []
    let redirectHits = 0
    local.setHandler((req, res) => {
      sockets.add(req.socket)
      if (req.method === 'GET') {
        getSockets.add(req.socket)
      }
      connectionHeaders.push(req.headers['connection'])
      const url = req.url ?? ''
      if (!url.startsWith('/cdn/')) {
        redirectHits++
        res.writeHead(302, {
          Location: `/cdn${url}`,
          'Content-Length': '0',
        })
        res.end()
        return
      }
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Length': String(DATA.length) })
        res.end()
        return
      }
      const [start, end] = parseRangeHeader(req)
      const slice = DATA.subarray(start, end + 1)
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })

    // Run the real Node CLI (outside Vitest's nock HTTP interceptor) to verify
    // CLI flag parsing (--pin, --range0-ready, --also, --workers), redirects,
    // and genuine HTTP/1.1 keep-alive TCP socket reuse.
    await execFileAsync(
      process.execPath,
      [
        join(SCRIPTS, 'download-model.mts'),
        targetPath,
        '--pin',
        pinPath,
        '--range0-ready',
        readyFile,
        '--also',
        `${alsoTarget}:${pinPath}`,
        '--workers',
        '1',
      ],
      {
        env: {
          ...process.env,
          AIAH_HF_BASE_URL: local.baseUrl,
        },
        timeout: 15_000,
      },
    )

    expect(await readFile(readyFile)).toEqual(Buffer.alloc(0))
    expect(await readFile(targetPath)).toEqual(DATA)
    expect(await readFile(alsoTarget)).toEqual(DATA)
    expect(redirectHits).toBeGreaterThanOrEqual(2)
    expect(connectionHeaders.every(h => h === 'keep-alive')).toBe(true)
    // All 8 sequential range GETs must reuse a single keep-alive TCP socket.
    expect(getSockets.size).toBe(1)
    expect(sockets.size).toBeLessThanOrEqual(4)

    // Verify redirect errors fail permanently.
    local.setHandler((_req, res) => {
      res.writeHead(302)
      res.end()
    })
    const pool = new KeepAlivePool()
    try {
      await expect(pool.request('GET', local.baseUrl)).rejects.toThrow(
        /redirect without Location/,
      )
    } finally {
      pool.closeAll()
    }
  })

  it('worker_threads parallel download verifies SHA-256 and creates range0-ready', async () => {
    await runUpdate()
    const readyFile = join(root, 'threaded-range0.ready')
    let headRequests = 0
    let getRedirects = 0
    const rangeStarts: number[] = []

    local.setHandler((req, res) => {
      const url = req.url ?? ''
      if (!url.startsWith('/cdn/')) {
        if (req.method === 'HEAD') {
          headRequests++
        } else {
          getRedirects++
        }
        res.writeHead(302, {
          Location: `/cdn${url}`,
          'Content-Length': '0',
        })
        res.end()
        return
      }
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Length': String(DATA.length) })
        res.end()
        return
      }
      const [start, end] = parseRangeHeader(req)
      rangeStarts.push(start)
      const slice = state.published.subarray(start, end + 1)
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })

    await download(pinPath, targetPath, {
      baseUrl: local.baseUrl,
      range0Ready: readyFile,
      workers: 2,
      workerThreads: 2,
    })

    const downloaded = await readFile(targetPath)
    expect(downloaded).toEqual(DATA)
    expect(createHash('sha256').update(downloaded).digest('hex')).toBe(SHA)
    expect(await readFile(readyFile)).toEqual(Buffer.alloc(0))
    expect(headRequests).toBe(1)
    expect(getRedirects).toBe(0)
    expect(rangeStarts.toSorted((a, b) => a - b)).toEqual([
      0,
      SPAN,
      2 * SPAN,
      3 * SPAN,
    ])

    state.published = Buffer.concat([
      DATA.subarray(0, SPAN),
      Buffer.from('!'),
      DATA.subarray(SPAN + 1),
    ])
    await expect(
      download(pinPath, targetPath, {
        baseUrl: local.baseUrl,
        workers: 2,
        workerThreads: 2,
      }),
    ).rejects.toThrow(PermanentRangeError)
  })

  it('worker_threads permanent HTTP 404 cancels stalled sibling worker and preserves PermanentRangeError', async () => {
    await runUpdate()
    const calls: number[] = []
    let notifyFirstRead!: () => void
    const firstRead = new Promise<void>(resolve => {
      notifyFirstRead = resolve
    })
    const timers: Array<ReturnType<typeof setTimeout>> = []

    local.setHandler((req, res) => {
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Length': String(DATA.length) })
        res.end()
        return
      }
      const [start, end] = parseRangeHeader(req)
      calls.push(start)
      if (start === 0) {
        const slice = DATA.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
          'Content-Length': String(slice.length),
        })
        res.write(slice.subarray(0, 16))
        notifyFirstRead()
        const timer = setTimeout(() => {
          if (!res.destroyed) {
            res.end(slice.subarray(16))
          }
        }, 5000)
        timers.push(timer)
        res.once('close', () => clearTimeout(timer))
        return
      }
      void firstRead.then(() => {
        res.writeHead(404)
        res.end('missing range')
      })
    })

    const started = performance.now()
    let caught: unknown
    try {
      await download(pinPath, targetPath, {
        baseUrl: local.baseUrl,
        workers: 2,
        workerThreads: 2,
      })
    } catch (error) {
      caught = error
    } finally {
      for (const timer of timers) {
        clearTimeout(timer)
      }
    }

    expect(caught).toBeInstanceOf(PermanentRangeError)
    expect((caught as Error).message).toMatch(/permanent HTTP 404/)
    expect(performance.now() - started).toBeLessThan(3000)

    const snapshot = await readFile(targetPath)
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(await readFile(targetPath)).toEqual(snapshot)
    expect(calls.toSorted((a, b) => a - b)).toEqual([0, SPAN])
  })

  it('splits the final 16 ranges into single jobs under --group-ranges 2', async () => {
    const makeSyntheticPin = (rangeCount: number, span = 64): Pin => {
      const totalBytes = rangeCount * span
      const bounds = Array.from(
        { length: rangeCount },
        (_, i) => [i * span, (i + 1) * span] as const,
      )
      const digests = Array.from({ length: rangeCount }, () => '0'.repeat(64))
      const model = new Model(
        'test/repo',
        REVISION,
        'synthetic.gguf',
        '1'.repeat(64),
        totalBytes,
      )
      return new Pin(model, 16, bounds, digests)
    }

    // 106 ranges -> 45 paired (0..89) + 16 single (90..105) = 61 jobs.
    const jobs106 = buildRangeJobs([['/tmp/a', makeSyntheticPin(106)]], 2)
    expect(jobs106).toHaveLength(61)
    expect(jobs106.slice(0, 45).every(j => j.count === 2)).toBe(true)
    expect(jobs106.slice(45).every(j => j.count === 1)).toBe(true)
    expect(jobs106[44]).toEqual({ targetIdx: 0, first: 88, count: 2 })
    expect(jobs106[45]).toEqual({ targetIdx: 0, first: 90, count: 1 })
    expect(jobs106[60]).toEqual({ targetIdx: 0, first: 105, count: 1 })

    // 107 ranges (odd > 16) -> 45 paired + 17 single = 62 jobs covering all 107 ranges.
    const jobs107 = buildRangeJobs([['/tmp/a', makeSyntheticPin(107)]], 2)
    expect(jobs107).toHaveLength(62)
    expect(jobs107.reduce((acc, j) => acc + j.count, 0)).toBe(107)

    // <= 16 ranges stays paired (8 jobs).
    const jobs16 = buildRangeJobs([['/tmp/a', makeSyntheticPin(16)]], 2)
    expect(jobs16).toHaveLength(8)
    expect(jobs16.every(j => j.count === 2)).toBe(true)

    // Scaling tailSingleRanges = Math.max(16, workers): 24 workers on 106 ranges
    // -> 41 paired (0..81) + 24 single (82..105) = 65 jobs.
    const jobs106w24 = buildRangeJobs(
      [['/tmp/a', makeSyntheticPin(106)]],
      2,
      24,
    )
    expect(jobs106w24).toHaveLength(65)
    expect(jobs106w24.slice(0, 41).every(j => j.count === 2)).toBe(true)
    expect(jobs106w24.slice(41).every(j => j.count === 1)).toBe(true)
    expect(jobs106w24[40]).toEqual({ targetIdx: 0, first: 80, count: 2 })
    expect(jobs106w24[41]).toEqual({ targetIdx: 0, first: 82, count: 1 })
    expect(jobs106w24[64]).toEqual({ targetIdx: 0, first: 105, count: 1 })

    // End-to-end 20-range download with --group-ranges 2: 2 paired + 16 single = 18 HTTP GETs.
    const rangeCount = 20
    const payload = Buffer.alloc(rangeCount * SPAN)
    for (let i = 0; i < payload.length; i++) {
      payload[i] = (i * 31 + 7) & 0xff
    }
    const payloadSha = createHash('sha256').update(payload).digest('hex')
    const digests = Array.from({ length: rangeCount }, (_, i) =>
      createHash('sha256')
        .update(payload.subarray(i * SPAN, (i + 1) * SPAN))
        .digest('hex'),
    )
    const twentyPin = join(root, 'twenty.pin')
    await writeFile(
      twentyPin,
      `${[
        'test/repo',
        REVISION,
        'twenty.gguf',
        payloadSha,
        String(payload.length),
        `ranges ${SPAN} 16`,
        ...digests,
      ].join('\n')}\n`,
      'utf8',
    )
    const seenRanges: Array<readonly [number, number]> = []
    local.setHandler((req, res) => {
      if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Length': String(payload.length) })
        res.end()
        return
      }
      const [start, end] = parseRangeHeader(req)
      seenRanges.push([start, end])
      const slice = payload.subarray(start, end + 1)
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${payload.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })

    await download(twentyPin, targetPath, {
      baseUrl: local.baseUrl,
      groupRanges: 2,
      workers: 4,
      workerThreads: 2,
    })

    expect(await readFile(targetPath)).toEqual(payload)
    expect(seenRanges).toHaveLength(18)
    const sortedRanges = seenRanges.toSorted((a, b) => a[0] - b[0])
    expect(sortedRanges.slice(0, 2)).toEqual([
      [0, 2 * SPAN - 1],
      [2 * SPAN, 4 * SPAN - 1],
    ])
    for (let i = 0; i < 16; i++) {
      const r = 4 + i
      expect(sortedRanges[2 + i]).toEqual([r * SPAN, (r + 1) * SPAN - 1])
    }
  })

  it('coalesces 16 KiB stream chunks up to 512 KiB and flushes tail remainders accurately', async () => {
    const seg0Len = COALESCE_BUFFER_SIZE + 24 * 1024 // 536 KiB (> 512 KiB cap)
    const seg1Len = 300 * 1024 // 300 KiB (< 512 KiB cap, tests remainder flush)
    const payload = Buffer.alloc(seg0Len + seg1Len)
    for (let i = 0; i < payload.length; i++) {
      payload[i] = (i * 17 + 3) & 0xff
    }
    const seg0Sha = createHash('sha256')
      .update(payload.subarray(0, seg0Len))
      .digest('hex')
    const seg1Sha = createHash('sha256')
      .update(payload.subarray(seg0Len))
      .digest('hex')
    const fullSha = createHash('sha256').update(payload).digest('hex')
    const bigPin = join(root, 'coalesce.pin')
    await writeFile(
      bigPin,
      `${[
        'test/repo',
        REVISION,
        'coalesce.gguf',
        fullSha,
        String(payload.length),
        `ranges ${seg0Len} 2`,
        seg0Sha,
        seg1Sha,
      ].join('\n')}\n`,
      'utf8',
    )

    const streamChunked = (data: Buffer) => {
      local.setHandler((req, res) => {
        if (req.method === 'HEAD') {
          res.writeHead(200, { 'Content-Length': String(data.length) })
          res.end()
          return
        }
        const [start, end] = parseRangeHeader(req)
        const slice = data.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${data.length}`,
          'Content-Length': String(slice.length),
        })
        const chunkSize = 16 * 1024
        for (let off = 0; off < slice.length; off += chunkSize) {
          res.write(
            slice.subarray(off, Math.min(off + chunkSize, slice.length)),
          )
        }
        res.end()
      })
    }

    streamChunked(payload)
    await download(bigPin, targetPath, {
      baseUrl: local.baseUrl,
      groupRanges: 2,
      workers: 1,
      workerThreads: 1,
    })
    expect(await readFile(targetPath)).toEqual(payload)

    const corrupted = Buffer.from(payload)
    corrupted[corrupted.length - 1] ^= 0x01
    streamChunked(corrupted)
    await expect(
      download(bigPin, targetPath, {
        baseUrl: local.baseUrl,
        groupRanges: 2,
        workers: 1,
        workerThreads: 1,
      }),
    ).rejects.toThrow(PermanentRangeError)
  })

  it('zero-copy writev batches >256 small chunks across both FileHandle and sync fd paths', async () => {
    const chunkCount = 300
    const chunkSize = 13
    const seg0Len = 1900
    const seg1Len = chunkCount * chunkSize - seg0Len
    const payload = Buffer.alloc(chunkCount * chunkSize)
    for (let i = 0; i < payload.length; i++) {
      payload[i] = (i * 29 + 11) & 0xff
    }
    const seg0Sha = createHash('sha256')
      .update(payload.subarray(0, seg0Len))
      .digest('hex')
    const seg1Sha = createHash('sha256')
      .update(payload.subarray(seg0Len))
      .digest('hex')
    const chunks = Array.from({ length: chunkCount }, (_, idx) =>
      payload.subarray(idx * chunkSize, (idx + 1) * chunkSize),
    )

    // FileHandle (async writev) path.
    await allocate(targetPath, payload.length)
    const fh = await open(targetPath, 'r+')
    try {
      await copySegments(Readable.from(chunks), fh, [
        { offset: 0, length: seg0Len, expected: seg0Sha },
        { offset: seg0Len, length: seg1Len, expected: seg1Sha },
      ])
    } finally {
      await fh.close()
    }
    expect(await readFile(targetPath)).toEqual(payload)

    // Sync fd (writevSync) path.
    const syncPath = join(root, 'writev-sync-target')
    await allocate(syncPath, payload.length)
    const syncFh = await open(syncPath, 'r+')
    try {
      await copySegments(Readable.from(chunks), syncFh.fd, [
        { offset: 0, length: seg0Len, expected: seg0Sha },
        { offset: seg0Len, length: seg1Len, expected: seg1Sha },
      ])
    } finally {
      await syncFh.close()
    }
    expect(await readFile(syncPath)).toEqual(payload)
  })

  it('hedges a stalled tail range across single-thread and main+worker modes and cancels the slower duplicate', async () => {
    await runUpdate()
    const lastStart = 3 * SPAN
    for (const workerThreads of [1, 2] as const) {
      let lastRangeHits = 0
      let stalledClosed = false
      const timers: Array<ReturnType<typeof setTimeout>> = []

      local.setHandler((req, res) => {
        if (req.method === 'HEAD') {
          res.writeHead(200, { 'Content-Length': String(DATA.length) })
          res.end()
          return
        }
        const [start, end] = parseRangeHeader(req)
        const slice = DATA.subarray(start, end + 1)
        if (start === lastStart) {
          lastRangeHits++
          if (lastRangeHits === 1) {
            // Stalled original sends 1 wrong byte (<50% progress) and hangs for 5s.
            res.writeHead(206, {
              'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
              'Content-Length': String(slice.length),
            })
            res.write(Buffer.from([slice[0]! ^ 0xff]))
            const timer = setTimeout(() => {
              if (!res.destroyed) {
                res.end(slice.subarray(1))
              }
            }, 5000)
            timers.push(timer)
            res.once('close', () => {
              stalledClosed = true
              clearTimeout(timer)
            })
            return
          }
        }
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${DATA.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
      })

      const outFile = join(root, `hedged-t${workerThreads}`)
      const started = performance.now()
      try {
        await download(pinPath, outFile, {
          baseUrl: local.baseUrl,
          workers: 2,
          workerThreads,
          hedgeDelayMs: 60,
        })
      } finally {
        for (const timer of timers) {
          clearTimeout(timer)
        }
      }

      expect(performance.now() - started).toBeLessThan(2000)
      expect(lastRangeHits).toBe(2)
      expect(await readFile(outFile)).toEqual(DATA)
      // Give the aborted TCP socket a moment to deliver FIN to the local server.
      await new Promise(resolve => setTimeout(resolve, 40))
      expect(stalledClosed).toBe(true)
    }
  })

  it('supports --quant q5_k_m|q4_k_m in update-model.mts without touching model.pin', async () => {
    const source = join(root, 'Qwen3.5-4B-Q5_K_M.gguf')
    const outPin = join(root, 'model.q5_k_m.pin')
    await writeFile(source, DATA)

    const seenPaths: string[] = []
    local.setHandler((req, res) => {
      if (
        req.method === 'POST' &&
        req.url ===
          '/api/models/unsloth/Qwen3.5-4B-GGUF/paths-info/e87f176479d0855a907a41277aca2f8ee7a09523'
      ) {
        let body = ''
        req.on('data', chunk => {
          body += String(chunk)
        })
        req.on('end', () => {
          seenPaths.push(body)
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(
            JSON.stringify([
              {
                path: 'Qwen3.5-4B-Q5_K_M.gguf',
                size: DATA.length,
                lfs: { oid: SHA },
              },
            ]),
          )
        })
        return
      }
      res.writeHead(404)
      res.end()
    })

    await updateMain(
      ['--quant', 'q5_k_m', '--source', source, '--pin', outPin],
      {
        baseUrl: local.baseUrl,
        rangeSize: SPAN,
        workers: 2,
      },
    )

    expect(seenPaths).toHaveLength(1)
    expect(seenPaths[0]).toContain('Qwen3.5-4B-Q5_K_M.gguf')
    const parsed = readPin(outPin)
    expect(parsed.model.repo).toBe('unsloth/Qwen3.5-4B-GGUF')
    expect(parsed.model.filename).toBe('Qwen3.5-4B-Q5_K_M.gguf')
    expect(parsed.model.digest).toBe(SHA)
    expect(parsed.model.size).toBe(DATA.length)

    // Invalid positional count alongside --quant exits with usage code 2.
    const prevCode = process.exitCode
    const stderrSpy = vi.spyOn(process.stderr, 'write').mockReturnValue(true)
    try {
      await updateMain(['--quant', 'q4_k_m', 'only-one-positional'])
      expect(process.exitCode).toBe(2)
    } finally {
      process.exitCode = prevCode
      stderrSpy.mockRestore()
    }
  })
})
