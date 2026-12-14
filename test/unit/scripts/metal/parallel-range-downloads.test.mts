import { createHash, randomBytes } from 'node:crypto'
import { existsSync } from 'node:fs'
import {
  lstat,
  mkdir,
  mkdtemp,
  readFile,
  readlink,
  rm,
  stat,
  writeFile,
} from 'node:fs/promises'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gzipSync, zstdCompressSync } from 'node:zlib'

import { afterEach, describe, expect, it } from 'vitest'

import {
  PinIntegrityError,
  pullArtifactsFromSession,
  streamUncompressedSingleFileLayer,
} from '../../../../scripts/boot/metal/guest.mts'
import {
  PathTraversalError,
  StreamingFallbackError,
  downloadAndExtractArchiveParallel,
  downloadArchiveWithParallelRanges,
  parseRestoreCacheJobs,
} from '../../../../scripts/boot/metal/restore-caches.mts'
import {
  assertModelSizeWithinWindow,
  stageFamilyGuest,
} from '../../../../scripts/boot/metal/stage.mts'
import {
  ContiguousRangeWatermark,
  STREAM_PROGRESS_BYTES,
  STREAM_PROGRESS_MAGIC,
  STREAM_PROGRESS_STATE,
  download,
  encodeStreamProgress,
} from '../../../../scripts/smolmaxxing/download-model.mts'

function sha256Hex(buf: Buffer): string {
  return createHash('sha256').update(buf).digest('hex')
}

interface TarEntrySpec {
  readonly name: string
  readonly typeFlag?: '0' | '1' | '2' | '5'
  readonly mode?: number
  readonly content?: Buffer
  readonly linkName?: string
  readonly usePaxPath?: boolean
  readonly useGnuLongName?: boolean
}

function buildTarHeaderBlock(
  name: string,
  size: number,
  typeFlag: string,
  mode = 0o644,
  linkName = '',
): Buffer {
  const hdr = Buffer.alloc(512, 0)
  hdr.write(name, 0, Math.min(100, Buffer.byteLength(name)), 'utf8')
  hdr.write(`${mode.toString(8).padStart(7, '0')}\0`, 100, 8, 'ascii')
  hdr.write('0000000\0', 108, 8, 'ascii')
  hdr.write('0000000\0', 116, 8, 'ascii')
  hdr.write(`${size.toString(8).padStart(11, '0')}\0`, 124, 12, 'ascii')
  hdr.write('00000000000\0', 136, 12, 'ascii')
  hdr.fill(0x20, 148, 156)
  hdr[156] = typeFlag.charCodeAt(0)
  if (linkName) {
    hdr.write(linkName, 157, Math.min(100, Buffer.byteLength(linkName)), 'utf8')
  }
  hdr.write('ustar\0', 257, 6, 'ascii')
  hdr.write('00', 263, 2, 'ascii')
  let sum = 0
  for (let i = 0; i < 512; i += 1) {
    sum += hdr[i]!
  }
  hdr.write(`${sum.toString(8).padStart(6, '0')}\0 `, 148, 8, 'ascii')
  return hdr
}

function padTarData(data: Buffer): Buffer {
  const padBytes = (512 - (data.length % 512)) % 512
  return padBytes === 0 ? data : Buffer.concat([data, Buffer.alloc(padBytes)])
}

function buildPaxRecord(key: string, value: string): Buffer {
  const body = ` ${key}=${value}\n`
  let len = Buffer.byteLength(body) + 1
  while (String(len).length + Buffer.byteLength(body) !== len) {
    len = String(len).length + Buffer.byteLength(body)
  }
  return Buffer.from(`${len}${body}`, 'utf8')
}

function buildUstarTar(entries: readonly TarEntrySpec[]): Buffer {
  const parts: Buffer[] = []
  for (const entry of entries) {
    const typeFlag = entry.typeFlag ?? '0'
    const payload = entry.content ?? Buffer.alloc(0)
    const mode = entry.mode ?? (typeFlag === '5' ? 0o755 : 0o644)
    let headerName = entry.name
    if (entry.usePaxPath) {
      const paxBody = buildPaxRecord('path', entry.name)
      parts.push(buildTarHeaderBlock('PaxHeader/entry', paxBody.length, 'x'))
      parts.push(padTarData(paxBody))
      headerName = entry.name.slice(0, 99)
    } else if (entry.useGnuLongName) {
      const longBody = Buffer.from(`${entry.name}\0`, 'utf8')
      parts.push(buildTarHeaderBlock('././@LongLink', longBody.length, 'L'))
      parts.push(padTarData(longBody))
      headerName = entry.name.slice(0, 99)
    }
    parts.push(
      buildTarHeaderBlock(
        headerName,
        typeFlag === '0' ? payload.length : 0,
        typeFlag,
        mode,
        entry.linkName ?? '',
      ),
    )
    if (typeFlag === '0' && payload.length > 0) {
      parts.push(padTarData(payload))
    }
  }
  parts.push(Buffer.alloc(1024, 0))
  return Buffer.concat(parts)
}

function buildUstarSingleFileTar(entryName: string, payload: Buffer): Buffer {
  return buildUstarTar([
    { name: entryName, typeFlag: '0', mode: 0o644, content: payload },
  ])
}

async function startServer(
  handler: http.RequestListener,
): Promise<{ readonly server: http.Server; readonly baseUrl: string }> {
  const server = http.createServer(handler)
  await new Promise<void>(resolveListen => {
    server.listen(0, '127.0.0.1', resolveListen)
  })
  const addr = server.address() as AddressInfo
  return { server, baseUrl: `http://127.0.0.1:${addr.port}` }
}

async function closeServer(server: http.Server): Promise<void> {
  server.closeAllConnections()
  await new Promise<void>(resolveClose => {
    server.close(() => resolveClose())
  })
}

async function waitForFileExists(
  pathname: string,
  timeoutMs = 5000,
): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (existsSync(pathname)) {
      return
    }
    await new Promise(resolveWait => setTimeout(resolveWait, 10))
  }
  throw new Error(`Timed out waiting for ${pathname}`)
}

const tempDirs: string[] = []
const servers: http.Server[] = []
const pendingTimers: Array<ReturnType<typeof setTimeout>> = []

afterEach(async () => {
  while (pendingTimers.length > 0) {
    clearTimeout(pendingTimers.pop()!)
  }
  while (servers.length > 0) {
    await closeServer(servers.pop()!)
  }
  while (tempDirs.length > 0) {
    await rm(tempDirs.pop()!, { recursive: true, force: true })
  }
})

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

describe('restore-caches.mts parallel Range downloads & streaming extraction (H1/F1)', () => {
  it('parses --parallel-download per job without breaking existing flags', () => {
    const jobs = parseRestoreCacheJobs([
      '--job',
      '--key',
      'metal-prefix-v5-a',
      '--restore-key',
      'metal-prefix-v5-',
      '--path',
      '/tmp/prefix',
      '--parallel-download',
      '--job',
      '--key',
      'aiah-kvm-v1-b',
      '--path',
      '/tmp/kvm',
    ])
    expect(jobs).toHaveLength(2)
    expect(jobs[0]!.parallelDownload).toBe(true)
    expect(jobs[1]!.parallelDownload).toBe(false)
  })

  it('downloads archive over 8 parallel Range sockets after redirect and retries transient 503', async () => {
    const payload = randomBytes(512 * 1024 + 137)
    const expectedHash = sha256Hex(payload)
    const rangeHeaders: string[] = []
    let injectedFailure = false

    const blobSrv = await startServer((req, res) => {
      const rangeHeader = req.headers.range
      if (rangeHeader) {
        rangeHeaders.push(rangeHeader)
        const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader)
        if (!match) {
          res.writeHead(400)
          res.end()
          return
        }
        const start = Number(match[1])
        const end = Number(match[2])
        if (!injectedFailure && start > 0) {
          injectedFailure = true
          res.writeHead(503)
          res.end('transient')
          return
        }
        const slice = payload.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${payload.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
        return
      }
      res.writeHead(200, { 'Content-Length': String(payload.length) })
      res.end(payload)
    })
    servers.push(blobSrv.server)

    const redirectSrv = await startServer((_req, res) => {
      res.writeHead(307, { Location: `${blobSrv.baseUrl}/archive.tzst` })
      res.end()
    })
    servers.push(redirectSrv.server)

    const dir = await makeTempDir('aiah-parallel-cache-')
    const dest = join(dir, 'cache.tzst')
    const result = await downloadArchiveWithParallelRanges(
      `${redirectSrv.baseUrl}/signed`,
      dest,
      { concurrency: 8, minBytes: 64 * 1024 },
    )

    expect(result).toEqual({ parallel: true, bytes: payload.length })
    expect(injectedFailure).toBe(true)
    // 1 probe (0-0) + 8 parallel ranges + 1 retry = 10 range requests.
    expect(rangeHeaders[0]).toBe('bytes=0-0')
    expect(rangeHeaders.length).toBe(10)
    expect(sha256Hex(await readFile(dest))).toBe(expectedHash)
  })

  it('hedges a stalled chunk in work-stealing queue and cancels the slower twin cleanly', async () => {
    const payload = randomBytes(256 * 1024 + 51)
    const expectedHash = sha256Hex(payload)
    const slowRange = 'bytes=32768-65535'
    let slowRangeRequests = 0
    let slowRequestClosed = false

    const srv = await startServer((req, res) => {
      const rangeHeader = req.headers.range ?? ''
      const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader)
      if (!match) {
        res.writeHead(200, { 'Content-Length': String(payload.length) })
        res.end(payload)
        return
      }
      const start = Number(match[1])
      const end = Number(match[2])
      const slice = payload.subarray(start, end + 1)
      if (rangeHeader === slowRange) {
        slowRangeRequests += 1
        if (slowRangeRequests === 1) {
          res.writeHead(206, {
            'Content-Range': `bytes ${start}-${end}/${payload.length}`,
            'Content-Length': String(slice.length),
          })
          // Send < 80% of the chunk and stall so the hedged twin beats it.
          res.write(slice.subarray(0, 4096))
          const holdTimer = setTimeout(() => {
            if (!res.destroyed) {
              res.end(slice.subarray(4096))
            }
          }, 5000)
          pendingTimers.push(holdTimer)
          res.once('close', () => {
            clearTimeout(holdTimer)
            slowRequestClosed = true
          })
          return
        }
      }
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${payload.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })
    servers.push(srv.server)

    const dir = await makeTempDir('aiah-hedged-cache-')
    const dest = join(dir, 'hedged.tzst')
    const started = Date.now()
    const result = await downloadArchiveWithParallelRanges(
      `${srv.baseUrl}/archive.tzst`,
      dest,
      {
        concurrency: 4,
        minBytes: 32 * 1024,
        chunkSize: 32 * 1024,
        hedgeDelayMs: 60,
      },
    )
    const elapsedMs = Date.now() - started

    expect(result).toEqual({ parallel: true, bytes: payload.length })
    expect(slowRangeRequests).toBe(2)
    expect(elapsedMs).toBeLessThan(2000)
    expect(sha256Hex(await readFile(dest))).toBe(expectedHash)
    await new Promise(resolveWait => setTimeout(resolveWait, 30))
    expect(slowRequestClosed).toBe(true)
  })

  it('streams zstd+POSIX tar extraction over frontier chunks (nested, PAX/GNU long names, links, workspace-relative)', async () => {
    const dir = await makeTempDir('aiah-stream-tar-')
    const workspace = join(dir, 'workspace')
    const externalCacheDir = join(dir, 'shm-prefix-cache')
    await mkdir(workspace, { recursive: true })

    const largeBin = randomBytes(192 * 1024 + 29)
    const paxPayload = randomBytes(48 * 1024 + 7)
    const gnuPayload = randomBytes(24 * 1024 + 13)
    const paxLeaf = `${'very-long-segment-'.repeat(7)}pax.dat`
    const gnuLeaf = `${'gnu-long-segment-'.repeat(7)}gnu.dat`

    const tarBuf = buildUstarTar([
      { name: '../shm-prefix-cache', typeFlag: '5', mode: 0o755 },
      { name: '../shm-prefix-cache/nested', typeFlag: '5', mode: 0o755 },
      {
        name: '../shm-prefix-cache/nested/hello.bin',
        typeFlag: '0',
        mode: 0o755,
        content: largeBin,
      },
      {
        name: `../shm-prefix-cache/nested/${paxLeaf}`,
        typeFlag: '0',
        mode: 0o644,
        content: paxPayload,
        usePaxPath: true,
      },
      {
        name: `../shm-prefix-cache/nested/${gnuLeaf}`,
        typeFlag: '0',
        mode: 0o644,
        content: gnuPayload,
        useGnuLongName: true,
      },
      {
        name: '../shm-prefix-cache/nested/hello.link',
        typeFlag: '2',
        linkName: 'hello.bin',
      },
      {
        name: '../shm-prefix-cache/nested/hello.hard',
        typeFlag: '1',
        linkName: '../shm-prefix-cache/nested/hello.bin',
      },
    ])
    const zstdArchive = zstdCompressSync(tarBuf)
    expect(zstdArchive.length).toBeGreaterThan(64 * 1024)

    const srv = await startServer((req, res) => {
      const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
      if (!match) {
        res.writeHead(200, { 'Content-Length': String(zstdArchive.length) })
        res.end(zstdArchive)
        return
      }
      const start = Number(match[1])
      const end = Number(match[2])
      const slice = zstdArchive.subarray(start, end + 1)
      const send = () => {
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${zstdArchive.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
      }
      // Delay chunk 0 slightly so later chunks finish first, verifying frontier ordering.
      if (start === 0 && end > 0) {
        const timer = setTimeout(send, 25)
        pendingTimers.push(timer)
        return
      }
      send()
    })
    servers.push(srv.server)

    const result = await downloadAndExtractArchiveParallel(
      `${srv.baseUrl}/cache.tzst`,
      [externalCacheDir],
      {
        compressionMethod: 'zstd-without-long',
        workingDirectory: workspace,
        concurrency: 6,
        minBytes: 16 * 1024,
        chunkSize: 32 * 1024,
      },
    )

    expect(result.parallel).toBe(true)
    expect(result.streamed).toBe(true)
    expect(result.bytes).toBe(zstdArchive.length)
    expect(result.entries).toBe(7)

    const helloPath = join(externalCacheDir, 'nested', 'hello.bin')
    expect(sha256Hex(await readFile(helloPath))).toBe(sha256Hex(largeBin))
    expect((await stat(helloPath)).mode & 0o777).toBe(0o755)
    expect(
      sha256Hex(await readFile(join(externalCacheDir, 'nested', paxLeaf))),
    ).toBe(sha256Hex(paxPayload))
    expect(
      sha256Hex(await readFile(join(externalCacheDir, 'nested', gnuLeaf))),
    ).toBe(sha256Hex(gnuPayload))

    const symlinkPath = join(externalCacheDir, 'nested', 'hello.link')
    expect((await lstat(symlinkPath)).isSymbolicLink()).toBe(true)
    expect(await readlink(symlinkPath)).toBe('hello.bin')

    const hardlinkPath = join(externalCacheDir, 'nested', 'hello.hard')
    expect((await stat(hardlinkPath)).ino).toBe((await stat(helloPath)).ino)
  })

  it('rejects absolute paths, dotdot escapes, and escaping symlinks/hardlinks with PathTraversalError', async () => {
    const dir = await makeTempDir('aiah-traversal-')
    const targetDir = join(dir, 'root')
    await mkdir(targetDir, { recursive: true })

    const cases: Array<{ label: string; entries: TarEntrySpec[] }> = [
      {
        label: 'absolute path',
        entries: [
          { name: '/etc/pwned', typeFlag: '0', content: Buffer.from('x') },
        ],
      },
      {
        label: 'parent traversal',
        entries: [
          { name: '../escape.txt', typeFlag: '0', content: Buffer.from('x') },
        ],
      },
      {
        label: 'escaping symlink',
        entries: [
          {
            name: 'bad-link',
            typeFlag: '2',
            linkName: '../../outside.txt',
          },
        ],
      },
      {
        label: 'escaping hardlink',
        entries: [
          {
            name: 'bad-hard',
            typeFlag: '1',
            linkName: '../outside.txt',
          },
        ],
      },
    ]

    for (const tc of cases) {
      const zstdArchive = zstdCompressSync(buildUstarTar(tc.entries))
      const srv = await startServer((req, res) => {
        const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
        if (!match) {
          res.writeHead(200, { 'Content-Length': String(zstdArchive.length) })
          res.end(zstdArchive)
          return
        }
        const start = Number(match[1])
        const end = Number(match[2])
        const slice = zstdArchive.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${zstdArchive.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
      })
      servers.push(srv.server)

      await expect(
        downloadAndExtractArchiveParallel(
          `${srv.baseUrl}/bad.tzst`,
          [targetDir],
          {
            compressionMethod: 'zstd-without-long',
            workingDirectory: targetDir,
            concurrency: 2,
            minBytes: 1,
            chunkSize: 1024,
          },
        ),
        tc.label,
      ).rejects.toThrow(PathTraversalError)
    }

    expect(existsSync(join(dir, 'escape.txt'))).toBe(false)
  })

  it('signals StreamingFallbackError when server lacks 206 Range support', async () => {
    const dir = await makeTempDir('aiah-stream-fallback-')
    const srv = await startServer((_req, res) => {
      res.writeHead(200, { 'Content-Length': '4' })
      res.end('nope')
    })
    servers.push(srv.server)

    await expect(
      downloadAndExtractArchiveParallel(`${srv.baseUrl}/cache.tzst`, [dir], {
        compressionMethod: 'zstd-without-long',
        workingDirectory: dir,
        concurrency: 4,
        minBytes: 1,
      }),
    ).rejects.toThrow(StreamingFallbackError)
  })

  it('falls back cleanly when server returns 200 OK instead of 206 or archive is below threshold', async () => {
    const payload = randomBytes(128 * 1024 + 19)
    const expectedHash = sha256Hex(payload)
    let nonRangeRequests = 0

    const noRangeSrv = await startServer((_req, res) => {
      nonRangeRequests += 1
      res.writeHead(200, { 'Content-Length': String(payload.length) })
      res.end(payload)
    })
    servers.push(noRangeSrv.server)

    const dir = await makeTempDir('aiah-fallback-cache-')
    const dest200 = join(dir, 'no-range.tzst')
    const res200 = await downloadArchiveWithParallelRanges(
      `${noRangeSrv.baseUrl}/archive`,
      dest200,
      { concurrency: 8, minBytes: 32 * 1024 },
    )
    expect(res200).toEqual({ parallel: false, bytes: payload.length })
    expect(nonRangeRequests).toBe(1)
    expect(sha256Hex(await readFile(dest200))).toBe(expectedHash)

    let smallRangeCount = 0
    const smallSrv = await startServer((req, res) => {
      if (req.headers.range === 'bytes=0-0') {
        smallRangeCount += 1
        res.writeHead(206, {
          'Content-Range': `bytes 0-0/${payload.length}`,
          'Content-Length': '1',
        })
        res.end(payload.subarray(0, 1))
        return
      }
      res.writeHead(200, { 'Content-Length': String(payload.length) })
      res.end(payload)
    })
    servers.push(smallSrv.server)

    const destSmall = join(dir, 'small.tzst')
    const resSmall = await downloadArchiveWithParallelRanges(
      `${smallSrv.baseUrl}/archive`,
      destSmall,
      { concurrency: 8, minBytes: 8 * 1024 * 1024 },
    )
    expect(resSmall).toEqual({ parallel: false, bytes: payload.length })
    expect(smallRangeCount).toBe(1)
    expect(sha256Hex(await readFile(destSmall))).toBe(expectedHash)
  })
})

describe('guest.mts hedged Layer 2 pull, single-pass SHA-256 & early Layer 1 tokenizer export (H2/#7)', () => {
  it('pulls uncompressed tar layer over parallel Range sockets with cross-origin redirect auth stripping and single-pass mtpSha256', async () => {
    const payload = randomBytes(384 * 1024 + 73)
    const tarBlob = buildUstarSingleFileTar('mtp.bin', payload)
    const fileSha = sha256Hex(payload)
    const layerDigest = `sha256:${sha256Hex(tarBlob)}`

    const registryAuthHeaders: Array<string | undefined> = []
    const blobAuthHeaders: Array<string | undefined> = []
    const blobRanges: string[] = []

    const blobSrv = await startServer((req, res) => {
      blobAuthHeaders.push(req.headers.authorization)
      const rangeHeader = req.headers.range
      if (rangeHeader) {
        blobRanges.push(rangeHeader)
        const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader)
        if (!match) {
          res.writeHead(400)
          res.end()
          return
        }
        const start = Number(match[1])
        const end = Number(match[2])
        const slice = tarBlob.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${tarBlob.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
        return
      }
      res.writeHead(200, { 'Content-Length': String(tarBlob.length) })
      res.end(tarBlob)
    })
    servers.push(blobSrv.server)

    const registrySrv = await startServer((req, res) => {
      registryAuthHeaders.push(req.headers.authorization)
      res.writeHead(307, { Location: `${blobSrv.baseUrl}/sas-blob?sig=ok` })
      res.end()
    })
    servers.push(registrySrv.server)

    const outDir = await makeTempDir('aiah-ghcr-parallel-')
    await streamUncompressedSingleFileLayer(
      'aiahpkg/aiah-llama',
      {
        digest: layerDigest,
        mediaType: 'application/vnd.oci.image.layer.v1.tar',
        size: tarBlob.length,
      },
      'secret-ghcr-token',
      {
        imagePath: '/mtp.bin',
        name: 'mtp.bin',
        expected: fileSha,
        verify: 'sha256',
      },
      outDir,
      {
        blobUrl: `${registrySrv.baseUrl}/v2/aiahpkg/aiah-llama/blobs/${layerDigest}`,
        concurrency: 6,
        minParallelBytes: 64 * 1024,
      },
    )

    expect(registryAuthHeaders).toEqual(['Bearer secret-ghcr-token'])
    expect(blobAuthHeaders.every(h => h === undefined)).toBe(true)
    // 1 ustar header probe (0-511) + 6 parallel payload/tail ranges = 7 range requests.
    expect(blobRanges[0]).toBe('bytes=0-511')
    expect(blobRanges).toHaveLength(7)
    expect(sha256Hex(await readFile(join(outDir, 'mtp.bin')))).toBe(fileSha)
    expect(existsSync(join(outDir, '.mtp.bin.part'))).toBe(false)
  })

  it('hedges a stalled Layer 2 chunk over 8-socket work-stealing queue and verifies single-pass mtpSha256 in memory', async () => {
    const payload = randomBytes(256 * 1024 + 41)
    const tarBlob = buildUstarSingleFileTar('mtp.bin', payload)
    const fileSha = sha256Hex(payload)
    // Intentionally pass a non-matching layer digest while mtpSha256 is pinned to
    // prove single-pass fileHash skips redundant layerHash when header+tail+expected verify.
    const unverifiedLayerDigest = `sha256:${'a'.repeat(64)}`
    const stalledRange = `bytes=${512 + 32 * 1024}-${512 + 64 * 1024 - 1}`
    let stalledAttempts = 0
    let stalledAborted = false

    const srv = await startServer((req, res) => {
      const rangeHeader = req.headers.range ?? ''
      const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader)
      if (!match) {
        res.writeHead(200, { 'Content-Length': String(tarBlob.length) })
        res.end(tarBlob)
        return
      }
      const start = Number(match[1])
      const end = Number(match[2])
      const slice = tarBlob.subarray(start, end + 1)
      if (rangeHeader === stalledRange) {
        stalledAttempts += 1
        if (stalledAttempts === 1) {
          res.writeHead(206, {
            'Content-Range': `bytes ${start}-${end}/${tarBlob.length}`,
            'Content-Length': String(slice.length),
          })
          res.write(slice.subarray(0, 2048))
          const holdTimer = setTimeout(() => {
            if (!res.destroyed) {
              res.end(slice.subarray(2048))
            }
          }, 5000)
          pendingTimers.push(holdTimer)
          res.once('close', () => {
            clearTimeout(holdTimer)
            stalledAborted = true
          })
          return
        }
      }
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${tarBlob.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })
    servers.push(srv.server)

    const outDir = await makeTempDir('aiah-ghcr-hedged-')
    const started = Date.now()
    await streamUncompressedSingleFileLayer(
      'aiahpkg/aiah-llama',
      {
        digest: unverifiedLayerDigest,
        mediaType: 'application/vnd.oci.image.layer.v1.tar',
        size: tarBlob.length,
      },
      'tok',
      {
        imagePath: '/mtp.bin',
        name: 'mtp.bin',
        expected: fileSha,
        verify: 'sha256',
      },
      outDir,
      {
        blobUrl: `${srv.baseUrl}/blob`,
        concurrency: 8,
        minParallelBytes: 32 * 1024,
        chunkSize: 32 * 1024,
        hedgeDelayMs: 60,
      },
    )

    expect(Date.now() - started).toBeLessThan(2000)
    expect(stalledAttempts).toBe(2)
    expect(sha256Hex(await readFile(join(outDir, 'mtp.bin')))).toBe(fileSha)
    expect(existsSync(join(outDir, '.mtp.bin.part'))).toBe(false)
    await new Promise(resolveWait => setTimeout(resolveWait, 30))
    expect(stalledAborted).toBe(true)
  })

  it('rejects payload SHA-256 mismatch and layer digest mismatch when expected is absent with PinIntegrityError', async () => {
    const payload = randomBytes(192 * 1024 + 11)
    const tarBlob = buildUstarSingleFileTar('mtp.bin', payload)
    const layerDigest = `sha256:${sha256Hex(tarBlob)}`

    const srv = await startServer((req, res) => {
      const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
      if (match) {
        const start = Number(match[1])
        const end = Number(match[2])
        const slice = tarBlob.subarray(start, end + 1)
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${tarBlob.length}`,
          'Content-Length': String(slice.length),
        })
        res.end(slice)
        return
      }
      res.writeHead(200, { 'Content-Length': String(tarBlob.length) })
      res.end(tarBlob)
    })
    servers.push(srv.server)

    const outDir = await makeTempDir('aiah-ghcr-mismatch-')

    await expect(
      streamUncompressedSingleFileLayer(
        'aiahpkg/aiah-llama',
        { digest: layerDigest, size: tarBlob.length },
        'tok',
        {
          imagePath: '/mtp.bin',
          name: 'mtp.bin',
          expected: '0'.repeat(64),
          verify: 'sha256',
        },
        outDir,
        {
          blobUrl: `${srv.baseUrl}/blob`,
          concurrency: 6,
          minParallelBytes: 32 * 1024,
        },
      ),
    ).rejects.toThrow(PinIntegrityError)
    expect(existsSync(join(outDir, '.mtp.bin.part'))).toBe(false)
    expect(existsSync(join(outDir, 'mtp.bin'))).toBe(false)

    // When artifact.expected is absent, layerHash must still reject mismatched layer.digest.
    await expect(
      streamUncompressedSingleFileLayer(
        'aiahpkg/aiah-llama',
        { digest: `sha256:${'f'.repeat(64)}`, size: tarBlob.length },
        'tok',
        {
          imagePath: '/mtp.bin',
          name: 'mtp.bin',
          expected: '',
          verify: 'sha256',
        },
        outDir,
        {
          blobUrl: `${srv.baseUrl}/blob`,
          concurrency: 6,
          minParallelBytes: 32 * 1024,
        },
      ),
    ).rejects.toThrow(PinIntegrityError)
    expect(existsSync(join(outDir, '.mtp.bin.part'))).toBe(false)
  })

  it('exports Layer 1 aiah-metal-tokenizer into guestCacheDir and touches AIAH_METAL_TOK_READY_FILE before Layer 2 completes', async () => {
    const tokenizerBytes = randomBytes(16 * 1024 + 5)
    const tokenizerSha = sha256Hex(tokenizerBytes)
    const layer0Gzip = gzipSync(
      buildUstarTar([
        { name: 'aiah-metal.elf', typeFlag: '0', content: Buffer.from('elf') },
      ]),
    )
    const layer1Gzip = gzipSync(
      buildUstarTar([
        {
          name: 'usr/local/bin/aiah-metal-tokenizer',
          typeFlag: '0',
          mode: 0o755,
          content: tokenizerBytes,
        },
      ]),
    )
    const mtpBytes = randomBytes(96 * 1024 + 17)
    const mtpSha = sha256Hex(mtpBytes)
    const layer2Tar = buildUstarSingleFileTar('mtp.bin', mtpBytes)

    const layer0Digest = `sha256:${sha256Hex(layer0Gzip)}`
    const layer1Digest = `sha256:${sha256Hex(layer1Gzip)}`
    const layer2Digest = `sha256:${sha256Hex(layer2Tar)}`

    let releaseLayer2!: () => void
    let layer2Released = false
    const layer2Gate = new Promise<void>(resolveGate => {
      releaseLayer2 = () => {
        layer2Released = true
        resolveGate()
      }
    })

    const srv = await startServer((req, res) => {
      if (req.url === `/blobs/${layer1Digest}`) {
        res.writeHead(200, { 'Content-Length': String(layer1Gzip.length) })
        res.end(layer1Gzip)
        return
      }
      if (req.url === `/blobs/${layer2Digest}`) {
        void layer2Gate.then(() => {
          const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
          if (match) {
            const start = Number(match[1])
            const end = Number(match[2])
            const slice = layer2Tar.subarray(start, end + 1)
            res.writeHead(206, {
              'Content-Range': `bytes ${start}-${end}/${layer2Tar.length}`,
              'Content-Length': String(slice.length),
            })
            res.end(slice)
            return
          }
          res.writeHead(200, { 'Content-Length': String(layer2Tar.length) })
          res.end(layer2Tar)
        })
        return
      }
      res.writeHead(404)
      res.end()
    })
    servers.push(srv.server)

    const rootDir = await makeTempDir('aiah-early-tok-')
    const outDir = join(rootDir, 'guest')
    const guestCacheDir = join(rootDir, 'metal-bin')
    const tokReadyFile = join(rootDir, 'tok.ready')
    await mkdir(outDir, { recursive: true })
    const exportedToCache = new Set<string>()

    const pullPromise = pullArtifactsFromSession(
      {
        repo: 'aiahpkg/aiah-llama',
        bearer: 'tok',
        layers: [
          { digest: layer0Digest, size: layer0Gzip.length },
          { digest: layer1Digest, size: layer1Gzip.length },
          {
            digest: layer2Digest,
            mediaType: 'application/vnd.oci.image.layer.v1.tar',
            size: layer2Tar.length,
          },
        ],
      },
      outDir,
      [
        {
          imagePath: '/usr/local/bin/aiah-metal-tokenizer',
          name: 'aiah-metal-tokenizer',
          expected: tokenizerSha,
          verify: 'sha256',
        },
        {
          imagePath: '/mtp.bin',
          name: 'mtp.bin',
          expected: mtpSha,
          verify: 'sha256',
        },
      ],
      {
        blobBaseUrl: `${srv.baseUrl}/blobs`,
        guestCacheDir,
        tokenizerReadyFile: tokReadyFile,
        exportedToCache,
        singleFileLayerOptions: {
          concurrency: 4,
          minParallelBytes: 32 * 1024,
        },
      },
    )

    // Layer 1 tokenizer must be exported and ready BEFORE Layer 2 is even released.
    await waitForFileExists(tokReadyFile, 3000)
    expect(layer2Released).toBe(false)
    const cachedTokPath = join(guestCacheDir, 'aiah-metal-tokenizer')
    expect(sha256Hex(await readFile(cachedTokPath))).toBe(tokenizerSha)
    expect((await stat(cachedTokPath)).mode & 0o777).toBe(0o755)
    expect(exportedToCache.has('aiah-metal-tokenizer')).toBe(true)

    releaseLayer2()
    await pullPromise

    expect(sha256Hex(await readFile(join(outDir, 'mtp.bin')))).toBe(mtpSha)
    expect(
      sha256Hex(await readFile(join(outDir, 'aiah-metal-tokenizer'))),
    ).toBe(tokenizerSha)
  })

  it('falls back to single-stream when server returns 200 OK instead of 206', async () => {
    const payload = randomBytes(128 * 1024 + 5)
    const tarBlob = buildUstarSingleFileTar('mtp.bin', payload)
    const fileSha = sha256Hex(payload)
    const layerDigest = `sha256:${sha256Hex(tarBlob)}`
    let requestCount = 0

    const srv = await startServer((_req, res) => {
      requestCount += 1
      res.writeHead(200, { 'Content-Length': String(tarBlob.length) })
      res.end(tarBlob)
    })
    servers.push(srv.server)

    const outDir = await makeTempDir('aiah-ghcr-fallback-')
    await streamUncompressedSingleFileLayer(
      'aiahpkg/aiah-llama',
      { digest: layerDigest, size: tarBlob.length },
      'tok',
      {
        imagePath: '/mtp.bin',
        name: 'mtp.bin',
        expected: fileSha,
        verify: 'sha256',
      },
      outDir,
      {
        blobUrl: `${srv.baseUrl}/blob`,
        concurrency: 6,
        minParallelBytes: 32 * 1024,
      },
    )

    expect(requestCount).toBe(1)
    expect(sha256Hex(await readFile(join(outDir, 'mtp.bin')))).toBe(fileSha)
  })
})

describe('stage.mts early model window guard (B1) & download-model.mts tail-hedge (#7)', () => {
  it('fails fast before downloading when pinned model exceeds guest modelMaxBytes', () => {
    expect(() =>
      assertModelSizeWithinWindow(12 * 1024 ** 3, 12 * 1024 ** 3, 'Qwen3.5-4B'),
    ).not.toThrow()
    expect(() =>
      assertModelSizeWithinWindow(
        12 * 1024 ** 3 + 1,
        12 * 1024 ** 3,
        'Qwen3.5-4B',
      ),
    ).toThrow(/exceeds Qwen3\.5-4B guest window/)
  })

  it('hedges a tail range that stalls after 60% progress, overlaps beforeAllocate with HEAD, and returns on worker-done', async () => {
    const span = 64
    const data = randomBytes(span * 4)
    const dir = await makeTempDir('aiah-dl-hedge60-')
    const pinPath = join(dir, 'model.pin')
    const outPath = join(dir, 'model.gguf')
    const digests = [0, 1, 2, 3].map(i =>
      sha256Hex(data.subarray(i * span, (i + 1) * span)),
    )
    const pinContent = [
      'org/model',
      'a'.repeat(40),
      'model.gguf',
      sha256Hex(data),
      String(data.length),
      `ranges ${span} 2`,
      ...digests,
      '',
    ].join('\n')
    await writeFile(pinPath, pinContent, 'utf8')

    let headSeenBeforeGate = false
    let releaseGate!: () => void
    const mountGate = new Promise<void>(resolveGate => {
      releaseGate = resolveGate
    })
    const lastStart = 3 * span
    let lastRangeHits = 0

    const srv = await startServer((req, res) => {
      if (req.method === 'HEAD') {
        headSeenBeforeGate = true
        releaseGate()
        res.writeHead(200, { 'Content-Length': String(data.length) })
        res.end()
        return
      }
      const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
      if (!match) {
        res.writeHead(400)
        res.end()
        return
      }
      const start = Number(match[1])
      const end = Number(match[2])
      const slice = data.subarray(start, end + 1)
      if (start === lastStart) {
        lastRangeHits += 1
        if (lastRangeHits === 1) {
          // Send 60% (>50% old blind spot, <80% new threshold) and stall.
          const sixtyPct = Math.floor(slice.length * 0.6)
          res.writeHead(206, {
            'Content-Range': `bytes ${start}-${end}/${data.length}`,
            'Content-Length': String(slice.length),
          })
          res.write(slice.subarray(0, sixtyPct))
          const holdTimer = setTimeout(() => {
            if (!res.destroyed) {
              res.end(slice.subarray(sixtyPct))
            }
          }, 5000)
          pendingTimers.push(holdTimer)
          res.once('close', () => clearTimeout(holdTimer))
          return
        }
      }
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${data.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
    })
    servers.push(srv.server)

    const started = Date.now()
    await download(pinPath, outPath, {
      baseUrl: srv.baseUrl,
      workers: 2,
      workerThreads: 2,
      hedgeDelayMs: 60,
      beforeAllocate: () => mountGate,
    })

    expect(headSeenBeforeGate).toBe(true)
    expect(lastRangeHits).toBe(2)
    expect(Date.now() - started).toBeLessThan(2000)
    expect(await readFile(outPath)).toEqual(data)
  })

  it('tracks contiguous verified-prefix watermarks and encodes 32-byte stream progress headers', () => {
    const wm = new ContiguousRangeWatermark([
      [0, 100],
      [100, 250],
      [250, 400],
    ])
    expect(wm.verifiedBytes).toBe(0)
    expect(wm.isComplete).toBe(false)
    expect(wm.markRangeDone(1)).toBe(0)
    expect(wm.markRangeDone(0)).toBe(250)
    expect(wm.markRangeDone(2)).toBe(400)
    expect(wm.isComplete).toBe(true)

    const buf = encodeStreamProgress(STREAM_PROGRESS_STATE.STREAMING, 250, 400)
    expect(buf.byteLength).toBe(STREAM_PROGRESS_BYTES)
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
    expect(view.getUint32(0, true)).toBe(STREAM_PROGRESS_MAGIC)
    expect(view.getUint32(4, true)).toBe(STREAM_PROGRESS_STATE.STREAMING)
    expect(Number(view.getBigUint64(8, true))).toBe(250)
    expect(Number(view.getBigUint64(16, true))).toBe(400)
  })

  it('wires streaming-weight invariants across qwen35.c, aiah-kvm.c, prepare.sh, and gemma-boot.yml', async () => {
    const repoRoot = fileURLToPath(new URL('../../../../', import.meta.url))
    const qwenSrc = await readFile(
      join(repoRoot, 'scripts/boot/metal/kernel/qwen35.c'),
      'utf8',
    )
    const kvmSrc = await readFile(
      join(repoRoot, 'scripts/boot/metal/aiah-kvm.c'),
      'utf8',
    )
    const prepareSrc = await readFile(
      join(repoRoot, '.github/actions/prepare-gemma/prepare.sh'),
      'utf8',
    )
    const workflowSrc = await readFile(
      join(repoRoot, '.github/workflows/gemma-boot.yml'),
      'utf8',
    )

    // qwen35.c must compute relative offsets during tensor registration and shift by data_off after weights_base.
    expect(qwenSrc).toContain('qwen_tensor_end_rel_off')
    expect(qwenSrc).not.toContain('qwen_tensor_end_file_off')
    expect(qwenSrc).toContain('qwen_embd_end_off += data_off;')
    expect(qwenSrc).toContain('qwen_lm_head_end_off += data_off;')
    expect(qwenSrc).toContain('qwen_layer_end_off[il] += data_off;')
    // Batch and multi-req workers must snapshot mfb_stream_active on BSP before run_parallel_tid.
    expect(qwenSrc).toContain('mfb_stream_active = stream_weights_is_active();')
    expect(qwenSrc).toContain('int stream_active = mfb_stream_active;')
    expect(qwenSrc).toContain(
      'if (__builtin_expect(stream_active, 0) &&\n      (compute_lm != 0 || qwen_capture_h_f16 != (uint16_t *)0)) {',
    )
    const mrWorkerIdx = qwenSrc.indexOf(
      'static void model_forward_multi_req_worker(',
    )
    const mrSpecWorkerIdx = qwenSrc.indexOf(
      'static void model_forward_multi_req_spec_worker(',
    )
    expect(mrWorkerIdx).toBeGreaterThan(0)
    expect(mrSpecWorkerIdx).toBeGreaterThan(mrWorkerIdx)
    const mrBody = qwenSrc.slice(mrWorkerIdx, mrSpecWorkerIdx)
    const mrSpecBody = qwenSrc.slice(mrSpecWorkerIdx)
    expect(mrBody).toContain('stream_weights_wait(qwen_embd_end_off)')
    expect(mrBody).toContain('stream_weights_wait(qwen_layer_end_off[il])')
    expect(mrBody).toContain('stream_weights_wait(qwen_lm_head_end_off)')
    expect(mrSpecBody).toContain('stream_weights_wait(qwen_embd_end_off)')
    expect(mrSpecBody).toContain('stream_weights_wait(qwen_layer_end_off[il])')
    expect(mrSpecBody).toContain('stream_weights_wait(qwen_lm_head_end_off)')

    // aiah-kvm.c must synchronously seed the initial StreamProgressHeader before starting the watcher thread/vCPU 0.
    const initMagicIdx = kvmSrc.indexOf('uint32_t init_magic =')
    const watcherCreateIdx = kvmSrc.indexOf(
      'pthread_create(&stream_prog_thread',
    )
    expect(initMagicIdx).toBeGreaterThan(0)
    expect(watcherCreateIdx).toBeGreaterThan(initMagicIdx)

    // prepare.sh must overlap download with Call 1 via setsid + AIAH_METAL_GUEST_READY_FILE + GITHUB_STATE handoff.
    expect(prepareSrc).toContain(
      'AIAH_METAL_GUEST_READY_FILE="$guest_ready_file"',
    )
    expect(prepareSrc).toContain('echo "metal_fetch_pid=$streaming_fetch_pid"')
    expect(prepareSrc).toContain('STATE_metal_fetch_pid')
    expect(prepareSrc).toContain('fetch_late_rc=0')

    // gemma-boot.yml must expose opt-in stream_weights input (default false).
    expect(workflowSrc).toContain('stream_weights:')
    expect(workflowSrc).toContain(
      "AIAH_METAL_STREAM_WEIGHTS: ${{ inputs.stream_weights && '1' || '0' }}",
    )
  })

  it('writes and finalizes a 4096-byte progressFile end-to-end in download() (threaded and single-thread)', async () => {
    const dir = await makeTempDir('aiah-dl-progress-')
    const payload = randomBytes(256)
    const rangeSize = 64
    const digests: string[] = []
    for (let off = 0; off < payload.byteLength; off += rangeSize) {
      digests.push(
        createHash('sha256')
          .update(payload.subarray(off, off + rangeSize))
          .digest('hex'),
      )
    }
    const fullDigest = createHash('sha256').update(payload).digest('hex')
    const pinPath = join(dir, 'model.pin')
    await writeFile(
      pinPath,
      [
        'test/repo',
        'a'.repeat(40),
        'model.gguf',
        fullDigest,
        String(payload.byteLength),
        `ranges ${rangeSize} 2`,
        ...digests,
      ].join('\n') + '\n',
    )

    const server = http.createServer((req, res) => {
      if (req.method === 'HEAD') {
        res.writeHead(200, {
          'content-length': String(payload.byteLength),
          'accept-ranges': 'bytes',
        })
        res.end()
        return
      }
      const rangeHeader = req.headers.range ?? ''
      const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader)
      if (!m) {
        res.writeHead(416)
        res.end()
        return
      }
      const start = Number(m[1])
      const end = Number(m[2])
      const slice = payload.subarray(start, end + 1)
      res.writeHead(206, {
        'content-length': String(slice.byteLength),
        'content-range': `bytes ${start}-${end}/${payload.byteLength}`,
      })
      res.end(slice)
    })
    await new Promise<void>(resolveListen => {
      server.listen(0, '127.0.0.1', resolveListen)
    })
    const { port } = server.address() as AddressInfo
    const baseUrl = `http://127.0.0.1:${port}`

    try {
      for (const workerThreads of [1, 2]) {
        const outPath = join(dir, `model-t${workerThreads}.gguf`)
        const progressFile = join(
          dir,
          `nested-t${workerThreads}`,
          'stream-progress.bin',
        )
        await download(pinPath, outPath, {
          baseUrl,
          workers: 2,
          workerThreads,
          progressFile,
        })
        const st = await stat(progressFile)
        expect(st.size).toBe(4096)
        const raw = await readFile(progressFile)
        const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
        expect(view.getUint32(0, true)).toBe(STREAM_PROGRESS_MAGIC)
        expect(view.getUint32(4, true)).toBe(STREAM_PROGRESS_STATE.COMPLETE)
        expect(Number(view.getBigUint64(8, true))).toBe(payload.byteLength)
        expect(Number(view.getBigUint64(16, true))).toBe(payload.byteLength)
        expect(await readFile(outPath)).toEqual(payload)
      }
    } finally {
      await new Promise<void>(resolveClose => {
        server.close(() => resolveClose())
      })
    }
  })

  it('advances verified_end mid-stream for un-hedged ranges, after disk write on hedged wins, and writes ERROR on failure', async () => {
    const dir = await makeTempDir('aiah-dl-stream-mid-')
    const payload = randomBytes(256)
    const rangeSize = 64
    const digests: string[] = []
    for (let off = 0; off < payload.byteLength; off += rangeSize) {
      digests.push(sha256Hex(payload.subarray(off, off + rangeSize)))
    }
    const pinPath = join(dir, 'model.pin')
    await writeFile(
      pinPath,
      [
        'test/repo',
        'a'.repeat(40),
        'model.gguf',
        sha256Hex(payload),
        String(payload.byteLength),
        `ranges ${rangeSize} 2`,
        ...digests,
      ].join('\n') + '\n',
    )

    const readProgress = async (filePath: string) => {
      const raw = await readFile(filePath)
      const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
      return {
        size: raw.byteLength,
        magic: view.getUint32(0, true),
        state: view.getUint32(4, true),
        verifiedEnd: Number(view.getBigUint64(8, true)),
        totalBytes: Number(view.getBigUint64(16, true)),
      }
    }

    const waitForVerifiedEnd = async (
      filePath: string,
      targetBytes: number,
      timeoutMs = 5000,
    ) => {
      const deadline = Date.now() + timeoutMs
      while (Date.now() < deadline) {
        if (existsSync(filePath)) {
          const p = await readProgress(filePath)
          if (p.verifiedEnd >= targetBytes) {
            return p
          }
        }
        await new Promise(resolveWait => setTimeout(resolveWait, 10))
      }
      throw new Error(
        `Timed out waiting for progressFile verifiedEnd >= ${targetBytes}`,
      )
    }

    // 1. Un-hedged mid-stream advancement for both workerThreads=1 and workerThreads=2:
    // Hold ranges 2..3 (>= 128) behind a gate while ranges 0..1 complete normally.
    for (const workerThreads of [1, 2]) {
      let releaseTail!: () => void
      const tailGate = new Promise<void>(resolveGate => {
        releaseTail = resolveGate
      })
      const server = http.createServer((req, res) => {
        if (req.method === 'HEAD') {
          res.writeHead(200, {
            'content-length': String(payload.byteLength),
            'accept-ranges': 'bytes',
          })
          res.end()
          return
        }
        const m = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
        if (!m) {
          res.writeHead(416)
          res.end()
          return
        }
        const start = Number(m[1])
        const end = Number(m[2])
        const slice = payload.subarray(start, end + 1)
        const send = () => {
          res.writeHead(206, {
            'content-length': String(slice.byteLength),
            'content-range': `bytes ${start}-${end}/${payload.byteLength}`,
          })
          res.end(slice)
        }
        if (start >= 128) {
          void tailGate.then(send)
        } else {
          send()
        }
      })
      await new Promise<void>(resolveListen => {
        server.listen(0, '127.0.0.1', resolveListen)
      })
      const { port } = server.address() as AddressInfo
      const outPath = join(dir, `mid-t${workerThreads}.gguf`)
      const progressFile = join(dir, `mid-t${workerThreads}.progress`)

      try {
        const dlPromise = download(pinPath, outPath, {
          baseUrl: `http://127.0.0.1:${port}`,
          workers: 2,
          workerThreads,
          hedgeDelayMs: 60_000,
          progressFile,
        })
        const mid = await waitForVerifiedEnd(progressFile, 128)
        expect(mid.size).toBe(4096)
        expect(mid.magic).toBe(STREAM_PROGRESS_MAGIC)
        expect(mid.state).toBe(STREAM_PROGRESS_STATE.STREAMING)
        expect(mid.verifiedEnd).toBe(128)
        expect(mid.totalBytes).toBe(256)
        const onDiskMid = await readFile(outPath)
        expect(onDiskMid.subarray(0, 128)).toEqual(payload.subarray(0, 128))
        releaseTail()
        await dlPromise
        const done = await readProgress(progressFile)
        expect(done.state).toBe(STREAM_PROGRESS_STATE.COMPLETE)
        expect(done.verifiedEnd).toBe(256)
      } finally {
        releaseTail()
        await new Promise<void>(resolveClose => {
          server.close(() => resolveClose())
        })
      }
    }

    // 2. Hedged win ordering: 5 ranges (320 B), workers=3. Range 0 stalls on attempt 1,
    // Ranges 1..3 finish immediately (60% progress -> triggers hedge on Range 0 while
    // Range 4 stays gated), and we verify bytes [0..256) are ALREADY written to disk
    // the instant verifiedEnd hits 256.
    {
      const hedgePayload = randomBytes(320)
      const hedgeDigests: string[] = []
      for (let off = 0; off < hedgePayload.byteLength; off += rangeSize) {
        hedgeDigests.push(
          sha256Hex(hedgePayload.subarray(off, off + rangeSize)),
        )
      }
      const hedgePinPath = join(dir, 'hedge-model.pin')
      await writeFile(
        hedgePinPath,
        [
          'test/repo',
          'a'.repeat(40),
          'model.gguf',
          sha256Hex(hedgePayload),
          String(hedgePayload.byteLength),
          `ranges ${rangeSize} 3`,
          ...hedgeDigests,
        ].join('\n') + '\n',
      )
      let range0Requests = 0
      let releaseTail!: () => void
      const tailGate = new Promise<void>(resolveGate => {
        releaseTail = resolveGate
      })
      const stalledResponses: http.ServerResponse[] = []
      const server = http.createServer((req, res) => {
        if (req.method === 'HEAD') {
          res.writeHead(200, {
            'content-length': String(hedgePayload.byteLength),
            'accept-ranges': 'bytes',
          })
          res.end()
          return
        }
        const m = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
        if (!m) {
          res.writeHead(416)
          res.end()
          return
        }
        const start = Number(m[1])
        const end = Number(m[2])
        const slice = hedgePayload.subarray(start, end + 1)
        const send = () => {
          if (res.writableEnded || res.destroyed) {
            return
          }
          res.writeHead(206, {
            'content-length': String(slice.byteLength),
            'content-range': `bytes ${start}-${end}/${hedgePayload.byteLength}`,
          })
          res.end(slice)
        }
        if (start === 0) {
          range0Requests++
          if (range0Requests === 1) {
            // Stall original Range 0 request after headers until aborted by hedge.
            res.writeHead(206, {
              'content-length': String(slice.byteLength),
              'content-range': `bytes ${start}-${end}/${hedgePayload.byteLength}`,
            })
            stalledResponses.push(res)
            return
          }
          send()
          return
        }
        if (start < 256) {
          // Complete Ranges 1..3 quickly so hedge threshold (60% progress) triggers on Range 0.
          send()
          return
        }
        void tailGate.then(send)
      })
      await new Promise<void>(resolveListen => {
        server.listen(0, '127.0.0.1', resolveListen)
      })
      const { port } = server.address() as AddressInfo
      const outPath = join(dir, 'hedged.gguf')
      const progressFile = join(dir, 'hedged.progress')

      try {
        const dlPromise = download(hedgePinPath, outPath, {
          baseUrl: `http://127.0.0.1:${port}`,
          workers: 3,
          workerThreads: 2,
          hedgeDelayMs: 25,
          progressFile,
        })
        const mid = await waitForVerifiedEnd(progressFile, 256)
        expect(range0Requests).toBeGreaterThanOrEqual(2)
        expect(mid.state).toBe(STREAM_PROGRESS_STATE.STREAMING)
        const onDisk = await readFile(outPath)
        expect(onDisk.subarray(0, 256)).toEqual(hedgePayload.subarray(0, 256))
        releaseTail()
        await dlPromise
        const done = await readProgress(progressFile)
        expect(done.state).toBe(STREAM_PROGRESS_STATE.COMPLETE)
        expect(done.verifiedEnd).toBe(320)
      } finally {
        releaseTail()
        for (const r of stalledResponses) {
          r.destroy()
        }
        await new Promise<void>(resolveClose => {
          server.close(() => resolveClose())
        })
      }
    }

    // 3. Download failure finalizes progressFile with STREAM_PROGRESS_STATE.ERROR.
    {
      const server = http.createServer((req, res) => {
        if (req.method === 'HEAD') {
          res.writeHead(200, {
            'content-length': String(payload.byteLength),
            'accept-ranges': 'bytes',
          })
          res.end()
          return
        }
        const m = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '')
        if (!m) {
          res.writeHead(416)
          res.end()
          return
        }
        const start = Number(m[1])
        const end = Number(m[2])
        const slice = Buffer.from(payload.subarray(start, end + 1))
        if (start === 128) {
          slice[0] = (slice[0]! ^ 0xff) & 0xff
        }
        res.writeHead(206, {
          'content-length': String(slice.byteLength),
          'content-range': `bytes ${start}-${end}/${payload.byteLength}`,
        })
        res.end(slice)
      })
      await new Promise<void>(resolveListen => {
        server.listen(0, '127.0.0.1', resolveListen)
      })
      const { port } = server.address() as AddressInfo
      const outPath = join(dir, 'corrupt.gguf')
      const progressFile = join(dir, 'corrupt.progress')

      try {
        await expect(
          download(pinPath, outPath, {
            baseUrl: `http://127.0.0.1:${port}`,
            workers: 2,
            workerThreads: 1,
            maxAttempts: 1,
            progressFile,
          }),
        ).rejects.toThrow()
        const failed = await readProgress(progressFile)
        expect(failed.magic).toBe(STREAM_PROGRESS_MAGIC)
        expect(failed.state).toBe(STREAM_PROGRESS_STATE.ERROR)
      } finally {
        await new Promise<void>(resolveClose => {
          server.close(() => resolveClose())
        })
      }
    }
  })

  it('stageFamilyGuest honors verifiedSha256 when size matches and rehashes on size mismatch', async () => {
    const dir = await makeTempDir('aiah-stage-verified-')
    const modelPath = join(dir, 'model.gguf')
    const data = randomBytes(1024)
    await writeFile(modelPath, data)
    const realDigest = sha256Hex(data)
    const preVerifiedDigest = 'b'.repeat(64)

    const fastDir = join(dir, 'guest-fast')
    const fast = await stageFamilyGuest(
      fastDir,
      modelPath,
      'qwen35',
      undefined,
      {
        quantProfile: 'q4_k_m',
        verifiedSha256: preVerifiedDigest,
        verifiedBytes: data.byteLength,
      },
    )
    expect(fast.modelSha256).toBe(preVerifiedDigest)
    expect((await readFile(join(fastDir, 'model.sha256'), 'utf8')).trim()).toBe(
      preVerifiedDigest,
    )

    const mismatchDir = join(dir, 'guest-mismatch')
    const fallback = await stageFamilyGuest(
      mismatchDir,
      modelPath,
      'qwen35',
      undefined,
      {
        quantProfile: 'q4_k_m',
        verifiedSha256: preVerifiedDigest,
        verifiedBytes: data.byteLength + 1,
      },
    )
    expect(fallback.modelSha256).toBe(realDigest)
    expect(
      (await readFile(join(mismatchDir, 'model.sha256'), 'utf8')).trim(),
    ).toBe(realDigest)
  })
})
