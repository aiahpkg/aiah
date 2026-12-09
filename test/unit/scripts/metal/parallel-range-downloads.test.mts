import { createHash, randomBytes } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  PinIntegrityError,
  streamUncompressedSingleFileLayer,
} from '../../../../scripts/boot/metal/guest.mts'
import {
  downloadArchiveWithParallelRanges,
  parseRestoreCacheJobs,
} from '../../../../scripts/boot/metal/restore-caches.mts'
import { assertModelSizeWithinWindow } from '../../../../scripts/boot/metal/stage.mts'

function sha256Hex(buf: Buffer): string {
  return createHash('sha256').update(buf).digest('hex')
}

function buildUstarSingleFileTar(entryName: string, payload: Buffer): Buffer {
  const hdr = Buffer.alloc(512, 0)
  hdr.write(entryName, 0, 100, 'utf8')
  hdr.write('0000644\0', 100, 8, 'ascii')
  hdr.write('0000000\0', 108, 8, 'ascii')
  hdr.write('0000000\0', 116, 8, 'ascii')
  hdr.write(
    payload.length.toString(8).padStart(11, '0') + '\0',
    124,
    12,
    'ascii',
  )
  hdr.write('00000000000\0', 136, 12, 'ascii')
  hdr.fill(0x20, 148, 156)
  hdr[156] = '0'.charCodeAt(0)
  hdr.write('ustar\0', 257, 6, 'ascii')
  hdr.write('00', 263, 2, 'ascii')
  let sum = 0
  for (let i = 0; i < 512; i += 1) {
    sum += hdr[i]!
  }
  hdr.write(sum.toString(8).padStart(6, '0') + '\0 ', 148, 8, 'ascii')
  const padBytes = (512 - (payload.length % 512)) % 512
  return Buffer.concat([hdr, payload, Buffer.alloc(padBytes + 1024, 0)])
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

const tempDirs: string[] = []
const servers: http.Server[] = []

afterEach(async () => {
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

describe('restore-caches.mts parallel Range downloads (H1)', () => {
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

describe('guest.mts parallel 6-socket GHCR Layer 2 pull (H2)', () => {
  it('pulls uncompressed tar layer over 6 parallel Range sockets with cross-origin redirect auth stripping and verifies both hashes', async () => {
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

  it('rejects payload SHA-256 and layer digest mismatches with PinIntegrityError and cleans up part file', async () => {
    const payload = randomBytes(192 * 1024 + 11)
    const tarBlob = buildUstarSingleFileTar('mtp.bin', payload)
    const fileSha = sha256Hex(payload)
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

    await expect(
      streamUncompressedSingleFileLayer(
        'aiahpkg/aiah-llama',
        { digest: `sha256:${'f'.repeat(64)}`, size: tarBlob.length },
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
      ),
    ).rejects.toThrow(PinIntegrityError)
    expect(existsSync(join(outDir, '.mtp.bin.part'))).toBe(false)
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

describe('stage.mts early model window guard (B1)', () => {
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
})
