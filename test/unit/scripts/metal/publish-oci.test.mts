import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { afterEach, describe, expect, it } from 'vitest'

import {
  buildOciImageFromGuestDir,
  publishOciImage,
} from '../../../../scripts/boot/metal/publish-oci.mts'

function verifyUstarArchive(tar: Buffer): number {
  expect(tar.length % 512).toBe(0)
  let off = 0
  let entries = 0
  while (off + 512 <= tar.length) {
    const hdr = tar.subarray(off, off + 512)
    if (hdr.every(byte => byte === 0)) {
      break
    }
    const stored = Number.parseInt(hdr.subarray(148, 154).toString('ascii'), 8)
    let sum = 0
    for (let i = 0; i < 512; i++) {
      sum += i >= 148 && i < 156 ? 0x20 : hdr[i]!
    }
    expect(sum).toBe(stored)
    const size = Number.parseInt(hdr.subarray(124, 135).toString('ascii'), 8)
    entries += 1
    off += 512 + Math.ceil(size / 512) * 512
  }
  return entries
}

describe('publish-oci deterministic tar, manifest, and Layer 1 HEAD skip', () => {
  const tempDirs: string[] = []

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop()!, { recursive: true, force: true })
    }
  })

  it('builds deterministic gzip+tar+manifest digests and skips Layer 1 on HEAD 200', async () => {
    const work = mkdtempSync(join(tmpdir(), 'aiah-publish-oci-'))
    tempDirs.push(work)

    const modelSha = 'a'.repeat(64)
    writeFileSync(
      join(work, 'aiah-metal.elf'),
      Buffer.concat([Buffer.from('\x7fELF'), Buffer.alloc(128, 1)]),
    )
    writeFileSync(join(work, 'LICENSE'), 'MIT\n', 'utf8')
    writeFileSync(join(work, 'LICENSE-llama'), 'MIT-llama\n', 'utf8')
    writeFileSync(join(work, 'LICENSE-smolmaxxing'), 'MIT-smol\n', 'utf8')
    writeFileSync(join(work, 'model.sha256'), `${modelSha}\n`, 'utf8')
    writeFileSync(
      join(work, 'aiah-metal-tokenizer'),
      Buffer.from('#!/bin/sh\necho tok\n'),
    )

    const labels = {
      'org.opencontainers.image.source': 'https://github.com/aiahpkg/aiah',
      'org.opencontainers.image.revision': 'deadbeef',
    }
    const b1 = await buildOciImageFromGuestDir(work, labels)
    const b2 = await buildOciImageFromGuestDir(work, labels)

    // 100% deterministic gzip + tar + config + manifest digests.
    expect(b1.manifestDigest).toBe(b2.manifestDigest)
    expect(b1.layers).toHaveLength(2)
    expect(b1.layers[0]?.descriptor.digest).toBe(
      b2.layers[0]?.descriptor.digest,
    )
    expect(b1.layers[1]?.descriptor.digest).toBe(
      b2.layers[1]?.descriptor.digest,
    )

    // Verify RFC 1952 deterministic gzip header and ustar checksums on both layers.
    for (const layer of b1.layers) {
      expect(layer.gzipBytes).toBeDefined()
      const gz = layer.gzipBytes!
      expect(gz.subarray(4, 8)).toEqual(Buffer.from([0, 0, 0, 0]))
      expect(gz[9]).toBe(3)
      const tar = gunzipSync(gz)
      expect(verifyUstarArchive(tar)).toBeGreaterThan(0)
    }

    // Mock GHCR fetch where Layer 1 already exists (HEAD 200) -> skipped.
    const seen: Array<readonly [string, string]> = []
    const layer1Digest = b1.layers[1]!.descriptor.digest
    const fakeFetch: typeof fetch = async (input, init = {}) => {
      const url = String(input)
      const method = init.method ?? 'GET'
      seen.push([method, url])
      if (url.includes('/token?')) {
        return new Response(JSON.stringify({ token: 'tok123' }), {
          status: 200,
        })
      }
      if (method === 'HEAD') {
        const hitLayer1 = url.endsWith(layer1Digest)
        return new Response(null, { status: hitLayer1 ? 200 : 404 })
      }
      if (method === 'POST' && url.endsWith('/blobs/uploads/')) {
        return new Response(null, {
          status: 202,
          headers: {
            Location: '/v2/aiahpkg/aiah-llama/blobs/uploads/uuid-1',
          },
        })
      }
      if (method === 'PUT' && url.includes('/blobs/uploads/')) {
        return new Response(null, { status: 201 })
      }
      if (method === 'PUT' && url.endsWith('/manifests/gemma-metal')) {
        return new Response(null, {
          status: 201,
          headers: { 'Docker-Content-Digest': b1.manifestDigest },
        })
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`)
    }

    const res = await publishOciImage({
      guestDir: work,
      repo: 'aiahpkg/aiah-llama',
      tag: 'gemma-metal',
      token: 'ghs_test',
      actor: 'tester',
      labels,
      fetchImpl: fakeFetch,
    })

    expect(res.skippedLayers).toEqual([1])
    expect(res.digest).toBe(b1.manifestDigest)
    const fields = res.pin.split(' ')
    expect(fields).toHaveLength(4)
    expect(fields[0]).toBe(`ghcr.io/aiahpkg/aiah-llama@${b1.manifestDigest}`)
    expect(fields[1]).toBe(b1.elfSha256)
    expect(fields[2]).toBe(modelSha)
    expect(fields[3]).toBe(b1.tokenizerSha256)

    // Only config + Layer 0 should have been PUT to /blobs/uploads/ (Layer 1 skipped).
    const blobPuts = seen.filter(
      ([method, url]) => method === 'PUT' && url.includes('/blobs/uploads/'),
    )
    expect(blobPuts).toHaveLength(2)
  })
})
