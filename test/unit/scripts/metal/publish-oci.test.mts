import { execFileSync } from 'node:child_process'
import {
  copyFileSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gunzipSync, gzipSync } from 'node:zlib'
import { afterEach, describe, expect, it } from 'vitest'

import {
  buildDeterministicGzip,
  buildOciImageFromGuestDir,
  defaultOciTagForFamily,
  publishOciImage,
} from '../../../../scripts/boot/metal/publish-oci.mts'
import {
  MODEL_FAMILY_PROFILES,
  type ModelFamilyId,
} from '../../../../scripts/boot/metal/serve/model-profile.mts'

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

    // Verify deterministic gzip uses level 6 with zeroed MTIME and Unix OS byte.
    const sample = Buffer.from('aiah-metal-level6-determinism-'.repeat(64))
    const gz = buildDeterministicGzip(sample)
    const ref = Buffer.from(gzipSync(sample, { level: 6 }))
    ref[4] = 0
    ref[5] = 0
    ref[6] = 0
    ref[7] = 0
    ref[9] = 3
    expect(gz).toEqual(ref)
  })

  it('reuses verified remote Layer 2 via mtp-layer2.json on HEAD 200 and fails fast on HEAD 404', async () => {
    const fullDir = mkdtempSync(join(tmpdir(), 'aiah-publish-oci-full-'))
    const reuseDir = mkdtempSync(join(tmpdir(), 'aiah-publish-oci-reuse-'))
    tempDirs.push(fullDir, reuseDir)

    const modelSha = 'a'.repeat(64)
    const mtpPinSha = 'b'.repeat(64)
    const elfBytes = Buffer.concat([
      Buffer.from('\x7fELF'),
      Buffer.alloc(96, 2),
    ])
    const tokBytes = Buffer.from('#!/bin/sh\necho tok\n')
    const mtpBytes = Buffer.concat([Buffer.from('MTP1'), Buffer.alloc(1024, 7)])

    for (const dir of [fullDir, reuseDir]) {
      writeFileSync(join(dir, 'aiah-metal.elf'), elfBytes)
      writeFileSync(join(dir, 'LICENSE'), 'MIT\n', 'utf8')
      writeFileSync(join(dir, 'LICENSE-llama'), 'MIT-llama\n', 'utf8')
      writeFileSync(join(dir, 'LICENSE-smolmaxxing'), 'MIT-smol\n', 'utf8')
      writeFileSync(join(dir, 'LICENSE-qwen'), 'Apache-2.0\n', 'utf8')
      writeFileSync(join(dir, 'model.sha256'), `${modelSha}\n`, 'utf8')
      writeFileSync(join(dir, 'mtp.pin.sha256'), `${mtpPinSha}\n`, 'utf8')
      writeFileSync(join(dir, 'aiah-metal-tokenizer'), tokBytes)
    }
    writeFileSync(join(fullDir, 'mtp.bin'), mtpBytes)

    const labels = {
      'org.opencontainers.image.revision': 'cafebabe',
    }
    const fullBuilt = await buildOciImageFromGuestDir(fullDir, labels, {
      includeMtp: true,
    })
    const layer2 = fullBuilt.layers[2]!
    expect(layer2.remoteOnly).toBeUndefined()

    // Write mtp-layer2.json WITHOUT mtp.bin in reuseDir.
    writeFileSync(
      join(reuseDir, 'mtp-layer2.json'),
      JSON.stringify({
        digest: layer2.descriptor.digest,
        size: layer2.descriptor.size,
        mtpSha256: fullBuilt.mtpSha256,
        mtpPinSha256: mtpPinSha,
      }),
      'utf8',
    )

    const reuseBuilt = await buildOciImageFromGuestDir(reuseDir, labels, {
      includeMtp: true,
    })
    expect(reuseBuilt.layers).toHaveLength(3)
    expect(reuseBuilt.layers[2]?.remoteOnly).toBe(true)
    expect(reuseBuilt.manifestDigest).toBe(fullBuilt.manifestDigest)
    expect(reuseBuilt.configDescriptor).toEqual(fullBuilt.configDescriptor)
    expect(reuseBuilt.mtpSha256).toBe(fullBuilt.mtpSha256)
    expect(reuseBuilt.mtpPinSha256).toBe(mtpPinSha)

    // HEAD 200 for Layer 2 succeeds and skips uploading Layer 2.
    const uploadedDigests: string[] = []
    const okFetch: typeof fetch = async (input, init = {}) => {
      const url = String(input)
      const method = init.method ?? 'GET'
      if (url.includes('/token?')) {
        return new Response(JSON.stringify({ token: 'tok123' }), {
          status: 200,
        })
      }
      if (method === 'HEAD') {
        const hit =
          url.endsWith(reuseBuilt.layers[1]!.descriptor.digest) ||
          url.endsWith(layer2.descriptor.digest)
        return new Response(null, { status: hit ? 200 : 404 })
      }
      if (method === 'POST' && url.endsWith('/blobs/uploads/')) {
        return new Response(null, {
          status: 202,
          headers: { Location: '/v2/aiahpkg/aiah-llama/blobs/uploads/u2' },
        })
      }
      if (method === 'PUT' && url.includes('/blobs/uploads/')) {
        uploadedDigests.push(new URL(url).searchParams.get('digest') ?? '')
        return new Response(null, { status: 201 })
      }
      if (method === 'PUT' && url.endsWith('/manifests/gemma-metal')) {
        return new Response(null, {
          status: 201,
          headers: { 'Docker-Content-Digest': reuseBuilt.manifestDigest },
        })
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`)
    }

    const okRes = await publishOciImage({
      guestDir: reuseDir,
      repo: 'aiahpkg/aiah-llama',
      tag: 'gemma-metal',
      token: 'ghs_test',
      actor: 'tester',
      labels,
      includeMtp: true,
      fetchImpl: okFetch,
    })
    expect(okRes.skippedLayers.toSorted((a, b) => a - b)).toEqual([1, 2])
    expect(uploadedDigests).not.toContain(layer2.descriptor.digest)
    expect(okRes.pin.split(' ')).toEqual([
      `ghcr.io/aiahpkg/aiah-llama@${fullBuilt.manifestDigest}`,
      fullBuilt.elfSha256,
      modelSha,
      fullBuilt.tokenizerSha256,
      fullBuilt.mtpSha256,
      mtpPinSha,
    ])

    // HEAD 404 for Layer 2 fails fast and NEVER PUTs the manifest.
    let manifestPutCalled = false
    const missingLayer2Fetch: typeof fetch = async (input, init = {}) => {
      const url = String(input)
      const method = init.method ?? 'GET'
      if (url.includes('/token?')) {
        return new Response(JSON.stringify({ token: 'tok123' }), {
          status: 200,
        })
      }
      if (method === 'HEAD') {
        return new Response(null, { status: 404 })
      }
      if (method === 'POST' && url.endsWith('/blobs/uploads/')) {
        return new Response(null, {
          status: 202,
          headers: { Location: '/v2/aiahpkg/aiah-llama/blobs/uploads/u3' },
        })
      }
      if (method === 'PUT' && url.includes('/blobs/uploads/')) {
        return new Response(null, { status: 201 })
      }
      if (method === 'PUT' && url.includes('/manifests/')) {
        manifestPutCalled = true
        return new Response(null, { status: 201 })
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`)
    }

    await expect(
      publishOciImage({
        guestDir: reuseDir,
        repo: 'aiahpkg/aiah-llama',
        tag: 'gemma-metal',
        token: 'ghs_test',
        actor: 'tester',
        labels,
        includeMtp: true,
        fetchImpl: missingLayer2Fetch,
      }),
    ).rejects.toThrow(/GHCR remote Layer 2 blob .* missing .* HTTP 404/)
    expect(manifestPutCalled).toBe(false)

    // Mismatched mtp.pin.sha256 fails fast during build.
    writeFileSync(
      join(reuseDir, 'mtp.pin.sha256'),
      `${'f'.repeat(64)}\n`,
      'utf8',
    )
    await expect(
      buildOciImageFromGuestDir(reuseDir, labels, { includeMtp: true }),
    ).rejects.toThrow(/disagrees with mtp\.pin\.sha256/)
  })

  it('remains 100% standalone (node:* imports only) and executes from an isolated temp directory', async () => {
    const publishOciPath = fileURLToPath(
      new URL(
        '../../../../scripts/boot/metal/publish-oci.mts',
        import.meta.url,
      ),
    )
    const source = readFileSync(publishOciPath, 'utf8')
    const importSpecifiers = [
      ...Array.from(
        source.matchAll(
          /^\s*(?:import|export)\b[^'"]*from\s+['"]([^'"]+)['"]/gm,
        ),
        match => match[1]!,
      ),
      ...Array.from(
        source.matchAll(/^\s*import\s+['"]([^'"]+)['"]/gm),
        match => match[1]!,
      ),
      ...Array.from(
        source.matchAll(/\b(?:import|require)\s*\(\s*['"]([^'"]+)['"]\s*\)/g),
        match => match[1]!,
      ),
    ]
    expect(importSpecifiers.length).toBeGreaterThan(0)
    for (const specifier of importSpecifiers) {
      expect(specifier).toMatch(/^node:/)
    }

    // Copy ONLY publish-oci.mts into an isolated directory (mirroring CI publish job).
    const isolatedDir = mkdtempSync(join(tmpdir(), 'aiah-publish-standalone-'))
    const guestDir = mkdtempSync(join(tmpdir(), 'aiah-publish-guest-'))
    tempDirs.push(isolatedDir, guestDir)

    const standaloneScript = join(isolatedDir, 'publish-oci.mts')
    copyFileSync(publishOciPath, standaloneScript)

    const modelSha = 'e'.repeat(64)
    const mtpSha = 'a'.repeat(64)
    const mtpPinSha = 'b'.repeat(64)
    writeFileSync(
      join(guestDir, 'aiah-metal.elf'),
      Buffer.concat([Buffer.from('\x7fELF'), Buffer.alloc(64, 5)]),
    )
    writeFileSync(join(guestDir, 'LICENSE'), 'MIT\n', 'utf8')
    writeFileSync(join(guestDir, 'LICENSE-llama'), 'MIT-llama\n', 'utf8')
    writeFileSync(join(guestDir, 'LICENSE-smolmaxxing'), 'MIT-smol\n', 'utf8')
    writeFileSync(join(guestDir, 'model.sha256'), `${modelSha}\n`, 'utf8')
    writeFileSync(
      join(guestDir, 'aiah-metal-tokenizer'),
      Buffer.from('#!/bin/sh\necho tok\n'),
    )
    writeFileSync(join(guestDir, 'mtp.pin.sha256'), `${mtpPinSha}\n`, 'utf8')
    writeFileSync(
      join(guestDir, 'mtp-layer2.json'),
      JSON.stringify({
        digest: `sha256:${'c'.repeat(64)}`,
        size: 1024,
        mtpSha256: mtpSha,
        mtpPinSha256: mtpPinSha,
      }),
      'utf8',
    )

    // Execute exact CI publish job invocation shape (default qwen35 with Layer 2 reuse)
    // plus --no-mtp and family/architecture dry runs from isolated temp directory.
    const ciDefaultPin = execFileSync(
      process.execPath,
      [standaloneScript, guestDir, '--dry-run'],
      { cwd: isolatedDir, encoding: 'utf8' },
    ).trim()
    expect(ciDefaultPin.split(' ')).toHaveLength(6)
    expect(ciDefaultPin).toContain(` ${modelSha} `)
    expect(ciDefaultPin).toContain(` ${mtpSha} ${mtpPinSha}`)

    const noMtpPin = execFileSync(
      process.execPath,
      [standaloneScript, guestDir, '--no-mtp', '--dry-run'],
      { cwd: isolatedDir, encoding: 'utf8' },
    ).trim()
    expect(noMtpPin.split(' ')).toHaveLength(4)
    expect(noMtpPin).toContain(` ${modelSha} `)

    for (const family of [
      'qwen35',
      'gemma4',
      'moe',
    ] as const satisfies readonly ModelFamilyId[]) {
      const profile = MODEL_FAMILY_PROFILES[family]
      expect(defaultOciTagForFamily(family)).toMatch(/^[a-z0-9-]+$/)
      const built = await buildOciImageFromGuestDir(
        guestDir,
        {},
        { family, includeMtp: false },
      )
      const manifest = JSON.parse(built.manifestBytes.toString('utf8')) as {
        annotations?: Record<string, string>
      }
      expect(manifest.annotations?.['org.aiah.model.family']).toBe(profile.id)
      expect(manifest.annotations?.['org.aiah.prefix.abi']).toBe(
        profile.prefixCacheAbi,
      )
      if (profile.mtp === null) {
        const famPin = execFileSync(
          process.execPath,
          [standaloneScript, guestDir, '--family', family, '--dry-run'],
          { cwd: isolatedDir, encoding: 'utf8' },
        ).trim()
        expect(famPin.split(' ')).toHaveLength(4)
        for (const alias of profile.architectures) {
          const aliasPin = execFileSync(
            process.execPath,
            [standaloneScript, guestDir, '--family', alias, '--dry-run'],
            { cwd: isolatedDir, encoding: 'utf8' },
          ).trim()
          expect(aliasPin).toBe(famPin)
        }
      }
    }
  })
})
