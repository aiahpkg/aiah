import { createHash } from 'node:crypto'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { afterEach, describe, expect, it } from 'vitest'
import {
  buildOciImageFromGuestDir,
  publishOciImage,
} from '../../../scripts/boot/metal/publish-oci.mts'
import {
  modelDigest,
  mtpPinSha256,
  PinCouplingError,
  verifyWeightPinCoupling,
} from '../../../scripts/boot/metal/stage.mts'

function listTarEntries(tar: Buffer): Map<string, Buffer> {
  const entries = new Map<string, Buffer>()
  let off = 0
  while (off + 512 <= tar.length) {
    const hdr = tar.subarray(off, off + 512)
    if (hdr.every(b => b === 0)) {
      break
    }
    const nul = hdr.subarray(0, 100).indexOf(0)
    const name = hdr
      .subarray(0, nul >= 0 ? nul : 100)
      .toString('utf8')
      .replace(/^\/+/, '')
    const size = Number.parseInt(
      hdr.subarray(124, 135).toString('ascii').trim() || '0',
      8,
    )
    const typeFlag = String.fromCharCode(hdr[156]!)
    const dataStart = off + 512
    const dataEnd = dataStart + size
    if (typeFlag === '0' || typeFlag === '\0') {
      entries.set(name, Buffer.from(tar.subarray(dataStart, dataEnd)))
    }
    off = dataStart + Math.ceil(size / 512) * 512
  }
  return entries
}

describe('GHCR OCI Layer 2 mtp.bin and weight-pin coupling', () => {
  const tempDirs: string[] = []

  afterEach(async () => {
    while (tempDirs.length) {
      await rm(tempDirs.pop()!, { recursive: true, force: true })
    }
  })

  async function makeGuestDir(
    opts: {
      withMtp?: boolean
      withLicenseQwen?: boolean
      mtpBytes?: Buffer
      mtpPinSha?: string
    } = {},
  ) {
    const dir = await mkdtemp(join(tmpdir(), 'aiah-metal-oci-test-'))
    tempDirs.push(dir)
    const modelSha = 'a'.repeat(64)
    await Promise.all([
      writeFile(
        join(dir, 'aiah-metal.elf'),
        Buffer.concat([Buffer.from('\x7fELF'), Buffer.alloc(64, 1)]),
      ),
      writeFile(join(dir, 'LICENSE'), 'MIT\n'),
      writeFile(join(dir, 'LICENSE-llama'), 'MIT-llama\n'),
      writeFile(join(dir, 'LICENSE-smolmaxxing'), 'MIT-smol\n'),
      writeFile(join(dir, 'model.sha256'), modelSha + '\n'),
      writeFile(join(dir, 'aiah-metal-tokenizer'), '#!/bin/sh\necho tok\n'),
    ])
    if (opts.withMtp) {
      const mtp =
        opts.mtpBytes ??
        Buffer.concat([Buffer.from('MTP1'), Buffer.alloc(1024, 0x5a)])
      const pinSha = opts.mtpPinSha ?? 'b'.repeat(64)
      await writeFile(join(dir, 'mtp.bin'), mtp)
      await writeFile(join(dir, 'mtp.pin.sha256'), pinSha + '\n')
    }
    if (opts.withLicenseQwen) {
      await writeFile(join(dir, 'LICENSE-qwen'), 'Apache-2.0\n')
    }
    return { dir, modelSha }
  }

  it('packs uncompressed Layer 2 mtp.bin, Layer 0 metadata, annotations, and 6-field guest.pin', async () => {
    const mtpPinSha = 'c'.repeat(64)
    const mtpContent = Buffer.concat([
      Buffer.from('MTP1'),
      Buffer.alloc(2048, 0x42),
    ])
    const { dir, modelSha } = await makeGuestDir({
      withMtp: true,
      withLicenseQwen: true,
      mtpBytes: mtpContent,
      mtpPinSha,
    })

    const built = await buildOciImageFromGuestDir(
      dir,
      { 'org.opencontainers.image.revision': 'deadbeef' },
      { includeMtp: true },
    )
    expect(built.layers).toHaveLength(3)

    // Layer 0: gzipped kernel + licenses + model.sha256 + mtp.sha256 + mtp.pin.sha256
    const l0 = built.layers[0]!
    expect(l0.descriptor.mediaType).toBe(
      'application/vnd.oci.image.layer.v1.tar+gzip',
    )
    expect(l0.gzipBytes).toBeDefined()
    const l0Entries = listTarEntries(gunzipSync(l0.gzipBytes!))
    expect([...l0Entries.keys()].toSorted()).toEqual([
      'LICENSE',
      'LICENSE-llama',
      'LICENSE-qwen',
      'LICENSE-smolmaxxing',
      'aiah-metal.elf',
      'model.sha256',
      'mtp.pin.sha256',
      'mtp.sha256',
    ])
    expect(l0Entries.get('mtp.sha256')!.toString('utf8').trim()).toBe(
      built.mtpSha256,
    )
    expect(l0Entries.get('mtp.pin.sha256')!.toString('utf8').trim()).toBe(
      mtpPinSha,
    )

    // Layer 1: gzipped tokenizer
    const l1 = built.layers[1]!
    expect(l1.descriptor.mediaType).toBe(
      'application/vnd.oci.image.layer.v1.tar+gzip',
    )
    const l1Entries = listTarEntries(gunzipSync(l1.gzipBytes!))
    expect(l1Entries.has('usr/local/bin/aiah-metal-tokenizer')).toBe(true)

    // Layer 2: UNCOMPRESSED tar carrying mtp.bin (zero gzip CPU; diffId === descriptor.digest)
    const l2 = built.layers[2]!
    expect(l2.descriptor.mediaType).toBe(
      'application/vnd.oci.image.layer.v1.tar',
    )
    expect(l2.gzipBytes).toBeUndefined()
    expect(l2.blobBytes).toBe(l2.tarBytes)
    expect(l2.diffId).toBe(l2.descriptor.digest)
    const l2Entries = listTarEntries(l2.tarBytes)
    expect([...l2Entries.keys()]).toEqual(['mtp.bin'])
    expect(l2Entries.get('mtp.bin')).toEqual(mtpContent)

    // Manifest annotations
    const manifest = JSON.parse(built.manifestBytes.toString('utf8')) as {
      annotations: Record<string, string>
    }
    expect(manifest.annotations['org.aiah.model.sha256']).toBe(modelSha)
    expect(manifest.annotations['org.aiah.mtp.sha256']).toBe(built.mtpSha256)
    expect(manifest.annotations['org.aiah.mtp.pin.sha256']).toBe(mtpPinSha)

    // Publish skips BOTH Layer 1 and Layer 2 on HEAD 200 and emits a 6-field guest.pin.
    const uploadedDigests: string[] = []
    const fakeFetch: typeof fetch = async (input, init = {}) => {
      const url = String(input)
      const method = init.method ?? 'GET'
      if (url.includes('/token?')) {
        return new Response(JSON.stringify({ token: 'tok123' }), {
          status: 200,
        })
      }
      if (method === 'HEAD') {
        const hit =
          url.endsWith(l1.descriptor.digest) ||
          url.endsWith(l2.descriptor.digest)
        return new Response(null, { status: hit ? 200 : 404 })
      }
      if (method === 'POST' && url.endsWith('/blobs/uploads/')) {
        return new Response(null, {
          status: 202,
          headers: { Location: '/v2/aiahpkg/aiah-llama/blobs/uploads/u1' },
        })
      }
      if (method === 'PUT' && url.includes('/blobs/uploads/')) {
        const digest = new URL(url).searchParams.get('digest') ?? ''
        uploadedDigests.push(digest)
        return new Response(null, { status: 201 })
      }
      if (method === 'PUT' && url.endsWith('/manifests/gemma-metal')) {
        return new Response(null, {
          status: 201,
          headers: { 'Docker-Content-Digest': built.manifestDigest },
        })
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`)
    }

    const res = await publishOciImage({
      guestDir: dir,
      repo: 'aiahpkg/aiah-llama',
      tag: 'gemma-metal',
      token: 'ghs_test',
      actor: 'tester',
      labels: { 'org.opencontainers.image.revision': 'deadbeef' },
      includeMtp: true,
      fetchImpl: fakeFetch,
    })

    expect(res.skippedLayers.toSorted((a, b) => a - b)).toEqual([1, 2])
    expect(uploadedDigests).toHaveLength(2) // config + Layer 0 only!
    expect(uploadedDigests).not.toContain(l1.descriptor.digest)
    expect(uploadedDigests).not.toContain(l2.descriptor.digest)

    const fields = res.pin.split(' ')
    expect(fields).toHaveLength(6)
    expect(fields[0]).toBe(`ghcr.io/aiahpkg/aiah-llama@${built.manifestDigest}`)
    expect(fields[1]).toBe(built.elfSha256)
    expect(fields[2]).toBe(modelSha)
    expect(fields[3]).toBe(built.tokenizerSha256)
    expect(fields[4]).toBe(built.mtpSha256)
    expect(fields[5]).toBe(mtpPinSha)
  })

  it('validates MTP magic, mtp.pin.sha256, and supports --no-mtp 4-field pins', async () => {
    const { dir: missingDir } = await makeGuestDir({ withMtp: false })
    await expect(
      buildOciImageFromGuestDir(missingDir, {}, { includeMtp: true }),
    ).rejects.toThrow(/Missing required mtp\.bin/)

    const noMtpRes = await publishOciImage({
      guestDir: missingDir,
      repo: 'aiahpkg/aiah-llama',
      tag: 'gemma-metal',
      includeMtp: false,
      dryRun: true,
    })
    expect(noMtpRes.built.layers).toHaveLength(2)
    expect(noMtpRes.pin.split(' ')).toHaveLength(4)

    const { dir: badMagicDir } = await makeGuestDir({
      withMtp: true,
      mtpBytes: Buffer.from('NOPE1234'),
    })
    await expect(
      buildOciImageFromGuestDir(badMagicDir, {}, { includeMtp: true }),
    ).rejects.toThrow(/Invalid mtp\.bin magic/)

    const { dir: badShaDir } = await makeGuestDir({
      withMtp: true,
      mtpPinSha: 'not-a-sha256',
    })
    await expect(
      buildOciImageFromGuestDir(badShaDir, {}, { includeMtp: true }),
    ).rejects.toThrow(/Invalid mtp\.pin\.sha256/)

    // Partial state (mtp.bin without mtp.pin.sha256) fails even when includeMtp is omitted.
    const { dir: partialDir } = await makeGuestDir({ withMtp: false })
    await writeFile(join(partialDir, 'mtp.bin'), Buffer.from('MTP1xxxx'))
    await expect(buildOciImageFromGuestDir(partialDir)).rejects.toThrow(
      /Missing required mtp\.pin\.sha256/,
    )
  })

  it('computes mtpPinSha256 from exact raw scripts/smolmaxxing/mtp.pin bytes', async () => {
    const raw = await readFile(
      new URL('../../../scripts/smolmaxxing/mtp.pin', import.meta.url),
    )
    const expected = createHash('sha256').update(raw).digest('hex')
    expect(mtpPinSha256).toBe(expected)
    expect(mtpPinSha256).toMatch(/^[0-9a-f]{64}$/)
  })

  it('enforces code-as-law weight coupling in verifyWeightPinCoupling()', async () => {
    const currentGuestPin = await readFile(
      new URL('../../../scripts/boot/metal/guest.pin', import.meta.url),
      'utf8',
    )
    const parsedCurrent = verifyWeightPinCoupling(currentGuestPin)
    expect(parsedCurrent.model).toBe(modelDigest)

    const img = `ghcr.io/aiahpkg/aiah-llama@sha256:${'1'.repeat(64)}`
    const elf = '2'.repeat(64)
    const tok = '3'.repeat(64)
    const mtp = '4'.repeat(64)

    // Matching 6-field pin succeeds.
    const sixField = `${img} ${elf} ${modelDigest} ${tok} ${mtp} ${mtpPinSha256}`
    const parsedSix = verifyWeightPinCoupling(sixField)
    expect(parsedSix.mtpSha256).toBe(mtp)
    expect(parsedSix.mtpPinSha256).toBe(mtpPinSha256)

    // Drifted mtp.pin throws PinCouplingError with actionable guidance.
    const driftedMtpPin = `${img} ${elf} ${modelDigest} ${tok} ${mtp} ${'f'.repeat(64)}`
    expect(() => verifyWeightPinCoupling(driftedMtpPin)).toThrow(
      PinCouplingError,
    )
    expect(() => verifyWeightPinCoupling(driftedMtpPin)).toThrow(
      /scripts\/smolmaxxing\/mtp\.pin changed.*publish-metal.*guest\.pin/,
    )

    // Drifted model.pin throws PinCouplingError.
    const driftedModelPin = `${img} ${elf} ${'e'.repeat(64)} ${tok} ${mtp} ${mtpPinSha256}`
    expect(() => verifyWeightPinCoupling(driftedModelPin)).toThrow(
      PinCouplingError,
    )
    expect(() => verifyWeightPinCoupling(driftedModelPin)).toThrow(
      /scripts\/smolmaxxing\/model\.pin changed.*publish-metal/,
    )

    // Malformed field count throws PinCouplingError.
    expect(() =>
      verifyWeightPinCoupling(`${img} ${elf} ${modelDigest} ${tok} ${mtp}`),
    ).toThrow(PinCouplingError)
  })
})
