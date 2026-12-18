// Direct GHCR OCI v2 publisher for the bare-metal Aiah guest image.
// Builds deterministic OCI layers:
//   Layer 0 (tar+gzip, ~90 KB): kernel ELF + licenses + model.sha256 + mtp.sha256 + mtp.pin.sha256
//   Layer 1 (tar+gzip, ~3 MB): /usr/local/bin/aiah-metal-tokenizer (skipped on HEAD hit)
//   Layer 2 (uncompressed tar, ~98.98 MB): mtp.bin (zero gzip CPU, skipped on HEAD hit)
// Pushes config + manifest with weight-coupling annotations and emits guest.pin.
// Uses only Node built-in modules so the publish job needs no repo checkout or Docker.
import { createHash } from 'node:crypto'
import { realpathSync } from 'node:fs'
import { appendFile, readFile } from 'node:fs/promises'
import { basename, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { gzipSync } from 'node:zlib'

export const SCRIPT_META = {
  describe:
    'Publish deterministic bare-metal guest OCI layers to GHCR and emit a 6-field guest.pin.',
  help: 'Usage: node scripts/boot/metal/publish-oci.mts --guest-dir <dir> --repo <owner/repo> --tag <tag> [--dry-run] [--json]',
  category: 'metal' as const,
  tags: ['metal', 'oci', 'ghcr', 'publish', 'pin'] as const,
  json: 'native' as const,
  passthroughArgs: true,
  mutates: true,
}

export type ModelFamilyId = 'qwen35' | 'gemma4' | 'moe'

interface OciFamilyMeta {
  readonly id: ModelFamilyId
  readonly architectures: readonly string[]
  readonly defaultTag: string
  readonly prefixCacheAbi: string
  readonly hasMtp: boolean
}

// Self-contained family metadata so publish-oci.mts runs 100% standalone
// (zero relative repo imports; the CI publish job downloads only this file).
const OCI_FAMILY_META: Readonly<Record<ModelFamilyId, OciFamilyMeta>> =
  Object.freeze({
    qwen35: Object.freeze({
      id: 'qwen35',
      architectures: Object.freeze(['qwen35', 'qwen3_5', 'qwen3.5']),
      defaultTag: 'gemma-metal',
      prefixCacheAbi: 'qwen35-4b-q6_k-prefix-v5',
      hasMtp: true,
    }),
    gemma4: Object.freeze({
      id: 'gemma4',
      architectures: Object.freeze(['gemma4', 'gemma4e']),
      defaultTag: 'gemma4-metal',
      prefixCacheAbi: 'gemma4-e2b-prefix-v1',
      hasMtp: false,
    }),
    moe: Object.freeze({
      id: 'moe',
      architectures: Object.freeze([
        'olmoe',
        'qwen3moe',
        'qwen3_moe',
        'qwen35moe',
        'moe',
      ]),
      defaultTag: 'moe-metal',
      prefixCacheAbi: 'moe-ram-v1',
      hasMtp: false,
    }),
  })

function resolveOciFamilyMeta(familyOrArch?: string | null): OciFamilyMeta {
  if (
    familyOrArch === undefined ||
    familyOrArch === null ||
    familyOrArch.trim().length === 0
  ) {
    return OCI_FAMILY_META.qwen35
  }
  const normalized = familyOrArch.trim().toLowerCase()
  for (const meta of Object.values(OCI_FAMILY_META)) {
    if (
      meta.id === normalized ||
      meta.architectures.some(arch => arch === normalized)
    ) {
      return meta
    }
  }
  const supported = Object.keys(OCI_FAMILY_META).join(', ')
  throw new Error(
    `Unsupported metal model family or architecture: "${familyOrArch}" (supported: ${supported})`,
  )
}

export const OCI_FAMILY_DEFAULT_TAGS: Readonly<Record<ModelFamilyId, string>> =
  Object.freeze({
    qwen35: OCI_FAMILY_META.qwen35.defaultTag,
    gemma4: OCI_FAMILY_META.gemma4.defaultTag,
    moe: OCI_FAMILY_META.moe.defaultTag,
  })

export function defaultOciTagForFamily(family: ModelFamilyId): string {
  return OCI_FAMILY_DEFAULT_TAGS[family]
}

export interface TarEntryInput {
  name: string
  content?: Buffer
  mode?: number
  type?: 'file' | 'dir'
}

export interface OciDescriptor {
  mediaType: string
  digest: string
  size: number
}

export interface BuiltOciLayer {
  tarBytes: Buffer
  blobBytes: Buffer
  gzipBytes?: Buffer
  remoteOnly?: boolean
  diffId: string
  descriptor: OciDescriptor
}

export interface BuiltOciImage {
  configBytes: Buffer
  configDescriptor: OciDescriptor
  layers: BuiltOciLayer[]
  manifestBytes: Buffer
  manifestDigest: string
  elfSha256: string
  modelSha256: string
  tokenizerSha256: string
  family?: ModelFamilyId
  mtpSha256?: string
  mtpPinSha256?: string
}

export interface BuildOciOptions {
  family?: ModelFamilyId
  includeMtp?: boolean
}

export interface PublishOptions {
  guestDir: string
  repo: string
  tag?: string
  family?: ModelFamilyId
  token?: string
  actor?: string
  labels?: Record<string, string>
  includeMtp?: boolean
  dryRun?: boolean
  fetchImpl?: typeof fetch
  registryBase?: string
  tokenBase?: string
}

export function sha256Hex(data: Buffer): string {
  return createHash('sha256').update(data).digest('hex')
}

async function readOptionalFile(path: string): Promise<Buffer | undefined> {
  try {
    return await readFile(path)
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') {
      return undefined
    }
    throw error
  }
}

function writeOctal(
  buf: Buffer,
  offset: number,
  length: number,
  value: number,
) {
  const digits = value.toString(8).padStart(length - 1, '0')
  if (digits.length > length - 1) {
    throw new Error(`Tar octal field overflow: ${value}`)
  }
  buf.write(digits, offset, length - 1, 'ascii')
  buf[offset + length - 1] = 0
}

export function createTarEntry(entry: TarEntryInput): Buffer {
  const isDir = entry.type === 'dir'
  const content = isDir ? Buffer.alloc(0) : (entry.content ?? Buffer.alloc(0))
  const mode = entry.mode ?? (isDir ? 0o755 : 0o644)
  const name = entry.name.replace(/^\/+/, '')
  const nameBytes = Buffer.from(name, 'utf8')
  if (nameBytes.length === 0 || nameBytes.length > 100) {
    throw new Error(`Tar entry name out of ustar bounds (1..100): ${name}`)
  }

  const header = Buffer.alloc(512)
  nameBytes.copy(header, 0)
  writeOctal(header, 100, 8, mode)
  writeOctal(header, 108, 8, 0) // uid
  writeOctal(header, 116, 8, 0) // gid
  writeOctal(header, 124, 12, content.length)
  writeOctal(header, 136, 12, 0) // mtime = epoch 0 for determinism
  header.fill(0x20, 148, 156) // checksum placeholder (8 spaces)
  header[156] = (isDir ? '5' : '0').charCodeAt(0)
  header.write('ustar\0', 257, 6, 'ascii')
  header.write('00', 263, 2, 'ascii')
  header.write('root', 265, 4, 'ascii')
  header.write('root', 297, 4, 'ascii')
  writeOctal(header, 329, 8, 0) // devmajor
  writeOctal(header, 337, 8, 0) // devminor

  let checksum = 0
  for (let i = 0; i < 512; i++) {
    checksum += header[i]!
  }
  const cksumStr = checksum.toString(8).padStart(6, '0')
  header.write(cksumStr, 148, 6, 'ascii')
  header[154] = 0
  header[155] = 0x20

  const padLen = (512 - (content.length % 512)) % 512
  return padLen > 0
    ? Buffer.concat([header, content, Buffer.alloc(padLen)])
    : Buffer.concat([header, content])
}

export function buildTar(entries: readonly TarEntryInput[]): Buffer {
  const parts = entries.map(createTarEntry)
  parts.push(Buffer.alloc(1024)) // two 512-byte zero EOF blocks
  return Buffer.concat(parts)
}

export function buildDeterministicGzip(data: Buffer): Buffer {
  const gz = Buffer.from(gzipSync(data, { level: 6 }))
  // RFC 1952 header: zero MTIME (bytes 4..7) and set OS (byte 9) to Unix (3).
  gz[4] = 0
  gz[5] = 0
  gz[6] = 0
  gz[7] = 0
  gz[9] = 3
  return gz
}

export function buildOciConfig(
  diffIds: readonly string[],
  labels: Record<string, string> = {},
): Buffer {
  const sortedLabels = Object.fromEntries(
    Object.entries(labels)
      .filter(([, value]) => Boolean(value))
      .toSorted(([a], [b]) => a.localeCompare(b)),
  )
  const payload = {
    architecture: 'amd64',
    os: 'linux',
    config: Object.keys(sortedLabels).length ? { Labels: sortedLabels } : {},
    rootfs: {
      type: 'layers',
      diff_ids: [...diffIds],
    },
  }
  return Buffer.from(JSON.stringify(payload), 'utf8')
}

export function buildOciManifest(
  configDescriptor: OciDescriptor,
  layerDescriptors: readonly OciDescriptor[],
  annotations: Record<string, string> = {},
): Buffer {
  const sortedAnnotations = Object.fromEntries(
    Object.entries(annotations)
      .filter(([, value]) => Boolean(value))
      .toSorted(([a], [b]) => a.localeCompare(b)),
  )
  const payload: Record<string, unknown> = {
    schemaVersion: 2,
    mediaType: 'application/vnd.oci.image.manifest.v1+json',
    config: configDescriptor,
    layers: [...layerDescriptors],
  }
  if (Object.keys(sortedAnnotations).length) {
    payload.annotations = sortedAnnotations
  }
  return Buffer.from(JSON.stringify(payload), 'utf8')
}

interface RemoteMtpLayer2 {
  digest: string
  size: number
}

interface LoadedMtpArtifacts {
  mtpBin?: Buffer
  remoteLayer2?: RemoteMtpLayer2
  mtpSha256: string
  mtpPinSha256: string
  licenseQwen?: Buffer
}

function readMatchingStringField(
  record: Record<string, unknown>,
  field: string,
  pattern: RegExp,
  root: string,
): string {
  const raw = record[field]
  const value = typeof raw === 'string' ? raw.trim() : ''
  if (!pattern.test(value)) {
    throw new Error(`Invalid mtp-layer2.json ${field} in ${root}: ${value}`)
  }
  return value
}

function parseRemoteMtpLayer2(
  raw: Buffer,
  root: string,
  mtpPinShaOpt: Buffer | undefined,
): LoadedMtpArtifacts {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw.toString('utf8'))
  } catch (error) {
    throw new Error(
      `Invalid mtp-layer2.json in ${root}: ${error instanceof Error ? error.message : String(error)}`,
    )
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Invalid mtp-layer2.json in ${root}: expected JSON object`)
  }
  const record = parsed as Record<string, unknown>
  const digest = readMatchingStringField(
    record,
    'digest',
    /^sha256:[0-9a-f]{64}$/,
    root,
  )
  const mtpSha256 = readMatchingStringField(
    record,
    'mtpSha256',
    /^[a-f0-9]{64}$/,
    root,
  )
  const mtpPinSha256 = readMatchingStringField(
    record,
    'mtpPinSha256',
    /^[a-f0-9]{64}$/,
    root,
  )
  const size = record.size
  if (typeof size !== 'number' || !Number.isSafeInteger(size) || size <= 0) {
    throw new Error(`Invalid mtp-layer2.json size in ${root}: ${String(size)}`)
  }
  if (mtpPinShaOpt !== undefined) {
    const filePinSha = mtpPinShaOpt.toString('utf8').trim()
    if (filePinSha !== mtpPinSha256) {
      throw new Error(
        `mtp-layer2.json mtpPinSha256 (${mtpPinSha256}) disagrees with mtp.pin.sha256 (${filePinSha})`,
      )
    }
  }
  return {
    remoteLayer2: { digest, size },
    mtpSha256,
    mtpPinSha256,
  }
}

async function loadMtpArtifacts(
  root: string,
  includeMtp: boolean | undefined,
): Promise<LoadedMtpArtifacts | undefined> {
  if (includeMtp === false) {
    return undefined
  }
  const [mtpBinOpt, mtpLayer2Opt, mtpPinShaOpt, licenseQwen] =
    await Promise.all([
      readOptionalFile(join(root, 'mtp.bin')),
      readOptionalFile(join(root, 'mtp-layer2.json')),
      readOptionalFile(join(root, 'mtp.pin.sha256')),
      readOptionalFile(join(root, 'LICENSE-qwen')),
    ])
  const shouldInclude =
    includeMtp === true ||
    mtpBinOpt !== undefined ||
    mtpLayer2Opt !== undefined ||
    mtpPinShaOpt !== undefined
  if (!shouldInclude) {
    return undefined
  }
  if (mtpBinOpt) {
    if (!mtpPinShaOpt) {
      throw new Error(
        `Missing required mtp.pin.sha256 in ${root} (compute sha256sum scripts/smolmaxxing/mtp.pin to couple Layer 2 mtp.bin)`,
      )
    }
    if (mtpBinOpt.subarray(0, 4).toString('ascii') !== 'MTP1') {
      throw new Error(
        `Invalid mtp.bin magic in ${root}: expected "MTP1" (4d 54 50 31)`,
      )
    }
    const mtpPinSha256 = mtpPinShaOpt.toString('utf8').trim()
    if (!/^[a-f0-9]{64}$/.test(mtpPinSha256)) {
      throw new Error(`Invalid mtp.pin.sha256 contents: ${mtpPinSha256}`)
    }
    return {
      mtpBin: mtpBinOpt,
      mtpSha256: sha256Hex(mtpBinOpt),
      mtpPinSha256,
      licenseQwen,
    }
  }
  if (mtpLayer2Opt) {
    const parsed = parseRemoteMtpLayer2(mtpLayer2Opt, root, mtpPinShaOpt)
    return {
      ...parsed,
      licenseQwen,
    }
  }
  throw new Error(
    `Missing required mtp.bin in ${root} (pass --no-mtp to publish without GHCR Layer 2 MTP weights)`,
  )
}

function buildLayer0Entries(params: {
  elf: Buffer
  license: Buffer
  licenseLlama: Buffer | null
  licenseSmol: Buffer | null
  licenseGemma4: Buffer | null
  licenseOlmoe: Buffer | null
  modelShaRaw: Buffer
  familyId: ModelFamilyId | undefined
  mtp: Awaited<ReturnType<typeof loadMtpArtifacts>>
}): TarEntryInput[] {
  const entries: TarEntryInput[] = [
    { name: 'LICENSE', content: params.license, mode: 0o644 },
  ]
  const optionalFiles: Array<readonly [string, Buffer | null | undefined]> = [
    ['LICENSE-llama', params.licenseLlama],
    ['LICENSE-smolmaxxing', params.licenseSmol],
    ['LICENSE-gemma4', params.licenseGemma4],
    ['LICENSE-olmoe', params.licenseOlmoe],
    ['LICENSE-qwen', params.mtp?.licenseQwen],
  ]
  for (const [name, content] of optionalFiles) {
    if (content) {
      entries.push({ name, content, mode: 0o644 })
    }
  }
  entries.push(
    { name: 'aiah-metal.elf', content: params.elf, mode: 0o644 },
    { name: 'model.sha256', content: params.modelShaRaw, mode: 0o644 },
  )
  if (params.familyId !== undefined && params.familyId !== 'qwen35') {
    entries.push({
      name: 'model-family.txt',
      content: Buffer.from(params.familyId + '\n', 'utf8'),
      mode: 0o644,
    })
  }
  if (params.mtp) {
    entries.push(
      {
        name: 'mtp.sha256',
        content: Buffer.from(params.mtp.mtpSha256 + '\n', 'utf8'),
        mode: 0o644,
      },
      {
        name: 'mtp.pin.sha256',
        content: Buffer.from(params.mtp.mtpPinSha256 + '\n', 'utf8'),
        mode: 0o644,
      },
    )
  }
  return entries
}

function resolveEffectiveIncludeMtp(
  includeMtp: boolean | undefined,
  profile: OciFamilyMeta | undefined,
): boolean | undefined {
  if (includeMtp !== undefined) {
    return includeMtp
  }
  return profile !== undefined && !profile.hasMtp ? false : undefined
}

export async function buildOciImageFromGuestDir(
  guestDir: string,
  labels: Record<string, string> = {},
  options: BuildOciOptions = {},
): Promise<BuiltOciImage> {
  const root = resolve(guestDir)
  const profile =
    options.family !== undefined
      ? resolveOciFamilyMeta(options.family)
      : undefined
  const isNonQwen = profile !== undefined && profile.id !== 'qwen35'
  const effectiveIncludeMtp = resolveEffectiveIncludeMtp(
    options.includeMtp,
    profile,
  )
  const readRequiredOrOptional = (file: string) =>
    isNonQwen ? readOptionalFile(file) : readFile(file)
  const [
    elf,
    license,
    licenseLlama,
    licenseSmol,
    licenseGemma4,
    licenseOlmoe,
    modelShaRaw,
    tokenizer,
    mtp,
  ] = await Promise.all([
    readFile(join(root, 'aiah-metal.elf')),
    readFile(join(root, 'LICENSE')),
    readRequiredOrOptional(join(root, 'LICENSE-llama')),
    readRequiredOrOptional(join(root, 'LICENSE-smolmaxxing')),
    readOptionalFile(join(root, 'LICENSE-gemma4')),
    readOptionalFile(join(root, 'LICENSE-olmoe')),
    readFile(join(root, 'model.sha256')),
    readFile(join(root, 'aiah-metal-tokenizer')),
    loadMtpArtifacts(root, effectiveIncludeMtp),
  ])
  const modelSha256 = modelShaRaw.toString('utf8').trim()
  if (!/^[a-f0-9]{64}$/.test(modelSha256)) {
    throw new Error(`Invalid model.sha256 contents: ${modelSha256}`)
  }
  const elfSha256 = sha256Hex(elf)
  const tokenizerSha256 = sha256Hex(tokenizer)

  const toNullable = (b: Buffer | undefined): Buffer | null => b ?? null
  // Layer 0: kernel ELF + licenses + model.sha256 (+ model-family.txt for non-qwen35, + mtp digests when MTP included).
  const layer0Entries = buildLayer0Entries({
    elf,
    license,
    licenseLlama: toNullable(licenseLlama),
    licenseSmol: toNullable(licenseSmol),
    licenseGemma4: toNullable(licenseGemma4),
    licenseOlmoe: toNullable(licenseOlmoe),
    modelShaRaw,
    familyId: profile?.id,
    mtp,
  })
  const layer0Tar = buildTar(layer0Entries)
  const layer0Gz = buildDeterministicGzip(layer0Tar)

  // Layer 1: pinned native tokenizer binary (~3 MB, skipped on HEAD hit).
  const layer1Tar = buildTar([
    { name: 'usr/', type: 'dir', mode: 0o755 },
    { name: 'usr/local/', type: 'dir', mode: 0o755 },
    { name: 'usr/local/bin/', type: 'dir', mode: 0o755 },
    {
      name: 'usr/local/bin/aiah-metal-tokenizer',
      content: tokenizer,
      mode: 0o755,
    },
  ])
  const layer1Gz = buildDeterministicGzip(layer1Tar)

  const layers: BuiltOciLayer[] = [
    {
      tarBytes: layer0Tar,
      blobBytes: layer0Gz,
      gzipBytes: layer0Gz,
      diffId: `sha256:${sha256Hex(layer0Tar)}`,
      descriptor: {
        mediaType: 'application/vnd.oci.image.layer.v1.tar+gzip',
        digest: `sha256:${sha256Hex(layer0Gz)}`,
        size: layer0Gz.length,
      },
    },
    {
      tarBytes: layer1Tar,
      blobBytes: layer1Gz,
      gzipBytes: layer1Gz,
      diffId: `sha256:${sha256Hex(layer1Tar)}`,
      descriptor: {
        mediaType: 'application/vnd.oci.image.layer.v1.tar+gzip',
        digest: `sha256:${sha256Hex(layer1Gz)}`,
        size: layer1Gz.length,
      },
    },
  ]

  // Layer 2: uncompressed tar carrying pre-packed mtp.bin (~98.98 MB, zero gzip CPU, skipped on HEAD hit).
  // When mtp-layer2.json is provided instead of mtp.bin, reference the existing GHCR blob directly
  // (verified via HEAD 200 during publishOciImage) without reading/hashing 98.98 MB.
  if (mtp) {
    if (mtp.remoteLayer2) {
      layers.push({
        tarBytes: Buffer.alloc(0),
        blobBytes: Buffer.alloc(0),
        remoteOnly: true,
        diffId: mtp.remoteLayer2.digest,
        descriptor: {
          mediaType: 'application/vnd.oci.image.layer.v1.tar',
          digest: mtp.remoteLayer2.digest,
          size: mtp.remoteLayer2.size,
        },
      })
    } else {
      const layer2Tar = buildTar([
        { name: 'mtp.bin', content: mtp.mtpBin!, mode: 0o644 },
      ])
      const layer2Digest = `sha256:${sha256Hex(layer2Tar)}`
      layers.push({
        tarBytes: layer2Tar,
        blobBytes: layer2Tar,
        diffId: layer2Digest,
        descriptor: {
          mediaType: 'application/vnd.oci.image.layer.v1.tar',
          digest: layer2Digest,
          size: layer2Tar.length,
        },
      })
    }
  }

  const manifestAnnotations: Record<string, string> = {
    ...labels,
    'org.aiah.model.sha256': modelSha256,
    ...(profile !== undefined
      ? {
          'org.aiah.model.family': profile.id,
          'org.aiah.prefix.abi': profile.prefixCacheAbi,
        }
      : {}),
    ...(mtp
      ? {
          'org.aiah.mtp.sha256': mtp.mtpSha256,
          'org.aiah.mtp.pin.sha256': mtp.mtpPinSha256,
        }
      : {}),
  }

  const configBytes = buildOciConfig(
    layers.map(l => l.diffId),
    labels,
  )
  const configDescriptor: OciDescriptor = {
    mediaType: 'application/vnd.oci.image.config.v1+json',
    digest: `sha256:${sha256Hex(configBytes)}`,
    size: configBytes.length,
  }
  const manifestBytes = buildOciManifest(
    configDescriptor,
    layers.map(l => l.descriptor),
    manifestAnnotations,
  )
  const manifestDigest = `sha256:${sha256Hex(manifestBytes)}`

  return {
    configBytes,
    configDescriptor,
    layers,
    manifestBytes,
    manifestDigest,
    elfSha256,
    modelSha256,
    tokenizerSha256,
    ...(profile !== undefined ? { family: profile.id } : {}),
    ...(mtp
      ? { mtpSha256: mtp.mtpSha256, mtpPinSha256: mtp.mtpPinSha256 }
      : {}),
  }
}

function formatGuestPin(
  image: string,
  digest: string,
  built: BuiltOciImage,
): string {
  const base = `${image}@${digest} ${built.elfSha256} ${built.modelSha256} ${built.tokenizerSha256}`
  return built.mtpSha256 && built.mtpPinSha256
    ? `${base} ${built.mtpSha256} ${built.mtpPinSha256}`
    : base
}

async function fetchPushToken(
  repo: string,
  actor: string,
  token: string,
  tokenBase: string,
  fetchImpl: typeof fetch,
): Promise<string> {
  const url = `${tokenBase}/token?scope=${encodeURIComponent(`repository:${repo}:pull,push`)}&service=ghcr.io`
  const basic = 'Basic ' + Buffer.from(`${actor}:${token}`).toString('base64')
  const res = await fetchImpl(url, {
    headers: { Authorization: basic },
    signal: AbortSignal.timeout(30_000),
  })
  if (!res.ok) {
    throw new Error(
      `GHCR token exchange failed: HTTP ${res.status} ${await res.text()}`,
    )
  }
  const body = (await res.json()) as { token?: string; access_token?: string }
  const bearer = body.token ?? body.access_token
  if (!bearer) {
    throw new Error('GHCR token response missing token field')
  }
  return bearer
}

async function verifyRemoteBlobExists(
  registryBase: string,
  repo: string,
  digest: string,
  bearer: string,
  fetchImpl: typeof fetch,
): Promise<boolean> {
  const headRes = await fetchImpl(
    `${registryBase}/v2/${repo}/blobs/${digest}`,
    {
      method: 'HEAD',
      headers: { Authorization: `Bearer ${bearer}` },
      signal: AbortSignal.timeout(30_000),
    },
  )
  if (headRes.status === 200) {
    return false // verified present on GHCR, skipped upload
  }
  throw new Error(
    `GHCR remote Layer 2 blob ${digest} missing in ${repo}: HEAD returned HTTP ${headRes.status}`,
  )
}

async function ensureBlobUploaded(
  registryBase: string,
  repo: string,
  digest: string,
  bytes: Buffer,
  bearer: string,
  fetchImpl: typeof fetch,
): Promise<boolean> {
  const headRes = await fetchImpl(
    `${registryBase}/v2/${repo}/blobs/${digest}`,
    {
      method: 'HEAD',
      headers: { Authorization: `Bearer ${bearer}` },
      signal: AbortSignal.timeout(30_000),
    },
  )
  if (headRes.status === 200) {
    return false // already present, skipped
  }
  if (headRes.status !== 404) {
    throw new Error(
      `GHCR blob HEAD failed for ${digest}: HTTP ${headRes.status}`,
    )
  }
  const initRes = await fetchImpl(`${registryBase}/v2/${repo}/blobs/uploads/`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${bearer}` },
    signal: AbortSignal.timeout(30_000),
  })
  if (initRes.status !== 202) {
    throw new Error(
      `GHCR upload init failed for ${digest}: HTTP ${initRes.status} ${await initRes.text()}`,
    )
  }
  const loc = initRes.headers.get('location')
  if (!loc) {
    throw new Error(`GHCR upload init missing Location header for ${digest}`)
  }
  const uploadUrl = new URL(loc, registryBase)
  uploadUrl.searchParams.set('digest', digest)
  const putRes = await fetchImpl(uploadUrl.toString(), {
    method: 'PUT',
    headers: {
      Authorization: `Bearer ${bearer}`,
      'Content-Type': 'application/octet-stream',
      'Content-Length': String(bytes.length),
    },
    body: new Uint8Array(bytes),
    signal: AbortSignal.timeout(180_000),
  })
  if (putRes.status !== 201) {
    throw new Error(
      `GHCR blob upload failed for ${digest}: HTTP ${putRes.status} ${await putRes.text()}`,
    )
  }
  return true
}

async function putOciManifest(params: {
  registryBase: string
  repo: string
  tag: string
  bearer: string
  built: BuiltOciImage
  fetchImpl: typeof fetch
}): Promise<string> {
  const { registryBase, repo, tag, bearer, built, fetchImpl } = params
  const manifestRes = await fetchImpl(
    `${registryBase}/v2/${repo}/manifests/${tag}`,
    {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${bearer}`,
        'Content-Type': 'application/vnd.oci.image.manifest.v1+json',
        'Content-Length': String(built.manifestBytes.length),
      },
      body: new Uint8Array(built.manifestBytes),
      signal: AbortSignal.timeout(30_000),
    },
  )
  if (manifestRes.status !== 201) {
    throw new Error(
      `GHCR manifest PUT failed: HTTP ${manifestRes.status} ${await manifestRes.text()}`,
    )
  }
  const serverDigest =
    manifestRes.headers.get('docker-content-digest') ?? built.manifestDigest
  if (!/^sha256:[0-9a-f]{64}$/.test(serverDigest)) {
    throw new Error(`Invalid Docker-Content-Digest header: ${serverDigest}`)
  }
  if (serverDigest !== built.manifestDigest) {
    throw new Error(
      `Manifest digest mismatch: registry returned ${serverDigest}, local computed ${built.manifestDigest}`,
    )
  }
  return serverDigest
}

export async function publishOciImage(options: PublishOptions) {
  const {
    guestDir,
    repo,
    family,
    tag = family !== undefined ? defaultOciTagForFamily(family) : 'gemma-metal',
    token,
    actor = 'token',
    labels = {},
    includeMtp,
    dryRun = false,
    fetchImpl = fetch,
    registryBase = 'https://ghcr.io',
    tokenBase = 'https://ghcr.io',
  } = options
  if (!/^[a-z0-9._/-]+$/.test(repo)) {
    throw new Error(`Invalid OCI repository name: ${repo}`)
  }
  if (!/^[A-Za-z0-9_.-]+$/.test(tag)) {
    throw new Error(`Invalid OCI tag: ${tag}`)
  }
  const built = await buildOciImageFromGuestDir(guestDir, labels, {
    ...(family !== undefined ? { family } : {}),
    includeMtp,
  })
  const image = `ghcr.io/${repo}`
  if (dryRun) {
    const pin = formatGuestPin(image, built.manifestDigest, built)
    return {
      digest: built.manifestDigest,
      pin,
      skippedLayers: [] as number[],
      built,
    }
  }
  if (!token) {
    throw new Error('GHCR publish requires TOKEN or GITHUB_TOKEN')
  }
  const bearer = await fetchPushToken(repo, actor, token, tokenBase, fetchImpl)
  const skippedLayers: number[] = []

  // Upload config + layers in parallel (unchanged layers skip via HEAD 200).
  await Promise.all([
    ensureBlobUploaded(
      registryBase,
      repo,
      built.configDescriptor.digest,
      built.configBytes,
      bearer,
      fetchImpl,
    ),
    ...built.layers.map((layer, idx) =>
      (layer.remoteOnly
        ? verifyRemoteBlobExists(
            registryBase,
            repo,
            layer.descriptor.digest,
            bearer,
            fetchImpl,
          )
        : ensureBlobUploaded(
            registryBase,
            repo,
            layer.descriptor.digest,
            layer.blobBytes,
            bearer,
            fetchImpl,
          )
      ).then(uploaded => {
        if (!uploaded) {
          skippedLayers.push(idx)
        }
        return uploaded
      }),
    ),
  ])

  const serverDigest = await putOciManifest({
    registryBase,
    repo,
    tag,
    bearer,
    built,
    fetchImpl,
  })
  const pin = formatGuestPin(image, serverDigest, built)
  return { digest: serverDigest, pin, skippedLayers, built }
}

function resolvePublishCliDefaults(
  family: ModelFamilyId | undefined,
  tag: string | undefined,
  includeMtp: boolean | undefined,
): { tag: string; includeMtp: boolean } {
  const resolvedTag =
    tag ??
    (family !== undefined ? defaultOciTagForFamily(family) : 'gemma-metal')
  const resolvedIncludeMtp =
    includeMtp ?? (family === undefined || resolveOciFamilyMeta(family).hasMtp)
  return { tag: resolvedTag, includeMtp: resolvedIncludeMtp }
}

function parseCliArgs(args: readonly string[]) {
  let guestDir: string | undefined
  let repo = `${(process.env.GITHUB_REPOSITORY_OWNER || 'aiahpkg').toLowerCase()}/aiah-llama`
  let family: ModelFamilyId | undefined
  let tag: string | undefined
  let includeMtp: boolean | undefined
  let dryRun = false
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]!
    if (arg === '--dry-run') {
      dryRun = true
    } else if (arg === '--no-mtp') {
      includeMtp = false
    } else if (arg === '--family') {
      family = resolveOciFamilyMeta(args[++i] ?? '').id
    } else if (arg === '--repo') {
      repo = args[++i] ?? ''
    } else if (arg === '--tag') {
      tag = args[++i] ?? ''
    } else if (!arg.startsWith('-') && !guestDir) {
      guestDir = arg
    } else {
      throw new Error(`Unknown argument: ${arg}`)
    }
  }
  if (!guestDir) {
    throw new Error(
      'Usage: publish-oci.mts GUEST_DIR [--family qwen35|gemma4|moe] [--repo OWNER/NAME] [--tag TAG] [--no-mtp] [--dry-run]',
    )
  }
  const defaults = resolvePublishCliDefaults(family, tag, includeMtp)
  return {
    guestDir,
    repo,
    family,
    tag: defaults.tag,
    includeMtp: defaults.includeMtp,
    dryRun,
  }
}

async function main() {
  const { guestDir, repo, family, tag, includeMtp, dryRun } = parseCliArgs(
    process.argv.slice(2),
  )
  const labels: Record<string, string> = {}
  if (process.env.GITHUB_SERVER_URL && process.env.GITHUB_REPOSITORY) {
    labels['org.opencontainers.image.source'] =
      `${process.env.GITHUB_SERVER_URL}/${process.env.GITHUB_REPOSITORY}`
  }
  if (process.env.GITHUB_SHA) {
    labels['org.opencontainers.image.revision'] = process.env.GITHUB_SHA
  }
  const token =
    process.env.TOKEN || process.env.GITHUB_TOKEN || process.env.AIAH_GHCR_TOKEN
  const actor =
    process.env.GITHUB_ACTOR || process.env.GITHUB_REPOSITORY_OWNER || 'token'
  const result = await publishOciImage({
    guestDir,
    repo,
    ...(family !== undefined ? { family } : {}),
    tag,
    token,
    actor,
    labels,
    includeMtp,
    dryRun,
  })
  console.log(result.pin)
  if (!dryRun && process.env.GITHUB_STEP_SUMMARY) {
    await appendFile(process.env.GITHUB_STEP_SUMMARY, result.pin + '\n', 'utf8')
  }
  if (result.skippedLayers.length) {
    console.error(
      `Skipped uploading unchanged OCI layer(s): ${result.skippedLayers.join(', ')}`,
    )
  }
}

function isMainModule(entryArg: string | undefined): boolean {
  if (!entryArg) {
    return false
  }
  const resolved = resolve(entryArg)
  if (import.meta.url === pathToFileURL(resolved).href) {
    return true
  }
  try {
    return import.meta.url === pathToFileURL(realpathSync(resolved)).href
  } catch {
    return false
  }
}

async function runMain(
  fn: () => Promise<void>,
  meta: typeof SCRIPT_META,
): Promise<void> {
  const argv = process.argv.slice(2)
  if (
    argv.includes('--describe') &&
    argv.every(arg => arg === '--describe' || arg === '--json')
  ) {
    const out = argv.includes('--json')
      ? JSON.stringify({
          name: basename(process.argv[1] ?? 'publish-oci.mts'),
          version: 'standalone',
          description: meta.describe,
          category: meta.category,
          tags: [...meta.tags],
          help: meta.help,
        })
      : meta.describe
    process.stdout.write(`${out}\n`)
    return
  }
  await fn()
}

if (isMainModule(process.argv[1])) {
  await runMain(async () => {
    const args = process.argv.slice(2)
    if (
      args.includes('--dry-run') &&
      args.every(arg => arg === '--dry-run' || arg === '--json' || arg === '--')
    ) {
      const payload = {
        ok: true,
        dryRun: true,
        script: 'publish-oci.mts',
        description: SCRIPT_META.describe,
      }
      process.stdout.write(
        args.includes('--json')
          ? `${JSON.stringify(payload, null, 2)}\n`
          : '[dry-run] publish-oci.mts: would publish OCI layers to GHCR.\n',
      )
      return
    }
    await main()
  }, SCRIPT_META)
}
