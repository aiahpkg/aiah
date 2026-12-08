import { execFile, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  accessSync,
  closeSync,
  constants,
  lstatSync,
  openSync,
  writeSync,
} from 'node:fs'
import {
  chmod,
  copyFile,
  mkdir,
  mkdtemp,
  open,
  readFile,
  rename,
  rm,
  symlink,
  writeFile,
} from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { availableParallelism, tmpdir } from 'node:os'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'
import { gunzipSync } from 'node:zlib'
import {
  cacheMapBytes,
  context as defaultContext,
  identity,
  lowRamBytes,
  lowRamLimit,
  mappedBytes,
  maxContext,
  modelBase,
  modelBytes,
  modelDigest,
  type ParsedGuestPin,
  ramSize,
  stageGuest,
  tailRamBytes,
  tokenBase,
  verifyWeightPinCoupling,
  vocab,
  waitForReadyFile,
} from './stage.mts'
const execute = promisify(execFile)
const source = fileURLToPath(new URL('.', import.meta.url))
const [mode, directory, input, count = '1', option, ...extra] =
  process.argv.slice(2)
if (
  !directory ||
  !['fetch', 'prepare', 'run'].includes(mode ?? '') ||
  (mode === 'fetch' ? input !== undefined : !input)
) {
  throw new Error(
    'guest.mts fetch NEW_DIRECTORY | prepare NEW_DIRECTORY PINNED.gguf | run DIRECTORY TOKEN_IDS|--tokens-stdin [OUTPUT_COUNT [--ignore-eos]]',
  )
}
const dir = resolve(directory)
class PinIntegrityError extends Error {}

function sha256Hex(data: Buffer): string {
  return createHash('sha256').update(data).digest('hex')
}

function normalizeTarPath(raw: string): string {
  let p = raw.replaceAll('\\', '/')
  while (p.startsWith('./') || p.startsWith('/')) {
    p = p.startsWith('./') ? p.slice(2) : p.slice(1)
  }
  return p
}

function readTarString(buf: Buffer, start: number, len: number): string {
  const slice = buf.subarray(start, start + len)
  const nul = slice.indexOf(0)
  return (nul >= 0 ? slice.subarray(0, nul) : slice).toString('utf8')
}

function parseTarSize(buf: Buffer, start: number, len: number): number {
  const slice = buf.subarray(start, start + len)
  if (slice[0] === 0x80) {
    let val = 0n
    for (let i = 1; i < slice.length; i++) {
      val = (val << 8n) | BigInt(slice[i]!)
    }
    return Number(val)
  }
  const text = readTarString(buf, start, len).trim()
  return text ? Number.parseInt(text, 8) : 0
}

function parsePaxPath(data: Buffer): string | undefined {
  const text = data.toString('utf8')
  let idx = 0
  while (idx < text.length) {
    const sp = text.indexOf(' ', idx)
    if (sp < 0) {
      break
    }
    const recLen = Number.parseInt(text.slice(idx, sp), 10)
    if (!Number.isFinite(recLen) || recLen <= 0) {
      break
    }
    const rec = text.slice(sp + 1, idx + recLen)
    idx += recLen
    if (rec.startsWith('path=')) {
      return rec.slice(5).replace(/\n$/, '')
    }
  }
  return undefined
}

function isAllZeroBytes(buf: Buffer): boolean {
  for (let i = 0; i < buf.length; i++) {
    if (buf[i] !== 0) {
      return false
    }
  }
  return true
}

function resolveTarEntryName(
  hdr: Buffer,
  nextPaxPath: string | undefined,
  nextLongPath: string | undefined,
): string {
  if (nextPaxPath !== undefined) {
    return nextPaxPath
  }
  if (nextLongPath !== undefined) {
    return nextLongPath
  }
  const rawName = readTarString(hdr, 0, 100)
  const rawPrefix = readTarString(hdr, 345, 155)
  return rawPrefix ? `${rawPrefix}/${rawName}` : rawName
}

function extractTarTargets(
  rawLayer: Buffer,
  wantedPaths: ReadonlySet<string>,
): Map<string, Buffer> {
  const tarBuf =
    rawLayer.length >= 2 && rawLayer[0] === 0x1f && rawLayer[1] === 0x8b
      ? gunzipSync(rawLayer)
      : rawLayer
  const found = new Map<string, Buffer>()
  let offset = 0
  let nextPaxPath: string | undefined
  let nextLongPath: string | undefined
  while (offset + 512 <= tarBuf.length) {
    const hdr = tarBuf.subarray(offset, offset + 512)
    if (isAllZeroBytes(hdr)) {
      break
    }
    const size = parseTarSize(hdr, 124, 12)
    const typeFlag = String.fromCharCode(hdr[156]!)
    const dataStart = offset + 512
    const dataEnd = dataStart + size
    if (dataEnd > tarBuf.length) {
      throw new Error('Truncated tar layer entry')
    }
    const nextOffset = dataStart + Math.ceil(size / 512) * 512
    if (typeFlag === 'x') {
      nextPaxPath = parsePaxPath(tarBuf.subarray(dataStart, dataEnd))
    } else if (typeFlag === 'L') {
      nextLongPath = tarBuf
        .subarray(dataStart, dataEnd)
        .toString('utf8')
        .replace(/\0+$/, '')
    } else if (typeFlag !== 'g') {
      const entryName = resolveTarEntryName(hdr, nextPaxPath, nextLongPath)
      nextPaxPath = undefined
      nextLongPath = undefined
      if (typeFlag === '0' || typeFlag === '\0') {
        const normalized = normalizeTarPath(entryName)
        if (wantedPaths.has(normalized)) {
          found.set(normalized, tarBuf.subarray(dataStart, dataEnd))
        }
      }
    }
    offset = nextOffset
  }
  return found
}

interface OciDescriptor {
  digest: string
  mediaType?: string
  size?: number
  platform?: { os?: string; architecture?: string }
}

interface OciManifest {
  layers?: OciDescriptor[]
  manifests?: OciDescriptor[]
}

async function fetchGhcrToken(repo: string): Promise<string> {
  const tokenUrl = `https://ghcr.io/token?service=ghcr.io&scope=${encodeURIComponent(`repository:${repo}:pull`)}`
  const ghcrToken = process.env.AIAH_GHCR_TOKEN
  const actor = process.env.GITHUB_ACTOR || 'token'
  const tryFetch = async (authHeader?: string) => {
    const res = await fetch(tokenUrl, {
      headers: authHeader ? { Authorization: authHeader } : undefined,
      signal: AbortSignal.timeout(30_000),
    })
    if (!res.ok) {
      return null
    }
    const body = (await res.json()) as { token?: string; access_token?: string }
    return body.token ?? body.access_token ?? null
  }
  if (ghcrToken) {
    const basic =
      'Basic ' + Buffer.from(`${actor}:${ghcrToken}`).toString('base64')
    const authed = await tryFetch(basic)
    if (authed) {
      return authed
    }
  }
  const anon = await tryFetch()
  if (!anon) {
    throw new Error(`Failed to obtain GHCR pull token for ${repo}`)
  }
  return anon
}

async function fetchGhcrManifest(
  repo: string,
  digest: string,
  bearer: string,
): Promise<OciManifest> {
  const res = await fetch(`https://ghcr.io/v2/${repo}/manifests/${digest}`, {
    headers: {
      Authorization: `Bearer ${bearer}`,
      Accept: [
        'application/vnd.oci.image.manifest.v1+json',
        'application/vnd.docker.distribution.manifest.v2+json',
        'application/vnd.oci.image.index.v1+json',
        'application/vnd.docker.distribution.manifest.list.v2+json',
      ].join(', '),
    },
    signal: AbortSignal.timeout(30_000),
  })
  if (!res.ok) {
    throw new Error(`GHCR manifest fetch failed: HTTP ${res.status}`)
  }
  const raw = Buffer.from(await res.arrayBuffer())
  if (`sha256:${sha256Hex(raw)}` !== digest) {
    throw new PinIntegrityError(`GHCR manifest digest mismatch for ${digest}`)
  }
  const parsed = JSON.parse(raw.toString('utf8')) as OciManifest
  if (Array.isArray(parsed.manifests) && !Array.isArray(parsed.layers)) {
    const match = parsed.manifests.find(
      m => m.platform?.os === 'linux' && m.platform?.architecture === 'amd64',
    )
    if (!match?.digest) {
      throw new Error('GHCR manifest index has no linux/amd64 entry')
    }
    return fetchGhcrManifest(repo, match.digest, bearer)
  }
  return parsed
}

interface GuestArtifact {
  imagePath: string
  name: string
  expected: string
  verify: 'sha256' | 'text'
}

function verifyArtifactContent(artifact: GuestArtifact, content: Buffer) {
  if (artifact.verify === 'text') {
    const actual = content.toString('utf8').trim()
    if (actual !== artifact.expected) {
      throw new PinIntegrityError(
        `${artifact.name} content (${actual}) differs from guest.pin (${artifact.expected})`,
      )
    }
    return
  }
  if (sha256Hex(content) !== artifact.expected) {
    throw new PinIntegrityError(artifact.name + ' differs from guest.pin')
  }
}

async function fetchGhcrBlob(
  repo: string,
  digest: string,
  bearer: string,
): Promise<Buffer> {
  const res = await fetch(`https://ghcr.io/v2/${repo}/blobs/${digest}`, {
    headers: { Authorization: `Bearer ${bearer}` },
    signal: AbortSignal.timeout(120_000),
  })
  if (!res.ok) {
    throw new Error(`GHCR blob fetch failed (${digest}): HTTP ${res.status}`)
  }
  const raw = Buffer.from(await res.arrayBuffer())
  if (`sha256:${sha256Hex(raw)}` !== digest) {
    throw new PinIntegrityError(`GHCR blob digest mismatch for ${digest}`)
  }
  return raw
}

const DIRECT_OCI_LAYER_HINTS: Record<string, number> = {
  'aiah-metal.elf': 0,
  'mtp.pin.sha256': 0,
  'usr/local/bin/aiah-metal-tokenizer': 1,
  'mtp.bin': 2,
}

const STREAM_STAGE_BYTES = 512 * 1024
const OCI_TAR_MEDIA_TYPE = 'application/vnd.oci.image.layer.v1.tar'

function writeAllFdSync(fd: number, buf: Buffer): void {
  let written = 0
  while (written < buf.length) {
    const n = writeSync(fd, buf, written, buf.length - written)
    if (n <= 0) {
      throw new Error('Short write while streaming GHCR layer artifact')
    }
    written += n
  }
}

function verifySingleFileUstarHeader(
  hdr: Buffer,
  expectedTarPath: string,
): number {
  if (hdr[0] === 0x1f && hdr[1] === 0x8b) {
    throw new Error('Unexpected gzip stream in uncompressed tar layer')
  }
  const storedText = readTarString(hdr, 148, 8).trim()
  const storedSum = Number.parseInt(storedText, 8)
  let sum = 0
  for (let i = 0; i < 512; i++) {
    sum += i >= 148 && i < 156 ? 0x20 : hdr[i]!
  }
  if (!Number.isFinite(storedSum) || sum !== storedSum) {
    throw new Error('Invalid ustar header checksum in GHCR tar layer')
  }
  const typeFlag = String.fromCharCode(hdr[156]!)
  if (typeFlag !== '0' && typeFlag !== '\0') {
    throw new Error(`Unexpected tar entry typeFlag ${JSON.stringify(typeFlag)}`)
  }
  const entryName = resolveTarEntryName(hdr, undefined, undefined)
  if (normalizeTarPath(entryName) !== expectedTarPath) {
    throw new Error(
      `Unexpected tar entry ${entryName} (expected ${expectedTarPath})`,
    )
  }
  const fileSize = parseTarSize(hdr, 124, 12)
  if (!Number.isSafeInteger(fileSize) || fileSize <= 0) {
    throw new Error(`Invalid tar entry size: ${fileSize}`)
  }
  return fileSize
}

interface TarPayloadWriter {
  fd: number
  stageBuf: Buffer
  stageLen: number
  fileHash: ReturnType<typeof createHash>
}

function flushTarPayloadWriter(writer: TarPayloadWriter): void {
  if (writer.stageLen === 0) {
    return
  }
  const view = writer.stageBuf.subarray(0, writer.stageLen)
  writer.stageLen = 0
  writeAllFdSync(writer.fd, view)
  writer.fileHash.update(view)
}

function writeTarPayloadSlice(
  writer: TarPayloadWriter,
  chunk: Buffer,
  startOff: number,
  length: number,
): void {
  let off = startOff
  let rem = length
  const cap = writer.stageBuf.length
  while (rem > 0) {
    if (writer.stageLen === 0 && rem >= cap) {
      const direct = chunk.subarray(off, off + cap)
      writeAllFdSync(writer.fd, direct)
      writer.fileHash.update(direct)
      off += cap
      rem -= cap
    } else {
      const copyLen = Math.min(rem, cap - writer.stageLen)
      chunk.copy(writer.stageBuf, writer.stageLen, off, off + copyLen)
      writer.stageLen += copyLen
      off += copyLen
      rem -= copyLen
      if (writer.stageLen === cap) {
        flushTarPayloadWriter(writer)
      }
    }
  }
}

function verifyStreamedTarOutcome(
  layer: OciDescriptor,
  artifact: GuestArtifact,
  fileSize: number,
  payloadWritten: number,
  totalReceived: number,
  trailingNonZero: boolean,
  fileHash: ReturnType<typeof createHash>,
): void {
  if (fileSize < 0 || payloadWritten !== fileSize) {
    throw new Error(`Truncated GHCR tar layer (${layer.digest})`)
  }
  const expectedTarBytes = 512 + Math.ceil(fileSize / 512) * 512 + 1024
  if (
    trailingNonZero ||
    totalReceived !== expectedTarBytes ||
    (layer.size !== undefined && totalReceived !== layer.size)
  ) {
    throw new Error(`Invalid GHCR tar layer framing (${layer.digest})`)
  }
  if (fileHash.digest('hex') !== artifact.expected) {
    throw new PinIntegrityError(artifact.name + ' differs from guest.pin')
  }
}

interface StreamedTarState {
  expectedTarPath: string
  partPath: string
  headerBuf: Buffer
  headerLen: number
  fileSize: number
  payloadWritten: number
  totalReceived: number
  trailingNonZero: boolean
  fileHash: ReturnType<typeof createHash>
  writer: TarPayloadWriter | undefined
}

function processStreamedTarChunk(state: StreamedTarState, chunk: Buffer): void {
  state.totalReceived += chunk.length
  let off = 0
  if (state.fileSize < 0) {
    const need = Math.min(512 - state.headerLen, chunk.length)
    chunk.copy(state.headerBuf, state.headerLen, 0, need)
    state.headerLen += need
    off = need
    if (state.headerLen === 512) {
      state.fileSize = verifySingleFileUstarHeader(
        state.headerBuf,
        state.expectedTarPath,
      )
      state.writer = {
        fd: openSync(state.partPath, 'w', 0o644),
        stageBuf: Buffer.allocUnsafe(STREAM_STAGE_BYTES),
        stageLen: 0,
        fileHash: state.fileHash,
      }
    }
  }
  if (
    state.writer &&
    state.payloadWritten < state.fileSize &&
    off < chunk.length
  ) {
    const take = Math.min(
      state.fileSize - state.payloadWritten,
      chunk.length - off,
    )
    writeTarPayloadSlice(state.writer, chunk, off, take)
    off += take
    state.payloadWritten += take
  }
  if (
    state.fileSize >= 0 &&
    state.payloadWritten === state.fileSize &&
    off < chunk.length &&
    !isAllZeroBytes(chunk.subarray(off))
  ) {
    state.trailingNonZero = true
  }
}

async function streamUncompressedSingleFileLayer(
  repo: string,
  layer: OciDescriptor,
  bearer: string,
  artifact: GuestArtifact,
  output: string,
): Promise<void> {
  const res = await fetch(`https://ghcr.io/v2/${repo}/blobs/${layer.digest}`, {
    headers: { Authorization: `Bearer ${bearer}` },
    signal: AbortSignal.timeout(120_000),
  })
  if (!res.ok || !res.body) {
    throw new Error(
      `GHCR blob fetch failed (${layer.digest}): HTTP ${res.status}`,
    )
  }
  const partPath = join(output, `.${artifact.name}.part`)
  const finalPath = join(output, artifact.name)
  const state: StreamedTarState = {
    expectedTarPath: normalizeTarPath(artifact.imagePath),
    partPath,
    headerBuf: Buffer.alloc(512),
    headerLen: 0,
    fileSize: -1,
    payloadWritten: 0,
    totalReceived: 0,
    trailingNonZero: false,
    fileHash: createHash('sha256'),
    writer: undefined,
  }
  let committed = false

  try {
    for await (const rawChunk of res.body) {
      const chunk = Buffer.isBuffer(rawChunk)
        ? rawChunk
        : Buffer.from(rawChunk.buffer, rawChunk.byteOffset, rawChunk.byteLength)
      processStreamedTarChunk(state, chunk)
    }
    if (state.writer) {
      flushTarPayloadWriter(state.writer)
    }
    verifyStreamedTarOutcome(
      layer,
      artifact,
      state.fileSize,
      state.payloadWritten,
      state.totalReceived,
      state.trailingNonZero,
      state.fileHash,
    )
    closeSync(state.writer!.fd)
    state.writer = undefined
    await rename(partPath, finalPath)
    committed = true
  } finally {
    if (state.writer !== undefined) {
      closeSync(state.writer.fd)
    }
    if (!committed) {
      await rm(partPath, { force: true })
    }
  }
}

interface GhcrPullSession {
  repo: string
  bearer: string
  layers: readonly OciDescriptor[]
}

async function openGhcrPullSession(image: string): Promise<GhcrPullSession> {
  const match = /^ghcr\.io\/([\w./-]+)@(sha256:[a-f0-9]{64})$/.exec(image)
  if (!match) {
    throw new Error(`Unsupported GHCR image reference: ${image}`)
  }
  const [, repo, manifestDigest] = match
  const bearer = await fetchGhcrToken(repo!)
  const manifest = await fetchGhcrManifest(repo!, manifestDigest!, bearer)
  const layers = manifest.layers ?? []
  if (!layers.length) {
    throw new Error('GHCR manifest contains no layers')
  }
  return { repo: repo!, bearer, layers }
}

function selectPrimaryLayerIndices(
  remainingKeys: Iterable<string>,
  layerCount: number,
): number[] {
  const allIndices = Array.from({ length: layerCount }, (_, idx) => idx)
  const hintedIndices = new Set<number>()
  let hasAny = false
  for (const pathKey of remainingKeys) {
    hasAny = true
    const hinted = DIRECT_OCI_LAYER_HINTS[pathKey]
    if (hinted === undefined || hinted >= layerCount) {
      return allIndices
    }
    hintedIndices.add(hinted)
  }
  return hasAny ? [...hintedIndices].toSorted((a, b) => a - b) : allIndices
}

function findSingleStreamableArtifact(
  idx: number,
  layer: OciDescriptor,
  remaining: ReadonlyMap<string, GuestArtifact>,
): GuestArtifact | undefined {
  if (layer.mediaType !== OCI_TAR_MEDIA_TYPE) {
    return undefined
  }
  let matched: GuestArtifact | undefined
  for (const [pathKey, artifact] of remaining) {
    if (DIRECT_OCI_LAYER_HINTS[pathKey] !== idx) {
      continue
    }
    if (matched || artifact.verify !== 'sha256') {
      return undefined
    }
    matched = artifact
  }
  return matched
}

async function pullArtifactsFromSession(
  session: GhcrPullSession,
  output: string,
  missing: readonly GuestArtifact[],
): Promise<void> {
  if (missing.length === 0) {
    return
  }
  const { repo, bearer, layers } = session
  const remaining = new Map<string, GuestArtifact>()
  for (const artifact of missing) {
    remaining.set(normalizeTarPath(artifact.imagePath), artifact)
  }
  const extracted = new Map<string, Buffer>()
  const streamed = new Set<string>()

  const inspectLayers = async (indices: number[]) => {
    const streamedPaths: string[] = []
    const blobs = await Promise.all(
      indices.map(async idx => {
        const layer = layers[idx]
        if (!layer?.digest) {
          throw new Error(`Missing digest on layer ${idx}`)
        }
        const directArtifact = findSingleStreamableArtifact(
          idx,
          layer,
          remaining,
        )
        if (directArtifact) {
          await streamUncompressedSingleFileLayer(
            repo,
            layer,
            bearer,
            directArtifact,
            output,
          )
          streamedPaths.push(normalizeTarPath(directArtifact.imagePath))
          streamed.add(directArtifact.name)
          return undefined
        }
        return fetchGhcrBlob(repo, layer.digest, bearer)
      }),
    )
    for (const pathKey of streamedPaths) {
      remaining.delete(pathKey)
    }
    const wanted = new Set(remaining.keys())
    if (wanted.size > 0) {
      for (const blob of blobs) {
        if (!blob) {
          continue
        }
        const entries = extractTarTargets(blob, wanted)
        for (const [pathKey, content] of entries) {
          extracted.set(pathKey, content)
        }
      }
      for (const pathKey of extracted.keys()) {
        remaining.delete(pathKey)
      }
    }
  }

  // Pull ONLY the needed layer(s):
  //   Layer 0 (~90 KB, gzip): aiah-metal.elf, mtp.pin.sha256
  //   Layer 1 (~3 MB, gzip): usr/local/bin/aiah-metal-tokenizer
  //   Layer 2 (~98.98 MB, uncompressed tar): mtp.bin (streamed in single pass)
  const primaryIndices = selectPrimaryLayerIndices(
    remaining.keys(),
    layers.length,
  )
  await inspectLayers(primaryIndices)
  if (remaining.size > 0) {
    const primarySet = new Set(primaryIndices)
    const fallbackIndices = layers
      .map((_, idx) => idx)
      .filter(idx => !primarySet.has(idx))
    if (fallbackIndices.length) {
      await inspectLayers(fallbackIndices)
    }
  }
  if (remaining.size > 0) {
    throw new Error(
      `GHCR image missing expected artifact(s): ${[...remaining.keys()].join(', ')}`,
    )
  }
  await Promise.all(
    missing
      .filter(artifact => !streamed.has(artifact.name))
      .map(async artifact => {
        const content = extracted.get(normalizeTarPath(artifact.imagePath))
        if (!content) {
          throw new Error(`Missing extracted artifact ${artifact.name}`)
        }
        verifyArtifactContent(artifact, content)
        const outPath = join(output, artifact.name)
        const fileMode =
          artifact.name === 'aiah-metal-tokenizer' ? 0o755 : 0o644
        await writeFile(outPath, content, { mode: fileMode })
        if (fileMode === 0o755) {
          await chmod(outPath, fileMode)
        }
      }),
  )
}

async function pullGuestDocker(
  image: string,
  output: string,
  missing: readonly GuestArtifact[],
) {
  if (process.env.AIAH_GHCR_TOKEN && process.env.GITHUB_ACTOR) {
    await new Promise<void>((resolveLogin, rejectLogin) => {
      const login = spawn(
        'docker',
        [
          'login',
          'ghcr.io',
          '-u',
          process.env.GITHUB_ACTOR!,
          '--password-stdin',
        ],
        { stdio: ['pipe', 'ignore', 'inherit'] },
      )
      login.on('error', rejectLogin)
      login.on('exit', code =>
        code === 0
          ? resolveLogin()
          : rejectLogin(
              new Error(`docker login failed with exit code ${code}`),
            ),
      )
      login.stdin.end(process.env.AIAH_GHCR_TOKEN + '\n')
    })
  }
  const { stdout } = await execute('docker', [
    'create',
    '--platform',
    'linux/amd64',
    image,
    '/aiah-metal.elf',
  ])
  const container = stdout.trim()
  try {
    await Promise.all(
      missing.map(async artifact => {
        const path = join(output, artifact.name)
        await execute('docker', [
          'cp',
          container + ':' + artifact.imagePath,
          path,
        ])
        verifyArtifactContent(artifact, await readFile(path))
      }),
    )
  } finally {
    await execute('docker', ['rm', container])
  }
}

async function resolveCachedArtifacts(
  cacheable: readonly GuestArtifact[],
  output: string,
  guestCacheDir: string,
  guestCacheReadyFile: string | undefined,
  tokenizerOnlyCache: boolean,
): Promise<{ missingCacheable: GuestArtifact[]; cachedNames: Set<string> }> {
  if (guestCacheReadyFile) {
    await waitForReadyFile(guestCacheReadyFile)
  }
  const cachedNames = new Set<string>()
  const missingCacheable: GuestArtifact[] = []
  await Promise.all(
    cacheable.map(async artifact => {
      try {
        const cachedPath = join(guestCacheDir, artifact.name)
        const content = await readFile(cachedPath)
        verifyArtifactContent(artifact, content)
        if (tokenizerOnlyCache && artifact.name === 'aiah-metal-tokenizer') {
          await symlink(cachedPath, join(output, artifact.name))
        } else {
          await copyFile(cachedPath, join(output, artifact.name))
        }
        cachedNames.add(artifact.name)
        return
      } catch {
        // Cache miss for this artifact.
      }
      missingCacheable.push(artifact)
    }),
  )
  return { missingCacheable, cachedNames }
}

function buildGuestArtifacts(parsedPin: ParsedGuestPin): GuestArtifact[] {
  const pullMtpFromOci =
    Boolean(parsedPin.mtpSha256 && parsedPin.mtpPinSha256) &&
    process.env.AIAH_METAL_DISABLE_DRAFT !== 'true'
  return [
    {
      imagePath: '/aiah-metal.elf',
      name: 'aiah-metal.elf',
      expected: parsedPin.kernel,
      verify: 'sha256',
    },
    {
      imagePath: '/usr/local/bin/aiah-metal-tokenizer',
      name: 'aiah-metal-tokenizer',
      expected: parsedPin.tokenizer,
      verify: 'sha256',
    },
    ...(pullMtpFromOci
      ? [
          {
            imagePath: '/mtp.bin',
            name: 'mtp.bin',
            expected: parsedPin.mtpSha256!,
            verify: 'sha256' as const,
          },
          {
            imagePath: '/mtp.pin.sha256',
            name: 'mtp.pin.sha256',
            expected: parsedPin.mtpPinSha256!,
            verify: 'text' as const,
          },
        ]
      : []),
  ]
}

async function pullWithDirectOciOrFallback(
  image: string,
  output: string,
  uncacheable: readonly GuestArtifact[],
  cachePromise: Promise<{
    missingCacheable: GuestArtifact[]
    cachedNames: Set<string>
  }>,
): Promise<{ missingCacheable: GuestArtifact[]; cachedNames: Set<string> }> {
  let sessionPromise: Promise<GhcrPullSession> | undefined
  const getSession = () => {
    if (!sessionPromise) {
      sessionPromise = openGhcrPullSession(image)
    }
    return sessionPromise
  }
  // Start GHCR token + manifest + Layer 0 & Layer 2 immediately at t=0
  // without blocking on guestCacheReadyFile.
  const uncacheablePull =
    uncacheable.length > 0
      ? getSession().then(s => pullArtifactsFromSession(s, output, uncacheable))
      : Promise.resolve()
  const cacheablePull = cachePromise.then(async res => {
    if (res.missingCacheable.length > 0) {
      const s = await getSession()
      await pullArtifactsFromSession(s, output, res.missingCacheable)
    }
    return res
  })
  try {
    const [uncacheableRes, cacheableRes] = await Promise.allSettled([
      uncacheablePull,
      cacheablePull,
    ])
    if (uncacheableRes.status === 'rejected') {
      throw uncacheableRes.reason
    }
    if (cacheableRes.status === 'rejected') {
      throw cacheableRes.reason
    }
    return cacheableRes.value
  } catch (error) {
    if (error instanceof PinIntegrityError) {
      throw error
    }
    console.error(
      `Direct GHCR OCI fetch failed (${error instanceof Error ? error.message : String(error)}); falling back to docker`,
    )
    const resolved = await cachePromise
    const missing = [...uncacheable, ...resolved.missingCacheable]
    if (missing.length > 0) {
      await pullGuestDocker(image, output, missing)
    }
    return resolved
  }
}

async function populateGuestCache(
  guestCacheDir: string,
  output: string,
  missingCacheable: readonly GuestArtifact[],
  cachedNames: ReadonlySet<string>,
): Promise<void> {
  await mkdir(guestCacheDir, { recursive: true })
  await Promise.all(
    missingCacheable.map(async artifact => {
      if (!cachedNames.has(artifact.name)) {
        await copyFile(
          join(output, artifact.name),
          join(guestCacheDir, artifact.name),
        )
      }
    }),
  )
}

async function pullGuest(output: string, preverifiedPin?: ParsedGuestPin) {
  const parsedPin =
    preverifiedPin ??
    verifyWeightPinCoupling(await readFile(join(source, 'guest.pin'), 'utf8'))
  const artifacts = buildGuestArtifacts(parsedPin)
  const guestCacheDir = process.env.AIAH_METAL_GUEST_CACHE_DIR
  const guestCacheReadyFile = process.env.AIAH_METAL_GUEST_CACHE_READY_FILE
  const tokenizerOnlyCache =
    process.env.AIAH_METAL_CACHE_TOKENIZER_ONLY === 'true'
  const isCacheable = (name: string) =>
    Boolean(guestCacheDir) &&
    (tokenizerOnlyCache
      ? name === 'aiah-metal-tokenizer'
      : name !== 'mtp.bin' && name !== 'mtp.pin.sha256')
  const cacheable = artifacts.filter(a => isCacheable(a.name))
  const uncacheable = artifacts.filter(a => !isCacheable(a.name))

  const cachePromise =
    guestCacheDir && cacheable.length > 0
      ? resolveCachedArtifacts(
          cacheable,
          output,
          guestCacheDir,
          guestCacheReadyFile,
          tokenizerOnlyCache,
        )
      : Promise.resolve({
          missingCacheable: cacheable,
          cachedNames: new Set<string>(),
        })

  let resolved: { missingCacheable: GuestArtifact[]; cachedNames: Set<string> }
  if (process.env.AIAH_USE_DOCKER_PULL === 'true') {
    resolved = await cachePromise
    const missing = [...uncacheable, ...resolved.missingCacheable]
    if (missing.length === 0) {
      return
    }
    await pullGuestDocker(parsedPin.image, output, missing)
  } else {
    resolved = await pullWithDirectOciOrFallback(
      parsedPin.image,
      output,
      uncacheable,
      cachePromise,
    )
  }
  if (guestCacheDir && resolved.missingCacheable.length > 0) {
    await populateGuestCache(
      guestCacheDir,
      output,
      resolved.missingCacheable,
      resolved.cachedNames,
    )
  }
}
const descriptor = join(dir, modelDigest + '.json')
if (mode === 'fetch' || mode === 'prepare') {
  const verifiedPin = verifyWeightPinCoupling(
    await readFile(join(source, 'guest.pin'), 'utf8'),
  )
  const skipMtpDownload =
    Boolean(verifiedPin.mtpSha256 && verifiedPin.mtpPinSha256) &&
    process.env.AIAH_METAL_DISABLE_DRAFT !== 'true'
  await stageGuest(dir, input, outDir => pullGuest(outDir, verifiedPin), {
    skipMtpDownload,
  })
} else {
  const configured = process.env.AIAH_CONTEXT
  const context = configured === undefined ? defaultContext : Number(configured)
  if (!Number.isInteger(context) || context < 1 || context > maxContext) {
    throw new Error(`AIAH_CONTEXT must be an integer from 1 to ${maxContext}`)
  }
  const requestedVcpus = Number(process.env.AIAH_METAL_VCPUS ?? 4)
  if (
    !Number.isInteger(requestedVcpus) ||
    requestedVcpus < 1 ||
    requestedVcpus > 4
  ) {
    throw new Error('AIAH_METAL_VCPUS must be an integer from 1 to 4')
  }
  const highRamPath = process.env.AIAH_METAL_HIGH_RAM_FILE
  const reuseTokens = Number(process.env.AIAH_METAL_REUSE_TOKENS ?? 0)
  const saveTokens = Number(process.env.AIAH_METAL_SAVE_TOKENS ?? 0)
  const configuredStride = process.env.AIAH_METAL_CHECKPOINT_STRIDE
  const checkpointStride =
    configuredStride === undefined || configuredStride === ''
      ? undefined
      : Number(configuredStride)
  if (
    checkpointStride !== undefined &&
    (!Number.isInteger(checkpointStride) ||
      checkpointStride < 64 ||
      checkpointStride % 64 !== 0)
  ) {
    throw new Error(
      'AIAH_METAL_CHECKPOINT_STRIDE must be a multiple of 64 and at least 64',
    )
  }
  if (
    !Number.isInteger(reuseTokens) ||
    !Number.isInteger(saveTokens) ||
    reuseTokens < 0 ||
    saveTokens < 0 ||
    reuseTokens % 64 !== 0 ||
    saveTokens % 64 !== 0 ||
    reuseTokens > context ||
    saveTokens > context ||
    reuseTokens > saveTokens
  ) {
    throw new Error(
      'Metal cache checkpoints must be ordered multiples of 64 within AIAH_CONTEXT',
    )
  }
  if ((reuseTokens || saveTokens) && highRamPath === undefined) {
    throw new Error('Metal cache checkpoints require AIAH_METAL_HIGH_RAM_FILE')
  }
  if (highRamPath !== undefined) {
    const stat = lstatSync(highRamPath, { bigint: true })
    if (
      !stat.isFile() ||
      stat.size !== BigInt(cacheMapBytes) ||
      (stat.mode & 0o777n) !== 0o600n ||
      stat.blocks * 512n >= BigInt(cacheMapBytes) ||
      highRamPath.includes(',')
    ) {
      throw new Error(
        'AIAH_METAL_HIGH_RAM_FILE must be a private sparse cache-RAM backing file',
      )
    }
    accessSync(highRamPath, constants.R_OK | constants.W_OK)
  }
  const configuredSamplerPath = process.env.AIAH_METAL_SAMPLER_FILE
  const samplerPath =
    configuredSamplerPath === undefined
      ? undefined
      : resolve(configuredSamplerPath)
  if (samplerPath !== undefined) {
    const stat = lstatSync(samplerPath, { bigint: true })
    if (
      !stat.isFile() ||
      stat.size !== BigInt(lowRamBytes) ||
      (stat.mode & 0o777n) !== 0o600n ||
      stat.blocks * 512n >= BigInt(lowRamBytes) ||
      samplerPath.includes(',')
    ) {
      throw new Error(
        'AIAH_METAL_SAMPLER_FILE must be a private sparse 64 MiB regular file',
      )
    }
    accessSync(samplerPath, constants.R_OK | constants.W_OK)
  }
  let tokenLine = input!
  if (input === '--tokens-stdin') {
    tokenLine = ''
    for await (const chunk of process.stdin) {
      tokenLine += chunk.toString()
      if (tokenLine.length > context * 8) {
        throw new Error('Token input exceeds the context limit')
      }
    }
  }
  const tokensText = tokenLine.trim()
  const tokens = tokensText.split(',')
  if (
    extra.length ||
    (option !== undefined && option !== '--ignore-eos') ||
    !tokensText ||
    !tokens.every(t => /^\d{1,6}$/.test(t) && Number(t) < vocab) ||
    !/^\d{1,6}$/.test(count) ||
    Number(count) < 1 ||
    tokens.length + Number(count) - 1 > context ||
    tokens.length > context
  ) {
    throw new Error(
      `Expected comma-separated vocabulary token IDs and up to ${context} total input and decoding positions`,
    )
  }
  let kvm = false
  if (process.platform === 'linux' && process.arch === 'x64') {
    try {
      accessSync('/dev/kvm', constants.R_OK | constants.W_OK)
      kvm = true
    } catch {
      /* Software emulation is available for local conformance tests. */
    }
  }
  if (process.env.AIAH_REQUIRE_KVM === 'true' && !kvm) {
    throw new Error('KVM is required for this run')
  }
  const configuredKvmBin = process.env.AIAH_METAL_KVM_BIN
  let kvmBin: string | undefined
  if (configuredKvmBin) {
    try {
      accessSync(configuredKvmBin, constants.X_OK)
      kvmBin = configuredKvmBin
    } catch {
      /* Fall back to QEMU when the native KVM binary is unavailable. */
    }
  }
  const vcpus = kvm ? Math.min(requestedVcpus, availableParallelism(), 4) : 1
  const saved = JSON.parse(await readFile(descriptor, 'utf8'))
  const file = await open(saved.modelPath, 'r')
  const tokenDir = await mkdtemp(join(tmpdir(), 'aiah-metal-'))
  try {
    if (identity(await file.stat({ bigint: true })) !== saved.identity) {
      throw new Error('The prepared model changed. Prepare the guest again.')
    }
    const tokensFile = join(tokenDir, 'tokens.bin')
    await writeFile(tokensFile, Buffer.from(tokensText + '\0'), {
      mode: 0o600,
    })
    const cmdline =
      'tokens= count=' +
      count +
      ' ignore_eos=' +
      Number(option === '--ignore-eos') +
      ' context=' +
      context +
      ' sampler=' +
      Number(samplerPath !== undefined) +
      ' vcpus=' +
      vcpus +
      ' reuse=' +
      reuseTokens +
      ' save=' +
      saveTokens +
      (checkpointStride !== undefined ? ' stride=' + checkpointStride : '')
    const useNativeKvm =
      kvm && kvmBin !== undefined && process.env.AIAH_METAL_VMM !== 'qemu'
    const kvmMappedBytes = Math.ceil(modelBytes / 4096) * 4096
    const kvmRamSize = lowRamLimit + kvmMappedBytes
    const vm = spawn(
      useNativeKvm ? kvmBin : 'qemu-system-x86_64',
      useNativeKvm
        ? [
            '--kernel',
            'aiah-metal.elf',
            '--tokens',
            tokensFile,
            '--token-base',
            String(tokenBase),
            '--model-fd',
            '3',
            '--model-base',
            String(modelBase),
            '--mapped-bytes',
            String(kvmMappedBytes),
            '--ram-size',
            String(kvmRamSize),
            ...(samplerPath === undefined
              ? []
              : ['--sampler-file', samplerPath]),
            ...(highRamPath === undefined
              ? []
              : ['--high-ram-file', highRamPath]),
            '--vcpus',
            String(vcpus),
            '--cmdline',
            cmdline,
          ]
        : [
            '-nodefaults',
            '-machine',
            'pc,max-ram-below-4g=2G,accel=' + (kvm ? 'kvm' : 'tcg'),
            '-cpu',
            kvm ? 'host' : 'max',
            '-smp',
            String(vcpus),
            '-m',
            `${ramSize / 1024 ** 2}M`,
            '-object',
            samplerPath === undefined
              ? 'memory-backend-ram,id=low,size=' + lowRamBytes
              : `memory-backend-file,id=low,size=${lowRamBytes},mem-path=${samplerPath},share=on`,
            '-object',
            highRamPath === undefined
              ? 'memory-backend-ram,id=cache,size=' + cacheMapBytes
              : `memory-backend-file,id=cache,size=${cacheMapBytes},mem-path=${highRamPath},share=on` +
                (kvm ? ',align=2097152' : ''),
            '-object',
            'memory-backend-file,id=weights,size=' +
              mappedBytes +
              ',mem-path=/dev/fd/3,readonly=on,rom=off,share=off' +
              (kvm ? ',align=2097152' : ''),
            ...(tailRamBytes > 0
              ? ['-object', 'memory-backend-ram,id=tail,size=' + tailRamBytes]
              : []),
            '-numa',
            `node,nodeid=0,memdev=low,cpus=0-${vcpus - 1}`,
            '-numa',
            'node,nodeid=1,memdev=cache',
            '-numa',
            'node,nodeid=2,memdev=weights',
            ...(tailRamBytes > 0 ? ['-numa', 'node,nodeid=3,memdev=tail'] : []),
            ...(modelBytes === mappedBytes
              ? []
              : [
                  '-device',
                  'loader,file=tail.bin,addr=' +
                    (modelBase + mappedBytes) +
                    ',force-raw=on',
                ]),
            '-device',
            'loader,file=' +
              tokensFile +
              ',addr=' +
              tokenBase +
              ',force-raw=on',
            '-kernel',
            'aiah-metal.elf',
            '-append',
            cmdline,
            '-display',
            'none',
            '-serial',
            'stdio',
            '-monitor',
            'none',
            '-nic',
            'none',
            '-no-reboot',
            '-device',
            'isa-debug-exit,iobase=0xf4,iosize=4',
          ],
      { cwd: dir, stdio: ['ignore', 'inherit', 'inherit', file.fd] },
    )
    const forwardSignal = (signal: NodeJS.Signals) => vm.kill(signal)
    process.once('SIGINT', forwardSignal)
    process.once('SIGTERM', forwardSignal)
    try {
      const [code, signal] = await new Promise<
        [number | null, NodeJS.Signals | null]
      >((resolveExit, reject) => {
        vm.once('error', reject)
        vm.once('close', (exitCode, exitSignal) =>
          resolveExit([exitCode, exitSignal]),
        )
      })
      if (code !== 33) {
        throw new Error('Aiah metal guest failed: ' + (signal ?? code))
      }
    } finally {
      process.removeListener('SIGINT', forwardSignal)
      process.removeListener('SIGTERM', forwardSignal)
    }
  } finally {
    await file.close()
    await rm(tokenDir, { recursive: true, force: true })
  }
}
