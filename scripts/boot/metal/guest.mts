import { execFile, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { accessSync, constants, lstatSync } from 'node:fs'
import {
  chmod,
  copyFile,
  mkdir,
  mkdtemp,
  open,
  readFile,
  rm,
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
    let allZero = true
    for (let i = 0; i < 512; i++) {
      if (hdr[i] !== 0) {
        allZero = false
        break
      }
    }
    if (allZero) {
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
      offset = nextOffset
      continue
    }
    if (typeFlag === 'L') {
      nextLongPath = tarBuf
        .subarray(dataStart, dataEnd)
        .toString('utf8')
        .replace(/\0+$/, '')
      offset = nextOffset
      continue
    }
    if (typeFlag === 'g') {
      offset = nextOffset
      continue
    }
    const rawName = readTarString(hdr, 0, 100)
    const rawPrefix = readTarString(hdr, 345, 155)
    const entryName =
      nextPaxPath ??
      nextLongPath ??
      (rawPrefix ? `${rawPrefix}/${rawName}` : rawName)
    nextPaxPath = undefined
    nextLongPath = undefined
    if (typeFlag === '0' || typeFlag === '\0') {
      const normalized = normalizeTarPath(entryName)
      if (wantedPaths.has(normalized)) {
        found.set(normalized, tarBuf.subarray(dataStart, dataEnd))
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

async function pullGuestDirectOci(
  image: string,
  output: string,
  missing: readonly GuestArtifact[],
) {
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
  const remaining = new Map<string, GuestArtifact>()
  for (const artifact of missing) {
    remaining.set(normalizeTarPath(artifact.imagePath), artifact)
  }
  const extracted = new Map<string, Buffer>()
  const inspectLayers = async (indices: number[]) => {
    const blobs = await Promise.all(
      indices.map(async idx => {
        const layer = layers[idx]
        if (!layer?.digest) {
          throw new Error(`Missing digest on layer ${idx}`)
        }
        return fetchGhcrBlob(repo!, layer.digest, bearer)
      }),
    )
    const wanted = new Set(remaining.keys())
    for (const blob of blobs) {
      const entries = extractTarTargets(blob, wanted)
      for (const [pathKey, content] of entries) {
        extracted.set(pathKey, content)
      }
    }
    for (const pathKey of extracted.keys()) {
      remaining.delete(pathKey)
    }
  }

  // Pull ONLY the needed layer(s):
  //   Layer 0 (~90 KB, gzip): aiah-metal.elf, mtp.pin.sha256
  //   Layer 1 (~3 MB, gzip): usr/local/bin/aiah-metal-tokenizer
  //   Layer 2 (~98.98 MB, uncompressed tar): mtp.bin
  const allIndices = layers.map((_, idx) => idx)
  const hintedIndices = new Set<number>()
  let allHinted = remaining.size > 0
  for (const pathKey of remaining.keys()) {
    const hinted = DIRECT_OCI_LAYER_HINTS[pathKey]
    if (hinted === undefined || hinted >= layers.length) {
      allHinted = false
      break
    }
    hintedIndices.add(hinted)
  }
  const primaryIndices = allHinted
    ? [...hintedIndices].toSorted((a, b) => a - b)
    : allIndices
  await inspectLayers(primaryIndices)
  if (remaining.size > 0) {
    const primarySet = new Set(primaryIndices)
    const fallbackIndices = allIndices.filter(idx => !primarySet.has(idx))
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
    missing.map(async artifact => {
      const content = extracted.get(normalizeTarPath(artifact.imagePath))
      if (!content) {
        throw new Error(`Missing extracted artifact ${artifact.name}`)
      }
      verifyArtifactContent(artifact, content)
      const outPath = join(output, artifact.name)
      const fileMode = artifact.name === 'aiah-metal-tokenizer' ? 0o755 : 0o644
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

async function pullGuest(output: string, preverifiedPin?: ParsedGuestPin) {
  const parsedPin =
    preverifiedPin ??
    verifyWeightPinCoupling(await readFile(join(source, 'guest.pin'), 'utf8'))
  const pullMtpFromOci =
    Boolean(parsedPin.mtpSha256 && parsedPin.mtpPinSha256) &&
    process.env.AIAH_METAL_DISABLE_DRAFT !== 'true'
  const artifacts: GuestArtifact[] = [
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
  const guestCacheDir = process.env.AIAH_METAL_GUEST_CACHE_DIR
  const tokenizerOnlyCache =
    process.env.AIAH_METAL_CACHE_TOKENIZER_ONLY === 'true'
  const isCacheable = (name: string) =>
    tokenizerOnlyCache
      ? name === 'aiah-metal-tokenizer'
      : name !== 'mtp.bin' && name !== 'mtp.pin.sha256'
  const cachedNames = new Set<string>()
  const missing: GuestArtifact[] = []
  if (guestCacheDir) {
    await Promise.all(
      artifacts.map(async artifact => {
        if (isCacheable(artifact.name)) {
          try {
            const cachedPath = join(guestCacheDir, artifact.name)
            const content = await readFile(cachedPath)
            verifyArtifactContent(artifact, content)
            await copyFile(cachedPath, join(output, artifact.name))
            cachedNames.add(artifact.name)
            return
          } catch {
            // Cache miss for this artifact.
          }
        }
        missing.push(artifact)
      }),
    )
  } else {
    missing.push(...artifacts)
  }
  if (missing.length === 0) {
    return
  }
  if (process.env.AIAH_USE_DOCKER_PULL === 'true') {
    await pullGuestDocker(parsedPin.image, output, missing)
  } else {
    try {
      await pullGuestDirectOci(parsedPin.image, output, missing)
    } catch (error) {
      if (error instanceof PinIntegrityError) {
        throw error
      }
      console.error(
        `Direct GHCR OCI fetch failed (${error instanceof Error ? error.message : String(error)}); falling back to docker`,
      )
      await pullGuestDocker(parsedPin.image, output, missing)
    }
  }
  if (guestCacheDir) {
    const toCache = missing.filter(artifact => isCacheable(artifact.name))
    if (toCache.length) {
      await mkdir(guestCacheDir, { recursive: true })
      await Promise.all(
        toCache.map(async artifact => {
          if (!cachedNames.has(artifact.name)) {
            await copyFile(
              join(output, artifact.name),
              join(guestCacheDir, artifact.name),
            )
          }
        }),
      )
    }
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
            String(mappedBytes),
            ...(modelBytes === mappedBytes ? [] : ['--tail', 'tail.bin']),
            '--ram-size',
            String(ramSize),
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
