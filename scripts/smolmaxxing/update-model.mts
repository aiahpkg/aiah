/**
 * @file Generate a model pin from an immutable GGUF revision.
 */

import { createHash, randomBytes } from 'node:crypto'
import type { FileHandle } from 'node:fs/promises'
import {
  chmod,
  mkdtemp,
  open,
  rename,
  rm,
  stat,
  writeFile,
} from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Generate or update a pinned GGUF range manifest (model.pin / mtp.pin) from an immutable Hugging Face revision.',
  help: 'Usage: pnpm run metal:update-model [--quant <profile>] [--source <path>] [--pin <path>] [--dry-run] [--json] [<repo> <revision> <filename>]',
  category: 'metal',
  tags: ['smolmaxxing', 'model', 'pin', 'gguf', 'update'],
  npmScript: 'metal:update-model',
  json: 'native',
  passthroughArgs: true,
  mutates: true,
}
import { resolveQwen35QuantProfile } from '../boot/metal/serve/model-profile.mts'
import {
  KeepAlivePool,
  Model,
  RANGE_SIZE,
  SHA256,
  WORKERS,
  allocate,
  fetchRange,
  readPin,
  runBoundedJobs,
} from './download-model.mts'
import type { FetchRangeOptions } from './download-model.mts'

const REPO_RE = /^[\w.-]+\/[\w.-]+$/
const REVISION_RE = /^[0-9a-f]{40}$/
const FILENAME_RE = /^[\w.-]+\.gguf$/

export interface WritePinOptions {
  rangeSize?: number
  workers?: number
}

async function readExactChunk(
  fh: FileHandle,
  buffer: Buffer,
  position: number,
): Promise<number> {
  let filled = 0
  while (filled < buffer.length) {
    const { bytesRead } = await fh.read(
      buffer,
      filled,
      buffer.length - filled,
      position + filled,
    )
    if (bytesRead === 0) {
      break
    }
    filled += bytesRead
  }
  return filled
}

export async function writePin(
  model: Model,
  source: string,
  target: string,
  options: WritePinOptions = {},
): Promise<void> {
  const span = options.rangeSize ?? RANGE_SIZE
  const workers = options.workers ?? WORKERS
  const whole = createHash('sha256')
  const digests: string[] = []
  const chunkBuffer = Buffer.allocUnsafe(span)

  const fh = await open(source, 'r')
  try {
    let position = 0
    for (;;) {
      const count = await readExactChunk(fh, chunkBuffer, position)
      if (count === 0) {
        break
      }
      const slice = chunkBuffer.subarray(0, count)
      whole.update(slice)
      digests.push(createHash('sha256').update(slice).digest('hex'))
      position += count
    }
  } finally {
    await fh.close()
  }

  const info = await stat(source)
  if (info.size !== model.size || whole.digest('hex') !== model.digest) {
    throw new Error('GGUF does not match the published size and SHA-256')
  }

  const text = `${[
    model.repo,
    model.revision,
    model.filename,
    model.digest,
    String(model.size),
    `ranges ${span} ${workers}`,
    ...digests,
  ].join('\n')}\n`

  // Replace the old pin only after the source has passed verification.
  const temporary = join(
    dirname(target),
    `.pin-${process.pid}-${randomBytes(6).toString('hex')}.tmp`,
  )
  try {
    await writeFile(temporary, text, 'utf8')
    readPin(temporary)
    await chmod(temporary, 0o644)
    await rename(temporary, target)
  } finally {
    await rm(temporary, { force: true })
  }
  console.log(
    `Model pin: ranges=${digests.length} unique=${new Set(digests).size}`,
  )
}

interface PathsInfoEntry {
  path?: unknown
  size?: unknown
  lfs?: { oid?: unknown } | null
}

export interface PublishedModelOptions {
  baseUrl?: string
  timeoutMs?: number
}

function validatePublishedArgs(
  repo: string,
  revision: string,
  filename: string,
): void {
  if (
    !REPO_RE.test(repo) ||
    !REVISION_RE.test(revision) ||
    !FILENAME_RE.test(filename)
  ) {
    throw new Error(
      'supply a repository, an immutable 40-digit commit, and a GGUF filename',
    )
  }
}

function extractPublishedMetadata(
  entries: readonly PathsInfoEntry[],
  filename: string,
): { size: number; digest: string } {
  const entry = entries.find(item => item.path === filename)
  const size = entry?.size
  const digest = entry?.lfs?.oid
  if (
    typeof size !== 'number' ||
    !Number.isSafeInteger(size) ||
    size < 3 ||
    typeof digest !== 'string' ||
    !SHA256.test(digest)
  ) {
    throw new Error('invalid published GGUF metadata')
  }
  return { size, digest }
}

export async function publishedModel(
  repo: string,
  revision: string,
  filename: string,
  options: PublishedModelOptions = {},
): Promise<Model> {
  validatePublishedArgs(repo, revision, filename)
  const rawBase =
    options.baseUrl ??
    process.env['AIAH_HF_BASE_URL'] ??
    'https://huggingface.co'
  const base = rawBase.replace(/\/+$/, '')
  const url = `${base}/api/models/${repo}/paths-info/${revision}`
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paths: [filename] }),
    signal: AbortSignal.timeout(options.timeoutMs ?? 30_000),
  })
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} querying published model metadata`)
  }
  const entries = (await response.json()) as PathsInfoEntry[]
  const { size, digest } = extractPublishedMetadata(entries, filename)
  return new Model(repo, revision, filename, digest, size, options.baseUrl)
}

export interface UpdateModelOptions {
  source?: string
  pin?: string
  rangeSize?: number
  workers?: number
  baseUrl?: string
  timeoutMs?: number
}

export async function updateModel(
  repo: string,
  revision: string,
  filename: string,
  options: UpdateModelOptions = {},
): Promise<void> {
  const defaultPin = fileURLToPath(new URL('./model.pin', import.meta.url))
  const pinPath = options.pin ?? defaultPin
  const span = options.rangeSize ?? RANGE_SIZE
  const workers = options.workers ?? WORKERS

  const pubOpts: PublishedModelOptions = {}
  if (options.baseUrl !== undefined) {
    pubOpts.baseUrl = options.baseUrl
  }
  if (options.timeoutMs !== undefined) {
    pubOpts.timeoutMs = options.timeoutMs
  }
  const model = await publishedModel(repo, revision, filename, pubOpts)

  if (options.source !== undefined) {
    await writePin(model, options.source, pinPath, { rangeSize: span, workers })
    return
  }

  const directory = await mkdtemp(join(tmpdir(), 'aiah-model-update-'))
  try {
    const modelFile = join(directory, 'model.gguf')
    await allocate(modelFile, model.size)
    const starts: number[] = []
    for (let start = 0; start < model.size; start += span) {
      starts.push(start)
    }
    const fh = await open(modelFile, 'r+')
    const pool = new KeepAlivePool({
      maxSockets: Math.max(workers * 2, 32),
      ...(options.timeoutMs !== undefined
        ? { timeoutMs: options.timeoutMs }
        : {}),
    })
    try {
      await runBoundedJobs(
        starts,
        async (start, signal) => {
          const fetchOpts: FetchRangeOptions = {
            cancel: signal,
            fh,
            pool,
          }
          if (options.timeoutMs !== undefined) {
            fetchOpts.timeoutMs = options.timeoutMs
          }
          await fetchRange(
            model,
            [start, Math.min(start + span, model.size)],
            modelFile,
            start,
            null,
            fetchOpts,
          )
        },
        workers,
      )
    } finally {
      pool.closeAll()
      await fh.close()
    }
    await writePin(model, modelFile, pinPath, { rangeSize: span, workers })
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
}

const USAGE = `Usage: update-model.mts [options] [<repo> <revision> <filename>]

Generate a model pin from an immutable GGUF revision.

Options:
  --quant <profile>  Resolve Qwen3.5 quant profile (q6_k|q5_k_m|q4_k_m) and
                     default output pin (model.pin|model.q5_k_m.pin|model.q4_k_m.pin)
  --source <path>    Use an existing GGUF after verifying it
  --pin <path>       Output pin file path (default: ./model.pin or quant profile pin)
  --dry-run          Print planned model pin update without network or file writes
  --json             Emit machine-readable JSON output
  -h, --help         Show this help message
`

function emitUpdateModelDryRun(
  values: { quant?: string; source?: string; pin?: string; json?: boolean },
  positionals: readonly string[],
): void {
  const profile = resolveQwen35QuantProfile(values.quant ?? 'q6_k')
  const repo = positionals[0] ?? profile.hfRepo
  const revision = positionals[1] ?? profile.hfRevision
  const filename = positionals[2] ?? profile.ggufFilename
  const pin =
    values.pin ??
    fileURLToPath(new URL(`./${profile.pinFilename}`, import.meta.url))
  const payload = {
    ok: true,
    dryRun: true,
    repo,
    revision,
    filename,
    pin,
    ...(values.source ? { source: values.source } : {}),
  }
  process.stdout.write(
    values.json
      ? `${JSON.stringify(payload, null, 2)}\n`
      : `[dry-run] Would update ${pin} from ${repo}@${revision}/${filename}\n`,
  )
}

export async function main(
  argv: string[] = process.argv.slice(2),
  overrides: Pick<
    UpdateModelOptions,
    'rangeSize' | 'workers' | 'baseUrl' | 'timeoutMs'
  > = {},
): Promise<void> {
  const normalizedArgv = argv[0] === '--' ? argv.slice(1) : argv
  const { values, positionals } = parseArgs({
    args: normalizedArgv,
    allowPositionals: true,
    options: {
      quant: { type: 'string' },
      source: { type: 'string' },
      pin: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h' },
    },
  })

  if (values.help) {
    process.stdout.write(USAGE)
    return
  }

  if (values['dry-run']) {
    emitUpdateModelDryRun(values, positionals)
    return
  }

  let repo: string
  let revision: string
  let filename: string
  let defaultPin: string | undefined

  if (values.quant !== undefined) {
    const profile = resolveQwen35QuantProfile(values.quant)
    defaultPin = fileURLToPath(
      new URL(`./${profile.pinFilename}`, import.meta.url),
    )
    if (positionals.length === 0) {
      repo = profile.hfRepo
      revision = profile.hfRevision
      filename = profile.ggufFilename
    } else if (positionals.length === 3) {
      ;[repo, revision, filename] = positionals as [string, string, string]
    } else {
      process.stderr.write(USAGE)
      process.exitCode = 2
      return
    }
  } else {
    if (positionals.length !== 3) {
      process.stderr.write(USAGE)
      process.exitCode = 2
      return
    }
    ;[repo, revision, filename] = positionals as [string, string, string]
  }

  const opts: UpdateModelOptions = { ...overrides }
  if (values.source !== undefined) {
    opts.source = values.source
  }
  if (values.pin !== undefined) {
    opts.pin = values.pin
  } else if (defaultPin !== undefined) {
    opts.pin = defaultPin
  }
  await updateModel(repo, revision, filename, opts)
}

if (isMainModule(import.meta.url)) {
  await runMain(() => main(), SCRIPT_META)
}
