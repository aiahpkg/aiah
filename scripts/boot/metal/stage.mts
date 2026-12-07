import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import type { BigIntStats } from 'node:fs'
import {
  access,
  mkdir,
  open,
  readFile,
  realpath,
  rm,
  stat,
  writeFile,
} from 'node:fs/promises'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { fileURLToPath } from 'node:url'

const execute = promisify(execFile)
export const context = 32_768
export const maxContext = 32_768
export const lowRamBytes = 64 * 1024 ** 2
export const lowRamLimit = 2048 * 1024 ** 2
export const cacheMapBytes = lowRamLimit - lowRamBytes
export const tokenBase = 62 * 1024 ** 2
export const samplerLogitsBase = 56 * 1024 ** 2
export const samplerSyncBase = 57 * 1024 ** 2
export const vocab = 248_320
export const modelBase = 4 * 1024 * 1024 * 1024
const pin = (
  await readFile(
    new URL('../../smolmaxxing/model.pin', import.meta.url),
    'utf8',
  )
).split('\n')
export const modelBytes = Number(pin[4])
const draftPinUrl = new URL('../../smolmaxxing/draft.pin', import.meta.url)
let draftPin: string[] | undefined
try {
  draftPin = (await readFile(draftPinUrl, 'utf8')).split('\n')
} catch {
  draftPin = undefined
}
export const draftBytes = draftPin ? Number(draftPin[4]) : 0
export const draftDigest = draftPin ? draftPin[3] : ''
// A PC NUMA memory range ends on an 8 MiB boundary. Only its tail needs a copy.
const alignment = 8 * 1024 ** 2
export const mappedBytes = Math.floor(modelBytes / alignment) * alignment
export const tailRamBytes = modelBytes === mappedBytes ? 0 : alignment
export const ramSize = lowRamLimit + mappedBytes + tailRamBytes
export function identity(stat: BigIntStats) {
  return [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].join(',')
}
export const modelDigest = pin[3]
async function waitForReadyFile(path: string, timeoutMs = 60_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      await access(path)
      return
    } catch {
      await new Promise(resolve => setTimeout(resolve, 25))
    }
  }
}

export async function stageGuest(
  dir: string,
  input: string | undefined,
  provision: (dir: string) => Promise<void>,
) {
  // The guest graph specializes the pinned Qwen3.5-4B Q6_K shapes and quantizations.
  if (
    modelDigest !==
    'fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66'
  ) {
    throw new Error(
      'Revalidate the bare-metal Qwen3.5 graph against the new model',
    )
  }
  await mkdir(dir, { mode: 0o700 })
  try {
    const modelPath = input ? await realpath(input) : join(dir, 'model.gguf')
    const readyFile =
      process.env.AIAH_METAL_PROVISION_READY_FILE ||
      process.env.AIAH_METAL_GUEST_CACHE_READY_FILE
    const runProvision = async () => {
      if (readyFile) {
        await waitForReadyFile(readyFile)
      }
      await provision(dir)
    }
    const downloadScript = fileURLToPath(
      new URL('../../smolmaxxing/download-model.py', import.meta.url),
    )
    const tasks: Array<Promise<unknown>> = [runProvision()]
    const needPrimary = !input
    let needDraft = false
    const draftPath = join(dir, 'draft.gguf')
    if (
      draftPin &&
      draftBytes > 0 &&
      process.env.AIAH_METAL_DISABLE_DRAFT !== 'true'
    ) {
      let hasDraft = false
      try {
        const draftStat = await stat(draftPath, { bigint: true })
        hasDraft = draftStat.isFile() && draftStat.size === BigInt(draftBytes)
      } catch {
        hasDraft = false
      }
      needDraft = !hasDraft
    }
    const downloadEnv = {
      ...process.env,
      AIAH_DOWNLOAD_WORKERS: process.env.AIAH_DOWNLOAD_WORKERS || '16',
    }
    const range0Ready = process.env.AIAH_METAL_RANGE0_READY_FILE
    if (needPrimary && needDraft) {
      // Single keep-alive 16-worker pool downloading primary + draft concurrently.
      tasks.push(
        execute(
          'python3',
          [
            downloadScript,
            modelPath,
            '--group-ranges',
            '1',
            '--also',
            `${draftPath}:${fileURLToPath(draftPinUrl)}`,
            ...(range0Ready ? ['--range0-ready', range0Ready] : []),
          ],
          { env: downloadEnv },
        ),
      )
    } else if (needPrimary) {
      tasks.push(
        execute(
          'python3',
          [
            downloadScript,
            modelPath,
            '--group-ranges',
            '1',
            ...(range0Ready ? ['--range0-ready', range0Ready] : []),
          ],
          { env: downloadEnv },
        ),
      )
    } else if (needDraft) {
      tasks.push(
        execute(
          'python3',
          [
            downloadScript,
            draftPath,
            '--pin',
            fileURLToPath(draftPinUrl),
            '--group-ranges',
            '1',
          ],
          { env: downloadEnv },
        ),
      )
    }
    for (const result of await Promise.allSettled(tasks)) {
      if (result.status === 'rejected') {
        throw result.reason
      }
    }
    await bindModel(dir, modelPath, Boolean(input))
  } catch (error) {
    await rm(dir, { recursive: true, force: true })
    throw error
  }
}

async function bindModel(dir: string, modelPath: string, verifyFile: boolean) {
  const file = await open(modelPath, 'r')
  try {
    const before = await file.stat({ bigint: true })
    if (before.size !== BigInt(modelBytes)) {
      throw new Error('Pinned model size differs')
    }
    const hash = verifyFile ? createHash('sha256') : undefined
    // Fresh downloads already verified every pinned range before returning.
    let offset = hash ? 0 : mappedBytes
    const tail: Buffer[] = []
    for await (const chunk of file.createReadStream({
      autoClose: false,
      start: offset,
      highWaterMark: 1024 ** 2,
    })) {
      hash?.update(chunk)
      if (offset + chunk.length > mappedBytes) {
        tail.push(chunk.subarray(Math.max(0, mappedBytes - offset)))
      }
      offset += chunk.length
    }
    if (
      (hash && hash.digest('hex') !== pin[3]) ||
      identity(await file.stat({ bigint: true })) !== identity(before)
    ) {
      throw new Error('Pinned model verification failed')
    }
    if (tail.length) {
      await writeFile(join(dir, 'tail.bin'), Buffer.concat(tail), {
        mode: 0o600,
      })
    }
    await writeFile(
      join(dir, modelDigest + '.json'),
      JSON.stringify({ modelPath, identity: identity(before) }),
      { mode: 0o600 },
    )
  } finally {
    await file.close()
  }
}
