import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import {
  cacheModeSkipReason,
  restoreCache,
} from '../../../.vowen/scripts/cache/client.mts'

const execFileAsync = promisify(execFile)

// Matches prepare.sh's post_sig pipeline byte-for-byte so unchanged prefix
// caches skip redundant re-uploads during the save phase.
const DIR_SIGNATURE_SCRIPT =
  "find \"$1\" -type f -printf '%P %s %T@\\n' 2>/dev/null | sort | sha256sum | awk '{print $1}'"

export interface RestoreCacheJob {
  readonly key: string
  readonly paths: string[]
  readonly restoreKeys: string[]
  readonly ensureDir: boolean
  readonly hitFile: string | null
  readonly sigFile: string | null
  readonly readyFile: string | null
}

export type RestoreCacheFn = (
  paths: string[],
  primaryKey: string,
  restoreKeys?: string[],
) => Promise<string | undefined>

export interface RestoreCacheJobResult {
  readonly key: string
  readonly matchedKey: string | undefined
  readonly exactHit: boolean
}

function takeFlagValue(
  argv: readonly string[],
  index: number,
  flag: string,
): string {
  const value = argv[index + 1]
  if (value === undefined) {
    throw new Error(`Missing value for ${flag}`)
  }
  return value
}

export function parseRestoreCacheJobs(
  argv: readonly string[],
): RestoreCacheJob[] {
  const jobs: RestoreCacheJob[] = []
  let current: {
    key: string
    paths: string[]
    restoreKeys: string[]
    ensureDir: boolean
    hitFile: string | null
    sigFile: string | null
    readyFile: string | null
  } | null = null

  const flush = (): void => {
    if (current === null) {
      return
    }
    if (current.key.length === 0 || current.paths.length === 0) {
      throw new Error('Each --job requires at least --key and --path')
    }
    jobs.push(current)
    current = null
  }

  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]!
    if (token === '--job') {
      flush()
      current = {
        key: '',
        paths: [],
        restoreKeys: [],
        ensureDir: false,
        hitFile: null,
        sigFile: null,
        readyFile: null,
      }
      continue
    }
    if (current === null) {
      throw new Error(`Unexpected argument before --job: ${token}`)
    }
    switch (token) {
      case '--key': {
        current.key = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--restore-key': {
        current.restoreKeys.push(takeFlagValue(argv, i, token))
        i += 1
        break
      }
      case '--path': {
        current.paths.push(takeFlagValue(argv, i, token))
        i += 1
        break
      }
      case '--ensure-dir': {
        current.ensureDir = true
        break
      }
      case '--hit-file': {
        current.hitFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--sig-file': {
        current.sigFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      case '--ready-file': {
        current.readyFile = takeFlagValue(argv, i, token)
        i += 1
        break
      }
      default: {
        throw new Error(`Unknown restore-caches flag: ${token}`)
      }
    }
  }
  flush()
  return jobs
}

async function computeDirSignature(dirPath: string): Promise<string> {
  if (!existsSync(dirPath)) {
    return ''
  }
  try {
    const { stdout } = await execFileAsync(
      'sh',
      ['-c', DIR_SIGNATURE_SCRIPT, '_', dirPath],
      { encoding: 'utf8' },
    )
    return stdout.trim()
  } catch {
    return ''
  }
}

function isExactKeyMatch(
  primaryKey: string,
  matchedKey: string | undefined,
): boolean {
  return (
    matchedKey !== undefined &&
    matchedKey.toLowerCase() === primaryKey.toLowerCase()
  )
}

async function finalizeRestoreCacheJob(
  job: RestoreCacheJob,
  exactHit: boolean,
): Promise<void> {
  if (job.ensureDir) {
    for (const targetPath of job.paths) {
      mkdirSync(targetPath, { recursive: true })
    }
  }
  if (job.hitFile !== null) {
    writeFileSync(job.hitFile, `${exactHit ? 'true' : 'false'}\n`, 'utf8')
  }
  // Signal readiness before computing the directory signature so consumers
  // (e.g. serve.mts prefix-cache hydration) start immediately without waiting
  // for `find | sort | sha256sum`; callers wait on this process before reading
  // sigFile.
  if (job.readyFile !== null) {
    writeFileSync(job.readyFile, '', 'utf8')
  }
  if (job.sigFile !== null && job.paths.length > 0) {
    const sig = await computeDirSignature(job.paths[0]!)
    if (sig.length > 0) {
      writeFileSync(job.sigFile, `${sig}\n`, 'utf8')
    }
  }
}

export async function runRestoreCacheJob(
  job: RestoreCacheJob,
  restoreFn: RestoreCacheFn = restoreCache,
  log: (line: string) => void = line => {
    process.stdout.write(`${line}\n`)
  },
): Promise<RestoreCacheJobResult> {
  let matchedKey: string | undefined
  const modeSkipReason = cacheModeSkipReason('restore')
  if (modeSkipReason) {
    log(`Cache restore skipped for key '${job.key}' — ${modeSkipReason}.`)
  } else {
    try {
      matchedKey = await restoreFn([...job.paths], job.key, [
        ...job.restoreKeys,
      ])
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error)
      log(`⚠️ cache restore skipped for key '${job.key}' — ${msg}`)
    }
  }

  const exactHit = isExactKeyMatch(job.key, matchedKey)
  if (matchedKey !== undefined) {
    log(
      `Cache restored from key: ${matchedKey}${exactHit ? '' : ' (restore-key prefix match)'}`,
    )
  } else if (!modeSkipReason) {
    log(`Cache not found for key: ${job.key}`)
  }

  await finalizeRestoreCacheJob(job, exactHit)
  return { key: job.key, matchedKey, exactHit }
}

export function runRestoreCacheJobs(
  jobs: readonly RestoreCacheJob[],
  restoreFn: RestoreCacheFn = restoreCache,
  log?: (line: string) => void,
): Promise<RestoreCacheJobResult[]> {
  return Promise.all(jobs.map(job => runRestoreCacheJob(job, restoreFn, log)))
}

if (
  process.argv[1] !== undefined &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const jobs = parseRestoreCacheJobs(process.argv.slice(2))
  await runRestoreCacheJobs(jobs)
}
