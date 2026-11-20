import fs from 'node:fs/promises'
export const GEMMA_REQUIRED_FREE_BYTES = 22 * 1024 ** 3

export interface GemmaSpaceResult {
  availableAfterBytes: number
  availableBeforeBytes: number
  swept: boolean
}

interface GemmaSpaceDependencies {
  readAvailableBytes(directory: string): Promise<number>
  runRustSweep(): Promise<number>
}

async function readAvailableBytes(directory: string): Promise<number> {
  const disk = await fs.statfs(directory)
  return disk.bavail * disk.bsize
}

async function runRustSweep(): Promise<number> {
  throw new Error(
    'Gemma provisioning needs more free disk space. Reclaim local build/cache space and retry; automatic Rust target cleanup is not configured in Aiah.',
  )
}

export async function ensureGemmaProvisionSpace(
  profile: string,
  dependencies?: Partial<GemmaSpaceDependencies> | undefined,
): Promise<GemmaSpaceResult> {
  const deps: GemmaSpaceDependencies = {
    readAvailableBytes,
    runRustSweep,
    ...dependencies,
  }
  const availableBeforeBytes = await deps.readAvailableBytes(profile)
  if (availableBeforeBytes >= GEMMA_REQUIRED_FREE_BYTES) {
    return {
      availableAfterBytes: availableBeforeBytes,
      availableBeforeBytes,
      swept: false,
    }
  }
  const exitCode = await deps.runRustSweep()
  if (exitCode !== 0) {
    throw new Error(
      'Gemma provisioning could not reclaim disk space. Where: Rust target sweep. Saw a failed sweep; wanted at least 22GiB free. Fix: finish active Rust builds, inspect the sweep output, and retry provisioning.',
    )
  }
  const availableAfterBytes = await deps.readAvailableBytes(profile)
  if (availableAfterBytes < GEMMA_REQUIRED_FREE_BYTES) {
    throw new Error(
      `Gemma provisioning still has insufficient disk space at ${profile}. Saw ${Math.floor(availableAfterBytes / 1024 ** 3)}GiB free after the Rust target sweep; wanted at least 22GiB. Fix: reclaim another cache and retry provisioning.`,
    )
  }
  return {
    availableAfterBytes,
    availableBeforeBytes,
    swept: true,
  }
}
