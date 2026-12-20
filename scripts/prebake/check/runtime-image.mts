import { spawnSync } from 'node:child_process'
import { appendFileSync, existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import assert from 'node:assert/strict'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify whether the pinned prebake runtime Docker image can be reused.',
  help: 'Usage: node scripts/prebake/check/runtime-image.mts',
  category: 'check',
  tags: ['prebake', 'runtime', 'docker', 'image', 'ci'],
  mutates: false,
}
import { isPinnedRuntimeImage, matchingRuntimeImage } from './inputs.mts'

export function pinnedRuntimeImage(
  repository: string,
  pin: string,
): string | undefined {
  const rows = pin.split(/\r?\n/).filter(line => line.startsWith('runtime '))
  const image = rows[0]?.slice('runtime '.length)
  if (rows.length !== 1 || !isPinnedRuntimeImage(image, repository)) {
    return undefined
  }
  return image
}

export function findReusableRuntime(
  env = process.env,
  cwd = process.cwd(),
): string | undefined {
  const {
    GITHUB_REPOSITORY = '',
    GITHUB_ACTOR = '',
    GH_TOKEN = '',
    RUNTIME_KEY = '',
  } = env
  const pin = join(cwd, 'scripts/smolmaxxing/images.pin')
  if (!GH_TOKEN || !existsSync(pin)) {
    return undefined
  }
  const candidate = pinnedRuntimeImage(
    GITHUB_REPOSITORY,
    readFileSync(pin, 'utf8'),
  )
  if (!candidate) {
    return undefined
  }
  const docker = (args: string[], input?: string) =>
    spawnSync('docker', args, {
      cwd,
      input,
      encoding: 'utf8',
      timeout: 60_000,
      env,
    })
  if (
    docker(
      ['login', 'ghcr.io', '--username', GITHUB_ACTOR, '--password-stdin'],
      GH_TOKEN + '\n',
    ).status !== 0 ||
    docker(['pull', '--platform', 'linux/amd64', candidate]).status !== 0
  ) {
    return undefined
  }
  const inspection = docker([
    'image',
    'inspect',
    '--format',
    '{{json .}}',
    candidate,
  ])
  if (inspection.status !== 0) {
    return undefined
  }
  try {
    return matchingRuntimeImage(
      candidate,
      GITHUB_REPOSITORY,
      RUNTIME_KEY,
      JSON.parse(inspection.stdout),
    )
      ? candidate
      : undefined
  } catch {
    return undefined
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    assert(process.env.GITHUB_OUTPUT, 'Expected a GitHub Actions output file')
    const runtime = findReusableRuntime()
    appendFileSync(process.env.GITHUB_OUTPUT, `runtime=${runtime ?? ''}\n`)
    console.log(
      runtime
        ? 'Verified the pinned runtime image can be reused.'
        : 'Pinned runtime provenance could not be confirmed. A full prebake is required.',
    )
  }, SCRIPT_META)
}
