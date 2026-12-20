import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { appendFileSync } from 'node:fs'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Compute smolmaxxing prebake decision and runtime input digest for CI workflows.',
  help: 'Usage: node scripts/prebake/check/inputs.mts',
  category: 'check',
  tags: ['prebake', 'inputs', 'smolmaxxing', 'docker', 'ci'],
  mutates: false,
}

// Keep the workflow path filter aligned with the exact tree comparison.
export const prebakePaths = [
  'LICENSE',
  'upstream/smolmaxxing',
  'patches/smolmaxxing/**',
  '!patches/smolmaxxing/**/*.md',
  'scripts/prebake/runtime.Dockerfile',
  'scripts/smolmaxxing/runtime.pin',
  'scripts/smolmaxxing/model.pin',
] as const

const sha = /^(?!0{40}$)[a-f0-9]{40}$/

export function gitPrebake(
  cwd: string,
  args: string[],
  env: NodeJS.ProcessEnv,
) {
  const result = spawnSync('git', ['--no-replace-objects', ...args], {
    cwd,
    env,
    encoding: 'utf8',
    timeout: 45_000,
  })
  if (result.error) {
    throw result.error
  }
  return result.status
}

export function shouldPrebake(env = process.env, cwd = process.cwd()): boolean {
  if (env.GITHUB_EVENT_NAME === 'workflow_dispatch') {
    return true
  }
  assert.equal(env.GITHUB_EVENT_NAME, 'push', 'Unexpected prebake trigger')
  const before = env.PREBAKE_BEFORE ?? ''
  const after = env.GITHUB_SHA ?? ''
  assert(
    sha.test(before) && sha.test(after),
    'Both push tips must be known. Use a manual dispatch if the old tip is unavailable.',
  )
  if (gitPrebake(cwd, ['cat-file', '-e', before + '^{commit}'], env) !== 0) {
    assert.equal(
      gitPrebake(
        cwd,
        [
          '-c',
          'credential.helper=',
          '-c',
          'credential.helper=!gh auth git-credential',
          'fetch',
          '--no-tags',
          '--depth=1',
          'origin',
          before,
        ],
        env,
      ),
      0,
      'Could not fetch the exact previous tip. Use a manual dispatch after checking the inputs.',
    )
  }
  // Compare the endpoints directly, even if they are siblings after a squash.
  return changedInputs(cwd, before, after, prebakePaths, env)
}

export function changedInputs(
  cwd: string,
  before: string,
  after: string,
  inputs: readonly string[],
  env: NodeJS.ProcessEnv,
): boolean {
  const paths = inputs.map(path =>
    path.startsWith('!')
      ? ':(exclude,glob)' + path.slice(1)
      : path.includes('*')
        ? ':(glob)' + path
        : ':(literal)' + path,
  )
  const status = gitPrebake(
    cwd,
    [
      'diff',
      '--quiet',
      '--no-ext-diff',
      '--no-textconv',
      '--ignore-submodules=none',
      before,
      after,
      '--',
      ...paths,
    ],
    env,
  )
  assert(
    status === 0 || status === 1,
    'Could not compare the exact push tips. No prebake started.',
  )
  return status === 1
}

// Runtime provenance is independent of the model, the Actions runner image,
// and cache keys. It identifies the exact committed inputs to a full build.
export const runtimePaths = [
  'LICENSE',
  'upstream/smolmaxxing',
  'patches/smolmaxxing',
  'scripts/prebake/runtime.Dockerfile',
  'scripts/prebake/smolmaxxing.sh',
  'scripts/smolmaxxing/runtime.pin',
  'scripts/smolmaxxing/runtime.sh',
  'scripts/smolmaxxing/extract-includes.mts',
] as const

export function runtimeFingerprint(cwd: string, commit: string): string {
  assert(sha.test(commit), 'Expected a pinned runtime input snapshot')
  const rows = execFileSync(
    'git',
    [
      '--no-replace-objects',
      'ls-tree',
      '-rz',
      '--full-tree',
      commit,
      '--',
      ...runtimePaths,
    ],
    {
      cwd,
      encoding: 'utf8',
      timeout: 45_000,
    },
  )
    .split('\0')
    .filter(row => row && !row.endsWith('.md'))
  assert(rows.length > 0, 'No runtime inputs were found in the pinned snapshot')
  return createHash('sha256').update(rows.join('\0')).digest('hex')
}

export function prebakePlan(env = process.env, cwd = process.cwd()) {
  if (!shouldPrebake(env, cwd)) {
    return { prebake: false, gemmaOnly: false, runtimeKey: '' }
  }
  const after = env.GITHUB_SHA ?? ''
  const runtimeKey = runtimeFingerprint(cwd, after)
  const before = env.PREBAKE_BEFORE ?? ''
  const gemmaOnly =
    env.GITHUB_EVENT_NAME === 'push' &&
    changedInputs(cwd, before, after, ['scripts/smolmaxxing/model.pin'], env) &&
    runtimeFingerprint(cwd, before) === runtimeKey
  return { prebake: true, gemmaOnly, runtimeKey }
}

export function isPinnedRuntimeImage(
  candidate: string | undefined,
  repository: string,
): candidate is string {
  return (
    Boolean(
      candidate?.startsWith(
        'ghcr.io/' + repository.toLowerCase() + '-llama@sha256:',
      ),
    ) && /^ghcr\.io\/[a-z0-9._/-]+@sha256:[a-f0-9]{64}$/.test(candidate ?? '')
  )
}

export function matchingRuntimeImage(
  candidate: string,
  repository: string,
  runtimeKey: string,
  metadata: unknown,
): boolean {
  if (
    typeof metadata !== 'object' ||
    !metadata ||
    !/^[a-f0-9]{64}$/.test(runtimeKey)
  ) {
    return false
  }
  const image = metadata as {
    Os?: string
    Architecture?: string
    Config?: { Labels?: Record<string, string> }
  }
  const labels = image.Config?.Labels
  return (
    isPinnedRuntimeImage(candidate, repository) &&
    image.Os === 'linux' &&
    image.Architecture === 'amd64' &&
    labels?.['io.aiah.runtime-inputs-sha256'] === runtimeKey &&
    !Object.hasOwn(labels, 'io.aiah.model-range-pin')
  )
}

export function writePrebakeDecision(
  env = process.env,
  cwd = process.cwd(),
): void {
  assert(env.GITHUB_OUTPUT, 'Expected a GitHub Actions output file')
  const { prebake, gemmaOnly, runtimeKey } = prebakePlan(env, cwd)
  appendFileSync(
    env.GITHUB_OUTPUT,
    `prebake=${prebake}\ngemma-only=${gemmaOnly}\nruntime-key=${runtimeKey}\n`,
  )

  console.log(
    prebake
      ? 'Prebake authorized for this run.'
      : 'The exact push tips have identical prebake inputs.',
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(() => writePrebakeDecision(), SCRIPT_META)
}
