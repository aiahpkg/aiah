import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  accessSync,
  appendFileSync,
  chmodSync,
  constants,
  existsSync,
  readFileSync,
  rmSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

function writeOutputs(
  outputPath: string | undefined,
  entries: Record<string, string>,
): void {
  if (!outputPath) {
    return
  }
  const lines = Object.entries(entries).map(([k, v]) => `${k}=${v}\n`)
  appendFileSync(outputPath, lines.join(''))
}

function prebakeRuntimeIsValid(root: string): boolean {
  const prebakeDir = path.join(root, 'prebake')
  const bin = path.join(prebakeDir, 'llama-server')
  if (!existsSync(bin)) {
    return false
  }
  try {
    accessSync(bin, constants.X_OK)
  } catch {
    return false
  }
  const check = spawnSync('sha256sum', ['-c', 'SHA256SUMS'], {
    cwd: prebakeDir,
    stdio: 'ignore',
  })
  return check.status === 0
}

export function verifyRestoredRuntime(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): { usable: boolean; key: string } {
  const cacheHit = env.CACHE_HIT === 'true'
  const cacheKey = env.CACHE_KEY ?? ''
  const runId = env.GITHUB_RUN_ID ?? '0'
  const runAttempt = env.GITHUB_RUN_ATTEMPT ?? '0'

  if (cacheHit && prebakeRuntimeIsValid(root)) {
    writeOutputs(env.GITHUB_OUTPUT, { usable: 'true', key: cacheKey })
    return { usable: true, key: cacheKey }
  }
  rmSync(path.join(root, 'prebake'), { recursive: true, force: true })
  const nextKey = cacheHit
    ? `${cacheKey}-recovery-${runId}-${runAttempt}`
    : cacheKey
  writeOutputs(env.GITHUB_OUTPUT, { usable: 'false', key: nextKey })
  return { usable: false, key: nextKey }
}

export function verifyCachedValidation(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): { usable: boolean; key: string } {
  const cacheHit = env.CACHE_HIT === 'true'
  const verifiedKey = env.VERIFIED_KEY ?? ''
  const cacheKey = env.CACHE_KEY ?? ''
  const runId = env.GITHUB_RUN_ID ?? '0'
  const runAttempt = env.GITHUB_RUN_ATTEMPT ?? '0'
  const recordPath = path.join(root, 'verified-prebake')

  if (
    cacheHit &&
    existsSync(recordPath) &&
    readFileSync(recordPath, 'utf8').trim() === verifiedKey
  ) {
    writeOutputs(env.GITHUB_OUTPUT, { usable: 'true', key: cacheKey })
    return { usable: true, key: cacheKey }
  }
  rmSync(recordPath, { recursive: true, force: true })
  const nextKey = cacheHit
    ? `${cacheKey}-recovery-${runId}-${runAttempt}`
    : cacheKey
  writeOutputs(env.GITHUB_OUTPUT, { usable: 'false', key: nextKey })
  return { usable: false, key: nextKey }
}

export function publishPrebakeImage(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): string {
  const token = env.GH_TOKEN ?? ''
  const actor = env.GITHUB_ACTOR ?? ''
  const repo = env.GITHUB_REPOSITORY ?? ''
  const sha = env.GITHUB_SHA ?? ''
  const serverUrl = env.GITHUB_SERVER_URL ?? 'https://github.com'
  const runtimeKey = env.RUNTIME_KEY ?? ''

  execFileSync(
    'docker',
    ['login', 'ghcr.io', '-u', actor, '--password-stdin'],
    { cwd: root, input: `${token}\n`, stdio: ['pipe', 'inherit', 'inherit'] },
  )

  const image = `ghcr.io/${repo.toLowerCase()}-llama`
  let runtime = env.REUSED_RUNTIME ?? ''
  if (!runtime) {
    const prebakeDir = path.join(root, 'prebake')
    execFileSync('sha256sum', ['-c', 'SHA256SUMS'], {
      cwd: prebakeDir,
      stdio: 'inherit',
    })
    chmodSync(path.join(prebakeDir, 'llama-server'), 0o755)
    const tag = `${image}:${sha}`
    execFileSync(
      'docker',
      [
        'build',
        '--label',
        `org.opencontainers.image.source=${serverUrl}/${repo}`,
        '--target',
        'runtime',
        '--label',
        `io.aiah.runtime-inputs-sha256=${runtimeKey}`,
        '-f',
        'scripts/prebake/runtime.Dockerfile',
        '-t',
        tag,
        'prebake',
      ],
      { cwd: root, stdio: 'inherit' },
    )
    execFileSync('docker', ['run', '--rm', tag, '--version'], {
      cwd: root,
      stdio: 'inherit',
    })
    execFileSync('docker', ['push', tag], { cwd: root, stdio: 'inherit' })
    runtime = execFileSync(
      'docker',
      ['image', 'inspect', '--format', '{{index .RepoDigests 0}}', tag],
      { cwd: root, encoding: 'utf8' },
    ).trim()
  }
  writeOutputs(env.GITHUB_OUTPUT, { runtime })
  if (env.GITHUB_STEP_SUMMARY) {
    appendFileSync(env.GITHUB_STEP_SUMMARY, `${runtime}\n`)
  }
  return runtime
}

export function computePrebakeBuildKey(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): string {
  const image =
    env.ImageVersion ||
    `run-${env.GITHUB_RUN_ID ?? '0'}-${env.GITHUB_RUN_ATTEMPT ?? '0'}`
  const submoduleSha = execFileSync(
    'git',
    ['rev-parse', ':upstream/smolmaxxing'],
    {
      cwd: root,
      encoding: 'utf8',
    },
  ).trim()
  const payload =
    [
      env.INPUTS ?? '',
      submoduleSha,
      env.RUNNER_OS ?? '',
      env.RUNNER_ARCH ?? '',
      env.ImageOS || 'unknown',
      image,
    ].join('\n') + '\n'
  const key = createHash('sha256').update(payload).digest('hex')
  writeOutputs(env.GITHUB_OUTPUT, { key })
  return key
}

export function verifyPriorRecoveryPackage(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): { usable: boolean; key?: string | undefined } {
  const matchedKey = env.MATCHED_KEY ?? ''
  if (matchedKey && prebakeRuntimeIsValid(root)) {
    writeOutputs(env.GITHUB_OUTPUT, { usable: 'true', key: matchedKey })
    return { usable: true, key: matchedKey }
  }
  rmSync(path.join(root, 'prebake'), { recursive: true, force: true })
  writeOutputs(env.GITHUB_OUTPUT, { usable: 'false' })
  return { usable: false }
}

export function verifyPriorValidationRecovery(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): { usable: boolean; key?: string | undefined } {
  const matchedKey = env.MATCHED_KEY ?? ''
  const verifiedKey = env.VERIFIED_KEY ?? ''
  const recordPath = path.join(root, 'verified-prebake')
  if (
    matchedKey &&
    existsSync(recordPath) &&
    readFileSync(recordPath, 'utf8').trim() === verifiedKey
  ) {
    writeOutputs(env.GITHUB_OUTPUT, { usable: 'true', key: matchedKey })
    return { usable: true, key: matchedKey }
  }
  rmSync(recordPath, { recursive: true, force: true })
  writeOutputs(env.GITHUB_OUTPUT, { usable: 'false' })
  return { usable: false }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for smolmaxxing-prebake.yml: compute build keys, verify cached/recovery runtime and validation state, and publish GHCR runtime images.',
  help: 'Usage: node scripts/ci/prebake-workflow.mts <compute-build-key|verify-recovery|verify-runtime|verify-validation-recovery|verify-validation|publish> [--dry-run] [--json]',
  category: 'release',
  tags: ['ci', 'prebake', 'smolmaxxing', 'docker', 'ghcr'],
  json: 'native',
  mutates: true,
}

function main(): number {
  const rawArgs = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = rawArgs.includes('--dry-run')
  const json = rawArgs.includes('--json')
  const sub = rawArgs.find(arg => !arg.startsWith('-')) ?? 'compute-build-key'
  if (dryRun) {
    const payload = { ok: true, dryRun: true, subcommand: sub }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run prebake-workflow subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'compute-build-key') {
    computePrebakeBuildKey()
    return 0
  }
  if (sub === 'verify-recovery') {
    verifyPriorRecoveryPackage()
    return 0
  }
  if (sub === 'verify-runtime') {
    verifyRestoredRuntime()
    return 0
  }
  if (sub === 'verify-validation-recovery') {
    verifyPriorValidationRecovery()
    return 0
  }
  if (sub === 'verify-validation') {
    verifyCachedValidation()
    return 0
  }
  if (sub === 'publish') {
    publishPrebakeImage()
    return 0
  }
  throw new Error(
    `Unknown subcommand "${sub}". Expected compute-build-key, verify-recovery, verify-runtime, verify-validation-recovery, verify-validation, or publish.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
