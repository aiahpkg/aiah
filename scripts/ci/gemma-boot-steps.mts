import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  appendFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export function stageTestedGuest(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): string {
  const runnerTemp = env.RUNNER_TEMP
  const gemmaGuest = env.GEMMA_GUEST
  const tokDir = env.TOK_DIR
  if (!runnerTemp || !gemmaGuest || !tokDir) {
    throw new Error('RUNNER_TEMP, GEMMA_GUEST, and TOK_DIR are required.')
  }
  const dest = path.join(runnerTemp, 'guest-release')
  mkdirSync(dest, { recursive: true })
  for (const [src, name] of [
    [path.join(gemmaGuest, 'aiah-metal.elf'), 'aiah-metal.elf'],
    [path.join(root, 'LICENSE'), 'LICENSE'],
    [path.join(root, 'patches/smolmaxxing/LICENSE-qwen'), 'LICENSE-qwen'],
    [path.join(tokDir, 'aiah-metal-tokenizer'), 'aiah-metal-tokenizer'],
    [path.join(tokDir, 'LICENSE-llama'), 'LICENSE-llama'],
    [path.join(tokDir, 'LICENSE-smolmaxxing'), 'LICENSE-smolmaxxing'],
  ] as const) {
    cpSync(src, path.join(dest, name))
  }
  const modelPinLines = readFileSync(
    path.join(root, 'scripts/smolmaxxing/model.pin'),
    'utf8',
  ).split('\n')
  writeFileSync(
    path.join(dest, 'model.sha256'),
    `${(modelPinLines[3] ?? '').trim()}\n`,
    'utf8',
  )
  const mtpPinSha = createHash('sha256')
    .update(readFileSync(path.join(root, 'scripts/smolmaxxing/mtp.pin')))
    .digest('hex')
  writeFileSync(path.join(dest, 'mtp.pin.sha256'), `${mtpPinSha}\n`, 'utf8')
  const mtpLayer2Json = path.join(runnerTemp, 'mtp-layer2.json')
  if (
    env.CAN_REUSE_MTP === 'true' &&
    existsSync(mtpLayer2Json) &&
    statSync(mtpLayer2Json).size > 0
  ) {
    cpSync(mtpLayer2Json, path.join(dest, 'mtp-layer2.json'))
  } else {
    cpSync(path.join(gemmaGuest, 'mtp.bin'), path.join(dest, 'mtp.bin'))
  }
  return dest
}

export function runKvmFamilyCheck(
  family: 'moe' | 'gemma4',
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const runnerTemp = env.RUNNER_TEMP ?? ''
  const guestDir = family === 'moe' ? env.MOE_GUEST : env.GEMMA4_GUEST
  const user = env.USER || 'runner'
  if (!guestDir) {
    throw new Error(
      `${family === 'moe' ? 'MOE_GUEST' : 'GEMMA4_GUEST'} is required.`,
    )
  }
  const scriptRel =
    family === 'moe'
      ? 'scripts/boot/metal/check/moe.mts'
      : 'scripts/boot/metal/check/gemma4.mts'
  const extraFlags = family === 'gemma4' ? ['--ignore-eos'] : []
  execFileSync(
    'sudo',
    [
      'runuser',
      '-u',
      user,
      '-g',
      'kvm',
      '--',
      'env',
      'AIAH_REQUIRE_KVM=true',
      'AIAH_METAL_VCPUS=4',
      `AIAH_METAL_KVM_BIN=${env.AIAH_METAL_KVM_BIN ?? ''}`,
      `AIAH_METAL_MODEL_FAMILY=${env.AIAH_METAL_MODEL_FAMILY ?? ''}`,
      `GITHUB_STEP_SUMMARY=${env.GITHUB_STEP_SUMMARY ?? ''}`,
      `RUNNER_TEMP=${runnerTemp}`,
      process.execPath,
      scriptRel,
      '--guest-dir',
      guestDir,
      '--model',
      path.join(guestDir, 'model.gguf'),
      '--llama-server',
      path.join(runnerTemp, 'runtime/usr/local/bin/llama-server'),
      '--llama-loader',
      path.join(runnerTemp, 'runtime/lib64/ld-linux-x86-64.so.2'),
      '--llama-lib-path',
      path.join(runnerTemp, 'runtime/lib/x86_64-linux-gnu'),
      '--prompt',
      'The capital of France is',
      ...extraFlags,
      '--count',
      '32',
    ],
    { cwd: root, env, stdio: 'inherit' },
  )
}

export function checkAmxSilicon(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): { hasAmxSilicon: boolean; weightsDir: string } {
  spawnSync('bash', ['scripts/boot/tune-runner.sh'], {
    cwd: root,
    env,
    stdio: 'inherit',
  })
  let flagsLine = ''
  if (existsSync('/proc/cpuinfo')) {
    const cpuinfo = readFileSync('/proc/cpuinfo', 'utf8')
    flagsLine = cpuinfo.split('\n').find(line => line.startsWith('flags')) ?? ''
  }
  const tokens = new Set(flagsLine.split(/\s+/))
  const hasAmxTile = tokens.has('amx_tile')
  const hasAmxInt8 = tokens.has('amx_int8')
  const hasAmxSilicon = hasAmxTile && hasAmxInt8
  process.stdout.write(
    `amx_tile=${hasAmxTile} amx_int8=${hasAmxInt8} runner=${env.AMX_RUNNER || 'ubuntu-24.04'} quant=${env.AIAH_METAL_QUANT_PROFILE || 'q6_k'}\n`,
  )
  const weightsDir = execFileSync(
    'bash',
    ['scripts/boot/weights-dir.sh', env.RUNNER_TEMP || '/tmp', '2048', 'metal'],
    { cwd: root, env, encoding: 'utf8' },
  ).trim()
  if (env.GITHUB_ENV) {
    appendFileSync(
      env.GITHUB_ENV,
      `HAS_AMX_SILICON=${hasAmxSilicon}\nWEIGHTS_DIR=${weightsDir}\n`,
    )
  }
  return { hasAmxSilicon, weightsDir }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI workflow helper for gemma-boot.yml: stage release guest artifacts, run KVM MoE/Gemma4 parity checks, and probe AMX silicon.',
  help: 'Usage: node scripts/ci/gemma-boot-steps.mts <stage-guest|run-moe-check|run-gemma4-check|check-amx-silicon> [--dry-run] [--json]',
  category: 'metal',
  tags: ['ci', 'metal', 'gemma-boot', 'moe', 'gemma4', 'amx', 'stage'],
  json: 'native',
  mutates: true,
}

function main(): number {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = args.includes('--dry-run')
  const json = args.includes('--json')
  const sub = args.find(arg => !arg.startsWith('-')) ?? 'stage-guest'
  if (dryRun) {
    const payload = { ok: true, dryRun: true, subcommand: sub }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run gemma-boot-steps subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'stage-guest') {
    stageTestedGuest()
    return 0
  }
  if (sub === 'run-moe-check') {
    runKvmFamilyCheck('moe')
    return 0
  }
  if (sub === 'run-gemma4-check') {
    runKvmFamilyCheck('gemma4')
    return 0
  }
  if (sub === 'check-amx-silicon') {
    checkAmxSilicon()
    return 0
  }
  throw new Error(
    `Unknown gemma-boot-steps subcommand "${sub}". Expected stage-guest, run-moe-check, run-gemma4-check, or check-amx-silicon.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
