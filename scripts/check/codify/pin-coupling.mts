import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'

import {
  parseMtpPin,
  verifyWeightPinCoupling,
} from '../../boot/metal/stage.mts'
import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'

const SHA256_RE = /^[0-9a-f]{64}$/
const SHA40_RE = /^[0-9a-f]{40}$/
const RUNTIME_PIN_SMOL_RE = /^smolmaxxing\s+([0-9a-f]{40})(?:\s|$)/
const PATCH_SMOL_SOURCE_RE = /^smolmaxxing source:\s*([0-9a-f]{40})\s*$/

function readMtpPinSha256(
  mtpPinPath: string,
  errors: string[],
): { hasMtpPin: boolean; expectedMtpPinSha256: string } {
  if (!existsSync(mtpPinPath)) {
    return { hasMtpPin: false, expectedMtpPinSha256: '' }
  }
  const rawMtpBytes = readFileSync(mtpPinPath)
  const expectedMtpPinSha256 = createHash('sha256')
    .update(rawMtpBytes)
    .digest('hex')
  try {
    parseMtpPin(rawMtpBytes.toString('utf8'))
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
  }
  return { hasMtpPin: true, expectedMtpPinSha256 }
}

function readGitlinkSha(
  root: string,
  submoduleRel: string,
): string | undefined {
  if (!existsSync(path.resolve(root, '.git'))) {
    return undefined
  }
  for (const args of [
    ['rev-parse', `:${submoduleRel}`],
    ['ls-tree', 'HEAD', submoduleRel],
  ] as const) {
    try {
      const out = execFileSync('git', [...args], {
        cwd: root,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'ignore'],
      }).trim()
      if (SHA40_RE.test(out)) {
        return out
      }
      const match = /\b([0-9a-f]{40})\b/.exec(out)
      if (match?.[1]) {
        return match[1]
      }
    } catch {
      // Try fallback git query.
    }
  }
  return undefined
}

function parseRuntimePinSmolSha(
  runtimePinPath: string,
  errors: string[],
): string | undefined {
  const lines = readFileSync(runtimePinPath, 'utf8')
    .split(/\r?\n/)
    .map(l => l.trim())
  const line4 = lines[3] ?? ''
  const match = RUNTIME_PIN_SMOL_RE.exec(line4)
  if (!match?.[1]) {
    errors.push(
      `Invalid smolmaxxing SHA on line 4 of scripts/smolmaxxing/runtime.pin: ${line4 || '<empty>'}`,
    )
    return undefined
  }
  return match[1]
}

function parsePatchSmolSha(
  patchPath: string,
  errors: string[],
): string | undefined {
  const lines = readFileSync(patchPath, 'utf8')
    .split(/\r?\n/)
    .map(l => l.trim())
  const line3 = lines[2] ?? ''
  const match = PATCH_SMOL_SOURCE_RE.exec(line3)
  if (!match?.[1]) {
    errors.push(
      `Invalid "smolmaxxing source:" SHA on line 3 of patches/smolmaxxing/aiah.patch: ${line3 || '<empty>'}`,
    )
    return undefined
  }
  return match[1]
}

function checkSmolmaxxingShaTriplet(
  gitlinkSha: string | undefined,
  runtimeSha: string | undefined,
  patchSha: string | undefined,
  errors: string[],
): void {
  if (runtimeSha && patchSha && runtimeSha !== patchSha) {
    errors.push(
      `scripts/smolmaxxing/runtime.pin line 4 (${runtimeSha}) does not match patches/smolmaxxing/aiah.patch line 3 (${patchSha}); run \`pnpm run smolmaxxing:check\`.`,
    )
  }
  if (gitlinkSha && runtimeSha && gitlinkSha !== runtimeSha) {
    errors.push(
      `upstream/smolmaxxing gitlink (${gitlinkSha}) does not match scripts/smolmaxxing/runtime.pin line 4 (${runtimeSha}).`,
    )
  }
  if (gitlinkSha && patchSha && gitlinkSha !== patchSha) {
    errors.push(
      `upstream/smolmaxxing gitlink (${gitlinkSha}) does not match patches/smolmaxxing/aiah.patch line 3 (${patchSha}).`,
    )
  }
}

function declaresSmolmaxxingSubmodule(root: string): boolean {
  const gitmodulesPath = path.resolve(root, '.gitmodules')
  if (!existsSync(gitmodulesPath)) {
    return false
  }
  return /^\s*path\s*=\s*upstream\/smolmaxxing\s*$/m.test(
    readFileSync(gitmodulesPath, 'utf8'),
  )
}

function checkSmolmaxxingPinCoupling(root: string, errors: string[]): void {
  const runtimePinPath = path.resolve(root, 'scripts/smolmaxxing/runtime.pin')
  const patchPath = path.resolve(root, 'patches/smolmaxxing/aiah.patch')
  const hasRuntimePin = existsSync(runtimePinPath)
  const hasPatch = existsSync(patchPath)
  const gitlinkSha = readGitlinkSha(root, 'upstream/smolmaxxing')
  const expectsGitlink =
    existsSync(path.resolve(root, '.git')) && declaresSmolmaxxingSubmodule(root)

  if (!hasRuntimePin && !hasPatch && !gitlinkSha && !expectsGitlink) {
    return
  }
  if (expectsGitlink && !gitlinkSha) {
    errors.push(
      'Unable to resolve upstream/smolmaxxing gitlink SHA even though .gitmodules declares it.',
    )
  }
  if (!hasRuntimePin) {
    errors.push(
      'Missing scripts/smolmaxxing/runtime.pin while smolmaxxing patch/submodule is present.',
    )
  }
  if (!hasPatch) {
    errors.push(
      'Missing patches/smolmaxxing/aiah.patch while smolmaxxing runtime.pin/submodule is present.',
    )
  }
  const runtimeSha = hasRuntimePin
    ? parseRuntimePinSmolSha(runtimePinPath, errors)
    : undefined
  const patchSha = hasPatch ? parsePatchSmolSha(patchPath, errors) : undefined
  checkSmolmaxxingShaTriplet(gitlinkSha, runtimeSha, patchSha, errors)
}

export function checkPinCoupling(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const guestPinPath = path.resolve(root, 'scripts/boot/metal/guest.pin')
  const modelPinPath = path.resolve(root, 'scripts/smolmaxxing/model.pin')
  const mtpPinPath = path.resolve(root, 'scripts/smolmaxxing/mtp.pin')

  if (!existsSync(guestPinPath)) {
    errors.push(
      'Missing required weight pin file: scripts/boot/metal/guest.pin',
    )
  }
  if (!existsSync(modelPinPath)) {
    errors.push(
      'Missing required weight pin file: scripts/smolmaxxing/model.pin',
    )
  }
  if (errors.length > 0) {
    return {
      id: 'pin-coupling',
      ok: false,
      summary: 'Required metal weight pin files are missing.',
      errors,
    }
  }

  const modelLines = readFileSync(modelPinPath, 'utf8')
    .split('\n')
    .map(l => l.trim())
  const expectedModelDigest = modelLines[3] ?? ''
  if (!SHA256_RE.test(expectedModelDigest)) {
    errors.push(
      `Invalid model digest on line 4 of scripts/smolmaxxing/model.pin: ${expectedModelDigest || '<empty>'}`,
    )
  }

  const { hasMtpPin, expectedMtpPinSha256 } = readMtpPinSha256(
    mtpPinPath,
    errors,
  )
  const guestPinRaw = readFileSync(guestPinPath, 'utf8')
  try {
    const parsed = verifyWeightPinCoupling(guestPinRaw, {
      expectedModelDigest,
      expectedMtpPinSha256,
    })
    if (hasMtpPin && (!parsed.mtpSha256 || !parsed.mtpPinSha256)) {
      errors.push(
        'scripts/smolmaxxing/mtp.pin exists but scripts/boot/metal/guest.pin only has 4 fields (expected 6 fields with mtp and mtp_pin digests).',
      )
    }
  } catch (error) {
    errors.push(error instanceof Error ? error.message : String(error))
  }

  checkSmolmaxxingPinCoupling(root, errors)

  return {
    id: 'pin-coupling',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? 'model.pin, mtp.pin, guest.pin, and smolmaxxing runtime pins are coupled.'
        : `${errors.length} pin coupling violation(s).`,
    errors,
  }
}
