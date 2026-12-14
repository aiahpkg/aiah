import {
  type ReleaseApi,
  type ReleaseOptions,
  verifyNpmPublished,
  verifyRelease as vowenVerifyRelease,
  verifyReleaseCi as vowenVerifyReleaseCi,
  verifyTag,
} from '../.vowen/scripts/release/github.mts'
import { ciChecks } from './ship/control.mts'

export type { ReleaseApi, ReleaseOptions }
export const releasePackages = [
  '@aiah/core',
  '@aiah/node',
  '@aiah/browser',
] as const

export { verifyNpmPublished, verifyTag }

export function verifyReleaseCi(options: ReleaseOptions): Promise<void> {
  return vowenVerifyReleaseCi({
    ciChecks,
    ...options,
  })
}

export function verifyRelease(
  options: ReleaseOptions,
): Promise<{ existing: boolean }> {
  return vowenVerifyRelease({
    ciChecks,
    packages: releasePackages,
    ...options,
  })
}
