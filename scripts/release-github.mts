import {
  dispatchGitHubRelease,
  resolveDefaultRepo,
  resolveReleasePackages,
  SCRIPT_META,
  type DispatchGitHubReleaseDeps,
  type DispatchGitHubReleaseOptions,
  type DispatchGitHubReleaseResult,
  type ReleaseApi,
  type ReleaseOptions,
  verifyNpmPublished,
  verifyRelease as pulkVerifyRelease,
  verifyReleaseCi as pulkVerifyReleaseCi,
  verifyTag,
} from '../.pulk/scripts/release/github.mts'
import { ciChecks } from './ship/control.mts'

export type {
  DispatchGitHubReleaseDeps,
  DispatchGitHubReleaseOptions,
  DispatchGitHubReleaseResult,
  ReleaseApi,
  ReleaseOptions,
}
export const releasePackages = [
  '@aiah/core',
  '@aiah/node',
  '@aiah/browser',
] as const

export {
  dispatchGitHubRelease,
  resolveDefaultRepo,
  resolveReleasePackages,
  SCRIPT_META,
  verifyNpmPublished,
  verifyTag,
}

export function verifyReleaseCi(options: ReleaseOptions): Promise<void> {
  return pulkVerifyReleaseCi({
    ciChecks,
    ...options,
  })
}

export function verifyRelease(
  options: ReleaseOptions,
): Promise<{ existing: boolean }> {
  return pulkVerifyRelease({
    ciChecks,
    packages: releasePackages,
    ...options,
  })
}
