/**
 * @file Node-specific entry point (`@aiah/node`) on top of `@aiah/core`.
 *   Provides the native macOS Apple Foundation Models shim backend, CLI and
 *   batch runners, Kev local decision client, changelog fetcher, and mock
 *   helpers.
 */

export {
  createAppleFmBackend,
  AIAH_APPLE_FM_SHIM_ENV_VAR,
} from './backends/apple-fm/index.mts'
export { parseBatchManifest, runBatchEntries } from './cli/batch.mts'
export {
  DEFAULT_PROMPT_TIMEOUT_MS,
  EXIT_NO_BACKEND,
  EXIT_OK,
  EXIT_TASK_FAILURE,
  EXIT_USAGE,
  AIAH_TIMEOUT_ENV_VAR,
  runCli,
} from './cli/run.mts'
export { fetchChangelog } from './changelog.mts'
export {
  assertKevLoopbackUrl,
  createKevClient,
  DEFAULT_KEV_RUN,
  DEFAULT_KEV_URL,
  AIAH_KEV_URL_ENV_VAR,
} from './kev.mts'
export { createMockModel, createMockSession } from './mock.mts'
export {
  computeInferenceReceipt,
  verifyInferenceReceipt,
  verifyProofHeader,
  verifyProofPayload,
  verifyReceiptTranscript,
} from './proof-verify.mts'

export type { AppleFmBackendOptions } from './backends/apple-fm/index.mts'
export type { BackendProbeOptions } from './availability.mts'
export type { CliArgs, CliCommand } from './cli/args.mts'
export type {
  BatchEntry,
  BatchResultLine,
  BatchTaskCommand,
} from './cli/batch.mts'
export type { LineWriter, RunCliOptions } from './cli/run.mts'
export type {
  KevChoiceDecision,
  KevChoiceQuestion,
  KevClient,
  KevClientOptions,
  KevDecision,
  KevDecisionRequest,
  KevJsonValue,
  KevModelCard,
  KevNoulDecision,
  KevNoulQuestion,
  KevQuestion,
  KevRequestOptions,
  KevResponse,
  KevScoreDecision,
  KevScoreQuestion,
} from './kev.mts'
export type { MockSessionOptions } from './mock.mts'
export type { OfflineProofVerificationResult } from './proof-verify.mts'
