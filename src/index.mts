/**
 * @file Browser entry point. Exports the backend registry, local inference
 *   adapter, task helpers, and everything needed to call an on-device model
 *   from a content script or extension service worker.
 */

import { probeBackendAvailability } from './availability.mts'
import { majorityResult } from './best-of-n.mts'
import {
  createAppleFmBackend,
  AIAH_APPLE_FM_SHIM_ENV_VAR,
} from './backends/apple-fm/index.mts'
import {
  createLlamaServerBackend,
  DEFAULT_LLAMA_URL,
  AIAH_LLAMA_MODEL_ENV_VAR,
  AIAH_LLAMA_URL_ENV_VAR,
} from './backends/llama-server.mts'
import {
  backendNames,
  createBackend,
  defaultProbeOrder,
  AIAH_BACKEND_ENV_VAR,
  selectBackend,
} from './backends/registry.mts'
import { createSimulatorBackend } from './backends/simulator.mts'
import { createWindowsPhiSilicaBackend } from './backends/windows-phi-silica.mts'
import {
  CONTROL_TOKENS,
  formatControlTokens,
  parseControlTokens,
} from './control-tokens.mts'
import { detectModelName, matchModelName } from './model/identity.mts'
import { createAiahModel } from './model/index.mts'
import {
  createLocalLanguageModelFactory,
  isLanguageModelFactory,
} from './provider.mts'
import { classifyDependencyChange } from './tasks/classify/deps.mts'
import { classifyReleaseBump } from './tasks/release-bump.mts'
import {
  LanguageModelSessionSimulator,
  LanguageModelSimulator,
} from './simulator.mts'
import { suggestCommitMessage } from './tasks/commit.mts'
import { dedupeDependencies } from './tasks/dedupe.mts'
import { assessHoistSafety, decideHoistVerdict } from './tasks/hoist.mts'
import { reasonAboutLockfile } from './tasks/lockfile.mts'
import { generateCodePatch } from './tasks/patch.mts'
import { assessSecurityFix, decideSecurityFix } from './tasks/security-fix.mts'
import { summarizeText } from './tasks/summarize.mts'
import {
  enforceFontTriageGuardrails,
  FontTriageSchemaObject,
  triageFont,
} from './tasks/font-triage.mts'
import { triageAlerts } from './tasks/triage.mts'
import { decideWeeklyUpdate, planWeeklyUpdate } from './tasks/weekly-update.mts'

export {
  backendNames,
  CONTROL_TOKENS,
  detectModelName,
  formatControlTokens,
  matchModelName,
  parseControlTokens,
  classifyDependencyChange,
  classifyReleaseBump,
  assessHoistSafety,
  assessSecurityFix,
  createAppleFmBackend,
  createBackend,
  createLlamaServerBackend,
  createLocalLanguageModelFactory,
  createAiahModel,
  createSimulatorBackend,
  createWindowsPhiSilicaBackend,
  decideHoistVerdict,
  decideSecurityFix,
  decideWeeklyUpdate,
  dedupeDependencies,
  DEFAULT_LLAMA_URL,
  defaultProbeOrder,
  generateCodePatch,
  isLanguageModelFactory,
  LanguageModelSimulator,
  LanguageModelSessionSimulator,
  majorityResult,
  AIAH_APPLE_FM_SHIM_ENV_VAR,
  AIAH_BACKEND_ENV_VAR,
  AIAH_LLAMA_MODEL_ENV_VAR,
  AIAH_LLAMA_URL_ENV_VAR,
  planWeeklyUpdate,
  probeBackendAvailability,
  reasonAboutLockfile,
  selectBackend,
  suggestCommitMessage,
  summarizeText,
  enforceFontTriageGuardrails,
  FontTriageSchemaObject,
  triageAlerts,
  triageFont,
}

export type { BackendProbeResult } from './availability.mts'
export type {
  BatchEntry,
  BatchResultLine,
  BatchTaskCommand,
} from './cli/batch.mts'
export type { HoistAssessOptions } from './tasks/hoist.mts'
export type { SecurityFixAssessOptions } from './tasks/security-fix.mts'
export type { WeeklyUpdatePlanOptions } from './tasks/weekly-update.mts'
export type {
  LanguageModelAvailability,
  LanguageModelFactory,
} from './provider.mts'
export type { AppleFmBackendOptions } from './backends/apple-fm/index.mts'
export type { LlamaServerBackendOptions } from './backends/llama-server.mts'
export type { SelectBackendOptions } from './backends/registry.mts'
export type { WindowsPhiSilicaBackendOptions } from './backends/windows-phi-silica.mts'
export type {
  BackendAvailability,
  BackendName,
  AiahBackend,
} from './backends/types.mts'
export type { CreateAiahModelOptions, AiahModel } from './model/index.mts'
export type { ModelIdentity } from './model/identity.mts'
export type { CreateSessionOptions } from './session.mts'
export type { StreamOptions, StreamResult } from './stream.mts'
export type { DepClassification } from './prompts/classify/deps.mts'
export type {
  ReleaseBumpAdvice,
  ReleaseBumpInput,
} from './prompts/release-bump.mts'
export type { CommitMessage } from './prompts/commit.mts'
export type { CodePatch } from './prompts/patch.mts'
export type { DedupeResult } from './prompts/dedupe.mts'
export type {
  HoistAssessment,
  HoistBreakingChange,
  HoistExtraction,
  HoistInput,
} from './prompts/hoist.mts'
export type { LockfileReasoning } from './prompts/lockfile.mts'
export type {
  SecurityFixAssessment,
  SecurityFixExtraction,
  SecurityFixInput,
} from './prompts/security-fix.mts'
export type { TextSummary } from './prompts/summarize.mts'
export type { AlertTriage } from './prompts/triage.mts'
export type {
  FontAllowlistContext,
  FontTelemetryInput,
  FontTriage,
  FontTriageClassification,
  FontTriageConfidence,
  FontTriageVerdict,
} from './prompts/font-triage.mts'
export type { FontTriageOptions } from './tasks/font-triage.mts'
export type {
  WeeklyUpdateCandidate,
  WeeklyUpdateExtraction,
  WeeklyUpdateInput,
  WeeklyUpdatePlan,
} from './prompts/weekly-update.mts'
export type {
  LanguageModelState,
  Message,
  PromptOptions,
  SchemaLike,
  SessionLike,
  StructuredPromptOptions,
  TaskResult,
} from './types.mts'

export { analyzeLockstep } from './tasks/lockstep.mts'
export {
  parseLockstepInput,
  validateLockstepAnalysis,
} from './lockstep/validate.mts'
export {
  LockstepInputSchema,
  LockstepAnalysisSchema,
} from './lockstep/schema.mts'
export type { LockstepInput, LockstepAnalysis } from './lockstep/schema.mts'

export { classifyIntent } from './tasks/classify/intent.mts'
export type { ClassifyIntentOptions } from './tasks/classify/intent.mts'
export type {
  IntentCandidate,
  IntentInput,
  IntentResult,
} from './prompts/classify/intent.mts'

export { createConversation } from './conversation/create.mts'
export { createAiahConversation } from './conversation/aiah.mts'
export { ConversationError } from './conversation/transcript.mts'
export type {
  Conversation,
  ConversationChunk,
  ConversationOptions,
  ConversationPromptOptions,
  ConversationStatus,
  ConversationStreamOptions,
  ConversationStructuredOptions,
  AiahConversationOptions,
} from './conversation/types.mts'
export type { LanguageModelLike, SessionContextStatus } from './types.mts'
export type { LockstepOptions } from './tasks/lockstep.mts'

export { withAiahModel } from './lifecycle.mts'
export type {
  AiahOperationContext,
  AiahOperationOptions,
} from './lifecycle.mts'

export {
  formatProofBadge,
  formatProofCommentBadge,
  formatProofHeader,
  parseInferenceProof,
  parseProofHeader,
  PROOF_OF_INFERENCE_DOMAIN,
  PROOF_OF_INFERENCE_HEADER_NAME,
  PROOF_OF_INFERENCE_VERSION,
  readProofFromHeaders,
} from './proof.mts'
export type {
  InferenceProof,
  InferenceReceipt,
  InferenceReceiptInput,
  ParsedProofHeader,
  ProofBadgeOptions,
} from './proof.mts'
