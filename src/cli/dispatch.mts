/**
 * @file Aiah CLI task dispatch. Maps a parsed CLI command to its task function
 *   over the model interface — text tasks take the raw stdin string; structured
 *   tasks (dedupe / hoist / lockstep / pricing / release-bump / security-fix /
 *   triage-font / weekly-update) take a JSON object parsed from stdin. Split
 *   from run.mts so the command runner (stdin, timeout, backend lifecycle) and
 *   this pure dispatch table stay independently testable.
 */

import { joinOr } from '../_pulk/arrays/join.mts'

import { analyzeLockstep } from '../tasks/lockstep.mts'
import { parseLockstepInput } from '../lockstep/validate.mts'
import { isTaskCommand, TASK_NAMES } from './commands.mts'
import type { TaskCommand } from './commands.mts'
import { classifyDependencyChange } from '../tasks/classify/deps.mts'
import { classifyReleaseBump } from '../tasks/release-bump.mts'
import { suggestCommitMessage } from '../tasks/commit.mts'
import { dedupeDependencies } from '../tasks/dedupe.mts'
import { triageFont } from '../tasks/font-triage.mts'
import { assessHoistSafety } from '../tasks/hoist.mts'
import { reasonAboutLockfile } from '../tasks/lockfile.mts'
import { generateCodePatch } from '../tasks/patch.mts'
import { extractPrices } from '../tasks/pricing.mts'
import { assessSecurityFix } from '../tasks/security-fix.mts'
import { summarizeText } from '../tasks/summarize.mts'
import { triageAlerts } from '../tasks/triage.mts'
import { planWeeklyUpdate } from '../tasks/weekly-update.mts'
import { CliUsageError } from './args.mts'
import type { CliCommand } from './args.mts'
import type { FontTelemetryInput } from '../prompts/font-triage.mts'
import type { HoistInput } from '../prompts/hoist.mts'
import type { PricingInput } from '../prompts/pricing.mts'
import type { SecurityFixInput } from '../prompts/security-fix.mts'
import type { WeeklyUpdateInput } from '../prompts/weekly-update.mts'
import type { ReleaseBumpInput } from '../prompts/release-bump.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

type TaskRunner = (
  model: AiahModel,
  input: string,
  instruction: string | undefined,
) => Promise<TaskResult<unknown>>

/**
 * Parse a command's stdin as the JSON input object a structured task expects.
 * Throws a usage error with the expected shape when the input is not valid
 * JSON — the structured commands take an object, not a plain string.
 */
export function parseJsonInput(
  input: string,
  command: CliCommand,
  shape: string,
): unknown {
  try {
    return JSON.parse(input)
  } catch {
    throw new CliUsageError(
      `aiah: ${command} expects JSON on stdin shaped ${shape}.`,
    )
  }
}

function parseJsonObjectInput<T>(
  input: string,
  command: CliCommand,
  shape: string,
): T {
  const parsed = parseJsonInput(input, command, shape)
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new CliUsageError(
      `aiah: ${command} expects a JSON object on stdin shaped ${shape}.`,
    )
  }
  return parsed as T
}

const TASK_RUNNERS: Readonly<Record<TaskCommand, TaskRunner>> = {
  'classify-deps': (model, input) => classifyDependencyChange(model, input),
  'commit-msg': (model, input) => suggestCommitMessage(model, input),
  dedupe: (model, input) => {
    const parsed = parseJsonObjectInput<{ lockfile: string; manifest: string }>(
      input,
      'dedupe',
      '{ "manifest": "<package.json>", "lockfile": "<lock excerpt>" }',
    )
    return dedupeDependencies(model, parsed.manifest, parsed.lockfile)
  },
  hoist: (model, input) =>
    assessHoistSafety(
      model,
      parseJsonObjectInput<HoistInput>(
        input,
        'hoist',
        '{ "changelog", "currentVersion", "targetVersion", "minNodeSupported" }',
      ),
    ),
  lockfile: (model, input) => reasonAboutLockfile(model, input),
  lockstep: (model, input) =>
    analyzeLockstep(
      model,
      parseLockstepInput(
        parseJsonInput(
          input,
          'lockstep',
          '{ version: 1, row, evidence, truncated }',
        ),
      ),
    ),
  patch: (model, input, instruction) => {
    if (instruction === undefined) {
      throw new CliUsageError(
        'aiah: patch needs --instruction <text> describing the change.',
      )
    }
    return generateCodePatch(model, input, instruction)
  },
  pricing: (model, input) =>
    extractPrices(
      model,
      parseJsonObjectInput<PricingInput>(
        input,
        'pricing',
        '{ "models": ["<model id>"], "sourceText": "<pricing page text>" }',
      ),
    ),
  'release-bump': (model, input) =>
    classifyReleaseBump(
      model,
      parseJsonObjectInput<ReleaseBumpInput>(
        input,
        'release-bump',
        '{ "firstRelease": boolean, "commits": ["<commit summary>"] }',
      ),
    ),
  'security-fix': (model, input) =>
    assessSecurityFix(
      model,
      parseJsonObjectInput<SecurityFixInput>(
        input,
        'security-fix',
        '{ "advisory", "affectedRange", "availableVersions", "currentVersion" }',
      ),
    ),
  summarize: (model, input) => summarizeText(model, input),
  triage: (model, input) => triageAlerts(model, input),
  'triage-font': (model, input) =>
    triageFont(
      model,
      parseJsonObjectInput<FontTelemetryInput>(
        input,
        'triage-font',
        '{ "container", "sha256", "hasWasmTable", "svg", "gsub", ... }',
      ),
    ),
  'weekly-update': (model, input) =>
    planWeeklyUpdate(
      model,
      parseJsonObjectInput<WeeklyUpdateInput>(
        input,
        'weekly-update',
        '{ "outdated": "<dep list>", "soakWindowDays": 7, ' +
          '"patchedDependencies": ["<package name>"] }',
      ),
    ),
}

export async function runTask(
  command: CliCommand,
  model: AiahModel,
  input: string,
  instruction: string | undefined,
): Promise<TaskResult<unknown>> {
  if (!isTaskCommand(command)) {
    throw new CliUsageError(
      `aiah: "${command}" is not a prompt command; expected ` +
        `${joinOr(TASK_NAMES)}.`,
    )
  }
  return await TASK_RUNNERS[command](model, input, instruction)
}
