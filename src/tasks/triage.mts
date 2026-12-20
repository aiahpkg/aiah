/**
 * @file Alert-triage task. The model receives aggregate security findings and
 *   returns plain-language sentences plus the top concern.
 */

import { validate as validateAlertTriage } from '../schemas/generated/alert-triage.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  createTriagePrompt,
  TRIAGE_FEW_SHOT,
  TRIAGE_PREFILL,
  TRIAGE_SYNONYM_MAP,
  TRIAGE_SYSTEM_PROMPT,
} from '../prompts/triage.mts'
import type { AlertTriage } from '../prompts/triage.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { AlertTriage }

const AlertTriageSchemaLike = createCompiledSchemaLike<AlertTriage>(
  'AlertTriage',
  validateAlertTriage,
)

export async function triageAlerts(
  model: AiahModel,
  findingsText: string,
): Promise<TaskResult<AlertTriage>> {
  return model.promptStructured<AlertTriage>(createTriagePrompt(findingsText), {
    initialPrompts: [
      { content: TRIAGE_SYSTEM_PROMPT, role: 'system' },
      ...TRIAGE_FEW_SHOT,
    ],
    prefill: TRIAGE_PREFILL,
    schema: AlertTriageSchemaLike,
    synonymMap: TRIAGE_SYNONYM_MAP,
  })
}
