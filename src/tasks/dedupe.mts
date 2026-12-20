/**
 * @file Dependency-deduplication task. Uses a structured prompt to ask the model
 *   which package versions can be collapsed without breaking consumers.
 */

import { validate as validateDedupeResult } from '../schemas/generated/dedupe-result.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  createDedupePrompt,
  DEDUPE_FEW_SHOT,
  DEDUPE_PREFILL,
  DEDUPE_SYNONYM_MAP,
  DEDUPE_SYSTEM_PROMPT,
} from '../prompts/dedupe.mts'
import type { DedupeResult } from '../prompts/dedupe.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { DedupeResult }

const DedupeResultSchemaLike = createCompiledSchemaLike<DedupeResult>(
  'DedupeResult',
  validateDedupeResult,
)

export async function dedupeDependencies(
  model: AiahModel,
  manifestText: string,
  lockfileText: string,
): Promise<TaskResult<DedupeResult>> {
  return model.promptStructured<DedupeResult>(
    createDedupePrompt(manifestText, lockfileText),
    {
      initialPrompts: [
        { content: DEDUPE_SYSTEM_PROMPT, role: 'system' },
        ...DEDUPE_FEW_SHOT,
      ],
      prefill: DEDUPE_PREFILL,
      schema: DedupeResultSchemaLike,
      synonymMap: DEDUPE_SYNONYM_MAP,
    },
  )
}
