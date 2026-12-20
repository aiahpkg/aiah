/**
 * @file Lockfile-reasoning task. Wraps the Prompt API with a schema, few-shot
 *   examples, and synonym normalization so a small model returns usable JSON.
 */

import { validate as validateLockfileReasoning } from '../schemas/generated/lockfile-reasoning.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  createLockfilePrompt,
  LOCKFILE_FEW_SHOT,
  LOCKFILE_PREFILL,
  LOCKFILE_SYNONYM_MAP,
  LOCKFILE_SYSTEM_PROMPT,
} from '../prompts/lockfile.mts'
import type { LockfileReasoning } from '../prompts/lockfile.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { LockfileReasoning }

const LockfileReasoningSchemaLike = createCompiledSchemaLike<LockfileReasoning>(
  'LockfileReasoning',
  validateLockfileReasoning,
)

export async function reasonAboutLockfile(
  model: AiahModel,
  lockfileText: string,
): Promise<TaskResult<LockfileReasoning>> {
  return model.promptStructured<LockfileReasoning>(
    createLockfilePrompt(lockfileText),
    {
      initialPrompts: [
        { content: LOCKFILE_SYSTEM_PROMPT, role: 'system' },
        ...LOCKFILE_FEW_SHOT,
      ],
      prefill: LOCKFILE_PREFILL,
      schema: LockfileReasoningSchemaLike,
      synonymMap: LOCKFILE_SYNONYM_MAP,
    },
  )
}
