/**
 * @file Code-patching task. The model receives a file snippet and instruction,
 *   then returns a unified-diff-style patch plus an explanation.
 */

import { validate as validateCodePatch } from '../schemas/generated/code-patch.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  createPatchPrompt,
  PATCH_FEW_SHOT,
  PATCH_PREFILL,
  PATCH_SYNONYM_MAP,
  PATCH_SYSTEM_PROMPT,
} from '../prompts/patch.mts'
import type { CodePatch } from '../prompts/patch.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { CodePatch }

const CodePatchSchemaLike = createCompiledSchemaLike<CodePatch>(
  'CodePatch',
  validateCodePatch,
)

export async function generateCodePatch(
  model: AiahModel,
  fileContent: string,
  instruction: string,
): Promise<TaskResult<CodePatch>> {
  return model.promptStructured<CodePatch>(
    createPatchPrompt(fileContent, instruction),
    {
      initialPrompts: [
        { content: PATCH_SYSTEM_PROMPT, role: 'system' },
        ...PATCH_FEW_SHOT,
      ],
      prefill: PATCH_PREFILL,
      schema: CodePatchSchemaLike,
      synonymMap: PATCH_SYNONYM_MAP,
    },
  )
}
