/**
 * @file Dependency-change classification task. Wraps the Prompt API with a
 *   schema, few-shot examples, and synonym normalization so a small model
 *   returns a usable routine-vs-surprise verdict over a pre-narrowed diff.
 */

import { validate as validateDepClassification } from '../../schemas/generated/classify-deps.compiled.mjs'
import { createCompiledSchemaLike } from '../../schemas/parse.mts'
import {
  CLASSIFY_DEPS_FEW_SHOT,
  CLASSIFY_DEPS_PREFILL,
  CLASSIFY_DEPS_SYNONYM_MAP,
  CLASSIFY_DEPS_SYSTEM_PROMPT,
  createClassifyDepsPrompt,
} from '../../prompts/classify/deps.mts'
import type { DepClassification } from '../../prompts/classify/deps.mts'
import type { AiahModel } from '../../model/index.mts'
import type { TaskResult } from '../../types.mts'

export type { DepClassification }

const DepClassificationSchemaLike = createCompiledSchemaLike<DepClassification>(
  'DepClassification',
  validateDepClassification,
)

export async function classifyDependencyChange(
  model: AiahModel,
  narrowedDiffText: string,
): Promise<TaskResult<DepClassification>> {
  return model.promptStructured<DepClassification>(
    createClassifyDepsPrompt(narrowedDiffText),
    {
      initialPrompts: [
        { content: CLASSIFY_DEPS_SYSTEM_PROMPT, role: 'system' },
        ...CLASSIFY_DEPS_FEW_SHOT,
      ],
      prefill: CLASSIFY_DEPS_PREFILL,
      schema: DepClassificationSchemaLike,
      synonymMap: CLASSIFY_DEPS_SYNONYM_MAP,
    },
  )
}
