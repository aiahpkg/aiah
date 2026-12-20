/**
 * @file Text-summarization task. The model receives arbitrary text and
 *   returns a short summary plus the key points.
 */

import { validate as validateTextSummary } from '../schemas/generated/text-summary.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  createSummarizePrompt,
  SUMMARIZE_FEW_SHOT,
  SUMMARIZE_PREFILL,
  SUMMARIZE_SYNONYM_MAP,
  SUMMARIZE_SYSTEM_PROMPT,
} from '../prompts/summarize.mts'
import type { TextSummary } from '../prompts/summarize.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { TextSummary }

const TextSummarySchemaLike = createCompiledSchemaLike<TextSummary>(
  'TextSummary',
  validateTextSummary,
)

export async function summarizeText(
  model: AiahModel,
  text: string,
): Promise<TaskResult<TextSummary>> {
  return model.promptStructured<TextSummary>(createSummarizePrompt(text), {
    initialPrompts: [
      { content: SUMMARIZE_SYSTEM_PROMPT, role: 'system' },
      ...SUMMARIZE_FEW_SHOT,
    ],
    prefill: SUMMARIZE_PREFILL,
    schema: TextSummarySchemaLike,
    synonymMap: SUMMARIZE_SYNONYM_MAP,
  })
}
