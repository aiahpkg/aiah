/**
 * @file Commit-message task. The model receives a diff and returns a
 *   Conventional Commits subject line.
 */

import { validate as validateCommitMessage } from '../schemas/generated/commit-message.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  COMMIT_FEW_SHOT,
  COMMIT_PREFILL,
  COMMIT_SYNONYM_MAP,
  COMMIT_SYSTEM_PROMPT,
  createCommitMessagePrompt,
} from '../prompts/commit.mts'
import type { CommitMessage } from '../prompts/commit.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type { CommitMessage }

const CommitMessageSchemaLike = createCompiledSchemaLike<CommitMessage>(
  'CommitMessage',
  validateCommitMessage,
)

export async function suggestCommitMessage(
  model: AiahModel,
  diff: string,
): Promise<TaskResult<CommitMessage>> {
  return model.promptStructured<CommitMessage>(
    createCommitMessagePrompt(diff),
    {
      initialPrompts: [
        { content: COMMIT_SYSTEM_PROMPT, role: 'system' },
        ...COMMIT_FEW_SHOT,
      ],
      prefill: COMMIT_PREFILL,
      schema: CommitMessageSchemaLike,
      synonymMap: COMMIT_SYNONYM_MAP,
    },
  )
}
