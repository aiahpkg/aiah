import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Validate and write the plain-text Pullfrog task prompt file inside RUNNER_TEMP.',
  help: 'Usage: node scripts/pullfrog/task-prompt.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'task', 'prompt', 'ci'],
  mutates: false,
}

export function writeTaskPrompt(directory: string, text: string): void {
  assert(text.trim(), 'Enter a Pullfrog task prompt')
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    // Plain text is an ordinary task prompt.
  }
  assert(
    !parsed ||
      typeof parsed !== 'object' ||
      !Object.hasOwn(parsed, '~pullfrog'),
    'Pullfrog PR dispatches are disabled for this workflow. Use the focused review input for an evidence-only summary.',
  )
  // Pullfrog reads prompt_file as plain text without parsing dispatch metadata.
  writeFileSync(join(directory, 'aiah-pullfrog-task.txt'), text, {
    mode: 0o600,
  })
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    assert(
      process.env.RUNNER_TEMP,
      'Expected a GitHub Actions runner directory',
    )
    writeTaskPrompt(
      process.env.RUNNER_TEMP,
      process.env.PULLFROG_TASK_PROMPT ?? '',
    )
  }, SCRIPT_META)
}
