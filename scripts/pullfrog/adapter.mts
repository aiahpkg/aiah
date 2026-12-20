// Configure the disposable OpenCode checkout used by the Pullfrog action.
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import { join } from 'node:path'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Configure OpenCode adapter permissions and environment variables for Pullfrog CI runs.',
  help: 'Usage: node scripts/pullfrog/adapter.mts',
  category: 'pullfrog',
  tags: ['pullfrog', 'adapter', 'opencode', 'ci'],
  mutates: false,
}

export function configureAdapter(env = process.env, cwd = process.cwd()): void {
  const { GITHUB_ENV, AIAH_CONTEXT } = env
  assert(GITHUB_ENV, 'Run in a GitHub Actions job with GITHUB_ENV set')
  assert(
    AIAH_CONTEXT && /^\d+$/.test(AIAH_CONTEXT),
    'Set AIAH_CONTEXT to the model context size',
  )
  const permission: Record<string, string> = {
    '*': 'deny',
    read: 'allow',
    pullfrog_report_progress: 'allow',
    pullfrog_select_mode: 'allow',
  }
  if (env.PULLFROG_TOOL_SMOKE === 'true') {
    permission.pullfrog_set_output = 'allow'
  }
  mkdirSync(join(cwd, '.opencode'), { recursive: true })
  writeFileSync(
    join(cwd, '.opencode/opencode.json'),
    JSON.stringify({ agent: { build: { permission } } }) + '\n',
  )
  appendFileSync(
    GITHUB_ENV,
    [
      'OPENAI_COMPATIBLE_BASE_URL=http://127.0.0.1:8402/v1',
      'OPENAI_COMPATIBLE_API_KEY=local',
      'OPENAI_COMPATIBLE_MODEL=llama-server',
      'OPENAI_COMPATIBLE_CONTEXT=' + AIAH_CONTEXT,
      'OPENAI_COMPATIBLE_MAX_OUTPUT=1024',
      '',
    ].join('\n'),
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(() => configureAdapter(), SCRIPT_META)
}
