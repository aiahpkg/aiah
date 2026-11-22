// Configure the disposable OpenCode checkout used by the Pullfrog action.
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'

const { GITHUB_ENV, AIAH_CONTEXT } = process.env
assert(GITHUB_ENV, 'Run in a GitHub Actions job with GITHUB_ENV set')
assert(
  AIAH_CONTEXT && /^\d+$/.test(AIAH_CONTEXT),
  'Set AIAH_CONTEXT to the model context size',
)
const permission = {
  '*': 'deny',
  read: 'allow',
  pullfrog_report_progress: 'allow',
  pullfrog_select_mode: 'allow',
  ...(process.env.PULLFROG_SMOKE === 'true'
    ? { pullfrog_set_output: 'allow' }
    : {}),
}
mkdirSync('.opencode', { recursive: true })
writeFileSync(
  '.opencode/opencode.json',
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
