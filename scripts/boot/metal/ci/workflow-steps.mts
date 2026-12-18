import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'
import { REPO_ROOT } from '../../../paths/root.mts'

export const METAL_WORKFLOW_STEPS = [
  'metal-check',
  'prepare-metal',
  'compare-tokens',
  'verify-serve',
  'publish-guest',
  'prepare-moe',
  'prepare-gemma4',
  'amx-build',
  'amx-verify',
] as const

export type MetalWorkflowStep = (typeof METAL_WORKFLOW_STEPS)[number]

const STEPS_DIR = fileURLToPath(new URL('./steps', import.meta.url))

export function resolveMetalWorkflowStepScript(step: string): string {
  if (!(METAL_WORKFLOW_STEPS as readonly string[]).includes(step)) {
    throw new Error(
      `Unknown gemma-boot workflow step "${step}". Valid steps: ${METAL_WORKFLOW_STEPS.join(', ')}`,
    )
  }
  const scriptPath = path.join(STEPS_DIR, `${step}.sh`)
  if (!existsSync(scriptPath)) {
    throw new Error(`Missing step script: ${scriptPath}`)
  }
  return scriptPath
}

export function runMetalWorkflowStep(
  step: string,
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
): void {
  const scriptPath = resolveMetalWorkflowStepScript(step)
  execFileSync('bash', [scriptPath], { cwd, env, stdio: 'inherit' })
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Dispatch extracted gemma-boot.yml workflow steps (metal-check, prepare-metal, compare-tokens, verify-serve, publish-guest, prepare-moe, prepare-gemma4, amx-build, amx-verify).',
  help: `Usage: node scripts/boot/metal/ci/workflow-steps.mts <${METAL_WORKFLOW_STEPS.join('|')}>`,
  category: 'metal',
  tags: ['metal', 'ci', 'workflow', 'gemma-boot', 'kvm'],
  mutates: false,
}

if (isMainModule(import.meta.url)) {
  void runMain(() => runMetalWorkflowStep(process.argv[2] ?? ''), SCRIPT_META)
}
