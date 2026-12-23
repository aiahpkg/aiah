import { describe, expect, it } from 'vitest'

import { DECISION_SAMPLES } from '../../../../src/bench/decision-scenarios.mts'
import {
  decidePulkCodifyFixPlan,
  decidePulkMigration,
  decidePulkNodeSecuritySync,
  decidePulkPatchContract,
  decidePulkReleasePreflight,
  decidePulkSetup,
  decidePulkSyncDrift,
  pulkCodifyFixPlanScenario,
  pulkNodeSecuritySyncScenario,
  pulkPatchContractReviewScenario,
  pulkReleasePreflightTriageScenario,
  pulkSyncDriftTriageScenario,
} from '../../../../src/bench/pulk-scenarios.mts'
import {
  codePatchScenario,
  codeRepairScenario,
} from '../../../../src/bench/scenarios.mts'
import type { AiahModel } from '../../../../src/model/index.mts'
import type {
  StructuredPromptOptions,
  TaskResult,
} from '../../../../src/types.mts'
import { stubSession } from '../../../_shared/session-stub.mts'

function fakeModel(
  data: unknown,
  raw = JSON.stringify(data),
  ok = true,
  error?: string,
): AiahModel {
  const result: TaskResult<unknown> = ok
    ? { ok: true, data, raw }
    : { ok: false, error, raw }
  return {
    async promptStructured<T>(
      _prompt: string,
      options: StructuredPromptOptions<T>,
    ): Promise<TaskResult<T>> {
      if (ok && options.schema) {
        try {
          options.schema.parse(data)
        } catch (err) {
          return {
            ok: false,
            error: err instanceof Error ? err.message : String(err),
            raw,
          }
        }
      }
      return result as TaskResult<T>
    },
    async promptStreaming(): Promise<{ raw: string }> {
      return { raw: result.raw }
    },
    rawSession() {
      return stubSession({ prompt: async () => result.raw })
    },
  }
}

function bypassSchemaModel(data: unknown, raw: string): AiahModel {
  const result: TaskResult<unknown> = { ok: true, data, raw }
  return {
    async promptStructured<T>(): Promise<TaskResult<T>> {
      return result as TaskResult<T>
    },
    async promptStreaming(): Promise<{ raw: string }> {
      return { raw }
    },
    rawSession() {
      return stubSession({ prompt: async () => raw })
    },
  }
}

describe('Pulk deterministic policy helpers (extract-in-model, decide-in-code)', () => {
  it('audits DECISION_SAMPLES under greedy decoding', () => {
    expect(DECISION_SAMPLES).toBe(1)
  })

  it('decides Pulk setup recommendations across ambiguous, preview, apply, and empty selections', () => {
    expect(
      decidePulkSetup({
        targetClear: false,
        requestedSelections: ['hook/check'],
        wantsPreviewBeforeWrite: true,
        requiresManualActivation: true,
      }),
    ).toEqual({
      selected: [],
      mode: 'clarify',
      clarification: 'target-repository',
      activation: 'not-applicable',
    })
    expect(
      decidePulkSetup({
        targetClear: true,
        requestedSelections: [
          'hook/check',
          'settings/editorconfig',
          'hook/check',
        ],
        wantsPreviewBeforeWrite: true,
        requiresManualActivation: true,
      }),
    ).toEqual({
      selected: ['hook/check', 'settings/editorconfig'],
      mode: 'preview',
      clarification: 'none',
      activation: 'manual',
    })
    expect(
      decidePulkSetup({
        targetClear: true,
        requestedSelections: ['settings/golangci'],
        wantsPreviewBeforeWrite: false,
        requiresManualActivation: false,
      }),
    ).toEqual({
      selected: ['settings/golangci'],
      mode: 'apply',
      clarification: 'none',
      activation: 'automatic',
    })
    expect(
      decidePulkSetup({
        targetClear: true,
        requestedSelections: [],
        wantsPreviewBeforeWrite: false,
        requiresManualActivation: false,
      }),
    ).toEqual({
      selected: [],
      mode: 'apply',
      clarification: 'none',
      activation: 'not-applicable',
    })
  })

  it('decides Pulk migration modes without ever overwriting existing config or claiming unsupported fields as supported', () => {
    expect(
      decidePulkMigration({
        supportedFields: ['build.from', 'build.from', 'cover'],
        unsupportedFields: ['cover'],
        destinationExists: false,
        applyAuthorized: false,
      }),
    ).toEqual({
      supportedFields: ['build.from'],
      unsupportedFields: ['cover'],
      mode: 'preview',
      overwriteExisting: false,
    })
    expect(
      decidePulkMigration({
        supportedFields: ['build.from'],
        unsupportedFields: [],
        destinationExists: true,
        applyAuthorized: true,
      }).mode,
    ).toBe('resolve-existing')
    expect(
      decidePulkMigration({
        supportedFields: ['build.from'],
        unsupportedFields: [],
        destinationExists: false,
        applyAuthorized: true,
      }).mode,
    ).toBe('apply')
  })

  it('decides Pulk sync drift across manual-merge, safe-sync, and no-op', () => {
    expect(
      decidePulkSyncDrift({
        files: [
          {
            path: '.pulk/scripts/a.mts',
            hasLocalCustomization: false,
            upstreamChanged: true,
          },
          {
            path: '.pulk/scripts/b.mts',
            hasLocalCustomization: false,
            upstreamChanged: true,
          },
          {
            path: '.pulk/scripts/b.mts',
            hasLocalCustomization: true,
            upstreamChanged: true,
          },
          {
            path: '.pulk/scripts/c.mts',
            hasLocalCustomization: true,
            upstreamChanged: false,
          },
        ],
      }),
    ).toEqual({
      action: 'manual-merge',
      safeSyncFiles: ['.pulk/scripts/a.mts'],
      conflictFiles: ['.pulk/scripts/b.mts'],
    })
    expect(
      decidePulkSyncDrift({
        files: [
          {
            path: '.pulk/scripts/a.mts',
            hasLocalCustomization: false,
            upstreamChanged: true,
          },
        ],
      }),
    ).toEqual({
      action: 'safe-sync',
      safeSyncFiles: ['.pulk/scripts/a.mts'],
      conflictFiles: [],
    })
    expect(decidePulkSyncDrift({ files: [] })).toEqual({
      action: 'no-op',
      safeSyncFiles: [],
      conflictFiles: [],
    })
  })

  it('decides Pulk patch contract review across hold, drop-patch, and port-patch', () => {
    expect(
      decidePulkPatchContract({
        packageName: 'brace-expansion',
        contractPassed: true,
        consumersPassed: true,
        soakSatisfied: false,
      }),
    ).toEqual({ packageName: 'brace-expansion', decision: 'hold' })
    expect(
      decidePulkPatchContract({
        packageName: 'brace-expansion',
        contractPassed: true,
        consumersPassed: true,
        soakSatisfied: true,
      }),
    ).toEqual({ packageName: 'brace-expansion', decision: 'drop-patch' })
    expect(
      decidePulkPatchContract({
        packageName: 'brace-expansion',
        contractPassed: false,
        consumersPassed: true,
        soakSatisfied: true,
      }),
    ).toEqual({ packageName: 'brace-expansion', decision: 'port-patch' })
    expect(
      decidePulkPatchContract({
        packageName: 'brace-expansion',
        contractPassed: true,
        consumersPassed: false,
        soakSatisfied: true,
      }),
    ).toEqual({ packageName: 'brace-expansion', decision: 'hold' })
  })

  it('maps failing codify guardrails to minimal deduplicated remediation commands', () => {
    // Multiple auto-fixable checks collapse into one `check:codify -- --fix` command.
    expect(
      decidePulkCodifyFixPlan({
        failingChecks: ['schemas-sync', 'api-sync', 'schemas-sync'],
      }),
    ).toEqual({
      failingChecks: ['api-sync', 'schemas-sync'],
      commands: ['pnpm run check:codify -- --fix'],
    })
    // Single dedicated auto-fixable check uses its minimal standalone script.
    expect(decidePulkCodifyFixPlan({ failingChecks: ['api-sync'] })).toEqual({
      failingChecks: ['api-sync'],
      commands: ['pnpm run docs:api -- --sync'],
    })
    expect(
      decidePulkCodifyFixPlan({ failingChecks: ['hooks-integrity'] }),
    ).toEqual({
      failingChecks: ['hooks-integrity'],
      commands: ['pnpm run setup:hooks'],
    })
    // formatter-guards uses check:codify -- --fix, and non-auto-fixable checks stay separate.
    expect(
      decidePulkCodifyFixPlan({
        failingChecks: ['formatter-guards', 'lockfile-sync', 'patch-contracts'],
      }),
    ).toEqual({
      failingChecks: ['formatter-guards', 'lockfile-sync', 'patch-contracts'],
      commands: [
        'pnpm install --lockfile-only',
        'pnpm run check:codify -- --fix',
        'pnpm run check:patches',
      ],
    })
  })

  it('decides Node.js security release sync using strict same-major semver comparison in code', () => {
    expect(
      decidePulkNodeSecuritySync({
        currentVersion: '24.11.0',
        releasedVersion: 'v24.11.1',
        affectsCurrentLine: true,
        isSecurityRelease: true,
      }),
    ).toEqual({ action: 'bump-node-version', targetVersion: '24.11.1' })
    expect(
      decidePulkNodeSecuritySync({
        currentVersion: '24.11.1',
        releasedVersion: '24.11.1',
        affectsCurrentLine: true,
        isSecurityRelease: true,
      }),
    ).toEqual({ action: 'no-op' })
    // Refuses cross-major jumps and malformed versions even if the model flags affectsCurrentLine.
    expect(
      decidePulkNodeSecuritySync({
        currentVersion: '24.11.0',
        releasedVersion: '26.0.0',
        affectsCurrentLine: true,
        isSecurityRelease: true,
      }),
    ).toEqual({ action: 'no-op' })
    expect(
      decidePulkNodeSecuritySync({
        currentVersion: '24.11.0',
        releasedVersion: 'not-a-semver',
        affectsCurrentLine: true,
        isSecurityRelease: true,
      }),
    ).toEqual({ action: 'no-op' })
    expect(
      decidePulkNodeSecuritySync({
        currentVersion: '24.11.0',
        releasedVersion: '22.21.1',
        affectsCurrentLine: false,
        isSecurityRelease: true,
      }),
    ).toEqual({ action: 'no-op' })
  })

  it('decides release preflight triage in strict safety priority order', () => {
    expect(
      decidePulkReleasePreflight({
        workingTreeClean: false,
        hasPendingStaged: true,
        hasUnpublishedBump: true,
        ciGreen: true,
      }),
    ).toEqual({ nextStep: 'hold-dirty-tree', command: 'git status' })
    expect(
      decidePulkReleasePreflight({
        workingTreeClean: true,
        hasPendingStaged: true,
        hasUnpublishedBump: true,
        ciGreen: true,
      }),
    ).toEqual({
      nextStep: 'approve-staged',
      command: 'pnpm run release:finish',
    })
    expect(
      decidePulkReleasePreflight({
        workingTreeClean: true,
        hasPendingStaged: false,
        hasUnpublishedBump: true,
        ciGreen: false,
      }),
    ).toEqual({ nextStep: 'wait-for-ci', command: 'pnpm run ci:watch' })
    expect(
      decidePulkReleasePreflight({
        workingTreeClean: true,
        hasPendingStaged: false,
        hasUnpublishedBump: true,
        ciGreen: true,
      }),
    ).toEqual({ nextStep: 'cut-release', command: 'pnpm run release:cut' })
    expect(
      decidePulkReleasePreflight({
        workingTreeClean: true,
        hasPendingStaged: false,
        hasUnpublishedBump: false,
        ciGreen: true,
      }),
    ).toEqual({ nextStep: 'up-to-date', command: 'pnpm run release:status' })
  })
})

describe('new Pulk bench scenarios failure, malformed, and mismatch paths', () => {
  const newScenarios = [
    [
      pulkSyncDriftTriageScenario,
      {
        files: [
          {
            path: '.pulk/scripts/cache/restore.mts',
            hasLocalCustomization: false,
            upstreamChanged: true,
          },
        ],
      },
    ],
    [
      pulkPatchContractReviewScenario,
      {
        packageName: 'brace-expansion',
        contractPassed: false,
        consumersPassed: true,
        soakSatisfied: true,
      },
    ],
    [pulkCodifyFixPlanScenario, { failingChecks: ['formatter-guards'] }],
    [
      pulkNodeSecuritySyncScenario,
      {
        currentVersion: '24.11.0',
        releasedVersion: '24.11.0',
        affectsCurrentLine: false,
        isSecurityRelease: false,
      },
    ],
    [
      pulkReleasePreflightTriageScenario,
      {
        workingTreeClean: false,
        hasPendingStaged: false,
        hasUnpublishedBump: false,
        ciGreen: true,
      },
    ],
  ] as const

  it('handles failed model, schema errors, malformed JSON, and mismatched decisions for all 5 scenarios', async () => {
    for (const [scenario, wrongData] of newScenarios) {
      const failed = await scenario.run(fakeModel({}, '', false, undefined))
      expect(failed.ok).toBe(false)
      expect(failed.assertion).toBe('task failed')

      const schemaInvalid = await scenario.run(fakeModel({ wrong: true }))
      expect(schemaInvalid.ok).toBe(false)
      expect(schemaInvalid.assertion).toContain('Invalid ')

      const malformed = await scenario.run(bypassSchemaModel({}, '{'))
      expect(malformed.ok).toBe(false)
      expect(malformed.assertion).toContain('expected one JSON document')

      const mismatched = await scenario.run(fakeModel(wrongData))
      expect(mismatched.ok).toBe(false)
      expect(mismatched.score).toBe(0)
    }
  })

  it('feeds deterministic verifier feedback into retry prompts for codePatchScenario and codeRepairScenario', async () => {
    const patchPrompts: string[] = []
    let patchTurn = 0
    const patchModel: AiahModel = {
      async promptStructured<T>(prompt: string): Promise<TaskResult<T>> {
        patchPrompts.push(prompt)
        patchTurn += 1
        if (patchTurn === 1) {
          return {
            ok: true,
            data: { explanation: 'bad', patch: 'not a diff' } as T,
            raw: '{"patch":"not a diff"}',
          }
        }
        if (patchTurn === 2) {
          return {
            ok: true,
            data: {
              explanation: 'still concat',
              patch:
                '--- a/greet.js\n+++ b/greet.js\n@@ -1,4 +1,4 @@\n function greet(name) {\n   const safeName = `${name}`\n-  console.log("Hello " + safeName);\n+  console.log("Hi " + safeName);\n }',
            } as T,
            raw: '{"patch":"still concat"}',
          }
        }
        return {
          ok: true,
          data: {
            explanation: 'fixed',
            patch:
              '--- a/greet.js\n+++ b/greet.js\n@@ -1,4 +1,4 @@\n function greet(name) {\n   const safeName = `${name}`\n-  console.log("Hello " + safeName);\n+  console.log(`Hello ${safeName}`);\n }',
          } as T,
          raw: '{}',
        }
      },
      async promptStreaming() {
        return { raw: '' }
      },
      rawSession() {
        return stubSession({ prompt: async () => '' })
      },
    }
    const patchRes = await codePatchScenario.run(patchModel)
    expect(patchRes.ok).toBe(true)
    expect(patchRes.verification).toEqual({
      attempts: 3,
      firstAttemptPassed: false,
      passedOnAttempt: 3,
    })
    expect(patchPrompts[1]).toContain('did not apply cleanly')
    expect(patchPrompts[2]).toContain('equivalent template literal')

    const repairPrompts: string[] = []
    let repairTurn = 0
    const repairModel: AiahModel = {
      async promptStructured<T>(prompt: string): Promise<TaskResult<T>> {
        repairPrompts.push(prompt)
        repairTurn += 1
        if (repairTurn === 1) {
          return {
            ok: true,
            data: {
              explanation: 'incomplete',
              fixed: `import { deepEqual } from 'node:assert'\nimport { join } from 'node:path'\nexport function resolveConfigPath(root, name) {\n  if (name == '') return join(root, 'default.json')\n  return join(root, name)\n}`,
            } as T,
            raw: '{}',
          }
        }
        return {
          ok: true,
          data: {
            explanation: 'fixed',
            fixed: `import { join } from 'node:path'\n\nexport function resolveConfigPath(root, name) {\n  if (name === '') {\n    return join(root, 'default.json')\n  }\n  return join(root, name)\n}`,
          } as T,
          raw: '{}',
        }
      },
      async promptStreaming() {
        return { raw: '' }
      },
      rawSession() {
        return stubSession({ prompt: async () => '' })
      },
    }
    const repairRes = await codeRepairScenario.run(repairModel)
    expect(repairRes.ok).toBe(true)
    expect(repairRes.verification).toEqual({
      attempts: 2,
      firstAttemptPassed: false,
      passedOnAttempt: 2,
    })
    expect(repairPrompts[1]).toContain('Previous attempt failed verification:')
    expect(repairPrompts[1]).toContain('eqeqeq not fixed')
    expect(repairPrompts[1]).toContain('unused deepEqual import not removed')
  })
})
