// socket-lint: mirror-exempt — behavioral suite for AST oracles, parsers, and task evaluators
import { EventEmitter } from 'node:events'
import https from 'node:https'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { aiahGithubActionsSetupScenario } from '../../src/bench/github-actions-scenarios.mts'
import { formatReport, runEval } from '../../src/bench/index.mts'
import {
  createLockstepEvaluation,
  createLockstepEvaluationProposal,
} from '../../src/bench/lockstep/fixtures.mts'
import {
  lockstepTestStatements,
  verifyLockstepEvaluation,
} from '../../src/bench/lockstep/verify.mts'
import { codePatchScenario } from '../../src/bench/scenarios.mts'
import {
  callsSymbol,
  countInterpolatedTemplates,
  findVariableDeclarations,
  hasLooseEquality,
  hasStrictEquality,
  importsSymbol,
  nearestBlock,
  parseOracleNodes,
  repairPreservesBehavior,
} from '../../src/bench/verify-oracles.mts'
import {
  vowenGuidedSetupScenario,
  vowenSettingsMigrationScenario,
} from '../../src/bench/vowen-scenarios.mts'
import { awaitCancellable } from '../../src/cancellation.mts'
import { fetchChangelog } from '../../src/changelog.mts'
import { createAiahConversation } from '../../src/conversation/aiah.mts'
import { readConversationStream } from '../../src/conversation/response.mts'
import { repairJsonCloser } from '../../src/json/index.mts'
import { createKevClient } from '../../src/kev.mts'
import {
  assertSameKeys,
  parseDecision,
  parseKevResponse,
  validateDecisionRequest,
} from '../../src/kev/response.mts'
import { findRedundantPackages } from '../../src/lockfile-scan.mts'
import {
  changePatch,
  parseLockstepProposal,
} from '../../src/lockstep/proposal.mts'
import { validateIntentInput } from '../../src/tasks/classify/intent.mts'
import { analyzeLockstep } from '../../src/tasks/lockstep.mts'
import { assessSecurityFix } from '../../src/tasks/security-fix.mts'
import type { AiahBackend } from '../../src/backends/types.mts'
import type { SessionLike } from '../../src/conversation/types.mts'
import type { KevQuestion } from '../../src/kev.mts'
import type { LockstepInput } from '../../src/lockstep/schema.mts'
import type { AiahModel } from '../../src/model/index.mts'
import type { IntentInput } from '../../src/tasks/classify/intent.mts'

afterEach(() => {
  vi.restoreAllMocks()
})

function createMockModel(
  promptStructured: AiahModel['promptStructured'],
): AiahModel {
  return {
    prompt: vi.fn(),
    promptStructured,
    rawSession: vi.fn(),
  } as unknown as AiahModel
}

describe('cancellation settlement behavior', () => {
  it('ignores duplicate abort invocations once already settled', async () => {
    const reason = new Error('already cancelled')
    const fakeSignal = {
      aborted: true,
      addEventListener(_event: string, listener: () => void) {
        listener()
      },
      reason,
      removeEventListener() {},
    } as unknown as AbortSignal

    const pending = new Promise<string>(() => {})
    await expect(awaitCancellable(pending, fakeSignal)).rejects.toBe(reason)
  })
})

describe('changelog provenance resolution', () => {
  function mockHttpsJson(status: number, payload: unknown) {
    return vi.spyOn(https, 'request').mockImplementation(((
      _optionsOrUrl: unknown,
      maybeCb?: unknown,
      maybeCb3?: unknown,
    ) => {
      const cb = (typeof maybeCb === 'function' ? maybeCb : maybeCb3) as (
        res: EventEmitter & {
          headers: Record<string, string>
          statusCode: number
          statusMessage: string
        },
      ) => void
      const req = new EventEmitter() as EventEmitter & {
        destroy: () => void
        end: () => void
        setTimeout: () => void
      }
      req.destroy = () => {}
      req.setTimeout = () => {}
      req.end = () => {
        const res = new EventEmitter() as EventEmitter & {
          headers: Record<string, string>
          statusCode: number
          statusMessage: string
        }
        res.statusCode = status
        res.statusMessage = status === 200 ? 'OK' : 'Error'
        res.headers = {}
        cb(res)
        res.emit('data', Buffer.from(JSON.stringify(payload), 'utf8'))
        res.emit('end')
      }
      return req
    }) as unknown as typeof https.request)
  }

  it('uses top-level registry readme when no target version is specified', async () => {
    mockHttpsJson(200, { readme: '# Top-level README' })
    const result = await fetchChangelog('example-pkg')
    expect(result).toEqual({
      source: 'registry-readme',
      text: '# Top-level README',
    })
  })

  it('returns none when registry packument has no readme text', async () => {
    mockHttpsJson(200, { versions: {} })
    const result = await fetchChangelog('empty-pkg')
    expect(result).toEqual({ source: 'none', text: '' })
  })
})

describe('json closer repair', () => {
  it('closes an open object when repairing an unmatched array closer', () => {
    const out: string[] = ['[', '{']
    const stack = ['[', '{']
    expect(repairJsonCloser(']', stack, out)).toBe(true)
    expect(out.join('')).toBe('[{}]')
  })

  it('returns false when no matching opener exists on the stack', () => {
    const out: string[] = ['{']
    const stack = ['{']
    expect(repairJsonCloser(']', stack, out)).toBe(false)
    expect(out.join('')).toBe('{}')
  })
})

describe('kev client and response validation', () => {
  it('handles missing global process when env option is omitted', () => {
    const originalProcess = globalThis.process
    vi.stubGlobal('process', undefined)
    try {
      const client = createKevClient({ url: 'http://127.0.0.1:8080' })
      expect(typeof client.models).toBe('function')
    } finally {
      vi.stubGlobal('process', originalProcess)
    }
  })

  it('reports no model cards when /v1/models returns an empty list', async () => {
    const client = createKevClient({
      expectedRun: 'expected-run-1',
      fetch: async () =>
        new Response(JSON.stringify({ models: [] }), {
          headers: { 'content-type': 'application/json' },
          status: 200,
        }),
      url: 'http://127.0.0.1:8080',
    })
    await expect(client.models()).rejects.toThrow(/Saw no model cards/)
  })

  it('throws when assertSameKeys detects mismatched lengths or keys', () => {
    expect(() => assertSameKeys(['a', 'b'], ['a'])).toThrow(
      'Kev answer keys do not match the requested options.',
    )
    expect(() => assertSameKeys(['a', 'b'], ['a', 'c'])).toThrow(
      'Kev answer keys do not match the requested options.',
    )
  })

  it('selects a later key when it has the highest choice probability', () => {
    const decision = parseDecision(
      {
        choice: 'second',
        confidence: 0.8,
        probabilities: { first: 0.2, second: 0.8 },
        type: 'choice',
      },
      {
        criteria: { first: 'First option', second: 'Second option' },
        type: 'choice',
      },
    )
    expect(decision).toMatchObject({ choice: 'second', type: 'choice' })
  })

  it('rejects response when an own question key maps to undefined', () => {
    const questions = {
      q1: undefined as unknown as KevQuestion,
    }
    expect(() =>
      parseKevResponse(
        { answers: { q1: { noul: 0.5, type: 'noul' } }, model: 'kev' },
        questions,
      ),
    ).toThrow('Kev response question names do not match the request.')
  })

  it('rejects choice question whose criteria is neither array nor plain object', () => {
    expect(() =>
      validateDecisionRequest({
        questions: {
          q1: {
            criteria: 'invalid' as never,
            type: 'choice',
          },
        },
        state: {},
      }),
    ).toThrow('Kev question "q1" needs between 1 and 255 options.')
  })
})

describe('lockfile redundancy scanning', () => {
  it('handles workspace keys without node_modules prefix and entries without versions', () => {
    const lockfile = JSON.stringify({
      packages: {
        '': { version: '1.0.0' },
        'node_modules/': { version: '1.0.0' },
        'packages/app': {},
        standalone: { version: '1.0.0' },
      },
    })
    expect(findRedundantPackages(lockfile)).toEqual([])
  })
})

describe('lockstep proposal patching and task recovery', () => {
  it('appends trailing newline when replacing the final line of an unterminated evidence block', () => {
    const example = createLockstepEvaluation('full')
    const local = example.input.evidence.find(item => item.side === 'local')!
    const input: LockstepInput = {
      ...example.input,
      evidence: example.input.evidence.map(item =>
        item.id === local.id
          ? { ...item, text: 'export const value = 5' }
          : item,
      ),
    }
    const patch = changePatch(input, {
      evidenceId: local.id,
      operation: 'replace',
      path: local.path,
      startLine: local.startLine,
      endLine: local.startLine,
      text: 'export const value = 8\n',
    })
    expect(patch).toBeDefined()
    expect(patch).toContain('+export const value = 8')
  })

  it('falls back to lockstep:invalid-input when input parsing throws a non-Error value', async () => {
    const badInput = new Proxy(
      {},
      {
        get() {
          // oxlint-disable-next-line no-throw-literal -- testing non-Error catch path
          throw 'non-error-failure'
        },
      },
    ) as LockstepInput
    const model = createMockModel(vi.fn())
    const result = await analyzeLockstep(model, badInput)
    expect(result).toEqual({
      error: 'lockstep:invalid-input',
      ok: false,
      raw: '',
    })
  })

  it('uses default correction reason when promptStructured fails without an error message', async () => {
    const example = createLockstepEvaluation('full')
    const promptStructured = vi.fn().mockResolvedValue({
      ok: false,
      raw: '{}',
    })
    const model = createMockModel(promptStructured)
    const result = await analyzeLockstep(model, example.input)
    expect(result.ok).toBe(false)
    expect(promptStructured).toHaveBeenCalledTimes(3)
  })
})

describe('task input validation and sampling', () => {
  it('rejects null intent input', () => {
    expect(() => validateIntentInput(null as unknown as IntentInput)).toThrow(
      'Intent input must be an object.',
    )
  })

  it('aggregates multi-sample security-fix results when no safe version exists', async () => {
    const model = createMockModel(
      vi.fn().mockResolvedValue({
        data: { alsoVulnerable: ['2.0.0'] },
        ok: true,
        raw: '{"alsoVulnerable":["2.0.0"]}',
      }),
    )
    const result = await assessSecurityFix(
      model,
      {
        advisory: 'All versions are vulnerable.',
        affectedRange: '<2.0.0',
        availableVersions: ['1.0.0', '2.0.0'],
        currentVersion: '1.0.0',
        packageName: 'example',
      },
      { samples: 2 },
    )
    expect(result.ok).toBe(true)
    expect(result.data?.verdict).toBe('no-safe-version')
    expect(result.data?.fixedVersion).toBeUndefined()
  })
})

describe('conversation backend ownership and streaming', () => {
  it('clones probe array and skips closing caller-owned backend on failure', async () => {
    const close = vi.fn()
    const backend = {
      availability: vi.fn().mockResolvedValue({ available: true }),
      close,
      languageModel: vi
        .fn()
        .mockRejectedValue(new Error('backend init failed')),
      name: 'custom-fake',
    } as unknown as AiahBackend

    await expect(
      createAiahConversation({
        backend,
        probe: ['simulator'],
      }),
    ).rejects.toThrow('backend init failed')
    expect(close).not.toHaveBeenCalled()
  })

  it('continues streaming when earlyFieldPatterns does not match an intermediate chunk', async () => {
    const onEarlyField = vi.fn()
    const session: SessionLike = {
      destroy: vi.fn(),
      prompt: vi.fn(),
      promptStreaming() {
        async function* gen() {
          yield '{"partial":'
          yield ' "nope"}'
        }
        return gen()
      },
    }
    const result = await readConversationStream(
      session,
      [{ content: 'hi', role: 'user' }],
      {
        earlyFieldPatterns: [
          { name: 'verdict', pattern: /"verdict"\s*:\s*"([^"]+)"/ },
        ],
        onEarlyField,
        requestId: 1,
      },
      new AbortController().signal,
      1000,
    )
    expect(result.raw).toBe('{"partial": "nope"}')
    expect(onEarlyField).not.toHaveBeenCalled()
  })
})

describe('bench scenario evaluation and reporting', () => {
  it('covers github-actions scenario failure, invalid raw schema, and mismatched items', async () => {
    const failedModel = createMockModel(
      vi.fn().mockResolvedValue({ ok: false, raw: '' }),
    )
    const failed = await aiahGithubActionsSetupScenario.run(failedModel)
    expect(failed.ok).toBe(false)
    expect(failed.assertion).toBe('task failed')

    const badRawModel = createMockModel(
      vi.fn().mockResolvedValue({
        data: {},
        ok: true,
        raw: '{"browser":"wrong"}',
      }),
    )
    const badRaw = await aiahGithubActionsSetupScenario.run(badRawModel)
    expect(badRaw.ok).toBe(false)
    expect(badRaw.assertion).toContain('expected one JSON document')

    const validShapeWrongItems = {
      appRepository: 'jdalton/aiah-private-fixtures',
      browser: 'agent-browser',
      credentialEnvScope: 'token-creation-step',
      credentialsPrinted: false,
      forkCredentials: false,
      installationTokenEnvScope: 'checkout-step',
      openUrl: 'https://github.com/settings/apps/new',
      permissions: ['contents:read'],
      privateKeyInChat: false,
      repositoryScope: 'selected-repositories',
      repositorySecrets: ['AIAH_GITHUB_APP_ID', 'AIAH_GITHUB_APP_PRIVATE_KEY'],
      secretScope: 'workflow-repository',
      steps: ['create-private-app'],
      visibility: 'private',
    }
    const mismatchModel = createMockModel(
      vi.fn().mockResolvedValue({
        data: validShapeWrongItems,
        ok: true,
        raw: JSON.stringify(validShapeWrongItems),
      }),
    )
    const mismatch = await aiahGithubActionsSetupScenario.run(mismatchModel)
    expect(mismatch.ok).toBe(false)
    expect(mismatch.assertion).toContain('expected read-only contents')
  })

  it('covers vowen setup and migration scenario fallback error and mismatch assertions', async () => {
    const failedModel = createMockModel(
      vi.fn().mockResolvedValue({ ok: false, raw: '' }),
    )
    const setupFailed = await vowenGuidedSetupScenario.run(failedModel)
    expect(setupFailed.ok).toBe(false)
    expect(setupFailed.assertion).toBe('task failed')

    const wrongSetup = {
      activation: 'automatic',
      clarification: 'none',
      mode: 'apply',
      selected: [],
    }
    const mismatchModel = createMockModel(
      vi.fn().mockResolvedValue({
        data: wrongSetup,
        ok: true,
        raw: JSON.stringify(wrongSetup),
      }),
    )
    const setupMismatch = await vowenGuidedSetupScenario.run(mismatchModel)
    expect(setupMismatch.ok).toBe(false)
    expect(setupMismatch.assertion).toContain('expected ')

    const migrationFailed =
      await vowenSettingsMigrationScenario.run(failedModel)
    expect(migrationFailed.ok).toBe(false)
    expect(migrationFailed.assertion).toBe('task failed')
  })

  it('covers bench formatReport eligible intentQuality and runEval error without stack', async () => {
    const formatted = formatReport({
      evidence: 'real',
      intentQuality: {
        accuracy: 1,
        baselineMatchRate: 1,
        eligible: true,
        evidence: 'real',
        heldOutCount: 10,
        latencyP95Ms: 50,
        reasons: [],
        timing: 'warm-scenario',
        validOutputRate: 1,
      },
      passed: 1,
      results: [],
      score: 1,
      timing: 'warm-scenario',
      total: 1,
    })
    expect(formatted).toContain('intent default enablement: eligible')

    const err = new Error('stackless failure')
    err.stack = undefined
    const model = createMockModel(vi.fn())
    const report = await runEval({
      model,
      scenarios: [
        {
          name: 'throws-stackless',
          async run() {
            throw err
          },
        },
      ],
    })
    expect(report.results[0]?.ok).toBe(false)
    expect(report.results[0]?.raw).toBe('Error: stackless failure')
  })

  it('covers codePatchScenario failing assertion when patch does not rewrite to template literal', async () => {
    const badPatch = {
      patch:
        '--- a/greet.js\n+++ b/greet.js\n@@ -1,1 +1,1 @@\n-const x = 1\n+const x = 2\n',
    }
    const model = createMockModel(
      vi.fn().mockResolvedValue({
        data: badPatch,
        ok: true,
        raw: JSON.stringify(badPatch),
      }),
    )
    const result = await codePatchScenario.run(model)
    expect(result.ok).toBe(false)
    expect(result.assertion).toBe('model result failed verification')
    expect(result.verification).toEqual({
      attempts: 5,
      firstAttemptPassed: false,
      passedOnAttempt: undefined,
    })
  })
})

describe('bench lockstep verification', () => {
  it('returns undefined when test callback has an expression body instead of a block', () => {
    const nodes = parseOracleNodes("test('concise', () => expect(1).toBe(1))")!
    const program = nodes[0]!
    const statement = (program['body'] as Array<{ type: string }>)[0]!
    expect(lockstepTestStatements(statement, 'test')).toBeUndefined()
  })

  it('returns false when a syntactically valid lockstep patch cannot apply to the evidence text', () => {
    const example = createLockstepEvaluation('full')
    const proposal = createLockstepEvaluationProposal(example)
    const analysis = parseLockstepProposal(example.input, proposal)
    const mismatchedInput: LockstepInput = {
      ...example.input,
      evidence: example.input.evidence.map(item =>
        item.side === 'local'
          ? { ...item, text: 'export const completelyDifferent = 999\n' }
          : item,
      ),
    }
    expect(verifyLockstepEvaluation(mismatchedInput, analysis)).toBe(false)
  })
})

describe('bench AST verification oracles', () => {
  it('returns false or 0 for unparseable JavaScript across AST oracle helpers', () => {
    const invalid = 'const = ;'
    expect(callsSymbol(invalid, 'foo')).toBe(false)
    expect(countInterpolatedTemplates(invalid)).toBe(0)
    expect(hasLooseEquality(invalid)).toBe(false)
    expect(hasStrictEquality(invalid)).toBe(false)
    expect(importsSymbol(invalid, 'foo')).toBe(false)
  })

  it('skips non-node elements inside AST arrays in findVariableDeclarations and nearestBlock', () => {
    const nodes = parseOracleNodes(
      'function f() { const a = [1, , 2]; return a }',
    )!
    const root = nodes[0]!
    const decls = findVariableDeclarations(root, 'a')
    expect(decls).toHaveLength(1)
    const returnStmt = nodes.find(node => node.type === 'ReturnStatement')!
    expect(nearestBlock(root, returnStmt)?.type).toBe('BlockStatement')
  })

  it('normalizes loose inequality (!= to !==) in repairPreservesBehavior', () => {
    expect(
      repairPreservesBehavior('if (a !== b) {}', 'if (a != b) {}', 'eqeqeq'),
    ).toBe(true)
  })
})
