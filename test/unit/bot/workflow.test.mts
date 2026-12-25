import { spawnSync } from 'node:child_process'
import {
  chmodSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readlinkSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'
import { parse as parseYaml } from 'yaml'
import { loadBotConfig } from '../../../scripts/bot/config.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))
const workflowPath = path.join(repoRoot, '.github/workflows/aiah-bot.yml')

interface WorkflowStep {
  id?: string
  name?: string
  uses?: string
  with?: Record<string, unknown>
  env?: Record<string, string>
  run?: string
  'working-directory'?: string
  if?: string
}

interface WorkflowJob {
  name?: string
  needs?: string | string[]
  if?: string
  'timeout-minutes'?: number
  permissions?: Record<string, string>
  outputs?: Record<string, string>
  strategy?: {
    'fail-fast'?: boolean
    matrix?: Record<string, unknown>
  }
  steps: WorkflowStep[]
}

interface WorkflowDoc {
  name: string
  on: Record<string, unknown>
  permissions: Record<string, string>
  concurrency: {
    group: string
    'cancel-in-progress': boolean
  }
  jobs: Record<string, WorkflowJob>
}

interface LocalCiWorkflowParser {
  getWorkflowTemplate(filePath: string): Promise<unknown>
  evaluateJobIf(
    expr: string,
    jobResults: Map<string, string>,
    needsCtx: Record<string, Record<string, string>>,
  ): boolean
  expandExpressions(
    value: string,
    repoPath: string,
    secrets: Record<string, string>,
    matrixContext?: Record<string, unknown>,
    needsContext?: Record<string, Record<string, string>>,
  ): string
}

async function loadLocalCiParser(): Promise<LocalCiWorkflowParser> {
  const req = createRequire(
    path.join(repoRoot, 'node_modules/run-local-ci/package.json'),
  )
  const resolved = req.resolve('./dist/workflow/workflow-parser.js')
  return (await import(
    pathToFileURL(resolved).href
  )) as unknown as LocalCiWorkflowParser
}

function stripGhaExpressions(script: string): string {
  return script.replaceAll(/\$\{\{[\s\S]*?\}\}/g, 'placeholder')
}

function evalMatrixChecks(
  parser: LocalCiWorkflowParser,
  matrixExpr: string,
  flatNeeds: Record<string, Record<string, string>>,
): unknown {
  const expanded = parser.expandExpressions(
    matrixExpr,
    repoRoot,
    {},
    undefined,
    flatNeeds,
  )
  return JSON.parse(expanded) as unknown
}

describe('aiah-bot GitHub Actions workflow', () => {
  const rawYaml = readFileSync(workflowPath, 'utf8')
  const doc = parseYaml(rawYaml) as WorkflowDoc
  const config = loadBotConfig(repoRoot)

  it('parses cleanly with both yaml and official @actions/workflow-parser via run-local-ci', async () => {
    const parser = await loadLocalCiParser()
    const template = await parser.getWorkflowTemplate(workflowPath)
    expect(template).toBeDefined()
    expect(Object.keys(doc.jobs)).toEqual([
      'gate',
      'plan-auto',
      'install',
      'checks',
      'plan-followup',
      'followup-check',
      'reply',
    ])
    expect(doc.concurrency['cancel-in-progress']).toBe(false)
    expect(doc.concurrency.group).toContain('github.event.issue.number')
    expect(doc.concurrency.group).toContain('github.event.pull_request.number')
    expect(doc.concurrency.group).toContain(
      'github.event.workflow_run.pull_requests[0].number',
    )
    expect(Object.keys(doc.on)).toEqual([
      'issue_comment',
      'pull_request_review',
      'pull_request_review_comment',
      'issues',
      'pull_request',
      'workflow_run',
    ])
    expect(doc.on['workflow_run']).toEqual({
      workflows: ['CI'],
      types: ['completed'],
    })
    expect(doc.jobs['gate']?.if).toContain(
      "github.event_name != 'workflow_run'",
    )
    expect(doc.jobs['gate']?.if).toContain(
      "github.event.workflow_run.conclusion == 'failure'",
    )
    expect(doc.jobs['gate']?.if).toContain(
      "github.event.workflow_run.event == 'pull_request'",
    )
    expect(doc.jobs['gate']?.permissions?.['checks']).toBe('read')
    expect(doc.jobs['reply']?.permissions?.['checks']).toBe('read')
  })

  it('evaluates job if-conditions and checks matrix expressions across all execution and failure paths', async () => {
    const parser = await loadLocalCiParser()
    const checksMatrixExpr = String(
      doc.jobs['checks']?.strategy?.matrix?.['check'],
    )

    const runScenario = (
      needsCtx: Record<
        string,
        { result: string; outputs: Record<string, string> }
      >,
    ) => {
      const results = new Map<string, string>(
        Object.entries(needsCtx).map(([k, v]) => [k, v.result]),
      )
      const flatNeeds: Record<string, Record<string, string>> = {}
      for (const [k, v] of Object.entries(needsCtx)) {
        flatNeeds[k] = { ...v.outputs, __result: v.result }
      }
      const evalJob = (jobName: string) =>
        parser.evaluateJobIf(doc.jobs[jobName]!.if ?? '', results, flatNeeds)
      return {
        planAuto: evalJob('plan-auto'),
        install: evalJob('install'),
        checks: evalJob('checks'),
        planFollowup: evalJob('plan-followup'),
        followupCheck: evalJob('followup-check'),
        reply: evalJob('reply'),
        matrix: evalMatrixChecks(parser, checksMatrixExpr, flatNeeds),
      }
    }

    // 1. Gate blocked (should_run=false): every downstream job skipped; matrix expression stays valid JSON.
    const blocked = runScenario({
      gate: {
        result: 'success',
        outputs: {
          should_run: 'false',
          checks_mode: 'none',
          checks_json: '[]',
        },
      },
      'plan-auto': { result: 'skipped', outputs: {} },
      install: { result: 'skipped', outputs: {} },
      checks: { result: 'skipped', outputs: {} },
      'plan-followup': { result: 'skipped', outputs: {} },
      'followup-check': { result: 'skipped', outputs: {} },
    })
    expect(blocked).toEqual({
      planAuto: false,
      install: false,
      checks: false,
      planFollowup: false,
      followupCheck: false,
      reply: false,
      matrix: [],
    })

    // 2. Question/review (checks_mode=none): only reply runs after gate.
    const question = runScenario({
      gate: {
        result: 'success',
        outputs: { should_run: 'true', checks_mode: 'none', checks_json: '[]' },
      },
      'plan-auto': { result: 'skipped', outputs: {} },
      install: { result: 'skipped', outputs: {} },
      checks: { result: 'skipped', outputs: {} },
      'plan-followup': { result: 'skipped', outputs: {} },
      'followup-check': { result: 'skipped', outputs: {} },
    })
    expect(question).toEqual({
      planAuto: false,
      install: false,
      checks: false,
      planFollowup: false,
      followupCheck: false,
      reply: true,
      matrix: [],
    })

    // 3. Named check (/aiah run lint): install + checks + reply run; auto planners skipped.
    const namedCheck = [{ name: 'lint', flags: [] }]
    const named = runScenario({
      gate: {
        result: 'success',
        outputs: {
          should_run: 'true',
          checks_mode: 'named',
          checks_json: JSON.stringify(namedCheck),
        },
      },
      'plan-auto': { result: 'skipped', outputs: {} },
      install: { result: 'success', outputs: {} },
      checks: { result: 'success', outputs: {} },
      'plan-followup': { result: 'skipped', outputs: {} },
      'followup-check': { result: 'skipped', outputs: {} },
    })
    expect(named).toEqual({
      planAuto: false,
      install: true,
      checks: true,
      planFollowup: false,
      followupCheck: false,
      reply: true,
      matrix: namedCheck,
    })

    // 4. Auto checks with follow-up: all jobs run and checks matrix receives planned checks.
    const autoChecks = [
      { name: 'lint', flags: [] },
      { name: 'typecheck', flags: [] },
    ]
    const auto = runScenario({
      gate: {
        result: 'success',
        outputs: { should_run: 'true', checks_mode: 'auto', checks_json: '[]' },
      },
      'plan-auto': {
        result: 'success',
        outputs: {
          checks: JSON.stringify(autoChecks),
          has_checks: 'true',
        },
      },
      install: { result: 'success', outputs: {} },
      checks: { result: 'success', outputs: {} },
      'plan-followup': {
        result: 'success',
        outputs: {
          followup: JSON.stringify({ name: 'build', flags: [] }),
          has_followup: 'true',
        },
      },
      'followup-check': { result: 'success', outputs: {} },
    })
    expect(auto).toEqual({
      planAuto: true,
      install: true,
      checks: true,
      planFollowup: true,
      followupCheck: true,
      reply: true,
      matrix: autoChecks,
    })

    // 5. Failed install or failed plan-auto: checks skipped, reply STILL runs to patch progress comment.
    const failedInstall = runScenario({
      gate: {
        result: 'success',
        outputs: {
          should_run: 'true',
          checks_mode: 'named',
          checks_json: JSON.stringify(namedCheck),
        },
      },
      'plan-auto': { result: 'skipped', outputs: {} },
      install: { result: 'failure', outputs: {} },
      checks: { result: 'skipped', outputs: {} },
      'plan-followup': { result: 'skipped', outputs: {} },
      'followup-check': { result: 'skipped', outputs: {} },
    })
    expect(failedInstall.checks).toBe(false)
    expect(failedInstall.reply).toBe(true)

    // 6. Failed gate (empty outputs): nothing downstream runs and matrix expression still evaluates safely to [].
    const failedGate = runScenario({
      gate: { result: 'failure', outputs: {} },
      'plan-auto': { result: 'skipped', outputs: {} },
      install: { result: 'skipped', outputs: {} },
      checks: { result: 'skipped', outputs: {} },
      'plan-followup': { result: 'skipped', outputs: {} },
      'followup-check': { result: 'skipped', outputs: {} },
    })
    expect(failedGate.reply).toBe(false)
    expect(failedGate.checks).toBe(false)
    expect(failedGate.matrix).toEqual([])
  })

  it('enforces trusted-only checkouts and credential isolation on PR check jobs', () => {
    const trustedOnlyJobs = ['gate', 'plan-auto', 'plan-followup', 'reply']
    for (const jobName of trustedOnlyJobs) {
      for (const step of doc.jobs[jobName]!.steps) {
        if (step.uses?.startsWith('actions/checkout@')) {
          expect(
            step.with?.['ref'],
            `${jobName} must only check out trusted default_branch`,
          ).toBe('${{ github.event.repository.default_branch }}')
          expect(step.with?.['persist-credentials']).toBe(false)
        }
      }
    }
    // Reply job restores trusted default-branch tools via setup-project for Pullfrog verification on PR reviews.
    const replySetupProject = doc.jobs['reply']!.steps.find(
      s => s.uses === './.github/actions/setup-project',
    )
    expect(replySetupProject).toMatchObject({
      with: { mode: 'full', pnpm: 'false' },
    })
    expect(replySetupProject!.if).toContain("mode == 'auto-review'")

    const requiredBlankedEnv = [
      'GITHUB_TOKEN',
      'GH_TOKEN',
      'GITHUB_ENV',
      'GITHUB_PATH',
      'GITHUB_OUTPUT',
      'GITHUB_STATE',
      'GITHUB_STEP_SUMMARY',
      'ACTIONS_RUNTIME_TOKEN',
      'ACTIONS_RUNTIME_URL',
      'ACTIONS_RESULTS_URL',
      'ACTIONS_CACHE_MODE',
      'ACTIONS_ID_TOKEN_REQUEST_TOKEN',
      'ACTIONS_ID_TOKEN_REQUEST_URL',
    ]
    for (const jobName of ['install', 'checks', 'followup-check']) {
      const job = doc.jobs[jobName]!
      expect(
        job.permissions,
        `${jobName} must only have contents: read`,
      ).toEqual({ contents: 'read' })
      const prSteps = job.steps.filter(
        s => s['working-directory'] === '_pr-worktree',
      )
      expect(prSteps.length).toBeGreaterThan(0)
      for (const step of prSteps) {
        for (const envKey of requiredBlankedEnv) {
          expect(
            step.env?.[envKey],
            `${jobName} step "${step.name}" must blank ${envKey}`,
          ).toBe('')
        }
        expect(step.env?.['pnpm_config_enable_global_virtual_store']).toBe(
          'false',
        )
        expect(step.env?.['pnpm_config_verify_deps_before_run']).toBe('false')
        expect(step.run ?? '').not.toMatch(/\bnpm install\b/)
      }
    }
  })

  it('mints the aiah-bot GitHub App token in gate and reply with fork-PR guard and fallback', () => {
    for (const jobName of ['gate', 'reply'] as const) {
      const steps = doc.jobs[jobName]!.steps
      const mintIdx = steps.findIndex(s => s.id === 'bot-app')
      expect(
        mintIdx,
        `${jobName} must mint aiah-bot App token`,
      ).toBeGreaterThan(-1)
      const mintStep = steps[mintIdx]!
      expect(mintStep.uses).toMatch(
        /^actions\/create-github-app-token@[a-f0-9]{40}$/,
      )
      expect(mintStep.if).toContain("vars.AIAH_BOT_APP_ID != ''")
      expect(mintStep.if).toContain('github.event.pull_request == null')
      expect(mintStep.if).toContain(
        'github.event.pull_request.head.repo.full_name == github.repository',
      )
      expect(mintStep.if).toContain('github.event.workflow_run == null')
      expect(mintStep.if).toContain(
        'github.event.workflow_run.head_repository.full_name == github.repository',
      )
      expect(mintStep.with).toMatchObject({
        'client-id': '${{ vars.AIAH_BOT_APP_ID }}',
        'private-key': '${{ secrets.AIAH_BOT_PRIVATE_KEY }}',
        'permission-contents': 'read',
        'permission-issues': 'write',
        'permission-metadata': 'read',
        'permission-pull-requests': 'write',
      })
      if (jobName === 'reply') {
        expect(mintStep.with?.['permission-actions']).toBe('read')
        const gemmaIdx = steps.findIndex(s => s.id === 'gemma')
        expect(mintIdx).toBeLessThan(gemmaIdx)
      }
    }
    const gateStep = doc.jobs['gate']!.steps.find(s => s.id === 'gate')
    expect(gateStep?.env?.['AIAH_BOT_TOKEN']).toBe(
      '${{ steps.bot-app.outputs.token }}',
    )
    expect(gateStep?.env?.['GH_TOKEN']).toBe('${{ github.token }}')
    const replySteps = doc.jobs['reply']!.steps.filter(
      s =>
        s.run?.includes('bot-workflow.mts reply') ||
        s.run?.includes('bot-workflow.mts reply-fail'),
    )
    expect(replySteps).toHaveLength(2)
    for (const step of replySteps) {
      expect(step.env?.['AIAH_BOT_TOKEN']).toBe(
        '${{ steps.bot-app.outputs.token }}',
      )
      expect(step.env?.['GH_TOKEN']).toBe('${{ github.token }}')
    }
  })

  it('reuses shared pnpm tool, gives timeout margin, SHA-pins actions, and passes bash -n', () => {
    for (const jobName of ['checks', 'followup-check']) {
      const job = doc.jobs[jobName]!
      expect(job['timeout-minutes']).toBeGreaterThan(
        config.checks.timeoutMinutes,
      )
      for (const step of job.steps) {
        expect(
          step.run ?? '',
          `${jobName} must not reinstall pnpm per check job`,
        ).not.toMatch(/\bnpm install\b/)
      }
    }

    for (const [jobName, job] of Object.entries(doc.jobs)) {
      for (const step of job.steps) {
        if (step.uses && !step.uses.startsWith('./')) {
          expect(
            step.uses,
            `${jobName} action "${step.uses}" must be SHA-pinned`,
          ).toMatch(/@[a-f0-9]{40}$/)
        }
        if (step.run) {
          const check = spawnSync(
            'bash',
            ['-n', '-c', stripGhaExpressions(step.run)],
            { encoding: 'utf8' },
          )
          expect(
            check.status,
            `${jobName} step "${step.name ?? '(unnamed)'}" bash -n failed: ${check.stderr}`,
          ).toBe(0)
        }
      }
    }
  })

  it('uploads flat tar names via pulk multi-path artifact client and preserves pnpm-tool symlinks across tar round-trip', async () => {
    const artifactClient = (await import(
      pathToFileURL(path.join(repoRoot, '.pulk/scripts/artifact/client.mts'))
        .href
    )) as {
      collectZipEntries(paths: readonly string[]): Array<{ name: string }>
    }
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-tar-'))
    try {
      // Simulate install job creating pnpm-tool with symlinked .bin/pnpm and archiving both tars.
      const binTarget = path.join(
        tmp,
        'pnpm-tool/node_modules/pnpm/bin/pnpm.cjs',
      )
      const binDir = path.join(tmp, 'pnpm-tool/node_modules/.bin')
      mkdirSync(path.dirname(binTarget), { recursive: true })
      mkdirSync(binDir, { recursive: true })
      writeFileSync(binTarget, '#!/usr/bin/env node\nconsole.log("12.12.0")\n')
      chmodSync(binTarget, 0o755)
      symlinkSync('../pnpm/bin/pnpm.cjs', path.join(binDir, 'pnpm'))

      const pnpmTar = path.join(tmp, 'aiah-bot-pnpm-tool.tar')
      const nmTar = path.join(tmp, 'aiah-bot-node-modules.tar')
      const tarCreate = spawnSync(
        'tar',
        ['-cf', pnpmTar, '-C', tmp, 'pnpm-tool'],
        { encoding: 'utf8' },
      )
      expect(tarCreate.status).toBe(0)
      writeFileSync(nmTar, 'placeholder-node-modules-tar', 'utf8')

      // Verify pulk/upload-artifact multi-path collectZipEntries places both tars at flat root names.
      const zipEntries = artifactClient.collectZipEntries([nmTar, pnpmTar])
      expect(zipEntries.map(e => e.name).toSorted()).toEqual([
        'aiah-bot-node-modules.tar',
        'aiah-bot-pnpm-tool.tar',
      ])

      // Verify extracting aiah-bot-pnpm-tool.tar in a separate job directory preserves the .bin/pnpm symlink.
      const extractDir = path.join(tmp, 'check-job-temp')
      mkdirSync(extractDir, { recursive: true })
      const tarExtract = spawnSync('tar', ['-xf', pnpmTar, '-C', extractDir], {
        encoding: 'utf8',
      })
      expect(tarExtract.status).toBe(0)
      const extractedLink = path.join(
        extractDir,
        'pnpm-tool/node_modules/.bin/pnpm',
      )
      expect(lstatSync(extractedLink).isSymbolicLink()).toBe(true)
      expect(readlinkSync(extractedLink)).toBe('../pnpm/bin/pnpm.cjs')
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })
})
