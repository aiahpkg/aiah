import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { runMainAsync } from '../../../scripts/_shared/cli.mts'
import {
  aggregateMedianMetrics,
  findLedgerMatch,
  readMetalAbLedger,
  runMetalAb,
  selectComparableHeadSamples,
  writeMetalAbLedger,
} from '../../../scripts/boot/metal/ci.mts'
import { runBotE2e } from '../../../scripts/bot/e2e.mts'
import {
  loadScriptRecipes,
  runScriptRecipe,
} from '../../../scripts/catalog.mts'
import {
  applyCodifyFixes,
  checkPatchContracts,
  checkShellScriptsAudit,
  checkSiblingIsaParity,
  checkThinWorkflows,
  MAX_WORKFLOW_RUN_STEP_LINES,
  runCodifyChecks,
  SIBLING_ISA_ALLOWLIST,
} from '../../../scripts/check/codify.mts'
import { checkMutatesFalseHonesty } from '../../../scripts/check/codify-extra.mts'
import { runCiWatch } from '../../../scripts/ci/watch.mts'
import { syncApiDocs } from '../../../scripts/docs-api.mts'
import { REPO_ROOT } from '../../../scripts/paths/root.mts'
import { runReleaseFinish } from '../../../scripts/release-finish.mts'
import { runSetupBrew } from '../../../scripts/setup-brew.mts'
import {
  extractPatchedPackageName,
  verifyInstalledPatchContracts,
} from '../../../scripts/update/check-brace-expansion.mts'
import { findUpstreamVowenFile, runVowenDiff } from '../../../scripts/vowen.mts'

const tempDirs: string[] = []

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  vi.restoreAllMocks()
  process.exitCode = undefined
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('Wave A: executable recipes, operational scripts, and orphan wiring', () => {
  it('places publish:npm between npm:approve and release:github in finish-release-after-2fa and runs recipes safely', () => {
    const recipes = loadScriptRecipes(REPO_ROOT)
    const finish = recipes.find(r => r.id === 'finish-release-after-2fa')
    expect(finish).toBeDefined()
    const ids = finish!.steps.map(s => s.scriptId)
    expect(ids.indexOf('npm:approve')).toBeGreaterThanOrEqual(0)
    expect(ids.indexOf('publish:npm')).toBe(ids.indexOf('npm:approve') + 1)
    expect(ids.indexOf('release:github')).toBe(ids.indexOf('publish:npm') + 1)

    const dryReport = runScriptRecipe('finish-release-after-2fa', {
      root: REPO_ROOT,
      dryRun: true,
    })
    expect(dryReport.ok).toBe(true)
    expect(dryReport.dryRun).toBe(true)
    expect(dryReport.steps).toHaveLength(finish!.steps.length)

    const executed: string[][] = []
    const liveReport = runScriptRecipe('audit-patches', {
      root: REPO_ROOT,
      dryRun: false,
      execStep: args => {
        executed.push([...args])
        return { exitCode: executed.length === 1 ? 0 : 1, error: 'boom' }
      },
    })
    expect(liveReport.ok).toBe(false)
    expect(executed).toHaveLength(2)
    expect(liveReport.steps[0]?.ok).toBe(true)
    expect(liveReport.steps[1]?.ok).toBe(false)

    // Placeholder commands must fail fast in non-dry-run mode.
    const placeholderReport = runScriptRecipe('scaffold-codify-rule', {
      root: REPO_ROOT,
      dryRun: false,
      execStep: () => ({ exitCode: 0 }),
    })
    expect(placeholderReport.ok).toBe(false)
    expect(placeholderReport.errors[0]).toContain('<check-id>')

    expect(() =>
      runScriptRecipe('no-such-recipe', { root: REPO_ROOT }),
    ).toThrow(/Unknown recipe/)
  })

  it('watches CI runs cleanly across dry-run, pass, fail, and no-runs verdicts', async () => {
    const dry = await runCiWatch({
      dryRun: true,
      branch: 'main',
      sha: 'a'.repeat(40),
    })
    expect(dry.ok).toBe(true)
    expect(dry.verdict).toBe('dry-run')

    const pass = await runCiWatch(
      {
        repo: 'aiahpkg/aiah',
        branch: 'main',
        sha: 'b'.repeat(40),
        waitAppearSec: 0,
      },
      {
        runCmd: (_cmd, args) => {
          if (args[1] === 'list') {
            return JSON.stringify([
              {
                databaseId: 101,
                name: 'CI',
                workflowName: 'CI',
                status: 'in_progress',
                conclusion: null,
                url: 'https://github.com/aiahpkg/aiah/actions/runs/101',
              },
            ])
          }
          if (args[1] === 'view') {
            return JSON.stringify({
              databaseId: 101,
              name: 'CI',
              workflowName: 'CI',
              status: 'completed',
              conclusion: 'success',
              url: 'https://github.com/aiahpkg/aiah/actions/runs/101',
            })
          }
          return ''
        },
      },
    )
    expect(pass.ok).toBe(true)
    expect(pass.verdict).toBe('pass')
    expect(pass.runs).toHaveLength(1)

    const noRuns = await runCiWatch(
      {
        repo: 'aiahpkg/aiah',
        branch: 'main',
        sha: 'c'.repeat(40),
        waitAppearSec: 0,
      },
      { runCmd: () => '[]' },
    )
    expect(noRuns.ok).toBe(false)
    expect(noRuns.verdict).toBe('no-runs')

    // Detached HEAD must omit --branch so gh run list --commit still finds runs.
    const detachedArgs: string[][] = []
    const detached = await runCiWatch(
      {
        repo: 'aiahpkg/aiah',
        waitAppearSec: 0,
      },
      {
        runCmd: (cmd, args) => {
          if (cmd === 'git' && args.includes('--abbrev-ref')) {
            return 'HEAD'
          }
          if (cmd === 'git') {
            return 'd'.repeat(40)
          }
          detachedArgs.push([...args])
          if (args[1] === 'list') {
            return JSON.stringify([
              {
                databaseId: 202,
                name: 'CI',
                workflowName: 'CI',
                status: 'completed',
                conclusion: 'success',
                url: 'https://github.com/aiahpkg/aiah/actions/runs/202',
              },
            ])
          }
          return ''
        },
      },
    )
    expect(detached.ok).toBe(true)
    expect(detachedArgs[0]).not.toContain('--branch')
    expect(detachedArgs[0]).toContain('--commit')
  })

  it('orchestrates release:finish with skip flags and fail-fast handling', () => {
    const dry = runReleaseFinish({ dryRun: true, tag: 'v0.2.4' })
    expect(dry.ok).toBe(true)
    expect(dry.steps.map(s => s.id)).toEqual([
      'npm:staged',
      'npm:approve',
      'publish:npm',
      'release:github',
      'publish:brew',
      'check:npm-smoke',
    ])

    const ran: string[] = []
    const partial = runReleaseFinish(
      { tag: 'v0.2.4', skipApprove: true, skipBrew: true },
      {
        execStep: step => {
          ran.push(step.id)
          return { exitCode: 0 }
        },
      },
    )
    expect(partial.ok).toBe(true)
    expect(ran).toEqual([
      'npm:staged',
      'publish:npm',
      'release:github',
      'check:npm-smoke',
    ])

    const failed = runReleaseFinish(
      { tag: 'v0.2.4', skipApprove: true },
      {
        execStep: step => ({
          exitCode: step.id === 'publish:npm' ? 1 : 0,
          error: step.id === 'publish:npm' ? '2FA pending' : undefined,
        }),
      },
    )
    expect(failed.ok).toBe(false)
    expect(failed.steps.map(s => s.id)).toEqual(['npm:staged', 'publish:npm'])
  })

  it('audits and optionally bootstraps Homebrew tap prerequisites via setup:brew', () => {
    const dry = runSetupBrew({ dryRun: true, root: REPO_ROOT })
    expect(dry.ok).toBe(true)
    expect(dry.verdict).toBe('dry-run')

    const created: string[] = []
    const applied = runSetupBrew(
      { apply: true, root: REPO_ROOT },
      {
        runCmd: (_cmd, args) => {
          const joined = args.join(' ')
          if (joined.startsWith('repo view')) {
            throw new Error('404')
          }
          if (joined.startsWith('repo create')) {
            created.push('tap')
            return ''
          }
          if (
            joined.includes('environments/publish-brew') &&
            !args.includes('PUT')
          ) {
            throw new Error('404')
          }
          if (joined.includes('contents/README.md')) {
            created.push('readme')
            return ''
          }
          if (args.includes('PUT')) {
            created.push('env')
            return ''
          }
          if (joined.startsWith('secret list')) {
            return JSON.stringify([{ name: 'VOWEN_PR_APP_PRIVATE_KEY' }])
          }
          if (joined.startsWith('variable list')) {
            return JSON.stringify([{ name: 'VOWEN_PR_CLIENT_ID' }])
          }
          return '[]'
        },
      },
    )
    expect(applied.ok).toBe(true)
    expect(applied.appInstallUrl).toBe(
      'https://github.com/organizations/aiahpkg/settings/installations',
    )
    expect(created).toEqual(['tap', 'readme', 'env'])

    // Missing publish-brew environment must not abort repo-level credential checks,
    // and env-scoped variables must also be checked.
    const missingEnvCheck = runSetupBrew(
      { apply: false, root: REPO_ROOT },
      {
        runCmd: (_cmd, args) => {
          const joined = args.join(' ')
          if (joined.startsWith('repo view')) {
            return '{"nameWithOwner":"aiahpkg/homebrew-tap"}'
          }
          if (joined.includes('environments/publish-brew')) {
            throw new Error('404')
          }
          if (args.includes('--env')) {
            throw new Error('404 environment not found')
          }
          if (joined.startsWith('secret list')) {
            return JSON.stringify([{ name: 'AIAH_PR_BOT_PRIVATE_KEY' }])
          }
          if (joined.startsWith('variable list')) {
            return JSON.stringify([{ name: 'AIAH_PR_BOT_APP_ID' }])
          }
          return '[]'
        },
      },
    )
    expect(
      missingEnvCheck.checks.find(c => c.id === 'app-credentials')?.ok,
    ).toBe(true)
    expect(
      missingEnvCheck.checks.find(c => c.id === 'github-environment')?.ok,
    ).toBe(false)

    // Empty tap repository (no default branch yet) must fail tap-repo check with actionable guidance.
    const emptyTapCheck = runSetupBrew(
      { apply: false, root: REPO_ROOT },
      {
        runCmd: (_cmd, args) => {
          const joined = args.join(' ')
          if (joined.startsWith('repo view')) {
            return JSON.stringify({
              nameWithOwner: 'aiahpkg/homebrew-tap',
              isEmpty: true,
              defaultBranchRef: { name: '' },
            })
          }
          if (joined.includes('environments/publish-brew')) {
            return '{}'
          }
          if (joined.startsWith('secret list')) {
            return JSON.stringify([{ name: 'AIAH_PR_BOT_PRIVATE_KEY' }])
          }
          if (joined.startsWith('variable list')) {
            return JSON.stringify([{ name: 'AIAH_PR_BOT_APP_ID' }])
          }
          return '[]'
        },
      },
    )
    expect(emptyTapCheck.ok).toBe(false)
    const tapCheck = emptyTapCheck.checks.find(c => c.id === 'tap-repo')
    expect(tapCheck?.ok).toBe(false)
    expect(tapCheck?.detail).toContain('is empty')
    expect(tapCheck?.detail).toContain('--mode push')
  })

  it('supports bot:e2e --auto-review without posting a trigger comment and cleans up', async () => {
    const dry = await runBotE2e({
      autoReview: true,
      dryRun: true,
      root: REPO_ROOT,
    })
    expect(dry.ok).toBe(true)
    expect(dry.mode).toBe('auto-review')

    const calls: string[] = []
    let listedRuns = 0
    const mockApiResponse = (target: string): string => {
      if (target.includes('/git/ref/heads/')) {
        return 'a'.repeat(40)
      }
      if (target.includes('/git/commits/')) {
        return 'b'.repeat(40)
      }
      if (target.endsWith('/git/commits')) {
        return 'c'.repeat(40)
      }
      if (target.endsWith('/comments')) {
        return JSON.stringify([
          {
            body: '<!-- aiah-bot-reply:501:head:mode=auto-review -->\nLooks good!\n<!-- aiah-proof:verified -->\n0-ULP verified · sha256:0123456789ab',
            user: { login: 'github-actions[bot]' },
          },
        ])
      }
      return ''
    }
    const mockAutoReviewCmd = (
      _cmd: string,
      args: readonly string[],
    ): string => {
      calls.push(args.join(' '))
      const target = args[1] ?? ''
      if (args[0] === 'api') {
        return mockApiResponse(target)
      }
      if (args[0] === 'pr' && target === 'create') {
        expect(args).not.toContain('--draft')
        return 'https://github.com/aiahpkg/aiah/pull/999'
      }
      if (args[0] === 'run' && target === 'list') {
        expect(args).toContain('pull_request')
        listedRuns += 1
        return JSON.stringify([
          {
            databaseId: listedRuns === 1 ? 500 : 501,
            createdAt:
              listedRuns === 1
                ? '2026-01-01T00:00:00Z'
                : '2026-12-18T00:00:00Z',
            event: 'pull_request',
          },
        ])
      }
      return ''
    }
    const live = await runBotE2e(
      { autoReview: true, repo: 'aiahpkg/aiah', root: REPO_ROOT },
      { sleep: async () => {}, runCmd: mockAutoReviewCmd },
    )
    expect(live.ok).toBe(true)
    expect(live.mode).toBe('auto-review')
    expect(live.runId).toBe(501)
    expect(live.cleanedUp).toBe(true)
    expect(calls.some(c => c.startsWith('pr comment'))).toBe(false)
  })

  it('detects Vowen script drift via runVowenDiff and verifies patch contracts', async () => {
    const tmp = makeTempDir('aiah-vowen-diff-')
    const repo = path.join(tmp, 'repo')
    const vowen = path.join(tmp, 'vowen')
    mkdirSync(path.join(repo, '.vowen/scripts/foo'), { recursive: true })
    mkdirSync(path.join(vowen, 'scripts/foo'), { recursive: true })
    writeFileSync(
      path.join(repo, '.vowen/scripts/foo/bar.mts'),
      'export const x = 1\n',
    )
    writeFileSync(
      path.join(vowen, 'scripts/foo/bar.mts'),
      'export const x = 2\n',
    )

    const drifted = runVowenDiff({ root: repo, vowenRoot: vowen })
    expect(drifted.ok).toBe(false)
    expect(drifted.verdict).toBe('drifted')
    expect(drifted.comparedFiles).toBe(1)
    expect(drifted.driftedFiles).toEqual(['.vowen/scripts/foo/bar.mts'])

    // Catalog manifest.json + packages/ fallback + direct .vowen/scripts/ mirror mapping.
    const pkgRepo = path.join(tmp, 'pkg-repo')
    const pkgVowen = path.join(tmp, 'pkg-vowen')
    mkdirSync(path.join(pkgRepo, '.vowen/scripts/repository'), {
      recursive: true,
    })
    mkdirSync(path.join(pkgRepo, '.vowen/scripts/coverage'), {
      recursive: true,
    })
    mkdirSync(path.join(pkgRepo, '.vowen/scripts/publish'), {
      recursive: true,
    })
    mkdirSync(path.join(pkgRepo, '.vowen/scripts/cache'), { recursive: true })
    mkdirSync(path.join(pkgVowen, 'src/vowen/catalog'), { recursive: true })
    mkdirSync(path.join(pkgVowen, 'packages/check/repo'), { recursive: true })
    mkdirSync(path.join(pkgVowen, 'packages/check/coverage'), {
      recursive: true,
    })
    mkdirSync(path.join(pkgVowen, 'packages/ship/scripts'), {
      recursive: true,
    })
    mkdirSync(path.join(pkgVowen, '.vowen/scripts/cache'), { recursive: true })
    writeFileSync(
      path.join(pkgVowen, 'src/vowen/catalog/manifest.json'),
      JSON.stringify({
        entries: [
          {
            files: {
              'packages/check/repo/commands.mts':
                '.vowen/scripts/repository/commands.mts',
            },
          },
        ],
      }),
    )
    writeFileSync(
      path.join(pkgRepo, '.vowen/scripts/repository/commands.mts'),
      'export const a = 1\n',
    )
    writeFileSync(
      path.join(pkgVowen, 'packages/check/repo/commands.mts'),
      'export const a = 1\n',
    )
    writeFileSync(
      path.join(pkgRepo, '.vowen/scripts/coverage/badge.mts'),
      'export const b = 1\n',
    )
    writeFileSync(
      path.join(pkgVowen, 'packages/check/coverage/badge.mts'),
      'export const b = 1\n',
    )
    writeFileSync(
      path.join(pkgRepo, '.vowen/scripts/publish/npm.mts'),
      'export const c = 1\n',
    )
    writeFileSync(
      path.join(pkgVowen, 'packages/ship/scripts/publish-npm.mts'),
      'export const c = 2\n',
    )
    writeFileSync(
      path.join(pkgRepo, '.vowen/scripts/cache/client.mts'),
      'export const d = 1\n',
    )
    writeFileSync(
      path.join(pkgVowen, '.vowen/scripts/cache/client.mts'),
      'export const d = 1\n',
    )

    const mapped = runVowenDiff({ root: pkgRepo, vowenRoot: pkgVowen })
    expect(mapped.ok).toBe(false)
    expect(mapped.verdict).toBe('drifted')
    expect(mapped.checkedFiles).toBe(4)
    expect(mapped.comparedFiles).toBe(4)
    expect(mapped.missingUpstreamFiles).toEqual([])
    expect(mapped.driftedFiles).toEqual(['.vowen/scripts/publish/npm.mts'])

    // Unmatched/empty upstream directory must report unavailable, never false-green in-sync.
    const emptyUpstream = path.join(tmp, 'empty-vowen')
    mkdirSync(emptyUpstream, { recursive: true })
    const unavailable = runVowenDiff({ root: repo, vowenRoot: emptyUpstream })
    expect(unavailable.verdict).toBe('unavailable')
    expect(unavailable.comparedFiles).toBe(0)

    const installed = await verifyInstalledPatchContracts(REPO_ROOT)
    expect(installed.ok).toBe(true)
    expect(installed.checked).toBeGreaterThanOrEqual(5)

    // Broken CJS runtime shim must fail verifyInstalledPatchContracts (never silently swallowed).
    expect(extractPatchedPackageName('brace-expansion')).toBe('brace-expansion')
    expect(extractPatchedPackageName('@polka/url@1.0.0')).toBe('@polka/url')
    const brokenRoot = path.join(tmp, 'broken-patch-repo')
    mkdirSync(path.join(brokenRoot, 'patches/aiah'), { recursive: true })
    mkdirSync(path.join(brokenRoot, 'node_modules/brace-expansion'), {
      recursive: true,
    })
    writeFileSync(
      path.join(brokenRoot, 'package.json'),
      JSON.stringify({ name: 'fixture', version: '0.0.0' }),
    )
    writeFileSync(
      path.join(brokenRoot, 'node_modules/brace-expansion/package.json'),
      JSON.stringify({ name: 'brace-expansion', main: 'index.cjs' }),
    )
    writeFileSync(
      path.join(brokenRoot, 'node_modules/brace-expansion/index.cjs'),
      'module.exports = { expand: () => [] }\n',
    )
    writeFileSync(
      path.join(brokenRoot, 'patches/aiah/brace-expansion@5.0.12.patch'),
      'diff --git a/index.js b/index.js\n--- a/index.js\n+++ b/index.js\n',
    )
    writeFileSync(
      path.join(brokenRoot, 'pnpm-workspace.yaml'),
      'patchedDependencies:\n  brace-expansion@5.0.12: patches/aiah/brace-expansion@5.0.12.patch\n',
    )
    const brokenReport = await verifyInstalledPatchContracts(brokenRoot)
    expect(brokenReport.ok).toBe(false)
    expect(brokenReport.errors[0]).toContain('CJS default export missing')
  })

  it('handles Windows separators, corrupt primary manifests, traversal guards, and ship/codify fallbacks in vowen:diff', () => {
    const tmp = makeTempDir('aiah-vowen-edge-')
    const repo = path.join(tmp, 'repo')
    const vowen = path.join(tmp, 'vowen')
    const outsideSecret = path.join(tmp, 'outside.mts')
    writeFileSync(outsideSecret, 'export const leaked = true\n')

    mkdirSync(path.join(repo, '.vowen/scripts/repository'), { recursive: true })
    mkdirSync(path.join(repo, '.vowen/scripts/publish'), { recursive: true })
    mkdirSync(path.join(repo, '.vowen/scripts/code-is-law'), {
      recursive: true,
    })
    mkdirSync(path.join(repo, '.vowen/scripts/escape'), { recursive: true })

    mkdirSync(path.join(vowen, 'src/vowen/catalog'), { recursive: true })
    mkdirSync(path.join(vowen, 'dist/src/vowen/catalog'), { recursive: true })
    mkdirSync(path.join(vowen, 'packages/custom'), { recursive: true })
    mkdirSync(path.join(vowen, 'packages/ship/scripts'), { recursive: true })
    mkdirSync(path.join(vowen, 'packages/check/codify'), { recursive: true })

    // Corrupt primary manifest must fall back to dist manifest.
    writeFileSync(
      path.join(vowen, 'src/vowen/catalog/manifest.json'),
      '{ not valid json',
    )
    writeFileSync(
      path.join(vowen, 'dist/src/vowen/catalog/manifest.json'),
      JSON.stringify({
        entries: [
          null,
          { files: 'invalid' },
          {
            files: {
              'packages\\custom\\commands.mts':
                '.vowen\\scripts\\repository\\commands.mts',
              '../outside.mts': '.vowen/scripts/escape/secret.mts',
            },
          },
        ],
      }),
    )

    writeFileSync(
      path.join(repo, '.vowen/scripts/repository/commands.mts'),
      'export const ok = 1\n',
    )
    writeFileSync(
      path.join(vowen, 'packages/custom/commands.mts'),
      'export const ok = 1\n',
    )
    writeFileSync(
      path.join(repo, '.vowen/scripts/publish/publish-brew-dispatch.mts'),
      'export const d = 1\n',
    )
    writeFileSync(
      path.join(vowen, 'packages/ship/scripts/publish-brew-dispatch.mts'),
      'export const d = 1\n',
    )
    writeFileSync(
      path.join(repo, '.vowen/scripts/code-is-law/check.mts'),
      'export const c = 1\n',
    )
    writeFileSync(
      path.join(vowen, 'packages/check/codify/check.mts'),
      'export const c = 2\n',
    )
    writeFileSync(
      path.join(repo, '.vowen/scripts/escape/secret.mts'),
      'export const leaked = true\n',
    )

    const report = runVowenDiff({ root: repo, vowenRoot: vowen })
    expect(report.ok).toBe(false)
    expect(report.verdict).toBe('drifted')
    expect(report.checkedFiles).toBe(4)
    expect(report.comparedFiles).toBe(3)
    expect(report.driftedFiles).toEqual([
      '.vowen/scripts/code-is-law/check.mts',
    ])
    expect(report.missingUpstreamFiles).toEqual([
      '.vowen/scripts/escape/secret.mts',
    ])

    // Direct findUpstreamVowenFile calls normalize Windows separators and reject traversal.
    const map = new Map<string, string>([
      [
        '.vowen/scripts/repository/commands.mts',
        'packages/custom/commands.mts',
      ],
      ['.vowen/scripts/escape/secret.mts', '../outside.mts'],
    ])
    expect(
      findUpstreamVowenFile(
        vowen,
        '.vowen\\scripts\\repository\\commands.mts',
        map,
      ),
    ).toBe(path.join(vowen, 'packages/custom/commands.mts'))
    expect(
      findUpstreamVowenFile(vowen, '.vowen\\scripts\\escape\\secret.mts', map),
    ).toBeUndefined()
  })

  it('keeps vowen-cache-client.mjs in runtime parity with .vowen/scripts/cache/client.mts and removes legacy download.mts barrel', async () => {
    expect(
      existsSync(
        path.join(REPO_ROOT, '.vowen/scripts/http-request/download.mts'),
      ),
    ).toBe(false)
    expect(
      existsSync(
        path.join(
          REPO_ROOT,
          '.vowen/scripts/http-request/download/download.mts',
        ),
      ),
    ).toBe(true)

    const shim =
      (await import('../../../scripts/boot/metal/vowen-cache-client.mjs')) as Record<
        string,
        unknown
      >
    const client =
      (await import('../../../.vowen/scripts/cache/client.mts')) as Record<
        string,
        unknown
      >
    const shimKeys = Object.keys(shim).toSorted()
    expect(shimKeys.length).toBe(18)
    for (const key of shimKeys) {
      expect(shim[key], `re-exported symbol ${key}`).toBe(client[key])
    }

    const dtsSource = readFileSync(
      path.join(REPO_ROOT, 'scripts/boot/metal/vowen-cache-client.d.mts'),
      'utf8',
    )
    const declaredValues = [
      ...dtsSource.matchAll(/^export declare (?:const|function) (\w+)/gm),
    ]
      .map(match => match[1]!)
      .toSorted()
    expect(declaredValues).toEqual(shimKeys)
  })

  it('exercises synced deopt.mts verbose trace/vendored filtering and setup-brew.mts dry-run reporting', async () => {
    const { parseV8TraceDeopt, isLineInVendoredBundleSection } =
      await import('../../../.vowen/scripts/repository/deopt.mts')
    const sampleTrace = [
      '[bailout (kind: deopt-eager, reason: wrong map): begin. deoptimizing 0x123 <JSFunction foo> (opt #1), bytecode offset 42]',
      `  ;;; deoptimize at <${REPO_ROOT}/dist/index.mjs:123:45>`,
      '[bailout end. deoptimizing 0x123]',
    ].join('\n')
    const findings = parseV8TraceDeopt(sampleTrace, { rootDir: REPO_ROOT })
    expect(findings).toHaveLength(1)
    expect(findings[0]).toMatchObject({
      file: 'dist/index.mjs',
      line: 123,
      column: 45,
      severity: 'high',
    })

    const bundleDir = makeTempDir('aiah-deopt-bundle-')
    writeFileSync(
      path.join(bundleDir, 'bundle.mjs'),
      [
        '//#region node_modules/pkg/index.js',
        'function vendored() {}',
        '//#endregion',
        '//#region src/app.ts',
        'function authored() {}',
        '//#endregion',
      ].join('\n'),
      'utf8',
    )
    const sectionCache = new Map<string, readonly string[]>()
    expect(
      isLineInVendoredBundleSection(bundleDir, 'bundle.mjs', 2, sectionCache),
    ).toBe(true)
    expect(
      isLineInVendoredBundleSection(bundleDir, 'bundle.mjs', 5, sectionCache),
    ).toBe(false)

    const { parseBrewSetupArgs, setupBrewPublish } =
      await import('../../../.vowen/scripts/publish/setup-brew.mts')
    const parsedDry = parseBrewSetupArgs([
      '--repo',
      'aiahpkg/aiah',
      '--apply',
      '--dry-run',
      '--json',
    ])
    expect(parsedDry.apply).toBe(false)
    const parsedArgs = parseBrewSetupArgs([
      '--repo',
      'aiahpkg/aiah',
      '--mode',
      'pr',
      '--json',
    ])
    expect(parsedArgs.tap).toBe('aiahpkg/homebrew-tap')
    const logs: string[] = []
    const report = setupBrewPublish(parsedArgs, {
      run: (_cmd, args) => {
        const joined = args.join(' ')
        if (joined === 'api /repos/aiahpkg/homebrew-tap') {
          return '{}'
        }
        if (joined.includes('/rulesets')) {
          return '[]'
        }
        if (joined === 'api /repos/aiahpkg/aiah') {
          return JSON.stringify({
            default_branch: 'main',
            owner: { type: 'Organization' },
          })
        }
        if (joined.includes('/environments/publish-brew')) {
          return '{}'
        }
        if (joined.includes('/actions/variables')) {
          return JSON.stringify({
            variables: [{ name: 'AIAH_PR_BOT_APP_ID' }],
          })
        }
        if (joined.includes('/actions/secrets')) {
          return JSON.stringify({
            secrets: [{ name: 'AIAH_PR_BOT_PRIVATE_KEY' }],
          })
        }
        return '{}'
      },
      log: msg => {
        logs.push(msg)
      },
    })
    expect(report).toMatchObject({
      repo: 'aiahpkg/aiah',
      tap: 'aiahpkg/homebrew-tap',
      mode: 'pr',
      applied: false,
      tapExists: true,
      tapMainProtected: false,
      environmentReady: true,
      prBotConfigured: true,
    })
    expect(JSON.parse(logs[0] ?? '{}')).toMatchObject({
      repo: 'aiahpkg/aiah',
      tap: 'aiahpkg/homebrew-tap',
    })
  })
})

describe('Wave B: thin composite actions <= 3 lines, shell-scripts-audit, and patch-contracts', () => {
  it('enforces MAX_WORKFLOW_RUN_STEP_LINES = 3 across both workflows and composite actions', () => {
    expect(MAX_WORKFLOW_RUN_STEP_LINES).toBe(3)
    expect(checkThinWorkflows(REPO_ROOT).ok).toBe(true)

    const tmp = makeTempDir('aiah-thin-action-')
    mkdirSync(path.join(tmp, '.github/actions/sample'), { recursive: true })
    writeFileSync(
      path.join(tmp, '.github/actions/sample/action.yml'),
      [
        'name: Sample',
        'runs:',
        '  using: composite',
        '  steps:',
        '    - shell: bash',
        '      run: |',
        '        echo 1',
        '        echo 2',
        '        echo 3',
        '        echo 4',
      ].join('\n'),
    )
    const res = checkThinWorkflows(tmp)
    expect(res.ok).toBe(false)
    expect(res.errors[0]).toContain('.github/actions/sample/action.yml')
    expect(res.errors[0]).toContain('4 lines (budget <= 3)')
  })

  it('audits shell scripts for syntax, shebang, strict mode, CRLF, and curl|sh', () => {
    expect(checkShellScriptsAudit(REPO_ROOT).ok).toBe(true)

    const tmp = makeTempDir('aiah-shell-audit-')
    mkdirSync(path.join(tmp, 'scripts'), { recursive: true })
    writeFileSync(
      path.join(tmp, 'scripts/bad.sh'),
      'echo hi\r\ncurl -s https://example.com | bash\r\nif [; then\r\n',
    )
    const res = checkShellScriptsAudit(tmp)
    expect(res.ok).toBe(false)
    expect(res.errors.join('\n')).toContain('CRLF')
    expect(res.errors.join('\n')).toContain(
      'must start with #!/usr/bin/env bash',
    )
    expect(res.errors.join('\n')).toContain('shell error policy')
    expect(res.errors.join('\n')).toContain('curl-pipe-shell')
    expect(res.errors.join('\n')).toContain('bash -n')
  })

  it('audits patch contracts for comments, diff headers, and orphaned patches', () => {
    expect(checkPatchContracts(REPO_ROOT).ok).toBe(true)

    const tmp = makeTempDir('aiah-patch-contracts-')
    mkdirSync(path.join(tmp, 'patches/aiah'), { recursive: true })
    writeFileSync(path.join(tmp, 'patches/aiah/foo@1.0.0.patch'), '')
    writeFileSync(
      path.join(tmp, 'patches/aiah/orphan@1.0.0.patch'),
      'diff --git a/x b/x\n',
    )
    writeFileSync(
      path.join(tmp, 'pnpm-workspace.yaml'),
      'patchedDependencies:\n  foo@1.0.0: patches/aiah/foo@1.0.0.patch\n',
    )
    const res = checkPatchContracts(tmp)
    expect(res.ok).toBe(false)
    expect(res.errors.join('\n')).toContain(
      'empty or lacks unified diff headers',
    )
    expect(res.errors.join('\n')).toContain('documenting comment')
    expect(res.errors.join('\n')).toContain('Orphaned patch file')
  })
})

describe('Wave C: mutates honesty, codify --fix, docs:api sync, auto --json, ISA ratchet, and metal:ab ledger', () => {
  it('flags dishonest mutates:false scripts while allowing temp-isolated checks', () => {
    expect(
      checkMutatesFalseHonesty(
        'scripts/evil.mts',
        "writeFileSync('package.json', '{}')",
      ),
    ).toContain('writes files directly')
    expect(
      checkMutatesFalseHonesty(
        'scripts/push.mts',
        "execFileSync('git', ['push', 'origin', 'main'])",
      ),
    ).toContain('mutating git command')
    expect(
      checkMutatesFalseHonesty(
        'scripts/safe.mts',
        "const d = mkdtempSync(tmpdir()); writeFileSync(d + '/a', '1')",
      ),
    ).toBeUndefined()
  })

  it('auto-remediates drifted formatter-guards and release-sync via applyCodifyFixes', () => {
    const tmp = makeTempDir('aiah-codify-fix-')
    mkdirSync(path.join(tmp, '.config'), { recursive: true })
    writeFileSync(
      path.join(tmp, 'package.json'),
      JSON.stringify({ name: '@aiah/core', version: '0.2.5' }, null, 2),
    )
    writeFileSync(
      path.join(tmp, '.config/release.json'),
      JSON.stringify({ tag: 'v0.2.4', assets: [] }, null, 2),
    )
    writeFileSync(
      path.join(tmp, '.oxfmtrc.json'),
      JSON.stringify({ ignorePatterns: ['*.c'] }, null, 2),
    )
    writeFileSync(
      path.join(tmp, '.oxlintrc.json'),
      JSON.stringify({ ignorePatterns: [] }, null, 2),
    )

    const run = () =>
      runCodifyChecks({ root: tmp, only: ['formatter-guards', 'release-sync'] })
    const before = run()
    expect(before.ok).toBe(false)

    const fixed = applyCodifyFixes(before, run, { root: tmp, dryRun: false })
    expect(fixed.ok).toBe(true)
    expect(fixed.after.ok).toBe(true)
    expect(
      JSON.parse(readFileSync(path.join(tmp, '.config/release.json'), 'utf8'))
        .tag,
    ).toBe('v0.2.5')
  })

  it('burns api-undocumented-allowlist.json to 0 and keeps docs/api.md synced', () => {
    const allowlist = JSON.parse(
      readFileSync(
        path.join(REPO_ROOT, '.config/api-undocumented-allowlist.json'),
        'utf8',
      ),
    ) as unknown[]
    expect(allowlist).toHaveLength(0)

    const dry = syncApiDocs(REPO_ROOT, { dryRun: true })
    expect(dry.ok).toBe(true)
    expect(dry.totalExports).toBe(250)
    expect(dry.changedFiles).toEqual([])
  })

  it('provides automatic standalone --json wrapping in runMainAsync', async () => {
    const writes: string[] = []
    vi.spyOn(process.stdout, 'write').mockImplementation(chunk => {
      writes.push(String(chunk))
      return true
    })

    await runMainAsync(
      () => {
        process.stdout.write('hello world\n')
        return 0
      },
      { describe: 'Standalone plain script.' },
      ['--json'],
      '/tmp/standalone.mts',
    )
    expect(JSON.parse(writes.pop()!)).toEqual({
      ok: true,
      script: 'standalone.mts',
      exitCode: 0,
      output: 'hello world',
    })

    await runMainAsync(
      () => {
        throw new Error('standalone fail')
      },
      { describe: 'Standalone plain script.' },
      ['--json'],
      '/tmp/standalone.mts',
    )
    expect(JSON.parse(writes.pop()!)).toEqual({
      ok: false,
      script: 'standalone.mts',
      exitCode: 1,
      error: 'standalone fail',
    })

    // Uint8Array chunks decode as UTF-8, write callbacks fire, and duplicate --json flags are stripped.
    let callbackFired = false
    const origArgv = process.argv
    process.argv = ['node', '/tmp/standalone.mts', '--json', '--json']
    try {
      let seenArgv: string[] = []
      await runMainAsync(
        () => {
          seenArgv = process.argv.slice(2)
          process.stdout.write(new TextEncoder().encode('utf8-ok\n'), () => {
            callbackFired = true
          })
          return 0
        },
        { describe: 'Standalone plain script.' },
        ['--json', '--json'],
        '/tmp/standalone.mts',
      )
      expect(seenArgv).toEqual([])
      expect(callbackFired).toBe(true)
      expect(JSON.parse(writes.pop()!)).toEqual({
        ok: true,
        script: 'standalone.mts',
        exitCode: 0,
        output: 'utf8-ok',
      })
    } finally {
      process.argv = origArgv
    }
  })

  it('ratchets SIBLING_ISA_ALLOWLIST from 39 down to 25 and verifies 129 pairs', () => {
    const totalAllowlisted = Object.values(SIBLING_ISA_ALLOWLIST).reduce(
      (sum, set) => sum + set.size,
      0,
    )
    expect(totalAllowlisted).toBeLessThanOrEqual(25)
    const res = checkSiblingIsaParity(REPO_ROOT)
    expect(res.ok).toBe(true)
    expect(res.summary).toContain('129 AVX2 <-> AVX-512')
  })

  it('computes median across metal:ab samples and skips re-testing reverted tree SHAs via ledger', () => {
    const median = aggregateMedianMetrics([
      {
        runId: '1',
        isa: 'avx512',
        decodeTokS: 20,
        prefillTokS: 100,
        ttftMs: 55,
      },
      {
        runId: '2',
        isa: 'avx512',
        decodeTokS: 24,
        prefillTokS: 120,
        ttftMs: 45,
      },
      {
        runId: '3',
        isa: 'avx512',
        decodeTokS: 22,
        prefillTokS: 110,
        ttftMs: 50,
      },
    ])
    expect(median.decodeTokS).toBe(22)
    expect(median.prefillTokS).toBe(110)
    expect(median.ttftMs).toBe(50)
    expect(median.runId).toBe('1,2,3')

    const tmp = makeTempDir('aiah-ab-ledger-')
    const ledgerPath = path.join(tmp, 'ledger.json')
    writeMetalAbLedger(ledgerPath, {
      sha: '1'.repeat(40),
      treeSha: '9'.repeat(40),
      runId: '777',
      isa: 'avx512',
      metrics: {
        runId: '777',
        isa: 'avx512',
        decodeTokS: 25,
        prefillTokS: 120,
      },
      ok: true,
      recordedAt: '2026-12-18T00:00:00Z',
    })
    const loaded = readMetalAbLedger(ledgerPath)
    expect(findLedgerMatch(loaded, '9'.repeat(40))?.runId).toBe('777')

    const abRes = runMetalAb(
      { base: '500', head: 'HEAD', ledgerPath },
      {
        runCmd: (cmd, args) => {
          if (cmd === 'git' && args[1]?.endsWith('^{commit}')) {
            return '2'.repeat(40)
          }
          if (cmd === 'git' && args[1]?.endsWith('^{tree}')) {
            return '9'.repeat(40)
          }
          if (cmd === 'gh' && args[1] === 'view' && args[2] === '500') {
            return 'metal-generation {"isa":"avx512","decode_tok_s":25,"input_tokens":120,"output_tokens":25,"first_token_ms":1000,"total_ms":2000}'
          }
          throw new Error(`Unexpected command: ${cmd} ${args.join(' ')}`)
        },
      },
    )
    expect(abRes.ok).toBe(true)
    expect(abRes.ledgerHit).toBe(true)
    expect(abRes.skippedRetest).toBe(true)
    expect(abRes.head.runId).toBe('777')

    // --samples 3 must exclude ALL previously seen run IDs so all 3 distinct runs are aggregated.
    const sampleRuns = [
      {
        databaseId: 801,
        conclusion: 'success',
        displayTitle: 'review / q6_k',
      },
      {
        databaseId: 802,
        conclusion: 'success',
        displayTitle: 'review / q6_k',
      },
      {
        databaseId: 803,
        conclusion: 'success',
        displayTitle: 'review / q6_k',
      },
    ]
    const sampleDecodeById: Record<string, number> = {
      '500': 22,
      '801': 20,
      '802': 24,
      '803': 22,
    }
    const multiSample = runMetalAb(
      { base: '500', head: 'a'.repeat(40), samples: 3, noLedger: true },
      {
        runCmd: (cmd, args) => {
          if (cmd === 'git') {
            return 'a'.repeat(40)
          }
          if (cmd === 'gh' && args[1] === 'list') {
            return JSON.stringify(sampleRuns)
          }
          if (cmd === 'gh' && args[1] === 'view') {
            const id = args[2] ?? ''
            const dec = sampleDecodeById[id] ?? 22
            return `metal-generation {"isa":"avx512","decode_tok_s":${dec},"input_tokens":120,"output_tokens":25,"first_token_ms":1000,"total_ms":2000}`
          }
          throw new Error(`Unexpected command: ${cmd} ${args.join(' ')}`)
        },
      },
    )
    expect(multiSample.ok).toBe(true)
    expect(multiSample.headSamples).toHaveLength(3)
    expect(multiSample.head.runId).toBe('801,802,803')
    expect(multiSample.head.decodeTokS).toBe(22)

    // Mixed-cloud aggregate must report mixed(aws+azure) instead of silently labeling first.cloud.
    const mixedMedian = aggregateMedianMetrics([
      {
        runId: '901',
        isa: 'avx512-vnni',
        cloud: 'azure',
        quantProfile: 'q6_k',
        decodeTokS: 26.42,
      },
      {
        runId: '902',
        isa: 'avx512-vnni',
        cloud: 'aws',
        quantProfile: 'q6_k',
        decodeTokS: 30.6,
      },
      {
        runId: '903',
        isa: 'avx512-vnni',
        cloud: 'azure',
        quantProfile: 'q6_k',
        decodeTokS: 47.62,
      },
    ])
    expect(mixedMedian.cloud).toBe('mixed(aws+azure)')
    expect(mixedMedian.isa).toBe('avx512-vnni')
    expect(mixedMedian.quantProfile).toBe('q6_k')

    // selectComparableHeadSamples filters to base cloud/ISA/quant when matching samples exist,
    // and falls back to all samples when none match so cross-cloud refusal still triggers.
    const awsBase = {
      runId: '500',
      isa: 'avx512-vnni',
      cloud: 'aws',
      quantProfile: 'q6_k',
      decodeTokS: 29.17,
    }
    const mixedSamples = [
      {
        runId: '901',
        isa: 'avx512-vnni',
        cloud: 'azure',
        quantProfile: 'q6_k',
        decodeTokS: 26.42,
      },
      {
        runId: '902',
        isa: 'avx512-vnni',
        cloud: 'aws',
        quantProfile: 'q6_k',
        decodeTokS: 30.6,
      },
      {
        runId: '903',
        isa: 'avx512-vnni',
        cloud: 'azure',
        quantProfile: 'q6_k',
        decodeTokS: 47.62,
      },
    ]
    expect(
      selectComparableHeadSamples(awsBase, mixedSamples).map(s => s.runId),
    ).toEqual(['902'])
    expect(
      selectComparableHeadSamples(awsBase, [
        mixedSamples[0]!,
        mixedSamples[2]!,
      ]).map(s => s.runId),
    ).toEqual(['901', '903'])

    // End-to-end mixed-cloud runMetalAb selects same-cloud sample(s), avoids bogus cross-cloud refusal,
    // and keys ledger entries per cloud without clobbering or storing mixed(...) entries.
    const cloudLedgerPath = path.join(tmp, 'cloud-ledger.json')
    writeMetalAbLedger(cloudLedgerPath, {
      sha: 'b'.repeat(40),
      treeSha: 'c'.repeat(40),
      runId: '901,903',
      isa: 'avx512-vnni',
      quantProfile: 'q6_k',
      metrics: {
        runId: '901,903',
        isa: 'avx512-vnni',
        cloud: 'azure',
        quantProfile: 'q6_k',
        decodeTokS: 37.02,
      },
      ok: true,
      recordedAt: '2026-12-18T00:00:00Z',
    })
    const mixedAbRuns = [
      {
        databaseId: 901,
        conclusion: 'success',
        displayTitle: 'review / q6_k',
      },
      {
        databaseId: 902,
        conclusion: 'success',
        displayTitle: 'review / q6_k',
      },
      {
        databaseId: 903,
        conclusion: 'success',
        displayTitle: 'review / q6_k',
      },
    ]
    const mixedAbLogs: Record<string, string> = {
      '500':
        'Cloud: aws\nAIAH_METAL_QUANT_PROFILE: q6_k\nmetal-generation {"isa":"avx512-vnni","decode_tok_s":29.17,"input_tokens":120,"output_tokens":600,"first_token_ms":300,"total_ms":29000}',
      '901':
        'Cloud: azure\nAIAH_METAL_QUANT_PROFILE: q6_k\nmetal-generation {"isa":"avx512-vnni","decode_tok_s":26.42,"input_tokens":120,"output_tokens":600,"first_token_ms":321,"total_ms":32774}',
      '902':
        'Cloud: aws\nAIAH_METAL_QUANT_PROFILE: q6_k\nmetal-generation {"isa":"avx512-vnni","decode_tok_s":30.6,"input_tokens":120,"output_tokens":600,"first_token_ms":302,"total_ms":29100}',
      '903':
        'Cloud: azure\nAIAH_METAL_QUANT_PROFILE: q6_k\nmetal-generation {"isa":"avx512-vnni","decode_tok_s":47.62,"input_tokens":120,"output_tokens":600,"first_token_ms":206,"total_ms":20636}',
    }
    const mixedAbRes = runMetalAb(
      {
        base: '500',
        head: 'b'.repeat(40),
        samples: 3,
        ledgerPath: cloudLedgerPath,
      },
      {
        runCmd: (cmd, args) => {
          if (cmd === 'git' && args[1]?.endsWith('^{commit}')) {
            return 'b'.repeat(40)
          }
          if (cmd === 'git' && args[1]?.endsWith('^{tree}')) {
            return 'c'.repeat(40)
          }
          if (cmd === 'gh' && args[1] === 'list') {
            return JSON.stringify(mixedAbRuns)
          }
          if (cmd === 'gh' && args[1] === 'view') {
            return mixedAbLogs[args[2] ?? ''] ?? ''
          }
          throw new Error(`Unexpected command: ${cmd} ${args.join(' ')}`)
        },
      },
    )
    expect(mixedAbRes.ok).toBe(true)
    expect(mixedAbRes.headSamples).toHaveLength(3)
    expect(mixedAbRes.head.runId).toBe('902')
    expect(mixedAbRes.head.cloud).toBe('aws')
    expect(mixedAbRes.errors).toEqual([])
    const cloudLedger = readMetalAbLedger(cloudLedgerPath)
    expect(cloudLedger.entries).toHaveLength(2)
    expect(
      findLedgerMatch(cloudLedger, 'c'.repeat(40), 'avx512-vnni', 'aws')?.runId,
    ).toBe('902')
    expect(
      findLedgerMatch(cloudLedger, 'c'.repeat(40), 'avx512-vnni', 'azure')
        ?.runId,
    ).toBe('901,903')

    // Wrong-cloud ledger entry must miss cache instead of returning a bogus cross-cloud hit.
    const azureOnlyLedger = path.join(tmp, 'azure-only-ledger.json')
    writeMetalAbLedger(azureOnlyLedger, {
      sha: 'b'.repeat(40),
      treeSha: 'c'.repeat(40),
      runId: '901',
      isa: 'avx512-vnni',
      quantProfile: 'q6_k',
      metrics: {
        runId: '901',
        isa: 'avx512-vnni',
        cloud: 'azure',
        quantProfile: 'q6_k',
        decodeTokS: 26.42,
      },
      ok: false,
      recordedAt: '2026-12-18T00:00:00Z',
    })
    const cloudMissRes = runMetalAb(
      {
        base: '500',
        head: 'b'.repeat(40),
        samples: 1,
        ledgerPath: azureOnlyLedger,
      },
      {
        runCmd: (cmd, args) => {
          if (cmd === 'git' && args[1]?.endsWith('^{commit}')) {
            return 'b'.repeat(40)
          }
          if (cmd === 'git' && args[1]?.endsWith('^{tree}')) {
            return 'c'.repeat(40)
          }
          if (cmd === 'gh' && args[1] === 'list') {
            return JSON.stringify([mixedAbRuns[1]!])
          }
          if (cmd === 'gh' && args[1] === 'view') {
            return mixedAbLogs[args[2] ?? ''] ?? ''
          }
          throw new Error(`Unexpected command: ${cmd} ${args.join(' ')}`)
        },
      },
    )
    expect(cloudMissRes.ok).toBe(true)
    expect(cloudMissRes.ledgerHit).toBe(false)
    expect(cloudMissRes.head.runId).toBe('902')
    expect(cloudMissRes.head.cloud).toBe('aws')
  })
})
