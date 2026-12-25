import { execFileSync } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  buildSeaBinary,
  resolveSeaTarget,
} from '../../../scripts/build-sea.mts'
import {
  collectPlatformShaArgs,
  parseTapCoordinates,
  publishTapStep,
  renderFormulaStep,
  validateBrewInputs,
  verifyImmutableReleaseStep,
} from '../../../scripts/ci/publish-brew.mts'
import {
  collectReleaseAssets,
  createGitHubRelease,
} from '../../../scripts/ci/release-github.mts'
import {
  buildSpec,
  dispatchPublishBrew,
  evaluateTapImmutability,
  renderFormula,
  verifyPublishedRelease,
} from '../../../scripts/publish-brew.mts'

const REPO_ROOT = path.resolve(import.meta.dirname, '../../..')
const SHA_1 = 'a'.repeat(64)
const SHA_2 = 'b'.repeat(64)

describe('Homebrew channel (publish-brew + SEA packaging)', () => {
  it('resolves all 4 Homebrew SEA targets and rejects unsupported platforms', () => {
    expect(resolveSeaTarget('aiah', 'darwin', 'arm64')).toEqual({
      os: 'macos',
      arch: 'arm64',
      platformKey: 'macos-arm',
      assetName: 'aiah-macos-arm64',
    })
    expect(resolveSeaTarget('aiah', 'darwin', 'x64')).toEqual({
      os: 'macos',
      arch: 'x86_64',
      platformKey: 'macos-intel',
      assetName: 'aiah-macos-x86_64',
    })
    expect(resolveSeaTarget('aiah', 'linux', 'arm64')).toEqual({
      os: 'linux',
      arch: 'arm64',
      platformKey: 'linux-arm',
      assetName: 'aiah-linux-arm64',
    })
    expect(resolveSeaTarget('aiah', 'linux', 'x64')).toEqual({
      os: 'linux',
      arch: 'x86_64',
      platformKey: 'linux-intel',
      assetName: 'aiah-linux-x86_64',
    })
    expect(() => resolveSeaTarget('aiah', 'win32', 'x64')).toThrow(
      /Unsupported Node SEA/,
    )
  })

  it('plans a SEA build cleanly in dry-run mode without writing files', async () => {
    const plan = await buildSeaBinary({
      dryRun: true,
      platform: 'linux',
      arch: 'arm64',
      outDir: 'dist/sea',
    })
    expect(plan.ok).toBe(true)
    expect(plan.dryRun).toBe(true)
    expect(plan.target.assetName).toBe('aiah-linux-arm64')
    expect(
      plan.outputPath.endsWith(path.join('dist', 'sea', 'aiah-linux-arm64')),
    ).toBe(true)
  })

  it('renders a Homebrew formula with per-platform URLs and enforces immutability guards', () => {
    const spec = buildSpec(
      'aiah',
      'v0.2.3',
      'aiahpkg/aiah',
      [`macos-arm=${SHA_1}`, `linux-intel=${SHA_2}`],
      { license: 'MIT' },
    )
    const formula = renderFormula(spec)
    expect(formula).toContain('class Aiah < Formula')
    expect(formula).toContain('version "0.2.3"')
    expect(formula).toContain(
      'https://github.com/aiahpkg/aiah/releases/download/v0.2.3/aiah-macos-arm64',
    )
    expect(formula).toContain(`sha256 "${SHA_1}"`)
    expect(formula).toContain(
      'https://github.com/aiahpkg/aiah/releases/download/v0.2.3/aiah-linux-x86_64',
    )
    expect(formula).toContain(`sha256 "${SHA_2}"`)
    expect(formula).toContain('shell_output("#{bin}/aiah --help")')
    expect(formula).not.toContain('#{bin}/#{bin.children.first}')

    const burned = evaluateTapImmutability({
      name: 'aiah',
      tag: 'v0.2.3',
      version: '0.2.3',
      tap: 'aiahpkg/homebrew-tap',
      newFormula: formula,
      currentFormula: formula.replace(SHA_1, 'c'.repeat(64)),
      historicalFormulasForVersion: [],
      existingTapTagCommit: undefined,
      existingTapTagFormula: undefined,
    })
    expect(burned.action).toBe('reject')
    expect(burned.code).toBe('burned')

    expect(() =>
      verifyPublishedRelease('aiahpkg/aiah', 'v0.2.3', spec.assets, {
        tagName: 'v0.2.3',
        isDraft: true,
        isImmutable: true,
        assets: [],
      }),
    ).toThrow(/DRAFT/)
  })

  it('dispatches publish-brew.yml in dry-run mode using package.json defaults', () => {
    const res = dispatchPublishBrew(
      { dryRun: true, tap: 'aiahpkg/homebrew-tap', root: REPO_ROOT },
      {
        readText: () =>
          JSON.stringify({
            name: '@aiah/core',
            version: '0.2.3',
            bin: { aiah: 'dist/cli.js' },
          }),
      },
    )
    expect(res.ok).toBe(true)
    expect(res.verdict).toBe('dry-run')
    expect(res.name).toBe('aiah')
    expect(res.tag).toBe('v0.2.3')
    expect(res.tap).toBe('aiahpkg/homebrew-tap')
    expect(res.plannedCommand).toContain('publish-brew.yml')
    expect(res.plannedCommand).toContain('dry_run=true')
    expect(res.workflowDryRun).toBe(true)

    // Live dispatch without --tap defaults workflow dry_run=true to match publish-brew.yml.
    const dispatchedCalls: string[][] = []
    const noTapDispatch = dispatchPublishBrew(
      { tag: 'v0.2.4', root: REPO_ROOT },
      {
        readText: () =>
          JSON.stringify({
            name: '@aiah/core',
            version: '0.2.4',
            bin: { aiah: 'dist/cli.js' },
          }),
        run: (cmd, args) => {
          dispatchedCalls.push([cmd, ...args])
          return ''
        },
      },
    )
    expect(noTapDispatch.verdict).toBe('dispatched')
    expect(noTapDispatch.workflowDryRun).toBe(true)
    expect(noTapDispatch.plannedCommand).toContain('dry_run=true')
    expect(dispatchedCalls).toHaveLength(1)

    // Live dispatch with --tap and --workflow-dry-run dispatches with dry_run=true.
    const tapDryDispatch = dispatchPublishBrew(
      {
        tag: 'v0.2.4',
        tap: 'aiahpkg/homebrew-tap',
        workflowDryRun: true,
        root: REPO_ROOT,
      },
      {
        readText: () =>
          JSON.stringify({
            name: '@aiah/core',
            version: '0.2.4',
            bin: { aiah: 'dist/cli.js' },
          }),
        run: (cmd, args) => {
          dispatchedCalls.push([cmd, ...args])
          return ''
        },
      },
    )
    expect(tapDryDispatch.verdict).toBe('dispatched')
    expect(tapDryDispatch.workflowDryRun).toBe(true)
    expect(tapDryDispatch.plannedCommand).toContain('dry_run=true')
    expect(tapDryDispatch.plannedCommand).toContain('tap=aiahpkg/homebrew-tap')

    // Live dispatch with --tap (no workflowDryRun) dispatches real attested publish (dry_run=false).
    const tapLiveDispatch = dispatchPublishBrew(
      {
        tag: 'v0.2.4',
        tap: 'aiahpkg/homebrew-tap',
        root: REPO_ROOT,
      },
      {
        readText: () =>
          JSON.stringify({
            name: '@aiah/core',
            version: '0.2.4',
            bin: { aiah: 'dist/cli.js' },
          }),
        run: (cmd, args) => {
          dispatchedCalls.push([cmd, ...args])
          return ''
        },
      },
    )
    expect(tapLiveDispatch.verdict).toBe('dispatched')
    expect(tapLiveDispatch.workflowDryRun).toBe(false)
    expect(tapLiveDispatch.plannedCommand).toContain('dry_run=false')
  })

  it('validates publish-brew CI helper inputs, tap parsing, and SHA collection', () => {
    expect(() =>
      validateBrewInputs({ tag: 'bad', name: 'aiah', repo: 'aiahpkg/aiah' }),
    ).toThrow(/SemVer tag/)
    expect(() =>
      validateBrewInputs({
        tag: 'v0.2.3',
        name: '../evil',
        repo: 'aiahpkg/aiah',
      }),
    ).toThrow(/name must match/)
    expect(parseTapCoordinates('aiahpkg/homebrew-tap')).toEqual({
      owner: 'aiahpkg',
      repo: 'homebrew-tap',
    })

    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-brew-ci-'))
    try {
      writeFileSync(path.join(tmp, 'aiah-macos-arm64'), 'binary-arm64')
      writeFileSync(path.join(tmp, 'aiah-linux-x86_64'), 'binary-x64')
      const args = collectPlatformShaArgs(tmp, 'aiah')
      expect(args.length).toBe(4)
      expect(args[0]).toBe('--sha')
      expect(args[1]).toMatch(/^macos-arm=[0-9a-f]{64}$/)
      expect(args[2]).toBe('--sha')
      expect(args[3]).toMatch(/^linux-intel=[0-9a-f]{64}$/)
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })

  it('verifies immutable release step fails closed on draft or non-immutable releases', () => {
    const okRes = verifyImmutableReleaseStep(
      { REPO: 'aiahpkg/aiah', TAG: 'v0.2.3', NAME: 'aiah' },
      {},
      {
        exec: (_cmd, args) => {
          if (args[0] === 'api') {
            return JSON.stringify({ ref: 'refs/tags/v0.2.3' })
          }
          return JSON.stringify({
            tagName: 'v0.2.3',
            isDraft: false,
            isImmutable: true,
          })
        },
      },
    )
    expect(okRes.ok).toBe(true)
    expect(okRes.isImmutable).toBe(true)

    expect(() =>
      verifyImmutableReleaseStep(
        { REPO: 'aiahpkg/aiah', TAG: 'v0.2.3', NAME: 'aiah' },
        {},
        {
          exec: (_cmd, args) =>
            args[0] === 'api'
              ? JSON.stringify({ ref: 'refs/tags/v0.2.3' })
              : JSON.stringify({
                  tagName: 'v0.2.3',
                  isDraft: false,
                  isImmutable: false,
                }),
        },
      ),
    ).toThrow(/NOT immutable/)

    expect(
      renderFormulaStep(
        { REPO: 'aiahpkg/aiah', TAG: 'v0.2.3', NAME: 'aiah' },
        { dryRun: true },
      ).dryRun,
    ).toBe(true)
    expect(
      publishTapStep(
        {
          REPO: 'aiahpkg/aiah',
          TAG: 'v0.2.3',
          NAME: 'aiah',
          TAP: 'aiahpkg/homebrew-tap',
          MODE: 'pr',
        },
        { dryRun: true },
      ).mode,
    ).toBe('pr')

    // Non-dry-run fails closed when TAG or TAP is missing or MODE is invalid.
    expect(() => verifyImmutableReleaseStep({ REPO: 'aiahpkg/aiah' })).toThrow(
      /SemVer tag/,
    )
    expect(() =>
      publishTapStep({ REPO: 'aiahpkg/aiah', TAG: 'v0.2.3', NAME: 'aiah' }),
    ).toThrow(/TAP is required/)
    expect(() =>
      publishTapStep(
        {
          REPO: 'aiahpkg/aiah',
          TAG: 'v0.2.3',
          NAME: 'aiah',
          TAP: 'aiahpkg/homebrew-tap',
          MODE: 'bogus',
        },
        { dryRun: true },
      ),
    ).toThrow(/MODE must be/)

    // renderFormulaStep cleans stale files in assetsDir before downloading and passes package.json desc/license.
    const cleanDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-brew-clean-'))
    try {
      const staleFile = path.join(cleanDir, 'aiah-linux-arm64')
      writeFileSync(staleFile, 'stale-binary')
      const capturedArgs: string[][] = []
      renderFormulaStep(
        {
          REPO: 'aiahpkg/aiah',
          TAG: 'v0.2.3',
          NAME: 'aiah',
          BREW_ASSETS_DIR: cleanDir,
        },
        { root: REPO_ROOT },
        {
          exec: (cmd, args) => {
            capturedArgs.push([cmd, ...args])
            if (cmd === 'gh') {
              writeFileSync(path.join(cleanDir, 'aiah-macos-arm64'), 'fresh')
            }
            return ''
          },
        },
      )
      const brewCall = capturedArgs.find(call =>
        call.some(arg => arg.includes('brew.mts')),
      )
      expect(brewCall).toBeDefined()
      expect(brewCall!.some(arg => arg.startsWith('macos-arm='))).toBe(true)
      expect(brewCall!.some(arg => arg.startsWith('linux-arm='))).toBe(false)

      // publishTapStep in mode=pr must fail closed before invoking brew.mts when tap has no main branch.
      const prFailCalls: string[][] = []
      expect(() =>
        publishTapStep(
          {
            GH_TOKEN: 'bot-token',
            REPO: 'aiahpkg/aiah',
            TAG: 'v0.2.4',
            NAME: 'aiah',
            TAP: 'aiahpkg/homebrew-tap',
            MODE: 'pr',
            BREW_ASSETS_DIR: cleanDir,
          },
          { root: REPO_ROOT },
          {
            exec: (cmd, args) => {
              prFailCalls.push([cmd, ...args])
              if (
                cmd === 'gh' &&
                args[0] === 'api' &&
                args[1] === '/repos/aiahpkg/homebrew-tap/git/ref/heads/main'
              ) {
                throw new Error('HTTP 409: Git Repository is empty.')
              }
              return ''
            },
          },
        ),
      ).toThrow(/has no "main" branch yet/)
      expect(prFailCalls).toHaveLength(1)

      // publishTapStep in mode=pr succeeds when tap has refs/heads/main.
      const prOkCalls: string[][] = []
      const prOk = publishTapStep(
        {
          GH_TOKEN: 'bot-token',
          REPO: 'aiahpkg/aiah',
          TAG: 'v0.2.4',
          NAME: 'aiah',
          TAP: 'aiahpkg/homebrew-tap',
          MODE: 'pr',
          BREW_ASSETS_DIR: cleanDir,
        },
        { root: REPO_ROOT },
        {
          exec: (cmd, args) => {
            prOkCalls.push([cmd, ...args])
            if (
              cmd === 'gh' &&
              args[0] === 'api' &&
              args[1] === '/repos/aiahpkg/homebrew-tap/git/ref/heads/main'
            ) {
              return JSON.stringify({ ref: 'refs/heads/main' })
            }
            return ''
          },
        },
      )
      expect(prOk.ok).toBe(true)
      expect(prOkCalls.some(c => c.some(arg => arg.includes('brew.mts')))).toBe(
        true,
      )
    } finally {
      rmSync(cleanDir, { recursive: true, force: true })
    }
  })

  it('attaches downloaded SEA binary artifacts in createGitHubRelease before publishing draft', () => {
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'aiah-rel-assets-'))
    try {
      mkdirSync(path.join(tmp, 'release-binary-aiah-macos-arm64'), {
        recursive: true,
      })
      mkdirSync(path.join(tmp, 'release-binary-aiah-linux-x86_64'), {
        recursive: true,
      })
      writeFileSync(
        path.join(tmp, 'release-binary-aiah-macos-arm64', 'aiah-macos-arm64'),
        'mac',
      )
      writeFileSync(
        path.join(tmp, 'release-binary-aiah-linux-x86_64', 'aiah-linux-x86_64'),
        'lin',
      )
      const assets = collectReleaseAssets(tmp)
      expect(assets.map(p => path.basename(p))).toEqual([
        'aiah-linux-x86_64',
        'aiah-macos-arm64',
      ])

      const summary = createGitHubRelease(
        {
          RELEASE_TAG: 'v0.2.3',
          GITHUB_REPOSITORY: 'aiahpkg/aiah',
          RELEASE_ASSETS_DIR: tmp,
        },
        REPO_ROOT,
        { dryRun: true },
      )
      expect(summary.assets).toEqual(assets)
      expect(summary.isPrerelease).toBe(false)
      expect(summary.plannedCommands[0]).toContain('--draft')
      expect(summary.plannedCommands[0]).toContain(assets[0])
      expect(summary.plannedCommands[1]).toContain('--draft=false')

      // Derives prerelease from tag even when package.json is stable.
      const preSummary = createGitHubRelease(
        {
          RELEASE_TAG: 'v0.3.0-rc.1',
          GITHUB_REPOSITORY: 'aiahpkg/aiah',
          RELEASE_ASSETS_DIR: tmp,
        },
        REPO_ROOT,
        { dryRun: true },
      )
      expect(preSummary.isPrerelease).toBe(true)
      expect(preSummary.plannedCommands[0]).toContain('--prerelease')

      // Non-dry-run fails closed if RELEASE_ASSETS_DIR contains zero assets.
      const emptyDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-rel-empty-'))
      try {
        expect(() =>
          createGitHubRelease(
            {
              RELEASE_TAG: 'v0.2.3',
              GITHUB_REPOSITORY: 'aiahpkg/aiah',
              RELEASE_ASSETS_DIR: emptyDir,
            },
            REPO_ROOT,
            { dryRun: false },
          ),
        ).toThrow(/refusing to publish an asset-less/)
      } finally {
        rmSync(emptyDir, { recursive: true, force: true })
      }
    } finally {
      rmSync(tmp, { recursive: true, force: true })
    }
  })

  it('enforces immutable-release, least-privilege, and no-injection invariants in publish-brew.yml', () => {
    const yml = readFileSync(
      path.join(REPO_ROOT, '.github/workflows/publish-brew.yml'),
      'utf8',
    )
    expect(yml).toMatch(/^concurrency:/m)
    expect(yml).toMatch(/cancel-in-progress:\s*false/)
    expect(yml).toMatch(/timeout-minutes:\s*15/)
    expect(yml).not.toMatch(/^\s+contents:\s*write/m)
    expect(yml).not.toMatch(/gh release upload/)
    expect(yml).not.toMatch(/--clobber/)
    expect(yml).not.toMatch(/continue-on-error/)
    expect(yml).toMatch(/attestations:\s*write/)
    expect(yml).toMatch(
      /actions\/attest-build-provenance@0f67c3f4856b2e3261c31976d6725780e5e4c373/,
    )
    expect(yml).toMatch(/RELEASE_GH_TOKEN:\s*\$\{\{\s*github\.token\s*\}\}/)
    expect(yml).toMatch(/scripts\/ci\/publish-brew\.mts verify-release/)
    expect(yml).toMatch(/scripts\/ci\/publish-brew\.mts render-formula/)
    expect(yml).toMatch(/scripts\/ci\/publish-brew\.mts publish-tap/)
    expect(yml).toMatch(/uses:\s*\.\/\.github\/actions\/pulk\/upload-artifact/)
    expect(yml).not.toMatch(/actions\/upload-artifact@/)

    // Least-privilege: release bot in push mode must request only contents:write, not pull-requests:write.
    const releaseAppBlock = yml.slice(
      yml.indexOf('id: tap_release_app'),
      yml.indexOf('Publish formula to Homebrew tap'),
    )
    expect(releaseAppBlock).toContain('permission-contents: write')
    expect(releaseAppBlock).not.toContain('permission-pull-requests: write')

    // release-github.yml checks out inputs.tag on workflow_dispatch in both build-binaries and publish,
    // and disables pnpm's global virtual store in build-binaries.
    const releaseYml = readFileSync(
      path.join(REPO_ROOT, '.github/workflows/release-github.yml'),
      'utf8',
    )
    expect(releaseYml.match(/inputs\.tag \|\| github\.ref/g)).toHaveLength(2)
    expect(releaseYml).not.toContain('pnpm install')
    expect(releaseYml).toContain('name: sea-deps')
    expect(releaseYml).toContain('path: node_modules')
    expect(releaseYml).toContain('rm -rf dist/sea/sea-deps')
    expect(releaseYml).toContain('runner: macos-latest')
    expect(releaseYml).toContain('runner: ubuntu-latest')
    expect(releaseYml).not.toContain('runner: macos-14')
    expect(releaseYml).toMatch(/timeout-minutes:\s*10/)
    expect(releaseYml).toMatch(/fail-fast:\s*true/)

    // CLI contract smoke check including pnpm-forwarded leading `--`.
    const meta = JSON.parse(
      execFileSync(
        process.execPath,
        [
          path.join(REPO_ROOT, '.pulk/scripts/publish/brew.mts'),
          '--',
          '--describe',
          '--json',
        ],
        { cwd: REPO_ROOT, encoding: 'utf8' },
      ),
    ) as { name: string; json: string }
    expect(meta.name).toBe('brew.mts')
    expect(meta.json).toBe('native')
  })
})
