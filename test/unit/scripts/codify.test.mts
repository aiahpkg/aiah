import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  accessSync,
  constants,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  coverageBadgeRef,
  coverageBadgeSvg,
  renderCoverageBadge,
} from '../../../scripts/_shared/coverage-badge.mts'
import {
  ALL_CODIFY_IDS,
  API_UNDOCUMENTED_ALLOWLIST_PATH,
  applyCodifyFixes,
  checkActionsShaPins,
  checkApiSync,
  checkBotConfigSync,
  checkCoverageBadges,
  checkFormatterGuards,
  checkHooksIntegrity,
  checkLockfileSync,
  checkPinCoupling,
  checkPublishOrchestratorInvariants,
  checkReleaseSync,
  checkScriptMetaCoverage,
  checkSiblingIsaParity,
  checkStagedCodifyFiles,
  checkThinWorkflows,
  extractGitmodulePaths,
  getDiffBaseFiles,
  patternCoversSubmodule,
  REQUIRED_OXFMT_IGNORES,
  REQUIRED_OXLINT_IGNORES,
  runCodifyChecks,
} from '../../../scripts/check/codify.mts'
import { extractRelativeImportTargets } from '../../../scripts/check/codify-extra.mts'
import { REPO_ROOT } from '../../../scripts/paths/root.mts'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = mkdtempSync(path.join(tmpdir(), 'aiah-codify-test-'))
  tempDirs.push(dir)
  return dir
}

function writeFixture(root: string, rel: string, content: string): void {
  const full = path.join(root, rel)
  mkdirSync(path.dirname(full), { recursive: true })
  writeFileSync(full, content, 'utf8')
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('scripts/check/codify.mts repository codify checks', () => {
  it('passes all 17 codify checks on the live repository', () => {
    const report = runCodifyChecks({ root: REPO_ROOT })
    expect(ALL_CODIFY_IDS).toHaveLength(17)
    expect(report.checks.map(c => c.id)).toEqual(ALL_CODIFY_IDS)
    for (const check of report.checks) {
      expect(check.errors, `Codify check ${check.id} failed`).toEqual([])
      expect(check.ok, `Codify check ${check.id} ok`).toBe(true)
    }
    expect(report.ok).toBe(true)
  }, 15_000)

  it('ships executable .git-hooks/pre-commit and .git-hooks/pre-push wired to check:codify', () => {
    for (const hook of ['pre-commit', 'pre-push']) {
      const hookPath = path.join(REPO_ROOT, '.git-hooks', hook)
      accessSync(hookPath, constants.X_OK)
      const content = readFileSync(hookPath, 'utf8')
      expect(content).toContain('scripts/check/codify.mts')
      expect(content).toContain('pnpm_config_verify_deps_before_run=false')
    }
  })

  it('enforces pin-coupling between model.pin, mtp.pin, and guest.pin', () => {
    const dir = makeTempDir()
    const modelDigest = 'a'.repeat(64)
    const mtpPinContent = [
      'Qwen/Qwen3.5-4B',
      'b'.repeat(40),
      `shard1.safetensors 0 99 100 ${'c'.repeat(64)}`,
      `shard2.safetensors 100 199 100 ${'d'.repeat(64)}`,
    ].join('\n')
    const mtpPinHash = createHash('sha256').update(mtpPinContent).digest('hex')
    const validGuestPin = [
      `ghcr.io/aiahpkg/aiah-llama@sha256:${'1'.repeat(64)}`,
      '2'.repeat(64),
      modelDigest,
      '3'.repeat(64),
      '4'.repeat(64),
      mtpPinHash,
    ].join(' ')

    writeFixture(
      dir,
      'scripts/smolmaxxing/model.pin',
      `org/model\n${'e'.repeat(40)}\nmodel.gguf\n${modelDigest}\n1024\n`,
    )
    writeFixture(dir, 'scripts/smolmaxxing/mtp.pin', mtpPinContent)
    writeFixture(dir, 'scripts/boot/metal/guest.pin', `${validGuestPin}\n`)

    expect(checkPinCoupling(dir).ok).toBe(true)

    // Mutate mtp.pin without updating guest.pin -> rejected.
    writeFixture(dir, 'scripts/smolmaxxing/mtp.pin', `${mtpPinContent}\n`)
    const mtpDrift = checkPinCoupling(dir)
    expect(mtpDrift.ok).toBe(false)
    expect(mtpDrift.errors[0]).toContain('mtp.pin changed')

    // Restore mtp.pin, mutate model.pin -> rejected.
    writeFixture(dir, 'scripts/smolmaxxing/mtp.pin', mtpPinContent)
    writeFixture(
      dir,
      'scripts/smolmaxxing/model.pin',
      `org/model\n${'e'.repeat(40)}\nmodel.gguf\n${'f'.repeat(64)}\n1024\n`,
    )
    const modelDrift = checkPinCoupling(dir)
    expect(modelDrift.ok).toBe(false)
    expect(modelDrift.errors[0]).toContain('model.pin changed')

    // 4-field guest.pin while mtp.pin exists -> rejected.
    writeFixture(
      dir,
      'scripts/smolmaxxing/model.pin',
      `org/model\n${'e'.repeat(40)}\nmodel.gguf\n${modelDigest}\n1024\n`,
    )
    writeFixture(
      dir,
      'scripts/boot/metal/guest.pin',
      `ghcr.io/aiahpkg/aiah-llama@sha256:${'1'.repeat(64)} ${'2'.repeat(64)} ${modelDigest} ${'3'.repeat(64)}\n`,
    )
    const fourField = checkPinCoupling(dir)
    expect(fourField.ok).toBe(false)
    expect(fourField.errors[0]).toContain('only has 4 fields')
  })

  it('enforces .config/release.json and workspace package version sync', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: '@aiah/core', version: '0.2.2' }),
    )
    writeFixture(
      dir,
      '.config/release.json',
      JSON.stringify({ tag: 'v0.2.2', assets: [] }),
    )
    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({
        name: '@aiah/node',
        version: '0.2.2',
      }),
    )
    expect(checkReleaseSync(dir).ok).toBe(true)

    // Runtime dependencies in published packages -> rejected.
    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({
        name: '@aiah/node',
        version: '0.2.2',
        dependencies: { '@aiah/core': '0.2.2' },
      }),
    )
    const runtimeDep = checkReleaseSync(dir)
    expect(runtimeDep.ok).toBe(false)
    expect(runtimeDep.errors[0]).toContain('zero runtime dependencies')

    // Stale release.json tag -> rejected.
    writeFixture(
      dir,
      '.config/release.json',
      JSON.stringify({ tag: 'v0.1.1', assets: [] }),
    )
    const staleTag = checkReleaseSync(dir)
    expect(staleTag.ok).toBe(false)
    expect(staleTag.errors[0]).toContain('does not match package.json version')

    // Diverged workspace package version -> rejected.
    writeFixture(
      dir,
      '.config/release.json',
      JSON.stringify({ tag: 'v0.2.2', assets: [] }),
    )
    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({
        name: '@aiah/node',
        version: '0.2.1',
        dependencies: { '@aiah/core': '0.2.1' },
      }),
    )
    const wsDrift = checkReleaseSync(dir)
    expect(wsDrift.ok).toBe(false)
    expect(wsDrift.errors).toHaveLength(3)
  })

  it('enforces .oxfmtrc.json, .oxlintrc.json, and repository-commands.json native/patch guards', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      '.oxfmtrc.json',
      JSON.stringify({ ignorePatterns: [...REQUIRED_OXFMT_IGNORES] }),
    )
    writeFixture(
      dir,
      '.oxlintrc.json',
      JSON.stringify({ ignorePatterns: [...REQUIRED_OXLINT_IGNORES] }),
    )
    writeFixture(
      dir,
      '.config/repository-commands.json',
      JSON.stringify({
        fileTools: { format: [{ extensions: ['.ts', '.mts', '.json'] }] },
      }),
    )
    expect(REQUIRED_OXFMT_IGNORES).toContain('upstream/**')
    expect(REQUIRED_OXLINT_IGNORES).toContain('upstream/**')
    expect(checkFormatterGuards(dir).ok).toBe(true)

    // Drop *.inc from .oxfmtrc.json and add .inc to format extensions -> rejected.
    writeFixture(
      dir,
      '.oxfmtrc.json',
      JSON.stringify({
        ignorePatterns: REQUIRED_OXFMT_IGNORES.filter(p => p !== '*.inc'),
      }),
    )
    writeFixture(
      dir,
      '.config/repository-commands.json',
      JSON.stringify({
        fileTools: { format: [{ extensions: ['.ts', '.inc'] }] },
      }),
    )
    const guardFail = checkFormatterGuards(dir)
    expect(guardFail.ok).toBe(false)
    expect(guardFail.errors.some(e => e.includes('*.inc'))).toBe(true)
    expect(guardFail.errors.some(e => e.includes('".inc"'))).toBe(true)
  })

  it('enforces package.json <-> pnpm-workspace.yaml <-> pnpm-lock.yaml consistency', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        dependencies: { alpha: 'catalog:' },
        devDependencies: { beta: '1.2.3', gamma: 'catalog:' },
      }),
    )
    writeFixture(
      dir,
      'pnpm-workspace.yaml',
      [
        'catalog:',
        '  alpha: 2.0.0',
        '  gamma: 3.1.0',
        'overrides:',
        '  gamma: 3.0.9',
      ].join('\n'),
    )
    writeFixture(
      dir,
      'pnpm-lock.yaml',
      [
        '---',
        "lockfileVersion: '9.0'",
        'importers:',
        '  .:',
        '    packageManagerDependencies:',
        '      pnpm:',
        "        specifier: '>=12.12.0'",
        '        version: 12.12.0',
        '---',
        "lockfileVersion: '9.0'",
        'catalogs:',
        '  default:',
        '    alpha:',
        '      specifier: 2.0.0',
        '      version: 2.0.0',
        'importers:',
        '  .:',
        '    dependencies:',
        '      alpha:',
        "        specifier: 'catalog:'",
        '        version: 2.0.0',
        '    devDependencies:',
        '      beta:',
        '        specifier: 1.2.3',
        '        version: 1.2.3',
        '      gamma:',
        '        specifier: 3.0.9',
        '        version: 3.0.9',
      ].join('\n'),
    )

    expect(checkLockfileSync(dir).ok).toBe(true)

    // Drift beta version and add orphan dep -> both caught.
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        dependencies: { alpha: 'catalog:', delta: '1.0.0' },
        devDependencies: { beta: '1.2.4' },
      }),
    )
    const drift = checkLockfileSync(dir)
    expect(drift.ok).toBe(false)
    expect(drift.errors.some(e => e.includes('dependencies.delta'))).toBe(true)
    expect(drift.errors.some(e => e.includes('devDependencies.beta'))).toBe(
      true,
    )
    expect(drift.errors.some(e => e.includes('gamma is orphaned'))).toBe(true)

    // Missing patch file or missing lockfile patchedDependencies entry -> caught.
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        dependencies: { alpha: 'catalog:' },
        devDependencies: { beta: '1.2.3', gamma: 'catalog:' },
      }),
    )
    writeFixture(
      dir,
      'pnpm-workspace.yaml',
      [
        'catalog:',
        '  alpha: 2.0.0',
        '  gamma: 3.1.0',
        'overrides:',
        '  gamma: 3.0.9',
        'patchedDependencies:',
        '  beta@1.2.3: patches/beta@1.2.3.patch',
      ].join('\n'),
    )
    const patchDrift = checkLockfileSync(dir)
    expect(patchDrift.ok).toBe(false)
    expect(patchDrift.errors.some(e => e.includes('missing patch file'))).toBe(
      true,
    )
    expect(
      patchDrift.errors.some(e =>
        e.includes('missing from pnpm-lock.yaml patchedDependencies'),
      ),
    ).toBe(true)
  })

  it('enforces public API naming, docs/api.md links/tables, and staged src/docs/test coupling', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'src/index.mts',
      'export const AIAH_MODE_ENV_VAR = "AIAH_MODE"\nexport function createAiahModel() {}\n',
    )
    writeFixture(
      dir,
      'docs/api.md',
      '# API\n\n| Export | Source |\n| --- | --- |\n| `AIAH_MODE_ENV_VAR`, `createAiahModel` | [index](../src/index.mts) |\n',
    )
    writeFixture(dir, 'test/unit/api.test.mts', 'export {}\n')

    expect(checkApiSync(dir).ok).toBe(true)
    expect(
      checkApiSync(dir, [
        'src/index.mts',
        'docs/api.md',
        'test/unit/api.test.mts',
      ]).ok,
    ).toBe(true)

    // Wildcard re-export in public entrypoint -> rejected.
    writeFixture(dir, 'src/other.mts', 'export const extraHelper = 2\n')
    writeFixture(
      dir,
      'src/index.mts',
      'export const AIAH_MODE_ENV_VAR = "AIAH_MODE"\nexport function createAiahModel() {}\nexport * from "./other.mts"\n',
    )
    const wildcardFail = checkApiSync(dir)
    expect(wildcardFail.ok).toBe(false)
    expect(
      wildcardFail.errors.some(e => e.includes('uses wildcard re-export')),
    ).toBe(true)

    // Bidirectional ratchet: undocumented export fails unless allowlisted, and stale allowlist fails.
    writeFixture(
      dir,
      'src/index.mts',
      'export const AIAH_MODE_ENV_VAR = "AIAH_MODE"\nexport function createAiahModel() {}\nexport function undocumentedHelper() {}\n',
    )
    const undocFail = checkApiSync(dir)
    expect(undocFail.ok).toBe(false)
    expect(
      undocFail.errors.some(e =>
        e.includes('Public export "undocumentedHelper" is not documented'),
      ),
    ).toBe(true)

    writeFixture(
      dir,
      API_UNDOCUMENTED_ALLOWLIST_PATH,
      JSON.stringify(['undocumentedHelper']),
    )
    expect(checkApiSync(dir).ok).toBe(true)

    writeFixture(
      dir,
      API_UNDOCUMENTED_ALLOWLIST_PATH,
      JSON.stringify(['undocumentedHelper', 'createAiahModel', 'removedSym']),
    )
    const staleAllow = checkApiSync(dir)
    expect(staleAllow.ok).toBe(false)
    expect(
      staleAllow.errors.some(e =>
        e.includes('"createAiahModel" is now documented'),
      ),
    ).toBe(true)
    expect(
      staleAllow.errors.some(e =>
        e.includes('"removedSym" is no longer exported'),
      ),
    ).toBe(true)

    // Reset clean fixture before continuing checks.
    writeFixture(
      dir,
      'src/index.mts',
      'export const AIAH_MODE_ENV_VAR = "AIAH_MODE"\nexport function createAiahModel() {}\n',
    )
    writeFixture(dir, API_UNDOCUMENTED_ALLOWLIST_PATH, '[]')

    // Staged src/index.mts without docs/ and test/ -> rejected.
    const stagedDrift = checkApiSync(dir, ['src/index.mts'])
    expect(stagedDrift.ok).toBe(false)
    expect(
      stagedDrift.errors.some(e => e.includes('without updating docs/')),
    ).toBe(true)
    expect(
      stagedDrift.errors.some(e => e.includes('without updating test/')),
    ).toBe(true)

    // Non-AIAH env var + broken link + phantom export -> all rejected.
    writeFixture(
      dir,
      'src/index.mts',
      'export const FOO_ENV_VAR = "FOO"\nexport function createAiahModel() {}\n',
    )
    writeFixture(
      dir,
      'docs/api.md',
      '# API\n\n| Export | Source |\n| --- | --- |\n| `ghostExport` | [missing](../src/missing.mts) |\n',
    )
    const apiErrors = checkApiSync(dir)
    expect(apiErrors.ok).toBe(false)
    expect(apiErrors.errors.some(e => e.includes('FOO_ENV_VAR'))).toBe(true)
    expect(apiErrors.errors.some(e => e.includes('Broken link'))).toBe(true)
    expect(apiErrors.errors.some(e => e.includes('ghostExport'))).toBe(true)

    // Wildcard re-exports (export * from) are followed and commented exports are ignored.
    writeFixture(dir, 'src/sub.mts', 'export function fromSubmodule() {}\n')
    writeFixture(
      dir,
      'src/index.mts',
      [
        '// export const LEGACY_ENV_VAR = "LEGACY"',
        '/* export function commentedOut() {} */',
        'export { fromSubmodule } from "./sub.mts"',
      ].join('\n'),
    )
    writeFixture(
      dir,
      'docs/api.md',
      '# API\n\n| Export | Source |\n| --- | --- |\n| `fromSubmodule` | [sub](../src/sub.mts) |\n',
    )
    expect(checkApiSync(dir).ok).toBe(true)
  })

  it('enforces 40-char SHA pinning on all external GitHub Actions using YAML AST', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      '.github/workflows/ci.yml',
      [
        'jobs:',
        '  test:',
        '    steps:',
        `      - uses: actions/checkout@${'a'.repeat(40)} # v6`,
        '      - uses: ./.github/actions/local',
        '      - uses: docker://alpine:3.20',
        '      - name: Shell script mentioning uses syntax',
        '        run: |',
        '          cat <<EOF',
        '          uses: actions/checkout@v4',
        '          EOF',
      ].join('\n'),
    )
    expect(checkActionsShaPins(dir).ok).toBe(true)

    writeFixture(
      dir,
      '.github/workflows/bad.yml',
      [
        'jobs:',
        '  test:',
        '    steps:',
        '      - uses: actions/checkout@v4',
        '      - { uses: actions/setup-node@main }',
        '  reusable:',
        '    uses: org/repo/.github/workflows/shared.yml@v2',
      ].join('\n'),
    )
    const unpinned = checkActionsShaPins(dir)
    expect(unpinned.ok).toBe(false)
    expect(unpinned.errors).toHaveLength(3)
    expect(unpinned.errors[0]).toContain('actions/checkout@v4')
    expect(unpinned.errors[1]).toContain('actions/setup-node@main')
    expect(unpinned.errors[2]).toContain(
      'org/repo/.github/workflows/shared.yml@v2',
    )
  })

  it('enforces Vowen-aligned coverage SVG badges and README raw-GitHub markup', () => {
    const dir = makeTempDir()
    const svg = coverageBadgeSvg(99)
    const ref = coverageBadgeRef('aiahpkg/aiah', svg, 'assets/coverage.svg')
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        name: '@aiah/core',
        private: false,
        repository: {
          type: 'git',
          url: 'git+https://github.com/aiahpkg/aiah.git',
        },
      }),
    )
    writeFixture(dir, 'assets/coverage.svg', svg)
    writeFixture(dir, 'README.md', `# aiah\n\n${ref}\n`)
    expect(checkCoverageBadges(dir).ok).toBe(true)

    // Relative src on a published package -> rejected.
    writeFixture(
      dir,
      'README.md',
      '# aiah\n\n<picture><img src="assets/coverage.svg?v=66258ab9f3b4" height="20" alt="Coverage" /></picture>\n',
    )
    const relDrift = checkCoverageBadges(dir)
    expect(relDrift.ok).toBe(false)
    expect(relDrift.errors[0]).toContain(
      'raw.githubusercontent.com/aiahpkg/aiah/HEAD',
    )

    // Legacy "Source lines" SVG -> rejected.
    writeFixture(dir, 'README.md', `# aiah\n\n${ref}\n`)
    writeFixture(
      dir,
      'assets/coverage.svg',
      '<svg xmlns="http://www.w3.org/2000/svg" width="161" height="20" role="img" aria-label="Source lines: 99.61%"></svg>\n',
    )
    const legacySvg = checkCoverageBadges(dir)
    expect(legacySvg.ok).toBe(false)
    expect(legacySvg.errors[0]).toContain('not a Vowen-aligned coverage badge')

    // SVG XSS attempt -> rejected.
    writeFixture(
      dir,
      'assets/coverage.svg',
      `${svg.replace('</svg>', '<script>alert(1)</script></svg>')}`,
    )
    const xssSvg = checkCoverageBadges(dir)
    expect(xssSvg.ok).toBe(false)
    expect(xssSvg.errors.some(e => e.includes('<script>'))).toBe(true)

    // Workspace package badge missing SVG -> rejected; valid workspace package badge -> accepted.
    writeFixture(dir, 'assets/coverage.svg', svg)
    const pkgSvg = coverageBadgeSvg(100)
    const pkgRef = coverageBadgeRef(
      'aiahpkg/aiah',
      pkgSvg,
      'packages/node/assets/coverage.svg',
    )
    writeFixture(dir, 'packages/node/README.md', `# @aiah/node\n\n${pkgRef}\n`)
    const missingPkgSvg = checkCoverageBadges(dir)
    expect(missingPkgSvg.ok).toBe(false)
    expect(missingPkgSvg.errors[0]).toContain('does not exist')

    writeFixture(dir, 'packages/node/assets/coverage.svg', pkgSvg)
    expect(checkCoverageBadges(dir).ok).toBe(true)

    // Publishable package missing GitHub repository slug -> rejected without bogus relative-path error.
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: '@aiah/core', private: false }),
    )
    const missingSlug = checkCoverageBadges(dir)
    expect(missingSlug.ok).toBe(false)
    expect(missingSlug.errors).toHaveLength(1)
    expect(missingSlug.errors[0]).toContain('missing a GitHub repository')

    // Out-of-range SVG percentage (>100%) -> rejected.
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        name: '@aiah/core',
        private: false,
        repository: 'aiahpkg/aiah',
      }),
    )
    const bogus150Svg = renderCoverageBadge('150%', '#48bb78')
    const bogus150Ref = coverageBadgeRef(
      'aiahpkg/aiah',
      bogus150Svg,
      'assets/coverage.svg',
    )
    writeFixture(dir, 'assets/coverage.svg', bogus150Svg)
    writeFixture(dir, 'README.md', `# aiah\n\n${bogus150Ref}\n`)
    const outOfRange = checkCoverageBadges(dir)
    expect(outOfRange.ok).toBe(false)
    expect(outOfRange.errors[0]).toContain('out-of-range coverage percentage')

    // Duplicate/stale badge alongside valid badge -> rejected.
    writeFixture(dir, 'assets/coverage.svg', svg)
    writeFixture(
      dir,
      'README.md',
      `# aiah\n\n${ref}\n![Coverage](https://img.shields.io/badge/coverage-50%25-red)\n`,
    )
    const duplicateBadge = checkCoverageBadges(dir)
    expect(duplicateBadge.ok).toBe(false)
    expect(duplicateBadge.errors[0]).toContain('duplicate or stale')

    // Unrecognized third-party coverage badge -> rejected even when no SVG exists.
    const thirdPartyDir = makeTempDir()
    writeFixture(
      thirdPartyDir,
      'package.json',
      JSON.stringify({
        name: '@aiah/core',
        private: false,
        repository: 'aiahpkg/aiah',
      }),
    )
    writeFixture(
      thirdPartyDir,
      'README.md',
      '# aiah\n\n<img alt="Coverage" src="https://codecov.io/gh/aiahpkg/aiah/badge.svg" />\n',
    )
    const thirdParty = checkCoverageBadges(thirdPartyDir)
    expect(thirdParty.ok).toBe(false)
    expect(
      thirdParty.errors.some(e => e.includes('unrecognized coverage badge')),
    ).toBe(true)

    // Private monorepo uses README-relative paths (assets/coverage.svg inside packages/node/README.md).
    const privateDir = makeTempDir()
    writeFixture(
      privateDir,
      'package.json',
      JSON.stringify({ name: '@aiah/private', private: true }),
    )
    writeFixture(
      privateDir,
      'packages/node/package.json',
      JSON.stringify({ name: '@aiah/private-node', private: true }),
    )
    writeFixture(privateDir, 'packages/node/assets/coverage.svg', pkgSvg)
    const privatePkgRef = coverageBadgeRef(
      undefined,
      pkgSvg,
      'packages/node/assets/coverage.svg',
      'packages/node/README.md',
    )
    expect(privatePkgRef).toContain('src="assets/coverage.svg?v=')
    writeFixture(
      privateDir,
      'packages/node/README.md',
      `# @aiah/private-node\n\n${privatePkgRef}\n`,
    )
    expect(checkCoverageBadges(privateDir).ok).toBe(true)
  })

  it('supports --list, --list-checks, --only, --json, and rejects unknown codify check names via CLI', () => {
    const script = path.join(REPO_ROOT, 'scripts/check/codify.mts')

    const listRes = spawnSync(process.execPath, [script, '--list', '--json'], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
    })
    expect(listRes.status).toBe(0)
    expect(JSON.parse(listRes.stdout)).toEqual({ checks: ALL_CODIFY_IDS })

    const listChecksRes = spawnSync(
      process.execPath,
      [script, '--list-checks', '--json'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(listChecksRes.status).toBe(0)
    expect(JSON.parse(listChecksRes.stdout)).toEqual({ checks: ALL_CODIFY_IDS })

    const onlyRes = spawnSync(
      process.execPath,
      [script, '--only', 'pin-coupling,release-sync', '--json'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(onlyRes.status).toBe(0)
    const report = JSON.parse(onlyRes.stdout) as {
      ok: boolean
      checks: Array<{ id: string; ok: boolean }>
    }
    expect(report.ok).toBe(true)
    expect(report.checks.map(c => c.id)).toEqual([
      'pin-coupling',
      'release-sync',
    ])

    const badRes = spawnSync(
      process.execPath,
      [script, '--only', 'nonexistent-check'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(badRes.status).toBe(1)
    expect(badRes.stderr).toContain('Unknown codify check')

    const emptyOnlyRes = spawnSync(
      process.execPath,
      [script, '--only', ',,,'],
      {
        cwd: REPO_ROOT,
        encoding: 'utf8',
      },
    )
    expect(emptyOnlyRes.status).toBe(1)
    expect(emptyOnlyRes.stderr).toContain('requires at least one')
  })

  it('enforces script-meta-coverage across runnable scripts, relative imports, and mutates contracts', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'scripts/_shared/cli.mts',
      [
        'export function isMainModule() { return true }',
        'export function runMain(fn, meta) {',
        '  if (process.argv.includes("--describe")) {',
        '    process.stdout.write(JSON.stringify({ name: "good.mts", version: "1.0.0", description: meta.describe }) + "\\n")',
        '    return',
        '  }',
        '  return fn()',
        '}',
      ].join('\n'),
    )
    writeFixture(
      dir,
      'scripts/good.mts',
      [
        "import { isMainModule, runMain } from './_shared/cli.mts'",
        "export const SCRIPT_META = { describe: 'Good CLI script.', mutates: false }",
        'if (isMainModule(import.meta.url)) { void runMain(() => 0, SCRIPT_META) }',
      ].join('\n'),
    )
    writeFixture(
      dir,
      'scripts/lib.mts',
      'export function helper() { return 42 }\n',
    )
    expect(checkScriptMetaCoverage(dir).ok).toBe(true)

    // Missing mutates, missing runMain/describe, and broken relative import -> all caught.
    writeFixture(
      dir,
      'scripts/bad.mts',
      [
        "import './missing-helper.mts'",
        'if (isMainModule(import.meta.url)) { console.log("hi") }',
      ].join('\n'),
    )
    const bad = checkScriptMetaCoverage(dir)
    expect(bad.ok).toBe(false)
    expect(bad.errors.some(e => e.includes('runMain'))).toBe(true)
    expect(bad.errors.some(e => e.includes('SCRIPT_META.describe'))).toBe(true)
    expect(bad.errors.some(e => e.includes('SCRIPT_META.mutates'))).toBe(true)
    expect(
      bad.errors.some(e => e.includes('imports missing relative module')),
    ).toBe(true)

    // Relative import scanner handles static, dynamic, wrapped multiline `from`, and regex literals with quotes while ignoring string literals.
    const extracted = extractRelativeImportTargets(
      [
        "import { a } from './one.mts'",
        "export * from '../two.mts'",
        'const quoteRe = /([\'"`])/g',
        "const apostropheRe = /don't/",
        'const code = "import { fake } from \'./not-an-import.mts\'"',
        'import {\n  wrapped,\n} from\n  "./four.mts"',
        "const setupPath = './setup-brew.mts'",
        'await import(setupPath)',
        "await import('./three.mts')",
      ].join('\n'),
    )
    expect(extracted).toEqual([
      '../two.mts',
      './four.mts',
      './one.mts',
      './setup-brew.mts',
      './three.mts',
    ])

    // Verify package.json .vowen/scripts/** --describe --json and mutating --dry-run/--json contract checks.
    const pkgDir = makeTempDir()
    writeFixture(
      pkgDir,
      'package.json',
      JSON.stringify({
        name: 'fixture',
        version: '1.0.0',
        scripts: {
          'publish:npm': 'node .vowen/scripts/publish/npm.mts',
        },
      }),
    )
    writeFixture(
      pkgDir,
      '.vowen/scripts/publish/npm.mts',
      'export const SCRIPT_META = { describe: "Publish.", mutates: true }\nconsole.log("not json")\n',
    )
    const missingContract = checkScriptMetaCoverage(pkgDir)
    expect(missingContract.ok).toBe(false)
    expect(
      missingContract.errors.some(e => e.includes('--describe --json')),
    ).toBe(true)
    expect(missingContract.errors.some(e => e.includes('--dry-run'))).toBe(true)
  })

  it('enforces bot-config-sync against schema and package.json scripts', () => {
    const dir = makeTempDir()
    const realSchema = readFileSync(
      path.join(REPO_ROOT, '.config/aiah-bot.schema.json'),
      'utf8',
    )
    const realConfig = JSON.parse(
      readFileSync(path.join(REPO_ROOT, '.config/aiah-bot.json'), 'utf8'),
    ) as Record<string, unknown>
    writeFixture(dir, '.config/aiah-bot.schema.json', realSchema)
    writeFixture(dir, '.config/aiah-bot.json', JSON.stringify(realConfig))
    writeFixture(
      dir,
      'package.json',
      readFileSync(path.join(REPO_ROOT, 'package.json'), 'utf8'),
    )
    expect(checkBotConfigSync(dir).ok).toBe(true)

    // Remove check:codify and point to a nonexistent npm script + invalid field.
    const broken = structuredClone(realConfig) as {
      unknownProp?: boolean
      checks: {
        allowed: Record<
          string,
          {
            command: string[]
            allowSingleFile: boolean
            allowFlags: string[]
            description: string
          }
        >
      }
    }
    broken.unknownProp = true
    delete broken.checks.allowed['check:codify']
    broken.checks.allowed['phantom'] = {
      command: ['pnpm', 'run', 'does:not:exist'],
      allowSingleFile: false,
      allowFlags: [],
      description: 'Phantom script.',
    }
    writeFixture(dir, '.config/aiah-bot.json', JSON.stringify(broken))
    const fail = checkBotConfigSync(dir)
    expect(fail.ok).toBe(false)
    expect(fail.errors.some(e => e.includes('unknownProp'))).toBe(true)
    expect(fail.errors.some(e => e.includes('check:codify'))).toBe(true)
    expect(fail.errors.some(e => e.includes('does:not:exist'))).toBe(true)
  })

  it('enforces thin-workflows ratcheted inline run-step line budget', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      '.github/workflows/ok.yml',
      [
        'jobs:',
        '  test:',
        '    steps:',
        '      - name: Thin step',
        '        run: pnpm run check',
      ].join('\n'),
    )
    expect(checkThinWorkflows(dir, 10).ok).toBe(true)

    const longBody = Array.from(
      { length: 12 },
      (_, i) => `          echo ${i}`,
    ).join('\n')
    writeFixture(
      dir,
      '.github/workflows/fat.yml',
      [
        'jobs:',
        '  build:',
        '    steps:',
        '      - name: Fat inline bash',
        '        run: |',
        longBody,
      ].join('\n'),
    )
    const fail = checkThinWorkflows(dir, 10)
    expect(fail.ok).toBe(false)
    expect(fail.errors[0]).toContain('12 lines (budget <= 10)')
  })

  it('enforces hooks-integrity including local git core.hooksPath mismatches', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      '.git-hooks/pre-commit',
      '#!/usr/bin/env bash\nnode scripts/check/codify.mts --staged\n',
    )
    writeFixture(
      dir,
      '.git-hooks/pre-push',
      '#!/usr/bin/env bash\nnode scripts/check/codify.mts\n',
    )
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        scripts: { 'setup:hooks': 'git config core.hooksPath .git-hooks' },
      }),
    )
    // Not executable yet -> rejected on POSIX.
    if (process.platform !== 'win32') {
      expect(checkHooksIntegrity(dir).ok).toBe(false)
    }
    spawnSync('chmod', [
      '+x',
      path.join(dir, '.git-hooks/pre-commit'),
      path.join(dir, '.git-hooks/pre-push'),
    ])
    expect(checkHooksIntegrity(dir).ok).toBe(true)

    // Initialize a temp git repo with unset core.hooksPath -> fails locally, passes in CI!
    spawnSync('git', ['init', '-q'], { cwd: dir })
    const unsetLocal = checkHooksIntegrity(dir, {})
    expect(unsetLocal.ok).toBe(false)
    expect(unsetLocal.errors[0]).toContain('is not configured')
    expect(checkHooksIntegrity(dir, { CI: 'true' }).ok).toBe(true)

    // Wrong core.hooksPath -> rejected even in CI!
    spawnSync('git', ['config', '--local', 'core.hooksPath', '.githooks'], {
      cwd: dir,
    })
    const wrongPath = checkHooksIntegrity(dir, { CI: 'true' })
    expect(wrongPath.ok).toBe(false)
    expect(wrongPath.errors[0]).toContain('.githooks')

    // Fix core.hooksPath -> passes!
    spawnSync('git', ['config', '--local', 'core.hooksPath', '.git-hooks'], {
      cwd: dir,
    })
    expect(checkHooksIntegrity(dir, {}).ok).toBe(true)
  })

  it('rejects partially-staged and unstaged codify-governed files in --staged mode and resolves --diff-base', () => {
    const dir = makeTempDir()
    spawnSync('git', ['init', '-q'], { cwd: dir })
    spawnSync('git', ['config', 'user.email', 'test@example.com'], { cwd: dir })
    spawnSync('git', ['config', 'user.name', 'Test'], { cwd: dir })
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: 'x', version: '1.0.0' }),
    )
    writeFixture(dir, '.config/release.json', JSON.stringify({ tag: 'v1.0.0' }))
    writeFixture(dir, 'src/index.mts', 'export function a() {}\n')
    spawnSync('git', ['add', '.'], { cwd: dir })
    spawnSync(
      'git',
      [
        '-c',
        'commit.gpgsign=false',
        'commit',
        '--no-verify',
        '-q',
        '-m',
        'init',
      ],
      { cwd: dir },
    )

    // Clean index -> passes.
    expect(checkStagedCodifyFiles(dir).ok).toBe(true)

    // Stage package.json, then edit it again in working tree -> partially staged error!
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: 'x', version: '1.0.1' }),
    )
    spawnSync('git', ['add', 'package.json'], { cwd: dir })
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: 'x', version: '1.0.2' }),
    )
    const partial = checkStagedCodifyFiles(dir)
    expect(partial.ok).toBe(false)
    expect(partial.errors[0]).toContain(
      'stage all changes to package.json before committing',
    )

    // Stage all of package.json, leave .config/release.json unstaged -> unstaged manifest error!
    spawnSync('git', ['add', 'package.json'], { cwd: dir })
    writeFixture(dir, '.config/release.json', JSON.stringify({ tag: 'v1.0.2' }))
    const unstagedManifest = checkStagedCodifyFiles(dir)
    expect(unstagedManifest.ok).toBe(false)
    expect(unstagedManifest.errors[0]).toContain(
      'stage all changes to .config/release.json before committing',
    )

    // Stage .config/release.json too -> clean!
    spawnSync('git', ['add', '.config/release.json'], { cwd: dir })
    expect(checkStagedCodifyFiles(dir).ok).toBe(true)

    // Partially staged re-exported src/ file is also caught by checkStagedCodifyFiles.
    writeFixture(dir, 'src/helper.mts', 'export const h = 1\n')
    spawnSync('git', ['add', 'src/helper.mts'], { cwd: dir })
    writeFixture(dir, 'src/helper.mts', 'export const h = 2\n')
    const partialSrc = checkStagedCodifyFiles(dir)
    expect(partialSrc.ok).toBe(false)
    expect(partialSrc.errors[0]).toContain(
      'stage all changes to src/helper.mts before committing',
    )
    spawnSync('git', ['add', 'src/helper.mts'], { cwd: dir })

    // Commit a second commit touching src/index.mts -> getDiffBaseFiles finds it!
    writeFixture(
      dir,
      'src/index.mts',
      'export function a() {}\nexport function b() {}\n',
    )
    spawnSync('git', ['add', 'src/index.mts'], { cwd: dir })
    spawnSync(
      'git',
      [
        '-c',
        'commit.gpgsign=false',
        'commit',
        '--no-verify',
        '-q',
        '-m',
        'touch-api',
      ],
      { cwd: dir },
    )
    expect(getDiffBaseFiles(dir, 'HEAD~1')).toContain('src/index.mts')
    expect(() => getDiffBaseFiles(dir, 'nonexistent-ref-xyz')).toThrow(
      'Unable to resolve --diff-base',
    )
    expect(() => getDiffBaseFiles(dir, '--cached')).toThrow(
      'must not be empty or start with "-"',
    )
  })

  it('enforces sibling-isa-parity across single-file kernels and cross-file quant_avx2/quant_avx512 pairs', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/core.h',
      'static void foo_avx2(void) {}\nstatic void foo_avx512(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/gemma4.c',
      'static void bar_avx2(void) {}\nstatic void bar_avx512(void) {}\nstatic void only_in_512_avx512(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/moe.h',
      'static void m_avx2(void) {}\nstatic void m_avx512(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/moe_model.c',
      'static void moe_exp_sub_sum_avx2(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/quant.h',
      'static void store_tile8_avx2(void) {}\nstatic void store_tile16_avx512(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/qwen35.c',
      'static void baz_avx2(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/qwen35_mtp.c',
      'static void mtp_only_avx2(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/quant_avx2.c',
      '#include "quant.h"\nstatic void cross_only_avx2(void) {}\nstatic void misplaced_avx512(void) {}\n',
    )
    writeFixture(
      dir,
      'scripts/boot/metal/kernel/quant_avx512.c',
      '#include "config.h"\n#include "quant.h"\nstatic void misplaced_avx2(void) {}\n',
    )
    const parityFail = checkSiblingIsaParity(dir)
    expect(parityFail.ok).toBe(false)
    expect(
      parityFail.errors.some(e =>
        e.includes('only_in_512_avx512 without a sibling'),
      ),
    ).toBe(true)
    expect(
      parityFail.errors.some(e => e.includes('baz_avx2 without a sibling')),
    ).toBe(true)
    expect(
      parityFail.errors.some(e =>
        e.includes('mtp_only_avx2 without a sibling'),
      ),
    ).toBe(true)
    expect(
      parityFail.errors.some(e =>
        e.includes('cross_only_avx2 without a sibling'),
      ),
    ).toBe(true)
    expect(
      parityFail.errors.some(e =>
        e.includes('misplaced_avx512 inside the AVX2 translation unit'),
      ),
    ).toBe(true)
    expect(
      parityFail.errors.some(e =>
        e.includes('misplaced_avx2 inside the AVX-512 translation unit'),
      ),
    ).toBe(true)
    expect(
      parityFail.errors.some(e => e.includes('header includes diverge')),
    ).toBe(true)
    // Live repo passes sibling-isa-parity cleanly with >= 122 pairs.
    const live = checkSiblingIsaParity(REPO_ROOT)
    expect(live.ok).toBe(true)
    expect(live.summary).toContain('129 AVX2 <-> AVX-512')
  })

  it('enforces and auto-fixes dynamic .gitmodules submodule ignores and staged .gitmodules edits', () => {
    expect(
      extractGitmodulePaths(
        [
          '[submodule "upstream/a"]',
          '\tpath = upstream/a',
          '[submodule "vendor/dep"]',
          '\tpath = "vendor/dep/"',
          '[submodule "dup"]',
          '\tpath = ./vendor/dep',
        ].join('\n'),
      ),
    ).toEqual(['upstream/a', 'vendor/dep'])
    expect(patternCoversSubmodule('vendor/**', 'vendor/dep')).toBe(true)
    expect(patternCoversSubmodule('**/vendor/**', 'vendor/dep/sub')).toBe(true)
    expect(patternCoversSubmodule('vendor/dep', 'vendor/dep')).toBe(true)
    expect(patternCoversSubmodule('vendor/*', 'vendor/dep')).toBe(false)

    const dir = makeTempDir()
    writeFixture(
      dir,
      '.gitmodules',
      [
        '[submodule "upstream/smolmaxxing"]',
        '\tpath = upstream/smolmaxxing',
        '[submodule "vendor/dep"]',
        '\tpath = "vendor/dep"',
        '[submodule "third_party/nested/lib"]',
        '\tpath = third_party/nested/lib',
      ].join('\n'),
    )
    writeFixture(
      dir,
      '.oxfmtrc.json',
      JSON.stringify({ ignorePatterns: [...REQUIRED_OXFMT_IGNORES] }),
    )
    writeFixture(
      dir,
      '.oxlintrc.json',
      JSON.stringify({ ignorePatterns: [...REQUIRED_OXLINT_IGNORES] }),
    )

    const before = runCodifyChecks({ root: dir, only: ['formatter-guards'] })
    expect(before.ok).toBe(false)
    expect(
      before.checks[0]!.errors.some(e =>
        e.includes(
          '.oxfmtrc.json ignorePatterns does not ignore submodule "vendor/dep"',
        ),
      ),
    ).toBe(true)
    expect(
      before.checks[0]!.errors.some(e =>
        e.includes(
          '.oxlintrc.json ignorePatterns does not ignore submodule "third_party/nested/lib"',
        ),
      ),
    ).toBe(true)

    // Dry-run fix previews both files without writing.
    const dryFix = applyCodifyFixes(
      before,
      () => runCodifyChecks({ root: dir, only: ['formatter-guards'] }),
      { root: dir, dryRun: true },
    )
    expect(dryFix.fixed[0]?.changedFiles).toEqual([
      '.oxfmtrc.json',
      '.oxlintrc.json',
    ])
    expect(checkFormatterGuards(dir).ok).toBe(false)

    // Real fix adds vendor/** and third_party/** to both configs.
    const applied = applyCodifyFixes(
      before,
      () => runCodifyChecks({ root: dir, only: ['formatter-guards'] }),
      { root: dir, dryRun: false },
    )
    expect(applied.ok).toBe(true)
    expect(checkFormatterGuards(dir).ok).toBe(true)
    const oxfmtCfg = JSON.parse(
      readFileSync(path.join(dir, '.oxfmtrc.json'), 'utf8'),
    ) as { ignorePatterns: string[] }
    expect(oxfmtCfg.ignorePatterns).toContain('vendor/**')
    expect(oxfmtCfg.ignorePatterns).toContain('third_party/**')

    // Unstaged .gitmodules edit is caught in --staged mode.
    spawnSync('git', ['init', '-q'], { cwd: dir })
    spawnSync('git', ['config', 'user.email', 'test@example.com'], { cwd: dir })
    spawnSync('git', ['config', 'user.name', 'Test'], { cwd: dir })
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: 'x', version: '1.0.0' }),
    )
    spawnSync('git', ['add', '.'], { cwd: dir })
    spawnSync(
      'git',
      [
        '-c',
        'commit.gpgsign=false',
        'commit',
        '--no-verify',
        '-q',
        '-m',
        'init',
      ],
      { cwd: dir },
    )
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: 'x', version: '1.0.1' }),
    )
    spawnSync('git', ['add', 'package.json'], { cwd: dir })
    writeFixture(
      dir,
      '.gitmodules',
      '[submodule "extra/a"]\n\tpath = extra/a\n',
    )
    const stagedCheck = checkStagedCodifyFiles(dir)
    expect(stagedCheck.ok).toBe(false)
    expect(stagedCheck.errors[0]).toContain('.gitmodules')
  })

  it('enforces publish.json workspace allowlists and publish-npm orchestrator resilience invariants', () => {
    expect(checkPublishOrchestratorInvariants(REPO_ROOT)).toEqual([])

    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        name: '@aiah/core',
        version: '0.3.0',
        files: ['dist/**/*'],
      }),
    )
    writeFixture(
      dir,
      '.config/release.json',
      JSON.stringify({ tag: 'v0.3.0', assets: [] }),
    )
    writeFixture(
      dir,
      '.config/publish.json',
      JSON.stringify({ registry: 'npm', manifest: 'package.json' }),
    )
    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({ name: '@aiah/node', version: '0.3.0' }),
    )
    // Missing files allowlist on publishable workspace package -> rejected.
    const missingFiles = checkReleaseSync(dir)
    expect(missingFiles.ok).toBe(false)
    expect(
      missingFiles.errors.some(e =>
        e.includes(
          'packages/node/package.json: Package needs an explicit files allowlist.',
        ),
      ),
    ).toBe(true)

    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({
        name: '@aiah/node',
        version: '0.3.0',
        files: ['dist/**/*'],
      }),
    )
    expect(checkReleaseSync(dir).ok).toBe(true)

    // Copy real orchestrator into temp repo and verify each regression is caught.
    const realOrchestrator = readFileSync(
      path.join(REPO_ROOT, '.vowen/scripts/publish/npm.mts'),
      'utf8',
    )
    writeFixture(dir, '.vowen/scripts/publish/npm.mts', realOrchestrator)
    writeFixture(
      dir,
      'scripts/publish-npm.mts',
      "export * from '../.vowen/scripts/publish/npm.mts'\n",
    )
    expect(checkReleaseSync(dir).ok).toBe(true)

    // 1. Reorder bumpCheckCommitAndPush before runPreBumpChecks -> caught.
    writeFixture(
      dir,
      '.vowen/scripts/publish/npm.mts',
      realOrchestrator.replace(
        '    runPreBumpChecks(deps)\n    bumpCheckCommitAndPush(args, deps, plans, targetVersion)',
        '    bumpCheckCommitAndPush(args, deps, plans, targetVersion)\n    runPreBumpChecks(deps)',
      ),
    )
    expect(
      checkPublishOrchestratorInvariants(dir).some(e =>
        e.includes('violates pre-bump ordering invariant'),
      ),
    ).toBe(true)

    // 2. Drop --only scoped commit (even if mentioned in a comment!) -> caught.
    writeFixture(
      dir,
      '.vowen/scripts/publish/npm.mts',
      realOrchestrator.replace("'--only',", "// '--only'"),
    )
    expect(
      checkPublishOrchestratorInvariants(dir).some(e =>
        e.includes('scope git commit with "--only"'),
      ),
    ).toBe(true)

    // 3. Drop clean-tree check, rollback, and remote tag SHA check -> all caught.
    writeFixture(
      dir,
      '.vowen/scripts/publish/npm.mts',
      realOrchestrator
        .replace("'--porcelain'", "'--short'")
        .replaceAll('rollbackReleaseMutation(', 'noopRollback(')
        .replace('remoteTagSha === releaseSha', 'true'),
    )
    const multiViolations = checkPublishOrchestratorInvariants(dir)
    expect(multiViolations.some(e => e.includes("'--porcelain'"))).toBe(true)
    expect(
      multiViolations.some(e => e.includes('rollbackReleaseMutation')),
    ).toBe(true)
    expect(
      multiViolations.some(e =>
        e.includes('both local and remote tag SHAs match releaseSha'),
      ),
    ).toBe(true)
  })
})
