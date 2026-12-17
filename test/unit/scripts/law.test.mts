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
  ALL_LAW_IDS,
  checkActionsShaPins,
  checkApiSync,
  checkFormatterGuards,
  checkLockfileSync,
  checkPinCoupling,
  checkReleaseSync,
  REQUIRED_OXFMT_IGNORES,
  REQUIRED_OXLINT_IGNORES,
  runLawChecks,
} from '../../../scripts/check/law.mts'
import { REPO_ROOT } from '../../../scripts/paths/root.mts'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = mkdtempSync(path.join(tmpdir(), 'aiah-law-test-'))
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

describe('scripts/check/law.mts repository code-as-law checks', () => {
  it('passes all 7 laws on the live repository', () => {
    const report = runLawChecks({ root: REPO_ROOT })
    expect(report.checks.map(c => c.id)).toEqual(ALL_LAW_IDS)
    for (const check of report.checks) {
      expect(check.errors, `Law ${check.id} failed`).toEqual([])
      expect(check.ok, `Law ${check.id} ok`).toBe(true)
    }
    expect(report.ok).toBe(true)
  })

  it('ships executable .git-hooks/pre-commit and .git-hooks/pre-push wired to check:law', () => {
    for (const hook of ['pre-commit', 'pre-push']) {
      const hookPath = path.join(REPO_ROOT, '.git-hooks', hook)
      accessSync(hookPath, constants.X_OK)
      const content = readFileSync(hookPath, 'utf8')
      expect(content).toContain('scripts/check/law.mts')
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
        dependencies: { '@aiah/core': '0.2.2' },
      }),
    )
    expect(checkReleaseSync(dir).ok).toBe(true)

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
    expect(wsDrift.errors).toHaveLength(2)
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
      '# API\n\n| Export | Source |\n| --- | --- |\n| `createAiahModel` | [index](../src/index.mts) |\n',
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
        'export * from "./sub.mts"',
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

  it('supports --list, --only, --json, and rejects unknown law names via CLI', () => {
    const script = path.join(REPO_ROOT, 'scripts/check/law.mts')

    const listRes = spawnSync(process.execPath, [script, '--list', '--json'], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
    })
    expect(listRes.status).toBe(0)
    expect(JSON.parse(listRes.stdout)).toEqual({ laws: ALL_LAW_IDS })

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
      [script, '--only', 'nonexistent-law'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(badRes.status).toBe(1)
    expect(badRes.stderr).toContain('Unknown law check')
  })
})
