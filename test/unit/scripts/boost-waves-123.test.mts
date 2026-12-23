import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  coverageBadgeRef,
  coverageBadgeSvg,
} from '../../../scripts/_shared/coverage-badge.mts'
import {
  parseConcatenatedJsonArrays,
  readMetalPinSnapshot,
  runMetalPrune,
} from '../../../scripts/boot/metal/prune.mts'
import {
  MAX_SEA_BINARY_BYTES,
  smokeTestSeaBinary,
} from '../../../scripts/build-sea.mts'
import {
  applyCodifyFixes,
  checkCoverageBadges,
  checkPinCoupling,
  checkSchemasSync,
  checkSnippetsLockSync,
  findDynamicCodegenViolations,
  runCodifyChecks,
  syncSnippetsLock,
} from '../../../scripts/check/codify.mts'
import { runDoctor } from '../../../scripts/doctor.mts'
import { runNpmReject } from '../../../scripts/npm-reject.mts'
import { REPO_ROOT } from '../../../scripts/paths/root.mts'
import {
  buildSmolmaxxingCommands,
  runSmolmaxxingCli,
} from '../../../scripts/smolmaxxing/cli.mts'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = mkdtempSync(path.join(tmpdir(), 'aiah-waves123-'))
  tempDirs.push(dir)
  return dir
}

function writeFixture(root: string, rel: string, content: string): string {
  const full = path.join(root, rel)
  mkdirSync(path.dirname(full), { recursive: true })
  writeFileSync(full, content, 'utf8')
  return full
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('Wave 1.1: recipe runner & release:cut wiring', () => {
  it('runs cut-release recipe in dry-run JSON mode and handles unknown recipe cleanly in JSON mode', () => {
    const okRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/catalog.mts'),
        '--run',
        'cut-release',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(okRes.status).toBe(0)
    const report = JSON.parse(okRes.stdout) as {
      ok: boolean
      recipeId: string
      dryRun: boolean
      steps: unknown[]
    }
    expect(report.ok).toBe(true)
    expect(report.recipeId).toBe('cut-release')
    expect(report.dryRun).toBe(true)
    expect(report.steps.length).toBeGreaterThanOrEqual(5)

    const badRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/catalog.mts'),
        '--run',
        'nonexistent-recipe-id',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(badRes.status).toBe(1)
    const errPayload = JSON.parse(badRes.stdout) as {
      ok: boolean
      errors: string[]
    }
    expect(errPayload.ok).toBe(false)
    expect(errPayload.errors[0]).toContain('Unknown recipe')

    // Emulate `pnpm run release:cut -- --dry-run --json` where `--` appears after `--run cut-release`.
    const releaseCutRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/catalog.mts'),
        '--run',
        'cut-release',
        '--',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(releaseCutRes.status).toBe(0)
    expect(JSON.parse(releaseCutRes.stdout)).toMatchObject({
      ok: true,
      recipeId: 'cut-release',
      dryRun: true,
    })
  })
})

describe('Wave 1.2: scripts/boot/metal/prune.mts', () => {
  it('preserves pinned/tagged GHCR versions and active tokenizer caches, pruning only stale ones', () => {
    const dir = makeTempDir()
    const guestDigest = 'a'.repeat(64)
    const tokSha = 'b'.repeat(64)
    const runtimeDigest = 'c'.repeat(64)
    const untaggedStaleDigest = 'd'.repeat(64)
    const taggedDigest = 'e'.repeat(64)

    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        repository: { url: 'https://github.com/aiahpkg/aiah' },
      }),
    )
    writeFixture(
      dir,
      'scripts/boot/metal/guest.pin',
      `ghcr.io/aiahpkg/aiah-llama@sha256:${guestDigest} ${'1'.repeat(64)} ${'2'.repeat(64)} ${tokSha} ${'3'.repeat(64)} ${'4'.repeat(64)}\n`,
    )
    writeFixture(
      dir,
      'scripts/smolmaxxing/images.pin',
      `runtime ghcr.io/aiahpkg/aiah-llama@sha256:${runtimeDigest}\n`,
    )

    const pins = readMetalPinSnapshot(dir)
    expect(pins.preservedDigests).toEqual([
      `sha256:${guestDigest}`,
      `sha256:${runtimeDigest}`,
    ])
    expect(pins.preservedCacheKeys).toEqual([`aiah-metal-tok-v1-${tokSha}`])

    const ghcrPayload = JSON.stringify([
      {
        id: 1,
        name: `sha256:${guestDigest}`,
        metadata: { container: { tags: [] } },
      },
      {
        id: 2,
        name: `sha256:${runtimeDigest}`,
        metadata: { container: { tags: [] } },
      },
      {
        id: 3,
        name: `sha256:${taggedDigest}`,
        metadata: { container: { tags: ['latest'] } },
      },
      {
        id: 4,
        name: `sha256:${untaggedStaleDigest}`,
        metadata: { container: { tags: [] } },
      },
    ])
    const cachesPayload = JSON.stringify({
      actions_caches: [
        { id: 10, key: `aiah-metal-tok-v1-${tokSha}`, size_in_bytes: 1024 },
        { id: 11, key: 'aiah-metal-tok-v1-stale000', size_in_bytes: 2048 },
        { id: 12, key: 'aiah-metal-tokenizer-v0-old', size_in_bytes: 4096 },
        { id: 13, key: 'aiah-kvm-v1-unrelated', size_in_bytes: 8192 },
      ],
    })

    const deletedPaths: string[] = []
    const mockRun = (_cmd: string, args: readonly string[]): string => {
      if (args.includes('DELETE')) {
        deletedPaths.push(args[args.length - 1]!)
        return ''
      }
      if (args.some(a => a.includes('packages/container'))) {
        return ghcrPayload
      }
      return cachesPayload
    }

    // Dry-run never calls DELETE.
    const dry = runMetalPrune({ root: dir, dryRun: true }, { runCmd: mockRun })
    expect(dry.ok).toBe(true)
    expect(dry.verdict).toBe('dry-run')
    expect(dry.ghcr.preserved.map(v => v.id)).toEqual([1, 2, 3])
    expect(dry.ghcr.candidates.map(v => v.id)).toEqual([4])
    expect(dry.caches.preserved.map(c => c.id)).toEqual([10])
    expect(dry.caches.candidates.map(c => c.id)).toEqual([11, 12])
    expect(deletedPaths).toEqual([])

    // Live run deletes only untagged unpinned GHCR version and stale tokenizer caches.
    const live = runMetalPrune(
      { root: dir, dryRun: false },
      { runCmd: mockRun },
    )
    expect(live.ok).toBe(true)
    expect(live.verdict).toBe('pruned')
    expect(live.ghcr.deleted.map(v => v.id)).toEqual([4])
    expect(live.caches.deleted.map(c => c.id)).toEqual([11, 12])
    expect(deletedPaths).toEqual([
      'orgs/aiahpkg/packages/container/aiah-llama/versions/4',
      'repos/aiahpkg/aiah/actions/caches/11',
      'repos/aiahpkg/aiah/actions/caches/12',
    ])

    // --ghcr only skips caches.
    const ghcrOnly = runMetalPrune(
      { root: dir, ghcr: true, dryRun: true },
      { runCmd: mockRun },
    )
    expect(ghcrOnly.ghcr.enabled).toBe(true)
    expect(ghcrOnly.caches.enabled).toBe(false)

    // Dry-run gracefully reports unavailable when gh fails offline.
    const offlineDry = runMetalPrune(
      { root: dir, dryRun: true },
      {
        runCmd: () => {
          throw new Error('gh: not logged in')
        },
      },
    )
    expect(offlineDry.ok).toBe(true)
    expect(offlineDry.ghcr.status).toBe('unavailable')
    expect(offlineDry.caches.status).toBe('unavailable')
  })

  it('parses real gh api --paginate concatenated payloads without newlines, falls back orgs->users on 404, and isolates section status', () => {
    // gh api --paginate concatenates pages without newlines: `[...][...]` and `{...}{...}`.
    expect(
      parseConcatenatedJsonArrays<{ id: number }>('[{"id":1}][{"id":2}]'),
    ).toEqual([{ id: 1 }, { id: 2 }])
    expect(
      parseConcatenatedJsonArrays<{ actions_caches: Array<{ id: number }> }>(
        '{"actions_caches":[{"id":10}]}{"actions_caches":[{"id":11}]}',
      ),
    ).toEqual([
      { actions_caches: [{ id: 10 }] },
      { actions_caches: [{ id: 11 }] },
    ])
    expect(() => parseConcatenatedJsonArrays('not-json')).toThrow()

    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ repository: 'personaluser/demo' }),
    )
    const deletedPaths: string[] = []
    const fallbackRes = runMetalPrune(
      { root: dir, dryRun: false },
      {
        runCmd: (_cmd, args) => {
          const target = args[args.length - 1]!
          if (args.includes('DELETE')) {
            deletedPaths.push(target)
            if (target.includes('packages/container')) {
              throw new Error('500 delete error')
            }
            return ''
          }
          if (target.startsWith('orgs/')) {
            throw new Error('gh: HTTP 404 Not Found')
          }
          if (target.startsWith('users/')) {
            return '[{"id":7,"name":"sha256:aaa","metadata":{"container":{"tags":[]}}}][{"id":8,"name":"sha256:bbb","metadata":{"container":{"tags":["v1"]}}}]'
          }
          return '{"actions_caches":[{"id":20,"key":"aiah-metal-tok-v1-stale"}]}{"actions_caches":[{"id":21,"key":"aiah-metal-tokenizer-old"}]}'
        },
      },
    )
    expect(fallbackRes.ok).toBe(false)
    expect(fallbackRes.ghcr.status).toBe('error')
    // Caches section succeeded independently and must NOT be tainted by GHCR errors.
    expect(fallbackRes.caches.status).toBe('ok')
    expect(fallbackRes.caches.deleted.map(c => c.id)).toEqual([20, 21])
    expect(deletedPaths[0]).toBe(
      'users/personaluser/packages/container/aiah-llama/versions/7',
    )
  })
})

describe('Wave 1.3: scripts/npm-reject.mts', () => {
  it('handles dry-run, interactive reject + archive, clear-journal, and 401 guidance without touching live journal', () => {
    const dir = makeTempDir()
    const journalRel = '.cache/pulk/npm-publish/journal.json'

    // Missing journal -> nothing-to-reject.
    expect(runNpmReject({ root: dir }).verdict).toBe('nothing-to-reject')

    const journalContent = JSON.stringify({
      targetVersion: '0.3.0',
      staged: [
        { pkg: '@aiah/core', version: '0.3.0', stageId: 'stage-111' },
        { pkg: '@aiah/node', version: '0.3.0', stageId: 'stage-222' },
      ],
    })
    const journalAbs = writeFixture(dir, journalRel, journalContent)

    // Dry-run previews commands and archive path without modifying journal.
    const dry = runNpmReject({
      root: dir,
      dryRun: true,
      now: () => new Date('2026-12-21T06:00:00.000Z'),
    })
    expect(dry.ok).toBe(true)
    expect(dry.verdict).toBe('dry-run')
    expect(dry.commands).toEqual([
      ['pnpm', 'stage', 'reject', 'stage-111'],
      ['pnpm', 'stage', 'reject', 'stage-222'],
    ])
    expect(dry.archivedJournalPath).toContain('journal-rejected-v0.3.0-')
    expect(existsSync(journalAbs)).toBe(true)

    // 401 auth error preserves journal and returns clean guidance.
    const authFail = runNpmReject(
      { root: dir },
      {
        runInteractive: () => ({
          status: 1,
          output: 'ERR_PNPM_STAGE_REGISTRY_ERROR 401 Unauthorized',
        }),
      },
    )
    expect(authFail.ok).toBe(false)
    expect(authFail.verdict).toBe('unauthenticated')
    expect(authFail.guidance).toContain('npm login')
    expect(existsSync(journalAbs)).toBe(true)

    // Successful reject archives journal by default.
    const called: string[][] = []
    const archived = runNpmReject(
      {
        root: dir,
        now: () => new Date('2026-12-21T06:00:00.000Z'),
      },
      {
        runInteractive: (_cmd, args) => {
          called.push([...args])
          return { status: 0 }
        },
      },
    )
    expect(archived.ok).toBe(true)
    expect(archived.verdict).toBe('rejected')
    expect(archived.journalAction).toBe('archived')
    expect(called).toEqual([
      ['stage', 'reject', 'stage-111'],
      ['stage', 'reject', 'stage-222'],
    ])
    expect(existsSync(journalAbs)).toBe(false)
    expect(existsSync(archived.archivedJournalPath!)).toBe(true)

    // --clear-journal deletes journal.
    writeFixture(dir, journalRel, journalContent)
    const cleared = runNpmReject(
      { root: dir, clearJournal: true },
      { runInteractive: () => ({ status: 0 }) },
    )
    expect(cleared.ok).toBe(true)
    expect(cleared.journalAction).toBe('cleared')
    expect(existsSync(journalAbs)).toBe(false)

    // Mutually exclusive --clear-journal and --keep-journal must throw.
    writeFixture(dir, journalRel, journalContent)
    expect(() =>
      runNpmReject({ root: dir, clearJournal: true, keepJournal: true }),
    ).toThrow('mutually exclusive')

    // Malformed journal returns structured error instead of throwing raw SyntaxError.
    writeFixture(dir, journalRel, '{bad json')
    const malformed = runNpmReject({ root: dir, dryRun: true })
    expect(malformed.ok).toBe(false)
    expect(malformed.verdict).toBe('error')
    expect(malformed.error).toContain('Failed to parse publish journal')

    // Real subprocess 401 capture (no runInteractive mock): verify stderr 401 triggers verdict='unauthenticated'.
    writeFixture(dir, journalRel, journalContent)
    const fakeBin = path.join(dir, 'bin')
    mkdirSync(fakeBin, { recursive: true })
    const fakePnpm = path.join(fakeBin, 'pnpm')
    writeFileSync(
      fakePnpm,
      '#!/usr/bin/env bash\necho "stdout banner"\necho "ERR_PNPM_STAGE_REGISTRY_ERROR 401 Unauthorized" >&2\nexit 1\n',
      'utf8',
    )
    chmodSync(fakePnpm, 0o755)
    const prevPath = process.env['PATH']
    process.env['PATH'] = `${fakeBin}:${prevPath ?? ''}`
    try {
      const live401 = runNpmReject({ root: dir, json: true })
      expect(live401.ok).toBe(false)
      expect(live401.verdict).toBe('unauthenticated')
      expect(live401.guidance).toContain('npm login')
      expect(existsSync(journalAbs)).toBe(true)
    } finally {
      process.env['PATH'] = prevPath
    }
  })
})

describe('Wave 1.4: scripts/doctor.mts', () => {
  it('verifies node/pnpm engines, git hooksPath, gh auth, npm auth, and ../pulk checkout', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ engines: { node: '>=24', pnpm: '>=12.30.1' } }),
    )
    writeFixture(dir, '.git/HEAD', 'ref: refs/heads/main\n')

    const healthy = runDoctor(
      { root: dir },
      {
        nodeVersion: 'v24.5.0',
        fileExists: p =>
          p.includes('package.json') ||
          p.includes('.git') ||
          p.includes('pulk'),
        runCmd: (cmd, args) => {
          if (cmd === 'pnpm') {
            return { ok: true, stdout: '12.31.0', stderr: '' }
          }
          if (cmd === 'git' && args.includes('core.hooksPath')) {
            return { ok: true, stdout: '.git-hooks', stderr: '' }
          }
          if (cmd === 'gh') {
            return { ok: true, stdout: 'Logged in', stderr: '' }
          }
          if (cmd === 'npm') {
            return { ok: true, stdout: 'aiah-bot', stderr: '' }
          }
          return { ok: false, stdout: '', stderr: '' }
        },
      },
    )
    expect(healthy.ok).toBe(true)
    expect(healthy.healthy).toBe(true)
    expect(healthy.checks).toHaveLength(6)

    // Unsatisfied engines + missing hooksPath fail; missing auth warns unless --strict.
    const broken = runDoctor(
      { root: dir, strict: true },
      {
        nodeVersion: 'v20.0.0',
        fileExists: p => p.includes('package.json') || p.includes('.git'),
        runCmd: cmd => {
          if (cmd === 'pnpm') {
            return { ok: true, stdout: '10.0.0', stderr: '' }
          }
          return { ok: false, stdout: '', stderr: 'not logged in' }
        },
      },
    )
    expect(broken.ok).toBe(false)
    expect(broken.errors.some(e => e.includes('[node]'))).toBe(true)
    expect(broken.errors.some(e => e.includes('[pnpm]'))).toBe(true)
    expect(broken.errors.some(e => e.includes('[git-hooks]'))).toBe(true)
    expect(broken.errors.some(e => e.includes('[gh-auth]'))).toBe(true)
    expect(broken.errors.some(e => e.includes('[npm-auth]'))).toBe(true)
    expect(broken.errors.some(e => e.includes('[pulk-checkout]'))).toBe(true)
  })
})

describe('Wave 1.5 + Wave 2.1 + Wave 2.2: codify-fix, schemas-sync, snippets-lock-sync', () => {
  it('syncWorkspacePackageVersionsFix syncs version without rewriting forbidden runtime dependencies', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: '@aiah/core', version: '0.3.0' }),
    )
    writeFixture(dir, '.config/release.json', JSON.stringify({ tag: 'v0.2.0' }))
    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({
        name: '@aiah/node',
        version: '0.2.0',
        dependencies: { '@aiah/core': '0.2.0' },
      }),
    )

    const before = runCodifyChecks({ root: dir, only: ['release-sync'] })
    expect(before.ok).toBe(false)
    applyCodifyFixes(
      before,
      () => runCodifyChecks({ root: dir, only: ['release-sync'] }),
      { root: dir, dryRun: false },
    )
    const nodePkg = JSON.parse(
      readFileSync(path.join(dir, 'packages/node/package.json'), 'utf8'),
    ) as { version: string; dependencies: Record<string, string> }
    expect(nodePkg.version).toBe('0.3.0')
    // Must NOT rewrite forbidden runtime dependency!
    expect(nodePkg.dependencies['@aiah/core']).toBe('0.2.0')
  })

  it('auto-fixes drifted coverage badge SVG formatting and stale README references', () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({
        name: 'demo',
        private: false,
        repository: { url: 'https://github.com/aiahpkg/demo.git' },
      }),
    )
    const canonical = coverageBadgeSvg(99)
    // Intentionally drift SVG whitespace and README hash.
    writeFixture(dir, 'assets/coverage.svg', `${canonical} `)
    writeFixture(
      dir,
      'README.md',
      '# Demo\n\n<picture><img src="https://raw.githubusercontent.com/aiahpkg/demo/HEAD/assets/coverage.svg?v=000000000000" height="20" alt="Coverage" /></picture>\n',
    )

    const before = runCodifyChecks({ root: dir, only: ['coverage-badges'] })
    expect(before.ok).toBe(false)
    const fixed = applyCodifyFixes(
      before,
      () => runCodifyChecks({ root: dir, only: ['coverage-badges'] }),
      { root: dir, dryRun: false },
    )
    expect(fixed.ok).toBe(true)
    expect(checkCoverageBadges(dir).ok).toBe(true)
    const expectedRef = coverageBadgeRef(
      'aiahpkg/demo',
      canonical,
      'assets/coverage.svg',
      'README.md',
    )
    expect(readFileSync(path.join(dir, 'README.md'), 'utf8')).toContain(
      expectedRef,
    )
  })

  it('enforces schemas-sync parity, dynamic codegen ban, and --fix rebuild via ata build', () => {
    expect(
      findDynamicCodegenViolations(
        'x.compiled.mjs',
        'const fn = new Function("a", "return a")',
      ),
    ).toHaveLength(1)
    expect(
      findDynamicCodegenViolations(
        'x.compiled.mjs',
        'const x = (0, eval)("1")',
      ),
    ).toHaveLength(1)
    expect(
      findDynamicCodegenViolations(
        'x.compiled.mjs',
        'const fn = globalThis.Function("return 1")',
      ),
    ).toHaveLength(1)
    expect(
      findDynamicCodegenViolations(
        'x.compiled.mjs',
        'const fn = ({}).constructor.constructor("return 1")',
      ),
    ).toHaveLength(1)
    expect(
      findDynamicCodegenViolations(
        'x.compiled.mjs',
        '// eval("ok in comment")\nexport default () => true',
      ),
    ).toEqual([])

    const dir = makeTempDir()
    writeFixture(
      dir,
      'schemas/sample.json',
      JSON.stringify({
        type: 'object',
        properties: { ok: { type: 'boolean' } },
        required: ['ok'],
        additionalProperties: false,
      }),
    )
    writeFixture(
      dir,
      'src/schemas/generated/orphan.compiled.mjs',
      'export default () => eval("1")\n',
    )

    const before = runCodifyChecks({ root: dir, only: ['schemas-sync'] })
    expect(before.ok).toBe(false)
    expect(
      before.checks[0]?.errors.some(e => e.includes('Missing compiled')),
    ).toBe(true)
    expect(before.checks[0]?.errors.some(e => e.includes('Orphaned'))).toBe(
      true,
    )
    expect(
      before.checks[0]?.errors.some(e => e.includes('dynamic codegen')),
    ).toBe(true)

    const fixed = applyCodifyFixes(
      before,
      () => runCodifyChecks({ root: dir, only: ['schemas-sync'] }),
      { root: dir, dryRun: false },
    )
    expect(fixed.ok).toBe(true)
    expect(checkSchemasSync(dir).ok).toBe(true)
    expect(
      existsSync(path.join(dir, 'src/schemas/generated/orphan.compiled.mjs')),
    ).toBe(false)
    expect(
      existsSync(path.join(dir, 'src/schemas/generated/sample.compiled.mjs')),
    ).toBe(true)
    expect(
      existsSync(path.join(dir, 'src/schemas/generated/sample.compiled.d.mts')),
    ).toBe(true)
  })

  it('enforces snippets-lock-sync and handles mode 0444 lockfiles cleanly on --fix', () => {
    const dir = makeTempDir()
    writeFixture(dir, '.oxfmtrc.json', '{"semi":false}\n')
    const lockPath = writeFixture(
      dir,
      '.pulk/snippets.lock.json',
      JSON.stringify(
        {
          schemaVersion: 1,
          files: {
            '.oxfmtrc.json': { sha256: '0'.repeat(64) },
          },
        },
        null,
        2,
      ),
    )
    chmodSync(lockPath, 0o444)

    const before = runCodifyChecks({ root: dir, only: ['snippets-lock-sync'] })
    expect(before.ok).toBe(false)

    // Dry-run leaves lockfile untouched and read-only.
    const drySync = syncSnippetsLock(dir, true)
    expect(drySync.updatedFiles).toEqual(['.oxfmtrc.json'])
    expect(checkSnippetsLockSync(dir).ok).toBe(false)

    // Real --fix updates hash and preserves 0444 mode.
    const fixed = applyCodifyFixes(
      before,
      () => runCodifyChecks({ root: dir, only: ['snippets-lock-sync'] }),
      { root: dir, dryRun: false },
    )
    expect(fixed.ok).toBe(true)
    expect(statSync(lockPath).mode & 0o777).toBe(0o444)
    expect(checkSnippetsLockSync(dir).ok).toBe(true)
    const updatedLock = JSON.parse(readFileSync(lockPath, 'utf8')) as {
      files: Record<string, { sha256: string }>
    }
    expect(updatedLock.files['.oxfmtrc.json']?.sha256).toBe(
      createHash('sha256').update('{"semi":false}\n').digest('hex'),
    )
  })
})

describe('Wave 2.3: smolmaxxing CLI, pin-coupling, and gemma-image-conformance.sh', () => {
  it('enforces runtime.pin line 4 === aiah.patch line 3 in pin-coupling', () => {
    const dir = makeTempDir()
    const modelDigest = 'a'.repeat(64)
    const smolSha = '1'.repeat(40)
    const driftedSha = '2'.repeat(40)

    writeFixture(
      dir,
      'scripts/smolmaxxing/model.pin',
      `org/model\n${'e'.repeat(40)}\nmodel.gguf\n${modelDigest}\n1024\n`,
    )
    writeFixture(
      dir,
      'scripts/boot/metal/guest.pin',
      `ghcr.io/aiahpkg/aiah-llama@sha256:${'3'.repeat(64)} ${'4'.repeat(64)} ${modelDigest} ${'5'.repeat(64)}\n`,
    )
    writeFixture(
      dir,
      'scripts/smolmaxxing/runtime.pin',
      `${'b'.repeat(40)}\npatches/llama.cpp-v0.8.0-tvbox.patch\nllama.cpp ${'b'.repeat(40)} 2026-11-13T09:09:55Z\nsmolmaxxing ${smolSha} 2026-12-06T09:30:20Z\n`,
    )
    writeFixture(
      dir,
      'patches/smolmaxxing/aiah.patch',
      `Aiah runtime patch\nllama.cpp base: ${'b'.repeat(40)}\nsmolmaxxing source: ${smolSha}\n`,
    )
    expect(checkPinCoupling(dir).ok).toBe(true)

    writeFixture(
      dir,
      'patches/smolmaxxing/aiah.patch',
      `Aiah runtime patch\nllama.cpp base: ${'b'.repeat(40)}\nsmolmaxxing source: ${driftedSha}\n`,
    )
    const drifted = checkPinCoupling(dir)
    expect(drifted.ok).toBe(false)
    expect(drifted.errors[0]).toContain('runtime.pin line 4')
  })

  it('wraps runtime.sh, update.sh, and smolmaxxing-prebake.yml dispatch cleanly', () => {
    const checkDry = runSmolmaxxingCli({ action: 'check', dryRun: true })
    expect(checkDry.ok).toBe(true)
    expect(checkDry.commands[0]?.display).toBe(
      'bash scripts/smolmaxxing/runtime.sh check',
    )

    const prebakeCmds = buildSmolmaxxingCommands({
      action: 'prebake',
      ref: 'feat/test',
      watch: true,
    })
    expect(prebakeCmds.map(c => c.display)).toEqual([
      'gh workflow run smolmaxxing-prebake.yml --ref feat/test',
      'gh run list --workflow smolmaxxing-prebake.yml --branch feat/test --event workflow_dispatch --limit 1 --json databaseId --jq .[0].databaseId',
      'gh run watch <run-id> --exit-status',
    ])

    // Live prebake --watch resolves run ID from gh run list and passes it to gh run watch.
    const watchedCalls: string[][] = []
    const watchOk = runSmolmaxxingCli(
      { action: 'prebake', ref: 'feat/test', watch: true },
      {
        execCmd: (_cmd, args) => {
          watchedCalls.push([...args])
          if (args[0] === 'run' && args[1] === 'list') {
            return { exitCode: 0, stdout: '987654321' }
          }
          return { exitCode: 0 }
        },
      },
    )
    expect(watchOk.ok).toBe(true)
    expect(watchedCalls[2]).toEqual([
      'run',
      'watch',
      '987654321',
      '--exit-status',
    ])

    expect(() => buildSmolmaxxingCommands({ action: 'update' })).toThrow(
      '--worktree',
    )
    const updateCmds = buildSmolmaxxingCommands({
      action: 'update',
      worktree: '/tmp/wt',
      smolRef: 'abc123',
    })
    expect(updateCmds[0]?.display).toBe(
      'bash scripts/smolmaxxing/update.sh /tmp/wt --smol-ref abc123',
    )

    const liveFail = runSmolmaxxingCli(
      { action: 'check', json: true },
      { execCmd: () => ({ exitCode: 2, error: 'patch mismatch' }) },
    )
    expect(liveFail.ok).toBe(false)
    expect(liveFail.exitCode).toBe(2)
  })

  it('wires EXIT/ERR traps with docker logs --tail 30 in test/scripts/gemma-image-conformance.sh', () => {
    const scriptPath = path.join(
      REPO_ROOT,
      'test/scripts/gemma-image-conformance.sh',
    )
    const content = readFileSync(scriptPath, 'utf8')
    expect(content).toContain('set -o errtrace')
    expect(content).toContain('trap on_err ERR')
    expect(content).toContain('trap cleanup EXIT')
    expect(content).toContain('docker logs --tail 30')
    const syntax = spawnSync('bash', ['-n', scriptPath], { encoding: 'utf8' })
    expect(syntax.status).toBe(0)

    // Exercise the actual script with stubbed docker/curl/node to verify logs print once on failure.
    const dir = makeTempDir()
    const binDir = path.join(dir, 'bin')
    mkdirSync(binDir, { recursive: true })
    for (const [name, body] of [
      [
        'docker',
        '#!/usr/bin/env bash\ncase "$1" in\n  run) echo "fake-cid" ;;\n  port) echo "127.0.0.1:18080" ;;\n  inspect) echo "true" ;;\n  logs) echo "CONFORMANCE_CONTAINER_LOG: $*" ;;\n  rm) : ;;\nesac\n',
      ],
      ['curl', '#!/usr/bin/env bash\nexit 0\n'],
      ['node', '#!/usr/bin/env bash\necho "simulated failure" >&2\nexit 42\n'],
    ] as const) {
      const p = path.join(binDir, name)
      writeFileSync(p, body, 'utf8')
      chmodSync(p, 0o755)
    }
    const run = spawnSync(
      'bash',
      [scriptPath, 'img@sha256:abc', '/tmp/model.gguf', 'false'],
      {
        encoding: 'utf8',
        env: { ...process.env, PATH: `${binDir}:${process.env['PATH'] ?? ''}` },
      },
    )
    expect(run.status).toBe(42)
    const logLines = run.stderr
      .split('\n')
      .filter(l =>
        l.includes('CONFORMANCE_CONTAINER_LOG: logs --tail 30 fake-cid'),
      )
    expect(logLines).toHaveLength(1)
  })
})

describe('Wave 3.2: scripts/build-sea.mts --smoke', () => {
  it('verifies binary existence, < 35 MiB budget, --help/backends exit 0, and invalid command exit 2', () => {
    const missing = smokeTestSeaBinary(
      { binaryPath: '/nonexistent/aiah-macos-arm64' },
      { fileExists: () => false },
    )
    expect(missing.ok).toBe(false)
    expect(missing.checks[0]?.id).toBe('exists')

    const pass = smokeTestSeaBinary(
      { binaryPath: '/tmp/aiah-macos-arm64' },
      {
        fileExists: () => true,
        fileSize: () => 12 * 1024 * 1024,
        execBin: (_bin, args) => {
          if (args[0] === '--help') {
            return { exitCode: 0, stdout: 'Usage: aiah <command>', stderr: '' }
          }
          if (args[0] === 'backends') {
            return {
              exitCode: 0,
              stdout: JSON.stringify({
                backends: [{ name: 'simulator', available: true }],
              }),
              stderr: '',
            }
          }
          if (args[0] === 'serve' && args[1] === '--port') {
            return {
              exitCode: 2,
              stdout: '',
              stderr: `aiah: --port ${args[2] ?? ''} is not a valid port`,
            }
          }
          if (args[0] === 'triage' && args[1] === '--backend') {
            return {
              exitCode: 2,
              stdout: '',
              stderr: `aiah: --backend ${args[2] ?? ''} is not a declared backend`,
            }
          }
          return { exitCode: 2, stdout: '', stderr: 'unknown command' }
        },
        checkServe: () => ({
          ok: true,
          detail: 'Live serve passed /health and /v1/chat/completions.',
        }),
      },
    )
    expect(pass.ok).toBe(true)
    expect(pass.checks).toHaveLength(7)

    // Oversized binary + wrong exit code on invalid command + spaced-flags + serve-health fail.
    const fail = smokeTestSeaBinary(
      { binaryPath: '/tmp/aiah-macos-arm64' },
      {
        fileExists: () => true,
        fileSize: () => MAX_SEA_BINARY_BYTES + 1,
        execBin: (_bin, args) => {
          if (args[0] === '--help') {
            return { exitCode: 0, stdout: 'Usage: aiah', stderr: '' }
          }
          if (args[0] === 'backends') {
            return { exitCode: 0, stdout: '{"backends":[]}', stderr: '' }
          }
          return { exitCode: 1, stdout: '', stderr: 'wrong exit' }
        },
        checkServe: () => ({ ok: false, detail: 'serve failed to bind' }),
      },
    )
    expect(fail.ok).toBe(false)
    expect(fail.errors.some(e => e.includes('[size]'))).toBe(true)
    expect(fail.errors.some(e => e.includes('[invalid-command]'))).toBe(true)
    expect(fail.errors.some(e => e.includes('[spaced-flags]'))).toBe(true)
    expect(fail.errors.some(e => e.includes('[serve-health]'))).toBe(true)

    // Empty 0-byte binary reports empty message and invalid --max-bytes throws.
    const emptyBin = smokeTestSeaBinary(
      { binaryPath: '/tmp/aiah-empty' },
      {
        fileExists: () => true,
        fileSize: () => 0,
        execBin: () => ({ exitCode: 2, stdout: '', stderr: '' }),
        checkServe: () => ({ ok: false, detail: 'empty binary' }),
      },
    )
    expect(emptyBin.ok).toBe(false)
    expect(emptyBin.checks.find(c => c.id === 'size')?.detail).toContain(
      'empty (0 bytes)',
    )
    expect(() =>
      smokeTestSeaBinary({ binaryPath: '/tmp/aiah', maxBytes: 0 }),
    ).toThrow('Invalid --max-bytes')

    // Emulate `pnpm run sea:smoke -- --dry-run --json` where `--` appears after `--smoke`.
    const smokeDryCli = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/build-sea.mts'),
        '--smoke',
        '--',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(smokeDryCli.status).toBe(0)
    expect(JSON.parse(smokeDryCli.stdout)).toMatchObject({
      ok: true,
      dryRun: true,
      verdict: 'dry-run',
    })

    // Exercise real spawnSync execution against a live executable wrapper around src/cli.mts.
    const binDir = makeTempDir()
    const wrapperPath = path.join(binDir, 'aiah-wrapper')
    writeFileSync(
      wrapperPath,
      `#!/usr/bin/env bash\nexec "${process.execPath}" "${path.join(REPO_ROOT, 'src/cli.mts')}" "$@"\n`,
      'utf8',
    )
    chmodSync(wrapperPath, 0o755)
    const liveSmoke = smokeTestSeaBinary({ binaryPath: wrapperPath })
    expect(liveSmoke.ok).toBe(true)
    expect(liveSmoke.checks.every(c => c.ok)).toBe(true)

    // Verify serve-health catches early startup exit cleanly inside try/catch.
    const badServePath = path.join(binDir, 'aiah-bad-serve')
    writeFileSync(
      badServePath,
      '#!/usr/bin/env bash\necho "boom on start" >&2\nexit 1\n',
      'utf8',
    )
    chmodSync(badServePath, 0o755)
    const badServeSmoke = smokeTestSeaBinary({ binaryPath: badServePath })
    expect(badServeSmoke.ok).toBe(false)
    expect(
      badServeSmoke.checks.find(c => c.id === 'serve-health')?.detail,
    ).toContain('serve exited before binding')

    const schemasCli = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/check/schemas-verify.mts'),
        '--generate',
        '3',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(schemasCli.status).toBe(0)
    expect(JSON.parse(schemasCli.stdout)).toMatchObject({
      ok: true,
      ataVerified: true,
    })
  })
})
