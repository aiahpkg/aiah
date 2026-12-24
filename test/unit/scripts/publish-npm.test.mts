import { execFileSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  archivePublishNpmJournal,
  extractStageIds,
  formatErrorMessage,
  isStageApprovalAuthError,
  npmPublishJournalPath,
  parsePublishNpmArgs,
  type PublishNpmDeps,
  type PublishNpmJournal,
  readPublishNpmJournal,
  resolveNextVersion,
  runPublishNpm,
  writePublishNpmJournal,
} from '../../../scripts/publish-npm.mts'

describe('publish-npm orchestrator', () => {
  it('parses CLI flags with defaults and rejects removed flags', () => {
    expect(
      parsePublishNpmArgs([
        '--release-as',
        'minor',
        '--',
        '--dry-run',
        '--json',
      ]),
    ).toEqual({
      releaseAs: 'minor',
      dryRun: true,
      json: true,
      repo: 'aiahpkg/aiah',
      ref: 'main',
    })
    for (const removed of [
      ['--dist-tag', 'next'],
      ['--skip-bump'],
      ['--repo', 'a/b'],
      ['--ref', 'dev'],
    ]) {
      expect(() => parsePublishNpmArgs(removed)).toThrow()
    }
  })

  it('keeps --dry-run completely non-mutating without editing files, committing, or writing a journal', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.3' }),
      ],
      ['.config/release.json', JSON.stringify({ tag: 'v0.2.3', assets: [] })],
    ])
    let writes = 0
    let commands = 0
    let journalWrites = 0
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: () => {
        writes += 1
      },
      run: () => {
        commands += 1
        return ''
      },
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
      readJournal: () => undefined,
      writeJournal: () => {
        journalWrites += 1
      },
    }
    const res = await runPublishNpm(
      parsePublishNpmArgs(['--dry-run', '--json']),
      deps,
    )
    expect(res.ok).toBe(true)
    expect(res.verdict).toBe('dry-run')
    expect(res.dryRun).toBe(true)
    expect(res.version).toBe('0.2.4')
    expect(res.distTag).toBe('latest')
    expect(writes).toBe(0)
    expect(commands).toBe(0)
    expect(journalWrites).toBe(0)
    expect(JSON.parse(files.get('package.json')!).version).toBe('0.2.3')
    expect(JSON.parse(files.get('.config/release.json')!).tag).toBe('v0.2.3')
  })

  it('resolves next semver versions', () => {
    expect(resolveNextVersion('0.2.0', undefined)).toBe('0.2.1')
    expect(resolveNextVersion('0.2.0', 'patch')).toBe('0.2.1')
    expect(resolveNextVersion('0.2.0', 'minor')).toBe('0.3.0')
    expect(resolveNextVersion('0.2.0', 'major')).toBe('1.0.0')
    expect(resolveNextVersion('0.2.0', '0.5.0-rc.1')).toBe('0.5.0-rc.1')
    expect(() => resolveNextVersion('0.2.0', 'invalid')).toThrow(
      'Invalid --release-as target',
    )
  })

  it('extracts staged package IDs from publish-npm.yml logs', () => {
    const log = [
      '+ @aiah/core@0.2.1 (staged with id 11111111-1111-1111-1111-111111111111)',
      '+ @aiah/node@0.2.1 (staged with id 22222222-2222-2222-2222-222222222222)',
      '+ @aiah/browser@0.2.1 (staged with id 33333333-3333-3333-3333-333333333333)',
    ].join('\n')
    expect(extractStageIds(log)).toEqual([
      {
        pkg: '@aiah/core',
        version: '0.2.1',
        stageId: '11111111-1111-1111-1111-111111111111',
      },
      {
        pkg: '@aiah/node',
        version: '0.2.1',
        stageId: '22222222-2222-2222-2222-222222222222',
      },
      {
        pkg: '@aiah/browser',
        version: '0.2.1',
        stageId: '33333333-3333-3333-3333-333333333333',
      },
    ])
  })

  it('runs full bump -> CI -> stage -> approve -> verify -> tag -> release flow', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.0' }),
      ],
      [
        'packages/node/package.json',
        JSON.stringify({
          name: '@aiah/node',
          version: '0.2.0',
          dependencies: { '@aiah/core': '0.2.0' },
        }),
      ],
      [
        'packages/browser/package.json',
        JSON.stringify({
          name: '@aiah/browser',
          version: '0.2.0',
          dependencies: { '@aiah/core': '0.2.0' },
        }),
      ],
      ['.config/release.json', JSON.stringify({ tag: 'v0.2.0', assets: [] })],
    ])
    const commands: string[] = []
    let releaseTagAtCheckRelease: string | undefined
    let approved = false
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
        if (cmd === 'node' && args.includes('check:release')) {
          releaseTagAtCheckRelease = (
            JSON.parse(files.get('.config/release.json')!) as { tag?: string }
          ).tag
        }
        if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
          approved = true
        }
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'a'.repeat(40)
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          const isTag = args.includes('release-github.yml')
          return JSON.stringify([
            {
              databaseId: 99,
              headSha: 'a'.repeat(40),
              headBranch: isTag ? 'v0.2.1' : 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          return [
            '+ @aiah/core@0.2.1 (staged with id 11111111-1111-1111-1111-111111111111)',
            '+ @aiah/node@0.2.1 (staged with id 22222222-2222-2222-2222-222222222222)',
            '+ @aiah/browser@0.2.1 (staged with id 33333333-3333-3333-3333-333333333333)',
          ].join('\n')
        }
        return ''
      },
      verifyRegistry: async () => approved,
      sleep: async () => {},
      log: () => {},
    }

    const res = await runPublishNpm(parsePublishNpmArgs([]), deps)
    expect(res.version).toBe('0.2.1')
    expect(res.staged).toHaveLength(3)
    expect(JSON.parse(files.get('package.json')!).version).toBe('0.2.1')
    expect(JSON.parse(files.get('.config/release.json')!).tag).toBe('v0.2.1')
    expect(releaseTagAtCheckRelease).toBe('v0.2.1')
    expect(
      commands.some(
        c => c.startsWith('git add ') && c.includes('.config/release.json'),
      ),
    ).toBe(true)
    expect(
      JSON.parse(files.get('packages/node/package.json')!).dependencies[
        '@aiah/core'
      ],
    ).toBe('0.2.1')
    expect(commands).toContain(
      'pnpm stage approve 11111111-1111-1111-1111-111111111111',
    )
    expect(commands).toContain('git push origin v0.2.1')
    expect(
      commands.some(
        c => c.includes('--workflow ci.yml') && c.includes('--branch main'),
      ),
    ).toBe(true)
    expect(
      commands.some(
        c =>
          c.includes('--workflow publish-npm.yml') &&
          c.includes('--branch main'),
      ),
    ).toBe(true)
    expect(commands.some(c => c.includes(`--branch ${'a'.repeat(40)}`))).toBe(
      false,
    )
    expect(
      commands.some(
        c =>
          c.includes('--workflow release-github.yml') &&
          !c.includes('--branch'),
      ),
    ).toBe(true)
  })

  it('refuses to tag if npm verification fails after approval', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.0' }),
      ],
    ])
    const commands: string[] = []
    let approved = false
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
        if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
          approved = true
        }
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'b'.repeat(40)
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          return JSON.stringify([
            {
              databaseId: 42,
              headSha: 'b'.repeat(40),
              headBranch: 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          return [
            '+ @aiah/core@0.2.0 (staged with id 11111111-1111-1111-1111-111111111111)',
            '+ @aiah/node@0.2.0 (staged with id 22222222-2222-2222-2222-222222222222)',
            '+ @aiah/browser@0.2.0 (staged with id 33333333-3333-3333-3333-333333333333)',
          ].join('\n')
        }
        return ''
      },
      verifyRegistry: async pkg => approved && pkg !== '@aiah/node',
      sleep: async () => {},
      log: () => {},
    }

    await expect(
      runPublishNpm(parsePublishNpmArgs(['--release-as', '0.2.0']), deps),
    ).rejects.toThrow('@aiah/node@0.2.0 is not live on npm after approval')
    expect(commands.some(c => c.startsWith('git tag'))).toBe(false)
  })

  it('dispatches release-github.yml when tag already exists from publish-npm.yml', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.0' }),
      ],
    ])
    const commands: string[] = []
    let approved = false
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
        if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
          approved = true
        }
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'c'.repeat(40)
        }
        if (cmd === 'git' && args[0] === 'ls-remote') {
          return `${'c'.repeat(40)}\trefs/tags/v0.2.1\n`
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          return JSON.stringify([
            {
              databaseId: 77,
              headSha: 'c'.repeat(40),
              headBranch: 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          return '+ @aiah/core@0.2.1 (staged with id 11111111-1111-1111-1111-111111111111)\n'
        }
        return ''
      },
      verifyRegistry: async () => approved,
      sleep: async () => {},
      log: () => {},
    }

    const res = await runPublishNpm(parsePublishNpmArgs([]), deps)
    expect(res.version).toBe('0.2.1')
    expect(commands.some(c => c.startsWith('git tag'))).toBe(false)
    expect(commands).not.toContain('git push origin v0.2.1')
    expect(commands).toContain(
      'gh workflow run release-github.yml --repo aiahpkg/aiah --ref main -f tag=v0.2.1 -f release=true',
    )
  })

  it('auto-resumes from persisted journal with zero extra flags after 2FA pause', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.0' }),
      ],
    ])
    let savedJournal: PublishNpmJournal | undefined
    let archivedJournal: PublishNpmJournal | undefined
    let liveOnNpm = false
    let commands: string[] = []
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'd'.repeat(40)
        }
        if (cmd === 'git' && args[0] === 'ls-remote') {
          return `${'d'.repeat(40)}\trefs/tags/v0.2.1\n`
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          return JSON.stringify([
            {
              databaseId: 88,
              headSha: 'd'.repeat(40),
              headBranch: 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          return '+ @aiah/core@0.2.1 (staged with id 11111111-1111-1111-1111-111111111111)\n'
        }
        if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
          throw new Error('401 Unauthorized')
        }
        return ''
      },
      verifyRegistry: async () => liveOnNpm,
      sleep: async () => {},
      log: () => {},
      readJournal: () => savedJournal,
      writeJournal: j => {
        savedJournal = j
      },
      archiveJournal: j => {
        archivedJournal = j
        savedJournal = undefined
      },
    }

    expect(isStageApprovalAuthError(new Error('401 Unauthorized'))).toBe(true)
    expect(
      isStageApprovalAuthError(new Error('npm error code ENEEDAUTH')),
    ).toBe(true)
    expect(
      isStageApprovalAuthError(
        new Error('This operation requires a one-time password'),
      ),
    ).toBe(true)
    expect(isStageApprovalAuthError(new Error('ENOENT'))).toBe(false)

    const paused = await runPublishNpm(parsePublishNpmArgs([]), deps)
    expect(paused.ok).toBe(true)
    expect(paused.verdict).toBe('awaiting-approval')
    expect(paused.version).toBe('0.2.1')
    expect(paused.approveCommand).toBe('pnpm run npm:approve')
    expect(paused.resumeCommand).toBe('pnpm run publish:npm')
    expect(savedJournal?.targetVersion).toBe('0.2.1')
    expect(savedJournal?.staged).toHaveLength(1)

    // User approves in terminal; re-run `publish:npm` with no extra flags.
    liveOnNpm = true
    commands = []
    const res = await runPublishNpm(parsePublishNpmArgs([]), deps)
    expect(res.verdict).toBe('published')
    expect(res.version).toBe('0.2.1')
    expect(commands.some(c => c.includes('ci.yml'))).toBe(false)
    expect(commands.some(c => c.includes('publish-npm.yml'))).toBe(false)
    expect(commands.some(c => c.startsWith('pnpm stage approve'))).toBe(false)
    expect(commands).toContain(
      'gh workflow run release-github.yml --repo aiahpkg/aiah --ref main -f tag=v0.2.1 -f release=true',
    )
    expect(archivedJournal?.published).toBe(true)
    expect(savedJournal).toBeUndefined()
  })

  it('refuses journal resume if HEAD or --release-as mismatches', async () => {
    const journal: PublishNpmJournal = {
      schemaVersion: 1,
      coordinatorId: '11111111-1111-1111-1111-111111111111',
      repository: 'aiahpkg/aiah',
      ref: 'main',
      distTag: 'latest',
      targetVersion: '0.2.1',
      releaseSha: 'e'.repeat(40),
    }
    const deps = (headSha: string): PublishNpmDeps => ({
      readText: () => JSON.stringify({ name: '@aiah/core', version: '0.2.1' }),
      writeText: () => {},
      run: () => headSha,
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
      readJournal: () => journal,
    })

    await expect(
      runPublishNpm(parsePublishNpmArgs([]), deps('f'.repeat(40))),
    ).rejects.toThrow('Active npm publish journal is bound to')
    await expect(
      runPublishNpm(
        parsePublishNpmArgs(['--release-as', '0.2.2']),
        deps('e'.repeat(40)),
      ),
    ).rejects.toThrow('Active npm publish journal is for v0.2.1')
  })

  it('persists, archives, and validates journal files on disk', () => {
    const dir = mkdtempSync(join(tmpdir(), 'aiah-journal-'))
    try {
      expect(readPublishNpmJournal(dir)).toBeUndefined()
      const journal: PublishNpmJournal = {
        schemaVersion: 1,
        coordinatorId: '22222222-2222-2222-2222-222222222222',
        repository: 'aiahpkg/aiah',
        ref: 'main',
        distTag: 'latest',
        targetVersion: '0.2.2',
        releaseSha: 'a'.repeat(40),
        publishRunId: 123,
      }
      writePublishNpmJournal(journal, dir)
      expect(readPublishNpmJournal(dir)).toEqual(journal)

      const completed: PublishNpmJournal = { ...journal, published: true }
      writePublishNpmJournal(completed, dir)
      const archivePath = archivePublishNpmJournal(completed, dir)
      expect(existsSync(archivePath)).toBe(true)
      expect(readPublishNpmJournal(dir)).toBeUndefined()

      writeFileSync(npmPublishJournalPath(dir), '{"schemaVersion": 99}', 'utf8')
      expect(() => readPublishNpmJournal(dir)).toThrow(
        'Npm publish journal is malformed',
      )
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('refuses to start when git working tree is dirty, branch mismatches, or version is already on npm', async () => {
    const baseFiles = () =>
      new Map<string, string>([
        [
          'package.json',
          JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
        ],
        ['.config/release.json', JSON.stringify({ tag: 'v0.2.4', assets: [] })],
      ])

    let writes = 0
    const dirtyDeps: PublishNpmDeps = {
      readText: p => baseFiles().get(p)!,
      writeText: () => {
        writes += 1
      },
      run: (cmd, args) =>
        cmd === 'git' && args[0] === 'status' ? ' M .oxfmtrc.json\n' : '',
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }
    await expect(
      runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), dirtyDeps),
    ).rejects.toThrow('dirty git working tree')
    expect(writes).toBe(0)

    const wrongBranchDeps: PublishNpmDeps = {
      readText: p => baseFiles().get(p)!,
      writeText: () => {
        writes += 1
      },
      run: (cmd, args) =>
        cmd === 'git' && args[0] === 'branch' ? 'feat/experiment\n' : '',
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }
    await expect(
      runPublishNpm(
        parsePublishNpmArgs(['--release-as', 'minor']),
        wrongBranchDeps,
      ),
    ).rejects.toThrow('from branch "feat/experiment"; expected "main"')
    expect(writes).toBe(0)

    const alreadyLiveDeps: PublishNpmDeps = {
      readText: p => baseFiles().get(p)!,
      writeText: () => {
        writes += 1
      },
      run: () => '',
      verifyRegistry: async (_pkg, version) => version === '0.3.0',
      sleep: async () => {},
      log: () => {},
    }
    await expect(
      runPublishNpm(
        parsePublishNpmArgs(['--release-as', 'minor']),
        alreadyLiveDeps,
      ),
    ).rejects.toThrow('@aiah/core@0.3.0 is already published on npm')
    expect(writes).toBe(0)
  })

  it('runs oxfmt, oxlint, and tsc before bumping manifests so a failure never leaves dirty versions or double-bumps', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
      ],
      ['.config/release.json', JSON.stringify({ tag: 'v0.2.4', assets: [] })],
    ])
    const events: string[] = []
    let failOxfmt = true
    let writes = 0

    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => {
        writes += 1
        events.push(`write:${p}`)
        files.set(p, c)
      },
      run: (cmd, args) => {
        events.push(`run:${cmd} ${args.join(' ')}`)
        if (cmd.endsWith('oxfmt') && args.includes('.') && failOxfmt) {
          throw Object.assign(new Error('Command failed: oxfmt'), {
            stderr: 'upstream/foo.ts is not formatted',
          })
        }
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'a'.repeat(40)
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          return JSON.stringify([
            {
              databaseId: 101,
              headSha: 'a'.repeat(40),
              headBranch: 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          return '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
        }
        if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
          throw new Error('401 Unauthorized')
        }
        return ''
      },
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }

    await expect(
      runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), deps),
    ).rejects.toThrow('Command failed: oxfmt')
    expect(writes).toBe(0)
    expect(JSON.parse(files.get('package.json')!).version).toBe('0.2.4')
    expect(JSON.parse(files.get('.config/release.json')!).tag).toBe('v0.2.4')

    // Fixing oxfmt and retrying bumps cleanly to 0.3.0 (not 0.4.0).
    failOxfmt = false
    events.length = 0
    const res = await runPublishNpm(
      parsePublishNpmArgs(['--release-as', 'minor']),
      deps,
    )
    expect(res.version).toBe('0.3.0')
    const oxfmtIdx = events.findIndex(e => e.includes('oxfmt --check .'))
    const oxlintIdx = events.findIndex(e => e.includes('oxlint'))
    const tscIdx = events.findIndex(e => e.includes('tsc'))
    const firstWriteIdx = events.findIndex(e => e.startsWith('write:'))
    expect(oxfmtIdx).toBeGreaterThanOrEqual(0)
    expect(oxlintIdx).toBeGreaterThan(oxfmtIdx)
    expect(tscIdx).toBeGreaterThan(oxlintIdx)
    expect(firstWriteIdx).toBeGreaterThan(tscIdx)
  })

  it('rolls back manifests, staged index, and local commit across post-bump, commit, push, and partial-write failures', async () => {
    const makeFixture = () =>
      new Map<string, string>([
        [
          'package.json',
          `${JSON.stringify({ name: '@aiah/core', version: '0.2.4' }, null, 2)}\n`,
        ],
        [
          'packages/node/package.json',
          `${JSON.stringify({ name: '@aiah/node', version: '0.2.4' }, null, 2)}\n`,
        ],
        [
          '.config/release.json',
          `${JSON.stringify({ tag: 'v0.2.4', assets: [] }, null, 2)}\n`,
        ],
      ])

    // 1. Post-bump build failure restores exact original bytes and never commits.
    {
      const files = makeFixture()
      const snapshot = new Map(files)
      const commands: string[] = []
      const deps: PublishNpmDeps = {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          commands.push(`${cmd} ${args.join(' ')}`)
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return '1'.repeat(40)
          }
          if (cmd === 'node' && args[0] === 'scripts/build.mts') {
            throw new Error('build exploded')
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      }
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), deps),
      ).rejects.toThrow('build exploded')
      expect([...files.entries()]).toEqual([...snapshot.entries()])
      expect(commands.some(c => c.startsWith('git commit'))).toBe(false)
    }

    // 2. git commit failure unstages updatedPaths and restores original files.
    {
      const files = makeFixture()
      const snapshot = new Map(files)
      const commands: string[] = []
      const deps: PublishNpmDeps = {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          commands.push(`${cmd} ${args.join(' ')}`)
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return '2'.repeat(40)
          }
          if (cmd === 'git' && args[0] === 'commit') {
            throw new Error('pre-commit hook rejected')
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      }
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), deps),
      ).rejects.toThrow('pre-commit hook rejected')
      expect([...files.entries()]).toEqual([...snapshot.entries()])
      expect(
        commands.some(
          c =>
            c.startsWith('git reset HEAD -- ') &&
            c.includes('package.json') &&
            c.includes('.config/release.json'),
        ),
      ).toBe(true)
      expect(commands.some(c => c.startsWith('git push'))).toBe(false)
    }

    // 3. git push failure resets HEAD back to preBumpHead and restores files.
    {
      const files = makeFixture()
      const snapshot = new Map(files)
      const commands: string[] = []
      const deps: PublishNpmDeps = {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          commands.push(`${cmd} ${args.join(' ')}`)
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return '3'.repeat(40)
          }
          if (cmd === 'git' && args[0] === 'push') {
            throw new Error('non-fast-forward push rejected')
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      }
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), deps),
      ).rejects.toThrow('non-fast-forward push rejected')
      expect([...files.entries()]).toEqual([...snapshot.entries()])
      expect(commands).toContain(`git reset --mixed ${'3'.repeat(40)}`)
    }

    // 4. Write failure on file #2 restores file #1 cleanly.
    {
      const files = makeFixture()
      const snapshot = new Map(files)
      let failOnce = true
      const deps: PublishNpmDeps = {
        readText: p => files.get(p)!,
        writeText: (p, c) => {
          if (p === 'packages/node/package.json' && failOnce) {
            failOnce = false
            throw new Error('ENOSPC writing packages/node/package.json')
          }
          files.set(p, c)
        },
        run: (cmd, args) =>
          cmd === 'git' && args[0] === 'rev-parse' ? '4'.repeat(40) : '',
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      }
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), deps),
      ).rejects.toThrow('ENOSPC')
      expect([...files.entries()]).toEqual([...snapshot.entries()])
    }

    // 5. Partial rollback failure still restores other files and surfaces both errors.
    {
      const files = makeFixture()
      const snapshot = new Map(files)
      const deps: PublishNpmDeps = {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return ''
          }
          if (cmd === 'git' && args[0] === 'push') {
            throw new Error('network down on push')
          }
          if (cmd === 'git' && args[0] === 'reset') {
            throw new Error('index.lock held')
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      }
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), deps),
      ).rejects.toThrow(
        /network down on push[\s\S]*Rollback for v0\.3\.0 was incomplete[\s\S]*index\.lock held/,
      )
      expect([...files.entries()]).toEqual([...snapshot.entries()])
    }
  })

  it('survives transient gh poll/log errors, rejects mismatched stage versions, and formats stderr/stdout', async () => {
    expect(
      formatErrorMessage(
        Object.assign(new Error('Command failed'), {
          stderr: Buffer.from('bad format in foo.ts\n'),
          stdout: 'details here',
        }),
      ),
    ).toBe('Command failed\nbad format in foo.ts\ndetails here')

    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
      ],
    ])
    let listCalls = 0
    let viewCalls = 0
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'a'.repeat(40)
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          listCalls += 1
          if (listCalls <= 2) {
            throw new Error('502 Bad Gateway')
          }
          return JSON.stringify([
            {
              databaseId: 303,
              headSha: 'a'.repeat(40),
              headBranch: 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          viewCalls += 1
          if (viewCalls === 1) {
            throw new Error('log not ready yet')
          }
          return '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
        }
        if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
          throw new Error('401 Unauthorized')
        }
        return ''
      },
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }

    const paused = await runPublishNpm(
      parsePublishNpmArgs(['--release-as', 'minor']),
      deps,
    )
    expect(paused.verdict).toBe('awaiting-approval')
    expect(paused.version).toBe('0.3.0')
    expect(listCalls).toBeGreaterThanOrEqual(3)
    expect(viewCalls).toBe(2)

    // Mismatched staged version in CI log is rejected before approval.
    const mismatchFiles = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
      ],
    ])
    const mismatchDeps: PublishNpmDeps = {
      readText: p => mismatchFiles.get(p)!,
      writeText: (p, c) => mismatchFiles.set(p, c),
      run: (cmd, args) => {
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'b'.repeat(40)
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          return JSON.stringify([
            {
              databaseId: 404,
              headSha: 'b'.repeat(40),
              headBranch: 'main',
              status: 'completed',
              conclusion: 'success',
            },
          ])
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
          return '+ @aiah/core@0.4.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
        }
        return ''
      },
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }
    await expect(
      runPublishNpm(
        parsePublishNpmArgs(['--release-as', 'minor']),
        mismatchDeps,
      ),
    ).rejects.toThrow('does not match expected target version 0.3.0')

    // Corrupt .config/release.json fails before touching any package.json.
    const corruptFiles = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
      ],
      ['.config/release.json', '{not valid json'],
    ])
    let corruptWrites = 0
    const corruptDeps: PublishNpmDeps = {
      readText: p => corruptFiles.get(p)!,
      writeText: (p, c) => {
        corruptWrites += 1
        corruptFiles.set(p, c)
      },
      run: () => '',
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }
    await expect(
      runPublishNpm(
        parsePublishNpmArgs(['--release-as', 'minor']),
        corruptDeps,
      ),
    ).rejects.toThrow()
    expect(corruptWrites).toBe(0)

    // 3 consecutive gh run list failures propagate the error.
    let persistentFails = 0
    const persistentFailFiles = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
      ],
    ])
    const persistentFailDeps: PublishNpmDeps = {
      readText: p => persistentFailFiles.get(p)!,
      writeText: (p, c) => persistentFailFiles.set(p, c),
      run: (cmd, args) => {
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return 'c'.repeat(40)
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          persistentFails += 1
          throw new Error('gh api unavailable')
        }
        return ''
      },
      verifyRegistry: async () => false,
      sleep: async () => {},
      log: () => {},
    }
    await expect(
      runPublishNpm(
        parsePublishNpmArgs(['--release-as', 'minor']),
        persistentFailDeps,
      ),
    ).rejects.toThrow('gh api unavailable')
    expect(persistentFails).toBe(3)
  })

  it('rolls back real git index and local release commits cleanly on commit/push failures', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'aiah-publish-rollback-'))
    const runGit = (gitArgs: readonly string[]) =>
      execFileSync('git', [...gitArgs], {
        cwd: dir,
        encoding: 'utf8',
        stdio: 'pipe',
      })
    try {
      runGit(['init', '-b', 'main'])
      runGit(['config', 'user.email', 'test@example.com'])
      runGit(['config', 'user.name', 'Test User'])
      runGit(['config', 'commit.gpgsign', 'false'])
      mkdirSync(join(dir, '.config'), { recursive: true })
      writeFileSync(
        join(dir, 'package.json'),
        `${JSON.stringify({ name: '@aiah/core', version: '0.2.4' }, null, 2)}\n`,
        'utf8',
      )
      writeFileSync(
        join(dir, '.config/release.json'),
        `${JSON.stringify({ tag: 'v0.2.4', assets: [] }, null, 2)}\n`,
        'utf8',
      )
      runGit(['add', 'package.json', '.config/release.json'])
      runGit(['commit', '-m', 'chore: initial'])
      const initialHead = runGit(['rev-parse', 'HEAD']).trim()

      const makeRealGitDeps = (failOn: 'commit' | 'push'): PublishNpmDeps => ({
        readText: p => readFileSync(join(dir, p), 'utf8'),
        writeText: (p, c) => writeFileSync(join(dir, p), c, 'utf8'),
        run: (cmd, args) => {
          if (cmd === 'git') {
            if (args[0] === failOn) {
              throw new Error(`simulated git ${failOn} failure`)
            }
            return runGit(args)
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      })

      // Fail at git commit after real `git add -- ...`: index and files must be clean.
      await expect(
        runPublishNpm(
          parsePublishNpmArgs(['--release-as', 'minor']),
          makeRealGitDeps('commit'),
        ),
      ).rejects.toThrow('simulated git commit failure')
      expect(runGit(['rev-parse', 'HEAD']).trim()).toBe(initialHead)
      expect(runGit(['status', '--porcelain']).trim()).toBe('')
      expect(
        JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')).version,
      ).toBe('0.2.4')
      expect(
        JSON.parse(readFileSync(join(dir, '.config/release.json'), 'utf8')).tag,
      ).toBe('v0.2.4')

      // Fail at git push after real `git commit`: HEAD, index, and files must all roll back.
      await expect(
        runPublishNpm(
          parsePublishNpmArgs(['--release-as', 'minor']),
          makeRealGitDeps('push'),
        ),
      ).rejects.toThrow('simulated git push failure')
      expect(runGit(['rev-parse', 'HEAD']).trim()).toBe(initialHead)
      expect(runGit(['status', '--porcelain']).trim()).toBe('')
      expect(
        JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')).version,
      ).toBe('0.2.4')
      expect(
        JSON.parse(readFileSync(join(dir, '.config/release.json'), 'utf8')).tag,
      ).toBe('v0.2.4')

      // Fail after git commit already moved HEAD (e.g. post-commit wrapper error):
      // headMovedPastPreBump still detects HEAD movement and rolls back cleanly.
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), {
          readText: p => readFileSync(join(dir, p), 'utf8'),
          writeText: (p, c) => writeFileSync(join(dir, p), c, 'utf8'),
          run: (cmd, args) => {
            if (cmd === 'git') {
              if (args[0] === 'commit') {
                runGit(args)
                throw new Error('post-commit wrapper failure')
              }
              return runGit(args)
            }
            return ''
          },
          verifyRegistry: async () => false,
          sleep: async () => {},
          log: () => {},
        }),
      ).rejects.toThrow('post-commit wrapper failure')
      expect(runGit(['rev-parse', 'HEAD']).trim()).toBe(initialHead)
      expect(runGit(['status', '--porcelain']).trim()).toBe('')
      expect(
        JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')).version,
      ).toBe('0.2.4')

      // Detached HEAD must be rejected before any checks or manifest writes.
      runGit(['checkout', '--detach', 'HEAD'])
      let detachedWrites = 0
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), {
          readText: p => readFileSync(join(dir, p), 'utf8'),
          writeText: (p, c) => {
            detachedWrites += 1
            writeFileSync(join(dir, p), c, 'utf8')
          },
          run: (cmd, args) => (cmd === 'git' ? runGit(args) : ''),
          verifyRegistry: async () => false,
          sleep: async () => {},
          log: () => {},
        }),
      ).rejects.toThrow('detached HEAD')
      expect(detachedWrites).toBe(0)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('validates repo slug, non-object release.json, workspace ranges, JSON indent, post-bump order, registry lag, missing staged pkg, and local tag idempotency', async () => {
    // 1. Invalid/empty repo slug fails before any writes or commands.
    let commandsRun = 0
    await expect(
      runPublishNpm(
        {
          releaseAs: 'minor',
          dryRun: false,
          json: true,
          repo: '',
          ref: 'main',
        },
        {
          readText: () =>
            JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
          writeText: () => {
            throw new Error('must not write')
          },
          run: () => {
            commandsRun += 1
            return ''
          },
          verifyRegistry: async () => false,
          sleep: async () => {},
          log: () => {},
        },
      ),
    ).rejects.toThrow('Could not resolve GitHub repository slug')
    expect(commandsRun).toBe(0)

    // 2. Non-object .config/release.json ([] or null) fails before static checks or writes.
    for (const badRelease of ['[]', 'null']) {
      let badWrites = 0
      let staticChecks = 0
      const files = new Map<string, string>([
        [
          'package.json',
          JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
        ],
        ['.config/release.json', badRelease],
      ])
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), {
          readText: p => files.get(p)!,
          writeText: () => {
            badWrites += 1
          },
          run: (cmd, args) => {
            if (cmd.includes('oxfmt') || cmd.includes('oxlint')) {
              staticChecks += 1
            }
            return cmd === 'git' && args[0] === 'branch' ? 'main\n' : ''
          },
          verifyRegistry: async () => false,
          sleep: async () => {},
          log: () => {},
        }),
      ).rejects.toThrow('Invalid .config/release.json: expected a JSON object')
      expect(badWrites).toBe(0)
      expect(staticChecks).toBe(0)
    }

    // 3. Preserves workspace:* protocol + 4-space JSON indentation, runs check:publish
    // before scripts/build.mts, retries post-approval registry lag, and reuses local tag.
    const files = new Map<string, string>([
      [
        'package.json',
        `${JSON.stringify({ name: '@aiah/core', version: '0.2.4' }, null, 4)}\n`,
      ],
      [
        'packages/node/package.json',
        `${JSON.stringify(
          {
            name: '@aiah/node',
            version: '0.2.4',
            dependencies: { '@aiah/core': 'workspace:*' },
          },
          null,
          4,
        )}\n`,
      ],
      [
        'packages/browser/package.json',
        `${JSON.stringify(
          {
            name: '@aiah/browser',
            version: '0.2.4',
            dependencies: { '@aiah/core': '0.2.4' },
          },
          null,
          4,
        )}\n`,
      ],
      [
        '.config/release.json',
        `${JSON.stringify({ tag: 'v0.2.4', assets: [] }, null, 4)}\n`,
      ],
    ])
    const commands: string[] = []
    let approved = false
    let postApprovePolls = 0
    const res = await runPublishNpm(
      parsePublishNpmArgs(['--release-as', 'minor']),
      {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          commands.push(`${cmd} ${args.join(' ')}`)
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return 'e'.repeat(40)
          }
          if (cmd === 'git' && args[0] === 'rev-list') {
            return `${'e'.repeat(40)}\n`
          }
          if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
            approved = true
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
            const isTag = args.includes('release-github.yml')
            return JSON.stringify([
              {
                databaseId: 505,
                headSha: 'e'.repeat(40),
                headBranch: isTag ? 'v0.3.0' : 'main',
                status: 'completed',
                conclusion: 'success',
              },
            ])
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
            return [
              '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)',
              '+ @aiah/node@0.3.0 (staged with id 22222222-2222-2222-2222-222222222222)',
              '+ @aiah/browser@0.3.0 (staged with id 33333333-3333-3333-3333-333333333333)',
            ].join('\n')
          }
          return ''
        },
        verifyRegistry: async pkg => {
          if (!approved) {
            return false
          }
          if (pkg === '@aiah/core') {
            postApprovePolls += 1
            if (postApprovePolls === 1) {
              throw new Error('HTTP 503')
            }
            return postApprovePolls >= 3
          }
          return true
        },
        sleep: async () => {},
        log: () => {},
      },
    )
    expect(res.verdict).toBe('published')
    expect(files.get('package.json')).toContain('    "version": "0.3.0"')
    expect(
      JSON.parse(files.get('packages/node/package.json')!).dependencies[
        '@aiah/core'
      ],
    ).toBe('workspace:*')
    expect(
      JSON.parse(files.get('packages/browser/package.json')!).dependencies[
        '@aiah/core'
      ],
    ).toBe('0.3.0')
    expect(postApprovePolls).toBe(3)
    const checkPublishIdx = commands.findIndex(c => c.includes('check:publish'))
    const buildIdx = commands.findIndex(c => c.includes('scripts/build.mts'))
    const checkReleaseIdx = commands.findIndex(c => c.includes('check:release'))
    expect(checkPublishIdx).toBeGreaterThan(-1)
    expect(buildIdx).toBeGreaterThan(checkPublishIdx)
    expect(checkReleaseIdx).toBeGreaterThan(buildIdx)
    // Local tag already pointed to releaseSha -> skipped `git tag -a` and still pushed.
    expect(commands.some(c => c.startsWith('git tag'))).toBe(false)
    expect(commands).toContain('git push origin v0.3.0')

    // 4. Local tag pointing to a different SHA is rejected before pushing tag.
    const badTagFiles = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.3.0' }),
      ],
    ])
    await expect(
      runPublishNpm(parsePublishNpmArgs(['--release-as', '0.3.0']), {
        readText: p => badTagFiles.get(p)!,
        writeText: () => {},
        run: (cmd, args) => {
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return 'a'.repeat(40)
          }
          if (cmd === 'git' && args[0] === 'rev-list') {
            return `${'f'.repeat(40)}\n`
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
            return JSON.stringify([
              {
                databaseId: 606,
                headSha: 'a'.repeat(40),
                headBranch: 'main',
                status: 'completed',
                conclusion: 'success',
              },
            ])
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
            return '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
          }
          return ''
        },
        verifyRegistry: async () => true,
        sleep: async () => {},
        log: () => {},
      }),
    ).rejects.toThrow('Local tag v0.3.0 already exists at')

    // 5. Missing expected package in publish-npm.yml log is rejected before approval.
    const missingPkgFiles = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.4' }),
      ],
      [
        'packages/node/package.json',
        JSON.stringify({ name: '@aiah/node', version: '0.2.4' }),
      ],
    ])
    await expect(
      runPublishNpm(parsePublishNpmArgs(['--release-as', 'minor']), {
        readText: p => missingPkgFiles.get(p)!,
        writeText: (p, c) => missingPkgFiles.set(p, c),
        run: (cmd, args) => {
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return 'd'.repeat(40)
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
            return JSON.stringify([
              {
                databaseId: 707,
                headSha: 'd'.repeat(40),
                headBranch: 'main',
                status: 'completed',
                conclusion: 'success',
              },
            ])
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
            return [
              '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)',
              '+ @aiah/other@0.3.0 (staged with id 22222222-2222-2222-2222-222222222222)',
            ].join('\n')
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      }),
    ).rejects.toThrow(
      'Expected staged package @aiah/node@0.3.0 was missing from publish-npm.yml log',
    )
  })

  it('scopes release commits with --only, repairs partial manifest drift, and verifies remote tag SHAs', async () => {
    // 1. Real git: `git commit --only -- ...updatedPaths` prevents unrelated staged files
    // from leaking into `chore(release): vX.Y.Z` even if a post-bump step dirties the index.
    const dir = mkdtempSync(join(tmpdir(), 'aiah-publish-scoped-commit-'))
    const runGit = (gitArgs: readonly string[]) =>
      execFileSync('git', [...gitArgs], {
        cwd: dir,
        encoding: 'utf8',
        stdio: 'pipe',
      })
    try {
      runGit(['init', '-b', 'main'])
      runGit(['config', 'user.email', 'test@example.com'])
      runGit(['config', 'user.name', 'Test User'])
      runGit(['config', 'commit.gpgsign', 'false'])
      mkdirSync(join(dir, '.config'), { recursive: true })
      writeFileSync(
        join(dir, 'package.json'),
        `${JSON.stringify({ name: '@aiah/core', version: '0.2.4' }, null, 2)}\n`,
        'utf8',
      )
      writeFileSync(
        join(dir, '.config/release.json'),
        `${JSON.stringify({ tag: 'v0.2.4', assets: [] }, null, 2)}\n`,
        'utf8',
      )
      writeFileSync(join(dir, '.oxfmtrc.json'), '{"ignorePatterns":[]}\n')
      runGit(['add', '.'])
      runGit(['commit', '-m', 'chore: initial'])

      let releaseHead = ''
      const res = await runPublishNpm(
        parsePublishNpmArgs(['--release-as', 'minor']),
        {
          readText: p => readFileSync(join(dir, p), 'utf8'),
          writeText: (p, c) => writeFileSync(join(dir, p), c, 'utf8'),
          run: (cmd, args) => {
            // Simulate a post-bump script unexpectedly modifying and staging an unrelated file.
            if (cmd === 'node' && args[0] === 'scripts/build.mts') {
              writeFileSync(
                join(dir, '.oxfmtrc.json'),
                '{"ignorePatterns":["upstream/**"]}\n',
              )
              runGit(['add', '.oxfmtrc.json'])
              return ''
            }
            if (cmd === 'git') {
              if (args[0] === 'push') {
                releaseHead = runGit(['rev-parse', 'HEAD']).trim()
                return ''
              }
              if (args[0] === 'ls-remote') {
                return `${'9'.repeat(40)}\trefs/tags/v0.3.0\n${releaseHead}\trefs/tags/v0.3.0^{}\n`
              }
              return runGit(args)
            }
            if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
              return JSON.stringify([
                {
                  databaseId: 808,
                  headSha: releaseHead,
                  headBranch: 'main',
                  status: 'completed',
                  conclusion: 'success',
                },
              ])
            }
            if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
              return '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
            }
            return ''
          },
          verifyRegistry: async (_pkg, _ver) => releaseHead.length > 0,
          sleep: async () => {},
          log: () => {},
        },
      )
      expect(res.verdict).toBe('published')
      const committedFiles = runGit([
        'diff-tree',
        '--no-commit-id',
        '--name-only',
        '-r',
        'HEAD',
      ])
        .trim()
        .split('\n')
        .toSorted()
      expect(committedFiles).toEqual(['.config/release.json', 'package.json'])
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }

    // 2. Partial drift when root package.json already matches targetVersion repairs
    // drifted workspace package + .config/release.json instead of silently skipping.
    const driftedFiles = new Map<string, string>([
      [
        'package.json',
        `${JSON.stringify({ name: '@aiah/core', version: '0.3.0' }, null, 2)}\n`,
      ],
      [
        'packages/node/package.json',
        `${JSON.stringify({ name: '@aiah/node', version: '0.2.4' }, null, 2)}\n`,
      ],
      [
        '.config/release.json',
        `${JSON.stringify({ tag: 'v0.2.4', assets: [] }, null, 2)}\n`,
      ],
    ])
    const driftCommands: string[] = []
    const driftRes = await runPublishNpm(
      parsePublishNpmArgs(['--release-as', '0.3.0']),
      {
        readText: p => driftedFiles.get(p)!,
        writeText: (p, c) => driftedFiles.set(p, c),
        run: (cmd, args) => {
          driftCommands.push(`${cmd} ${args.join(' ')}`)
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return 'a'.repeat(40)
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
            return JSON.stringify([
              {
                databaseId: 809,
                headSha: 'a'.repeat(40),
                headBranch: 'main',
                status: 'completed',
                conclusion: 'success',
              },
            ])
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
            return [
              '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)',
              '+ @aiah/node@0.3.0 (staged with id 22222222-2222-2222-2222-222222222222)',
            ].join('\n')
          }
          if (cmd === 'pnpm' && args[0] === 'stage' && args[1] === 'approve') {
            throw new Error('401 Unauthorized')
          }
          return ''
        },
        verifyRegistry: async () => false,
        sleep: async () => {},
        log: () => {},
      },
    )
    expect(driftRes.verdict).toBe('awaiting-approval')
    expect(
      JSON.parse(driftedFiles.get('packages/node/package.json')!).version,
    ).toBe('0.3.0')
    expect(JSON.parse(driftedFiles.get('.config/release.json')!).tag).toBe(
      'v0.3.0',
    )
    expect(
      driftCommands.some(c =>
        c.startsWith('git commit --only -m chore(release): v0.3.0 -- '),
      ),
    ).toBe(true)

    // 3. Mismatched remote tag SHA (both lightweight and peeled annotated) is rejected
    // before dispatching release-github.yml.
    for (const remoteTagOutput of [
      `${'f'.repeat(40)}\trefs/tags/v0.3.0\n`,
      `${'1'.repeat(40)}\trefs/tags/v0.3.0\n${'f'.repeat(40)}\trefs/tags/v0.3.0^{}\n`,
    ]) {
      const dispatched: string[] = []
      await expect(
        runPublishNpm(parsePublishNpmArgs(['--release-as', '0.3.0']), {
          readText: p =>
            p === 'package.json'
              ? JSON.stringify({ name: '@aiah/core', version: '0.3.0' })
              : '',
          writeText: () => {
            throw new Error('minified matching package must not rewrite')
          },
          run: (cmd, args) => {
            if (cmd === 'gh' && args[0] === 'workflow') {
              dispatched.push(args.join(' '))
            }
            if (cmd === 'git' && args[0] === 'rev-parse') {
              return 'a'.repeat(40)
            }
            if (cmd === 'git' && args[0] === 'ls-remote') {
              return remoteTagOutput
            }
            if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
              return JSON.stringify([
                {
                  databaseId: 810,
                  headSha: 'a'.repeat(40),
                  headBranch: 'main',
                  status: 'completed',
                  conclusion: 'success',
                },
              ])
            }
            if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
              return '+ @aiah/core@0.3.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
            }
            return ''
          },
          verifyRegistry: async () => true,
          sleep: async () => {},
          log: () => {},
        }),
      ).rejects.toThrow(
        `Remote tag v0.3.0 on origin already points to ${'f'.repeat(40)}, expected ${'a'.repeat(40)}`,
      )
      expect(dispatched.some(d => d.includes('release-github.yml'))).toBe(false)
    }
  })

  it('survives >10m queued release-github.yml runs and reuses an in-flight release run on resume', async () => {
    const sha = 'a'.repeat(40)
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.4.0' }),
      ],
    ])
    const logs: string[] = []
    let releasePolls = 0
    const res = await runPublishNpm(
      parsePublishNpmArgs(['--release-as', '0.4.0']),
      {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return sha
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
            if (args.includes('release-github.yml')) {
              releasePolls += 1
              return JSON.stringify([
                {
                  databaseId: 901,
                  headSha: sha,
                  headBranch: 'v0.4.0',
                  status: releasePolls <= 75 ? 'queued' : 'completed',
                  conclusion: releasePolls <= 75 ? '' : 'success',
                },
              ])
            }
            return JSON.stringify([
              {
                databaseId: 900,
                headSha: sha,
                headBranch: 'main',
                status: 'completed',
                conclusion: 'success',
              },
            ])
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'view') {
            return '+ @aiah/core@0.4.0 (staged with id 11111111-1111-1111-1111-111111111111)\n'
          }
          return ''
        },
        verifyRegistry: async () => true,
        sleep: async () => {},
        log: msg => logs.push(msg),
      },
    )
    expect(res.verdict).toBe('published')
    expect(releasePolls).toBe(76)
    expect(
      logs.some(
        line =>
          line.includes('Waiting for release-github.yml run 901') &&
          line.includes('status=queued'),
      ),
    ).toBe(true)

    // Resuming when remote tag exists and a release-github.yml run is already queued
    // attaches to the existing run instead of dispatching a duplicate workflow run.
    const resumeCommands: string[] = []
    let resumePolls = 0
    const resumed = await runPublishNpm(parsePublishNpmArgs([]), {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        resumeCommands.push(`${cmd} ${args.join(' ')}`)
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return sha
        }
        if (cmd === 'git' && args[0] === 'ls-remote') {
          return `${sha}\trefs/tags/v0.4.0\n`
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          resumePolls += 1
          return JSON.stringify([
            {
              databaseId: 902,
              headSha: sha,
              headBranch: 'v0.4.0',
              status: resumePolls <= 2 ? 'queued' : 'completed',
              conclusion: resumePolls <= 2 ? '' : 'success',
            },
          ])
        }
        return ''
      },
      verifyRegistry: async () => true,
      sleep: async () => {},
      log: () => {},
      readJournal: () => ({
        schemaVersion: 1,
        coordinatorId: '11111111-1111-1111-1111-111111111111',
        repository: 'aiahpkg/aiah',
        ref: 'main',
        distTag: 'latest',
        targetVersion: '0.4.0',
        releaseSha: sha,
        staged: [
          {
            pkg: '@aiah/core',
            version: '0.4.0',
            stageId: '11111111-1111-1111-1111-111111111111',
          },
        ],
      }),
    })
    expect(resumed.verdict).toBe('published')
    expect(
      resumeCommands.some(c => c.startsWith('gh workflow run release-github')),
    ).toBe(false)
    expect(resumePolls).toBe(3)

    // Resuming when an active workflow_dispatch release run exists on another ref
    // polls that run's headBranch without dispatching a duplicate.
    const dispatchResumeCommands: string[] = []
    let dispatchResumePolls = 0
    const dispatchResumed = await runPublishNpm(parsePublishNpmArgs([]), {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        dispatchResumeCommands.push(`${cmd} ${args.join(' ')}`)
        if (cmd === 'git' && args[0] === 'rev-parse') {
          return sha
        }
        if (cmd === 'git' && args[0] === 'ls-remote') {
          return `${sha}\trefs/tags/v0.4.0\n`
        }
        if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
          dispatchResumePolls += 1
          return JSON.stringify([
            {
              databaseId: 903,
              headSha: sha,
              headBranch: 'release/0.4',
              status: dispatchResumePolls <= 2 ? 'in_progress' : 'completed',
              conclusion: dispatchResumePolls <= 2 ? '' : 'success',
            },
          ])
        }
        return ''
      },
      verifyRegistry: async () => true,
      sleep: async () => {},
      log: () => {},
      readJournal: () => ({
        schemaVersion: 1,
        coordinatorId: '11111111-1111-1111-1111-111111111111',
        repository: 'aiahpkg/aiah',
        ref: 'main',
        distTag: 'latest',
        targetVersion: '0.4.0',
        releaseSha: sha,
        staged: [
          {
            pkg: '@aiah/core',
            version: '0.4.0',
            stageId: '11111111-1111-1111-1111-111111111111',
          },
        ],
      }),
    })
    expect(dispatchResumed.verdict).toBe('published')
    expect(
      dispatchResumeCommands.some(c =>
        c.startsWith('gh workflow run release-github'),
      ),
    ).toBe(false)
    expect(
      dispatchResumeCommands.some(
        c =>
          c.includes('--workflow release-github.yml') &&
          c.includes('--branch release/0.4'),
      ),
    ).toBe(true)

    // Timing out after 40m (240 polls) reports elapsed minutes and last observed run state.
    await expect(
      runPublishNpm(parsePublishNpmArgs([]), {
        readText: p => files.get(p)!,
        writeText: (p, c) => files.set(p, c),
        run: (cmd, args) => {
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return sha
          }
          if (cmd === 'git' && args[0] === 'ls-remote') {
            return `${sha}\trefs/tags/v0.4.0\n`
          }
          if (cmd === 'gh' && args[0] === 'run' && args[1] === 'list') {
            return JSON.stringify([
              {
                databaseId: 904,
                headSha: sha,
                headBranch: 'v0.4.0',
                status: 'queued',
                conclusion: '',
              },
            ])
          }
          return ''
        },
        verifyRegistry: async () => true,
        sleep: async () => {},
        log: () => {},
        readJournal: () => ({
          schemaVersion: 1,
          coordinatorId: '11111111-1111-1111-1111-111111111111',
          repository: 'aiahpkg/aiah',
          ref: 'main',
          distTag: 'latest',
          targetVersion: '0.4.0',
          releaseSha: sha,
          staged: [
            {
              pkg: '@aiah/core',
              version: '0.4.0',
              stageId: '11111111-1111-1111-1111-111111111111',
            },
          ],
        }),
      }),
    ).rejects.toThrow(
      'Timed out after 40m waiting for release-github.yml (v0.4.0; last seen run 904 status=queued)',
    )
  })
})
