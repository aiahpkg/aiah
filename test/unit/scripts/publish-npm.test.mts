import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  archivePublishNpmJournal,
  extractStageIds,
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
      verifyRegistry: async () => approved,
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
})
