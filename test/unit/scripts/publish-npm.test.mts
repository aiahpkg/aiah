import { describe, expect, it } from 'vitest'
import {
  extractStageIds,
  parsePublishNpmArgs,
  type PublishNpmDeps,
  resolveNextVersion,
  runPublishNpm,
} from '../../../scripts/publish-npm.mts'

describe('publish-npm orchestrator', () => {
  it('parses CLI flags with defaults', () => {
    expect(parsePublishNpmArgs(['--release-as', 'minor', '--dry-run'])).toEqual(
      {
        releaseAs: 'minor',
        distTag: 'latest',
        dryRun: true,
        skipBump: false,
        finish: false,
        repo: 'aiahpkg/aiah',
        ref: 'main',
      },
    )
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
    ])
    const commands: string[] = []
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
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
      verifyRegistry: async () => true,
      sleep: async () => {},
      log: () => {},
    }

    const res = await runPublishNpm(parsePublishNpmArgs([]), deps)
    expect(res.version).toBe('0.2.1')
    expect(res.staged).toHaveLength(3)
    expect(JSON.parse(files.get('package.json')!).version).toBe('0.2.1')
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
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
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
      verifyRegistry: async pkg => pkg !== '@aiah/node',
      sleep: async () => {},
      log: () => {},
    }

    await expect(
      runPublishNpm(parsePublishNpmArgs(['--skip-bump']), deps),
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
    const deps: PublishNpmDeps = {
      readText: p => files.get(p)!,
      writeText: (p, c) => files.set(p, c),
      run: (cmd, args) => {
        commands.push(`${cmd} ${args.join(' ')}`)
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
      verifyRegistry: async () => true,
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

  it('skips bump, CI, publish-npm, and approval when --finish is set', async () => {
    const files = new Map<string, string>([
      [
        'package.json',
        JSON.stringify({ name: '@aiah/core', version: '0.2.1' }),
      ],
    ])
    const commands: string[] = []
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
        return ''
      },
      verifyRegistry: async () => true,
      sleep: async () => {},
      log: () => {},
    }

    const res = await runPublishNpm(parsePublishNpmArgs(['--finish']), deps)
    expect(res.version).toBe('0.2.1')
    expect(res.staged).toEqual([])
    expect(commands.some(c => c.includes('ci.yml'))).toBe(false)
    expect(commands.some(c => c.includes('publish-npm.yml'))).toBe(false)
    expect(commands.some(c => c.startsWith('pnpm stage approve'))).toBe(false)
    expect(commands).toContain(
      'gh workflow run release-github.yml --repo aiahpkg/aiah --ref main -f tag=v0.2.1 -f release=true',
    )
  })
})
