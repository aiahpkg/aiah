import { describe, expect, it } from 'vitest'
import {
  dispatchGitHubRelease,
  type ReleaseApi,
  verifyRelease,
} from '../../../scripts/release-github.mts'

const sha = 'a'.repeat(40)
const apiFixture =
  (overrides: Record<string, unknown> = {}) =>
  async (path: string): Promise<unknown> => {
    if (path.includes('/git/ref/tags/')) {
      return { object: { type: 'tag', sha: 'b'.repeat(40) } }
    }
    if (path.includes('/git/tags/')) {
      return { object: { type: 'commit', sha } }
    }
    if (path.includes('/branches/')) {
      return { commit: { sha: 'c'.repeat(40) } }
    }
    if (path.includes('/compare/')) {
      return { status: 'identical' }
    }
    if (path.endsWith('/actions/workflows/ci.yml')) {
      return { id: 7, path: '.github/workflows/ci.yml' }
    }
    if (path.includes('/workflows/7/runs')) {
      return {
        workflow_runs: [
          {
            id: 9,
            run_attempt: 1,
            head_sha: sha,
            event: 'push',
            head_branch: 'main',
            conclusion: 'success',
          },
        ],
      }
    }
    if (path.includes('/runs/9/attempts/1/jobs')) {
      return {
        jobs: [
          'llama.cpp server conformance',
          'Check',
          'Agent client compatibility',
        ].map(name => ({ name, conclusion: 'success' })),
      }
    }
    if (path.includes('/releases/tags/')) {
      return undefined
    }
    return overrides[path]
  }
const options = (api: (path: string) => Promise<unknown>) => ({
  api: api as ReleaseApi,
  repo: 'owner/repo',
  tag: 'v1.2.3',
  sha,
  version: '1.2.3',
  defaultBranch: 'main',
  verifyRegistry: async () => true,
})

describe('GitHub release safeguards', () => {
  it('accepts a remote annotated tag with exact commit, live ancestry, and trusted CI', async () => {
    await expect(verifyRelease(options(apiFixture()))).resolves.toEqual({
      existing: false,
    })
  })

  it('rejects a tag that resolves to a different commit', async () => {
    const api = async (path: string) =>
      path.includes('/git/tags/')
        ? { object: { type: 'commit', sha: 'd'.repeat(40) } }
        : apiFixture()(path)
    await expect(verifyRelease(options(api))).rejects.toThrow(
      'does not point to event commit',
    )
  })

  it('accepts lightweight tags whose remote ref directly names the commit', async () => {
    const api = async (path: string) =>
      path.includes('/git/ref/tags/')
        ? { object: { type: 'commit', sha } }
        : apiFixture()(path)
    await expect(verifyRelease(options(api))).resolves.toEqual({
      existing: false,
    })
  })

  it('rejects a commit outside the live default branch', async () => {
    for (const status of ['diverged', 'ahead']) {
      const api = async (path: string) =>
        path.includes('/compare/') ? { status } : apiFixture()(path)
      await expect(verifyRelease(options(api))).rejects.toThrow(
        'not reachable from live main',
      )
    }
  })

  it('accepts a release commit that is an ancestor of the live default branch tip', async () => {
    const api = async (path: string) =>
      path.includes('/compare/') ? { status: 'behind' } : apiFixture()(path)
    await expect(verifyRelease(options(api))).resolves.toEqual({
      existing: false,
    })
  })

  it('requires all successful jobs from a push run on the default branch', async () => {
    const api = async (path: string) =>
      path.includes('/runs/9/attempts/1/jobs')
        ? { jobs: [{ name: 'Check', conclusion: 'success' }] }
        : apiFixture()(path)
    await expect(verifyRelease(options(api))).rejects.toThrow(
      'No successful trusted CI run',
    )
  })

  it('allows an already-created release only when its tag resolves to the same commit', async () => {
    const api = async (path: string) =>
      path.endsWith('/releases/tags/v1.2.3')
        ? {
            tag_name: 'v1.2.3',
            target_commitish: sha,
            draft: false,
            prerelease: false,
          }
        : apiFixture()(path)
    await expect(verifyRelease(options(api))).resolves.toEqual({
      existing: true,
    })
  })

  it('rejects a conflicting release and version mismatch', async () => {
    const api = async (path: string) =>
      path.endsWith('/releases/tags/v1.2.3')
        ? {
            tag_name: 'v1.2.3',
            target_commitish: 'e'.repeat(40),
            draft: false,
            prerelease: false,
          }
        : apiFixture()(path)
    await expect(verifyRelease(options(api))).rejects.toThrow(
      'already exists with conflicting metadata',
    )
    await expect(
      verifyRelease({ ...options(apiFixture()), version: '1.2.4' }),
    ).rejects.toThrow('does not match package version')
  })

  it('rejects when any release package is not yet live on npm', async () => {
    await expect(
      verifyRelease({
        ...options(apiFixture()),
        verifyRegistry: async pkg => pkg !== '@aiah/browser',
      }),
    ).rejects.toThrow('Package @aiah/browser@1.2.3 is not live on npm yet')
  })

  it('dispatches release-github.yml locally defaulting to v<package.json.version> and honors --dry-run', () => {
    const calls: Array<{ cmd: string; args: readonly string[] }> = []
    const readText = () =>
      JSON.stringify({ name: '@aiah/core', version: '0.2.3' })
    const dry = dispatchGitHubRelease(
      { repo: 'aiahpkg/aiah', dryRun: true },
      {
        readText,
        run: (cmd, args) => {
          calls.push({ cmd, args })
          return ''
        },
      },
    )
    expect(dry.ok).toBe(true)
    expect(dry.verdict).toBe('dry-run')
    expect(dry.tag).toBe('v0.2.3')
    expect(dry.release).toBe(false)
    expect(calls).toHaveLength(0)

    const live = dispatchGitHubRelease(
      { repo: 'aiahpkg/aiah', dryRun: false },
      {
        readText,
        run: (cmd, args) => {
          calls.push({ cmd, args })
          return ''
        },
      },
    )
    expect(live.verdict).toBe('dispatched')
    expect(live.release).toBe(true)
    expect(calls).toHaveLength(1)
    expect(calls[0]?.args).toContain('release=true')
  })
})
