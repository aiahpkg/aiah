import { expect, it, vi } from 'vitest'

const { execute } = vi.hoisted(() => ({ execute: vi.fn() }))
vi.mock('node:child_process', () => ({ execFileSync: execute }))

import { requestAutoMerge } from '../../../scripts/ship/merge.mts'

const head = 'b'.repeat(40)
const base = 'a'.repeat(40)
const repo = 'owner/project'
const config = {
  repo,
  branch: 'main',
  pr: '17',
  head,
  enabled: 'true',
  controlToken: 'control',
  appToken: 'app',
}
const pull = {
  number: 17,
  node_id: 'PR_node',
  html_url: 'https://github.com/owner/project/pull/17',
  state: 'open',
  draft: false,
  user: { id: 1 },
  head: { sha: head, repo: { full_name: repo } },
  base: { sha: base, ref: 'main', repo: { full_name: repo } },
}
const protection = {
  enforce_admins: { enabled: true },
  allow_force_pushes: { enabled: false },
  required_pull_request_reviews: {
    dismiss_stale_reviews: true,
    require_last_push_approval: true,
    require_code_owner_reviews: true,
    required_approving_review_count: 1,
    bypass_pull_request_allowances: {},
  },
  required_status_checks: {
    strict: true,
    checks: [
      'Check',
      'Agent client compatibility',
      'llama.cpp server conformance',
    ].map(context => ({ context, app_id: 15_368 })),
  },
}

function mockPreflight(autoMerge: unknown = null): void {
  execute.mockImplementation((_command: string, args: string[]) => {
    const path = args[1]
    if (path === `repos/${repo}/actions/variables/AIAH_SHIP_ENABLED`) {
      return JSON.stringify({ value: 'true' })
    }
    if (path === `repos/${repo}/branches/main/protection`) {
      return JSON.stringify(protection)
    }
    if (path === `repos/${repo}/pulls/17`) {
      return JSON.stringify(pull)
    }
    if (path === `repos/${repo}`) {
      return JSON.stringify({ default_branch: 'main', allow_auto_merge: true })
    }
    if (path === 'graphql') {
      const query = args.find(value => value.startsWith('query=')) ?? ''
      if (query.includes('query($id: ID!)')) {
        return JSON.stringify({
          data: {
            node: { number: 17, headRefOid: head, autoMergeRequest: autoMerge },
          },
        })
      }
      expect(query).toContain('expectedHeadOid: $head')
      expect(args).toContain('head=' + head)
      expect(args).toContain('method=SQUASH')
      return JSON.stringify({
        data: {
          enablePullRequestAutoMerge: {
            pullRequest: {
              number: 17,
              headRefOid: head,
              merged: false,
              autoMergeRequest: {
                enabledAt: '2026-01-01T00:00:00Z',
                mergeMethod: 'SQUASH',
              },
            },
          },
        },
      })
    }
    if (path === `repos/${repo}/pulls/17/reviews?per_page=100`) {
      return JSON.stringify([
        {
          id: 2,
          user: { id: 2, type: 'User' },
          author_association: 'MEMBER',
          state: 'APPROVED',
          submitted_at: '2026-01-01T00:00:00Z',
          commit_id: head,
        },
      ])
    }
    if (path.includes('/actions/workflows/ci.yml/runs?')) {
      return JSON.stringify({
        workflow_runs: [
          {
            path: '.github/workflows/ci.yml',
            head_sha: head,
            event: 'pull_request',
            status: 'completed',
            conclusion: 'success',
            id: 40,
            run_attempt: 1,
            pull_requests: [
              { number: 17, base: { sha: base }, head: { sha: head } },
            ],
          },
        ],
      })
    }
    if (path.includes('/compare/')) {
      return JSON.stringify({ files: [{ filename: 'src/change.mts' }] })
    }
    if (path.includes('/attempts/')) {
      return JSON.stringify({
        jobs: [
          'Check',
          'Agent client compatibility',
          'llama.cpp server conformance',
        ].map(name => ({ name, conclusion: 'success' })),
      })
    }
    throw new Error(`Unexpected API: ${path}`)
  })
}

it('requests native auto-merge only after exact-head evidence and rechecks before mutation', () => {
  mockPreflight()
  expect(requestAutoMerge(config, '/repo')).toEqual({
    decision: 'enabled',
    number: 17,
    head,
    url: pull.html_url,
  })
  const mutations = execute.mock.calls.filter(
    ([, args]) =>
      args[1] === 'graphql' &&
      args.some((value: string) => value.includes('mutation($id: ID!')),
  )
  expect(mutations).toHaveLength(1)
  expect(mutations[0]?.[1]).toContain('head=' + head)
  expect(
    execute.mock.calls.filter(
      ([, args]) => args[1] === `repos/${repo}/pulls/17`,
    ),
  ).toHaveLength(2)
})

it('is idempotent for an already enabled exact-head squash request', () => {
  mockPreflight({ enabledAt: '2026-01-01T00:00:00Z', mergeMethod: 'SQUASH' })
  expect(requestAutoMerge(config, '/repo').decision).toBe('already-enabled')
  expect(
    execute.mock.calls.some(([, args]) =>
      args.some((value: string) => value.includes('mutation($id: ID!')),
    ),
  ).toBe(false)
})

it('holds when branch protection is not confirmed and never calls mutation', () => {
  mockPreflight()
  const original = execute.getMockImplementation()
  execute.mockImplementation(
    (command: string, args: string[], options: unknown) => {
      if (args[1] === `repos/${repo}/branches/main/protection`) {
        throw new Error('403')
      }
      return original?.(command, args, options)
    },
  )
  expect(() => requestAutoMerge(config, '/repo')).toThrow()
  expect(
    execute.mock.calls.some(([, args]) =>
      args.some((value: string) => value.includes('mutation($id: ID!')),
    ),
  ).toBe(false)
})

it('fails closed when GitHub rejects the expected-head guarded mutation', () => {
  mockPreflight()
  const original = execute.getMockImplementation()
  execute.mockImplementation((command: string, args: string[]) => {
    if (
      args[1] === 'graphql' &&
      args.some((value: string) => value.includes('mutation($id: ID!'))
    ) {
      throw new Error('Head changed before auto-merge enablement')
    }
    return original?.(command, args)
  })
  expect(() => requestAutoMerge(config, '/repo')).toThrow(
    'Head changed before auto-merge enablement',
  )
  expect(
    execute.mock.calls.some(([, args]) =>
      args.some((value: string) => /merge$/i.test(value)),
    ),
  ).toBe(false)
})

it('reads repository allow_auto_merge using controlToken even when readToken omits admin settings', () => {
  mockPreflight()
  const original = execute.getMockImplementation()
  execute.mockImplementation(
    (
      command: string,
      args: string[],
      options?: { env?: Record<string, string> },
    ) => {
      if (args[1] === `repos/${repo}`) {
        const ghToken = options?.env?.['GH_TOKEN']
        return JSON.stringify(
          ghToken === 'control'
            ? { default_branch: 'main', allow_auto_merge: true }
            : { default_branch: 'main' },
        )
      }
      return original?.(command, args)
    },
  )
  expect(
    requestAutoMerge({ ...config, readToken: 'github-token' }, '/repo')
      .decision,
  ).toBe('enabled')
})

it('falls back to GraphQL autoMergeAllowed when REST omits allow_auto_merge for read-only check-bot token', () => {
  mockPreflight()
  const original = execute.getMockImplementation()
  execute.mockImplementation(
    (command: string, args: string[], options: unknown) => {
      if (args[1] === `repos/${repo}`) {
        return JSON.stringify({ default_branch: 'main' })
      }
      if (
        args[1] === 'graphql' &&
        args.some(value => value.includes('autoMergeAllowed'))
      ) {
        return JSON.stringify({
          data: { repository: { autoMergeAllowed: true } },
        })
      }
      return original?.(command, args, options)
    },
  )
  expect(requestAutoMerge(config, '/repo').decision).toBe('enabled')
})
